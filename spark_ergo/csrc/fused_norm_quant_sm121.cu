// SM121 (GB10) fused prefill norm + quant kernels for Ergo (M19).
//
// spark_ergo_fused_residual_norm_fp8
//   Ergo `residual_norm` (optional shared-expert term, optional FP8-b128 packed
//   branch) plus dynamic per-token E4M3 quant of the next projection's input. One 256-thread block per row,
//   16-byte loads/stores, the row held in registers between the four reductions. Replaces
//   `_residual_norm_kernel` (BLOCK=8192, num_warps=16) + `dynamic_per_token_scaled_fp8_quant`, and can skip the
//   BF16 next-input write when the only consumer takes FP8 (wqkv).
//
// spark_ergo_fused_qk_norm_rope_kv_fp8
//   Per-head Q/K RMSNorm (+ interleaved RoPE on local layers), Q out (BF16, or FP8 with the layer's static
//   q_scale), and K/V quantized straight into the paged FP8 KV cache. One warp per (token, head). Replaces the
//   qk-norm(+RoPE) kernel + `reshape_and_cache_flash` (+ the static Q quant).
//
// Rounding follows the kernels they replace:
//   residual_norm  vllm ergo `_residual_norm_kernel`: Triton fp32 `/` is div.full.f32, tl.sqrt / tl.rsqrt are
//                  approx.
//   FP8 next       vLLM dynamic per-token quant: scale = max(amax / 448, 1 / (448 * 512)), code = e4m3(x / scale),
//                  both IEEE divisions, computed on the BF16-rounded next input.
//   RoPE layers    vLLM `_qk_norm_rope_kernel`: x * rsqrt(sum / D + eps) * w, rounded to BF16, then FP32 RoPE in
//                  the CUDA RoPE kernel's FMA order.
//   NoPE layers    fused_prefill_ops `_nope_qk_norm_kernel`: x / sqrt_rn(fma(sum, 1 / D, eps)) * w.
//   KV cache       `reshape_and_cache_flash` FP8: e4m3_satfinite(bf16 / scale) (or * (1 / scale), kv_mul_inverse).
// The reductions sum in a different order than Triton, so FP32 intermediates can differ in the last ulp; the
// bench and the tests report the resulting BF16 / FP8 code mismatch rates instead of claiming bit identity.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int VEC = 8;  // elements per 16-byte BF16 chunk
constexpr float FP8_MAX = 448.0f;
constexpr float FP8_MIN_SCALE = 1.0f / (448.0f * 512.0f);
constexpr int HEAD_DIM = 128;
constexpr int QK_WARPS = 4;

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float rsqrt_approx(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float sqrt_approx(float x) {
    float r;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int N>
__device__ __forceinline__ void unpack_bf16(const uint32_t* w, float* f) {
    #pragma unroll
    for (int j = 0; j < N / 2; ++j) {
        const float2 t = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
        f[2 * j] = t.x;
        f[2 * j + 1] = t.y;
    }
}

template <int N>
__device__ __forceinline__ void pack_bf16(const float* f, uint32_t* w) {
    #pragma unroll
    for (int j = 0; j < N / 2; ++j) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
        w[j] = *reinterpret_cast<const uint32_t*>(&b);
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&f)[VEC]) {
    uint4 u;
    pack_bf16<VEC>(f, reinterpret_cast<uint32_t*>(&u));
    return u;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float (&f)[VEC]) {
    unpack_bf16<VEC>(reinterpret_cast<const uint32_t*>(&u), f);
}

// Saturating E4M3 of four floats, element 0 in the low byte.
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

__device__ __forceinline__ void fp8x4_to_float(uint32_t q, float* f) {
    const float2 a = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q & 0xffffu), __NV_E4M3)));
    const float2 b = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q >> 16), __NV_E4M3)));
    f[0] = a.x;
    f[1] = a.y;
    f[2] = b.x;
    f[3] = b.y;
}

__device__ __forceinline__ float4 ldg4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }

__device__ __forceinline__ void ldg8(const float* p, float (&f)[VEC]) {
    const float4 a = ldg4(p), b = ldg4(p + 4);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
    f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Block-wide sum (or max), returned to every thread. Consecutive reductions alternate `red` buffers, so a buffer
// is only rewritten after every thread has passed the next reduction's barrier: one barrier per reduction.
template <bool IS_MAX>
__device__ __forceinline__ float block_reduce(float v, float* red) {
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = red[0];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) t = IS_MAX ? fmaxf(t, red[w]) : t + red[w];
    return t;
}

// One row per block. Thread `tid` owns the 8-element chunks at columns (c * THREADS + tid) * 8, c < CHUNKS.
template <int CHUNKS, bool HAS_SHARED, bool B128>
__global__ __launch_bounds__(THREADS) void residual_norm_fp8_kernel(
    const void* __restrict__ branch,                // BF16 [M, H], or FP8-b128 rows [M, H + H / 128 * 4]
    const __nv_bfloat16* __restrict__ shared,       // BF16 [M, H] (HAS_SHARED)
    const float* __restrict__ shared_scale,         // [H] (HAS_SHARED)
    const float* __restrict__ post_weight,
    const float* __restrict__ branch_coef,
    const float* __restrict__ residual_coef,
    const float* __restrict__ residual,             // FP32 [M, H]
    const float* __restrict__ next_weight,
    float* __restrict__ residual_out,               // FP32 [M, H]
    __nv_bfloat16* __restrict__ next_bf16,          // BF16 [M, H] or null
    uint8_t* __restrict__ next_fp8,                 // E4M3 [M, H] or null
    float* __restrict__ next_scale,                 // FP32 [M] (with next_fp8)
    float eps
) {
    constexpr int H = CHUNKS * VEC * THREADS;
    constexpr float HF = float(H);
    __shared__ float red[2][WARPS];
    int nred = 0;
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    // Branch as exact BF16, packed (4 registers per chunk).
    uint4 b[CHUNKS];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        if constexpr (B128) {
            constexpr int64_t ROW_BYTES = H + (H / 128) * 4;
            const uint8_t* prow = static_cast<const uint8_t*>(branch) + row * ROW_BYTES;
            const uint2 q = __ldcs(reinterpret_cast<const uint2*>(prow + col));
            const float sc = __ldcs(reinterpret_cast<const float*>(prow + H) + (col >> 7));
            float f[VEC];
            fp8x4_to_float(q.x, f);
            fp8x4_to_float(q.y, f + 4);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) f[j] *= sc;
            b[c] = pack_bf16x8(f);  // bf16(q * scale): the values fp8_b128 unpacking hands the BF16 path
        } else {
            b[c] = __ldcs(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(branch) + row * H + col));
        }
    }

    if constexpr (HAS_SHARED) {
        // branch = bf16(branch + bf16(shared / sqrt(mean(shared^2) + eps) * shared_scale))
        uint4 s[CHUNKS];
        float ss = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = (c * THREADS + tid) * VEC;
            s[c] = __ldcs(reinterpret_cast<const uint4*>(shared + row * H + col));
            float f[VEC];
            unpack_bf16x8(s[c], f);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) ss = fmaf(f[j], f[j], ss);
        }
        const float rms = sqrt_approx(div_full(block_reduce<false>(ss, red[nred++ & 1]), HF) + eps);
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = (c * THREADS + tid) * VEC;
            float fb[VEC], fs[VEC], w[VEC];
            unpack_bf16x8(b[c], fb);
            unpack_bf16x8(s[c], fs);
            ldg8(shared_scale + col, w);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) fb[j] += bf16r(div_full(fs[j], rms) * w[j]);
            b[c] = pack_bf16x8(fb);
        }
    }

    // Post norm and gated residual mix: residual = branch_coef * (branch * rstd * post_weight) + residual_coef * r.
    float ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float f[VEC];
        unpack_bf16x8(b[c], f);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) ss = fmaf(f[j], f[j], ss);
    }
    const float rstd = rsqrt_approx(div_full(block_reduce<false>(ss, red[nred++ & 1]), HF) + eps);

    float r[CHUNKS][VEC];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        float f[VEC], pw[VEC], bc[VEC], rc[VEC];
        unpack_bf16x8(b[c], f);
        ldg8(post_weight + col, pw);
        ldg8(branch_coef + col, bc);
        ldg8(residual_coef + col, rc);
        const float4 r0 = __ldcs(reinterpret_cast<const float4*>(residual + row * H + col));
        const float4 r1 = __ldcs(reinterpret_cast<const float4*>(residual + row * H + col + 4));
        const float res[VEC] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            const float bn = (f[j] * rstd) * pw[j];
            r[c][j] = fmaf(bc[j], bn, rc[j] * res[j]);
        }
    }

    ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        float4* dst = reinterpret_cast<float4*>(residual_out + row * H + col);
        __stcs(dst, make_float4(r[c][0], r[c][1], r[c][2], r[c][3]));
        __stcs(dst + 1, make_float4(r[c][4], r[c][5], r[c][6], r[c][7]));
        #pragma unroll
        for (int j = 0; j < VEC; ++j) ss = fmaf(r[c][j], r[c][j], ss);
    }
    const float rstd2 = rsqrt_approx(div_full(block_reduce<false>(ss, red[nred++ & 1]), HF) + eps);

    // next = bf16(residual * rstd2 * next_weight), kept packed for the FP8 pass.
    uint4 n[CHUNKS];
    float amax = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        float nw[VEC], f[VEC];
        ldg8(next_weight + col, nw);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            f[j] = bf16r((r[c][j] * rstd2) * nw[j]);
            amax = fmaxf(amax, fabsf(f[j]));
        }
        n[c] = pack_bf16x8(f);
        if (next_bf16 != nullptr) __stcs(reinterpret_cast<uint4*>(next_bf16 + row * H + col), n[c]);
    }

    if (next_fp8 != nullptr) {  // block-uniform
        const float scale = fmaxf(__fdiv_rn(block_reduce<true>(amax, red[nred++ & 1]), FP8_MAX), FP8_MIN_SCALE);
        if (tid == 0) next_scale[row] = scale;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = (c * THREADS + tid) * VEC;
            float f[VEC];
            unpack_bf16x8(n[c], f);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) f[j] = fminf(fmaxf(__fdiv_rn(f[j], scale), -FP8_MAX), FP8_MAX);
            __stcs(reinterpret_cast<uint2*>(next_fp8 + row * H + col),
                   make_uint2(fp8x4(f[0], f[1], f[2], f[3]), fp8x4(f[4], f[5], f[6], f[7])));
        }
    }
}

using RnKernel = void (*)(const void*, const __nv_bfloat16*, const float*, const float*, const float*, const float*,
                          const float*, const float*, float*, __nv_bfloat16*, uint8_t*,
                          float*, float);

template <int C>
RnKernel pick_rn(int flags) {
    switch (flags) {
        case 0: return residual_norm_fp8_kernel<C, false, false>;
        case 1: return residual_norm_fp8_kernel<C, false, true>;
        case 2: return residual_norm_fp8_kernel<C, true, false>;
        default: return residual_norm_fp8_kernel<C, true, true>;
    }
}

__device__ __forceinline__ float kv_quant(float x, float scale, bool mul_inverse) {
    return mul_inverse ? x * (1.0f / scale) : __fdiv_rn(x, scale);
}

// Item i = token * (nq + nkv) + head: q heads first, then k heads (each also writes its v head).
template <bool ROPE, bool Q_FP8>
__global__ __launch_bounds__(QK_WARPS * 32) void qk_norm_rope_kv_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight,
    const int64_t* __restrict__ positions, const float* __restrict__ cos_sin,  // [max_pos, 128]: cos | sin
    void* __restrict__ q_out, const float* __restrict__ q_scale,
    uint8_t* __restrict__ key_cache, uint8_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping, int num_slots,
    int64_t block_stride, int64_t page_stride, int64_t head_stride, int block_size,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, int kv_mul_inverse,
    int rows, int nq, int nkv, float eps
) {
    const int heads = nq + nkv;
    const int64_t item = int64_t(blockIdx.x) * QK_WARPS + (threadIdx.x >> 5);
    if (item >= int64_t(rows) * heads) return;  // warp-uniform
    const int lane = threadIdx.x & 31;
    const int64_t t = item / heads;
    const int h = int(item - t * heads);
    const bool is_q = h < nq;
    int64_t slot = -1;
    if (!is_q) {
        slot = t < num_slots ? slot_mapping[t] : -1;
        if (slot < 0) return;  // padding token: reshape_and_cache_flash skips it too
    }
    const __nv_bfloat16* src = qkv + t * qkv_stride;
    const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(src + h * HEAD_DIM) + lane);
    float x[4];
    unpack_bf16<4>(reinterpret_cast<const uint32_t*>(&raw), x);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) ss = fmaf(x[j], x[j], ss);
    ss = warp_sum(ss);
    const float4 w4 = ldg4((is_q ? q_weight : k_weight) + lane * 4);
    const float w[4] = {w4.x, w4.y, w4.z, w4.w};
    float y[4];
    if constexpr (ROPE) {
        const float rstd = rsqrt_approx(div_full(ss, float(HEAD_DIM)) + eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = bf16r((x[j] * rstd) * w[j]);
        // Interleaved pairs (2i, 2i + 1) with i = 2 * lane + p: this lane's two pairs.
        const float* cs_row = cos_sin + positions[t] * HEAD_DIM;
        const float2 cs = __ldg(reinterpret_cast<const float2*>(cs_row) + lane);
        const float2 sn = __ldg(reinterpret_cast<const float2*>(cs_row + HEAD_DIM / 2) + lane);
        const float c[2] = {cs.x, cs.y}, s[2] = {sn.x, sn.y};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float y0 = y[2 * p], y1 = y[2 * p + 1];
            y[2 * p] = fmaf(y0, c[p], -(y1 * s[p]));
            y[2 * p + 1] = fmaf(y0, s[p], y1 * c[p]);
        }
    } else {
        const float rms = __fsqrt_rn(fmaf(ss, 1.0f / HEAD_DIM, eps));
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = __fdiv_rn(x[j], rms) * w[j];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) y[j] = bf16r(y[j]);  // the BF16 q / k the unfused path materializes

    if (is_q) {
        const int64_t off = (t * nq + h) * HEAD_DIM;
        if constexpr (Q_FP8) {
            const float inv = 1.0f / __ldg(q_scale);
            float q[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) q[j] = fminf(fmaxf(y[j] * inv, -FP8_MAX), FP8_MAX);
            reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q_out) + off)[lane] = fp8x4(q[0], q[1], q[2], q[3]);
        } else {
            uint2 o;
            pack_bf16<4>(y, reinterpret_cast<uint32_t*>(&o));
            reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(q_out) + off)[lane] = o;
        }
        return;
    }
    const int kvh = h - nq;
    const int64_t dst = (slot / block_size) * block_stride + (slot % block_size) * page_stride + kvh * head_stride;
    const bool inv = kv_mul_inverse != 0;
    const float ks = __ldg(k_scale), vs = __ldg(v_scale);
    reinterpret_cast<uint32_t*>(key_cache + dst)[lane] =
        fp8x4(kv_quant(y[0], ks, inv), kv_quant(y[1], ks, inv), kv_quant(y[2], ks, inv), kv_quant(y[3], ks, inv));
    const uint2 vraw = __ldcs(reinterpret_cast<const uint2*>(src + (heads + kvh) * HEAD_DIM) + lane);
    float v[4];
    unpack_bf16<4>(reinterpret_cast<const uint32_t*>(&vraw), v);
    reinterpret_cast<uint32_t*>(value_cache + dst)[lane] =
        fp8x4(kv_quant(v[0], vs, inv), kv_quant(v[1], vs, inv), kv_quant(v[2], vs, inv), kv_quant(v[3], vs, inv));
}

bool misaligned(const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a != 0; }

const char* last_error() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

}  // namespace

// Returns nullptr on success, else a static error string. Pointers marked optional may be null.
extern "C" const char* spark_ergo_fused_residual_norm_fp8(
    const void* branch, int branch_is_b128,
    const void* shared, const void* shared_scale,             // optional pair
    const void* post_weight, const void* branch_coef, const void* residual_coef,
    const void* residual, const void* next_weight,
    void* residual_out, void* next_bf16, void* next_fp8, void* next_scale,  // next_bf16 / next_fp8 optional
    int rows, int hidden, float eps, cudaStream_t stream
) {
    if (hidden != 2048 && hidden != 4096 && hidden != 8192) return "fused_residual_norm_fp8: hidden must be 2048, 4096 or 8192";
    if (rows < 0) return "fused_residual_norm_fp8: rows < 0";
    if ((shared == nullptr) != (shared_scale == nullptr)) return "fused_residual_norm_fp8: shared and shared_scale go together";
    if (next_bf16 == nullptr && next_fp8 == nullptr) return "fused_residual_norm_fp8: no next output requested";
    if ((next_fp8 == nullptr) != (next_scale == nullptr)) return "fused_residual_norm_fp8: next_fp8 and next_scale go together";
    if (branch == nullptr || post_weight == nullptr || branch_coef == nullptr || residual_coef == nullptr ||
        residual == nullptr || next_weight == nullptr || residual_out == nullptr) {
        return "fused_residual_norm_fp8: null required pointer";
    }
    const void* vec16[] = {branch, shared, shared_scale, post_weight, branch_coef, residual_coef, residual,
                           next_weight, residual_out, next_bf16};
    for (const void* p : vec16) {
        if (p != nullptr && misaligned(p, 16)) return "fused_residual_norm_fp8: vector operands need 16-byte alignment";
    }
    if (next_fp8 != nullptr && misaligned(next_fp8, 8)) return "fused_residual_norm_fp8: next_fp8 needs 8-byte alignment";
    if (rows == 0) return nullptr;
    const int flags = (shared ? 2 : 0) | (branch_is_b128 ? 1 : 0);
    const int chunks = hidden / (VEC * THREADS);
    const RnKernel k = chunks == 1 ? pick_rn<1>(flags) : chunks == 2 ? pick_rn<2>(flags) : pick_rn<4>(flags);
    k<<<rows, THREADS, 0, stream>>>(
        branch, static_cast<const __nv_bfloat16*>(shared), static_cast<const float*>(shared_scale),
        static_cast<const float*>(post_weight), static_cast<const float*>(branch_coef),
        static_cast<const float*>(residual_coef), static_cast<const float*>(residual),
        static_cast<const float*>(next_weight), static_cast<float*>(residual_out),
        static_cast<__nv_bfloat16*>(next_bf16), static_cast<uint8_t*>(next_fp8), static_cast<float*>(next_scale), eps);
    return last_error();
}

// cos_sin null = NoPE layer (positions unused). q_scale null = BF16 q_out, else E4M3 q_out.
extern "C" const char* spark_ergo_fused_qk_norm_rope_kv_fp8(
    const void* qkv, long long qkv_stride,
    const void* q_weight, const void* k_weight,
    const void* positions, const void* cos_sin,
    void* q_out, const void* q_scale,
    void* key_cache, void* value_cache, const void* slot_mapping, int num_slots,
    long long block_stride, long long page_stride, long long head_stride, int block_size,
    const void* k_scale, const void* v_scale, int kv_mul_inverse,
    int rows, int num_q_heads, int num_kv_heads, int head_dim, float eps, cudaStream_t stream
) {
    if (head_dim != HEAD_DIM) return "fused_qk_norm_rope_kv_fp8: head_dim must be 128";
    if (rows < 0 || num_q_heads < 1 || num_kv_heads < 1 || block_size < 1 || num_slots < 0) {
        return "fused_qk_norm_rope_kv_fp8: bad sizes";
    }
    if (qkv == nullptr || q_weight == nullptr || k_weight == nullptr || q_out == nullptr || key_cache == nullptr ||
        value_cache == nullptr || k_scale == nullptr || v_scale == nullptr || (num_slots > 0 && slot_mapping == nullptr)) {
        return "fused_qk_norm_rope_kv_fp8: null required pointer";
    }
    if (cos_sin != nullptr && positions == nullptr) return "fused_qk_norm_rope_kv_fp8: RoPE needs positions";
    if (misaligned(qkv, 8) || qkv_stride % 4 || misaligned(q_weight, 16) || misaligned(k_weight, 16) ||
        misaligned(cos_sin, 8) || misaligned(q_out, 8) || misaligned(key_cache, 4) || misaligned(value_cache, 4) ||
        block_stride % 4 || page_stride % 4 || head_stride % 4) {
        return "fused_qk_norm_rope_kv_fp8: misaligned operand or stride";
    }
    const int64_t items = int64_t(rows) * (num_q_heads + num_kv_heads);
    if (items == 0) return nullptr;
    const unsigned grid = unsigned((items + QK_WARPS - 1) / QK_WARPS);
#define SPARK_ERGO_QK_LAUNCH(ROPE, QFP8)                                                                         \
    qk_norm_rope_kv_fp8_kernel<ROPE, QFP8><<<grid, QK_WARPS * 32, 0, stream>>>(                                   \
        static_cast<const __nv_bfloat16*>(qkv), qkv_stride, static_cast<const float*>(q_weight),                 \
        static_cast<const float*>(k_weight), static_cast<const int64_t*>(positions),                             \
        static_cast<const float*>(cos_sin), q_out, static_cast<const float*>(q_scale),                           \
        static_cast<uint8_t*>(key_cache), static_cast<uint8_t*>(value_cache),                                    \
        static_cast<const int64_t*>(slot_mapping), num_slots, block_stride, page_stride, head_stride, block_size, \
        static_cast<const float*>(k_scale), static_cast<const float*>(v_scale), kv_mul_inverse, rows,            \
        num_q_heads, num_kv_heads, eps)
    if (cos_sin != nullptr) {
        if (q_scale != nullptr) SPARK_ERGO_QK_LAUNCH(true, true); else SPARK_ERGO_QK_LAUNCH(true, false);
    } else {
        if (q_scale != nullptr) SPARK_ERGO_QK_LAUNCH(false, true); else SPARK_ERGO_QK_LAUNCH(false, false);
    }
#undef SPARK_ERGO_QK_LAUNCH
    return last_error();
}
