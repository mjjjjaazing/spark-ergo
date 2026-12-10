// SM121 (GB10) fused prefill norm / quant kernels for Ergo, v2 (M19 Wave 3). v1 (fused_norm_quant_sm121.cu) is
// compiled into this library unchanged (#include below), so one build exports the v1 and the v2 entry points.
//
//   nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler=-fPIC -shared -Xptxas=-v \
//        -o /tmp/libfused_norm_quant_v2.so spark_ergo/csrc/fused_norm_quant_v2.cu
//
// spark_ergo_fused_residual_norm_fp8_v2
//   v1 `residual_norm` + dynamic per-token E4M3 next input, with v1's thread mapping and arithmetic step for step (BF16
//   and FP8B128 branches give v1's bits; no shared-expert term, v1 keeps that), plus:
//   - FP8B128H branch rows [h E4M3][h/128 FP16 scales][8 x FP32 outlier side band when n > 0], decoded exactly as
//     prefill_comm_kernels rowop<FP8B128H, NONE, BF16> does (fp32(e4m3) * fp32(fp16 scale), side-band channels
//     restored, then BF16), so the `wo` / MoE FP8 AllGather can hand its packed rows straight to the norm;
//   - the MoE up GEMM's shared-up_suh rotation of the BF16 next input: half(x) * up_suh, 128-point FWHT in FP32,
//     half, row amax / 240, half(h * (1 / scale)) -> E4M3 in the EXL3 K-permuted order. Bit-identical to
//     grouped_prefill_fp8_v2 `rotate_token_shared_suh` on the same next input (see had128_x8 / permute_e4m3_x8),
//     written straight into the tp4_v2 workspace rows (rot_fp8 [rows, h], rot_scale [rows]).
//   M26: the FP8 next input divides by the row scale with div_rcp_rn (FMAs on one __frcp_rn, == __fdiv_rn) and is
//   stored L2-resident (plain store): wqkv / shared_up read it right after this kernel.
//
// spark_ergo_fused_scaled_qk_norm_rope_kv_fp8
//   v1 `qk_norm_rope_kv_fp8` on the raw unit-scale FP8 GEMM output of wqkv (BF16 or FP32): each value is first taken
//   as bf16(x_scale[row] * (w_scale[col] * raw)), the BF16 that cutlass_scaled_mm's ScaledEpilogue
//   (a_scale * (b_scale * acc)) writes. Unit scales on a BF16 input reproduce v1 bit for bit.
//
// spark_ergo_fused_scaled_relu2_fp8_quant
//   fused_prefill_ops `relu2_per_token_fp8_quant` on the same scaled raw GEMM output (shared_up). Unit scales on a
//   BF16 input reproduce the Triton kernel bit for bit.

#include "fused_norm_quant_sm121.cu"

constexpr int MAX_OUTLIERS = 8;

// Same layout as prefill_comm_kernels.cu `Outliers` (C ABI, passed by value).
struct Outliers {
    int n;
    int ch[MAX_OUTLIERS];
};

namespace {

enum BranchFormat : int { BRANCH_BF16 = 0, BRANCH_FP8B128 = 1, BRANCH_FP8B128H = 2 };
constexpr float HAD_SCALE = 0.088388347648f;  // grouped_prefill_fp8_v2's 1 / sqrt(128)
constexpr float ROT_AMAX_DIV = 240.0f;

__device__ __forceinline__ uint32_t h2u(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 u2h(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

// E4M3 of two half2 words: a -> bytes 0-1, b -> bytes 2-3 (grouped_prefill_fp8_v2 cvt_2half2_to_e4m3x4).
__device__ __forceinline__ uint32_t e4m3x4_from_half2(uint32_t a, uint32_t b) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(a));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(b));
    return (uint32_t(hi) << 16) | uint32_t(lo);
}

// Branch columns [col, col + 8) of `row` as exact BF16 (4 registers).
template <int FMT, int H>
__device__ __forceinline__ uint4 load_branch8(const void* __restrict__ branch, int64_t stride, int64_t row, int col,
                                              const Outliers& ol) {
    if constexpr (FMT == BRANCH_BF16) {
        return __ldcs(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(branch) + row * H + col));
    } else {
        const uint8_t* prow = static_cast<const uint8_t*>(branch) + row * stride;
        const uint2 q = __ldcs(reinterpret_cast<const uint2*>(prow + col));
        float sc;
        if constexpr (FMT == BRANCH_FP8B128) {
            sc = __ldcs(reinterpret_cast<const float*>(prow + H) + (col >> 7));
        } else {
            sc = __half2float(__ushort_as_half(__ldcs(reinterpret_cast<const unsigned short*>(prow + H) + (col >> 7))));
        }
        float f[VEC];
        fp8x4_to_float(q.x, f);
        fp8x4_to_float(q.y, f + 4);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) f[j] *= sc;
        if constexpr (FMT == BRANCH_FP8B128H) {
            const float* side = reinterpret_cast<const float*>(prow + H + H / 64);
            #pragma unroll
            for (int k = 0; k < MAX_OUTLIERS; ++k) {
                const unsigned d = unsigned(ol.ch[k] - col);
                if (k < ol.n && d < unsigned(VEC)) {  // rare: this lane holds a side-band channel
                    const float s = __ldcs(side + k);
                    #pragma unroll
                    for (int j = 0; j < VEC; ++j) if (unsigned(j) == d) f[j] = s;
                }
            }
        }
        return pack_bf16x8(f);  // bf16(dequant): what unpacking to BF16 first would hand the norm
    }
}

// 128-point FWHT of the chunk held by 16 lanes, 8 consecutive values each: local strides 1, 2, 4, then lane strides
// 1, 2, 4, 8 (element strides 8 .. 64). Every butterfly is (lo + hi, lo - hi) in FP32, the same stages in the same
// order with the same operands as had128_fp32 (4 values per lane, 2 local stages + shuffle_had_f4x32, whose upper
// lane computes -hi + lo), so each output has the same bits.
__device__ __forceinline__ void had128_x8(float (&v)[VEC], int lane) {
    #pragma unroll
    for (int s = 1; s < VEC; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            if ((j & s) == 0) {
                const float lo = v[j], hi = v[j + s];
                v[j] = lo + hi;
                v[j + s] = lo - hi;
            }
        }
    }
    #pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        const bool upper = (lane & s) != 0;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], s);
            v[j] = upper ? p - v[j] : v[j] + p;
        }
    }
    #pragma unroll
    for (int j = 0; j < VEC; ++j) v[j] *= HAD_SCALE;
}

// rotate_token_shared_suh's first pass on this lane's 8 next-input values: half(x) * suh, FWHT, half. Returns the 4
// half2 words and folds their |h| into amax.
__device__ __forceinline__ void rotate_x8(uint4 x, uint4 suh, int lane, uint32_t (&h)[4], float& amax) {
    float f[VEC];
    unpack_bf16x8(x, f);
    const uint32_t s[4] = {suh.x, suh.y, suh.z, suh.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half2 v = __hmul2(__floats2half2_rn(f[2 * j], f[2 * j + 1]), u2h(s[j]));
        f[2 * j] = __low2float(v);
        f[2 * j + 1] = __high2float(v);
    }
    had128_x8(f, lane);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half2 r = __floats2half2_rn(f[2 * j], f[2 * j + 1]);
        amax = fmaxf(amax, fmaxf(fabsf(__low2float(r)), fabsf(__high2float(r))));
        h[j] = h2u(r);
    }
}

// half(h * inv) -> E4M3 in the EXL3 A-operand K order: within each 16-column block, byte 4t + i holds column
// (2t, 2t + 1, 2t + 8, 2t + 9)[i] (permute_cvt_e4m3x4). Lanes 2b / 2b + 1 hold block b's columns 0-7 / 8-15 and write
// its bytes 0-7 / 8-15 after swapping the half2 pairs each needs from the other (columns 8-11 / 4-7).
__device__ __forceinline__ uint2 permute_e4m3_x8(const uint32_t (&h)[4], float inv, int lane) {
    uint32_t q[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half2 a = u2h(h[j]);
        q[j] = h2u(__floats2half2_rn(__low2float(a) * inv, __high2float(a) * inv));
    }
    const bool odd = (lane & 1) != 0;
    const uint32_t s0 = __shfl_xor_sync(0xffffffffu, odd ? q[0] : q[2], 1);
    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, odd ? q[1] : q[3], 1);
    return odd ? make_uint2(e4m3x4_from_half2(s0, q[2]), e4m3x4_from_half2(s1, q[3]))
               : make_uint2(e4m3x4_from_half2(q[0], s0), e4m3x4_from_half2(q[1], s1));
}

// x / s == __fdiv_rn(x, s) for finite x and a positive normal s, given inv = __frcp_rn(s) (within 1/2 ulp of 1/s).
// q1 = q0 + (x - s q0) inv is within 1/2 ulp + O(2^-46) of x / s, so faithful; then r = x - s q1 is exact and
// q1 + r inv rounds to RN(x / s) (Markstein's theorem). copysignf keeps __fdiv_rn's -0 for x = -0.
// ponytail: an underflowing remainder (|x| < ~2^-100) can cost one FP32 ulp, but x / s (s >= FP8_MIN_SCALE) is then
// far below E4M3's smallest subnormal and the E4M3 byte is the same (signed zero).
__device__ __forceinline__ float div_rcp_rn(float x, float s, float inv) {
    const float q0 = __fmul_rn(x, inv);
    const float q1 = __fmaf_rn(__fmaf_rn(-s, q0, x), inv, q0);
    return copysignf(__fmaf_rn(__fmaf_rn(-s, q1, x), inv, q1), x);
}

struct RnV2Args {
    const void* branch;
    int64_t branch_stride;  // bytes per packed branch row (FP8B128 / FP8B128H)
    const float* post_weight;
    const float* branch_coef;
    const float* residual_coef;
    const float* residual;
    const float* next_weight;
    const half* up_suh;
    float* residual_out;
    __nv_bfloat16* next_bf16;
    uint8_t* next_fp8;
    float* next_scale;
    uint8_t* rot_fp8;
    float* rot_scale;
    float eps;
};

// One row per block, thread `tid` owns the 8-element chunks at columns (c * THREADS + tid) * 8 (v1's mapping, so each
// half-warp holds one aligned 128-column chunk for the rotation).
template <int CHUNKS, int FMT, bool ROT>
__global__ __launch_bounds__(THREADS) void residual_norm_fp8_v2_kernel(const RnV2Args a, const Outliers ol) {
    constexpr int H = CHUNKS * VEC * THREADS;
    constexpr float HF = float(H);
    __shared__ float red[2][WARPS];
    int nred = 0;
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    uint4 b[CHUNKS];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        b[c] = load_branch8<FMT, H>(a.branch, a.branch_stride, row, (c * THREADS + tid) * VEC, ol);
    }

    // From here to the FP8 next input: v1's residual_norm_fp8_kernel, expression for expression.
    float ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float f[VEC];
        unpack_bf16x8(b[c], f);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) ss = fmaf(f[j], f[j], ss);
    }
    const float rstd = rsqrt_approx(div_full(block_reduce<false>(ss, red[nred++ & 1]), HF) + a.eps);

    float r[CHUNKS][VEC];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        float f[VEC], pw[VEC], bc[VEC], rc[VEC];
        unpack_bf16x8(b[c], f);
        ldg8(a.post_weight + col, pw);
        ldg8(a.branch_coef + col, bc);
        ldg8(a.residual_coef + col, rc);
        const float4 r0 = __ldcs(reinterpret_cast<const float4*>(a.residual + row * H + col));
        const float4 r1 = __ldcs(reinterpret_cast<const float4*>(a.residual + row * H + col + 4));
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
        float4* dst = reinterpret_cast<float4*>(a.residual_out + row * H + col);
        __stcs(dst, make_float4(r[c][0], r[c][1], r[c][2], r[c][3]));
        __stcs(dst + 1, make_float4(r[c][4], r[c][5], r[c][6], r[c][7]));
        #pragma unroll
        for (int j = 0; j < VEC; ++j) ss = fmaf(r[c][j], r[c][j], ss);
    }
    const float rstd2 = rsqrt_approx(div_full(block_reduce<false>(ss, red[nred++ & 1]), HF) + a.eps);

    uint4 n[CHUNKS];
    float amax = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        float nw[VEC], f[VEC];
        ldg8(a.next_weight + col, nw);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            f[j] = bf16r((r[c][j] * rstd2) * nw[j]);
            amax = fmaxf(amax, fabsf(f[j]));
        }
        n[c] = pack_bf16x8(f);
        if (a.next_bf16 != nullptr) __stcs(reinterpret_cast<uint4*>(a.next_bf16 + row * H + col), n[c]);
    }

    if (a.next_fp8 != nullptr) {  // block-uniform
        const float scale = fmaxf(__fdiv_rn(block_reduce<true>(amax, red[nred++ & 1]), FP8_MAX), FP8_MIN_SCALE);
        const float inv = __frcp_rn(scale);
        if (tid == 0) a.next_scale[row] = scale;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = (c * THREADS + tid) * VEC;
            float f[VEC];
            unpack_bf16x8(n[c], f);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) f[j] = fminf(fmaxf(div_rcp_rn(f[j], scale, inv), -FP8_MAX), FP8_MAX);
            // Plain store: wqkv / shared_up read next_fp8 right after; __stcs would evict it from L2 first.
            *reinterpret_cast<uint2*>(a.next_fp8 + row * H + col) =
                make_uint2(fp8x4(f[0], f[1], f[2], f[3]), fp8x4(f[4], f[5], f[6], f[7]));
        }
    }

    if constexpr (ROT) {
        const int lane = tid & 31;
        uint32_t h[CHUNKS][4];
        float ramax = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = (c * THREADS + tid) * VEC;
            rotate_x8(n[c], __ldg(reinterpret_cast<const uint4*>(a.up_suh + col)), lane, h[c], ramax);
        }
        const float m = block_reduce<true>(ramax, red[nred++ & 1]);
        const float scale = (m > 1e-12f) ? (m / ROT_AMAX_DIV) : 1.0f;
        const float inv = 1.0f / scale;
        if (tid == 0) a.rot_scale[row] = scale;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = (c * THREADS + tid) * VEC;
            // Plain store: the MoE up GEMM reads these rows a few kernels later.
            *reinterpret_cast<uint2*>(a.rot_fp8 + row * H + col) = permute_e4m3_x8(h[c], inv, lane);
        }
    }
}

using RnV2Kernel = void (*)(RnV2Args, Outliers);

template <int C, int F>
RnV2Kernel pick_rn_v2_fmt(bool rot) {
    return rot ? residual_norm_fp8_v2_kernel<C, F, true> : residual_norm_fp8_v2_kernel<C, F, false>;
}

template <int C>
RnV2Kernel pick_rn_v2(int fmt, bool rot) {
    if (fmt == BRANCH_BF16) return pick_rn_v2_fmt<C, BRANCH_BF16>(rot);
    if (fmt == BRANCH_FP8B128) return pick_rn_v2_fmt<C, BRANCH_FP8B128>(rot);
    return pick_rn_v2_fmt<C, BRANCH_FP8B128H>(rot);
}

// x[0..3] = bf16(xs * (w_scale[col + j] * raw[off + j])): cutlass_scaled_mm's BF16 output for these 4 columns.
template <bool RAW_F32>
__device__ __forceinline__ void load_scaled4(const void* __restrict__ raw, int64_t off, float xs,
                                             const float* __restrict__ w_scale, int col, float (&x)[4]) {
    float r[4];
    if constexpr (RAW_F32) {
        const float4 v = __ldcs(reinterpret_cast<const float4*>(static_cast<const float*>(raw) + off));
        r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
    } else {
        const uint2 u = __ldcs(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(raw) + off));
        unpack_bf16<4>(reinterpret_cast<const uint32_t*>(&u), r);
    }
    const float4 w = ldg4(w_scale + col);
    x[0] = bf16r(xs * (w.x * r[0]));
    x[1] = bf16r(xs * (w.y * r[1]));
    x[2] = bf16r(xs * (w.z * r[2]));
    x[3] = bf16r(xs * (w.w * r[3]));
}

// v1 qk_norm_rope_kv_fp8_kernel with the scaled raw loads. Item i = token * (nq + nkv) + head: q heads first, then k
// heads (each also writes its v head).
template <bool ROPE, bool Q_FP8, bool RAW_F32>
__global__ __launch_bounds__(QK_WARPS * 32) void scaled_qk_norm_rope_kv_fp8_kernel(
    const void* __restrict__ raw, int64_t raw_stride,
    const float* __restrict__ x_scale, const float* __restrict__ w_scale,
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
    const float xs = __ldg(x_scale + t);
    const int qk_col = h * HEAD_DIM + lane * 4;
    float x[4];
    load_scaled4<RAW_F32>(raw, t * raw_stride + qk_col, xs, w_scale, qk_col, x);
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
    for (int j = 0; j < 4; ++j) y[j] = bf16r(y[j]);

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
    const int v_col = (heads + kvh) * HEAD_DIM + lane * 4;
    float v[4];
    load_scaled4<RAW_F32>(raw, t * raw_stride + v_col, xs, w_scale, v_col, v);
    reinterpret_cast<uint32_t*>(value_cache + dst)[lane] =
        fp8x4(kv_quant(v[0], vs, inv), kv_quant(v[1], vs, inv), kv_quant(v[2], vs, inv), kv_quant(v[3], vs, inv));
}

template <bool RAW_F32>
__device__ __forceinline__ void load_raw8(const void* __restrict__ raw, int64_t off, float (&r)[VEC]) {
    if constexpr (RAW_F32) {
        ldg8(static_cast<const float*>(raw) + off, r);
    } else {
        unpack_bf16x8(__ldcs(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(raw) + off)), r);
    }
}

// relu2_per_token_fp8_quant on y = bf16(xs * (w_scale * raw)): one row per block, 8 columns per thread per chunk.
template <int CHUNKS, bool RAW_F32>
__global__ __launch_bounds__(THREADS) void scaled_relu2_fp8_kernel(
    const void* __restrict__ raw, int64_t raw_stride, const float* __restrict__ x_scale,
    const float* __restrict__ w_scale, uint8_t* __restrict__ q_out, float* __restrict__ q_scale
) {
    constexpr int K = CHUNKS * VEC * THREADS;
    __shared__ float red[WARPS];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const float xs = __ldg(x_scale + row);
    uint4 y[CHUNKS];
    float amax = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        float r[VEC], w[VEC];
        load_raw8<RAW_F32>(raw, row * raw_stride + col, r);
        ldg8(w_scale + col, w);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            const float v = fmaxf(bf16r(xs * (w[j] * r[j])), 0.0f);
            r[j] = bf16r(v * v);  // ReLU^2 rounded to BF16, as the unfused clamp + pow
            amax = fmaxf(amax, r[j]);
        }
        y[c] = pack_bf16x8(r);
    }
    const float scale = fmaxf(__fdiv_rn(block_reduce<true>(amax, red), FP8_MAX), FP8_MIN_SCALE);
    if (tid == 0) q_scale[row] = scale;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = (c * THREADS + tid) * VEC;
        float f[VEC];
        unpack_bf16x8(y[c], f);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) f[j] = fminf(__fdiv_rn(f[j], scale), FP8_MAX);
        __stcs(reinterpret_cast<uint2*>(q_out + row * K + col),
               make_uint2(fp8x4(f[0], f[1], f[2], f[3]), fp8x4(f[4], f[5], f[6], f[7])));
    }
}

}  // namespace

// Returns nullptr on success, else a static error string. branch_format: 0 BF16 [rows, hidden], 1 FP8B128, 2 FP8B128H
// (branch_stride bytes per packed row; `ol` side band only with 2). up_suh (half [hidden]) + rot_fp8 + rot_scale
// request the rotation. Pointers marked optional may be null; at least one of next_bf16 / next_fp8 / rot_fp8.
extern "C" const char* spark_ergo_fused_residual_norm_fp8_v2(
    const void* branch, int branch_format, long long branch_stride, Outliers ol,
    const void* post_weight, const void* branch_coef, const void* residual_coef,
    const void* residual, const void* next_weight,
    const void* up_suh,                                                        // optional, with rot_fp8 / rot_scale
    void* residual_out, void* next_bf16, void* next_fp8, void* next_scale, void* rot_fp8, void* rot_scale,
    int rows, int hidden, float eps, cudaStream_t stream
) {
    if (hidden != 2048 && hidden != 4096 && hidden != 8192) return "fused_residual_norm_fp8_v2: hidden must be 2048, 4096 or 8192";
    if (rows < 0) return "fused_residual_norm_fp8_v2: rows < 0";
    if (branch_format < BRANCH_BF16 || branch_format > BRANCH_FP8B128H) return "fused_residual_norm_fp8_v2: bad branch_format";
    if (ol.n < 0 || ol.n > MAX_OUTLIERS) return "fused_residual_norm_fp8_v2: at most 8 outlier channels";
    if (ol.n > 0 && branch_format != BRANCH_FP8B128H) return "fused_residual_norm_fp8_v2: outlier side band needs fp8b128h rows";
    for (int k = 0; k < ol.n; ++k) {
        if (ol.ch[k] < 0 || ol.ch[k] >= hidden) return "fused_residual_norm_fp8_v2: outlier channel out of range";
        for (int j = 0; j < k; ++j) if (ol.ch[j] == ol.ch[k]) return "fused_residual_norm_fp8_v2: duplicate outlier channel";
    }
    if ((next_fp8 == nullptr) != (next_scale == nullptr)) return "fused_residual_norm_fp8_v2: next_fp8 and next_scale go together";
    if ((up_suh == nullptr) != (rot_fp8 == nullptr) || (up_suh == nullptr) != (rot_scale == nullptr))
        return "fused_residual_norm_fp8_v2: up_suh, rot_fp8 and rot_scale go together";
    if (next_bf16 == nullptr && next_fp8 == nullptr && rot_fp8 == nullptr) return "fused_residual_norm_fp8_v2: no output requested";
    if (branch == nullptr || post_weight == nullptr || branch_coef == nullptr || residual_coef == nullptr ||
        residual == nullptr || next_weight == nullptr || residual_out == nullptr) {
        return "fused_residual_norm_fp8_v2: null required pointer";
    }
    if (branch_format != BRANCH_BF16) {
        const long long need = hidden + (branch_format == BRANCH_FP8B128 ? hidden / 32
                                                                         : hidden / 64 + (ol.n > 0 ? 4 * MAX_OUTLIERS : 0));
        if (branch_stride < need || branch_stride % 16) return "fused_residual_norm_fp8_v2: packed row stride too small or not a multiple of 16";
    }
    const void* vec16[] = {branch, post_weight, branch_coef, residual_coef, residual, next_weight, up_suh,
                           residual_out, next_bf16};
    for (const void* p : vec16) {
        if (p != nullptr && misaligned(p, 16)) return "fused_residual_norm_fp8_v2: vector operands need 16-byte alignment";
    }
    if ((next_fp8 != nullptr && misaligned(next_fp8, 8)) || (rot_fp8 != nullptr && misaligned(rot_fp8, 8)))
        return "fused_residual_norm_fp8_v2: next_fp8 / rot_fp8 need 8-byte alignment";
    if (rows == 0) return nullptr;
    const RnV2Args args{
        branch, branch_stride, static_cast<const float*>(post_weight), static_cast<const float*>(branch_coef),
        static_cast<const float*>(residual_coef), static_cast<const float*>(residual),
        static_cast<const float*>(next_weight),
        static_cast<const half*>(up_suh), static_cast<float*>(residual_out), static_cast<__nv_bfloat16*>(next_bf16),
        static_cast<uint8_t*>(next_fp8), static_cast<float*>(next_scale), static_cast<uint8_t*>(rot_fp8),
        static_cast<float*>(rot_scale), eps};
    const bool rot = up_suh != nullptr;
    const int chunks = hidden / (VEC * THREADS);
    const RnV2Kernel k = chunks == 1 ? pick_rn_v2<1>(branch_format, rot)
                       : chunks == 2 ? pick_rn_v2<2>(branch_format, rot) : pick_rn_v2<4>(branch_format, rot);
    k<<<rows, THREADS, 0, stream>>>(args, ol);
    return last_error();
}

// raw: unit-scale wqkv GEMM output, BF16 or (raw_is_f32) FP32, raw_stride elements per row. x_scale [rows] and
// w_scale [q + 2 kv] FP32. The rest as spark_ergo_fused_qk_norm_rope_kv_fp8 (cos_sin null = NoPE, q_scale null =
// BF16 q_out).
extern "C" const char* spark_ergo_fused_scaled_qk_norm_rope_kv_fp8(
    const void* raw, int raw_is_f32, long long raw_stride,
    const void* x_scale, const void* w_scale,
    const void* q_weight, const void* k_weight,
    const void* positions, const void* cos_sin,
    void* q_out, const void* q_scale,
    void* key_cache, void* value_cache, const void* slot_mapping, int num_slots,
    long long block_stride, long long page_stride, long long head_stride, int block_size,
    const void* k_scale, const void* v_scale, int kv_mul_inverse,
    int rows, int num_q_heads, int num_kv_heads, int head_dim, float eps, cudaStream_t stream
) {
    if (head_dim != HEAD_DIM) return "fused_scaled_qk_norm_rope_kv_fp8: head_dim must be 128";
    if (rows < 0 || num_q_heads < 1 || num_kv_heads < 1 || block_size < 1 || num_slots < 0 ||
        raw_stride < int64_t(num_q_heads + 2 * num_kv_heads) * HEAD_DIM) {
        return "fused_scaled_qk_norm_rope_kv_fp8: bad sizes";
    }
    if (raw == nullptr || x_scale == nullptr || w_scale == nullptr || q_weight == nullptr || k_weight == nullptr ||
        q_out == nullptr || key_cache == nullptr || value_cache == nullptr || k_scale == nullptr ||
        v_scale == nullptr || (num_slots > 0 && slot_mapping == nullptr)) {
        return "fused_scaled_qk_norm_rope_kv_fp8: null required pointer";
    }
    if (cos_sin != nullptr && positions == nullptr) return "fused_scaled_qk_norm_rope_kv_fp8: RoPE needs positions";
    if (misaligned(raw, raw_is_f32 ? 16 : 8) || raw_stride % 4 || misaligned(w_scale, 16) || misaligned(q_weight, 16) ||
        misaligned(k_weight, 16) || misaligned(cos_sin, 8) || misaligned(q_out, 8) || misaligned(key_cache, 4) ||
        misaligned(value_cache, 4) || block_stride % 4 || page_stride % 4 || head_stride % 4) {
        return "fused_scaled_qk_norm_rope_kv_fp8: misaligned operand or stride";
    }
    const int64_t items = int64_t(rows) * (num_q_heads + num_kv_heads);
    if (items == 0) return nullptr;
    const unsigned grid = unsigned((items + QK_WARPS - 1) / QK_WARPS);
#define SPARK_ERGO_SQK_LAUNCH(ROPE, QFP8, F32)                                                                    \
    scaled_qk_norm_rope_kv_fp8_kernel<ROPE, QFP8, F32><<<grid, QK_WARPS * 32, 0, stream>>>(                       \
        raw, raw_stride, static_cast<const float*>(x_scale), static_cast<const float*>(w_scale),                \
        static_cast<const float*>(q_weight), static_cast<const float*>(k_weight),                               \
        static_cast<const int64_t*>(positions), static_cast<const float*>(cos_sin), q_out,                       \
        static_cast<const float*>(q_scale), static_cast<uint8_t*>(key_cache), static_cast<uint8_t*>(value_cache), \
        static_cast<const int64_t*>(slot_mapping), num_slots, block_stride, page_stride, head_stride, block_size, \
        static_cast<const float*>(k_scale), static_cast<const float*>(v_scale), kv_mul_inverse, rows,            \
        num_q_heads, num_kv_heads, eps)
#define SPARK_ERGO_SQK_RAW(ROPE, QFP8) \
    if (raw_is_f32) SPARK_ERGO_SQK_LAUNCH(ROPE, QFP8, true); else SPARK_ERGO_SQK_LAUNCH(ROPE, QFP8, false)
    if (cos_sin != nullptr) {
        if (q_scale != nullptr) { SPARK_ERGO_SQK_RAW(true, true); } else { SPARK_ERGO_SQK_RAW(true, false); }
    } else {
        if (q_scale != nullptr) { SPARK_ERGO_SQK_RAW(false, true); } else { SPARK_ERGO_SQK_RAW(false, false); }
    }
#undef SPARK_ERGO_SQK_RAW
#undef SPARK_ERGO_SQK_LAUNCH
    return last_error();
}

// raw: unit-scale shared_up GEMM output [rows, cols] (BF16, or FP32 with raw_is_f32), raw_stride elements per row.
// Writes q_out E4M3 [rows, cols] (contiguous) and q_scale FP32 [rows].
extern "C" const char* spark_ergo_fused_scaled_relu2_fp8_quant(
    const void* raw, int raw_is_f32, long long raw_stride, const void* x_scale, const void* w_scale,
    void* q_out, void* q_scale, int rows, int cols, cudaStream_t stream
) {
    if (cols != 2048 && cols != 4096 && cols != 8192) return "fused_scaled_relu2_fp8_quant: cols must be 2048, 4096 or 8192";
    if (rows < 0 || raw_stride < cols) return "fused_scaled_relu2_fp8_quant: bad sizes";
    if (raw == nullptr || x_scale == nullptr || w_scale == nullptr || q_out == nullptr || q_scale == nullptr)
        return "fused_scaled_relu2_fp8_quant: null required pointer";
    if (misaligned(raw, 16) || raw_stride % 8 || misaligned(w_scale, 16) || misaligned(q_out, 8))
        return "fused_scaled_relu2_fp8_quant: misaligned operand or stride";
    if (rows == 0) return nullptr;
    const int chunks = cols / (VEC * THREADS);
#define SPARK_ERGO_RELU2_LAUNCH(C)                                                                               \
    do {                                                                                                         \
        if (raw_is_f32) scaled_relu2_fp8_kernel<C, true><<<rows, THREADS, 0, stream>>>(                          \
            raw, raw_stride, static_cast<const float*>(x_scale), static_cast<const float*>(w_scale),            \
            static_cast<uint8_t*>(q_out), static_cast<float*>(q_scale));                                         \
        else scaled_relu2_fp8_kernel<C, false><<<rows, THREADS, 0, stream>>>(                                    \
            raw, raw_stride, static_cast<const float*>(x_scale), static_cast<const float*>(w_scale),            \
            static_cast<uint8_t*>(q_out), static_cast<float*>(q_scale));                                         \
    } while (0)
    if (chunks == 1) SPARK_ERGO_RELU2_LAUNCH(1);
    else if (chunks == 2) SPARK_ERGO_RELU2_LAUNCH(2);
    else SPARK_ERGO_RELU2_LAUNCH(4);
#undef SPARK_ERGO_RELU2_LAUNCH
    return last_error();
}
