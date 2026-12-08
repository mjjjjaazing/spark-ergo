// Prefill comm v2 kernels for TP4 Ergo on GB10 (sm_121a). Standalone: CUDA headers only.
//
//   nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
//        -o /tmp/libprefill_comm_v2.so spark_ergo/csrc/prefill_comm_kernels.cu
//
// One generic row kernel covers pack (bf16 -> wire), ring add (a + b -> wire, in place or into a stage
// buffer), transcode (v1 FP8 -> wire) and unpack (wire [+ wire] -> bf16). One CTA per row (grid-stride
// when capped); each thread owns 16-element groups (16-byte FP8 loads, 8 lanes per 128-block, 3-shuffle
// amax, no shared memory). The final-hop RMSNorm combine reads any wire format, BF16 or FP32 norm scales,
// and can write the AllGather payload packed in FP8 directly.
//
// Wire layouts (h = hidden, h % 1024 == 0 keeps every row a 16-byte multiple):
//   FP8B128   [h E4M3][h/128 FP32 scales]                       (v1, grouped_prefill_fp8.cu)
//   FP8B128H  [h E4M3][h/128 FP16 scales]
//   INT6B64   [h/2 low nibbles][h/4 high 2-bit pairs][h/64 FP16 scales], code = q + 32, q in [-31, 31]
//   NVFP4B16  [h/2 E2M1 nibbles][h/16 UE4M3 scales][FP32 row scale, 12 zero bytes]
//   + [8 x FP32 outlier side band] on non-v1 formats when Outliers.n > 0.
// The arithmetic (every rounding step) matches prefill_comm_v2.ref_encode_row / ref_decode_row bit for bit.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

constexpr int MAX_OUTLIERS = 8;

struct Outliers {
    int n;
    int ch[MAX_OUTLIERS];
};

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int GROUP = 16;    // elements per thread group
constexpr int MAX_GPT = 2;   // groups per thread
constexpr int MAX_HIDDEN = THREADS * GROUP * MAX_GPT;  // 8192
constexpr int SIDEBAND_BYTES = 4 * MAX_OUTLIERS;
constexpr float FP8_AMAX_DIV = 240.0f;
constexpr float INT6_QMAX = 31.0f;
constexpr float NVFP4_ROW_DIV = 2688.0f;  // 6 * 448

enum : int { FP8B128 = 0, FP8B128H = 1, INT6B64 = 2, NVFP4B16 = 3, BF16 = 8, NONE = -1 };

__host__ __device__ constexpr bool has_sideband(int fmt, int n) {
    return n > 0 && (fmt == FP8B128H || fmt == INT6B64 || fmt == NVFP4B16);
}

__host__ __device__ inline int64_t base_bytes(int fmt, int h) {
    switch (fmt) {
        case FP8B128: return int64_t(h) + (h / 128) * 4;
        case FP8B128H: return int64_t(h) + (h / 128) * 2;
        case INT6B64: return int64_t(h / 2) + h / 4 + (h / 64) * 2;
        case NVFP4B16: return int64_t(h / 2) + h / 16 + 16;
        case BF16: return 2 * int64_t(h);
        default: return -1;
    }
}

__host__ __device__ inline int64_t row_bytes(int fmt, int h, int n) {
    return base_bytes(fmt, h) + (has_sideband(fmt, n) ? SIDEBAND_BYTES : 0);
}

// ------------------------------------------------------------------------------------ conversions

__device__ __forceinline__ uint32_t cvt_2half2_to_e4m3x4(half2 a, half2 b) {
    uint16_t lo, hi;
    const uint32_t a_u = *reinterpret_cast<const uint32_t*>(&a);
    const uint32_t b_u = *reinterpret_cast<const uint32_t*>(&b);
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(a_u));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(b_u));
    return (uint32_t(hi) << 16) | uint32_t(lo);
}

__device__ __forceinline__ float4 e4m3x4_to_float4(uint32_t packed) {
    const uint16_t lo = uint16_t(packed & 0xffffu);
    const uint16_t hi = uint16_t(packed >> 16);
    uint32_t h0_u, h1_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_u) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_u) : "h"(hi));
    const half2 h0 = *reinterpret_cast<const half2*>(&h0_u);
    const half2 h1 = *reinterpret_cast<const half2*>(&h1_u);
    return {__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1)};
}

__device__ __forceinline__ uint32_t f32_to_e4m3(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return uint32_t(r) & 0xffu;  // b (x) lands in the low byte
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint16_t in = uint16_t(b & 0xffu);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(in));
    return __half2float(__ushort_as_half(uint16_t(h2 & 0xffffu)));
}

// E2M1 {0, .5, 1, 1.5, 2, 3, 4, 6}, round-to-nearest-even on |x|, saturating; -0 is never produced.
__device__ __forceinline__ uint32_t e2m1_encode(float x) {
    const float a = fabsf(x);
    const uint32_t idx = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u
                       : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.0f ? 6u : 7u;
    return idx | ((x < 0.0f && idx) ? 8u : 0u);
}

__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    const uint32_t idx = code & 7u;
    const float mag = idx < 4u ? 0.5f * float(idx) : idx < 6u ? float(idx) - 2.0f : idx == 6u ? 4.0f : 6.0f;
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ void bf16x8_to_float(uint4 u, float* o) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i] = __uint_as_float(w[i] << 16);
        o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint32_t float2_to_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ float half_scale(float s, __half& hs) {
    hs = __float2half_rn(fminf(s, 65504.0f));
    float sc = __half2float(hs);
    if (sc == 0.0f) {
        sc = 1.0f;
        hs = __float2half_rn(1.0f);
    }
    return sc;
}

// ---------------------------------------------------------------------------------- format traits
// decode(row, h, g, rs, v): elements [16 g, 16 g + 16) of a row -> FP32 (rs = row scale, NVFP4 only).
// encode(row, h, g, rs, v, valid): called by every thread of the CTA (shuffles inside); stores only if valid.

template <int F> struct Fmt;

template <> struct Fmt<BF16> {
    static constexpr bool ROW_SCALE = false;
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static void decode(const uint8_t* row, int, int g, float, float (&v)[GROUP]) {
        const uint4* p = reinterpret_cast<const uint4*>(row + 32 * int64_t(g));
        bf16x8_to_float(p[0], v);
        bf16x8_to_float(p[1], v + 8);
    }
    __device__ static void encode(uint8_t* row, int, int g, float, const float (&v)[GROUP], bool valid) {
        if (!valid) return;
        uint4* p = reinterpret_cast<uint4*>(row + 32 * int64_t(g));
        p[0] = make_uint4(float2_to_bf16x2(v[0], v[1]), float2_to_bf16x2(v[2], v[3]),
                          float2_to_bf16x2(v[4], v[5]), float2_to_bf16x2(v[6], v[7]));
        p[1] = make_uint4(float2_to_bf16x2(v[8], v[9]), float2_to_bf16x2(v[10], v[11]),
                          float2_to_bf16x2(v[12], v[13]), float2_to_bf16x2(v[14], v[15]));
    }
};

template <bool HALF> struct FmtFp8 {
    static constexpr bool ROW_SCALE = false;
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static void decode(const uint8_t* row, int h, int g, float, float (&v)[GROUP]) {
        const uint4 q = *reinterpret_cast<const uint4*>(row + 16 * int64_t(g));
        const int blk = g >> 3;
        const float sc = HALF ? __half2float(*reinterpret_cast<const __half*>(row + h + 2 * blk))
                              : *reinterpret_cast<const float*>(row + h + 4 * blk);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = e4m3x4_to_float4(w[i]);
            v[4 * i + 0] = __fmul_rn(f.x, sc);
            v[4 * i + 1] = __fmul_rn(f.y, sc);
            v[4 * i + 2] = __fmul_rn(f.z, sc);
            v[4 * i + 3] = __fmul_rn(f.w, sc);
        }
    }
    __device__ static void encode(uint8_t* row, int h, int g, float, const float (&v)[GROUP], bool valid) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) amax = fmaxf(amax, fabsf(v[j]));
        // 8 lanes (8 consecutive groups) hold one 128-block.
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        float sc = amax > 1e-12f ? __fdiv_rn(amax, FP8_AMAX_DIV) : 1.0f;
        __half hs = __ushort_as_half(0);
        if (HALF) sc = half_scale(sc, hs);
        const float inv = __frcp_rn(sc);
        if (!valid) return;
        uint32_t w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = cvt_2half2_to_e4m3x4(
                __floats2half2_rn(__fmul_rn(v[4 * i], inv), __fmul_rn(v[4 * i + 1], inv)),
                __floats2half2_rn(__fmul_rn(v[4 * i + 2], inv), __fmul_rn(v[4 * i + 3], inv)));
        }
        *reinterpret_cast<uint4*>(row + 16 * int64_t(g)) = make_uint4(w[0], w[1], w[2], w[3]);
        if ((g & 7) == 0) {
            const int blk = g >> 3;
            if (HALF) *reinterpret_cast<__half*>(row + h + 2 * blk) = hs;
            else *reinterpret_cast<float*>(row + h + 4 * blk) = sc;
        }
    }
};
template <> struct Fmt<FP8B128> : FmtFp8<false> {};
template <> struct Fmt<FP8B128H> : FmtFp8<true> {};

template <> struct Fmt<INT6B64> {
    static constexpr bool ROW_SCALE = false;
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static void decode(const uint8_t* row, int h, int g, float, float (&v)[GROUP]) {
        const uint2 lo = *reinterpret_cast<const uint2*>(row + 8 * int64_t(g));
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(row + h / 2 + 4 * int64_t(g));
        const float sc = __half2float(*reinterpret_cast<const __half*>(row + h / 2 + h / 4 + 2 * (g >> 2)));
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            const uint32_t nib = ((j < 8 ? lo.x : lo.y) >> (4 * (j & 7))) & 0xfu;
            const uint32_t u = nib | (((hi >> (2 * j)) & 3u) << 4);
            v[j] = __fmul_rn(float(int(u) - 32), sc);
        }
    }
    __device__ static void encode(uint8_t* row, int h, int g, float, const float (&v)[GROUP], bool valid) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) amax = fmaxf(amax, fabsf(v[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));  // 4 lanes hold one 64-block
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        __half hs;
        const float sc = half_scale(amax > 1e-12f ? __fdiv_rn(amax, INT6_QMAX) : 1.0f, hs);
        const float inv = __frcp_rn(sc);
        if (!valid) return;
        uint32_t lo0 = 0, lo1 = 0, hi = 0;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            const int q = max(-31, min(31, __float2int_rn(__fmul_rn(v[j], inv))));
            const uint32_t u = uint32_t(q + 32);
            if (j < 8) lo0 |= (u & 0xfu) << (4 * j);
            else lo1 |= (u & 0xfu) << (4 * (j - 8));
            hi |= (u >> 4) << (2 * j);
        }
        *reinterpret_cast<uint2*>(row + 8 * int64_t(g)) = make_uint2(lo0, lo1);
        *reinterpret_cast<uint32_t*>(row + h / 2 + 4 * int64_t(g)) = hi;
        if ((g & 3) == 0) *reinterpret_cast<__half*>(row + h / 2 + h / 4 + 2 * (g >> 2)) = hs;
    }
};

template <> struct Fmt<NVFP4B16> {
    static constexpr bool ROW_SCALE = true;
    __device__ static float row_scale(const uint8_t* row, int h) {
        return *reinterpret_cast<const float*>(row + h / 2 + h / 16);
    }
    __device__ static void decode(const uint8_t* row, int h, int g, float rs, float (&v)[GROUP]) {
        const uint2 c = *reinterpret_cast<const uint2*>(row + 8 * int64_t(g));
        const float eff = __fmul_rn(e4m3_to_f32(row[h / 2 + g]), rs);
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            v[j] = __fmul_rn(e2m1_decode(((j < 8 ? c.x : c.y) >> (4 * (j & 7))) & 0xfu), eff);
        }
    }
    __device__ static void encode(uint8_t* row, int h, int g, float rs, const float (&v)[GROUP], bool valid) {
        if (!valid) return;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) amax = fmaxf(amax, fabsf(v[j]));
        const uint32_t sb = f32_to_e4m3(__fdiv_rn(amax, __fmul_rn(rs, 6.0f)));
        const float eff = __fmul_rn(e4m3_to_f32(sb), rs);
        const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
        uint32_t c0 = 0, c1 = 0;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            const uint32_t code = e2m1_encode(__fmul_rn(v[j], inv));
            if (j < 8) c0 |= code << (4 * j);
            else c1 |= code << (4 * (j - 8));
        }
        *reinterpret_cast<uint2*>(row + 8 * int64_t(g)) = make_uint2(c0, c1);
        row[h / 2 + g] = uint8_t(sb);
    }
};

// ------------------------------------------------------------------------------------- row helpers

__device__ __forceinline__ float block_max(float v, float* red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) t = fmaxf(t, red[w]);
    __syncthreads();
    return t;
}

// Group g of a row -> FP32, side-band channels restored (rare branch: a group holds an outlier).
template <int F>
__device__ __forceinline__ void load_group(const uint8_t* row, int h, int g, float rs, const Outliers& ol,
                                           float (&v)[GROUP]) {
    Fmt<F>::decode(row, h, g, rs, v);
    if (has_sideband(F, ol.n)) {
        const float* side = reinterpret_cast<const float*>(row + base_bytes(F, h));
        for (int k = 0; k < ol.n; ++k) {
            const unsigned d = unsigned(ol.ch[k] - g * GROUP);
            if (d < GROUP) {
                const float s = side[k];
                #pragma unroll
                for (int j = 0; j < GROUP; ++j) if (unsigned(j) == d) v[j] = s;
            }
        }
    }
}

// v -> row in format F. Every thread of the CTA calls it.
template <int F>
__device__ __forceinline__ void store_row(uint8_t* row, int h, int G, const Outliers& ol,
                                          float (&v)[MAX_GPT][GROUP], float* red) {
    if (has_sideband(F, ol.n)) {
        float* side = reinterpret_cast<float*>(row + base_bytes(F, h));
        #pragma unroll
        for (int i = 0; i < MAX_GPT; ++i) {
            const int g = threadIdx.x + i * THREADS;
            if (g >= G) continue;
            for (int k = 0; k < ol.n; ++k) {
                const unsigned d = unsigned(ol.ch[k] - g * GROUP);
                if (d < GROUP) {
                    #pragma unroll
                    for (int j = 0; j < GROUP; ++j) {
                        if (unsigned(j) == d) {
                            side[k] = v[i][j];
                            v[i][j] = 0.0f;
                        }
                    }
                }
            }
        }
        if (threadIdx.x == 0) for (int k = ol.n; k < MAX_OUTLIERS; ++k) side[k] = 0.0f;
    }
    float rs = 1.0f;
    if constexpr (Fmt<F>::ROW_SCALE) {
        float m = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_GPT; ++i)
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) m = fmaxf(m, fabsf(v[i][j]));
        m = block_max(m, red);
        rs = m > 1e-30f ? __fdiv_rn(m, NVFP4_ROW_DIV) : 1.0f;
    }
    #pragma unroll
    for (int i = 0; i < MAX_GPT; ++i) {
        const int g = threadIdx.x + i * THREADS;
        Fmt<F>::encode(row, h, g, rs, v[i], g < G);
    }
    if constexpr (Fmt<F>::ROW_SCALE) {
        if (threadIdx.x == 0) {
            uint32_t* t = reinterpret_cast<uint32_t*>(row + h / 2 + h / 16);
            t[0] = __float_as_uint(rs);
            t[1] = 0u;
            t[2] = 0u;
            t[3] = 0u;
        }
    }
}

// out[r] = FO(dec_FA(a[r]) (+ dec_FB(b[r]))). `out` may alias `a` (in-place add, FA == FO): every thread reads
// its groups (and the scales / side band / row scale it needs) before any thread writes a byte they share.
template <int FA, int FB, int FO>
__global__ __launch_bounds__(THREADS) void rowop_kernel(
    const uint8_t* a, int64_t a_stride, const uint8_t* __restrict__ b, int64_t b_stride,
    uint8_t* out, int64_t out_stride, int rows, int h, Outliers ol
) {
    __shared__ float red[WARPS];
    const int G = h / GROUP;
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint8_t* ar = a + int64_t(r) * a_stride;
        const float rs_a = Fmt<FA>::row_scale(ar, h);
        float v[MAX_GPT][GROUP];
        #pragma unroll
        for (int i = 0; i < MAX_GPT; ++i) {
            const int g = threadIdx.x + i * THREADS;
            if (g < G) load_group<FA>(ar, h, g, rs_a, ol, v[i]);
            else {
                #pragma unroll
                for (int j = 0; j < GROUP; ++j) v[i][j] = 0.0f;
            }
        }
        if constexpr (FB != NONE) {
            const uint8_t* br = b + int64_t(r) * b_stride;
            const float rs_b = Fmt<FB>::row_scale(br, h);
            #pragma unroll
            for (int i = 0; i < MAX_GPT; ++i) {
                const int g = threadIdx.x + i * THREADS;
                if (g < G) {
                    float t[GROUP];
                    load_group<FB>(br, h, g, rs_b, ol, t);
                    #pragma unroll
                    for (int j = 0; j < GROUP; ++j) v[i][j] = __fadd_rn(v[i][j], t[j]);
                }
            }
        }
        store_row<FO>(out + int64_t(r) * out_stride, h, G, ol, v, red);
    }
}

template <typename T> __device__ __forceinline__ void load_scale16(const T* p, float (&s)[GROUP]);

template <> __device__ __forceinline__ void load_scale16<float>(const float* p, float (&s)[GROUP]) {
    const float4* q = reinterpret_cast<const float4*>(p);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = q[i];
        s[4 * i] = f.x;
        s[4 * i + 1] = f.y;
        s[4 * i + 2] = f.z;
        s[4 * i + 3] = f.w;
    }
}

template <> __device__ __forceinline__ void load_scale16<__nv_bfloat16>(const __nv_bfloat16* p, float (&s)[GROUP]) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    bf16x8_to_float(q[0], s);
    bf16x8_to_float(q[1], s + 8);
}

// v = dec_FA(a slot) + dec_FB(b slot); returns the CTA's sum(v^2) in a fixed order. One barrier: `red` is the
// caller's alternating half of a [2][WARPS] buffer, so a write two calls later cannot race this call's reads.
template <int FA, int FB>
__device__ __forceinline__ float slot_sum_sq(const uint8_t* ar, const uint8_t* br, int h, int G, const Outliers& ol,
                                             float (&v)[MAX_GPT][GROUP], float* red) {
    const float rs_a = Fmt<FA>::row_scale(ar, h);
    const float rs_b = Fmt<FB>::row_scale(br, h);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_GPT; ++i) {
        const int g = threadIdx.x + i * THREADS;
        if (g < G) {
            float t[GROUP];
            load_group<FA>(ar, h, g, rs_a, ol, v[i]);
            load_group<FB>(br, h, g, rs_b, ol, t);
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) {
                v[i][j] = __fadd_rn(v[i][j], t[j]);
                ss = fmaf(v[i][j], v[i][j], ss);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) v[i][j] = 0.0f;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) t += red[w];
    return t;
}

// Final ring hop fused with Ergo's expert + shared output RMSNorm combine (same math as v1
// fp8_b128_final_rmsnorm_combine_kernel; sum(v^2) order differs, so results can differ from v1 by 1 bf16 ulp):
//   routed = bf16(sum_s w_s * bf16(v_s * rsqrt(mean(v_s^2) + eps) * expert_scale[eid_s]))   s = 1..top_k
//   out    = bf16(routed + bf16(v_0 * rsqrt(mean(v_0^2) + eps) * shared_scale))
// v_s = dec_FA(a[r, s]) + dec_FB(b[r, s]). Rows >= valid_rows are 0. out_bf16 and/or out_pack (FO) are written.
template <int FA, int FB, typename ScaleT, int FO>
__global__ __launch_bounds__(THREADS, 2) void final_combine_kernel(
    const uint8_t* __restrict__ a_pack, const uint8_t* __restrict__ b_pack,
    const ScaleT* __restrict__ expert_scale, const ScaleT* __restrict__ shared_scale,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ out_pack, int64_t out_stride,
    int rows, int valid_rows, int top_k, int h, float eps, Outliers ol
) {
    __shared__ float red[2][WARPS];
    __shared__ float red_max[WARPS];
    const int G = h / GROUP;
    const int64_t rb_a = row_bytes(FA, h, ol.n);
    const int64_t rb_b = row_bytes(FB, h, ol.n);
    const float hf = float(h);
    int parity = 0;
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        float acc[MAX_GPT][GROUP];
        #pragma unroll
        for (int i = 0; i < MAX_GPT; ++i)
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) acc[i][j] = 0.0f;
        if (r < valid_rows) {  // CTA-uniform
            const uint8_t* a_tok = a_pack + int64_t(r) * (top_k + 1) * rb_a;
            const uint8_t* b_tok = b_pack + int64_t(r) * (top_k + 1) * rb_b;
            float v[MAX_GPT][GROUP];
            for (int s = 1; s <= top_k; ++s) {
                const int64_t route = int64_t(r) * top_k + (s - 1);
                const int eid = topk_ids[route];
                if (eid < 0) continue;  // CTA-uniform
                const float w = topk_weights[route];
                const float ss = slot_sum_sq<FA, FB>(a_tok + s * rb_a, b_tok + s * rb_b, h, G, ol, v, red[parity]);
                parity ^= 1;
                const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(ss, hf), eps));
                const ScaleT* scale = expert_scale + int64_t(eid) * h;
                #pragma unroll
                for (int i = 0; i < MAX_GPT; ++i) {
                    const int g = threadIdx.x + i * THREADS;
                    if (g < G) {
                        float sc[GROUP];
                        load_scale16<ScaleT>(scale + g * GROUP, sc);
                        #pragma unroll
                        for (int j = 0; j < GROUP; ++j) {
                            acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn(bf16r(__fmul_rn(__fmul_rn(v[i][j], inv_rms), sc[j])), w));
                        }
                    }
                }
            }
            const float ss = slot_sum_sq<FA, FB>(a_tok, b_tok, h, G, ol, v, red[parity]);
            parity ^= 1;
            const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(ss, hf), eps));
            #pragma unroll
            for (int i = 0; i < MAX_GPT; ++i) {
                const int g = threadIdx.x + i * THREADS;
                if (g < G) {
                    float sc[GROUP];
                    load_scale16<ScaleT>(shared_scale + g * GROUP, sc);
                    #pragma unroll
                    for (int j = 0; j < GROUP; ++j) {
                        acc[i][j] = bf16r(__fadd_rn(bf16r(acc[i][j]), bf16r(__fmul_rn(__fmul_rn(v[i][j], inv_rms), sc[j]))));
                    }
                }
            }
        }
        if (out_bf16 != nullptr) {
            uint8_t* o_row = reinterpret_cast<uint8_t*>(out_bf16 + int64_t(r) * h);
            #pragma unroll
            for (int i = 0; i < MAX_GPT; ++i) {
                const int g = threadIdx.x + i * THREADS;
                Fmt<BF16>::encode(o_row, h, g, 1.0f, acc[i], g < G);
            }
        }
        if constexpr (FO != NONE) store_row<FO>(out_pack + int64_t(r) * out_stride, h, G, ol, acc, red_max);
    }
}

// ------------------------------------------------------------------------------------------- host

using RowopFn = cudaError_t (*)(const uint8_t*, int64_t, const uint8_t*, int64_t, uint8_t*, int64_t, int, int,
                                Outliers, int, cudaStream_t);

int grid_for(int rows, int max_ctas) { return max_ctas > 0 ? std::min(rows, max_ctas) : rows; }

template <int FA, int FB, int FO>
cudaError_t launch_rowop(const uint8_t* a, int64_t as, const uint8_t* b, int64_t bs, uint8_t* o, int64_t os,
                         int rows, int h, Outliers ol, int max_ctas, cudaStream_t stream) {
    rowop_kernel<FA, FB, FO><<<grid_for(rows, max_ctas), THREADS, 0, stream>>>(a, as, b, bs, o, os, rows, h, ol);
    return cudaGetLastError();
}

// pack, transcode (v1 -> wire), add (in place / mixed v1 + wire), unpack (wire [+ wire] -> bf16).
#define PCV2_ROWOPS(X)                                                                              \
    X(BF16, NONE, FP8B128) X(BF16, NONE, FP8B128H) X(BF16, NONE, INT6B64) X(BF16, NONE, NVFP4B16) \
    X(FP8B128, NONE, FP8B128H) X(FP8B128, NONE, INT6B64) X(FP8B128, NONE, NVFP4B16)               \
    X(FP8B128, FP8B128, FP8B128) X(FP8B128H, FP8B128H, FP8B128H) X(INT6B64, INT6B64, INT6B64)     \
    X(NVFP4B16, NVFP4B16, NVFP4B16)                                                                \
    X(FP8B128, FP8B128H, FP8B128H) X(FP8B128, INT6B64, INT6B64) X(FP8B128, NVFP4B16, NVFP4B16)    \
    X(FP8B128, NONE, BF16) X(FP8B128H, NONE, BF16) X(INT6B64, NONE, BF16) X(NVFP4B16, NONE, BF16) \
    X(FP8B128, FP8B128, BF16) X(FP8B128H, FP8B128H, BF16) X(INT6B64, INT6B64, BF16)               \
    X(NVFP4B16, NVFP4B16, BF16) X(FP8B128, FP8B128H, BF16) X(FP8B128, INT6B64, BF16)              \
    X(FP8B128, NVFP4B16, BF16)

RowopFn pick_rowop(int fa, int fb, int fo) {
#define X(A, B, O) if (fa == (A) && fb == (B) && fo == (O)) return &launch_rowop<A, B, O>;
    PCV2_ROWOPS(X)
#undef X
    return nullptr;
}

using CombineFn = cudaError_t (*)(const uint8_t*, const uint8_t*, const void*, const void*, const int32_t*,
                                  const float*, __nv_bfloat16*, uint8_t*, int64_t, int, int, int, int, float,
                                  Outliers, int, cudaStream_t);

template <int FA, int FB, typename ScaleT, int FO>
cudaError_t launch_combine(const uint8_t* a, const uint8_t* b, const void* es, const void* ss, const int32_t* ids,
                           const float* w, __nv_bfloat16* ob, uint8_t* op, int64_t os, int rows, int valid_rows,
                           int top_k, int h, float eps, Outliers ol, int max_ctas, cudaStream_t stream) {
    final_combine_kernel<FA, FB, ScaleT, FO><<<grid_for(rows, max_ctas), THREADS, 0, stream>>>(
        a, b, static_cast<const ScaleT*>(es), static_cast<const ScaleT*>(ss), ids, w, ob, op, os,
        rows, valid_rows, top_k, h, eps, ol);
    return cudaGetLastError();
}

#define PCV2_COMBINE_FO(FB, T)                                                                   \
    if (fo == NONE) return &launch_combine<FP8B128, FB, T, NONE>;                              \
    if (fo == FP8B128) return &launch_combine<FP8B128, FB, T, FP8B128>;                        \
    if (fo == FP8B128H) return &launch_combine<FP8B128, FB, T, FP8B128H>;                      \
    return nullptr;

template <typename T>
CombineFn pick_combine_t(int fb, int fo) {
    switch (fb) {
        case FP8B128: { PCV2_COMBINE_FO(FP8B128, T) }
        case FP8B128H: { PCV2_COMBINE_FO(FP8B128H, T) }
        case INT6B64: { PCV2_COMBINE_FO(INT6B64, T) }
        case NVFP4B16: { PCV2_COMBINE_FO(NVFP4B16, T) }
        default: return nullptr;
    }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

const char* check_common(int hidden, const Outliers& ol) {
    if (hidden <= 0 || hidden % 1024 != 0 || hidden > MAX_HIDDEN)
        return "prefill_comm_v2 needs hidden % 1024 == 0 and hidden <= 8192";
    if (ol.n < 0 || ol.n > MAX_OUTLIERS) return "at most 8 outlier channels";
    for (int k = 0; k < ol.n; ++k) {
        if (ol.ch[k] < 0 || ol.ch[k] >= hidden) return "outlier channel out of range";
        for (int j = 0; j < k; ++j) if (ol.ch[j] == ol.ch[k]) return "duplicate outlier channel";
    }
    return nullptr;
}

}  // namespace

extern "C" int64_t pcv2_row_bytes(int fmt, int hidden, int n_outliers) { return row_bytes(fmt, hidden, n_outliers); }

extern "C" const char* pcv2_rowop(
    int fa, int fb, int fo, const void* a, int64_t a_stride, const void* b, int64_t b_stride,
    void* out, int64_t out_stride, int rows, int hidden, Outliers ol, int max_ctas, cudaStream_t stream
) {
    if (rows <= 0) return nullptr;
    if (const char* e = check_common(hidden, ol)) return e;
    const RowopFn fn = pick_rowop(fa, fb, fo);
    if (fn == nullptr) return "unsupported prefill_comm_v2 format combination";
    if (!aligned16(a) || !aligned16(out) || a_stride % 16 || out_stride % 16 || (fb != NONE && (!aligned16(b) || b_stride % 16)))
        return "prefill_comm_v2 rows must be 16-byte aligned";
    if (a_stride < row_bytes(fa, hidden, ol.n) || out_stride < row_bytes(fo, hidden, ol.n) ||
        (fb != NONE && (b == nullptr || b_stride < row_bytes(fb, hidden, ol.n))))
        return "prefill_comm_v2 row stride smaller than the format's row bytes";
    if (a == out && (fa != fo || a_stride != out_stride)) return "in-place rowop needs fa == fo and equal strides";
    const cudaError_t err = fn(static_cast<const uint8_t*>(a), a_stride, static_cast<const uint8_t*>(b), b_stride,
                               static_cast<uint8_t*>(out), out_stride, rows, hidden, ol, max_ctas, stream);
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" const char* pcv2_final_combine(
    int fa, int fb, int fo, int scale_bf16,
    const void* a_pack, const void* b_pack, const void* expert_scale, const void* shared_scale,
    const int32_t* topk_ids, const float* topk_weights, void* out_bf16, void* out_pack, int64_t out_stride,
    int rows, int valid_rows, int top_k, int hidden, float eps, Outliers ol, int max_ctas, cudaStream_t stream
) {
    if (rows <= 0) return nullptr;
    if (const char* e = check_common(hidden, ol)) return e;
    if (fa != FP8B128) return "final_combine reads the v1 FP8 local pack (fa must be fp8b128)";
    if (out_bf16 == nullptr && out_pack == nullptr) return "final_combine needs out_bf16 and/or out_pack";
    if ((out_pack == nullptr) != (fo == NONE)) return "out_pack and fo must be given together";
    const CombineFn fn = scale_bf16 ? pick_combine_t<__nv_bfloat16>(fb, fo) : pick_combine_t<float>(fb, fo);
    if (fn == nullptr) return "unsupported final_combine format combination (fo: none, fp8b128, fp8b128h)";
    if (!aligned16(a_pack) || !aligned16(b_pack) || !aligned16(expert_scale) || !aligned16(shared_scale) ||
        !aligned16(out_bf16) || !aligned16(out_pack) || out_stride % 16)
        return "final_combine buffers must be 16-byte aligned";
    if (fo != NONE && out_stride < row_bytes(fo, hidden, ol.n)) return "out_pack stride smaller than its row bytes";
    const cudaError_t err = fn(static_cast<const uint8_t*>(a_pack), static_cast<const uint8_t*>(b_pack), expert_scale,
                               shared_scale, topk_ids, topk_weights, static_cast<__nv_bfloat16*>(out_bf16),
                               static_cast<uint8_t*>(out_pack), out_stride, rows, valid_rows, top_k, hidden, eps, ol,
                               max_ctas, stream);
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
