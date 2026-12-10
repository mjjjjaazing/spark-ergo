// Prefill comm v3 kernels for TP4 Ergo on GB10 (sm_121a). Standalone: CUDA headers only. v2
// (prefill_comm_kernels.cu) is untouched; v3 adds, on top of every v2 format and op:
//   * NVFP4B16E8 (format 4): the MoE down-epilogue format of grouped_prefill_fp8_v3.cu (out_fmt 4), bit-exact, so the
//     ring adds the epilogue's bytes in place (no transcode, no stage buffers).
//   * NVFP4B32 (format 5): one FP16 scale per 32, no row scale (the brief's candidate; less accurate than NVFP4B16E8,
//     kept for A/B).
//   * pack_scaled_bf16: out = wire(bf16_in[r, c] * x_scale[r] * w_scale[c]) for cuBLASLt scale-1 FP8 GEMM outputs.
//   * Call-free FP16-scale encoders: division by a constant is a Markstein FMA sequence and the reciprocal of an
//     FP16 value is MUFU.RCP + one Newton step, both bit-identical to div.rn / rcp.rn (verified exhaustively by
//     prefill_comm_v3.check_div_markstein / check_rcp_f16). No slow-path CALL, so no ABI register saves (the 8-16 B
//     ptxas "spills" of the v2 FP8B128H / INT6B64 adds).
//   * Row kernel without a row scale processes one 16-element group at a time from prefetched raw bytes: the
//     decoded floats of only one group are live (v2 kept the whole row in registers).
//   * -DSPARK_ERGO_HW_E2M1=1 (M26): E2M1 encode / decode in hardware (cvt .e2m1x2, e2m1_hw.cuh) instead of the
//     threshold / select chains, with the same bytes and values (-0 cleared on encode).
//
//   nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared -Xptxas=-v \
//        -DSPARK_ERGO_HW_E2M1=1 -o /tmp/libprefill_comm_v3.so spark_ergo/csrc/prefill_comm_kernels_v3.cu
//
// Wire layouts (h = hidden, h % 1024 == 0 keeps every row a 16-byte multiple):
//   FP8B128   [h E4M3][h/128 FP32 scales]                       (v1, grouped_prefill_fp8.cu)
//   FP8B128H  [h E4M3][h/128 FP16 scales]
//   INT6B64   [h/2 low nibbles][h/4 high 2-bit pairs][h/64 FP16 scales], code = q + 32, q in [-31, 31]
//   NVFP4B16  [h/2 E2M1 nibbles][h/16 UE4M3 scales][FP32 row scale, 12 zero bytes]
//   NVFP4B16E8 [h/2 E2M1][h/16 UE4M3][h/128 UE8M0 E, G = 2^(E-127)][zero pad to 16 B]  4672 B @ 8192 (4704 B + side band)
//   NVFP4B32  [h/2 E2M1 nibbles][h/32 FP16 scales]               4608 B @ 8192, 4640 B with the side band
//   + [8 x FP32 outlier side band] on non-v1 formats when Outliers.n > 0.
//
// NVFP4B32 contract (what a GEMM epilogue writes to feed the ring directly), per row of h values v:
//   1. side band (n > 0): side[k] = v[ch[k]] (FP32), then v[ch[k]] = 0; side[k] = 0 for n <= k < 8.
//   2. per 32-block b: amax = max |v|; s = fp16_rn(min(amax > 1e-12f ? fp32(amax / 6) : 1, 65504)), s == 0 -> 1.
//   3. code(x) = E2M1 round-to-nearest-even of fp32(x * fp32(1 / s)), saturating at 6; -0 is never produced.
//   4. element e's nibble is at byte e / 2 (low nibble for even e); scale b is at byte h / 2 + 2 b (little endian).
// NVFP4B16E8 follows grouped_prefill_fp8_v3.cu's header (store_nvfp4b16e8_warp) exactly.
// Every rounding step matches prefill_comm_v3.ref_encode_row / ref_decode_row bit for bit.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "e2m1_hw.cuh"

constexpr int MAX_OUTLIERS = 8;

// C-ABI structs stay outside the anonymous namespace so the extern "C" entry points keep external linkage.
struct Outliers {
    int n;
    int ch[MAX_OUTLIERS];
};

// CTAs of 256 threads per SM the row kernel's register budget must allow (calibration knob: rebuild with
// -DPCV3_ROWOP_MIN_BLOCKS=1 if ptxas ever reports a spill at 2, or 3 to test more occupancy).
#ifndef PCV3_ROWOP_MIN_BLOCKS
#define PCV3_ROWOP_MIN_BLOCKS 2
#endif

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
constexpr float E2M1_MAX = 6.0f;
// fp32(1 / d), spelled exactly (the unit tests compare each literal with the Python reference).
constexpr float RCP_240 = 0x1.111112p-8f;
constexpr float RCP_31 = 0x1.08421p-5f;
constexpr float RCP_6 = 0x1.555556p-3f;
constexpr float RCP_2688 = 0x1.861862p-12f;

enum : int {
    FP8B128 = 0, FP8B128H = 1, INT6B64 = 2, NVFP4B16 = 3, NVFP4B16E8 = 4, NVFP4B32 = 5, BF16 = 8, BF16S = 9, NONE = -1
};

__host__ __device__ constexpr bool has_sideband(int fmt, int n) {
    return n > 0 && (fmt == FP8B128H || fmt == INT6B64 || fmt == NVFP4B16 || fmt == NVFP4B16E8 || fmt == NVFP4B32);
}

__host__ __device__ inline int64_t base_bytes(int fmt, int h) {
    switch (fmt) {
        case FP8B128: return int64_t(h) + (h / 128) * 4;
        case FP8B128H: return int64_t(h) + (h / 128) * 2;
        case INT6B64: return int64_t(h / 2) + h / 4 + (h / 64) * 2;
        case NVFP4B16: return int64_t(h / 2) + h / 16 + 16;
        case NVFP4B16E8: return (int64_t(h / 2) + h / 16 + h / 128 + 15) / 16 * 16;
        case NVFP4B32: return int64_t(h / 2) + (h / 32) * 2;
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

#if !SPARK_ERGO_HW_E2M1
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
#endif

// v[j] = fp32(e2m1(code j) * s) for the 16 codes of one group (element j in nibble j of c.x, then c.y).
__device__ __forceinline__ void e2m1_decode16(uint2 c, float s, float (&v)[GROUP]) {
#if SPARK_ERGO_HW_E2M1
    e2m1_unpack8_hw(c.x, v);
    e2m1_unpack8_hw(c.y, v + 8);
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) v[j] = __fmul_rn(v[j], s);
#else
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) v[j] = __fmul_rn(e2m1_decode(((j < 8 ? c.x : c.y) >> (4 * (j & 7))) & 0xfu), s);
#endif
}

// The 16 codes of e2m1(fp32(v[j] * inv)), element j in nibble j of .x, then .y.
__device__ __forceinline__ uint2 e2m1_encode16(const float (&v)[GROUP], float inv) {
    float q[GROUP];
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) q[j] = __fmul_rn(v[j], inv);
#if SPARK_ERGO_HW_E2M1
    return make_uint2(e2m1_pack8_hw(q), e2m1_pack8_hw(q + 8));
#else
    uint32_t c0 = 0, c1 = 0;
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) {
        const uint32_t code = e2m1_encode(q[j]);
        if (j < 8) c0 |= code << (4 * j);
        else c1 |= code << (4 * (j - 8));
    }
    return make_uint2(c0, c1);
#endif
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

// a / d correctly rounded (== __fdiv_rn) for a in the FP32 normal range, rcp_d = fp32(1 / d): Markstein's
// q0 = a * rcp_d, r = a - d * q0 (exact), q = q0 + r * rcp_d. Verified for every FP32 mantissa and d's odd part in
// {1, 3, 5, 7, 15, 21, 31} (d = 6, 31, 240, 2688 and hidden = 1024 .. 8192).
__device__ __forceinline__ float div_markstein(float a, float d, float rcp_d) {
    const float q0 = __fmul_rn(a, rcp_d);
    const float q = __fmaf_rn(__fmaf_rn(-d, q0, a), rcp_d, q0);
    return isinf(q0) ? q0 : q;
}

// 1 / s correctly rounded (== __frcp_rn) for s holding an FP16 value (<= 11 significant bits, [2^-24, 65504]):
// MUFU.RCP (<= 1 ulp) + one Newton-Markstein step. Verified for every FP16 mantissa and every start within 1 ulp; it
// can miss only for 24-bit all-ones mantissas, which FP16 values never have (FP32 scales keep __frcp_rn).
__device__ __forceinline__ float rcp_f16val(float s) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(s));
    return __fmaf_rn(__fmaf_rn(-s, y, 1.0f), y, y);
}

// rcp_f16val for any s with <= 11 significant bits, FP32 subnormals included: a subnormal s is scaled by 2^64 into
// the normal range; rescaling the result by 2^64 is exact, or overflows to inf exactly where __frcp_rn does.
__device__ __forceinline__ float rcp_short(float s) {
    if (s >= 0x1p-126f) return rcp_f16val(s);
    return __fmul_rn(rcp_f16val(__fmul_rn(s, 0x1p64f)), 0x1p64f);
}

// ---------------------------------------------------------------------------------- format traits
// load(row, h, g) -> Raw: the packed bytes (+ scale) of elements [16 g, 16 g + 16).
// decode(raw, rs, v): Raw -> FP32 (rs = row scale, NVFP4B16 only).
// encode(row, h, g, rs, v, valid): called by every thread of the CTA (shuffles inside); stores only if valid.

template <int F> struct Fmt;

template <> struct Fmt<BF16> {
    static constexpr bool ROW_SCALE = false;
    struct Raw { uint4 lo, hi; };
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static Raw load(const uint8_t* row, int, int g) {
        const uint4* p = reinterpret_cast<const uint4*>(row + 32 * int64_t(g));
        return {p[0], p[1]};
    }
    __device__ static void decode(const Raw& r, float, float (&v)[GROUP]) {
        bf16x8_to_float(r.lo, v);
        bf16x8_to_float(r.hi, v + 8);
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
template <> struct Fmt<BF16S> : Fmt<BF16> {};  // x_scale / w_scale are applied by the row kernel

template <bool HALF> struct FmtFp8 {
    static constexpr bool ROW_SCALE = false;
    struct Raw { uint4 q; float sc; };
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static Raw load(const uint8_t* row, int h, int g) {
        const int blk = g >> 3;
        const float sc = HALF ? __half2float(*reinterpret_cast<const __half*>(row + h + 2 * blk))
                              : *reinterpret_cast<const float*>(row + h + 4 * blk);
        return {*reinterpret_cast<const uint4*>(row + 16 * int64_t(g)), sc};
    }
    __device__ static void decode(const Raw& r, float, float (&v)[GROUP]) {
        const uint32_t w[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = e4m3x4_to_float4(w[i]);
            v[4 * i + 0] = __fmul_rn(f.x, r.sc);
            v[4 * i + 1] = __fmul_rn(f.y, r.sc);
            v[4 * i + 2] = __fmul_rn(f.z, r.sc);
            v[4 * i + 3] = __fmul_rn(f.w, r.sc);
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
        float sc = amax > 1e-12f ? div_markstein(amax, FP8_AMAX_DIV, RCP_240) : 1.0f;
        __half hs = __ushort_as_half(0);
        float inv;
        if constexpr (HALF) {
            sc = half_scale(sc, hs);
            inv = rcp_f16val(sc);
        } else {
            inv = __frcp_rn(sc);  // any FP32 mantissa: IEEE reciprocal (the v1 epilogue's math)
        }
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
    struct Raw { uint2 lo; uint32_t hi; float sc; };
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static Raw load(const uint8_t* row, int h, int g) {
        return {*reinterpret_cast<const uint2*>(row + 8 * int64_t(g)),
                *reinterpret_cast<const uint32_t*>(row + h / 2 + 4 * int64_t(g)),
                __half2float(*reinterpret_cast<const __half*>(row + h / 2 + h / 4 + 2 * (g >> 2)))};
    }
    __device__ static void decode(const Raw& r, float, float (&v)[GROUP]) {
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            const uint32_t nib = ((j < 8 ? r.lo.x : r.lo.y) >> (4 * (j & 7))) & 0xfu;
            const uint32_t u = nib | (((r.hi >> (2 * j)) & 3u) << 4);
            v[j] = __fmul_rn(float(int(u) - 32), r.sc);
        }
    }
    __device__ static void encode(uint8_t* row, int h, int g, float, const float (&v)[GROUP], bool valid) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) amax = fmaxf(amax, fabsf(v[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));  // 4 lanes hold one 64-block
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        __half hs;
        const float sc = half_scale(amax > 1e-12f ? div_markstein(amax, INT6_QMAX, RCP_31) : 1.0f, hs);
        const float inv = rcp_f16val(sc);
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
    struct Raw { uint2 c; uint32_t sb; };
    __device__ static float row_scale(const uint8_t* row, int h) {
        return *reinterpret_cast<const float*>(row + h / 2 + h / 16);
    }
    __device__ static Raw load(const uint8_t* row, int h, int g) {
        return {*reinterpret_cast<const uint2*>(row + 8 * int64_t(g)), row[h / 2 + g]};
    }
    __device__ static void decode(const Raw& r, float rs, float (&v)[GROUP]) {
        e2m1_decode16(r.c, __fmul_rn(e4m3_to_f32(r.sb), rs), v);
    }
    // Variable divisor and an arbitrary-mantissa reciprocal: IEEE div / rcp (NVFP4B32 is the call-free 4-bit wire).
    __device__ static void encode(uint8_t* row, int h, int g, float rs, const float (&v)[GROUP], bool valid) {
        if (!valid) return;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) amax = fmaxf(amax, fabsf(v[j]));
        const uint32_t sb = f32_to_e4m3(__fdiv_rn(amax, __fmul_rn(rs, 6.0f)));
        const float eff = __fmul_rn(e4m3_to_f32(sb), rs);
        const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
        *reinterpret_cast<uint2*>(row + 8 * int64_t(g)) = e2m1_encode16(v, inv);
        row[h / 2 + g] = uint8_t(sb);
    }
};

// grouped_prefill_fp8_v3.cu's down-epilogue format: per 128-group G = 2^(E - 127) with
// E = max(exponent_bits(r) + (mantissa_bits(r) != 0), 1), r = fp32(gmax128 / 2688) (so G >= r);
// sb = e4m3_rn_satfinite(fp32(amax16 / fp32(6 G))); eff = e4m3(sb) * G; code = e2m1_rne(fp32(x * fp32(1 / eff))).
// Divisions are Markstein (2688 and 6 G = 3 * 2^k: verified odd parts), 1 / eff has <= 4 significant bits.
// ponytail: bit-exact vs __fdiv_rn when gmax == 0 or gmax >= 2^-64 (Markstein residuals stay exact). A group with
// 0 < gmax < 2^-64 may differ by one E4M3 / E2M1 step; scale it by 2^64 first if such activations ever appear.
template <> struct Fmt<NVFP4B16E8> {
    static constexpr bool ROW_SCALE = false;
    struct Raw { uint2 c; float eff; };
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static Raw load(const uint8_t* row, int h, int g) {
        const uint32_t e = row[h / 2 + h / 16 + (g >> 3)];
        const float gs = e ? __uint_as_float(e << 23) : 0x1p-127f;  // 2^(E - 127), E = 0 included
        return {*reinterpret_cast<const uint2*>(row + 8 * int64_t(g)), __fmul_rn(e4m3_to_f32(row[h / 2 + g]), gs)};
    }
    __device__ static void decode(const Raw& r, float, float (&v)[GROUP]) {
        e2m1_decode16(r.c, r.eff, v);
    }
    __device__ static void encode(uint8_t* row, int h, int g, float, const float (&v)[GROUP], bool valid) {
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) bmax = fmaxf(bmax, fabsf(v[j]));
        float gmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));  // 8 lanes hold one 128-group
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
        if (!valid) return;
        const uint32_t r = __float_as_uint(div_markstein(gmax, NVFP4_ROW_DIV, RCP_2688));
        const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
        const float gs = __uint_as_float(e << 23);
        const float rcp_6g = __fmul_rn(RCP_6, __uint_as_float((254u - e) << 23));  // fp32(1 / (6 G)), exact scaling
        const uint32_t sb = f32_to_e4m3(div_markstein(bmax, __fmul_rn(gs, 6.0f), rcp_6g));
        const float eff = __fmul_rn(e4m3_to_f32(sb), gs);
        const float inv = eff > 0.0f ? rcp_short(eff) : 0.0f;
        *reinterpret_cast<uint2*>(row + 8 * int64_t(g)) = e2m1_encode16(v, inv);
        row[h / 2 + g] = uint8_t(sb);
        if ((g & 7) == 0) row[h / 2 + h / 16 + (g >> 3)] = uint8_t(e);
        if (g == 0)  // pad bytes (h % 2048 != 0) are never read; zero them so rows are deterministic
            for (int64_t p = h / 2 + h / 16 + h / 128; p < base_bytes(NVFP4B16E8, h); ++p) row[p] = 0;
    }
};

template <> struct Fmt<NVFP4B32> {
    static constexpr bool ROW_SCALE = false;
    struct Raw { uint2 c; float sc; };
    __device__ static float row_scale(const uint8_t*, int) { return 1.0f; }
    __device__ static Raw load(const uint8_t* row, int h, int g) {
        return {*reinterpret_cast<const uint2*>(row + 8 * int64_t(g)),
                __half2float(*reinterpret_cast<const __half*>(row + h / 2 + 2 * (g >> 1)))};
    }
    __device__ static void decode(const Raw& r, float, float (&v)[GROUP]) {
        e2m1_decode16(r.c, r.sc, v);
    }
    __device__ static void encode(uint8_t* row, int h, int g, float, const float (&v)[GROUP], bool valid) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) amax = fmaxf(amax, fabsf(v[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));  // 2 lanes hold one 32-block
        __half hs;
        const float sc = half_scale(amax > 1e-12f ? div_markstein(amax, E2M1_MAX, RCP_6) : 1.0f, hs);
        const float inv = rcp_f16val(sc);
        if (!valid) return;
        *reinterpret_cast<uint2*>(row + 8 * int64_t(g)) = e2m1_encode16(v, inv);
        if ((g & 1) == 0) *reinterpret_cast<__half*>(row + h / 2 + 2 * (g >> 1)) = hs;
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

// Bit k set when outlier channel k lies in group g. Row-independent: computed once per CTA, so the per-row path
// tests one register. Static indices only (ol.ch[k] stays in the parameter bank, no local copy).
__device__ __forceinline__ uint32_t own_mask(const Outliers& ol, int g) {
    uint32_t m = 0;
    #pragma unroll
    for (int k = 0; k < MAX_OUTLIERS; ++k)
        if (k < ol.n && unsigned(ol.ch[k] - g * GROUP) < unsigned(GROUP)) m |= 1u << k;
    return m;
}

// v[ch[k] - 16 g] = side[k] for the outlier channels of this group (rare branch).
template <int F>
__device__ __forceinline__ void sideband_in(const uint8_t* row, int h, int g, uint32_t own, const Outliers& ol,
                                            float (&v)[GROUP]) {
    if (!has_sideband(F, ol.n) || own == 0u) return;
    const float* side = reinterpret_cast<const float*>(row + base_bytes(F, h));
    #pragma unroll
    for (int k = 0; k < MAX_OUTLIERS; ++k) {
        if (own & (1u << k)) {
            const int d = ol.ch[k] - g * GROUP;
            const float s = side[k];
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) if (j == d) v[j] = s;
        }
    }
}

// side[k] = v[ch[k] - 16 g], then that value leaves the block amax (v = 0). Only the owner thread reads or writes
// side[k], so in-place rows are safe.
template <int F>
__device__ __forceinline__ void sideband_out(uint8_t* row, int h, int g, uint32_t own, const Outliers& ol,
                                             float (&v)[GROUP]) {
    if (!has_sideband(F, ol.n) || own == 0u) return;
    float* side = reinterpret_cast<float*>(row + base_bytes(F, h));
    #pragma unroll
    for (int k = 0; k < MAX_OUTLIERS; ++k) {
        if (own & (1u << k)) {
            const int d = ol.ch[k] - g * GROUP;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) {
                if (j == d) {
                    s = v[j];
                    v[j] = 0.0f;
                }
            }
            side[k] = s;
        }
    }
}

template <int F>
__device__ __forceinline__ void sideband_zero_tail(uint8_t* row, int h, const Outliers& ol) {
    if (!has_sideband(F, ol.n) || threadIdx.x != 0) return;
    float* side = reinterpret_cast<float*>(row + base_bytes(F, h));
    for (int k = ol.n; k < MAX_OUTLIERS; ++k) side[k] = 0.0f;  // never read back: no in-place hazard
}

template <int F>
__device__ __forceinline__ void load_group(const uint8_t* row, int h, int g, float rs, uint32_t own, const Outliers& ol,
                                           float (&v)[GROUP]) {
    Fmt<F>::decode(Fmt<F>::load(row, h, g), rs, v);
    sideband_in<F>(row, h, g, own, ol, v);
}

// v -> row in format F, whole row in registers (row-scale formats, and the final combine). Every thread calls it.
template <int F>
__device__ __forceinline__ void store_row(uint8_t* row, int h, int G, const uint32_t (&own)[MAX_GPT],
                                          const Outliers& ol, float (&v)[MAX_GPT][GROUP], float* red) {
    #pragma unroll
    for (int i = 0; i < MAX_GPT; ++i) sideband_out<F>(row, h, threadIdx.x + i * THREADS, own[i], ol, v[i]);
    sideband_zero_tail<F>(row, h, ol);
    float rs = 1.0f;
    if constexpr (Fmt<F>::ROW_SCALE) {
        float m = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_GPT; ++i)
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) m = fmaxf(m, fabsf(v[i][j]));
        m = block_max(m, red);
        rs = m > 1e-30f ? div_markstein(m, NVFP4_ROW_DIV, RCP_2688) : 1.0f;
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

template <int FA, int FB>
struct RowIn {
    using RawA = typename Fmt<FA>::Raw;
    using RawB = typename Fmt<(FB == NONE ? FA : FB)>::Raw;
};

// v = dec_FA(raw a) (* x_scale[r] * w_scale[16 g ..] for BF16S) (+ dec_FB(raw b)), side bands restored.
template <int FA, int FB>
__device__ __forceinline__ void decode_sum(const typename RowIn<FA, FB>::RawA& ra, const typename RowIn<FA, FB>::RawB& rb,
                                           const uint8_t* ar, const uint8_t* br, int h, int g, float rs_a, float rs_b,
                                           uint32_t own, const Outliers& ol, float xr, const float* __restrict__ wsc,
                                           int ws_step, float (&v)[GROUP]) {
    Fmt<FA>::decode(ra, rs_a, v);
    if constexpr (FA == BF16S) {
        float w[GROUP];
        if (ws_step) {
            const float4* q = reinterpret_cast<const float4*>(wsc + int64_t(g) * GROUP);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 f = q[i];
                w[4 * i] = f.x;
                w[4 * i + 1] = f.y;
                w[4 * i + 2] = f.z;
                w[4 * i + 3] = f.w;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) w[j] = wsc[0];
        }
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], xr), w[j]);
    } else {
        sideband_in<FA>(ar, h, g, own, ol, v);
    }
    if constexpr (FB != NONE) {
        float t[GROUP];
        Fmt<FB>::decode(rb, rs_b, t);
        sideband_in<FB>(br, h, g, own, ol, t);
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) v[j] = __fadd_rn(v[j], t[j]);
    }
}

// out[r] = FO(dec_FA(a[r]) (+ dec_FB(b[r]))); FA == BF16S multiplies by x_scale[r] * w_scale[c] first. `out` may
// alias `a` (in-place add, FA == FO). Every thread reads all raw bytes of its groups first; a block scale is shared
// only by lanes of one warp working on the same group index, and its writer stores after the amax shuffle, which
// needs every lane's loaded values. The side band is read and written by its owner thread only.
template <int FA, int FB, int FO>
__global__ __launch_bounds__(THREADS, PCV3_ROWOP_MIN_BLOCKS) void rowop_kernel(
    const uint8_t* a, int64_t a_stride, const uint8_t* __restrict__ b, int64_t b_stride,
    uint8_t* out, int64_t out_stride, int rows, int h, Outliers ol,
    const float* __restrict__ x_scale, int xs_step, const float* __restrict__ w_scale, int ws_step
) {
    __shared__ float red[WARPS];
    const int G = h / GROUP;
    uint32_t own[MAX_GPT];
    #pragma unroll
    for (int i = 0; i < MAX_GPT; ++i) own[i] = own_mask(ol, threadIdx.x + i * THREADS);
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint8_t* ar = a + int64_t(r) * a_stride;
        const uint8_t* br = FB != NONE ? b + int64_t(r) * b_stride : nullptr;
        uint8_t* orow = out + int64_t(r) * out_stride;
        const float rs_a = Fmt<FA>::row_scale(ar, h);
        float rs_b = 1.0f;
        if constexpr (FB != NONE) rs_b = Fmt<FB>::row_scale(br, h);
        float xr = 1.0f;
        if constexpr (FA == BF16S) xr = x_scale[int64_t(r) * xs_step];
        typename RowIn<FA, FB>::RawA ra[MAX_GPT];
        typename RowIn<FA, FB>::RawB rb[MAX_GPT];
        #pragma unroll
        for (int i = 0; i < MAX_GPT; ++i) {
            const int g = threadIdx.x + i * THREADS;
            if (g < G) {
                ra[i] = Fmt<FA>::load(ar, h, g);
                if constexpr (FB != NONE) rb[i] = Fmt<FB>::load(br, h, g);
            }
        }
        if constexpr (Fmt<FO>::ROW_SCALE) {
            float v[MAX_GPT][GROUP];
            #pragma unroll
            for (int i = 0; i < MAX_GPT; ++i) {
                const int g = threadIdx.x + i * THREADS;
                if (g < G) decode_sum<FA, FB>(ra[i], rb[i], ar, br, h, g, rs_a, rs_b, own[i], ol, xr, w_scale, ws_step, v[i]);
                else {
                    #pragma unroll
                    for (int j = 0; j < GROUP; ++j) v[i][j] = 0.0f;
                }
            }
            store_row<FO>(orow, h, G, own, ol, v, red);
        } else {
            #pragma unroll
            for (int i = 0; i < MAX_GPT; ++i) {
                const int g = threadIdx.x + i * THREADS;
                float v[GROUP];
                if (g < G) {
                    decode_sum<FA, FB>(ra[i], rb[i], ar, br, h, g, rs_a, rs_b, own[i], ol, xr, w_scale, ws_step, v);
                    sideband_out<FO>(orow, h, g, own[i], ol, v);
                } else {
                    #pragma unroll
                    for (int j = 0; j < GROUP; ++j) v[j] = 0.0f;
                }
                Fmt<FO>::encode(orow, h, g, 1.0f, v, g < G);
            }
            sideband_zero_tail<FO>(orow, h, ol);
        }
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
__device__ __forceinline__ float slot_sum_sq(const uint8_t* ar, const uint8_t* br, int h, int G,
                                             const uint32_t (&own)[MAX_GPT], const Outliers& ol,
                                             float (&v)[MAX_GPT][GROUP], float* red) {
    const float rs_a = Fmt<FA>::row_scale(ar, h);
    const float rs_b = Fmt<FB>::row_scale(br, h);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_GPT; ++i) {
        const int g = threadIdx.x + i * THREADS;
        if (g < G) {
            float t[GROUP];
            load_group<FA>(ar, h, g, rs_a, own[i], ol, v[i]);
            load_group<FB>(br, h, g, rs_b, own[i], ol, t);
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

// Final ring hop fused with Ergo's expert + shared output RMSNorm combine (v2 math; ss / h is now the call-free
// Markstein division, bit-identical to v2's __fdiv_rn):
//   routed = bf16(sum_s w_s * bf16(v_s * rsqrt(mean(v_s^2) + eps) * expert_scale[eid_s]))   s = 1..top_k
//   out    = bf16(routed + bf16(v_0 * rsqrt(mean(v_0^2) + eps) * shared_scale))
// v_s = dec_FA(a[r, s]) + dec_FB(b[r, s]). Rows >= valid_rows are 0. out_bf16 and/or out_pack (FO) are written.
template <int FA, int FB, typename ScaleT, int FO>
__global__ __launch_bounds__(THREADS, 2) void final_combine_kernel(
    const uint8_t* __restrict__ a_pack, const uint8_t* __restrict__ b_pack,
    const ScaleT* __restrict__ expert_scale, const ScaleT* __restrict__ shared_scale,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ out_pack, int64_t out_stride,
    int rows, int valid_rows, int top_k, int h, float inv_h, float eps, Outliers ol
) {
    __shared__ float red[2][WARPS];
    __shared__ float red_max[WARPS];
    const int G = h / GROUP;
    const int64_t rb_a = row_bytes(FA, h, ol.n);
    const int64_t rb_b = row_bytes(FB, h, ol.n);
    const float hf = float(h);
    uint32_t own[MAX_GPT];
    #pragma unroll
    for (int i = 0; i < MAX_GPT; ++i) own[i] = own_mask(ol, threadIdx.x + i * THREADS);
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
                const float ss = slot_sum_sq<FA, FB>(a_tok + s * rb_a, b_tok + s * rb_b, h, G, own, ol, v, red[parity]);
                parity ^= 1;
                const float inv_rms = rsqrtf(__fadd_rn(div_markstein(ss, hf, inv_h), eps));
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
            const float ss = slot_sum_sq<FA, FB>(a_tok, b_tok, h, G, own, ol, v, red[parity]);
            parity ^= 1;
            const float inv_rms = rsqrtf(__fadd_rn(div_markstein(ss, hf, inv_h), eps));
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
        if constexpr (FO != NONE) store_row<FO>(out_pack + int64_t(r) * out_stride, h, G, own, ol, acc, red_max);
    }
}

// ------------------------------------------------------------------------------------------- host

using RowopFn = cudaError_t (*)(const uint8_t*, int64_t, const uint8_t*, int64_t, uint8_t*, int64_t, int, int,
                                Outliers, const float*, int, const float*, int, int, cudaStream_t);

int grid_for(int rows, int max_ctas) { return max_ctas > 0 ? std::min(rows, max_ctas) : rows; }

template <int FA, int FB, int FO>
cudaError_t launch_rowop(const uint8_t* a, int64_t as, const uint8_t* b, int64_t bs, uint8_t* o, int64_t os,
                         int rows, int h, Outliers ol, const float* xs, int xs_step, const float* ws, int ws_step,
                         int max_ctas, cudaStream_t stream) {
    rowop_kernel<FA, FB, FO><<<grid_for(rows, max_ctas), THREADS, 0, stream>>>(
        a, as, b, bs, o, os, rows, h, ol, xs, xs_step, ws, ws_step);
    return cudaGetLastError();
}

// pack, scaled pack, transcode (v1 -> wire), add (in place / mixed v1 + wire), unpack (wire [+ wire] -> bf16).
#define PCV3_ROWOPS(X)                                                                                \
    X(BF16, NONE, FP8B128) X(BF16, NONE, FP8B128H) X(BF16, NONE, INT6B64) X(BF16, NONE, NVFP4B16)   \
    X(BF16, NONE, NVFP4B16E8) X(BF16, NONE, NVFP4B32)                                                \
    X(BF16S, NONE, FP8B128) X(BF16S, NONE, FP8B128H) X(BF16S, NONE, NVFP4B16E8)                     \
    X(BF16S, NONE, NVFP4B32)                                                                         \
    X(FP8B128, NONE, FP8B128H) X(FP8B128, NONE, INT6B64) X(FP8B128, NONE, NVFP4B16)                 \
    X(FP8B128, NONE, NVFP4B16E8) X(FP8B128, NONE, NVFP4B32)                                          \
    X(FP8B128, FP8B128, FP8B128) X(FP8B128H, FP8B128H, FP8B128H) X(INT6B64, INT6B64, INT6B64)       \
    X(NVFP4B16, NVFP4B16, NVFP4B16) X(NVFP4B16E8, NVFP4B16E8, NVFP4B16E8)                            \
    X(NVFP4B32, NVFP4B32, NVFP4B32)                                                                  \
    X(FP8B128, FP8B128H, FP8B128H) X(FP8B128, INT6B64, INT6B64) X(FP8B128, NVFP4B16, NVFP4B16)      \
    X(FP8B128, NVFP4B16E8, NVFP4B16E8) X(FP8B128, NVFP4B32, NVFP4B32)                                \
    X(FP8B128, NONE, BF16) X(FP8B128H, NONE, BF16) X(INT6B64, NONE, BF16) X(NVFP4B16, NONE, BF16)   \
    X(NVFP4B16E8, NONE, BF16) X(NVFP4B32, NONE, BF16)                                                \
    X(FP8B128, FP8B128, BF16) X(FP8B128H, FP8B128H, BF16) X(INT6B64, INT6B64, BF16)                 \
    X(NVFP4B16, NVFP4B16, BF16) X(NVFP4B16E8, NVFP4B16E8, BF16) X(NVFP4B32, NVFP4B32, BF16)          \
    X(FP8B128, FP8B128H, BF16) X(FP8B128, INT6B64, BF16) X(FP8B128, NVFP4B16, BF16)                 \
    X(FP8B128, NVFP4B16E8, BF16) X(FP8B128, NVFP4B32, BF16)

RowopFn pick_rowop(int fa, int fb, int fo) {
#define X(A, B, O) if (fa == (A) && fb == (B) && fo == (O)) return &launch_rowop<A, B, O>;
    PCV3_ROWOPS(X)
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
        rows, valid_rows, top_k, h, 1.0f / float(h), eps, ol);
    return cudaGetLastError();
}

#define PCV3_COMBINE_FO(FA, FB, T)                                                               \
    if (fo == NONE) return &launch_combine<FA, FB, T, NONE>;                                   \
    if (fo == FP8B128) return &launch_combine<FA, FB, T, FP8B128>;                             \
    if (fo == FP8B128H) return &launch_combine<FA, FB, T, FP8B128H>;                           \
    return nullptr;

// Local pack fa: v1 FP8 (MoE GEMM epilogue) with any ring wire, or a 4-bit local pack with the same (homogeneous) wire.
template <typename T>
CombineFn pick_combine_t(int fa, int fb, int fo) {
    if (fa == NVFP4B16E8 && fb == NVFP4B16E8) { PCV3_COMBINE_FO(NVFP4B16E8, NVFP4B16E8, T) }
    if (fa == NVFP4B32 && fb == NVFP4B32) { PCV3_COMBINE_FO(NVFP4B32, NVFP4B32, T) }
    if (fa != FP8B128) return nullptr;
    switch (fb) {
        case FP8B128: { PCV3_COMBINE_FO(FP8B128, FP8B128, T) }
        case FP8B128H: { PCV3_COMBINE_FO(FP8B128, FP8B128H, T) }
        case INT6B64: { PCV3_COMBINE_FO(FP8B128, INT6B64, T) }
        case NVFP4B16: { PCV3_COMBINE_FO(FP8B128, NVFP4B16, T) }
        case NVFP4B16E8: { PCV3_COMBINE_FO(FP8B128, NVFP4B16E8, T) }
        case NVFP4B32: { PCV3_COMBINE_FO(FP8B128, NVFP4B32, T) }
        default: return nullptr;
    }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// hidden / 1024 in 1..8 also keeps ss / hidden inside the exhaustively verified Markstein divisors.
const char* check_common(int hidden, const Outliers& ol) {
    if (hidden <= 0 || hidden % 1024 != 0 || hidden > MAX_HIDDEN)
        return "prefill_comm_v3 needs hidden % 1024 == 0 and hidden <= 8192";
    if (ol.n < 0 || ol.n > MAX_OUTLIERS) return "at most 8 outlier channels";
    for (int k = 0; k < ol.n; ++k) {
        if (ol.ch[k] < 0 || ol.ch[k] >= hidden) return "outlier channel out of range";
        for (int j = 0; j < k; ++j) if (ol.ch[j] == ol.ch[k]) return "duplicate outlier channel";
    }
    return nullptr;
}

const char* run_rowop(RowopFn fn, int fa, int fb, int fo, const void* a, int64_t a_stride, const void* b,
                      int64_t b_stride, void* out, int64_t out_stride, int rows, int hidden, Outliers ol,
                      const float* xs, int xs_step, const float* ws, int ws_step, int max_ctas, cudaStream_t stream) {
    if (!aligned16(a) || !aligned16(out) || a_stride % 16 || out_stride % 16 ||
        (fb != NONE && (!aligned16(b) || b_stride % 16)))
        return "prefill_comm_v3 rows must be 16-byte aligned";
    if (a_stride < row_bytes(fa == BF16S ? BF16 : fa, hidden, ol.n) || out_stride < row_bytes(fo, hidden, ol.n) ||
        (fb != NONE && (b == nullptr || b_stride < row_bytes(fb, hidden, ol.n))))
        return "prefill_comm_v3 row stride smaller than the format's row bytes";
    if (a == out && (fa != fo || a_stride != out_stride)) return "in-place rowop needs fa == fo and equal strides";
    const cudaError_t err = fn(static_cast<const uint8_t*>(a), a_stride, static_cast<const uint8_t*>(b), b_stride,
                               static_cast<uint8_t*>(out), out_stride, rows, hidden, ol, xs, xs_step, ws, ws_step,
                               max_ctas, stream);
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

}  // namespace

extern "C" int64_t pcv3_row_bytes(int fmt, int hidden, int n_outliers) { return row_bytes(fmt, hidden, n_outliers); }

extern "C" const char* pcv3_rowop(
    int fa, int fb, int fo, const void* a, int64_t a_stride, const void* b, int64_t b_stride,
    void* out, int64_t out_stride, int rows, int hidden, Outliers ol, int max_ctas, cudaStream_t stream
) {
    if (rows <= 0) return nullptr;
    if (const char* e = check_common(hidden, ol)) return e;
    if (fa == BF16S) return "scaled bf16 input goes through pcv3_pack_scaled_bf16";
    const RowopFn fn = pick_rowop(fa, fb, fo);
    if (fn == nullptr) return "unsupported prefill_comm_v3 format combination";
    return run_rowop(fn, fa, fb, fo, a, a_stride, b, b_stride, out, out_stride, rows, hidden, ol, nullptr, 0,
                     nullptr, 0, max_ctas, stream);
}

// out[r] = fo(bf16(in[r, c]) * x_scale[r * xs_step] * w_scale[c * ws_step]), FP32 products rounded left to right.
// Steps are 0 (broadcast one value) or 1. w_scale is 16-byte aligned when ws_step == 1.
extern "C" const char* pcv3_pack_scaled_bf16(
    int fo, const void* in, int64_t in_stride, const float* x_scale, int xs_step, const float* w_scale, int ws_step,
    void* out, int64_t out_stride, int rows, int hidden, Outliers ol, int max_ctas, cudaStream_t stream
) {
    if (rows <= 0) return nullptr;
    if (const char* e = check_common(hidden, ol)) return e;
    const RowopFn fn = pick_rowop(BF16S, NONE, fo);
    if (fn == nullptr) return "pack_scaled_bf16 writes fp8b128, fp8b128h, nvfp4b16e8 or nvfp4b32";
    if (x_scale == nullptr || w_scale == nullptr) return "pack_scaled_bf16 needs x_scale and w_scale";
    if ((xs_step != 0 && xs_step != 1) || (ws_step != 0 && ws_step != 1)) return "scale steps must be 0 or 1";
    if (ws_step && !aligned16(w_scale)) return "per-column w_scale must be 16-byte aligned";
    return run_rowop(fn, BF16S, NONE, fo, in, in_stride, nullptr, 0, out, out_stride, rows, hidden, ol, x_scale,
                     xs_step, w_scale, ws_step, max_ctas, stream);
}

extern "C" const char* pcv3_final_combine(
    int fa, int fb, int fo, int scale_bf16,
    const void* a_pack, const void* b_pack, const void* expert_scale, const void* shared_scale,
    const int32_t* topk_ids, const float* topk_weights, void* out_bf16, void* out_pack, int64_t out_stride,
    int rows, int valid_rows, int top_k, int hidden, float eps, Outliers ol, int max_ctas, cudaStream_t stream
) {
    if (rows <= 0) return nullptr;
    if (const char* e = check_common(hidden, ol)) return e;
    if (out_bf16 == nullptr && out_pack == nullptr) return "final_combine needs out_bf16 and/or out_pack";
    if ((out_pack == nullptr) != (fo == NONE)) return "out_pack and fo must be given together";
    const CombineFn fn = scale_bf16 ? pick_combine_t<__nv_bfloat16>(fa, fb, fo) : pick_combine_t<float>(fa, fb, fo);
    if (fn == nullptr)
        return "unsupported final_combine formats (fa fp8b128 + any wire, or nvfp4b16e8 / nvfp4b32 homogeneous; fo none/fp8b128/fp8b128h)";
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
