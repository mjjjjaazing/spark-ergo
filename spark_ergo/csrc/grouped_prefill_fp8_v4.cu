// SM121 FP8-MMA grouped EXL3 prefill, v4: grouped_prefill_fp8_v3.cu (left untouched for 0/1/0/1 A/B) with these
// changes. Every FP8-MMA variant is bit-exact against v3 (same per-element arithmetic in the same order; only which CTA
// computes a tile and when its loads are issued change). The FP4-MMA path is a new, lossy, opt-in build.
//
//   1. FLAG_DOWN_N256 / FLAG_DOWN_N512: one down CTA runs 2 / 4 consecutive 128-column tiles of its segment on one
//      continuous cp.async ring. Tile j + 1's first stages load while tile j runs its epilogue (own 16-row SMEM tile
//      past the row tables instead of the drained pipeline), and the row tables (rescale ratios, scatter rows) are built
//      once per CTA instead of once per tile: 2x / 4x fewer CTAs, pipeline fills and prologues. A stays streamed from
//      L2 per tile: a resident 128-row x K=1024 A tile is 128 KiB, past the 2-CTA/SM SMEM budget.
//   2. FLAG_INTERLEAVE_DQ: the next 32-deep B slice is decoded one trellis tile at a time between the first two
//      m-tiles' MMAs instead of as one burst ahead of the m-tile loop.
//   3. FLAG_FP4_UP / FLAG_FP4_DOWN (build with -DSPARK_ERGO_V4_ENABLE_FP4_MMA=1; the default build has no FP4 PTX):
//      mma.sync m16n8k64 kind::mxf4nvf4 block_scale scale_vec::4X (E2M1 x E2M1, one E4M3 scale per 16 K), 64 K per
//      MMA. NVFP4's two-level scaling: A carries an FP32 scale per row (up, from the rotation kernel's row amax) or
//      per 128 columns (down, from the up epilogue) that v3's row-scale / K-block rescale path applies, so its E4M3
//      block scales stay <= 448; B (decoded trellis, |w| < 8) needs none and is quantized per stage in registers.
//      kind::mxf4 (UE8M0 per 32) was dropped: its emulated FP4 x FP4 dot SNR is ~13-16 dB vs ~18 dB here.
//      Lossy: the bench reports SNR / rel L2 / cosine against v3's FP8-MMA output.
//   4. -DSPARK_ERGO_HW_E2M1=1 (M26): store_nvfp4b16e8_warp encodes E2M1 with cvt .e2m1x2 (e2m1_hw.cuh), same bytes.
//      v3 carries the same switch (the helper text stays shared); its Docker build stays software, the A/B baseline.
// LEAD2 (v3 FLAG_LEAD2) is the only K-loop order: the flag bit is accepted and ignored, like BLOCK_K64 in v3.
// Fixed: BLOCK_K 64 (3 stages; -DSPARK_ERGO_V4_STAGES=4 builds the 4-stage A/B), MAXM 128, codebook mcg, BLOCK_N 128.
// Out formats and the NVFP4B16E8 row layout: exactly v3's (see grouped_prefill_fp8_v3.cu).
//
// FP4 operand layout (one 64-K stage of a row = 32 bytes, 16 x 16-byte chunks per 512 K):
//   byte (p >> 4) * 16 + (p & 3) * 4 + ((p >> 3) & 1) * 2 + ((p >> 2) & 1) holds columns 2p (low nibble), 2p + 1 of the
//   stage (p = 0..31), so ldmatrix hands lane t slots 8t..8t+7 = the trellis K positions {2t, 2t+1, 2t+8, 2t+9} of
//   k16 groups 0, 1 (a0 / a1) and 2, 3 (a2 / a3): the same K permutation v3's FP8 A rows carry, at 64 K per MMA.
//   E4M3 scale j of a stage covers slots 16j..16j+15 = columns {0-3, 8-11, 16-19, 24-27} + 4 (j & 1) + 32 (j >> 1):
//   stored [rows][K / 16] at index 2 (c >> 5) + ((c >> 2) & 1) for column c, sb = RN_e4m3(amax / 6) (as NVFP4B16E8).
//   Workspace: FP4 A then its E4M3 scales fill the front of v3's FP8 regions (rot_fp8, act_fp8); the FP32 row / group
//   scales use v3's rot_scales / down_scales. Workspace size and offsets are v3's.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "e2m1_hw.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/hadamard_inner.cuh"

#ifndef SPARK_ERGO_V4_ENABLE_FP4_MMA
#define SPARK_ERGO_V4_ENABLE_FP4_MMA 0
#endif

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = 8;
constexpr int BLOCK_N = 128;
constexpr int BK = 64;
#ifndef SPARK_ERGO_V4_STAGES
#define SPARK_ERGO_V4_STAGES 3
#endif
constexpr int STAGES = SPARK_ERGO_V4_STAGES;
static_assert(STAGES == 3 || STAGES == 4, "BLOCK_K 64 ring: 3 or 4 stages");
constexpr int MAXM = 128;
constexpr int MAX_INTER = 4096;
constexpr int EPI_PAD = 8;
constexpr int EPI_LD = BLOCK_N + EPI_PAD;
constexpr int EPI_ROWS = 32;
constexpr int EPI_ROWS_NL = 16;  // N-loop epilogue tile rows (own SMEM, so 2 CTAs/SM still fit)
constexpr float HAD_SCALE = 0.088388347648f;
constexpr int MAX_CPW = 8;
constexpr int MAX_REG_HIDDEN = WARPS * MAX_CPW * 128; // 8192
constexpr int MAX_PREP_EXPERTS = THREADS;
constexpr int MAX_OUTLIERS = 8;
constexpr float NVFP4_GROUP_DIV = 2688.0f;
constexpr int FP4_SC_CHUNK = 512;  // K covered by one double-buffered scale chunk (32 E4M3 bytes per row)
constexpr float FP4_G_DIV = 2688.0f; // 6 x 448: FP32 row / group scale that puts the largest E4M3 block scale at 448

// spark_ergo_grouped_prefill_fp8_tp4_v4 `flags`: bits 1..32 as in v3 (BLOCK_K64 and LEAD2 implied and ignored).
enum V4Flags {
    FLAG_SHARED_UP_SUH = 1,
    FLAG_EVICT_FIRST = 2,
    FLAG_BLOCK_K64 = 4,
    FLAG_BALANCED = 8,
    FLAG_FINE_M = 16,
    FLAG_LEAD2 = 32,
    FLAG_DOWN_N256 = 64,
    FLAG_DOWN_N512 = 128,
    FLAG_INTERLEAVE_DQ = 256,
    FLAG_FP4_UP = 512,
    FLAG_FP4_DOWN = 1024,
};
enum V4Stages { STAGE_PREP = 1, STAGE_ROT = 2, STAGE_UP = 4, STAGE_DOWN = 8, STAGE_ALL = 15 };
// Down epilogue formats (v3 codes). OUT_ACT / OUT_ACT4: the up epilogue's FP8 / FP4 activation for the down A.
enum OutFmt { OUT_FP8B128 = 0, OUT_NVFP4B16E8 = 4, OUT_F32 = 9, OUT_ACT = -1, OUT_ACT4 = -2 };

__host__ __device__ constexpr int64_t nvfp4b16e8_base_bytes(int h) {
    return (int64_t(h) / 2 + h / 16 + h / 128 + 15) / 16 * 16;
}

__host__ __device__ constexpr int64_t out_row_bytes(int fmt, int h, int n_outliers) {
    return fmt == OUT_FP8B128 ? int64_t(h) + (h / 128) * 4
         : fmt == OUT_NVFP4B16E8 ? nvfp4b16e8_base_bytes(h) + (n_outliers > 0 ? 4 * MAX_OUTLIERS : 0)
         : fmt == OUT_F32 ? 4 * int64_t(h) : -1;
}

// Byte of a 64-K FP4 stage row holding columns 2p, 2p + 1 (p = 0..31): see the layout note at the top.
__host__ __device__ constexpr int fp4_pair_byte(int p) {
    return (p >> 4) * 16 + (p & 3) * 4 + ((p >> 3) & 1) * 2 + ((p >> 2) & 1);
}

// Down N-loop tiles per CTA: N512 4, N256 2, else 1. FP8 MMA with 2- / 3-bit trellis and FP8B128 / NVFP4B16E8 only:
// 4-bit, the F32 reference and FP4 MMA run one tile per CTA (bit-identical anyway for the FP8 formats).
__host__ __device__ constexpr int down_nt(int bits, int out_fmt, int flags) {
    return (bits > 3 || out_fmt == OUT_F32 || (flags & FLAG_FP4_DOWN)) ? 1
         : (flags & FLAG_DOWN_N512) ? 4 : (flags & FLAG_DOWN_N256) ? 2 : 1;
}

struct Projection {
    const uint16_t* const* trellis;
    const half* const* svh;
};

struct Segments {
    const int32_t* expert;
    const int32_t* start;
    const int32_t* len;
    const int32_t* count;
};

__host__ __device__ constexpr int b_stage_bytes(int bits) { return (BK / 16) * (BLOCK_N / 16) * 32 * bits; }

// Pipeline SMEM: STAGES x (A tile MAXM x BK bytes + B tile, BK / 16 x BLOCK_N / 16 trellis tiles of 32 * BITS bytes).
__host__ __device__ constexpr int pipe_smem_bytes(int bits) {
    return STAGES * (MAXM * BK + (BK / 16) * (BLOCK_N / 16) * 32 * bits);
}

__host__ __device__ constexpr int epi_nl_bytes() { return EPI_ROWS_NL * EPI_LD * int(sizeof(float)); }

// FP8 projection launch: pipeline + row tables [MAXM][kb + 1] (+ the N-loop epilogue tile when nt > 1).
__host__ __device__ constexpr int proj_smem_bytes(int bits, int kb_count, int nt) {
    return pipe_smem_bytes(bits) + MAXM * (kb_count + 1) * int(sizeof(float)) + (nt > 1 ? epi_nl_bytes() : 0);
}

// FP4 projection launch: STAGES x (A MAXM x 32 bytes + B) + 2 E4M3 scale chunks [MAXM][32] + row tables.
__host__ __device__ constexpr int fp4_pipe_smem_bytes(int bits) { return STAGES * (MAXM * (BK / 2) + b_stage_bytes(bits)); }

__host__ __device__ constexpr int fp4_proj_smem_bytes(int bits, int kb_count) {
    return fp4_pipe_smem_bytes(bits) + 2 * MAXM * (FP4_SC_CHUNK / 16) + MAXM * (kb_count + 1) * int(sizeof(float));
}

__host__ __device__ constexpr int min_valid(int block_m) {
    return block_m == 128 ? 65 : block_m == 96 ? 81 : block_m == 80 ? 65 : block_m >= 48 ? 33 : 1;
}

__device__ __forceinline__ int a_swz(int r, int c) { return c ^ ((r >> 1) & 3); }

__device__ __forceinline__ uint32_t cvt_2half2_to_e4m3x4(half2 a, half2 b) {
    uint16_t lo, hi;
    uint32_t a_u = *reinterpret_cast<const uint32_t*>(&a);
    uint32_t b_u = *reinterpret_cast<const uint32_t*>(&b);
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(a_u));
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(b_u));
    return (uint32_t(hi) << 16) | uint32_t(lo);
}

__device__ __forceinline__ uint32_t f32_to_e4m3(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return uint32_t(r) & 0xffu; // x lands in the low byte
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint16_t in = uint16_t(b & 0xffu);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(in));
    return __half2float(__ushort_as_half(uint16_t(h2 & 0xffffu)));
}

__device__ __forceinline__ uint32_t e2m1_code(float x) {
    const float a = fabsf(x);
    const uint32_t idx = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) + uint32_t(a >= 1.75f) +
                         uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.0f);
    return idx | ((x < 0.0f && idx) ? 8u : 0u);
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

__device__ __forceinline__ uint32_t permute_cvt_e4m3x4(uint32_t qa, uint32_t qb, int lane) {
    const int src_lo = (lane & ~3) | ((lane & 3) >> 1);
    const bool odd = lane & 1;
    const uint32_t lo_a = __shfl_sync(0xffffffff, qa, src_lo);
    const uint32_t lo_b = __shfl_sync(0xffffffff, qb, src_lo);
    const uint32_t hi_a = __shfl_sync(0xffffffff, qa, src_lo + 2);
    const uint32_t hi_b = __shfl_sync(0xffffffff, qb, src_lo + 2);
    return cvt_2half2_to_e4m3x4(u32_as_h2(odd ? lo_b : lo_a), u32_as_h2(odd ? hi_b : hi_a));
}

__device__ __forceinline__ void store_fp8_b128_warp(uint8_t* dst_row, int hidden, int col, float4 val, int lane) {
    float amax = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float sc = (amax > 1e-12f) ? (amax / 240.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    uint32_t q = cvt_2half2_to_e4m3x4(
        __floats2half2_rn(val.x * inv_sc, val.y * inv_sc),
        __floats2half2_rn(val.z * inv_sc, val.w * inv_sc)
    );
    reinterpret_cast<uint32_t*>(dst_row + col)[lane] = q;
    if (lane == 0) *reinterpret_cast<float*>(dst_row + hidden + (col >> 7) * 4) = sc;
}

__device__ __forceinline__ void store_nvfp4b16e8_warp(
    uint8_t* dst_row, int hidden, int n0, float4 val, int lane, const int32_t* ol_ch, int ol_n, uint32_t own_mask
) {
    float x0 = val.x, x1 = val.y, x2 = val.z, x3 = val.w;
    if (ol_n > 0) {
        float* side = reinterpret_cast<float*>(dst_row + nvfp4b16e8_base_bytes(hidden));
        for (uint32_t m = own_mask; m; m &= m - 1) {
            const int k = __ffs(m) - 1;
            const int d = ol_ch[k] - n0;
            if ((d >> 2) == lane) {
                const int j = d & 3;
                side[k] = j == 0 ? x0 : j == 1 ? x1 : j == 2 ? x2 : x3;
                x0 = j == 0 ? 0.0f : x0;
                x1 = j == 1 ? 0.0f : x1;
                x2 = j == 2 ? 0.0f : x2;
                x3 = j == 3 ? 0.0f : x3;
            }
        }
        if (n0 == 0 && lane >= ol_n && lane < MAX_OUTLIERS) side[lane] = 0.0f;
    }
    float bmax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1)); // 4 lanes = one 16-element block
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
    float gmax = bmax;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 8));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 16));
    const uint32_t r = __float_as_uint(__fdiv_rn(gmax, NVFP4_GROUP_DIV));
    const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
    const float g = __uint_as_float(e << 23);
    const uint32_t sb = f32_to_e4m3(__fdiv_rn(bmax, __fmul_rn(g, 6.0f)));
    const float eff = __fmul_rn(e4m3_to_f32(sb), g);
    const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
#if SPARK_ERGO_HW_E2M1
    const uint32_t code = e2m1_pack4_hw(__fmul_rn(x0, inv), __fmul_rn(x1, inv), __fmul_rn(x2, inv), __fmul_rn(x3, inv));
#else
    const uint32_t code = e2m1_code(__fmul_rn(x0, inv)) | (e2m1_code(__fmul_rn(x1, inv)) << 4) |
                          (e2m1_code(__fmul_rn(x2, inv)) << 8) | (e2m1_code(__fmul_rn(x3, inv)) << 12);
#endif
    reinterpret_cast<uint16_t*>(dst_row + (n0 >> 1))[lane] = uint16_t(code);
    if ((lane & 3) == 0) dst_row[(hidden >> 1) + (n0 >> 4) + (lane >> 2)] = uint8_t(sb);
    if (lane == 0) dst_row[(hidden >> 1) + (hidden >> 4) + (n0 >> 7)] = uint8_t(e);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// 16-byte global -> shared copy with the L2::256B prefetch hint (no L2 cache policy: GB10 sm_121a rejects the
// fractional evict_first policy with CUDA_ERROR_ILLEGAL_INSTRUCTION).
__device__ __forceinline__ void copy_streaming_weight(void* dst, const void* src) {
    const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
}

__device__ __forceinline__ float4 had128_fp32(float4 v, int lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y, s1 = v.z + v.w, d1 = v.z - v.w;
    float x0 = s0 + s1, x1 = d0 + d1, x2 = s0 - s1, x3 = d0 - d1;
    shuffle_had_f4x32(x0, x1, x2, x3, lane);
    return {x0 * HAD_SCALE, x1 * HAD_SCALE, x2 * HAD_SCALE, x3 * HAD_SCALE};
}

__device__ __forceinline__ float4 activate_up_fp32(float4 v, half4 su, half4 sd, int lane) {
    float4 h = had128_fp32(v, lane);
    auto act = [](float val, float s_up, float s_dn) {
        const float u = fmaxf(val * s_up, 0.0f);
        return (u * u) * s_dn;
    };
    return had128_fp32({
        act(h.x, __low2float(su.x), __low2float(sd.x)),
        act(h.y, __high2float(su.x), __high2float(sd.x)),
        act(h.z, __low2float(su.y), __low2float(sd.y)),
        act(h.w, __high2float(su.y), __high2float(sd.y)),
    }, lane);
}

__device__ __forceinline__ void store_act_fp8_b128(uint8_t* dst, float* scale_dst, float4 d, int lane) {
    float amax = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fmaxf(fabsf(d.z), fabsf(d.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float sc = (amax > 1e-12f) ? (amax / 240.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    const uint32_t qa = h2_as_u32(__floats2half2_rn(d.x * inv_sc, d.y * inv_sc));
    const uint32_t qb = h2_as_u32(__floats2half2_rn(d.z * inv_sc, d.w * inv_sc));
    reinterpret_cast<uint32_t*>(dst)[lane] = permute_cvt_e4m3x4(qa, qb, lane);
    if (lane == 0) *scale_dst = sc;
}

__device__ __forceinline__ float4 rotate_down_fp32(float4 v, half4 weight, int lane, float inv_scale_sq) {
    const float4 h = had128_fp32(v, lane);
    return {
        (h.x * __low2float(weight.x)) * inv_scale_sq,
        (h.y * __high2float(weight.x)) * inv_scale_sq,
        (h.z * __low2float(weight.y)) * inv_scale_sq,
        (h.w * __high2float(weight.y)) * inv_scale_sq,
    };
}

#if SPARK_ERGO_V4_ENABLE_FP4_MMA
// 8 floats -> 8 E2M1 codes (RNE, saturating), v0 in the low nibble of byte 0 (CUTLASS's sm_100a / sm_120a packing).
__device__ __forceinline__ uint32_t cvt_e2m1x8(float v0, float v1, float v2, float v3, float v4, float v5, float v6,
                                               float v7) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

// D += (A x sa) (B x sb): A 16 x 64, B 64 x 8 E2M1, one E4M3 scale per 16 K; byte j of sfa / sfb scales K slots
// 16j..16j+15. sfa: lane%4 == 0 supplies row lane/4, lane%4 == 1 row lane/4 + 8; sfb: lane%4 == 0 supplies column
// lane/4 (llama.cpp's NVFP4 MMQ: mma.cuh mma_block_scaled_fp4, mmq-vec-dot.cuh tidx_A / tidx_B).
__device__ __forceinline__ void mma_m16n8k64_nvf4(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3, uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#endif
}

// RN E4M3 block scale of amax / 6 and the reciprocal of its value (0 for an all-zero block), as NVFP4B16E8.
__device__ __forceinline__ uint32_t nvfp4_scale(float amax, float& inv) {
    const uint32_t sb = f32_to_e4m3(__fdiv_rn(amax, 6.0f));
    const float eff = e4m3_to_f32(sb);
    inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
    return sb;
}

// One 128-column block n0 of a row already divided by its FP32 row / group scale (lane: columns n0 + 4 lane .. + 3 =
// pairs 2 lane, 2 lane + 1, whose bytes sit 4 apart) -> E2M1 in the operand order + E4M3 scales. A 16-slot scale
// block is lanes {0, 2, 4, 6} or {1, 3, 5, 7} of each 8-lane (32-column) group.
__device__ __forceinline__ void store_nvfp4_operand(uint8_t* row4, uint8_t* row_sc, int n0, float4 d, int lane) {
    float amax = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fmaxf(fabsf(d.z), fabsf(d.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    float inv;
    const uint32_t sb = nvfp4_scale(amax, inv);
    const uint32_t q = cvt_e2m1x8(d.x * inv, d.y * inv, d.z * inv, d.w * inv, 0.0f, 0.0f, 0.0f, 0.0f);
    uint8_t* dst = row4 + (n0 >> 6) * 32 + (lane >> 4) * 32 + fp4_pair_byte(2 * (lane & 15));
    dst[0] = uint8_t(q & 0xffu);
    dst[4] = uint8_t((q >> 8) & 0xffu);
    if ((lane & 6) == 0) row_sc[(n0 >> 4) + 2 * (lane >> 3) + (lane & 1)] = uint8_t(sb);
}
#endif

// Per-route TP4 rotation (fallback when up_suh differs between experts), unchanged from v3.
__global__ __launch_bounds__(THREADS) void rotate_quant_permute_input_bf16_by_token(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_pos,
    const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ row_scales,
    int top_k,
    int hidden
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;

    extern __shared__ __align__(16) half sh_tok[];
    __shared__ float smax[WARPS];
    const uint4* src = reinterpret_cast<const uint4*>(x + int64_t(tok) * hidden);
    for (int i = tid; i < (hidden >> 3); i += THREADS) {
        const uint4 u = src[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        uint4 o;
        half2* h = reinterpret_cast<half2*>(&o);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b[j]);
            h[j] = __floats2half2_rn(f.x, f.y);
        }
        reinterpret_cast<uint4*>(sh_tok)[i] = o;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        const int64_t route = int64_t(tok) * top_k + k;
        const int exp = topk_ids[route];
        const int dst = slot_pos[route];
        if (exp < 0 || dst < 0) continue;
        const half* suh = up_suh[exp];

        uint32_t p0[MAX_CPW], p1[MAX_CPW];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_CPW; ++i) {
            const int c = warp + i * WARPS;
            if (c < num_chunks) {
                const int col = c << 7;
                half4 v = reinterpret_cast<const half4*>(sh_tok + col)[lane];
                const half4 s = reinterpret_cast<const half4*>(suh + col)[lane];
                v.x = __hmul2(v.x, s.x);
                v.y = __hmul2(v.y, s.y);
                const float4 h = had128_fp32(
                    {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)}, lane
                );
                const half2 h01 = __floats2half2_rn(h.x, h.y);
                const half2 h23 = __floats2half2_rn(h.z, h.w);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                         fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
                p0[i] = h2_as_u32(h01);
                p1[i] = h2_as_u32(h23);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (lane == 0) smax[warp] = amax;
        __syncthreads();
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
        const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;

        uint8_t* dst_row = out_fp8 + int64_t(dst) * hidden;
        #pragma unroll
        for (int i = 0; i < MAX_CPW; ++i) {
            const int c = warp + i * WARPS;
            if (c < num_chunks) {
                const half2 a = u32_as_h2(p0[i]);
                const half2 b = u32_as_h2(p1[i]);
                const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
                const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
                reinterpret_cast<uint32_t*>(dst_row + (c << 7))[lane] = permute_cvt_e4m3x4(qa, qb, lane);
            }
        }
        if (tid == 0) row_scales[dst] = scale;
        __syncthreads();
    }
}

// Shared up_suh: rotate + quantize token `tok` once into rot_fp8[tok] / row_scales[tok] (unchanged from v3).
__device__ __forceinline__ void rotate_token_shared_suh(
    const __nv_bfloat16* __restrict__ x, const half* __restrict__ suh,
    uint8_t* __restrict__ out_fp8, float* __restrict__ row_scales, int tok, int hidden
) {
    __shared__ float smax[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;
    const __nv_bfloat16* x_row = x + int64_t(tok) * hidden;

    uint32_t p0[MAX_CPW], p1[MAX_CPW];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) {
            const int col = c << 7;
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(x_row + col) + lane);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            half4 v(__floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f1.x, f1.y));
            const half4 s = reinterpret_cast<const half4*>(suh + col)[lane];
            v.x = __hmul2(v.x, s.x);
            v.y = __hmul2(v.y, s.y);
            const float4 h = had128_fp32(
                {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)}, lane
            );
            const half2 h01 = __floats2half2_rn(h.x, h.y);
            const half2 h23 = __floats2half2_rn(h.z, h.w);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                     fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
            p0[i] = h2_as_u32(h01);
            p1[i] = h2_as_u32(h23);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
    const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;

    uint8_t* dst_row = out_fp8 + int64_t(tok) * hidden;
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) {
            const half2 a = u32_as_h2(p0[i]);
            const half2 b = u32_as_h2(p1[i]);
            const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
            const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
            reinterpret_cast<uint32_t*>(dst_row + (c << 7))[lane] = permute_cvt_e4m3x4(qa, qb, lane);
        }
    }
    if (tid == 0) row_scales[tok] = scale;
}

#if SPARK_ERGO_V4_ENABLE_FP4_MMA
// Shared up_suh, FP4 A: the same half(had128(half(x) * suh)) values and row amax v3 quantizes to E4M3, as NVFP4 with
// the FP32 row scale g = amax / 2688 in row_scales[tok] (the up epilogue multiplies by it, as by v3's amax / 240).
__device__ __forceinline__ void rotate_token_shared_suh_fp4(
    const __nv_bfloat16* __restrict__ x, const half* __restrict__ suh,
    uint8_t* __restrict__ out4, uint8_t* __restrict__ out_sc4, float* __restrict__ row_scales, int tok, int hidden
) {
    __shared__ float smax[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;
    const __nv_bfloat16* x_row = x + int64_t(tok) * hidden;

    uint32_t p0[MAX_CPW], p1[MAX_CPW];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) {
            const int col = c << 7;
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(x_row + col) + lane);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            half4 v(__floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f1.x, f1.y));
            const half4 s = reinterpret_cast<const half4*>(suh + col)[lane];
            v.x = __hmul2(v.x, s.x);
            v.y = __hmul2(v.y, s.y);
            const float4 h = had128_fp32(
                {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)}, lane
            );
            const half2 h01 = __floats2half2_rn(h.x, h.y);
            const half2 h23 = __floats2half2_rn(h.z, h.w);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                     fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
            p0[i] = h2_as_u32(h01);
            p1[i] = h2_as_u32(h23);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
    const float g = (m > 1e-12f) ? __fdiv_rn(m, FP4_G_DIV) : 1.0f;
    const float inv_g = __frcp_rn(g);

    uint8_t* row4 = out4 + int64_t(tok) * (hidden >> 1);
    uint8_t* row_sc = out_sc4 + int64_t(tok) * (hidden >> 4);
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) { // warp-uniform
            const half2 a = u32_as_h2(p0[i]);
            const half2 b = u32_as_h2(p1[i]);
            store_nvfp4_operand(row4, row_sc, c << 7,
                                {__low2float(a) * inv_g, __high2float(a) * inv_g,
                                 __low2float(b) * inv_g, __high2float(b) * inv_g}, lane);
        }
    }
    if (tid == 0) row_scales[tok] = g;
}
#endif

struct PrepArgs {
    const int32_t* ids;
    int routes;
    int top_k;
    int experts;
    int max_rows;
    int balanced;
    int32_t* sorted_tok;
    int32_t* sorted_slot;
    int32_t* slot_pos;
    int32_t* seg_expert;
    int32_t* seg_start;
    int32_t* seg_len;
    int32_t* counters;
};

// Device route prep in one CTA (unchanged from v3).
__device__ __forceinline__ void route_prep_block(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];
    __shared__ int s_cnt[WARPS][MAX_PREP_EXPERTS];
    __shared__ unsigned long long s_warp_tot[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_base[tid] = 0;
    __syncthreads();
    for (int i = tid; i < p.routes; i += THREADS) {
        const int e = p.ids[i];
        if (e >= 0 && e < p.experts) atomicAdd(&s_base[e], 1);
    }
    __syncthreads();

    const int c = tid < p.experts ? s_base[tid] : 0;
    int seg_rows = p.max_rows;
    int nseg = 0;
    if (c > 0) {
        if (p.balanced) {
            const int n0 = (c + p.max_rows - 1) / p.max_rows;
            seg_rows = min(p.max_rows, (((c + n0 - 1) / n0) + 15) & ~15);
        }
        nseg = (c + seg_rows - 1) / seg_rows;
    }
    const unsigned long long mine = (static_cast<unsigned long long>(c) << 32) | static_cast<unsigned>(nseg);
    unsigned long long incl = mine;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned long long v = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off) incl += v;
    }
    if (lane == 31) s_warp_tot[warp] = incl;
    __syncthreads();
    unsigned long long excl = incl - mine;
    for (int w = 0; w < warp; ++w) excl += s_warp_tot[w];
    const int row0 = static_cast<int>(excl >> 32);
    const int seg0 = static_cast<int>(excl & 0xffffffffull);
    for (int s = 0; s < nseg; ++s) {
        p.seg_expert[seg0 + s] = tid;
        p.seg_start[seg0 + s] = row0 + s * seg_rows;
        p.seg_len[seg0 + s] = min(seg_rows, c - s * seg_rows);
    }
    if (tid == THREADS - 1) {
        const unsigned long long total = excl + mine;
        p.counters[0] = static_cast<int>(total & 0xffffffffull);
        p.counters[1] = static_cast<int>(total >> 32);
    }
    s_base[tid] = row0;
    __syncthreads();

    for (int chunk = 0; chunk < p.routes; chunk += THREADS) {
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) s_cnt[w][tid] = 0;
        __syncthreads();
        const int i = chunk + tid;
        const int id = i < p.routes ? p.ids[i] : -1;
        const bool valid = id >= 0 && id < p.experts;
        const unsigned peers = __match_any_sync(0xffffffff, valid ? id : -1);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        if (valid && rank == 0) s_cnt[warp][id] = __popc(peers);
        __syncthreads();
        int run = s_base[tid];
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const int k = s_cnt[w][tid];
            s_cnt[w][tid] = run;
            run += k;
        }
        s_base[tid] = run;
        __syncthreads();
        if (valid) {
            const int pos = s_cnt[warp][id] + rank;
            p.sorted_tok[pos] = i / p.top_k;
            p.sorted_slot[pos] = i % p.top_k + 1;
            p.slot_pos[i] = pos;
        } else if (i < p.routes) {
            p.slot_pos[i] = -1;
        }
        __syncthreads();
    }
}

// Block 0: route prep (when do_prep). Blocks 1..rows: shared-up_suh rotation of token blockIdx.x - 1 into rot_fp8 +
// rot_scales (v3), or for FP4 into E2M1 rot_fp8 + E4M3 rot_sc4 + FP32 row scales rot_scales.
template <bool FP4>
__global__ __launch_bounds__(THREADS) void prep_rotate_shared_suh(
    const __nv_bfloat16* __restrict__ x, const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ rot_fp8, float* __restrict__ rot_scales, uint8_t* __restrict__ rot_sc4, int hidden,
    PrepArgs prep, int do_prep
) {
    if (blockIdx.x == 0) {
        if (do_prep) route_prep_block(prep);
        return;
    }
#if SPARK_ERGO_V4_ENABLE_FP4_MMA
    if constexpr (FP4) {
        rotate_token_shared_suh_fp4(x, up_suh[0], rot_fp8, rot_sc4, rot_scales, int(blockIdx.x) - 1, hidden);
    } else
#endif
    {
        rotate_token_shared_suh(x, up_suh[0], rot_fp8, rot_scales, int(blockIdx.x) - 1, hidden);
    }
}

// v3's per-CTA row tables, behind the prologue copies (plain loads, visible after the first barrier). Up: the row
// scale. Down: one thread per row computes that row's K-block rescale ratios with v3's __fdividef, then s[last], and
// the scatter rows.
template <bool IS_UP, int OUT>
__device__ __forceinline__ void load_row_tables(
    float* sh_sc, int* sh_dst, const float* __restrict__ row_scales, const int32_t* __restrict__ a_rows,
    const int32_t* __restrict__ scatter_tokens, const int32_t* __restrict__ scatter_slots, int stride_slots,
    int first, int valid_m, int kb_count
) {
    const int tid = threadIdx.x;
    if constexpr (IS_UP) {
        for (int i = tid; i < valid_m; i += THREADS) sh_sc[i] = row_scales[a_rows ? a_rows[first + i] : first + i];
    } else {
        for (int r = tid; r < valid_m; r += THREADS) {
            const float* src = row_scales + int64_t(first + r) * kb_count;
            float* dst = sh_sc + r * kb_count;
            float prev = src[0];
            for (int kb = 1; kb < kb_count; ++kb) {
                const float cur = src[kb];
                dst[kb - 1] = __fdividef(prev, cur);
                prev = cur;
            }
            dst[kb_count - 1] = prev;
        }
        if constexpr (OUT != OUT_ACT) {
            for (int i = tid; i < valid_m; i += THREADS) {
                sh_dst[i] = scatter_tokens[first + i] * stride_slots + scatter_slots[first + i];
            }
        }
    }
}

// Down, entering K block kb: acc stays in units of the current K block's scale, acc = acc * (s_prev / s_cur) (v3).
template <int BLOCK_M>
__device__ __forceinline__ void rescale_acc(float (&acc)[BLOCK_M / 16][2][4], const float* sh_sc, int kb_count, int kb,
                                            int valid_m, int g) {
    constexpr int MIN_VALID = min_valid(BLOCK_M);
    #pragma unroll
    for (int m = 0; m < BLOCK_M / 16; ++m) {
        if (m * 16 < MIN_VALID || m * 16 < valid_m) {
            // Rows >= valid_m read stale ratios into accumulators that are never stored.
            const float q0 = sh_sc[(m * 16 + g) * kb_count + kb - 1];
            const float q1 = sh_sc[(m * 16 + g + 8) * kb_count + kb - 1];
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                acc[m][nh][0] *= q0;
                acc[m][nh][1] *= q0;
                acc[m][nh][2] *= q1;
                acc[m][nh][3] *= q1;
            }
        }
    }
}

// v3's epilogue for rows [0, valid_m) of one 128-column tile n0: raw accumulators staged through sh_tile in EPI_R-row
// rounds, then per row times the row scale (up) / last K block scale (down) with __fmul_rn; up: activate + act quant
// (OUT_ACT: v3's FP8 + FP32 per 128; OUT_ACT4: NVFP4 operand + E4M3 scales at out_sc4 + FP32 group scale per 128 in
// out_scales); down: rotate + out_fmt.
template <int BLOCK_M, bool IS_UP, int OUT, int EPI_R>
__device__ __forceinline__ void tile_epilogue(
    float (&acc)[BLOCK_M / 16][2][4], float* sh_tile, const float* sh_sc, int kb_count, const int* sh_dst,
    const half* __restrict__ svh_ptr, const half* __restrict__ down_suh_ptr, float inv_scale_sq_val,
    void* __restrict__ output, float* __restrict__ out_scales, uint8_t* __restrict__ out_sc4, int64_t out_bytes,
    const int32_t* __restrict__ ol_ch, int ol_n, int first, int valid_m, int N, int n0
) {
    constexpr int M_TILES = BLOCK_M / 16;
    constexpr int MIN_VALID = min_valid(BLOCK_M);
    constexpr int EPI_MT = EPI_R / 16;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const half4 svh4 = reinterpret_cast<const half4*>(svh_ptr)[lane];
    half4 dsuh4 = svh4; // down: unused
    if constexpr (IS_UP) dsuh4 = reinterpret_cast<const half4*>(down_suh_ptr)[lane];
    uint32_t own_mask = 0;
    if constexpr (OUT == OUT_NVFP4B16E8) {
        for (int k = 0; k < ol_n; ++k) own_mask |= unsigned(ol_ch[k] - n0) < unsigned(BLOCK_N) ? (1u << k) : 0u;
    }
    #pragma unroll
    for (int m0 = 0; m0 < M_TILES; m0 += EPI_MT) {
        if (m0 * 16 >= MIN_VALID && m0 * 16 >= valid_m) break;
        #pragma unroll
        for (int mm = 0; mm < EPI_MT; ++mm) {
            const int m = m0 + mm;
            if (m < M_TILES) {
                const int lr0 = mm * 16 + g;
                const int r0 = m0 * 16 + lr0;
                #pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const int c0 = warp * 16 + nh * 8 + 2 * t;
                    if (r0 < valid_m) {
                        *reinterpret_cast<float2*>(sh_tile + lr0 * EPI_LD + c0) = make_float2(acc[m][nh][0], acc[m][nh][1]);
                    }
                    if (r0 + 8 < valid_m) {
                        *reinterpret_cast<float2*>(sh_tile + (lr0 + 8) * EPI_LD + c0) = make_float2(acc[m][nh][2], acc[m][nh][3]);
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < EPI_R / WARPS; ++pass) {
            const int lr = warp + pass * WARPS;
            const int row = m0 * 16 + lr;
            if (row < valid_m) {
                // Up: the row scale. Down: the last K block's scale (acc is in its units).
                const float s = sh_sc[row * kb_count + kb_count - 1];
                const float4 a = reinterpret_cast<const float4*>(sh_tile + lr * EPI_LD)[lane];
                const float4 v = {__fmul_rn(a.x, s), __fmul_rn(a.y, s), __fmul_rn(a.z, s), __fmul_rn(a.w, s)};
                if constexpr (IS_UP) {
                    // row is warp-uniform, so the activation's shuffles see all 32 lanes.
                    const int64_t r = first + row;
                    const float4 act = activate_up_fp32(v, svh4, dsuh4, lane);
#if SPARK_ERGO_V4_ENABLE_FP4_MMA
                    if constexpr (OUT == OUT_ACT4) {
                        float amax = fmaxf(fmaxf(fabsf(act.x), fabsf(act.y)), fmaxf(fabsf(act.z), fabsf(act.w)));
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
                        const float gs = (amax > 1e-12f) ? __fdiv_rn(amax, FP4_G_DIV) : 1.0f;
                        const float inv_g = __frcp_rn(gs);
                        store_nvfp4_operand(static_cast<uint8_t*>(output) + r * (N >> 1), out_sc4 + r * (N >> 4), n0,
                                            {act.x * inv_g, act.y * inv_g, act.z * inv_g, act.w * inv_g}, lane);
                        if (lane == 0) out_scales[r * (N >> 7) + (n0 >> 7)] = gs;
                    } else
#endif
                    {
                        store_act_fp8_b128(static_cast<uint8_t*>(output) + r * N + n0,
                                           out_scales + r * (N >> 7) + (n0 >> 7), act, lane);
                    }
                } else {
                    const float4 y = rotate_down_fp32(v, svh4, lane, inv_scale_sq_val);
                    uint8_t* dst_row = static_cast<uint8_t*>(output) + int64_t(sh_dst[row]) * out_bytes;
                    if constexpr (OUT == OUT_FP8B128) {
                        store_fp8_b128_warp(dst_row, N, n0, y, lane);
                    } else if constexpr (OUT == OUT_NVFP4B16E8) {
                        store_nvfp4b16e8_warp(dst_row, N, n0, y, lane, ol_ch, ol_n, own_mask);
                    } else {
                        reinterpret_cast<float4*>(dst_row + int64_t(n0) * 4)[lane] = y;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// v3's FP8 tile (LEAD2 order) over NT consecutive 128-column tiles n0 + j * 128 on one continuous cp.async ring.
template <int BITS, int BLOCK_M, bool IS_UP, int OUT, int NT, bool ILV>
__device__ __noinline__ void fp8_gemm_tile(
    const uint8_t* __restrict__ A,
    const int32_t* __restrict__ a_rows,
    const float* __restrict__ row_scales,
    const uint16_t* __restrict__ B,
    const half* __restrict__ svh_ptr,
    const half* __restrict__ down_suh_ptr,
    float inv_scale_sq_val,
    void* __restrict__ output,
    float* __restrict__ out_scales,
    uint8_t* __restrict__ out_sc4,
    const int32_t* __restrict__ scatter_tokens,
    const int32_t* __restrict__ scatter_slots,
    int stride_slots,
    int64_t out_bytes,
    const int32_t* __restrict__ ol_ch,
    int ol_n,
    int first, int valid_m, int K, int N, int n0, bool evict_first
) {
    constexpr int PIPE_SMEM = pipe_smem_bytes(BITS);
    constexpr int SUBS = BK / 32;              // m16n8k32 steps per stage
    constexpr int A_CH = BK / 16;              // 16-byte chunks per A stage row
    constexpr int M_TILES = BLOCK_M / 16;
    constexpr int STEPS_PER_KB = 128 / BK;     // K stages per 128-wide scale block
    constexpr int TILE_U16 = 16 * BITS;
    constexpr int B_TILES_N = BLOCK_N / 16;
    constexpr int B_KT = BK / 16;              // 16-deep trellis tile rows per stage
    constexpr int B_STAGE_U16 = B_KT * B_TILES_N * TILE_U16;
    constexpr int A_STAGE_BYTES = BLOCK_M * BK;
    constexpr int MIN_VALID = min_valid(BLOCK_M);
    constexpr int A_LOAD_ITERS = (BLOCK_M * A_CH + THREADS - 1) / THREADS;
    constexpr int B_INT4_TOTAL = B_STAGE_U16 / 8;
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_U16 / 8; // also the int4 step from one 128-column tile to the next
    constexpr int EPI_R = NT == 1 ? EPI_ROWS : EPI_ROWS_NL;
    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM, "tile exceeds the kernel's SMEM plan");
    static_assert(B_INT4_TOTAL <= THREADS, "one B copy per thread per stage");
    static_assert(STAGES * (A_STAGE_BYTES + 2 * B_STAGE_U16) <= PIPE_SMEM, "stage ring exceeds the pipeline SMEM");
    static_assert(EPI_ROWS * EPI_LD * int(sizeof(float)) <= PIPE_SMEM, "epilogue tile must fit in the pipeline SMEM");
    static_assert(EPI_ROWS_NL * EPI_LD * int(sizeof(float)) <= epi_nl_bytes(), "N-loop epilogue tile");
    static_assert(NT == 1 || NT == 2 || NT == 4, "N-loop: 1, 2 or 4 tiles");
    static_assert(NT == 1 || (!IS_UP && OUT != OUT_F32), "N-loop: down FP8B128 / NVFP4B16E8 only");

    extern __shared__ uint8_t smem[];
    uint8_t* sh_a = smem;
    uint16_t* sh_b = reinterpret_cast<uint16_t*>(sh_a + STAGES * A_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_n_full = N / 16;
    const int k_steps = K / BK;
    // Up: one scale per row. Down: per row, the K-block ratios s[kb] / s[kb + 1] (kb < kb_count - 1) then s[last].
    const int kb_count = IS_UP ? 1 : (K >> 7);
    float* sh_sc = reinterpret_cast<float*>(smem + PIPE_SMEM);        // [BLOCK_M][kb_count]
    int* sh_dst = reinterpret_cast<int*>(sh_sc + BLOCK_M * kb_count); // [BLOCK_M] token * stride_slots + slot
    // NT == 1: the epilogue tile aliases the drained pipeline (v3). NT > 1: its own EPI_ROWS_NL rows past the row
    // tables, so tile j's epilogue runs while tile j + 1's first stages are in flight.
    float* sh_epi = NT == 1 ? reinterpret_cast<float*>(smem)
                            : reinterpret_cast<float*>(smem + PIPE_SMEM + MAXM * (kb_count + 1) * int(sizeof(float)));

    const uint8_t* a_src[A_LOAD_ITERS];
    int a_dst[A_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i) {
        const int idx = i * THREADS + tid;
        const int r = idx / A_CH;
        const int c = idx % A_CH;
        a_dst[i] = (r * A_CH + a_swz(r, c)) * 16;
        a_src[i] = nullptr;
        if (idx < BLOCK_M * A_CH && r < valid_m) {
            const int row = a_rows ? a_rows[first + r] : first + r;
            a_src[i] = A + int64_t(row) * K + c * 16;
        }
    }
    const bool b_active = tid < B_INT4_TOTAL;
    const int4* b_src = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 / 16) * TILE_U16
    ) + tid % B_INT4_PER_KT;
    const int64_t b_step = int64_t(B_KT) * blocks_n_full * (TILE_U16 / 8); // int4 per K stage
    const int total_steps = NT * k_steps;

    // Global step s = tile * k_steps + local step: the ring never drains between tiles.
    auto issue_stage = [&](int step, int stage) {
        if (step < total_steps) {
            int tile = 0;
            #pragma unroll
            for (int q = 1; q < NT; ++q) tile += step >= q * k_steps ? 1 : 0;
            const int ls = step - tile * k_steps;
            uint8_t* dst_a = sh_a + stage * A_STAGE_BYTES;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) {
                if (a_src[i]) cp_async(dst_a + a_dst[i], a_src[i] + ls * BK);
            }
            if (b_active) {
                int4* dst_b = reinterpret_cast<int4*>(sh_b + stage * B_STAGE_U16) + tid;
                const int4* src_b = b_src + ls * b_step + tile * B_INT4_PER_KT;
                if (evict_first) copy_streaming_weight(dst_b, src_b);
                else cp_async(dst_b, src_b);
            }
        }
        cp_async_fence();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue_stage(s, s);
    // Once per CTA: all NT tiles share the rows.
    load_row_tables<IS_UP, OUT>(sh_sc, sh_dst, row_scales, a_rows, scatter_tokens, scatter_slots, stride_slots, first,
                                valid_m, kb_count);

    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const int g = lane >> 2; // accumulator rows: c0, c1 -> m * 16 + g; c2, c3 -> m * 16 + g + 8

    // B(stage, sub) -> this warp's E4M3 fragments {b0_n0, b1_n0, b0_n1, b1_n1}: 16 columns x 32 K (v3).
    auto dq_b = [&](int stage, int sub, uint32_t (&b)[4]) {
        const uint16_t* stage_b = sh_b + stage * B_STAGE_U16 + (2 * sub) * B_TILES_N * TILE_U16;
        FragB f0_k0, f1_k0, f0_k1, f1_k1;
        dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b + warp * TILE_U16), lane << 3,
                                    f0_k0, f1_k0);
        dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b + (B_TILES_N + warp) * TILE_U16),
                                    lane << 3, f0_k1, f1_k1);
        b[0] = cvt_2half2_to_e4m3x4(f0_k0[0], f0_k0[1]);
        b[1] = cvt_2half2_to_e4m3x4(f0_k1[0], f0_k1[1]);
        b[2] = cvt_2half2_to_e4m3x4(f1_k0[0], f1_k0[1]);
        b[3] = cvt_2half2_to_e4m3x4(f1_k1[0], f1_k1[1]);
    };
    // ILV: one trellis tile k (0 / 1) of dq_b: the same values into b[k] and b[2 + k].
    auto dq_half = [&](int stage, int sub, int k, uint32_t (&b)[4]) {
        const uint16_t* tile_b = sh_b + stage * B_STAGE_U16 + (2 * sub + k) * B_TILES_N * TILE_U16 + warp * TILE_U16;
        FragB f0, f1;
        dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(tile_b), lane << 3, f0, f1);
        b[k] = cvt_2half2_to_e4m3x4(f0[0], f0[1]);
        b[2 + k] = cvt_2half2_to_e4m3x4(f1[0], f1[1]);
    };

    cp_async_wait<STAGES - 2>();
    __syncthreads();
    uint32_t b_cur[4] = {0u, 0u, 0u, 0u};
    float acc[M_TILES][2][4];

    #pragma unroll 1
    for (int tile = 0; tile < NT; ++tile) {
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m)
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

        for (int ls = 0; ls < k_steps; ++ls) {
            const int step = tile * k_steps + ls;
            // LEAD2: stage `step` landed (step + 1 may still be in flight).
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            // Every warp is past step - 1, the last reader of stage (step - 1) % STAGES: refill it with step + STAGES - 1.
            issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);
            if constexpr (!IS_UP) {
                if (ls > 0 && ls % STEPS_PER_KB == 0) rescale_acc<BLOCK_M>(acc, sh_sc, kb_count, ls / STEPS_PER_KB, valid_m, g);
            }

            const int stage = step % STAGES;
            dq_b(stage, 0, b_cur);
            const uint8_t* cur_a = sh_a + stage * A_STAGE_BYTES;
            #pragma unroll
            for (int sub = 0; sub < SUBS; ++sub) {
                uint32_t b_next[4] = {0u, 0u, 0u, 0u};
                if constexpr (!ILV) {
                    if (sub + 1 < SUBS) dq_b(stage, sub + 1, b_next);
                }
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    // valid_m is block-uniform: skipping empty m-tiles keeps the .sync.aligned ops convergent.
                    if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                        const int R = m * 16 + ld_r;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + (R * A_CH + a_swz(R, 2 * sub + ld_c)) * 16);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[0], b_cur[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[2], b_cur[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                    }
                    if constexpr (ILV) {
                        // Trellis tile 0 of the next slice after m-tile 0's MMAs, tile 1 after m-tile 1's (unconditional).
                        if (sub + 1 < SUBS) {
                            if (m == 0) dq_half(stage, sub + 1, 0, b_next);
                            else if (m == 1) dq_half(stage, sub + 1, 1, b_next);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) b_cur[i] = b_next[i];
            }
        }
        if constexpr (NT == 1) {
            cp_async_wait<0>();
            __syncthreads();
        }
        tile_epilogue<BLOCK_M, IS_UP, OUT, EPI_R>(
            acc, sh_epi, sh_sc, kb_count, sh_dst, svh_ptr + tile * BLOCK_N, down_suh_ptr, inv_scale_sq_val, output,
            out_scales, out_sc4, out_bytes, ol_ch, ol_n, first, valid_m, N, n0 + tile * BLOCK_N);
    }
}

#if SPARK_ERGO_V4_ENABLE_FP4_MMA
// Block-scaled FP4 tile: A [rows][K / 2] E2M1 (operand order) + E4M3 [rows][K / 16] + FP32 row (up) / per-128 group
// (down) scales; B decoded from the trellis and quantized per stage; one m16n8k64 per stage, m-tile and 8-column
// half. Row tables, down K-block rescale and epilogue are v3's.
template <int BITS, int BLOCK_M, bool IS_UP, int OUT>
__device__ __noinline__ void fp4_gemm_tile(
    const uint8_t* __restrict__ A4,
    const int32_t* __restrict__ a_rows,
    const float* __restrict__ row_scales,
    const uint8_t* __restrict__ a_sc4,
    const uint16_t* __restrict__ B,
    const half* __restrict__ svh_ptr,
    const half* __restrict__ down_suh_ptr,
    float inv_scale_sq_val,
    void* __restrict__ output,
    float* __restrict__ out_scales,
    uint8_t* __restrict__ out_sc4,
    const int32_t* __restrict__ scatter_tokens,
    const int32_t* __restrict__ scatter_slots,
    int stride_slots,
    int64_t out_bytes,
    const int32_t* __restrict__ ol_ch,
    int ol_n,
    int first, int valid_m, int K, int N, int n0, bool evict_first
) {
    constexpr int A_ROW = BK / 2;                     // E2M1 bytes per row and K stage
    constexpr int A_CH = A_ROW / 16;
    constexpr int M_TILES = BLOCK_M / 16;
    constexpr int STEPS_PER_KB = 128 / BK;
    constexpr int TILE_U16 = 16 * BITS;
    constexpr int B_TILES_N = BLOCK_N / 16;
    constexpr int B_KT = BK / 16;
    constexpr int B_STAGE_U16 = B_KT * B_TILES_N * TILE_U16;
    constexpr int A_STAGE_BYTES = BLOCK_M * A_ROW;
    constexpr int PIPE = fp4_pipe_smem_bytes(BITS);
    constexpr int MIN_VALID = min_valid(BLOCK_M);
    constexpr int B_INT4_TOTAL = B_STAGE_U16 / 8;
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_U16 / 8;
    constexpr int SC_ROW = FP4_SC_CHUNK / 16;         // E4M3 bytes per row and scale chunk
    constexpr int STEPS_PER_CHUNK = FP4_SC_CHUNK / BK;
    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM, "tile exceeds the kernel's SMEM plan");
    static_assert(BLOCK_M * A_CH <= THREADS && SC_ROW / 16 == A_CH, "one A + one scale copy per thread");
    static_assert(B_INT4_TOTAL <= THREADS, "one B copy per thread per stage");
    static_assert(STAGES * (A_STAGE_BYTES + 2 * B_STAGE_U16) <= PIPE, "stage ring exceeds the pipeline SMEM");
    static_assert(EPI_ROWS * EPI_LD * int(sizeof(float)) <= PIPE, "epilogue tile must fit in the pipeline SMEM");

    extern __shared__ uint8_t smem[];
    uint8_t* sh_a = smem;
    uint16_t* sh_b = reinterpret_cast<uint16_t*>(sh_a + STAGES * A_STAGE_BYTES);
    uint8_t* sh_asc = smem + PIPE;                                     // [2][MAXM][SC_ROW]
    const int kb_count = IS_UP ? 1 : (K >> 7);
    float* sh_sc = reinterpret_cast<float*>(sh_asc + 2 * MAXM * SC_ROW); // [BLOCK_M][kb_count]
    int* sh_dst = reinterpret_cast<int*>(sh_sc + BLOCK_M * kb_count);   // [BLOCK_M]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_n_full = N / 16;
    const int k_steps = K / BK;

    // Thread -> (row ar, 16-byte chunk ac) for both the A stage and the scale chunk copies.
    const int ar = tid / A_CH;
    const int ac = tid % A_CH;
    const uint8_t* a_src = nullptr;
    const uint8_t* s_src = nullptr;
    if (tid < BLOCK_M * A_CH && ar < valid_m) {
        const int row = a_rows ? a_rows[first + ar] : first + ar;
        a_src = A4 + int64_t(row) * (K / 2) + ac * 16;
        s_src = a_sc4 + int64_t(row) * (K / 16) + ac * 16;
    }
    const int a_dst = ar * A_ROW + (ac ^ ((ar >> 2) & 1)) * 16; // 32-byte rows: rows r, r + 4 swap their chunks
    const int s_dst = ar * SC_ROW + ac * 16;
    const bool b_active = tid < B_INT4_TOTAL;
    const int4* b_src = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 / 16) * TILE_U16
    ) + tid % B_INT4_PER_KT;
    const int64_t b_step = int64_t(B_KT) * blocks_n_full * (TILE_U16 / 8);

    // Scale chunk c rides in step 8c's group into buffer c & 1; its last reader (step 8c + 7) is behind the barrier
    // of the iteration that issues step 8c + 16 (chunk c + 2).
    auto issue_stage = [&](int step, int stage) {
        if (step < k_steps) {
            if (a_src) {
                cp_async(sh_a + stage * A_STAGE_BYTES + a_dst, a_src + step * A_ROW);
                if (step % STEPS_PER_CHUNK == 0) {
                    const int c = step / STEPS_PER_CHUNK;
                    cp_async(sh_asc + (c & 1) * MAXM * SC_ROW + s_dst, s_src + c * SC_ROW);
                }
            }
            if (b_active) {
                int4* dst_b = reinterpret_cast<int4*>(sh_b + stage * B_STAGE_U16) + tid;
                const int4* src_b = b_src + step * b_step;
                if (evict_first) copy_streaming_weight(dst_b, src_b);
                else cp_async(dst_b, src_b);
            }
        }
        cp_async_fence();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue_stage(s, s);
    load_row_tables<IS_UP, OUT>(sh_sc, sh_dst, row_scales, a_rows, scatter_tokens, scatter_slots, stride_slots, first,
                                valid_m, kb_count);

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const int g = lane >> 2;
    const int sc_row = g + (lane & 1) * 8; // m-tile row whose A scales this lane supplies

    // One (column, 16-slot block) of B: lane t holds the trellis K positions {2t, 2t+1, 2t+8, 2t+9} of two k16 tiles
    // (fa: slots 8t..8t+3, fb: 8t+4..8t+7); lanes t, t ^ 1 share a block. Returns the E4M3 scale.
    auto quant_b = [&](FragB fa, FragB fb, uint32_t& codes) -> uint32_t {
        half2 m2 = __hmax2(__habs2(fa[0]), __habs2(fa[1]));
        m2 = __hmax2(m2, __hmax2(__habs2(fb[0]), __habs2(fb[1])));
        float amax = fmaxf(__low2float(m2), __high2float(m2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        float inv;
        const uint32_t sb = nvfp4_scale(amax, inv);
        codes = cvt_e2m1x8(__low2float(fa[0]) * inv, __high2float(fa[0]) * inv,
                           __low2float(fa[1]) * inv, __high2float(fa[1]) * inv,
                           __low2float(fb[0]) * inv, __high2float(fb[0]) * inv,
                           __low2float(fb[1]) * inv, __high2float(fb[1]) * inv);
        return sb;
    };
    // Lane t = 0 (the one the MMA reads) packs its block's scale with lane t = 2's: bytes 2k, 2k + 1 of K block k.
    auto pack_sf = [&](uint32_t own) { return own | (__shfl_xor_sync(0xffffffff, own, 2) << 8); };

    cp_async_wait<STAGES - 2>();
    __syncthreads();
    for (int step = 0; step < k_steps; ++step) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);
        if constexpr (!IS_UP) {
            if (step > 0 && step % STEPS_PER_KB == 0) rescale_acc<BLOCK_M>(acc, sh_sc, kb_count, step / STEPS_PER_KB, valid_m, g);
        }

        const int stage = step % STAGES;
        const uint16_t* stage_b = sh_b + stage * B_STAGE_U16 + warp * TILE_U16;
        uint32_t b[2][2];   // [8-column half][32-K block]
        uint32_t sfb[2];
        {
            FragB f0_k0, f1_k0, f0_k1, f1_k1;
            dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b), lane << 3, f0_k0, f1_k0);
            dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b + B_TILES_N * TILE_U16), lane << 3,
                                        f0_k1, f1_k1);
            sfb[0] = pack_sf(quant_b(f0_k0, f0_k1, b[0][0]));
            sfb[1] = pack_sf(quant_b(f1_k0, f1_k1, b[1][0]));
        }
        {
            FragB f0_k2, f1_k2, f0_k3, f1_k3;
            dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b + 2 * B_TILES_N * TILE_U16),
                                        lane << 3, f0_k2, f1_k2);
            dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b + 3 * B_TILES_N * TILE_U16),
                                        lane << 3, f0_k3, f1_k3);
            sfb[0] |= pack_sf(quant_b(f0_k2, f0_k3, b[0][1])) << 16;
            sfb[1] |= pack_sf(quant_b(f1_k2, f1_k3, b[1][1])) << 16;
        }
        const uint8_t* cur_a = sh_a + stage * A_STAGE_BYTES;
        const uint8_t* cur_sc = sh_asc + ((step / STEPS_PER_CHUNK) & 1) * MAXM * SC_ROW + 4 * (step % STEPS_PER_CHUNK);
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                const int R = m * 16 + ld_r;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + R * A_ROW + (ld_c ^ ((R >> 2) & 1)) * 16);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(cur_sc + (m * 16 + sc_row) * SC_ROW);
                mma_m16n8k64_nvf4(a0, a1, a2, a3, b[0][0], b[0][1], acc[m][0][0], acc[m][0][1], acc[m][0][2],
                                  acc[m][0][3], sfa, sfb[0]);
                mma_m16n8k64_nvf4(a0, a1, a2, a3, b[1][0], b[1][1], acc[m][1][0], acc[m][1][1], acc[m][1][2],
                                  acc[m][1][3], sfa, sfb[1]);
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();
    tile_epilogue<BLOCK_M, IS_UP, OUT, EPI_ROWS>(
        acc, reinterpret_cast<float*>(smem), sh_sc, kb_count, sh_dst, svh_ptr, down_suh_ptr, inv_scale_sq_val, output,
        out_scales, out_sc4, out_bytes, ol_ch, ol_n, first, valid_m, N, n0);
}
#endif

// BLOCK_M per segment row count (v3): fine 32 / 48 / 64 / 80 / 96 / 128, coarse 32 / 64 / 128. A macro, as in v3, so
// each branch is a direct call of the __noinline__ tile (no lambda capture frame that could become local memory).
#define SPARK_ERGO_V4_DISPATCH_BLOCK_M(TILE)                                                                          \
    if (fine_m) {                                                                                                     \
        if (count > 96) TILE(128);                                                                                    \
        else if (count > 80) TILE(96);                                                                                \
        else if (count > 64) TILE(80);                                                                                \
        else if (count > 48) TILE(64);                                                                                \
        else if (count > 32) TILE(48);                                                                                \
        else TILE(32);                                                                                                \
    } else {                                                                                                          \
        if (count > 64) TILE(128);                                                                                    \
        else if (count > 32) TILE(64);                                                                                \
        else TILE(32);                                                                                                \
    }

#define SPARK_ERGO_V4_KERNEL_PARAMS                                                                                   \
    const uint8_t* __restrict__ input, const int32_t* __restrict__ a_rows, const float* __restrict__ row_scales,      \
    const uint8_t* __restrict__ a_sc4, Projection proj, Segments seg, int K, int N,                                   \
    const half* const* __restrict__ down_suh, const float* __restrict__ inv_scale_sq, void* __restrict__ output,      \
    float* __restrict__ out_scales, uint8_t* __restrict__ out_sc4, const int32_t* __restrict__ scatter_tokens,        \
    const int32_t* __restrict__ scatter_slots, int stride_slots, int64_t out_bytes, const int32_t* __restrict__ ol_ch, \
    int ol_n, int evict_first, int fine_m

// Segment blockIdx.z's expert / rows and this CTA's first column `col` (CTAs past the segment count exit).
#define SPARK_ERGO_V4_SEGMENT(COLS_PER_CTA)                                                                           \
    const int segment = blockIdx.z;                                                                                   \
    if (segment >= *seg.count) return;                                                                                \
    const int expert = seg.expert[segment];                                                                           \
    const int first = seg.start[segment];                                                                             \
    const int count = seg.len[segment];                                                                               \
    const int col = blockIdx.y * (COLS_PER_CTA);                                                                      \
    const uint16_t* b_ptr = proj.trellis[expert];                                                                     \
    const half* svh_ptr = proj.svh[expert] + col;                                                                     \
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;                                            \
    const float inv_sq = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;                                      \
    const bool evict = evict_first != 0

// One CTA = one segment (blockIdx.z) x NT BLOCK_N column tiles (blockIdx.y). a_sc4: unused (FP8 A).
template <int BITS, bool IS_UP, int OUT, int NT, bool ILV>
__global__ __launch_bounds__(THREADS, 2) void grouped_fp8_projection_v4(SPARK_ERGO_V4_KERNEL_PARAMS) {
    SPARK_ERGO_V4_SEGMENT(BLOCK_N * NT);
#define SPARK_ERGO_V4_FP8_TILE(BM)                                                                                    \
    fp8_gemm_tile<BITS, BM, IS_UP, OUT, NT, ILV>(input, a_rows, row_scales, b_ptr, svh_ptr, down_suh_ptr, inv_sq,      \
        output, out_scales, out_sc4, scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, first, count, \
        K, N, col, evict)
    SPARK_ERGO_V4_DISPATCH_BLOCK_M(SPARK_ERGO_V4_FP8_TILE)
#undef SPARK_ERGO_V4_FP8_TILE
}

#if SPARK_ERGO_V4_ENABLE_FP4_MMA
// FP4 twin: input = E2M1 A, a_sc4 = its E4M3 scales, row_scales = its FP32 row (up) / per-128 group (down) scales.
template <int BITS, bool IS_UP, int OUT>
__global__ __launch_bounds__(THREADS, 2) void grouped_fp4_projection_v4(SPARK_ERGO_V4_KERNEL_PARAMS) {
    SPARK_ERGO_V4_SEGMENT(BLOCK_N);
#define SPARK_ERGO_V4_FP4_TILE(BM)                                                                                    \
    fp4_gemm_tile<BITS, BM, IS_UP, OUT>(input, a_rows, row_scales, a_sc4, b_ptr, svh_ptr, down_suh_ptr, inv_sq,        \
        output, out_scales, out_sc4, scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, first, count, \
        K, N, col, evict)
    SPARK_ERGO_V4_DISPATCH_BLOCK_M(SPARK_ERGO_V4_FP4_TILE)
#undef SPARK_ERGO_V4_FP4_TILE
}
#endif
#undef SPARK_ERGO_V4_SEGMENT
#undef SPARK_ERGO_V4_DISPATCH_BLOCK_M
#undef SPARK_ERGO_V4_KERNEL_PARAMS

using ProjKernel = void (*)(
    const uint8_t*, const int32_t*, const float*, const uint8_t*, Projection, Segments, int, int, const half* const*,
    const float*, void*, float*, uint8_t*, const int32_t*, const int32_t*, int, int64_t, const int32_t*, int, int, int
);

template <int BITS, bool IS_UP, int OUT, int NT>
ProjKernel fp8_ilv(bool ilv) {
    return ilv ? grouped_fp8_projection_v4<BITS, IS_UP, OUT, NT, true> : grouped_fp8_projection_v4<BITS, IS_UP, OUT, NT, false>;
}

template <int BITS, int OUT>
ProjKernel fp8_down(int nt, bool ilv) {
    if (nt == 4) return fp8_ilv<BITS, false, OUT, 4>(ilv);
    if (nt == 2) return fp8_ilv<BITS, false, OUT, 2>(ilv);
    return fp8_ilv<BITS, false, OUT, 1>(ilv);
}

// FP8 MMA kernels. NT and ILV exist for 2- and 3-bit trellis (Ergo's k_up / k_dn); 4-bit and F32 run v3's schedule.
template <int BITS>
ProjKernel pick_fp8(bool is_up, int out_fmt, int nt, bool ilv) {
    if constexpr (BITS > 3) {
        if (is_up) {
            if (out_fmt == OUT_ACT) return grouped_fp8_projection_v4<BITS, true, OUT_ACT, 1, false>;
            return nullptr;
        }
        if (out_fmt == OUT_FP8B128) return grouped_fp8_projection_v4<BITS, false, OUT_FP8B128, 1, false>;
        if (out_fmt == OUT_NVFP4B16E8) return grouped_fp8_projection_v4<BITS, false, OUT_NVFP4B16E8, 1, false>;
    } else {
        if (is_up) {
            if (out_fmt == OUT_ACT) return fp8_ilv<BITS, true, OUT_ACT, 1>(ilv);
#if SPARK_ERGO_V4_ENABLE_FP4_MMA
            if (out_fmt == OUT_ACT4) return grouped_fp8_projection_v4<BITS, true, OUT_ACT4, 1, false>;
#endif
            return nullptr;
        }
        if (out_fmt == OUT_FP8B128) return fp8_down<BITS, OUT_FP8B128>(nt, ilv);
        if (out_fmt == OUT_NVFP4B16E8) return fp8_down<BITS, OUT_NVFP4B16E8>(nt, ilv);
    }
    if (out_fmt == OUT_F32) return grouped_fp8_projection_v4<BITS, false, OUT_F32, 1, false>; // reference
    return nullptr;
}

#if SPARK_ERGO_V4_ENABLE_FP4_MMA
template <int BITS>
ProjKernel pick_fp4(bool is_up, int out_fmt) {
    if (is_up) {
        if (out_fmt == OUT_ACT) return grouped_fp4_projection_v4<BITS, true, OUT_ACT>;
        if (out_fmt == OUT_ACT4) return grouped_fp4_projection_v4<BITS, true, OUT_ACT4>;
        return nullptr;
    }
    if (out_fmt == OUT_FP8B128) return grouped_fp4_projection_v4<BITS, false, OUT_FP8B128>;
    if (out_fmt == OUT_NVFP4B16E8) return grouped_fp4_projection_v4<BITS, false, OUT_NVFP4B16E8>;
    if (out_fmt == OUT_F32) return grouped_fp4_projection_v4<BITS, false, OUT_F32>;
    return nullptr;
}
#endif

// out_fmt: the down format, or OUT_ACT / OUT_ACT4 for up. nullptr: no such kernel in this build.
ProjKernel pick_kernel(int bits, bool is_up, int out_fmt, int flags) {
    const bool fp4 = (flags & (is_up ? FLAG_FP4_UP : FLAG_FP4_DOWN)) != 0;
    if (fp4) {
#if SPARK_ERGO_V4_ENABLE_FP4_MMA
        if (bits == 2) return pick_fp4<2>(is_up, out_fmt);
        if (bits == 3) return pick_fp4<3>(is_up, out_fmt);
#endif
        return nullptr;
    }
    const int nt = is_up ? 1 : down_nt(bits, out_fmt, flags);
    const bool ilv = (flags & FLAG_INTERLEAVE_DQ) != 0;
    switch (bits) {
        case 2: return pick_fp8<2>(is_up, out_fmt, nt, ilv);
        case 3: return pick_fp8<3>(is_up, out_fmt, nt, ilv);
        case 4: return pick_fp8<4>(is_up, out_fmt, nt, ilv);
        default: return nullptr;
    }
}

// Dynamic SMEM of one projection launch (K: the projection's K; only down's kb_count uses it).
int launch_smem(int bits, bool is_up, int out_fmt, int flags, int K) {
    const int kb_count = is_up ? 1 : K / 128;
    if (flags & (is_up ? FLAG_FP4_UP : FLAG_FP4_DOWN)) return fp4_proj_smem_bytes(bits, kb_count);
    return proj_smem_bytes(bits, kb_count, is_up ? 1 : down_nt(bits, out_fmt, flags));
}

struct Launch {
    ProjKernel kernel;
    dim3 grid;
    int smem;
};

cudaError_t run_projection(
    const Launch& l, cudaStream_t stream,
    const uint8_t* input, const int32_t* a_rows, const float* row_scales, const uint8_t* a_sc4, Projection proj,
    Segments seg, int K, int N, const half* const* down_suh, const float* inv_scale_sq, void* output,
    float* out_scales, uint8_t* out_sc4, const int32_t* scatter_tokens, const int32_t* scatter_slots,
    int stride_slots, int64_t out_bytes, const int32_t* ol_ch, int ol_n, int evict_first, int fine_m
) {
    if (l.smem > 48 * 1024) {
        const auto err = cudaFuncSetAttribute(l.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, l.smem);
        if (err != cudaSuccess) return err;
    }
    l.kernel<<<l.grid, THREADS, l.smem, stream>>>(
        input, a_rows, row_scales, a_sc4, proj, seg, K, N, down_suh, inv_scale_sq, output, out_scales, out_sc4,
        scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, evict_first, fine_m
    );
    return cudaGetLastError();
}

__global__ __launch_bounds__(THREADS) void suh_all_equal_kernel(
    const half* const* __restrict__ suh, int hidden, int* __restrict__ mismatch
) {
    const uint4* a = reinterpret_cast<const uint4*>(suh[0]);
    const uint4* b = reinterpret_cast<const uint4*>(suh[blockIdx.x + 1]);
    bool diff = false;
    for (int i = threadIdx.x; i < (hidden >> 3); i += THREADS) {
        const uint4 u = a[i];
        const uint4 v = b[i];
        diff |= (u.x != v.x) | (u.y != v.y) | (u.z != v.z) | (u.w != v.w);
    }
    if (__syncthreads_or(diff) && threadIdx.x == 0) atomicOr(mismatch, 1);
}

int64_t segment_capacity(int64_t routes, int experts, int max_rows) {
    const int64_t active = routes < experts ? routes : experts;
    return active + (routes - active) / max_rows;
}

struct Workspace {
    int32_t* sorted_tok;
    int32_t* sorted_slot;
    int32_t* slot_pos;
    int32_t* seg_expert;
    int32_t* seg_start;
    int32_t* seg_len;
    int32_t* counters;
    uint8_t* rot_fp8;   // [shared ? rows : routes, hidden]; FP4 up: E2M1 [rows, hidden / 2] then E4M3 [rows, hidden / 16]
    float* rot_scales;  // [shared ? rows : routes] (FP4 up: the FP32 row scales)
    uint8_t* act_fp8;   // [routes, inter]; FP4 down: E2M1 [routes, inter / 2] then E4M3 [routes, inter / 16]
    float* down_scales; // [routes, inter / 128] (FP4 down: the FP32 group scales)
};

// Same regions, order and 256-byte alignment as v3's carve_workspace; base == nullptr only sizes it.
size_t carve_workspace(uint8_t* base, int rows, int top_k, int experts, int hidden, int inter, int max_rows,
                       bool shared, Workspace* ws) {
    const int64_t routes = int64_t(rows) * top_k;
    const int64_t cap = segment_capacity(routes, experts, max_rows);
    const int64_t rot_rows = shared ? rows : routes;
    size_t off = 0;
    auto take = [&](int64_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (size_t(bytes) + 255) & ~size_t(255);
        return p;
    };
    ws->sorted_tok = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->sorted_slot = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->slot_pos = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->seg_expert = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_start = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_len = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->counters = reinterpret_cast<int32_t*>(take(64));
    ws->rot_fp8 = take(rot_rows * hidden);
    ws->rot_scales = reinterpret_cast<float*>(take(rot_rows * 4));
    ws->act_fp8 = take(routes * inter);
    ws->down_scales = reinterpret_cast<float*>(take(routes * (inter / 128) * 4));
    return off;
}

const char* check_tp4_v4_args(int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
                              int up_bits, int down_bits, int out_fmt, int n_outliers, const int32_t* outlier_ch,
                              int max_rows, int flags) {
    if (rows < 0 || top_k < 1 || experts < 1 || stride_slots < top_k + 1) return "tp4_v4: bad rows / top_k / experts / stride_slots";
    if (experts > MAX_PREP_EXPERTS) return "tp4_v4 route prep needs experts <= 256";
    if (hidden % 128 != 0 || hidden > MAX_REG_HIDDEN || inter % 128 != 0 || inter > MAX_INTER)
        return "tp4_v4 needs hidden % 128 == 0, hidden <= 8192, inter % 128 == 0 and inter <= 4096";
    if (up_bits < 2 || up_bits > 4 || down_bits < 2 || down_bits > 4) return "tp4_v4 trellis bits must be 2, 3 or 4";
    if (max_rows < 16 || max_rows > MAXM || max_rows % 16 != 0) return "tp4_v4 max_rows must be 16..128, a multiple of 16";
    if (out_row_bytes(out_fmt, hidden, 0) < 0) return "tp4_v4 out_fmt must be 0 (fp8b128), 4 (nvfp4b16e8) or 9 (f32)";
    if (n_outliers < 0 || n_outliers > MAX_OUTLIERS) return "tp4_v4: at most 8 outlier channels";
    if (n_outliers > 0 && (out_fmt != OUT_NVFP4B16E8 || outlier_ch == nullptr))
        return "tp4_v4 outlier side band needs out_fmt nvfp4b16e8 and a device outlier_ch array";
    if (segment_capacity(int64_t(rows) * top_k, experts, max_rows) > 65535) return "tp4_v4: too many segments for gridDim.z";
    if (hidden % (BLOCK_N * down_nt(down_bits, out_fmt, flags)) != 0)
        return "tp4_v4 FLAG_DOWN_N256 / FLAG_DOWN_N512 need hidden % 256 / 512 == 0";
    if ((flags & (FLAG_FP4_UP | FLAG_FP4_DOWN)) && !SPARK_ERGO_V4_ENABLE_FP4_MMA)
        return "tp4_v4 FLAG_FP4_UP / FLAG_FP4_DOWN need a -DSPARK_ERGO_V4_ENABLE_FP4_MMA=1 build";
    if ((flags & FLAG_FP4_UP) && (up_bits > 3 || hidden % FP4_SC_CHUNK != 0))
        return "tp4_v4 FLAG_FP4_UP needs 2- or 3-bit up trellis and hidden % 512 == 0";
    if ((flags & FLAG_FP4_DOWN) && (down_bits > 3 || inter % FP4_SC_CHUNK != 0))
        return "tp4_v4 FLAG_FP4_DOWN needs 2- or 3-bit down trellis and inter % 512 == 0";
    return nullptr;
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// v4 exports (v3's ABI with v4 names; kernel_info takes `flags` where v3 took `lead2`).
// ------------------------------------------------------------------------------------------------------------------

// 1 when built with -DSPARK_ERGO_V4_ENABLE_FP4_MMA=1 (FLAG_FP4_UP / FLAG_FP4_DOWN available), else 0.
extern "C" int spark_ergo_grouped_prefill_fp8_v4_fp4_enabled() {
    return SPARK_ERGO_V4_ENABLE_FP4_MMA;
}

// Bytes of one out_pack row for out_fmt (0 fp8b128, 4 nvfp4b16e8, 9 f32); -1 for an unknown format.
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v4_row_bytes(int out_fmt, int hidden, int n_outliers) {
    return out_row_bytes(out_fmt, hidden, n_outliers);
}

// *mismatch = 0 iff every expert's up_suh row is bitwise equal to expert 0's.
extern "C" const char* spark_ergo_grouped_prefill_fp8_v4_suh_all_equal(
    const half* const* suh, int experts, int hidden, int* mismatch, cudaStream_t stream
) {
    if (hidden % 8 != 0) return "suh_all_equal needs hidden % 8 == 0";
    auto err = cudaMemsetAsync(mismatch, 0, sizeof(int), stream);
    if (err == cudaSuccess && experts > 1) {
        suh_all_equal_kernel<<<experts - 1, THREADS, 0, stream>>>(suh, hidden, mismatch);
        err = cudaGetLastError();
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

// Bytes spark_ergo_grouped_prefill_fp8_tp4_v4 needs in `workspace` (v3's layout, FP4 flags included).
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags
) {
    Workspace ws;
    return int64_t(carve_workspace(nullptr, rows, top_k, experts, hidden, inter, max_rows,
                                   (flags & FLAG_SHARED_UP_SUH) != 0, &ws));
}

// Byte offsets of the 11 workspace regions (sorted_tok .. down_scales), for benchmarks and parity checks.
extern "C" void spark_ergo_grouped_prefill_fp8_v4_workspace_offsets(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags, int64_t* out
) {
    Workspace ws;
    uint8_t* base = reinterpret_cast<uint8_t*>(uintptr_t(4096));
    carve_workspace(base, rows, top_k, experts, hidden, inter, max_rows, (flags & FLAG_SHARED_UP_SUH) != 0, &ws);
    const void* regions[11] = {ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                               ws.counters, ws.rot_fp8, ws.rot_scales, ws.act_fp8, ws.down_scales};
    for (int i = 0; i < 11; ++i) out[i] = int64_t(reinterpret_cast<uintptr_t>(regions[i])) - 4096;
}

// Single-call TP4 MoE prefill, v3's contract (see spark_ergo_grouped_prefill_fp8_tp4_v3) plus the V4Flags above.
// FLAG_FP4_UP needs FLAG_SHARED_UP_SUH and no pre-rotated input. No host sync.
extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v4(
    const __nv_bfloat16* x_bf16, const int32_t* topk_ids,
    int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, int up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, int down_bits,
    const float* inv_scale_sq,
    const uint8_t* rot_fp8_in, const float* rot_scales_in,
    void* workspace, int64_t workspace_bytes,
    void* out_pack, int out_fmt, const int32_t* outlier_ch, int n_outliers,
    int flags, int max_rows, int stage_mask,
    cudaStream_t stream
) {
    if (const char* bad = check_tp4_v4_args(rows, top_k, experts, hidden, inter, stride_slots, up_bits, down_bits,
                                            out_fmt, n_outliers, outlier_ch, max_rows, flags))
        return bad;
    const bool shared = (flags & FLAG_SHARED_UP_SUH) != 0;
    const bool pre_rotated = rot_fp8_in != nullptr;
    if (pre_rotated && (!shared || rot_scales_in == nullptr))
        return "tp4_v4 pre-rotated input needs FLAG_SHARED_UP_SUH and rot_scales_in";
    const bool fp4_up = (flags & FLAG_FP4_UP) != 0;
    const bool fp4_dn = (flags & FLAG_FP4_DOWN) != 0;
    if (fp4_up && (!shared || pre_rotated))
        return "tp4_v4 FLAG_FP4_UP needs FLAG_SHARED_UP_SUH and no pre-rotated input";
    if (rows == 0) return nullptr;
    Workspace ws;
    const size_t need = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                                        max_rows, shared, &ws);
    if (workspace_bytes < int64_t(need)) return "tp4_v4 workspace too small: see spark_ergo_grouped_prefill_fp8_v4_workspace_bytes";
    const int routes = rows * top_k;
    const PrepArgs prep{topk_ids, routes, top_k, experts, max_rows, (flags & FLAG_BALANCED) ? 1 : 0,
                        ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                        ws.counters};
    const bool do_prep = (stage_mask & STAGE_PREP) != 0;
    const bool do_rot = (stage_mask & STAGE_ROT) != 0 && !pre_rotated;
    const uint8_t* rot = pre_rotated ? rot_fp8_in : ws.rot_fp8;
    const float* rot_scales = pre_rotated ? rot_scales_in : ws.rot_scales;
    // FP4 E4M3 scales behind the E2M1 operand in the same region (shared rotation: rot_rows == rows).
    uint8_t* const rot_sc4 = ws.rot_fp8 + int64_t(rows) * (hidden / 2);
    uint8_t* const act_sc4 = ws.act_fp8 + int64_t(routes) * (inter / 2);
    cudaError_t err = cudaSuccess;
    if (shared) {
        if (do_prep || do_rot) {
#if SPARK_ERGO_V4_ENABLE_FP4_MMA
            if (fp4_up) {
                prep_rotate_shared_suh<true><<<do_rot ? rows + 1 : 1, THREADS, 0, stream>>>(
                    x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, rot_sc4, hidden, prep, do_prep ? 1 : 0
                );
            } else
#endif
            {
                prep_rotate_shared_suh<false><<<do_rot ? rows + 1 : 1, THREADS, 0, stream>>>(
                    x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, nullptr, hidden, prep, do_prep ? 1 : 0
                );
            }
            err = cudaGetLastError();
        }
    } else {
        if (do_prep) {
            prep_rotate_shared_suh<false><<<1, THREADS, 0, stream>>>(x_bf16, up_suh, ws.rot_fp8, ws.rot_scales,
                                                                     nullptr, hidden, prep, 1);
            err = cudaGetLastError();
        }
        if (err == cudaSuccess && do_rot) {
            rotate_quant_permute_input_bf16_by_token<<<rows, THREADS, size_t(hidden) * sizeof(half), stream>>>(
                x_bf16, topk_ids, ws.slot_pos, up_suh, ws.rot_fp8, ws.rot_scales, top_k, hidden
            );
            err = cudaGetLastError();
        }
    }
    if (err != cudaSuccess) return cudaGetErrorString(err);
    const int fine_m = (flags & FLAG_FINE_M) ? 1 : 0;
    const int evict = (flags & FLAG_EVICT_FIRST) ? 1 : 0;
    const int capacity = int(segment_capacity(routes, experts, max_rows));
    const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters};
    if (stage_mask & STAGE_UP) {
        const int act_fmt = fp4_dn ? OUT_ACT4 : OUT_ACT;
        const ProjKernel kernel = pick_kernel(up_bits, true, act_fmt, flags);
        if (kernel == nullptr) return "tp4_v4: no up kernel for these bits / flags in this build";
        const Launch l{kernel, dim3(1, inter / BLOCK_N, capacity), launch_smem(up_bits, true, act_fmt, flags, hidden)};
        // FP4 up reads the workspace rotation (never pre-rotated); act scales: FP32 per 128 in down_scales (+ E4M3).
        err = run_projection(l, stream, rot, shared ? ws.sorted_tok : nullptr, rot_scales, fp4_up ? rot_sc4 : nullptr,
                             Projection{up_trellis, up_svh}, seg, hidden, inter, down_suh, nullptr, ws.act_fp8,
                             ws.down_scales, fp4_dn ? act_sc4 : nullptr, nullptr, nullptr, 0, 0, nullptr, 0, evict,
                             fine_m);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    if (stage_mask & STAGE_DOWN) {
        const ProjKernel kernel = pick_kernel(down_bits, false, out_fmt, flags);
        if (kernel == nullptr) return "tp4_v4: no down kernel for these bits / flags in this build";
        const int nt = down_nt(down_bits, out_fmt, flags);
        const Launch l{kernel, dim3(1, hidden / (BLOCK_N * nt), capacity),
                       launch_smem(down_bits, false, out_fmt, flags, inter)};
        err = run_projection(l, stream, ws.act_fp8, nullptr, ws.down_scales, fp4_dn ? act_sc4 : nullptr,
                             Projection{down_trellis, down_svh}, seg, inter, hidden, nullptr, inv_scale_sq, out_pack,
                             nullptr, nullptr, ws.sorted_tok, ws.sorted_slot, stride_slots,
                             out_row_bytes(out_fmt, hidden, n_outliers), outlier_ch, n_outliers, evict, fine_m);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    return nullptr;
}

// Resources of the projection kernel `flags` selects (up: OUT_ACT4 iff FLAG_FP4_DOWN; out_fmt ignored): out = {regs /
// thread, local (spill) bytes / thread, static SMEM, max threads / CTA, resident CTAs / SM at this launch's dynamic
// SMEM, dynamic SMEM bytes}.
extern "C" const char* spark_ergo_grouped_prefill_fp8_v4_kernel_info(
    int bits, int is_up, int out_fmt, int flags, int inter, int* out
) {
    if (inter % 128 != 0 || inter > MAX_INTER) return "kernel_info: bad inter";
    const int fmt = is_up ? ((flags & FLAG_FP4_DOWN) ? OUT_ACT4 : OUT_ACT) : out_fmt;
    const ProjKernel kernel = pick_kernel(bits, is_up != 0, fmt, flags);
    if (kernel == nullptr) return "kernel_info: no such kernel in this build";
    const int smem = launch_smem(bits, is_up != 0, fmt, flags, inter);
    cudaFuncAttributes attr;
    auto err = cudaFuncGetAttributes(&attr, kernel);
    if (err == cudaSuccess && smem > 48 * 1024)
        err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int blocks = 0;
    if (err == cudaSuccess) err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, THREADS, smem);
    if (err != cudaSuccess) return cudaGetErrorString(err);
    out[0] = attr.numRegs;
    out[1] = int(attr.localSizeBytes);
    out[2] = int(attr.sharedSizeBytes);
    out[3] = attr.maxThreadsPerBlock;
    out[4] = blocks;
    out[5] = smem;
    return nullptr;
}
