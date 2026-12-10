// SM121 FP8-MMA grouped EXL3 prefill, v3: the single-call TP4 path of grouped_prefill_fp8_v2.cu (left untouched for
// 0/1/0/1 A/B) with these changes, each either bit-exact against v2 or a new opt-in output format:
//
//   1. out_fmt: the down epilogue writes FP8B128 (v2 bytes, bit-exact), NVFP4B16E8 (below: straight from the FP32
//      tile, no FP8 intermediate, no FP8 -> FP4 transcode) or F32 (the exact FP32 values both quantize; reference).
//   2. FLAG_FINE_M: BLOCK_M 32 / 48 / 64 / 80 / 96 / 128 instead of 32 / 64 / 128. Note v2 already skips m-tiles past
//      a segment's rows (`m * 16 < valid_m` guards), so this removes guards, not padded MMAs.
//   3. Scalar trellis bits per projection (bit tables are per-layer uniform, kernels.build_mixedk_bit_tables): every
//      kernel is templated on BITS, so it carries 6 tiles instead of 18 and loads no per-expert bit table.
//   4. Down K-block rescale ratios s[kb - 1] / s[kb] are computed once per row in the prologue (same __fdividef, so
//      bit-exact) instead of two MUFU divides per row and K block in the K loop.
//   5. FLAG_LEAD2: wait for stage `step` only and decode its first B slice at the top of the step. Same three stages,
//      two K steps of prefetch distance instead of one; bit-exact.
//   6. Optional pre-rotated A (rot_fp8_in / rot_scales_in, shared up_suh only): STAGE_ROT becomes a no-op, so an
//      upstream fused residual-norm + rotate kernel can replace prep_rotate_shared_suh (route prep still runs).
// Fixed: BLOCK_K 64 (3 stages; -DSPARK_ERGO_V3_STAGES=4 builds the 4-stage A/B), MAXM 128 (max_rows 16..128, multiple of 16), codebook mcg (CB 1), BLOCK_N 128.
//
// NVFP4B16E8 row layout (h = hidden, h % 128 == 0; h = 8192: 4672 B, 4704 B with outliers):
//   [0, h/2)                 E2M1 codes, element e in byte e / 2, low nibble = even e        (as prefill_comm NVFP4B16)
//   [h/2, h/2 + h/16)        UE4M3 scale per 16 elements                                     (as prefill_comm NVFP4B16)
//   [h/2 + h/16, + h/128)    UE8M0 exponent E per 128 elements: G = 2^(E - 127)
//   pad up to base = round_up(h/2 + h/16 + h/128, 16): never written or read (no pad when h % 2048 == 0)
//   [base, base + 32)        8 x FP32 outlier side band when n_outliers > 0 (prefill_comm convention: unused = 0)
// decode: v[e] = e2m1(code[e]) * (e4m3(sb[e / 16]) * G[e / 128]), FP32 round-to-nearest; side band restored after.
// encode (FP32 v; side-band channels copied out, then zeroed):
//   r = gmax128 / 2688 (RN); E = max(exponent_bits(r) + (mantissa_bits(r) != 0), 1), so G >= r
//   sb = e4m3_rn_satfinite(amax16 / (6 G)); eff = e4m3(sb) * G; code = e2m1_rne(v * (1 / eff)), 0 if eff == 0
// Self-contained per 128 columns (no row scale), so each down CTA encodes its own column block. The decode of one
// 16-element group reads 8 code bytes, one UE4M3 byte and one UE8M0 byte.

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

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = 8;
constexpr int BLOCK_N = 128;
constexpr int BK = 64;
#ifndef SPARK_ERGO_V3_STAGES
#define SPARK_ERGO_V3_STAGES 3 // 4: one more cp.async stage; 2 CTAs/SM at BITS <= 3 only (bench --stages 4)
#endif
constexpr int STAGES = SPARK_ERGO_V3_STAGES;
static_assert(STAGES == 3 || STAGES == 4, "BLOCK_K 64 ring: 3 or 4 stages");
constexpr int MAXM = 128;
constexpr int MAX_INTER = 4096;
constexpr int EPI_PAD = 8;
constexpr int EPI_LD = BLOCK_N + EPI_PAD;
constexpr int EPI_ROWS = 32;
constexpr float HAD_SCALE = 0.088388347648f;
constexpr int MAX_CPW = 8;
constexpr int MAX_REG_HIDDEN = WARPS * MAX_CPW * 128; // 8192
constexpr int MAX_PREP_EXPERTS = THREADS;
constexpr int MAX_OUTLIERS = 8;
constexpr float NVFP4_GROUP_DIV = 2688.0f; // 6 * 448: the group max lands at the top of the UE4M3 x E2M1 range

// spark_ergo_grouped_prefill_fp8_tp4_v3 `flags` (bits 1..8 as in v2; BLOCK_K64 is implied and ignored).
enum V3Flags {
    FLAG_SHARED_UP_SUH = 1,
    FLAG_EVICT_FIRST = 2, // weight copies carry the L2::256B prefetch hint
    FLAG_BLOCK_K64 = 4,
    FLAG_BALANCED = 8,
    FLAG_FINE_M = 16,
    FLAG_LEAD2 = 32,
};
enum V3Stages { STAGE_PREP = 1, STAGE_ROT = 2, STAGE_UP = 4, STAGE_DOWN = 8, STAGE_ALL = 15 };
// Down epilogue formats; codes follow prefill_comm_kernels.cu (FP8B128 = 0, ..., NVFP4B16 = 3, BF16 = 8).
enum OutFmt { OUT_FP8B128 = 0, OUT_NVFP4B16E8 = 4, OUT_F32 = 9, OUT_ACT = -1 /* up: act_fp8 + down_scales */ };

__host__ __device__ constexpr int64_t nvfp4b16e8_base_bytes(int h) {
    return (int64_t(h) / 2 + h / 16 + h / 128 + 15) / 16 * 16;
}

__host__ __device__ constexpr int64_t out_row_bytes(int fmt, int h, int n_outliers) {
    return fmt == OUT_FP8B128 ? int64_t(h) + (h / 128) * 4
         : fmt == OUT_NVFP4B16E8 ? nvfp4b16e8_base_bytes(h) + (n_outliers > 0 ? 4 * MAX_OUTLIERS : 0)
         : fmt == OUT_F32 ? 4 * int64_t(h) : -1;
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

// Pipeline SMEM: STAGES x (A tile MAXM x BK bytes + B tile, BK / 16 x BLOCK_N / 16 trellis tiles of 32 * BITS bytes).
__host__ __device__ constexpr int pipe_smem_bytes(int bits) {
    return STAGES * (MAXM * BK + (BK / 16) * (BLOCK_N / 16) * 32 * bits);
}

// Dynamic SMEM of one projection launch: pipeline + row scales (down: rescale ratios) [MAXM][kb] + scatter rows.
__host__ __device__ constexpr int proj_smem_bytes(int bits, int kb_count) {
    return pipe_smem_bytes(bits) + MAXM * (kb_count + 1) * int(sizeof(float));
}

// Smallest segment row count each tile is dispatched for (either policy), so m-tiles below it skip their guard.
// Fine: 1..32, 33..48, 49..64, 65..80, 81..96, 97..128. Coarse: 1..32, 33..64, 65..128.
__host__ __device__ constexpr int min_valid(int block_m) {
    return block_m == 128 ? 65 : block_m == 96 ? 81 : block_m == 80 ? 65 : block_m >= 48 ? 33 : 1;
}

// BK 64: two rows share a 128-byte bank line, so XOR with row bits 1..2 gives 8 rows 8 distinct 16-byte slots.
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

// E2M1 {0, .5, 1, 1.5, 2, 3, 4, 6}: round-to-nearest-even on |x| (ties to the even code), saturating, never -0.
// Same codes as prefill_comm_kernels.cu e2m1_encode for every non-NaN x.
__device__ __forceinline__ uint32_t e2m1_code(float x) {
    const float a = fabsf(x);
    const uint32_t idx = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) + uint32_t(a >= 1.75f) +
                         uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.0f);
    return idx | ((x < 0.0f && idx) ? 8u : 0u);
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

// Warp-wide EXL3 A-operand K-permutation + E4M3 convert of one 128-wide chunk (unchanged from v2).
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

// One 128-column block n0 / 128 of a row -> NVFP4B16E8 (lane holds columns n0 + 4 lane .. + 3). own_mask bit k is set
// iff outlier channel ol_ch[k] lies in this block (CTA-uniform); the n0 == 0 block zeroes side-band slots >= ol_n.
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

// 16-byte global -> shared copy with the L2::256B prefetch hint (createpolicy.fractional.L2::evict_first raises
// CUDA_ERROR_ILLEGAL_INSTRUCTION on GB10 sm_121a).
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

// up output -> had128 * up_svh -> ReLU^2 * down_suh -> had128: the down projection's rotated A chunk, in FP32.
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

// Block-128 E4M3 quant of one activated chunk straight into the down projection's K-permuted A row.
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

// Per-route TP4 rotation (fallback when up_suh differs between experts), unchanged from v2.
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

    extern __shared__ __align__(16) half sh_tok[]; // hidden halfs (16 KiB for H=8192)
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
        if (exp < 0 || dst < 0) continue; // block-uniform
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
            if (c < num_chunks) { // warp-uniform, so the shuffles below are safe
                const half2 a = u32_as_h2(p0[i]);
                const half2 b = u32_as_h2(p1[i]);
                const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
                const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
                reinterpret_cast<uint32_t*>(dst_row + (c << 7))[lane] = permute_cvt_e4m3x4(qa, qb, lane);
            }
        }
        if (tid == 0) row_scales[dst] = scale;
        __syncthreads(); // smax is rewritten by the next route
    }
}

// Shared up_suh: rotate + quantize token `tok` once into rot_fp8[tok] / row_scales[tok] (unchanged from v2). A
// caller-supplied pre-rotated A (rot_fp8_in) must hold exactly these bytes: E4M3 of half(had128(half(x) * suh)) /
// (row amax / 240) in the EXL3 A K-permutation, one FP32 scale (row amax / 240) per token.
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
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(x_row + col) + lane); // 4 bf16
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
        if (c < num_chunks) { // warp-uniform, so the shuffles below are safe
            const half2 a = u32_as_h2(p0[i]);
            const half2 b = u32_as_h2(p1[i]);
            const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
            const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
            reinterpret_cast<uint32_t*>(dst_row + (c << 7))[lane] = permute_cvt_e4m3x4(qa, qb, lane);
        }
    }
    if (tid == 0) row_scales[tok] = scale;
}

struct PrepArgs {
    const int32_t* ids; // [routes] expert per flattened (token, k) route; outside [0, experts) = skipped
    int routes;
    int top_k;
    int experts;
    int max_rows;
    int balanced;
    int32_t* sorted_tok;  // [routes] token of each sorted row
    int32_t* sorted_slot; // [routes] pack slot (k + 1) of each sorted row
    int32_t* slot_pos;    // [routes] sorted row of each route, -1 if skipped
    int32_t* seg_expert;  // [capacity]
    int32_t* seg_start;
    int32_t* seg_len;
    int32_t* counters;    // [0] segments, [1] valid routes
};

// Device route prep in one CTA (unchanged from v2): stable counting sort of the routes by expert plus the segment
// table. An expert with c routes gets ceil(c / L) segments of L rows (the last one shorter): L = max_rows, or
// (balanced) ceil(c / ceil(c / max_rows)) rounded up to 16, capped at max_rows.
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

// Block 0: route prep (when do_prep). Blocks 1..rows: shared-up_suh rotation of token blockIdx.x - 1.
__global__ __launch_bounds__(THREADS) void prep_rotate_shared_suh(
    const __nv_bfloat16* __restrict__ x, const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ rot_fp8, float* __restrict__ rot_scales, int hidden,
    PrepArgs prep, int do_prep
) {
    if (blockIdx.x == 0) {
        if (do_prep) route_prep_block(prep);
        return;
    }
    rotate_token_shared_suh(x, up_suh[0], rot_fp8, rot_scales, int(blockIdx.x) - 1, hidden);
}

template <int BITS, int BLOCK_M, bool IS_UP, int OUT, bool LEAD2>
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
    constexpr int EPI_MT = EPI_ROWS / 16;
    constexpr int A_LOAD_ITERS = (BLOCK_M * A_CH + THREADS - 1) / THREADS;
    constexpr int B_INT4_TOTAL = B_STAGE_U16 / 8;
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_U16 / 8;
    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM, "tile exceeds the kernel's SMEM plan");
    static_assert(B_INT4_TOTAL <= THREADS, "one B copy per thread per stage");
    static_assert(STAGES * (A_STAGE_BYTES + 2 * B_STAGE_U16) <= PIPE_SMEM, "stage ring exceeds the pipeline SMEM");
    static_assert(EPI_ROWS * EPI_LD * int(sizeof(float)) <= PIPE_SMEM, "epilogue tile must fit in the pipeline SMEM");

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

    auto issue_stage = [&](int step, int stage) {
        if (step < k_steps) {
            uint8_t* dst_a = sh_a + stage * A_STAGE_BYTES;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) {
                if (a_src[i]) cp_async(dst_a + a_dst[i], a_src[i] + step * BK);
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

    // Plain loads behind the prologue copies. Down: one thread per row computes that row's rescale ratios with the
    // same __fdividef v2 runs in its K loop. Visible after the barrier below.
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

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const int g = lane >> 2; // accumulator rows: c0, c1 -> m * 16 + g; c2, c3 -> m * 16 + g + 8

    // B(stage, sub) -> this warp's E4M3 fragments {b0_n0, b1_n0, b0_n1, b1_n1}: 16 columns x 32 K.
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

    cp_async_wait<STAGES - 2>();
    __syncthreads();
    uint32_t b_cur[4] = {0u, 0u, 0u, 0u};
    if constexpr (!LEAD2) dq_b(0, 0, b_cur);

    for (int step = 0; step < k_steps; ++step) {
        // LEAD2: stage `step` landed (step + 1 may still be in flight). v2: STAGES - 3 pending allowed, so step + 1
        // landed too, because the last slice of this step decodes its first B slice.
        if constexpr (LEAD2) cp_async_wait<STAGES - 2>();
        else cp_async_wait<STAGES - 3>();
        __syncthreads();
        // Every warp is past step - 1, the last reader of stage (step - 1) % STAGES: refill it with step + STAGES - 1.
        issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);

        if constexpr (!IS_UP) {
            // acc stays in units of the current K block's scale: acc = acc * (s_prev / s_cur) + P_cur.
            if (step > 0 && step % STEPS_PER_KB == 0) {
                const int kb = step / STEPS_PER_KB;
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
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
        }

        const int stage = step % STAGES;
        if constexpr (LEAD2) dq_b(stage, 0, b_cur);
        const uint8_t* cur_a = sh_a + stage * A_STAGE_BYTES;
        #pragma unroll
        for (int sub = 0; sub < SUBS; ++sub) {
            // The next 32-deep B decode is independent of these MMAs. v2 order: the last slice decodes the next
            // stage's first slice (the last step re-decodes its own resident stage, unused).
            uint32_t b_next[4] = {0u, 0u, 0u, 0u};
            if (sub + 1 < SUBS) dq_b(stage, sub + 1, b_next);
            else if constexpr (!LEAD2) dq_b(min(step + 1, k_steps - 1) % STAGES, 0, b_next);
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
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) b_cur[i] = b_next[i];
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // EPI_ROWS-row epilogue rounds in the pipeline SMEM (the last round of an odd M_TILES holds one m-tile). Raw
    // accumulators are staged and the row scale is applied on read-back with __fmul_rn, as in v2.
    float* sh_tile = reinterpret_cast<float*>(smem);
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
        for (int pass = 0; pass < EPI_ROWS / WARPS; ++pass) {
            const int lr = warp + pass * WARPS;
            const int row = m0 * 16 + lr;
            if (row < valid_m) {
                // Up: the row scale. Down: the last K block's scale (acc is in its units).
                const float s = sh_sc[row * kb_count + kb_count - 1];
                const float4 a = reinterpret_cast<const float4*>(sh_tile + lr * EPI_LD)[lane];
                const float4 v = {__fmul_rn(a.x, s), __fmul_rn(a.y, s), __fmul_rn(a.z, s), __fmul_rn(a.w, s)};
                if constexpr (IS_UP) {
                    // row is warp-uniform, so the shuffles in store_act_fp8_b128 see all 32 lanes.
                    const int64_t r = first + row;
                    store_act_fp8_b128(static_cast<uint8_t*>(output) + r * N + n0,
                                       out_scales + r * (N >> 7) + (n0 >> 7),
                                       activate_up_fp32(v, svh4, dsuh4, lane), lane);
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

// One CTA = one segment (blockIdx.z) x one BLOCK_N column block (blockIdx.y). CTAs past the segment count exit.
template <int BITS, bool IS_UP, int OUT, bool LEAD2>
__global__ __launch_bounds__(THREADS, 2) void grouped_fp8_projection_v3(
    const uint8_t* __restrict__ input_fp8,
    const int32_t* __restrict__ a_rows,
    const float* __restrict__ row_scales,
    Projection proj,
    Segments seg,
    int K, int N,
    const half* const* __restrict__ down_suh,
    const float* __restrict__ inv_scale_sq,
    void* __restrict__ output,
    float* __restrict__ out_scales,
    const int32_t* __restrict__ scatter_tokens,
    const int32_t* __restrict__ scatter_slots,
    int stride_slots,
    int64_t out_bytes,
    const int32_t* __restrict__ ol_ch,
    int ol_n,
    int evict_first,
    int fine_m
) {
    const int segment = blockIdx.z;
    if (segment >= *seg.count) return;
    const int expert = seg.expert[segment];
    const int first = seg.start[segment];
    const int count = seg.len[segment];
    const int col = blockIdx.y * BLOCK_N;
    const uint16_t* b_ptr = proj.trellis[expert];
    const half* svh_ptr = proj.svh[expert] + col;
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;
    const float inv_sq = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;
    const bool evict = evict_first != 0;

#define SPARK_ERGO_V3_TILE(BM)                                                                                      \
    fp8_gemm_tile<BITS, BM, IS_UP, OUT, LEAD2>(input_fp8, a_rows, row_scales, b_ptr, svh_ptr, down_suh_ptr, inv_sq, \
        output, out_scales, scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, first, count, K, N, \
        col, evict)
    if (fine_m) {
        if (count > 96) SPARK_ERGO_V3_TILE(128);
        else if (count > 80) SPARK_ERGO_V3_TILE(96);
        else if (count > 64) SPARK_ERGO_V3_TILE(80);
        else if (count > 48) SPARK_ERGO_V3_TILE(64);
        else if (count > 32) SPARK_ERGO_V3_TILE(48);
        else SPARK_ERGO_V3_TILE(32);
    } else {
        if (count > 64) SPARK_ERGO_V3_TILE(128);
        else if (count > 32) SPARK_ERGO_V3_TILE(64);
        else SPARK_ERGO_V3_TILE(32);
    }
#undef SPARK_ERGO_V3_TILE
}

using ProjKernel = void (*)(
    const uint8_t*, const int32_t*, const float*, Projection, Segments, int, int, const half* const*, const float*,
    void*, float*, const int32_t*, const int32_t*, int, int64_t, const int32_t*, int, int, int
);

template <int BITS, bool IS_UP, int OUT>
ProjKernel pick_lead(bool lead2) {
    return lead2 ? grouped_fp8_projection_v3<BITS, IS_UP, OUT, true> : grouped_fp8_projection_v3<BITS, IS_UP, OUT, false>;
}

template <int BITS>
ProjKernel pick_bits_kernel(bool is_up, int out_fmt, bool lead2) {
    if (is_up) return pick_lead<BITS, true, OUT_ACT>(lead2);
    if (out_fmt == OUT_FP8B128) return pick_lead<BITS, false, OUT_FP8B128>(lead2);
    if (out_fmt == OUT_NVFP4B16E8) return pick_lead<BITS, false, OUT_NVFP4B16E8>(lead2);
    if (out_fmt == OUT_F32) return grouped_fp8_projection_v3<BITS, false, OUT_F32, false>; // reference: v2 order only
    return nullptr;
}

ProjKernel pick_kernel(int bits, bool is_up, int out_fmt, bool lead2) {
    switch (bits) {
        case 2: return pick_bits_kernel<2>(is_up, out_fmt, lead2);
        case 3: return pick_bits_kernel<3>(is_up, out_fmt, lead2);
        case 4: return pick_bits_kernel<4>(is_up, out_fmt, lead2);
        default: return nullptr;
    }
}

struct Launch {
    ProjKernel kernel;
    dim3 grid;
    int smem;
};

cudaError_t run_projection(
    const Launch& l, cudaStream_t stream,
    const uint8_t* input_fp8, const int32_t* a_rows, const float* row_scales, Projection proj, Segments seg,
    int K, int N, const half* const* down_suh, const float* inv_scale_sq, void* output, float* out_scales,
    const int32_t* scatter_tokens, const int32_t* scatter_slots, int stride_slots, int64_t out_bytes,
    const int32_t* ol_ch, int ol_n, int evict_first, int fine_m
) {
    if (l.smem > 48 * 1024) {
        const auto err = cudaFuncSetAttribute(l.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, l.smem);
        if (err != cudaSuccess) return err;
    }
    l.kernel<<<l.grid, THREADS, l.smem, stream>>>(
        input_fp8, a_rows, row_scales, proj, seg, K, N, down_suh, inv_scale_sq, output, out_scales,
        scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, evict_first, fine_m
    );
    return cudaGetLastError();
}

// Any expert's up_suh differing bitwise from expert 0's sets *mismatch (zeroed by the caller).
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
    uint8_t* rot_fp8;   // [shared ? rows : routes, hidden]
    float* rot_scales;  // [shared ? rows : routes]
    uint8_t* act_fp8;   // [routes, inter]
    float* down_scales; // [routes, inter / 128]
};

// Same regions, order and 256-byte alignment as v2's carve_workspace; base == nullptr only sizes it.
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

const char* check_tp4_v3_args(int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
                              int up_bits, int down_bits, int out_fmt, int n_outliers, const int32_t* outlier_ch,
                              int max_rows) {
    if (rows < 0 || top_k < 1 || experts < 1 || stride_slots < top_k + 1) return "tp4_v3: bad rows / top_k / experts / stride_slots";
    if (experts > MAX_PREP_EXPERTS) return "tp4_v3 route prep needs experts <= 256";
    if (hidden % 128 != 0 || hidden > MAX_REG_HIDDEN || inter % 128 != 0 || inter > MAX_INTER)
        return "tp4_v3 needs hidden % 128 == 0, hidden <= 8192, inter % 128 == 0 and inter <= 4096";
    if (up_bits < 2 || up_bits > 4 || down_bits < 2 || down_bits > 4) return "tp4_v3 trellis bits must be 2, 3 or 4";
    if (max_rows < 16 || max_rows > MAXM || max_rows % 16 != 0) return "tp4_v3 max_rows must be 16..128, a multiple of 16";
    if (out_row_bytes(out_fmt, hidden, 0) < 0) return "tp4_v3 out_fmt must be 0 (fp8b128), 4 (nvfp4b16e8) or 9 (f32)";
    if (n_outliers < 0 || n_outliers > MAX_OUTLIERS) return "tp4_v3: at most 8 outlier channels";
    if (n_outliers > 0 && (out_fmt != OUT_NVFP4B16E8 || outlier_ch == nullptr))
        return "tp4_v3 outlier side band needs out_fmt nvfp4b16e8 and a device outlier_ch array";
    if (segment_capacity(int64_t(rows) * top_k, experts, max_rows) > 65535) return "tp4_v3: too many segments for gridDim.z";
    return nullptr;
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// v3 exports.
// ------------------------------------------------------------------------------------------------------------------

// Bytes of one out_pack row for out_fmt (0 fp8b128, 4 nvfp4b16e8, 9 f32); -1 for an unknown format.
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v3_row_bytes(int out_fmt, int hidden, int n_outliers) {
    return out_row_bytes(out_fmt, hidden, n_outliers);
}

// *mismatch = 0 iff every expert's up_suh row is bitwise equal to expert 0's (as v2).
extern "C" const char* spark_ergo_grouped_prefill_fp8_v3_suh_all_equal(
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

// Bytes spark_ergo_grouped_prefill_fp8_tp4_v3 needs in `workspace` (same layout as v2).
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v3_workspace_bytes(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags
) {
    Workspace ws;
    return int64_t(carve_workspace(nullptr, rows, top_k, experts, hidden, inter, max_rows,
                                   (flags & FLAG_SHARED_UP_SUH) != 0, &ws));
}

// Byte offsets of the 11 workspace regions (sorted_tok .. down_scales), for benchmarks and parity checks.
extern "C" void spark_ergo_grouped_prefill_fp8_v3_workspace_offsets(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags, int64_t* out
) {
    Workspace ws;
    uint8_t* base = reinterpret_cast<uint8_t*>(uintptr_t(4096)); // nonzero so take() returns offsets
    carve_workspace(base, rows, top_k, experts, hidden, inter, max_rows, (flags & FLAG_SHARED_UP_SUH) != 0, &ws);
    const void* regions[11] = {ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                               ws.counters, ws.rot_fp8, ws.rot_scales, ws.act_fp8, ws.down_scales};
    for (int i = 0; i < 11; ++i) out[i] = int64_t(reinterpret_cast<uintptr_t>(regions[i])) - 4096;
}

// Single-call TP4 MoE prefill: route prep + rotation + up + down, scattering rows into out_pack[t, k + 1] in out_fmt
// (row bytes: spark_ergo_grouped_prefill_fp8_v3_row_bytes). x_bf16 [rows, hidden]; topk_ids [rows, top_k] int32 (ids
// outside [0, experts) are skipped and their pack rows left untouched). up_bits / down_bits: trellis bits per weight
// (2..4, the same for every expert of the projection). rot_fp8_in / rot_scales_in: optional pre-rotated A (needs
// FLAG_SHARED_UP_SUH; see rotate_token_shared_suh for the exact bytes). outlier_ch: device int32 [n_outliers] side-band
// channels (nvfp4b16e8 only). No host sync. flags: V3Flags; stage_mask: V3Stages (later stages reuse the workspace).
extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v3(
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
    if (const char* bad = check_tp4_v3_args(rows, top_k, experts, hidden, inter, stride_slots, up_bits, down_bits,
                                            out_fmt, n_outliers, outlier_ch, max_rows))
        return bad;
    const bool shared = (flags & FLAG_SHARED_UP_SUH) != 0;
    const bool pre_rotated = rot_fp8_in != nullptr;
    if (pre_rotated && (!shared || rot_scales_in == nullptr))
        return "tp4_v3 pre-rotated input needs FLAG_SHARED_UP_SUH and rot_scales_in";
    if (rows == 0) return nullptr;
    Workspace ws;
    const size_t need = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                                        max_rows, shared, &ws);
    if (workspace_bytes < int64_t(need)) return "tp4_v3 workspace too small: see spark_ergo_grouped_prefill_fp8_v3_workspace_bytes";
    const int routes = rows * top_k;
    const PrepArgs prep{topk_ids, routes, top_k, experts, max_rows, (flags & FLAG_BALANCED) ? 1 : 0,
                        ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                        ws.counters};
    const bool do_prep = (stage_mask & STAGE_PREP) != 0;
    const bool do_rot = (stage_mask & STAGE_ROT) != 0 && !pre_rotated;
    const uint8_t* rot = pre_rotated ? rot_fp8_in : ws.rot_fp8;
    const float* rot_scales = pre_rotated ? rot_scales_in : ws.rot_scales;
    cudaError_t err = cudaSuccess;
    if (shared) {
        if (do_prep || do_rot) {
            prep_rotate_shared_suh<<<do_rot ? rows + 1 : 1, THREADS, 0, stream>>>(
                x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, hidden, prep, do_prep ? 1 : 0
            );
            err = cudaGetLastError();
        }
    } else {
        if (do_prep) {
            prep_rotate_shared_suh<<<1, THREADS, 0, stream>>>(x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, hidden, prep, 1);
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
    const bool lead2 = (flags & FLAG_LEAD2) != 0;
    const int fine_m = (flags & FLAG_FINE_M) ? 1 : 0;
    const int evict = (flags & FLAG_EVICT_FIRST) ? 1 : 0;
    const int capacity = int(segment_capacity(routes, experts, max_rows));
    const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters};
    if (stage_mask & STAGE_UP) {
        const Launch l{pick_kernel(up_bits, true, OUT_ACT, lead2), dim3(1, inter / BLOCK_N, capacity),
                       proj_smem_bytes(up_bits, 1)};
        err = run_projection(l, stream, rot, shared ? ws.sorted_tok : nullptr, rot_scales,
                             Projection{up_trellis, up_svh}, seg, hidden, inter, down_suh, nullptr, ws.act_fp8,
                             ws.down_scales, nullptr, nullptr, 0, 0, nullptr, 0, evict, fine_m);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    if (stage_mask & STAGE_DOWN) {
        const Launch l{pick_kernel(down_bits, false, out_fmt, lead2), dim3(1, hidden / BLOCK_N, capacity),
                       proj_smem_bytes(down_bits, inter / 128)};
        err = run_projection(l, stream, ws.act_fp8, nullptr, ws.down_scales, Projection{down_trellis, down_svh}, seg,
                             inter, hidden, nullptr, inv_scale_sq, out_pack, nullptr, ws.sorted_tok, ws.sorted_slot,
                             stride_slots, out_row_bytes(out_fmt, hidden, n_outliers), outlier_ch, n_outliers, evict,
                             fine_m);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    return nullptr;
}

// Resources of one projection kernel on this device: out = {regs/thread, local (spill) bytes/thread, static SMEM,
// max threads/CTA, resident CTAs/SM at this launch's dynamic SMEM, dynamic SMEM bytes}.
extern "C" const char* spark_ergo_grouped_prefill_fp8_v3_kernel_info(
    int bits, int is_up, int out_fmt, int lead2, int inter, int* out
) {
    const ProjKernel kernel = pick_kernel(bits, is_up != 0, out_fmt, lead2 != 0);
    if (kernel == nullptr || inter % 128 != 0 || inter > MAX_INTER) return "kernel_info: bad variant";
    const int smem = proj_smem_bytes(bits, is_up ? 1 : inter / 128);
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
