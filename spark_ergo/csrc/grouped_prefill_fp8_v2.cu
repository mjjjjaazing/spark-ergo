// SM121 FP8-MMA grouped EXL3 prefill, v2.
//
// Drop-in: exports every symbol of libgrouped_prefill_fp8.so with the same signature and per-route results, so
// pointing grouped_prefill.py at libgrouped_prefill_fp8_v2.so A/B-tests the v2 GEMM through the old Python path
// (spark_ergo_grouped_prefill_fp8_v2_set_dropin_flags picks its evict-first / BLOCK_K options).
//
// New single-call TP4 path, spark_ergo_grouped_prefill_fp8_tp4_v2:
//   - device route prep: stable counting sort by expert (same order as torch.argsort(stable=True)) plus a segment
//     table, run by block 0 of the rotation grid so it overlaps the rotation,
//   - shared up_suh (all experts' up_suh bit-identical, checked once per layer with
//     spark_ergo_grouped_prefill_fp8_v2_suh_all_equal): x is rotated + quantized once per token into
//     rot_fp8 [rows, hidden] and the up GEMM gathers its A rows by sorted token (indexed A). Every route of a token
//     had the same rotated row and scale before, so the outputs are bit-identical to the per-route rotation,
//   - segments of up to 128 or 160 rows, fixed or balanced in 16-row steps,
//   - optional L2::evict_first weight streaming and BLOCK_K = 64 (3-stage) K loop.
// Per-route outputs do not depend on route order, segmentation, BLOCK_M, BLOCK_K or cache hints: every option is
// bit-exact against v1.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/hadamard_inner.cuh"

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = 8;
constexpr int BLOCK_N = 128;
// The v1 ABI's row_ends / segment_ends describe 128-row segments.
constexpr int LEGACY_SEGMENT_ROWS = 128;
// Down K = inter: row_scales take BLOCK_M * inter / 128 floats of SMEM.
constexpr int MAX_INTER = 4096;
// Epilogue staging rows are padded by EPI_PAD floats so the float2 accumulator stores never share a bank inside
// a half-warp. EPI_ROWS rows (two m-tiles) per barrier pair.
constexpr int EPI_PAD = 8;
constexpr int EPI_LD = BLOCK_N + EPI_PAD;
constexpr int EPI_ROWS = 32;
constexpr float HAD_SCALE = 0.088388347648f;
// Register-resident row kernels: each warp holds up to MAX_CPW 128-wide chunks (4 values per lane).
constexpr int MAX_CPW = 8;
constexpr int MAX_REG_HIDDEN = WARPS * MAX_CPW * 128; // 8192
// Route prep: one thread per expert.
constexpr int MAX_PREP_EXPERTS = THREADS;

enum OutputType { FP16 = 0, BF16 = 1, FP32 = 2 };

// spark_ergo_grouped_prefill_fp8_tp4_v2 `flags`.
enum V2Flags {
    FLAG_SHARED_UP_SUH = 1, // rotate once per token, indexed-A up GEMM
    FLAG_EVICT_FIRST = 2,   // stream trellis weights with an L2::evict_first policy
    FLAG_BLOCK_K64 = 4,     // 64-deep K stages (3 stages) instead of 32-deep (5 stages)
    FLAG_BALANCED = 8,      // split an expert's routes into equal 16-row-multiple segments
};
// spark_ergo_grouped_prefill_fp8_tp4_v2 `stage_mask`, so a benchmark can time each stage alone.
enum V2Stages { STAGE_PREP = 1, STAGE_ROT = 2, STAGE_UP = 4, STAGE_DOWN = 8, STAGE_ALL = 15 };

// Options the drop-in v1 entry points run with (EVICT_FIRST / BLOCK_K64 only).
int g_dropin_flags = FLAG_EVICT_FIRST;

struct Projection {
    const uint16_t* const* trellis;
    const half* const* suh;
    const half* const* svh;
    const int* bits_x2;
};

// Work segments of one grouped projection. v2: an explicit table (expert, first sorted row, rows) with a device
// segment count. Legacy (expert == nullptr): v1's row_ends / segment_ends with 128-row segments.
struct Segments {
    const int32_t* expert;
    const int32_t* start;
    const int32_t* len;
    const int32_t* count;
    const int64_t* row_ends;
    const int64_t* segment_ends;
    int experts;
};

__host__ __device__ constexpr int stages_for(int bk) { return bk == 64 ? 3 : 5; }

// Pipeline SMEM of one kernel: STAGES x (A tile of MAXM rows x BK bytes + B tile at the widest 4-bit trellis).
// The CTA's row scales and scatter destinations follow at this offset.
__host__ __device__ constexpr int pipe_smem_bytes(int bk, int maxm) {
    return stages_for(bk) * (maxm * bk + (bk / 16) * (BLOCK_N / 16) * (16 * 4) * 2);
}

// Dynamic SMEM of one projection launch: pipeline + row scales [MAXM][kb_count] + scatter rows [MAXM].
__host__ __device__ constexpr int proj_smem_bytes(int bk, int maxm, int kb_count) {
    return pipe_smem_bytes(bk, maxm) + maxm * (kb_count + 1) * int(sizeof(float));
}

// Rows of a full tile: grouped_fp8_projection runs BLOCK_M 160 / 128 / 64 / 32 only for count > 128 / > 64 /
// > 32 / >= 1, so m-tiles below MIN_VALID always hold rows and their guards fold away.
__host__ __device__ constexpr int min_valid(int block_m) {
    return block_m == 160 ? 129 : block_m == 128 ? 65 : block_m == 64 ? 33 : 1;
}

// A stage rows are BK bytes: 2 (BK 32) or 4 (BK 64) 16-byte chunks. One ldmatrix phase reads 8 consecutive rows
// x 16 B. BK 32: XOR with row bit 2 puts rows r and r + 4 on different banks. BK 64: two rows share a 128-byte
// bank line, so XOR with row bits 1..2 gives the 8 rows 8 distinct 16-byte slots.
template <int BK>
__device__ __forceinline__ int a_swz(int r, int c) {
    if constexpr (BK == 64) return c ^ ((r >> 1) & 3);
    else return c ^ ((r >> 2) & 1);
}

__device__ __forceinline__ uint32_t cvt_2half2_to_e4m3x4(half2 a, half2 b) {
    uint16_t lo, hi;
    uint32_t a_u = *reinterpret_cast<const uint32_t*>(&a);
    uint32_t b_u = *reinterpret_cast<const uint32_t*>(&b);
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(a_u));
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(b_u));
    return (uint32_t(hi) << 16) | uint32_t(lo);
}

__device__ __forceinline__ float4 e4m3x4_to_float4(uint32_t packed) {
    uint16_t lo = uint16_t(packed & 0xffffu);
    uint16_t hi = uint16_t(packed >> 16);
    uint32_t h0_u, h1_u;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_u) : "h"(lo));
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_u) : "h"(hi));
    half2 h0 = *reinterpret_cast<const half2*>(&h0_u);
    half2 h1 = *reinterpret_cast<const half2*>(&h1_u);
    return {__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1)};
}

__device__ __forceinline__ float4 cvt_e4m3x4_to_4floats(uint32_t packed, float sc) {
    const float4 q = e4m3x4_to_float4(packed);
    return {q.x * sc, q.y * sc, q.z * sc, q.w * sc};
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }
__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Warp-wide EXL3 A-operand K-permutation + E4M3 convert of one 128-wide chunk. Lane L holds pre-scaled halves
// 4L..4L+3 as (qa = 4L,4L+1; qb = 4L+2,4L+3). Within each 16-element block b, output word t holds elements
// (2t, 2t+1, 2t+8, 2t+9), so lane L = 4b + t gathers those half2 pairs from lanes 4b + t/2 and 4b + 2 + t/2.
__device__ __forceinline__ uint32_t permute_cvt_e4m3x4(uint32_t qa, uint32_t qb, int lane) {
    const int src_lo = (lane & ~3) | ((lane & 3) >> 1);
    const bool odd = lane & 1;
    const uint32_t lo_a = __shfl_sync(0xffffffff, qa, src_lo);
    const uint32_t lo_b = __shfl_sync(0xffffffff, qb, src_lo);
    const uint32_t hi_a = __shfl_sync(0xffffffff, qa, src_lo + 2);
    const uint32_t hi_b = __shfl_sync(0xffffffff, qb, src_lo + 2);
    return cvt_2half2_to_e4m3x4(u32_as_h2(odd ? lo_b : lo_a), u32_as_h2(odd ? hi_b : hi_a));
}

// Deterministic block-wide sum: every thread adds the 8 warp partials in the same order.
__device__ __forceinline__ float block_sum(float v, float* red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) t += red[w];
    __syncthreads();
    return t;
}

__device__ __forceinline__ void store_fp8_b128_warp(
    uint8_t* dst_row, int hidden, int col, float4 val, int lane
) {
    float amax = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    const float sc = (amax > 1e-12f) ? (amax / 240.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    uint32_t q = cvt_2half2_to_e4m3x4(
        __floats2half2_rn(val.x * inv_sc, val.y * inv_sc),
        __floats2half2_rn(val.z * inv_sc, val.w * inv_sc)
    );
    reinterpret_cast<uint32_t*>(dst_row + col)[lane] = q;
    if (lane == 0) {
        *reinterpret_cast<float*>(dst_row + hidden + (col >> 7) * 4) = sc;
    }
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_x4_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// 16-byte global -> shared copy with L2::256B prefetch hint (createpolicy.fractional.L2::evict_first
// triggers CUDA_ERROR_ILLEGAL_INSTRUCTION on GB10 sm_121a).
__device__ __forceinline__ void copy_streaming_weight(void* dst, const void* src, uint64_t /*policy*/) {
    const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                 :: "r"(address), "l"(src) : "memory");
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

__device__ __forceinline__ void store_output_f4(void* output, OutputType type, int64_t index, float4 value) {
    if (type == FP32) {
        reinterpret_cast<float4*>(output)[index / 4] = value;
    } else if (type == BF16) {
        auto* dst = reinterpret_cast<__nv_bfloat162*>(output) + index / 2;
        dst[0] = __floats2bfloat162_rn(value.x, value.y);
        dst[1] = __floats2bfloat162_rn(value.z, value.w);
    } else {
        auto* dst = reinterpret_cast<half4*>(output) + index / 4;
        *dst = {__floats2half2_rn(value.x, value.y), __floats2half2_rn(value.z, value.w)};
    }
}

// v1 Kernel 1 (compact EP path, unchanged): per-route Hadamard-128 rotation + row amax + E4M3 + K-permutation.
__global__ __launch_bounds__(THREADS) void rotate_quant_permute_input(
    const half* __restrict__ x,
    const int32_t* __restrict__ valid_tokens,
    const int32_t* __restrict__ valid_experts,
    const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ row_scales,
    int num_valid,
    int hidden
) {
    const int s = blockIdx.x;
    if (s >= num_valid) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = valid_tokens[s];
    const int exp = valid_experts[s];
    const half* x_row = x + int64_t(tok) * hidden;
    const half* suh_row = up_suh[exp];

    extern __shared__ half sh_rot[]; // hidden halfs (16 KiB for H=8192)
    float local_amax = 0.0f;
    const int num_chunks = hidden / 128;
    for (int c = warp; c < num_chunks; c += WARPS) {
        const int col = c * 128;
        had_hf_r_128_inner<true, false>(x_row + col, sh_rot + col, suh_row + col, HAD_SCALE);
        half4 v = reinterpret_cast<const half4*>(sh_rot + col)[lane];
        local_amax = fmaxf(local_amax, fabsf(__low2float(v.x)));
        local_amax = fmaxf(local_amax, fabsf(__high2float(v.x)));
        local_amax = fmaxf(local_amax, fabsf(__low2float(v.y)));
        local_amax = fmaxf(local_amax, fabsf(__high2float(v.y)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffff, local_amax, off));
    }
    __shared__ float smax[WARPS];
    if (lane == 0) smax[warp] = local_amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
        smax[0] = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
        row_scales[s] = smax[0];
    }
    __syncthreads();
    const float inv_scale = 1.0f / smax[0];

    uint8_t* dst = out_fp8 + int64_t(s) * hidden;
    const int num_blks = hidden / 16;
    for (int blk = tid; blk < num_blks; blk += THREADS) {
        const half* src = sh_rot + blk * 16;
        uint32_t* d = reinterpret_cast<uint32_t*>(dst + blk * 16);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            half2 h01 = __floats2half2_rn(__half2float(src[2 * t]) * inv_scale, __half2float(src[2 * t + 1]) * inv_scale);
            half2 h89 = __floats2half2_rn(__half2float(src[2 * t + 8]) * inv_scale, __half2float(src[2 * t + 9]) * inv_scale);
            d[t] = cvt_2half2_to_e4m3x4(h01, h89);
        }
    }
}

// v1 Kernel 1b (per-route TP4 rotation, kept as the fallback when up_suh differs between experts). One block per
// token reads x_bf16[tok] once and rotates it for each of its top_k experts into sorted row slot_pos[route].
// v2 change: also skips routes whose slot_pos is -1 (route prep drops expert ids outside [0, experts)).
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

// Shared up_suh: rotate + quantize token `tok` once into rot_fp8[tok] / row_scales[tok]. Same arithmetic as the
// per-route kernel above (bf16 -> fp32 -> half, half * suh, FP32 FWHT, half rounding, row amax / 240, half
// pre-scale, E4M3 + K-permutation), so the row is bit-identical to each of the token's per-route rows.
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

// Device route prep in one CTA: stable counting sort of the routes by expert (rows within an expert keep route
// order, as torch.argsort(stable=True)) and the segment table. An expert with c routes gets nseg = ceil(c / L)
// segments of L rows (the last one shorter): L = max_rows, or (balanced) ceil(c / ceil(c / max_rows)) rounded up
// to 16, capped at max_rows. Both keep sum(ceil(len / 16)) = ceil(c / 16) and nseg <= ceil(c / max_rows).
__device__ __forceinline__ void route_prep_block(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];       // histogram, then each expert's next sorted row
    __shared__ int s_cnt[WARPS][MAX_PREP_EXPERTS]; // one chunk's per-warp expert counts, then their first rows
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

    // Thread tid owns expert tid. One 64-bit exclusive scan of (routes << 32 | segments) gives both offsets.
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
    s_base[tid] = row0; // every thread read its own count above
    __syncthreads();

    // Stable scatter, THREADS routes per chunk: row = expert base + earlier warps' routes to the same expert in
    // this chunk + earlier lanes' routes to it in this warp.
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
        __syncthreads(); // s_cnt is cleared by the next chunk
    }
}

// Block 0: route prep (when do_prep). Blocks 1..rows: shared-up_suh rotation of token blockIdx.x - 1. The rotation
// does not depend on the routes, so the single prep CTA runs alongside it.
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

template <int BITS, int CB, int BLOCK_M, int MAXM, int BK, bool IS_UP, bool SCATTER_B128 = false>
__device__ __noinline__ void fp8_gemm_tile(
    const uint8_t* __restrict__ A,
    const int32_t* __restrict__ a_rows,
    const float* __restrict__ row_scales,
    const uint16_t* __restrict__ B,
    const half* __restrict__ svh_ptr,
    const half* __restrict__ down_suh_ptr,
    float inv_scale_sq_val,
    void* __restrict__ output,
    OutputType out_type,
    const int32_t* __restrict__ scatter_tokens,
    const int32_t* __restrict__ scatter_slots,
    int stride_slots,
    float* __restrict__ out_scales,
    int first, int valid_m, int K, int N, int n0, bool evict_first
) {
    constexpr int STAGES = stages_for(BK);
    constexpr int PIPE_SMEM = pipe_smem_bytes(BK, MAXM);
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
    static_assert(BK == 32 || BK == 64, "BLOCK_K is 32 or 64");
    static_assert(BLOCK_M <= MAXM, "tile exceeds the kernel's SMEM plan");
    static_assert(M_TILES % EPI_MT == 0, "epilogue rounds must tile BLOCK_M");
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
    // Up A rows carry one scale per row. Down A rows carry one per 128-wide K block: row_scales[r * K / 128 + kb].
    const int kb_count = IS_UP ? 1 : (K >> 7);
    float* sh_sc = reinterpret_cast<float*>(smem + PIPE_SMEM);        // [BLOCK_M][kb_count]
    int* sh_dst = reinterpret_cast<int*>(sh_sc + BLOCK_M * kb_count); // [BLOCK_M] token * stride_slots + slot

    // A copy sources, resolved once: tile row r reads A row first + r (sorted) or a_rows[first + r] (indexed A).
    const uint8_t* a_src[A_LOAD_ITERS];
    int a_dst[A_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i) {
        const int idx = i * THREADS + tid;
        const int r = idx / A_CH;
        const int c = idx % A_CH;
        a_dst[i] = (r * A_CH + a_swz<BK>(r, c)) * 16;
        a_src[i] = nullptr;
        if (idx < BLOCK_M * A_CH && r < valid_m) {
            const int row = a_rows ? a_rows[first + r] : first + r;
            a_src[i] = A + int64_t(row) * K + c * 16;
        }
    }
    // B: thread tid copies 16 bytes of trellis tile row tid / B_INT4_PER_KT of each stage.
    const bool b_active = tid < B_INT4_TOTAL;
    const int4* b_src = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 / 16) * TILE_U16
    ) + tid % B_INT4_PER_KT;
    const int64_t b_step = int64_t(B_KT) * blocks_n_full * (TILE_U16 / 8); // int4 per K stage
    const uint64_t policy = 0;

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
                if (evict_first) copy_streaming_weight(dst_b, src_b, policy);
                else cp_async(dst_b, src_b);
            }
        }
        cp_async_fence();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue_stage(s, s);

    // Plain loads behind the prologue copies, so their latency overlaps stage 0's. Visible after the barrier below.
    if constexpr (IS_UP) {
        for (int i = tid; i < valid_m; i += THREADS) sh_sc[i] = row_scales[a_rows ? a_rows[first + i] : first + i];
    } else {
        const float* sc = row_scales + int64_t(first) * kb_count;
        for (int i = tid; i < valid_m * kb_count; i += THREADS) sh_sc[i] = sc[i];
    }
    if constexpr (SCATTER_B128) {
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_dst[i] = scatter_tokens[first + i] * stride_slots + scatter_slots[first + i];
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

    // B(stage, sub) -> this warp's E4M3 fragments {b0_n0, b1_n0, b0_n1, b1_n1}: 16 columns x 32 K (both 16-deep
    // trellis tile rows 2 * sub and 2 * sub + 1 of the stage).
    auto dq_b = [&](int stage, int sub, uint32_t (&b)[4]) {
        const uint16_t* stage_b = sh_b + stage * B_STAGE_U16 + (2 * sub) * B_TILES_N * TILE_U16;
        FragB f0_k0, f1_k0, f0_k1, f1_k1;
        dq_dispatch<BITS, CB, false>(reinterpret_cast<const uint32_t*>(stage_b + warp * TILE_U16), lane << 3,
                                     f0_k0, f1_k0);
        dq_dispatch<BITS, CB, false>(reinterpret_cast<const uint32_t*>(stage_b + (B_TILES_N + warp) * TILE_U16),
                                     lane << 3, f0_k1, f1_k1);
        b[0] = cvt_2half2_to_e4m3x4(f0_k0[0], f0_k0[1]);
        b[1] = cvt_2half2_to_e4m3x4(f0_k1[0], f0_k1[1]);
        b[2] = cvt_2half2_to_e4m3x4(f1_k0[0], f1_k0[1]);
        b[3] = cvt_2half2_to_e4m3x4(f1_k1[0], f1_k1[1]);
    };

    cp_async_wait<STAGES - 2>();
    __syncthreads();
    uint32_t b_cur[4];
    dq_b(0, 0, b_cur);

    for (int step = 0; step < k_steps; ++step) {
        // Groups 0 .. step + STAGES - 2 are committed: allowing STAGES - 3 pending means step + 1 has landed.
        cp_async_wait<STAGES - 3>();
        __syncthreads();
        // Every warp is past step - 1 (its A was read in step - 1, its B in step - 2 or step - 1), so stage
        // (step - 1) % STAGES is free: refill it with step + STAGES - 1.
        issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);

        if constexpr (!IS_UP) {
            // acc stays in units of the current K block's scale: acc = acc * (s_prev / s_cur) + P_cur, so after the
            // last block acc * s_last = sum_kb s_kb * P_kb without a second accumulator.
            if (step > 0 && step % STEPS_PER_KB == 0) {
                const int kb = step / STEPS_PER_KB;
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                        const int r0 = m * 16 + g;
                        const int r1 = r0 + 8;
                        const float q0 = r0 < valid_m
                            ? __fdividef(sh_sc[r0 * kb_count + kb - 1], sh_sc[r0 * kb_count + kb]) : 1.0f;
                        const float q1 = r1 < valid_m
                            ? __fdividef(sh_sc[r1 * kb_count + kb - 1], sh_sc[r1 * kb_count + kb]) : 1.0f;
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

        const uint8_t* cur_a = sh_a + (step % STAGES) * A_STAGE_BYTES;
        #pragma unroll
        for (int sub = 0; sub < SUBS; ++sub) {
            // Software pipeline: the next 32-deep B decode (rest of this stage, else stage step + 1) is independent
            // of these MMAs. The last step re-decodes its own (still resident) stage, unused.
            uint32_t b_next[4];
            if (sub + 1 < SUBS) dq_b(step % STAGES, sub + 1, b_next);
            else dq_b(min(step + 1, k_steps - 1) % STAGES, 0, b_next);
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                // valid_m is block-uniform: skipping empty m-tiles keeps the .sync.aligned ops convergent.
                if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                    const int R = m * 16 + ld_r;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + (R * A_CH + a_swz<BK>(R, 2 * sub + ld_c)) * 16);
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

    // EPI_ROWS-row epilogue rounds in the pipeline SMEM. Raw accumulators are staged and the row scale is applied
    // on read-back with __fmul_rn (no FMA contraction into the Hadamard adds), so the output bits match v1.
    float* sh_tile = reinterpret_cast<float*>(smem);
    const int t = lane & 3;
    const int64_t row_bytes = int64_t(N) + int64_t(N >> 7) * 4;
    const half4 svh4 = reinterpret_cast<const half4*>(svh_ptr)[lane];
    half4 dsuh4 = svh4; // down: unused
    if constexpr (IS_UP) dsuh4 = reinterpret_cast<const half4*>(down_suh_ptr)[lane];
    #pragma unroll
    for (int m0 = 0; m0 < M_TILES; m0 += EPI_MT) {
        if (m0 * 16 >= MIN_VALID && m0 * 16 >= valid_m) break;
        #pragma unroll
        for (int mm = 0; mm < EPI_MT; ++mm) {
            const int m = m0 + mm;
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
                } else if constexpr (SCATTER_B128) {
                    uint8_t* dst_row = static_cast<uint8_t*>(output) + int64_t(sh_dst[row]) * row_bytes;
                    store_fp8_b128_warp(dst_row, N, n0, rotate_down_fp32(v, svh4, lane, inv_scale_sq_val), lane);
                } else {
                    store_output_f4(output, out_type, int64_t(first + row) * N + n0 + 4 * lane,
                                    rotate_down_fp32(v, svh4, lane, inv_scale_sq_val));
                }
            }
        }
        __syncthreads();
    }
}

template <int CB, int BLOCK_M, int MAXM, int BK, bool IS_UP, bool SCATTER_B128>
__device__ __forceinline__ void dispatch_bits(
    int bits_x2, const uint8_t* A, const int32_t* a_rows, const float* scales, const uint16_t* B,
    const half* svh_ptr, const half* down_suh_ptr, float inv_scale_sq_val,
    void* output, OutputType out_type,
    const int32_t* scatter_tokens, const int32_t* scatter_slots, int stride_slots,
    float* out_scales,
    int first, int valid_m, int K, int N, int n0, bool evict_first
) {
    switch (bits_x2) {
        case 4: fp8_gemm_tile<2, CB, BLOCK_M, MAXM, BK, IS_UP, SCATTER_B128>(A, a_rows, scales, B, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, scatter_tokens, scatter_slots, stride_slots, out_scales, first, valid_m, K, N, n0, evict_first); break;
        case 6: fp8_gemm_tile<3, CB, BLOCK_M, MAXM, BK, IS_UP, SCATTER_B128>(A, a_rows, scales, B, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, scatter_tokens, scatter_slots, stride_slots, out_scales, first, valid_m, K, N, n0, evict_first); break;
        case 8: fp8_gemm_tile<4, CB, BLOCK_M, MAXM, BK, IS_UP, SCATTER_B128>(A, a_rows, scales, B, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, scatter_tokens, scatter_slots, stride_slots, out_scales, first, valid_m, K, N, n0, evict_first); break;
        default: asm("trap;"); break;
    }
}

// One CTA = one segment (blockIdx.z) x one BLOCK_N column block (blockIdx.y). CTAs past the segment count exit.
template <int CB, int MAXM, int BK, bool IS_UP, bool SCATTER_B128>
__global__ __launch_bounds__(THREADS, 2) void grouped_fp8_projection(
    const uint8_t* __restrict__ input_fp8,
    const int32_t* __restrict__ a_rows,
    const float* __restrict__ row_scales,
    Projection proj,
    Segments seg,
    int K, int N,
    const half* const* __restrict__ down_suh,
    const float* __restrict__ inv_scale_sq,
    void* __restrict__ output,
    OutputType out_type,
    const int32_t* __restrict__ scatter_tokens,
    const int32_t* __restrict__ scatter_slots,
    int stride_slots,
    float* __restrict__ out_scales,
    int evict_first
) {
    const int segment = blockIdx.z;
    int expert, first, count;
    if (seg.expert) {
        if (segment >= *seg.count) return;
        expert = seg.expert[segment];
        first = seg.start[segment];
        count = seg.len[segment];
    } else {
        if (segment >= seg.segment_ends[seg.experts - 1]) return;
        int lo = 0, hi = seg.experts - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (segment < seg.segment_ends[mid]) hi = mid;
            else lo = mid + 1;
        }
        expert = lo;
        first = expert
            ? int(seg.row_ends[expert - 1]) + (segment - int(seg.segment_ends[expert - 1])) * LEGACY_SEGMENT_ROWS
            : segment * LEGACY_SEGMENT_ROWS;
        count = min(int(seg.row_ends[expert]) - first, LEGACY_SEGMENT_ROWS);
    }
    const int bits_x2 = proj.bits_x2[expert];
    const int col = blockIdx.y * BLOCK_N;
    const uint16_t* b_ptr = proj.trellis[expert];
    const half* svh_ptr = proj.svh[expert] + col;
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;
    const float inv_sq = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;
    const bool evict = evict_first != 0;

#define SPARK_ERGO_V2_TILE(BM)                                                                                      \
    dispatch_bits<CB, BM, MAXM, BK, IS_UP, SCATTER_B128>(bits_x2, input_fp8, a_rows, row_scales, b_ptr, svh_ptr,    \
        down_suh_ptr, inv_sq, output, out_type, scatter_tokens, scatter_slots, stride_slots, out_scales, first,     \
        count, K, N, col, evict)
    if constexpr (MAXM >= 160) {
        if (count > 128) {
            SPARK_ERGO_V2_TILE(160);
            return;
        }
    }
    if (count > 64) {
        SPARK_ERGO_V2_TILE(128);
    } else if (count > 32) {
        SPARK_ERGO_V2_TILE(64);
    } else {
        SPARK_ERGO_V2_TILE(32);
    }
#undef SPARK_ERGO_V2_TILE
}

using ProjKernel = void (*)(
    const uint8_t*, const int32_t*, const float*, Projection, Segments, int, int,
    const half* const*, const float*, void*, OutputType, const int32_t*, const int32_t*, int, float*, int
);

// mul1 (codebook 2) and the compact path run the v1 tiling only (MAXM 128, BLOCK_K 32).
template <bool IS_UP, bool SCATTER_B128>
ProjKernel pick_kernel(int mul1, int max_rows, int block_k) {
    if (mul1) return grouped_fp8_projection<2, 128, 32, IS_UP, SCATTER_B128>;
    if (max_rows == 160) {
        if (block_k == 64) return grouped_fp8_projection<1, 160, 64, IS_UP, SCATTER_B128>;
        return grouped_fp8_projection<1, 160, 32, IS_UP, SCATTER_B128>;
    }
    if (block_k == 64) return grouped_fp8_projection<1, 128, 64, IS_UP, SCATTER_B128>;
    return grouped_fp8_projection<1, 128, 32, IS_UP, SCATTER_B128>;
}

ProjKernel pick_compact_down(int mul1) {
    if (mul1) return grouped_fp8_projection<2, 128, 32, false, false>;
    return grouped_fp8_projection<1, 128, 32, false, false>;
}

cudaError_t run_projection(
    ProjKernel kernel, dim3 grid, int smem, cudaStream_t stream,
    const uint8_t* input_fp8, const int32_t* a_rows, const float* row_scales, Projection proj, Segments seg,
    int K, int N, const half* const* down_suh, const float* inv_scale_sq, void* output, OutputType out_type,
    const int32_t* scatter_tokens, const int32_t* scatter_slots, int stride_slots, float* out_scales, int evict_first
) {
    if (smem > 48 * 1024) {
        const auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (err != cudaSuccess) return err;
    }
    kernel<<<grid, THREADS, smem, stream>>>(
        input_fp8, a_rows, row_scales, proj, seg, K, N, down_suh, inv_scale_sq, output, out_type,
        scatter_tokens, scatter_slots, stride_slots, out_scales, evict_first
    );
    return cudaGetLastError();
}

// Up projection (epilogue: ReLU^2 -> had128 -> block-128 E4M3 act_fp8 + down_scales [routes, inter / 128])
// -> down projection (per-block scales in its K loop). Callers run the input rotation first.
struct Fp8Run {
    Segments seg;
    int capacity;
    Projection up, down;
    int hidden, inter;
    const float* inv_scale_sq;
    const uint8_t* rot_fp8;
    const int32_t* rot_rows; // indexed A: token of each sorted row; nullptr: rot_fp8 rows are sorted routes
    const float* rot_scales;
    uint8_t* act_fp8;
    float* down_scales;
    void* output;
    OutputType out_type;
    const int32_t* scatter_tokens;
    const int32_t* scatter_slots;
    int stride_slots;
    int evict_first;
};

cudaError_t launch_fp8(const Fp8Run& r, ProjKernel up_k, ProjKernel down_k, int maxm, int block_k, int stage_mask,
                       cudaStream_t stream) {
    if (r.capacity > 65535) return cudaErrorInvalidConfiguration;
    if (stage_mask & STAGE_UP) {
        const auto err = run_projection(
            up_k, dim3(1, r.inter / BLOCK_N, r.capacity), proj_smem_bytes(block_k, maxm, 1), stream,
            r.rot_fp8, r.rot_rows, r.rot_scales, r.up, r.seg, r.hidden, r.inter, r.down.suh, nullptr,
            r.act_fp8, FP16, nullptr, nullptr, 0, r.down_scales, r.evict_first
        );
        if (err != cudaSuccess) return err;
    }
    if (stage_mask & STAGE_DOWN) {
        return run_projection(
            down_k, dim3(1, r.hidden / BLOCK_N, r.capacity), proj_smem_bytes(block_k, maxm, r.inter / 128), stream,
            r.act_fp8, nullptr, r.down_scales, r.down, r.seg, r.inter, r.hidden, nullptr, r.inv_scale_sq,
            r.output, r.out_type, r.scatter_tokens, r.scatter_slots, r.stride_slots, nullptr, r.evict_first
        );
    }
    return cudaSuccess;
}

// Pack BF16 [rows, hidden] into slot `slot_idx` of [*, stride_slots, hidden + (hidden/128)*4] block-128 FP8.
__global__ __launch_bounds__(THREADS) void pack_bf16_to_fp8_b128_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    uint8_t* __restrict__ out_pack,
    int rows, int hidden, int stride_slots, int slot_idx
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blocks = hidden >> 7;
    const int64_t row_bytes = int64_t(hidden) + int64_t(num_blocks) * 4;
    const __nv_bfloat16* src_row = in_bf16 + int64_t(r) * hidden;
    uint8_t* dst_row = out_pack + (int64_t(r) * stride_slots + slot_idx) * row_bytes;
    for (int blk = warp; blk < num_blocks; blk += WARPS) {
        const int col = blk << 7;
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(src_row + col + 4 * lane);
        float2 f0 = __bfloat1622float2(s2[0]);
        float2 f1 = __bfloat1622float2(s2[1]);
        store_fp8_b128_warp(dst_row, hidden, col, {f0.x, f0.y, f1.x, f1.y}, lane);
    }
}

// In-place block-128 FP8 sum + requant: dst_pack[i] = quant(dequant(dst_pack[i]) + dequant(src_pack[i]))
__global__ __launch_bounds__(THREADS) void fp8_b128_add_inplace_kernel(
    uint8_t* __restrict__ dst_pack,
    const uint8_t* __restrict__ src_pack,
    int total_rows, int hidden
) {
    const int r = blockIdx.x;
    if (r >= total_rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blocks = hidden >> 7;
    const int64_t row_bytes = int64_t(hidden) + int64_t(num_blocks) * 4;
    uint8_t* d_row = dst_pack + int64_t(r) * row_bytes;
    const uint8_t* s_row = src_pack + int64_t(r) * row_bytes;
    for (int blk = warp; blk < num_blocks; blk += WARPS) {
        const int col = blk << 7;
        const float sc_d = *reinterpret_cast<const float*>(d_row + hidden + blk * 4);
        const float sc_s = *reinterpret_cast<const float*>(s_row + hidden + blk * 4);
        const uint32_t q_d = reinterpret_cast<const uint32_t*>(d_row + col)[lane];
        const uint32_t q_s = reinterpret_cast<const uint32_t*>(s_row + col)[lane];
        const float4 fd = cvt_e4m3x4_to_4floats(q_d, sc_d);
        const float4 fs = cvt_e4m3x4_to_4floats(q_s, sc_s);
        store_fp8_b128_warp(d_row, hidden, col, {fd.x + fs.x, fd.y + fs.y, fd.z + fs.z, fd.w + fs.w}, lane);
    }
}

// Final-hop fused block-128 FP8 dequant + FP32 sum -> BF16 output
__global__ __launch_bounds__(THREADS) void fp8_b128_add_to_bf16_kernel(
    __nv_bfloat16* __restrict__ out_bf16,
    const uint8_t* __restrict__ a_pack,
    const uint8_t* __restrict__ b_pack,
    int total_rows, int hidden
) {
    const int r = blockIdx.x;
    if (r >= total_rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blocks = hidden >> 7;
    const int64_t row_bytes = int64_t(hidden) + int64_t(num_blocks) * 4;
    const uint8_t* a_row = a_pack + int64_t(r) * row_bytes;
    const uint8_t* b_row = b_pack + int64_t(r) * row_bytes;
    __nv_bfloat16* o_row = out_bf16 + int64_t(r) * hidden;
    for (int blk = warp; blk < num_blocks; blk += WARPS) {
        const int col = blk << 7;
        const float sc_a = *reinterpret_cast<const float*>(a_row + hidden + blk * 4);
        const float sc_b = *reinterpret_cast<const float*>(b_row + hidden + blk * 4);
        const uint32_t q_a = reinterpret_cast<const uint32_t*>(a_row + col)[lane];
        const uint32_t q_b = reinterpret_cast<const uint32_t*>(b_row + col)[lane];
        const float4 fa = cvt_e4m3x4_to_4floats(q_a, sc_a);
        const float4 fb = cvt_e4m3x4_to_4floats(q_b, sc_b);
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(o_row + col + 4 * lane);
        dst2[0] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        dst2[1] = __floats2bfloat162_rn(fa.z + fb.z, fa.w + fb.w);
    }
}

// v = dequant(a) + dequant(b) in FP32 for one packed slot row, held in registers; returns this thread's sum(v^2).
__device__ __forceinline__ float dequant_pair_sumsq(
    const uint8_t* __restrict__ a_row, const uint8_t* __restrict__ b_row,
    int hidden, int num_chunks, int warp, int lane, float (&v)[MAX_CPW][4]
) {
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) {
            const int col = c << 7;
            const float4 qa = e4m3x4_to_float4(reinterpret_cast<const uint32_t*>(a_row + col)[lane]);
            const float4 qb = e4m3x4_to_float4(reinterpret_cast<const uint32_t*>(b_row + col)[lane]);
            const float sa = *reinterpret_cast<const float*>(a_row + hidden + c * 4);
            const float sb = *reinterpret_cast<const float*>(b_row + hidden + c * 4);
            v[i][0] = __fadd_rn(__fmul_rn(qa.x, sa), __fmul_rn(qb.x, sb));
            v[i][1] = __fadd_rn(__fmul_rn(qa.y, sa), __fmul_rn(qb.y, sb));
            v[i][2] = __fadd_rn(__fmul_rn(qa.z, sa), __fmul_rn(qb.z, sb));
            v[i][3] = __fadd_rn(__fmul_rn(qa.w, sa), __fmul_rn(qb.w, sb));
            #pragma unroll
            for (int j = 0; j < 4; ++j) ss = fmaf(v[i][j], v[i][j], ss);
        }
    }
    return ss;
}

// Final ring hop fused with Ergo's expert + shared output RMSNorm combine (unchanged from v1).
__global__ __launch_bounds__(THREADS, 2) void fp8_b128_final_rmsnorm_combine_kernel(
    const uint8_t* __restrict__ a_pack,
    const uint8_t* __restrict__ b_pack,
    const float* __restrict__ expert_norm_scale,
    const float* __restrict__ shared_norm_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_bf16,
    int valid_rows, int top_k, int hidden, float eps
) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_chunks = hidden >> 7;
    __nv_bfloat16* o_row = out_bf16 + int64_t(r) * hidden;
    if (r >= valid_rows) {
        for (int i = threadIdx.x; i < (hidden >> 3); i += THREADS) {
            reinterpret_cast<uint4*>(o_row)[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int64_t row_bytes = int64_t(hidden) + int64_t(num_chunks) * 4;
    const uint8_t* a_tok = a_pack + int64_t(r) * (top_k + 1) * row_bytes;
    const uint8_t* b_tok = b_pack + int64_t(r) * (top_k + 1) * row_bytes;
    const float hidden_f = float(hidden);
    __shared__ float red[WARPS];

    float acc[MAX_CPW][4];
    float v[MAX_CPW][4];
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int s = 1; s <= top_k; ++s) {
        const int64_t route = int64_t(r) * top_k + (s - 1);
        const int eid = topk_ids[route];
        if (eid < 0) continue; // block-uniform
        const float w = topk_weights[route];
        const float ss = block_sum(
            dequant_pair_sumsq(a_tok + s * row_bytes, b_tok + s * row_bytes, hidden, num_chunks, warp, lane, v), red
        );
        const float inv_rms = rsqrtf(ss / hidden_f + eps);
        const float* scale = expert_norm_scale + int64_t(eid) * hidden;
        #pragma unroll
        for (int i = 0; i < MAX_CPW; ++i) {
            const int c = warp + i * WARPS;
            if (c < num_chunks) {
                const float4 sc = reinterpret_cast<const float4*>(scale + (c << 7))[lane];
                acc[i][0] = __fadd_rn(acc[i][0], __fmul_rn(bf16_round(v[i][0] * inv_rms * sc.x), w));
                acc[i][1] = __fadd_rn(acc[i][1], __fmul_rn(bf16_round(v[i][1] * inv_rms * sc.y), w));
                acc[i][2] = __fadd_rn(acc[i][2], __fmul_rn(bf16_round(v[i][2] * inv_rms * sc.z), w));
                acc[i][3] = __fadd_rn(acc[i][3], __fmul_rn(bf16_round(v[i][3] * inv_rms * sc.w), w));
            }
        }
    }

    const float ss = block_sum(dequant_pair_sumsq(a_tok, b_tok, hidden, num_chunks, warp, lane, v), red);
    const float inv_rms = rsqrtf(ss / hidden_f + eps);
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) {
            const int col = (c << 7) + 4 * lane;
            const float4 sc = *reinterpret_cast<const float4*>(shared_norm_scale + col);
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(o_row + col);
            dst2[0] = __floats2bfloat162_rn(
                bf16_round(acc[i][0]) + bf16_round(v[i][0] * inv_rms * sc.x),
                bf16_round(acc[i][1]) + bf16_round(v[i][1] * inv_rms * sc.y)
            );
            dst2[1] = __floats2bfloat162_rn(
                bf16_round(acc[i][2]) + bf16_round(v[i][2] * inv_rms * sc.z),
                bf16_round(acc[i][3]) + bf16_round(v[i][3] * inv_rms * sc.w)
            );
        }
    }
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
    uint8_t* rot_fp8;  // [shared ? rows : routes, hidden]
    float* rot_scales; // [shared ? rows : routes]
    uint8_t* act_fp8;  // [routes, inter]
    float* down_scales; // [routes, inter / 128]
};

// Carves the v2 TP4 workspace out of `base` (256-byte aligned regions); base == nullptr only sizes it.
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

const char* check_tp4_v2_args(int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
                              int mul1, int flags, int max_rows) {
    if (rows < 0 || top_k < 1 || experts < 1 || stride_slots < top_k + 1) return "tp4_v2: bad rows / top_k / experts / stride_slots";
    if (experts > MAX_PREP_EXPERTS) return "tp4_v2 route prep needs experts <= 256";
    if (hidden % 128 != 0 || hidden > MAX_REG_HIDDEN || inter % 128 != 0 || inter > MAX_INTER)
        return "tp4_v2 needs hidden % 128 == 0, hidden <= 8192, inter % 128 == 0 and inter <= 4096";
    if (max_rows != 128 && max_rows != 160) return "tp4_v2 max_rows must be 128 or 160";
    if (mul1 && (max_rows != 128 || (flags & FLAG_BLOCK_K64))) return "tp4_v2 mul1 runs max_rows 128, BLOCK_K 32 only";
    if (segment_capacity(int64_t(rows) * top_k, experts, max_rows) > 65535) return "tp4_v2: too many segments for gridDim.z";
    return nullptr;
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// Drop-in v1 ABI (same names, signatures and outputs as libgrouped_prefill_fp8.so).
// ------------------------------------------------------------------------------------------------------------------

extern "C" const char* spark_ergo_grouped_prefill_fp8(
    const half* x,
    const int32_t* valid_tokens,
    const int32_t* valid_experts,
    const int64_t* row_ends,
    const int64_t* segment_ends,
    int num_valid, int capacity, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq,
    uint8_t* rot_fp8, float* up_scales,
    uint8_t* act_fp8, float* down_scales,
    void* compact_out, int out_type, int mul1,
    cudaStream_t stream
) {
    if (num_valid == 0 || capacity == 0) return nullptr;
    if (hidden % 128 != 0 || inter % 128 != 0 || inter > MAX_INTER)
        return "grouped_prefill_fp8 needs hidden % 128 == 0, inter % 128 == 0 and inter <= 4096";
    rotate_quant_permute_input<<<num_valid, THREADS, size_t(hidden) * sizeof(half), stream>>>(
        x, valid_tokens, valid_experts, up_suh, rot_fp8, up_scales, num_valid, hidden
    );
    auto err = cudaGetLastError();
    if (err == cudaSuccess) {
        const Segments seg{nullptr, nullptr, nullptr, nullptr, row_ends, segment_ends, experts};
        const Projection up{up_trellis, up_suh, up_svh, up_bits};
        const Projection down{down_trellis, down_suh, down_svh, down_bits};
        const Fp8Run run{seg, capacity, up, down, hidden, inter, inv_scale_sq, rot_fp8, nullptr, up_scales,
                         act_fp8, down_scales, compact_out, static_cast<OutputType>(out_type), valid_tokens,
                         nullptr, 0, (g_dropin_flags & FLAG_EVICT_FIRST) ? 1 : 0};
        err = launch_fp8(run, pick_kernel<true, false>(mul1, 128, 32), pick_compact_down(mul1), 128, 32,
                         STAGE_UP | STAGE_DOWN, stream);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" const char* spark_ergo_grouped_prefill_fp8_scatter_b128(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const int32_t* slot_pos,
    const int32_t* sorted_tokens,
    const int32_t* sorted_slots,
    const int64_t* row_ends,
    const int64_t* segment_ends,
    int rows, int top_k, int num_valid, int capacity, int experts, int hidden, int inter, int stride_slots,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq,
    uint8_t* rot_fp8, float* up_scales,
    uint8_t* act_fp8, float* down_scales,
    uint8_t* out_pack, int mul1,
    cudaStream_t stream
) {
    if (rows == 0 || num_valid == 0 || capacity == 0) return nullptr;
    if (hidden % 128 != 0 || hidden > MAX_REG_HIDDEN || inter % 128 != 0 || inter > MAX_INTER)
        return "scatter_b128 needs hidden % 128 == 0, hidden <= 8192, inter % 128 == 0 and inter <= 4096";
    rotate_quant_permute_input_bf16_by_token<<<rows, THREADS, size_t(hidden) * sizeof(half), stream>>>(
        x_bf16, topk_ids, slot_pos, up_suh, rot_fp8, up_scales, top_k, hidden
    );
    auto err = cudaGetLastError();
    if (err == cudaSuccess) {
        const int block_k = (!mul1 && (g_dropin_flags & FLAG_BLOCK_K64)) ? 64 : 32;
        const Segments seg{nullptr, nullptr, nullptr, nullptr, row_ends, segment_ends, experts};
        const Projection up{up_trellis, up_suh, up_svh, up_bits};
        const Projection down{down_trellis, down_suh, down_svh, down_bits};
        const Fp8Run run{seg, capacity, up, down, hidden, inter, inv_scale_sq, rot_fp8, nullptr, up_scales,
                         act_fp8, down_scales, out_pack, BF16, sorted_tokens, sorted_slots, stride_slots,
                         (g_dropin_flags & FLAG_EVICT_FIRST) ? 1 : 0};
        err = launch_fp8(run, pick_kernel<true, false>(mul1, 128, block_k), pick_kernel<false, true>(mul1, 128, block_k),
                         128, block_k, STAGE_UP | STAGE_DOWN, stream);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" const char* spark_ergo_fp8_b128_final_rmsnorm_combine(
    const uint8_t* a_pack, const uint8_t* b_pack,
    const float* expert_norm_scale, const float* shared_norm_scale,
    const int32_t* topk_ids, const float* topk_weights,
    __nv_bfloat16* out_bf16,
    int rows, int valid_rows, int top_k, int hidden, float eps,
    cudaStream_t stream
) {
    if (rows <= 0) return nullptr;
    if (hidden % 128 != 0 || hidden > MAX_REG_HIDDEN) return "final_rmsnorm_combine needs hidden % 128 == 0 and hidden <= 8192";
    fp8_b128_final_rmsnorm_combine_kernel<<<rows, THREADS, 0, stream>>>(
        a_pack, b_pack, expert_norm_scale, shared_norm_scale, topk_ids, topk_weights,
        out_bf16, valid_rows, top_k, hidden, eps
    );
    const auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" const char* spark_ergo_pack_bf16_to_fp8_b128(
    const __nv_bfloat16* in_bf16, uint8_t* out_pack,
    int rows, int hidden, int stride_slots, int slot_idx,
    cudaStream_t stream
) {
    if (rows <= 0) return nullptr;
    pack_bf16_to_fp8_b128_kernel<<<rows, THREADS, 0, stream>>>(
        in_bf16, out_pack, rows, hidden, stride_slots, slot_idx
    );
    const auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" const char* spark_ergo_fp8_b128_add_inplace(
    uint8_t* dst_pack, const uint8_t* src_pack,
    int total_rows, int hidden,
    cudaStream_t stream
) {
    if (total_rows <= 0) return nullptr;
    fp8_b128_add_inplace_kernel<<<total_rows, THREADS, 0, stream>>>(
        dst_pack, src_pack, total_rows, hidden
    );
    const auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" const char* spark_ergo_fp8_b128_add_to_bf16(
    __nv_bfloat16* out_bf16, const uint8_t* a_pack, const uint8_t* b_pack,
    int total_rows, int hidden,
    cudaStream_t stream
) {
    if (total_rows <= 0) return nullptr;
    fp8_b128_add_to_bf16_kernel<<<total_rows, THREADS, 0, stream>>>(
        out_bf16, a_pack, b_pack, total_rows, hidden
    );
    const auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

// ------------------------------------------------------------------------------------------------------------------
// v2 additions.
// ------------------------------------------------------------------------------------------------------------------

// Options for the drop-in entry points above (FLAG_EVICT_FIRST | FLAG_BLOCK_K64); returns the previous value.
extern "C" int spark_ergo_grouped_prefill_fp8_v2_set_dropin_flags(int flags) {
    const int prev = g_dropin_flags;
    g_dropin_flags = flags & (FLAG_EVICT_FIRST | FLAG_BLOCK_K64);
    return prev;
}

// *mismatch = 0 iff every expert's up_suh row is bitwise equal to expert 0's. Run once per layer at load time.
extern "C" const char* spark_ergo_grouped_prefill_fp8_v2_suh_all_equal(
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

// Bytes spark_ergo_grouped_prefill_fp8_tp4_v2 needs in `workspace` for these shapes and flags.
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v2_workspace_bytes(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags
) {
    Workspace ws;
    return int64_t(carve_workspace(nullptr, rows, top_k, experts, hidden, inter, max_rows,
                                   (flags & FLAG_SHARED_UP_SUH) != 0, &ws));
}

// Byte offsets of the workspace regions: sorted_tok, sorted_slot, slot_pos, seg_expert, seg_start, seg_len,
// counters, rot_fp8, rot_scales, act_fp8, down_scales (11 values), for benchmarks and parity checks.
extern "C" void spark_ergo_grouped_prefill_fp8_v2_workspace_offsets(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags, int64_t* out
) {
    Workspace ws;
    uint8_t* base = reinterpret_cast<uint8_t*>(uintptr_t(4096)); // nonzero so take() returns offsets
    carve_workspace(base, rows, top_k, experts, hidden, inter, max_rows, (flags & FLAG_SHARED_UP_SUH) != 0, &ws);
    const void* regions[11] = {ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                               ws.counters, ws.rot_fp8, ws.rot_scales, ws.act_fp8, ws.down_scales};
    for (int i = 0; i < 11; ++i) out[i] = int64_t(reinterpret_cast<uintptr_t>(regions[i])) - 4096;
}

// Single-call TP4 MoE prefill: route prep + rotation + up + down, scattering block-128 FP8 rows into
// out_pack[t, k + 1]. x_bf16 [rows, hidden]; topk_ids [rows, top_k] int32 (ids outside [0, experts) are skipped
// and their pack rows left untouched). No host sync. `flags`: V2Flags; `max_rows`: 128 or 160; `stage_mask`:
// V2Stages (STAGE_ALL in production; later stages reuse the workspace a previous call filled).
extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v2(
    const __nv_bfloat16* x_bf16, const int32_t* topk_ids,
    int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq,
    void* workspace, int64_t workspace_bytes,
    uint8_t* out_pack, int mul1, int flags, int max_rows, int stage_mask,
    cudaStream_t stream
) {
    if (const char* bad = check_tp4_v2_args(rows, top_k, experts, hidden, inter, stride_slots, mul1, flags, max_rows))
        return bad;
    if (rows == 0) return nullptr;
    const bool shared = (flags & FLAG_SHARED_UP_SUH) != 0;
    Workspace ws;
    const size_t need = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                                        max_rows, shared, &ws);
    if (workspace_bytes < int64_t(need)) return "tp4_v2 workspace too small: see spark_ergo_grouped_prefill_fp8_v2_workspace_bytes";
    const int routes = rows * top_k;
    const PrepArgs prep{topk_ids, routes, top_k, experts, max_rows, (flags & FLAG_BALANCED) ? 1 : 0,
                        ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                        ws.counters};
    const bool do_prep = (stage_mask & STAGE_PREP) != 0;
    const bool do_rot = (stage_mask & STAGE_ROT) != 0;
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
    if (err == cudaSuccess && (stage_mask & (STAGE_UP | STAGE_DOWN))) {
        const int block_k = (flags & FLAG_BLOCK_K64) ? 64 : 32;
        const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters, nullptr, nullptr, experts};
        const Projection up{up_trellis, up_suh, up_svh, up_bits};
        const Projection down{down_trellis, down_suh, down_svh, down_bits};
        const Fp8Run run{seg, int(segment_capacity(routes, experts, max_rows)), up, down, hidden, inter, inv_scale_sq,
                         ws.rot_fp8, shared ? ws.sorted_tok : nullptr, ws.rot_scales, ws.act_fp8, ws.down_scales,
                         out_pack, BF16, ws.sorted_tok, ws.sorted_slot, stride_slots,
                         (flags & FLAG_EVICT_FIRST) ? 1 : 0};
        err = launch_fp8(run, pick_kernel<true, false>(mul1, max_rows, block_k),
                         pick_kernel<false, true>(mul1, max_rows, block_k), mul1 ? 128 : max_rows,
                         mul1 ? 32 : block_k, stage_mask, stream);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

// Resources of one TP4 projection kernel on this device: out = {regs/thread, local (spill) bytes/thread, static
// SMEM, max threads/CTA, resident CTAs/SM at this launch's dynamic SMEM, dynamic SMEM bytes}.
extern "C" const char* spark_ergo_grouped_prefill_fp8_v2_kernel_info(
    int mul1, int max_rows, int block_k, int is_up, int hidden, int inter, int* out
) {
    if (mul1) { max_rows = 128; block_k = 32; }
    if ((max_rows != 128 && max_rows != 160) || (block_k != 32 && block_k != 64)) return "kernel_info: bad variant";
    const ProjKernel kernel = is_up ? pick_kernel<true, false>(mul1, max_rows, block_k)
                                    : pick_kernel<false, true>(mul1, max_rows, block_k);
    const int smem = proj_smem_bytes(block_k, max_rows, is_up ? 1 : inter / 128);
    (void)hidden;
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
