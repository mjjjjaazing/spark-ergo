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
constexpr int BLOCK_K = 32;
constexpr int SEGMENT_ROWS = 128;
// B is dequantized one K step ahead of its MMAs, so step + 1 must be resident while step's A is read:
// 5 stages keep the same 3 cp.async groups in flight as the old 4-stage dq-then-MMA loop.
constexpr int STAGES = 5;
// Pipeline SMEM for the widest tile (BLOCK_M = SEGMENT_ROWS, 4-bit trellis). The CTA's row scales and scatter
// destinations follow it at PIPE_SMEM, so the K loop and epilogue never wait on global loads for them.
constexpr int PIPE_SMEM = STAGES * (SEGMENT_ROWS * BLOCK_K + 2 * (BLOCK_N / 16) * (16 * 4) * 2);
// Down K = inter: row_scales take SEGMENT_ROWS * inter / 128 floats of SMEM. 4096 (EP4 whole experts) still fits.
constexpr int MAX_INTER = 4096;
// A stage rows are BLOCK_K = 32 bytes (two 16-byte chunks). One ldmatrix phase reads 8 consecutive rows x 16 B;
// XOR-ing the chunk with row bit 2 puts rows r and r + 4 on different banks, so every phase is conflict-free.
constexpr int A_SWZ_SHIFT = 2;
// Epilogue staging rows are padded by EPI_PAD floats so the float2 accumulator stores (rows lane / 4) never share
// a bank inside a half-warp. Unpadded, all 8 rows of a column hit one bank.
constexpr int EPI_PAD = 8;
constexpr int EPI_LD = BLOCK_N + EPI_PAD;
// Epilogue rows staged per barrier pair: two m-tiles, so 4 independent rows per warp and half the barriers.
constexpr int EPI_ROWS = 32;
constexpr float HAD_SCALE = 0.088388347648f;
// Register-resident row kernels: each warp holds up to MAX_CPW 128-wide chunks (4 values per lane).
constexpr int MAX_CPW = 8;
constexpr int MAX_REG_HIDDEN = WARPS * MAX_CPW * 128; // 8192

enum OutputType { FP16 = 0, BF16 = 1, FP32 = 2 };

struct Projection {
    const uint16_t* const* trellis;
    const half* const* suh;
    const half* const* svh;
    const int* bits_x2;
};

struct CompactRoutes {
    const int32_t* valid_tokens;
    const int32_t* valid_experts;
    const int64_t* row_ends;
    const int64_t* segment_ends;
    int experts;
};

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

__device__ __forceinline__ float4 had128_fp32(float4 v, int lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y, s1 = v.z + v.w, d1 = v.z - v.w;
    float x0 = s0 + s1, x1 = d0 + d1, x2 = s0 - s1, x3 = d0 - d1;
    shuffle_had_f4x32(x0, x1, x2, x3, lane);
    return {x0 * HAD_SCALE, x1 * HAD_SCALE, x2 * HAD_SCALE, x3 * HAD_SCALE};
}

// up output -> had128 * up_svh -> ReLU^2 * down_suh -> had128: the down projection's rotated A chunk, in FP32.
// su / sd are this lane's 4 up_svh / down_suh values for the chunk.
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
// scale = amax / 240 over these 128 values (1 when the block is all ~0), stored once per block.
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

// Kernel 1: Fused Hadamard-128 input rotation + per-row amax + FP8 quantization + EXL3 K-permutation
// Runs 1 block per valid sorted route. Keeps the rotated half row in SMEM (16 KiB for H=8192) -> 0 extra DRAM traffic.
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

// Kernel 1b (TP4 scatter path): token-centric variant of rotate_quant_permute_input.
// One block per token reads x_bf16[tok] from DRAM exactly once (bf16 -> half in SMEM, same rounding as
// x.to(torch.half)), then rotates it for each of its top_k experts. The rotated row stays in registers
// (lane owns 4 contiguous halves per 128-chunk, <= MAX_CPW chunks per warp), so SMEM is hidden * 2 bytes.
// Output bits match rotate_quant_permute_input: same half pre-scale, FWHT, half rounding, amax and K-permutation.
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
        if (exp < 0) continue; // block-uniform
        const int dst = slot_pos[route];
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

template <int BITS, int CB, int BLOCK_M, bool IS_UP, bool SCATTER_B128 = false>
__device__ __noinline__ void fp8_gemm_tile(
    const uint8_t* __restrict__ A,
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
    int first, int valid_m, int K, int N, int n0
) {
    constexpr int M_TILES = BLOCK_M / 16;
    constexpr int STEPS_PER_KB = 128 / BLOCK_K; // K steps per 128-wide scale block
    constexpr int TILE_U16 = 16 * BITS;
    constexpr int B_TILES_N = BLOCK_N / 16;
    constexpr int B_STAGE_U16 = 2 * B_TILES_N * TILE_U16;
    constexpr int A_STAGE_BYTES = BLOCK_M * BLOCK_K;
    // grouped_fp8_projection runs BLOCK_M 128 / 64 / 32 only for count > 64 / > 32 / >= 1, so m-tiles below
    // MIN_VALID always hold rows: their guards fold away and their MMAs share a basic block with the next dq.
    constexpr int MIN_VALID = BLOCK_M == 32 ? 1 : BLOCK_M / 2 + 1;
    constexpr int EPI_MT = EPI_ROWS / 16;
    static_assert(M_TILES % EPI_MT == 0, "epilogue rounds must tile BLOCK_M");

    extern __shared__ uint8_t smem[];
    uint8_t* sh_a = smem;
    uint16_t* sh_b = reinterpret_cast<uint16_t*>(sh_a + STAGES * A_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_n_full = N / 16;
    const int k_steps = K / BLOCK_K;
    // Up A rows carry one scale per row. Down A rows carry one per 128-wide K block: row_scales[r * K / 128 + kb].
    const int kb_count = IS_UP ? 1 : (K >> 7);
    float* sh_sc = reinterpret_cast<float*>(smem + PIPE_SMEM);         // [BLOCK_M][kb_count]
    int* sh_dst = reinterpret_cast<int*>(sh_sc + BLOCK_M * kb_count);  // [BLOCK_M] token * stride_slots + slot

    constexpr int A_INT4_PER_ROW = BLOCK_K / 16; // 2
    constexpr int A_LOAD_ITERS = (BLOCK_M * A_INT4_PER_ROW + THREADS - 1) / THREADS;
    constexpr int B_INT4_TOTAL = B_STAGE_U16 / 8;
    constexpr int B_LOAD_ITERS = (B_INT4_TOTAL + THREADS - 1) / THREADS;

    auto issue_stage = [&](int step, int stage) {
        if (step >= k_steps) { cp_async_fence(); return; }
        int4* dst_a = reinterpret_cast<int4*>(sh_a + stage * A_STAGE_BYTES);
        const int4* src_a = reinterpret_cast<const int4*>(A + step * BLOCK_K);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int idx = i * THREADS + tid;
            if (idx < BLOCK_M * A_INT4_PER_ROW) {
                int r = idx / A_INT4_PER_ROW;
                int c = idx % A_INT4_PER_ROW;
                int c_sw = c ^ ((r >> A_SWZ_SHIFT) & 1);
                if (r < valid_m) {
                    cp_async(dst_a + r * A_INT4_PER_ROW + c_sw, src_a + int64_t(r) * (K / 16) + c);
                }
            }
        }
        int4* dst_b = reinterpret_cast<int4*>(sh_b + stage * B_STAGE_U16);
        const uint16_t* b_base = B + int64_t(step * 2) * blocks_n_full * TILE_U16 + int64_t(n0 / 16) * TILE_U16;
        #pragma unroll
        for (int i = 0; i < B_LOAD_ITERS; ++i) {
            int idx = i * THREADS + tid;
            if (idx < B_INT4_TOTAL) {
                int k_sub = idx / (B_TILES_N * TILE_U16 / 8);
                int rem = idx % (B_TILES_N * TILE_U16 / 8);
                const int4* src_b = reinterpret_cast<const int4*>(b_base + int64_t(k_sub) * blocks_n_full * TILE_U16) + rem;
                cp_async(dst_b + idx, src_b);
            }
        }
        cp_async_fence();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue_stage(s, s);

    // Plain loads behind the prologue copies, so their latency overlaps stage 0's. Visible after the barrier below.
    for (int i = tid; i < valid_m * kb_count; i += THREADS) sh_sc[i] = row_scales[i];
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

    // B(stage) -> this warp's E4M3 fragments {b0_n0, b1_n0, b0_n1, b1_n1}: 16 columns x both 16-deep K halves.
    auto dq_b = [&](int stage, uint32_t (&b)[4]) {
        const uint16_t* stage_b = sh_b + stage * B_STAGE_U16;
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
    dq_b(0, b_cur);

    for (int step = 0; step < k_steps; ++step) {
        // Groups 0 .. step + STAGES - 2 are committed: allowing STAGES - 3 pending means step + 1 has landed.
        cp_async_wait<STAGES - 3>();
        __syncthreads();
        // Every warp is past step - 1 (its A was read in step - 1, its B in step - 2), so stage
        // (step - 1) % STAGES is free: refill it with step + STAGES - 1.
        issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);

        if constexpr (!IS_UP) {
            // acc stays in units of the current K block's scale: acc = acc * (s_prev / s_cur) + P_cur, so after the
            // last block acc * s_last = sum_kb s_kb * P_kb. That is acc_total += P_kb * s_kb without a second
            // M_TILES * 8-register accumulator: at BLOCK_M = 128 two accumulators alone would take all 128 registers
            // __launch_bounds__(THREADS, 2) allows per thread.
            // Cost: 2 SMEM loads + 1 divide per owned row and M_TILES * 8 FMULs, once per STEPS_PER_KB steps.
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

        // Software pipeline: B(step + 1)'s trellis decode is independent of B(step)'s MMAs, so the scheduler
        // overlaps the two inside each warp. The last step re-decodes its own (still resident) stage, unused.
        uint32_t b_next[4];
        dq_b(min(step + 1, k_steps - 1) % STAGES, b_next);

        const int4* cur_a = reinterpret_cast<const int4*>(sh_a + (step % STAGES) * A_STAGE_BYTES);
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            // valid_m is block-uniform: skipping empty m-tiles keeps the .sync.aligned ops convergent.
            if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                int R = m * 16 + ld_r;
                int c_sw = ld_c ^ ((R >> A_SWZ_SHIFT) & 1);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + R * A_INT4_PER_ROW + c_sw);
                mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[0], b_cur[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[2], b_cur[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) b_cur[i] = b_next[i];
    }
    cp_async_wait<0>();
    __syncthreads();

    // EPI_ROWS-row epilogue rounds in EPI_ROWS * EPI_LD * 4 = 17 KiB of the pipeline SMEM. Raw accumulators are
    // staged and the row scale is applied on read-back: the same single FP32 product as scaling before the store,
    // and __fmul_rn keeps it out of FMA contraction with the Hadamard adds, so the output bits are unchanged.
    float* sh_tile = reinterpret_cast<float*>(smem);
    const int t = lane & 3;
    const int64_t row_bytes = int64_t(N) + int64_t(N >> 7) * 4;
    // Per-lane column scales: loaded once, not after every epilogue barrier.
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

template <int CB, int BLOCK_M, bool IS_UP, bool SCATTER_B128 = false>
__device__ __forceinline__ void dispatch_bits(
    int bits_x2, const uint8_t* A, const float* scales, const uint16_t* B,
    const half* svh_ptr, const half* down_suh_ptr, float inv_scale_sq_val,
    void* output, OutputType out_type,
    const int32_t* scatter_tokens, const int32_t* scatter_slots, int stride_slots,
    float* out_scales,
    int first, int valid_m, int K, int N, int n0
) {
    switch (bits_x2) {
        case 4: fp8_gemm_tile<2, CB, BLOCK_M, IS_UP, SCATTER_B128>(A, scales, B, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, scatter_tokens, scatter_slots, stride_slots, out_scales, first, valid_m, K, N, n0); break;
        case 6: fp8_gemm_tile<3, CB, BLOCK_M, IS_UP, SCATTER_B128>(A, scales, B, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, scatter_tokens, scatter_slots, stride_slots, out_scales, first, valid_m, K, N, n0); break;
        case 8: fp8_gemm_tile<4, CB, BLOCK_M, IS_UP, SCATTER_B128>(A, scales, B, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, scatter_tokens, scatter_slots, stride_slots, out_scales, first, valid_m, K, N, n0); break;
        default: asm("trap;"); break;
    }
}

template <int CB, bool IS_UP, bool SCATTER_B128 = false>
__global__ __launch_bounds__(THREADS, 2) void grouped_fp8_projection(
    const uint8_t* __restrict__ input_fp8,
    const float* __restrict__ row_scales,
    Projection proj,
    CompactRoutes routes,
    int K, int N,
    const half* const* __restrict__ down_suh,
    const float* __restrict__ inv_scale_sq,
    void* __restrict__ output,
    OutputType out_type,
    const int32_t* __restrict__ scatter_slots,
    int stride_slots,
    float* __restrict__ out_scales
) {
    const int segment = blockIdx.z;
    if (segment >= routes.segment_ends[routes.experts - 1]) return;

    int lo = 0, hi = routes.experts - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (segment < routes.segment_ends[mid]) hi = mid;
        else lo = mid + 1;
    }
    const int expert = lo;
    const int first = expert
        ? int(routes.row_ends[expert - 1]) + (segment - int(routes.segment_ends[expert - 1])) * SEGMENT_ROWS
        : segment * SEGMENT_ROWS;
    const int count = min(int(routes.row_ends[expert]) - first, SEGMENT_ROWS);
    const int bits_x2 = proj.bits_x2[expert];
    const int col = blockIdx.y * BLOCK_N;

    const uint8_t* a_ptr = input_fp8 + int64_t(first) * K;
    const float* sc_ptr = row_scales + int64_t(first) * (IS_UP ? 1 : (K >> 7));
    const uint16_t* b_ptr = proj.trellis[expert];
    const half* svh_ptr = proj.svh[expert] + col;
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;
    const float inv_scale_sq_val = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;

    if (count > 64) {
        dispatch_bits<CB, 128, IS_UP, SCATTER_B128>(bits_x2, a_ptr, sc_ptr, b_ptr, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, routes.valid_tokens, scatter_slots, stride_slots, out_scales, first, count, K, N, col);
    } else if (count > 32) {
        dispatch_bits<CB, 64, IS_UP, SCATTER_B128>(bits_x2, a_ptr, sc_ptr, b_ptr, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, routes.valid_tokens, scatter_slots, stride_slots, out_scales, first, count, K, N, col);
    } else {
        dispatch_bits<CB, 32, IS_UP, SCATTER_B128>(bits_x2, a_ptr, sc_ptr, b_ptr, svh_ptr, down_suh_ptr, inv_scale_sq_val, output, out_type, routes.valid_tokens, scatter_slots, stride_slots, out_scales, first, count, K, N, col);
    }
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
// __fmul_rn/__fadd_rn block FMA contraction so v equals torch's fp32 (q * scale_a) + (q * scale_b) bit for bit.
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

// Final ring hop fused with Ergo's expert + shared output RMSNorm combine. One block per token row:
//   routed = bf16(sum_s w_s * bf16(v_s * rsqrt(mean(v_s^2) + eps) * expert_norm_scale[eid_s]))   s = 1..top_k
//   shared = bf16(v_0 * rsqrt(mean(v_0^2) + eps) * shared_norm_scale)
//   out    = bf16(routed + shared)
// with v_s = dequant(a_pack[r, s]) + dequant(b_pack[r, s]) in FP32. Rows >= valid_rows are written as 0.
// Reads each packed slot once; acc and v live in registers (hidden <= MAX_REG_HIDDEN).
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

// Up projection (epilogue: ReLU^2 -> had128 -> block-128 E4M3 act_fp8 + down_scales [num_valid, inter / 128])
// -> down projection (per-block scales in its K loop). Callers run the input rotation first.
template <int CB, bool SCATTER_B128>
cudaError_t launch_fp8(
    CompactRoutes routes,
    int capacity,
    Projection up, Projection down,
    int hidden, int inter,
    const float* inv_scale_sq,
    uint8_t* rot_fp8, float* up_scales,
    uint8_t* act_fp8, float* down_scales,
    void* output, OutputType out_type,
    const int32_t* scatter_slots, int stride_slots,
    cudaStream_t stream
) {
    // Pipeline (30 KiB) + per-row scales [SEGMENT_ROWS][K / 128] + scatter rows [SEGMENT_ROWS].
    // Up: 31 KiB. TP4 down (inter 1024): 34.5 KiB. EP4 down (inter 4096): 46.5 KiB.
    constexpr size_t max_smem = PIPE_SMEM + SEGMENT_ROWS * (MAX_INTER / 128 + 1) * sizeof(float);
    static_assert(EPI_ROWS * EPI_LD * sizeof(float) <= PIPE_SMEM, "epilogue tile must fit in the pipeline SMEM");
    static_assert(max_smem <= 48 * 1024, "no opt-in dynamic SMEM attribute is set");
    // GB10 (sm_121): 100 KiB shared per SM, 1 KiB reserved per CTA. Registers already cap the kernel at 2 CTAs/SM.
    static_assert(2 * (max_smem + 1024) <= 100 * 1024, "SMEM must not drop below 2 CTAs/SM");
    const size_t up_smem = PIPE_SMEM + SEGMENT_ROWS * 2 * sizeof(float);
    const size_t down_smem = PIPE_SMEM + SEGMENT_ROWS * (inter / 128 + 1) * sizeof(float);

    grouped_fp8_projection<CB, true, false><<<dim3(1, inter / BLOCK_N, capacity), THREADS, up_smem, stream>>>(
        rot_fp8, up_scales, up, routes, hidden, inter, down.suh, nullptr, act_fp8, FP16, nullptr, 0, down_scales
    );
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    grouped_fp8_projection<CB, false, SCATTER_B128><<<dim3(1, hidden / BLOCK_N, capacity), THREADS, down_smem, stream>>>(
        act_fp8, down_scales, down, routes, inter, hidden, nullptr, inv_scale_sq, output, out_type, scatter_slots, stride_slots,
        nullptr
    );
    return cudaGetLastError();
}

} // namespace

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
    CompactRoutes routes{valid_tokens, valid_experts, row_ends, segment_ends, experts};
    Projection up{up_trellis, up_suh, up_svh, up_bits};
    Projection down{down_trellis, down_suh, down_svh, down_bits};
    rotate_quant_permute_input<<<num_valid, THREADS, size_t(hidden) * sizeof(half), stream>>>(
        x, valid_tokens, valid_experts, up_suh, rot_fp8, up_scales, num_valid, hidden
    );
    auto err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = mul1
            ? launch_fp8<2, false>(routes, capacity, up, down, hidden, inter, inv_scale_sq,
                                   rot_fp8, up_scales, act_fp8, down_scales, compact_out,
                                   static_cast<OutputType>(out_type), nullptr, 0, stream)
            : launch_fp8<1, false>(routes, capacity, up, down, hidden, inter, inv_scale_sq,
                                   rot_fp8, up_scales, act_fp8, down_scales, compact_out,
                                   static_cast<OutputType>(out_type), nullptr, 0, stream);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

// TP4 path: x is the raw BF16 activation [rows, hidden]; topk_ids/slot_pos are [rows, top_k] int32,
// slot_pos[t, k] = sorted route row (or -1 when topk_ids[t, k] < 0). sorted_tokens/sorted_slots give each
// sorted row's destination token and pack slot (1..top_k) for the block-128 FP8 scatter.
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
    CompactRoutes routes{sorted_tokens, nullptr, row_ends, segment_ends, experts};
    Projection up{up_trellis, up_suh, up_svh, up_bits};
    Projection down{down_trellis, down_suh, down_svh, down_bits};
    rotate_quant_permute_input_bf16_by_token<<<rows, THREADS, size_t(hidden) * sizeof(half), stream>>>(
        x_bf16, topk_ids, slot_pos, up_suh, rot_fp8, up_scales, top_k, hidden
    );
    auto err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = mul1
            ? launch_fp8<2, true>(routes, capacity, up, down, hidden, inter, inv_scale_sq,
                                  rot_fp8, up_scales, act_fp8, down_scales, out_pack,
                                  BF16, sorted_slots, stride_slots, stream)
            : launch_fp8<1, true>(routes, capacity, up, down, hidden, inter, inv_scale_sq,
                                  rot_fp8, up_scales, act_fp8, down_scales, out_pack,
                                  BF16, sorted_slots, stride_slots, stream);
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
