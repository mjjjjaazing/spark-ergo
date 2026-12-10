// SM121 single-pass W8A16 INT8 tensor-core GEMM for 1 <= M <= 64:
//   out[m, n] = out_t(sum_k x[m, k] * w[n, k] * scale[n] + bias[n]).
//
// x is BF16 [M, K] row-major, w is symmetric per-channel INT8 [N, K] row-major (the transpose
// of the column-major [K, N] weight the shared LM head stores), scale is FP32 [N], bias is
// optional BF16 [N]. `int8_gemv_sm121` re-streams w once per 16 rows of x; this kernel
// streams it once for all M <= 64 rows.
//
// Tiling: a CTA owns 128 weight rows (16 warps x 8 rows) and walks K in 128-wide chunks.
// Each warp issues mma.sync.m16n8k16 (BF16 in, FP32 accumulate) with x as A (16 tokens per
// m-tile, MT = ceil(M / 16) tiles) and its 8 weight rows as B (n = 8).
//   * Weights skip shared memory: lane (g, t) = (lane / 4, lane % 4) reads its B row n0 + g
//     straight into registers with 16-byte ld.global.nc.L1::no_allocate loads at K offsets
//     16t and 64 + 16t of each chunk (4 lanes -> 128 contiguous bytes per row per chunk).
//     The dot product does not care about K order, so mma step j of half h uses physical K
//     64h + 16t + 4j + {0, 1} for logical K {2t, 2t + 1} and + {2, 3} for {2t + 8, 2t + 9}:
//     each 4-byte word of a load is one step's B fragment, dequantized in registers.
//     A ring of `stages` chunks keeps 3 chunks of loads in flight per warp (48 KiB per CTA).
//   * x chunks [MT * 16, 128] are double-buffered in shared memory with cp.async.cg and read
//     with the same K permutation (lds.128, rows padded by 16 B so quarter-warps hit distinct
//     banks). Rows past M re-read row M - 1 and are never written.
//   * The epilogue applies scale[n] and bias[n] in FP32, then casts to the output type.
// Graph-safe: no host sync, no allocation, static shared memory only (<= 34 KiB).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int max_m = 64;
constexpr int warps = 16;
constexpr int rows_per_warp = 8;  // mma N.
constexpr int rows_per_cta = warps * rows_per_warp;
constexpr int bk = 128;  // K per chunk: two 64-wide halves, one 16-byte weight load each.
constexpr int stages = 4;  // Weight chunks per warp held in registers (current + 3 in flight).
constexpr int x_stride = bk * 2 + 16;  // Bytes per shared x row.

__device__ __forceinline__ uint4 load_stream(const int8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }

__device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }

// Bytes `lo` and `lo + 1` of v as INT8 -> BF16x2 (exact: |q| <= 127), lower K in the low half.
__device__ __forceinline__ uint32_t int8x2_to_bf16x2(uint32_t v, int lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(v >> (8 * lo))),
                                                   static_cast<float>(static_cast<int8_t>(v >> (8 * lo + 8))));
    return reinterpret_cast<const uint32_t&>(h);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename OutT>
__device__ __forceinline__ OutT cvt_out(float y);

template <>
__device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float y) {
    return __float2bfloat16(y);
}

template <>
__device__ __forceinline__ __half cvt_out<__half>(float y) {
    return __float2half(y);
}

template <>
__device__ __forceinline__ float cvt_out<float>(float y) {
    return y;
}

template <int MT, typename OutT>
__global__ void __launch_bounds__(warps * 32, 1)
int8_mm_kernel(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w,
               const float* __restrict__ scale, const __nv_bfloat16* __restrict__ bias,
               OutT* __restrict__ out, int m_total, int n_total, int k_total) {
    __shared__ __align__(16) uint8_t xs[2][MT * 16][x_stride];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * rows_per_cta + (tid >> 5) * rows_per_warp;
    const int chunks = (k_total + bk - 1) / bk;
    // Rows past N re-read row N - 1 and are never written; such warps still join the barriers.
    const int8_t* w_row = w + static_cast<size_t>(min(n0 + g, n_total - 1)) * k_total + 16 * t;

    uint4 wr[stages][2];
#pragma unroll
    for (int s = 0; s < stages; ++s) {
        if (s < chunks) {
            wr[s][0] = load_stream(w_row + s * bk);
            wr[s][1] = s * bk + 64 < k_total ? load_stream(w_row + s * bk + 64) : make_uint4(0, 0, 0, 0);
        }
    }

    // One 16-byte cp.async per (row, 8-element column) of the chunk; K % 64 == 0, so the last
    // chunk holds 64 or 128 columns.
    auto load_x = [&](int stage, int c) {
        const int k0 = c * bk;
        const int pieces = min(bk, k_total - k0) / 8;
        for (int p = tid; p < MT * 16 * (bk / 8); p += warps * 32) {
            const int r = p / (bk / 8);
            const int q = p % (bk / 8);
            if (q < pieces) {
                cp_async16(&xs[stage][r][q * 16], x + static_cast<size_t>(min(r, m_total - 1)) * k_total + k0 + q * 8);
            }
        }
    };

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

    load_x(0, 0);
    cp_async_commit();
    for (int c0 = 0; c0 < chunks; c0 += stages) {
#pragma unroll
        for (int s = 0; s < stages; ++s) {
            const int c = c0 + s;
            if (c >= chunks) break;  // CTA-uniform.
            if (c + 1 < chunks) load_x((c + 1) & 1, c + 1);
            cp_async_commit();  // Possibly empty: keeps one group per chunk.
            cp_async_wait_1();  // Chunk c's x has landed (only chunk c + 1 may be pending).
            __syncthreads();

            const uint8_t* xc = &xs[c & 1][0][0];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h == 1 && c * bk + 64 >= k_total) break;  // CTA-uniform 64-wide tail.
                const uint32_t wv[4] = {wr[s][h].x, wr[s][h].y, wr[s][h].z, wr[s][h].w};
                uint32_t b[4][2];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    b[j][0] = int8x2_to_bf16x2(wv[j], 0);
                    b[j][1] = int8x2_to_bf16x2(wv[j], 2);
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    // Tokens 16mt + g (a0, a2) and 16mt + g + 8 (a1, a3), physical K 64h + 16t .. + 15.
                    const uint8_t* r0 = xc + (mt * 16 + g) * x_stride + (h * 64 + 16 * t) * 2;
                    const uint8_t* r1 = r0 + 8 * x_stride;
                    const uint4 p0 = *reinterpret_cast<const uint4*>(r0);
                    const uint4 p1 = *reinterpret_cast<const uint4*>(r0 + 16);
                    const uint4 q0 = *reinterpret_cast<const uint4*>(r1);
                    const uint4 q1 = *reinterpret_cast<const uint4*>(r1 + 16);
                    const uint32_t lo[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                    const uint32_t hi[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        mma_bf16(acc[mt], lo[2 * j], hi[2 * j], lo[2 * j + 1], hi[2 * j + 1], b[j][0], b[j][1]);
                    }
                }
            }

            const int next = c + stages;
            if (next < chunks) {
                wr[s][0] = load_stream(w_row + next * bk);
                wr[s][1] = next * bk + 64 < k_total ? load_stream(w_row + next * bk + 64) : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();  // Stage c & 1 is refilled with chunk c + 2 next iteration.
        }
    }

    // acc[mt] = {(token g, row 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)} of m-tile mt.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 2 * t + j;
        if (n >= n_total) continue;
        const float sc = scale[n];
        const float bi = bias ? __bfloat162float(bias[n]) : 0.f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int m = mt * 16 + g + 8 * half;
                if (m < m_total) out[static_cast<size_t>(m) * n_total + n] = cvt_out<OutT>(acc[mt][2 * half + j] * sc + bi);
            }
        }
    }
}

template <int MT, typename OutT>
void launch(dim3 grid, cudaStream_t stream, const void* x, const void* w, const float* scale, const void* bias,
            void* out, int m, int n, int k) {
    int8_mm_kernel<MT, OutT><<<grid, warps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const int8_t*>(w), scale,
        static_cast<const __nv_bfloat16*>(bias), static_cast<OutT*>(out), m, n, k);
}

template <typename OutT>
const char* dispatch(const void* x, const void* w, const float* scale, const void* bias, void* out,
                     int m, int n, int k, cudaStream_t stream) {
    if (m < 1 || m > max_m || n < 1 || k < 64 || k % 64) {
        return "SM121 INT8 MM needs 1 <= M <= 64, N >= 1 and K a positive multiple of 64";
    }
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) {
        return "SM121 INT8 MM needs 16-byte aligned x and w";
    }
    const dim3 grid((n + rows_per_cta - 1) / rows_per_cta);
    switch ((m + 15) / 16) {
        case 1: launch<1, OutT>(grid, stream, x, w, scale, bias, out, m, n, k); break;
        case 2: launch<2, OutT>(grid, stream, x, w, scale, bias, out, m, n, k); break;
        case 3: launch<3, OutT>(grid, stream, x, w, scale, bias, out, m, n, k); break;
        default: launch<4, OutT>(grid, stream, x, w, scale, bias, out, m, n, k); break;
    }
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}

}  // namespace

// Each returns nullptr on success, else a static error string.
extern "C" const char* spark_ergo_int8_mm_sm121_bf16(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch<__nv_bfloat16>(x, w, scale, bias, out, m, n, k, stream);
}

extern "C" const char* spark_ergo_int8_mm_sm121_fp16(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch<__half>(x, w, scale, bias, out, m, n, k, stream);
}

extern "C" const char* spark_ergo_int8_mm_sm121_fp32(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch<float>(x, w, scale, bias, out, m, n, k, stream);
}
