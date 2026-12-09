// SM121 small-M W8A16 GEMV: out[m, n] = bf16(sum_k x[m, k] * w[n, k] * scale[n] + bias[n]).
//
// x is BF16 [M, K] row-major, w is FP8 E4M3 [N, K] row-major (the transpose of the
// column-major [K, N] weight ErgoFp8PerTokenLinearMethod stores), scale is FP32 [N].
// Each warp streams ROWS weight rows with 16-byte lanes (512 B per row per step) and
// prefetches the next step. x stays BF16 (no activation quantization) and is read through
// L1, which all warps of an SM share; weights bypass L1 so x stays resident.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int max_m = 16;
constexpr int warps = 4;
constexpr int rows = 2;  // Weight rows per warp: x unpacking is shared across them.
constexpr int rows_per_cta = warps * rows;
constexpr int k_per_lane = 16;
constexpr int k_per_step = 32 * k_per_lane;

__device__ __forceinline__ uint4 load_stream(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void fp8x16_to_float(const uint4& v, float* f) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 lo(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(u[i] & 0xffffu), __NV_E4M3));
        const __half2 hi(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(u[i] >> 16), __NV_E4M3));
        const float2 a = __half22float2(lo);
        const float2 b = __half22float2(hi);
        f[4 * i + 0] = a.x;
        f[4 * i + 1] = a.y;
        f[4 * i + 2] = b.x;
        f[4 * i + 3] = b.y;
    }
}

__device__ __forceinline__ void int8x16_to_float(const uint4& v, float* f) {
    const int8_t* p = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        f[i] = static_cast<float>(p[i]);
    }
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

template <int M, typename OutT, bool IsInt8 = false, int Rows = rows>
__global__ void __launch_bounds__(warps * 32)
fp8_gemv_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
                const float* __restrict__ scale, const __nv_bfloat16* __restrict__ bias,
                OutT* __restrict__ out, int n_total, int k_total) {
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * Rows;
    if (n0 >= n_total) return;  // Warp-uniform.

    // A row past N re-reads the last row and is never written.
    const uint8_t* w_row[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) w_row[r] = w + static_cast<size_t>(min(n0 + r, n_total - 1)) * k_total;

    float acc[Rows][M];
#pragma unroll
    for (int r = 0; r < Rows; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

    int k = lane * k_per_lane;
    uint4 cur[Rows];
    if (k < k_total) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) cur[r] = load_stream(w_row[r] + k);
    }
    for (; k < k_total; k += k_per_step) {
        uint4 next[Rows];
        const bool more = k + k_per_step < k_total;
#pragma unroll
        for (int r = 0; r < Rows; ++r) next[r] = more ? load_stream(w_row[r] + k + k_per_step) : cur[r];

        float wf[Rows][k_per_lane];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if constexpr (IsInt8) {
                int8x16_to_float(cur[r], wf[r]);
            } else {
                fp8x16_to_float(cur[r], wf[r]);
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * k_total + k);
            const uint4 a = __ldg(xp);
            const uint4 b = __ldg(xp + 1);
            const uint32_t xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // BF16 -> FP32 is a 16-bit shift.
                const float lo = __uint_as_float(xs[j] << 16);
                const float hi = __uint_as_float(xs[j] & 0xffff0000u);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    acc[r][m] = fmaf(lo, wf[r][2 * j], acc[r][m]);
                    acc[r][m] = fmaf(hi, wf[r][2 * j + 1], acc[r][m]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) cur[r] = next[r];
    }

    // Butterfly reduce; afterwards every lane holds every sum.
    float mine = 0.f;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
            if (lane == r * M + m) mine = v;
        }
    }
    // Rows * M <= 32: lane r * M + m writes out[m, n0 + r].
    if (lane < Rows * M) {
        const int r = lane / M;
        const int m = lane % M;
        const int n = n0 + r;
        if (n < n_total) {
            float y = mine * scale[n];
            if (bias) y += __bfloat162float(bias[n]);
            out[static_cast<size_t>(m) * n_total + n] = cvt_out<OutT>(y);
        }
    }
}

template <typename OutT>
using LaunchT = void (*)(dim3, cudaStream_t, const __nv_bfloat16*, const uint8_t*, const float*,
                         const __nv_bfloat16*, OutT*, int, int);

template <int M, typename OutT, bool IsInt8, int Rows = rows>
void launch_typed(dim3 grid, cudaStream_t stream, const __nv_bfloat16* x, const uint8_t* w, const float* scale,
                  const __nv_bfloat16* bias, OutT* out, int n, int k) {
    fp8_gemv_kernel<M, OutT, IsInt8, Rows><<<grid, warps * 32, 0, stream>>>(x, w, scale, bias, out, n, k);
}

template <typename OutT, bool IsInt8>
constexpr LaunchT<OutT> launches_typed[max_m] = {
    launch_typed<1, OutT, IsInt8>,  launch_typed<2, OutT, IsInt8>,  launch_typed<3, OutT, IsInt8>,
    launch_typed<4, OutT, IsInt8>,  launch_typed<5, OutT, IsInt8>,  launch_typed<6, OutT, IsInt8>,
    launch_typed<7, OutT, IsInt8>,  launch_typed<8, OutT, IsInt8>,  launch_typed<9, OutT, IsInt8>,
    launch_typed<10, OutT, IsInt8>, launch_typed<11, OutT, IsInt8>, launch_typed<12, OutT, IsInt8>,
    launch_typed<13, OutT, IsInt8>, launch_typed<14, OutT, IsInt8>, launch_typed<15, OutT, IsInt8>,
    launch_typed<16, OutT, IsInt8>,
};

template <typename OutT, bool IsInt8>
const char* dispatch_typed(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    if (m < 1 || m > max_m || n < 1 || k < k_per_lane || k % k_per_lane) {
        return "SM121 GEMV needs 1 <= M <= 16, N >= 1 and K a positive multiple of 16";
    }
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) {
        return "SM121 GEMV needs 16-byte aligned x and w";
    }
    const dim3 grid((n + rows_per_cta - 1) / rows_per_cta);
    launches_typed<OutT, IsInt8>[m - 1](grid, stream, static_cast<const __nv_bfloat16*>(x),
                                        static_cast<const uint8_t*>(w), scale,
                                        static_cast<const __nv_bfloat16*>(bias),
                                        static_cast<OutT*>(out), n, k);
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}

static_assert(rows * max_m <= 32, "one output per lane");

}  // namespace

extern "C" int spark_ergo_fp8_gemv_sm121_max_m() { return max_m; }

// Returns nullptr on success, else a static error string.
extern "C" const char* spark_ergo_fp8_gemv_sm121(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch_typed<__nv_bfloat16, false>(x, w, scale, bias, out, m, n, k, stream);
}

extern "C" const char* spark_ergo_fp8_gemv_sm121_fp16(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch_typed<__half, false>(x, w, scale, bias, out, m, n, k, stream);
}

extern "C" const char* spark_ergo_fp8_gemv_sm121_fp32(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch_typed<float, false>(x, w, scale, bias, out, m, n, k, stream);
}

extern "C" const char* spark_ergo_int8_gemv_sm121(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch_typed<__nv_bfloat16, true>(x, w, scale, bias, out, m, n, k, stream);
}

extern "C" const char* spark_ergo_int8_gemv_sm121_fp16(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch_typed<__half, true>(x, w, scale, bias, out, m, n, k, stream);
}

extern "C" const char* spark_ergo_int8_gemv_sm121_fp32(
    const void* x, const void* w, const float* scale, const void* bias, void* out,
    int m, int n, int k, cudaStream_t stream) {
    return dispatch_typed<float, true>(x, w, scale, bias, out, m, n, k, stream);
}
