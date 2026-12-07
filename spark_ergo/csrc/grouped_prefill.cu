#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "util.h"
#include "util.cuh"
#include "quant/hadamard_inner.cuh"
#include "quant/exl3_gemm_inner.cuh"

namespace {

constexpr int threads = EXL3_GEMM_BASE_THREADS;
constexpr int warps = threads / 32;
constexpr int columns = 128;
constexpr int segment_rows = 64;
constexpr int stages = 4;
constexpr float had_scale = 0.088388347648f;

enum OutputType { FP16, BF16, FP32 };

struct Projection {
    const uint16_t* const* trellis;
    const half* const* suh;
    const half* const* svh;
    const int* bits_x2;
};

struct Routes {
    const int64_t* order;
    const int64_t* row_ends;
    const int64_t* segment_ends;
    int experts;
    int top_k;
};

__device__ void store_output(void* output, OutputType type, int64_t index, float4 value) {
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

// Read the input token in place via the sorted slot map. Each expert has its own
// input scale, so each route produces its own rotated row for the up GEMM.
__global__ void rotate_input(const half* x, const int64_t* ids, Routes routes,
                             Projection up, half* rotated, void* output, OutputType type,
                             int slots, int hidden) {
    const int warp = blockIdx.x * warps + threadIdx.x / 32;
    const int sorted_slot = warp / (hidden / columns);
    if (sorted_slot >= slots) return;
    const int col = warp % (hidden / columns) * columns;
    const int64_t slot = routes.order[sorted_slot];
    const int64_t expert = ids[slot];
    if (expert < 0) {
        store_output(output, type, slot * hidden + col + 4 * (threadIdx.x % 32), {});
        return;
    }
    had_hf_r_128_inner<true, false>(x + slot / routes.top_k * hidden + col,
                                    rotated + int64_t(sorted_slot) * hidden + col,
                                    up.suh[expert] + col, had_scale);
}

template <int bits, int codebook, int rows>
__device__ __noinline__ float* project_tile(const half* input, const uint16_t* trellis,
                                           int valid_rows, int k, int n) {
    constexpr int frag_stages = rows == segment_rows ? 2 : 3;
    const auto* weight = trellis + blockIdx.y * columns * bits;
    return exl3_gemm_kernel_inner<bits, false, false, codebook, rows, 16, columns,
                                  stages, frag_stages, true, true>(
        input, weight, nullptr, valid_rows, k, columns, nullptr, nullptr, n);
}

template <int codebook, int rows>
__device__ float* project_width(int bits_x2, const half* input, const uint16_t* trellis,
                               int valid_rows, int k, int n) {
    switch (bits_x2) {
        case 4: return project_tile<2, codebook, rows>(input, trellis, valid_rows, k, n);
        case 6: return project_tile<3, codebook, rows>(input, trellis, valid_rows, k, n);
        case 8: return project_tile<4, codebook, rows>(input, trellis, valid_rows, k, n);
        default: asm("trap;"); return nullptr;
    }
}

__device__ float4 had128_fp32(float4 v, int lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y, s1 = v.z + v.w, d1 = v.z - v.w;
    float x0 = s0 + s1, x1 = d0 + d1, x2 = s0 - s1, x3 = d0 - d1;
    shuffle_had_f4x32(x0, x1, x2, x3, lane);
    return {x0 * had_scale, x1 * had_scale, x2 * had_scale, x3 * had_scale};
}

__device__ half4 activate_up_fp32(float4 v, const half* up_svh, const half* down_suh, int lane) {
    float4 h = had128_fp32(v, lane);
    const half4 su = reinterpret_cast<const half4*>(up_svh)[lane];
    const half4 sd = reinterpret_cast<const half4*>(down_suh)[lane];
    auto act = [](float val, float s_up, float s_dn) {
        const float u = fmaxf(val * s_up, 0.0f);
        return (u * u) * s_dn;
    };
    float4 d = had128_fp32({
        act(h.x, __low2float(su.x), __low2float(sd.x)),
        act(h.y, __high2float(su.x), __high2float(sd.x)),
        act(h.z, __low2float(su.y), __low2float(sd.y)),
        act(h.w, __high2float(su.y), __high2float(sd.y)),
    }, lane);
    return {__floats2half2_rn(d.x, d.y), __floats2half2_rn(d.z, d.w)};
}

__device__ float4 rotate_down(float4 v, const half* scale, int lane, float inv_scale_sq) {
    const float4 h = had128_fp32(v, lane);
    const half4 weight = reinterpret_cast<const half4*>(scale)[lane];
    // Match the mixed-K FP32 final Hadamard, then undo the outlier's power-of-two
    // rescaling in FP32 before rounding the local partial to its output dtype.
    return {
        (h.x * __low2float(weight.x)) * inv_scale_sq,
        (h.y * __high2float(weight.x)) * inv_scale_sq,
        (h.z * __low2float(weight.y)) * inv_scale_sq,
        (h.w * __high2float(weight.y)) * inv_scale_sq,
    };
}

template <int codebook, bool up>
__global__ __launch_bounds__(threads) void grouped_projection(
    const half* input, Projection projection, Routes routes, int k, int n,
    const half* const* down_suh, const float* inv_scale_sq, void* output, OutputType type) {
    const int segment = blockIdx.z;
    if (segment >= routes.segment_ends[routes.experts - 1]) return;

    // Upper-bound search skips empty/padding bins. A block owns this segment
    // and one 128-column tile, including the complete reduction along K.
    int lo = 0, hi = routes.experts - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (segment < routes.segment_ends[mid]) hi = mid;
        else lo = mid + 1;
    }
    const int expert = lo;
    const int first = expert ? routes.row_ends[expert - 1] +
        (segment - routes.segment_ends[expert - 1]) * segment_rows : segment * segment_rows;
    const int count = min(int(routes.row_ends[expert]) - first, segment_rows);
    const int bits_x2 = projection.bits_x2[expert];
    const auto* a = input + int64_t(first) * k;
    const auto* b = projection.trellis[expert];
    const float* tile;
    if (count > 48) tile = project_width<codebook, 64>(bits_x2, a, b, count, k, n);
    else if (count > 32) tile = project_width<codebook, 48>(bits_x2, a, b, count, k, n);
    else if (count > 16) tile = project_width<codebook, 32>(bits_x2, a, b, count, k, n);
    else tile = project_width<codebook, 16>(bits_x2, a, b, count, k, n);

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int col = blockIdx.y * columns;
    const half* scale = projection.svh[expert] + col;
    for (int row = warp; row < count; row += warps) {
        const float4 v = reinterpret_cast<const float4*>(tile + row * columns)[lane];
        if constexpr (up) {
            auto* dst = reinterpret_cast<half4*>(
                static_cast<half*>(output) + int64_t(first + row) * n + col
            );
            dst[lane] = activate_up_fp32(v, scale, down_suh[expert] + col, lane);
        } else {
            const int64_t slot = routes.order[first + row];
            const float inverse = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
            store_output(output, type, slot * n + col + 4 * lane,
                         rotate_down(v, scale, lane, inverse));
        }
    }
}

template <int codebook>
cudaError_t launch(const half* x, const int64_t* ids, Routes routes, int slots, int segments,
                   Projection up, Projection down, int hidden, int inter, const float* inv_scale_sq,
                   half* rotated, half* act, void* output, OutputType type, cudaStream_t stream) {
    rotate_input<<<(slots * (hidden / columns) + warps - 1) / warps, threads, 0, stream>>>(
        x, ids, routes, up, rotated, output, type, slots, hidden);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    constexpr size_t smem = exl3_gemm_smem_bytes(segment_rows, 16, columns, stages, 2, 4, false, true);
    static_assert(smem <= 48 * 1024);
    grouped_projection<codebook, true><<<dim3(1, inter / columns, segments), threads, smem, stream>>>(
        rotated, up, routes, hidden, inter, down.suh, nullptr, act, type);
    error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    grouped_projection<codebook, false><<<dim3(1, hidden / columns, segments), threads, smem, stream>>>(
        act, down, routes, inter, hidden, nullptr, inv_scale_sq, output, type);
    return cudaGetLastError();
}

} // namespace

extern "C" const char* spark_ergo_grouped_prefill(
    const half* x, const int64_t* ids, const int64_t* order, const int64_t* row_ends,
    const int64_t* segment_ends, int slots, int segments, int experts, int top_k, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, half* rotated, half* act, void* output, int type, int mul1, cudaStream_t stream) {
    Routes routes{order, row_ends, segment_ends, experts, top_k};
    Projection up{up_trellis, up_suh, up_svh, up_bits};
    Projection down{down_trellis, down_suh, down_svh, down_bits};
    const auto run = mul1 ? launch<2> : launch<1>;
    const auto error = run(x, ids, routes, slots, segments, up, down, hidden, inter, inv_scale_sq,
                           rotated, act, output, static_cast<OutputType>(type), stream);
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
