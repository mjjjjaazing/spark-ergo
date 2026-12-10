// Hardware E2M1 (FP4) conversions, opt-in with -DSPARK_ERGO_HW_E2M1=1. They need an arch-specific target such as
// -arch=sm_121a (ptxas rejects cvt .e2m1x2 on plain sm_121). Shared by prefill_comm_kernels_v3.cu and
// grouped_prefill_fp8_v3/v4.cu so all three keep the one bit contract of prefill_comm_v3.ref_encode_row / ref_decode_row:
//   encode  E2M1 round-to-nearest-even of each FP32, saturating at +-6 (cvt.rn.satfinite), then -0 (0x8) -> +0:
//           the software encoders never produce -0 (a negative x that rounds to 0 gets code 0).
//   decode  the exact E2M1 value as FP32; 0x8 gives -0.0f, as the software decoder does.
// Finite inputs only: the software encoders map NaN to code 7, and nothing relies on what the cvt makes of NaN.

#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#ifndef SPARK_ERGO_HW_E2M1
#define SPARK_ERGO_HW_E2M1 0
#endif

#if SPARK_ERGO_HW_E2M1

// Clears bit 3 of every nibble whose magnitude bits are 0 (0x8 -> 0x0). (n & 7) + 7 has bit 3 set iff n & 7 != 0 and
// stays below 16, so it never carries into the next nibble. One AND, one IADD, one LOP3.
__device__ __forceinline__ uint32_t e2m1_clear_neg_zero(uint32_t w) {
    return w & (((w & 0x77777777u) + 0x77777777u) | 0x77777777u);
}

// 8 FP32 -> 8 E2M1 codes, v[0] in the low nibble of byte 0 (cvt d, a, b puts b in the low nibble).
__device__ __forceinline__ uint32_t e2m1_pack8_hw(const float* v) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(out)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return e2m1_clear_neg_zero(out);
}

// 4 FP32 -> 4 E2M1 codes in the low 16 bits, v0 in the low nibble.
__device__ __forceinline__ uint32_t e2m1_pack4_hw(float v0, float v1, float v2, float v3) {
    uint16_t out;
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "mov.b16 %0, {b0, b1};\n"
        "}"
        : "=h"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return e2m1_clear_neg_zero(out);
}

// 8 E2M1 codes (code j in nibble j) -> 8 exact FP32 values. The low nibble of each byte becomes the low half.
__device__ __forceinline__ void e2m1_unpack8_hw(uint32_t w, float* o) {
    uint32_t h[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 p = *reinterpret_cast<const half2*>(&h[i]);
        o[2 * i] = __low2float(p);
        o[2 * i + 1] = __high2float(p);
    }
}

#endif  // SPARK_ERGO_HW_E2M1
