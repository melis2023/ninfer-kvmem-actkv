#pragma once

#include <cuda_runtime.h>

#include <cmath>

namespace ninfer::ops {

// sin and cos of the exact product of an FP32 position and frequency. FP32 rounds the product by
// up to half an ulp, 0.03 radians at a million positions, so the rounding error, which one fused
// multiply-add gives, turns the rounded angle's sine and cosine the rest of the way. Where the
// product is exact the result is sincosf's.
__device__ __forceinline__ void rope_sincos(float position, float frequency, float* sine,
                                            float* cosine) {
    const float angle = position * frequency;
    const float rest  = fmaf(position, frequency, -angle);
    float s, c;
    sincosf(angle, &s, &c);
    const float square = rest * rest;
    const float s1     = fmaf(rest * square, -1.0F / 6.0F, rest);
    const float c1     = fmaf(square, -0.5F, 1.0F);
    *sine              = fmaf(c, s1, s * c1);
    *cosine            = fmaf(-s, s1, c * c1);
}

} // namespace ninfer::ops
