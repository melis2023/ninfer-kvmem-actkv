// Device functions that quantize rotated values to INT8 with the bits of OrbitQuant's kernels
// (orbitquant/rpbh.cuh).
#pragma once

#include <cstdint>

namespace ninfer::ops::detail {

// a / b with the bits of __fdiv_rn for finite numbers, `inverse` being 1 / b rounded.
__device__ __forceinline__ float divide(float a, float b, float inverse) {
    float quotient = a * inverse;
    if (inverse > 0.0F) {
        quotient = __fmaf_rn(__fmaf_rn(-quotient, b, a), inverse, quotient);
        quotient = __fmaf_rn(__fmaf_rn(-quotient, b, a), inverse, quotient);
    }
    return quotient;
}

// The scale of a row whose largest magnitude is `peak`, and the codes of its values.
struct PeakCodes {
    float scale, inverse;

    __device__ __forceinline__ explicit PeakCodes(float peak) {
        peak              = fmaxf(peak, 1e-12F);
        const bool finite = peak < __uint_as_float(0x7F800000U);
        scale             = finite ? divide(peak, 127.0F, 1.0F / 127.0F) : peak;
        inverse           = __frcp_rn(scale);
    }

    // The code is in the low 8 bits: the sum rounds to an integer, ties to even, in the low bits of
    // the float. NaN gives -127.
    __device__ __forceinline__ int operator()(float value) const {
        return __float_as_int(fmaxf(divide(value, scale, inverse), -127.0F) + 12582912.0F);
    }
};

} // namespace ninfer::ops::detail
