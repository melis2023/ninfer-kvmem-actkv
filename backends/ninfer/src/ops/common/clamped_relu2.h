#pragma once

// Rounding to BF16 and the clamped squared ReLU from correctly rounded operations only, so that the
// GPU's kernels and the CPU's expert products give the same bits. Host translation units that
// include this header build with floating-point contraction off.

#include "ops/common/silu.h"

#include <cstdint>
#if !defined(__CUDA_ARCH__)
#    include <bit>
#endif

#if defined(__CUDACC__)
#    define NINFER_RELU2_HD __host__ __device__ __forceinline__
#else
#    define NINFER_RELU2_HD inline
#endif

namespace ninfer::ops {

// x rounded to BF16, to nearest with ties to even.
NINFER_RELU2_HD float bf16_value(float x) {
#if defined(__CUDA_ARCH__)
    std::uint32_t bits = __float_as_uint(x);
#else
    auto bits = std::bit_cast<std::uint32_t>(x);
#endif
    bits = (bits + 0x7FFFU + (bits >> 16 & 1U)) & 0xFFFF0000U;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

// The FP32 sum of a product through (16 tanh(max(x, 0) / 16))^2, the activation of Mistral 5's
// routed experts. Its implementation rounds the product to BF16, then the clamp 16 tanh(x / 16) to
// BF16 before it squares it (vLLM's `clamped_relu2`). The square of a BF16 value is exact in FP32;
// the caller rounds it.
NINFER_RELU2_HD float clamped_relu2(float sum) {
    namespace s   = silu_detail;
    const float x = bf16_value(sum);
    if (!(x > 0.0F)) { return 0.0F; }
    const float a = bf16_value(s::mul(16.0F, portable_tanh(s::mul(x, 1.0F / 16.0F))));
    return s::mul(a, a);
}

} // namespace ninfer::ops

#undef NINFER_RELU2_HD
