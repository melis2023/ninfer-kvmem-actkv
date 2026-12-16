#pragma once

// The towers' activations over the approximate exponential and reciprocal of the special function
// unit. Their results are rounded to 8 significant bits or fewer next, far above the 2^-22 these
// lose, and neither has the slow path an exact division takes for a zero or a huge operand.

#include "ops/common/math.cuh"

namespace ninfer::models::dexter::kernels {

// 2^x with subnormal operands and results flushed to zero.
__device__ __forceinline__ float exp2_flushed(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float reciprocal(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// The power is infinite for a large negative x, and its reciprocal zero.
__device__ __forceinline__ float sigmoid(float x) {
    return reciprocal(1.0f + exp2_flushed(-ops::kLog2e * x));
}

__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

// 0.5 x (1 + tanh(y)) is x sigmoid(2 y), y = sqrt(2 / pi) (x + 0.044715 x^3).
__device__ __forceinline__ float gelu_tanh(float x) {
    constexpr float scale = 2.0f * 0.7978845608028654f;
    return x * sigmoid(scale * __fmaf_rn(0.044715f * x * x, x, x));
}

} // namespace ninfer::models::dexter::kernels
