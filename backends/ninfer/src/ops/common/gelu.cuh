#pragma once

// The tanh-approximated GELU 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) by CUDA's tanhf: the
// bits of Gemma 4's MLPs, and of the middles of its experts where no CPU thread computes a share of
// them. The products that a CPU shares take gelu_tanh of ops/common/silu.h, whose last bits differ.

namespace ninfer::ops {

__device__ __forceinline__ float device_gelu_tanh(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

} // namespace ninfer::ops
