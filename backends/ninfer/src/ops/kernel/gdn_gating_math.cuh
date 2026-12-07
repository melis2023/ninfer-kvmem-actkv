#pragma once

// ninfer::ops - the GDN gates of [H,T] elements, shared by gdn_gating_kernel and the gating block
// fused into causal_conv1d's small-T kernel. Transcendentals use fp32 CUDA math functions.

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

// The gates of elements start, start + stride, ... below n: gdn_gating_kernel's grid stride and the
// fused gating block of causal_conv1d's small-T kernel.
__device__ __forceinline__ void gdn_gating_elements(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                                    const float* A_log, const float* dt_bias,
                                                    float* g, float* beta, std::int64_t n,
                                                    std::int32_t heads, bool a_is_log,
                                                    std::int64_t start, std::int64_t stride) {
    for (std::int64_t i = start; i < n; i += stride) {
        const int h    = static_cast<int>(i % heads);
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        const float sp = softplus(av + dt_bias[h]);
        g[i]           = (a_is_log ? -expf(A_log[h]) : A_log[h]) * sp;
        beta[i]        = sigmoid(bv);
    }
}

} // namespace ninfer::ops
