#pragma once

// ninfer::ops - gdn_gating kernel: elementwise GDN gate prep over [H,T].
// Transcendentals use fp32 CUDA math functions, not polynomial approximations.

#include "ops/kernel/gdn_gating_math.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace ninfer::ops {

__global__ void gdn_gating_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                  const float* A_log, const float* dt_bias, float* g, float* beta,
                                  std::int64_t n, std::int32_t heads, bool a_is_log) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    gdn_gating_elements(a, b, A_log, dt_bias, g, beta, n, heads, a_is_log, start, stride);
}

} // namespace ninfer::ops
