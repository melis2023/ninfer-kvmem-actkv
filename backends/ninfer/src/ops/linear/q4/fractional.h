#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include <cuda_runtime.h>
#include <string_view>
#include "ninfer/ops/linear_policy.h"

namespace ninfer::ops::detail {

// Device-profile routes; every schedule gives the same bits. `vector`, one token (any count where
// the tensor cores have no BF16): `r2`, `r4` and `r8` give a warp that many rows. `matrix`, 2 to 16
// tokens of the MMA packing: `prefetch4` reads four k-steps of codes ahead instead of eight.
inline constexpr std::string_view kFractionalQ4VectorRoute = "fractional_q4/vector";
inline constexpr std::string_view kFractionalQ4MatrixRoute = "fractional_q4/matrix";

void validate_fractional_q4(int n, int k, LinearPolicy policy);
void fractional_q4(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream);

} // namespace ninfer::ops::detail
