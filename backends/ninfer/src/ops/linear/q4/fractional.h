#pragma once

#include "core/arena.h"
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
// AllowA8Int takes the integer products below for the MMA packing where the call has a workspace.
void fractional_q4(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   WorkspaceArena* workspace, cudaStream_t stream);

// The products with INT8 activations, as the packed INT4 release trained them: a token's inputs share
// the scale s = fp16(max(max|x| / 127, 2^-24)) and become a = rtne(x / s) clamped to -127..127. A group
// of 256 inputs adds up in INT32, sum(code a) + offset sum(a) times the group's scale in FP32, and s
// multiplies the sum over the groups. MMA packing only.
[[nodiscard]] std::size_t fractional_q4_int8_bytes(int k, int tokens);
void fractional_q4_int8(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                        cudaStream_t stream);

} // namespace ninfer::ops::detail
