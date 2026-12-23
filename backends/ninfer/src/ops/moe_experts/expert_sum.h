#pragma once

// The output sum of a prompt call's experts, in one pass over their down planes.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Where launch_expert_sum leaves its sums: rounded to FP32, or in 2^-32 fixed point that starts
// (Fixed) or joins (AddFixed) a sum of several calls.
enum class SumTo { Values, Fixed, AddFixed };

// out[t][r] = the sum over token t's pairs p with a non-negative id of
// weights[p] * scales[3 * ids[p] + 2] * products[p][r] (no factor without scales), and
// shared_weights[t] * shared[t][r] when `shared` is given. Each term is rounded to 2^-32 on its own
// as the vector products round theirs (ops/common/fixed_point.cuh), so the order does not matter.
// The planes and `out` are 16-byte aligned; rows is a multiple of four.
struct ExpertSum {
    const float* products       = nullptr; // [tokens * per_token][rows]
    const float* weights        = nullptr; // [tokens * per_token]
    const std::int32_t* ids     = nullptr; // [tokens * per_token]
    const float* scales         = nullptr;
    int per_token               = 0;
    int rows                    = 0;
    int tokens                  = 0;
    const float* shared         = nullptr; // [tokens][rows]
    const float* shared_weights = nullptr; // [tokens]
    void* out                   = nullptr; // FP32 or fixed point [tokens][rows]
    SumTo to                    = SumTo::Values;
};

void launch_expert_sum(const ExpertSum& sum, cudaStream_t stream);

} // namespace ninfer::ops::detail
