#pragma once

// ninfer::ops::detail - private launch prototypes for causal_conv1d.

#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The row counts of a split's three destinations, each positive and even. The whole-layer
// profiles (2048/2048/4096 and 2048/2048/6144) run instances with the rows as constants; any other
// partition (a tensor-parallel rank's share) passes them at run time.
struct CausalConvSplitGeometry {
    std::int32_t rows0 = 0;
    std::int32_t rows1 = 0;
    std::int32_t rows2 = 0;

    bool operator==(const CausalConvSplitGeometry&) const = default;
};

// The GDN gates a split call may compute in a block after the channel tiles (n = 0: none).
struct CausalConvGating {
    const __nv_bfloat16* a = nullptr;
    const __nv_bfloat16* b = nullptr;
    const float* A_log     = nullptr;
    const float* dt_bias   = nullptr;
    float* g               = nullptr;
    float* beta            = nullptr;
    std::int64_t n         = 0;
    std::int32_t heads     = 1;
    bool a_is_log          = true;
};

inline constexpr std::int32_t kCausalConvParallelMaxTokens = 32;

void causal_conv1d_prefill_launch(const Tensor& x, const Tensor& weight,
                                  const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                  cudaStream_t stream);
void causal_conv1d_prefill_split_launch(const Tensor& x, const Tensor& weight,
                                        const Tensor& conv_state_in, Tensor& conv_state_out,
                                        Tensor& out0, Tensor& out1, Tensor& out2,
                                        CausalConvSplitGeometry geometry, cudaStream_t stream);
void causal_conv1d_smallt_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream);
// `gating`, when given, also computes those gates in a block after the channel tiles.
void causal_conv1d_smallt_split_launch(const Tensor& x, const Tensor& weight,
                                       const Tensor& conv_state_in, Tensor& conv_state_out,
                                       Tensor& out0, Tensor& out1, Tensor& out2,
                                       CausalConvSplitGeometry geometry, cudaStream_t stream,
                                       const CausalConvGating* gating = nullptr);
// The slot form: column b of x ([C, B]) is one token of a sequence of its own, whose state is slot
// slots[b] of conv_states ([C, 3, Slots]); the destinations and the gates take column b.
void causal_conv1d_smallt_split_slots_launch(const Tensor& x, const Tensor& weight,
                                             Tensor& conv_states, const Tensor& slots, Tensor& out0,
                                             Tensor& out1, Tensor& out2,
                                             CausalConvSplitGeometry geometry, cudaStream_t stream,
                                             const CausalConvGating* gating = nullptr);
void causal_conv1d_decode_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream);
void causal_conv1d_snapshot_launch(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                   const Tensor& valid_columns, const Tensor& initial_state_slots,
                                   const Tensor& snapshot_base_slots, Tensor& out,
                                   cudaStream_t stream);

} // namespace ninfer::ops::detail
