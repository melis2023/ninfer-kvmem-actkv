#pragma once

#include "core/tensor.h"
#include "ninfer/ops/moe_expert_prefetch.h"
#include "ninfer/ops/sparse_moe.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * For a SparseMoe decode call's L2 read-ahead of the experts it is likely to choose
 * (ops/moe_expert_prefetch.h). sparse_moe_router_scores writes the router's FP32 scores of one
 * column x (BF16 [2048,1]) as the decode route computes them, the 256 experts' logits then the
 * shared gate's, into scores[0, 257). sparse_moe_expert_spans gives the routed banks' planes
 * (gate/up and down codes, high bits and scales), each of which stores the 256 experts one after
 * another, as an ExpertPrefetch whose ids and count the caller sets. Both validate the weights as
 * sparse_moe does; neither writes them.
 */
void sparse_moe_router_scores(const Tensor& x, const SparseMoeWeights& weights, float* scores,
                              cudaStream_t stream);
[[nodiscard]] ExpertPrefetch sparse_moe_expert_spans(const SparseMoeWeights& weights);

} // namespace ninfer::ops
