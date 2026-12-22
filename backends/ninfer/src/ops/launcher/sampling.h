#pragma once

// ninfer::ops::detail - private launch prototype for sample.

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void sample_batch_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, std::int32_t position_offset, DeviceSpan workspace,
                         cudaStream_t stream);

void draft_shard_candidates_launch(const Tensor&, std::int32_t first, std::int32_t rows, Tensor&,
                                   WorkspaceArena&, cudaStream_t);
void sample_draft_shards_launch(const Tensor&, std::int32_t domain, const SamplingConfig*,
                                const Tensor& positions, std::int32_t purpose, Tensor&,
                                cudaStream_t);

void increment_token_counts_launch(const Tensor& token_ids, Tensor& token_counts,
                                   cudaStream_t stream);

[[nodiscard]] std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain,
                                                         std::int32_t columns);

} // namespace ninfer::ops::detail
