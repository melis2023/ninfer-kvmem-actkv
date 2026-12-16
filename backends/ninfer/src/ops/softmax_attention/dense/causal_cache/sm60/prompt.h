#pragma once

// Prompt-route causal attention on sm_60 and sm_61 (Pascal): pure FP32 SIMT tiled attention over
// all nine supported D256 KV cache storages, fitting within Pascal's 48 KiB shared-memory limit
// (26.1 KiB static SMEM, zero workspace). Also serves position-split prompts on Pascal.

#include "core/paged_kv_view.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] bool causal_attention_prompt_sm60_applies(KvCacheStorage storage, std::int32_t batch);

void causal_attention_prompt_sm60_launch(const Tensor& q, const Tensor& positions, float scale,
                                         const PagedKVLayerView& cache, Tensor& out,
                                         cudaStream_t stream);

void causal_attention_prompt_sm60_launch(const Tensor& q, const Tensor& positions,
                                         const Tensor& valid_columns, const Tensor& table_rows,
                                         float scale, const PagedKVBatchLayerView& cache,
                                         Tensor& out, cudaStream_t stream);

void causal_attention_prompt_sm60_partial_launch(const Tensor& q, const Tensor& positions,
                                                 const Tensor& valid_columns,
                                                 const Tensor& table_rows, float scale,
                                                 PagedKVBatchLayerView cache, float* partial_out,
                                                 cudaStream_t stream);

} // namespace ninfer::ops::detail
