#pragma once

// ninfer::ops::detail - private launch prototype for argmax.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream);
void argmax_second_launch(const Tensor& logits, const Tensor& first, Tensor& second,
                          std::int32_t valid_rows, cudaStream_t stream);

void argmax_shard_launch(const Tensor& logits, std::int32_t first_row, std::int32_t valid_rows,
                         Tensor& keys, cudaStream_t stream);
void argmax_merge_shards_launch(const Tensor& keys, Tensor& tokens, cudaStream_t stream);

// The FP32 words argmax_logprobs_launch takes for each tile of each column, and the tiles.
inline constexpr std::int32_t kArgmaxPartialWords = 4;
[[nodiscard]] std::int32_t argmax_logprobs_tiles(DType dtype, std::int32_t valid_rows);
void argmax_logprobs_launch(const Tensor& logits, const std::int32_t* ids, std::int32_t valid_rows,
                            Tensor& out, Tensor& logprobs, float* partials, cudaStream_t stream);

} // namespace ninfer::ops::detail
