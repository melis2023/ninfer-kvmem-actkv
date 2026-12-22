#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Computes one vocabulary argmax per column:
 *
 *   out[t] = min argmax_{0 <= v < valid_rows} float(logits[v,t]).
 *
 * `logits` is contiguous BF16 or FP32 [physical_rows,T], `out` is contiguous I32 [T], and
 * 1 <= valid_rows <= physical_rows. Physical rows [valid_rows,physical_rows) do not
 * participate. Equal maxima select the lowest row index. `out` must not overlap `logits`.
 * The Op has no workspace and changes no state other than writing all of `out`.
 */
void argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream);

// A contiguous BF16 vocabulary shard [physical rows, columns] contributes one I64
// comparison key per column. Its public rows begin at first_row. A shard can contain
// padding only. The merge takes column-contiguous [columns, shards] keys and writes
// the same token IDs as argmax on the concatenated public logits.
void argmax_shard(const Tensor& logits, std::int32_t first_row, std::int32_t valid_rows,
                  Tensor& keys, cudaStream_t stream);
void argmax_merge_shards(const Tensor& keys, Tensor& tokens, cudaStream_t stream);

// The two highest finite BF16 vocabulary logits per column, ordered by descending value then
// ascending token id. Both outputs are contiguous I32 [T]; second excludes the token in first.
// Requires 2 <= valid_rows <= physical_rows. Inputs and outputs must not overlap. No workspace.
void argmax_top2(const Tensor& logits, Tensor& first, Tensor& second,
                 std::int32_t valid_rows, cudaStream_t stream);

// A draft head's token and its confidence, one per column: with r the row argmax() selects,
//
//   out[t] = ids[r] (device I32 [valid_rows]), or r without a map,
//   logprobs[t] = l[r,t] - log(sum_{v < valid_rows} exp(l[v,t])),
//
// the FP32 approximation target_logprobs() defines, for logits that are finite or -inf with a
// finite maximum; a NaN among them leaves a NaN. `logits` is contiguous BF16 or FP32
// [physical_rows,T], `out` I32 [T] and `logprobs` FP32 [T]; inputs and outputs do not overlap. Two
// launches.
void argmax_logprobs(const Tensor& logits, const std::int32_t* ids, std::int32_t valid_rows,
                     Tensor& out, Tensor& logprobs, WorkspaceArena& workspace, cudaStream_t stream);

// The workspace of an argmax_logprobs call of at most these rows and columns.
[[nodiscard]] std::size_t argmax_logprobs_workspace_bytes(std::int32_t valid_rows,
                                                          std::int32_t columns);

} // namespace ninfer::ops
