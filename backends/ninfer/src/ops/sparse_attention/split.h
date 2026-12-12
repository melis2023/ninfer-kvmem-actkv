#pragma once

// The sparse attention's calls of up to eight queries over a BF16 cache, on tensor cores: one CTA
// for each (query, KV head, 64 positions of the list) leaves a partial softmax that a second launch
// merges, over a grid fixed for any position.

#include "ninfer/ops/sparse_attention.h"

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kSparseHeadDim        = 256;
inline constexpr int kSparseTopBlocks      = 512;
inline constexpr int kSparseSplitTokens    = 8;
inline constexpr int kSparseSplitPositions = 64;
// The selected blocks and the query's own.
inline constexpr int kSparseMaxPositions = 4 * kSparseTopBlocks + 3;
inline constexpr int kSparseSplits =
    (kSparseMaxPositions + kSparseSplitPositions - 1) / kSparseSplitPositions;
// A partial softmax: the unnormalised output, its maximum and its sum.
inline constexpr int kSparsePartialFloats = kSparseHeadDim + 2;

struct SplitAttention {
    const void* q                   = nullptr; // BF16 [256, q heads, tokens], rotated
    const std::int32_t* first       = nullptr;
    const std::int32_t* selected    = nullptr;
    const std::int32_t* counts      = nullptr;
    const void* k_pages             = nullptr; // BF16, pages of 64 or 4 positions
    const void* v_pages             = nullptr;
    const std::int32_t* block_table = nullptr;
    float* partial                  = nullptr;
    void* out                       = nullptr;
    float scale                     = 1.0F;
    std::int32_t tokens             = 0;
    std::int32_t kv_heads           = 0;
    std::int32_t group              = 0; // query heads per KV head
    bool streamed                   = false;
    AttentionGate gate;
};

// Whether the tensor-core form takes a call with `group` query heads per KV head on the calling
// thread's device.
[[nodiscard]] bool split_attention_supported(std::int32_t group, std::int32_t q_heads);

void launch_split_attention(const SplitAttention& call, cudaStream_t stream);

} // namespace ninfer::ops::detail
