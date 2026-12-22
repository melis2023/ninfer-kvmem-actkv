#pragma once

// Sparse attention over a sealed KV cache (docs/maintainer/sealed-kv.md) as
// sparse_softmax_attention launches it.

#include "ninfer/kv_cache_storage.h"
#include "ninfer/ops/sparse_attention.h"
#include "ops/softmax_attention/dense/sealed/launch.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::sealed {

// One sequence's cache of one layer. The value pages are in ValueOrder::Runs.
struct SparseCache {
    const int* first                = nullptr; // device word: the position of the query is
    std::int32_t offset             = 0;       // that word plus `offset`
    const std::uint8_t* key_pages   = nullptr;
    const std::uint8_t* value_pages = nullptr;
    const std::int32_t* table       = nullptr;
    const std::uint8_t* key_store   = nullptr; // the sequence's slot of the edge store
    const std::uint8_t* value_store = nullptr;
};

struct SparseCall {
    const __nv_bfloat16* q = nullptr; // [256, query heads, tokens]
    const int* selected    = nullptr; // [stride, tokens], in increasing order
    const int* counts      = nullptr; // [tokens]
    // Null, or [stride, tokens]: bit j of entry i holds whether row 4 selected[i] + j is read. A
    // query that reads single positions (Mistral 5) lists their blocks with their rows.
    const std::uint8_t* masks = nullptr;
    std::int32_t stride       = 512; // entries a query's list holds
    // The query reads its own incomplete block beside the list; without, the list holds every
    // block it reads.
    bool own = true;
    // The chunk's window in a call of more than kSealedKVStoreColumns queries.
    const std::uint8_t* key_window   = nullptr;
    const std::uint8_t* value_window = nullptr;
    std::int32_t window_pages        = 0;
    float scale                      = 0.0F;
    std::int32_t tokens              = 0;
    std::int32_t kv_heads            = 0;
    std::int32_t group               = 0; // query heads of a CTA, at most 16
    std::int32_t head_groups         = 1; // CTAs a KV head: group * head_groups query heads
    Format format{};
};

// The calls whose queries keep partial softmaxes in the workspace.
inline constexpr std::int32_t kSparseSplitTokens = 8;

// The most entries of a query's list.
inline constexpr std::int32_t kSparseMostEntries = 2048;

[[nodiscard]] std::size_t sparse_attention_workspace_bytes(std::int32_t q_heads,
                                                           std::int32_t tokens);

// `caches`: the cache of one sequence, whose queries take consecutive positions, or in a call of
// at most kSparseSplitTokens queries one cache a query.
void sparse_attention(const SparseCall& call, std::span<const SparseCache> caches,
                      WorkspaceArena& workspace, __nv_bfloat16* out, const AttentionGate& gate,
                      cudaStream_t stream);

// Loads the kernels of every call over a cache of `storage`.
void load_sparse(KvCacheStorage storage);

} // namespace ninfer::ops::sealed
