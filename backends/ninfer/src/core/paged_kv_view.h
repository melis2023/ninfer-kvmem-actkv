#pragma once

// The non-owning page-table views that the attention and cache kernels read; the pools that own the
// pages are in core/paged_kv_cache.h, which includes this header.

#include "core/paged_kv_page.h"
#include "core/paged_kv_storage.h"
#include "core/tensor.h"

#include <cstdint>
#include <span>

namespace ninfer {

/** A prompt call leaves what a sequence stopped at `frontier` reads of a sealed cache's edge store
 * in `slot` of the store. */
struct SealedKVTap {
    std::int32_t frontier = 0;
    std::int32_t slot     = 0;
};

/**
 * One layer's edge store of a sealed cache: each sequence state's first and latest rows in INT8,
 * which every call writes and reads beside the sealed pages of the pool
 * (docs/maintainer/sealed-kv.md). A slot holds [page bytes][pages a head][KV heads] of a role.
 */
struct SealedKVEdges {
    std::uint8_t* keys        = nullptr;
    std::uint8_t* values      = nullptr;
    std::int64_t slot_bytes   = 0;       // from one slot's pages to the next slot's
    const std::int32_t* slots = nullptr; // device I32 [B]: each row's slot; null: `slot`
    std::int32_t slot         = 0;
    // A prompt call whose rows past the first are scratch: the slot's window keeps the rows it has.
    bool transient = false;
    std::span<const SealedKVTap> taps; // frontiers inside a prompt call, host values
    // Where the append and the attention of a prompt call are two Ops (PagedKVLayerView): the
    // chunk's window, sealed_kv_window_bytes a role, which the append writes and the attention
    // reads.
    std::uint8_t* key_window   = nullptr;
    std::uint8_t* value_window = nullptr;
};

/** Non-owning, single-sequence view consumed by growing-cache Ops. */
struct PagedKVLayerView {
    Tensor k_pages;
    Tensor v_pages;
    Tensor k_scale_pages;
    Tensor v_scale_pages;
    Tensor block_table;
    std::int32_t head_dim     = 0;
    std::int32_t num_kv_heads = 0;
    KvCacheStorage storage    = KvCacheStorage::BFloat16;
    // A rank of a position-split pool (DeviceKVPagePool) holds the physical pages p with
    // p % page_stride == page_residue, at page p / page_stride of its planes; 1 and 0 hold them all.
    std::int32_t page_stride  = 1;
    std::int32_t page_residue = 0;
    // A sealed storage's edge store, of sparse attention's order (SealedKVReader::SelectedBlocks);
    // unused by every other.
    SealedKVEdges edges;
};

/** Non-owning multi-sequence view consumed by batched growing-cache Ops. */
struct PagedKVBatchLayerView {
    Tensor k_pages;
    Tensor v_pages;
    Tensor k_scale_pages;
    Tensor v_scale_pages;
    Tensor block_tables;
    std::int32_t head_dim     = 0;
    std::int32_t num_kv_heads = 0;
    KvCacheStorage storage    = KvCacheStorage::BFloat16;
    // As PagedKVLayerView.
    std::int32_t page_stride  = 1;
    std::int32_t page_residue = 0;
    // A sealed storage's edge store; unused by every other.
    SealedKVEdges edges;
};

/** Rebinds one checked single-sequence table row as a one-row batched view. */
[[nodiscard]] PagedKVBatchLayerView single_row_paged_kv_batch_view(const PagedKVLayerView& cache);

} // namespace ninfer
