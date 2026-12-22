#pragma once

#include "core/paged_kv_view.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * A streamed sparse-attention layer of one sequence (Qwen3.8-Flash-Next QSA): its whole paged KV
 * lives in host memory that the device addresses directly (pinned, under unified addressing), and
 * the device holds a pool of `slots` pages of kKvStreamPageTokens positions each -- one indexer
 * block, every KV head, every plane of the storage -- with the residency map below in device
 * memory at fixed addresses, which captured graphs keep.
 *
 * The host copy is laid out as a resident layer with an optional block table (identity when
 * absent): planes [leading, 64, heads, pages], in the order kv_cache_append writes through the
 * table. The pool's planes are [leading, 4, heads, slots] and the map's `table` is its block table:
 * block b lives in slot table[b], or nowhere (-1). sparse_softmax_attention reads the pool through
 * that table.
 *
 * Before the attention of up to kKvStreamMaxTokens queries at consecutive positions
 * first .. first + tokens - 1, after the append that wrote those positions into the host copy,
 * kv_stream_resolve makes resident every block the attention reads: each query's selected blocks
 * and its own incomplete block. A block that is missing takes a slot no block of this call uses,
 * by a CLOCK sweep (second chance), and is copied from the host copy. Blocks the append wrote
 * (first / 4 .. (first + tokens - 1) / 4) are copied again when the call reads them and evicted
 * when it does not, so no slot ever holds bytes older than the host copy. The map's counters
 * record the calls, the blocks looked up and the blocks copied.
 *
 * A wide call (a prompt chunk) reads its layer from a fully resident staging copy instead, and
 * kv_stream_evict then drops the blocks it wrote from the pool.
 *
 * A pool may be shared by `owners` sequences (kv_stream_shared_map): every owner keeps a table of
 * its own blocks (kv_stream_owner_map) and they share the slots, their stamps and the clock, so a
 * call may take a slot from another owner's block, whose table entry then becomes -1. Calls of
 * different owners must run in order on one stream (an owner's attention reads its slots before
 * the next owner's resolve may take them). slot_block names owner * blocks + block.
 *
 * The residency scheme (the map, the claim of a missing block, the clock sweep that never takes a
 * slot of the current call) follows Strata's kv_stream (MIT licence, see CONTRIBUTORS.md).
 */
inline constexpr std::int32_t kKvStreamPageTokens = 4;
inline constexpr std::int32_t kKvStreamMaxTokens  = 16;
// The most blocks one query references: its 512 selected blocks and its own incomplete block.
inline constexpr std::int32_t kKvStreamQueryBlocks = 513;

struct KvStreamMap {
    std::int32_t* table      = nullptr; // [blocks] block -> slot, or -1
    std::int32_t* slot_block = nullptr; // [slots] slot -> block, or -1
    std::int32_t* slot_stamp = nullptr; // [slots] the resolve that last used the slot
    std::int32_t* slot_ref   = nullptr; // [slots] the clock's reference bit
    std::int32_t* copy_block = nullptr; // [slots + 8] a resolve's copies: block
    std::int32_t* copy_slot  = nullptr; // [slots + 8] and its slot
    std::int32_t* control    = nullptr; // epoch, hand, copies, overflow, u64 counters, the limit
    std::int32_t** tables    = nullptr; // [owners] every owner's table (device pointers)
    std::int32_t blocks = 0, slots = 0;
    std::int32_t owner = 0, owners = 1; // this map's owner of the pool, and how many share it
};

// The slots a pool needs so that one call of `tokens` queries always fits.
[[nodiscard]] constexpr std::int32_t kv_stream_minimum_slots(std::int32_t tokens) noexcept {
    return tokens * kKvStreamQueryBlocks;
}

// Device bytes of one map, and the map laid out in `memory` (256-byte aligned, that many bytes).
[[nodiscard]] std::size_t kv_stream_map_bytes(std::int32_t blocks, std::int32_t slots);
[[nodiscard]] KvStreamMap kv_stream_map(void* memory, std::int32_t blocks, std::int32_t slots);

// A pool shared by `owners` sequences of `blocks` blocks each: the slots' words, the control and
// the owners' table pointers (256-byte aligned, kv_stream_shared_bytes), with no owner's table:
// kv_stream_owner_map gives each owner its map, over a table of kv_stream_table_bytes(blocks).
// kv_stream_reset_shared clears it once before any owner's reset.
[[nodiscard]] std::size_t kv_stream_shared_bytes(std::int32_t blocks, std::int32_t slots,
                                                 std::int32_t owners);
[[nodiscard]] std::size_t kv_stream_table_bytes(std::int32_t blocks);
[[nodiscard]] KvStreamMap kv_stream_shared_map(void* memory, std::int32_t blocks,
                                               std::int32_t slots, std::int32_t owners);
// Records the owner's table in the shared map's pointers (a synchronous copy: setup only).
[[nodiscard]] KvStreamMap kv_stream_owner_map(const KvStreamMap& shared, void* table,
                                              std::int32_t owner);

// Every block evicted, every slot free, the counters zero. Capturable. On a shared pool: the
// owner's blocks only (its table and the slots that hold its blocks); the clock, the stamps and
// the counters stay. `limit` as kv_stream_limit, which a reset otherwise lifts.
void kv_stream_reset(const KvStreamMap& map, cudaStream_t stream, std::int32_t limit = 0);
// A pool of one owner whose backing grows with its sequence: the resolves after it take only the
// first `limit` slots (0: every one), which must hold every block of the sequence's positions, so
// that no call runs out of slots. A limit below an earlier one needs a reset in between.
// Capturable.
void kv_stream_limit(const KvStreamMap& map, std::int32_t limit, cudaStream_t stream);
// A shared pool: every slot free and the counters zero; the owners' tables stay as they are.
void kv_stream_reset_shared(const KvStreamMap& map, cudaStream_t stream);

// See above. `selected` I32 [512, tokens] and `counts` I32 [tokens] are the indexer's blocks,
// `first_position` a device I32 word; `host` the host copy, `pool` the device
// pool (its block_table the map's table). Capturable: every size it launches with is fixed.
void kv_stream_resolve(const KvStreamMap& map, const Tensor& first_position,
                       const Tensor& selected, const Tensor& counts, const PagedKVLayerView& host,
                       const PagedKVLayerView& pool, cudaStream_t stream);

// Evicts the resident blocks of the `tokens` positions from the device I32 word
// `first_position` (first / 4 .. (first + tokens - 1) / 4). Capturable.
void kv_stream_evict(const KvStreamMap& map, const Tensor& first_position, std::int32_t tokens,
                     cudaStream_t stream);

// Whether the current device prefers the page copy for this history and query count.
[[nodiscard]] bool kv_stream_selective_stage(KvCacheStorage storage, std::int32_t heads,
                                             std::uint32_t history, std::int32_t queries);

// Copy only the 64-position logical pages referenced by a call's selected
// four-position blocks and incomplete blocks. The staging copy uses identity order.
// Host KV includes the current append and can use a larger pool. Up to 1024 consecutive
// queries. Unselected pages are unspecified. Capturable. The visited array is aligned device
// scratch of kv_stream_visited_bytes(pages) bytes, cleared on every call.
[[nodiscard]] std::size_t kv_stream_visited_bytes(std::int32_t pages);
void kv_stream_stage_selected(const Tensor& first_position, const Tensor& selected,
                              const Tensor& counts, const PagedKVLayerView& host,
                              const PagedKVLayerView& staging, void* visited,
                              cudaStream_t stream);

struct KvStreamCounters {
    std::uint64_t calls = 0, lookups = 0, copies = 0;
    bool overflow = false; // a call needed more slots than the pool has (never with the minimum)
};
// Waits for `stream`.
[[nodiscard]] KvStreamCounters kv_stream_counters(const KvStreamMap& map, cudaStream_t stream);

} // namespace ninfer::ops
