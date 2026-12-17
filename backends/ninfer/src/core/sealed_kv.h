#pragma once

// What the owner of a sealed KV cache needs of its formats (docs/maintainer/sealed-kv.md): the
// bytes of its pages, and which of a sequence's pages its edge store holds. The codes are in
// ops/kv_cache/sealed/format.h.

#include "core/paged_kv_page.h"
#include "ninfer/kv_cache_storage.h"

#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_SEALED_KV_HD __host__ __device__
#else
#    define NINFER_SEALED_KV_HD
#endif

namespace ninfer {

[[nodiscard]] constexpr bool kv_storage_sealed(KvCacheStorage storage) noexcept {
    return storage == KvCacheStorage::SealedK4V4 || storage == KvCacheStorage::SealedK4V2 ||
           storage == KvCacheStorage::SealedK2V2;
}

// The format of the caches beside a sealed one that have no edge store, such as a drafter's.
[[nodiscard]] constexpr KvCacheStorage unsealed_kv_storage(KvCacheStorage storage) noexcept {
    return kv_storage_sealed(storage) ? KvCacheStorage::RotatedLloyd4KeyInt4Value : storage;
}

// The bytes a row of a sealed page's plane, 1/64 of the page: `bits` a value, half a byte a block
// of 16 rows and dimension for the means, and two bytes of scale a row and a block, rounded up.
[[nodiscard]] NINFER_SEALED_KV_HD constexpr std::int32_t
sealed_kv_row_bytes(int bits, std::int32_t head_dim) {
    return (64 * head_dim * bits / 8 + 2 * head_dim + 128 + 8 + 63) / 64;
}

// The query at position n reads page 0 and the pages from sealed_kv_window_page(n) on as edge
// pages, rows in INT8, and the pages between them sealed. The window holds the query's page and the
// one before it, so it spans 64 to 127 rows before the query's own, whatever chunk or draft the
// query came in.
[[nodiscard]] NINFER_SEALED_KV_HD constexpr int sealed_kv_window_page(int position) {
    const int page = position / kPagedKVPageSize - 1;
    return page < 1 ? 1 : page;
}

// A sequence state's edge store holds its first page and a ring of three: a call of at most 64
// columns reads no more. Page p lies at index sealed_kv_edge_index(p).
inline constexpr int kSealedKVEdgeRing  = 3;
inline constexpr int kSealedKVEdgePages = 1 + kSealedKVEdgeRing;

[[nodiscard]] NINFER_SEALED_KV_HD constexpr int sealed_kv_edge_index(int page) {
    return page == 0 ? 0 : 1 + (page - 1) % kSealedKVEdgeRing;
}

// An edge page of one role and KV head: 64 rows of INT8 and one BF16 scale a row.
[[nodiscard]] NINFER_SEALED_KV_HD constexpr int sealed_kv_edge_page_bytes(int head_dim) {
    return kPagedKVPageSize * head_dim + 2 * kPagedKVPageSize;
}

// One role of one layer in one slot of the store, the KV heads in order.
[[nodiscard]] constexpr std::int64_t sealed_kv_edge_role_bytes(std::int32_t head_dim,
                                                               std::int32_t kv_heads) {
    return static_cast<std::int64_t>(sealed_kv_edge_page_bytes(head_dim)) * kSealedKVEdgePages *
           kv_heads;
}

// A call of more columns than this stores its rows in a window of its own besides the edge store,
// and seals the pages it completes itself.
inline constexpr std::int32_t kSealedKVStoreColumns = kPagedKVPageSize;

// The window's edge pages for `columns` consecutive positions: from sealed_kv_window_page of the
// first on.
[[nodiscard]] constexpr std::int32_t sealed_kv_window_pages(std::int32_t columns) {
    return columns / kPagedKVPageSize + 3;
}

// The bytes of one role of it.
[[nodiscard]] constexpr std::int64_t
sealed_kv_window_bytes(std::int32_t head_dim, std::int32_t kv_heads, std::int32_t columns) {
    return columns <= kSealedKVStoreColumns
               ? 0
               : static_cast<std::int64_t>(sealed_kv_edge_page_bytes(head_dim)) * kv_heads *
                     sealed_kv_window_pages(columns);
}

} // namespace ninfer

#undef NINFER_SEALED_KV_HD
