#pragma once

// The shared KV page pool (--kv-page-budget) of an executor whose sequences keep their keys and
// values in context-sized rows of growable regions (core/growable_region.h). One GranulePool
// supplies the granules mapped behind the rows, so the pool's memory is the device's from startup
// and its pages are those granules. A sequence holds the granules its rows reach up to the
// positions granted to it: admission (runtime/engine/kv_page_pool.h) grants a request its prompt,
// output and one round's drafts before any work on its sequence, and a call that reaches past a
// grant (a warm-up, a stored image, a branch) extends it here while the pool has pages left. The
// kernels address the rows as they address owned caches; nothing about the arithmetic changes.

#include "core/growable_region.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ninfer::models {

class KvPagePool {
public:
    // `budget` bytes in whole granules of `device` for `owners` sequences, whose rows the kernels
    // read in tiles of `tile` positions.
    KvPagePool(std::size_t budget, int device, std::uint32_t owners, std::uint32_t tile);

    KvPagePool(const KvPagePool&)            = delete;
    KvPagePool& operator=(const KvPagePool&) = delete;

    // The options of a growable region whose granules come from the pool, which outlives it.
    [[nodiscard]] GrowableRegion::Options region_options() const noexcept;

    // Rows of `owner` in `region`: row r spans [offset + r * stride, + positions * position_bytes)
    // for at most `capacity` positions. Rows of different owners may share a granule.
    void add(std::uint32_t owner, GrowableRegion& region, std::size_t offset, std::uint32_t rows,
             std::size_t stride, std::size_t position_bytes, std::uint32_t capacity);
    // A row of `owner` that keeps an entry of `entry_bytes` for every `ratio` positions (a
    // compressed cache), `row_bytes` at most, at `offset` of `region`.
    void add_compressed(std::uint32_t owner, GrowableRegion& region, std::size_t offset,
                        std::size_t entry_bytes, std::uint32_t ratio, std::size_t row_bytes);

    // Host tier: up to `count` granules of the pool's regions may live in pinned host memory,
    // read and written in place across the bus (KVMem's Host tier). The pool then spills the
    // oldest granules when a reservation would otherwise exceed the device. Zero keeps every
    // granule on the device. `count` bounds the whole pool: its regions share one budget.
    void set_host_granules(std::size_t count) noexcept;
    [[nodiscard]] std::size_t host_granules() const noexcept;
    [[nodiscard]] std::size_t host_granules_limit() const noexcept { return host_budget_.total(); }
    // Refuses a pool that cannot hold one whole sequence of every owner (the rows' capacity), so
    // a request the context admits always fits once the busy ones end.
    void require_sequence(const std::string& family) const;

    // The device granules, and the logical capacity: device + Host tier. A reservation is bounded
    // by capacity(), and admission must see the same number or it waits for pages that are free.
    [[nodiscard]] std::uint32_t pages() const noexcept;
    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t owners() const noexcept {
        return static_cast<std::uint32_t>(owners_.size());
    }
    [[nodiscard]] std::size_t page_bytes() const noexcept { return granules_->granule(); }
    // The pages `owner`'s rows reach with `positions` positions, counted alone: a granule two
    // owners share counts for both, so the pages the owners hold never undercount the mapped ones.
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t owner, std::uint32_t positions) const;
    [[nodiscard]] std::uint32_t held(std::uint32_t owner) const { return held_.at(owner); }
    [[nodiscard]] std::uint32_t granted(std::uint32_t owner) const { return granted_.at(owner); }
    // Whether every granule `owner`'s rows map for [first, first + tokens) positions lives in the
    // Host tier (a block with a complete host copy), for KVMem's logical catalog.
    [[nodiscard]] bool block_hosted(std::uint32_t owner, std::uint32_t first,
                                    std::uint32_t tokens) const;
    // Moves every granule every owner's rows map for [first, first + tokens) to the Host tier, and
    // back. False when a granule is unmapped, the Host tier is full (spill) or the device has no
    // granule left (restore).
    [[nodiscard]] bool spill_block(std::uint32_t first, std::uint32_t tokens, cudaStream_t stream);
    [[nodiscard]] bool restore_block(std::uint32_t first, std::uint32_t tokens, cudaStream_t stream);
    // Maps `owner`'s rows through `positions` (rounded up to the tile), the new granules zeroed on
    // `zero`; false, with nothing changed, when the pages held would exceed the pool.
    [[nodiscard]] bool reserve(std::uint32_t owner, std::uint32_t positions, cudaStream_t zero);
    // Unmaps `owner`'s rows past `positions` (rounded up to the tile), except granules another
    // owner's rows still reach. The work that addresses them has finished.
    void trim(std::uint32_t owner, std::uint32_t positions);
    [[nodiscard]] std::uint64_t mapped_bytes() const noexcept;
    // The most positions (whole tiles) `owner`'s rows hold with the whole pool to themselves.
    [[nodiscard]] std::uint32_t positions(std::uint32_t owner) const;

private:
    // Row r of `rows` spans [offset + r * stride, + extent(positions)).
    struct Rows {
        GrowableRegion* region = nullptr;
        std::size_t offset = 0, stride = 0, entry = 0, limit = 0;
        std::uint32_t rows = 0, ratio = 1;
        [[nodiscard]] std::size_t extent(std::uint32_t positions) const noexcept {
            return std::min(limit, (std::size_t(positions) + ratio - 1) / ratio * entry);
        }
        [[nodiscard]] std::uint32_t capacity() const noexcept {
            return static_cast<std::uint32_t>(limit / entry * ratio);
        }
    };

    [[nodiscard]] std::uint32_t round(std::uint32_t positions) const noexcept;
    [[nodiscard]] bool reached(const GrowableRegion* region, std::size_t lo, std::size_t hi) const;

    std::unique_ptr<GranulePool> granules_;
    std::uint32_t tile_ = 1;
    std::vector<std::vector<Rows>> owners_;
    std::vector<GrowableRegion*> regions_;
    std::vector<std::uint32_t> granted_, held_;
    std::uint64_t counted_ = 0;
    // Shared by every region the pool adds: the Host tier's limit is the pool's.
    mutable HostGranuleBudget host_budget_;
};

} // namespace ninfer::models
