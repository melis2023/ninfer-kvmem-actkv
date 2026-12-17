#pragma once

// The sealed KV cache (docs/maintainer/sealed-kv.md) of an executor that keeps each sequence's
// full-attention rows as one run of positions. A layer's pages of one role follow one another
// position by position, sequence after sequence, so a position of every KV head takes
// position_bytes() and the run grows, moves and images as the other formats' rows do; or the
// sequences lease their pages from a pool. The layer's edge store has a slot a sequence.

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/sealed_kv.h"
#include "core/tensor.h"
#include "ninfer/ops/attention_geometry.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace ninfer::models {

// A pool of pages that sequences share: the pages of one role follow one another, and the owner's
// table, device I32 [sequences][a sequence's pages], maps each sequence's.
struct SealedPagePool {
    const std::int32_t* table = nullptr;
    std::int32_t pages        = 0;
    // The pool's page that holds a sequence's.
    std::function<std::uint32_t(std::uint32_t sequence, std::uint32_t page)> find;
};

class SealedSequences {
public:
    // One layer's memory: the pages of each role for every sequence, sequence_bytes() apart, and
    // its edge store, edge_bytes() a sequence.
    struct Layer {
        std::uint8_t* keys   = nullptr;
        std::uint8_t* values = nullptr;
        std::uint8_t* edges  = nullptr;
    };

    // `width` consecutive rows of each of `batch` sequences: queries [batch][width][query heads][D]
    // and keys and values [batch][width][KV heads][D], contiguous, in BF16, FP16 or FP32.
    struct Call {
        Tensor queries, keys, values;
        const std::int32_t* positions = nullptr; // device [batch][width]
        const std::int32_t* sequences = nullptr; // device [batch]
        std::int32_t width            = 1;
        std::int32_t batch            = 1;
        float scale                   = 1.0F;
        ops::sealed::AttentionTerms terms{}; // sinks, a gate, a relative bias
        // Another call stores the sequence's own rows at these positions (a branch, a loop's
        // earlier pass): in a call of more than 64 the sequence's window keeps its rows.
        bool branch        = false;
        __nv_bfloat16* out = nullptr; // [batch][width][query heads][D]; null: store the rows alone
    };

    SealedSequences() = default;
    // Positions are rounded up to whole pages. Loads the calls' kernels, with those of a relative
    // bias if `biased`.
    SealedSequences(KvCacheStorage storage, ops::AttentionHeadGeometry geometry,
                    std::int32_t sequences, std::int32_t positions, bool biased = false,
                    SealedPagePool pool = {});

    [[nodiscard]] explicit operator bool() const noexcept { return pages_ != 0; }

    [[nodiscard]] static std::size_t
    position_bytes(KvCacheStorage storage, ops::AttentionHeadGeometry geometry, bool values);
    // One sequence's slot of a layer's edge store: the keys' pages, then as many bytes of values'.
    [[nodiscard]] static std::size_t edge_bytes(ops::AttentionHeadGeometry geometry);

    [[nodiscard]] std::size_t position_bytes(bool values) const {
        return position_bytes(storage_, geometry_, values);
    }

    [[nodiscard]] std::size_t sequence_bytes(bool values) const {
        return position_bytes(values) * static_cast<std::size_t>(pages_) * kPagedKVPageSize;
    }

    [[nodiscard]] std::size_t edge_bytes() const { return edge_bytes(geometry_); }

    // The most transient bytes of calls of `batch` rows of up to `width` columns.
    [[nodiscard]] std::size_t workspace_bytes(std::int32_t batch, std::int32_t width) const;

    // Stores the rows and attends from each over its sequence's positions up to its own. A call of
    // more than 64 columns takes one sequence and seals the pages its rows complete; after a
    // narrower one the caller runs seal() once the rows are the sequence's.
    void attend(const Layer& layer, const Call& call, WorkspaceArena& workspace,
                cudaStream_t stream) const;

    // Seals the pages of `sequence` that its rows [first, end) completed, in every layer.
    void seal(std::span<const Layer> layers, std::uint32_t sequence, std::uint32_t first,
              std::uint32_t end, cudaStream_t stream) const;

    // How many positions a sequence may take back after calls that stored up to `ahead` rows past
    // the ones it kept: its edge store still holds the window of the position it returns to.
    [[nodiscard]] static constexpr std::uint32_t rewind_reach(std::uint32_t ahead) noexcept {
        constexpr std::uint32_t kept = (kSealedKVEdgeRing - 2) * kPagedKVPageSize;
        return ahead < kept ? kept - ahead : 0;
    }

private:
    KvCacheStorage storage_ = KvCacheStorage::SealedK4V4;
    ops::AttentionHeadGeometry geometry_{};
    std::int32_t sequences_ = 0;
    std::int32_t pages_     = 0; // a sequence's
    DeviceBuffer identity_;      // without a pool, its table: page p of sequence s is s * pages + p
    SealedPagePool pool_;
};

} // namespace ninfer::models
