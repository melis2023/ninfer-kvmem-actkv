#pragma once

// Where the routed experts of a Qwen3.8-Flash-Next layer sit in the artifact's files, for disk
// residency. The model binds these at load; the miss service reads by them.

#include "core/expert_tier.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ninfer/ops/moe_experts.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::qwen4_exp {

// The P5_1 matrices of a T3_2 bank whose experts move: TernaryNet keeps the down matrices of many
// experts in P5_1. They are half again as long, and their table entries carry ops::kGgufP51Expert.
// Slots and staging have room for the longer matrix. Behind a shorter one its slot may keep bytes
// of another expert: T3_2 rows are whole blocks of 512 values, past which no kernel reads.
struct P51Experts {
    std::int64_t bytes = 0;          // one such matrix
    std::vector<unsigned char> mask; // by expert; empty: the bank has none
    // Instead, of STQ experts, which may differ in width: every expert's bytes.
    std::vector<std::int64_t> sizes;

    [[nodiscard]] bool has(std::size_t expert) const { return !mask.empty() && mask[expert] != 0; }

    // The bytes of `expert`'s matrix, `own` those of one in the bank's format.
    [[nodiscard]] std::int64_t bytes_of(std::size_t expert, std::int64_t own) const {
        if (!sizes.empty()) { return sizes[expert]; }
        return has(expert) ? bytes : own;
    }

    [[nodiscard]] std::int64_t widest(std::int64_t own) const {
        if (!sizes.empty()) { return *std::max_element(sizes.begin(), sizes.end()); }
        return mask.empty() ? own : std::max(own, bytes);
    }

    // The table entry of `expert`'s matrix at `at`.
    [[nodiscard]] const void* entry(const void* at, std::size_t expert) const {
        return has(expert) && at != nullptr
                   ? reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(at) |
                                                   ops::kGgufP51Expert)
                   : at;
    }

    // The address in such an entry.
    [[nodiscard]] static const void* address(const void* entry) {
        return reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(entry) &
                                             ~ops::kGgufP51Expert);
    }
};

// Where one expert's rows of one projection sit in the artifact's files (disk-resident experts):
// one run of one file, or two when the rows straddle the boundary between two files.
struct ExpertLocation {
    struct Run {
        std::size_t file     = 0; // index into Model::files()
        std::uint64_t offset = 0; // byte offset in that file
        std::uint64_t bytes  = 0; // 0: unused
    };

    std::array<Run, 2> runs{};
    // A host expert's bytes in the pinned block, which its reader copies instead of the runs; null
    // for an expert the block could not hold (or a disk expert): read from the files.
    const std::byte* pinned = nullptr;
    std::uint64_t bytes    = 0; // of all runs
    QType format           = QType::GGUF_Q8_0;
    std::int64_t row_bytes = 0;
    std::int32_t rows      = 0;
    std::uint64_t norms     = 0; // of STQ rows: their norms' place in `bytes`, behind the tiles
    const std::byte* pinned_device = nullptr; // alias used when the GPU reads pinned bytes
    // A host expert's bytes in the locked block (MaterializedArtifact::locked_bytes), ordinary host
    // memory: the CPU reads them in place and readers copy them instead of reading the runs. Null
    // for a pinned expert or one only the files hold.
    const std::byte* locked = nullptr;
    // Row-scaled FP8 (fp8_e4m3fn_row_bf16) only: the BF16 scale plane, which the artifact stores
    // apart from the codes -- after the fused parent's 256-aligned code plane. `runs`/`bytes` carry
    // the codes; these carry the scales. Empty (scale_bytes == 0) for every other format.
    std::array<Run, 2> scale_runs{};
    std::uint64_t      scale_bytes = 0;
    const std::byte* pinned_scales = nullptr;
    const std::byte* locked_scales = nullptr;

    // What a miss on the expert costs a device cache (core/expert_tier.h).
    [[nodiscard]] float miss_cost() const noexcept {
        return pinned != nullptr ? 1.0F : locked != nullptr ? kStagedMissCost : kFileMissCost;
    }
};

} // namespace ninfer::models::qwen4_exp
