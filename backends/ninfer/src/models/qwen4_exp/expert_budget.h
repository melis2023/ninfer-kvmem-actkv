#pragma once

#include "core/host_memory.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace ninfer::models::qwen4_exp {

// A snapshot on one rank. CUDA and WDDM can account for the same allocation
// differently. A missing OS sample leaves the CUDA limit in force.
struct ExpertMemoryRoom {
    std::uint64_t cuda_free;
    std::optional<LocalVideoMemory> local;
    std::uint64_t held = 0; // by this thread's vmm::GranuleExchange

    [[nodiscard]] std::uint64_t available() const {
        return budgeted_free_bytes(cuda_free, local, held);
    }

    [[nodiscard]] std::uint64_t deficit(std::uint64_t keep) const {
        const auto used = local ? local->usage_bytes - std::min(local->usage_bytes, held) : 0;
        const auto debt = local && used > local->budget_bytes ? used - local->budget_bytes : 0;
        return debt + (keep - std::min(available(), keep));
    }
};

// Fixed includes slots lent by workspace even while a prompt has reclaimed them.
// Elastic is the actual mapped size, including granule padding, on this pass.
struct ExpertBudget {
    std::uint64_t limit;
    std::uint64_t fixed = 0;

    [[nodiscard]] std::uint64_t remaining(std::uint64_t elastic = 0) const {
        const auto left = limit - std::min(limit, fixed);
        return left - std::min(left, elastic);
    }

    [[nodiscard]] std::uint64_t reserve_loan(std::uint64_t bytes) {
        const auto lent = std::min(remaining(), bytes);
        fixed += lent;
        return lent;
    }

    [[nodiscard]] std::uint64_t growth(ExpertMemoryRoom room, std::uint64_t keep,
                                       std::uint64_t elastic = 0) const {
        const auto free = room.available();
        return std::min(remaining(elastic), free - std::min(free, keep));
    }
};

} // namespace ninfer::models::qwen4_exp
