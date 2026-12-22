#pragma once

#include <cstddef>

namespace ninfer::runtime {

inline constexpr std::size_t kVisionWaveHostBytes = 64ULL << 20;

// A bounded contiguous lookahead, without a model, media type, tensor layout,
// or device dependency. The adapter proves that each candidate is independent
// and reports its exact output bytes. The executor still validates workspace
// and rank availability before any work launches.
template <class OutputBytes, class Compatible>
[[nodiscard]] constexpr std::size_t
plan_vision_wave_end(std::size_t begin, std::size_t end, std::size_t item_count,
                     std::size_t workers, std::size_t host_budget, OutputBytes output_bytes,
                     Compatible compatible) noexcept {
    if (begin >= item_count || end != begin + 1 || workers < 2) { return end; }
    const auto first = output_bytes(begin);
    if (!first || first > host_budget) { return end; }
    auto remaining = host_budget - first;
    while (end < item_count && end - begin < workers) {
        const auto bytes = output_bytes(end);
        if (!bytes || bytes > remaining || !compatible(end - 1, end)) { break; }
        remaining -= bytes;
        ++end;
    }
    return end;
}

} // namespace ninfer::runtime
