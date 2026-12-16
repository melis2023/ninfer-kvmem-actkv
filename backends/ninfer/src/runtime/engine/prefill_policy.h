#pragma once

#include "runtime/contract/execution.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

struct PrefillPriority {
    std::size_t remaining;
    std::uint64_t tie; // admission ID or lane, as specified by the scheduler
    std::uint32_t skips = 0;
    bool owns_media = false;

    [[nodiscard]] static constexpr PrefillPriority prompt(
        std::size_t count, std::size_t processed, std::uint64_t id,
        std::uint32_t age = 0, bool media = false) noexcept {
        return {count - std::min(count, processed), id, age, media};
    }

    [[nodiscard]] constexpr bool operator<(const PrefillPriority& other) const noexcept {
        if (owns_media != other.owns_media) { return owns_media; }
        if (skips >= kPrefillMaxSkip || other.skips >= kPrefillMaxSkip) {
            if (skips != other.skips) { return skips > other.skips; }
        } else if (remaining != other.remaining) {
            return remaining < other.remaining;
        }
        return tie < other.tie;
    }
};

// Charge the actual work of a step. Only the single-chunk scheduler caps its unit.
[[nodiscard]] constexpr std::uint32_t prefill_delay(std::uint32_t rounds,
                                                    std::uint32_t chunk_tokens,
                                                    std::uint32_t unit_tokens) noexcept {
    const std::uint64_t chunk = std::max(chunk_tokens, 1U);
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(
        1, (std::uint64_t(rounds) * unit_tokens + chunk - 1) / chunk));
}

} // namespace ninfer::runtime
