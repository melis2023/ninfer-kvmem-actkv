#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

// Extra verification rows per decoding request. On Gemma 4 (RTX 3090), two requests gain
// with one draft each and lose with three. Four lose even with one. Both proposers use
// these limits. A copy after a model proposal counts against the same limit.
constexpr std::uint32_t round_drafts(std::size_t decoding, std::uint32_t widest) noexcept {
    return decoding == 1 ? widest : decoding <= 3 ? std::min(widest, 1U) : 0U;
}

// Peak across all rounds, including a single request on a many-slot engine. Each sequence
// keeps its final state in place, so only the extra rows need intermediate states.
constexpr std::uint32_t verification_rows(std::uint32_t slots, std::uint32_t widest) noexcept {
    std::uint32_t peak = 0;
    for (std::uint32_t n = 1; n <= slots; ++n) {
        peak = std::max(peak, n * round_drafts(n, widest));
    }
    return peak;
}

} // namespace ninfer::runtime
