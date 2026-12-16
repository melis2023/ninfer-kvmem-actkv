#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen4_exp {

// Above this many columns a pass can switch from vector to matrix products. One MTP
// verification packs all of its rows, including one anchor per row, into that pass.
inline constexpr std::int32_t kVectorTokens = 8;

// The drafts each of `rows` requests may verify in one round with device experts, where a pass of
// up to `exact` columns keeps a decode step's bits: past those, even a one-ULP difference can turn
// a winning logit into a tie. A lone request keeps its own width. Up to four requests stay within
// the columns of one decode call; more draft one token each while the round keeps those bits.
[[nodiscard]] constexpr std::uint32_t
device_mtp_drafts(std::size_t rows, std::uint32_t limit,
                  std::uint32_t exact = std::uint32_t(kVectorTokens)) {
    if (rows <= 1) { return limit; }
    const auto columns = static_cast<std::uint32_t>(kVectorTokens / rows);
    if (columns > 1) { return std::min(limit, columns - 1); }
    return 2 * rows <= exact ? std::min(limit, 1U) : 0;
}

// The automatic limit stays at 31. Only explicit wider lookups can earn a longer
// round, and only while they copy full rounds from the prompt.
inline constexpr std::uint32_t kAutomaticLookupDrafts = 31;

// How many tokens a context lookup proposes: few at first, then twice as many after each lookup the
// target kept whole. In a wide round of several requests, where each column costs the others time,
// only a request that is copying proposes: its last kCopied tokens are the source's.
struct CopyWindow {
    static constexpr std::uint32_t kFirst = 7;
    static constexpr std::size_t kCopied  = 48;

    bool copying       = false;
    std::uint32_t next = 0; // drafts the last lookup earned; 0 before one

    [[nodiscard]] std::uint32_t limit(std::uint32_t found, std::uint32_t width, std::size_t source,
                                      std::size_t prompt) const {
        if (copying && found == width && source <= prompt && found <= prompt - source) {
            return found;
        }
        return std::min({found, std::max(next, kFirst), kAutomaticLookupDrafts});
    }

    void observe(std::uint32_t proposed, std::uint32_t accepted) {
        copying = proposed >= kAutomaticLookupDrafts && accepted == proposed;
        next    = accepted == proposed
                      ? std::max(next, std::min(2 * proposed + 1U, kAutomaticLookupDrafts))
                      : accepted;
    }
};

} // namespace ninfer::models::qwen4_exp
