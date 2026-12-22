#pragma once

#include "artifact/materializer.h"

#include <string>

namespace ninfer::runtime {

// What ended the pinned block of host experts, for the startup line that names the pinned and the
// file amounts: " (pinned up to --expert-host-mib)", up to the host's available memory, up to what
// the automatic registration allowance permits on each adapter, less the headroom kept for
// later pins, or until the host refused a part, less what went back for later pins; then how much
// of the file amount the locked block holds. Empty when the block holds every expert.
[[nodiscard]] inline std::string pinned_block_end_note(const artifact::MaterializationStats& stats) {
    const auto mib = [](std::uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; };
    std::string note;
    switch (stats.pinned_block_end) {
    case artifact::PinnedBlockEnd::Complete: break;
    case artifact::PinnedBlockEnd::Cap: note = " (pinned up to --expert-host-mib)"; break;
    case artifact::PinnedBlockEnd::Available:
        note = " (pinned up to the host's available memory, " +
               mib(stats.pinned_block_limit_bytes) + ")";
        break;
    case artifact::PinnedBlockEnd::Pinnable:
        note = " (automatic weight registration budget per adapter, " +
               mib(stats.pinned_block_limit_bytes) + ", less " +
               mib(artifact::kPinnedHeadroomBytes) + " for later pins)";
        break;
    case artifact::PinnedBlockEnd::Refused:
        note = " (pinned until the host refused a part, less up to " +
               mib(artifact::kPinnedHeadroomBytes) + " given back for later pins)";
        break;
    }
    if (stats.locked_bytes > 0) {
        note += "; " + mib(stats.locked_bytes) + " of them copied from " +
                (stats.locked_pageable ? "host memory the host would not lock"
                                       : "locked host memory") +
                " instead";
    }
    return note;
}

} // namespace ninfer::runtime
