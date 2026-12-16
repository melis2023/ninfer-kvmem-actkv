#pragma once

#include "ninfer/expert_limits.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::models {

// Apply only after validating the stored geometry, before planning any routes or workspace.
inline void override_experts_per_token(std::uint32_t& top, std::uint32_t experts,
                                       std::optional<std::uint32_t> requested) {
    if (!requested) { return; }
    if (!experts) {
        throw std::invalid_argument("--experts-per-token requires a model with routed experts");
    }
    if (*requested == 0 || *requested > kMaxExpertsPerToken || *requested > experts) {
        throw std::invalid_argument("--experts-per-token must be in 1.." +
                                    std::to_string(experts < kMaxExpertsPerToken
                                                       ? experts : kMaxExpertsPerToken));
    }
    top = *requested;
}

} // namespace ninfer::models
