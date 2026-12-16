#pragma once

namespace ninfer {

// Maximum routed choices per token in the variable-width routers. Shared experts are separate.
inline constexpr int kMaxExpertsPerToken = 16;

} // namespace ninfer
