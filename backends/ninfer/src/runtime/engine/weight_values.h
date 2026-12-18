#pragma once

#include "artifact/reader.h"
#include "ninfer/engine_options.h"

namespace ninfer::runtime {

// What an Engine's artifact readers put where the weights go.
[[nodiscard]] inline artifact::WeightValues weight_values(const EngineOptions& options) noexcept {
    return options.memory_plan ? artifact::WeightValues::Zero : artifact::WeightValues::Stored;
}

} // namespace ninfer::runtime
