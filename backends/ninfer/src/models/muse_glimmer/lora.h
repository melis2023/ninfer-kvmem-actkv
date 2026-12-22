#pragma once

#include "models/muse_glimmer/config.h"
#include "models/qwen3_5/frontend/steering.h"
#include "ninfer/engine_options.h"

#include <array>
#include <vector>

namespace ninfer::models::muse_glimmer {

// A rank-one projection per adapter and site. Keep the FP32 b vectors as stored:
// renormalizing them and compensating in alpha changes the original edit's rounding.
struct Lora {
    struct Site {
        std::uint32_t first = 0, count = 0;
    };

    std::vector<std::array<Site, 2>> layers;
    std::vector<float> vectors;
    std::vector<std::uint32_t> owners;
    std::vector<float> factors;
};

Lora load_lora(const std::vector<LoraAdapterSource>& sources, const TextConfig& config,
               qwen3_5::Steering& steering);

} // namespace ninfer::models::muse_glimmer
