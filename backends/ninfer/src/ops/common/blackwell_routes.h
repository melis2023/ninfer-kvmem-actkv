#pragma once

#include "ops/common/device_tier.h"

#include <stdexcept>

namespace ninfer::ops::detail {

inline void require_fp8_a8_card() {
    if (!current_device_fp8_mma()) {
        throw std::runtime_error("FP8 A8 execution requires an sm_89 or sm_120a FP8 image");
    }
}

inline void require_nvfp4_a4_card() {
    if constexpr (kBuildTiers > 1) {
        if (!current_device_blackwell()) {
            throw std::runtime_error("NVFP4 A4 execution requires an sm_120a GPU");
        }
    }
}

} // namespace ninfer::ops::detail
