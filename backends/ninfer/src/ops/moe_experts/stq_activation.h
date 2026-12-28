// The activation between the two products of a routed expert, by family.
#pragma once

#include <cstdint>

namespace ninfer::ops {

// What becomes of a pair's gate and up values g and u before the down product reads them in BF16.
// s: the scale of the pair's token or of the pair.
struct StqActivation {
    enum class Kind : std::uint8_t {
        Swiglu,            // portable_silu(g) u
        Geglu,             // device_gelu_tanh(g) u
        ClampedSwiglu,     // portable_silu(min(s g, limit)) clamp(s u, -limit, limit)
        ClampedSwigluBf16, // the same of s g and s u rounded to BF16
        Situ,              // situ(s g, s u, limit, up_limit)
        ClampedRelu2,      // clamped_relu2(u); these experts have no gate rows
    };
    Kind kind                    = Kind::Swiglu;
    float limit                  = 0;
    float up_limit               = 0;
    const float* scales          = nullptr; // null: 1
    std::int32_t pairs_per_scale = 1;
};

} // namespace ninfer::ops
