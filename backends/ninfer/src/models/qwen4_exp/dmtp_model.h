#pragma once

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/tensor.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {

struct DmtpModel {
    static constexpr std::array<std::uint32_t, 5> taps{0, 10, 20, 30, 39};
    static constexpr int masks = 6, width = 8, window = 2048, max_positions = 262144;
    using Matrix = ops::SingleProjectionWeight;

    struct Mixer {
        Tensor norm;
        Matrix down, up, inject;
    };

    struct Branch {
        Mixer mixer;
        Tensor kernel;
        Matrix coefficients;
    };

    struct Layer {
        Branch attention, mlp;
        Tensor q_norm, k_norm;
        Matrix query, key, value, gate, output, mlp_gate, up, down;
    };

    artifact::MaterializedArtifact backing;
    std::vector<qwen3_5::BoundWeight> bound;
    std::string artifact_hex;
    Matrix features, condition_down, condition_up, selector;
    Tensor context_norm, condition_norm, predecessor, successor;
    Mixer final;
    std::array<Layer, 5> layers;

    // `weights` is the target's (artifact::Reader::weights).
    DmtpModel(const std::filesystem::path&, DeviceContext&, const StartupObserver*,
              artifact::WeightValues weights);
};

} // namespace ninfer::models::qwen4_exp
