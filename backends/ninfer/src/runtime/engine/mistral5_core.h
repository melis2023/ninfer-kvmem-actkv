#pragma once

#include "models/mistral5/executor.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/sequence_core.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace ninfer::runtime {

struct Mistral5Instance {
    static constexpr auto family = "mistral5";
    using Executor               = models::mistral5::Executor;
    using Snapshot               = models::mistral5::Snapshot;
    using Image                  = Snapshot;
    using Piece                  = models::mistral5::Piece;
    using ImageHeader            = LoraImageHeader<Image>;

    std::string draft_identity() const { return model->mtp ? "mtp" : ""; }

    std::uint64_t draft_bytes() const { return 0; }

    std::unique_ptr<models::mistral5::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0, free_after_startup = 0;
    std::filesystem::path record_profile;
    // The scales of the LoRA adapters a request that names none runs (each adapter's default)
    // and their cache identity: what a causal score runs.
    std::vector<float> default_lora;
    std::array<std::uint64_t, 2> default_lora_key{};
};

struct ConstructedMistral5 {
    std::unique_ptr<Mistral5Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

bool is_mistral5_artifact(const std::filesystem::path& path);
ConstructedMistral5 construct_mistral5(const EngineOptions& options, DeviceContext& device);
using Mistral5Core = SequenceCore<Mistral5Instance>;

} // namespace ninfer::runtime
