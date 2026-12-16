#include "models/qwen3_5/model.h"

#include <cuda_bf16.h>

#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5 {

Model::Model(Config config, LoadOptions options, ModelWeights weights,
             std::vector<BoundWeight> bound, AuxiliaryReplicas replicas,
             FrontendResources resources, InstanceInfo info,
             artifact::MaterializedArtifact backing,
             std::optional<VisionOverlayLayout> vision_overlay,
             std::shared_ptr<const CpuVisionWeights> cpu_vision, NativeExpertSources experts)
    : backing_(std::move(backing)), config_(std::move(config)), options_(options),
      weights_(std::move(weights)), bound_(std::move(bound)), replicas_(std::move(replicas)),
      resources_(std::move(resources)), info_(std::move(info)),
      vision_overlay_(std::move(vision_overlay)), cpu_vision_(std::move(cpu_vision)),
      experts_(std::move(experts)) {}

Model::~Model() = default;

ops::WeightInput Model::input(WeightUseId id) const {
    const auto& parameter = weight(id.parameter);
    const auto& use       = parameter.uses.at(id.use_index);
    if (use.hadamard_signs) {
        throw std::invalid_argument(parameter.name + "@" + use.input +
                                    ": a Hadamard-rotated matrix is not supported at this input");
    }
    ops::WeightInput result{parameter.view, use.policy, use.activation_input_divisor};
    if (use.input_columns) {
        result.input_columns = replicas_.on_rank(bound_, *use.input_columns, parameter.rank);
    }
    return result;
}

ops::WeightInput Model::input(WeightId id) const {
    if (weight(id).uses.size() != 1) {
        throw std::invalid_argument("weight input requires an explicit mathematical use");
    }
    return input(WeightUseId{id, 0});
}

ops::WeightInput Model::rotated_input(WeightUseId id) const {
    const auto& parameter = weight(id.parameter);
    const auto& use       = parameter.uses.at(id.use_index);
    ops::WeightInput result{parameter.view, use.policy, use.activation_input_divisor};
    if (use.hadamard_signs) {
        const auto& signs = weight(*use.hadamard_signs).view;
        if (signs.shape.size() != 1 || parameter.view.shape.size() != 2 ||
            use.hadamard_begin + parameter.view.shape[1] > signs.shape[0]) {
            throw std::invalid_argument(parameter.name + "@" + use.input +
                                        ": Hadamard signs must cover the input width");
        }
        result.hadamard_signs = replicas_.on_rank(bound_, *use.hadamard_signs, parameter.rank)
                                    .slice(0, static_cast<std::int32_t>(use.hadamard_begin),
                                           static_cast<std::int32_t>(parameter.view.shape[1]));
    }
    if (use.input_columns) {
        result.input_columns = replicas_.on_rank(bound_, *use.input_columns, parameter.rank);
    }
    return result;
}

ops::WeightInput Model::rotated_input(WeightId id) const {
    if (weight(id).uses.size() != 1) {
        throw std::invalid_argument("weight input requires an explicit mathematical use");
    }
    return rotated_input(WeightUseId{id, 0});
}

// The draft adapter's factors: the runtime file tools/convert/solospec.py writes, stored BF16
// (the model's operand precision) in device buffers this Model owns.
void Model::load_solospec(const std::filesystem::path& directory, DeviceContext& device) {
    (void)device;
    const std::vector<ops::LoraFileEntry> entries = ops::read_lora_file(directory / "adapter.lora");
    const std::size_t layers = config_.text.num_hidden_layers;
    lora_.assign(layers * 2, {});
    lora_a_.reserve(entries.size());
    lora_b_.reserve(entries.size());
    for (const ops::LoraFileEntry& entry : entries) {
        if (entry.layer >= layers) {
            throw std::invalid_argument("the SoloSpec adapter adapts layer " +
                                        std::to_string(entry.layer) + " of " +
                                        std::to_string(layers));
        }
        const std::size_t at =
            std::size_t(entry.layer) * 2 + static_cast<std::size_t>(entry.module);
        if (lora_[at].b.data != nullptr) {
            throw std::invalid_argument("the SoloSpec adapter adapts one projection twice");
        }
        std::vector<__nv_bfloat16> a(entry.a.size()), b(entry.b.size());
        for (std::size_t i = 0; i < a.size(); ++i) { a[i] = __float2bfloat16_rn(entry.a[i]); }
        for (std::size_t i = 0; i < b.size(); ++i) { b[i] = __float2bfloat16_rn(entry.b[i]); }
        lora_a_.emplace_back(a.size() * sizeof(__nv_bfloat16));
        lora_b_.emplace_back(b.size() * sizeof(__nv_bfloat16));
        lora_a_.back().copy_from_host(a.data(), lora_a_.back().bytes);
        lora_b_.back().copy_from_host(b.data(), lora_b_.back().bytes);
        lora_[at] = ops::LoraMatrices{
            Tensor(lora_a_.back().p, DType::BF16, {entry.rank, entry.input_size}),
            Tensor(lora_b_.back().p, DType::BF16, {entry.output_size, entry.rank}),
            entry.scale};
    }
}

} // namespace ninfer::models::qwen3_5
