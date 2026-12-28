#include "models/qwen3_5/model.h"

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

RpbhInput Model::rpbh_input(const WeightUse& use, std::size_t rank) const {
    return use.rpbh ? replicas_.rpbh_input(bound_, *use.rpbh, rank) : RpbhInput{};
}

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
    if (use.rpbh) { result.rpbh = rpbh_input(use, parameter.rank); }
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
    if (use.rpbh) { result.rpbh = rpbh_input(use, parameter.rank); }
    return result;
}

ops::WeightInput Model::rotated_input(WeightId id) const {
    if (weight(id).uses.size() != 1) {
        throw std::invalid_argument("weight input requires an explicit mathematical use");
    }
    return rotated_input(WeightUseId{id, 0});
}

} // namespace ninfer::models::qwen3_5
