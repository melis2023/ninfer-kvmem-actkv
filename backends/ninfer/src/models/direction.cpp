#include "models/direction.h"
#include "models/qwen3_5/frontend/steering.h"
#include "ninfer/engine_options.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models {
std::shared_ptr<const DirectionPlan> load_directions(DirectionModel model, unsigned width,
                                                     unsigned layers,
                                                     const std::vector<LoraAdapterSource>& sources,
                                                     qwen3_5::Steering& steering) {
    if (sources.empty()) { return {}; }
    const bool inkling       = model == DirectionModel::Inkling2Mini;
    const bool deepseek      = model == DirectionModel::DeepSeek1214;
    const char* architecture = inkling    ? "inkling2_mini"
                               : deepseek ? "deepseek_v41_1214"
                                          : "qwen4_35b";
    if (layers != (inkling ? 24U : 40U) || width != (inkling ? 2304U : deepseek ? 5120U : 2048U)) {
        throw std::invalid_argument(std::string("LoRA requires the geometry of ") + architecture);
    }
    auto plan      = std::make_shared<DirectionPlan>();
    plan->width    = int(width);
    plan->adapters = int(sources.size());
    plan->layers.resize(layers);
    std::vector<qwen3_5::LoraFile> files = qwen3_5::read_lora_files(sources, true, steering);
    for (const auto& file : files) {
        if (!file.direction || file.architecture != architecture) {
            throw std::invalid_argument("expected a direction adapter for " +
                                        std::string(architecture) + ", got one for '" +
                                        file.architecture + "'");
        }
    }
    for (unsigned layer = 0; layer < layers; ++layer) {
        for (int site = 0; site < (inkling ? 1 : 2); ++site) {
            auto& range           = plan->layers[layer][site];
            range.first           = int(plan->owners.size());
            const std::string key = "blk." + std::to_string(layer) +
                                    (site == 0  ? ".attn_output"
                                     : deepseek ? ".ffn_down_shexp"
                                                : ".ffn_output");
            for (int id = 0; id < plan->adapters; ++id) {
                auto node = files[id].sites.extract(key);
                if (node.empty()) { continue; }
                const auto& value = node.mapped();
                if (value.b[0] != 2 || value.b[1] != width) {
                    throw std::invalid_argument("expected a rank-two basis of the model width at " +
                                                key);
                }
                for (int j = 0; j < 2; ++j) {
                    double norm = 0, dot = 0;
                    for (unsigned i = 0; i < width; ++i) {
                        const float b = value.b_values[i * 2 + j];
                        norm += double(b) * b;
                        dot += double(b) * value.b_values[i * 2];
                        plan->basis.push_back(b);
                    }
                    if (std::abs(norm - 1) > 1.e-4 || (j && std::abs(dot) > 1.e-4)) {
                        throw std::invalid_argument("expected orthonormal directions at " + key);
                    }
                    plan->owners.push_back(id);
                    plan->factors.push_back(value.strengths[j]);
                    ++range.count;
                }
            }
        }
    }
    for (const auto& file : files) {
        if (!file.sites.empty()) {
            throw std::invalid_argument("invalid LoRA site " + file.sites.begin()->first);
        }
    }
    return plan;
}

void DirectionState::init(const DirectionPlan* plan, unsigned slots) {
    if (!plan) { return; }
    plan_             = plan;
    const auto upload = [](DeviceBuffer& dst, const auto& src) {
        dst = DeviceBuffer(src.size() * sizeof(src.front()));
        dst.copy_from_host(src.data(), dst.bytes);
    };
    upload(basis_, plan->basis);
    upload(factors_, plan->factors);
    upload(owners_, plan->owners);
    scales_ = DeviceBuffer(slots * plan->adapters * sizeof(float));
    scales_.fill();
}
} // namespace ninfer::models
