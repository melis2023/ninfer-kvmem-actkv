#include "models/muse_glimmer/lora.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::muse_glimmer {

Lora load_lora(const std::vector<LoraAdapterSource>& sources, const TextConfig& config,
               qwen3_5::Steering& steering) {
    const auto hidden = config.hidden_size;

    struct Direction {
        std::uint32_t id;
        std::vector<float> values;
    };

    std::vector<std::array<std::vector<Direction>, 2>> sites(config.num_hidden_layers);
    Lora result;
    std::vector<qwen3_5::LoraFile> files = qwen3_5::read_lora_files(sources, false, steering);
    for (std::uint32_t id = 0; id < sources.size(); ++id) {
        qwen3_5::LoraFile& file  = files[id];
        const std::string prefix = "Muse Glimmer LoRA " + sources[id].path.string() + ": ";
        if (file.architecture != "muse_glimmer") {
            throw std::invalid_argument(prefix + "expected muse_glimmer, got " + file.architecture);
        }
        for (auto& [base, tensors] : file.sites) {
            const auto name = qwen3_5::lora_site_name(base);
            if (!name || name->layer >= sites.size()) {
                throw std::invalid_argument(prefix + "invalid layer in " + base);
            }
            const auto [layer, kind] = *name;
            const bool mlp  = kind == "ffn_down.weight";
            if (!mlp && kind != "attn_output.weight") {
                throw std::invalid_argument(prefix + "unsupported projection " + base);
            }
            const std::uint64_t input =
                mlp ? config.intermediate_size : config.num_attention_heads * config.head_dim;
            using Shape = std::array<std::uint64_t, 4>;
            if (tensors.a != Shape{input, 1, 1, 1} || tensors.b != Shape{1, hidden, 1, 1} ||
                std::all_of(tensors.b_values.begin(), tensors.b_values.end(),
                            [](float x) { return x == 0; })) {
                throw std::invalid_argument(prefix + "expected a nonzero rank-one direction at " +
                                            base + " with input width " + std::to_string(input) +
                                            " and output width " + std::to_string(hidden));
            }
            sites[layer][mlp].push_back({id, std::move(tensors.b_values)});
        }
        result.factors.push_back(file.alpha == 0 ? 1.0F : file.alpha);
    }
    result.layers.resize(sites.size());
    for (std::size_t layer = 0; layer < sites.size(); ++layer) {
        for (int k = 0; k < 2; ++k) {
            auto& site = result.layers[layer][k];
            site.first = std::uint32_t(result.owners.size());
            for (const auto& direction : sites[layer][k]) {
                result.owners.push_back(direction.id);
                result.vectors.insert(result.vectors.end(), direction.values.begin(),
                                      direction.values.end());
                ++site.count;
            }
        }
    }
    return result;
}

} // namespace ninfer::models::muse_glimmer
