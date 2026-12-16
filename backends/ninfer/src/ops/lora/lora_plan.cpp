// The adapter's module names, mapped to the layers and projections this
// executor can adapt.

#include "ninfer/ops/lora.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr std::string_view kLayerPrefix = "model.layers.";

std::uint32_t parse_layer(std::string_view text) {
    std::uint32_t value = 0;
    std::size_t digits  = 0;
    while (digits < text.size() && text[digits] >= '0' && text[digits] <= '9') {
        value = value * 10 + static_cast<std::uint32_t>(text[digits] - '0');
        ++digits;
    }
    if (digits == 0) { throw std::invalid_argument("adapter module has no layer number"); }
    return value;
}

} // namespace

std::vector<LoraLayer> parse_lora_layers(std::span<const std::string> modules) {
    std::vector<LoraLayer> out;
    out.reserve(modules.size());
    for (const std::string& name : modules) {
        if (name.rfind(kLayerPrefix, 0) != 0) {
            throw std::invalid_argument("adapter module is not under model.layers: " + name);
        }
        const std::string_view rest(name.data() + kLayerPrefix.size(), name.size() - kLayerPrefix.size());
        const std::size_t dot = rest.find('.');
        if (dot == std::string_view::npos) {
            throw std::invalid_argument("adapter module has no projection: " + name);
        }
        const std::uint32_t layer = parse_layer(rest.substr(0, dot));
        const std::string_view projection = rest.substr(dot + 1);
        if (projection == "self_attn.o_proj") {
            out.push_back({layer, LoraModule::AttentionOutput});
        } else if (projection == "linear_attn.out_proj") {
            out.push_back({layer, LoraModule::LinearAttentionOutput});
        } else {
            throw std::invalid_argument("adapter module is not a supported projection: " + name);
        }
    }
    std::sort(out.begin(), out.end(), [](const LoraLayer& a, const LoraLayer& b) {
        if (a.layer != b.layer) { return a.layer < b.layer; }
        return static_cast<int>(a.module) < static_cast<int>(b.module);
    });
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

} // namespace ninfer::ops
