#include "models/muse_glimmer/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::muse_glimmer {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t integer(const Json& config, const char* name) {
    if (!config.contains(name)) {
        throw ArtifactError(std::string("Muse Glimmer config: missing ") + name);
    }
    const auto n = artifact::require_u64(config.at(name), name, true);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(name) + ": exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

float real(const Json& config, const char* name, bool zero = false) {
    if (!config.contains(name) || !config.at(name).is_number()) {
        throw ArtifactError(std::string("Muse Glimmer config: ") + name + " must be a real value");
    }
    const float value = config.at(name).get<float>();
    if (!std::isfinite(value) || value < 0 || (value == 0 && !zero)) {
        throw ArtifactError(std::string("Muse Glimmer config: ") + name + " is out of range");
    }
    return value;
}

void architecture(const Json& value, const char* name, const char* model_type) {
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 || architectures[0] != name ||
        value.value("model_type", "") != model_type) {
        throw ArtifactError(std::string("Muse Glimmer: the ") + name +
                            " config's architecture or model_type does not match");
    }
}

std::optional<std::int32_t> token(const Json& value, const char* name, std::uint32_t vocab) {
    if (!value.contains(name)) { return std::nullopt; }
    const std::uint32_t id = integer(value, name);
    if (id >= vocab) {
        throw ArtifactError(std::string("Muse Glimmer config: ") + name + " lies past the head");
    }
    return std::int32_t(id);
}

} // namespace

TextConfig parse_text_config(const Json& value) {
    architecture(value, "MuseGlimmerForCausalLM", "muse_glimmer");
    TextConfig out;
    out.hidden_size             = integer(value, "hidden_size");
    out.vocab_size              = integer(value, "vocab_size");
    out.padded_vocab_size       = integer(value, "padded_vocab_size");
    out.num_hidden_layers       = integer(value, "num_hidden_layers");
    out.max_position_embeddings = integer(value, "max_position_embeddings");
    out.num_attention_heads     = integer(value, "num_attention_heads");
    out.num_key_value_heads     = integer(value, "num_key_value_heads");
    out.head_dim                = integer(value, "head_dim");
    out.sliding_window          = integer(value, "sliding_window");
    out.intermediate_size       = integer(value, "intermediate_size");
    out.rms_norm_eps            = real(value, "rms_norm_eps");
    out.post_norm_eps           = real(value, "post_norm_eps");
    out.rope_theta              = real(value, "rope_theta");
    out.qk_scale_factor         = real(value, "qk_scale_factor");
    out.output_multiplier       = real(value, "output_multiplier");
    out.final_logit_softcapping = real(value, "final_logit_softcapping");
    const auto& layers = value.at("layer_types");
    const auto& rope   = value.at("rope_layers");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers || !rope.is_array() ||
        rope.size() != out.num_hidden_layers) {
        throw ArtifactError("Muse Glimmer config: layer_types and rope_layers must name every block");
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const bool full = layers[i] == "full_attention";
        if (!full && layers[i] != "sliding_attention") {
            throw ArtifactError("Muse Glimmer config: unknown layer type");
        }
        // The sliding blocks rotate and the full ones do not: the release's layer_rope_theta.
        if (!rope[i].is_boolean() || rope[i].get<bool>() == full) {
            throw ArtifactError("Muse Glimmer config: the rotated blocks must be the sliding ones");
        }
        out.full_attention.push_back(full);
    }
    out.image_token_id = token(value, "image_token_id", out.vocab_size);
    out.video_token_id = token(value, "video_token_id", out.vocab_size);
    // The kernels: width-128 heads with sixteen query heads per KV head, rows of whole 512-value
    // steps (a thread's four float4s) up to 16384, the NVFP4 matrices' 128-row tiles and 64-value
    // groups.
    if (out.head_dim != 128 || out.num_attention_heads != 16 * out.num_key_value_heads ||
        out.hidden_size % 512 != 0 || out.hidden_size > 16384 ||
        out.intermediate_size % 128 != 0 || out.padded_vocab_size % 128 != 0 ||
        out.padded_vocab_size < out.vocab_size || out.sliding_window == 0 ||
        out.final_logit_softcapping <= 0) {
        throw ArtifactError("Muse Glimmer config: geometry outside the implemented kernels");
    }
    return out;
}

VisionConfig parse_vision_config(const Json& value, const TextConfig& text) {
    architecture(value, "MuseGlimmerVisionModel", "muse_glimmer_vision");
    VisionConfig out;
    out.hidden_size             = integer(value, "hidden_size");
    out.intermediate_size       = integer(value, "intermediate_size");
    out.num_hidden_layers       = integer(value, "num_hidden_layers");
    out.num_attention_heads     = integer(value, "num_attention_heads");
    out.patch_size              = integer(value, "patch_size");
    out.patch_temporal          = integer(value, "patch_temporal");
    out.merge_size              = integer(value, "merge_size");
    out.pos_emb_height          = integer(value, "pos_emb_height");
    out.pos_emb_width           = integer(value, "pos_emb_width");
    out.video_compression_ratio = integer(value, "video_compression_ratio");
    out.out_hidden_size         = integer(value, "out_hidden_size");
    out.projector_hidden_size   = integer(value, "projector_hidden_size");
    out.text_hidden_size        = integer(value, "text_hidden_size");
    out.layer_norm_eps          = real(value, "layer_norm_eps");
    out.rope_theta              = real(value, "rope_theta");
    const auto& kinds = value.at("layer_types");
    if (!kinds.is_array() || kinds.size() != out.num_hidden_layers) {
        throw ArtifactError("Muse Glimmer vision config: layer_types must name every layer");
    }
    for (const auto& kind : kinds) {
        const bool full = kind == "full_attention";
        if (!full && kind != "window_attention") {
            throw ArtifactError("Muse Glimmer vision config: unknown layer type");
        }
        out.full_attention.push_back(full);
    }
    if (out.text_hidden_size != text.hidden_size || out.num_attention_heads == 0 ||
        out.hidden_size % out.num_attention_heads != 0 || out.head_dim() % 4 != 0 ||
        out.head_dim() > 128 || out.merge_size != 2 || out.patch_temporal == 0 ||
        out.out_hidden_size != out.hidden_size * out.merge_size * out.merge_size ||
        out.hidden_size % 128 != 0 || out.intermediate_size % 128 != 0) {
        throw ArtifactError("Muse Glimmer vision config: geometry outside the implemented kernels");
    }
    return out;
}

dflash2::Config parse_dflash2_config(const Json& value, const TextConfig& text) {
    architecture(value, "MuseGlimmerDFlash2", "muse_glimmer_dflash2");
    dflash2::Config out = dflash2::parse_config(value);
    // Tap position v < num_hidden_layers is block v's input (the output of block v - 1); position
    // num_hidden_layers the final hidden after the final norm.
    dflash2::check_target(out, text.hidden_size, text.vocab_size, text.num_hidden_layers + 1,
                          "Muse Glimmer");
    out.head_padding = text.padded_vocab_size - text.vocab_size;
    if (out.target_layer_ids.front() == 0) {
        throw ArtifactError("Muse Glimmer DFlash2 config: a tap of the first block's input "
                            "(the normed token rows) is not implemented");
    }
    for (std::size_t i = 1; i < out.target_layer_ids.size(); ++i) {
        if (out.target_layer_ids[i] <= out.target_layer_ids[i - 1]) {
            throw ArtifactError("Muse Glimmer DFlash2 config: target_layer_ids must ascend");
        }
    }
    if (out.mask_token_id >= text.vocab_size) {
        throw ArtifactError("Muse Glimmer DFlash2 config: the mask token lies outside the "
                            "vocabulary");
    }
    return out;
}

AblationConfig parse_ablation_config(const Json& value, const TextConfig& text) {
    architecture(value, "MuseGlimmerAblation", "muse_glimmer_ablation");
    AblationConfig out;
    for (const auto& [name, into] : {std::pair{"attention_strength", &out.attention_strength},
                                     std::pair{"mlp_strength", &out.mlp_strength}}) {
        const auto& list = value.at(name);
        if (!list.is_array() || list.size() != text.num_hidden_layers) {
            throw ArtifactError(std::string("Muse Glimmer ablation config: ") + name +
                                " must name every block");
        }
        for (const auto& s : list) {
            if (!s.is_number() || !std::isfinite(s.get<float>())) {
                throw ArtifactError("Muse Glimmer ablation config: strengths must be finite");
            }
            into->push_back(s.get<float>());
        }
    }
    return out;
}

} // namespace ninfer::models::muse_glimmer
