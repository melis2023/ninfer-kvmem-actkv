#include "models/dexter/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::dexter {
namespace {

using artifact::ArtifactError;
using artifact::Json;

[[noreturn]] void fail(const std::string& what) { throw ArtifactError("Dexter config: " + what); }

const Json& field(const Json& config, const char* name) {
    if (!config.is_object() || !config.contains(name)) { fail(std::string("missing ") + name); }
    return config.at(name);
}

std::uint32_t integer(const Json& config, const char* name) {
    const auto value = artifact::require_u64(field(config, name), name, true);
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        fail(std::string(name) + " exceeds u32");
    }
    return static_cast<std::uint32_t>(value);
}

void expect(const Json& config, const char* name, int compiled) {
    const auto value = integer(config, name);
    if (value != static_cast<std::uint32_t>(compiled)) {
        fail(std::string(name) + " is " + std::to_string(value) + "; this build runs " +
             std::to_string(compiled));
    }
}

double real(const Json& value, const char* name) {
    if (!value.is_number() || !std::isfinite(value.get<double>())) {
        fail(std::string(name) + " must be a finite number");
    }
    return value.get<double>();
}

template <std::size_t N>
std::array<float, N> reals(const Json& config, const char* name) {
    const auto& values = field(config, name);
    if (!values.is_array() || values.size() != N) {
        fail(std::string(name) + " has another length");
    }
    std::array<float, N> out{};
    for (std::size_t i = 0; i < N; ++i) { out[i] = static_cast<float>(real(values[i], name)); }
    return out;
}

TextConfig parse_text(const Json& text) {
    namespace g               = geometry;
    const auto& architectures = field(text, "architectures");
    if (!architectures.is_array() || architectures.size() != 1 ||
        architectures[0] != "DexterPolicy" || text.value("model_type", "") != "dexter") {
        fail("architecture/model_type mismatch");
    }
    expect(text, "hidden_size", g::kHidden);
    expect(text, "intermediate_size", g::kWidth);
    expect(text, "num_hidden_layers", g::kLayers);
    expect(text, "num_attention_heads", g::kHeads);
    expect(text, "num_key_value_heads", g::kKvHeads);
    expect(text, "head_dim", g::kHeadDim);
    expect(text, "linear_num_key_heads", g::kGdnHeads);
    expect(text, "linear_num_value_heads", g::kGdnHeads);
    expect(text, "linear_key_head_dim", g::kGdnDim);
    expect(text, "linear_value_head_dim", g::kGdnDim);
    expect(text, "linear_conv_kernel_dim", g::kConvTaps);
    TextConfig out;
    out.vocab_size   = integer(text, "vocab_size");
    out.rms_norm_eps = static_cast<float>(real(field(text, "rms_norm_eps"), "rms_norm_eps"));
    out.rope_theta   = static_cast<float>(real(field(text, "rope_theta"), "rope_theta"));
    if (out.rms_norm_eps <= 0 || out.rope_theta <= 1) {
        fail("norm or rotary constants out of range");
    }
    if (real(field(text, "partial_rotary_factor"), "partial_rotary_factor") * g::kHeadDim !=
        g::kRotaryDim) {
        fail("another rotary width");
    }
    const auto& section = field(text, "mrope_section");
    if (!section.is_array() || section.size() != 3) {
        fail("mrope_section must have three entries");
    }
    int total = 0;
    for (std::size_t i = 0; i < 3; ++i) { total += out.mrope_section[i] = section[i].get<int>(); }
    if (total != g::kRotaryDim / 2) { fail("mrope_section does not cover the rotary width"); }
    const auto& layers = field(text, "layer_types");
    if (!layers.is_array() || layers.size() != g::kLayers) {
        fail("layer_types must name every layer");
    }
    for (const auto& layer : layers) {
        if (layer != "full_attention" && layer != "linear_attention") {
            fail("unknown layer type");
        }
        out.full_attention.push_back(layer == "full_attention");
    }
    out.vision_start = static_cast<int>(integer(text, "vision_start_token_id"));
    out.vision_end   = static_cast<int>(integer(text, "vision_end_token_id"));
    if (std::uint32_t(out.vision_start) >= out.vocab_size ||
        std::uint32_t(out.vision_end) >= out.vocab_size) {
        fail("vision token ids lie outside the vocabulary");
    }
    return out;
}

VisionConfig parse_vision(const Json& vision) {
    namespace g = geometry;
    expect(vision, "depth", g::kVisionDepth);
    expect(vision, "hidden_size", g::kVisionDim);
    expect(vision, "intermediate_size", g::kVisionWidth);
    expect(vision, "num_heads", g::kVisionHeads);
    expect(vision, "num_position_embeddings", g::kPositionSide * g::kPositionSide);
    expect(vision, "out_hidden_size", g::kHidden);
    expect(vision, "patch_size", g::kPatch);
    expect(vision, "spatial_merge_size", g::kMerge);
    expect(vision, "temporal_patch_size", g::kTemporal);
    expect(vision, "in_channels", 3);
    VisionConfig out;
    out.mean       = reals<3>(vision, "image_mean");
    out.std        = reals<3>(vision, "image_std");
    out.min_pixels = integer(vision, "min_pixels");
    for (const float value : out.std) {
        if (value <= 0) { fail("image_std must be positive"); }
    }
    return out;
}

PolicyConfig parse_policy(const Json& policy) {
    namespace g = geometry;
    expect(policy, "pointer_head_hidden_size", g::kPointerDim);
    expect(policy, "status_token_count", g::kStatusTokens);
    expect(policy, "shared_action_token_count", g::kActionTokens);
    expect(policy, "action_dim", g::kStateDim);
    PolicyConfig out;
    out.name                  = field(policy, "name").get<std::string>();
    out.chunk_size            = integer(policy, "chunk_size");
    out.action_offset         = integer(policy, "action_offset");
    out.control_hz            = integer(policy, "control_hz");
    out.click_hold_ms         = integer(policy, "click_hold_ms");
    out.history               = integer(policy, "n_history_cursor_states");
    out.input_frame_stride_ms = integer(policy, "input_frame_stride_ms");
    out.max_image_pixels      = integer(policy, "max_image_pixels");
    out.fovea_crop            = integer(policy, "fovea_crop_px");
    out.fovea_render          = integer(policy, "fovea_render_px");
    out.max_prompt_tokens     = integer(policy, "tokenizer_max_length");
    if (out.fovea_render % (g::kPatch * g::kMerge) || out.history < 2 || out.history > 1024 ||
        out.chunk_size > 64 || out.max_prompt_tokens > 4096 || out.fovea_render > 2048) {
        fail("policy sizes out of range");
    }
    out.pixel_mean  = reals<2>(policy, "pixel_mean_xy");
    out.pixel_scale = static_cast<float>(real(field(policy, "pixel_scale_px"), "pixel_scale_px"));
    if (out.pixel_scale <= 0) { fail("pixel_scale_px must be positive"); }
    const auto& status       = field(policy, "step_status");
    out.complete_threshold   = real(field(status, "complete_threshold"), "complete_threshold");
    out.impossible_threshold = real(field(status, "impossible_threshold"), "impossible_threshold");
    const auto& play         = field(policy, "play");
    out.button_threshold     = real(field(play, "button_threshold"), "button_threshold");
    out.cursor_deadzone      = real(field(play, "cursor_deadzone"), "cursor_deadzone");
    out.scroll_threshold     = real(field(play, "scroll_threshold"), "scroll_threshold");
    out.scroll_gain          = real(field(play, "scroll_gain"), "scroll_gain");
    const auto& combine      = field(policy, "combine");
    out.combine_name         = field(combine, "name").get<std::string>();
    out.combine_numbers_json = field(combine, "numbers").dump();
    return out;
}

} // namespace

Config parse_config(const Json& text, const Json& vision) {
    return {parse_text(text), parse_vision(vision), parse_policy(field(text, "policy"))};
}

} // namespace ninfer::models::dexter
