#pragma once

// Dexter-1 (DexterPolicy): the configuration a v3 artifact carries. The backbone is a Qwen3.5 0.8B
// vision-language model; the policy around it reads one prefix and answers with a pointer
// position, a gesture and a task status. The kernels are compiled for Dexter-1's matrices, so
// parsing refuses another geometry.

#include "artifact/reader.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::dexter {

// The geometry the kernels are compiled for.
namespace geometry {
inline constexpr int kHidden        = 1024;
inline constexpr int kWidth         = 3584;
inline constexpr int kLayers        = 24;
inline constexpr int kHeads         = 8;
inline constexpr int kKvHeads       = 2;
inline constexpr int kHeadDim       = 256;
inline constexpr int kRotaryDim     = 64; // of kHeadDim, interleaved over the three position axes
inline constexpr int kGdnHeads      = 16; // keys and values alike
inline constexpr int kGdnDim        = 128;
inline constexpr int kGdnInner      = kGdnHeads * kGdnDim; // 2048
inline constexpr int kConvTaps      = 4;
inline constexpr int kVisionDim     = 768;
inline constexpr int kVisionWidth   = 3072;
inline constexpr int kVisionHeads   = 12;
inline constexpr int kVisionHeadDim = 64;
inline constexpr int kVisionDepth   = 12;
inline constexpr int kPositionSide  = 48; // the learned position table is kPositionSide^2 rows
inline constexpr int kPatch         = 16;
inline constexpr int kMerge         = 2;
inline constexpr int kTemporal      = 2;
inline constexpr int kPatchValues   = 3 * kTemporal * kPatch * kPatch; // 1536
inline constexpr int kMerged        = kVisionDim * kMerge * kMerge;    // 3072
inline constexpr int kPointerDim    = 256;
inline constexpr int kStateDim      = 5; // x, y, left, right, scroll
inline constexpr int kStatusTokens  = 2;
inline constexpr int kActionTokens  = 2;
inline constexpr int kHeadTokens    = kStatusTokens + kActionTokens;
inline constexpr int kGestures      = 7;
inline constexpr int kStatuses      = 3;
} // namespace geometry

struct TextConfig {
    std::uint32_t vocab_size = 0;
    float rms_norm_eps       = 0;
    float rope_theta         = 0;
    std::array<int, 3> mrope_section{};
    std::vector<bool> full_attention; // by layer; the others are Gated DeltaNet
    int vision_start = 0, vision_end = 0;
};

struct VisionConfig {
    std::array<float, 3> mean{}, std{};
    std::uint32_t min_pixels = 0;
};

struct PolicyConfig {
    std::string name;
    std::uint32_t chunk_size = 0, action_offset = 0, control_hz = 0, click_hold_ms = 0;
    std::uint32_t history = 0, input_frame_stride_ms = 0, max_image_pixels = 0;
    std::uint32_t fovea_crop = 0, fovea_render = 0, max_prompt_tokens = 0;
    std::array<float, 2> pixel_mean{};
    float pixel_scale         = 0;
    double complete_threshold = 0, impossible_threshold = 0;
    double button_threshold = 0, cursor_deadzone = 0, scroll_threshold = 0, scroll_gain = 0;
    std::string combine_name, combine_numbers_json;
};

struct Config {
    TextConfig text;
    VisionConfig vision;
    PolicyConfig policy;
};

[[nodiscard]] Config parse_config(const artifact::Json& text, const artifact::Json& vision);

} // namespace ninfer::models::dexter
