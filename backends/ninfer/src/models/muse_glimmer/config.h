#pragma once

// The configs of Muse Glimmer 1.5 (MuseGlimmerForConditionalGeneration) as
// tools/convert/muse_glimmer.py writes them into the artifact.
//
// Text: a dense decoder of grouped-query attention blocks, three sliding-window blocks with RoPE
// (NeoX pairs) to one full-attention block without. A block reads its input through a centered
// RMS norm (gain 1 + w), projects Q, K, V and a sigmoid gate of the attention output, normalizes Q
// and K per head without a gain (Q then times qk_scale_factor), and adds its attention's output
// projection to the residual through a second centered norm (post_norm_eps); its SwiGLU MLP does
// the same with its own pair of norms. The token rows are RMS-normed without a gain before the
// first block; the head's logits are times output_multiplier, then capped by
// final_logit_softcapping * tanh(x / final_logit_softcapping).

#include "artifact/schema.h"
#include "models/dflash2/config.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer {

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    // The head's scored rows (the tokenizer's domain lies within them) and its stored rows, a
    // whole number of 128-row tiles (padding rows are zero).
    std::uint32_t vocab_size              = 0;
    std::uint32_t padded_vocab_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t num_attention_heads     = 0;
    std::uint32_t num_key_value_heads     = 0;
    std::uint32_t head_dim                = 0;
    std::uint32_t sliding_window          = 0;
    std::uint32_t intermediate_size       = 0;
    float rms_norm_eps                    = 0;
    float post_norm_eps                   = 0;
    float rope_theta                      = 0;
    float qk_scale_factor                 = 0;
    float output_multiplier               = 0;
    float final_logit_softcapping         = 0;
    // Per block: true for full attention (no rotation), false for a sliding window of
    // `sliding_window` positions (the query's own included) that rotates its queries and keys.
    std::vector<bool> full_attention;
    std::optional<std::int32_t> image_token_id, video_token_id;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return num_attention_heads * head_dim; }
    [[nodiscard]] std::uint32_t key_width() const noexcept { return num_key_value_heads * head_dim; }
};

// The vision tower: a ViT of LayerNorm blocks (window or full attention, 2D axial RoPE), then 2x2
// patch merging, a two-layer GELU adapter and a projection into the text width with a weightless
// RMS norm.
struct VisionConfig {
    std::uint32_t hidden_size = 0, intermediate_size = 0, num_hidden_layers = 0,
                  num_attention_heads = 0, patch_size = 0, patch_temporal = 0, merge_size = 0,
                  pos_emb_height = 0, pos_emb_width = 0, video_compression_ratio = 0,
                  out_hidden_size = 0, projector_hidden_size = 0, text_hidden_size = 0;
    float layer_norm_eps = 0, rope_theta = 0;
    std::vector<bool> full_attention; // per tower layer; false: window attention

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return hidden_size / num_attention_heads; }
};

// A directional ablation (abliteration) applied at run time: per block, the attention's and the
// MLP's strength s of the projection x - s v (v . x) on the sublayer's output before its post norm.
struct AblationConfig {
    std::vector<float> attention_strength, mlp_strength;
};

// Each throws artifact::ArtifactError naming the field that is missing, malformed or outside the
// implemented geometry.
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);
[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json& value, const TextConfig& text);
[[nodiscard]] dflash2::Config parse_dflash2_config(const artifact::Json& value,
                                                   const TextConfig& text);
[[nodiscard]] AblationConfig parse_ablation_config(const artifact::Json& value,
                                                   const TextConfig& text);

} // namespace ninfer::models::muse_glimmer
