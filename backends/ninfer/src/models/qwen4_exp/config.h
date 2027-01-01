#pragma once

// The text config of Qwen3.8-Flash-Next (Qwen4ExpForCausalLM) and of dense Qwen4
// (Qwen4ForCausalLM, the same blocks with a SwiGLU MLP in place of the MoE) as the converter writes
// it into the artifact (tools/convert/qwen4_exp.py), parsed strictly: every field the mathematics
// reads is required, and the shapes this engine implements are the only ones accepted.

#include "artifact/schema.h"
#include "models/qwen3_5/config.h"
#include "models/qwen4_exp/ngram_hash.h"
#include "ninfer/model_enums.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::models::qwen4_exp {

enum class MixerKind : std::uint8_t { GatedDeltaNet, SparseAttention };

// Every block's feed-forward: Qwen3.8-Flash-Next's routed and shared experts, or dense Qwen4's
// SwiGLU MLP (gate and up [intermediate_size, hidden], down [hidden, intermediate_size]).
enum class FfnKind : std::uint8_t { Moe, Dense };

// Edge0's latent routed experts (ops::moe_latent_gguf): each layer's `groups` encoders
// [width, hidden] and decoders [hidden, width], every expert in one group, its gate and up rows
// `width` wide and its down rows `width` long; the per-expert output multipliers of an NVFP4
// release and the encoder's column scale of a Q3_K release when the artifact stores them.
struct LatentMoe {
    std::uint32_t width  = 0;
    std::uint32_t groups = 0;
    bool expert_scales   = false;
    bool column_scale    = false;
};

// A loop adapter (the artifact's `loop` component, LoopedQwen4ExpAdapter; docs/looped-qwen.md):
// passes 1..passes-1 run the core layers [core_begin, core_end) again after a workspace entry
// from the core's input stack (the anchor) and the previous pass's core exit, each mixer layer's
// stack first taking its cross-pass mixer, each projection, router and shared expert its low-rank
// update gated by the pass's gate rows; with more than one pass the coda layers [core_end,
// coda_end) take ungated updates, and LoopCD-Hidden may extrapolate the last pass's exit. Every
// visit keeps states of its own.
struct LoopConfig {
    std::uint32_t core_begin = 0, core_end = 0, coda_end = 0;
    // The low-rank updates' ranks: the core's and the coda's projections and routers.
    std::uint32_t lora_rank = 0, coda_lora_rank = 0, router_rank = 0, coda_router_rank = 0;
    std::uint32_t mixer_rank = 0, entry_rank = 0;
    float lora_alpha = 0;
    // The core layers with a cross-pass mixer, ascending; each reads the previous pass's exit.
    std::vector<std::uint32_t> mixer_layers;
    // The entry scales its normed state to the anchor's RMS (false: times the anchor's RMS).
    bool entry_rms_match = false;
    // The entry and the mixers match each stream's low-rank delta to the RMS of the value it
    // updates and pass its gate through tanh (ops::LoopDeltaScale::RmsMatch; false: Raw).
    bool delta_rms_match = false;
    // Rows of the per-pass gate tables, and the pass counts the adapter trained with and allows.
    std::uint32_t gate_slots = 0, trained_passes = 0, max_passes = 0;
    // The run: passes over the core, LoopCD-Hidden's weight (0: off), reference, RMS match and
    // scope (the whole stack, or each stream).
    std::uint32_t passes       = 1;
    float cd_omega             = 0;
    bool cd_reference_first    = false;
    bool cd_rms_match          = true;
    bool cd_per_stream         = false;
    // Visit v runs stored layer visits[v].layer in pass visits[v].pass (0 outside the core).
    std::vector<qwen3_5::LoopVisit> visits;

    [[nodiscard]] bool looping() const noexcept { return passes > 1; }
    [[nodiscard]] std::uint32_t core_layers() const noexcept { return core_end - core_begin; }
    [[nodiscard]] bool core(std::uint32_t layer) const noexcept {
        return layer >= core_begin && layer < core_end;
    }
    [[nodiscard]] bool coda(std::uint32_t layer) const noexcept {
        return layer >= core_end && layer < coda_end;
    }
    // The row of the pass and remaining-pass gate tables pass p (1..passes-1) reads.
    [[nodiscard]] std::uint32_t pass_slot(std::uint32_t pass) const noexcept {
        return slot(pass - 1);
    }
    [[nodiscard]] std::uint32_t remaining_slot(std::uint32_t pass) const noexcept {
        return slot(passes - 1 - pass);
    }
    // The visit that leaves stored layer `layer`'s output in the stack: the last pass's for a
    // core layer.
    [[nodiscard]] std::uint32_t visit_of(std::uint32_t layer) const noexcept {
        return layer < core_begin ? layer : layer + (passes - 1) * core_layers();
    }
    // The visit that runs stored layer `layer` first: its pass-0 visit for a core layer.
    [[nodiscard]] std::uint32_t first_visit_of(std::uint32_t layer) const noexcept {
        return layer < core_end ? layer : layer + (passes - 1) * core_layers();
    }
    // A pipeline stage that begins at stored layer `layer` would leave the looping core's passes on
    // two devices.
    [[nodiscard]] bool splits_core(std::uint32_t layer) const noexcept {
        return looping() && layer > core_begin && layer < core_end;
    }
    // The factor alpha / rank of an update of `rank`.
    [[nodiscard]] float scale(std::uint32_t rank) const noexcept {
        return lora_alpha / static_cast<float>(rank);
    }

private:
    [[nodiscard]] std::uint32_t slot(std::uint32_t index) const noexcept {
        return std::min(index, std::min(gate_slots - 1, trained_passes - 2));
    }
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings              = false;
    // Direct scalar operands may retain FP32 precision and already include the norm's unit gain.
    bool fp32_direct                      = false;
    bool norm_unit_offset                 = true;
    bool hc_prefill_inject                = false;
    bool gdn_a_is_log                     = true;
    bool expert_output_scales             = false;
    float rms_norm_eps                    = 0;
    std::int32_t eos_token_id             = 0;
    std::vector<MixerKind> layer_types;

    // Qwen Sparse Attention: dense attention over the indexer's selected blocks.
    std::uint32_t num_attention_heads    = 0;
    std::uint32_t num_key_value_heads    = 0;
    std::uint32_t head_dim               = 0;
    float rope_theta                     = 0;
    float partial_rotary_factor          = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    float yarn_factor = 1; // the checkpoint's own YaRN, over max_position_embeddings
    std::uint32_t indexer_n_heads        = 0;
    std::uint32_t indexer_head_dim       = 0;
    std::uint32_t indexer_compress_ratio = 0;
    std::uint32_t indexer_budget         = 0;

    // Gated DeltaNet, its output gate a sigmoid or, with gdn_gate_silu, a SiLU (transformers'
    // output_gate_type, by default hidden_act).
    bool gdn_gate_silu                   = false;
    std::uint32_t linear_num_key_heads   = 0;
    std::uint32_t linear_key_head_dim    = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_value_head_dim  = 0;
    std::uint32_t linear_conv_kernel_dim = 0;

    FfnKind ffn = FfnKind::Moe;
    // Dense Qwen4: the MLP's middle width; zero for the MoE.
    std::uint32_t intermediate_size = 0;

    // The MoE in every block (FfnKind::Moe); zeros for dense Qwen4.
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;
    // Absent for Qwen3.8-Flash-Next's own experts.
    std::optional<LatentMoe> latent_moe;

    // Hyper-connection residual.
    std::uint32_t hc_count   = 0;
    std::uint32_t hc_lowrank = 0;

    // PLE: the hashed n-gram embedding, added before each block in `ple_layers` (which dense
    // Qwen4 may leave empty: then the PLE and n-gram fields are zero).
    std::vector<std::uint32_t> ple_layers;
    std::uint32_t ple_embed_dim        = 0;
    std::uint32_t ple_conv_kernel_size = 0;
    NgramHashSpec ngram;

    [[nodiscard]] bool dense() const noexcept { return ffn == FfnKind::Dense; }

    // A loop adapter (apply_loop). The layers above stay the stored ones.
    std::optional<LoopConfig> loop;

    // The layers a pass runs: the loop's visits, or each stored layer once.
    [[nodiscard]] std::uint32_t visits() const noexcept {
        return loop ? static_cast<std::uint32_t>(loop->visits.size()) : num_hidden_layers;
    }
    // The stored layer visit `visit` runs.
    [[nodiscard]] std::uint32_t visit_layer(std::uint32_t visit) const {
        return loop ? loop->visits.at(visit).layer : visit;
    }
    // The visit that leaves stored layer `layer`'s output in the stack.
    [[nodiscard]] std::uint32_t last_visit(std::uint32_t layer) const noexcept {
        return loop ? loop->visit_of(layer) : layer;
    }

    [[nodiscard]] std::uint32_t ngram_heads() const noexcept {
        return (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    }
    // One n-gram head's slice of the PLE embedding: a stored table row's values.
    [[nodiscard]] std::uint32_t ngram_width() const noexcept {
        return ngram_heads() == 0 ? 0 : ple_embed_dim / ngram_heads();
    }
    [[nodiscard]] std::uint32_t indexer_block_budget() const noexcept {
        return indexer_budget / indexer_compress_ratio;
    }
};

// The MTP block (the artifact's `mtp` component): one sparse-attention layer with the text model's
// geometry and its own feed-forward: a MoE, which may keep more experts than an expert-pruned text
// model, or dense Qwen4's SwiGLU MLP of `intermediate_size` (then num_experts is zero).
struct MtpConfig {
    float rope_theta                = 0;
    std::uint32_t num_experts       = 0;
    std::uint32_t intermediate_size = 0;
};

// The DFlash2 drafter (the artifact's `dflash2` component, docs/maintainer/dflash.md): Qwen3.5's
// draft config, conditioned on this model's completed blocks (the mean of their four streams).
using DFlash2Config = qwen3_5::DraftConfig;

// Throws artifact::ArtifactError naming the field that is missing, malformed or outside the
// implemented geometry.
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);
// The text config with the loop adapter `value` (a `loop` component's config) run as `options`
// ask (passes, LoopCD's weight and reference; LoopCD-Hidden only), its visits in run order.
void apply_loop(TextConfig& text, const artifact::Json& value, const LoopDepthOptions& options);
// The artifact's text config, with its `loop` component when it has one (or an overlay gave it
// one); loop options without an adapter are refused.
[[nodiscard]] TextConfig parse_text_config(const artifact::Directory& directory,
                                           const LoopDepthOptions& options);
[[nodiscard]] MtpConfig parse_mtp_config(const artifact::Json& value, const TextConfig& text);
[[nodiscard]] DFlash2Config parse_dflash2_config(const artifact::Json& value,
                                                 const TextConfig& text);

} // namespace ninfer::models::qwen4_exp
