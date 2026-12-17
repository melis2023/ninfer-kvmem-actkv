#include "models/qwen3_5/config.h"

#include "artifact/schema.h"
#include "models/qwen3_5/draft_config.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

// The official Qwen3.5/3.8 vocabulary's rows. A condensed one (a GGUF pruned to fewer tokens and
// numbered anew) has fewer: its drafts come from MTP or context lookup, because the DFlash, DFlash2
// and DSpine drafters predict the official ids (DFlash2's candidate codebooks and DSpine's sender
// table have these rows, and their sparse acceptance takes the official 248077 tokens).
constexpr std::uint32_t kOfficialVocabularyRows = 248320;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

std::string architecture(const Json& config) {
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    return artifact::require_id(names[0], "architecture");
}

const artifact::Component& companion(const artifact::Directory& directory, std::string_view name) {
    const auto& component = directory.component(name);
    if (component.target != "text") {
        throw ArtifactError(std::string(name) + ": target must be text");
    }
    return component;
}

AttentionConfig attention(const Json& value) {
    AttentionConfig out{dimension(value, "num_attention_heads"),
                        dimension(value, "num_key_value_heads"), dimension(value, "head_dim")};
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    return out;
}

RopeConfig rope(const Json& value, std::uint32_t head_dim) {
    require_members(value, {"rope_theta", "partial_rotary_factor", "mrope_section"}, {},
                    "text RoPE");
    RopeConfig out;
    out.rope_theta            = positive_float(value, "rope_theta");
    out.partial_rotary_factor = positive_float(value, "partial_rotary_factor");
    if (out.partial_rotary_factor > 1) { throw ArtifactError("partial_rotary_factor exceeds one"); }
    out.rotary_dim = static_cast<std::uint32_t>(double(head_dim) * out.partial_rotary_factor);
    if (!out.rotary_dim || out.rotary_dim % 2) {
        throw ArtifactError("rotary dimension must be positive and even");
    }
    const auto& sections = value.at("mrope_section");
    if (!sections.is_array() || sections.size() != 3) {
        throw ArtifactError("MRoPE requires three sections");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] = integer(sections[i], "MRoPE section", false);
        sum += out.mrope_section[i];
    }
    if (sum != out.rotary_dim / 2) {
        throw ArtifactError("MRoPE sections differ from the rotary width");
    }
    std::array<std::uint32_t, 3> counts{};
    for (std::uint32_t pair = 0; pair < out.rotary_dim / 2; ++pair) {
        const std::uint8_t axis = pair % 3 == 1 && pair < 3ULL * out.mrope_section[1]   ? 1
                                  : pair % 3 == 2 && pair < 3ULL * out.mrope_section[2] ? 2
                                                                                        : 0;
        out.pair_axes.push_back(axis);
        ++counts[axis];
    }
    if (counts != out.mrope_section) {
        throw ArtifactError("MRoPE sections exceed interleaved axis ranges");
    }
    return out;
}

TextConfig text(const Json& value, bool mtp) {
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types"},
        {"num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
         "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
         "linear_value_head_dim", "linear_conv_kernel_dim", "intermediate_size", "num_experts",
         "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"},
        "text config");
    TextConfig out;
    out.architecture = resolve_architecture(
        architecture(value), artifact::require_id(value.at("model_type"), "model_type"));
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (!value.at("tie_word_embeddings").is_boolean()) {
        throw ArtifactError("tie_word_embeddings must be boolean");
    }
    out.tie_word_embeddings = value.at("tie_word_embeddings").get<bool>();
    const auto& layers      = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(MixerKind::FullAttention);
            out.compact_layer_indices.push_back(out.full_attention_layers++);
        } else if (layer == "linear_attention") {
            out.layer_types.push_back(MixerKind::LinearAttention);
            out.compact_layer_indices.push_back(out.linear_attention_layers++);
        } else {
            throw ArtifactError("unknown text layer_type");
        }
    }
    if (out.full_attention_layers || mtp || value.contains("head_dim") ||
        value.contains("rope_parameters") || value.contains("num_attention_heads") ||
        value.contains("num_key_value_heads")) {
        out.attention       = attention(value);
        out.rope_parameters = rope(value.at("rope_parameters"), out.attention->head_dim);
    }
    if (out.linear_attention_layers || value.contains("linear_num_key_heads") ||
        value.contains("linear_key_head_dim") || value.contains("linear_num_value_heads") ||
        value.contains("linear_value_head_dim") || value.contains("linear_conv_kernel_dim")) {
        GdnConfig gdn{
            dimension(value, "linear_num_key_heads"), dimension(value, "linear_key_head_dim"),
            dimension(value, "linear_num_value_heads"), dimension(value, "linear_value_head_dim"),
            dimension(value, "linear_conv_kernel_dim")};
        if (gdn.linear_num_value_heads % gdn.linear_num_key_heads) {
            throw ArtifactError("GDN value heads must be divisible by key heads");
        }
        (void)gdn.conv_channels();
        out.gdn = gdn;
    }
    if (out.architecture == Architecture::Qwen3_5Moe) {
        if (value.contains("intermediate_size")) {
            throw ArtifactError("MoE config carries Dense FFN width");
        }
        MoeConfig moe{dimension(value, "num_experts"), dimension(value, "num_experts_per_tok"),
                      dimension(value, "moe_intermediate_size"),
                      dimension(value, "shared_expert_intermediate_size")};
        if (moe.num_experts_per_tok > moe.num_experts) {
            throw ArtifactError("selected experts exceed expert count");
        }
        out.ffn = moe;
    } else {
        for (const auto* key : {"num_experts", "num_experts_per_tok", "moe_intermediate_size",
                                "shared_expert_intermediate_size"}) {
            if (value.contains(key)) { throw ArtifactError("Dense config carries MoE fields"); }
        }
        out.ffn = DenseConfig{dimension(value, "intermediate_size")};
    }
    return out;
}

// The loop adapter's config with the run `options` chooses, and the text model's layers turned
// into its visits.
void apply_loop(TextConfig& text, const Json& value, const LoopDepthOptions& options) {
    require_members(value,
                    {"architectures", "core_layers", "coda_lora_layers", "lora_rank", "lora_alpha",
                     "mixer_rank", "entry_rank", "gate_slots", "trained_passes", "max_passes",
                     "passes", "loop_cd"},
                    {}, "loop config");
    if (architecture(value) != "LoopedQwen3_5Adapter") {
        throw ArtifactError("unknown loop adapter architecture");
    }
    if (text.architecture != Architecture::Qwen3_5 || !text.gdn || !text.attention) {
        throw ArtifactError("a loop adapter needs Qwen3.5 Dense mathematics");
    }
    LoopConfig loop;
    loop.stored_layers = text.num_hidden_layers;
    const auto& core   = value.at("core_layers");
    if (!core.is_array() || core.size() != 2) {
        throw ArtifactError("loop core_layers must be [begin, end]");
    }
    loop.core_begin = integer(core[0], "loop core begin", false);
    loop.core_end   = integer(core[1], "loop core end");
    loop.coda_end =
        loop.core_end + integer(value.at("coda_lora_layers"), "loop coda layers", false);
    if (loop.core_begin >= loop.core_end || loop.coda_end > loop.stored_layers) {
        throw ArtifactError("loop core and coda layers lie outside the text model");
    }
    loop.lora_rank  = dimension(value, "lora_rank");
    loop.mixer_rank = dimension(value, "mixer_rank");
    loop.entry_rank = dimension(value, "entry_rank");
    for (const auto rank : {loop.lora_rank, loop.mixer_rank, loop.entry_rank}) {
        if (rank > 128 || rank % 4 != 0) {
            throw ArtifactError("loop adapter ranks are multiples of four up to 128");
        }
    }
    if (3 * loop.lora_rank > 128) { throw ArtifactError("loop LoRA rank exceeds 40"); }
    loop.lora_scale     = positive_float(value, "lora_alpha") / static_cast<float>(loop.lora_rank);
    loop.gate_slots     = dimension(value, "gate_slots");
    loop.trained_passes = dimension(value, "trained_passes");
    loop.max_passes     = dimension(value, "max_passes");
    if (loop.trained_passes < 2 || loop.trained_passes > loop.max_passes ||
        loop.gate_slots + 1 != loop.max_passes) {
        throw ArtifactError("loop pass counts are inconsistent");
    }
    loop.passes = options.passes != 0 ? options.passes : dimension(value, "passes");
    if (loop.passes > loop.max_passes) {
        throw ArtifactError("--loop-passes " + std::to_string(loop.passes) +
                            " exceeds the adapter's " + std::to_string(loop.max_passes));
    }
    const auto& cd = value.at("loop_cd");
    require_members(cd, {"omega", "reference", "rms_match"}, {}, "LoopCD config");
    if (!cd.at("omega").is_number() || !cd.at("rms_match").is_boolean()) {
        throw ArtifactError("LoopCD omega is a number and rms_match a boolean");
    }
    const std::string reference = artifact::require_id(cd.at("reference"), "LoopCD reference");
    if (reference != "previous" && reference != "first") {
        throw ArtifactError("LoopCD reference is previous or first");
    }
    loop.cd_reference_first = options.cd_reference == LoopCdReference::Artifact
                                  ? reference == "first"
                                  : options.cd_reference == LoopCdReference::First;
    loop.cd_rms_match = cd.at("rms_match").get<bool>();
    if (options.cd_omega) {
        if (*options.cd_omega != 0 && loop.passes < 2) {
            throw ArtifactError("--loop-cd-omega contrasts passes: it needs --loop-passes 2 or more");
        }
        loop.cd_omega = *options.cd_omega;
    } else {
        loop.cd_omega = loop.passes >= 3 ? cd.at("omega").get<float>() : 0.0F;
    }
    if (!std::isfinite(loop.cd_omega)) { throw ArtifactError("LoopCD omega must be finite"); }

    const std::vector<MixerKind> stored = text.layer_types;
    for (std::uint32_t layer = 0; layer < loop.stored_layers; ++layer) {
        if (layer < loop.core_begin || layer >= loop.core_end) {
            if (layer == loop.core_end) {
                for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
                    for (std::uint32_t core = loop.core_begin; core < loop.core_end; ++core) {
                        loop.visits.push_back({core, pass});
                    }
                }
            }
            loop.visits.push_back({layer, 0});
            continue;
        }
        loop.visits.push_back({layer, 0});
    }
    if (loop.core_end == loop.stored_layers) {
        for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
            for (std::uint32_t core = loop.core_begin; core < loop.core_end; ++core) {
                loop.visits.push_back({core, pass});
            }
        }
    }
    text.num_hidden_layers     = static_cast<std::uint32_t>(loop.visits.size());
    text.full_attention_layers = text.linear_attention_layers = 0;
    text.layer_types.clear();
    text.compact_layer_indices.clear();
    for (const LoopVisit& visit : loop.visits) {
        const MixerKind kind = stored[visit.layer];
        text.layer_types.push_back(kind);
        text.compact_layer_indices.push_back(kind == MixerKind::FullAttention
                                                 ? text.full_attention_layers++
                                                 : text.linear_attention_layers++);
    }
    text.loop = std::move(loop);
}

VisionConfig vision(const Json& value) {
    require_members(value,
                    {"model_type", "depth", "hidden_size", "intermediate_size", "num_heads",
                     "patch_size", "temporal_patch_size", "spatial_merge_size",
                     "num_position_embeddings"},
                    {"direct_format"}, "vision config");
    if (value.at("model_type") != "qwen3_5_vision" &&
        value.at("model_type") != "qwen3_5_moe_vision") {
        throw ArtifactError("unknown Vision model_type");
    }
    VisionConfig out;
    if (value.contains("direct_format")) {
        if (value.at("direct_format") == "fp32") {
            out.direct_format = QType::FP32;
        } else if (value.at("direct_format") != "bf16") {
            throw ArtifactError("Vision direct_format must be bf16 or fp32");
        }
    }
    out.depth                   = dimension(value, "depth");
    out.hidden_size             = dimension(value, "hidden_size");
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_heads               = dimension(value, "num_heads");
    out.patch_size              = dimension(value, "patch_size");
    out.temporal_patch_size     = dimension(value, "temporal_patch_size");
    out.spatial_merge_size      = dimension(value, "spatial_merge_size");
    out.num_position_embeddings = dimension(value, "num_position_embeddings");
    out.position_grid_side =
        static_cast<std::uint32_t>(std::sqrt(double(out.num_position_embeddings)));
    if (out.hidden_size % out.num_heads || (out.hidden_size / out.num_heads) % 4 ||
        std::uint64_t(out.position_grid_side) * out.position_grid_side !=
            out.num_position_embeddings) {
        throw ArtifactError("invalid Vision head or square position geometry");
    }
    (void)out.patch_width();
    (void)out.merger_width();
    return out;
}

DraftConfig draft(const Json& value, const DraftTarget& target, bool dflash2) {
    require_members(value,
                    {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "num_hidden_layers",
                     "max_position_embeddings", "rms_norm_eps", "rope_parameters", "layer_types",
                     "dflash_config"},
                    {"sliding_window", "is_causal"}, "draft config");
    if (architecture(value) != (dflash2 ? "DFlash2DraftModel" : "DFlashDraftModel") ||
        value.at("model_type") != "qwen3") {
        throw ArtifactError("draft architecture/model_type mismatch");
    }
    DraftConfig out;
    out.attention = attention(value);
    if (out.attention.head_dim % 2) { throw ArtifactError("draft head dimension must be even"); }
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    require_members(value.at("rope_parameters"), {"rope_theta"}, {}, "draft RoPE");
    out.rope_theta     = positive_float(value.at("rope_parameters"), "rope_theta");
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("draft layer_types length mismatch");
    }
    bool sliding = false;
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(DraftAttentionKind::FullAttention);
        } else if (layer == "sliding_attention") {
            out.layer_types.push_back(DraftAttentionKind::SlidingAttention);
            sliding = true;
        } else {
            throw ArtifactError("unknown draft layer_type");
        }
    }
    if (sliding || value.contains("sliding_window")) {
        out.sliding_window = dimension(value, "sliding_window");
    }
    out.causal = value.value("is_causal", false);
    const auto& config = value.at("dflash_config");
    if (dflash2) {
        require_members(config,
                        {"target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size",
                         "selector_rank", "selector_top_k"},
                        {"causal", "target_feature", "block_size", "draft_block_causal",
                         "selected_prefix_code_bridge", "selected_prefix_last_write_refine",
                         "code_bridge_second_pass"},
                        "DFlash2 config");
    } else {
        require_members(config, {"target_layer_ids", "mask_token_id"},
                        {"block_size", "draft_block_causal", "selected_prefix_code_bridge",
                         "selected_prefix_last_write_refine", "code_bridge_second_pass"},
                        "DFlash config");
    }
    const auto& taps = config.at("target_layer_ids");
    if (!taps.is_array() || taps.empty()) {
        throw ArtifactError("target_layer_ids must be nonempty");
    }
    std::set<std::uint32_t> unique;
    for (const auto& tap : taps) {
        const auto index = integer(tap, "target layer index", false);
        if (index >= target.num_hidden_layers || !unique.insert(index).second) {
            throw ArtifactError("invalid target layer index");
        }
        out.target_layer_ids.push_back(index);
    }
    out.mask_token_id = integer(config.at("mask_token_id"), "mask token", false);
    if (out.mask_token_id >= target.vocab_size) {
        throw ArtifactError("mask token exceeds target embedding rows");
    }
    if (dflash2) {
        DFlash2Config extra{
            dimension(config, "conv_kernel_size"), dimension(config, "conv_group_size"),
            dimension(config, "selector_rank"), dimension(config, "selector_top_k")};
        if (config.contains("causal")) {
            if (!config.at("causal").is_boolean() || !config.at("causal").get<bool>()) {
                throw ArtifactError("DFlash2 causal must be true when present");
            }
            if (out.full_layer_count() != 0) {
                throw ArtifactError("a causal DFlash2 drafter has sliding-window layers only");
            }
            extra.causal = true;
        }
        if (config.contains("target_feature")) {
            const auto& feature = config.at("target_feature");
            if (!feature.is_string() || (feature.get<std::string>() != "stream_mean" &&
                                         feature.get<std::string>() != "attention_read")) {
                throw ArtifactError("DFlash2 target_feature must be stream_mean or attention_read");
            }
            if (feature.get<std::string>() == "attention_read") {
                extra.feature = DFlash2Config::Feature::AttentionRead;
            }
        }
        if (target.hidden_size % extra.conv_group_size) {
            throw ArtifactError("DFlash2 conv group does not divide hidden width");
        }
        out.dflash2 = extra;
    }
    return out;
}

// A DSpine drafter's config as the masked-draft machinery reads a DFlash2 one: every layer
// sliding at the trained window, the same taps and mask token.
DraftConfig draft(const dspine::Config& value) {
    DraftConfig out;
    out.attention               = {value.num_attention_heads, value.num_key_value_heads,
                                   value.head_dim};
    out.intermediate_size       = value.intermediate_size;
    out.num_hidden_layers       = value.num_hidden_layers;
    out.max_position_embeddings = value.max_position_embeddings;
    out.rms_norm_eps            = value.rms_norm_eps;
    out.rope_theta              = value.rope_theta;
    out.layer_types.assign(value.num_hidden_layers, DraftAttentionKind::SlidingAttention);
    out.sliding_window   = value.sliding_window;
    out.target_layer_ids = value.target_layer_ids;
    out.mask_token_id    = value.mask_token_id;
    out.dspine           = value;
    return out;
}

} // namespace

DraftConfig parse_draft_config(const Json& value, const DraftTarget& target, bool dflash2) {
    return draft(value, target, dflash2);
}

VisionConfig parse_vision_config(const artifact::Directory& directory) {
    return vision(directory.component("vision").config);
}

std::uint64_t GdnConfig::conv_channels() const {
    return artifact::checked_add(artifact::checked_mul(2, key_width(), "GDN key width"),
                                 value_width(), "GDN convolution channels");
}

TextConfig tensor_parallel_share(const TextConfig& text, const TensorShare& share) {
    if (!text.gdn) { throw std::invalid_argument("tensor parallelism supports GDN models"); }
    if (share.key_head_begin >= share.key_head_end ||
        share.key_head_end > text.gdn->linear_num_key_heads) {
        throw std::invalid_argument("a tensor-parallel share lies outside the GDN heads");
    }
    const auto* dense = std::get_if<DenseConfig>(&text.ffn);
    const auto* moe   = std::get_if<MoeConfig>(&text.ffn);
    const bool divided_columns = moe != nullptr && share.ffn_end > share.ffn_begin;
    if (dense != nullptr
            ? share.ffn_begin >= share.ffn_end || share.ffn_end > dense->intermediate_size
            : share.expert_begin >= share.expert_end || share.expert_end > moe->num_experts ||
                  (divided_columns &&
                   (share.expert_begin != 0 || share.expert_end != moe->num_experts ||
                    share.ffn_end > std::min(moe->moe_intermediate_size,
                                             moe->shared_expert_intermediate_size)))) {
        throw std::invalid_argument(
            "a tensor-parallel share lies outside the FFN rows, experts or expert columns");
    }
    if (text.attention && (share.kv_head_begin > share.kv_head_end ||
                           share.kv_head_end > text.attention->num_key_value_heads)) {
        throw std::invalid_argument("a tensor-parallel share lies outside the attention heads");
    }
    if (share.attention_positions &&
        (!text.attention || share.kv_head_begin != 0 ||
         share.kv_head_end != text.attention->num_key_value_heads ||
         share.query_head_begin >= share.query_head_end ||
         share.query_head_end > text.attention->num_attention_heads)) {
        throw std::invalid_argument(
            "a position-split share must hold every KV head and a run of the query heads");
    }
    const std::uint32_t ratio = text.gdn->linear_num_value_heads / text.gdn->linear_num_key_heads;
    TextConfig out            = text;
    out.gdn->linear_num_key_heads   = share.key_head_end - share.key_head_begin;
    out.gdn->linear_num_value_heads = out.gdn->linear_num_key_heads * ratio;
    if (out.attention) {
        const std::uint32_t group =
            text.attention->num_attention_heads / text.attention->num_key_value_heads;
        out.attention->num_key_value_heads = share.kv_head_end - share.kv_head_begin;
        out.attention->num_attention_heads = out.attention->num_key_value_heads * group;
    }
    if (dense != nullptr) {
        std::get<DenseConfig>(out.ffn).intermediate_size = share.ffn_end - share.ffn_begin;
    }
    return out;
}

std::uint64_t VisionConfig::patch_width() const {
    return artifact::checked_mul(artifact::checked_mul(3, temporal_patch_size, "patch channels"),
                                 std::uint64_t(patch_size) * patch_size, "patch width");
}

std::uint64_t VisionConfig::merger_width() const {
    return artifact::checked_mul(std::uint64_t(spatial_merge_size) * spatial_merge_size,
                                 hidden_size, "merger width");
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.purpose == EnginePurpose::CausalScoring &&
            (options.vision || options.speculative != SpeculativeBackend::None)) {
            throw ArtifactError("CausalScoring loads the Text backbone only");
        }
        if (options.speculative != SpeculativeBackend::None &&
            options.speculative != SpeculativeBackend::SoloSpec &&
            options.speculative_component().empty()) {
            throw ArtifactError("unknown speculative backend");
        }
        if (options.proposal_head != ProposalHead::Full &&
            options.proposal_head != ProposalHead::Optimized) {
            throw ArtifactError("unknown proposal head selection");
        }
        Config out;
        out.mtp  = options.speculative == SpeculativeBackend::Mtp;
        out.text = text(directory.component("text").config, out.mtp);
        if (directory.components.contains("loop")) {
            apply_loop(out.text, companion(directory, "loop").config, options.loop_depth);
        } else if (!options.loop_depth.defaulted()) {
            throw ArtifactError("--loop-passes, --loop-cd-omega and --loop-cd-ref need a loop "
                                "adapter, and this artifact has none");
        }
        if (options.vision) { out.vision = vision(companion(directory, "vision").config); }
        if (out.mtp) {
            const auto& config = companion(directory, "mtp").config;
            require_members(config, {"architectures"}, {"hidden_input"}, "MTP config");
            if (config.contains("hidden_input")) {
                const std::string input = artifact::require_id(config.at("hidden_input"),
                                                               "MTP hidden_input");
                if (input != "pre_norm" && input != "final_norm") {
                    throw ArtifactError("MTP hidden_input is pre_norm or final_norm");
                }
                out.mtp_pre_norm = input == "pre_norm";
            }
            if (architecture(config) != (out.text.architecture == Architecture::Qwen3_5Moe
                                             ? "Qwen3_5MoeMTP"
                                             : "Qwen3_5MTP")) {
                throw ArtifactError("MTP architecture differs from target mathematics");
            }
        }
        if ((options.speculative == SpeculativeBackend::DFlash ||
             options.speculative == SpeculativeBackend::DFlash2 ||
             options.speculative == SpeculativeBackend::DSpine) &&
            out.text.vocab_size != kOfficialVocabularyRows) {
            throw ArtifactError("--spec " + std::string(options.speculative_component()) +
                                " drafts over the official " +
                                std::to_string(kOfficialVocabularyRows) +
                                "-row vocabulary, and this model's has " +
                                std::to_string(out.text.vocab_size) +
                                " rows (a condensed vocabulary): draft with --spec mtp, with or "
                                "without --lookup-ngram");
        }
        if (options.speculative == SpeculativeBackend::DFlash ||
            options.speculative == SpeculativeBackend::DFlash2) {
            out.draft = draft(companion(directory, options.speculative_component()).config,
                              {out.text.hidden_size, out.text.vocab_size,
                               out.text.stored_layers()},
                              options.speculative == SpeculativeBackend::DFlash2);
            if (out.draft->dflash2 &&
                out.draft->dflash2->feature != DFlash2Config::Feature::StreamMean) {
                throw ArtifactError("a Qwen3.5 target's DFlash2 drafter taps the residual "
                                    "(target_feature stream_mean): it has no hyper-connection "
                                    "streams to read");
            }
        }
        if (options.speculative == SpeculativeBackend::DSpine) {
            const auto drafter = dspine::read_config(options.draft_model);
            dspine::check_target(drafter, out.text.hidden_size, out.text.vocab_size,
                                 out.text.stored_layers(),
                                 architecture_name(out.text.architecture));
            out.draft = draft(drafter);
        }
        // A drafter taps stored layers' outputs; with a loop adapter they leave the residual at
        // their last visit.
        if (out.draft && out.text.loop) {
            for (std::uint32_t& tap : out.draft->target_layer_ids) {
                tap = out.text.loop->visit_of(tap);
            }
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Qwen3.5 config: ") + error.what());
    }
}

} // namespace ninfer::models::qwen3_5
