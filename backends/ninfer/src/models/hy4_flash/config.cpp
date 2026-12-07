#include "models/hy4_flash/config.h"

#include <cmath>
#include <string>

namespace ninfer::models::hy4_flash {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t positive_u32(const Json& object, const char* key) {
    if (!object.contains(key)) {
        throw ArtifactError(std::string("Hy4-Flash config missing ") + key);
    }
    const std::uint64_t v = artifact::require_u64(object.at(key), key);
    if (v == 0 || v > 0xffffffffULL) {
        throw ArtifactError(std::string("Hy4-Flash config ") + key + " out of range");
    }
    return static_cast<std::uint32_t>(v);
}

float positive_f32(const Json& object, const char* key) {
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw ArtifactError(std::string("Hy4-Flash config missing number ") + key);
    }
    const float v = object.at(key).get<float>();
    if (!std::isfinite(v) || v <= 0.0F) {
        throw ArtifactError(std::string("Hy4-Flash config ") + key + " must be positive");
    }
    return v;
}

EngramHash parse_engram(const Json& value, std::uint32_t num_layers) {
    EngramHash out;
    if (!value.contains("engram") || value.at("engram").is_null()) { return out; }
    const Json& e = value.at("engram");
    if (!e.is_object()) { throw ArtifactError("Hy4-Flash config engram must be an object"); }
    for (const auto& l : e.at("layers")) {
        const auto idx = static_cast<std::uint32_t>(artifact::require_u64(l, "engram.layers"));
        if (idx >= num_layers) {
            throw ArtifactError("Hy4-Flash engram layer index out of range");
        }
        out.layers.push_back(idx);
    }
    if (out.layers.empty()) { return out; }
    for (const auto& r : e.at("layer_rows")) {
        out.layer_rows.push_back(artifact::require_u64(r, "engram.layer_rows"));
    }
    out.total_rows = artifact::require_u64(e.at("total_rows"), "engram.total_rows");
    out.ngram_size = positive_u32(e, "ngram_size");
    out.heads      = positive_u32(e, "heads");
    out.head_dim   = positive_u32(e, "head_dim");
    if (!e.at("pad_id").is_number_integer()) {
        throw ArtifactError("Hy4-Flash engram.pad_id must be an integer");
    }
    out.pad_id = e.at("pad_id").get<std::int32_t>();
    if (out.ngram_size < 2 || out.head_dim % 32 != 0 ||
        out.layer_rows.size() != out.layers.size()) {
        throw ArtifactError("Hy4-Flash engram geometry is invalid");
    }
    const std::size_t n_e    = out.layers.size();
    const std::size_t n_cols = out.columns();
    const auto read_u64_2d   = [&](const char* key, std::size_t cols) {
        std::vector<std::vector<std::uint64_t>> rows;
        const Json& arr = e.at(key);
        if (!arr.is_array() || arr.size() != n_e) {
            throw ArtifactError(std::string("Hy4-Flash engram.") + key + " size mismatch");
        }
        for (const auto& row : arr) {
            if (!row.is_array() || row.size() != cols) {
                throw ArtifactError(std::string("Hy4-Flash engram.") + key + " row size mismatch");
            }
            std::vector<std::uint64_t> vals;
            vals.reserve(cols);
            for (const auto& v : row) { vals.push_back(artifact::require_u64(v, key)); }
            rows.push_back(std::move(vals));
        }
        return rows;
    };
    out.multipliers = read_u64_2d("multipliers", out.ngram_size);
    out.primes      = read_u64_2d("primes", n_cols);
    out.offsets     = read_u64_2d("offsets", n_cols);
    for (std::size_t i = 0; i < n_e; ++i) {
        for (std::size_t c = 0; c < n_cols; ++c) {
            if (out.primes[i][c] < 2 || out.offsets[i][c] + out.primes[i][c] > out.total_rows) {
                throw ArtifactError("Hy4-Flash engram offset/prime exceeds total_rows");
            }
        }
    }
    return out;
}

} // namespace

TextConfig parse_text_config(const Json& value) {
    if (!value.is_object()) { throw ArtifactError("Hy4-Flash text config must be an object"); }
    if (!value.contains("architectures") || !value.at("architectures").is_array() ||
        value.at("architectures").empty() ||
        value.at("architectures")[0] != "HYV4FlashForCausalLM" ||
        value.value("model_type", "") != "hy4_flash") {
        throw ArtifactError("expected HYV4FlashForCausalLM / hy4_flash text config");
    }
    TextConfig c;
    c.hidden_size             = positive_u32(value, "hidden_size");
    c.vocab_size              = positive_u32(value, "vocab_size");
    c.num_hidden_layers       = positive_u32(value, "num_hidden_layers");
    c.max_position_embeddings = positive_u32(value, "max_position_embeddings");
    c.intermediate_size       = positive_u32(value, "intermediate_size");
    c.rms_norm_eps            = positive_f32(value, "rms_norm_eps");

    c.hc_mult      = positive_u32(value, "hc_mult");
    c.hc_eps       = positive_f32(value, "hc_eps");
    c.hc_magnitude = positive_f32(value, "hc_magnitude");
    if (c.hc_mult != 4) {
        throw ArtifactError("Hy4-Flash requires hc_mult == 4");
    }

    c.num_attention_heads     = positive_u32(value, "num_attention_heads");
    c.swa_num_attention_heads = positive_u32(value, "swa_num_attention_heads");
    c.q_lora_rank             = positive_u32(value, "q_lora_rank");
    c.kv_lora_rank            = positive_u32(value, "kv_lora_rank");
    c.qk_nope_head_dim        = positive_u32(value, "qk_nope_head_dim");
    c.qk_rope_head_dim        = positive_u32(value, "qk_rope_head_dim");
    c.v_head_dim              = positive_u32(value, "v_head_dim");
    c.sliding_window          = positive_u32(value, "sliding_window");
    c.rope_theta              = positive_f32(value, "rope_theta");
    c.rope_theta_swa          = positive_f32(value, "rope_theta_swa");

    const Json& swa = value.at("sliding_window_pattern");
    const Json& hc  = value.at("head_counts");
    if (!swa.is_array() || swa.size() != c.num_hidden_layers || !hc.is_array() ||
        hc.size() != c.num_hidden_layers) {
        throw ArtifactError("Hy4-Flash sliding_window_pattern / head_counts size mismatch");
    }
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        c.sliding_window_pattern.push_back(swa[i].get<bool>());
        c.head_counts.push_back(static_cast<std::uint32_t>(artifact::require_u64(hc[i], "head_counts")));
    }

    c.index_heads       = positive_u32(value, "index_n_heads");
    c.index_dim         = positive_u32(value, "index_head_dim");
    c.index_topk        = positive_u32(value, "index_topk");
    c.index_kpool       = positive_u32(value, "compressed_indexer_compress_ratio");
    c.index_select_tail = value.value("indexer_kpool_select_tail", true);
    if (c.index_kpool < 2 || c.index_topk % c.index_kpool != 0 ||
        c.qk_rope_head_dim >= c.index_dim || (c.qk_rope_head_dim & 1U) != 0) {
        throw ArtifactError("Hy4-Flash indexer geometry is invalid");
    }

    c.dense_layers          = positive_u32(value, "first_k_dense_replace");
    c.num_experts           = positive_u32(value, "n_routed_experts");
    c.top_k_experts         = positive_u32(value, "num_experts_per_tok");
    c.moe_intermediate      = positive_u32(value, "moe_intermediate_size");
    c.shared_experts        = positive_u32(value, "n_shared_experts");
    c.expert_latent_size    = positive_u32(value, "routed_expert_hidden_size");
    c.routed_scaling_factor = positive_f32(value, "routed_scaling_factor");
    c.swiglu_limit          = positive_f32(value, "swiglu_limit");
    if (c.dense_layers >= c.num_hidden_layers || c.top_k_experts > c.num_experts) {
        throw ArtifactError("Hy4-Flash MoE layer / expert counts are invalid");
    }

    c.engram = parse_engram(value, c.num_hidden_layers);
    return c;
}

} // namespace ninfer::models::hy4_flash
