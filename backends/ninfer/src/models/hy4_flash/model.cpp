#include "models/hy4_flash/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::hy4_flash {
namespace {

using qwen3_5::loading::Bindings;

constexpr std::uint64_t kRowTail = 512;

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "Hy4-Flash tokenizer must expose a contiguous public domain within embedding rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

void tail(Bindings& b, WeightId id) {
    for (const auto& part : b.at(id).reference.binding.parts) {
        if (is_gguf(b.binder.geometry(part.object).format)) {
            b.binder.device_tail(part.object, kRowTail);
        }
    }
}

std::vector<ExpertBlob> expert_blobs(const artifact::Reader& reader,
                                     const artifact::ParameterReference& reference,
                                     const artifact::MaterializedArtifact& backing,
                                     std::uint64_t experts, std::uint64_t rows, std::uint64_t k,
                                     QType& format, std::uint64_t& row_bytes) {
    std::vector<ExpertBlob> result;
    const auto& parts = reference.binding.parts;
    if (parts.size() != 1) {
        throw artifact::ArtifactError(reference.name + ": expert bank must be one stored region");
    }
    const auto& part     = parts.front();
    const auto& geometry = reader.geometry(part.object);
    if (!is_gguf(geometry.format) || geometry.shape.size() != 2 || geometry.shape[1] != k ||
        part.begin % k || part.end - part.begin != experts * rows * k) {
        throw artifact::ArtifactError(reference.name + ": experts must be stored GGUF block rows");
    }
    format           = geometry.format;
    const auto block = gguf_block_shape(format);
    if (k % block.elements) {
        throw artifact::ArtifactError(reference.name + ": partial stored quantization block");
    }
    row_bytes = k / block.elements * block.bytes;
    reader.validate_object(part.object);
    const auto start = part.begin / k * row_bytes;
    for (std::uint64_t e = 0; e < experts; ++e) {
        ExpertBlob blob;
        blob.bytes        = rows * row_bytes;
        blob.zero_tail    = kRowTail;
        const auto offset = start + e * blob.bytes;
        if (reference.residency == artifact::Residency::PinnedOrFiles &&
            backing.pinned(part.object)) {
            const auto* parent = backing.pinned_parent(part.object).data;
            blob.pinned        = parent + offset;
            blob.pinned_device = backing.pinned_device_alias(blob.pinned, std::size_t(blob.bytes));
            blob.pinned_region = reinterpret_cast<std::uintptr_t>(parent);
        } else {
            const auto logical = reader.directory().tensor(part.object).offset + offset;
            for (const auto& segment : reader.segments(logical, blob.bytes)) {
                blob.extents.push_back({segment.file_index, segment.file_offset, segment.bytes});
            }
        }
        result.push_back(std::move(blob));
    }
    return result;
}

} // namespace

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

std::uint64_t Model::expert_pinned_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

std::uint64_t Model::expert_file_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (!blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

ops::WeightInput Model::input(WeightId id) const {
    const auto& parameter = weight(id);
    if (parameter.uses.size() != 1) {
        throw std::invalid_argument(parameter.name + ": a weight input needs exactly one use");
    }
    const auto& use = parameter.uses.front();
    return ops::WeightInput{parameter.view, use.policy, use.activation_input_divisor};
}

std::vector<double> default_expert_split(const artifact::Reader& reader,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed) {
    return models::default_expert_split(
        reader, [](std::string_view name) { return name.starts_with("text/"); },
        [](std::string_view name) {
            return name.ends_with("/moe/gate_up") || name.ends_with("/moe/down");
        },
        free_bytes, speed);
}

bool is_hy4_flash(const artifact::Reader& reader) {
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) { return false; }
    const auto& config = text->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0] == "HYV4FlashForCausalLM";
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer) {
    if (!is_hy4_flash(reader)) {
        throw artifact::ArtifactError("the artifact's text component is not HYV4FlashForCausalLM");
    }
    TextConfig config = parse_text_config(reader.directory().component("text").config);
    std::optional<EngramTableSource> engram_src;
    std::vector<std::int32_t> tok_map;
    if (config.engram.enabled() && options.load_engram) {
        engram_src = engram_table_source(reader, options.artifact, config, options.engram_table);
        tok_map    = engram_token_map(reader, config);
    }

    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config);
    Bindings b(binder);
    const bool offload = options.experts != ExpertResidency::Device;
    ExpertOwners owners;
    if (!options.expert_split.empty()) {
        if (offload) {
            throw std::invalid_argument(
                "--tensor-parallel divides Hy4-Flash's experts over devices: requires "
                "--expert-residency device");
        }
        if (options.expert_split.size() != device.size() || device.size() < 2) {
            throw std::invalid_argument("expert parallelism needs one share per device rank");
        }
        owners = place_experts(config.num_experts, config.moe_layer_count(),
                               split_shares(config.num_experts,
                                            unit_positions(config.num_experts, 1),
                                            options.expert_split),
                               options.expert_counts);
    } else if (!options.expert_counts.empty()) {
        throw std::invalid_argument("Hy4-Flash: expert placement requires --tensor-parallel");
    } else if (device.size() != 1) {
        throw std::invalid_argument(
            "Hy4-Flash runs on one device, or divides its experts over several with "
            "--tensor-parallel");
    }

    std::vector<std::array<artifact::ParameterReference, 2>> expert_references;
    const std::uint64_t h       = config.hidden_size;
    const std::uint64_t hc      = config.hc_mult;
    const std::uint64_t q_lora  = config.q_lora_rank;
    const std::uint64_t kv_lora = config.kv_lora_rank;
    const std::uint64_t qk_nope = config.qk_nope_head_dim;
    const std::uint64_t qk_rope = config.qk_rope_head_dim;
    const std::uint64_t qk_dim  = config.qk_head_dim();
    const std::uint64_t v_dim   = config.v_head_dim;

    TextWeights weights;
    weights.token_embedding = b.parameter("text/token_embedding", {config.vocab_size, h});
    weights.output_head     = b.parameter("text/output_head", {config.vocab_size, h},
                                          {"text/final_hidden"});
    weights.final_norm      = b.direct("text/final_norm", {h}, QType::FP32);
    weights.hc_head_fn      = b.direct("text/hc_head_fn", {hc, hc * h}, QType::FP32);
    weights.hc_head_base    = b.direct("text/hc_head_base", {hc}, QType::FP32);
    weights.hc_head_scale   = b.direct("text/hc_head_scale", {1}, QType::FP32);
    tail(b, weights.output_head);

    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p  = "text/layers/" + std::to_string(i) + "/";
        const std::string a  = p + "attention/";
        const std::uint64_t nh = config.heads(i);
        LayerWeights layer;
        layer.hc_attn.fn    = b.direct(p + "hc_attn/fn", {2 * hc, hc * h}, QType::FP32);
        layer.hc_attn.base  = b.direct(p + "hc_attn/base", {2 * hc}, QType::FP32);
        layer.hc_attn.scale = b.direct(p + "hc_attn/scale", {2}, QType::FP32);
        layer.hc_ffn.fn     = b.direct(p + "hc_ffn/fn", {2 * hc, hc * h}, QType::FP32);
        layer.hc_ffn.base   = b.direct(p + "hc_ffn/base", {2 * hc}, QType::FP32);
        layer.hc_ffn.scale  = b.direct(p + "hc_ffn/scale", {2}, QType::FP32);

        layer.input_norm          = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h}, QType::FP32);
        layer.ffn_norm            = b.direct(p + "ffn_norm", {h}, QType::FP32);
        layer.post_ffw_norm       = b.direct(p + "post_ffw_norm", {h}, QType::FP32);

        layer.attention.q_a       = b.parameter(a + "q_a", {q_lora, h}, {p + "attn_input"});
        layer.attention.q_a_norm  = b.direct(a + "q_a_norm", {q_lora}, QType::FP32);
        layer.attention.q_b       = b.parameter(a + "q_b", {nh * qk_dim, q_lora}, {a + "q_a_out"});
        layer.attention.kv_a_mqa  = b.parameter(a + "kv_a_mqa", {kv_lora + qk_rope, h}, {p + "attn_input"});
        layer.attention.kv_a_norm = b.direct(a + "kv_a_norm", {kv_lora}, QType::FP32);
        layer.attention.k_b       = b.parameter(a + "k_b", {nh * kv_lora, qk_nope});
        layer.attention.v_b       = b.parameter(a + "v_b", {nh * v_dim, kv_lora});
        layer.attention.gate      = b.parameter(a + "gate", {nh * v_dim, h}, {p + "attn_input"});
        layer.attention.output    = b.parameter(a + "output", {h, nh * v_dim}, {a + "gated_out"});
        layer.attention.sinks     = b.direct(a + "sinks", {nh}, QType::FP32);
        tail(b, layer.attention.q_a);
        tail(b, layer.attention.q_b);
        tail(b, layer.attention.kv_a_mqa);
        tail(b, layer.attention.k_b);
        tail(b, layer.attention.v_b);
        tail(b, layer.attention.gate);
        tail(b, layer.attention.output);

        if (!config.is_swa(i)) {
            const std::string ix    = p + "indexer/";
            const std::uint64_t nih = config.index_heads;
            const std::uint64_t nid = config.index_dim;
            IndexerWeights idx;
            idx.q_b        = b.parameter(ix + "q_b", {nih * nid, q_lora}, {a + "q_a_out"});
            idx.k          = b.parameter(ix + "k", {nid, h}, {p + "attn_input"});
            idx.k_norm     = b.direct(ix + "k_norm", {nid}, QType::FP32);
            idx.proj       = b.direct(ix + "proj", {nih, h}, QType::FP32);
            idx.comp_value = b.direct(ix + "comp_value", {nid, nid}, QType::FP32);
            idx.comp_gate  = b.direct(ix + "comp_gate", {nid, nid}, QType::FP32);
            idx.comp_ape   = b.direct(ix + "comp_ape", {config.index_kpool, nid}, QType::FP32);
            idx.comp_norm  = b.direct(ix + "comp_norm", {nid}, QType::FP32);
            tail(b, idx.q_b);
            tail(b, idx.k);
            layer.indexer = idx;
        }

        if (config.engram.index(i) >= 0) {
            const std::string en       = p + "engram/";
            const std::uint64_t n_cols = config.engram.columns();
            const std::uint64_t hd     = config.engram.head_dim;
            EngramWeights eng;
            eng.kv          = b.parameter(en + "kv", {(hc + 1) * h, n_cols * hd}, {en + "rows"});
            eng.kv_b        = b.direct(en + "kv_b", {hc + 1, h}, QType::FP32);
            eng.gate        = b.direct(en + "gate", {hc, h}, QType::FP32);
            eng.lookup_norm = b.direct(en + "lookup_norm", {n_cols, hd}, QType::FP32);
            eng.pre_gamma   = b.direct(en + "pre_gamma", {h}, QType::FP32);
            eng.hc_scale    = b.direct(en + "hc_scale", {hc, h}, QType::FP32);
            tail(b, eng.kv);
            layer.engram = eng;
        }

        if (config.is_dense(i)) {
            const std::uint64_t w = config.intermediate_size;
            layer.mlp_gate = b.parameter(p + "mlp/gate", {w, h}, {p + "mlp_input"});
            layer.mlp_up   = b.parameter(p + "mlp/up", {w, h}, {p + "mlp_input"});
            layer.mlp_down = b.parameter(p + "mlp/down", {h, w}, {p + "mlp_product"});
            tail(b, *layer.mlp_gate);
            tail(b, *layer.mlp_up);
            tail(b, *layer.mlp_down);
        } else {
            const std::uint64_t e   = config.num_experts;
            const std::uint64_t w   = config.moe_intermediate;
            const std::uint64_t lat = config.expert_latent_size;
            const std::uint64_t s   = config.shared_intermediate();
            const std::string m     = p + "moe/";
            MoeWeights moe;
            moe.router = b.direct(m + "router", {e, h}, QType::FP32);
            if (reader.directory().bindings.contains(m + "router_bias")) {
                moe.router_bias = b.direct(m + "router_bias", {e}, QType::FP32);
            }
            moe.routed_down = b.parameter(m + "routed_down", {lat, h}, {m + "input"});
            moe.routed_up   = b.parameter(m + "routed_up", {h, lat}, {m + "routed_out"});
            moe.shared_gate = b.parameter(m + "shared_gate", {s, h}, {m + "input"});
            moe.shared_up   = b.parameter(m + "shared_up", {s, h}, {m + "input"});
            moe.shared_down = b.parameter(m + "shared_down", {h, s}, {m + "shared_product"});
            tail(b, moe.routed_down);
            tail(b, moe.routed_up);
            tail(b, moe.shared_gate);
            tail(b, moe.shared_up);
            tail(b, moe.shared_down);
            if (offload) {
                const auto residency = options.experts == ExpertResidency::Host
                                           ? artifact::Residency::PinnedOrFiles
                                           : artifact::Residency::Values;
                expert_references.push_back({
                    binder.parameter(m + "gate_up", {e * 2 * w, lat}, residency),
                    binder.parameter(m + "down", {e * lat, w}, residency)});
                for (const auto& use : {std::pair{m + "gate_up", m + "routed_in"},
                                        std::pair{m + "down", m + "product"}}) {
                    const auto& contract = binder.use(use.first, use.second);
                    if (!contract.activation_policy || !contract.auxiliaries.empty()) {
                        throw artifact::ArtifactError(
                            use.first +
                            ": streamed GGUF experts require an activation policy and no auxiliaries");
                    }
                }
            } else if (!owners.empty()) {
                for (std::size_t r = 0; r < device.size(); ++r) {
                    const auto held    = owners[i - config.dense_layers][r];
                    const auto gate_up = qwen3_5::loading::expert_rows(held, 2 * w);
                    const auto down    = qwen3_5::loading::expert_rows(held, lat);
                    moe.gate_up_shares.push_back(
                        b.piece(m + "gate_up", {e * 2 * w, lat}, {m + "routed_in"}, {}, r, gate_up));
                    moe.down_shares.push_back(
                        b.piece(m + "down", {e * lat, w}, {m + "product"}, {}, r, down));
                    tail(b, moe.gate_up_shares.back());
                    tail(b, moe.down_shares.back());
                }
            } else {
                moe.gate_up = b.parameter(m + "gate_up", {e * 2 * w, lat}, {m + "routed_in"});
                moe.down    = b.parameter(m + "down", {e * lat, w}, {m + "product"});
                tail(b, *moe.gate_up);
                tail(b, *moe.down);
            }
            layer.moe = std::move(moe);
        }
        weights.layers.push_back(std::move(layer));
    }

    InstanceInfo info;
    info.name            = reader.directory().metadata.value("name", std::string("Hy4-Flash"));
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    auto backing         = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes    = options.expert_host_bytes,
         .device_shortage_hint = qwen3_5::loading::device_experts_hint(options.experts, true)});
    auto bound = qwen3_5::loading::resolve_weights(std::move(pending), backing);

    std::vector<ExpertBanks> expert_banks;
    for (const auto& reference : expert_references) {
        ExpertBanks bank;
        auto gu   = expert_blobs(reader, reference[0], backing, config.num_experts,
                                 2 * config.moe_intermediate, config.expert_latent_size,
                                 bank.gate_up_type, bank.gate_up_row_bytes);
        auto down = expert_blobs(reader, reference[1], backing, config.num_experts,
                                 config.expert_latent_size, config.moe_intermediate,
                                 bank.down_type, bank.down_row_bytes);
        for (std::size_t e = 0; e < gu.size(); ++e) {
            bank.delivery.experts.push_back({std::move(gu[e]), std::move(down[e])});
        }
        bank.delivery.aliases = {{0, 0},
                                 {0, config.moe_intermediate * bank.gate_up_row_bytes},
                                 {0, 0},
                                 {1, 0}};
        expert_banks.push_back(std::move(bank));
    }

    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                                  std::move(bound), std::move(resources),
                                                  std::move(info), std::move(backing)));
    model->expert_residency_ = options.experts;
    model->expert_owners_    = std::move(owners);
    model->expert_banks_     = std::move(expert_banks);
    model->engram_token_map_ = std::move(tok_map);
    model->engram_table_     = std::move(engram_src);
    if (options.experts == ExpertResidency::Disk || model->expert_file_bytes() > 0) {
        for (const auto& file : reader.directory().files) {
            model->expert_files_.push_back(file.path ? options.artifact.parent_path() / *file.path
                                                     : options.artifact);
        }
    }
    return model;
}

} // namespace ninfer::models::hy4_flash
