#include "models/expert_routing.h"
#include "models/qwen4_exp/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "models/expert_parallel.h"
#include "models/expert_pinning.h"
#include "models/proposal_rows.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"
#include "ops/common/device_tier.h"
#include "runtime/engine/diagnostics.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace ninfer::models::qwen4_exp {
namespace {

using qwen3_5::loading::Bindings;
using Shape = artifact::Shape;

QType scalar_format(const TextConfig& c) { return c.fp32_direct ? QType::FP32 : QType::BF16; }

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config,
                                 bool vision) {
    const auto resource = [&](std::string_view role, const char* component = "text") {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    if (vision) {
        out.preprocessor_config_json       = resource("preprocessor_config.json", "vision");
        out.video_preprocessor_config_json = resource("video_preprocessor_config.json", "vision");
    }
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within embedding rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    for (const auto token : out.tokenizer->default_stop_token_ids()) {
        if (!out.tokenizer->is_valid_token(token)) {
            throw artifact::ArtifactError("stop token is outside the public token domain");
        }
    }
    return out;
}

HyperConnectionWeights bind_hc(Bindings& b, const TextConfig& c, const std::string& p,
                               bool inject) {
    const std::uint64_t width = std::uint64_t(c.hc_count) * c.hidden_size;
    HyperConnectionWeights out;
    out.norm = b.direct(p + "norm", {width}, scalar_format(c));
    out.down = b.parameter(p + "down", {c.hc_lowrank, width}, {p + "normalized"});
    out.up   = b.parameter(p + "up", {width, c.hc_lowrank}, {p + "low"});
    if (inject) {
        out.inject = b.parameter(p + "inject", {c.hc_count, width}, {p + "normalized"});
        if (c.hc_prefill_inject) {
            out.prefill_inject = b.parameter(p + "prefill_inject", {c.hc_count, width},
                                             {p + "normalized"}, QType::BF16);
        }
    }
    return out;
}

GdnWeights bind_gdn(Bindings& b, const TextConfig& c, const std::string& p) {
    const std::uint64_t h  = c.hidden_size;
    const std::uint64_t kd = std::uint64_t(c.linear_num_key_heads) * c.linear_key_head_dim;
    const std::uint64_t vd = std::uint64_t(c.linear_num_value_heads) * c.linear_value_head_dim;
    const std::string g = p + "gdn/", input = p + "mixer_input";
    GdnWeights out;
    out.a_log =
        b.direct(g + (c.gdn_a_is_log ? "a_log" : "decay"), {c.linear_num_value_heads}, QType::FP32);
    out.dt_bias      = b.direct(g + "dt_bias", {c.linear_num_value_heads}, QType::FP32);
    out.convolution =
        b.direct(g + "convolution", {c.linear_conv_kernel_dim, 2 * kd + vd}, scalar_format(c));
    out.a_projection = b.parameter(g + "a_projection", {c.linear_num_value_heads, h}, {input});
    out.b_projection = b.parameter(g + "b_projection", {c.linear_num_value_heads, h}, {input});
    out.query        = b.parameter(g + "query", {kd, h}, {input});
    out.key          = b.parameter(g + "key", {kd, h}, {input});
    out.value        = b.parameter(g + "value", {vd, h}, {input});
    out.z            = b.parameter(g + "z", {vd, h}, {input});
    out.norm         = b.direct(g + "norm", {c.linear_value_head_dim}, scalar_format(c));
    out.output       = b.parameter(g + "output", {h, vd}, {g + "gated_output"});
    return out;
}

SparseAttentionWeights bind_attention(Bindings& b, const TextConfig& c, const std::string& p) {
    const std::uint64_t h  = c.hidden_size;
    const std::uint64_t q  = std::uint64_t(c.num_attention_heads) * c.head_dim;
    const std::uint64_t kv = std::uint64_t(c.num_key_value_heads) * c.head_dim;
    const std::string a = p + "attention/", i = p + "indexer/", input = p + "mixer_input";
    SparseAttentionWeights out;
    out.query       = b.parameter(a + "query", {q, h}, {input});
    out.gate        = b.parameter(a + "gate", {q, h}, {input});
    out.key         = b.parameter(a + "key", {kv, h}, {input});
    out.value       = b.parameter(a + "value", {kv, h}, {input});
    out.query_norm  = b.direct(a + "query_norm", {c.head_dim}, scalar_format(c));
    out.key_norm    = b.direct(a + "key_norm", {c.head_dim}, scalar_format(c));
    out.output      = b.parameter(a + "output", {h, q}, {a + "gated_output"});
    out.index_query = b.parameter(
        i + "query", {std::uint64_t(c.indexer_n_heads) * c.indexer_head_dim, h}, {input});
    out.index_key        = b.parameter(i + "key", {c.indexer_head_dim, h}, {input});
    out.index_query_norm = b.direct(i + "query_norm", {c.indexer_head_dim}, scalar_format(c));
    out.index_key_norm   = b.direct(i + "key_norm", {c.indexer_head_dim}, scalar_format(c));
    return out;
}

using Piece = qwen3_5::loading::ParameterPiece;
using Range = std::pair<std::uint64_t, std::uint64_t>;

Piece row_piece(Range range) { return {Piece::Cut::Rows, {range}}; }

Piece column_piece(std::vector<Range> ranges) { return {Piece::Cut::Columns, std::move(ranges)}; }

Range scaled(std::uint64_t begin, std::uint64_t end, std::uint64_t unit) {
    return {begin * unit, end * unit};
}

Range shifted(Range range, std::uint64_t by) { return {range.first + by, range.second + by}; }

// Tensor parallelism: a parameter a rank after the first holds whole, as a piece of its own; a
// matrix by its rows, a vector by its elements.
WeightId replica(Bindings& b, const std::string& name, const Shape& shape,
                 const std::vector<std::string>& inputs, std::optional<QType> format,
                 std::size_t rank) {
    return b.piece(name, shape, inputs, format, rank,
                   shape.size() == 2 ? row_piece({0, shape[0]}) : column_piece({{0, shape[0]}}));
}

HyperConnectionWeights bind_hc_replica(Bindings& b, const TextConfig& c, const std::string& p,
                                       bool inject, std::size_t rank) {
    const std::uint64_t width = std::uint64_t(c.hc_count) * c.hidden_size;
    HyperConnectionWeights out;
    out.norm = replica(b, p + "norm", {width}, {}, scalar_format(c), rank);
    out.down = replica(b, p + "down", {c.hc_lowrank, width}, {p + "normalized"}, {}, rank);
    out.up   = replica(b, p + "up", {width, c.hc_lowrank}, {p + "low"}, {}, rank);
    if (inject) {
        out.inject = replica(b, p + "inject", {c.hc_count, width}, {p + "normalized"}, {}, rank);
        if (c.hc_prefill_inject) {
            out.prefill_inject = replica(b, p + "prefill_inject", {c.hc_count, width},
                                         {p + "normalized"}, QType::BF16, rank);
        }
    }
    return out;
}

// A rank's share of a Gated DeltaNet mixer: its key heads with the value heads that read them, the
// rows of every projection and gate of those heads, their convolution channels and the matching
// input columns of the output projection. The gated norm is per head dimension: a replica.
GdnWeights bind_gdn_share(Bindings& b, const TextConfig& c, const std::string& p,
                          const TensorShare& share, std::size_t rank) {
    const std::uint64_t h     = c.hidden_size;
    const std::uint64_t kd    = std::uint64_t(c.linear_num_key_heads) * c.linear_key_head_dim;
    const std::uint64_t vd    = std::uint64_t(c.linear_num_value_heads) * c.linear_value_head_dim;
    const std::uint64_t ratio = c.linear_num_value_heads / c.linear_num_key_heads;
    const Range key   = scaled(share.key_head_begin, share.key_head_end, c.linear_key_head_dim);
    const Range heads = scaled(share.key_head_begin, share.key_head_end, ratio);
    const Range value = scaled(heads.first, heads.second, c.linear_value_head_dim);
    const std::string g = p + "gdn/";
    const std::vector<std::string> input{p + "mixer_input"};
    const std::uint64_t nv = c.linear_num_value_heads;
    GdnWeights out;
    out.query        = b.piece(g + "query", {kd, h}, input, {}, rank, row_piece(key));
    out.key          = b.piece(g + "key", {kd, h}, input, {}, rank, row_piece(key));
    out.value        = b.piece(g + "value", {vd, h}, input, {}, rank, row_piece(value));
    out.z            = b.piece(g + "z", {vd, h}, input, {}, rank, row_piece(value));
    out.a_projection = b.piece(g + "a_projection", {nv, h}, input, {}, rank, row_piece(heads));
    out.b_projection = b.piece(g + "b_projection", {nv, h}, input, {}, rank, row_piece(heads));
    out.a_log   = b.piece(g + (c.gdn_a_is_log ? "a_log" : "decay"), {nv}, {}, QType::FP32, rank,
                          column_piece({heads}));
    out.dt_bias = b.piece(g + "dt_bias", {nv}, {}, QType::FP32, rank, column_piece({heads}));
    out.convolution =
        b.piece(g + "convolution", {c.linear_conv_kernel_dim, 2 * kd + vd}, {}, scalar_format(c),
                rank, column_piece({key, shifted(key, kd), shifted(value, 2 * kd)}));
    out.norm = rank == 0
                   ? b.direct(g + "norm", {c.linear_value_head_dim}, scalar_format(c))
                   : replica(b, g + "norm", {c.linear_value_head_dim}, {}, scalar_format(c), rank);
    out.output = b.piece(g + "output", {h, vd}, {g + "gated_output"}, {}, rank, column_piece({value}));
    return out;
}

// A rank's share of a sparse-attention mixer: the query and gate rows of the query heads that read
// its KV heads, the key and value rows of those heads and the matching input columns of the output
// projection. The norms and the indexer, which every rank holding heads runs whole: replicas.
SparseAttentionWeights bind_attention_share(Bindings& b, const TextConfig& c, const std::string& p,
                                            const TensorShare& share, std::size_t rank) {
    if (rank == 0 && share.kv_head_begin == 0 && share.kv_head_end == c.num_key_value_heads) {
        return bind_attention(b, c, p);
    }
    const std::uint64_t h     = c.hidden_size;
    const std::uint64_t q     = std::uint64_t(c.num_attention_heads) * c.head_dim;
    const std::uint64_t kv    = std::uint64_t(c.num_key_value_heads) * c.head_dim;
    const std::uint64_t group = c.num_attention_heads / c.num_key_value_heads;
    const Range query = scaled(share.kv_head_begin * group, share.kv_head_end * group, c.head_dim);
    const Range heads = scaled(share.kv_head_begin, share.kv_head_end, c.head_dim);
    const std::string a = p + "attention/", i = p + "indexer/";
    const std::vector<std::string> input{p + "mixer_input"};
    const std::uint64_t iq = std::uint64_t(c.indexer_n_heads) * c.indexer_head_dim;
    const auto whole = [&](const std::string& name, const Shape& shape,
                           const std::vector<std::string>& inputs,
                           std::optional<QType> format) {
        if (rank != 0) { return replica(b, name, shape, inputs, format, rank); }
        return shape.size() == 1 ? b.direct(name, shape, format.value_or(QType::BF16))
                                 : b.parameter(name, shape, inputs);
    };
    SparseAttentionWeights out;
    out.query      = b.piece(a + "query", {q, h}, input, {}, rank, row_piece(query));
    out.gate       = b.piece(a + "gate", {q, h}, input, {}, rank, row_piece(query));
    out.key        = b.piece(a + "key", {kv, h}, input, {}, rank, row_piece(heads));
    out.value      = b.piece(a + "value", {kv, h}, input, {}, rank, row_piece(heads));
    out.output     = b.piece(a + "output", {h, q}, {a + "gated_output"}, {}, rank,
                             column_piece({query}));
    out.query_norm       = whole(a + "query_norm", {c.head_dim}, {}, scalar_format(c));
    out.key_norm         = whole(a + "key_norm", {c.head_dim}, {}, scalar_format(c));
    out.index_query      = whole(i + "query", {iq, h}, input, {});
    out.index_key        = whole(i + "key", {c.indexer_head_dim, h}, input, {});
    out.index_query_norm = whole(i + "query_norm", {c.indexer_head_dim}, {}, scalar_format(c));
    out.index_key_norm   = whole(i + "key_norm", {c.indexer_head_dim}, {}, scalar_format(c));
    return out;
}

PleWeights bind_ple_replica(Bindings& b, const TextConfig& c, const std::string& p,
                            std::size_t rank) {
    const std::uint64_t width = std::uint64_t(c.hc_count) * c.hidden_size;
    const std::string q = p + "ple/", input = p + "ple/embedding";
    PleWeights out;
    out.key         = replica(b, q + "key", {width, c.ple_embed_dim}, {input}, {}, rank);
    out.value       = replica(b, q + "value", {c.hidden_size, c.ple_embed_dim}, {input}, {}, rank);
    out.norm_key    = replica(b, q + "norm_key", {width}, {}, scalar_format(c), rank);
    out.norm_query  = replica(b, q + "norm_query", {width}, {}, scalar_format(c), rank);
    out.norm_conv   = replica(b, q + "norm_conv", {width}, {}, scalar_format(c), rank);
    out.convolution =
        replica(b, q + "convolution", {width, c.ple_conv_kernel_size}, {}, scalar_format(c), rank);
    return out;
}

// Dense Qwen4's SwiGLU MLP of layer `p` (or the MTP block's), `intermediate` rows wide.
DenseWeights bind_dense(Bindings& b, const TextConfig& c, const std::string& p,
                        std::uint64_t intermediate) {
    const std::uint64_t h = c.hidden_size;
    const std::vector<std::string> input{p + "ffn_input"};
    return {b.parameter(p + "mlp/gate", {intermediate, h}, input),
            b.parameter(p + "mlp/up", {intermediate, h}, input),
            b.parameter(p + "mlp/down", {h, intermediate}, {p + "mlp/product"})};
}

// Tensor parallelism: a rank's run of layer `p`'s MLP (TensorShare::ffn_begin): those rows of gate
// and up and those input columns of down.
DenseWeights bind_dense_share(Bindings& b, const TextConfig& c, const std::string& p,
                              const TensorShare& share, std::size_t rank) {
    const std::uint64_t h = c.hidden_size, i = c.intermediate_size;
    const Range run{share.ffn_begin, share.ffn_end};
    const std::vector<std::string> input{p + "ffn_input"};
    return {b.piece(p + "mlp/gate", {i, h}, input, {}, rank, row_piece(run)),
            b.piece(p + "mlp/up", {i, h}, input, {}, rank, row_piece(run)),
            b.piece(p + "mlp/down", {h, i}, {p + "mlp/product"}, {}, rank, column_piece({run}))};
}

// The positions in (0, count) where every layer `allowed` lists cuts whole stored runs.
template <class Allowed>
std::vector<std::uint64_t> common_ends(std::uint64_t count, const TextConfig& c, MixerKind kind,
                                       const Allowed& allowed) {
    std::vector<std::uint64_t> out;
    for (std::uint64_t position = 1; position < count; ++position) {
        bool ok = true;
        for (std::uint32_t layer = 0; ok && layer < c.num_hidden_layers; ++layer) {
            if (c.layer_types[layer] == kind) {
                ok = allowed("text/layers/" + std::to_string(layer) + "/", position);
            }
        }
        if (ok) { out.push_back(position); }
    }
    return out;
}

// The shared expert's middle rows each rank takes so that every rank's expert work per token, its
// routed experts' share of num_experts_per_tok * moe_intermediate_size rows and its run of the
// shared expert, is as even as the rows allow: filled from the rank with the least routed work up
// (water filling). A rank whose routed work alone passes the level takes none, which split_shares
// rounds to one allowed run.
std::vector<double> shared_runs(const TextConfig& c, std::span<const std::uint64_t> experts) {
    const std::size_t ranks = experts.size() - 1;
    const double width      = c.shared_expert_intermediate_size;
    const double routed     = double(c.num_experts_per_tok) * c.moe_intermediate_size;
    std::vector<double> work(ranks);
    for (std::size_t r = 0; r < ranks; ++r) {
        work[r] = routed * double(experts[r + 1] - experts[r]) / double(c.num_experts);
    }
    std::vector<bool> open(ranks, true);
    double level = 0.0;
    for (;;) {
        double sum         = width;
        std::size_t filled = 0;
        for (std::size_t r = 0; r < ranks; ++r) {
            if (open[r]) {
                sum += work[r];
                ++filled;
            }
        }
        level       = sum / double(filled);
        bool closed = false;
        for (std::size_t r = 0; r < ranks; ++r) {
            if (open[r] && work[r] > level) {
                open[r] = false;
                closed  = true;
            }
        }
        if (!closed) { break; }
    }
    std::vector<double> out(ranks);
    for (std::size_t r = 0; r < ranks; ++r) {
        out[r] = std::max(open[r] ? level - work[r] : 0.0, width * 1e-6);
    }
    return out;
}

// Each rank's runs of every layer, by `split`: its Gated DeltaNet key heads and routed experts
// (dense Qwen4: MLP rows), and its sparse-attention KV heads, which go to as many of the first ranks
// as the heads allow, in proportion to their weights. A run ends only where every layer's
// projections cut whole stored runs: the key, value and gate rows, the convolution channels and the
// output projection's columns.
std::vector<TensorShare> plan_tensor_shares(Bindings& b, const TextConfig& c,
                                            std::span<const double> split) {
    const std::uint64_t h     = c.hidden_size;
    const std::uint64_t kd    = std::uint64_t(c.linear_num_key_heads) * c.linear_key_head_dim;
    const std::uint64_t vd    = std::uint64_t(c.linear_num_value_heads) * c.linear_value_head_dim;
    const std::uint64_t ratio = c.linear_num_value_heads / c.linear_num_key_heads;
    const std::uint64_t q     = std::uint64_t(c.num_attention_heads) * c.head_dim;
    const std::uint64_t kv    = std::uint64_t(c.num_key_value_heads) * c.head_dim;
    const std::uint64_t group = c.num_attention_heads / c.num_key_value_heads;
    const std::uint64_t nv    = c.linear_num_value_heads;
    const auto key_ends = common_ends(
        c.linear_num_key_heads, c, MixerKind::GatedDeltaNet,
        [&](const std::string& p, std::uint64_t heads) {
            const std::string g  = p + "gdn/";
            const std::vector<std::string> input{p + "mixer_input"};
            const std::uint64_t k = heads * c.linear_key_head_dim;
            const std::uint64_t v = heads * ratio * c.linear_value_head_dim;
            return b.row_ends(g + "query", {kd, h})[k] && b.row_ends(g + "key", {kd, h})[k] &&
                   b.row_ends(g + "value", {vd, h})[v] && b.row_ends(g + "z", {vd, h})[v] &&
                   b.row_ends(g + "a_projection", {nv, h})[heads * ratio] &&
                   b.row_ends(g + "b_projection", {nv, h})[heads * ratio] &&
                   b.column_ends(g + "output", {h, vd}, {g + "gated_output"})[v];
        });
    const auto kv_ends = common_ends(
        c.num_key_value_heads, c, MixerKind::SparseAttention,
        [&](const std::string& p, std::uint64_t heads) {
            const std::string a = p + "attention/";
            const std::uint64_t rows = heads * group * c.head_dim;
            return b.row_ends(a + "query", {q, h})[rows] && b.row_ends(a + "gate", {q, h})[rows] &&
                   b.row_ends(a + "key", {kv, h})[heads * c.head_dim] &&
                   b.row_ends(a + "value", {kv, h})[heads * c.head_dim] &&
                   b.column_ends(a + "output", {h, q}, {a + "gated_output"})[rows];
        });
    // The shared expert's middle ends where every layer's gate and up rows and down columns cut
    // whole stored runs, at whole 128-row tiles of the expert matrix kernel where every rank gets
    // one. Its runs even out each rank's expert work, counted in middle rows a token runs: a rank's
    // routed experts give it num_experts_per_tok * moe_intermediate_size rows per token in
    // proportion to their count, so a rank with fewer experts (rank 0 when its room caps it) takes
    // more of the shared expert (shared_runs). The runs follow the expert ranges, not the split's
    // weights: each rank rounds its run's dot of the down rows on its own, so the sum depends on
    // the runs, and weights measured at startup move from one start to the next (two ranks at an
    // even split hold two and a half of its five tiles, which rounded to three or two by the
    // measurement's noise).
    // Dense Qwen4's MLP rows end where every layer's gate and up rows and down columns cut whole
    // stored runs, and follow the split's weights.
    const std::uint64_t width = c.dense() ? c.intermediate_size : c.shared_expert_intermediate_size;
    const std::string run_prefix = c.dense() ? "mlp/" : "moe/shared/";
    const std::string product    = c.dense() ? "mlp/product" : "moe/shared/product";
    const std::uint64_t tile     = !c.dense() && width / 128 >= split.size() ? 128 : 1;
    std::vector<bool> run_allowed(width + 1, true);
    for (std::uint32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
        const std::string m  = "text/layers/" + std::to_string(layer) + "/";
        const auto gate_rows = b.row_ends(m + run_prefix + "gate", {width, h});
        const auto up_rows   = b.row_ends(m + run_prefix + "up", {width, h});
        const auto down      = b.column_ends(m + run_prefix + "down", {h, width}, {m + product});
        for (std::uint64_t at = 0; at <= width; ++at) {
            run_allowed[at] = run_allowed[at] && gate_rows[at] && up_rows[at] && down[at];
        }
    }
    std::vector<std::uint64_t> run_ends;
    for (std::uint64_t at = tile; at < width; at += tile) {
        if (run_allowed[at]) { run_ends.push_back(at); }
    }
    const std::size_t ranks    = split.size();
    // A latent MoE's ranks hold whole groups, which each layer cuts by its labels so that the
    // experts follow the split (latent_group_ends); the shared runs follow that share.
    const auto experts = c.dense() ? std::vector<std::uint64_t>(ranks + 1, 0)
                                   : expert_ends(c.num_experts, split);
    const auto runs    = c.dense() ? split_shares(width, run_ends, split)
                                   : split_shares(width, run_ends, shared_runs(c, experts));
    const auto key_heads       = split_shares(c.linear_num_key_heads, key_ends, split);
    const std::size_t kv_ranks = std::min(ranks, kv_ends.size() + 1);
    const auto kv_heads        = split_shares(c.num_key_value_heads, kv_ends, split.first(kv_ranks));
    std::vector<TensorShare> out(ranks);
    for (std::size_t r = 0; r < ranks; ++r) {
        out[r].key_head_begin = static_cast<std::uint32_t>(key_heads[r]);
        out[r].key_head_end   = static_cast<std::uint32_t>(key_heads[r + 1]);
        out[r].expert_begin   = static_cast<std::uint32_t>(experts[r]);
        out[r].expert_end     = static_cast<std::uint32_t>(experts[r + 1]);
        auto& run_begin       = c.dense() ? out[r].ffn_begin : out[r].shared_begin;
        auto& run_end         = c.dense() ? out[r].ffn_end : out[r].shared_end;
        run_begin             = static_cast<std::uint32_t>(runs[r]);
        run_end               = static_cast<std::uint32_t>(runs[r + 1]);
        if (r < kv_ranks) {
            out[r].kv_head_begin = static_cast<std::uint32_t>(kv_heads[r]);
            out[r].kv_head_end   = static_cast<std::uint32_t>(kv_heads[r + 1]);
        } else {
            out[r].kv_head_begin = out[r].kv_head_end = c.num_key_value_heads;
        }
    }
    return out;
}

// Where a parameter's rows sit in the artifact's files, without demanding its object.
ExpertLocation locate(const artifact::Reader& reader, const std::string& name, std::uint64_t rows,
                      std::uint64_t k) {
    const auto& bindings = reader.directory().bindings;
    const auto found     = bindings.find(name);
    if (found == bindings.end() || found->second.parts.size() != 1) {
        throw artifact::ArtifactError(name + ": a disk-resident expert must be one stored region");
    }
    const auto& part     = found->second.parts.front();
    const auto& geometry = reader.geometry(part.object);
    if (geometry.format == QType::FP8_E4M3FN_ROW_BF16) {
        // Row-scaled FP8: a fused parent stores every expert's projection as one row range, with
        // the codes plane (one byte per element) and the BF16 scale plane (one scale per output
        // row) apart -- the scales sit after the parent's 256-aligned code plane. `runs`/`bytes`
        // carry the codes; `scale_runs`/`scale_bytes` the scales.
        if (geometry.shape.size() != 2 || geometry.shape[1] != k ||
            part.end - part.begin != rows * k || part.begin % k != 0) {
            throw artifact::ArtifactError(
                name + ": a row-scaled FP8 expert's rows do not tile its stored region");
        }
        const std::uint64_t object_offset = reader.directory().tensor(part.object).offset;
        const std::uint64_t code_plane    = geometry.shape[0] * geometry.shape[1];
        const std::uint64_t scale_offset  = (code_plane + 255) / 256 * 256;
        const auto codes = reader.segments(object_offset + part.begin, part.end - part.begin);
        if (codes.empty() || codes.size() > 2) {
            throw artifact::ArtifactError(
                name + ": a disk-resident expert's codes span more than two files");
        }
        const auto scales =
            reader.segments(object_offset + scale_offset + part.begin / k * 2, rows * 2);
        if (scales.empty() || scales.size() > 2) {
            throw artifact::ArtifactError(
                name + ": a disk-resident expert's scales span more than two files");
        }
        ExpertLocation out{.runs      = {},
                           .bytes     = part.end - part.begin,
                           .format    = geometry.format,
                           .row_bytes = static_cast<std::int64_t>(k),
                           .rows      = static_cast<std::int32_t>(rows)};
        for (std::size_t i = 0; i < codes.size(); ++i) {
            out.runs[i] = {codes[i].file_index, codes[i].file_offset, codes[i].bytes};
        }
        out.scale_bytes = rows * 2;
        for (std::size_t i = 0; i < scales.size(); ++i) {
            out.scale_runs[i] = {scales[i].file_index, scales[i].file_offset, scales[i].bytes};
        }
        return out;
    }
    if (is_stq(geometry.format)) {
        // The tiles and, from the next multiple of 256 bytes on, the rows' BF16 norms.
        if (geometry.layout != QuantLayout::TrellisTiles || geometry.shape.size() != 2 ||
            geometry.shape[0] != rows || geometry.shape[1] != k || part.begin != 0 ||
            part.end != rows * k) {
            throw artifact::ArtifactError(name + ": an STQ expert's matrix is one whole object");
        }
        const std::uint64_t row_bytes = k * std::uint64_t(stq_rate(geometry.format)) / 128;
        const std::uint64_t norms     = (rows * row_bytes + 255) / 256 * 256;
        const std::uint64_t logical   = reader.directory().tensor(part.object).offset;
        const auto segments           = reader.segments(logical, norms + rows * 2);
        if (segments.empty() || segments.size() > 2) {
            throw artifact::ArtifactError(name + ": a disk-resident expert spans more than two files");
        }
        ExpertLocation out{.runs      = {},
                           .bytes     = norms + rows * 2,
                           .format    = geometry.format,
                           .row_bytes = static_cast<std::int64_t>(row_bytes),
                           .rows      = static_cast<std::int32_t>(rows),
                           .norms     = norms};
        for (std::size_t i = 0; i < segments.size(); ++i) {
            out.runs[i] = {segments[i].file_index, segments[i].file_offset, segments[i].bytes};
        }
        return out;
    }
    if (!is_gguf(geometry.format) || geometry.shape.size() != 2 || geometry.shape[1] != k ||
        part.end - part.begin != rows * k || part.begin % k != 0) {
        throw artifact::ArtifactError(name + ": disk-resident experts must be GGUF block rows");
    }
    const auto block              = gguf_block_shape(geometry.format);
    const std::uint64_t row_bytes = k / block.elements * block.bytes;
    const std::uint64_t logical =
        reader.directory().tensor(part.object).offset + part.begin / k * row_bytes;
    const auto segments = reader.segments(logical, rows * row_bytes);
    if (segments.empty() || segments.size() > 2) {
        throw artifact::ArtifactError(name + ": a disk-resident expert spans more than two files");
    }
    ExpertLocation out{.runs      = {},
                       .bytes     = rows * row_bytes,
                       .format    = geometry.format,
                       .row_bytes = static_cast<std::int64_t>(row_bytes),
                       .rows      = static_cast<std::int32_t>(rows)};
    for (std::size_t i = 0; i < segments.size(); ++i) {
        out.runs[i] = {segments[i].file_index, segments[i].file_offset, segments[i].bytes};
    }
    return out;
}

// Zero bytes after each down bank, and after each latent gate and up bank; see bind_moe. A
// 512-value NVFP4 activation step reads at most 448 values (252 bytes) past a row.
constexpr std::uint64_t kExpertTail = 256;

// Whether two parameters are stored in one object.
bool one_object(const artifact::Reader& reader, const std::string& a, const std::string& b) {
    const auto& bindings = reader.directory().bindings;
    const auto first = bindings.find(a), second = bindings.find(b);
    if (first == bindings.end() || second == bindings.end()) {
        throw artifact::ArtifactError("missing logical parameter " +
                                      (first == bindings.end() ? a : b));
    }
    return !first->second.parts.empty() && !second->second.parts.empty() &&
           first->second.parts.front().object.index == second->second.parts.front().object.index;
}

// Expert parallelism: rank r's experts [ends[r], ends[r + 1]) of one MoE layer as one device
// selection per stored bank (a [gate; up] bank, or a gate and an up bank, and a down bank), each
// expert's projections views into it. Fills every expert's gate, up and down.
void bind_expert_shares(Bindings& b, const TextConfig& c, const std::string& m,
                        const std::string& input, std::span<const std::uint64_t> ends,
                        MoeWeights& out) {
    const std::uint64_t h = c.hidden_size, w = c.moe_intermediate_size;
    out.gate.resize(c.num_experts);
    out.up.resize(c.num_experts);
    out.down.resize(c.num_experts);
    const auto expert = [&](std::uint64_t e) { return m + "experts/" + std::to_string(e) + "/"; };
    const bool joint  = one_object(b.binder.reader(), expert(0) + "gate", expert(0) + "up");
    for (std::size_t rank = 0; rank + 1 < ends.size(); ++rank) {
        std::vector<Bindings::JointPart> gate_up, gates, ups, downs;
        for (std::uint64_t e = ends[rank]; e < ends[rank + 1]; ++e) {
            const std::string x = expert(e);
            Bindings::JointPart gate{x + "gate", {w, h}, {input}};
            Bindings::JointPart up{x + "up", {w, h}, {input}};
            if (joint) {
                gate_up.push_back(std::move(gate));
                gate_up.push_back(std::move(up));
            } else {
                gates.push_back(std::move(gate));
                ups.push_back(std::move(up));
            }
            downs.push_back({x + "down", {h, w}, {x + "product"}});
        }
        if (joint) {
            const auto ids = b.joint_piece(gate_up, rank);
            for (std::size_t i = 0; i < ids.size() / 2; ++i) {
                out.gate[ends[rank] + i] = ids[2 * i];
                out.up[ends[rank] + i]   = ids[2 * i + 1];
            }
        } else {
            const auto gate_ids = b.joint_piece(gates, rank);
            const auto up_ids   = b.joint_piece(ups, rank);
            std::copy(gate_ids.begin(), gate_ids.end(), out.gate.begin() + ends[rank]);
            std::copy(up_ids.begin(), up_ids.end(), out.up.begin() + ends[rank]);
        }
        const auto down_ids = b.joint_piece(downs, rank);
        std::copy(down_ids.begin(), down_ids.end(), out.down.begin() + ends[rank]);
    }
}

// A latent MoE layer's expert group labels (moe/latent/labels), read before anything is bound:
// under tensor parallelism each expert goes to the rank that holds its group.
std::vector<std::int32_t> read_labels(const artifact::Reader& reader, const std::string& name,
                                      std::uint32_t experts, std::uint32_t groups) {
    const auto& bindings = reader.directory().bindings;
    const auto found     = bindings.find(name);
    if (found == bindings.end() || found->second.parts.size() != 1) {
        throw artifact::ArtifactError(name + ": the labels must be one stored region");
    }
    const auto& part = found->second.parts.front();
    if (reader.geometry(part.object).format != QType::INT32 || part.end - part.begin != experts) {
        throw artifact::ArtifactError(name + ": the labels must be one int32 per expert");
    }
    const auto bytes = reader.read_range(
        reader.directory().tensor(part.object).offset + part.begin * 4, std::uint64_t(experts) * 4);
    std::vector<std::int32_t> out(experts);
    std::memcpy(out.data(), bytes.data(), out.size() * 4);
    for (const std::int32_t label : out) {
        if (label < 0 || std::uint32_t(label) >= groups) {
            throw artifact::ArtifactError(name + ": a label names no group");
        }
    }
    return out;
}

// Tensor parallelism over a latent MoE layer: the ends of each rank's run of whole groups, from 0
// to `groups`. Each cut falls where the experts the labels assign to the groups before it come
// nearest the split's share of them, every rank keeping at least one group: the groups differ in
// size (8 to 200 experts in Edge0's layers), so an even count of groups would give one rank three
// quarters of a layer's experts. Every cut gives the same sums (each group's part is exact).
std::vector<std::uint32_t> latent_group_ends(std::span<const std::int32_t> labels,
                                             std::uint32_t groups, std::span<const double> split) {
    const std::size_t ranks = split.size();
    if (ranks == 0 || ranks > groups) {
        throw std::invalid_argument("tensor parallelism over a latent MoE takes at most one device "
                                    "per expert group");
    }
    std::vector<std::uint64_t> before(groups + 1, 0);
    for (const std::int32_t label : labels) { ++before[std::size_t(label) + 1]; }
    for (std::uint32_t g = 0; g < groups; ++g) { before[g + 1] += before[g]; }
    const double total = std::accumulate(split.begin(), split.end(), 0.0);
    std::vector<std::uint32_t> ends{0};
    double share = 0;
    for (std::size_t r = 0; r + 1 < ranks; ++r) {
        share += split[r];
        const double target       = double(labels.size()) * share / total;
        const std::uint32_t low   = ends.back() + 1;
        const std::uint32_t high  = groups - std::uint32_t(ranks - 1 - r);
        std::uint32_t best        = low;
        for (std::uint32_t at = low + 1; at <= high; ++at) {
            if (std::abs(double(before[at]) - target) < std::abs(double(before[best]) - target)) {
                best = at;
            }
        }
        ends.push_back(best);
    }
    ends.push_back(groups);
    return ends;
}

// The rank ends of layer `p`'s groups under tensor parallelism with `split` (latent_group_ends).
std::vector<std::uint32_t> latent_ends(Bindings& b, const TextConfig& c, const std::string& p,
                                       std::span<const double> split) {
    const auto labels = read_labels(b.binder.reader(), p + "moe/latent/labels", c.num_experts,
                                    c.latent_moe->groups);
    return latent_group_ends(labels, c.latent_moe->groups, split);
}

// Tensor parallelism over a latent MoE: rank `rank`'s groups [begin, end) of layer `p`, their
// encoder and decoder rows, and replicas of the labels and multipliers.
LatentWeights bind_latent_share(Bindings& b, const TextConfig& c, const std::string& p,
                                std::uint32_t begin, std::uint32_t end, std::size_t rank) {
    const auto& latent        = *c.latent_moe;
    const std::uint64_t h     = c.hidden_size, width = latent.width, groups = latent.groups;
    const std::string m       = p + "moe/";
    const auto whole          = [&](const std::string& name, const Shape& shape, QType format) {
        return rank == 0 ? b.direct(name, shape, format)
                         : replica(b, name, shape, {}, format, rank);
    };
    LatentWeights out;
    out.group_begin = begin;
    out.group_end   = end;
    out.encode = b.piece(m + "latent/encode", {groups * width, h}, {p + "ffn_input"}, {}, rank,
                         row_piece(scaled(begin, end, width)));
    out.decode = b.piece(m + "latent/decode", {groups * h, width}, {m + "latent/sum"}, {}, rank,
                         row_piece(scaled(begin, end, h)));
    out.labels = whole(m + "latent/labels", {c.num_experts}, QType::INT32);
    if (latent.expert_scales) {
        out.expert_scales = whole(m + "latent/expert_scales", {c.num_experts, 3}, QType::FP32);
    }
    if (latent.column_scale) {
        out.column_scale = whole(m + "latent/column_scale", {width}, QType::FP32);
    }
    return out;
}

// Tensor parallelism over a latent MoE: every expert of layer `p` on the rank that holds its group
// (`ends`, latent_group_ends), with the zeros the expert matrix kernel reads past each down.
void bind_latent_experts(Bindings& b, const TextConfig& c, const std::string& p,
                         std::span<const std::uint32_t> ends, MoeWeights& out) {
    const std::uint64_t width = c.latent_moe->width, w = c.moe_intermediate_size;
    const std::string m       = p + "moe/";
    const auto labels         = read_labels(b.binder.reader(), m + "latent/labels", c.num_experts,
                                            c.latent_moe->groups);
    out.gate.resize(c.num_experts);
    out.up.resize(c.num_experts);
    out.down.resize(c.num_experts);
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        const auto after    = std::upper_bound(ends.begin(), ends.end(), std::uint32_t(labels[e]));
        const auto rank     = static_cast<std::size_t>(after - ends.begin()) - 1;
        const std::string x = m + "experts/" + std::to_string(e) + "/";
        out.gate[e] = b.piece(x + "gate", {w, width}, {m + "latent/input"}, {}, rank,
                              row_piece({0, w}));
        out.up[e]   = b.piece(x + "up", {w, width}, {m + "latent/input"}, {}, rank, row_piece({0, w}));
        out.down[e] = b.piece(x + "down", {width, w}, {x + "product"}, {}, rank,
                              row_piece({0, width}));
        // An NVFP4 activation's 512-value steps read past a gate or up row of `width` values too.
        for (const WeightId id : {out.gate[e], out.up[e], out.down[e]}) {
            for (const auto& part : b.at(id).reference.binding.parts) {
                if (is_gguf(b.binder.geometry(part.object).format)) {
                    b.binder.device_tail(part.object, kExpertTail);
                }
            }
        }
    }
}

// `split` divides the routed experts over the ranks (expert parallelism; device residency only),
// a latent MoE's by whole groups (latent_group_ends).
bool fp8_text_experts(const artifact::Reader& reader) {
    const auto& bindings = reader.directory().bindings;
    const auto gate = bindings.find("text/layers/0/moe/experts/0/gate");
    return gate != bindings.end() && !gate->second.parts.empty() &&
           reader.geometry(gate->second.parts.front().object).format == QType::FP8_E4M3FN_ROW_BF16;
}

// Whether the block at `prefix` has the routed experts of an OrbitQuant calibration.
bool stq_experts(const artifact::Reader& reader, const std::string& prefix) {
    const auto found = reader.directory().bindings.find(prefix + "experts/0/gate_up");
    return found != reader.directory().bindings.end() && !found->second.parts.empty() &&
           is_stq(reader.geometry(found->second.parts.front().object).format);
}

// Those experts: experts/E/gate_up, one STQ matrix of the gate rows and then the up rows, and
// experts/E/down. The Uses of expert 0 name the bases of every expert's inputs.
void bind_stq_experts(Bindings& b, const TextConfig& c, const std::string& m,
                      const std::string& input, ExpertResidency residency, MoeWeights& out) {
    const std::uint64_t h = c.hidden_size, w = c.moe_intermediate_size;
    const std::string first = m + "experts/0/";
    if (c.latent_moe || c.expert_output_scales) {
        throw artifact::ArtifactError(first + "gate_up: STQ experts read the hidden width in their "
                                              "own basis and take no multipliers");
    }
    out.input_basis  = b.input_basis(first + "gate_up", input, h);
    out.middle_basis = b.input_basis(first + "down", first + "product", w);
    if (!out.input_basis || !out.middle_basis) {
        throw artifact::ArtifactError(first + "gate_up: STQ experts need the RPBH tables of their "
                                              "inputs in the Uses of expert 0");
    }
    const auto storage = residency == ExpertResidency::Host ? artifact::Residency::PinnedOrFiles
                                                            : artifact::Residency::Device;
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        const std::string x = m + "experts/" + std::to_string(e) + "/";
        if (residency != ExpertResidency::Device) {
            const auto& reader = b.binder.reader();
            out.located_gate.push_back(locate(reader, x + "gate_up", 2 * w, h));
            // The gate's place without bytes: the up bank has none.
            ExpertLocation& up = out.located_up.emplace_back(out.located_gate.back());
            up.runs            = {};
            up.bytes           = 0;
            out.located_down.push_back(locate(reader, x + "down", h, w));
        }
        if (residency == ExpertResidency::Disk) { continue; }
        out.gate.push_back(b.parameter(x + "gate_up", {2 * w, h}, {}, {}, storage));
        out.up.push_back(out.gate.back());
        out.down.push_back(b.parameter(x + "down", {h, w}, {}, {}, storage));
    }
}

[[noreturn]] void throw_undivided() {
    throw std::invalid_argument(
        "this artifact's matrices are ternary or stored in a rotated basis: it "
        "cannot be divided over devices");
}

MoeWeights bind_moe(Bindings& b, const TextConfig& c, const std::string& p,
                    ExpertResidency residency, std::span<const double> split = {},
                    bool stream_fp8 = false) {
    const std::uint64_t h = c.hidden_size, w = c.moe_intermediate_size;
    const std::string m = p + "moe/", input = p + "ffn_input";
    MoeWeights out;
    out.router       = b.parameter(m + "router", {c.num_experts, h}, {input});
    out.shared_score = b.parameter(m + "shared_score", {1, h}, {input});
    if (c.expert_output_scales) {
        out.expert_scales = b.direct(m + "expert_scales", {c.num_experts, 3}, QType::FP32);
    }
    // A latent MoE's experts read and write its latent width: gate and up [w, width] from the
    // group's encoded input, down [width, w] into the group's sum.
    std::uint64_t k = h;
    std::string expert_input = input;
    if (c.latent_moe && !split.empty()) {
        const auto ends = latent_ends(b, c, p, split);
        out.latent      = bind_latent_share(b, c, p, ends[0], ends[1], 0);
        bind_latent_experts(b, c, p, ends, out);
    } else if (c.latent_moe) {
        const auto& latent = *c.latent_moe;
        const std::uint64_t width = latent.width, groups = latent.groups;
        LatentWeights l;
        l.encode = b.parameter(m + "latent/encode", {groups * width, h}, {input});
        l.decode = b.parameter(m + "latent/decode", {groups * h, width}, {m + "latent/sum"});
        l.labels = b.direct(m + "latent/labels", {c.num_experts}, QType::INT32);
        if (latent.expert_scales) {
            l.expert_scales = b.direct(m + "latent/expert_scales", {c.num_experts, 3}, QType::FP32);
        }
        if (latent.column_scale) {
            l.column_scale = b.direct(m + "latent/column_scale", {width}, QType::FP32);
        }
        out.latent   = l;
        k            = width;
        expert_input = m + "latent/input";
    }
    if (!split.empty() && stq_experts(b.binder.reader(), m)) { throw_undivided(); }
    if (!split.empty() && !c.latent_moe) {
        bind_expert_shares(b, c, m, input, expert_ends(c.num_experts, split), out);
    }
    const bool stq = stq_experts(b.binder.reader(), m);
    if (stq) { bind_stq_experts(b, c, m, input, residency, out); }
    for (std::uint32_t e = 0; e < c.num_experts && split.empty() && !stq; ++e) {
        const std::string x = m + "experts/" + std::to_string(e) + "/";
        if (residency == ExpertResidency::Disk) {
            const auto& reader = b.binder.reader();
            out.located_gate.push_back(locate(reader, x + "gate", w, k));
            out.located_up.push_back(locate(reader, x + "up", w, k));
            out.located_down.push_back(locate(reader, x + "down", k, w));
            continue;
        }
        const auto storage = [&](const char* role) {
            if (residency != ExpertResidency::Host) { return artifact::Residency::Device; }
            const auto& reader = b.binder.reader();
            const auto found = reader.directory().bindings.find(x + role);
            if (found == reader.directory().bindings.end()) {
                throw artifact::ArtifactError("missing logical parameter " + x + role);
            }
            const auto& parts = found->second.parts;
            const bool blocks = std::all_of(parts.begin(), parts.end(), [&](const auto& part) {
                return is_gguf(reader.geometry(part.object).format);
            });
            if (blocks || stream_fp8) { return artifact::Residency::PinnedOrFiles; }
            // Native banks are registered independently, so each layer's objects stay within
            // one registration. Windows keeps pageable banks and uses bounded copy staging.
#if defined(__linux__)
            return artifact::Residency::Registered;
#else
            return artifact::Residency::Host;
#endif
        };
        out.gate.push_back(b.parameter(x + "gate", {w, k}, {expert_input}, {}, storage("gate")));
        out.up.push_back(b.parameter(x + "up", {w, k}, {expert_input}, {}, storage("up")));
        out.down.push_back(b.parameter(x + "down", {k, w}, {x + "product"}, {}, storage("down")));
        // Host GGUF experts the pinned block may not hold are read where they lie in the files.
        if (storage("gate") == artifact::Residency::PinnedOrFiles) {
            const auto& reader = b.binder.reader();
            out.located_gate.push_back(locate(reader, x + "gate", w, k));
            out.located_up.push_back(locate(reader, x + "up", w, k));
            out.located_down.push_back(locate(reader, x + "down", k, w));
        }
    }
    // Under expert parallelism each rank binds its run of the shared expert (bind_shared_run).
    std::vector<WeightId> downs;
    if (split.empty()) {
        const std::uint64_t s = c.shared_expert_intermediate_size;
        out.shared_gate       = b.parameter(m + "shared/gate", {s, h}, {input});
        out.shared_up         = b.parameter(m + "shared/up", {s, h}, {input});
        out.shared_down       = b.parameter(m + "shared/down", {h, s}, {m + "shared/product"});
        downs.push_back(out.shared_down);
    }
    // The expert matrix kernel reads a down row's 640 values in three 256-value steps, past the end
    // of each bank's last row: zeros follow every down bank in device memory. With NVFP4
    // activations it reads a latent gate or up row of 1792 or 1280 values in 512-value steps.
    if (residency == ExpertResidency::Device) {
        downs.insert(downs.end(), out.down.begin(), out.down.end());
        if (c.latent_moe) {
            downs.insert(downs.end(), out.gate.begin(), out.gate.end());
            downs.insert(downs.end(), out.up.begin(), out.up.end());
        }
    }
    for (const WeightId id : downs) {
        for (const auto& part : b.at(id).reference.binding.parts) {
            if (is_gguf(b.binder.geometry(part.object).format)) {
                b.binder.device_tail(part.object, kExpertTail);
            }
        }
    }
    return out;
}

// Tensor parallelism: rank `rank`'s run of layer `p`'s shared expert (TensorShare): those rows of
// its gate and up, those values of every down row, and the zeros the expert matrix kernel reads
// past the down piece's last row.
void bind_shared_run(Bindings& b, const TextConfig& c, const std::string& p,
                     const TensorShare& share, std::size_t rank, MoeWeights& out) {
    const std::uint64_t h = c.hidden_size, s = c.shared_expert_intermediate_size;
    const std::string m = p + "moe/", input = p + "ffn_input";
    if (c.expert_output_scales && rank != 0) {
        out.expert_scales =
            replica(b, m + "expert_scales", {c.num_experts, 3}, {}, QType::FP32, rank);
    }
    const Range run{share.shared_begin, share.shared_end};
    out.shared_gate = b.piece(m + "shared/gate", {s, h}, {input}, {}, rank, row_piece(run));
    out.shared_up   = b.piece(m + "shared/up", {s, h}, {input}, {}, rank, row_piece(run));
    out.shared_down =
        b.piece(m + "shared/down", {h, s}, {m + "shared/product"}, {}, rank, column_piece({run}));
    for (const auto& part : b.at(out.shared_down).reference.binding.parts) {
        if (is_gguf(b.binder.geometry(part.object).format)) {
            b.binder.device_tail(part.object, kExpertTail);
        }
    }
}

// A loop adapter fits the model it was trained on: an overlay made for another stack width, or
// one whose router updates score all 512 experts on an expert-pruned build, binds none of its
// matrices there.
void check_loop_geometry(const artifact::Binder& binder, const TextConfig& c) {
    const LoopConfig& loop = *c.loop;
    const auto& bindings   = binder.reader().directory().bindings;
    const auto elements    = [&](const std::string& name) -> std::uint64_t {
        const auto found = bindings.find("loop/" + name);
        return found == bindings.end() ? 0 : found->second.elements;
    };
    const std::uint64_t width = std::uint64_t(c.hc_count) * c.hidden_size;
    if (const std::uint64_t stored = elements("entry/state_norm"); stored != width) {
        throw artifact::ArtifactError("the loop adapter's hyper-connection stack is " +
                                      std::to_string(stored) + " values wide; this model's is " +
                                      std::to_string(width));
    }
    for (std::uint32_t layer = loop.core_begin; layer < loop.coda_end; ++layer) {
        const std::uint64_t rank = loop.core(layer) ? loop.router_rank : loop.coda_router_rank;
        const std::uint64_t up =
            elements("layers/" + std::to_string(layer) + "/moe/router_lora/up");
        if (rank == 0 || up == 0 || up == rank * c.num_experts) { continue; }
        throw artifact::ArtifactError(
            "the loop adapter's router updates score " + std::to_string(up / rank) +
            " experts a layer; this model routes " + std::to_string(c.num_experts) +
            " (an adapter trained on the full model does not fit an expert-pruned build)");
    }
}

// The loop adapter's parameters under loop/ (tools/convert/loop_adapter.py), every update the
// artifact stores. With a tensor-parallel `share`, rank `rank`'s copy: each update's rows of the
// outputs the rank projects (its Gated DeltaNet heads' q/k/v, z, a and b rows, its query, gate,
// key and value rows, its run of the shared expert's gate and up) and its columns of the inputs
// the rank holds (the output projections' and the shared expert's down), every other parameter
// whole. A rank without KV heads binds no attention updates.
LoopWeights bind_loop(Bindings& b, const TextConfig& c, std::size_t rank = 0,
                      const TensorShare* share = nullptr) {
    check_loop_geometry(b.binder, c);
    const LoopConfig& loop = *c.loop;
    const std::uint64_t h = c.hidden_size, slots = loop.gate_slots;
    const std::uint64_t width = std::uint64_t(c.hc_count) * h;
    const std::uint64_t kd    = std::uint64_t(c.linear_num_key_heads) * c.linear_key_head_dim;
    const std::uint64_t vd    = std::uint64_t(c.linear_num_value_heads) * c.linear_value_head_dim;
    const std::uint64_t nv    = c.linear_num_value_heads;
    const std::uint64_t q     = std::uint64_t(c.num_attention_heads) * c.head_dim;
    const std::uint64_t kv    = std::uint64_t(c.num_key_value_heads) * c.head_dim;
    const std::uint64_t s     = c.shared_expert_intermediate_size;
    const auto fp32 = [&](const std::string& name, const Shape& shape) {
        if (rank == 0) { return b.direct("loop/" + name, shape, QType::FP32); }
        return replica(b, "loop/" + name, shape, {}, QType::FP32, rank);
    };
    // The rows (an up matrix) or columns (a down matrix) of a share; empty: the whole parameter.
    const auto piece = [&](const std::string& name, const Shape& shape, Piece::Cut cut,
                           std::vector<Range> ranges) {
        if (share == nullptr || ranges.empty()) { return fp32(name, shape); }
        return b.piece("loop/" + name, shape, {}, QType::FP32, rank, Piece{cut, std::move(ranges)});
    };
    // Each role's rows of its up and columns of its down under `share`.
    const auto share_ranges =
        [&](LoopLoraRole role) -> std::pair<std::vector<Range>, std::vector<Range>> {
        if (share == nullptr) { return {}; }
        const std::uint64_t ratio = nv / c.linear_num_key_heads;
        const std::uint64_t group = c.num_attention_heads / c.num_key_value_heads;
        const Range key   = scaled(share->key_head_begin, share->key_head_end, c.linear_key_head_dim);
        const Range heads = scaled(share->key_head_begin, share->key_head_end, ratio);
        const Range value = scaled(heads.first, heads.second, c.linear_value_head_dim);
        const Range query =
            scaled(share->kv_head_begin * group, share->kv_head_end * group, c.head_dim);
        const Range kv_rows = scaled(share->kv_head_begin, share->kv_head_end, c.head_dim);
        const Range run{share->shared_begin, share->shared_end};
        switch (role) {
        case LoopLoraRole::GdnQkv:
            return {{key, shifted(key, kd), shifted(value, 2 * kd)}, {}};
        case LoopLoraRole::GdnZ: return {{value}, {}};
        case LoopLoraRole::GdnA:
        case LoopLoraRole::GdnB: return {{heads}, {}};
        case LoopLoraRole::GdnOutput: return {{}, {value}};
        case LoopLoraRole::Query: return {{query}, {}};
        case LoopLoraRole::Key:
        case LoopLoraRole::Value: return {{kv_rows}, {}};
        case LoopLoraRole::AttentionOutput: return {{}, {query}};
        case LoopLoraRole::Router: return {}; // every rank routes every token
        case LoopLoraRole::SharedGate:
        case LoopLoraRole::SharedUp: return {{run}, {}};
        case LoopLoraRole::SharedDown: return {{}, {run}};
        }
        return {};
    };
    const auto gate = [&](const std::string& name, std::uint64_t columns) {
        return qwen3_5::LoopGateWeights{fp32(name, {columns}), fp32(name + "_pass", {slots, columns}),
                                        fp32(name + "_remaining", {slots, columns})};
    };
    LoopWeights out;
    out.state_norm  = fp32("entry/state_norm", {width});
    out.anchor_norm = fp32("entry/anchor_norm", {width});
    out.down        = fp32("entry/down", {loop.entry_rank, 2 * width});
    out.up          = fp32("entry/up", {width, loop.entry_rank});
    out.state_gate  = gate("entry/state_gate", width);
    out.mix_gate    = gate("entry/mix_gate", width);
    // Each role's name, inputs and outputs.
    const auto role_of = [&](LoopLoraRole role) -> std::tuple<const char*, std::uint64_t,
                                                              std::uint64_t> {
        switch (role) {
        case LoopLoraRole::GdnQkv: return {"gdn/qkv_lora/", h, 2 * kd + vd};
        case LoopLoraRole::GdnZ: return {"gdn/z_lora/", h, vd};
        case LoopLoraRole::GdnA: return {"gdn/a_lora/", h, nv};
        case LoopLoraRole::GdnB: return {"gdn/b_lora/", h, nv};
        case LoopLoraRole::GdnOutput: return {"gdn/output_lora/", vd, h};
        case LoopLoraRole::Query: return {"attention/query_lora/", h, q};
        case LoopLoraRole::Key: return {"attention/key_lora/", h, kv};
        case LoopLoraRole::Value: return {"attention/value_lora/", h, kv};
        case LoopLoraRole::AttentionOutput: return {"attention/output_lora/", q, h};
        case LoopLoraRole::Router: return {"moe/router_lora/", h, c.num_experts};
        case LoopLoraRole::SharedGate: return {"moe/shared/gate_lora/", h, s};
        case LoopLoraRole::SharedUp: return {"moe/shared/up_lora/", h, s};
        case LoopLoraRole::SharedDown: return {"moe/shared/down_lora/", s, h};
        }
        return {"", 0, 0};
    };
    constexpr std::array kGdnRoles{LoopLoraRole::GdnQkv, LoopLoraRole::GdnZ, LoopLoraRole::GdnA,
                                   LoopLoraRole::GdnB, LoopLoraRole::GdnOutput};
    constexpr std::array kAttentionRoles{LoopLoraRole::Query, LoopLoraRole::Key,
                                         LoopLoraRole::Value, LoopLoraRole::AttentionOutput};
    constexpr std::array kMoeRoles{LoopLoraRole::Router, LoopLoraRole::SharedGate,
                                   LoopLoraRole::SharedUp, LoopLoraRole::SharedDown};
    const bool attends = share == nullptr || share->kv_head_end > share->kv_head_begin;
    const bool shares_expert = share == nullptr || share->shared_end > share->shared_begin;
    for (std::uint32_t layer = loop.core_begin; layer < loop.coda_end; ++layer) {
        const bool core         = loop.core(layer);
        const std::string p     = "layers/" + std::to_string(layer) + "/";
        LoopLayerWeights& entry = out.layers.emplace_back();
        if (core && std::binary_search(loop.mixer_layers.begin(), loop.mixer_layers.end(), layer)) {
            entry.mixer = qwen3_5::LoopMixerWeights{
                fp32(p + "mixer/norm", {width}), fp32(p + "mixer/down", {loop.mixer_rank, width}),
                fp32(p + "mixer/up", {width, loop.mixer_rank}), gate(p + "mixer/kappa", width),
                gate(p + "mixer/gamma", width)};
        }
        std::vector<LoopLoraRole> roles(kMoeRoles.begin(), kMoeRoles.end());
        if (c.layer_types[layer] == MixerKind::GatedDeltaNet) {
            roles.insert(roles.end(), kGdnRoles.begin(), kGdnRoles.end());
        } else if (attends) {
            roles.insert(roles.end(), kAttentionRoles.begin(), kAttentionRoles.end());
        }
        for (const LoopLoraRole role : roles) {
            const bool router = role == LoopLoraRole::Router;
            if (!shares_expert && !router &&
                (role == LoopLoraRole::SharedGate || role == LoopLoraRole::SharedUp ||
                 role == LoopLoraRole::SharedDown)) {
                continue;
            }
            const std::uint64_t r = core   ? (router ? loop.router_rank : loop.lora_rank)
                                    : router ? loop.coda_router_rank
                                             : loop.coda_lora_rank;
            const auto [label, inputs, outputs] = role_of(role);
            const std::string name              = p + label;
            if (r == 0 || !b.binder.contains("loop/" + name + "down")) { continue; }
            const auto [up_rows, down_columns] = share_ranges(role);
            qwen3_5::LoopLoraWeights lora;
            lora.down = piece(name + "down", {r, inputs}, Piece::Cut::Columns, down_columns);
            if (role == LoopLoraRole::Query) {
                lora.up      = piece(name + "up_query", {outputs, r}, Piece::Cut::Rows, up_rows);
                lora.up_gate = piece(name + "up_gate", {outputs, r}, Piece::Cut::Rows, up_rows);
            } else {
                lora.up = piece(name + "up", {outputs, r}, Piece::Cut::Rows, up_rows);
            }
            if (core && b.binder.contains("loop/" + name + "pass_gate")) {
                lora.pass_gate      = fp32(name + "pass_gate", {slots, r});
                lora.remaining_gate = fp32(name + "remaining_gate", {slots, r});
            }
            entry.lora[static_cast<std::size_t>(role)] = lora;
        }
    }
    return out;
}

// Every loop adapter parameter of stored layer `layer`: its mixer and updates, and the entry's at
// the core's first layer; they move with the layer to its stage.
std::vector<WeightId> loop_layer_weights(const LoopWeights& weights, const LoopConfig& loop,
                                         std::uint32_t layer) {
    std::vector<WeightId> out;
    const auto gate = [&](const qwen3_5::LoopGateWeights& g) {
        out.insert(out.end(), {g.base, g.pass, g.remaining});
    };
    if (layer == loop.core_begin) {
        out.insert(out.end(), {weights.state_norm, weights.anchor_norm, weights.down, weights.up});
        gate(weights.state_gate);
        gate(weights.mix_gate);
    }
    if (layer < loop.core_begin || layer >= loop.coda_end) { return out; }
    const LoopLayerWeights& entry = weights.layers.at(layer - loop.core_begin);
    if (entry.mixer) {
        out.insert(out.end(), {entry.mixer->norm, entry.mixer->down, entry.mixer->up});
        gate(entry.mixer->kappa);
        gate(entry.mixer->gamma);
    }
    const WeightId none{};
    for (const auto& lora : entry.lora) {
        if (!lora) { continue; }
        for (const WeightId id :
             {lora->down, lora->up, lora->up_gate, lora->pass_gate, lora->remaining_gate}) {
            if (!(id == none)) { out.push_back(id); }
        }
    }
    return out;
}

PleWeights bind_ple(Bindings& b, const TextConfig& c, const std::string& p) {
    const std::uint64_t width = std::uint64_t(c.hc_count) * c.hidden_size;
    const std::string q = p + "ple/", input = p + "ple/embedding";
    PleWeights out;
    out.key         = b.parameter(q + "key", {width, c.ple_embed_dim}, {input});
    out.value       = b.parameter(q + "value", {c.hidden_size, c.ple_embed_dim}, {input});
    out.norm_key    = b.direct(q + "norm_key", {width}, scalar_format(c));
    out.norm_query  = b.direct(q + "norm_query", {width}, scalar_format(c));
    out.norm_conv   = b.direct(q + "norm_conv", {width}, scalar_format(c));
    out.convolution =
        b.direct(q + "convolution", {width, c.ple_conv_kernel_size}, scalar_format(c));
    return out;
}

MtpWeights bind_mtp(Bindings& b, const TextConfig& c, const MtpConfig& mtp,
                    ExpertResidency residency, std::span<const double> split) {
    const std::uint64_t h = c.hidden_size, width = std::uint64_t(c.hc_count) * h;
    MtpWeights out;
    out.embedding_norm  = b.direct("mtp/embedding_norm", {h}, scalar_format(c));
    out.hidden_norm     = b.direct("mtp/hidden_norm", {width}, scalar_format(c));
    out.fc_embedding    = b.parameter("mtp/fc_embedding", {h, h}, {"mtp/embedding_normalized"});
    out.fc_hidden       = b.parameter("mtp/fc_hidden", {h, h}, {"mtp/hidden_normalized"});
    const std::string p = "mtp/layer/";
    out.layer.attn_hc   = bind_hc(b, c, p + "attn_hc/", true);
    out.layer.mlp_hc    = bind_hc(b, c, p + "mlp_hc/", true);
    out.layer.mixer     = bind_attention(b, c, p);
    if (c.dense()) {
        out.layer.dense = bind_dense(b, c, p, mtp.intermediate_size);
        out.final_mixer = bind_hc(b, c, "mtp/final_mixer/", false);
        return out;
    }
    TextConfig experts  = c;
    experts.num_experts = mtp.num_experts;
    // The MTP block keeps the base model's experts.
    experts.latent_moe.reset();
    experts.expert_output_scales = false;
    // Keep the draft layer resident for streamed FP8 text experts. GGUF draft
    // experts beside GGUF text use their own pool, as before. Native draft experts
    // beside GGUF text (UD-Q8_K_XL) always stay on the device.
    const auto& reader  = b.binder.reader();
    const auto in_blocks = [&](const std::string& name) {
        const auto found = reader.directory().bindings.find(name);
        if (found == reader.directory().bindings.end()) { return false; }
        const auto& parts = found->second.parts;
        return std::all_of(parts.begin(), parts.end(), [&](const auto& part) {
            return is_gguf(reader.geometry(part.object).format);
        });
    };
    if (residency == ExpertResidency::Disk && fp8_text_experts(reader)) {
        residency = ExpertResidency::Device;
    }
    if (residency != ExpertResidency::Device && in_blocks("text/layers/0/moe/experts/0/gate") &&
        !in_blocks(p + "moe/experts/0/gate")) {
        residency = ExpertResidency::Device;
    }
    out.layer.moe       = bind_moe(b, experts, p, residency, split);
    out.final_mixer     = bind_hc(b, c, "mtp/final_mixer/", false);
    return out;
}

// The artifact's indexed proposal head over the public tokens, for the drafts of the MTP block or
// the DFlash2 drafter, whose final hidden (`input`) it reads: its own stored matrix, or with
// `head` (LoadOptions::proposal_head_rows) the text head's rows its token IDs name.
ProposalWeights bind_proposal(Bindings& b, const TextConfig& c, std::uint32_t public_tokens,
                              const std::string& input, std::optional<WeightId> head) {
    const auto& proposal = b.binder.reader().directory().component("text").proposal;
    if (!proposal) {
        throw artifact::ArtifactError("--lm-head-draft: the artifact stores no proposal head");
    }
    if (!proposal->indexed || proposal->rows < 2 || proposal->rows > public_tokens) {
        throw artifact::ArtifactError(
            "the proposal head must index 2 to " + std::to_string(public_tokens) +
            " public tokens");
    }
    ProposalWeights out;
    out.rows = static_cast<std::uint32_t>(proposal->rows);
    if (head) {
        if (!models::proposal_head_layout(b.binder.reader(), input)) {
            throw std::invalid_argument("the proposal head's rows are not the text head's own "
                                        "rows of one GGUF block type that the drafts may read");
        }
        out.head      = *head;
        out.head_rows = true;
    } else {
        out.head = b.parameter("proposal/head", {proposal->rows, c.hidden_size}, {input});
    }
    out.token_ids = b.direct("proposal/token_ids", {proposal->rows}, QType::INT32);
    std::set<std::int32_t> unique;
    for (const auto id :
         b.binder.values(b.at(out.token_ids).reference.binding, QType::INT32).integers()) {
        if (id < 0 || std::uint32_t(id) >= public_tokens || !unique.insert(id).second) {
            throw artifact::ArtifactError(
                "proposal token IDs must be unique and in the public domain");
        }
    }
    return out;
}

// Every parameter a layer owns, which moves with it to its stage.
std::vector<WeightId> layer_weights(const LayerWeights& layer, bool with_experts) {
    std::vector<WeightId> out;
    for (const HyperConnectionWeights* hc : {&layer.attn_hc, &layer.mlp_hc}) {
        out.insert(out.end(), {hc->norm, hc->down, hc->up});
        if (hc->inject) { out.push_back(*hc->inject); }
        if (hc->prefill_inject) { out.push_back(*hc->prefill_inject); }
    }
    if (const auto* gdn = std::get_if<GdnWeights>(&layer.mixer)) {
        out.insert(out.end(),
                   {gdn->query, gdn->key, gdn->value, gdn->z, gdn->a_projection, gdn->b_projection,
                    gdn->a_log, gdn->dt_bias, gdn->convolution, gdn->norm, gdn->output});
    } else if (const auto* a = std::get_if<SparseAttentionWeights>(&layer.mixer)) {
        out.insert(out.end(), {a->query, a->gate, a->key, a->value, a->output, a->query_norm,
                               a->key_norm, a->index_query, a->index_key, a->index_query_norm,
                               a->index_key_norm});
    }
    if (layer.dense) {
        out.insert(out.end(), {layer.dense->gate, layer.dense->up, layer.dense->down});
    }
    const MoeWeights& m = layer.moe;
    if (m.expert_scales) { out.push_back(*m.expert_scales); }
    if (!layer.dense) {
        out.insert(out.end(),
                   {m.router, m.shared_score, m.shared_gate, m.shared_up, m.shared_down});
    }
    if (m.latent) {
        out.insert(out.end(), {m.latent->encode, m.latent->decode, m.latent->labels});
        if (m.latent->expert_scales) { out.push_back(*m.latent->expert_scales); }
        if (m.latent->column_scale) { out.push_back(*m.latent->column_scale); }
    }
    if (with_experts) {
        out.insert(out.end(), m.gate.begin(), m.gate.end());
        out.insert(out.end(), m.up.begin(), m.up.end());
        out.insert(out.end(), m.down.begin(), m.down.end());
    }
    if (layer.ple) {
        const PleWeights& p = *layer.ple;
        out.insert(out.end(),
                   {p.key, p.value, p.norm_key, p.norm_query, p.norm_conv, p.convolution});
    }
    return out;
}

DFlash2Weights bind_dflash2(Bindings& b, const TextConfig& c, const DFlash2Config& d) {
    const auto h = std::uint64_t(c.hidden_size);
    const auto q = std::uint64_t(d.attention.query_width());
    const auto k = std::uint64_t(d.attention.key_width());
    const auto i = std::uint64_t(d.intermediate_size);
    const auto& extra   = d.dflash2.value();
    const auto rows     = 2ULL * extra.conv_kernel_size * (h / extra.conv_group_size);
    const std::string n = "dflash2/";
    DFlash2Weights out;
    out.feature_projection =
        b.parameter(n + "feature_projection", {h, d.target_layer_ids.size() * h},
                    {n + "target_features"});
    out.context_norm = b.direct(n + "context_norm", {h});
    out.final_norm   = b.direct(n + "final_norm", {h});
    for (std::uint32_t l = 0; l < d.num_hidden_layers; ++l) {
        const std::string p = n + "layers/" + std::to_string(l) + "/";
        DFlash2LayerWeights layer;
        layer.input_norm          = b.direct(p + "input_norm", {h});
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h});
        layer.query = b.parameter(p + "attention/query", {q, h}, {p + "query_projection_input"});
        layer.key   = b.parameter(p + "attention/key", {k, h}, {p + "query_projection_input"});
        layer.value = b.parameter(p + "attention/value", {k, h}, {p + "query_projection_input"});
        layer.context_key =
            b.parameter(p + "attention/context_key", {k, h}, {n + "context_input"});
        layer.context_value =
            b.parameter(p + "attention/context_value", {k, h}, {n + "context_input"});
        layer.query_norm = b.direct(p + "attention/query_norm", {d.attention.head_dim});
        layer.key_norm   = b.direct(p + "attention/key_norm", {d.attention.head_dim});
        layer.output = b.parameter(p + "attention/output", {h, q}, {p + "attention_output"});
        layer.gate   = b.parameter(p + "mlp/gate", {i, h}, {p + "mlp_input"});
        layer.up     = b.parameter(p + "mlp/up", {i, h}, {p + "mlp_input"});
        layer.down   = b.parameter(p + "mlp/down", {h, i}, {p + "mlp_product"});
        layer.attention_base = b.direct(p + "attention_conv/base_kernel", {2, 2, h});
        layer.attention_projection = b.parameter(p + "attention_conv/kernel_projection", {rows, h},
                                                 {p + "attention_conv_input"});
        layer.mlp_base       = b.direct(p + "mlp_conv/base_kernel", {2, 2, h});
        layer.mlp_projection = b.parameter(p + "mlp_conv/kernel_projection", {rows, h},
                                           {p + "mlp_conv_input"});
        out.layers.push_back(layer);
    }
    out.selector_projection = b.parameter(n + "candidate_selector/hidden_projection",
                                          {extra.selector_rank, h}, {n + "final_hidden"});
    // The codebooks are rows the selector gathers, BF16 or as a GGUF drafter stores them. It reads
    // a few rows a round, so they stay in mapped host memory and the GPU reads them over the bus.
    out.predecessor_codebook =
        b.parameter(n + "candidate_selector/predecessor_codebook",
                    {c.vocab_size, extra.selector_rank}, {}, {}, artifact::Residency::Mapped);
    out.successor_codebook =
        b.parameter(n + "candidate_selector/successor_codebook",
                    {c.vocab_size, extra.selector_rank}, {}, {}, artifact::Residency::Mapped);
    return out;
}

std::vector<WeightId> dflash2_parameters(const DFlash2Weights& d) {
    std::vector<WeightId> out{d.feature_projection,  d.context_norm,         d.final_norm,
                              d.selector_projection, d.predecessor_codebook, d.successor_codebook};
    for (const auto& l : d.layers) {
        out.insert(out.end(),
                   {l.input_norm, l.post_attention_norm, l.query, l.key, l.value, l.context_key,
                    l.context_value, l.query_norm, l.key_norm, l.output, l.gate, l.up, l.down,
                    l.attention_base, l.attention_projection, l.mlp_base, l.mlp_projection});
    }
    if (d.proposal) {
        out.push_back(d.proposal->token_ids);
        if (!d.proposal->head_rows) { out.push_back(d.proposal->head); }
    }
    return out;
}

std::vector<WeightId> mtp_parameters(const MtpWeights& mtp, bool with_experts) {
    std::vector<WeightId> out = layer_weights(mtp.layer, with_experts);
    out.insert(out.end(), {mtp.embedding_norm, mtp.hidden_norm, mtp.fc_embedding, mtp.fc_hidden,
                           mtp.final_mixer.norm, mtp.final_mixer.down, mtp.final_mixer.up});
    if (mtp.proposal) {
        out.push_back(mtp.proposal->token_ids);
        if (!mtp.proposal->head_rows) { out.push_back(mtp.proposal->head); }
    }
    return out;
}

// Stored bytes behind `ids`, each object counted once.
std::uint64_t stored_bytes(const Bindings& b, std::span<const WeightId> ids,
                           std::set<std::size_t>& seen) {
    std::uint64_t bytes = 0;
    for (const WeightId id : ids) {
        for (const auto& part : b.at(id).reference.binding.parts) {
            if (seen.insert(part.object.index).second) {
                bytes += artifact::object_bytes(b.binder.reader().directory().object(part.object));
            }
        }
    }
    return bytes;
}

// Contiguous layer ranges whose stored bytes are as even as the layer granularity allows; the
// first stage also carries the embedding and the last the final mixer and the head.
StagePlan balanced_stages(std::span<const std::uint64_t> layer_bytes, std::uint64_t first_extra,
                          std::uint64_t last_extra, std::size_t ranks) {
    const auto layers = static_cast<std::uint32_t>(layer_bytes.size());
    std::vector<std::uint64_t> prefix(layers + 1, 0);
    for (std::uint32_t i = 0; i < layers; ++i) { prefix[i + 1] = prefix[i] + layer_bytes[i]; }
    const double total  = double(prefix[layers] + first_extra + last_extra);
    const double target = total / double(ranks);
    std::vector<std::uint32_t> boundaries;
    std::uint32_t begin = 0;
    for (std::size_t stage = 0; stage + 1 < ranks; ++stage) {
        // The end whose cumulative bytes come closest to (stage + 1) shares, leaving at least one
        // layer for each later stage.
        const std::uint32_t last_end = layers - static_cast<std::uint32_t>(ranks - stage - 1);
        std::uint32_t best           = begin + 1;
        double best_gap              = 1e300;
        for (std::uint32_t end = begin + 1; end <= last_end; ++end) {
            const double cumulative = double(prefix[end] + first_extra);
            const double gap        = std::abs(cumulative - target * double(stage + 1));
            if (gap < best_gap) {
                best_gap = gap;
                best     = end;
            }
        }
        boundaries.push_back(best);
        begin = best;
    }
    boundaries.push_back(layers);
    return StagePlan(layers, std::move(boundaries));
}

// balanced_stages with a loop adapter's core as one unit of its layers' bytes: every pass of a
// looping core runs on one device.
StagePlan balanced_core_stages(std::span<const std::uint64_t> layer_bytes,
                               std::uint64_t first_extra, std::uint64_t last_extra,
                               std::size_t ranks, const LoopConfig* loop) {
    if (loop == nullptr || !loop->looping()) {
        return balanced_stages(layer_bytes, first_extra, last_extra, ranks);
    }
    std::vector<std::uint64_t> units;
    std::vector<std::uint32_t> ends; // the stored layers each unit ends before
    for (std::uint32_t i = 0; i < layer_bytes.size(); ++i) {
        if (loop->core(i) && i != loop->core_begin) {
            units.back() += layer_bytes[i];
            ends.back() = i + 1;
            continue;
        }
        units.push_back(layer_bytes[i]);
        ends.push_back(i + 1);
    }
    if (units.size() < ranks) {
        throw std::invalid_argument("the layers outside the loop core cannot give each of the " +
                                    std::to_string(ranks) + " stages one");
    }
    const StagePlan plan = balanced_stages(units, first_extra, last_extra, ranks);
    std::vector<std::uint32_t> boundaries;
    for (std::size_t stage = 0; stage < plan.stages(); ++stage) {
        boundaries.push_back(ends[plan.stage_end(stage) - 1]);
    }
    return StagePlan(static_cast<std::uint32_t>(layer_bytes.size()), std::move(boundaries));
}

// Every pass of a looping core runs on one device: a pipeline stage may begin at the core's first
// layer or after its last, never inside it.
void check_loop_stages(const LoopConfig& loop, const StagePlan& stages) {
    for (std::size_t stage = 1; stage < stages.stages(); ++stage) {
        const std::uint32_t begin = stages.stage_begin(stage);
        if (loop.splits_core(begin)) {
            throw std::invalid_argument(
                "--stage-layers: stage " + std::to_string(stage) + " begins at layer " +
                std::to_string(begin) + ", inside the loop core (layers " +
                std::to_string(loop.core_begin) + "-" + std::to_string(loop.core_end - 1) +
                "), whose passes run on one device");
        }
    }
}

} // namespace

Model::Model(TextConfig config, LoadOptions options, TextWeights weights, StagePlan stages,
             std::vector<BoundWeight> bound, FrontendResources resources, InstanceInfo info,
             artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), options_(std::move(options)),
      weights_(std::move(weights)), stages_(std::move(stages)), bound_(std::move(bound)),
      resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

std::size_t Model::attention_ranks() const noexcept {
    std::size_t out = 0;
    while (out < shares_.size() && shares_[out].kv_head_end > shares_[out].kv_head_begin) { ++out; }
    return out;
}

const LayerWeights& Model::layer_weights(std::size_t rank, std::size_t layer) const {
    return rank == 0 ? weights_.layers.at(layer) : weights_.rank_layers.at(rank - 1).at(layer);
}

WeightId Model::embedding(std::size_t rank) const {
    return rank == 0 ? weights_.token_embedding : weights_.rank_embeddings.at(rank - 1);
}

std::vector<std::uint64_t> expert_ends(std::uint32_t experts, std::span<const double> split) {
    return split_shares(experts, unit_positions(experts, 1), split);
}

namespace {

// Whether a load of `options` binds the artifact's parameter `name`.
bool loads(const LoadOptions& options, std::string_view name) {
    return name.starts_with("text/") || (options.mtp && name.starts_with("mtp/")) ||
           (options.proposal && name.starts_with("proposal/") &&
            !(options.proposal_head_rows && name == "proposal/head")) ||
           (options.dflash2 && name.starts_with("dflash2/")) ||
           (options.vision && name.starts_with("vision/"));
}

// The standalone drafters' weights (--draft-model), which rank 0 or the head's rank holds.
std::uint64_t drafter_bytes(const LoadOptions& options) {
    if (options.dspine.empty()) { return 0; }
    return dspine::weight_bytes(options.dspine) +
           dspine::head_write_bytes(dspine::read_config(options.dspine));
}

} // namespace

std::uint64_t weight_bytes(const artifact::Reader& reader, const LoadOptions& options) {
    return drafter_bytes(options) + models::stored_bytes(reader, [&](std::string_view name) {
               return loads(options, name) &&
                      !(options.host_embedding && name == "text/token_embedding") &&
                      !name.starts_with("dflash2/candidate_selector/predecessor_codebook") &&
                      !name.starts_with("dflash2/candidate_selector/successor_codebook") &&
                      !(options.vision_overlay && name.starts_with("vision/"));
           });
}

std::uint64_t routed_expert_bytes(const artifact::Reader& reader, const LoadOptions& options) {
    return models::stored_bytes(reader, [&](std::string_view name) {
        return loads(options, name) && name.find("/moe/experts/") != std::string_view::npos;
    });
}

std::vector<double> default_tensor_split(const artifact::Reader& reader, const LoadOptions& options,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed) {
    // A DSpine drafter and its head-write table also sit on rank 0.
    std::vector<std::uint64_t> rank_free(free_bytes.begin(), free_bytes.end());
    if (!rank_free.empty()) {
        rank_free.front() -= std::min(rank_free.front(), drafter_bytes(options));
    }
    // The MTP block's experts stay whole on rank 0 with the rest of the block.
    return models::default_expert_split(
        reader, [&](std::string_view name) { return loads(options, name); },
        [](std::string_view name) {
            // What the split divides: the routed experts, or dense Qwen4's MLP rows (the mixers'
            // heads divide with them; the MLP is the bulk of a dense layer).
            return name.starts_with("text/") &&
                   (name.find("/moe/experts/") != std::string_view::npos ||
                    name.find("/mlp/") != std::string_view::npos);
        },
        rank_free, speed);
}

ops::WeightInput Model::input(WeightId id) const {
    const auto& parameter = weight(id);
    if (parameter.uses.size() != 1) {
        throw std::invalid_argument(parameter.name + ": a weight input needs exactly one use");
    }
    return input(id, parameter.uses.front().input);
}

ops::WeightInput Model::input(WeightId id, std::string_view use_name) const {
    const auto& parameter = weight(id);
    const auto use        = std::find_if(parameter.uses.begin(), parameter.uses.end(),
                                         [&](const auto& u) { return u.input == use_name; });
    if (use == parameter.uses.end()) {
        throw std::invalid_argument(parameter.name + ": no use " + std::string(use_name));
    }
    if (use->hadamard_signs) {
        throw std::invalid_argument(parameter.name +
                                    ": Hadamard-rotated matrices are not supported");
    }
    ops::WeightInput result{parameter.view, use->policy, use->activation_input_divisor};
    if (use->input_columns) {
        result.input_columns = replicas_.on_rank(bound_, *use->input_columns, parameter.rank);
    }
    if (use->rpbh) { result.rpbh = rpbh_input(*use->rpbh, parameter.rank); }
    return result;
}

RpbhInput Model::rpbh_input(const qwen3_5::RpbhUse& basis, std::size_t rank) const {
    return replicas_.rpbh_input(bound_, basis, rank);
}

Weight Model::token_table(std::size_t rank) const {
    Weight table = native_weight(weight(embedding(rank)).view);
    if (weights_.token_basis) { table.rpbh = rpbh_input(*weights_.token_basis, rank); }
    return table;
}

bool is_qwen4_exp(const artifact::Reader& reader) {
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) { return false; }
    const auto& config = text->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           (config.at("architectures")[0] == "Qwen4ExpForCausalLM" ||
            config.at("architectures")[0] == "Qwen4ForCausalLM");
}

const char* family_name(const TextConfig& config) noexcept {
    if (config.dense()) { return "dense Qwen4"; }
    // A MoE model at hidden 2048 is Qwen4-35B-A3B; Flash-Next and Edge0 run at 2560.
    return config.hidden_size == 2048 ? "Qwen4-35B-A3B" : "Qwen3.8-Flash-Next";
}

// Every MoE block of the model, the text layers' and then the MTP block's.
std::vector<MoeWeights*> moe_blocks(TextWeights& weights, std::optional<MtpWeights>& mtp) {
    std::vector<MoeWeights*> blocks;
    for (auto& layer : weights.layers) { blocks.push_back(&layer.moe); }
    if (mtp) { blocks.push_back(&mtp->layer.moe); }
    return blocks;
}

// A block of host GGUF or row-scaled FP8 experts, which are bound and have their file places; disk
// experts are not bound.
bool host_experts(const MoeWeights& moe) {
    return !moe.located_gate.empty() && !moe.gate.empty();
}

// The file places of an expert's projections.
std::array<ExpertLocation*, 3> expert_places(MoeWeights& moe, std::size_t expert) {
    return {&moe.located_gate.at(expert), &moe.located_up.at(expert), &moe.located_down.at(expert)};
}

// Where each block's host experts ([block][expert]) lie in their banks: per projection a row-scaled
// FP8 expert's scales, then the codes, so an expert whose codes the pinned block holds has its
// scales there too. A block without host experts has none.
std::vector<std::vector<ExpertPieces>>
host_expert_pieces(const std::vector<MoeWeights*>& blocks, const artifact::Reader& reader,
                   const std::vector<qwen3_5::loading::PendingWeight>& pending) {
    std::vector<std::vector<ExpertPieces>> out(blocks.size());
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        MoeWeights& moe = *blocks[block];
        if (!host_experts(moe)) { continue; }
        out[block].resize(moe.gate.size());
        for (std::size_t expert = 0; expert < moe.gate.size(); ++expert) {
            const std::array ids{moe.gate[expert], moe.up[expert], moe.down[expert]};
            const auto places = expert_places(moe, expert);
            for (std::size_t k = 0; k < ids.size(); ++k) {
                const ExpertLocation& place = *places[k];
                if (place.bytes == 0) { continue; } // the up bank of STQ experts
                const auto& part = pending.at(ids[k].index).reference.binding.parts.front();
                const auto& shape           = reader.geometry(part.object).shape;
                const std::uint64_t row     = part.begin / shape[1];
                if (place.scale_bytes != 0) {
                    const std::uint64_t codes = shape[0] * shape[1];
                    out[block][expert].push_back(
                        {part.object, (codes + 255) / 256 * 256 + row * 2, place.scale_bytes});
                }
                out[block][expert].push_back(
                    {part.object, row * std::uint64_t(place.row_bytes), place.bytes});
            }
        }
    }
    return out;
}

// Host experts (Residency::PinnedOrFiles): when the pinned block holds every one, their file places
// go. Otherwise each block keeps the places of all its experts with the pinned bytes of those the
// block holds (ExpertLocation::pinned): they stay host experts, and the expert cache, its misses
// and the slot pools read the others from the files, or copy them from the locked block where that
// holds them (ExpertLocation::locked). Row-scaled FP8 experts run through the expert
// stream whether the block holds them or not. A GPU-only partial placement can use
// that same stream with pinned sources for the projections the block holds.
void settle_host_experts(const std::vector<MoeWeights*>& blocks,
                         const std::vector<std::vector<ExpertPieces>>& pieces,
                         LoadOptions& options, const artifact::MaterializedArtifact& backing) {
    bool held = true, streamed = false;
    const auto pinned = [&](const artifact::PinnedPiece& piece) {
        return backing.pinned_bytes(piece.object, piece.begin, piece.bytes);
    };
    const auto locked = [&](const artifact::PinnedPiece& piece) {
        return backing.locked_bytes(piece.object, piece.begin, piece.bytes);
    };
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        for (std::size_t expert = 0; expert < pieces[block].size(); ++expert) {
            auto piece = pieces[block][expert].begin();
            const ExpertLocation& gate = *expert_places(*blocks[block], expert).front();
            for (ExpertLocation* place : expert_places(*blocks[block], expert)) {
                if (place->bytes == 0) {
                    place->pinned        = gate.pinned;
                    place->pinned_device = gate.pinned_device;
                    place->locked        = gate.locked;
                    continue;
                }
                if (place->scale_bytes != 0) {
                    place->pinned_scales = pinned(*piece);
                    place->locked_scales = place->pinned_scales ? nullptr : locked(*piece);
                    ++piece;
                    streamed = true;
                }
                place->pinned = pinned(*piece);
                place->locked = place->pinned ? nullptr : locked(*piece);
                ++piece;
                held = held && place->pinned;
                if (!place->pinned) { continue; }
                place->pinned_device = static_cast<const std::byte*>(
                    backing.pinned_device_alias(place->pinned, std::size_t(place->bytes)));
                if (!place->pinned_device) {
                    throw artifact::ArtifactError("pinned expert is outside the pinned block");
                }
            }
        }
    }
    for (MoeWeights* moe : blocks) {
        if (!host_experts(*moe)) { continue; }
        if (held && !streamed) {
            moe->located_gate.clear();
            moe->located_up.clear();
            moe->located_down.clear();
        } else {
            moe->gate.clear();
            moe->up.clear();
            moe->down.clear();
        }
    }
    if (streamed || (!held && options.stream_partial)) { options.experts = ExpertResidency::Disk; }
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer,
                                  const DiagnosticObserver* diagnostics) {
    if (!is_qwen4_exp(reader)) {
        throw artifact::ArtifactError(
            "the artifact's text component is not Qwen4ExpForCausalLM or Qwen4ForCausalLM");
    }
    TextConfig config = parse_text_config(reader.directory(), options.loop_depth);
    override_experts_per_token(config.num_experts_per_tok, config.num_experts,
                               options.experts_per_token);
    const std::string family = family_name(config);
    if (options.ranks == 0 || options.ranks != device.size()) {
        throw std::invalid_argument(family + " stages must match the device ranks");
    }
    if (config.dense() && options.experts != ExpertResidency::Device) {
        throw std::invalid_argument("dense Qwen4 has no routed experts: --expert-residency "
                                    "host and disk apply to MoE models");
    }
    // Host FP8 experts go through the stream on every card: its slots serve all layers, where the
    // native host banks' cache gives each layer the same number and admits one expert a call. The
    // slots retain the stored E4M3 codes and BF16 scales on both A16 and A8 routes.
    const bool stream_fp8 = options.experts == ExpertResidency::Host && fp8_text_experts(reader);
    const bool tensor_parallel = !options.tensor_split.empty();
    if (tensor_parallel) {
        if (options.tensor_split.size() != options.ranks || options.ranks < 2) {
            throw std::invalid_argument(
                "tensor parallelism needs one share per device rank and at least two ranks");
        }
        if (options.experts != ExpertResidency::Device) {
            throw std::invalid_argument("--tensor-parallel divides " + family +
                                        "'s layers over the devices: it needs "
                                        "--expert-residency device");
        }
        if (!options.stage_layers.empty()) {
            throw std::invalid_argument("--tensor-parallel and --stage-layers exclude each other");
        }
    }
    artifact::Binder binder(reader);
    std::optional<qwen3_5::VisionConfig> vision_config;
    if (options.vision) {
        const auto& components = reader.directory().components;
        if (!components.contains("vision")) {
            throw std::invalid_argument("Vision needs an artifact converted with its tower "
                                        "(--components text,vision)");
        }
        vision_config = qwen3_5::parse_vision_config(reader.directory());
    }
    if (options.proposal && !options.mtp && !options.dflash2) {
        throw std::invalid_argument("--lm-head-draft drafts with the MTP block or the DFlash2 "
                                    "drafter (--spec mtp|dflash2)");
    }
    std::optional<MtpConfig> mtp_config;
    if (options.mtp) {
        const auto& components = reader.directory().components;
        if (!components.contains("mtp")) {
            throw std::invalid_argument("MTP needs an artifact converted with its MTP block "
                                        "(--components text,mtp)");
        }
        mtp_config = parse_mtp_config(reader.directory().component("mtp").config, config);
    }
    std::optional<DFlash2Config> dflash2_config;
    if (options.dflash2) {
        const auto& components = reader.directory().components;
        if (!components.contains("dflash2")) {
            throw std::invalid_argument("DFlash2 needs an artifact converted with its drafter "
                                        "(--components text,dflash2)");
        }
        dflash2_config = parse_dflash2_config(reader.directory().component("dflash2").config,
                                              config);
    }
    if (!options.dmtp.empty() &&
        (!options.mtp || options.dflash2 || !options.dspine.empty() || options.proposal ||
         options.ranks != 1 || options.host_embedding || options.vision ||
         config.hidden_size != 2048 || config.num_hidden_layers != 40 ||
         config.vocab_size != 248320 || config.hc_count != 4 || config.num_experts != 256 ||
         config.moe_intermediate_size != 512 || config.loop)) {
        throw std::invalid_argument("DMTP requires Qwen4-35B-A3B with MTP, device embeddings, "
                                    "the full head and one GPU, without Vision or a loop adapter");
    }
    if (!options.dspine.empty()) {
        if (options.ranks > 1 && !tensor_parallel) {
            throw std::invalid_argument("the DSpine drafter runs on one device or under tensor "
                                        "parallelism, not over pipeline stages");
        }
        if (options.mtp || options.dflash2) {
            throw std::invalid_argument(family + " drafts with one drafter: its MTP block, its "
                                        "DFlash2 drafter or a DSpine drafter");
        }
        dspine::check_target(dspine::read_config(options.dspine), config.hidden_size,
                             config.vocab_size, config.num_hidden_layers, family.c_str());
    }
    FrontendResources resources = bind_resources(binder, config, options.vision);
    Bindings b(binder);

    TextWeights weights;
    if (options.host_embedding && tensor_parallel) {
        throw std::invalid_argument(family + ": --embedding-residency host runs on one device or "
                                             "pipeline stages, not with --tensor-parallel");
    }
    weights.token_embedding = b.parameter(
        "text/token_embedding", {config.vocab_size, config.hidden_size}, {}, {},
        options.host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    weights.token_basis = b.table_basis("text/token_embedding", config.hidden_size);
    std::vector<std::string> head_uses{"text/final_hidden"};
    if (mtp_config) { head_uses.emplace_back("mtp/final_hidden"); }
    if (dflash2_config && (!options.proposal || options.proposal_head_rows)) {
        head_uses.emplace_back("dflash2/final_hidden");
    }
    if (options.proposal_head_rows && !options.proposal) {
        throw std::invalid_argument("the proposal head reads the text head's rows only for the "
                                    "drafts that take it (--lm-head-draft)");
    }
    if (tensor_parallel) {
        // Every rank projects its rows of the head for the text and the shared draft heads,
        // in proportion to the split and ending on the head's stored row bounds and on whole
        // 128-row tiles of a GGUF head's matrix product. A prompt pass with logits of hundreds of
        // positions projects them with the whole head on rank 0 instead (below): gathering the
        // other ranks' rows of them through host memory costs more than their share saves.
        const Shape shape{config.vocab_size, config.hidden_size};
        const std::vector<bool> allowed = b.row_ends("text/output_head", shape);
        std::vector<std::uint64_t> ends;
        for (std::uint64_t row = 128; row < config.vocab_size; row += 128) {
            if (allowed[row]) { ends.push_back(row); }
        }
        weights.head_rows = split_shares(config.vocab_size, ends, options.tensor_split);
        for (std::size_t rank = 0; rank < options.ranks; ++rank) {
            weights.head_shares.push_back(
                b.piece("text/output_head", shape, head_uses, {}, rank,
                        row_piece({weights.head_rows[rank], weights.head_rows[rank + 1]})));
        }
        // The whole head on rank 0 projects the long prompt passes' logits and, when the proposal
        // head is its rows, the drafts' through them.
        head_uses = {"text/final_hidden"};
        if (options.proposal_head_rows && mtp_config) { head_uses.emplace_back("mtp/final_hidden"); }
        if (options.proposal_head_rows && dflash2_config) {
            head_uses.emplace_back("dflash2/final_hidden");
        }
    }
    weights.output_head = b.parameter("text/output_head", {config.vocab_size, config.hidden_size},
                                      std::move(head_uses));
    weights.final_mixer = bind_hc(b, config, "text/final_mixer/", false);
    std::vector<TensorShare> shares;
    if (tensor_parallel) { shares = plan_tensor_shares(b, config, options.tensor_split); }
    const auto ple_layer = [&](std::uint32_t i) {
        return std::find(config.ple_layers.begin(), config.ple_layers.end(), i) !=
               config.ple_layers.end();
    };
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        LayerWeights layer{.attn_hc = bind_hc(b, config, p + "attn_hc/", true),
                           .mlp_hc  = bind_hc(b, config, p + "mlp_hc/", true),
                           .mixer   = GdnWeights{},
                           .moe     = {},
                           .ple     = std::nullopt};
        if (config.layer_types[i] == MixerKind::GatedDeltaNet) {
            layer.mixer = tensor_parallel ? bind_gdn_share(b, config, p, shares[0], 0)
                                          : bind_gdn(b, config, p);
        } else {
            layer.mixer = tensor_parallel ? bind_attention_share(b, config, p, shares[0], 0)
                                          : bind_attention(b, config, p);
        }
        if (config.dense()) {
            layer.dense = tensor_parallel
                              ? bind_dense_share(b, config, p, shares[0], 0)
                              : bind_dense(b, config, p, config.intermediate_size);
        } else {
            layer.moe = bind_moe(b, config, p, options.experts, options.tensor_split, stream_fp8);
            if (tensor_parallel) { bind_shared_run(b, config, p, shares[0], 0, layer.moe); }
        }
        if (ple_layer(i)) { layer.ple = bind_ple(b, config, p); }
        weights.layers.push_back(std::move(layer));
    }
    if (config.loop) {
        weights.loop = bind_loop(b, config, 0, tensor_parallel ? &shares[0] : nullptr);
    }
    if (tensor_parallel &&
        (weights.token_basis ||
         std::any_of(weights.layers.begin(), weights.layers.end(),
                     [](const LayerWeights& layer) { return layer.moe.input_basis.has_value(); }))) {
        throw_undivided();
    }
    // Every other rank's replicas and runs of each layer.
    for (std::size_t rank = 1; tensor_parallel && rank < options.ranks; ++rank) {
        const TensorShare& share = shares[rank];
        weights.rank_embeddings.push_back(
            replica(b, "text/token_embedding", {config.vocab_size, config.hidden_size}, {}, {}, rank));
        weights.rank_final_mixers.push_back(
            bind_hc_replica(b, config, "text/final_mixer/", false, rank));
        std::vector<LayerWeights> layers;
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const std::string p = "text/layers/" + std::to_string(i) + "/";
            const std::string m = p + "moe/", input = p + "ffn_input";
            LayerWeights layer{.attn_hc = bind_hc_replica(b, config, p + "attn_hc/", true, rank),
                               .mlp_hc  = bind_hc_replica(b, config, p + "mlp_hc/", true, rank),
                               .mixer   = std::monostate{},
                               .moe     = {},
                               .ple     = std::nullopt};
            if (config.layer_types[i] == MixerKind::GatedDeltaNet) {
                layer.mixer = bind_gdn_share(b, config, p, share, rank);
            } else if (share.kv_head_end > share.kv_head_begin) {
                layer.mixer = bind_attention_share(b, config, p, share, rank);
            }
            if (config.dense()) {
                layer.dense = bind_dense_share(b, config, p, share, rank);
                if (ple_layer(i)) { layer.ple = bind_ple_replica(b, config, p, rank); }
                layers.push_back(std::move(layer));
                continue;
            }
            layer.moe.router =
                replica(b, m + "router", {config.num_experts, config.hidden_size}, {input}, {}, rank);
            layer.moe.shared_score =
                replica(b, m + "shared_score", {1, config.hidden_size}, {input}, {}, rank);
            if (config.latent_moe) {
                const auto ends  = latent_ends(b, config, p, options.tensor_split);
                layer.moe.latent = bind_latent_share(b, config, p, ends[rank], ends[rank + 1], rank);
            }
            bind_shared_run(b, config, p, share, rank, layer.moe);
            if (ple_layer(i)) { layer.ple = bind_ple_replica(b, config, p, rank); }
            layers.push_back(std::move(layer));
        }
        weights.rank_layers.push_back(std::move(layers));
        if (config.loop) { weights.rank_loop.push_back(bind_loop(b, config, rank, &share)); }
    }
    std::optional<MtpWeights> mtp_weights;
    if (mtp_config) {
        mtp_weights = bind_mtp(b, config, *mtp_config,
                               stream_fp8 ? ExpertResidency::Device : options.experts, {});
        if (tensor_parallel && mtp_weights->layer.moe.input_basis) { throw_undivided(); }
        if (options.proposal) {
            mtp_weights->proposal =
                bind_proposal(b, config, resources.public_token_count, "mtp/final_hidden",
                              options.proposal_head_rows ? std::optional(weights.output_head)
                                                         : std::nullopt);
        }
    }
    std::optional<DFlash2Weights> dflash2_weights;
    if (dflash2_config) {
        dflash2_weights = bind_dflash2(b, config, *dflash2_config);
        if (options.proposal) {
            dflash2_weights->proposal =
                bind_proposal(b, config, resources.public_token_count, "dflash2/final_hidden",
                              options.proposal_head_rows ? std::optional(weights.output_head)
                                                         : std::nullopt);
        }
    }
    // The tower stays on rank 0, with the token embedding its output joins, or in pinned host
    // memory when streamed through an overlay window (--vision-residency overlay).
    std::optional<qwen3_5::VisionWeights> vision_weights;
    if (vision_config) {
        const auto vision_residency =
            options.vision_overlay ? artifact::Residency::Pinned : artifact::Residency::Device;
        vision_weights = qwen3_5::loading::bind_vision(b, *vision_config, config.hidden_size,
                                                       vision_residency);
    }

    // The stage split: what was asked, or the even split of the bytes each device would hold.
    const bool device_experts = options.experts == ExpertResidency::Device;
    StagePlan stages(config.num_hidden_layers);
    if (options.ranks > 1 && !tensor_parallel) {
        if (!options.stage_layers.empty()) {
            if (options.stage_layers.size() != options.ranks) {
                throw std::invalid_argument("--stage-layers must list one count per device");
            }
            stages = StagePlan::from_layer_counts(config.num_hidden_layers, options.stage_layers);
        } else {
            std::set<std::size_t> seen;
            std::vector<std::uint64_t> layer_bytes;
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                auto ids = layer_weights(weights.layers[i], device_experts);
                if (weights.loop) {
                    const auto loop = loop_layer_weights(*weights.loop, *config.loop, i);
                    ids.insert(ids.end(), loop.begin(), loop.end());
                }
                layer_bytes.push_back(stored_bytes(b, ids, seen));
            }
            const std::vector<WeightId> first{weights.token_embedding};
            std::vector<WeightId> last{weights.output_head, weights.final_mixer.norm,
                                       weights.final_mixer.down, weights.final_mixer.up};
            if (mtp_weights) {
                const auto mtp = mtp_parameters(*mtp_weights, device_experts);
                last.insert(last.end(), mtp.begin(), mtp.end());
            }
            if (dflash2_weights) {
                const auto drafter = dflash2_parameters(*dflash2_weights);
                last.insert(last.end(), drafter.begin(), drafter.end());
            }
            stages = balanced_core_stages(layer_bytes, stored_bytes(b, first, seen),
                                          stored_bytes(b, last, seen), options.ranks,
                                          config.loop ? &*config.loop : nullptr);
        }
        if (config.loop) { check_loop_stages(*config.loop, stages); }
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const std::size_t rank = stages.placement(i).stage;
            for (const WeightId id : layer_weights(weights.layers[i], device_experts)) {
                b.place(id, rank);
            }
            if (weights.loop) {
                for (const WeightId id : loop_layer_weights(*weights.loop, *config.loop, i)) {
                    b.place(id, rank);
                }
            }
        }
        b.place(weights.token_embedding, 0);
        std::vector<WeightId> head{weights.output_head, weights.final_mixer.norm,
                                   weights.final_mixer.down, weights.final_mixer.up};
        if (mtp_weights) {
            const auto mtp = mtp_parameters(*mtp_weights, device_experts);
            head.insert(head.end(), mtp.begin(), mtp.end());
        }
        if (dflash2_weights) {
            const auto drafter = dflash2_parameters(*dflash2_weights);
            head.insert(head.end(), drafter.begin(), drafter.end());
        }
        for (const WeightId id : head) { b.place(id, stages.stages() - 1); }
    } else if (options.ranks == 1 && !options.stage_layers.empty()) {
        throw std::invalid_argument("--stage-layers needs --devices naming more than one device");
    }

    InstanceInfo info;
    info.name = reader.directory().metadata.value("name", family);
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    info.expert_counts   = reader.directory().expert_counts;
    std::vector<std::filesystem::path> files;
    for (const auto& record : reader.directory().files) {
        files.push_back(record.path ? options.artifact.parent_path() / *record.path
                                    : options.artifact);
    }
    // The FP8 A8 / NVFP4 A4 permissions a stored weight asked for, and what this load did with
    // them: one line per load so the serve log shows the activation policy that is live. An
    // sm_89 load without --ada-fp8, or a build without the sm_89 A8 unit, demotes every stored A8
    // permission to A16 (the routes that dequantize the stored codes before the matmul).
    std::size_t fp8_a8_kept = 0, fp8_a8_demoted = 0, nvfp4_a4_kept = 0, nvfp4_a4_demoted = 0;
#if defined(NINFER_SM8X_COMPAT)
#if defined(NINFER_SM89_FP8)
    constexpr bool kFp8A8Sm89Built = true;
#else
    constexpr bool kFp8A8Sm89Built = false;
#endif
    // --ada-fp8 promises the sm_89 A8 routes. A build without their unit cannot honor it at all and
    // refuses to load; a rank that cannot run them (a card that is neither sm_89 nor Blackwell)
    // instead falls back to the A16 route below, so the flag degrades gracefully on older cards
    // rather than refusing to start. The per-weight demotion and its diagnostic report the
    // fallback.
    if (options.ada_fp8 && !kFp8A8Sm89Built) {
        throw std::invalid_argument(
            "--ada-fp8 requires a build that includes CUDA architecture 89");
    }
    for (qwen3_5::loading::PendingWeight& weight : b.weights) {
        if (weight.rank >= options.ranks) {
            throw std::logic_error("rank policies: no device for pipeline rank " +
                                   std::to_string(weight.rank));
        }
        const int cc        = ops::device_compute_capability(device.rank(weight.rank).device);
        const bool blackwell =
            ops::device_tier(device.rank(weight.rank).device) == ops::DeviceTier::Blackwell;
        // A Blackwell rank keeps every permission the build and the artifact gave it. Elsewhere the
        // FP8 A8 permission runs only with --ada-fp8 on an sm_89 rank, and the NVFP4 A4 permission
        // nowhere, as a 120a route.
        const bool sm89_a8 =
            options.ada_fp8 && cc == ops::kSm89ComputeCapability;
        for (qwen3_5::WeightUse& use : weight.uses) {
            if (use.policy == ops::LinearPolicy::AllowA4) {
                ++nvfp4_a4_demoted;
                use.policy = ops::LinearPolicy::A16Only;
            } else if (use.policy == ops::LinearPolicy::AllowA8) {
                if (blackwell || sm89_a8) {
                    ++fp8_a8_kept;
                } else {
                    ++fp8_a8_demoted;
                    use.policy = ops::LinearPolicy::A16Only;
                }
            }
        }
    }
#endif
    if (diagnostics && (fp8_a8_kept || fp8_a8_demoted || nvfp4_a4_kept || nvfp4_a4_demoted)) {
        // One line per load: the activation policy the stored weights actually run with on this
        // build. "demoted 0" on an 89 build with --ada-fp8 is the FP8 A8 route live; a build
        // without the unit, or a load without the flag, demotes every stored A8 permission.
        ninfer::runtime::publish_diagnostic(
            *diagnostics, ninfer::DiagnosticLevel::Info,
            "activation policy: FP8-E4M3 A8 kept %zu use(s), demoted to A16 %zu; "
            "NVFP4 A4 kept %zu, demoted %zu",
            fp8_a8_kept, fp8_a8_demoted, nvfp4_a4_kept, nvfp4_a4_demoted);
    }
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    const auto blocks    = moe_blocks(weights, mtp_weights);
    const auto pieces    = host_expert_pieces(blocks, reader, pending);
    order_pinned_experts(materialization, device, reader,
                         config.latent_moe ? kLatentProfileFamily : kExpertProfileFamily, pieces,
                         options.expert_pinning);
    auto backing = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes    = options.expert_host_bytes,
         .locked_after_bytes   = options.expert_locked_bytes,
         .device_shortage_hint =
             qwen3_5::loading::device_experts_hint(options.experts, !config.dense())});
    auto bound   = qwen3_5::loading::resolve_weights(std::move(pending), backing);
    std::optional<qwen3_5::VisionOverlayLayout> vision_overlay;
    if (vision_weights && options.vision_overlay) {
        vision_overlay = qwen3_5::loading::vision_overlay_layout(*vision_weights, bound,
                                                                 backing.pinned_block());
    }
    LoadOptions settled = options;
    settle_host_experts(blocks, pieces, settled, backing);
    auto model           = std::unique_ptr<Model>(
        new Model(std::move(config), std::move(settled), std::move(weights), std::move(stages),
                  std::move(bound), std::move(resources), std::move(info), std::move(backing)));
    model->files_          = std::move(files);
    model->replicas_       = qwen3_5::AuxiliaryReplicas(model->bound_, device);
    // The Uses of a block's first STQ expert name the bases of all its experts.
    const auto expert_tables = [&](const MoeWeights& moe, std::size_t rank) {
        if (!moe.input_basis) { return; }
        for (const auto& basis : {*moe.input_basis, *moe.middle_basis}) {
            model->replicas_.add(model->bound_, basis, rank, device);
        }
    };
    for (std::size_t i = 0; i < model->weights_.layers.size(); ++i) {
        expert_tables(model->weights_.layers[i].moe, model->stages_.placement(i).stage);
    }
    if (mtp_weights) { expert_tables(mtp_weights->layer.moe, model->head_rank()); }
    model->vision_config_  = std::move(vision_config);
    model->vision_weights_ = std::move(vision_weights);
    model->vision_overlay_ = std::move(vision_overlay);
    model->mtp_config_     = std::move(mtp_config);
    model->mtp_weights_    = std::move(mtp_weights);
    model->dflash2_config_  = std::move(dflash2_config);
    model->dflash2_weights_ = std::move(dflash2_weights);
    if (!options.dmtp.empty()) {
        model->dmtp_ =
            std::make_unique<DmtpModel>(options.dmtp, device, observer, reader.weights());
    }
    if (!options.dspine.empty()) {
        model->dspine_ = dspine::load_model(options.dspine, device, observer, {}, reader.weights());
    }
    model->shares_         = std::move(shares);
    return model;
}

} // namespace ninfer::models::qwen4_exp
