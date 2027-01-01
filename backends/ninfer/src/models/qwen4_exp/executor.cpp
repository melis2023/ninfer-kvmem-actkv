#include "models/qwen4_exp/executor.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "models/qwen4_exp/verification.h"
#include "models/qwen4_exp/expert_budget.h"
#include "models/qwen4_exp/streamed_kv_policy.h"

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/elastic_buffer.h"
#include "core/gdn_replay_records.h"
#include "core/host_worker_pool.h"
#include "core/image_blocks.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/mapped_host_copy.h"
#include "core/paged_kv_view.h"
#include "core/pdl_scope.h"
#include "core/paged_kv_storage.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/sealed_kv.h"
#include "core/stage_link.h"
#include "core/tensor_parallel.h"
#include "core/weight_view.h"
#include "ninfer/ops/target_logprobs.h"
#include "models/qwen4_exp/dflash2.h"
#include "models/qwen4_exp/dmtp.h"
#include "models/qwen4_exp/draft_mentions.h"
#include "models/dspine/drafter.h"
#include "models/dspine/dspine2.h"
#include "models/dspine/dspine2_kernels.h"
#include "models/qwen4_exp/ngram_hash.h"
#include "models/qwen4_exp/ngram_draft_prefetch.h"
#include "models/expert_profile.h"
#include "models/qwen4_exp/expert_misses.h"
#include "models/qwen4_exp/expert_stream.h"
#include "models/qwen4_exp/ngram_table.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/stq_experts.h"
#include "models/qwen3_5/program/vision_wave_plan.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/kv_cache_seal.h"
#include "ninfer/ops/kv_stream.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/loop.h"
#include "ninfer/ops/moe_expert_prefetch.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/moe_route.h"
#include "ninfer/ops/mtp_round.h"
#include "ninfer/ops/ngram_rows.h"
#include "ninfer/ops/ple_inject.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/qsa_indexer.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/request.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/sparse_attention.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/weight_input.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/moe_experts/stq_rows.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"
#include "ops/sparse_attention/sealed.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::int32_t kAlign = 256;
// The most sequences whose verifications run from graphs together (plan_batch_widths).
constexpr std::size_t kBatchGraphRows = kMaximumSpeculativeRows;
// Tensor parallelism: a prompt chunk wider than this runs in pieces of this many columns from its
// first, the last one the rest, so that one piece's exchanges cross while the next piece computes
// (run_tensor_pieces) and the chunk computes what chunks of this width do. Pieces of 512 lost more
// to their narrower projections and expert calls than the overlap gained.
constexpr std::int32_t kTensorPieceColumns = 1024;
// The widest prompt chunk, cut into at most TensorParallelExchange::kPieces pieces.
constexpr std::uint32_t kMaxChunk = 4096;
static_assert((kMaxChunk + kTensorPieceColumns - 1) / kTensorPieceColumns <=
              TensorParallelExchange::kPieces);
// With device experts, bound the indexer's workspace to the scores of 1,024 queries over 262,144
// positions, whatever the KV residency. Longer contexts use fewer queries per span through the
// native window. Spans keep each query's scoring route and selection. Host and disk experts score
// the whole call at once.
constexpr std::size_t kDeviceExpertSelectBytes =
    std::size_t(1024) * (262144 / 4 + 1) * sizeof(std::int32_t);
// The narrowest prompt call whose indexer launches end at the blocks its last query sees; a
// narrower call is as wide as a verification, whose Graphs replay at later positions.
constexpr std::uint32_t kPromptSelectTokens = 64;

// Zero bytes after every device slot's down matrix (see expert_stream.cpp and moe_experts_gguf).
constexpr std::uint64_t kSlotTail = 256;

std::uint64_t round_up(std::uint64_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

// A logical projection's output rows, from one or more native operands: contiguous runs of one
// parent are fused into one operand, other parts write their rows separately.
struct Projection {
    struct Piece {
        ops::SingleProjectionWeight weight;
        std::int32_t row  = 0;
        std::int32_t rows = 0;
    };

    std::vector<Piece> pieces;
    std::int32_t rows = 0;
    std::int32_t k    = 0;
};

Projection make_projection(const std::vector<ops::WeightInput>& inputs) {
    Projection out;
    std::size_t begin = 0;
    while (begin < inputs.size()) {
        std::size_t end = begin + 1;
        while (end < inputs.size() && ops::joins(std::span<const ops::WeightInput>(
                                          inputs.data() + begin, end + 1 - begin))) {
            ++end;
        }
        const std::span<const ops::WeightInput> run(inputs.data() + begin, end - begin);
        Projection::Piece piece{ops::prepare_linear_weight(run), out.rows, 0};
        piece.rows = piece.weight.weight.n;
        if (out.k == 0) { out.k = piece.weight.weight.k; }
        if (piece.weight.weight.k != out.k) {
            throw std::invalid_argument("projection parts read different input widths");
        }
        out.rows += piece.rows;
        out.pieces.push_back(std::move(piece));
        begin = end;
    }
    return out;
}

Projection make_projection(const Model& model, std::initializer_list<WeightId> ids) {
    std::vector<ops::WeightInput> inputs;
    for (const WeightId id : ids) { inputs.push_back(model.input(id)); }
    return make_projection(inputs);
}

std::size_t projection_workspace(const Projection& p, std::int32_t tokens, bool fp32_out = false) {
    std::size_t bytes = 0;
    for (const auto& piece : p.pieces) {
        std::size_t need = ops::linear_workspace_capacity_bytes(
            piece.weight.weight.qtype, piece.rows, p.k, piece.weight.policy, 1, tokens);
        if (p.pieces.size() > 1) {
            need += round_up(std::uint64_t(piece.rows) * tokens * (fp32_out ? 4 : 2));
        }
        bytes = std::max(bytes, need);
    }
    return bytes;
}

[[nodiscard]] bool gguf_projection(const Projection& p);

// The most columns of one call of a projection that is not all GGUF which give every column the
// bits of a call of that column alone (ops::linear_columns_alone), at most kVectorTokens.
[[nodiscard]] std::int32_t alone_columns(const Projection& p) {
    for (std::int32_t n = kVectorTokens; n > 1; n /= 2) {
        if (std::all_of(p.pieces.begin(), p.pieces.end(), [&](const Projection::Piece& piece) {
                return ops::linear_columns_alone(piece.weight.weight, n);
            })) {
            return n;
        }
    }
    return 1;
}

// out (BF16 [p.rows, T]) <- the projection of x (BF16 [p.k, T]). In an exact wide verification
// (ops::detail::GgufColumnsAlone), where a GGUF projection's columns keep a decode step's bits at
// any width, a projection of another format takes calls of alone_columns.
void project(const Projection& p, const Tensor& x, Tensor& out, WorkspaceArena& workspace,
             cudaStream_t stream) {
    const std::int32_t t = x.ne[1];
    if (t > kVectorTokens && ops::detail::gguf_columns_alone() && !gguf_projection(p)) {
        const std::int32_t step = alone_columns(p);
        for (std::int32_t c = 0; c < t; c += step) {
            const std::int32_t n = std::min(step, t - c);
            const Tensor xc = x.slice(1, c, n);
            Tensor oc       = out.slice(1, c, n);
            project(p, xc, oc, workspace, stream);
        }
        return;
    }
    if (p.pieces.size() == 1) {
        ops::linear(x, p.pieces.front().weight.weight, out, p.pieces.front().weight.policy,
                    workspace, stream);
        return;
    }
    std::vector<ops::LinearInto> into;
    into.reserve(p.pieces.size());
    for (const auto& piece : p.pieces) {
        into.push_back({.weight = &piece.weight.weight,
                        .out    = &out,
                        .policy = piece.weight.policy,
                        .row    = piece.row});
    }
    ops::linear_together(x, into, workspace, stream);
}

// One of several projections of one input and the BF16 [p.rows, T] it writes (project_together).
struct ProjectionInto {
    const Projection* projection = nullptr;
    Tensor* out                  = nullptr;
};

[[nodiscard]] bool gguf_projection(const Projection& p) {
    return std::all_of(p.pieces.begin(), p.pieces.end(), [](const Projection::Piece& piece) {
        return is_gguf(piece.weight.weight.qtype);
    });
}

// Whether a projection takes a group of a pass's one-token parts in one call: a GGUF projection,
// which then reads its weights once instead of once a sequence, and a projection whose operands'
// kernels do the same (ops::linear_columns_together).
[[nodiscard]] bool columns_together(const Projection& p) {
    if (gguf_projection(p)) { return true; }
    return std::all_of(p.pieces.begin(), p.pieces.end(), [](const Projection::Piece& piece) {
        return ops::linear_columns_together(piece.weight.weight, kVectorTokens);
    });
}

// More than kVectorTokens decode tokens of a pass in a row (a column each) take such a projection
// in calls of up to this many columns, on the route of that width, instead of kVectorTokens.
// Measured at 48 requests of Qwen4-35B-A3B on an RTX 5090: a Q8 or BF16 projection 16 of 16, 24
// and 64 (tok/s 1,245, 829, 952; 1,117 in eights), a GGUF one 64 of 32 and 64.
constexpr std::int32_t kWideColumnsPlain = 16;
constexpr std::int32_t kWideColumnsGguf  = 64;
[[nodiscard]] std::int32_t wide_columns(const Projection& p) {
    return gguf_projection(p) ? kWideColumnsGguf : kWideColumnsPlain;
}

// Each out <- its projection of x (BF16 [k, T]). The GGUF projections run as one gguf_project,
// which quantizes x to q8_1 once for all of their parts and gives each part's rows what a call of
// its own gives them; a projection of another format (a BF16 gate or indexer) takes a call of its
// own.
void project_together(std::span<const ProjectionInto> list, const Tensor& x,
                      WorkspaceArena& workspace, cudaStream_t stream) {
    std::vector<ops::detail::GgufProduct> products;
    const auto together = [](const Projection::Piece& piece) {
        return is_gguf(piece.weight.weight.qtype) || is_stq(piece.weight.weight.qtype);
    };
    for (const ProjectionInto& into : list) {
        if (!std::ranges::all_of(into.projection->pieces, together)) {
            project(*into.projection, x, *into.out, workspace, stream);
            continue;
        }
        if (into.projection->k != x.ne[0]) {
            throw std::invalid_argument("projections of one input read its width");
        }
        for (const auto& piece : into.projection->pieces) {
            products.push_back({.weight   = &piece.weight.weight,
                                .out      = into.out,
                                .row      = piece.row,
                                .f32      = into.out->dtype == DType::FP32
                                                ? static_cast<float*>(into.out->data)
                                                : nullptr,
                                .f32_rows = into.out->dtype == DType::FP32 ? into.out->ne[0] : 0});
        }
    }
    ops::detail::gguf_project(x, products, workspace, stream);
}

// The workspace project_together needs for these projections at up to `tokens` columns.
std::size_t projections_workspace(std::initializer_list<const Projection*> list,
                                  std::int32_t tokens,
                                  std::span<const Projection* const> fp32_outputs = {}) {
    std::size_t bytes = 0;
    std::vector<ops::detail::GgufShape> shapes;
    for (const Projection* p : list) {
        const bool fp32 =
            std::find(fp32_outputs.begin(), fp32_outputs.end(), p) != fp32_outputs.end();
        bytes = std::max(bytes, projection_workspace(*p, tokens, fp32));
        const auto grouped = [](const Projection::Piece& piece) {
            return is_gguf(piece.weight.weight.qtype) || is_stq(piece.weight.weight.qtype);
        };
        if (!std::ranges::all_of(p->pieces, grouped)) { continue; }
        for (const auto& piece : p->pieces) {
            shapes.push_back({piece.weight.weight.qtype, piece.rows, p->k});
        }
    }
    return shapes.empty()
               ? bytes
               : std::max(bytes, ops::detail::gguf_project_workspace_bytes(shapes, 1, tokens));
}

Tensor direct(const Model& model, WeightId id, std::initializer_list<std::int32_t> shape,
              DType dtype = DType::BF16) {
    const auto& view = model.weight(id).view;
    Tensor tensor    = weight_tensor(view, shape);
    if (tensor.dtype != dtype) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as " +
                                    (dtype == DType::BF16  ? "bf16"
                                     : dtype == DType::I32 ? "int32"
                                                           : "fp32"));
    }
    return tensor;
}

// The Vision tower's native operands, prepared as the Qwen3.5 Program prepares them.
qwen3_5::execution::VisionParameters vision_parameters_for(const Model& model,
                                                           const qwen3_5::VisionWeights& w) {
    const auto linear = [&](WeightId id) { return ops::prepare_linear_weight(model.input(id)); };
    const auto tensor = [&](WeightId id) {
        const auto& view = model.weight(id).view;
        if (view.shape.size() == 1) {
            return weight_tensor(view, {static_cast<std::int32_t>(view.shape[0])});
        }
        return weight_tensor(view, {static_cast<std::int32_t>(view.shape[1]),
                                    static_cast<std::int32_t>(view.shape[0])});
    };
    const auto norm = [&](const qwen3_5::NormWeights& n) {
        return qwen3_5::execution::NormParameters{tensor(n.weight), tensor(n.bias)};
    };
    // The query, key and value biases form one bank, as the fused QKV projection reads them.
    const auto joined = [&](std::array<WeightId, 3> ids) {
        WeightView view;
        std::uint64_t count = 0;
        for (const WeightId id : ids) {
            const auto& input = model.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    throw std::invalid_argument("Vision QKV biases must be one contiguous bank");
                }
                view.parts.push_back(part);
            }
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    };
    qwen3_5::execution::VisionParameters out;
    out.patch_embedding      = linear(w.patch_embedding);
    out.patch_embedding_bias = tensor(w.patch_embedding_bias);
    out.position_embedding   = tensor(w.position_embedding);
    for (const auto& layer : w.layers) {
        const std::array qkv{model.input(layer.query), model.input(layer.key),
                             model.input(layer.value)};
        out.layers.push_back({norm(layer.norm1), norm(layer.norm2),
                              ops::prepare_linear_weight(qkv),
                              joined({layer.query_bias, layer.key_bias, layer.value_bias}),
                              linear(layer.output), linear(layer.fc1), linear(layer.fc2),
                              tensor(layer.output_bias), tensor(layer.fc1_bias),
                              tensor(layer.fc2_bias)});
    }
    out.merger_norm     = norm(w.merger_norm);
    out.merger_fc1      = linear(w.merger_fc1);
    out.merger_fc2      = linear(w.merger_fc2);
    out.merger_fc1_bias = tensor(w.merger_fc1_bias);
    out.merger_fc2_bias = tensor(w.merger_fc2_bias);
    return out;
}

struct HcPlan {
    Tensor norm;
    ops::HyperConnectionMatrix down, up, inject, prefill_inject;
    bool unit_offset = true;

    [[nodiscard]] ops::HyperConnectionWeights weights(bool prefill = false) const {
        return {&norm, down, up, prefill && prefill_inject.data ? prefill_inject : inject,
                unit_offset};
    }
};

// The 12-bit blocks the hyper-connection kernels read at a hidden width.
constexpr QType hc_coded_format(std::int64_t hidden) {
    return hidden == 2048 ? QType::BF16_C12_G256 : QType::BF16_C12_G320;
}

// A hyper-connection matrix as stored: ggml Q8_0 blocks, BF16 words or their 12-bit blocks.
ops::HyperConnectionMatrix hc_matrix(const Model& model, const TextConfig& c, WeightId id,
                                     std::initializer_list<std::int32_t> shape) {
    const Weight w = native_weight(model.weight(id).view);
    if (w.qtype == QType::GGUF_Q8_0) {
        return {w.qdata, ops::HyperConnectionMatrix::Format::Q8_0};
    }
    if (coded_bf16_block_shape(w.qtype).elements != 0) {
        if (w.qtype != hc_coded_format(c.hidden_size)) {
            throw std::invalid_argument("a 12-bit hyper-connection matrix has blocks of another "
                                        "hidden width");
        }
        return {w.qdata, ops::HyperConnectionMatrix::Format::BF16_C12};
    }
    return {direct(model, id, shape).data, ops::HyperConnectionMatrix::Format::BF16};
}

HcPlan make_hc(const Model& model, const HyperConnectionWeights& w, const TextConfig& c) {
    const auto width = static_cast<std::int32_t>(c.hc_count * c.hidden_size);
    const auto low   = static_cast<std::int32_t>(c.hc_lowrank);
    HcPlan out;
    out.norm        = direct(model, w.norm, {width}, c.fp32_direct ? DType::FP32 : DType::BF16);
    out.unit_offset = c.norm_unit_offset;
    out.down        = hc_matrix(model, c, w.down, {width, low});
    out.up          = hc_matrix(model, c, w.up, {low, width});
    if (w.inject) {
        out.inject = hc_matrix(model, c, *w.inject, {width, static_cast<std::int32_t>(c.hc_count)});
    }
    if (w.prefill_inject) {
        out.prefill_inject =
            hc_matrix(model, c, *w.prefill_inject, {width, static_cast<std::int32_t>(c.hc_count)});
    }
    return out;
}

// A Gated DeltaNet mixer's operands: every head, or a tensor-parallel rank's key heads with the
// value heads that read them.
struct GdnPlan {
    Projection qkv, z, a, b, output;
    Tensor convolution, a_log, dt_bias, norm;
    std::int32_t key_heads = 0, value_heads = 0;
};

// A sparse-attention mixer's operands: every KV head, or a tensor-parallel rank's with their query
// heads (the indexer whole either way).
struct QsaPlan {
    Projection query, gate, key, value, index, output;
    Tensor query_norm, key_norm, index_query_norm, index_key_norm;
    std::int32_t kv_heads = 0;
};

struct PlePlan {
    Projection key, value;
    Tensor norm_key, norm_query, norm_conv, convolution;
};

// Dense Qwen4's MLP on its rank: gate and up as one GGUF parent (one SwiGLU call that quantizes
// its input once) or as two operands (the two-parent SwiGLU, which takes any stored format and
// shape: a tensor-parallel rank's run of the rows, NInfer's own formats), and down. `rows` is the
// middle width the rank holds.
struct DensePlan {
    ops::SingleProjectionWeight gate_up; // the joined parent, or the gate alone beside `up`
    std::optional<ops::SingleProjectionWeight> up;
    ops::SingleProjectionWeight down;
    std::int32_t rows = 0;
};

// The workspace a DensePlan's call of up to `tokens` columns needs, its activation aside.
std::size_t dense_workspace(const DensePlan& d, std::int32_t tokens) {
    const Weight& gu   = d.gate_up.weight;
    const std::size_t swiglu =
        d.up ? ops::linear_swiglu_pair_workspace_capacity_bytes(gu.qtype, d.up->weight.qtype, gu.n,
                                                                gu.k, d.gate_up.policy, 1, tokens)
             : ops::linear_swiglu_workspace_capacity_bytes(gu.qtype, gu.n, gu.k, d.gate_up.policy,
                                                           1, tokens);
    const Weight& down = d.down.weight;
    return std::max(swiglu, ops::linear_workspace_capacity_bytes(down.qtype, down.n, down.k,
                                                                 d.down.policy, 1, tokens));
}

// One projection of every expert of a layer, as a device table of expert base pointers on the
// layer's device.
struct ExpertTable {
    QType format           = QType::GGUF_Q8_0;
    std::int64_t row_bytes = 0;
    std::int32_t rows      = 0;
    std::vector<const void*> pointers; // each expert's rows where the artifact put them
    std::vector<const void*> device_pointers; // device aliases for pinned host experts, if any
    // Per-expert bytes where experts differ in width (STQ); empty for a uniform bank.
    std::vector<std::int64_t> sizes;
    // The device table, which every visit of the layer (a loop adapter's passes) reads, and which
    // the expert cache and stream rewrite as experts move.
    std::shared_ptr<DeviceBuffer> table;
    bool aligned16 = false;

    [[nodiscard]] std::int64_t bytes_of(std::size_t expert) const {
        return sizes.empty() ? std::int64_t(rows) * row_bytes : sizes[expert];
    }

    [[nodiscard]] std::int64_t slot_bytes() const {
        std::int64_t out = 0;
        if (sizes.empty()) {
            out = std::int64_t(rows) * row_bytes;
        } else {
            for (const std::int64_t size : sizes) { out = size > out ? size : out; }
        }
        return out;
    }

    [[nodiscard]] void* table_p() const { return table ? table->p : nullptr; }

    // A null entry (another rank's expert, or one in the artifact's files) is never read.
    void seal() {
        const auto& entries = device_pointers.empty() ? pointers : device_pointers;
        aligned16 = std::any_of(entries.begin(), entries.end(),
                                [](const void* pointer) { return pointer != nullptr; }) &&
                    std::all_of(entries.begin(), entries.end(), [](const void* pointer) {
                        return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
                    });
    }

    [[nodiscard]] ops::GgufExpertTable view() const {
        return {format, static_cast<const void* const*>(table_p()), row_bytes, aligned16};
    }
};

ExpertTable make_table(const Model& model, std::span<const WeightId> ids,
                       bool pinned_experts = false) {
    ExpertTable out;
    std::vector<const void*> pointers;
    std::vector<const void*> device_pointers;
    for (const WeightId id : ids) {
        const Weight w = native_weight(model.weight(id).view);
        if (!is_gguf(w.qtype)) {
            throw std::invalid_argument(model.weight(id).name +
                                        ": the expert kernels take GGUF block banks");
        }
        const auto block       = gguf_block_shape(w.qtype);
        const std::int64_t row = std::int64_t(w.k / block.elements) * block.bytes;
        if (pointers.empty()) {
            out.format    = w.qtype;
            out.row_bytes = row;
        } else if (w.qtype != out.format || row != out.row_bytes) {
            throw std::invalid_argument(model.weight(id).name +
                                        ": every expert of a bank must share its block type");
        }
        pointers.push_back(w.qdata);
        if (pinned_experts) {
            const auto* alias = model.pinned_device_alias(w.qdata, std::size_t(row) * std::size_t(w.n));
            if (!alias) { throw std::runtime_error("host expert is outside the pinned block"); }
            device_pointers.push_back(alias);
        }
        out.rows = w.n;
    }
    out.table = std::make_shared<DeviceBuffer>(pointers.size() * sizeof(void*));
    const auto& device_entries = pinned_experts ? device_pointers : pointers;
    out.table->copy_from_host(device_entries.data(), device_entries.size() * sizeof(void*));
    out.pointers = std::move(pointers);
    out.device_pointers = std::move(device_pointers);
    out.seal();
    return out;
}

// Tensor parallelism: the table of the experts `rank` holds, the other entries null (never read).
ExpertTable make_rank_table(const Model& model, std::span<const WeightId> ids, std::size_t rank) {
    ExpertTable out;
    std::vector<const void*> pointers(ids.size(), nullptr);
    for (std::size_t e = 0; e < ids.size(); ++e) {
        const auto& bound = model.weight(ids[e]);
        if (bound.rank != rank) { continue; }
        const Weight w = native_weight(bound.view);
        if (!is_gguf(w.qtype)) {
            throw std::invalid_argument(bound.name + ": tensor parallelism takes GGUF block banks");
        }
        const auto block       = gguf_block_shape(w.qtype);
        const std::int64_t row = std::int64_t(w.k / block.elements) * block.bytes;
        if (out.row_bytes == 0) {
            out.format    = w.qtype;
            out.row_bytes = row;
        } else if (w.qtype != out.format || row != out.row_bytes) {
            throw std::invalid_argument(bound.name +
                                        ": every expert of a bank must share its block type");
        }
        pointers[e] = w.qdata;
        out.rows    = w.n;
    }
    out.table = std::make_shared<DeviceBuffer>(pointers.size() * sizeof(void*));
    out.table->copy_from_host(pointers.data(), pointers.size() * sizeof(void*));
    out.pointers = std::move(pointers);
    out.seal();
    return out;
}

// A layer's table for experts that stay in the artifact's files: every entry null until the
// expert stream makes the expert resident. Host experts that the pinned block holds in part have
// entries for its experts; the expert cache makes the others resident.
ExpertTable make_located_table(std::span<const ExpertLocation> locations) {
    ExpertTable out;
    for (const auto& location : locations) {
        if (out.row_bytes == 0) {
            out.format    = location.format;
            out.row_bytes = location.row_bytes;
            out.rows      = location.rows;
        } else if (location.format != out.format || location.row_bytes != out.row_bytes ||
                   location.rows != out.rows) {
            throw std::invalid_argument("every expert of a bank must share its block type");
        }
    }
    for (const auto& location : locations) {
        out.pointers.push_back(location.pinned);
        out.device_pointers.push_back(location.pinned_device != nullptr ? location.pinned_device
                                                                        : location.pinned);
    }
    out.table = std::make_shared<DeviceBuffer>(out.device_pointers.size() * sizeof(void*));
    out.table->copy_from_host(out.device_pointers.data(),
                              out.device_pointers.size() * sizeof(void*));
    out.seal();
    return out;
}

// A layer's table for streamed row-scaled FP8 experts: the expert stream writes the native kernel's
// Weight operands here as experts become resident in its slots; every other entry is a default
// Weight. Both activation policies read the same codes and row scales.
ExpertTable make_located_fp8_table(std::span<const ExpertLocation> locations) {
    ExpertTable out;
    for (const auto& location : locations) {
        if (location.format != QType::FP8_E4M3FN_ROW_BF16 || location.scale_bytes == 0) {
            throw std::invalid_argument(
                "a disk-resident FP8 bank must be row-scaled and carry its scale plane");
        }
        if (out.row_bytes == 0) {
            out.format    = location.format;
            out.row_bytes = location.row_bytes;
            out.rows      = location.rows;
        } else if (location.row_bytes != out.row_bytes || location.rows != out.rows) {
            throw std::invalid_argument("every expert of a bank must share its block type");
        }
    }
    out.pointers.assign(locations.size(), nullptr);
    const std::vector<Weight> nulls(locations.size());
    out.table = std::make_shared<DeviceBuffer>(locations.size() * sizeof(Weight));
    out.table->copy_from_host(nulls.data(), nulls.size() * sizeof(Weight));
    return out;
}

// The table of a layer's STQ experts from their bound weights `ids`, which lie in pinned host
// memory with `pinned_experts`, or without them from their places in the files, null until the
// expert cache or stream makes an expert resident. `bank` receives their formats and norms.
ExpertTable make_stq_table(const Model& model, std::span<const WeightId> ids,
                           std::span<const ExpertLocation> locations, bool pinned_experts,
                           StqBank& bank) {
    ExpertTable out;
    const auto add = [&](QType format, std::int32_t rows, std::uint64_t norms, const void* host,
                         const void* on_device) {
        if (out.pointers.empty()) {
            out.format = format;
            out.rows   = rows;
        }
        bank.formats.push_back(format);
        bank.norms.push_back(norms);
        out.pointers.push_back(host);
        out.sizes.push_back(static_cast<std::int64_t>(norms) + 2 * std::int64_t(rows));
        if (pinned_experts || ids.empty()) { out.device_pointers.push_back(on_device); }
    };
    for (const WeightId id : ids) {
        const Weight w = native_weight(model.weight(id).view);
        if (!is_stq(w.qtype)) {
            throw std::invalid_argument(model.weight(id).name +
                                        ": a layer's experts are all STQ matrices or none");
        }
        const auto norms  = std::uint64_t(static_cast<const std::byte*>(w.scales) -
                                          static_cast<const std::byte*>(w.qdata));
        const void* alias = nullptr;
        if (pinned_experts) {
            alias = model.pinned_device_alias(w.qdata, norms + 2 * std::size_t(w.n));
            if (alias == nullptr) {
                throw std::runtime_error("host expert is outside the pinned block");
            }
        }
        add(w.qtype, w.n, norms, w.qdata, alias);
    }
    for (std::size_t e = 0; ids.empty() && e < locations.size(); ++e) {
        const ExpertLocation& at = locations[e];
        add(at.format, at.rows, at.norms, at.pinned,
            at.pinned_device != nullptr ? at.pinned_device : at.pinned);
    }
    const auto& entries = out.device_pointers.empty() ? out.pointers : out.device_pointers;
    out.table           = std::make_shared<DeviceBuffer>(entries.size() * sizeof(void*));
    out.table->copy_from_host(entries.data(), entries.size() * sizeof(void*));
    out.seal();
    return out;
}

// The up bank of STQ experts, whose up rows follow the gate rows in the gate bank: its experts have
// no bytes.
ExpertTable make_empty_table(const ExpertTable& gate) {
    ExpertTable out;
    out.format          = gate.format;
    out.pointers        = gate.pointers;
    out.device_pointers = gate.device_pointers;
    out.sizes.assign(gate.pointers.size(), 0);
    out.table = std::make_shared<DeviceBuffer>(gate.pointers.size() * sizeof(void*));
    out.table->fill(0);
    out.seal();
    return out;
}

// A latent MoE's encoder or decoder: the groups [begin, end) of `groups` as one bank of their equal
// runs of rows (all of them, or a tensor-parallel rank's), as a table of `groups` entries pointing
// at the runs' first rows, the other groups' null (never read).
ExpertTable make_group_table(const Model& model, WeightId id, std::uint32_t groups,
                             std::uint32_t begin, std::uint32_t end) {
    const Weight w = native_weight(model.weight(id).view);
    if (!is_gguf(w.qtype) || begin >= end || end > groups || w.n % (end - begin) != 0) {
        throw std::invalid_argument(model.weight(id).name +
                                    ": a latent projection takes a GGUF bank of whole groups");
    }
    const auto block = gguf_block_shape(w.qtype);
    ExpertTable out;
    out.format    = w.qtype;
    out.row_bytes = std::int64_t(w.k / block.elements) * block.bytes;
    out.rows      = static_cast<std::int32_t>(w.n / (end - begin));
    out.pointers.assign(groups, nullptr);
    for (std::uint32_t g = begin; g < end; ++g) {
        out.pointers[g] = static_cast<const std::byte*>(w.qdata) +
                          std::size_t(g - begin) * out.rows * out.row_bytes;
    }
    out.table = std::make_shared<DeviceBuffer>(out.pointers.size() * sizeof(void*));
    out.table->copy_from_host(out.pointers.data(), out.pointers.size() * sizeof(void*));
    out.seal();
    return out;
}

// Native operands retain the artifact's planes. The Program owns only these device tables.
struct NativeExpertTable {
    QType format = QType::BF16;
    bool integer_a8 = false;
    // The a16 fallback's row-scaled E4M3 bank: the kernel widens the stored codes exactly to BF16
    // in the fragment load and folds the row's scale into the FP32 accumulator (grouped_a16's
    // integer-format structure), on every target.
    bool e4m3_a16 = false;
    std::shared_ptr<DeviceBuffer> table; // shared by the layer's visits, as ExpertTable's
    std::vector<Weight> operands;
    [[nodiscard]] ops::NativeExpertTable view() const {
        return {format, static_cast<const Weight*>(table ? table->p : nullptr), integer_a8,
                e4m3_a16};
    }
};

NativeExpertTable make_native_table(const Model& model, std::span<const WeightId> ids,
                                    std::int32_t rows, std::int32_t columns) {
    NativeExpertTable out;
    auto& operands = out.operands;
    operands.reserve(ids.size());
    for (const WeightId id : ids) {
        const auto input = model.input(id);
        const auto format = native_weight(input.weight, 0.0F, /*expert_bank=*/true).qtype;
        const bool fp8    = format == QType::FP8_E4M3FN_ROW_BF16;
        const bool a8     = format != QType::BF16 && input.policy != ops::LinearPolicy::A16Only;
        const bool integer_a8 = a8 && !fp8;
        const bool e4m3_a16   = fp8 && !a8;
        if (operands.empty()) {
            out.format     = format;
            out.integer_a8 = integer_a8;
            out.e4m3_a16   = e4m3_a16;
        } else if (format != out.format || integer_a8 != out.integer_a8 ||
                   e4m3_a16 != out.e4m3_a16) {
            throw std::invalid_argument(model.weight(id).name +
                                        ": native expert bank has mixed formats or policies");
        }
        operands.push_back(ops::prepare_native_expert(input, rows, columns, a8));
    }
    out.table = std::make_shared<DeviceBuffer>(operands.size() * sizeof(Weight));
    out.table->copy_from_host(operands.data(), operands.size() * sizeof(Weight));
    return out;
}

struct NativeMoePlan {
    NativeExpertTable gate, up, down, shared_gate, shared_up, shared_down;
    std::int32_t experts = 0;
    [[nodiscard]] ops::NativeMoeWeights banks() const {
        return {gate.view(), up.view(), down.view(), shared_gate.view(), shared_up.view(),
                shared_down.view(), experts};
    }
};

// Edge0's latent experts (TextConfig::latent_moe): the groups' encoders and decoders as tables of
// `groups` entries, the experts' group labels and the optional multipliers.
struct LatentPlan {
    ExpertTable encode, decode;
    Tensor labels, expert_scales, column_scale;
    std::int32_t width = 0, groups = 0;
};

struct MoePlan {
    Tensor router, shared_gate;
    Tensor expert_scales;
    ExpertTable gate, up, down, shared_gate_table, shared_up_table, shared_down_table;
    std::optional<NativeMoePlan> native;
    std::optional<LatentPlan> latent;
    // STQ experts: `gate` locates each one's joined gate and up rows, `up` nothing.
    std::shared_ptr<const StqExpertPlan> stq;
    // Device banks or disk experts' device slots, with zeros after the down banks; host experts
    // are read across the bus.
    bool device_resident = false;
    // Tensor parallelism: the routed experts [expert_begin, expert_end) the rank holds, the only
    // entries of its tables that are set; the shared expert's tables hold the rank's run of it. A
    // latent MoE's rank holds the layer's groups [group_begin, group_end) and the experts they
    // label (LatentWeights).
    bool share = false;
    std::uint32_t expert_begin = 0, expert_end = 0;
    std::uint32_t group_begin = 0, group_end = 0;
    bool iq1m_matrix = true; // ExecutorOptions::iq1m_matrix
    bool nvfp4_a4       = false; // ExecutorOptions::nvfp4_a4
    // ExecutorOptions::nvfp4_tc for experts that are all in the layer's device banks: a host or
    // disk placement keeps the integer products its CPU share reproduces.
    bool nvfp4_tc       = false;
    std::int32_t top = 0;
    std::int32_t hidden = 2560;  // TextConfig::hidden_size: 2560 or 2048

    // Row-scaled FP8 experts in the artifact's files or in pinned memory: the expert stream fills
    // the located tables with the native kernel's operands.
    [[nodiscard]] bool streamed_fp8() const noexcept {
        return native && gate.format == QType::FP8_E4M3FN_ROW_BF16;
    }

    [[nodiscard]] ops::GgufMoeWeights banks() const {
        ops::GgufMoeWeights out{gate.view(),
                                up.view(),
                                down.view(),
                                shared_gate_table.view(),
                                shared_up_table.view(),
                                shared_down_table.view(),
                                static_cast<std::int32_t>(gate.pointers.size()),
                                device_resident,
                                shared_gate_table.rows > 0 ? shared_gate_table.rows
                                : hidden == 2048           ? 512
                                                           : 640,
                                iq1m_matrix,
                                static_cast<const float*>(expert_scales.data),
                                hidden};
        for (ops::GgufExpertTable* table :
             {&out.gate, &out.up, &out.down, &out.shared_gate, &out.shared_up, &out.shared_down}) {
            table->a4 = nvfp4_a4;
        }
        out.top = top;
        out.tensor_core = nvfp4_tc;
        out.stq = stq ? &stq->weights : nullptr;
        return out;
    }
    // The latent call over `routed`'s routed and shared tables (banks(), pooled() or cached()).
    [[nodiscard]] ops::GgufLatentWeights latent_banks(const ops::GgufMoeWeights& routed) const {
        ops::GgufLatentWeights out;
        out.gate            = routed.gate;
        out.up              = routed.up;
        out.down            = routed.down;
        out.shared_gate     = routed.shared_gate;
        out.shared_up       = routed.shared_up;
        out.shared_down     = routed.shared_down;
        out.encode          = latent->encode.view();
        out.decode          = latent->decode.view();
        out.encode.a4       = nvfp4_a4;
        out.decode.a4       = nvfp4_a4;
        out.labels          = static_cast<const std::int32_t*>(latent->labels.data);
        out.expert_scales   = static_cast<const float*>(latent->expert_scales.data);
        out.column_scale    = static_cast<const float*>(latent->column_scale.data);
        out.width           = latent->width;
        out.groups          = latent->groups;
        out.experts         = routed.experts;
        out.shared_width    = routed.shared_width;
        out.device_resident = routed.device_resident;
        return out;
    }
    [[nodiscard]] ops::GgufLatentWeights latent_banks() const { return latent_banks(banks()); }
    // A wide call over a slot pool's table ([E] gate, [E] up, [E] down). Its entries are device
    // cache slots' planes, which start at 256-byte boundaries, or a pool bank's experts, each at
    // its index from a 256-byte boundary: a row stride of whole 16 bytes aligns every entry.
    [[nodiscard]] ops::GgufMoeWeights pooled(const void* const* table) const {
        ops::GgufMoeWeights out   = cached();
        const std::size_t experts = gate.pointers.size();
        out.gate.experts          = table;
        out.up.experts            = table + experts;
        out.down.experts          = table + 2 * experts;
        return out;
    }
    // A wide call over the expert cache's own tables whose pairs name cached experts only (the
    // staged misses' first stage): every entry it reads is a cache slot's plane, as in pooled().
    [[nodiscard]] ops::GgufMoeWeights cached() const {
        ops::GgufMoeWeights out = banks();
        out.gate.aligned16      = true;
        out.up.aligned16        = true;
        out.down.aligned16      = true;
        out.device_resident     = true;
        return out;
    }
};

// A loop visit's low-rank update of one projection (qwen3_5::LoopLoraWeights): down FP32 [K, R],
// up FP32 [R, N] (a query update's gate rows in up_gate) and the visit's gate rows.
struct LoraPlan {
    Tensor down, up, up_gate;
    ops::LowRankGate gate;

    [[nodiscard]] explicit operator bool() const noexcept { return down.data != nullptr; }
    [[nodiscard]] std::int32_t rank() const noexcept { return down.ne[1]; }
};

// A shared expert outside the routed call: its gate, up and down projections (a tensor-parallel
// rank's run of it), for a visit with updates of it or a shared expert stored in another format
// than GGUF blocks.
struct SharedExpertPlan {
    Projection gate, up, down;
};

// A loop adapter's work on one visit (docs/looped-qwen.md), on its rank's copy of the adapter.
struct VisitPlan {
    std::uint32_t pass = 0;
    // Before the visit: the stack becomes the anchor (pass 0's first core visit), or a later pass
    // enters from the anchor and the previous pass's exit (its first core visit), and then the
    // visit's cross-pass mixer updates it.
    bool anchor = false;
    struct Entry {
        Tensor state_norm, anchor_norm, down, up;
        ops::LoopGateRow state_gate, mix_gate;
        // The pass's mixers' down sides, in visit order (ops::loop_stack_mix_project).
        std::vector<ops::LoopMixDown> mixers;
        std::int32_t mixer_rank = 0; // their rank rows together
    };
    std::optional<Entry> entry;
    struct Mixer {
        Tensor up;
        ops::LoopGateRow kappa, gamma;
        std::int32_t rank_offset = 0; // its rows of the entry's u
        std::int32_t u_rows      = 0; // the rows of that u: Entry::mixer_rank
    };
    std::optional<Mixer> mixer;
    // After the visit: the stack is the pass's exit, which the next pass reads (exit), which pass 0
    // keeps as LoopCD's first reference (keep_first), or which LoopCD-Hidden extrapolates
    // (contrast, the last pass).
    bool exit = false, keep_first = false, contrast = false;
    std::array<LoraPlan, kLoopLoraRoles> lora;

    [[nodiscard]] const LoraPlan* update(LoopLoraRole role) const noexcept {
        const LoraPlan& l = lora[static_cast<std::size_t>(role)];
        return l ? &l : nullptr;
    }
    // The visit computes its shared expert itself, with updates of it.
    [[nodiscard]] bool shared_updates() const noexcept {
        return update(LoopLoraRole::SharedGate) != nullptr ||
               update(LoopLoraRole::SharedUp) != nullptr ||
               update(LoopLoraRole::SharedDown) != nullptr;
    }
};

struct LayerPlan {
    std::size_t rank = 0;
    // The stored layer the plan runs (a loop adapter's visits copy their layer's plan).
    std::uint32_t layer = 0;
    HcPlan attn_hc, mlp_hc;
    std::optional<GdnPlan> gdn;
    std::optional<QsaPlan> qsa;
    std::optional<PlePlan> ple;
    MoePlan moe;                    // empty where `dense` is set
    std::optional<DensePlan> dense; // dense Qwen4
    // A layer the loop adapter updates, or one with shared_projections: its shared expert's
    // projections.
    std::optional<SharedExpertPlan> shared_expert;
    // The shared expert's weights are not GGUF blocks (BF16 beside an Unsloth UD-Q8_K_XL
    // release's Q8_0 experts), which the expert kernels do not read: every call runs it through
    // its projections after the routed experts (add_shared_expert).
    bool shared_projections = false;
    // A looping run's visit with work of the adapter's.
    std::optional<VisitPlan> loop;

    [[nodiscard]] const LoraPlan* update(LoopLoraRole role) const noexcept {
        return loop ? loop->update(role) : nullptr;
    }
    [[nodiscard]] bool own_shared() const noexcept {
        return shared_projections || (loop && loop->shared_updates());
    }

    // Whether a call of `tokens` tokens runs the STQ shared expert in its routed experts' launches,
    // with the bits of the projections.
    [[nodiscard]] bool fused_shared(std::int32_t tokens) const {
        return shared_projections && moe.stq && !(loop && loop->shared_updates()) &&
               ops::moe_experts_gguf_decode_supported(moe.banks(), tokens) &&
               ops::moe_experts_stq_shared_supported(moe.banks());
    }
};

// One plane of a sparse-attention layer's paged KV, [leading, 64, heads, pages]: device memory,
// or pinned host memory the device addresses directly when the layer streams.
struct KvPlane {
    ElasticBuffer device;
    std::unique_ptr<PinnedHostBuffer> host;
    void* p             = nullptr;
    std::uint64_t bytes = 0;
};

// One sequence's mutable state of one layer, on that layer's device.
struct LayerState {
    // Null for a private plane. Otherwise slot zero owns the
    // backing allocation and every sequence reads it through its own table.
    LayerState* backing = nullptr;
    std::uint32_t slot = 0;
    Tensor ssm, conv;          // Gated DeltaNet: the sequence's slot of the pool
    std::array<KvPlane, 4> kv; // sparse attention: K, V and a quantized KV's K and V scales
    // With shared KV, the target index uses the very same page table.
    // Incomplete blocks and the MTP index stay private.
    bool paged_index = false;
    void* index_base() const { return paged_index ? backing->pooled.p : pooled.p; }

    ElasticBuffer pooled; // the indexer's pooled keys
    DeviceBuffer tail;    // and its incomplete block
    // A sealed KV's first and latest rows (core/sealed_kv.h): the keys' edge pages, then the
    // values'.
    DeviceBuffer edges;
    bool draft = false; // the MTP block's, whose KV has the planes of draft_kv_layout
    // A streamed layer (ExecutorOptions::kv_resident): `kv` lives in host memory and the device
    // keeps a pool of 4-position pages of the same planes, with its residency map.
    std::array<ElasticBuffer, 4> pool;
    // The pool's planes: `pool`, or with a shared pool (kv_resident_shared) the first sequence's.
    std::array<void*, 4> pool_at{};
    // The map: with a shared pool the first sequence's memory holds the slots' words and its own
    // table, every other sequence's only its table.
    DeviceBuffer map_memory;
    ops::KvStreamMap map;
    DeviceBuffer history; // PLE
};

struct SequenceState {
    std::uint32_t slot     = 0; // its index, and its slot of every Gated DeltaNet state pool
    std::uint32_t position = 0;
    NgramContext context;
    std::vector<LayerState> layers;
    // Tensor parallelism: every rank after the first's state of each layer, [rank - 1][layer]
    // (`layers` is rank 0's).
    std::vector<std::vector<LayerState>> rank_layers;
    // The MTP block (an executor with MTP drafts), on the head rank: its layer's state and the
    // target's stack at the sequence's last position (which the next cell pairs with the next
    // token). Whether the drafter (the MTP block, or the DFlash2 drafter's context ring) follows
    // the sequence's tokens, which a branch or a prompt that ends in media breaks.
    LayerState mtp;
    DeviceBuffer mtp_pending, mtp_scratch_tail;
    bool drafter_follows = true;
    // The loop adapter's LoopCD-Hidden is off for the sequence's tokens (Executor::set_loop_cd).
    bool loop_cd_off = false;
    // The last verify(): the n-gram context before it and the tokens it ran.
    NgramContext verify_context;
    std::vector<std::int32_t> verify_tokens;
    // A prompt's media (Vision): for each prompt position the column of its merged embedding, or
    // -1, and the prompt's RoPE positions, axis-major [3, tokens]; positions past them rotate at
    // their index plus rope_delta.
    std::vector<std::int32_t> media_columns, media_rope;
    std::int32_t rope_delta = 0;
};

// Consecutive layers on one rank, in pass order. The first segment also embeds the tokens, the
// segment on the head rank after the last layer also runs the final mixer and the head. A rank's
// first PLE layer starts a segment (`rows`) before which the pass uploads the n-gram rows, so the
// layers before it run while the rows are read. A run of layers splits into segments of
// kSegmentLayers layers, normally doubling each time: a captured segment is one CUDA Graph, and
// the device starts a graph only once its launch has submitted every node (about 1.8 us a kernel on
// a 4090: 2.9 ms for a 44-layer verification), so a short first graph lets the device run while the
// host launches the rest, and the longer ones after it are launched before it is done.
struct Segment {
    std::size_t rank  = 0;
    std::size_t begin = 0, end = 0; // layers
    bool embed = false, head = false, rows = false;
};

// The CUDA Graphs of one pass shape of a single sequence, or of a batch of several, which every
// sequence or batch of that size shares: a graph per segment (a decode step, a verification at one
// width) or one (a draft chain on one device with every expert there, a draft step). The first run
// is eager so lazy Op initialization happens outside capture. Later captures for different
// sequences update the same graphs, which read the pass inputs from the ranks' staged planes.
struct PassGraphs {
    bool eager = false; // never captured: the device had no room
    std::vector<DecodeGraphExecutable> graphs;
    std::span<const Segment> segment_plan; // also gives each graph's rank at teardown
    const SequenceState* sequence = nullptr; // the sequence a chain's graph runs
    std::vector<const SequenceState*> batch; // the sequences a pass's graphs run, by row
    std::uint32_t runs = 0;
};

// One wait for the n-gram rows on the stream of the rank that reads them: `wanted` completes when
// the layers before the PLE layer are done, `ready` when the rows are uploaded, so the time between
// them is the time the stream stood still.
struct StallEvents {
    cudaEvent_t wanted = nullptr, ready = nullptr;
    bool pending = false;
};

// One sequence's tokens within a pass: columns [column, column + count) of the activation planes.
// A prefill pass has one part; a batched decode pass has one single-token part per sequence. The
// per-token work (embedding, hyper-connections, MoE, head) runs over every column at once; the
// mixers and the PLE injection, which read and write a sequence's state, run part by part.
struct Part {
    SequenceState* sequence = nullptr;
    std::int32_t column     = 0;
    std::int32_t count      = 0;
    // Its first position past the sequence's: a branch after the prompt part of its pass.
    std::uint32_t offset = 0;
};

[[nodiscard]] bool bound_batch(const PassGraphs& shape, std::span<const Part> parts) {
    return !shape.graphs.empty() &&
           std::equal(shape.batch.begin(), shape.batch.end(), parts.begin(), parts.end(),
                      [](const SequenceState* sequence, const Part& part) {
                          return sequence == part.sequence;
                      });
}

// Columns [column, column + count) of a pass, which one or more parts hold.
struct ColumnRun {
    std::int32_t column = 0;
    std::int32_t count  = 0;
};

// Where a call keeps a loop adapter's pass states of its columns (FP32, column c at c): the anchor,
// the previous pass's exit and pass 0's (LoopCD's first reference), each [W, columns] for a stack
// W wide, and the products of a pass's mixers, [mixer rank, columns].
struct LoopPlanes {
    float* anchor   = nullptr;
    float* previous = nullptr;
    float* first    = nullptr;
    float* u        = nullptr;
    std::int32_t width = 0, u_rows = 0;

    // The planes of the call's columns from `column`.
    [[nodiscard]] LoopPlanes at(std::int32_t column) const {
        const auto shift = [&](float* p, std::int32_t rows) {
            return p != nullptr ? p + std::size_t(rows) * std::size_t(column) : nullptr;
        };
        return {shift(anchor, width), shift(previous, width), shift(first, width),
                shift(u, u_rows), width, u_rows};
    }
};

// Host inputs on their way to a rank, and the event after the last upload that reads them. A later
// pipeline stage reads a prompt chunk's inputs only as it gets to the chunk, when the first stage
// is already chunks ahead, so each takes turns with as many as the chunks under way.
struct StagedInputs {
    std::unique_ptr<PinnedHostBuffer> host;
    cudaEvent_t read = nullptr;
};

// The cells of an MTP pass (stage_mtp), and over pipeline stages their token embeddings, which rank
// 0 looks up as soon as its part of the chunk is done and the head rank takes when it gets to them.
struct StagedCells : StagedInputs {
    DeviceBuffer ids, scatter, rows; // rank 0
    cudaEvent_t embedded = nullptr;  // rank 0
};

// What one device holds for the layers it runs: activation planes sized for a full chunk and a
// scoped workspace.
struct RankState {
    DirectionState directions;
    std::size_t rank    = 0;
    cudaStream_t stream = nullptr;
    DeviceBuffer activations;
    std::unique_ptr<DeviceArena> workspace;
    DeviceBuffer block_table, sequence_tables;
    std::vector<StagedInputs> inputs; // in turn, a pass's at `turn`
    std::size_t turn   = 0;
    cudaEvent_t done   = nullptr;
    cudaEvent_t copied = nullptr; // its stack has been copied in from the previous rank
    cudaEvent_t routes = nullptr; // the last pass's routes reached the host
    // Tensor parallelism: rank 0's work so far, which every other rank's stream waits for at a
    // segment's start (and so joins its capture), and the rank's work, which rank 0's stream waits
    // for at the segment's end.
    cudaEvent_t fork = nullptr, join = nullptr;
    // Tensor parallelism: the rank's uploads of a pass (stage_inputs, stage_rows), which rank 0's
    // stream waits for before it replays the pass's graphs (fence_uploads).
    cudaEvent_t uploaded = nullptr;
    ops::GgufMoeSide side;        // the decode MoE's shared expert runs there concurrently
    // The weight read-ahead of a decode call (run_segment): the two lanes its launches alternate
    // between, the events that fork a lane from the rank's stream and join it at a segment's end,
    // the device word the launches take turns by, their count, and what one may read
    // (ops::weight_read_ahead_budget).
    std::array<cudaStream_t, 2> ahead{};
    cudaEvent_t ahead_fork = nullptr, ahead_join = nullptr;
    DeviceBuffer ahead_turn;
    unsigned ahead_launches   = 0;
    std::int64_t ahead_budget = 0;
    bool side_convolution = false; // this pass's convolution and recurrence run there
    bool gate_taken           = false; // the attention's merge applied the gate
    bool side_index           = false; // its index projects, pools and selects there
    bool raw_attention        = false; // its q and k await sparse_attention_enter
    bool side_gate        = false; // a sparse-attention pass's output gate projects there
    // Activation planes (capacity: prefill_chunk tokens).
    float* stack            = nullptr;
    std::int32_t* ids       = nullptr;
    std::int32_t* positions = nullptr; // the tokens' sequence indices: KV slots, causal order
    std::int32_t* rope      = nullptr; // their 1-D RoPE positions
    std::int32_t* mrope     = nullptr; // a media prompt's [T, 3] RoPE positions
    std::int32_t* scatter   = nullptr; // columns that take a Vision embedding
    void* mixed             = nullptr; // BF16 [H, T]
    float* inject           = nullptr; // [4, T]
    void* y                 = nullptr; // BF16 or FP32 [H, T]
    // Tensor parallelism: BF16 [H, T], a prompt piece's exchanged mixer output, which the experts'
    // exchange of an earlier piece (into y) must not overwrite before the piece's MoE reads it.
    void* mixer_out         = nullptr;
    void* a                 = nullptr; // generic planes
    void* b                 = nullptr;
    void* c                 = nullptr;
    void* d                 = nullptr;
    void* e                 = nullptr;
    void* f                 = nullptr;
    void* g                 = nullptr;
    float* route_weights    = nullptr;
    float* route_shared     = nullptr;
    std::int32_t* selected  = nullptr;
    std::int32_t* counts    = nullptr;
    std::int32_t* route_ids = nullptr; // a tensor-parallel rank's routes; rank 0 records its own
    std::int32_t* lanes     = nullptr; // LoopCD: each column's sequence slot
    void* rows              = nullptr; // staged n-gram rows
    // The n-gram embedding of a pass of up to kVectorTokens tokens and its projections, which the
    // side stream computes while the layers before the rank's first PLE layer run (project_rows):
    // BF16 [ple_embed_dim, T], [hc_count * H, T] and [H, T]. `projected` is that layer during such
    // a pass; the events order the side stream after the rank's uploads and the layer after it.
    void* ple_embedding        = nullptr;
    void* ple_key              = nullptr;
    void* ple_value            = nullptr;
    const LayerPlan* projected = nullptr;
    std::unique_ptr<DeviceArena> rows_workspace; // the side stream's own
    cudaEvent_t rows_fork = nullptr, rows_join = nullptr;
    void* logits            = nullptr; // head rank only
    // The Gated DeltaNet state of the rank's layers, one slot per sequence (gdn_local maps a layer
    // to its pool layer).
    ElasticBuffer gdn_backing;
    std::unique_ptr<LinearAttentionStatePool> gdn;
    DeviceBuffer slot_ids; // I32 [sequences] = 0, 1, ...: a sequence's pool slot on the device
    // A pass's slot of each column (I32 [sequences]), staged by the first layer that takes its
    // parts' recurrences in one launch (gdn_recurrences).
    DeviceBuffer part_slots;
    bool part_slots_staged = false;
    DeviceBuffer route_done; // the router's completion counter (moe_route), zero between calls
    // Speculative verification (an executor with drafts): the replay records of the rank's Gated
    // DeltaNet layers and their fold, each sparse-attention layer's indexer projections (BF16
    // [640, columns] per layer), the PLE layer's normalised convolution input (FP32
    // [10240, columns]), and scratch for the convolution window a verification must not advance.
    DeviceBuffer record_backing;
    std::optional<GdnReplayRecords> records;
    std::optional<ops::GdnReplayFoldPlan> fold;
    DeviceBuffer index_records, ple_records;
    DeviceBuffer conv_scratch;
    // Streamed sparse-attention layers: a prompt chunk reads one layer's whole KV from this
    // device copy (the four planes, every page), which holds `kv_staged`'s positions before
    // `kv_staged_end`; the layers of a span's attention phase keep it across the span's chunks.
    std::array<ElasticBuffer, 4> kv_staging;
    std::array<void*, 4> stage_planes{};
    // When the Vision window shares the text scratch and stage, this arena owns both.
    std::unique_ptr<DeviceArena> media_workspace;
    const LayerState* kv_staged = nullptr;
    std::uint32_t kv_staged_end = 0;
    // A looping loop adapter's pass states of a chunk's columns, on a rank that runs its core, and
    // LoopCD's weight of each sequence (FP32 [sequences]; zero turns it off).
    DeviceBuffer loop_backing, loop_omega;
    LoopPlanes loop;
};

// Where a span keeps a sequence's state (Executor::forward's cut): before chunk `chunk`, the first
// of its sequence past the cut, into `state`; no cut without a state.
struct SpanCut {
    std::size_t chunk       = 0;
    SequenceSnapshot* state = nullptr;
};

// The rows whose logits one head call of score() leaves.
constexpr std::uint32_t kScoreRows = 512;

// The masked drafter of a DFlash2 or a DSpine round. The two take the same calls over a ring of
// the target's features and leave the same drafts, candidates and probabilities
// (models/dspine/drafter.h), so the executor drives either through this.
class MaskedDrafter {
public:
    MaskedDrafter() = default;
    explicit MaskedDrafter(std::unique_ptr<DmtpDrafter> dmtp) : dmtp_(std::move(dmtp)) {}
    const DmtpDrafter* dmtp() const noexcept { return dmtp_.get(); }
    explicit MaskedDrafter(std::unique_ptr<DFlash2Drafter> dflash2)
        : dflash2_(std::move(dflash2)) {}
    MaskedDrafter(std::unique_ptr<dspine::Drafter> dspine,
                  std::vector<CyclicKVCacheLayerView> ring)
        : dspine_(std::move(dspine)), ring_(std::move(ring)) {}
    explicit MaskedDrafter(std::unique_ptr<dspine::DSpine2Runtime> dspine2)
        : dspine2_(std::move(dspine2)) {}

    explicit operator bool() const noexcept { return dflash2_ || dspine_ || dspine2_ || dmtp_; }
    // The executor calls it as it would a pointer to either drafter.
    const MaskedDrafter* operator->() const noexcept { return this; }

    [[nodiscard]] std::uint32_t taps() const {
        if (dmtp_) { return DmtpModel::taps.size(); }
        if (dspine2_) { return 8; }
        return dflash2_ ? dflash2_->taps() : dspine_->config().taps();
    }

    dspine::DSpine2Runtime* dspine2() const noexcept { return dspine2_.get(); }

    void materialize(const DFlash2ContextCall& call, WorkspaceArena& work,
                     cudaStream_t stream) const {
        if (dmtp_) { return dmtp_->materialize(call, work, stream); }
        if (dflash2_) {
            dflash2_->materialize(call, work, stream);
            return;
        }
        if (dspine2_) {
            dspine2_->materialize({.features  = call.features,
                                   .positions = call.positions,
                                   .counts    = call.counts,
                                   .lanes     = call.lanes,
                                   .min_count = call.min_count,
                                   .max_count = call.max_count},
                                  work, stream);
            return;
        }
        dspine_->materialize({.features  = call.features,
                              .positions = call.positions,
                              .counts    = call.counts,
                              .lanes     = call.lanes,
                              .min_count = call.min_count,
                              .max_count = call.max_count},
                             ring_, work, stream);
    }

    void propose(const DFlash2ProposalCall& call, WorkspaceArena& work, cudaStream_t stream) const {
        if (dflash2_) {
            dflash2_->propose(call, work, stream);
            return;
        }
        if (dspine2_) {
            dspine2_->propose({.anchors       = call.anchors,
                               .frontiers     = call.frontiers,
                               .valid_columns = call.valid_columns,
                               .lanes         = call.lanes,
                               .configs       = call.configs,
                               .batch         = call.batch,
                               .width         = call.width,
                               .drafts        = call.drafts,
                               .candidates    = call.candidates,
                               .proposal_q    = call.proposal_q,
                               .confidence    = call.confidence,
                               .coupled       = call.coupled},
                              work, stream);
            return;
        }
        dspine_->propose({.anchors       = call.anchors,
                          .frontiers     = call.frontiers,
                          .valid_columns = call.valid_columns,
                          .lanes         = call.lanes,
                          .configs       = call.configs,
                          .batch         = call.batch,
                          .width         = call.width,
                          .drafts        = call.drafts,
                          .candidates    = call.candidates,
                          .proposal_q    = call.proposal_q,
                          .confidence    = call.confidence},
                         ring_, work, stream);
    }

private:
    std::unique_ptr<DmtpDrafter> dmtp_;
    std::unique_ptr<DFlash2Drafter> dflash2_;
    std::unique_ptr<dspine::Drafter> dspine_;
    std::unique_ptr<dspine::DSpine2Runtime> dspine2_;
    std::vector<CyclicKVCacheLayerView> ring_;
};

} // namespace

struct Executor::Impl {
    // The MTP block's operands on the head rank: its input norms and projections, its layer and
    // final mixer, and the head as its final mixer's output reads it.
    // Under tensor parallelism `head` is rank 0's rows of the head, and each rank after the first
    // projects its rows of a draft with rank_heads[rank - 1] (run_divided_mtp_head). With a
    // proposal head the drafts project through `proposal` instead, whole on the head rank, whose
    // row i is the public token proposal_ids[i].
    struct MtpPlan {
        Tensor embedding_norm, hidden_norm;
        Projection fc_embedding, fc_hidden, head;
        LayerPlan layer;
        HcPlan final_mixer;
        std::vector<Projection> rank_heads;
        std::optional<Projection> proposal;
        const std::int32_t* proposal_ids = nullptr;
        std::int32_t proposal_rows       = 0;
    };

    // One sequence's cells of an MTP pass: `count` consecutive cells from position `first`, at
    // columns [column, column + count) of the pass.
    struct MtpPart {
        SequenceState* sequence = nullptr;
        std::int32_t column     = 0;
        std::int32_t count      = 0;
        std::uint32_t first     = 0;
    };

    // Tokens a target pass committed for one sequence: `count` of them from column `column` of
    // the pass, the first at `position`.
    struct Committed {
        SequenceState* sequence = nullptr;
        std::int32_t column     = 0;
        std::int32_t count      = 0;
        std::uint32_t position  = 0;
        std::span<const std::int32_t> tokens;
    };

    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    TextConfig config;
    NgramHashConstants ngram;
    std::unique_ptr<NgramTableReader> table;
    std::unique_ptr<NgramDraftPrefetch> draft_prefetch;
    // A verification's prefetch callback may still read the prefetch's host state until the head
    // stream passes it: commit() waits for it, settle_verification_prefetch() otherwise.
    bool verification_prefetch_pending = false;
    // Native host banks use the CPU/GPU scheduler; GGUF banks retain their mapped-host route.
    std::vector<std::size_t> hybrid_layers;
    // The rank of the first PLE layer, whose staging buffer the rows are read into; whether this
    // pass's stage_rows() has waited for them; the waits the stall counters have yet to measure.
    std::size_t rows_rank = 0;
    bool rows_waited      = true;
    bool warming          = false; // warm_up() runs: the expert cache counts no routes
    // The CUDA Graphs of the single-sequence passes: decode steps, verifications by width, draft
    // chains by step count, and the single steps by index of a chain a probability floor can end
    // early. The warm-up captures every shape the options allow, and the device memory they took
    // on the rank that gave the most.
    PassGraphs decode_graphs;
    // A group holds one consecutive run of slots captured during warm-up. Never
    // update a graph in response to arrivals, cancellations or shorter batches.
    std::vector<PassGraphs> plain_groups;
    // Up to eight sequences' decode steps attend in one launch a layer (sparse_decode_rows).
    bool grouped_attention = false;
    std::array<PassGraphs, kMaxLookupDrafts + 2> verify_graphs;
    // Verifications of several sequences at one width, by the sequences and the width.
    std::map<std::pair<std::size_t, std::int32_t>, PassGraphs> batch_verify_graphs;
    // Executor::batch_widths by batch size (plan_batch_widths).
    std::array<std::vector<BatchWidth>, kBatchGraphRows + 1> batch_widths;
    std::array<PassGraphs, 16> draft_graphs;
    std::array<PassGraphs, 15> step_graphs;
    // The same shapes of chains whose rows draw their drafts (draft() with a sampling row).
    std::array<PassGraphs, 16> sampled_draft_graphs;
    std::array<PassGraphs, 15> sampled_step_graphs;
    // follow()'s graphs by verification width, greedy and with a sampling row.
    std::array<PassGraphs, 17> follow_graphs, sampled_follow_graphs;
    std::uint64_t graph_bytes = 0;
    // The warm-up runs every draft step of a chain a probability floor would end early.
    bool every_step = false;
    std::array<StallEvents, 8> stall_events{};
    // mark_prompt()'s events on the head stream, in turn, and the marks so far.
    std::vector<cudaEvent_t> prompt_marks;
    std::uint64_t prompt_marked = 0;
    std::size_t stall_next = 0;
    std::uint64_t stalls   = 0;
    double stall_seconds   = 0.0;
    Weight embedding_table;
    Projection head;
    // Tensor parallelism: the whole head on rank 0, for a prompt pass of many logits
    // (run_whole_head); `head` is then rank 0's rows of it, for the divided head.
    Projection whole_head;
    HcPlan final_mixer;
    std::vector<LayerPlan> layers;
    static constexpr std::size_t kSegmentLayers = 6;
    // The words a pass stages per token: its id, position, RoPE position, scatter column, three
    // RoPE axes and LoopCD lane.
    static constexpr std::uint64_t kStagedWords = 8;
    std::vector<Segment> segments;
    std::vector<Segment> short_verify_segments;
    std::vector<RankState> ranks;
    std::vector<SequenceState> sequences;
    ImageFloors image_floors;
    KvPages kv_pages;
    // The shared context store (ExecutorOptions::context_capacity): the pages of 64 positions the
    // sequences hold between them, 0 without one.
    std::uint32_t store_pages = 0;
    // A layer's index in its rank's Gated DeltaNet pool, and in its rank's indexer records.
    std::vector<std::uint32_t> gdn_local, qsa_local;
    // MTP speculative decoding (options.draft_tokens > 0). The MTP layer's index in the per-layer
    // route records, expert cache and expert stream is num_hidden_layers.
    std::optional<MtpPlan> mtp;
    // Maximum and current verification widths (drafts plus anchor; the current one the widest
    // sequence's), the most columns of one verification, and the public vocabulary.
    std::uint32_t verify_width        = 0;
    std::uint32_t verify_columns      = 0;
    std::uint32_t active_verify_width = 0;
    std::int32_t domain        = 0;
    bool verifying             = false;
    // Whether a pass of more than kVectorTokens columns can give every column a decode step's bits
    // (wide_columns_exact), which context lookups of more than 15 drafts need; and whether the pass
    // under way is one (verify, decode).
    bool wide_exact_ready      = false;
    bool exact_wide            = false;
    // The pool slot of each column of the pass under way (gdn_recurrences).
    std::vector<std::int32_t> pass_slots;
    // A pass of `forward`: a prompt chunk, whose tensor-parallel exchanges take the prompt
    // partials (ExecutorOptions::tensor_parallel_prompt_partials).
    bool prompt_pass = false;

    [[nodiscard]] DType scalar_dtype() const {
        return config.fp32_direct ? DType::FP32 : DType::BF16;
    }

    [[nodiscard]] bool prompt_weights() const { return prompt_pass || branch_origin != nullptr; }
    // A prompt pass that leaves no logits and whose final stacks nothing reads (kv_only_allowed):
    // its last layer, a sparse-attention one, runs only what the sequence keeps -- the KV append
    // and the indexer's append -- and neither its attention, its experts nor the head run.
    bool kv_only_pass = false;
    // The text layers whose experts the pass's wide calls may copy ahead into the slot pools:
    // layers.size(), or one fewer while no call of the last layer runs.
    std::size_t pooled_end = ~std::size_t{0};
    std::vector<SequenceState*> verified; // the last verify()'s sequences, in order
    // Their first columns and widths in that verification.
    std::vector<std::int32_t> verified_columns, verified_widths;
    // While forward_branches() runs: the state its branches start from. Every part of the pass is
    // a branch of one sequence, and each part after the first takes the snapshot's recurrent state
    // of a layer before it runs that layer.
    const SequenceSnapshot* branch_origin = nullptr;
    // While forward_prompt_branches() runs: the snapshot the pass's first part, the prompt's last
    // tokens, leaves its state in, a layer's as soon as that part has run it; branch_origin points
    // to it, and the branches start from it.
    SequenceSnapshot* branch_capture = nullptr;
    // The MTP chain on the head rank: token ids, positions (sequence indices) and 1-D RoPE
    // positions of a pass's cells (a draft step's at step * sequences), and for a catch-up over a
    // media prompt's images or video their three-axis RoPE positions ([3, cells]) and the cells
    // that take a Vision embedding, staged from the host.
    DeviceBuffer mtp_ids, mtp_positions, mtp_rope, mtp_axes, mtp_scatter, ngram_prefetch_tokens;
    DeviceBuffer mtp_logprobs;
    std::vector<StagedCells> mtp_staging; // in turn, the last stage_mtp()'s at mtp_turn
    std::size_t mtp_turn = 0;
    // A sampled chain's samplers [sequences] and keys [draft_tokens][rows], and their staging.
    DeviceBuffer mtp_draft_configs, mtp_draft_keys;
    std::unique_ptr<PinnedHostBuffer> mtp_draft_staging;
    // Plain decode steps of several sequences defer the MTP block's catch-up (decode): each
    // step's final stacks wait in deferred_stacks, in a block of `slots` steps for each column of
    // the run, until settle_mtp() runs one catch-up over all of the run's cells, before anything
    // else reads or advances the block's state. A sequence reset since drops its cells.
    struct DeferredRun {
        std::vector<std::uint32_t> batch;              // the run's sequences, by column
        std::vector<std::uint32_t> first;              // each one's position before the run
        std::vector<std::vector<std::int32_t>> tokens; // the tokens the run fed each one
        std::vector<char> dropped;
        std::uint32_t steps = 0;
        std::uint32_t slots = 0;
    };
    DeviceBuffer deferred_stacks;
    std::uint32_t deferred_cells = 0;
    DeferredRun deferred;

    // follow()'s operands on the head rank: its cells' and steps' ids, positions and keys
    // (FollowPlanes), the indexer projection of its cells (BF16 [640, cells]), a stack plane and a
    // logits plane of its own, which leave the verification's to commit() and the output policy,
    // and the host copy of its result. `followed` is the follow commit() and draft() may take.
    struct Follow {
        const SequenceState* sequence = nullptr;
        std::uint32_t position        = 0;          // the verification's first
        std::int32_t width            = 0;          // its tokens
        std::int32_t length           = 0;          // follow()'s `length`
        std::optional<ops::SamplingConfig> sampler; // of drafts that draw
        bool committed = false;
    };

    DeviceBuffer follow_words, follow_index, follow_stack, follow_logits;
    std::unique_ptr<PinnedHostBuffer> follow_result;
    cudaEvent_t follow_done = nullptr;
    // The end of the round before the chain, and of commit()'s work beside it.
    cudaEvent_t follow_fork = nullptr, follow_join = nullptr;
    Follow followed;
    std::uint32_t mtp_routes     = 0; // MTP route pairs recorded for the expert cache
    // While a draft chain is captured: its replays count no routes for the expert cache (the
    // catch-up passes after a commit still do).
    bool capturing_draft = false;
    // Masked-drafter speculative decoding (options.dflash2, or options.dspine for a standalone
    // DSpine drafter), on the head rank. DFlash2's operands until allocate_dflash2() hands them to
    // its drafter, the head as the drafter's final hidden reads it, DSpine's head-write table, and
    // each text layer's tap: its index among the drafter's features, or -1.
    std::optional<DFlash2Operands> dflash2_operands;
    MaskedDrafter drafter;
    Projection dflash2_head;
    std::vector<Projection> dflash2_rank_heads;
    std::int32_t dflash2_head_columns      = 0;
    static constexpr int kDFlashCandidates = 16;
    std::unique_ptr<DraftMentions> mentions; // beside a proposal head's rows
    // The rows of the head DFlash2's drafts take and, for the proposal head, the token of each.
    std::int32_t dflash2_head_rows       = 0;
    const std::int32_t* dflash2_head_ids = nullptr;
    DeviceBuffer dspine_table;
    // DSpine2's per-request state: the entry state, the GDN boundary rows and the QSA selection.
    DeviceBuffer dspine2_state, dspine2_head_storage, dspine2_embed_storage;
    DeviceBuffer dspine2_selections;
    DeviceBuffer dspine2_head_q4_codes, dspine2_head_q4_scales;
    DeviceBuffer dspine2_embed_q4_codes, dspine2_embed_q4_scales;
    Tensor dspine2_lm_head, dspine2_embed_rows;
    std::vector<std::int32_t> tap_of;
    // Whether the drafter's features are the next visit's attention read of a tapped layer's
    // streams (the drafter's target_feature attention_read) rather than their mean.
    bool tap_reads = false;

    // What a pass leaves at the taps: a tapped layer's features (capture_tap) of the pass
    // columns [first, first + count), at feature columns from `column` (BF16 [taps * hidden,
    // feature_columns]); count 0 takes none. feature_rows regroups a verification's kept columns
    // sequence by sequence for the ring.
    struct Capture {
        std::int32_t first = 0, count = 0, column = 0;
    };
    Capture capture;
    // Committed positions the ring takes: `count` feature columns from `column`, the first at
    // `position`, into the sequence's lane.
    struct ContextRun {
        SequenceState* sequence = nullptr;
        std::int32_t column     = 0;
        std::int32_t count      = 0;
        std::uint32_t position  = 0;
    };
    std::uint32_t feature_columns = 0;
    DeviceBuffer features, feature_rows;
    // Every sequence's context ring lane (its slot): each drafter layer's K and V of its last
    // window positions, which a proposal attends to.
    DeviceBuffer ring_backing;
    std::unique_ptr<CyclicKVCache> ring;
    // Layer five never overwrites a committed position. Keep it with the prefix blocks,
    // outside the four sliding layers that a rollback must restore from the snapshot.
    std::unique_ptr<CyclicKVCache> dmtp_full;
    // The proposal's and the context calls' device operands, greedy sampling configs, two pinned
    // staging halves that alternate between calls (each with the event of its last upload), and
    // the pinned drafts and confidences a proposal returns.
    struct DFlash2Io {
        std::int32_t *anchors = nullptr, *frontiers = nullptr, *valid = nullptr, *lanes = nullptr;
        std::int32_t *ids = nullptr, *positions = nullptr, *drafts = nullptr;
        std::int32_t *candidates = nullptr;
        float *q = nullptr, *confidence = nullptr;
        std::int32_t *context_positions = nullptr, *context_counts = nullptr;
        std::int32_t *context_lanes = nullptr;
    };
    DFlash2Io io;
    DeviceBuffer dflash2_io, dflash2_configs;
    std::array<std::unique_ptr<PinnedHostBuffer>, 2> dflash2_staging;
    std::array<cudaEvent_t, 2> dflash2_staged{};
    std::size_t dflash2_next = 0, dflash2_next_half = 0;
    std::unique_ptr<PinnedHostBuffer> dflash2_readback;
    // The host side of dflash2_configs and the end of its last upload; whether that upload left
    // a coupled row (stage_dflash2_configs).
    std::unique_ptr<PinnedHostBuffer> dflash2_config_staging;
    cudaEvent_t dflash2_configs_copied = nullptr;
    bool dflash2_coupled_configs       = false;
    // The CUDA Graphs of one sequence's DFlash2 calls (dflash2_replay): a proposal per block
    // width, greedy and coupled, a context call per run length.
    std::array<PassGraphs, 17> dflash2_proposals, dflash2_coupled_proposals, dflash2_contexts;
    // The proposals of several sequences, by the sequences and the block width, greedy and
    // coupled (a coupled shape is captured where its greedy one is).
    std::map<std::pair<std::size_t, std::int32_t>, PassGraphs> batch_proposals,
        coupled_batch_proposals;
    std::vector<float> draft_probabilities;
    std::uint32_t pages          = 0; // KV pages per sequence and attention layer
    PagedKVStorageLayout kv_layout;   // the planes of every sparse-attention layer's KV
    PagedKVStorageLayout draft_kv_layout; // and of the MTP block's, which is never sealed
    std::uint32_t pooled_slots   = 0; // indexer blocks per sequence and attention layer
    // Streamed sparse-attention layers (options.kv_resident): each sequence's layer keeps
    // stream_slots pages of 4 positions on the device, from which calls of at most stream_width
    // tokens read; wider calls read the rank's staging copy. Zero: every layer resident.
    std::uint32_t stream_slots = 0, stream_width = 0;
    // --kv-resident auto with device experts: the KV stays on the device when it fits there
    // beside everything else, the sequences' snapshots and kResidentHeadroom, decided once the
    // rest is in (allocate_attention_kv), and streams otherwise.
    bool fit_residency = false;
    // --kv-resident auto with device experts on one device: a streamed layer's pool holds as many
    // positions as fit once the rest is in (fit_stream_pool), at least the fixed default.
    bool fit_pool = false;
    // What a resident KV leaves free beside the snapshots for the CUDA Graphs, the kernels loaded
    // at first use and the Engine's later allocations: Qwen4-35B-A3B with MTP on an RTX 3090 left
    // 393 MiB at 204,800 positions, of which the rest of startup took 160 MiB (233 MiB free after
    // it), and 258 MiB at 215,040 (79 MiB after), which streams with this headroom.
    static constexpr std::uint64_t kResidentHeadroom = 320ULL << 20;
    // The automatic prompt step of several sequences that share one streamed pool a layer because
    // their own do not fit.
    static constexpr std::uint32_t kSharedPoolChunk = 512;
    // The indexer's workspace: the bound its spans keep at the full context (0: none), then what
    // the widest chunk takes there, within which a call over fewer blocks selects in wider spans.
    std::size_t select_span_bytes = 0;
    std::uint32_t max_logit_rows = 0;

    // A verification takes at most kMaximumSpeculativeRows sequences, or kMaximumMtpRows with
    // device experts and the MTP block; more decode in plain steps.
    [[nodiscard]] std::uint32_t speculative_rows() const noexcept {
        const bool mtp = !options.dflash2 && !options.dspine && model.dmtp() == nullptr &&
                         model.options().experts == ExpertResidency::Device;
        return std::min(options.sequences, mtp ? kMaximumMtpRows : kMaximumSpeculativeRows);
    }
    ExecutorMemory memory;
    std::vector<std::uint64_t> row_ids;
    std::vector<std::uint8_t> row_bytes_host;
    // Reads of the host experts that pinned memory does not hold (partly_pinned_experts()).
    std::unique_ptr<ExpertFiles> expert_files;
    // --expert-map, which the cache, the stream, the misses or the native experts below count in,
    // and the routes that /stats leaves out: the warm-up's.
    std::unique_ptr<ExpertMaps> maps;
    ExpertCacheStats warmed;
    // Expert cache (host-resident experts): every layer's routes of the last pass, on its device
    // and in pinned host memory, and how many tokens they cover.
    std::unique_ptr<ExpertCache> cache;

    // One buffer of a context's positions whose backing follows the sequences (plan_growth).
    struct GrowingPlane {
        ElasticBuffer* buffer    = nullptr;
        std::size_t rank         = 0;
        std::uint64_t page_bytes = 0; // kPagedKVPageSize positions
        // The sequence slot whose positions it holds from its start; kStagePlane: one sequence's
        // at a time; kPagedPlane: every sequence's, through the page table; kRecurrentPlane: every
        // sequence's recurrent states, `page_bytes` each, in every one of `layers` runs of them
        // `stride` apart from `first` on, backed while the sequence holds a position;
        // kSpanPlane: a prompt span's tokens, `page_bytes` each, the first span_reach of them.
        std::int32_t slot = 0;
        // A streamed layer's pool: the first blocks' slots, as many as the sequence's positions.
        bool pool           = false;
        std::uint64_t first = 0, stride = 0;
        std::uint32_t layers = 0;
    };

    static constexpr std::int32_t kStagePlane = -1, kPagedPlane = -2, kRecurrentPlane = -3,
                                  kSpanPlane = -4;
    std::vector<GrowingPlane> growing;
    std::vector<std::uint32_t> reached; // by sequence: the positions whose pages are backed
    // By sequence: the slots of its streamed layers' pools that are backed, which their resolves
    // take (kv_stream_limit).
    std::vector<std::int32_t> pool_limits;
    std::vector<std::weak_ptr<SnapshotRegion>> snapshot_regions;
    bool growth_started = false; // grow_expert_cache ran: until then everything stays backed
    // A reset sequence's pages may go back to the expert cache (settle_reach).
    bool reach_stale            = false;
    std::uint64_t growth_margin = 0; // what the expert cache leaves free on each device
    // The routing profile that filled the cache's slots; grow_expert_cache fills its new ones.
    std::optional<ExpertRouteCounts> cache_profile;
    std::unique_ptr<HybridExperts> hybrid;
    const std::atomic<bool>* cancelled = nullptr;
    // Disk-resident experts: made resident before each layer's experts run.
    std::unique_ptr<ExpertStream> stream;
    // GGUF host experts: a decode step's, verification's or short prompt chunk's missing experts,
    // staged (or computed by the CPU: up to kVectorTokens any, up to kCpuMissTokens those with
    // few pairs) while its cached ones run.
    std::unique_ptr<ExpertMisses> misses;
    // Beside the disk stream: a pass since the last span may have queued requests of the misses,
    // which admit into the slots a span's reclaim() takes back.
    bool stream_misses_queued = false;
    std::uint32_t miss_tokens = 0; // the widest verification the misses take
    // The widest prompt chunk the misses take, 0 for none: a chunk this narrow stages the experts
    // the cache lacks as a verification does, instead of taking the slot pool back from the cache
    // and copying every routed expert the cache lacks into it.
    std::uint32_t prompt_miss_tokens = 0;
    // Each expert layer's routes of the current pass, [layer][K * prefill_chunk] in one block per
    // rank (a stage's layers are consecutive), so one copy brings a rank's text layers home.
    std::vector<DeviceBuffer> route_blocks; // by rank
    std::vector<void*> route_records;       // by expert layer
    std::unique_ptr<PinnedHostBuffer> route_host;
    std::uint32_t pending_routes = 0;
    bool pending_decode          = true; // they came from a decode step or verification
    // The text layers whose routes the record holds: all, or all but a K/V-only last layer.
    std::size_t pending_route_layers = 0;

    // Tensor parallelism (Model::tensor_parallel()): every rank runs every layer over its replica
    // of the stack, with its run of each mixer's heads and of the routed experts, and exchanges
    // its partial of each mixer's output projection and of each MoE layer's experts
    // (run_tensor_segment). The plans of every rank after the first, [rank - 1][layer], and each
    // rank's token embedding (rank 0's is embedding_table) and copy of a media prompt's Vision
    // embeddings.
    std::vector<std::vector<LayerPlan>> rank_layers;
    std::vector<Weight> rank_embedding_tables;
    std::vector<DeviceBuffer> rank_vision_embeddings;
    std::unique_ptr<TensorParallelExchange> tensor_exchange;
    std::size_t exchange_next = 0; // the next exchange's slot within a pass
    // The divided head (run_divided_head): `head` holds rank 0's rows, and each rank after the
    // first projects its rows (rank_heads[rank - 1]) from its own final mixer's read of its stack
    // (rank_final_mixers) and sends them to rank 0 over its link (head_links), head_columns
    // columns at a time.
    std::vector<Projection> rank_heads;
    std::vector<HcPlan> rank_final_mixers;
    std::vector<StageLink> head_links;
    std::int32_t head_columns = 0;
    // The columns rank 0's whole head projects at once (run_whole_head): the most, halving from
    // max_logit_rows, that fit in the workspace rank 0 needs anyway, and at least head_columns.
    std::int32_t whole_columns = 0;
    // Rank zero sends the MTP or DFlash2 draft columns to the other vocabulary shards.
    std::vector<StageLink> draft_links;

    // Host-resident experts, wide calls: a layer's routed experts that the cache does not hold are
    // copied into device slots and the matrix kernel reads them there; one pool and one set of
    // tables per rank, whose layers run one at a time.
    // The pool holds a bank per projection laid out as the host's: expert e at e times the
    // layer's matrix bytes, so experts adjacent on the host cross the bus in one copy.
    struct SlotPool {
        struct Buffer {
            DeviceBuffer storage; // gate, up and down banks, zeroed when allocated
            DeviceBuffer tables;  // gate, up and down tables of every expert
        };

        std::array<std::uint64_t, 3> offset{}; // of each bank in a buffer's storage
        std::uint32_t slots = 0;               // experts a buffer holds: all of a layer's, or none
        // One buffer, or two that consecutive layers alternate between, so that a wide call's
        // copies of the next layer run while this layer's experts do.
        std::vector<Buffer> buffers;
    };

    std::vector<SlotPool> slot_pools; // by rank; empty unless the experts are host resident
    // With a device expert cache the pool buffers and a span's stack (span_stack, which
    // only run_span writes) are cache slots between prompts (ExpertCache::lend): a wide pass takes
    // them back, the next decode pass returns them. lent_ranks: the ranks with a lent buffer. An
    // expert stream borrows the stack alone, from the last span to the next (ExpertStream::lend).
    bool pools_lent = false;
    std::vector<unsigned char> lent_ranks;
    std::unique_ptr<PinnedHostBuffer> slot_entries;
    // Wide host calls of at least kPrefetchTokens touch nearly every expert of a layer: every
    // expert the cache lacks is copied into the pool on the transfer stream while the layers
    // before run, without waiting for the layer's routes. Two pinned entry tables alternate.
    // A layer's copies are hundreds of operations, and an enqueue blocks while the stream's queue
    // is full, so a thread of their own (pool_copier) issues them: the layers between keep being
    // launched.
    static constexpr std::int32_t kPrefetchTokens = 256;
    // The widest verification and prompt chunk the staged misses take (served_by_misses):
    // narrower than a prefetched group. A prompt chunk this narrow runs alone at its own width, as
    // device experts run it, while a wider one may join a span's group: ops::moe_experts_gguf
    // divides a call's experts between its two kernels only up to kCpuMissTokens tokens, so a
    // group gives the bits of its chunks.
    static constexpr std::uint32_t kMissTokens = 64;
    static_assert(kMissTokens < std::uint32_t(kPrefetchTokens) &&
                  kNarrowMissTokens == std::uint32_t(kVectorTokens) &&
                  kMissTokens == kCpuMissTokens);
    struct PoolPrefetch {
        // Per pool buffer: the layer whose experts it holds or receives, its copies' completion
        // and the completion of the last call that read it, and the copier's task that issues
        // the copies.
        struct Buffer {
            std::size_t layer = ~std::size_t{0};
            cudaEvent_t ready = nullptr, free = nullptr;
            std::future<void> issued;
        };

        std::array<Buffer, 2> buffers;
        // Pinned table sources: a copy reads its buffer when it runs, so a buffer is rewritten only
        // once the copy that last read it is done (`copied`); the host runs ahead of the device.
        std::array<std::unique_ptr<PinnedHostBuffer>, 2> entries;
        std::array<cudaEvent_t, 2> copied{};
        int next = 0;
    };
    std::vector<PoolPrefetch> prefetches; // by rank
    std::unique_ptr<HostWorkerPool> pool_copier;

    // Layer-major prompt spans (forward_span): the chunks' stacks, staged positions and n-gram
    // rows while every chunk of a span passes a layer before any passes the next. span_tokens is 0
    // when spans are off.
    static constexpr std::uint32_t kSpanChunks = 8;
    // An engine of one sequence keeps no other prompt waiting behind a step, so its spans run to
    // kLoneSpanChunks: a layer's uncached experts then cross the bus half as often in a prompt
    // past kSpanChunks chunks. The further chunks' planes come out of the expert cache (for good,
    // or while a prompt runs when the cache takes the stack between prompts), so they may take at
    // most 1 / kLoneSpanShare of the memory the device has free when the executor starts
    // (plan_span_chunks).
    static constexpr std::uint32_t kLoneSpanChunks = 16;
    static constexpr std::uint64_t kLoneSpanShare  = 24;
    // With disk experts whose cache takes what the context lacks (context_grows), a lone
    // sequence's spans run to kDiskSpanTokens, or half of that: a long prompt then reads a layer's
    // missing experts a quarter as often. The planes of the tokens past the span above (span_kept)
    // are backed while such a prompt runs and go back to the cache at its first decode step; they
    // may take at most 1 / kDiskSpanShare of the memory left for the cache (extend_span).
    static constexpr std::uint32_t kDiskSpanTokens = 65536;
    static constexpr std::uint64_t kDiskSpanShare  = 3;
    std::uint32_t span_chunks = kSpanChunks;
    std::uint32_t span_tokens = 0;
    std::uint32_t span_kept                        = 0; // 0: the planes do not grow
    std::uint32_t span_reach = 0; // with span_kept, the tokens whose planes are backed
    // The widest chunk a span runs in an expert call of its own (widest_lone_chunk).
    std::int32_t lone_tokens = ops::kGgufMoeSplitTokens;
    ElasticBuffer span_stack, span_rows;
    DeviceBuffer span_positions, span_rope;
    // With the Vision tower: a media prompt's three-axis positions, [3, chunk] per chunk.
    DeviceBuffer span_mrope;
    // A span's n-gram rows, read in one batch while its layers before the first PLE layer run.
    std::unique_ptr<PinnedHostBuffer> span_host_rows;
    std::vector<std::uint64_t> span_row_ids;
    // Each chunk's MoE input and hyper-connection injection between a layer's two phases.
    ElasticBuffer span_mixed;
    DeviceBuffer span_inject;
    // A looping loop adapter's pass states of the span's tokens (LoopPlanes, column = token).
    DeviceBuffer span_loop_backing;
    LoopPlanes span_loop;
    std::size_t span_row_bytes = 0; // n-gram rows of one token
    // A span's expert phase runs consecutive chunks in one wide call, whose matrix products then
    // take wider column tiles: the group's routes and output. A group is the whole span while its
    // call's workspace takes at most 1 / kGroupShare of the memory free when the executor starts,
    // else kSpanChunks, else kGroupTokens' worth (planned_group_chunks). span_group is the chunks a
    // group takes, 1 when groups are off. The workspace that only these calls reach (rank 0's from
    // workspace_lend_from on) is a cache slot between prompts, as the span's stack is.
    static constexpr std::uint32_t kGroupTokens = 6144;
    static constexpr std::size_t kGroupShare    = 4;
    // Device experts: the memory a span leaves free at least (allocate_device_span), and the
    // workspace of a group's expert call, beside the rank's.
    static constexpr std::size_t kDeviceSpanReserve = 1ULL << 30;
    std::unique_ptr<DeviceArena> group_arena;
    bool group_uses_stage = false;
    std::uint32_t span_group = 1;
    std::size_t start_free_bytes                = 0;
    // Rank 0's workspace from here on: what only a span group's wide expert call or a streamed
    // Vision item's window reaches (workspace_bytes without `lent`), lent to the expert cache or
    // the disk stream between prompts; 0 when the workspace has no such tail.
    std::size_t workspace_lend_from             = 0;
    bool workspace_lent_to_stream               = false;
    DeviceBuffer span_ids, span_weights, span_shared, span_y;
    // A disk span group's routes on the host, for the stream (stream_groups).
    std::unique_ptr<PinnedHostBuffer> span_host_ids;
    // A disk span that prefetches its layers (stream_prefetch): which text calls the stream made
    // wholly resident, their copies' events (ready, by call parity) and the events behind each
    // call's last expert call (done, by parity), which the copies of the call after next wait for.
    bool span_prefetch = false;
    std::vector<char> span_prefetched;
    std::array<cudaEvent_t, 2> stream_ready{}, stream_done{};
    // The tokens those planes hold: a device span's expert group takes its chunks up to this many.
    std::uint32_t span_group_tokens = 0;
    // A span's expert call that a wider call of the same layer follows: the pool keeps that
    // layer's experts.
    bool span_hold = false;
    // Executor::set_span_progress: told as a span queues each layer.
    std::function<void(std::uint32_t, std::uint32_t)> span_progress;
    // Where the running expert call stands among its layer's calls of a span (ExpertStream).
    SpanCall span_call = SpanCall::None;
    // The pass runs eagerly and its positions are final: qsa_part seals the pages its calls
    // complete (seal_sequence).
    bool seal_appends = false;

    // Vision (a model loaded with its tower), on rank 0 beside the token embedding: the encoder's
    // workspace, whose handoff region receives one item at a time, and the merged embeddings of
    // a round of the media of the prompt a sequence prefills, item after item. A streamed tower
    // (--vision-residency overlay, the model's vision_overlay()) stays in pinned host memory: each
    // item's blocks pass through a window at the start of rank 0's workspace, which vision_window
    // sizes for the largest item (vision_plan) and whose tail the expert cache borrows between
    // prompts (workspace_lend_from).
    std::optional<qwen3_5::execution::VisionParameters> vision_parameters;
    std::unique_ptr<qwen3_5::execution::VisionContext> vision_context;
    qwen3_5::execution::VisionWorkspacePlan vision_plan;
    std::size_t vision_window = 0;
    DeviceBuffer vision_backing, vision_embeddings;

    [[nodiscard]] bool has_vision() const noexcept { return vision_parameters.has_value(); }

    Impl(const Model& m, DeviceContext& d, ExecutorOptions o)
        : model(m), device(d), options(std::move(o)), config(m.config()),
          // Dense Qwen4 without PLE has no n-gram hash: its constants stay empty.
          ngram(config.ple_embed_dim != 0 ? derive_ngram_hash_constants(config.ngram)
                                          : NgramHashConstants{}),
          select_span_bytes(
              m.options().experts == ExpertResidency::Device ? kDeviceExpertSelectBytes : 0) {
        if (options.prefill_chunk == 0 || options.prefill_chunk > kMaxChunk || options.sequences == 0 ||
            options.max_context == 0) {
            throw std::invalid_argument("qwen4_exp executor: chunk must be in [1, 4096]");
        }
        if (options.ngram) {
            table = std::make_unique<NgramTableReader>(options.ngram->layout, options.ngram_read);
        }
        max_logit_rows = std::min(options.prefill_chunk, kScoreRows);
        if (!std::isfinite(options.draft_min_p) || options.draft_min_p < 0 ||
            options.draft_min_p > 1 || (options.draft_min_p != 0 && options.draft_tokens == 0)) {
            throw std::invalid_argument(
                "qwen4_exp: draft_min_p needs drafts and a finite value in [0,1]");
        }
        if (options.dflash2 && options.dspine) {
            throw std::invalid_argument("qwen4_exp: one masked drafter, DFlash2 or DSpine");
        }
        const bool masked = options.dflash2 || options.dspine;
        if (masked && options.draft_tokens == 0) {
            throw std::invalid_argument("qwen4_exp: the masked drafter needs draft_tokens");
        }
        if (options.lookup_tokens != 0 && options.draft_tokens == 0) {
            throw std::invalid_argument("qwen4_exp: a context lookup drafts beside a drafter");
        }
        if (options.draft_tokens > 0) {
            if (options.dflash2 && !model.dflash2_weights()) {
                throw std::invalid_argument("qwen4_exp: DFlash2 drafts need a model loaded with "
                                            "its drafter");
            }
            if (options.dspine && model.dspine() == nullptr) {
                throw std::invalid_argument("qwen4_exp: DSpine drafts need a model loaded with "
                                            "its drafter (--draft-model)");
            }
            if (!masked && !model.mtp_weights()) {
                throw std::invalid_argument("qwen4_exp: drafts need a model loaded with its MTP "
                                            "block");
            }
            if (options.draft_tokens > 15 || options.lookup_tokens > kMaxLookupDrafts) {
                throw std::invalid_argument("qwen4_exp: a speculative round drafts 1 to 15 tokens, "
                                            "a context lookup 1 to " +
                                            std::to_string(kMaxLookupDrafts));
            }
            if (options.dspine &&
                options.draft_tokens + 1 > model.dspine()->config().block_size) {
                throw std::invalid_argument(
                    "qwen4_exp: the DSpine drafter proposes at most block_size - 1 (" +
                    std::to_string(model.dspine()->config().block_size - 1) + ") drafts a round");
            }
            if (masked && device.size() > 1 && !model.tensor_parallel()) {
                throw std::invalid_argument("qwen4_exp: the masked drafter runs on one device or "
                                            "under tensor parallelism, not over pipeline stages");
            }
            verify_width = std::max(options.draft_tokens, options.lookup_tokens) + 1;
            verify_columns = verify_width * std::min(speculative_rows(), kMaximumSpeculativeRows);
            if (speculative_rows() > kMaximumSpeculativeRows) {
                // More rows share the columns that keep a decode step's bits.
                verify_columns = std::max(verify_columns,
                                          std::min(verify_width * speculative_rows(),
                                                   std::uint32_t(ops::gguf::kWideVectorColumns)));
            }
            if (verify_columns > options.prefill_chunk) {
                throw std::invalid_argument(
                    "qwen4_exp: the prefill chunk must hold a verification of every speculative "
                    "row, (" + std::to_string(verify_width) + " tokens) x " +
                    std::to_string(speculative_rows()));
            }
            max_logit_rows = std::max(max_logit_rows, verify_columns);
            domain         = static_cast<std::int32_t>(model.resources().public_token_count);
        }
        pages          = (options.max_context + kPagedKVPageSize - 1) / kPagedKVPageSize;
        pooled_slots   = options.max_context / config.indexer_compress_ratio + 1;
        if (options.context_capacity != 0) {
            store_pages = options.context_capacity / kPagedKVPageSize;
            if (store_pages < pages) {
                throw std::invalid_argument(
                    "qwen4_exp: the context capacity must hold max_context positions (" +
                    std::to_string(std::uint64_t(pages) * kPagedKVPageSize) + ")");
            }
            if (store_pages >= std::uint64_t(pages) * options.sequences) {
                throw std::invalid_argument(
                    "qwen4_exp: a context capacity of max_context positions or more for every "
                    "sequence shares nothing; leave it unset");
            }
        }
        kv_layout =
            paged_kv_storage_layout(options.kv_cache, static_cast<std::int32_t>(config.head_dim));
        draft_kv_layout = paged_kv_storage_layout(unsealed_kv_storage(options.kv_cache),
                                                  static_cast<std::int32_t>(config.head_dim));
        if (sealed_kv() && (options.kv_resident != 0 || options.kv_resident_when_short)) {
            throw std::invalid_argument("qwen4_exp: a sealed KV cache stays on the device whole");
        }
        if (options.kv_resident != 0) { stream_kv(options.kv_resident); }
        if (model.tensor_parallel() && stream_slots != 0) {
            validate_tensor_streaming(config, options, device.size(), model.options().experts);
        }
        // Fix the chunk before planning any of its buffers. The exact verification width
        // becomes known after the weight plans, so size the pool then.
        std::uint32_t auto_positions = 0;
        if (options.kv_resident_when_short && options.kv_resident == 0 && device.size() == 1 &&
            !model.tensor_parallel()) {
            RankBinding bind(device, 0);
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            // The indexer's device memory that grows with the context: every attention state's
            // pooled keys and a prompt chunk's scores of every pooled block. Where it would take
            // more than half the free memory and a drafter runs (A3B's 917,504 positions on a 24 GB
            // card; 786,432 fit as they are), half as many positions leave room for the drafter
            // beside the workspace.
            std::uint64_t gdn_layers = 0;
            for (std::uint32_t i = 0; i < config.visits(); ++i) {
                gdn_layers += config.layer_types[config.visit_layer(i)] == MixerKind::GatedDeltaNet;
            }
            const auto states = config.visits() - gdn_layers + (verify_width > 0 && !masked);
            const auto keys =
                states * pooled_row_bytes() *
                (store_pages != 0 ? std::uint64_t(store_pages + 1) *
                                        (kPagedKVPageSize / config.indexer_compress_ratio)
                                  : std::uint64_t(options.sequences) * pooled_slots);
            const auto indexer = keys + ops::qsa_indexer_select_workspace_bytes(
                                            static_cast<std::int32_t>(options.prefill_chunk),
                                            static_cast<std::int32_t>(pooled_slots));
            // Every position's KV, which more than the free memory cannot keep on the device.
            std::uint64_t kv = 0;
            for (std::size_t i = 0; i < kv_planes().size(); ++i) {
                kv += kv_plane_bytes(i, kPagedKVPageSize, pages);
            }
            const auto stage = kv;
            kv               = kv / pages * states * kv_physical_pages();
            // Count the FP32 Gated DeltaNet matrices in the live state, snapshot and hold
            // (snapshot_reserve; the live state alone with host_snapshots). They take 180 MiB for
            // one A3B sequence. Without them the 1,024-token chunk left 63 MiB for 123 MiB of
            // snapshots on a 24 GiB RTX 3090.
            // A small explicit chunk reduces the score workspace but still needs this pool
            // planned before the text and streamed Vision workspaces are allocated.
            constexpr auto small_pool = kDefaultKvResidentPositions / 2;
            const auto pool_bytes     = [&](std::uint32_t positions) {
                return stage / pages * states * (positions / kPagedKVPageSize);
            };
            const auto recurrent = gdn_layers * options.sequences * config.linear_num_value_heads *
                                   config.linear_key_head_dim * config.linear_value_head_dim *
                                   dtype_size(options.gdn_state_fp16 ? DType::FP16 : DType::FP32);
            // Budget a second stage for the text activations and scratch.
            const auto streamed_fits = [&](std::uint64_t pools, bool snapshots) {
                return keys + 2 * stage + pools + (snapshots ? 3 : 1) * recurrent +
                           kResidentHeadroom <=
                       free;
            };
            const bool tight =
                verify_width > 0 && kv > free &&
                !streamed_fits(options.sequences * pool_bytes(small_pool), !options.host_snapshots);
            const bool short_of_memory = tight || (verify_width > 0 && 2 * indexer > free);
            fit_pool = true;
            if (short_of_memory) {
                auto_positions = small_pool;
                if (options.fit_prefill_chunk && tight) {
                    const auto minimum = verify_columns;
                    // One pool a layer that the sequences share, instead of one each, leaves room
                    // for wider prompt steps and the experts' span. Their snapshots go to pinned
                    // host memory where they do not fit (keep_snapshots_in_host).
                    const bool share =
                        options.sequences > 1 &&
                        streamed_fits(pool_bytes(kDefaultKvResidentPositions), false);
                    if (share) {
                        options.kv_resident_shared = true;
                        auto_positions             = kDefaultKvResidentPositions;
                    }
                    // A sequence alone reads its prompts fastest in steps of 256 tokens; 128 and
                    // 512 are slower (docs/qwen3-8-flash-next.md).
                    const std::uint32_t chunk = share                    ? kSharedPoolChunk
                                                : options.sequences == 1 ? 256U
                                                                         : 128U;
                    options.prefill_chunk =
                        std::min(options.prefill_chunk, std::max(chunk, minimum));
                    max_logit_rows = std::min(options.prefill_chunk, kScoreRows);
                }
            } else {
                fit_residency = true;
            }
        }
        memory.ranks.resize(device.size());
        plan_span_chunks();
        plan_weights();
        // The automatic lookup width: verifications of 32 columns keep the
        // decode bits here and copy text faster than those of 8 (docs/qwen4-35b-a3b.md). Several
        // sequences share the columns that keep them, or what their own widths asked for.
        if (options.widen_lookup && options.lookup_tokens != 0 && wide_columns_exact()) {
            const std::uint32_t width =
                std::max({options.draft_tokens, options.lookup_tokens, kAutomaticLookupDrafts}) + 1;
            const std::uint32_t columns =
                std::max(verify_columns, std::min(width * speculative_rows(),
                                                  std::uint32_t(ops::gguf::kWideVectorColumns)));
            if (columns <= options.prefill_chunk) {
                options.lookup_tokens = std::max(options.lookup_tokens, kAutomaticLookupDrafts);
                verify_width          = width;
                verify_columns        = columns;
                max_logit_rows        = std::max(max_logit_rows, columns);
            }
        }
        lone_tokens = widest_lone_chunk();
        if (verify_width > 0 && options.dflash2) {
            plan_dflash2();
        } else if (verify_width > 0 && options.dspine) {
            plan_dspine();
        } else if (verify_width > 0) {
            plan_mtp();
            if (model.dmtp()) {
                RankBinding bind(device, model.head_rank());
                dflash2_head = make_projection(
                    std::vector{model.input(model.weights().output_head, "text/final_hidden")});
                assign_taps(DmtpModel::taps);
                tap_reads = true;
            }
        }
        const bool native_host = model.options().experts == ExpertResidency::Host &&
            std::any_of(layers.begin(), layers.end(), [](const auto& layer) { return layer.moe.native.has_value(); });
        if (native_host && options.sequences != 1) {
            throw std::invalid_argument("native host experts require concurrency 1");
        }
        if (!native_host && options.hybrid_experts.adaptive_cache) {
            throw std::invalid_argument("--expert-cache-adaptive requires native host experts");
        }
        if (!native_host && model.options().experts != ExpertResidency::Host &&
            (!options.hybrid_experts.routing_profile.empty() ||
             !options.hybrid_experts.record_profile.empty())) {
            throw std::invalid_argument("expert routing profiles require host experts");
        }
        const auto residency = model.options().experts;
        if (residency == ExpertResidency::Device &&
            (options.hybrid_experts.dma_share || options.hybrid_experts.cpu_threads != 0 ||
             options.hybrid_experts.mapped_misses)) {
            throw std::invalid_argument("expert DMA shares, CPU threads and miss paths require "
                                        "host or disk experts");
        }
        // A CPU product with BF16 activations differs from the E4M3 GPU product.
        if (residency != ExpertResidency::Device &&
            options.hybrid_experts.dma_share.value_or(1.0F) < 1.0F &&
            std::any_of(layers.begin(), layers.end(), [](const LayerPlan& layer) {
                const auto& m = layer.moe;
                return m.native && m.native->gate.format == QType::FP8_E4M3FN_ROW_BF16;
            })) {
            throw std::invalid_argument(
                "--expert-dma-share: FP8 experts run on the GPU only. "
                "Leave the share unset or set it to 1.");
        }
        if (options.hybrid_experts.mapped_misses &&
            (residency != ExpertResidency::Host || native_host ||
             options.hybrid_experts.dma_share.value_or(1.0F) != 1.0F)) {
            throw std::invalid_argument("mapped misses need GGUF host experts and all misses on the GPU");
        }
        if (partly_pinned_experts() &&
            (options.hybrid_experts.mapped_misses || options.expert_cache_bytes == 0)) {
            throw std::invalid_argument(
                "host experts that pinned memory cannot all hold need a device expert cache and "
                "staged misses: the GPU cannot read the ones in the artifact's files in place");
        }
        if (options.hybrid_experts.tail_skip_rank != 0 &&
            (residency != ExpertResidency::Host || native_host ||
             options.hybrid_experts.mapped_misses)) {
            throw std::invalid_argument(
                "--expert-tail-skip needs GGUF host experts with staged misses");
        }
        if (options.hybrid_experts.prefill_buffers != 0 &&
            (residency != ExpertResidency::Host || native_host)) {
            throw std::invalid_argument("--expert-prefill-buffers needs GGUF host experts");
        }
        const float route_bias = options.hybrid_experts.route_bias;
        if (!(route_bias >= 0 && route_bias <= 1)) {
            throw std::invalid_argument("the expert route bias takes a finite value in 0..1");
        }
        if (route_bias > 0 && (residency == ExpertResidency::Device || native_host ||
                               options.hybrid_experts.mapped_misses || model.tensor_parallel())) {
            throw std::invalid_argument(
                "--expert-route-bias needs GGUF host or disk experts with staged misses and no "
                "--tensor-parallel (native host experts keep their cache's contents on the host, "
                "and tensor-parallel devices would each route by their own cache)");
        }
        plan_segments();
        wide_exact_ready = wide_columns_exact();
        if (options.lookup_tokens > 15 && !wide_exact_ready) {
            throw std::invalid_argument(
                "qwen4_exp: a context lookup of more than 15 drafts needs one device, "
                "device-resident GGUF experts and no loop adapter");
        }
        // Its passes of more than kVectorTokens columns resolve kVectorTokens queries a call
        // (qsa_part_wide); a pool for them that would hold the whole context leaves it resident.
        if (wide_exact_ready && stream_slots != 0) {
            stream_slots = 0;
            stream_width = 0;
            stream_kv(options.kv_resident);
        }
        if (auto_positions != 0) { stream_kv(auto_positions); }
        plan_vision();
        allocate_ranks();
        allocate_loop();
        allocate_exchange();
        allocate_vision();
        allocate_sequences();
        if (verify_width > 0) { allocate_speculation(); }
        allocate_span();
        if (dflash2_operands || (verify_width > 0 && (options.dspine || model.dmtp()))) {
            allocate_drafter();
        }
        allocate_attention_kv();
        if (auto* runtime = drafter.dspine2()) { bind_dspine2(*runtime); }
        allocate_staging();
        extend_span();
        allocate_device_span();
        allocate_cache();
        plan_growth();
        require_wide_route();
        // A kernel that loads at its first launch waits for the device, behind a graph that may
        // itself wait for the host.
        for (std::size_t r = 0; sealed_kv() && r < ranks.size(); ++r) {
            RankBinding bind(device, r);
            ops::sealed::load_selected(static_cast<std::int32_t>(config.head_dim),
                                       options.kv_cache);
            ops::sealed::load_sparse(options.kv_cache);
        }
        grouped_attention        = sealed_kv() && config.indexer_block_budget() == 512;
        memory.streamed_kv       = stream_slots != 0;
        memory.kv_pool_positions = stream_slots * ops::kKvStreamPageTokens;
        memory.kv_pool_shared    = shared_pool();
        memory.context_pages     = store_pages;
        for (const auto& rank : memory.ranks) {
            memory.state_bytes += rank.state_bytes;
            memory.workspace_bytes += rank.workspace_bytes;
            memory.expert_cache_bytes += rank.expert_cache_bytes;
        }
        // Last, when the host experts have their memory. Disk experts keep the page cache.
        if (table && !stream) { (void)table->warm(NgramTableReader::kWarmReserve); }
    }

    ~Impl() {
        draft_prefetch.reset();
        // The copier's queued copies finish before the events and buffers they use go.
        for (auto& prefetch : prefetches) {
            for (auto& buffer : prefetch.buffers) {
                if (!buffer.issued.valid()) { continue; }
                try {
                    buffer.issued.get();
                } catch (...) {}
            }
        }
        pool_copier.reset();
        // A pass that failed between starting the row reads and waiting for them leaves them
        // writing into a staging buffer.
        if (table) {
            try {
                table->wait();
            } catch (...) {}
        }
        const auto reset_segments = [&](PassGraphs& shape) {
            for (std::size_t i = 0; i < shape.graphs.size(); ++i) {
                RankBinding bind(device, shape.segment_plan[i].rank);
                shape.graphs[i].reset();
            }
        };
        reset_segments(decode_graphs);
        for (auto& group : plain_groups) { reset_segments(group); }
        for (auto& shape : verify_graphs) { reset_segments(shape); }
        for (auto& [key, shape] : batch_verify_graphs) { reset_segments(shape); }
        const auto reset_chains = [&](auto& shapes) {
            for (auto& shape : shapes) {
                for (auto& graph : shape.graphs) {
                    RankBinding bind(device, model.head_rank());
                    graph.reset();
                }
            }
        };
        reset_chains(draft_graphs);
        reset_chains(step_graphs);
        reset_chains(sampled_draft_graphs);
        reset_chains(sampled_step_graphs);
        reset_chains(follow_graphs);
        reset_chains(sampled_follow_graphs);
        reset_chains(dflash2_proposals);
        reset_chains(dflash2_coupled_proposals);
        reset_chains(dflash2_contexts);
        for (auto* shapes : {&batch_proposals, &coupled_batch_proposals}) {
            for (auto& [key, shape] : *shapes) {
                std::span<PassGraphs> one(&shape, 1);
                reset_chains(one);
            }
        }
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            for (const StagedInputs& inputs : rank.inputs) {
                if (inputs.read != nullptr) { cudaEventDestroy(inputs.read); }
            }
            if (rank.done != nullptr) { cudaEventDestroy(rank.done); }
            if (rank.copied != nullptr) { cudaEventDestroy(rank.copied); }
            if (rank.routes != nullptr) { cudaEventDestroy(rank.routes); }
            if (rank.fork != nullptr) { cudaEventDestroy(rank.fork); }
            if (rank.join != nullptr) { cudaEventDestroy(rank.join); }
            if (rank.uploaded != nullptr) { cudaEventDestroy(rank.uploaded); }
            if (rank.side.fork != nullptr) { cudaEventDestroy(rank.side.fork); }
            if (rank.side.join != nullptr) { cudaEventDestroy(rank.side.join); }
            if (rank.rows_fork != nullptr) { cudaEventDestroy(rank.rows_fork); }
            if (rank.rows_join != nullptr) { cudaEventDestroy(rank.rows_join); }
            if (rank.side.stream != nullptr) { cudaStreamDestroy(rank.side.stream); }
            if (rank.ahead_fork != nullptr) { cudaEventDestroy(rank.ahead_fork); }
            if (rank.ahead_join != nullptr) { cudaEventDestroy(rank.ahead_join); }
            for (const cudaStream_t lane : rank.ahead) {
                if (lane != nullptr) { cudaStreamDestroy(lane); }
            }
        }
        for (const StagedCells& cells : mtp_staging) {
            if (cells.read != nullptr) {
                RankBinding bind(device, model.head_rank());
                cudaEventDestroy(cells.read);
            }
            if (cells.embedded != nullptr) {
                RankBinding bind(device, 0);
                cudaEventDestroy(cells.embedded);
            }
        }
        for (const cudaEvent_t mark : prompt_marks) {
            RankBinding bind(device, model.head_rank());
            cudaEventDestroy(mark);
        }
        if (follow_done != nullptr) {
            RankBinding bind(device, model.head_rank());
            cudaEventDestroy(follow_done);
            cudaEventDestroy(follow_fork);
            cudaEventDestroy(follow_join);
        }
        for (cudaEvent_t staged : dflash2_staged) {
            if (staged == nullptr) { continue; }
            RankBinding bind(device, model.head_rank());
            cudaEventDestroy(staged);
        }
        if (dflash2_configs_copied != nullptr) {
            RankBinding bind(device, model.head_rank());
            cudaEventDestroy(dflash2_configs_copied);
        }
        for (const StallEvents& events : stall_events) {
            RankBinding bind(device, rows_rank);
            if (events.wanted != nullptr) { cudaEventDestroy(events.wanted); }
            if (events.ready != nullptr) { cudaEventDestroy(events.ready); }
        }
        for (cudaEvent_t event : {stream_ready[0], stream_ready[1], stream_done[0], stream_done[1]}) {
            RankBinding bind(device, 0);
            if (event != nullptr) { cudaEventDestroy(event); }
        }
        for (std::size_t r = 0; r < prefetches.size(); ++r) {
            RankBinding bind(device, r);
            for (const auto& buffer : prefetches[r].buffers) {
                if (buffer.ready != nullptr) { cudaEventDestroy(buffer.ready); }
                if (buffer.free != nullptr) { cudaEventDestroy(buffer.free); }
            }
            for (cudaEvent_t copied : prefetches[r].copied) {
                if (copied != nullptr) { cudaEventDestroy(copied); }
            }
        }
    }

    [[nodiscard]] bool tensor() const noexcept { return model.tensor_parallel(); }

    // Whether any decode call reads its weights ahead (run_segment); the ranks create their lanes
    // only then, because idle lanes are not free (allocate_ranks). None does:
    //  - under tensor parallelism (run_tensor_segment);
    //  - in a dense model: its MLP streams its rows the whole layer long and leaves the memory no
    //    bandwidth to spare (the synthetic 27B geometry on an RTX 5090: 69.4 tok/s with the
    //    read-ahead, 76.8 without);
    //  - over native host experts: the hybrid experts' service has not run beside a lane;
    //  - over latent experts with staged misses: they keep the copy engine in every call
    //    (allocate_misses).
    [[nodiscard]] bool reads_weights_ahead() const {
        if (tensor() || config.dense()) { return false; }
        if (model.options().experts != ExpertResidency::Host) { return true; }
        const bool native = std::any_of(layers.begin(), layers.end(), [](const auto& layer) {
            return layer.moe.native.has_value();
        });
        const bool staged =
            options.expert_cache_bytes != 0 && !options.hybrid_experts.mapped_misses;
        return !native && !(config.latent_moe && staged);
    }

    // A loop adapter that runs more than one pass, and LoopCD-Hidden on its last.
    [[nodiscard]] bool loops() const noexcept { return config.loop && config.loop->looping(); }

    // Whether a pass of more than kVectorTokens columns, of one sequence or several, can give each
    // column the bits a decode step gives it (exact_wide): on one device, without a loop adapter's
    // visits, with every MoE layer's routed experts GGUF banks in device memory whose decode
    // kernels take kVectorTokens columns. Its calls of the
    // routes that change with the width are then those of verifications of up to kVectorTokens
    // columns, and a GGUF projection takes every column on the vector kernel.
    [[nodiscard]] bool wide_columns_exact() const {
        if (tensor() || device.size() != 1 || config.loop ||
            model.options().experts != ExpertResidency::Device) {
            return false;
        }
        return std::all_of(layers.begin(), layers.end(), [](const LayerPlan& plan) {
            if (plan.dense) { return true; }
            const MoePlan& m = plan.moe;
            return !m.native && !m.latent && m.banks().device_resident &&
                   (m.stq || ops::moe_experts_gguf_decode_supported(m.banks(), kVectorTokens));
        });
    }

    [[nodiscard]] bool nvfp4_experts() const noexcept {
        return std::any_of(layers.begin(), layers.end(), [](const LayerPlan& plan) {
            return !plan.dense && plan.moe.gate.format == QType::GGUF_NVFP4;
        });
    }
    [[nodiscard]] bool contrasts() const noexcept { return loops() && config.loop->cd_omega != 0; }

    // The rows of a pass's mixer products (VisitPlan::Entry::mixer_rank), the most of any pass.
    [[nodiscard]] std::int32_t loop_u_rows() const {
        std::int32_t rows = 0;
        for (const LayerPlan& plan : layers) {
            if (plan.loop && plan.loop->entry) { rows = std::max(rows, plan.loop->entry->mixer_rank); }
        }
        return rows;
    }

    // The bytes of LoopPlanes for `columns` columns.
    [[nodiscard]] std::uint64_t loop_plane_bytes(std::uint64_t columns) const {
        if (!loops()) { return 0; }
        const std::uint64_t width = std::uint64_t(config.hc_count) * config.hidden_size;
        const bool first = contrasts() && config.loop->cd_reference_first && config.loop->passes >= 3;
        return columns * ((first ? 3 : 2) * width + std::uint64_t(loop_u_rows())) * 4;
    }

    // LoopPlanes over `backing` (loop_plane_bytes(columns) bytes) for `columns` columns.
    [[nodiscard]] LoopPlanes loop_planes(void* backing, std::uint64_t columns) const {
        const std::int32_t width = static_cast<std::int32_t>(config.hc_count * config.hidden_size);
        const bool first = contrasts() && config.loop->cd_reference_first && config.loop->passes >= 3;
        auto* at         = static_cast<float*>(backing);
        LoopPlanes out;
        out.width    = width;
        out.u_rows   = loop_u_rows();
        out.anchor   = at;
        out.previous = at + std::size_t(width) * columns;
        out.first    = first ? at + 2 * std::size_t(width) * columns : nullptr;
        out.u        = at + std::size_t(first ? 3 : 2) * width * columns;
        return out;
    }

    // Every rank that runs a core visit: the pass states of a chunk's columns, and LoopCD's
    // weight of every sequence.
    void allocate_loop() {
        if (!loops()) { return; }
        for (RankState& rank : ranks) {
            const bool core = std::any_of(layers.begin(), layers.end(), [&](const LayerPlan& plan) {
                return (loop_enters(plan) || loop_exits(plan)) &&
                       (plan.rank == rank.rank || tensor());
            });
            if (!core) { continue; }
            RankBinding bind(device, rank.rank);
            rank.loop_backing = DeviceBuffer(loop_plane_bytes(options.prefill_chunk));
            rank.loop         = loop_planes(rank.loop_backing.p, options.prefill_chunk);
            memory.ranks[rank.rank].workspace_bytes += rank.loop_backing.bytes;
            if (contrasts()) {
                const std::vector<float> omega(options.sequences, config.loop->cd_omega);
                rank.loop_omega = DeviceBuffer(omega.size() * sizeof(float));
                rank.loop_omega.copy_from_host(omega.data(), omega.size() * sizeof(float));
            }
        }
    }

    [[nodiscard]] ops::LoopDeltaScale loop_delta_scale() const noexcept {
        return config.loop->delta_rms_match ? ops::LoopDeltaScale::RmsMatch
                                            : ops::LoopDeltaScale::Raw;
    }

    // Whether the adapter works on the stack before visit `plan` reads it, or after its experts.
    [[nodiscard]] static bool loop_enters(const LayerPlan& plan) noexcept {
        return plan.loop && (plan.loop->anchor || plan.loop->entry || plan.loop->mixer);
    }
    [[nodiscard]] static bool loop_exits(const LayerPlan& plan) noexcept {
        return plan.loop && (plan.loop->exit || plan.loop->keep_first || plan.loop->contrast);
    }

    // Before visit `plan` over a call's `count` columns of a completed stack (FP32 [W, count] at
    // `stack`), `planes` at the call's first column: the anchor, the pass's entry with its mixers'
    // products, and the visit's cross-pass mixer (docs/looped-qwen.md).
    void loop_enter(const LayerPlan& plan, RankState& rank, float* stack, std::int32_t count,
                    const LoopPlanes& planes) {
        const VisitPlan& visit = *plan.loop;
        const cudaStream_t s   = rank.stream;
        const auto streams     = static_cast<std::int32_t>(config.hc_count);
        Tensor x(stack, DType::FP32, {planes.width, count});
        if (visit.anchor) {
            CUDA_CHECK(cudaMemcpyAsync(planes.anchor, stack, x.bytes(), cudaMemcpyDeviceToDevice, s));
        }
        if (visit.entry) {
            const VisitPlan::Entry& e = *visit.entry;
            const Tensor anchor(planes.anchor, DType::FP32, {planes.width, count});
            const Tensor previous(planes.previous, DType::FP32, {planes.width, count});
            auto scope = rank.workspace->scope();
            ops::loop_stack_entry(anchor, previous, streams, e.state_norm, e.anchor_norm, e.down, e.up,
                                  e.state_gate, e.mix_gate,
                                  config.loop->entry_rms_match ? ops::LoopEntryScale::RmsMatch
                                                               : ops::LoopEntryScale::ReferenceRms,
                                  loop_delta_scale(), x, *rank.workspace, s);
            if (!e.mixers.empty()) {
                Tensor u(planes.u, DType::FP32, {e.mixer_rank, count});
                Tensor stats = rank.workspace->alloc(DType::FP32, {streams * count});
                ops::loop_stack_mix_project(previous, streams, e.mixers, u, stats, s);
            }
        }
        if (visit.mixer) {
            const VisitPlan::Mixer& m = *visit.mixer;
            const Tensor u(planes.u, DType::FP32, {m.u_rows, count});
            ops::loop_stack_mix_apply(x, streams, u, m.rank_offset, m.up, m.kappa, m.gamma,
                                      loop_delta_scale(), *rank.workspace, s);
        }
    }

    // After visit `plan`'s experts over the same columns, the stack completed: a pass's exit, pass
    // 0's kept as LoopCD's first reference, and LoopCD-Hidden on the last pass's by each column's
    // `lanes`.
    void loop_exit(const LayerPlan& plan, RankState& rank, float* stack, std::int32_t count,
                   const LoopPlanes& planes, const ops::LoopLaneOmega& lanes) {
        const VisitPlan& visit = *plan.loop;
        const cudaStream_t s   = rank.stream;
        Tensor x(stack, DType::FP32, {planes.width, count});
        if (visit.exit) {
            CUDA_CHECK(
                cudaMemcpyAsync(planes.previous, stack, x.bytes(), cudaMemcpyDeviceToDevice, s));
        }
        if (visit.keep_first) {
            CUDA_CHECK(cudaMemcpyAsync(planes.first, stack, x.bytes(), cudaMemcpyDeviceToDevice, s));
        }
        if (visit.contrast) {
            const LoopConfig& loop = *config.loop;
            const Tensor reference(planes.first != nullptr ? planes.first : planes.previous,
                                   DType::FP32, {planes.width, count});
            ops::loop_stack_cd_hidden(x, reference,
                                      loop.cd_per_stream ? static_cast<std::int32_t>(config.hc_count)
                                                         : 1,
                                      lanes, loop.cd_rms_match, s);
        }
    }

    void set_loop_cd(std::uint32_t sequence, bool on) {
        if (!contrasts()) { return; }
        sequences.at(sequence).loop_cd_off = !on;
        const float omega = on ? config.loop->cd_omega : 0.0F;
        for (RankState& rank : ranks) {
            if (rank.loop_omega.p == nullptr) { continue; }
            RankBinding bind(device, rank.rank);
            // Pageable source: the copy takes the value before it returns.
            CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(rank.loop_omega.p) + sequence, &omega,
                                       sizeof(omega), cudaMemcpyHostToDevice, rank.stream));
        }
    }

    // LoopCD's lanes of a pass's columns [column, column + count): each column's staged slot.
    [[nodiscard]] ops::LoopLaneOmega pass_lanes(const RankState& rank, std::int32_t column,
                                                std::int32_t count) const {
        if (!contrasts()) { return {}; }
        return {Tensor(rank.loop_omega.p, DType::FP32, {static_cast<std::int32_t>(options.sequences)}),
                Tensor(rank.lanes + column, DType::I32, {count}), 1};
    }

    // A span chunk's lanes: every column is its sequence's.
    [[nodiscard]] ops::LoopLaneOmega chunk_lanes(const RankState& rank, const SequenceState& sequence,
                                                 std::int32_t count) const {
        if (!contrasts()) { return {}; }
        return {Tensor(rank.loop_omega.p, DType::FP32, {static_cast<std::int32_t>(options.sequences)}),
                Tensor(static_cast<std::int32_t*>(rank.slot_ids.p) + sequence.slot, DType::I32, {1}),
                count};
    }

    // Tensor parallelism: the head rows rank `rank` projects.
    [[nodiscard]] std::uint64_t head_rows(std::size_t rank) const {
        const auto& rows = model.weights().head_rows;
        return rows.at(rank + 1) - rows.at(rank);
    }

    // A rank's plan and a sequence's state of layer `i`: under tensor parallelism every rank has
    // its own; otherwise the layer's stage's.
    [[nodiscard]] const LayerPlan& plan_of(std::size_t rank, std::size_t i) const {
        return rank == 0 || !tensor() ? layers[i] : rank_layers[rank - 1][i];
    }

    [[nodiscard]] LayerState& state_of(SequenceState& sequence, std::size_t rank,
                                       std::size_t i) const {
        return rank == 0 || !tensor() ? sequence.layers[i] : sequence.rank_layers[rank - 1][i];
    }

    // Calls f(rank, plan, state) for every rank's part of layer `i`: the layer's stage's, or under
    // tensor parallelism each rank's in rank order.
    template <class Sequence, class F>
    void each_part(Sequence& sequence, std::size_t i, F&& f) const {
        f(layers[i].rank, layers[i], sequence.layers[i]);
        for (std::size_t r = 1; r <= rank_layers.size(); ++r) {
            f(r, rank_layers[r - 1][i], sequence.rank_layers[r - 1][i]);
        }
    }

    // The ranks a pass runs a layer on.
    [[nodiscard]] std::size_t parts() const noexcept { return rank_layers.size() + 1; }

    // A sequence's layer states, layer by layer and within a layer rank by rank: a snapshot's
    // layers.
    [[nodiscard]] std::size_t state_count() const noexcept { return layers.size() * parts(); }

    // The snapshot layer of rank `rank`'s state of layer `i`.
    [[nodiscard]] std::size_t state_slot(std::size_t i, std::size_t rank) const noexcept {
        return i * parts() + (tensor() ? rank : 0);
    }

    // Whether `rank` runs a PLE layer: its stage's, or under tensor parallelism every rank.
    [[nodiscard]] bool ple_on(std::size_t rank) const {
        return std::any_of(layers.begin(), layers.end(), [&](const LayerPlan& p) {
            return p.ple && (p.rank == rank || tensor());
        });
    }

    void plan_weights() {
        const auto& w   = model.weights();
        embedding_table = model.token_table(0);
        {
            RankBinding bind(device, model.head_rank());
            head = make_projection(std::vector{
                model.input(tensor() ? w.head_shares[0] : w.output_head, "text/final_hidden")});
            if (tensor()) {
                whole_head =
                    make_projection(std::vector{model.input(w.output_head, "text/final_hidden")});
            }
            final_mixer = make_hc(model, w.final_mixer, config);
        }
        for (std::size_t r = 1; tensor() && r < device.size(); ++r) {
            RankBinding bind(device, r);
            rank_heads.push_back(
                make_projection(std::vector{model.input(w.head_shares[r], "text/final_hidden")}));
            rank_final_mixers.push_back(make_hc(model, w.rank_final_mixers[r - 1], config));
        }
        if (tensor()) {
            // A gather's columns fill at most kHeadGatherBytes of the widest share's rows.
            constexpr std::uint64_t kHeadGatherBytes = 16U << 20;
            std::uint64_t widest                     = 0;
            for (std::size_t r = 0; r < device.size(); ++r) {
                widest = std::max(widest, head_rows(r));
            }
            head_columns = static_cast<std::int32_t>(
                std::clamp<std::uint64_t>(kHeadGatherBytes / (widest * 2), 1, max_logit_rows));
        }
        std::vector<LayerPlan> stored;
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            stored.push_back(make_layer_plan(w.layers[i], model.stages().placement(i).stage,
                                             config.num_experts,
                                             tensor() ? &w.layers[i].moe : nullptr));
            finish_layer_plan(stored.back(), i, 0);
        }
        layers = visit_plans(std::move(stored), 0);
        for (std::size_t r = 1; tensor() && r < device.size(); ++r) {
            rank_embedding_tables.push_back(model.token_table(r));
            std::vector<LayerPlan> plans;
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                plans.push_back(make_layer_plan(model.layer_weights(r, i), r, config.num_experts,
                                                &w.layers[i].moe));
                finish_layer_plan(plans.back(), i, r);
            }
            rank_layers.push_back(visit_plans(std::move(plans), r));
        }
    }

    // The loop adapter's copy on `rank` (LoopWeights; rank 0's without tensor parallelism).
    [[nodiscard]] const LoopWeights& loop_weights(std::size_t rank) const {
        return rank == 0 ? *model.weights().loop : model.weights().rank_loop.at(rank - 1);
    }

    // An FP32 adapter parameter as stored ([rows, columns]: the Tensor [columns, rows]).
    [[nodiscard]] Tensor loop_tensor(WeightId id) const {
        const auto& shape = model.weight(id).view.shape;
        if (shape.size() == 1) {
            return direct(model, id, {static_cast<std::int32_t>(shape[0])}, DType::FP32);
        }
        return direct(model, id,
                      {static_cast<std::int32_t>(shape[1]), static_cast<std::int32_t>(shape[0])},
                      DType::FP32);
    }

    // Stored layer `layer`'s plan on `rank`: its index and, where the adapter updates its shared
    // expert, that expert's projections (the rank's run of it; make_layer_plan made them already
    // for shared_projections).
    void finish_layer_plan(LayerPlan& plan, std::uint32_t layer, std::size_t rank) {
        plan.layer = layer;
        if (plan.shared_expert || !config.loop || !config.loop->looping() ||
            layer < config.loop->core_begin || layer >= config.loop->coda_end) {
            return;
        }
        const LoopLayerWeights& adapter =
            loop_weights(rank).layers.at(layer - config.loop->core_begin);
        const auto updated = [&](LoopLoraRole role) {
            return adapter.lora[static_cast<std::size_t>(role)].has_value();
        };
        if (!updated(LoopLoraRole::SharedGate) && !updated(LoopLoraRole::SharedUp) &&
            !updated(LoopLoraRole::SharedDown)) {
            return;
        }
        const MoeWeights& moe = rank == 0 ? model.weights().layers[layer].moe
                                          : model.layer_weights(rank, layer).moe;
        RankBinding bind(device, plan.rank);
        plan.shared_expert = SharedExpertPlan{make_projection(model, {moe.shared_gate}),
                                              make_projection(model, {moe.shared_up}),
                                              make_projection(model, {moe.shared_down})};
    }

    // The plans a pass runs from the stored layers' plans on `rank`: a loop adapter's visits, each
    // a copy of its layer's plan with the adapter's work on it, or the stored plans.
    [[nodiscard]] std::vector<LayerPlan> visit_plans(std::vector<LayerPlan> stored,
                                                     std::size_t rank) const {
        if (!config.loop) { return stored; }
        const LoopConfig& loop = *config.loop;
        std::vector<LayerPlan> out;
        out.reserve(loop.visits.size());
        for (std::size_t v = 0; v < loop.visits.size(); ++v) {
            LayerPlan plan = stored.at(loop.visits[v].layer);
            if (loop.looping()) { plan.loop = visit_plan(rank, v); }
            out.push_back(std::move(plan));
        }
        return out;
    }

    // Visit `v`'s work of the adapter on `rank`, none outside the core and the coda (as
    // qwen3_5's loop_parameters builds it): the anchor, entry, mixer and exit of a core visit, the
    // low-rank updates of a later pass's core visit (gated by its rows) and of a coda visit.
    [[nodiscard]] std::optional<VisitPlan> visit_plan(std::size_t rank, std::size_t v) const {
        const LoopConfig& loop        = *config.loop;
        const qwen3_5::LoopVisit visit = loop.visits[v];
        if (visit.layer < loop.core_begin || visit.layer >= loop.coda_end) { return std::nullopt; }
        const LoopWeights& weights    = loop_weights(rank);
        const LoopLayerWeights& layer = weights.layers.at(visit.layer - loop.core_begin);
        const bool core               = loop.core(visit.layer);
        const auto row = [&](WeightId table, std::uint32_t slot) {
            const Tensor t = loop_tensor(table);
            return t.slice(1, static_cast<std::int32_t>(slot), 1).view({t.ne[0]});
        };
        const auto gate_row = [&](const qwen3_5::LoopGateWeights& gate) {
            return ops::LoopGateRow{loop_tensor(gate.base), row(gate.pass, loop.pass_slot(visit.pass)),
                                    row(gate.remaining, loop.remaining_slot(visit.pass))};
        };
        VisitPlan out;
        out.pass = visit.pass;
        if (core) {
            const bool last = visit.layer + 1 == loop.core_end;
            out.anchor      = visit.pass == 0 && visit.layer == loop.core_begin;
            out.exit        = last && visit.pass + 1 < loop.passes;
            out.keep_first  = last && visit.pass == 0 && loop.cd_reference_first &&
                             loop.passes >= 3 && loop.cd_omega != 0;
            out.contrast    = last && visit.pass + 1 == loop.passes && loop.cd_omega != 0;
            if (visit.pass == 0) { return out; }
            std::int32_t offset = 0, own = -1;
            std::vector<ops::LoopMixDown> mixers;
            for (std::uint32_t l = loop.core_begin; l < loop.core_end; ++l) {
                const auto& mixer = weights.layers.at(l - loop.core_begin).mixer;
                if (!mixer) { continue; }
                if (l == visit.layer) { own = offset; }
                mixers.push_back({loop_tensor(mixer->norm), loop_tensor(mixer->down)});
                offset += mixers.back().down.ne[1];
            }
            if (visit.layer == loop.core_begin) {
                out.entry = VisitPlan::Entry{loop_tensor(weights.state_norm),
                                             loop_tensor(weights.anchor_norm),
                                             loop_tensor(weights.down),
                                             loop_tensor(weights.up),
                                             gate_row(weights.state_gate),
                                             gate_row(weights.mix_gate),
                                             std::move(mixers),
                                             offset};
            }
            if (layer.mixer) {
                out.mixer = VisitPlan::Mixer{loop_tensor(layer.mixer->up),
                                             gate_row(layer.mixer->kappa),
                                             gate_row(layer.mixer->gamma), own, offset};
            }
        }
        for (std::size_t role = 0; role < kLoopLoraRoles; ++role) {
            const auto& stored = layer.lora[role];
            if (!stored) { continue; }
            LoraPlan& lora = out.lora[role];
            lora.down      = loop_tensor(stored->down);
            lora.up        = loop_tensor(stored->up);
            if (stored->up_gate.index != WeightId{}.index) {
                lora.up_gate = loop_tensor(stored->up_gate);
            }
            lora.gate.scale = loop.scale(static_cast<std::uint32_t>(lora.down.ne[1]));
            if (core && stored->pass_gate.index != WeightId{}.index) {
                lora.gate.pass      = row(stored->pass_gate, loop.pass_slot(visit.pass));
                lora.gate.remaining = row(stored->remaining_gate, loop.remaining_slot(visit.pass));
            }
        }
        return out;
    }

    void plan_mtp() {
        const MtpWeights& w = *model.mtp_weights();
        RankBinding bind(device, model.head_rank());
        const auto h = static_cast<std::int32_t>(config.hidden_size);
        MtpPlan plan;
        plan.embedding_norm = direct(model, w.embedding_norm, {h}, scalar_dtype());
        plan.hidden_norm = direct(model, w.hidden_norm,
                                  {static_cast<std::int32_t>(config.hc_count) * h}, scalar_dtype());
        plan.fc_embedding = make_projection(model, {w.fc_embedding});
        plan.fc_hidden    = make_projection(model, {w.fc_hidden});
        const auto& weights = model.weights();
        plan.head           = make_projection(std::vector{model.input(
            tensor() ? weights.head_shares[0] : weights.output_head, "mtp/final_hidden")});
        for (std::size_t r = 1; tensor() && r < device.size(); ++r) {
            RankBinding on_rank(device, r);
            plan.rank_heads.push_back(make_projection(
                std::vector{model.input(weights.head_shares[r], "mtp/final_hidden")}));
        }
        if (w.proposal) {
            plan.proposal_rows = static_cast<std::int32_t>(w.proposal->rows);
            plan.proposal_ids  = static_cast<const std::int32_t*>(
                direct(model, w.proposal->token_ids, {plan.proposal_rows}, DType::I32).data);
            plan.proposal = proposal_projection(*w.proposal, "mtp/final_hidden", plan.proposal_ids);
            add_mentions(plan.proposal_rows, plan.proposal_ids);
        }
        plan.layer = make_layer_plan(w.layer, model.head_rank(), model.mtp_config()->num_experts);
        plan.final_mixer = make_hc(model, w.final_mixer, config);
        mtp              = std::move(plan);
    }

    // The drafts' proposal head `p` over `input`, its rows the tokens `ids`: its own matrix, or
    // those rows of the text head through an output-row gather (ProposalWeights::head_rows).
    [[nodiscard]] Projection proposal_projection(const ProposalWeights& p, const char* input,
                                                 const std::int32_t* ids) const {
        Projection out = make_projection(std::vector{model.input(p.head, input)});
        if (!p.head_rows) { return out; }
        if (out.pieces.size() != 1) {
            throw std::invalid_argument("the proposal head reads the rows of one text head matrix");
        }
        Projection::Piece& piece        = out.pieces.front();
        piece.weight.weight.n           = static_cast<std::int32_t>(p.rows);
        piece.weight.weight.output_rows = ids;
        piece.rows                      = piece.weight.weight.n;
        out.rows                        = piece.rows;
        return out;
    }

    // The rows of DraftMentions after a proposal head's, where the whole head lies on the head
    // rank's device: `rows` and `ids` then count and name both.
    void add_mentions(std::int32_t& rows, const std::int32_t*& ids) {
        if (tensor()) { return; }
        const Projection whole = make_projection(
            std::vector{model.input(model.weights().output_head, "text/final_hidden")});
        const auto domain = static_cast<std::int32_t>(model.resources().public_token_count);
        if (whole.pieces.size() != 1 ||
            !DraftMentions::takes(whole.pieces.front().weight.weight, rows, domain)) {
            return;
        }
        mentions =
            std::make_unique<DraftMentions>(whole.pieces.front().weight.weight, ids, rows, domain);
        rows = mentions->rows();
        ids  = mentions->ids();
    }

    // The rows mentioned since the last drafts, queued before the next ones.
    void publish_mentions() {
        if (!mentions) { return; }
        RankBinding bind(device, model.head_rank());
        mentions->publish(ranks[model.head_rank()].stream);
    }

    // `logits` (BF16 [rows, n]) <- the drafts' head `head` over `hidden` (BF16 [hidden, n]), then,
    // past a proposal head's own rows, the mentioned tokens' rows.
    void draft_logits(const Projection& head, const Tensor& hidden, Tensor& logits,
                      WorkspaceArena& ws, cudaStream_t s) {
        if (!mentions) { return project(head, hidden, logits, ws, s); }
        auto scope           = ws.scope();
        const std::int32_t n = hidden.ne[1];
        // One column's two runs of rows lie one after the other in `logits` itself.
        Tensor listed = n == 1 ? Tensor(logits.data, DType::BF16, {head.rows, 1})
                               : ws.alloc(DType::BF16, {head.rows, n});
        Tensor said =
            n == 1 ? Tensor(static_cast<std::byte*>(logits.data) + std::size_t(head.rows) * 2,
                            DType::BF16, {DraftMentions::kRows, 1})
                   : ws.alloc(DType::BF16, {DraftMentions::kRows, n});
        project(head, hidden, listed, ws, s);
        ops::linear(hidden, mentions->weight(), said, s);
        if (n > 1) { ops::proposal_join_logits(listed, said, logits, s); }
    }

    // The workspace of draft_logits() over `n` columns.
    [[nodiscard]] std::size_t draft_logits_workspace(const Projection& head, std::int32_t n) const {
        const std::size_t bytes = projection_workspace(head, n);
        return mentions ? bytes + round_up(std::uint64_t(head.rows) * n * 2) +
                              round_up(std::uint64_t(DraftMentions::kRows) * n * 2)
                        : bytes;
    }

    // The visits a drafter taps: each target layer's last, which a loop's LoopCD-Hidden has
    // already corrected (as the dense loop's taps read).
    void assign_taps(std::span<const std::uint32_t> targets) {
        tap_of.assign(layers.size(), -1);
        for (std::size_t t = 0; t < targets.size(); ++t) {
            tap_of.at(config.last_visit(targets[t])) = static_cast<std::int32_t>(t);
        }
    }

    // The DFlash2 drafter's operands on the head rank (it reads the token embedding there, which
    // is rank 0's: the drafter runs on one device or under tensor parallelism), its head, and the
    // text layers it taps.
    void plan_dflash2() {
        const DFlash2Weights& w = *model.dflash2_weights();
        const DFlash2Config& c  = *model.dflash2_config();
        RankBinding bind(device, model.head_rank());
        const auto h      = static_cast<std::int32_t>(config.hidden_size);
        const auto d      = static_cast<std::int32_t>(c.attention.head_dim);
        const auto linear = [&](WeightId id) { return ops::prepare_linear_weight(model.input(id)); };
        DFlash2Operands p;
        p.context_norm         = direct(model, w.context_norm, {h});
        p.final_norm           = direct(model, w.final_norm, {h});
        p.feature_projection   = linear(w.feature_projection);
        p.selector_projection  = linear(w.selector_projection);
        p.predecessor_codebook = native_weight(model.weight(w.predecessor_codebook).view);
        p.successor_codebook   = native_weight(model.weight(w.successor_codebook).view);
        p.embedding            = embedding_table;
        for (const DFlash2LayerWeights& lw : w.layers) {
            DFlash2LayerOperands layer;
            layer.input_norm           = direct(model, lw.input_norm, {h});
            layer.post_attention_norm  = direct(model, lw.post_attention_norm, {h});
            layer.query_norm           = direct(model, lw.query_norm, {d});
            layer.key_norm             = direct(model, lw.key_norm, {d});
            layer.attention_base       = direct(model, lw.attention_base, {h, 2, 2});
            layer.mlp_base             = direct(model, lw.mlp_base, {h, 2, 2});
            layer.query                = linear(lw.query);
            layer.key                  = linear(lw.key);
            layer.value                = linear(lw.value);
            layer.context_key          = linear(lw.context_key);
            layer.context_value        = linear(lw.context_value);
            layer.output               = linear(lw.output);
            layer.gate                 = linear(lw.gate);
            layer.up                   = linear(lw.up);
            layer.down                 = linear(lw.down);
            layer.attention_projection = linear(lw.attention_projection);
            layer.mlp_projection       = linear(lw.mlp_projection);
            p.layers.push_back(std::move(layer));
        }
        if (w.proposal) {
            // --lm-head-draft: the artifact's proposal head, its rows the tokens it lists.
            dflash2_head_rows = static_cast<std::int32_t>(w.proposal->rows);
            dflash2_head_ids  = static_cast<const std::int32_t*>(
                direct(model, w.proposal->token_ids, {dflash2_head_rows}, DType::I32).data);
            dflash2_head =
                proposal_projection(*w.proposal, "dflash2/final_hidden", dflash2_head_ids);
            add_mentions(dflash2_head_rows, dflash2_head_ids);
        } else {
            dflash2_head_rows = static_cast<std::int32_t>(config.vocab_size);
            if (tensor()) {
                const auto& shares = model.weights().head_shares;
                for (std::size_t r = 0; r < device.size(); ++r) {
                    RankBinding rank(device, r);
                    dflash2_rank_heads.push_back(make_projection(
                        std::vector{model.input(shares[r], "dflash2/final_hidden")}));
                }
                dflash2_head_columns =
                    std::min(head_columns,
                             static_cast<std::int32_t>(options.draft_tokens * options.sequences));
            } else {
                dflash2_head = make_projection(
                    std::vector{model.input(model.weights().output_head, "dflash2/final_hidden")});
            }
        }
        assign_taps(c.target_layer_ids);
        tap_reads        = c.dflash2->feature == qwen3_5::DFlash2Config::Feature::AttentionRead;
        dflash2_operands = std::move(p);
    }

    // Shard-local logits and projection or selection scratch, alongside the exchanged candidates
    // and (on a receiving rank) the drafter's final hidden columns.
    [[nodiscard]] std::size_t dflash2_shard_workspace(std::size_t r) const {
        const auto cols  = dflash2_head_columns;
        const auto lists = r == 0 ? device.size() : std::size_t(1);
        return round_up(lists * kDFlashCandidates * cols * sizeof(std::int64_t)) +
               round_up(head_rows(r) * cols * 2) +
               (r == 0 ? 0 : round_up(std::uint64_t(config.hidden_size) * cols * 2)) +
               std::max(projection_workspace(dflash2_rank_heads[r], cols),
                        ops::candidate_topk_workspace_capacity_bytes(cols));
    }

    // The standalone DSpine drafter's head (the text's own use of the whole head on the head
    // rank) and the text layers it taps: the mean of a tapped layer's streams.
    void plan_dspine() {
        const dspine::Config& c = model.dspine()->config();
        if (c.version == 2 && (device.size() != 1 || options.sequences != 1 ||
            (options.kv_cache != KvCacheStorage::BFloat16 &&
             options.kv_cache != KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 &&
             options.kv_cache != KvCacheStorage::Int8Group64) || options.gdn_state_fp16 ||
            config.visits() != 40 || config.head_dim != 256 || config.num_key_value_heads != 2 ||
            config.indexer_block_budget() != 512)) {
            throw std::invalid_argument("DSpine2 b8 requires Qwen4-35B, one GPU, one sequence, FP32 GDN and BF16, int8 or rk8v4 KV");
        }
        RankBinding bind(device, model.head_rank());
        dflash2_head = make_projection(
            std::vector{model.input(model.weights().output_head, "text/final_hidden")});
        assign_taps(c.target_layer_ids);
        if (c.version == 2) {
            // Capture the inputs to linear attention 34/38 and the final mixer output.
            tap_reads = true;
            tap_of.at(33) = 5;
            tap_of.at(37) = 6;
            tap_of.at(39) = 7;
        }
    }

    // The feature columns a pass captures: a verification of every sequence, each sequence's
    // last window positions of the widest prompt call (a chunk, or a span packing every sequence's
    // prompt), whose context the ring takes, and a span's two windows of one sequence, before its
    // cut and at its end (Executor::forward).
    [[nodiscard]] std::uint32_t planned_feature_columns() const {
        const std::uint32_t window = drafter_window();
        const std::uint32_t span   = planned_span_tokens();
        const std::uint32_t prompt = std::max(options.prefill_chunk, span);
        return std::max({verify_columns, std::min(prompt, window * options.sequences),
                         std::min(span, 2 * window)});
    }

    // A layer's operands on its rank; `experts` its routed experts (the MTP block may keep more
    // than an expert-pruned text model). Under tensor parallelism `banks` lists every rank's routed
    // experts of the layer, and the plan is the rank's share.
    LayerPlan make_layer_plan(const LayerWeights& lw, std::size_t rank, std::uint32_t experts,
                              const MoeWeights* banks = nullptr) {
        LayerPlan plan;
        plan.rank = rank;
        RankBinding bind(device, plan.rank);
        plan.attn_hc = make_hc(model, lw.attn_hc, config);
        plan.mlp_hc  = make_hc(model, lw.mlp_hc, config);
        const TensorShare share = banks != nullptr ? model.share(rank) : TensorShare{};
        if (const auto* g = std::get_if<GdnWeights>(&lw.mixer)) {
            GdnPlan gdn;
            gdn.key_heads = static_cast<std::int32_t>(
                banks != nullptr ? share.key_head_end - share.key_head_begin
                                 : config.linear_num_key_heads);
            gdn.value_heads = gdn.key_heads * static_cast<std::int32_t>(
                                                  config.linear_num_value_heads /
                                                  config.linear_num_key_heads);
            gdn.qkv             = make_projection(model, {g->query, g->key, g->value});
            gdn.z               = make_projection(model, {g->z});
            gdn.a               = make_projection(model, {g->a_projection});
            gdn.b               = make_projection(model, {g->b_projection});
            gdn.output          = make_projection(model, {g->output});
            const auto channels = static_cast<std::int32_t>(gdn.qkv.rows);
            gdn.convolution =
                direct(model, g->convolution,
                       {channels, static_cast<std::int32_t>(config.linear_conv_kernel_dim)},
                       scalar_dtype());
            gdn.a_log   = direct(model, g->a_log, {gdn.value_heads}, DType::FP32);
            gdn.dt_bias = direct(model, g->dt_bias, {gdn.value_heads}, DType::FP32);
            gdn.norm =
                direct(model, g->norm, {static_cast<std::int32_t>(config.linear_value_head_dim)},
                       scalar_dtype());
            plan.gdn = std::move(gdn);
        } else if (const auto* sparse = std::get_if<SparseAttentionWeights>(&lw.mixer)) {
            const auto& a = *sparse;
            QsaPlan qsa;
            qsa.kv_heads = static_cast<std::int32_t>(
                banks != nullptr ? share.kv_head_end - share.kv_head_begin
                                 : config.num_key_value_heads);
            qsa.query            = make_projection(model, {a.query});
            qsa.gate             = make_projection(model, {a.gate});
            qsa.key              = make_projection(model, {a.key});
            qsa.value            = make_projection(model, {a.value});
            qsa.index            = make_projection(model, {a.index_query, a.index_key});
            qsa.output           = make_projection(model, {a.output});
            const auto d         = static_cast<std::int32_t>(config.head_dim);
            const auto di        = static_cast<std::int32_t>(config.indexer_head_dim);
            qsa.query_norm       = direct(model, a.query_norm, {d}, scalar_dtype());
            qsa.key_norm         = direct(model, a.key_norm, {d}, scalar_dtype());
            qsa.index_query_norm = direct(model, a.index_query_norm, {di}, scalar_dtype());
            qsa.index_key_norm   = direct(model, a.index_key_norm, {di}, scalar_dtype());
            plan.qsa             = std::move(qsa);
        }
        // Without the n-gram table the injection adds nothing (an all-zero embedding projects
        // to zero keys and values), so the layer runs without it.
        if (lw.ple && options.ngram) {
            PlePlan ple;
            ple.key          = make_projection(model, {lw.ple->key});
            ple.value        = make_projection(model, {lw.ple->value});
            const auto width = static_cast<std::int32_t>(config.hc_count * config.hidden_size);
            ple.norm_key     = direct(model, lw.ple->norm_key, {width}, scalar_dtype());
            ple.norm_query   = direct(model, lw.ple->norm_query, {width}, scalar_dtype());
            ple.norm_conv    = direct(model, lw.ple->norm_conv, {width}, scalar_dtype());
            ple.convolution  = direct(
                model, lw.ple->convolution,
                {static_cast<std::int32_t>(config.ple_conv_kernel_size), width}, scalar_dtype());
            plan.ple = std::move(ple);
        }
        if (lw.dense) {
            plan.dense = make_dense_plan(*lw.dense);
            return plan;
        }
        const auto h    = static_cast<std::int32_t>(config.hidden_size);
        plan.moe.router = direct(model, lw.moe.router, {h, static_cast<std::int32_t>(experts)});
        plan.moe.shared_gate = direct(model, lw.moe.shared_score, {h});
        plan.moe.iq1m_matrix = options.iq1m_matrix;
        plan.moe.top         = static_cast<std::int32_t>(config.num_experts_per_tok);
        plan.moe.hidden      = static_cast<std::int32_t>(config.hidden_size);
        plan.moe.nvfp4_a4    = options.nvfp4_a4;
        if (lw.moe.expert_scales) {
            plan.moe.expert_scales = direct(model, *lw.moe.expert_scales,
                                            {3, static_cast<std::int32_t>(experts)}, DType::FP32);
        }
        if (banks != nullptr) {
            plan.moe.share           = true;
            plan.moe.expert_begin    = share.expert_begin;
            plan.moe.expert_end      = share.expert_end;
            plan.moe.gate            = make_rank_table(model, banks->gate, rank);
            plan.moe.up              = make_rank_table(model, banks->up, rank);
            plan.moe.down            = make_rank_table(model, banks->down, rank);
            plan.moe.device_resident   = true;
            plan.moe.nvfp4_tc          = options.nvfp4_tc;
            plan_shared_expert(plan, lw.moe);
            if (lw.moe.latent) {
                plan.moe.group_begin = lw.moe.latent->group_begin;
                plan.moe.group_end   = lw.moe.latent->group_end;
                plan.moe.latent      = make_latent_plan(*lw.moe.latent, experts,
                                                        plan.moe.group_begin, plan.moe.group_end);
            }
            return plan;
        }
        if (lw.moe.input_basis) {
            const bool pinned = model.options().experts == ExpertResidency::Host;
            StqBank gate_up, down;
            plan.moe.gate =
                make_stq_table(model, lw.moe.gate, lw.moe.located_gate, pinned, gate_up);
            plan.moe.up   = make_empty_table(plan.moe.gate);
            plan.moe.down = make_stq_table(model, lw.moe.down, lw.moe.located_down, pinned, down);
            const auto stq = std::make_shared<StqExpertPlan>(
                gate_up, down, model.rpbh_input(*lw.moe.input_basis, rank),
                model.rpbh_input(*lw.moe.middle_basis, rank));
            plan.moe.stq             = stq;
            plan.moe.device_resident = !pinned;
            plan_shared_expert(plan, lw.moe);
            const SharedExpertPlan& shared = *plan.shared_expert;
            const std::array rows{&shared.gate, &shared.up, &shared.down};
            if (std::all_of(rows.begin(), rows.end(), [](const Projection* p) {
                    return p->pieces.size() == 1 && is_stq(p->pieces.front().weight.weight.qtype);
                })) {
                stq->share(shared.gate.pieces.front().weight.weight,
                           shared.up.pieces.front().weight.weight,
                           shared.down.pieces.front().weight.weight);
            }
            return plan;
        }
        // The native MoE detection reads the first gate expert's format. An expert bank's binding
        // may be a row-range slice of its fused parent, so this expert-bank query carries the flag
        // the compute bindings carry; the dense complete-parent ABI does not apply to it.
        if (!lw.moe.gate.empty() &&
            !is_gguf(native_weight(model.weight(lw.moe.gate.front()).view, 0.0F,
                                   /*expert_bank=*/true).qtype)) {
            const auto width = static_cast<std::int32_t>(config.moe_intermediate_size);
            const auto shared_width = static_cast<std::int32_t>(config.shared_expert_intermediate_size);
            NativeMoePlan native;
            native.gate = make_native_table(model, lw.moe.gate, width, h);
            native.up = make_native_table(model, lw.moe.up, width, h);
            native.down = make_native_table(model, lw.moe.down, h, width);
            native.shared_gate = make_native_table(model, std::span(&lw.moe.shared_gate, 1),
                                                   shared_width, h);
            native.shared_up   = make_native_table(model, std::span(&lw.moe.shared_up, 1),
                                                   shared_width, h);
            native.shared_down = make_native_table(model, std::span(&lw.moe.shared_down, 1), h,
                                                   shared_width);
            native.experts = static_cast<std::int32_t>(lw.moe.gate.size());
            plan.moe.native = std::move(native);
            return plan;
        }
        // Disk residency for a row-scaled FP8 bank: the experts stay in the artifact's files and
        // the expert stream reads them into a device cache, materializing the native kernel's
        // Weight operands in the located tables (allocate_cache builds the stream). The shared
        // expert stays device-resident and is bound through the usual native path.
        if (lw.moe.gate.empty() && !lw.moe.located_gate.empty() &&
            lw.moe.located_gate.front().format == QType::FP8_E4M3FN_ROW_BF16) {
            const auto shared_width =
                static_cast<std::int32_t>(config.shared_expert_intermediate_size);
            // The streamed tables retain the same FP8 operands as the device banks.
            const auto& d       = device.rank(rank);
            const bool fallback = ops::device_tier(d.device) != ops::DeviceTier::Blackwell &&
                                  !(model.options().ada_fp8 &&
                                    d.compute_capability() == ops::kSm89ComputeCapability);
            plan.moe.gate = make_located_fp8_table(lw.moe.located_gate);
            plan.moe.up   = make_located_fp8_table(lw.moe.located_up);
            plan.moe.down = make_located_fp8_table(lw.moe.located_down);
            NativeMoePlan native;
            for (NativeExpertTable* bank : {&native.gate, &native.up, &native.down}) {
                bank->format   = plan.moe.gate.format;
                bank->e4m3_a16 = fallback;
            }
            native.shared_gate = make_native_table(model, std::span(&lw.moe.shared_gate, 1),
                                                   shared_width, h);
            native.shared_up   = make_native_table(model, std::span(&lw.moe.shared_up, 1),
                                                   shared_width, h);
            native.shared_down = make_native_table(model, std::span(&lw.moe.shared_down, 1), h,
                                                   shared_width);
            native.experts     = static_cast<std::int32_t>(lw.moe.located_gate.size());
            plan.moe.native    = std::move(native);
            return plan;
        }
        if (lw.moe.latent) {
            plan.moe.latent =
                make_latent_plan(*lw.moe.latent, experts, 0, config.latent_moe->groups);
        }
        if (lw.moe.gate.empty()) {
            plan.moe.gate = make_located_table(lw.moe.located_gate);
            plan.moe.up   = make_located_table(lw.moe.located_up);
            plan.moe.down = make_located_table(lw.moe.located_down);
        } else {
            const bool pinned_experts = model.options().experts == ExpertResidency::Host;
            plan.moe.gate = make_table(model, lw.moe.gate, pinned_experts);
            plan.moe.up   = make_table(model, lw.moe.up, pinned_experts);
            plan.moe.down = make_table(model, lw.moe.down, pinned_experts);
        }
        plan.moe.device_resident   = model.options().experts != ExpertResidency::Host;
        plan.moe.nvfp4_tc =
            options.nvfp4_tc && model.options().experts == ExpertResidency::Device;
        plan_shared_expert(plan, lw.moe);
        return plan;
    }

    // The shared expert beside GGUF routed experts (the rank's run of it under tensor
    // parallelism): GGUF blocks join the routed call's tables; another format (BF16 rows) runs
    // through its projections after every routed call, which leaves it out (shared_projections).
    void plan_shared_expert(LayerPlan& plan, const MoeWeights& moe) const {
        const std::array<WeightId, 3> ids{moe.shared_gate, moe.shared_up, moe.shared_down};
        const bool blocks = std::all_of(ids.begin(), ids.end(), [&](WeightId id) {
            return is_gguf(native_weight(model.weight(id).view).qtype);
        });
        if (blocks && !plan.moe.stq) {
            plan.moe.shared_gate_table = make_table(model, std::span(&moe.shared_gate, 1));
            plan.moe.shared_up_table   = make_table(model, std::span(&moe.shared_up, 1));
            plan.moe.shared_down_table = make_table(model, std::span(&moe.shared_down, 1));
            return;
        }
        // The latent calls always add the shared expert from their tables.
        if (moe.latent) {
            throw std::invalid_argument(model.weight(moe.shared_gate).name +
                                        ": a latent MoE's shared expert takes GGUF block banks");
        }
        plan.shared_expert      = SharedExpertPlan{make_projection(model, {moe.shared_gate}),
                                                   make_projection(model, {moe.shared_up}),
                                                   make_projection(model, {moe.shared_down})};
        plan.shared_projections = true;
    }

    // Dense Qwen4's MLP operands on the layer's device (DensePlan).
    [[nodiscard]] DensePlan make_dense_plan(const DenseWeights& w) const {
        const ops::WeightInput gate = model.input(w.gate);
        const ops::WeightInput up   = model.input(w.up);
        const auto gguf             = [](const ops::WeightInput& input) {
            return !input.weight.parts.empty() && input.weight.parts.front().parent != nullptr &&
                   is_gguf(input.weight.parts.front().parent->geometry.format);
        };
        DensePlan out;
        if (const std::array inputs{gate, up}; gguf(gate) && ops::joins(inputs)) {
            out.gate_up = ops::prepare_linear_swiglu_weight(gate, up);
        } else {
            out.gate_up = ops::prepare_linear_weight(gate);
            out.up      = ops::prepare_linear_weight(up);
        }
        out.down = ops::prepare_linear_weight(model.input(w.down));
        out.rows = out.down.weight.k;
        return out;
    }

    // A layer's latent operands on its device: the groups [begin, end) of its encoder and decoder
    // (all of them, or a tensor-parallel rank's), the labels and the multipliers.
    [[nodiscard]] LatentPlan make_latent_plan(const LatentWeights& l, std::uint32_t experts,
                                              std::uint32_t begin, std::uint32_t end) const {
        const auto& latent = *config.latent_moe;
        LatentPlan out;
        out.width  = static_cast<std::int32_t>(latent.width);
        out.groups = static_cast<std::int32_t>(latent.groups);
        out.encode = make_group_table(model, l.encode, latent.groups, begin, end);
        out.decode = make_group_table(model, l.decode, latent.groups, begin, end);
        out.labels = direct(model, l.labels, {static_cast<std::int32_t>(experts)}, DType::I32);
        if (l.expert_scales) {
            out.expert_scales = direct(model, *l.expert_scales,
                                       {3, static_cast<std::int32_t>(experts)}, DType::FP32);
        }
        if (l.column_scale) {
            out.column_scale = direct(model, *l.column_scale, {out.width}, DType::FP32);
        }
        return out;
    }

    void plan_segments() {
        std::vector<Segment> ranges;
        std::vector<bool> ple_seen(device.size(), false);
        bool first_ple = true;
        Segment current{.rank = 0, .begin = 0, .end = 0, .embed = true};
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const std::size_t rank = layers[i].rank;
            const bool rows        = layers[i].ple.has_value() && !ple_seen[rank];
            if (rows) {
                ple_seen[rank] = true;
                if (std::exchange(first_ple, false)) { rows_rank = rank; }
            }
            if (rank != current.rank || rows) {
                if (current.end > current.begin || current.embed) { ranges.push_back(current); }
                current = Segment{.rank = rank, .begin = i, .end = i, .rows = rows};
            }
            current.end = i + 1;
        }
        if (current.rank != model.head_rank()) {
            ranges.push_back(current);
            current =
                Segment{.rank = model.head_rank(), .begin = layers.size(), .end = layers.size()};
        }
        current.head = true;
        ranges.push_back(current);
        // Launch-sized pieces; a boundary writes the stack before the next layer reads it, the
        // rounding the fused write-read takes (hyper_connection_write_read).
        const auto split = [&](std::vector<Segment>& pieces, bool grow) {
            for (Segment piece : ranges) {
                std::size_t most = kSegmentLayers;
                while (piece.end - piece.begin > most) {
                    Segment first = piece;
                    first.end     = piece.begin + most;
                    first.head    = false;
                    pieces.push_back(first);
                    piece.begin = first.end;
                    piece.embed = false;
                    piece.rows  = false;
                    if (grow) { most *= 2; }
                }
                pieces.push_back(piece);
            }
        };
        split(segments, true);
        // On one Blackwell device, growing graphs can delay the host service's copies while
        // another GPU client runs. Keep its verification graphs at most six layers long.
        if (device.size() == 1 && model.options().experts == ExpertResidency::Host &&
            ops::device_tier(device.device_ids().front()) == ops::DeviceTier::Blackwell) {
            split(short_verify_segments, false);
        }
    }

    // The workspace of a text layer's expert call of `tokens` tokens (ops::moe_experts_gguf).
    [[nodiscard]] std::size_t expert_workspace(std::int32_t experts, std::int32_t tokens) const {
        const auto hidden = static_cast<std::int32_t>(config.hidden_size);
        const auto top    = static_cast<std::int32_t>(config.num_experts_per_tok);
        std::size_t bytes = 0;
        bool blocks       = layers.empty();
        for (const LayerPlan& plan : layers) {
            if (plan.moe.stq) {
                bytes = std::max(bytes, ops::moe_experts_stq_workspace_bytes(
                                            hidden, experts, tokens, top, plan.moe.stq->weights));
            } else {
                blocks = true;
            }
        }
        if (!blocks) { return bytes; }
        return std::max(bytes, ops::moe_experts_gguf_workspace_bytes(
                                   hidden, experts, tokens, config.expert_output_scales, top));
    }

    // The workspace of `rank`'s calls; without `lent`, of all but what runs while the expert cache
    // has given back what it borrows (lent_workspace): a span's wide expert calls and a streamed
    // Vision item's window.
    [[nodiscard]] std::size_t workspace_bytes(std::size_t rank, bool lent = true,
                                               bool include_vision = true) const {
        const std::int32_t t = static_cast<std::int32_t>(options.prefill_chunk);
        const std::uint32_t chunks = lent && rank == 0 ? planned_group_chunks() : 1;
        std::size_t bytes    = ops::hyper_connection_read_workspace_bytes(
            static_cast<std::int32_t>(config.hc_count),
            static_cast<std::int32_t>(config.hidden_size),
            static_cast<std::int32_t>(config.hc_lowrank), t);
        const auto hidden    = static_cast<std::int32_t>(config.hidden_size);
        const auto experts   = static_cast<std::int32_t>(config.num_experts);
        const auto top       = static_cast<std::int32_t>(config.num_experts_per_tok);
        if (!config.dense()) {
            bytes = std::max({bytes, expert_workspace(experts, t),
                              ops::moe_route_workspace_bytes(t, experts, hidden)});
        }
        if (tensor() && !config.dense()) {
            // A rank's experts' fixed-point part, held beside the part's own workspace.
            bytes = std::max(
                bytes, ops::moe_experts_gguf_part_workspace_bytes(hidden, experts, t,
                                                                  config.expert_output_scales, top) +
                           round_up(std::uint64_t(config.hidden_size) * t * 8));
        }
        if (chunks > 1) { bytes = std::max(bytes, group_workspace(group_tokens(chunks))); }
        if (include_vision && lent && rank == 0) { bytes = std::max(bytes, vision_window); }
        std::vector<const LayerPlan*> planned;
        for (const auto& plan : layers) {
            if (plan.rank == rank) { planned.push_back(&plan); }
        }
        if (tensor() && rank > 0) {
            for (const auto& plan : rank_layers[rank - 1]) { planned.push_back(&plan); }
        }
        if (mtp && rank == model.head_rank()) {
            planned.push_back(&mtp->layer);
            if (!config.dense()) {
                const auto drafted = static_cast<std::int32_t>(model.mtp_config()->num_experts);
                bytes = std::max(
                    {bytes, ops::moe_route_workspace_bytes(t, drafted, hidden),
                     // The MTP block's calls over cached experts only: their kept ids and weights.
                     (mtp->layer.moe.stq
                          ? ops::moe_experts_stq_workspace_bytes(hidden, drafted, t, top,
                                                                 mtp->layer.moe.stq->weights)
                          : ops::moe_experts_gguf_workspace_bytes(hidden, drafted, t, false, top)) +
                         2 * ((std::size_t(config.num_experts_per_tok) * t * 4 + 255) / 256 *
                              256)});
            }
            bytes = std::max(
                {bytes, projection_workspace(mtp->fc_embedding, t),
                 projection_workspace(mtp->fc_hidden,
                                      t * static_cast<std::int32_t>(config.hc_count)),
                 projection_workspace(mtp->head, static_cast<std::int32_t>(max_logit_rows)),
                 mtp->proposal ? draft_logits_workspace(*mtp->proposal,
                                                        static_cast<std::int32_t>(max_logit_rows))
                               : 0,
                 ops::argmax_logprobs_workspace_bytes(
                     std::max(static_cast<std::int32_t>(model.resources().public_token_count),
                              mtp->proposal_rows),
                     static_cast<std::int32_t>(options.sequences)),
                 // A sampled draft step's sampler, beside the step's argmax pair for the prefetch;
                 // with a proposal head, beside its logits spread over the public tokens.
                 options.sampled_drafts
                     ? ops::sampling_workspace_capacity_bytes(
                           static_cast<std::int32_t>(model.resources().public_token_count), 1,
                           static_cast<std::int32_t>(options.sequences)) +
                           2 * round_up(std::uint64_t(options.sequences) * 4) +
                           (mtp->proposal ? round_up(std::uint64_t(options.sequences) *
                                                     model.resources().public_token_count * 4)
                                          : 0)
                     : 0});
        }
        for (const LayerPlan* layer : planned) {
            const LayerPlan& plan = *layer;
            if (plan.dense) { bytes = std::max(bytes, dense_workspace(*plan.dense, t)); }
            if (plan.moe.native) {
                bytes = std::max(bytes, ops::moe_experts_native_workspace_bytes(t, top));
            }
            if (plan.moe.latent) {
                // The staged misses take a whole chunk; a single call, a span group's included,
                // a slice of at most kGgufLatentSliceTokens.
                const std::int32_t call =
                    std::min(static_cast<std::int32_t>(chunks) * t, ops::kGgufLatentSliceTokens);
                const auto& latent       = *plan.moe.latent;
                bytes = std::max({bytes,
                                  ops::moe_latent_gguf_workspace_bytes(t, latent.width, latent.groups, top),
                                  ops::moe_latent_gguf_workspace_bytes(call, latent.width,
                                                                       latent.groups, top)});
                if (tensor()) {
                    // A rank's groups' fixed-point part, held beside the part's own workspace.
                    bytes = std::max(bytes, ops::moe_latent_gguf_workspace_bytes(t, latent.width,
                                                                                 latent.groups, top) +
                                                round_up(std::uint64_t(config.hidden_size) * t * 8));
                }
            }
            if (plan.gdn) {
                bytes = std::max({bytes,
                                  projections_workspace({&plan.gdn->qkv, &plan.gdn->z,
                                                         &plan.gdn->a, &plan.gdn->b},
                                                        t),
                                  projection_workspace(plan.gdn->output, t)});
                // The rank's own heads: a tensor-parallel rank runs only its share of them.
                bytes = std::max(bytes, ops::gated_delta_net_workspace_capacity_bytes(
                                            plan.gdn->key_heads, plan.gdn->value_heads, true, 1, t));
            }
            if (plan.qsa) {
                std::array<const Projection*, 2> fp32_outputs{};
                if (options.kv_cache == KvCacheStorage::Float16) {
                    fp32_outputs = {&plan.qsa->key, &plan.qsa->value};
                }
                bytes = std::max(
                    {bytes,
                     projections_workspace({&plan.qsa->query, &plan.qsa->gate, &plan.qsa->key,
                                            &plan.qsa->value, &plan.qsa->index},
                                           t, fp32_outputs),
                     projection_workspace(plan.qsa->output, t)});
                bytes = std::max(
                    bytes,
                    2 * kv_window_bytes(plan.qsa->kv_heads, t) +
                        std::max(
                            {ops::qsa_indexer_select_workspace_bytes(
                                 t, static_cast<std::int32_t>(pooled_slots), select_span_bytes),
                             ops::kv_stream_visited_bytes(static_cast<std::int32_t>(pages)),
                             ops::sparse_softmax_attention_workspace_bytes(t, options.kv_cache),
                             ops::sparse_softmax_attention_workspace_bytes(
                                 t, draft_kv_layout.storage)}));
            }
            if (plan.ple) {
                bytes = std::max(
                    {bytes, projections_workspace({&plan.ple->key, &plan.ple->value}, t),
                     ops::ple_inject_workspace_bytes(static_cast<std::int32_t>(config.hidden_size),
                                                     t)});
            }
            if (plan.loop) {
                bytes = std::max(bytes, loop_workspace(plan, t));
            } else if (plan.own_shared()) {
                bytes = std::max(bytes, shared_expert_workspace(*plan.shared_expert, t, 0));
            }
        }
        if (tensor()) {
            // A gather's columns of the rank's head rows, of the text or of a draft; rank 0 places
            // every rank's rows of them into the logits from one buffer.
            const Projection& own = rank == 0 ? head : rank_heads.at(rank - 1);
            std::size_t gather    = 0;
            for (std::size_t r = 0; rank == 0 && r < device.size(); ++r) {
                gather = std::max<std::size_t>(
                    gather, round_up(head_rows(r) * std::uint64_t(head_columns) * 2));
            }
            std::size_t projected = projection_workspace(own, head_columns);
            if (mtp) {
                projected = std::max(
                    projected,
                    projection_workspace(rank == 0 ? mtp->head : mtp->rank_heads.at(rank - 1),
                                         head_columns));
            }
            bytes = std::max(bytes, projected + gather);
            if (mtp) {
                const int cols   = std::min(head_columns, static_cast<int>(options.sequences));
                const int picks  = options.sampled_drafts ? kSamplingTopKCap : 1;
                const auto lists = rank == 0 ? device.size() : std::size_t(1);
                const auto keys =
                    round_up(std::uint64_t(cols) * picks * lists * sizeof(std::int64_t));
                const auto sort =
                    options.sampled_drafts
                        ? ops::draft_shard_workspace_bytes(static_cast<int>(head_rows(rank)), cols)
                        : 0;
                bytes = std::max<std::size_t>(bytes, gather + keys + sort);
            }
            if (rank == 0) {
                bytes = std::max(bytes, projection_workspace(whole_head,
                                                             std::max(head_columns, whole_columns)));
            }
        } else if (rank == model.head_rank()) {
            bytes = std::max(bytes,
                             projection_workspace(head, static_cast<std::int32_t>(max_logit_rows)));
        }
        if (options.dspine && verify_width > 0 && rank == model.head_rank() && model.dspine()->config().version == 2) {
            bytes = std::max(bytes, dspine::DSpine2Runtime::proposal_workspace_bytes(
                *model.dspine(), 8, static_cast<int>(options.sequences)));
        } else if (options.dspine && verify_width > 0 && rank == model.head_rank()) {
            const dspine::Model& spine = *model.dspine();
            const auto s               = static_cast<std::int32_t>(options.sequences);
            const auto proposal_width  = static_cast<std::int32_t>(options.draft_tokens + 1);
            const std::uint32_t window = drafter_window();
            const auto prepare = dspine::Drafter::prepare_columns(spine, s, proposal_width);
            bytes              = std::max(
                {bytes,
                 dspine::Drafter::proposal_workspace_bytes(
                     spine, DType::BF16, window, options.max_context, proposal_width, s,
                     projection_workspace(dflash2_head, (proposal_width - 1) * s)),
                 dspine::Drafter::context_workspace_bytes(
                     spine, window, static_cast<std::int32_t>(planned_feature_columns()), 1),
                 dspine::Drafter::context_workspace_bytes(
                     spine, window, static_cast<std::int32_t>(verify_width), s),
                 dspine::Drafter::prepare_workspace_bytes(
                     spine, DType::BF16, s, proposal_width, projection_workspace(dflash2_head, prepare))});
        }
        if (dflash2_head_columns && rank > 0) {
            bytes = std::max(bytes, dflash2_shard_workspace(rank));
        }
        if (dflash2_operands && rank == model.head_rank()) {
            const auto masks = static_cast<std::int32_t>(options.draft_tokens * options.sequences);
            const auto selection =
                dflash2_head_columns
                    ? dflash2_shard_workspace(rank)
                    : round_up(std::uint64_t(dflash2_head_rows) * masks * 2) +
                          std::max(draft_logits_workspace(dflash2_head, masks),
                                   ops::candidate_topk_workspace_capacity_bytes(masks));
            bytes =
                std::max(bytes, DFlash2Drafter::workspace_bytes(
                                    *dflash2_operands, *model.dflash2_config(), config.hidden_size,
                                    static_cast<std::int32_t>(options.sequences),
                                    static_cast<std::int32_t>(options.draft_tokens + 1),
                                    static_cast<std::int32_t>(planned_feature_columns()),
                                    options.max_context, selection));
        }
        if (model.dmtp() && verify_width > 0 && rank == model.head_rank()) {
            bytes = std::max(bytes, DmtpDrafter::workspace_bytes(
                                        *model.dmtp(),
                                        static_cast<std::int32_t>(planned_feature_columns()),
                                        draft_logits_workspace(dflash2_head, DmtpModel::masks)));
        }
        if (tap_reads && rank == model.head_rank()) {
            // A tap's attention read of its feature columns and their mixed input
            // (capture_tap).
            const auto columns = static_cast<std::int32_t>(planned_feature_columns());
            bytes              = std::max<std::size_t>(
                bytes, ops::hyper_connection_read_workspace_bytes(
                           static_cast<std::int32_t>(config.hc_count),
                           static_cast<std::int32_t>(config.hidden_size),
                           static_cast<std::int32_t>(config.hc_lowrank), columns) +
                           round_up(std::uint64_t(config.hidden_size) * columns * 2));
        }
        return bytes + (16U << 20);
    }

    // The workspace of a loop visit's own calls over `t` columns: its pass entry with the mixers'
    // statistics, a projection group's or router's update u (lowrank_project: at most 128 rows)
    // beside the router's own, and a shared expert computed with its updates (add_shared_expert).
    [[nodiscard]] std::size_t loop_workspace(const LayerPlan& plan, std::int32_t t) const {
        const VisitPlan& visit = *plan.loop;
        const auto streams     = static_cast<std::int32_t>(config.hc_count);
        const std::uint64_t u  = round_up(std::uint64_t(128) * t * 4);
        std::size_t bytes =
            u + ops::moe_route_workspace_bytes(t, static_cast<std::int32_t>(config.num_experts),
                                               static_cast<std::int32_t>(config.hidden_size));
        if (visit.entry) {
            bytes = std::max<std::size_t>(
                bytes, ops::loop_stack_entry_workspace_bytes(
                           streams, static_cast<std::int32_t>(config.loop->entry_rank), 1, t) +
                           round_up(std::uint64_t(streams) * t * 4));
        }
        if (visit.mixer) {
            bytes = std::max<std::size_t>(
                bytes, ops::loop_stack_mix_apply_workspace_bytes(
                           static_cast<std::int32_t>(config.hc_count * config.hidden_size), 1, t,
                           loop_delta_scale()));
        }
        if (plan.own_shared()) {
            bytes = std::max(bytes, shared_expert_workspace(*plan.shared_expert, t, u));
        }
        return bytes;
    }

    // add_shared_expert's workspace over `t` columns: its planes, beside its projections' or an
    // update's u of `updates` bytes.
    [[nodiscard]] static std::size_t shared_expert_workspace(const SharedExpertPlan& p,
                                                             std::int32_t t, std::size_t updates) {
        const std::uint64_t planes = 2 * round_up(std::uint64_t(p.gate.rows) * t * 4) +
                                     round_up(std::uint64_t(p.gate.rows) * t * 2) +
                                     round_up(std::uint64_t(p.down.rows) * t * 4);
        return planes + std::max<std::size_t>({projection_workspace(p.gate, t, true),
                                               projection_workspace(p.up, t, true),
                                               projection_workspace(p.down, t, true), updates});
    }

    void allocate_ranks() {
        const std::uint64_t t     = options.prefill_chunk;
        // Prompt pieces (tensor_pieces) exchange FP32 prompt partials; BF16 and 8-bit partials
        // cross the bus fast enough that a whole chunk prefilled faster than its pieces.
        const bool pieces = tensor() && t > std::uint64_t(kTensorPieceColumns) &&
                            options.tensor_parallel_prompt_partials == TensorParallelPartials::Fp32;
        const std::uint64_t h     = config.hidden_size;
        const std::uint64_t width = std::uint64_t(config.hc_count) * h;
        // Flash-Next FP32 K/V plus BF16 index projections occupy 5,376 bytes/column;
        // even the 6,144-row BF16 floor below covers them and the FP32 key-norm plane. Dense
        // Qwen4's MLP activation takes plane a.
        std::uint64_t middle = config.intermediate_size;
        if (mtp && config.dense()) {
            middle = std::max<std::uint64_t>(middle, model.mtp_config()->intermediate_size);
        }
        const std::uint64_t plane =
            std::max<std::uint64_t>({width, 6144, middle}); // widest BF16 plane rows
        const std::uint64_t row_b = options.ngram ? options.ngram->layout.staged_row_bytes() : 0;
        const std::uint64_t rows_columns = options.ngram ? std::uint64_t(kVectorTokens) : 0;
        if (tensor()) {
            RankBinding bind(device, 0);
            const std::size_t room = workspace_bytes(0) - (16U << 20);
            whole_columns          = head_columns;
            for (auto c = static_cast<std::int32_t>(max_logit_rows); c > head_columns; c /= 2) {
                if (projection_workspace(whole_head, c) <= room) {
                    whole_columns = c;
                    break;
                }
            }
        }
        for (std::size_t r = 0; r < device.size(); ++r) {
            RankBinding bind(device, r);
            RankState rank;
            rank.directions.init(options.directions.get(), options.sequences);
            rank.rank                                            = r;
            rank.stream                                          = device.rank(r).stream;
            std::vector<std::pair<void**, std::uint64_t>> planes = {
                {reinterpret_cast<void**>(&rank.stack), width * t * 4},
                {reinterpret_cast<void**>(&rank.ids), t * 4},
                {reinterpret_cast<void**>(&rank.positions), t * 4},
                {reinterpret_cast<void**>(&rank.rope), t * 4},
                {reinterpret_cast<void**>(&rank.mrope), 3 * t * 4},
                {reinterpret_cast<void**>(&rank.scatter), t * 4},
                {&rank.mixed, h * t * 2},
                {reinterpret_cast<void**>(&rank.inject), std::uint64_t(config.hc_count) * t * 4},
                {&rank.y, h * t * 4},
                {&rank.mixer_out, pieces ? h * t * 2 : 0},
                {&rank.a, plane * t * 2},
                {&rank.b, plane * t * 2},
                {&rank.c, plane * t * 2},
                {&rank.d, plane * t * 2},
                {&rank.e, plane * t * 2},
                {&rank.f, plane * t * 2},
                {&rank.g, plane * t * 4},
                {reinterpret_cast<void**>(&rank.route_weights),
                 std::uint64_t(config.num_experts_per_tok) * t * 4},
                {reinterpret_cast<void**>(&rank.route_shared), t * 4},
                {reinterpret_cast<void**>(&rank.selected),
                 std::uint64_t(config.indexer_block_budget()) * t * 4},
                {reinterpret_cast<void**>(&rank.counts), t * 4},
                {reinterpret_cast<void**>(&rank.route_ids),
                 std::uint64_t(config.num_experts_per_tok) * t * 4},
                {reinterpret_cast<void**>(&rank.lanes),
                 (contrasts() || options.directions) ? t * 4 : 0},
                {&rank.rows, std::uint64_t(config.ngram_heads()) * t * row_b},
                {&rank.ple_embedding, rows_columns * config.ple_embed_dim * 2},
                {&rank.ple_key, rows_columns * width * 2},
                {&rank.ple_value, rows_columns * h * 2},
            };
            if (r == model.head_rank()) {
                planes.push_back(
                    {&rank.logits, std::uint64_t(config.vocab_size) * max_logit_rows * 2});
            } else if (tensor()) {
                // The rank's head rows of a gather's columns.
                planes.push_back({&rank.logits, head_rows(r) * std::uint64_t(head_columns) * 2});
            }
            std::uint64_t total = 0;
            for (const auto& [slot, bytes] : planes) { total += round_up(bytes); }
            rank.activations     = DeviceBuffer(total);
            std::uint64_t offset = 0;
            for (const auto& [slot, bytes] : planes) {
                *slot = static_cast<std::byte*>(rank.activations.p) + offset;
                offset += round_up(bytes);
            }
            // Without prompt pieces (tensor_pieces) there is no exchanged mixer output plane, and
            // only LoopCD and direction adapters use lanes.
            if (!pieces) {
                rank.mixer_out = nullptr;
            }
            if (!contrasts() && !options.directions) { rank.lanes = nullptr; }
            // The streamed tower finishes before the text calls. Its window may overwrite
            // the staging copy, never the canonical host KV or the device residency pool.
            // Keep the text arena bounded so even a graph replay cannot cross into the stage.
            if (vision_window && stream_slots && device.size() == 1 &&
                model.options().experts == ExpertResidency::Device) {
                const auto text = round_up(workspace_bytes(r, true, false));
                std::size_t bytes = text;
                for (std::size_t i = 0; i < rank.stage_planes.size(); ++i) {
                    bytes += round_up(kv_plane_bytes(i, kPagedKVPageSize, pages));
                }
                rank.media_workspace = std::make_unique<DeviceArena>(
                    std::max<std::size_t>(bytes, vision_window));
                const auto scope = rank.media_workspace->scope();
                rank.workspace = std::make_unique<DeviceArena>(rank.media_workspace->alloc_bytes(text));
                for (std::size_t i = 0; i < rank.stage_planes.size(); ++i) {
                    const auto plane = kv_plane_bytes(i, kPagedKVPageSize, pages);
                    if (plane != 0) {
                        rank.stage_planes[i] = rank.media_workspace->alloc_bytes(plane).data;
                    }
                }
            } else {
                rank.workspace = std::make_unique<DeviceArena>(workspace_bytes(r));
            }
            if (r == 0 && rank.workspace->capacity() > round_up(workspace_bytes(r, false))) {
                workspace_lend_from = round_up(workspace_bytes(r, false));
            }
            std::size_t rows_bytes = 0;
            for (const LayerPlan& plan : layers) {
                if (!plan.ple || (plan.rank != r && !tensor()) || rows_columns == 0) { continue; }
                rows_bytes = std::max(
                    {rows_bytes, std::size_t(kAlign),
                     projections_workspace({&plan.ple->key, &plan.ple->value}, kVectorTokens)});
            }
            if (rows_bytes > 0) { rank.rows_workspace = std::make_unique<DeviceArena>(rows_bytes); }
            std::vector<std::int32_t> identity(std::max<std::uint32_t>(pages, options.sequences));
            std::iota(identity.begin(), identity.end(), 0);
            rank.block_table = DeviceBuffer(std::size_t(pages) * 4);
            rank.block_table.copy_from_host(identity.data(), std::size_t(pages) * 4);
            rank.slot_ids = DeviceBuffer(std::size_t(options.sequences) * 4);
            rank.slot_ids.copy_from_host(identity.data(), std::size_t(options.sequences) * 4);
            rank.part_slots = DeviceBuffer(std::size_t(options.sequences) * 4);
            rank.route_done = DeviceBuffer(4);
            rank.route_done.fill(0);
            // ids, positions, RoPE positions, scatter columns, three-axis RoPE positions, LoopCD
            // lanes, rows.
            rank.inputs.resize(model.stages().stages());
            for (StagedInputs& inputs : rank.inputs) {
                inputs.host = std::make_unique<PinnedHostBuffer>(
                    round_up(t * kStagedWords * 4) +
                    round_up(std::uint64_t(config.ngram_heads()) * t * row_b));
                CUDA_CHECK(cudaEventCreateWithFlags(&inputs.read, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.copied, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.routes, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.fork, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.join, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.uploaded, cudaEventDisableTiming));
            CUDA_CHECK(cudaStreamCreateWithFlags(&rank.side.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.side.fork, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.side.join, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.rows_fork, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rank.rows_join, cudaEventDisableTiming));
            // No lanes where no call reads ahead (reads_weights_ahead): under tensor parallelism,
            // with a rank's two idle lanes, Qwen4-35B-A3B UD-IQ4_XS decoded at 307.6 tok/s on two
            // RTX 5090s, against 327.3 without them and 325.9 before the read-ahead.
            if (reads_weights_ahead()) {
                int current = 0;
                CUDA_CHECK(cudaGetDevice(&current));
                rank.ahead_budget = ops::weight_read_ahead_budget(current);
            }
            if (rank.ahead_budget > 0) {
                for (cudaStream_t& lane : rank.ahead) {
                    CUDA_CHECK(cudaStreamCreateWithFlags(&lane, cudaStreamNonBlocking));
                }
                CUDA_CHECK(cudaEventCreateWithFlags(&rank.ahead_fork, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&rank.ahead_join, cudaEventDisableTiming));
                rank.ahead_turn = DeviceBuffer(4);
                rank.ahead_turn.fill(0);
            }
            memory.ranks[r].workspace_bytes +=
                total + (rank.media_workspace ? rank.media_workspace : rank.workspace)->capacity() +
                (rank.rows_workspace ? rank.rows_workspace->capacity() : 0);
            ranks.push_back(std::move(rank));
        }
        if (select_span_bytes != 0) {
            select_span_bytes = ops::qsa_indexer_select_workspace_bytes(
                static_cast<std::int32_t>(options.prefill_chunk),
                static_cast<std::int32_t>(pooled_slots), select_span_bytes);
        }
    }

    // Tensor parallelism: the exchange of a pass's partials, one FP32 [hidden, prefill_chunk]
    // per rank and slot.
    void allocate_exchange() {
        if (!tensor()) { return; }
        const std::size_t bytes = std::size_t(config.hidden_size) * options.prefill_chunk * 4;
        tensor_exchange         = std::make_unique<TensorParallelExchange>(
            device, TensorParallelExchangeOptions{.slot_bytes = bytes,
                                                  .transport  = options.tensor_parallel_transport,
                                                  .rounded_partials =
                                                      options.tensor_parallel_prompt_partials});
        for (std::size_t r = 0; r < device.size(); ++r) {
            memory.ranks[r].workspace_bytes += tensor_exchange->device_bytes();
        }
        for (std::size_t r = 1; r < device.size(); ++r) {
            head_links.emplace_back(
                device, r, 0,
                StageLinkOptions{.slot_bytes = std::max<std::size_t>(
                                     head_rows(r) * std::size_t(head_columns) * 2,
                                     std::size_t(dflash2_head_columns) * kDFlashCandidates *
                                         sizeof(std::int64_t))});
            if (mtp || dflash2_head_columns) {
                draft_links.emplace_back(
                    device, 0, r,
                    StageLinkOptions{.slot_bytes = std::size_t(config.hidden_size) * 2 *
                                                   (mtp ? options.sequences
                                                        : std::uint32_t(dflash2_head_columns))});
            }
        }
    }

    // The tower's operands and the plan of its encode: the workspace of the largest item, resident
    // beside the tower or, streamed, inside the window that rank 0's workspace starts with.
    void plan_vision() {
        const auto& vision = model.vision_config();
        if (!vision) { return; }
        if (options.vision_max_merged_tokens == 0) {
            throw std::invalid_argument("qwen4_exp: Vision needs a positive merged-token limit");
        }
        RankBinding bind(device, 0);
        vision_parameters.emplace(vision_parameters_of(*model.vision_weights()));
        if (const auto& layout = model.vision_overlay()) {
            vision_plan = qwen3_5::execution::plan_vision_window_workspace(
                *vision, *vision_parameters, options.vision_max_merged_tokens);
            vision_window = qwen3_5::execution::vision_window_bytes(*layout, vision_plan);
        } else {
            vision_plan = qwen3_5::execution::VisionContext::plan_workspace(
                *vision, *vision_parameters, options.vision_max_merged_tokens, 1);
        }
        if (vision_plan.output_hidden != static_cast<std::int32_t>(config.hidden_size)) {
            throw std::invalid_argument("qwen4_exp: the Vision merger's width differs from the "
                                        "text model's");
        }
    }

    void allocate_vision() {
        if (!has_vision()) { return; }
        RankBinding bind(device, 0);
        if (!model.vision_overlay()) {
            vision_backing = DeviceBuffer(vision_plan.capacity_bytes);
            vision_context = std::make_unique<qwen3_5::execution::VisionContext>(
                device, *model.vision_config(), *vision_parameters, ranks[0].stream);
            memory.ranks[0].workspace_bytes += vision_backing.bytes;
        }
        memory.vision_window_bytes = vision_window;
        vision_embeddings = DeviceBuffer(std::size_t(config.hidden_size) *
                                         options.vision_max_merged_tokens * 2);
        memory.ranks[0].workspace_bytes += vision_embeddings.bytes;
        for (std::size_t r = 1; tensor() && r < device.size(); ++r) {
            RankBinding peer(device, r);
            rank_vision_embeddings.emplace_back(vision_embeddings.bytes);
            memory.ranks[r].workspace_bytes += vision_embeddings.bytes;
        }
    }

    [[nodiscard]] qwen3_5::execution::VisionParameters
    vision_parameters_of(const qwen3_5::VisionWeights& w) const {
        return vision_parameters_for(model, w);
    }

    // One media item through the streamed tower into `into` (BF16 [hidden, merged] on rank 0):
    // its blocks upload from the pinned host block into the window at the start of rank 0's
    // workspace, two layer slots taking turns ahead of the encode. A window that reaches the
    // workspace the expert cache borrows takes it back first, as a wide pass does. Returns the
    // bytes of the tower it uploaded.
    std::uint64_t encode_streamed(const MediaItem& item, void* into) {
        const auto& control = *item.control;
        const auto& vision  = *model.vision_config();
        const auto& layout  = *model.vision_overlay();
        const qwen3_5::execution::VisionWorkspacePlan plan =
            qwen3_5::execution::plan_vision_window_workspace(
                vision, *vision_parameters, static_cast<std::uint32_t>(control.merged_count));
        const std::size_t bytes = qwen3_5::execution::vision_window_bytes(layout, plan);
        if (bytes > vision_window) {
            throw std::invalid_argument("qwen4_exp: a Vision item exceeds the overlay window budget");
        }
        RankState& rank = ranks[0];
        if (rank.media_workspace) {
            rank.kv_staged = nullptr;
            rank.kv_staged_end = 0;
        }
        DeviceArena& arena = rank.media_workspace ? *rank.media_workspace : *rank.workspace;
        if (pools_lent && workspace_lend_from > 0 && arena.used() + bytes > workspace_lend_from) {
            settle_routes();
            forget_prefetches();
            place_pools(true);
        }
        if (workspace_lent_to_stream && arena.used() + bytes > workspace_lend_from) {
            // reclaim() rewrites the tables, which the misses of a pass still queued patch; the
            // next pass gives the slots back.
            settle_routes();
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
            stream->reclaim(0);
        }
        const auto scope              = arena.scope();
        const DeviceSpan window       = arena.alloc_bytes(bytes);
        auto* const base              = static_cast<std::byte*>(window.data);
        const std::size_t staging     = bytes - plan.capacity_bytes;
        // The window's first uploads go out on the transfer stream at once: a pass still queued
        // on the compute stream, another prompt's chunk among them, finishes with the workspace
        // first. The uploads and the encode end before the window returns to the workspace, an
        // exception's included; the weight stream's events go after them.
        CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
        std::optional<qwen3_5::execution::VisionWeightStream> weights;
        struct Drain {
            cudaStream_t compute, transfer;
            std::optional<qwen3_5::execution::VisionWeightStream>& weights;
            ~Drain() {
                (void)ninfer::wait_for_stream(compute);
                (void)ninfer::wait_for_stream(transfer);
                weights.reset();
            }
        } drain{ranks[0].stream, device.transfer_stream, weights};
        weights.emplace(device, layout, model.pinned_weights(), base);
        const qwen3_5::execution::VisionParameters operands =
            weights->window_parameters(*vision_parameters);
        weights->reset(ranks[0].stream);
        const qwen3_5::execution::VisionContext context(device, vision, operands,
                                                         ranks[0].stream);
        const DeviceSpan backing{base + staging, plan.capacity_bytes};
        Tensor output =
            qwen3_5::execution::VisionContext::bind_output(backing, plan, control.merged_count);
        context.encode(qwen3_5::execution::VisionItemView{item.patches, &control}, output, backing,
                       plan, &*weights);
        CUDA_CHECK(cudaMemcpyAsync(into, output.data, output.bytes(), cudaMemcpyDeviceToDevice,
                                   ranks[0].stream));
        CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
        CUDA_CHECK(ninfer::wait_for_stream(device.transfer_stream));
        return weights->uploaded_bytes();
    }

    [[nodiscard]] bool vision_parallel_available() const noexcept {
        if (!tensor() || ranks.size() < 2 || options.sequences != 1 || !vision_parameters ||
            !model.vision_overlay() || pools_lent || workspace_lent_to_stream ||
            model.options().experts != ExpertResidency::Device ||
            rank_vision_embeddings.size() != ranks.size() - 1) {
            return false;
        }
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            if (ranks[r].media_workspace ||
                device.rank(r).compute_capability() != device.rank(0).compute_capability() ||
                std::strcmp(device.rank(r).props.name, device.rank(0).props.name) != 0) {
                return false;
            }
            for (std::size_t i = 0; i < r; ++i) {
                if (device.same_physical_device(r, i)) { return false; }
            }
        }
        return true;
    }

    // A worker borrows one rank's arena until both streams drain, including on exceptions.
    struct VisionWaveJob {
        DeviceContext& device;
        const RankContext& rank;
        std::optional<DeviceArena::Scope> scope;
        std::optional<qwen3_5::execution::VisionWeightStream> weights;

        void release() noexcept {
            weights.reset();
            scope.reset();
        }

        ~VisionWaveJob() noexcept {
            if (!scope) { return; }
            // On a host exception, drain both streams before returning the window.
            // CUDA failures retain the engine's process-fatal policy.
            RankBinding bind(device, rank.index);
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
            CUDA_CHECK(ninfer::wait_for_stream(rank.transfer_stream));
            release();
        }
    };

    // Compute complete native items independently. Host outputs are returned
    // only after every worker has drained; the caller owns the bounded queue.
    // The GPUs must be of one model, so each item keeps the bits of the serial encoder.
    std::size_t media_wave_workers() const noexcept {
        return vision_parallel_available() ? ranks.size() : 0;
    }

    std::uint64_t encode_media_wave(std::span<const MediaItem> items,
                                    std::span<std::uint16_t> outputs) {
        const std::size_t workers = media_wave_workers();
        if (cancelled && cancelled->load(std::memory_order_acquire)) { return 0; }
        if (items.size() < 2 || items.size() > workers || !items.front().control) { return 0; }
        const auto& vision          = *model.vision_config();
        const auto& layout          = *model.vision_overlay();
        const auto count            = items.front().control->merged_count;
        const auto h                = std::size_t(config.hidden_size);
        constexpr auto kMaxHostWave = qwen3_5::kVisionWaveHostBytes;
        if (!count || count > options.vision_max_merged_tokens || !h ||
            count > kMaxHostWave / 2 / h / items.size() ||
            outputs.size() != count * h * items.size()) {
            return 0;
        }
        std::vector<std::size_t> chosen;
        std::vector<qwen3_5::execution::VisionWorkspacePlan> plans;
        std::vector<std::size_t> sizes;
        for (const auto& item : items) {
            if (!item.control || item.control->modality != qwen3_5::PromptModality::Video ||
                item.control->merged_count != count || !item.encoded.empty()) {
                return 0;
            }
            const auto& c = *item.control;
            if (c.segment_count < 1 || c.grid.temporal != c.segment_count ||
                c.patch_count % c.segment_count ||
                c.patch_count / c.segment_count != std::size_t(c.segment_length) ||
                c.position_ids.size() != 2 * c.patch_count ||
                c.position_table_indices.size() != 4 * c.patch_count ||
                c.position_table_weights.size() != 4 * c.patch_count ||
                c.scatter_indices.size() != c.merged_count ||
                item.patches.size() != c.patch_count * vision.patch_width()) {
                return 0;
            }
            bool found = false;
            for (std::size_t r = 0; r < ranks.size(); ++r) {
                if (ranks[r].workspace->used() != 0 ||
                    device.rank(r).compute_capability() != device.rank(0).compute_capability() ||
                    std::any_of(chosen.begin(), chosen.end(),
                                [&](auto old) { return device.same_physical_device(r, old); })) {
                    continue;
                }
                ScopedDeviceRank bind(device, r);
                auto plan = qwen3_5::execution::plan_vision_window_workspace(
                    vision, *vision_parameters, static_cast<std::uint32_t>(count));
                const auto bytes = qwen3_5::execution::vision_window_bytes(layout, plan);
                if (bytes > std::min(ranks[r].workspace->capacity(), vision_window)) { continue; }
                chosen.push_back(r);
                plans.push_back(plan);
                sizes.push_back(bytes);
                found = true;
                break;
            }
            if (!found) { return 0; }
        }
        // The caller already reserved these exact bytes from the shared media
        // live account. It publishes the results only on successful return.
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            RankBinding bind(device, r);
            CUDA_CHECK(ninfer::wait_for_stream(ranks[r].stream));
            CUDA_CHECK(ninfer::wait_for_stream(device.rank(r).transfer_stream));
        }
        std::uint64_t uploaded = 0;
        {
            std::vector<std::unique_ptr<VisionWaveJob>> jobs;
            std::vector<Tensor> results;
            jobs.reserve(items.size());
            results.reserve(items.size());
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (cancelled && cancelled->load(std::memory_order_acquire)) { return 0; }
                const auto r = chosen[i];
                ScopedDeviceRank bind(device, r);
                auto& arena = *ranks[r].workspace;
                jobs.push_back(std::unique_ptr<VisionWaveJob>(new VisionWaveJob{device, device.rank(r), {}, {}}));
                auto& job = *jobs.back();
                job.scope.emplace(arena.scope());
                const auto window = arena.alloc_bytes(sizes[i]);
                auto* base        = static_cast<std::byte*>(window.data);
                job.weights.emplace(device, layout, model.pinned_weights(), base);
                const auto operands = job.weights->window_parameters(*vision_parameters);
                job.weights->reset(ranks[r].stream);
                const auto& plan = plans[i];
                const qwen3_5::execution::VisionContext context(device, vision, operands,
                                                                ranks[r].stream);
                const DeviceSpan backing{base + sizes[i] - plan.capacity_bytes,
                                         plan.capacity_bytes};
                results.push_back(
                    qwen3_5::execution::VisionContext::bind_output(backing, plan, count));
                context.encode({items[i].patches, items[i].control}, results.back(), backing, plan,
                               &*job.weights);
                uploaded += job.weights->uploaded_bytes();
            }
            // All GPU launches precede copies into pageable host storage. A
            // blocking D2H copy must not serialize the submission of later jobs.
            for (std::size_t i = 0; i < items.size(); ++i) {
                const auto r = chosen[i];
                RankBinding bind(device, r);
                CUDA_CHECK(ninfer::wait_for_stream(ranks[r].stream));
                CUDA_CHECK(ninfer::wait_for_stream(device.rank(r).transfer_stream));
                CUDA_CHECK(cudaMemcpy(outputs.data() + i * count * h, results[i].data,
                                      results[i].bytes(), cudaMemcpyDeviceToHost));
                jobs[i]->release();
            }
        }
        return uploaded;
    }

    MediaRound set_media(std::uint32_t s, std::span<const MediaItem> items,
                         std::vector<std::int32_t> rope_positions, std::int32_t rope_delta,
                         runtime::VisionEmbeddingCache* cache) {
        if (!has_vision()) {
            throw std::invalid_argument("the model was loaded without its Vision tower");
        }
        SequenceState& sequence = sequences.at(s);
        if (rope_positions.empty() || rope_positions.size() % 3) {
            throw std::invalid_argument("qwen4_exp: RoPE positions must cover three axes");
        }
        const std::size_t tokens = rope_positions.size() / 3;
        if (sequence.position >= tokens) {
            throw std::invalid_argument("qwen4_exp: media start before the prompt's last token");
        }
        std::vector<std::int32_t> columns(tokens, -1);
        RankBinding bind(device, 0);
        const DeviceSpan backing{vision_backing.p, vision_backing.bytes};
        const std::size_t h = config.hidden_size;
        std::size_t column  = 0;
        MediaRound round{.ready = static_cast<std::uint32_t>(tokens)};
        for (const MediaItem& item : items) {
            const auto& control = *item.control;
            // An item wholly inside the prefix the sequence holds is in its state already.
            const auto& scatter = control.scatter_indices;
            if (scatter.empty() || std::uint32_t(scatter.back()) < sequence.position) { continue; }
            if (column + control.merged_count > options.vision_max_merged_tokens) {
                if (round.encoded == 0 && round.cached == 0 && round.wave == 0) {
                    throw std::invalid_argument("a media item exceeds the Vision merged-token "
                                                "limit (--vision-max-merged)");
                }
                // A vision start precedes the item, past the items encoded, so the prompt
                // prefills past them and the next round goes on from there.
                round.ready = static_cast<std::uint32_t>(scatter.front()) - 1;
                break;
            }
            void* const into = static_cast<std::byte*>(vision_embeddings.p) + column * h * 2;
            if (!item.encoded.empty() && cache) {
                throw std::invalid_argument("Vision wave cannot use the serial embedding cache");
            }
            const runtime::VisionEmbeddingKey& key = item.key;
            const auto hit        = cache && key.elements() == control.merged_count * h
                                        ? cache->lookup(key)
                                        : runtime::VisionEmbeddingLease{};
            const bool usable_hit = hit && hit.elements == key.elements();
            if (!item.encoded.empty()) {
                if (item.encoded.size() != control.merged_count * h) {
                    throw std::invalid_argument("invalid request-owned Vision wave result");
                }
                CUDA_CHECK(cudaMemcpyAsync(into, item.encoded.data(), item.encoded.size_bytes(),
                                           cudaMemcpyHostToDevice, ranks[0].stream));
                CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
            } else if (usable_hit) {
                CUDA_CHECK(cudaMemcpyAsync(into, hit.span().data(), hit.span().size_bytes(),
                                           cudaMemcpyHostToDevice, ranks[0].stream));
                // Keep the charged lease alive until the transfer has completed.
                CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
            } else if (vision_context) {
                Tensor output = qwen3_5::execution::VisionContext::bind_output(
                    backing, vision_plan, control.merged_count);
                vision_context->encode(qwen3_5::execution::VisionItemView{item.patches, &control},
                                       output, backing, vision_plan);
                CUDA_CHECK(cudaMemcpyAsync(into, output.data, output.bytes(),
                                           cudaMemcpyDeviceToDevice, ranks[0].stream));
            } else {
                const auto start = std::chrono::steady_clock::now();
                round.streamed_bytes += encode_streamed(item, into);
                round.streamed_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            if (!usable_hit && cache && key.elements() == control.merged_count * h) {
                (void)cache->capture(key, [&](std::span<std::uint16_t> output) {
                    CUDA_CHECK(cudaMemcpyAsync(output.data(), into, output.size_bytes(),
                                               cudaMemcpyDeviceToHost, ranks[0].stream));
                    CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
                });
            }
            for (std::size_t j = 0; j < control.scatter_indices.size(); ++j) {
                const std::int32_t at = control.scatter_indices[j];
                if (at < 0 || std::size_t(at) >= tokens) {
                    throw std::invalid_argument("qwen4_exp: a media token lies outside the prompt");
                }
                columns[std::size_t(at)] = static_cast<std::int32_t>(column + j);
            }
            column += control.merged_count;
            if (!item.encoded.empty()) {
                ++round.wave;
            } else if (usable_hit) {
                ++round.cached;
            } else {
                ++round.encoded;
            }
        }
        // A draft's first cell rotates at the last prompt token's position on one axis, which a
        // media token does not have: a prompt that ends in media does not draft with MTP.
        if (mtp && columns.back() >= 0) { sequence.drafter_follows = false; }
        sequence.media_columns = std::move(columns);
        sequence.media_rope    = std::move(rope_positions);
        sequence.rope_delta    = rope_delta;
        CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
        // Under tensor parallelism every rank embeds the prompt itself, from its own copy.
        for (std::size_t r = 1; r <= rank_vision_embeddings.size(); ++r) {
            RankBinding peer(device, r);
            CUDA_CHECK(cudaMemcpyPeerAsync(rank_vision_embeddings[r - 1].p, device.rank(r).device,
                                           vision_embeddings.p, device.rank(0).device,
                                           column * h * 2, ranks[r].stream));
            CUDA_CHECK(ninfer::wait_for_stream(ranks[r].stream));
        }
        return round;
    }

    // Streams the sparse-attention layers' KV (stream_slots) when `resident` positions' blocks,
    // at least what one call that reads the pool resolves at once (streamed_width), stay below
    // max_context.
    void stream_kv(std::uint32_t resident) {
        const std::uint32_t width = streamed_width(verify_width, wide_exact_ready);
        const std::uint32_t slots = streamed_slots(resident, options.max_context, width);
        if (slots != 0) {
            stream_slots = slots;
            stream_width = width;
        }
    }

    // The planes of the sparse-attention layers' KV storage, in LayerState::kv's order (K, V,
    // K scales, V scales), each a row width and dtype; absent scale planes have width 0. `draft`:
    // the MTP block's.
    [[nodiscard]] std::array<std::pair<std::int32_t, DType>, 4>
    kv_planes(bool draft = false) const {
        const PagedKVStorageLayout& layout = draft ? draft_kv_layout : kv_layout;
        return {
            {{layout.key.data_leading_extent, layout.key.data_dtype},
             {layout.value.data_leading_extent, layout.value.data_dtype},
             {layout.key.has_scale() ? layout.key.scale_leading_extent : 0, layout.key.scale_dtype},
             {layout.value.has_scale() ? layout.value.scale_leading_extent : 0,
              layout.value.scale_dtype}}};
    }

    [[nodiscard]] bool sealed_kv() const noexcept { return kv_storage_sealed(options.kv_cache); }

    // One role of the window in which a call of `tokens` positions of a sealed layer keeps its rows
    // from the append to the attention.
    [[nodiscard]] std::size_t kv_window_bytes(std::int32_t heads, std::int32_t tokens) const {
        if (!sealed_kv()) { return 0; }
        return static_cast<std::size_t>(
            sealed_kv_window_bytes(static_cast<std::int32_t>(config.head_dim), heads, tokens));
    }

    // One plane's bytes for `pages` pages of `page_tokens` positions of `heads` KV heads (both,
    // or a tensor-parallel rank's).
    [[nodiscard]] std::uint64_t kv_plane_bytes(std::size_t plane, std::uint64_t page_tokens,
                                               std::uint64_t count, std::uint64_t heads = 0,
                                               bool draft = false) const {
        const auto [leading, dtype] = kv_planes(draft)[plane];
        return std::uint64_t(leading) * page_tokens *
               (heads != 0 ? heads : config.num_key_value_heads) * count * dtype_size(dtype);
    }

    // A view of a sparse-attention layer's KV planes `data(i)`: pages of `page_tokens` positions,
    // `count` of them, read through `table` (`entries` I32).
    template <class Data>
    [[nodiscard]] PagedKVLayerView kv_view(Data&& data, std::int32_t page_tokens,
                                           std::int32_t count, void* table, std::int32_t entries,
                                           std::int32_t heads = 0, bool draft = false) const {
        if (heads == 0) { heads = static_cast<std::int32_t>(config.num_key_value_heads); }
        PagedKVLayerView cache{};
        Tensor* targets[4] = {&cache.k_pages, &cache.v_pages, &cache.k_scale_pages,
                              &cache.v_scale_pages};
        const auto planes  = kv_planes(draft);
        for (std::size_t i = 0; i < planes.size(); ++i) {
            if (planes[i].first == 0) { continue; }
            *targets[i] =
                Tensor(data(i), planes[i].second, {planes[i].first, page_tokens, heads, count});
        }
        cache.block_table  = Tensor(table, DType::I32, {entries});
        cache.head_dim     = static_cast<std::int32_t>(config.head_dim);
        cache.num_kv_heads = heads;
        cache.storage      = draft ? draft_kv_layout.storage : options.kv_cache;
        return cache;
    }

    // Whether the sequences address one KV allocation through page tables (KvPages): to share
    // prefixes between sequences with the context image store, or with a shared context store.
    [[nodiscard]] bool share_kv() const noexcept {
        return (options.image_blocks && options.sequences > 1) || store_pages != 0;
    }

    // The physical pages of a layer's shared KV allocation: the shared context store's with its
    // spare page, else every sequence's max_context.
    [[nodiscard]] std::uint64_t kv_physical_pages() const noexcept {
        return store_pages != 0 ? std::uint64_t(store_pages) + 1
                                : std::uint64_t(pages) * options.sequences;
    }

    // The positions the sequence's passes may reach: max_context, or with a shared context store
    // those its pages cover from the first without a gap.
    [[nodiscard]] std::uint32_t reach(const SequenceState& sequence) const {
        if (store_pages == 0) { return options.max_context; }
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(
            options.max_context, kv_pages.leading(sequence.slot) * kPagedKVPageSize));
    }

    // A sparse-attention layer's per-sequence state before its KV (allocate_attention_kv): the
    // indexer's pooled keys and tail, and a sealed KV's edge pages of the layer's `kv_heads`; the
    // MTP block's without them.
    void allocate_attention_state(LayerState& state, std::size_t rank, std::int32_t kv_heads = 0,
                                  std::uint32_t slot = 0) {
        const bool target = kv_heads != 0;
        state.paged_index = target && share_kv();
        if (!state.paged_index || slot == 0) {
            const std::uint64_t rows =
                state.paged_index
                    ? kv_physical_pages() * (kPagedKVPageSize / config.indexer_compress_ratio)
                    : pooled_slots;
            state.pooled = context_buffer(rows * pooled_row_bytes(), rank);
        }
        state.tail = DeviceBuffer(std::uint64_t(config.indexer_head_dim) *
                                  (config.indexer_compress_ratio - 1) * 4);
        if (sealed_kv() && target) {
            state.edges =
                DeviceBuffer(2 * static_cast<std::size_t>(sealed_kv_edge_role_bytes(
                                     static_cast<std::int32_t>(config.head_dim), kv_heads)));
        }
        state.draft = !target;
        memory.ranks[rank].state_bytes += state.pooled.bytes + state.tail.bytes + state.edges.bytes;
    }

    // ---- Context memory that grows -------------------------------------------------------------

    // Beside GGUF host or disk experts with a cache, the device memory of the positions
    // that no sequence has reached holds experts: the indexer's pooled keys, the KV the device
    // keeps whole and a streamed layer's staging copy lie in growable regions. Startup backs them
    // whole and plans everything beside them, so the cache's fixed slots and every buffer have the
    // memory they need at the full context; grow_expert_cache then gives the cache what no sequence
    // has reached, and it gives that back as the sequences grow (ensure_reach) and takes it again
    // once they were reset (settle_reach).
    [[nodiscard]] bool context_grows() const {
        if (model.options().experts == ExpertResidency::Device || config.dense() ||
            options.expert_cache_bytes == 0) {
            return false;
        }
        const bool native = std::any_of(layers.begin(), layers.end(), [](const LayerPlan& plan) {
            return plan.moe.native.has_value();
        });
        for (std::size_t r = 0; r < device.size(); ++r) {
            if (native || vmm::granularity(device.rank(r).device) == 0) { return false; }
        }
        return true;
    }

    // A buffer of a context's positions on the bound device of `rank`: growable where
    // context_grows() and it takes more than a few granules.
    [[nodiscard]] ElasticBuffer context_buffer(std::size_t bytes, std::size_t rank) const {
        const int id = device.rank(rank).device;
        if (context_grows() && bytes >= 4 * vmm::granularity(id)) {
            return ElasticBuffer(bytes, id);
        }
        return ElasticBuffer(bytes);
    }

    // Once every buffer is allocated: the growable ones, all backed whole.
    void plan_growth() {
        if ((!cache && !stream) || !context_grows()) { return; }
        const auto add = [&](ElasticBuffer& buffer, std::size_t rank, std::uint64_t page_bytes,
                             std::int32_t slot, bool pool = false) {
            if (buffer.elastic()) { growing.push_back({&buffer, rank, page_bytes, slot, pool}); }
        };
        for (SequenceState& sequence : sequences) {
            const auto slot = static_cast<std::int32_t>(sequence.slot);
            each_attention_state_of(sequence, [&](LayerState& state, std::size_t rank,
                                                  std::uint32_t) {
                add(state.pooled, rank,
                    std::uint64_t(pooled_row_bytes()) *
                        (kPagedKVPageSize / config.indexer_compress_ratio),
                    state.paged_index ? kPagedPlane : slot);
                for (KvPlane& plane : state.kv) {
                    add(plane.device, rank, plane.bytes / pages,
                        state.backing ? kPagedPlane : slot);
                }
                for (ElasticBuffer& pool : state.pool) {
                    if (pool.p == nullptr) { continue; }
                    add(pool, rank,
                        pool.bytes / stream_slots * (kPagedKVPageSize / ops::kKvStreamPageTokens),
                        slot, true);
                }
            });
        }
        for (RankState& rank : ranks) {
            for (ElasticBuffer& stage : rank.kv_staging) {
                add(stage, rank.rank, stage.bytes / pages, kStagePlane);
            }
            if (rank.gdn && rank.gdn_backing.elastic()) {
                const auto states = rank.gdn->all_layers_view();
                growing.push_back(
                    {.buffer     = &rank.gdn_backing,
                     .rank       = rank.rank,
                     .page_bytes = states.recurrent_layer0.bytes() / sequences.size(),
                     .slot       = kRecurrentPlane,
                     .first      = static_cast<std::uint64_t>(
                         static_cast<const std::byte*>(states.recurrent_layer0.data) -
                         static_cast<const std::byte*>(rank.gdn_backing.p)),
                     .stride = static_cast<std::uint64_t>(states.recurrent_layer_stride_bytes),
                     .layers = rank.gdn->layer_count()});
            }
        }
        if (span_kept != 0) {
            for (ElasticBuffer* plane : {&span_stack, &span_rows, &span_mixed}) {
                add(*plane, 0, plane->bytes / span_tokens, kSpanPlane);
            }
        }
        if (!growing.empty()) {
            reached.assign(sequences.size(), options.max_context);
            pool_limits.assign(sequences.size(), static_cast<std::int32_t>(stream_slots));
        }
    }

    // Marks the granules of `plane` that the positions [0, end) of sequence `s` touch.
    void mark_reach(const GrowingPlane& plane, std::uint32_t s, std::uint32_t end,
                    std::vector<char>& marks) const {
        const std::uint64_t granule = plane.buffer->region().granule();
        marks.resize(plane.buffer->region().bytes() / granule, 0);
        const auto mark = [&](std::uint64_t first, std::uint64_t past) {
            past = std::min<std::uint64_t>(past, plane.buffer->bytes);
            for (std::uint64_t g = first / granule; g * granule < past; ++g) { marks[g] = 1; }
        };
        if (plane.slot == kRecurrentPlane) {
            mark(0, plane.first); // the convolution windows
            for (std::uint32_t layer = 0; end != 0 && layer < plane.layers; ++layer) {
                const auto at =
                    plane.first + layer * plane.stride + sequences[s].slot * plane.page_bytes;
                mark(at, at + plane.page_bytes);
            }
            return;
        }
        if (plane.slot == kSpanPlane) {
            mark(0, span_reach * plane.page_bytes);
            return;
        }
        const auto count = std::min<std::uint64_t>(
            (std::uint64_t(end) + kPagedKVPageSize - 1) / kPagedKVPageSize, pages);
        if (count == 0) { return; }
        if (plane.slot == kPagedPlane) {
            const auto& row = kv_pages.row(sequences[s].slot);
            for (std::uint64_t page = 0; page < count; ++page) {
                const auto at = std::uint64_t(row[page]) * plane.page_bytes;
                mark(at, at + plane.page_bytes);
            }
        } else if (plane.slot == kStagePlane || plane.slot == std::int32_t(sequences[s].slot)) {
            // The last page's slot past it (pooled_slots) goes with it.
            mark(0, count == pages ? plane.buffer->bytes : count * plane.page_bytes);
        }
    }

    // Passes run up to this many positions past the last one ensure_reach saw (drafts, a
    // verification's width, a page's rest), and it backs whole steps.
    static constexpr std::uint32_t kReachMargin = 1024, kReachStep = 4096;

    [[nodiscard]] std::uint32_t reach_for(std::uint32_t position) const {
        const std::uint64_t end = std::uint64_t(position) + kReachMargin;
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(
            (end + kReachStep - 1) / kReachStep * kReachStep, options.max_context));
    }

    // Between passes: the marked granules of each growing plane are backed, the expert cache
    // giving memory back where a device has too little beside growth_margin.
    void back_marks(const std::vector<std::vector<char>>& marks) {
        std::vector<std::uint64_t> need(device.size(), 0);
        for (std::size_t i = 0; i < growing.size(); ++i) {
            const GrowableRegion& region = growing[i].buffer->region();
            for (std::size_t g = 0; g < marks[i].size(); ++g) {
                if (marks[i][g] && !region.mapped(g * region.granule(), region.granule())) {
                    need[growing[i].rank] += region.granule();
                }
            }
        }
        if (std::all_of(need.begin(), need.end(), [](std::uint64_t bytes) { return bytes == 0; })) {
            return;
        }
        // The slots that leave may be the last pass's to count or a queued copy's to read.
        settle_routes();
        forget_prefetches();
        for (std::size_t r = 0; r < need.size(); ++r) {
            if (need[r] == 0) { continue; }
            RankBinding bind(device, r);
            (void)make_room(r, need[r] + growth_margin);
        }
        for (std::size_t i = 0; i < growing.size(); ++i) {
            if (need[growing[i].rank] == 0) { continue; }
            GrowableRegion& region = growing[i].buffer->region();
            const std::size_t r    = growing[i].rank;
            RankBinding bind(device, r);
            for (std::size_t g = 0; g < marks[i].size();) {
                if (!marks[i][g]) {
                    ++g;
                    continue;
                }
                std::size_t end = g + 1;
                while (end < marks[i].size() && marks[i][end]) { ++end; }
                back_range(region, r, g * region.granule(), (end - g) * region.granule(),
                           ranks[r].stream);
                g = end;
            }
        }
    }

    // Maps a range of `region`, on the bound device of `rank`, the expert cache giving up more
    // where the memory make_room left has gone since.
    void back_range(GrowableRegion& region, std::size_t rank, std::size_t offset, std::size_t bytes,
                    cudaStream_t zero) {
        while (!region.map(offset, bytes, zero)) {
            if (!make_room(rank, ~std::uint64_t{0})) {
                throw DeviceMemoryExhausted(
                    "qwen4_exp: no device memory left for a longer context");
            }
        }
    }

    // The pool slots that hold every block of the positions [0, reach).
    [[nodiscard]] std::int32_t pool_limit(std::uint32_t reach) const {
        return static_cast<std::int32_t>(std::min<std::uint64_t>(
            (std::uint64_t(reach) + ops::kKvStreamPageTokens - 1) / ops::kKvStreamPageTokens,
            stream_slots));
    }

    // The resolves of sequence `s` take its pools' first `limit` slots from here on, unless they
    // take more already.
    void raise_pools(std::uint32_t s, std::int32_t limit) {
        if (stream_slots == 0 || shared_pool() || pool_limits[s] >= limit) { return; }
        pool_limits[s] = limit;
        each_attention_state_of(sequences[s],
                                [&](LayerState& state, std::size_t rank, std::uint32_t) {
                                    if (state.map.table == nullptr) { return; }
                                    RankBinding bind(device, rank);
                                    ops::kv_stream_limit(state.map, limit, ranks[rank].stream);
                                });
    }

    // Sequence `s`'s recurrent states that are not backed whole, on every rank: what backs them
    // zeroes them, since reset() passes them over.
    template <class Visit>
    void each_recurrent_range(std::uint32_t s, Visit&& visit) {
        for (GrowingPlane& plane : growing) {
            if (plane.slot != kRecurrentPlane) { continue; }
            for (std::uint32_t layer = 0; layer < plane.layers; ++layer) {
                visit(plane,
                      plane.first + layer * plane.stride + sequences[s].slot * plane.page_bytes);
            }
        }
    }

    std::vector<ExpertBudget> cache_budgets;
    std::uint64_t cache_grown = 0, cache_released = 0;

    // The rank must be bound. Sample at allocation or a change of reach only.
    ExpertMemoryRoom cache_room(std::size_t rank) const {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return {free, serialized_copy_queue()
                          ? local_video_memory_bytes(device.rank(rank).props.luid)
                          : std::nullopt};
    }

    // Frees `bytes` of the bound rank's memory from the expert cache, a few granules at least when
    // asked for more than the device has (~0). Whether the cache gave any.
    bool make_room(std::size_t rank, std::uint64_t bytes) {
        const std::uint64_t lacking =
            bytes == ~std::uint64_t{0} ? std::uint64_t(64) << 20 : cache_room(rank).deficit(bytes);
        if (lacking == 0) { return true; }
        CUDA_CHECK(ninfer::wait_for_device());
        const auto freed = cache ? cache->shrink(rank, lacking) : stream->shrink(rank, lacking);
        cache_released += freed;
        return freed != 0;
    }

    // Before a pass over the positions below `end` of sequence `s`, between passes.
    void ensure_reach(std::uint32_t s, std::uint32_t end) {
        if (growing.empty() || std::min<std::uint64_t>(std::uint64_t(end) + kReachMargin / 2,
                                                       options.max_context) <= reached[s]) {
            return;
        }
        const std::uint32_t reach = reach_for(end);
        std::vector<std::vector<char>> marks(growing.size());
        for (std::size_t i = 0; i < growing.size(); ++i) {
            marks[i].assign(
                growing[i].buffer->region().bytes() / growing[i].buffer->region().granule(), 0);
            mark_reach(growing[i], s, reach, marks[i]);
        }
        std::vector<std::pair<GrowingPlane*, std::uint64_t>> fresh;
        each_recurrent_range(s, [&](GrowingPlane& plane, std::uint64_t at) {
            if (!plane.buffer->region().mapped(at, plane.page_bytes)) {
                fresh.push_back({&plane, at});
            }
        });
        back_marks(marks);
        for (const auto& [plane, at] : fresh) {
            RankBinding bind(device, plane->rank);
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(plane->buffer->p) + at, 0,
                                       plane->page_bytes, ranks[plane->rank].stream));
        }
        reached[s] = reach;
        raise_pools(s, pool_limit(reach));
    }

    // Before a span of `tokens`: the planes past those kept are backed for it, until the first
    // narrow pass after it (settle_reach).
    void ensure_span(std::uint32_t tokens) {
        if (tokens <= span_reach || span_kept == 0) { return; }
        span_reach  = span_tokens;
        reach_stale = true;
        std::vector<std::vector<char>> marks(growing.size());
        for (std::size_t i = 0; i < growing.size(); ++i) {
            const GrowableRegion& region = growing[i].buffer->region();
            marks[i].assign(region.bytes() / region.granule(), 0);
            if (growing[i].slot == kSpanPlane) { mark_reach(growing[i], 0, 0, marks[i]); }
        }
        back_marks(marks);
    }

    // Before a rewind copies a shared page into physical page `page`.
    void back_page(std::size_t page) {
        if (growing.empty()) { return; }
        std::vector<std::vector<char>> marks(growing.size());
        for (std::size_t i = 0; i < growing.size(); ++i) {
            const GrowingPlane& plane   = growing[i];
            const std::uint64_t granule = plane.buffer->region().granule();
            marks[i].assign(plane.buffer->region().bytes() / granule, 0);
            if (plane.slot != kPagedPlane) { continue; }
            const std::uint64_t at = std::uint64_t(page) * plane.page_bytes;
            for (std::uint64_t g = at / granule; g * granule < at + plane.page_bytes; ++g) {
                marks[i][g] = 1;
            }
        }
        back_marks(marks);
    }

    // Between passes, at the first narrow pass after a reset: the pages no sequence reaches leave
    // the device and the expert cache takes the memory, its new slots the most routed experts it
    // lacks (the profile's at startup), a disk stream's the experts later calls read.
    void settle_reach(bool startup = false) {
        if (growing.empty() || !growth_started || !reach_stale) { return; }
        reach_stale = false;
        span_reach  = span_kept;
        std::vector<std::uint32_t> target(sequences.size(), 0);
        for (std::size_t s = 0; s < sequences.size(); ++s) {
            if (sequences[s].position != 0) { target[s] = reach_for(sequences[s].position); }
        }
        std::vector<std::vector<char>> keep(growing.size());
        std::vector<std::uint64_t> spare(device.size(), 0);
        for (std::size_t i = 0; i < growing.size(); ++i) {
            const GrowableRegion& region = growing[i].buffer->region();
            keep[i].assign(region.bytes() / region.granule(), 0);
            for (std::uint32_t s = 0; s < sequences.size(); ++s) {
                // A rewound sequence's blocks may lie in any slot its pools ever took.
                const bool taken = growing[i].pool && target[s] != 0;
                mark_reach(growing[i], s,
                           taken ? std::max(target[s], std::uint32_t(pool_limits[s]) *
                                                           ops::kKvStreamPageTokens)
                                 : target[s],
                           keep[i]);
            }
            // A shared store's unheld entries name its spare page.
            if (growing[i].slot == kPagedPlane && store_pages != 0) {
                const auto at = std::uint64_t(kv_pages.spare()) * growing[i].page_bytes;
                for (std::uint64_t g = at / region.granule();
                     g * region.granule() < at + growing[i].page_bytes; ++g) {
                    keep[i][g] = 1;
                }
            }
            for (std::size_t g = 0; g < keep[i].size(); ++g) {
                if (!keep[i][g] && region.mapped(g * region.granule(), region.granule())) {
                    spare[growing[i].rank] += region.granule();
                }
            }
        }
        std::vector<std::shared_ptr<SnapshotRegion>> empty;
        std::erase_if(snapshot_regions, [&](const std::weak_ptr<SnapshotRegion>& kept) {
            auto region = kept.lock();
            if (!region) { return true; }
            if (!region->used && region->buffer.elastic()) {
                spare[region->rank] += region->buffer.region().mapped_bytes();
                empty.push_back(std::move(region));
            }
            return false;
        });
        // Less than this is not worth the wait for the device.
        constexpr std::uint64_t kLeast = 64ULL << 20;
        for (std::size_t r = 0; r < device.size(); ++r) {
            if (!startup && spare[r] < kLeast) { continue; }
            RankBinding bind(device, r);
            CUDA_CHECK(ninfer::wait_for_device());
            for (std::size_t i = 0; i < growing.size(); ++i) {
                if (growing[i].rank != r) { continue; }
                GrowableRegion& region = growing[i].buffer->region();
                for (std::size_t g = 0; g < keep[i].size(); ++g) {
                    if (!keep[i][g]) { region.unmap(g * region.granule(), region.granule()); }
                }
            }
            for (const auto& kept : empty) {
                if (kept->rank == r) {
                    kept->buffer.region().unmap(0, kept->buffer.region().bytes());
                }
            }
            const auto mapped = cache ? cache->elastic_bytes(r) : stream->elastic_bytes(r);
            const auto room   = cache_room(r);
            const auto bytes  = cache_budgets[r].growth(room, growth_margin, mapped);
            if (bytes != 0) {
                if (cache) {
                    cache_grown += cache->expand(r, bytes, !startup);
                } else {
                    cache_grown += stream->expand(r, bytes);
                }
            }
            // WDDM can change the budget or charge more than the mapped bytes.
            if (!startup && room.local) { (void)make_room(r, growth_margin); }
        }
        // A device that kept its pages keeps more than `reached` says.
        for (std::size_t s = 0; s < sequences.size(); ++s) {
            reached[s] = std::min(reached[s], target[s]);
            if (target[s] == 0) { pool_limits[s] = 0; }
        }
    }

    // The bytes of one block's pooled key in the qsa_indexer_dtype format.
    [[nodiscard]] std::size_t pooled_row_bytes() const noexcept {
        return qsa_indexer_row_bytes(options.qsa_indexer_dtype, config.indexer_head_dim);
    }

    // A sparse-attention state's pooled keys as the indexer ops take them: `rows` rows in the
    // qsa_indexer_dtype format (the logical capacity; a paged index finds them through its table).
    [[nodiscard]] Tensor pooled_tensor(void* keys, std::int32_t rows) const {
        const auto dim = static_cast<std::int32_t>(config.indexer_head_dim);
        switch (options.qsa_indexer_dtype) {
        case QsaIndexerDtype::Int8: return Tensor(keys, DType::I8, {ops::kQsaPooledInt8Row, rows});
        case QsaIndexerDtype::Bf16: return Tensor(keys, DType::BF16, {dim, rows});
        case QsaIndexerDtype::Fp8E4m3: return Tensor(keys, DType::FP8_E4M3FN, {dim, rows});
        case QsaIndexerDtype::Fp32: break;
        }
        return Tensor(keys, DType::FP32, {dim, rows});
    }

    // Every sparse-attention state of every sequence, with its rank and KV heads (0: the
    // model's).
    template <class Visit>
    void each_attention_state(Visit&& visit) {
        for (SequenceState& sequence : sequences) { each_attention_state_of(sequence, visit); }
    }

    // A sequence's sparse-attention states, in the same order for every sequence.
    template <class Visit>
    void each_attention_state_of(SequenceState& sequence, Visit&& visit) {
        {
            for (std::size_t i = 0; i < layers.size(); ++i) {
                if (layers[i].qsa) {
                    visit(sequence.layers[i], layers[i].rank,
                          static_cast<std::uint32_t>(layers[i].qsa->kv_heads));
                }
            }
            for (std::size_t r = 0; r < rank_layers.size(); ++r) {
                for (std::size_t i = 0; i < rank_layers[r].size(); ++i) {
                    const LayerPlan& plan = rank_layers[r][i];
                    if (plan.qsa) {
                        visit(sequence.rank_layers[r][i], plan.rank,
                              static_cast<std::uint32_t>(plan.qsa->kv_heads));
                    }
                }
            }
            if (mtp) { visit(sequence.mtp, model.head_rank(), 0U); }
        }
    }

    // The sparse-attention layers' paged KV, once everything else a sequence and a round need is
    // in: with fit_residency, on the device when every position's KV leaves kResidentHeadroom
    // free there (Qwen4-35B-A3B with MTP at 204,800 positions on an RTX 3090: 2,269 MiB, which
    // decoded 1.06-1.11 times as fast as streamed after 190,322 tokens), else streamed, with
    // fit_pool in the largest pool that leaves the same room (fit_stream_pool).
    void allocate_attention_kv() {
        if (fit_residency || fit_pool) {
            std::uint64_t whole = 0;
            each_attention_state([&](LayerState& state, std::size_t, std::uint32_t heads) {
                for (std::size_t i = 0; i < kv_planes().size(); ++i) {
                    whole += kv_plane_bytes(i, kPagedKVPageSize, pages, heads, state.draft);
                }
            });
            // A shared context store keeps its pages once for every sequence.
            if (store_pages != 0) {
                whole = whole / options.sequences / pages * kv_physical_pages();
            }
            // The snapshots and holds of every rank, against the first device's free memory as
            // `whole` is.
            std::uint64_t snapshots = 0;
            for (std::size_t r = 0; r < device.size(); ++r) { snapshots += snapshot_reserve(r); }
            RankBinding bind(device, 0);
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            if (fit_residency && whole + snapshots + kResidentHeadroom > free) {
                stream_kv(kDefaultKvResidentPositions);
            }
            if (fit_pool && stream_slots != 0) {
                fit_stream_pool(free, snapshots, kResidentHeadroom);
            }
        }
        if (share_kv()) {
            kv_pages.allocate(options.sequences, pages, store_pages);
            for (auto& rank : ranks) {
                RankBinding bind(device, rank.rank);
                rank.sequence_tables = DeviceBuffer(std::size_t(pages) * options.sequences * 4);
                memory.ranks[rank.rank].state_bytes += rank.sequence_tables.bytes;
                for (auto& seq : sequences) {
                    rank.sequence_tables.copy_from_host(kv_pages.row(seq.slot).data(),
                                                        pages * 4, std::size_t(seq.slot) * pages * 4);
                }
            }
            for (auto& seq : sequences) {
                if (mtp) {
                    seq.mtp.slot = seq.slot;
                    seq.mtp.backing = &sequences.front().mtp;
                }
                for (std::size_t i = 0; i < layers.size(); ++i) {
                    each_part(seq, i, [&](std::size_t r, const LayerPlan& plan, LayerState& state) {
                        if (!plan.qsa) { return; }
                        auto& first = sequences.front();
                        state.slot = seq.slot;
                        state.backing = tensor() && r != 0 ? &first.rank_layers[r - 1][i]
                                                          : &first.layers[i];
                    });
                }
            }
        }
        // With a shared pool (shared_pool()) the first sequence's states hold it.
        std::vector<const LayerState*> owners;
        each_attention_state_of(
            sequences.front(),
            [&](LayerState& state, std::size_t, std::uint32_t) { owners.push_back(&state); });
        for (std::size_t s = 0; s < sequences.size(); ++s) {
            std::size_t k = 0;
            each_attention_state_of(
                sequences[s], [&](LayerState& state, std::size_t rank, std::uint32_t heads) {
                    RankBinding bind(device, rank);
                    const LayerState* owner = owners[k++];
                    allocate_attention_kv(state, rank, heads, shared_pool() ? owner : nullptr,
                                          static_cast<std::int32_t>(s));
                });
        }
        for (SequenceState& sequence : sequences) { forget_streamed_kv(sequence); }
    }

    // A streamed layer's pool with fit_pool: the most positions whose pools, beside the staging
    // copy (allocate_staging), the maps and the widest history span (add_history_span), leave
    // `snapshots` and `headroom` of the `free` bytes, where that is more than stream_slots holds.
    // Where the pool of stream_slots leaves allocate_device_span the room for a span with its
    // expert groups beside the snapshots, the pool leaves that span and its reserve instead, so a
    // larger pool never takes a prompt's groups. On one device, so one staging copy.
    void fit_stream_pool(std::uint64_t free, std::uint64_t snapshots, std::uint64_t headroom) {
        // cudaMalloc rounds each buffer up to this.
        constexpr std::uint64_t kGranule = 2ULL << 20;
        const auto blocks = static_cast<std::int32_t>(
            std::uint64_t(pages) * (kPagedKVPageSize / ops::kKvStreamPageTokens));
        const auto planes = kv_planes();
        // A slot's bytes in every state's pool planes and map (five words a slot), and what the
        // states take beside them: each map at one slot, each buffer's rounding.
        // With a shared pool the first sequence's states hold every slot.
        const bool shared  = options.kv_resident_shared && sequences.size() > 1;
        std::uint64_t slot = 0, fixed = 0;
        for (SequenceState& sequence : sequences) {
            const bool holder = !shared || &sequence == &sequences.front();
            each_attention_state_of(sequence, [&](LayerState&, std::size_t, std::uint32_t heads) {
                for (std::size_t i = 0; holder && i < planes.size(); ++i) {
                    if (planes[i].first == 0) { continue; }
                    slot += kv_plane_bytes(i, ops::kKvStreamPageTokens, 1, heads);
                    fixed += kGranule;
                }
                if (holder) { slot += 5 * sizeof(std::int32_t); }
                fixed += ops::kv_stream_map_bytes(blocks, 1) + kGranule;
            });
        }
        if (!ranks[0].media_workspace) {
            for (std::size_t i = 0; i < planes.size(); ++i) {
                if (planes[i].first == 0) { continue; }
                fixed += kv_plane_bytes(i, kPagedKVPageSize, pages) + kGranule;
            }
        }
        if (slot == 0) { return; }
        std::uint64_t beside = snapshots + headroom + history_span_bytes();
        const std::uint64_t groups = device_span_bytes();
        const std::uint64_t base   = fixed + slot * std::uint64_t(stream_slots);
        if (groups != 0 && free > base + snapshots) {
            const std::uint64_t left    = free - base - snapshots;
            const std::uint64_t reserve = std::max<std::uint64_t>(kDeviceSpanReserve, left / 4);
            if (left > reserve && groups <= left - reserve) {
                // allocate_device_span keeps the snapshots and the larger of kDeviceSpanReserve
                // and a quarter of what it sees free beside them; the margin covers its buffers'
                // rounding.
                const std::uint64_t span = std::max<std::uint64_t>(
                    groups + kDeviceSpanReserve, groups + (groups + 2) / 3);
                beside = std::max(beside, snapshots + span + 16 * kGranule);
            }
        }
        if (free <= beside + fixed) { return; }
        const std::uint64_t positions = (free - beside - fixed) / slot * ops::kKvStreamPageTokens;
        if (positions > std::uint64_t(stream_slots) * ops::kKvStreamPageTokens) {
            stream_kv(static_cast<std::uint32_t>(
                std::min<std::uint64_t>(positions, options.max_context)));
        }
    }

    // A sparse-attention state's paged KV (one plane per K or V vector and per scale, each
    // [leading, page, head, page]); a streamed layer keeps it in pinned host memory, and its pool
    // and map on the device.
    // With a shared pool (shared_pool()) `pool_owner` is the first sequence's state of the layer,
    // which holds the pool and the slots' words, and `index` the sequence's owner index.
    void allocate_attention_kv(LayerState& state, std::size_t rank, std::uint32_t heads,
                               const LayerState* pool_owner = nullptr, std::int32_t index = 0) {
        std::uint64_t device_kv = 0, bytes = 0;
        const auto planes = kv_planes(state.draft);
        for (std::size_t i = 0; i < planes.size(); ++i) {
            if (planes[i].first == 0) { continue; }
            KvPlane& plane = state.kv[i];
            plane.bytes    = kv_plane_bytes(i, kPagedKVPageSize, pages, heads, state.draft);
            const auto bytes_needed =
                state.backing ? plane.bytes / pages * kv_physical_pages() : plane.bytes;
            if (state.backing && state.slot != 0) {
                plane.p = state.backing->kv[i].p;
            } else if (stream_slots != 0) {
                plane.host = std::make_unique<PinnedHostBuffer>(bytes_needed);
                plane.p = plane.host->data();
            } else {
                plane.device = context_buffer(bytes_needed, rank);
                plane.p = plane.device.p;
            }
            // A shared allocation counts once, with its owner, at its own size.
            const auto counted = store_pages == 0  ? plane.bytes
                                 : state.slot == 0 ? bytes_needed
                                                   : 0;
            if (stream_slots != 0) {
                if (pool_owner != nullptr && pool_owner != &state) {
                    state.pool_at[i] = pool_owner->pool_at[i];
                } else {
                    const auto pooled =
                        kv_plane_bytes(i, ops::kKvStreamPageTokens, stream_slots, heads);
                    // A pool the sequences share stays whole: any of them may take any slot.
                    state.pool[i]    = pool_owner == nullptr ? context_buffer(pooled, rank)
                                                             : ElasticBuffer(pooled);
                    state.pool_at[i] = state.pool[i].p;
                    device_kv += state.pool[i].bytes;
                }
                memory.host_kv_bytes += counted;
            } else {
                device_kv += counted;
            }
        }
        if (stream_slots != 0) {
            const auto blocks = static_cast<std::int32_t>(
                std::uint64_t(pages) * (kPagedKVPageSize / ops::kKvStreamPageTokens));
            const auto slots  = static_cast<std::int32_t>(stream_slots);
            if (pool_owner == nullptr) {
                state.map_memory = DeviceBuffer(ops::kv_stream_map_bytes(blocks, slots));
                state.map        = ops::kv_stream_map(state.map_memory.p, blocks, slots);
            } else {
                const auto owners = static_cast<std::int32_t>(sequences.size());
                const auto table  = ops::kv_stream_table_bytes(blocks);
                ops::KvStreamMap shared;
                if (pool_owner == &state) {
                    state.map_memory =
                        DeviceBuffer(table + ops::kv_stream_shared_bytes(blocks, slots, owners));
                    shared = ops::kv_stream_shared_map(
                        static_cast<std::byte*>(state.map_memory.p) + table, blocks, slots, owners);
                    // Every slot free and the counters zero once; each owner's reset
                    // (forget_streamed_kv) then clears its table.
                    ops::kv_stream_reset_shared(shared, ranks[rank].stream);
                } else {
                    state.map_memory = DeviceBuffer(table);
                    shared           = pool_owner->map;
                }
                state.map = ops::kv_stream_owner_map(shared, state.map_memory.p, index);
            }
            bytes += state.map_memory.bytes;
        }
        memory.ranks[rank].state_bytes += device_kv + bytes;
        memory.kv_bytes += device_kv;
    }

    // Streamed layers: each rank that runs one gets the staging copy a prompt chunk reads.
    void allocate_staging() {
        if (stream_slots == 0) { return; }
        for (RankState& rank : ranks) {
            // A TP rank owns its own QSA heads; the head rank may additionally
            // execute the unsharded MTP attention. Size staging for its largest view.
            std::uint32_t heads = 0;
            for (std::size_t i = 0; i < layers.size(); ++i) {
                const LayerPlan& plan = plan_of(rank.rank, i);
                if (plan.qsa && (tensor() || plan.rank == rank.rank)) {
                    heads = std::max(heads, static_cast<std::uint32_t>(plan.qsa->kv_heads));
                }
            }
            if (mtp && rank.rank == model.head_rank()) {
                heads = std::max(heads, static_cast<std::uint32_t>(mtp->layer.qsa->kv_heads));
            }
            if (heads == 0) { continue; }
            RankBinding bind(device, rank.rank);
            const auto planes = kv_planes();
            for (std::size_t i = 0; i < planes.size(); ++i) {
                if (planes[i].first == 0 || rank.media_workspace) { continue; }
                rank.kv_staging[i] =
                    context_buffer(kv_plane_bytes(i, kPagedKVPageSize, pages, heads), rank.rank);
                rank.stage_planes[i] = rank.kv_staging[i].p;
                memory.ranks[rank.rank].workspace_bytes += rank.kv_staging[i].bytes;
            }
        }
    }

    PagedKVLayerView sequence_kv(const LayerState& state, const RankState& rank,
                                 std::int32_t heads) const {
        void* table = rank.block_table.p;
        if (state.backing) {
            table = static_cast<std::int32_t*>(rank.sequence_tables.p) + std::size_t(state.slot) * pages;
        }
        const auto count = state.backing ? kv_physical_pages() : std::uint64_t(pages);
        PagedKVLayerView view = kv_view([&](std::size_t i) { return state.kv[i].p; },
                                        kPagedKVPageSize, static_cast<std::int32_t>(count), table,
                                        static_cast<std::int32_t>(pages), heads, state.draft);
        if (state.edges.p != nullptr) {
            view.edges.keys       = static_cast<std::uint8_t*>(state.edges.p);
            view.edges.values     = view.edges.keys + state.edges.bytes / 2;
            view.edges.slot_bytes = static_cast<std::int64_t>(state.edges.bytes);
        }
        return view;
    }

    // A sealed layer's pages that the positions [first, end) complete, into `out`. The first page
    // is never read from the pool.
    void completed_pages(const LayerState& state, std::int32_t heads, std::uint32_t first,
                         std::uint32_t end, std::vector<ops::SealedKVPage>& out) const {
        if (state.edges.p == nullptr) { return; }
        const auto d          = static_cast<std::int32_t>(config.head_dim);
        const auto* edges     = static_cast<const std::uint8_t*>(state.edges.p);
        const auto* values    = edges + state.edges.bytes / 2;
        const std::size_t row = std::size_t(sealed_kv_edge_page_bytes(d));
        for (std::uint32_t page = std::max(first / kPagedKVPageSize, 1U);
             page < end / kPagedKVPageSize; ++page) {
            const std::size_t at = row * std::size_t(sealed_kv_edge_index(static_cast<int>(page)));
            page_runs(state, page, page + 1, [&](auto, auto physical, auto) {
                const auto plane = [&](std::size_t i) {
                    return static_cast<std::uint8_t*>(state.kv[i].p) +
                           kv_plane_bytes(i, kPagedKVPageSize, 1, std::uint64_t(heads)) * physical;
                };
                out.push_back({.key_edges   = edges + at,
                               .value_edges = values + at,
                               .key_page    = plane(0),
                               .value_page  = plane(1)});
            });
        }
    }

    void seal(std::span<const ops::SealedKVPage> completed, std::int32_t heads,
              cudaStream_t stream) const {
        if (completed.empty()) { return; }
        ops::kv_cache_seal(completed, options.kv_cache, static_cast<std::int32_t>(config.head_dim),
                           heads, stream, ops::SealedKVReader::SelectedBlocks);
    }

    // Seals the pages that a sequence's positions [first, end) complete in every sparse-attention
    // layer, each rank's on `stream_of(rank)`. A call of more than kSealedKVStoreColumns positions
    // sealed its own; every other one leaves them to its caller, before another call reads past
    // them: to qsa_part where the pass runs eagerly, else to whoever advances the position.
    template <class StreamOf>
    void seal_sequence(SequenceState& sequence, std::uint32_t first, std::uint32_t end,
                       StreamOf&& stream_of) {
        if (!sealed_kv() || first / kPagedKVPageSize == end / kPagedKVPageSize) { return; }
        std::vector<std::vector<ops::SealedKVPage>> completed(ranks.size());
        std::vector<std::int32_t> heads(ranks.size(), 0);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i, [&](std::size_t r, const LayerPlan& plan, LayerState& state) {
                if (!plan.qsa) { return; }
                heads[r] = plan.qsa->kv_heads;
                completed_pages(state, heads[r], first, end, completed[r]);
            });
        }
        for (RankState& rank : ranks) {
            RankBinding bind(device, rank.rank);
            seal(completed[rank.rank], heads[rank.rank], stream_of(rank));
        }
    }

    const std::int32_t* index_pages(const LayerState& state, const RankState& rank) const {
        if (!state.paged_index) { return nullptr; }
        return static_cast<const std::int32_t*>(rank.sequence_tables.p) + std::size_t(state.slot) * pages;
    }

    // MTP's next cell writes at position - 1. Its page stays private even at an
    // aligned frontier because the next token can differ across readers.
    std::uint32_t immutable_kv(std::uint32_t position) const {
        return mtp && position != 0 ? position - 1 : position;
    }

    // Keep contiguous copies contiguous across the common prefix and each private tail.
    template <class Visit>
    void page_runs(const LayerState& state, std::size_t first, std::size_t past, Visit visit) const {
        if (first >= past) { return; }
        if (!state.backing) { visit(first, first, past - first); return; }
        const auto& row = kv_pages.row(state.slot);
        while (first < past) {
            std::size_t end = first + 1;
            while (end < past && row[end] == row[end - 1] + 1) { ++end; }
            visit(first, std::size_t(row[first]), end - first);
            first = end;
        }
    }

    // Only image restores and rewinds can change the mapping. Captured launches keep
    // the same device table address. A partial rewind preserves the still-valid rows.
    void remap_kv(std::uint32_t slot, std::size_t keep, const KvPrefix* prefix, bool partial) {
        if (!kv_pages.enabled()) { return; }
        const auto copy = [&](std::size_t from, std::size_t to) {
            back_page(to);
            const auto part = [&](std::size_t r, const LayerState& state) {
                if (!state.backing) { return; }
                RankBinding bind(device, r);
                if (state.paged_index) {
                    auto* base = static_cast<std::byte*>(state.index_base());
                    const auto size = state.backing->pooled.bytes / kv_physical_pages();
                    CUDA_CHECK(cudaMemcpyAsync(base + to * size, base + from * size, size,
                                               cudaMemcpyDeviceToDevice, ranks[r].stream));
                }
                for (const auto& plane : state.kv) {
                    if (!plane.p) { continue; }
                    auto* base = static_cast<std::byte*>(plane.p);
                    const auto size = plane.bytes / pages;
                    CUDA_CHECK(cudaMemcpyAsync(base + to * size, base + from * size, size,
                                               cudaMemcpyDefault, ranks[r].stream));
                }
            };
            for (std::size_t i = 0; i < layers.size(); ++i) {
                each_part(sequences[slot], i, [&](std::size_t r, const LayerPlan&, LayerState& state) {
                    part(r, state);
                });
            }
            if (mtp) { part(model.head_rank(), sequences[slot].mtp); }
        };
        if (!kv_pages.remap(slot, keep, prefix, partial, copy)) { return; }
        // The pages past `keep` may be others, which nothing has reached yet.
        if (!growing.empty()) {
            reached[slot] = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(reached[slot], std::uint64_t(keep) * kPagedKVPageSize));
        }
        publish_row(slot);
    }

    // The slot's page table on every rank, once the work in flight that reads it is done.
    void publish_row(std::uint32_t slot) {
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
            rank.sequence_tables.copy_from_host(kv_pages.row(slot).data(), pages * 4,
                                                std::size_t(slot) * pages * 4);
        }
    }

    // Executor::reserve_context.
    [[nodiscard]] bool reserve_context(std::uint32_t s, std::uint32_t tokens) {
        if (store_pages == 0) { return true; }
        const SequenceState& sequence = sequences.at(s);
        const auto need = (std::uint64_t(tokens) + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const auto held               = kv_pages.held(sequence.slot);
        const auto leading            = kv_pages.leading(sequence.slot);
        if (!kv_pages.reserve(sequence.slot, need)) { return false; }
        if (kv_pages.held(sequence.slot) != held) {
            // Nothing has reached the new pages yet.
            if (!growing.empty()) {
                reached[s] = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(reached[s], std::uint64_t(leading) * kPagedKVPageSize));
            }
            publish_row(sequence.slot);
        }
        return true;
    }

    // Executor::release_context.
    void release_context(std::uint32_t s) {
        if (store_pages != 0 && kv_pages.release(sequences.at(s).slot)) {
            publish_row(sequences.at(s).slot);
        }
        reset(s);
    }

    // Before a prompt chunk of a streamed layer: the rank's staging copy holds the layer's
    // positions before `first`, copied from its host copy unless the copy is still there from the
    // layer's previous chunk.
    void stage(const LayerState& state, RankState& rank, std::uint32_t first) {
        // In TP reuse is only allowed for consecutive eager pieces of this pass.
        // pass()/mtp_pass() clear the tag at their entry. Same rank, same stream,
        // same layer state and exact frontier ensure the previous append is ordered.
        if (rank.kv_staged == &state &&
            (tensor() ? rank.kv_staged_end == first : rank.kv_staged_end >= first)) {
            return;
        }
        const std::uint64_t used = (std::uint64_t(first) + kPagedKVPageSize - 1) / kPagedKVPageSize;
        for (std::size_t i = 0; i < state.kv.size(); ++i) {
            const KvPlane& plane = state.kv[i];
            if (plane.p == nullptr || used == 0) { continue; }
            const auto size = plane.bytes / pages;
            page_runs(state, 0, used, [&](auto logical, auto physical, auto count) {
                auto* dst = static_cast<std::byte*>(rank.stage_planes[i]) + logical * size;
                auto* src = static_cast<std::byte*>(plane.p) + physical * size;
                CUDA_CHECK(cudaMemcpyAsync(dst, src, count * size, cudaMemcpyDefault, rank.stream));
            });
        }
        rank.kv_staged = &state;
    }

    // Each rank's Gated DeltaNet layers keep their state in one pool with a slot per sequence,
    // the layout the replay fold of a speculative commit reads.
    void allocate_gdn_pools() {
        gdn_local.assign(layers.size(), 0);
        std::vector<std::uint32_t> count(ranks.size(), 0);
        std::vector<const GdnPlan*> geometry(ranks.size(), nullptr);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (!layers[i].gdn) { continue; }
            gdn_local[i] = count[layers[i].rank]++;
            for (std::size_t r = 0; r < ranks.size(); ++r) {
                if (plan_of(r, i).rank == r) { geometry[r] = &*plan_of(r, i).gdn; }
            }
        }
        // Under tensor parallelism every rank pools its run of every layer, at rank 0's indices.
        if (tensor()) { std::fill(count.begin(), count.end(), count[0]); }
        for (RankState& rank : ranks) {
            if (count[rank.rank] == 0) { continue; }
            RankBinding bind(device, rank.rank);
            const GdnPlan& g = *geometry[rank.rank];
            const LinearAttentionStatePoolSpec spec{
                .layers          = count[rank.rank],
                .conv_channels   = g.qkv.rows,
                .conv_width      = static_cast<std::int32_t>(config.linear_conv_kernel_dim - 1),
                .value_heads     = g.value_heads,
                .value_head_dim  = static_cast<std::int32_t>(config.linear_value_head_dim),
                .key_head_dim    = static_cast<std::int32_t>(config.linear_key_head_dim),
                .slot_count      = static_cast<std::int32_t>(options.sequences),
                .recurrent_dtype = options.gdn_state_fp16 ? DType::FP16 : DType::FP32,
            };
            LayoutBuilder builder;
            const auto layout = plan_linear_attention_state_pool(
                builder, spec,
                context_grows() ? vmm::granularity(device.rank(rank.rank).device) : 0);
            rank.gdn_backing =
                context_buffer(builder.finish(256, "Gated DeltaNet state"), rank.rank);
            rank.gdn          = std::make_unique<LinearAttentionStatePool>(
                DeviceSpan{rank.gdn_backing.p, rank.gdn_backing.bytes}, layout);
            memory.ranks[rank.rank].state_bytes += rank.gdn_backing.bytes;
        }
    }

    void allocate_sequences() {
        const std::uint64_t width = std::uint64_t(config.hc_count) * config.hidden_size;
        allocate_gdn_pools();
        image_floors.assign(options.sequences);
        // One rank's state of layer i for sequence s.
        const auto layer_state = [&](const LayerPlan& plan, std::size_t i, std::uint32_t s) {
            RankBinding bind(device, plan.rank);
            LayerState state;
            if (plan.gdn) {
                const auto slot = static_cast<std::int32_t>(s);
                state.ssm       = ranks[plan.rank].gdn->recurrent_slot(gdn_local[i], slot);
                state.conv      = ranks[plan.rank].gdn->conv_slot(gdn_local[i], slot);
            }
            if (plan.qsa) { allocate_attention_state(state, plan.rank, plan.qsa->kv_heads, s); }
            if (plan.ple) {
                state.history = DeviceBuffer(width * (config.ple_conv_kernel_size - 1) *
                                             config.ngram.ngram_size * 4);
                memory.ranks[plan.rank].state_bytes += state.history.bytes;
            }
            return state;
        };
        for (std::uint32_t s = 0; s < options.sequences; ++s) {
            SequenceState sequence;
            sequence.slot = s;
            for (std::size_t i = 0; i < layers.size(); ++i) {
                sequence.layers.push_back(layer_state(layers[i], i, s));
            }
            for (const auto& plans : rank_layers) {
                std::vector<LayerState> states;
                for (std::size_t i = 0; i < plans.size(); ++i) {
                    states.push_back(layer_state(plans[i], i, s));
                }
                sequence.rank_layers.push_back(std::move(states));
            }
            if (mtp) {
                const std::size_t head = model.head_rank();
                RankBinding bind(device, head);
                allocate_attention_state(sequence.mtp, head);
                sequence.mtp_pending = DeviceBuffer(width * 4);
                memory.ranks[head].state_bytes += sequence.mtp_pending.bytes;
            }
            sequences.push_back(std::move(sequence));
            reset(s);
        }
    }

    // What a speculative round needs beyond the sequences' state: on every rank the replay records
    // of its Gated DeltaNet layers with their fold, its sparse-attention layers' indexer
    // projections, the PLE layer's normalised convolution input and scratch states; on the head
    // rank the MTP chain's tokens and positions.
    void allocate_speculation() {
        const std::uint64_t columns = verify_columns;
        const std::uint64_t index_rows =
            std::uint64_t(config.indexer_n_heads + 1) * config.indexer_head_dim;
        const std::uint64_t stack_width = std::uint64_t(config.hc_count) * config.hidden_size;
        qsa_local.assign(layers.size(), 0);
        std::vector<std::uint32_t> attention(ranks.size(), 0);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (layers[i].qsa) { qsa_local[i] = attention[layers[i].rank]++; }
        }
        // Under tensor parallelism each attention rank records every sparse-attention layer at
        // rank 0's indices.
        for (std::size_t r = 1; tensor() && r < ranks.size(); ++r) {
            attention[r] = r < model.attention_ranks() ? attention[0] : 0;
        }
        for (RankState& rank : ranks) {
            RankBinding bind(device, rank.rank);
            std::uint64_t bytes = 0;
            if (rank.gdn) {
                const auto& pool = rank.gdn->spec();
                const GdnReplayRecordSpec spec{
                    .layers          = static_cast<std::int32_t>(pool.layers),
                    .record_capacity = static_cast<std::int32_t>(
                        (verify_columns + verify_width - 1) / verify_width),
                    .width         = static_cast<std::int32_t>(verify_width),
                    .conv_channels = pool.conv_channels,
                    .qk_heads      = static_cast<std::int32_t>(std::uint64_t(pool.value_heads) *
                                                               config.linear_num_key_heads /
                                                               config.linear_num_value_heads),
                    .value_heads   = pool.value_heads,
                    .key_dim       = pool.key_head_dim,
                    .value_dim     = pool.value_head_dim,
                };
                LayoutBuilder builder;
                const auto layout   = plan_gdn_replay_records(builder, spec);
                rank.record_backing = DeviceBuffer(builder.finish(256, "GDN replay records"));
                rank.records.emplace(DeviceSpan{rank.record_backing.p, rank.record_backing.bytes},
                                     layout);
                rank.fold.emplace(*rank.records, rank.gdn->all_layers_view());
                rank.conv_scratch = DeviceBuffer(std::uint64_t(pool.conv_channels) *
                                                 (config.linear_conv_kernel_dim - 1) * 2);
                bytes += rank.record_backing.bytes + rank.conv_scratch.bytes;
            }
            if (attention[rank.rank] > 0) {
                rank.index_records = DeviceBuffer(attention[rank.rank] * index_rows * columns * 2);
                bytes += rank.index_records.bytes;
            }
            if (ple_on(rank.rank)) {
                rank.ple_records = DeviceBuffer(stack_width * columns * 4);
                bytes += rank.ple_records.bytes;
            }
            memory.ranks[rank.rank].workspace_bytes += bytes;
        }
        const std::size_t head = model.head_rank();
        RankBinding bind(device, head);
        if (mtp) {
            const std::uint64_t cells =
                std::max<std::uint64_t>(options.prefill_chunk, verify_columns);
            mtp_ids       = DeviceBuffer(cells * 4);
            mtp_positions = DeviceBuffer(cells * 4);
            mtp_rope      = DeviceBuffer(cells * 4);
            mtp_axes      = DeviceBuffer(cells * 3 * 4);
            mtp_scatter   = DeviceBuffer(cells * 4);
            const std::size_t stages = model.stages().stages();
            mtp_staging.resize(stages > 1 ? stages + 1 : 1);
            for (StagedCells& staged : mtp_staging) {
                staged.host = std::make_unique<PinnedHostBuffer>(cells * 7 * 4);
                CUDA_CHECK(cudaEventCreateWithFlags(&staged.read, cudaEventDisableTiming));
                if (stages == 1) { continue; }
                RankBinding first(device, 0);
                staged.ids     = DeviceBuffer(cells * 4);
                staged.scatter = DeviceBuffer(cells * 4);
                staged.rows    = DeviceBuffer(cells * config.hidden_size * 2);
                CUDA_CHECK(cudaEventCreateWithFlags(&staged.embedded, cudaEventDisableTiming));
                memory.ranks[0].workspace_bytes +=
                    staged.ids.bytes + staged.scatter.bytes + staged.rows.bytes;
            }
            // Sixteen plain steps of up to eight sequences, more steps of fewer.
            deferred_cells = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                options.prefill_chunk, 16 * std::min<std::uint64_t>(options.sequences, 8)));
            deferred_stacks = DeviceBuffer(stack_width * deferred_cells * 4);
            memory.ranks[head].workspace_bytes += deferred_stacks.bytes;
            if (options.draft_min_p > 0) {
                mtp_logprobs =
                    DeviceBuffer(std::uint64_t(options.draft_tokens) * options.sequences * 4);
            }
            if (options.sampled_drafts) {
                const std::uint64_t config_bytes =
                    options.sequences * sizeof(ops::SamplingConfig);
                const std::uint64_t key_bytes =
                    std::uint64_t(options.draft_tokens) * options.sequences * 4;
                mtp_draft_configs = DeviceBuffer(config_bytes);
                mtp_draft_keys    = DeviceBuffer(key_bytes);
                mtp_draft_staging = std::make_unique<PinnedHostBuffer>(config_bytes + key_bytes);
            }
            if (follows()) {
                const std::uint64_t follow_cells = options.draft_tokens + 2;
                const std::uint64_t rows =
                    mtp->proposal ? std::uint64_t(mtp->proposal_rows) : config.vocab_size;
                allocate_follow(FollowPlanes::words(options.draft_tokens));
                follow_index  = DeviceBuffer(index_rows * follow_cells * 2);
                follow_stack  = DeviceBuffer(stack_width * follow_cells * 4);
                follow_logits = DeviceBuffer(rows * 2);
                memory.ranks[head].workspace_bytes +=
                    follow_index.bytes + follow_stack.bytes + follow_logits.bytes;
            }
        }
        if (mentions) { memory.ranks[head].state_bytes += mentions->bytes(); }
        if (table && options.ngram_read.residency != NgramResidency::Ram) {
            draft_prefetch = std::make_unique<NgramDraftPrefetch>(
                device.rank(head), *table, ngram, config.eos_token_id, config.vocab_size,
                options.sequences, verify_width - 1);
            ngram_prefetch_tokens = DeviceBuffer(2 * std::uint64_t(options.sequences) *
                                                  verify_width * sizeof(std::int32_t));
        }
        // Each sequence's MTP tail as the draft steps advance it (a catch-up redoes those cells).
        for (SequenceState& sequence : sequences) {
            if (mtp) { sequence.mtp_scratch_tail = DeviceBuffer(sequence.mtp.tail.bytes); }
        }
        memory.ranks[head].workspace_bytes += mtp_ids.bytes + mtp_positions.bytes + mtp_rope.bytes +
                                              mtp_axes.bytes + mtp_scatter.bytes +
                                              mtp_logprobs.bytes + ngram_prefetch_tokens.bytes +
                                              mtp_draft_configs.bytes + mtp_draft_keys.bytes +
                                              sequences.size() * sequences.front().mtp.tail.bytes;
    }

    // follow()'s words on the head rank, its result's host copy and its events.
    void allocate_follow(std::size_t words) {
        follow_words  = DeviceBuffer(words * 4);
        follow_result = std::make_unique<PinnedHostBuffer>(
            FollowPlanes::result_words(options.draft_tokens) * 4);
        CUDA_CHECK(cudaEventCreateWithFlags(&follow_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&follow_join, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&follow_done, cudaEventDisableTiming));
        memory.ranks[model.head_rank()].workspace_bytes += follow_words.bytes;
    }

    // Bytes of one region of the DFlash2 operands that holds `count` words.
    [[nodiscard]] static std::size_t io_region(std::size_t count) { return round_up(count * 4); }

    // The masked drafter on the head rank: its context ring (every sequence a lane, zeroed once,
    // so that a lane's slots hold finite values before its positions reach them), the captured
    // features, the proposal's and context calls' operands with their staging, and the drafter
    // (DFlash2's, or DSpine's with the head-write table it derives from the head here).
    void allocate_drafter() {
        const std::size_t head = model.head_rank();
        RankBinding bind(device, head);
        const std::size_t s    = options.sequences;
        const std::size_t k    = options.draft_tokens;
        const std::size_t proposal_width = k + 1;
        const DrafterGeometry g = drafter_geometry();
        const std::size_t rows = std::size_t(g.taps) * std::size_t(config.hidden_size);
        feature_columns        = planned_feature_columns();
        features               = DeviceBuffer(rows * feature_columns * 2);
        feature_rows           = DeviceBuffer(rows * verify_width * s * 2);
        LayoutBuilder builder;
        const std::uint32_t capacity = model.dmtp() ? DmtpModel::window : drafter_window();
        const auto layout = plan_cyclic_kv_cache(builder, g.layers, capacity, g.kv_heads,
                                                 g.head_dim, static_cast<std::int32_t>(s));
        std::optional<CyclicKVCacheLayout> full;
        if (model.dmtp()) {
            full = plan_cyclic_kv_cache(builder, 1, options.max_context, g.kv_heads, g.head_dim,
                                        static_cast<std::int32_t>(s));
        }
        const bool v2 = options.dspine && model.dspine()->config().version == 2;
        if (!v2) {
            ring_backing = DeviceBuffer(builder.finish(256, "masked drafter context ring"));
            ring_backing.fill(0);
            ring = std::make_unique<CyclicKVCache>(DeviceSpan{ring_backing.p, ring_backing.bytes},
                                                   layout);
        }
        // Proposal: anchors, frontiers, live widths and lanes (one region each, staged together),
        // ids and positions [W, S], drafts [K, S], candidates and their probabilities [16, K, S],
        // confidences [K, S]; context calls: positions, then counts and lanes (staged together).
        const std::size_t r = io_region(s);
        const int candidates = v2 ? 1024 : 16;
        const std::array<std::size_t, 13> regions{
            r, r, r, r, io_region(proposal_width * s), io_region(proposal_width * s),
            io_region(k * s), io_region(candidates * k * s), io_region(candidates * k * s), io_region(k * s),
            io_region(feature_columns), r, r};
        std::size_t total = 0;
        for (const std::size_t bytes : regions) { total += bytes; }
        dflash2_io = DeviceBuffer(total);
        std::array<std::byte*, 13> at{};
        std::size_t offset = 0;
        for (std::size_t i = 0; i < regions.size(); ++i) {
            at[i] = static_cast<std::byte*>(dflash2_io.p) + offset;
            offset += regions[i];
        }
        const auto words = [&](std::size_t i) { return reinterpret_cast<std::int32_t*>(at[i]); };
        io = {.anchors           = words(0),
              .frontiers         = words(1),
              .valid             = words(2),
              .lanes             = words(3),
              .ids               = words(4),
              .positions         = words(5),
              .drafts            = words(6),
              .candidates        = words(7),
              .q                 = reinterpret_cast<float*>(at[8]),
              .confidence        = reinterpret_cast<float*>(at[9]),
              .context_positions = words(10),
              .context_counts    = words(11),
              .context_lanes     = words(12)};
        // Greedy drafts: the default sampling config draws the highest edge.
        const std::vector<ops::SamplingConfig> greedy(s);
        dflash2_configs = DeviceBuffer(s * sizeof(ops::SamplingConfig));
        dflash2_configs.copy_from_host(greedy.data(), dflash2_configs.bytes);
        dflash2_config_staging = std::make_unique<PinnedHostBuffer>(dflash2_configs.bytes);
        CUDA_CHECK(cudaEventCreateWithFlags(&dflash2_configs_copied, cudaEventDisableTiming));
        const std::size_t half = 4 * r + io_region(feature_columns) + 2 * r;
        for (std::size_t i = 0; i < 2; ++i) {
            dflash2_staging[i] = std::make_unique<PinnedHostBuffer>(half);
            CUDA_CHECK(cudaEventCreateWithFlags(&dflash2_staged[i], cudaEventDisableTiming));
        }
        dflash2_readback = std::make_unique<PinnedHostBuffer>(2 * k * s * 4);
        std::vector<CyclicKVCacheLayerView> views;
        for (std::uint32_t l = 0; ring && l < ring->layer_count(); ++l) {
            views.push_back(ring->layer_view(l));
        }
        const auto head_projection = [this](const Tensor& hidden, Tensor& logits,
                                            WorkspaceArena& ws, cudaStream_t stream) {
            draft_logits(dflash2_head, hidden, logits, ws, stream);
        };
        if (model.dmtp()) {
            dmtp_full = std::make_unique<CyclicKVCache>(
                DeviceSpan{ring_backing.p, ring_backing.bytes}, *full);
            views.push_back(dmtp_full->layer_view(0));
            drafter = MaskedDrafter(std::make_unique<DmtpDrafter>(
                DmtpDrafter{*model.dmtp(), std::move(views), embedding_table,
                            DFlash2Head{.project       = head_projection,
                                        .select_shards = {},
                                        .rows          = static_cast<int>(config.vocab_size)},
                            domain}));
        } else if (v2) {
            drafter = MaskedDrafter(std::make_unique<dspine::DSpine2Runtime>(
                *model.dspine(), dspine::DSpine2Target{}, options.max_context,
                static_cast<std::int32_t>(s), static_cast<std::int32_t>(proposal_width)));
            memory.ranks[head].state_bytes += drafter.dspine2()->derived_bytes();
        } else if (options.dspine) {
            const dspine::Config& c = model.dspine()->config();
            dspine_table            = DeviceBuffer(dspine::head_write_bytes(c));
            dspine::Target target{
                .hidden = config.hidden_size,
                .vocab  = config.vocab_size,
                .layers = config.num_hidden_layers,
                .domain = domain,
                .logits = DType::BF16,
                .embed  = [this](const Tensor& ids, Tensor& rows, cudaStream_t stream) {
                    ops::embedding(ids, embedding_table, rows, stream);
                },
                .head = head_projection};
            auto spine = std::make_unique<dspine::Drafter>(
                *model.dspine(), std::move(target),
                Tensor(dspine_table.p, DType::BF16,
                       {static_cast<std::int32_t>(c.rank), static_cast<std::int32_t>(c.vocab_size)}),
                drafter_window(), options.max_context, static_cast<std::int32_t>(s),
                static_cast<std::int32_t>(proposal_width));
            RankState& rank = ranks[head];
            spine->prepare(*rank.workspace, rank.stream);
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
            drafter = MaskedDrafter(std::move(spine), std::move(views));
            memory.ranks[head].state_bytes += dspine_table.bytes;
        } else {
            DFlash2Head draft_head;
            draft_head.rows = dflash2_head_rows;
            draft_head.ids  = dflash2_head_ids;
            if (dflash2_head_columns) {
                draft_head.select_shards = [this](const Tensor& hidden, Tensor& ids, Tensor& scores,
                                                  WorkspaceArena& ws, cudaStream_t stream) {
                    select_dflash2_shards(hidden, ids, scores, ws, stream);
                };
            } else {
                draft_head.project = head_projection;
            }
            drafter = MaskedDrafter(std::make_unique<DFlash2Drafter>(
                std::move(*dflash2_operands), *model.dflash2_config(), config.hidden_size,
                config.vocab_size, domain, std::move(views), options.max_context,
                std::move(draft_head)));
            dflash2_operands.reset();
        }
        memory.ranks[head].state_bytes += ring_backing.bytes;
        memory.ranks[head].workspace_bytes +=
            features.bytes + feature_rows.bytes + dflash2_io.bytes + dflash2_configs.bytes;
        if (follows()) {
            const std::size_t planes = FollowPlanes::words(k);
            std::vector<std::int32_t> live((1 + s) * FollowPlanes::kLanes);
            live.front() = static_cast<std::int32_t>(k + 1);
            for (std::size_t i = 0; i < s; ++i) {
                live[(1 + i) * FollowPlanes::kLanes] = static_cast<std::int32_t>(i);
            }
            allocate_follow(planes + live.size());
            CUDA_CHECK(cudaMemcpy(FollowPlanes::block_width(follow_words.p, k), live.data(),
                                  live.size() * 4, cudaMemcpyHostToDevice));
        }
    }

    // The target's resources of a DSpine2 drafter: the head and token rows, the QSA reader's pages,
    // the GDN reader's states and the per-request state pools, bound once the layers and sequences
    // exist (after allocate_sequences).
    void bind_dspine2(dspine::DSpine2Runtime& runtime) {
        const dspine::Config& dc    = model.dspine()->config();
        const std::uint32_t requests = static_cast<std::uint32_t>(options.sequences);
        const std::int32_t hidden   = static_cast<std::int32_t>(config.hidden_size);
        const std::size_t head_rank = model.head_rank();
        RankBinding binding(device, head_rank);
        if (stream_slots && options.kv_cache == KvCacheStorage::BFloat16) {
            throw std::invalid_argument("DSpine2 b8 requires resident KV for BF16");
        }
        dspine::DSpine2Target target;
        target.hidden = config.hidden_size;
        target.vocab  = config.vocab_size;
        target.layers = config.num_hidden_layers;
        target.domain = domain;
        target.embed  = &embedding_table;
        const Weight head_weight = native_weight(model.weight(model.weights().output_head).view);
        const auto plain_rows = [&](const Weight& weight, DeviceBuffer& storage) {
            if (weight.k != hidden || weight.n != int(config.vocab_size)) {
                throw std::invalid_argument("DSpine2 requires full target vocabulary rows");
            }
            if (weight.qtype == QType::BF16 && weight.layout == QuantLayout::Contiguous) {
                return Tensor(const_cast<void*>(weight.qdata), DType::BF16, {hidden, weight.n});
            }
            storage = DeviceBuffer(std::size_t(hidden) * weight.n * 2);
            Tensor matrix(storage.p, DType::BF16, {hidden, weight.n});
            std::vector<int> indices(weight.n);
            std::iota(indices.begin(), indices.end(), 0);
            DeviceBuffer ids(indices.size() * sizeof(int));
            ids.copy_from_host(indices.data(), ids.bytes);
            const auto stream = ranks[head_rank].stream;
            for (int i = 0; i < weight.n; i += 4096) {
                const int count = std::min(4096, weight.n - i);
                Tensor out = matrix.slice(1, i, count);
                ops::embedding(Tensor(static_cast<int*>(ids.p) + i, DType::I32, {count}), weight, out, stream);
            }
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            memory.ranks[head_rank].state_bytes += storage.bytes;
            return matrix;
        };
        dspine2_lm_head = plain_rows(head_weight, dspine2_head_storage);
        dspine2_embed_rows = plain_rows(embedding_table, dspine2_embed_storage);
        target.lm_head    = &dspine2_lm_head;
        target.embed_rows = &dspine2_embed_rows;
        // Q4_G64_FP16 RowSplit copies of the head and token rows: a quarter of the BF16 bytes,
        // and the 1 GiB BF16 copies are released so the expert cache regains the space.
        const auto make_q4_weight = [&](DeviceBuffer& codes, DeviceBuffer& scales_buf,
                                        const int n) {
            Weight q4;
            const int groups    = hidden / 64;
            q4.payload          = codes.p;
            q4.payload_bytes    = codes.bytes + scales_buf.bytes;
            q4.high_plane_bytes = 0;
            q4.qtype            = QType::Q4_G64_FP16;
            q4.layout           = QuantLayout::RowSplit;
            q4.ndim             = 2;
            q4.n                = q4.shape[0] = q4.padded_shape[0] = n;
            q4.k                = q4.shape[1] = hidden;
            q4.padded_shape[1]  = hidden;
            q4.qdata            = codes.p;
            q4.qhigh            = nullptr;
            q4.scales           = scales_buf.p;
            q4.group_size       = 64;
            q4.group            = 64;
            q4.scale_dtype      = DType::FP16;
            q4.scale_ne[0]      = groups;
            q4.scale_ne[1]      = n;
            q4.scale_nb[0]      = 2;
            q4.scale_nb[1]      = static_cast<std::int64_t>(groups) * 2;
            q4.scale_nb[2] = q4.scale_nb[3] = q4.scale_nb[1] * n;
            q4.weight_scale_divisor = 0.0F;
            q4.input_scale_divisor  = 0.0F;
            return q4;
        };
        {
            const int vocab_n         = static_cast<int>(config.vocab_size);
            const int groups          = hidden / 64;
            const cudaStream_t stream = ranks[head_rank].stream;
            dspine2_head_q4_codes  = DeviceBuffer(std::size_t(vocab_n) * std::size_t(hidden / 2));
            dspine2_head_q4_scales = DeviceBuffer(std::size_t(vocab_n) * std::size_t(groups) * 2);
            dspine::detail::quantize_q4_g64(dspine2_lm_head.data, dspine2_head_q4_codes.p,
                                            dspine2_head_q4_scales.p, vocab_n, hidden, stream);
            dspine2_embed_q4_codes  = DeviceBuffer(std::size_t(vocab_n) * std::size_t(hidden / 2));
            dspine2_embed_q4_scales = DeviceBuffer(std::size_t(vocab_n) * std::size_t(groups) * 2);
            dspine::detail::quantize_q4_g64(dspine2_embed_rows.data, dspine2_embed_q4_codes.p,
                                            dspine2_embed_q4_scales.p, vocab_n, hidden, stream);
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            memory.ranks[head_rank].state_bytes += dspine2_head_q4_codes.bytes +
                                                   dspine2_head_q4_scales.bytes +
                                                   dspine2_embed_q4_codes.bytes +
                                                   dspine2_embed_q4_scales.bytes;
            target.head_q4  = make_q4_weight(dspine2_head_q4_codes, dspine2_head_q4_scales, vocab_n);
            target.embed_q4 = make_q4_weight(dspine2_embed_q4_codes, dspine2_embed_q4_scales, vocab_n);
        }
        if (dspine2_head_storage.p != nullptr) {
            memory.ranks[head_rank].state_bytes -= dspine2_head_storage.bytes;
            dspine2_head_storage = DeviceBuffer();
            target.lm_head       = nullptr;
        }
        if (dspine2_embed_storage.p != nullptr) {
            memory.ranks[head_rank].state_bytes -= dspine2_embed_storage.bytes;
            dspine2_embed_storage = DeviceBuffer();
            target.embed_rows     = nullptr;
        }
        // The QSA reader's pages: one plane pair a drafter layer, of its target QSA layer.
        dspine2_selections = DeviceBuffer(std::size_t(feature_columns) * 5 * 512 * sizeof(int));
        dspine2_selections.fill(0);
        memory.ranks[head_rank].workspace_bytes += dspine2_selections.bytes;
        target.selections = Tensor(dspine2_selections.p, DType::I32, {512, 5, int(feature_columns)});
        const auto planes = kv_planes();
        for (std::uint32_t i = 0; i < config.visits(); ++i) {
            if (!layers[i].qsa) { continue; }
            const std::uint32_t layer = config.visit_layer(i);
            const auto found = std::find(dc.qsa_target_layers.begin(), dc.qsa_target_layers.end(),
                                         layer);
            if (found == dc.qsa_target_layers.end()) { continue; }
            const auto slot = std::size_t(found - dc.qsa_target_layers.begin());
            if (slot >= target.qsa.size()) { continue; }
            const LayerState& state = sequences.front().layers[i];
            dspine::DSpine2Target::Qsa& q = target.qsa[slot];
            const auto pages_n = static_cast<std::int32_t>(pages);
            q.k_pages = Tensor(state.kv[0].p, planes[0].second,
                               {planes[0].first, static_cast<std::int32_t>(kPagedKVPageSize),
                                static_cast<std::int32_t>(config.num_key_value_heads), pages_n});
            q.v_pages = Tensor(state.kv[1].p, planes[1].second,
                               {planes[1].first, static_cast<std::int32_t>(kPagedKVPageSize),
                                static_cast<std::int32_t>(config.num_key_value_heads), pages_n});
            const auto view = sequence_kv(state, ranks[head_rank], 2);
            q.block_table = view.block_table;
            q.k_scale = view.k_scale_pages;
            q.v_scale = view.v_scale_pages;
            q.page_tokens = static_cast<std::int32_t>(kPagedKVPageSize);
            q.kv_heads    = static_cast<std::int32_t>(config.num_key_value_heads);
            q.head_dim    = static_cast<std::int32_t>(config.head_dim);
            ++target.qsa_layers;
        }
        // The GDN reader's states: the target layers 34 and 38.
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (!layers[i].gdn) { continue; }
            const std::uint32_t layer = config.visit_layer(i);
            const int which           = layer == 34 ? 0 : (layer == 38 ? 1 : -1);
            if (which < 0) { continue; }
            const auto view = ranks[head_rank].gdn->layer_view(gdn_local[i]);
            target.gdn[which].recurrent   = view.recurrent;
            target.gdn[which].conv        = view.conv;
            target.gdn[which].value_heads = view.recurrent.ne[2];
        }
        // The per-request state, one row a sequence.
        const std::uint64_t h = std::uint64_t(hidden);
        const std::uint64_t bytes = 12 * h * 2 + 5 * 2048 * 4 + 3 * 256;
        dspine2_state = DeviceBuffer(std::size_t(bytes));
        dspine2_state.fill(0);
        auto* at = static_cast<std::byte*>(dspine2_state.p);
        const auto take = [&](DType dtype, std::initializer_list<std::int32_t> shape) {
            Tensor t(at, dtype, shape);
            const std::uint64_t used = std::uint64_t(t.bytes());
            at += (used + 255) / 256 * 256;
            return t;
        };
        const auto rows = static_cast<std::int32_t>(requests);
        target.requests   = requests;
        target.h_prev     = take(DType::BF16, {hidden, rows});
        target.aux_prev   = take(DType::BF16, {hidden, 5, rows});
        target.bnd_x[0]   = take(DType::BF16, {hidden, 3, rows});
        target.bnd_x[1]   = take(DType::BF16, {hidden, 3, rows});
        target.bnd_valid  = take(DType::I32, {3, rows});
        target.qsa_slots  = take(DType::I32, {2048, rows, 5});
        target.qsa_cnts   = take(DType::I32, {rows, 5});
        memory.ranks[head_rank].state_bytes += dspine2_state.bytes;
        runtime.bind(std::move(target));
    }

    // DMTP appends the full-history layer to its four sliding layers separately.
    struct DrafterGeometry {
        std::uint32_t layers = 0, taps = 0;
        std::int32_t kv_heads = 0, head_dim = 0;
    };
    [[nodiscard]] DrafterGeometry drafter_geometry() const {
        if (model.dmtp()) { return {4, 5, 2, 256}; }
        if (options.dspine) {
            const dspine::Config& c = model.dspine()->config();
            return {c.num_hidden_layers, c.version == 2 ? 8U : c.taps(), static_cast<std::int32_t>(c.num_key_value_heads),
                    static_cast<std::int32_t>(c.head_dim)};
        }
        const DFlash2Config& c = *model.dflash2_config();
        return {c.num_hidden_layers, static_cast<std::uint32_t>(c.target_layer_ids.size()),
                static_cast<std::int32_t>(c.attention.num_key_value_heads),
                static_cast<std::int32_t>(c.attention.head_dim)};
    }

    // History that a prompt must materialize. DMTP's fifth layer needs the whole prefix.
    [[nodiscard]] std::uint32_t drafter_window() const {
        if (model.dmtp()) { return options.max_context; }
        return options.dspine ? dspine::ring_capacity(model.dspine()->config(), options.max_context)
                              : *model.dflash2_config()->sliding_window;
    }

    // The expert layer of call `call`, a visit or the MTP block's (at layers.size()): the stored
    // text layer the visit runs, or the MTP block's after the stored ones. The expert cache, the
    // expert stream, the staged misses and the hybrid experts serve expert layers (a loop
    // adapter's visits of one layer read its experts through the same tables); the route records
    // and the slot pools' prefetches follow the calls.
    [[nodiscard]] std::size_t expert_of(std::size_t call) const {
        return call < layers.size() ? layers[call].layer : text_experts();
    }

    // Whether pinned memory holds only some of the host experts: the others are read from the
    // artifact's files (expert_files).
    [[nodiscard]] bool partly_pinned_experts() const {
        if (model.options().experts != ExpertResidency::Host || config.dense()) { return false; }
        const auto located = [](const MoeWeights& moe) { return !moe.located_gate.empty(); };
        return std::any_of(model.weights().layers.begin(), model.weights().layers.end(),
                           [&](const auto& layer) { return located(layer.moe); }) ||
               (model.mtp_weights() && located(model.mtp_weights()->layer.moe));
    }

    // The text model's expert layers: its stored layers.
    [[nodiscard]] std::size_t text_experts() const noexcept { return config.num_hidden_layers; }

    // A device-resident MTP block has no entries for the disk stream. Native MTP
    // experts beside GGUF text experts also stay on the device under host placement.
    [[nodiscard]] bool mtp_expert_layer() const {
        if (!mtp) { return false; }
        if (model.options().experts == ExpertResidency::Disk) {
            return !model.mtp_weights()->layer.moe.located_gate.empty();
        }
        if (!mtp->layer.moe.native) { return true; }
        return std::any_of(layers.begin(), layers.end(),
                           [](const LayerPlan& plan) { return plan.moe.native.has_value(); });
    }

    // The layers whose experts the expert cache, the expert stream, the staged misses and the
    // hybrid experts serve, by expert layer: the stored text layers (each one's first visit's
    // plan), then the MTP block's (mtp_expert_layer).
    [[nodiscard]] std::vector<std::pair<const LayerPlan*, const MoeWeights*>>
    expert_layers() const {
        std::vector<std::pair<const LayerPlan*, const MoeWeights*>> out;
        for (std::uint32_t i = 0; i < text_experts(); ++i) {
            const std::size_t visit = config.loop ? config.loop->first_visit_of(i) : i;
            out.emplace_back(&layers.at(visit), &model.weights().layers[i].moe);
        }
        if (mtp_expert_layer()) { out.emplace_back(&mtp->layer, &model.mtp_weights()->layer.moe); }
        return out;
    }

    void allocate_cache() {
        // Dense Qwen4 routes nothing.
        if (config.dense()) { return; }
        const std::uint64_t pairs =
            std::uint64_t(config.num_experts_per_tok) * options.prefill_chunk;
        const auto expert = expert_layers();
        // A route record per call: every visit's, then the MTP block's, a rank's calls side by side.
        std::vector<std::size_t> calls;
        for (const LayerPlan& plan : layers) { calls.push_back(plan.rank); }
        if (mtp) { calls.push_back(mtp->layer.rank); }
        std::vector<std::size_t> on_rank(device.size(), 0);
        for (const std::size_t rank : calls) { ++on_rank[rank]; }
        route_blocks.resize(device.size());
        for (std::size_t r = 0; r < device.size(); ++r) {
            if (on_rank[r] == 0) { continue; }
            RankBinding bind(device, r);
            route_blocks[r] = DeviceBuffer(on_rank[r] * pairs * sizeof(std::int32_t));
        }
        std::fill(on_rank.begin(), on_rank.end(), 0);
        for (const std::size_t rank : calls) {
            route_records.push_back(static_cast<std::byte*>(route_blocks[rank].p) +
                                    on_rank[rank]++ * pairs * sizeof(std::int32_t));
        }
        route_host =
            std::make_unique<PinnedHostBuffer>(calls.size() * pairs * sizeof(std::int32_t));
        const ExpertResidency residency = model.options().experts;
        const bool native_host = residency == ExpertResidency::Host &&
            std::any_of(expert.begin(), expert.end(), [](const auto& item) { return item.first->moe.native.has_value(); });
        if (native_host) {
            std::vector<HybridExpertLayer> host_layers;
            hybrid_layers.resize(expert.size());
            for (std::size_t index = 0; index < expert.size(); ++index) {
                const auto& [plan, moe] = expert[index];
                if (!plan->moe.native) { continue; }
                hybrid_layers[index] = host_layers.size();
                const auto& native = *plan->moe.native;
                HybridExpertLayer layer;
                layer.rank = plan->rank;
                layer.top  = config.num_experts_per_tok;
#if defined(__linux__)
                layer.registered = true; // native Host bindings use Residency::Registered
#endif
                for (std::int32_t e = 0; e < native.experts; ++e) {
                    layer.experts.push_back({{native.gate.operands[e], native.gate.integer_a8},
                                             {native.up.operands[e], native.up.integer_a8},
                                             {native.down.operands[e], native.down.integer_a8}});
                }
                host_layers.push_back(std::move(layer));
            }
            std::vector<ExpertMaps::Layer> mapped;
            for (const auto& layer : host_layers) { mapped.push_back({layer.rank, layer.experts.size()}); }
            if (!options.hybrid_experts.routing_profile.empty() ||
                !model.info().expert_counts.empty()) {
                std::vector<std::size_t> widths;
                for (const auto& layer : host_layers) { widths.push_back(layer.experts.size()); }
                auto counts = *expert_profile(options.hybrid_experts.routing_profile,
                                              model.info().artifact_id, kExpertProfileFamily,
                                              widths, model.info().expert_counts);
                for (std::size_t layer = 0; layer < host_layers.size(); ++layer) {
                    host_layers[layer].route_counts = std::move(counts[layer]);
                }
            }
            hybrid = std::make_unique<HybridExperts>(device, std::move(host_layers),
                options.prefill_chunk, options.expert_cache_bytes, options.hybrid_experts);
            if (make_maps(mapped)) { hybrid->map_routes(maps.get()); }
            for (std::size_t r = 0; r < ranks.size(); ++r) {
                memory.ranks[r].expert_cache_bytes += hybrid->cache_bytes(r);
                memory.ranks[r].workspace_bytes += hybrid->working_bytes(r);
            }
            return;
        }
        if (partly_pinned_experts()) {
            expert_files = std::make_unique<ExpertFiles>(device, model.files(),
                                                         options.hybrid_experts.mirror);
        }
        if (residency == ExpertResidency::Host) { allocate_slot_pools(); }
        if (residency == ExpertResidency::Device ||
            (residency == ExpertResidency::Host && options.expert_cache_bytes == 0)) {
            if (residency == ExpertResidency::Host && !options.hybrid_experts.map.empty()) {
                throw std::invalid_argument("--expert-map counts in the device expert cache: "
                                            "--expert-cache-mib 0 leaves none");
            }
            return;
        }
        std::vector<ExpertMaps::Layer> mapped;
        for (const auto& [plan, moe] : expert) {
            mapped.push_back({plan->rank, plan->moe.gate.pointers.size()});
        }
        // Reserve startup allocations and staging outside the slot ceiling. The
        // final size is decided after graph capture, snapshots and warm-up.
        constexpr std::uint64_t kMargin = 1536ULL << 20;
        const bool staged =
            (residency == ExpertResidency::Host && !options.hybrid_experts.mapped_misses) ||
            (residency == ExpertResidency::Disk && stream_misses());
        const auto limit = options.expert_cache_bytes == ExecutorOptions::kAutoExpertCache
                               ? ExecutorOptions::kAutoExpertCache
                               : options.expert_cache_bytes / device.size();
        cache_budgets.assign(device.size(), ExpertBudget{limit});
        std::vector<std::uint64_t> bytes(device.size());
        for (std::size_t r = 0; r < device.size(); ++r) {
            RankBinding bind(device, r);
            bytes[r] =
                cache_budgets[r].growth(cache_room(r), kMargin + (staged ? staging_bytes() : 0));
        }
        if (residency == ExpertResidency::Disk) {
            if (options.expert_cache_bytes == 0) {
                throw std::invalid_argument("disk-resident experts need a device expert cache");
            }
            // One call routes at most a chunk's tokens: a span's chunks prepare one by one.
            const std::size_t widest_call =
                std::size_t(config.num_experts_per_tok) * options.prefill_chunk;
            const std::size_t widest_draft =
                std::size_t(config.num_experts_per_tok) * kVectorTokens;
            std::vector<ExpertStreamLayer> stream_layers;
            for (std::size_t i = 0; i < expert.size(); ++i) {
                const auto& [plan, moe] = expert[i];
                stream_layers.push_back(ExpertStreamLayer{
                    .rank        = plan->rank,
                    .stream      = ranks[plan->rank].stream,
                    .experts     = {moe->located_gate, moe->located_up, moe->located_down},
                    .tables      = {plan->moe.gate.table_p(), plan->moe.up.table_p(),
                                    plan->moe.down.table_p()},
                    .widest_call = i >= text_experts() ? widest_draft : widest_call,
                    .own_pool    = i >= text_experts()});
            }
            stream = std::make_unique<ExpertStream>(
                device, model.files(), std::move(stream_layers), bytes, true,
                ExpertDiskReads{options.hybrid_experts.mirror, options.hybrid_experts.direct});
            if (make_maps(mapped)) { stream->map_routes(maps.get()); }
            for (std::size_t r = 0; r < bytes.size(); ++r) {
                memory.ranks[r].expert_cache_bytes += stream->pool_bytes(r);
            }
            if (staged) { allocate_misses(); }
            return;
        }
        for (auto& b : bytes) { b /= 2; }
        std::vector<ExpertCacheLayer> cache_layers;
        for (const auto& [plan, moe] : expert) {
            const auto bank = [](const ExpertTable& table,
                                 const std::vector<ExpertLocation>& located) {
                return ExpertBank{.expert_bytes = table.sizes.empty()
                                                      ? std::int64_t(table.rows) * table.row_bytes
                                                      : table.slot_bytes(),
                                  .host         = table.pointers,
                                  .table        = table.table_p(),
                                  .device       = table.device_pointers,
                                  .located      = located};
            };
            cache_layers.push_back(ExpertCacheLayer{.rank   = plan->rank,
                                                    .stream = ranks[plan->rank].stream,
                                                    .gate = bank(plan->moe.gate, moe->located_gate),
                                                    .up   = bank(plan->moe.up, moe->located_up),
                                                    .down = bank(plan->moe.down, moe->located_down)});
        }
        // The routing profile: the one given, else the one recorded on this family's release.
        std::vector<std::size_t> widths;
        for (const auto& [plan, moe] : expert) { widths.push_back(plan->moe.gate.pointers.size()); }
        auto& profile = cache_profile;
        profile = expert_profile(options.hybrid_experts.routing_profile, model.info().artifact_id,
                                 config.latent_moe ? kLatentProfileFamily : kExpertProfileFamily,
                                 widths, model.info().expert_counts);
        cache = std::make_unique<ExpertCache>(device, std::move(cache_layers), bytes,
                                              profile ? &*profile : nullptr,
                                              expert.size() > text_experts(), ExpertTierOptions{},
                                              expert_files.get());
        if (make_maps(mapped)) { cache->map_routes(maps.get()); }
        for (std::size_t r = 0; r < bytes.size(); ++r) {
            memory.ranks[r].expert_cache_bytes += cache->base_bytes(r);
        }
        if (profile) { cache->seed(*profile); }
        if (staged) { allocate_misses(); }
    }

    // --expert-map: the files of the expert layers `mapped`, if it is given.
    bool make_maps(std::span<const ExpertMaps::Layer> mapped) {
        if (options.hybrid_experts.map.empty()) { return false; }
        maps = std::make_unique<ExpertMaps>(options.hybrid_experts.map, mapped);
        return true;
    }

    // Whether the disk stream's decode and verification calls take the staged misses, which admit
    // their missing experts into the stream's slots while the call waits on the device, so that
    // those passes replay CUDA Graphs instead of waiting on the host before each layer's experts.
    // Not with --expert-misses mapped, nor with row-scaled FP8 experts, whose native kernel reads
    // the Weight operands the stream materializes in their tables.
    [[nodiscard]] bool stream_misses() const {
        if (options.hybrid_experts.mapped_misses) { return false; }
        const auto expert = expert_layers();
        return std::none_of(expert.begin(), expert.end(),
                            [](const auto& layer) { return layer.first->moe.native.has_value(); });
    }

    // A text layer's call of more than eight tokens over GGUF host experts runs from device memory
    // (ops::moe_experts_gguf): through the misses' rounds or the rank's slot pool. Mapped misses
    // and a 0 MiB expert cache have no staged misses, so every such rank needs its pool.
    void require_wide_route() const {
        if (model.options().experts != ExpertResidency::Host || misses) { return; }
        for (const auto& plan : layers) {
            if (plan.moe.native || plan.moe.device_resident) { continue; }
            if (plan.rank >= slot_pools.size() || slot_pools[plan.rank].slots == 0) {
                throw std::invalid_argument(
                    "GGUF host experts without staged misses (--expert-misses mapped or "
                    "--expert-cache-mib 0) need a slot pool for calls of more than eight tokens, "
                    "and half the device's free memory cannot hold one");
            }
        }
    }

    // Device staging of the missing experts is workspace, outside the cache ceiling. The disk
    // stream admits nearly every miss into its slots, so only a wide call's experts past what the
    // file staging admits pass through its staging: there it takes a quarter, and the slots the
    // rest (Qwen4-35B-A3B UD-IQ4_XS on an RTX 4090 with 2,079 slots, MTP drafts: 7% fewer slots
    // admitted 15% more experts a request).
    static constexpr std::uint64_t kStagingBytes = 128ULL << 20;
    [[nodiscard]] std::uint64_t staging_bytes() const {
        return model.options().experts == ExpertResidency::Disk ? kStagingBytes / 4 : kStagingBytes;
    }

    void allocate_misses() {
        std::vector<MissLayer> out;
        const auto expert = expert_layers();
        for (std::size_t i = 0; i < expert.size(); ++i) {
            const auto& [plan, moe] = expert[i];
            MissLayer layer;
            layer.rank    = plan->rank;
            layer.experts = plan->moe.gate.pointers.size();
            layer.top     = config.num_experts_per_tok;
            const ExpertTable* tables[3] = {&plan->moe.gate, &plan->moe.up, &plan->moe.down};
            const std::span<const ExpertLocation> located[3] = {moe->located_gate, moe->located_up,
                                                                moe->located_down};
            for (int k = 0; k < 3; ++k) {
                auto& p        = layer.projections[std::size_t(k)];
                p.format       = tables[k]->format;
                p.row_bytes    = tables[k]->row_bytes;
                p.rows         = tables[k]->rows;
                // A latent layer's gate and up read its latent width (TextConfig::latent_moe).
                p.k            = std::int32_t(k == 2              ? config.moe_intermediate_size
                                              : plan->moe.latent ? std::uint32_t(plan->moe.latent->width)
                                                                 : config.hidden_size);
                p.expert_bytes = std::int64_t(p.rows) * p.row_bytes;
                p.located      = located[k];
                if (!stream) {
                    p.host   = tables[k]->pointers;
                    p.device = tables[k]->device_pointers;
                }
            }
            if (const auto& latent = plan->moe.latent) {
                layer.latent_width = latent->width;
                if (latent->expert_scales.data != nullptr) {
                    RankBinding bind(device, plan->rank);
                    layer.latent_scales.resize(std::size_t(latent->expert_scales.numel()));
                    CUDA_CHECK(cudaMemcpy(layer.latent_scales.data(), latent->expert_scales.data,
                                          layer.latent_scales.size() * sizeof(float),
                                          cudaMemcpyDeviceToHost));
                }
            }
            if (plan->moe.expert_scales.data != nullptr) {
                RankBinding bind(device, plan->rank);
                layer.expert_scales.resize(std::size_t(plan->moe.expert_scales.numel()));
                CUDA_CHECK(cudaMemcpy(layer.expert_scales.data(), plan->moe.expert_scales.data,
                                      layer.expert_scales.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
            }
            layer.gate_table = static_cast<const void* const*>(plan->moe.gate.table_p());
            // The text layers' slots follow their misses; the MTP block's keep the cache's own
            // policy. The disk stream's slots, the MTP block's own included, take every miss they
            // can, as its prepare() does.
            if (cache && !stream && i < text_experts()) {
                cache->hand_over(i);
                layer.admit = true;
            } else if (stream) {
                layer.admit = true;
            }
            layer.resident = resident_blocks(i);
            out.push_back(std::move(layer));
        }
        // Every decode step, and every verification up to the calls' limit, the joint one of all
        // sequences included; without the lossy tail skip, prompt chunks of up to kMissTokens
        // too. The CPU takes a share of the missing experts of calls up to kCpuMissTokens, in a
        // wide call of those with few pairs (ExpertMisses). A layer whose rank has no slot pool
        // (half the free memory could not hold one) has every verification and prompt chunk take
        // the misses, the tail skip included: their rounds bring the missing experts to the
        // device, as a pool would.
        MissOptions miss;
        miss.cpu_balance    = !options.hybrid_experts.dma_share && !options.hybrid_experts.mapped_misses;
        miss.cpu_share      = miss.cpu_balance ? 0.0 : 1.0 - double(options.hybrid_experts.dma_share.value_or(1.0F));
        // The GPU copies every missing STQ expert.
        if (std::any_of(layers.begin(), layers.end(),
                        [](const LayerPlan& plan) { return plan.moe.stq != nullptr; })) {
            miss.cpu_balance = false;
            miss.cpu_share   = 0.0;
        }
        miss.cpu_threads    = options.hybrid_experts.cpu_threads;
        miss.staging_bytes  = staging_bytes();
        miss.tail_skip_rank = options.hybrid_experts.tail_skip_rank;
        miss.map            = maps.get();
        miss.disk = ExpertDiskReads{options.hybrid_experts.mirror, options.hybrid_experts.direct};
        // A decode call of up to kReadAheadMissTokens tokens reads ahead beside its wait for the
        // misses (run_segment), and then its copies run as its own kernel; a wider call copies
        // with the copy engine and reads nothing ahead. One request without drafts, RTX 5090, host
        // experts, against the copy engine without the read-ahead: Qwen3.8-Flash-Next IQ1_M 164.8
        // -> 178.3 tok/s, Qwen4-35B-A3B UD-IQ4_XS 267.2 -> 289.2. With the copy kernel and the
        // read-ahead in every call up to kVectorTokens tokens, MTP drafts ran 294.4 -> 292.5
        // (IQ1_M). Latent experts keep the copy engine in every call and read nothing ahead
        // beside their misses (reads_weights_ahead leaves their ranks without lanes): with the
        // copy kernel in calls of one token Edge0-120B's MTP rounds ran 156.4 tok/s against 165.7
        // (165.7 before the read-ahead).
        miss.read_ahead = std::any_of(ranks.begin(), ranks.end(),
                                      [](const auto& rank) { return rank.ahead_budget > 0; });
        // A verification's tokens, or a plain step's one token per sequence. The disk stream
        // makes a wide call's experts resident as a slot pool does.
        const std::uint32_t joint = std::max(verify_columns, options.sequences);
        const bool pooled = stream || std::all_of(layers.begin(), layers.end(), [&](const auto& plan) {
            return plan.rank < slot_pools.size() && slot_pools[plan.rank].slots != 0;
        });
        miss_tokens = std::max<std::uint32_t>(kVectorTokens, pooled ? std::min(kMissTokens, joint)
                                                                    : joint);
        // The disk stream reads a prompt chunk's missing experts into its slots in one call
        // (prepare()), where the misses admit them one by one: its chunks past kVectorTokens skip
        // the misses.
        prompt_miss_tokens = stream                     ? 0
                             : !pooled                  ? options.prefill_chunk
                             : miss.tail_skip_rank != 0 ? 0
                                                        : kMissTokens;
        miss.token_capacity = std::max(miss_tokens, prompt_miss_tokens);
        misses              = std::make_unique<ExpertMisses>(
            device, std::move(out),
            stream || expert_files ? model.files() : std::vector<std::filesystem::path>{}, miss,
            cache.get(), stream.get());
        for (auto& rank : memory.ranks) { rank.workspace_bytes += staging_bytes(); }
    }

    // One slot per expert on every rank, sized for its layers' widest projections, when half the
    // free memory holds them, and a second such buffer when half holds both and two are wanted:
    // --expert-prefill-buffers 2, or by default with the automatic expert cache, which holds both
    // between prompts. The expert cache takes what is left.
    void allocate_slot_pools() {
        const std::size_t experts = config.num_experts;
        const std::uint32_t wanted =
            options.hybrid_experts.prefill_buffers != 0 ? options.hybrid_experts.prefill_buffers
            : options.expert_cache_bytes == ExecutorOptions::kAutoExpertCache ? 2
                                                                               : 1;
        slot_pools.resize(device.size());
        for (std::size_t r = 0; r < device.size(); ++r) {
            std::array<std::uint64_t, 3> widest{};
            for (const auto& plan : layers) {
                if (plan.rank != r) { continue; }
                const ExpertTable* tables[3] = {&plan.moe.gate, &plan.moe.up, &plan.moe.down};
                for (int k = 0; k < 3; ++k) {
                    widest[k] = std::max<std::uint64_t>(
                        widest[k], std::uint64_t(tables[k]->slot_bytes()));
                }
            }
            if (widest[0] == 0) { continue; }
            SlotPool& pool = slot_pools[r];
            pool.offset    = {0, round_up(experts * widest[0]),
                              round_up(experts * widest[0]) + round_up(experts * widest[1])};
            RankBinding bind(device, r);
            std::size_t free_bytes = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
            // Zeros follow the last down in its bank: the matrix kernel reads past a down.
            const std::uint64_t bytes = pool.offset[2] + round_up(experts * widest[2] + kSlotTail);
            if (bytes > free_bytes / 2) { continue; }
            pool.slots = static_cast<std::uint32_t>(experts);
            pool.buffers.resize(wanted == 2 && 2 * bytes <= free_bytes / 2 ? 2 : 1);
            for (auto& buffer : pool.buffers) {
                buffer.storage = DeviceBuffer(bytes);
                CUDA_CHECK(ninfer::fill_and_wait(buffer.storage.p, 0, buffer.storage.bytes));
                buffer.tables = DeviceBuffer(3 * experts * sizeof(void*));
                memory.ranks[r].workspace_bytes += buffer.storage.bytes + buffer.tables.bytes;
            }
        }
        slot_entries = std::make_unique<PinnedHostBuffer>(3 * experts * sizeof(void*));
        prefetches.resize(device.size());
        for (std::size_t r = 0; r < device.size(); ++r) {
            if (slot_pools[r].slots == 0) { continue; }
            RankBinding bind(device, r);
            auto& prefetch = prefetches[r];
            for (std::size_t b = 0; b < slot_pools[r].buffers.size(); ++b) {
                CUDA_CHECK(
                    cudaEventCreateWithFlags(&prefetch.buffers[b].ready, cudaEventDisableTiming));
                CUDA_CHECK(
                    cudaEventCreateWithFlags(&prefetch.buffers[b].free, cudaEventDisableTiming));
            }
            for (auto& entries : prefetch.entries) {
                entries = std::make_unique<PinnedHostBuffer>(3 * experts * sizeof(void*));
            }
            for (cudaEvent_t& copied : prefetch.copied) {
                CUDA_CHECK(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(copied, device.rank(r).transfer_stream));
            }
            if (!pool_copier) { pool_copier = std::make_unique<HostWorkerPool>(1, 4); }
        }
    }

    // Copies the experts of text call `index` (a visit) that `wanted` selects and the cache lacks
    // into the pool's banks, each at its own index, and points `entries` (the gate, up and down tables) at
    // the cache or the copies; unselected experts get none. While the layer's cache slots are not
    // all taken (a handed-over layer, ExpertCache::admit_free), such an expert goes into a free
    // slot instead and the cache's tables point at it behind the copy, so later calls find it
    // cached, as the staged misses leave theirs. A run of pool copies goes in one copy per
    // projection wherever the host's are adjacent, and zeros follow the run's last down, which the
    // matrix kernel reads past: inside a run the bytes after a down are the next expert's down, as
    // in a host bank.
    template <class Wanted>
    void stage_pool(const SlotPool& pool, const SlotPool::Buffer& buffer, std::size_t index,
                    Wanted&& wanted, const void** entries, cudaStream_t stream) {
        const MoePlan& m             = layers[index].moe;
        const std::size_t layer      = expert_of(index); // the cache's
        const std::size_t experts    = m.gate.pointers.size();
        const ExpertTable* tables[3] = {&m.gate, &m.up, &m.down};
        std::array<std::uint64_t, 3> bytes{};
        for (int k = 0; k < 3; ++k) {
            bytes[k] = std::uint64_t(tables[k]->slot_bytes());
        }
        auto* storage     = static_cast<std::byte*>(buffer.storage.p);
        const auto cached = [&](std::size_t e) {
            return cache && cache->cached(layer, 0, std::int32_t(e)) != nullptr;
        };
        const std::array<void*, 3> cache_tables =
            cache ? cache->tables(layer) : std::array<void*, 3>{};
        // Experts in the files: their copies follow their reads, after the pinned ones are queued.
        const MoeWeights& stored                = model.weights().layers[layer].moe;
        const std::vector<ExpertLocation>* files[3] = {&stored.located_gate, &stored.located_up,
                                                       &stored.located_down};
        std::array<std::vector<ExpertFiles::Item>, 3> items;
        std::vector<std::int32_t> read_admissions;
        // Their copies overlap the pinned ones, behind what `stream` waits for and runs already.
        if (expert_files) { expert_files->follow(layers[index].rank, stream); }
        const auto admitted = [&](std::size_t e) {
            ExpertCache::Admitted slot;
            if (!cache || !cache->admit_free(layer, std::int32_t(e), slot)) { return false; }
            for (int k = 0; k < 3; ++k) {
                if (tables[k]->pointers[e] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        slot.slot[k], tables[k]->pointers[e],
                        std::size_t(tables[k]->bytes_of(e)), cudaMemcpyHostToDevice, stream));
                } else {
                    items[k].push_back({&files[k]->at(e), static_cast<std::byte*>(slot.slot[k])});
                    if (read_admissions.empty() || read_admissions.back() != std::int32_t(e)) {
                        read_admissions.push_back(std::int32_t(e));
                    }
                }
                entries[k * experts + e] = slot.slot[k];
                CUDA_CHECK(cudaMemcpyAsync(static_cast<const void**>(cache_tables[k]) + e,
                                           entries + k * experts + e, sizeof(void*),
                                           cudaMemcpyHostToDevice, stream));
            }
            return true;
        };
        std::size_t run = experts; // the first expert of the pending run of pool copies
        const auto flush = [&](std::size_t end) {
            if (run == experts) { return; }
            for (int k = 0; k < 3; ++k) {
                std::byte* bank = storage + pool.offset[k];
                for (std::size_t a = run; a < end;) {
                    std::size_t b = a + 1;
                    if (tables[k]->pointers[a] == nullptr) {
                        items[k].push_back({&files[k]->at(a), bank + a * bytes[k]});
                        a = b;
                        continue;
                    }
                    const auto& pointers = tables[k]->pointers;
                    while (b < end &&
                           static_cast<const std::byte*>(pointers[b - 1]) +
                                   tables[k]->bytes_of(b - 1) ==
                               pointers[b] &&
                           model.same_pinned_registration(pointers[a], pointers[b])) {
                        ++b;
                    }
                    const bool uniform =
                        tables[k]->sizes.empty() ||
                        std::all_of(tables[k]->sizes.begin() + std::ptrdiff_t(a),
                                    tables[k]->sizes.begin() + std::ptrdiff_t(b),
                                    [&](std::int64_t size) {
                                        return size == tables[k]->sizes[a];
                                    });
                    if (uniform) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            bank + a * bytes[k], tables[k]->pointers[a],
                            std::size_t((b - a) * std::size_t(tables[k]->bytes_of(a))),
                            cudaMemcpyHostToDevice, stream));
                    } else {
                        for (std::size_t x = a; x < b; ++x) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                bank + x * bytes[k], tables[k]->pointers[x],
                                std::size_t(tables[k]->bytes_of(x)), cudaMemcpyHostToDevice,
                                stream));
                        }
                    }
                    a = b;
                }
                for (std::size_t x = run; x < end; ++x) {
                    entries[k * experts + x] = bank + x * bytes[k];
                }
            }
            CUDA_CHECK(cudaMemsetAsync(storage + pool.offset[2] + end * bytes[2], 0, kSlotTail,
                                       stream));
            run = experts;
        };
        for (std::size_t e = 0; e < experts; ++e) {
            if (!wanted(e) || cached(e)) {
                flush(e);
                for (int k = 0; k < 3; ++k) {
                    entries[k * experts + e] =
                        wanted(e) ? cache->cached(layer, k, std::int32_t(e)) : nullptr;
                }
                continue;
            }
            if (admitted(e)) {
                flush(e);
                continue;
            }
            if (run == experts) { run = e; }
        }
        flush(experts);
        // `stream` goes on once both have landed.
        std::vector<ExpertFiles::Item> reads;
        for (const auto& bank : items) { reads.insert(reads.end(), bank.begin(), bank.end()); }
        if (reads.empty()) { return; }
        try {
            expert_files->copy(layers[index].rank, reads, stream);
        } catch (...) {
            // The admissions' entries are queued: they go before the tables without them do.
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            if (!read_admissions.empty()) { cache->revoke(layer, read_admissions); }
            throw;
        }
    }

    // The pool buffer that text call `index`'s wide calls read: with two, consecutive calls
    // alternate.
    [[nodiscard]] std::size_t pool_buffer(std::size_t index) const {
        return slot_pools[layers[index].rank].buffers.size() == 2 ? index % 2 : 0;
    }

    // Whether text call `index` exists on `rank` and runs its wide calls through the pool.
    [[nodiscard]] bool pooled_layer(std::size_t index, std::size_t rank) const {
        return index < layers.size() && index < pooled_end && layers[index].rank == rank &&
               !layers[index].moe.native;
    }

    // Has the copier copy every expert of text call `index` that the cache lacks into its pool
    // buffer (issue_prefetch), which then receives the layer.
    void prefetch_layer(std::size_t index) {
        auto& target  = prefetches[layers[index].rank].buffers[pool_buffer(index)];
        target.layer  = index;
        target.issued = pool_copier->submit([this, index] { issue_prefetch(index); });
    }

    // Before a call waits for a buffer's ready event: the copier has recorded it. Rethrows the
    // copier's failure.
    static void await_prefetch(PoolPrefetch::Buffer& buffer) {
        if (buffer.issued.valid()) { buffer.issued.get(); }
    }

    // Waits until the copier has issued every queued layer.
    void drain_prefetches() {
        for (auto& prefetch : prefetches) {
            for (auto& buffer : prefetch.buffers) { await_prefetch(buffer); }
        }
    }

    // On the copier thread: once the last call that read layer `index`'s pool buffer is done with
    // it, copies every expert of the layer that the cache lacks into the buffer on the transfer
    // stream and points the buffer's tables at the cache or the copies. Waiting on the host keeps
    // copies that cannot run yet out of the stream's queue.
    void issue_prefetch(std::size_t index) {
        const LayerPlan& plan = layers[index];
        SlotPool& pool        = slot_pools[plan.rank];
        PoolPrefetch& state   = prefetches[plan.rank];
        const std::size_t b   = pool_buffer(index);
        auto& target          = state.buffers[b];
        RankBinding bind(device, plan.rank);
        const cudaStream_t t  = device.rank(plan.rank).transfer_stream;
        CUDA_CHECK(ninfer::wait_for_event(target.free));
        const MoePlan& m          = plan.moe;
        const std::size_t experts = m.gate.pointers.size();
        const auto source         = std::size_t(state.next);
        state.next ^= 1;
        CUDA_CHECK(ninfer::wait_for_event(state.copied[source]));
        auto* entries = static_cast<const void**>(state.entries[source]->data());
        stage_pool(pool, pool.buffers[b], index, [](std::size_t) { return true; }, entries, t);
        CUDA_CHECK(cudaMemcpyAsync(pool.buffers[b].tables.p, entries, 3 * experts * sizeof(void*),
                                   cudaMemcpyHostToDevice, t));
        CUDA_CHECK(cudaEventRecord(state.copied[source], t));
        CUDA_CHECK(cudaEventRecord(target.ready, t));
    }

    // Before a pass: a wide one takes the pool buffers back from the expert cache, a decode or
    // verification pass returns them.
    void place_pools(bool wide) {
        if (!pools_lent) { return; }
        for (std::size_t r = 0; r < lent_ranks.size(); ++r) {
            if (!lent_ranks[r]) { continue; }
            const cudaStream_t transfer = device.rank(r).transfer_stream;
            if (wide) {
                cache->reclaim(r, transfer);
            } else {
                cache->give_back(r, transfer);
            }
        }
    }

    // Forgets every prefetched layer, so the next wide call copies its own.
    void forget_prefetches() {
        drain_prefetches();
        for (auto& prefetch : prefetches) {
            for (auto& buffer : prefetch.buffers) { buffer.layer = ~std::size_t{0}; }
        }
    }

    // Every expert count since the start, the warm-up's included.
    [[nodiscard]] ExpertCacheStats expert_stats() const noexcept;

    // Feeds the last pass's routes to the expert cache and lets it swap experts, before the next
    // pass reads the tables.
    void settle_routes() {
        if (pending_routes == 0 && mtp_routes == 0) { return; }
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(ninfer::wait_for_event(rank.routes));
        }
        const std::uint64_t pairs =
            std::uint64_t(config.num_experts_per_tok) * options.prefill_chunk;
        const auto* host = static_cast<const std::int32_t*>(route_host->data());
        if (cache) {
            const std::size_t used = std::size_t(config.num_experts_per_tok) * pending_routes;
            // The tier learns from decode and verification passes; a prompt chunk, which routes
            // nearly every expert, only counts toward the statistics.
            const bool decode = pending_decode;
            // Each visit's routes count toward its stored layer's experts.
            if (pending_routes > 0) {
                for (std::size_t i = 0; i < pending_route_layers; ++i) {
                    cache->observe(expert_of(i), std::span(host + i * pairs, used), decode);
                }
            }
            if (mtp_routes > 0) {
                cache->observe(text_experts(),
                               std::span(host + layers.size() * pairs,
                                         std::size_t(config.num_experts_per_tok) * mtp_routes),
                               true);
            }
            if (decode) { cache->adapt(); }
        }
        pending_routes = 0;
        pending_decode = true;
        mtp_routes     = 0;
    }

    // Brings the pass's routes to the host for the expert cache's counts; nothing else reads them.
    // `routed`: the text calls (visits) that routed the pass's tokens, all but a K/V-only last one.
    void record_routes(std::uint32_t tokens, std::size_t routed) {
        if (!cache || warming) { return; }
        const std::uint64_t pairs =
            std::uint64_t(config.num_experts_per_tok) * options.prefill_chunk;
        auto* host = static_cast<std::int32_t*>(route_host->data());
        for (std::size_t i = 0; i < routed;) {
            std::size_t end = i;
            while (end < routed && layers[end].rank == layers[i].rank) { ++end; }
            RankBinding bind(device, layers[i].rank);
            CUDA_CHECK(cudaMemcpy2DAsync(host + i * pairs, pairs * 4, route_records[i], pairs * 4,
                                         std::size_t(config.num_experts_per_tok) * tokens * 4,
                                         end - i, cudaMemcpyDeviceToHost,
                                         ranks[layers[i].rank].stream));
            i = end;
        }
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(cudaEventRecord(rank.routes, rank.stream));
        }
        pending_routes       = tokens;
        pending_route_layers = routed;
        pending_decode       = tokens <= std::uint32_t(kVectorTokens) || verifying;
    }

    // The state regions a reset zeroes, a snapshot keeps and a restore puts back: the recurrent
    // state, the convolution window, the indexer's tail, the PLE history and a sealed KV's edge
    // pages, where the layer has them; null where it does not.
    static constexpr std::size_t kRegions = 5;

    static std::array<std::pair<void*, std::size_t>, kRegions>
    recurrent_regions(const LayerState& state) {
        return {{{state.ssm.data, state.ssm.data != nullptr ? state.ssm.bytes() : 0},
                 {state.conv.data, state.conv.data != nullptr ? state.conv.bytes() : 0},
                 {state.tail.p, state.tail.bytes},
                 {state.history.p, state.history.bytes},
                 {state.edges.p, state.edges.bytes}}};
    }

    // Whether a state region of rank `r` may be written: false for a recurrent state whose memory
    // the expert cache has.
    [[nodiscard]] bool backed(std::size_t r, const void* data, std::size_t bytes) const {
        const ElasticBuffer& states = ranks[r].gdn_backing;
        if (!states.elastic()) { return true; }
        const auto at = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(data) -
                                                   reinterpret_cast<std::uintptr_t>(states.p));
        return at >= states.bytes || states.region().mapped(at, bytes);
    }

    void reset(std::uint32_t s) {
        auto& sequence    = sequences.at(s);
        if (std::find(verified.begin(), verified.end(), &sequence) != verified.end()) { verified.clear(); }
        if (followed.sequence == &sequence) { followed = {}; }
        for (std::size_t j = 0; j < deferred.batch.size(); ++j) {
            if (deferred.batch[j] == s) { deferred.dropped[j] = 1; }
        }
        remap_kv(s, 0, nullptr, false);
        sequence.position = 0;
        image_floors.lower(s, 0);
        sequence.context  = ngram.order != 0
                                ? NgramContext::sequence_start(ngram, config.eos_token_id)
                                : NgramContext{};
        sequence.media_columns.clear();
        sequence.media_rope.clear();
        sequence.rope_delta  = 0;
        sequence.drafter_follows = true;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i, [&](std::size_t r, const LayerPlan&, LayerState& state) {
                RankBinding bind(device, r);
                const cudaStream_t stream = ranks[r].stream;
                for (const auto& [data, bytes] : recurrent_regions(state)) {
                    // A recurrent state that is not backed is zeroed once it is (ensure_reach).
                    if (data != nullptr && backed(r, data, bytes)) {
                        CUDA_CHECK(cudaMemsetAsync(data, 0, bytes, stream));
                    }
                }
                // Shared rows are written in full before scoring. Clearing the owner
                // allocation here would also erase other sequences' live rows.
                if (!state.paged_index && state.pooled.p != nullptr) {
                    CUDA_CHECK(
                        cudaMemsetAsync(state.pooled.p, 0, state.pooled.prefix_bytes(), stream));
                }
            });
        }
        if (mtp) {
            RankBinding bind(device, model.head_rank());
            const cudaStream_t stream = ranks[model.head_rank()].stream;
            CUDA_CHECK(cudaMemsetAsync(sequence.mtp.pooled.p, 0, sequence.mtp.pooled.prefix_bytes(),
                                       stream));
            CUDA_CHECK(cudaMemsetAsync(sequence.mtp.tail.p, 0, sequence.mtp.tail.bytes, stream));
        }
        forget_streamed_kv(sequence);
        reach_stale = true;
    }

    // Whether the streamed layers' pools are shared by the sequences (kv_resident_shared).
    [[nodiscard]] bool shared_pool() const noexcept {
        return stream_slots != 0 && options.kv_resident_shared && sequences.size() > 1;
    }

    // A sequence's streamed layers: every block leaves their pools, and no rank's staging copy
    // stands for them, after a reset or a loaded image rewrote what their positions hold.
    void forget_streamed_kv(SequenceState& sequence) {
        if (stream_slots == 0) { return; }
        // Its pools' slots that are backed stay the ones its resolves take.
        std::int32_t limit = 0;
        if (growth_started && !shared_pool()) {
            auto& taken = pool_limits[sequence.slot];
            taken       = std::max(1, std::min(taken, pool_limit(reached[sequence.slot])));
            limit       = taken;
        }
        const auto forget = [&](LayerState& state, std::size_t rank) {
            if (state.map.table == nullptr) { return; }
            RankBinding bind(device, rank);
            ops::kv_stream_reset(state.map, ranks[rank].stream, limit);
            if (ranks[rank].kv_staged == &state) {
                ranks[rank].kv_staged = nullptr;
                ranks[rank].kv_staged_end = 0;
            }
        };
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i, [&](std::size_t r, const LayerPlan&, LayerState& state) {
                forget(state, r);
            });
        }
        if (mtp) { forget(sequence.mtp, model.head_rank()); }
    }

    // Moves the stack's first `tokens` columns from one rank to another, ordered after the
    // source's work. The source's next pass (the next prompt chunk, queued before the target gets
    // to this copy) rewrites the source's stack, so it waits until the copy has read it.
    void cross(std::size_t from, std::size_t to, std::int32_t tokens) {
        RankState& source = ranks[from];
        RankState& target = ranks[to];
        {
            RankBinding bind(device, from);
            CUDA_CHECK(cudaEventRecord(source.done, source.stream));
        }
        {
            RankBinding bind(device, to);
            CUDA_CHECK(cudaStreamWaitEvent(target.stream, source.done, 0));
            const std::size_t bytes =
                std::size_t(config.hc_count) * config.hidden_size * std::size_t(tokens) * 4;
            CUDA_CHECK(cudaMemcpyPeerAsync(target.stack, device.rank(to).device, source.stack,
                                           device.rank(from).device, bytes, target.stream));
            CUDA_CHECK(cudaEventRecord(target.copied, target.stream));
        }
        RankBinding bind(device, from);
        CUDA_CHECK(cudaStreamWaitEvent(source.stream, target.copied, 0));
    }

    // A pass's Vision work: the runs of consecutive embedding columns its tokens take (each run's
    // destination columns sit in the scatter plane at `offset`), and whether its one part rotates
    // at a media prompt's three-axis positions.
    struct MediaRun {
        std::int32_t source = 0, count = 0, offset = 0;
    };
    std::vector<MediaRun> media_runs;
    bool mrope = false;

    // Hints the table rows of `next`, the known tokens after the sequence's hashed ones, from a
    // copy of its hash context: forward() calls it once its own rows are read.
    void hint_next(const SequenceState& sequence, std::span<const std::int32_t> next) {
        if (next.empty() || !table || options.ngram_read.residency == NgramResidency::Ram ||
            options.ngram_read.io == NgramIo::Direct) { return; }
        NgramContext context = sequence.context;
        std::vector<std::uint64_t> rows(next.size() * config.ngram_heads());
        ngram_row_ids(ngram, next, config.eos_token_id, config.vocab_size, context, rows);
        table->prefetch_deferred(rows);
    }

    // The RoPE position of the sequence's position `at` on `axis`: within a media prompt the
    // prompt's own, past it the index plus the prompt's offset.
    [[nodiscard]] static std::int32_t rope_at(const SequenceState& sequence, std::size_t at,
                                              std::size_t axis) {
        const std::size_t prompt = sequence.media_rope.size() / 3;
        return at < prompt ? sequence.media_rope[axis * prompt + at]
                           : static_cast<std::int32_t>(at) + sequence.rope_delta;
    }

    // Stages a pass's inputs. With `read_rows` it also starts reading the tokens' n-gram rows into
    // the rows' staging (stage_rows uploads them); without, the rows' ids stay in row_ids.
    void stage_inputs(std::span<const Part> parts, std::span<const std::int32_t> tokens,
                      bool read_rows = true) {
        const auto t            = static_cast<std::int32_t>(tokens.size());
        const std::size_t c     = options.prefill_chunk;
        // Host side first: positions (sequence indices and RoPE positions), the n-gram rows of the
        // PLE layer's tokens, each part from its own sequence's position and n-gram context, and
        // where a media prompt's tokens take their embeddings and rotate.
        std::vector<std::int32_t> positions(tokens.size()), rope(tokens.size()), scatter;
        // LoopCD and LoRA lane of each column: its sequence's slot.
        std::vector<std::int32_t> lanes((contrasts() || options.directions) ? tokens.size() : 0);
        std::vector<std::int32_t> mrope_positions;
        std::size_t row_b       = 0;
        const std::size_t heads = config.ngram_heads();
        if (table) {
            row_ids.resize(tokens.size() * heads);
            row_b = options.ngram->layout.staged_row_bytes();
        }
        media_runs.clear();
        mrope = false;
        for (const Part& part : parts) {
            const SequenceState& sequence = *part.sequence;
            const auto first = positions.begin() + part.column;
            const auto start = static_cast<std::int32_t>(sequence.position + part.offset);
            std::iota(first, first + part.count, start);
            for (std::int32_t i = 0; i < part.count; ++i) {
                rope[std::size_t(part.column + i)] = start + i + sequence.rope_delta;
            }
            if (!lanes.empty()) {
                std::fill_n(lanes.begin() + part.column, part.count,
                            static_cast<std::int32_t>(sequence.slot));
            }
            if (table) {
                // A verification hashes from a copy, which commit() replaces by the context
                // advanced over the tokens it keeps. Each branch hashes from the origin's context,
                // which the sequence holds: the last branch advances it, the others a copy. A
                // pass's prompt part advances it first, and the origin takes it there.
                NgramContext branch_context;
                const bool opening = branch_capture != nullptr && &part == &parts.front();
                const bool copied  = branch_origin != nullptr && !opening && &part != &parts.back();
                if (copied) { branch_context = branch_origin->context; }
                NgramContext& context = copied      ? branch_context
                                        : verifying ? part.sequence->verify_context
                                                    : part.sequence->context;
                ngram_row_ids(ngram,
                              tokens.subspan(std::size_t(part.column), std::size_t(part.count)),
                              config.eos_token_id, config.vocab_size, context,
                              std::span(row_ids).subspan(std::size_t(part.column) * heads,
                                                         std::size_t(part.count) * heads));
                if (opening) { branch_capture->context = context; }
            }
            const std::size_t prompt = sequence.media_rope.size() / 3;
            if (prompt == 0 || sequence.position >= prompt) { continue; }
            if (parts.size() != 1) {
                throw std::logic_error("qwen4_exp: a media prompt prefills in a pass of its own");
            }
            mrope = true;
            mrope_positions.resize(3 * std::size_t(t));
            for (std::int32_t i = 0; i < t; ++i) {
                const std::size_t at = sequence.position + std::size_t(i);
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    mrope_positions[axis * std::size_t(t) + std::size_t(i)] =
                        rope_at(sequence, at, axis);
                }
                const std::int32_t column = at < prompt ? sequence.media_columns[at] : -1;
                if (column < 0) { continue; }
                if (!media_runs.empty() &&
                    media_runs.back().source + media_runs.back().count == column) {
                    ++media_runs.back().count;
                } else {
                    media_runs.push_back({.source = column,
                                          .count  = 1,
                                          .offset = static_cast<std::int32_t>(scatter.size())});
                }
                scatter.push_back(i);
            }
        }
        if (table) {
            // Rows a failed pass left reading go nowhere now.
            try {
                table->wait();
            } catch (...) {}
        }
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            // The turn's buffer is rewritten only once its previous uploads have left it.
            rank.turn            = (rank.turn + 1) % rank.inputs.size();
            StagedInputs& inputs = rank.inputs[rank.turn];
            CUDA_CHECK(ninfer::wait_for_event(inputs.read));
            auto* base        = static_cast<std::byte*>(inputs.host->data());
            const auto upload = [&](void* target, std::size_t at,
                                    const std::vector<std::int32_t>& values) {
                std::memcpy(base + at, values.data(), values.size() * 4);
                CUDA_CHECK(cudaMemcpyAsync(target, base + at, values.size() * 4,
                                           cudaMemcpyHostToDevice, rank.stream));
            };
            std::memcpy(base, tokens.data(), tokens.size() * 4);
            CUDA_CHECK(cudaMemcpyAsync(rank.ids, base, tokens.size() * 4, cudaMemcpyHostToDevice,
                                       rank.stream));
            upload(rank.positions, 4 * c, positions);
            upload(rank.rope, 8 * c, rope);
            if (!scatter.empty() && (rank.rank == 0 || tensor())) {
                upload(rank.scatter, 12 * c, scatter);
            }
            if (mrope) { upload(rank.mrope, 16 * c, mrope_positions); }
            if (rank.lanes != nullptr) { upload(rank.lanes, 28 * c, lanes); }
            if (read_rows && rank.projected != nullptr) {
                CUDA_CHECK(cudaEventRecord(rank.rows_fork, rank.stream));
            } else if (table && read_rows && rank.rank == rows_rank) {
                // The rows are read while the layers before the PLE layer run; stage_rows()
                // uploads them and marks the turn's buffer free.
                table->submit(row_ids, staged_rows(rank, row_ids.size() * row_b));
                rows_waited = false;
            }
            if (!ple_on(rank.rank) || !read_rows) {
                CUDA_CHECK(cudaEventRecord(inputs.read, rank.stream));
            }
        }
    }

    // The n-gram rows' place in a rank's staging buffer.
    std::span<std::uint8_t> staged_rows(RankState& rank, std::size_t bytes) const {
        auto* base = static_cast<std::byte*>(rank.inputs[rank.turn].host->data());
        return {reinterpret_cast<std::uint8_t*>(
                    base + round_up(kStagedWords * 4 * std::uint64_t(options.prefill_chunk))),
                bytes};
    }

    // Before a segment that starts with its rank's first PLE layer: the rows stage_inputs() started
    // reading, uploaded to the rank once read. The pass's first upload waits for the read between
    // a pair of stall events.
    void stage_rows(RankState& rank) {
        const std::size_t bytes = row_ids.size() * options.ngram->layout.staged_row_bytes();
        RankState& reader       = ranks[rows_rank];
        await_rows(reader);
        std::span<std::uint8_t> rows = staged_rows(reader, bytes);
        if (&rank != &reader) {
            const auto own = staged_rows(rank, bytes);
            std::memcpy(own.data(), rows.data(), bytes);
            rows = own;
        }
        const cudaStream_t s = rank.projected != nullptr ? rank.side.stream : rank.stream;
        CUDA_CHECK(cudaMemcpyAsync(rank.rows, rows.data(), bytes, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaEventRecord(rank.inputs[rank.turn].read, s));
    }

    // Whether a pass of `t` tokens projects its n-gram rows beside the layers before the PLE layer
    // (project_rows): a decode step, a verification or a batch of up to kVectorTokens tokens.
    [[nodiscard]] bool rows_aside(std::int32_t t) const { return table && t <= kVectorTokens; }

    // stage_rows() and the projections of rank.projected, the PLE layer that the rows arrive for,
    // on the rank's side stream after the pass's other uploads; the rank's stream then waits for
    // them. A pass's few rows are read here, with the layers before already launched.
    void project_rows(std::span<const Part> parts, RankState& rank) {
        RankState& reader = ranks[rows_rank];
        if (&rank == &reader) {
            table->submit(
                row_ids,
                staged_rows(reader, row_ids.size() * options.ngram->layout.staged_row_bytes()));
            rows_waited = table->in_memory();
            if (rows_waited) { table->wait(); }
        }
        const cudaStream_t s = rank.side.stream;
        CUDA_CHECK(cudaStreamWaitEvent(s, rank.rows_fork));
        stage_rows(rank);
        for (const Part& part : parts) {
            const PleInputs in = ple_inputs(rank, part, true);
            ple_projections(*rank.projected->ple, rank, part, in, *rank.rows_workspace, s);
        }
        CUDA_CHECK(cudaEventRecord(rank.rows_join, s));
        CUDA_CHECK(cudaStreamWaitEvent(rank.stream, rank.rows_join));
    }

    // The n-gram embedding of a part's tokens and its key and value projections, in the planes of
    // project_rows() with `aside`, else in the generic ones.
    struct PleInputs {
        Tensor embedding, key, value;
    };

    [[nodiscard]] PleInputs ple_inputs(RankState& rank, const Part& part, bool aside) const {
        const auto h     = static_cast<std::int32_t>(config.hidden_size);
        const auto width = static_cast<std::int32_t>(config.hc_count) * h;
        const auto embed = static_cast<std::int32_t>(config.ple_embed_dim);
        if (!aside) {
            return {Tensor(rank.a, DType::BF16, {embed, part.count}),
                    Tensor(rank.g, DType::BF16, {width, part.count}),
                    Tensor(rank.b, DType::BF16, {h, part.count})};
        }
        return {
            Tensor(columns(rank.ple_embedding, embed, part.column, 2), DType::BF16,
                   {embed, part.count}),
            Tensor(columns(rank.ple_key, width, part.column, 2), DType::BF16, {width, part.count}),
            Tensor(columns(rank.ple_value, h, part.column, 2), DType::BF16, {h, part.count})};
    }

    void ple_projections(const PlePlan& p, const RankState& rank, const Part& part, PleInputs in,
                         WorkspaceArena& workspace, cudaStream_t s) {
        const auto heads = static_cast<std::int32_t>(config.ngram_heads());
        const auto row_b = static_cast<std::int32_t>(options.ngram->layout.staged_row_bytes());
        const Tensor rows(columns(rank.rows, row_b * heads, part.column, 1), DType::U8,
                          {row_b, heads * part.count});
        ops::ngram_embed_rows(rows, options.ngram->format, heads, in.embedding, s);
        const ProjectionInto both[] = {{&p.key, &in.key}, {&p.value, &in.value}};
        project_together(both, in.embedding, workspace, s);
    }

    // Waits for the rows being read, unless already waited for, between a pair of stall events on
    // the reading rank's stream.
    void await_rows(RankState& reader) {
        if (rows_waited) { return; }
        StallEvents& events = stall_events[stall_next];
        stall_next          = (stall_next + 1) % stall_events.size();
        if (events.wanted == nullptr) {
            CUDA_CHECK(cudaEventCreate(&events.wanted));
            CUDA_CHECK(cudaEventCreate(&events.ready));
        }
        measure_stall(events, true);
        CUDA_CHECK(cudaEventRecord(events.wanted, reader.stream));
        table->wait();
        rows_waited = true;
        CUDA_CHECK(cudaEventRecord(events.ready, reader.stream));
        events.pending = true;
    }

    // Adds a finished wait to the stall counters; `block` waits for it to finish.
    void measure_stall(StallEvents& events, bool block) {
        if (!events.pending) { return; }
        if (block) {
            CUDA_CHECK(ninfer::wait_for_event(events.ready));
        } else {
            const cudaError_t status = cudaEventQuery(events.ready);
            if (status == cudaErrorNotReady) { return; }
            CUDA_CHECK(status);
        }
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, events.wanted, events.ready));
        events.pending = false;
        // An upload queued behind unfinished layers completes right after them; anything beyond
        // a few microseconds is time the stream waited for the read.
        if (ms > 0.002F) {
            ++stalls;
            stall_seconds += double(ms) * 1e-3;
        }
    }

    NgramTableStats ngram_stats() {
        if (!table) { return {}; }
        RankBinding bind(device, rows_rank);
        for (StallEvents& events : stall_events) { measure_stall(events, false); }
        NgramTableStats out = table->counters();
        out.stalls          = stalls;
        out.stall_seconds   = stall_seconds;
        return out;
    }

    // The part's columns of a BF16 [rows, *] plane.
    static void* columns(void* plane, std::int32_t rows, std::int32_t column, std::size_t bytes) {
        return static_cast<std::byte*>(plane) + std::size_t(rows) * std::size_t(column) * bytes;
    }

    // The columns from the parts' first to the end of their last: what a mixer's steps over every
    // column of the call take (a tensor-parallel prompt piece is a part of its own).
    [[nodiscard]] static ColumnRun covered(std::span<const Part> parts) {
        std::int32_t first = parts.front().column, end = first;
        for (const Part& part : parts) {
            first = std::min(first, part.column);
            end   = std::max(end, part.column + part.count);
        }
        return {.column = first, .count = end - first};
    }

    // Columns that one call of a mixer projection takes: consecutive parts of up to kVectorTokens
    // tokens together, kVectorTokens columns at most and every part whole, a wider part alone. A
    // GGUF projection's vector products give a column the same bits at any width up to
    // kVectorTokens, so each part gets what a call of its own gives it, and a batch of decode steps
    // reads the weights once instead of once a sequence; `together` false (a projection of another
    // format) keeps a call per part.
    [[nodiscard]] static std::vector<ColumnRun> projection_groups(std::span<const Part> parts,
                                                                  bool together,
                                                                  std::int32_t wide = 0) {
        std::vector<ColumnRun> groups;
        // More than kVectorTokens decode tokens in a row take calls of up to `wide` columns.
        if (together && wide > kVectorTokens && parts.size() > std::size_t(kVectorTokens)) {
            bool row = true;
            for (std::size_t k = 0; k < parts.size() && row; ++k) {
                row = parts[k].count == 1 &&
                      parts[k].column == parts.front().column + static_cast<std::int32_t>(k);
            }
            if (row) {
                const auto count = static_cast<std::int32_t>(parts.size());
                for (std::int32_t first = 0; first < count; first += wide) {
                    groups.push_back({.column = parts.front().column + first,
                                      .count  = std::min(wide, count - first)});
                }
                return groups;
            }
        }
        for (const Part& part : parts) {
            if (together && !groups.empty()) {
                ColumnRun& last = groups.back();
                if (last.column + last.count == part.column &&
                    last.count + part.count <= kVectorTokens) {
                    last.count += part.count;
                    continue;
                }
            }
            groups.push_back({.column = part.column, .count = part.count});
        }
        return groups;
    }

    [[nodiscard]] static bool gguf_only(const Projection& p) { return gguf_projection(p); }

    // In an exact wide verification (ops::detail::GgufColumnsAlone), `groups` with each run wider
    // than kVectorTokens cut into runs of `step` columns, which keep a decode step's bits.
    [[nodiscard]] static std::vector<ColumnRun> exact_runs(std::vector<ColumnRun> groups,
                                                           std::int32_t step) {
        if (!ops::detail::gguf_columns_alone()) { return groups; }
        std::vector<ColumnRun> out;
        for (const ColumnRun& group : groups) {
            if (group.count <= kVectorTokens) {
                out.push_back(group);
                continue;
            }
            for (std::int32_t c = 0; c < group.count; c += step) {
                out.push_back({.column = group.column + c, .count = std::min(step, group.count - c)});
            }
        }
        return out;
    }

    // The parts' columns of `out` (output_type [p.rows, *]) <- p's projection of those of `x` (BF16
    // [p.k, *]), a call per group of projection_groups.
    static void project_columns(const Projection& p, void* x, void* out,
                                std::span<const Part> parts, WorkspaceArena& ws, cudaStream_t s,
                                DType output_type = DType::BF16) {
        for (const ColumnRun& group :
             projection_groups(parts, columns_together(p), wide_columns(p))) {
            const Tensor in(columns(x, p.k, group.column, 2), DType::BF16, {p.k, group.count});
            Tensor o(columns(out, p.rows, group.column, dtype_size(output_type)), output_type,
                     {p.rows, group.count});
            project(p, in, o, ws, s);
        }
    }

    // Several projections of one input x (BF16 [k, *]) into their planes, over the parts'
    // columns: the GGUF projections share each column group's q8_1 activation (project_together);
    // the operands of the others take one linear_together a part, which runs the BF16 ones that a
    // call of their own runs as a GEMV (a Gated DeltaNet layer's a and b) in one launch, and so the
    // Q8 ones of the rows and tile routes (a rank's shares of q, k, v and z).
    struct ColumnsInto {
        const Projection* projection = nullptr;
        void* out                    = nullptr;
        DType dtype                  = DType::BF16;
    };
    static void project_columns(std::initializer_list<ColumnsInto> list, void* x,
                                std::span<const Part> parts, WorkspaceArena& ws, cudaStream_t s) {
        std::vector<const ColumnsInto*> gguf;
        std::vector<const ColumnsInto*> others;
        gguf.reserve(list.size());
        others.reserve(list.size());
        for (const ColumnsInto& into : list) {
            (gguf_only(*into.projection) ? gguf : others).push_back(&into);
        }
        if (!others.empty()) {
            const std::int32_t k = others.front()->projection->k;
            std::vector<Tensor> outs;
            std::vector<ops::LinearInto> into;
            outs.reserve(others.size());
            const bool together =
                std::all_of(others.begin(), others.end(), [](const ColumnsInto* c) {
                    return columns_together(*c->projection);
                });
            std::int32_t alone = kVectorTokens;
            for (const ColumnsInto* c : others) {
                alone = std::min(alone, alone_columns(*c->projection));
            }
            for (const ColumnRun& group :
                 exact_runs(projection_groups(parts, together, kWideColumnsPlain), alone)) {
                const Tensor in(columns(x, k, group.column, 2), DType::BF16, {k, group.count});
                outs.clear();
                into.clear();
                for (const ColumnsInto* c : others) {
                    if (c->projection->k != k) {
                        throw std::invalid_argument("projections of one input read its width");
                    }
                    const std::int32_t rows = c->projection->rows;
                    outs.push_back(Tensor(columns(c->out, rows, group.column, dtype_size(c->dtype)),
                                          c->dtype, {rows, group.count}));
                }
                for (std::size_t i = 0; i < outs.size(); ++i) {
                    for (const auto& piece : others[i]->projection->pieces) {
                        into.push_back({.weight = &piece.weight.weight,
                                        .out    = &outs[i],
                                        .policy = piece.weight.policy,
                                        .row    = piece.row});
                    }
                }
                ops::linear_together(in, into, ws, s);
            }
        }
        if (gguf.empty()) { return; }
        const std::int32_t k = gguf.front()->projection->k;
        std::vector<Tensor> outs;
        std::vector<ProjectionInto> into;
        outs.reserve(gguf.size());
        into.reserve(gguf.size());
        for (const ColumnRun& group : projection_groups(parts, true, kWideColumnsGguf)) {
            const Tensor in(columns(x, k, group.column, 2), DType::BF16, {k, group.count});
            outs.clear();
            into.clear();
            for (const ColumnsInto* c : gguf) {
                const std::int32_t rows = c->projection->rows;
                outs.push_back(Tensor(columns(c->out, rows, group.column, dtype_size(c->dtype)),
                                      c->dtype, {rows, group.count}));
            }
            for (std::size_t i = 0; i < outs.size(); ++i) {
                into.push_back({gguf[i]->projection, &outs[i]});
            }
            project_together(into, in, ws, s);
        }
    }

    // A mixer's output into the columns of rank.y (BF16), or under tensor parallelism of the rank's
    // FP32 `partial` [hidden, *] of the exchange.
    [[nodiscard]] Tensor mixer_output(RankState& rank, const ColumnRun& run, float* partial) const {
        const auto h = static_cast<std::int32_t>(config.hidden_size);
        if (partial != nullptr) {
            return Tensor(partial + std::size_t(h) * std::size_t(run.column), DType::FP32,
                          {h, run.count});
        }
        return Tensor(columns(rank.y, h, run.column, 2), DType::BF16, {h, run.count});
    }

    // Where a Gated DeltaNet layer keeps a pass's `t` columns in a rank's planes; a part's columns
    // are its own columns of every plane. The heads are the plan's.
    struct GdnPlanes {
        void* qkv   = nullptr;
        void* z     = nullptr;
        void* a     = nullptr;
        void* b     = nullptr;
        void* q     = nullptr;
        void* k     = nullptr;
        void* v     = nullptr;
        void* o     = nullptr;
        void* gated = nullptr;
        float* gate = nullptr;
        float* beta = nullptr;
    };

    [[nodiscard]] GdnPlanes gdn_planes(const GdnPlan& g, const RankState& rank,
                                       std::int32_t t) const {
        const auto kd = g.key_heads * static_cast<std::int32_t>(config.linear_key_head_dim);
        const std::uint64_t nv = std::uint64_t(g.value_heads);
        auto* c = static_cast<std::byte*>(rank.c);
        auto* d = static_cast<std::byte*>(rank.d);
        auto* f = static_cast<std::byte*>(rank.g);
        return {.qkv   = rank.a,
                .z     = rank.b,
                .a     = c,
                .b     = c + round_up(nv * std::uint64_t(t) * 2),
                .q     = d,
                .k     = d + round_up(std::uint64_t(kd) * std::uint64_t(t) * 2),
                .v     = rank.e,
                .o     = rank.f,
                .gated = rank.a,
                .gate  = reinterpret_cast<float*>(f),
                .beta  = reinterpret_cast<float*>(f + round_up(nv * std::uint64_t(t) * 4))};
    }

    // A Gated DeltaNet layer runs in three steps over a pass of `t` columns, `parts` holding them:
    // gdn_project, its projections and gates over every column (projection_groups); gdn_part, the
    // convolution and recurrence of one part, which read and advance its sequence's state; and
    // gdn_output, the gated norm and the output projection over every column.
    // With a loop visit's updates `loop`, the q/k/v plane and z take theirs after the
    // projections, and the gates read a and b with theirs (ops::lowrank_gdn_gating).
    // `records` is a verification's q/k/v plane in its records (qkv_records), else null.
    void gdn_project(const GdnPlan& g, RankState& rank, std::span<const Part> parts, std::int32_t t,
                     const VisitPlan* loop = nullptr, void* records = nullptr) {
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        GdnPlanes p          = gdn_planes(g, rank, t);
        if (records != nullptr) { p.qkv = records; }
        if (side_convolution(g, parts, t, loop)) {
            // a and b on the side stream, then (gdn_part) the convolution and the recurrence
            // there behind q/k/v, while z projects on this stream.
            CUDA_CHECK(cudaEventRecord(rank.side.fork, s));
            CUDA_CHECK(cudaStreamWaitEvent(rank.side.stream, rank.side.fork));
            project_columns({{&g.a, p.a}, {&g.b, p.b}}, rank.mixed, parts, ws, rank.side.stream);
            project_columns({{&g.qkv, p.qkv}}, rank.mixed, parts, ws, s);
            CUDA_CHECK(cudaEventRecord(rank.side.fork, s));
            project_columns({{&g.z, p.z}}, rank.mixed, parts, ws, s);
            rank.side_convolution = true;
        } else if (side_gate_inputs(g, t)) {
            // a and b, one BF16 GEMV launch without workspace, on the side stream while q/k/v and
            // z project on this one.
            CUDA_CHECK(cudaEventRecord(rank.side.fork, s));
            CUDA_CHECK(cudaStreamWaitEvent(rank.side.stream, rank.side.fork));
            project_columns({{&g.a, p.a}, {&g.b, p.b}}, rank.mixed, parts, ws, rank.side.stream);
            CUDA_CHECK(cudaEventRecord(rank.side.join, rank.side.stream));
            project_columns({{&g.qkv, p.qkv}, {&g.z, p.z}}, rank.mixed, parts, ws, s);
            CUDA_CHECK(cudaStreamWaitEvent(s, rank.side.join));
        } else {
            project_columns({{&g.qkv, p.qkv}, {&g.z, p.z}, {&g.a, p.a}, {&g.b, p.b}}, rank.mixed,
                            parts, ws, s);
        }
        const auto nv        = g.value_heads;
        const ColumnRun span = covered(parts);
        const std::size_t at = std::size_t(nv) * std::size_t(span.column);
        const Tensor ga(columns(p.a, nv, span.column, 2), DType::BF16, {nv, span.count}),
            gb(columns(p.b, nv, span.column, 2), DType::BF16, {nv, span.count});
        Tensor gate(p.gate + at, DType::FP32, {nv, span.count}),
            beta(p.beta + at, DType::FP32, {nv, span.count});
        const std::array<const LoraPlan*, 4> updates{
            loop ? loop->update(LoopLoraRole::GdnQkv) : nullptr,
            loop ? loop->update(LoopLoraRole::GdnZ) : nullptr,
            loop ? loop->update(LoopLoraRole::GdnA) : nullptr,
            loop ? loop->update(LoopLoraRole::GdnB) : nullptr};
        if (std::all_of(updates.begin(), updates.end(), [](const LoraPlan* u) { return !u; })) {
            // Without a loop update of the gate inputs the gates join each part's convolution
            // (gdn_part).
            if (!gates_in_convolution(loop)) {
                ops::gdn_gating(ga, gb, g.a_log, g.dt_bias, gate, beta, s, config.gdn_a_is_log);
            }
            return;
        }
        if (!config.gdn_a_is_log) {
            throw std::invalid_argument("qwen4_exp: a loop adapter's GDN gates take A_log");
        }
        const auto h = static_cast<std::int32_t>(config.hidden_size);
        auto scope   = ws.scope();
        const Tensor x(columns(rank.mixed, h, span.column, 2), DType::BF16, {h, span.count});
        std::array<std::int32_t, 4> offsets{};
        const Tensor u = project_updates(updates, x, ws, s, offsets);
        Tensor qkv(columns(p.qkv, g.qkv.rows, span.column, 2), DType::BF16,
                   {g.qkv.rows, span.count});
        Tensor z(columns(p.z, g.z.rows, span.column, 2), DType::BF16, {g.z.rows, span.count});
        std::vector<ops::LowRankExpansion> list;
        Tensor* const outs[2] = {&qkv, &z};
        for (std::size_t i = 0; i < 2; ++i) {
            if (updates[i] == nullptr) { continue; }
            list.push_back({.rank_offset = offsets[i],
                            .up          = updates[i]->up,
                            .gate        = updates[i]->gate,
                            .destination = outs[i]});
        }
        if (!list.empty()) { expand_updates(u, list, s); }
        const auto control = [&](std::size_t i) {
            return updates[i] != nullptr ? ops::LowRankControl{.rank_offset = offsets[i],
                                                               .up          = updates[i]->up,
                                                               .gate        = updates[i]->gate}
                                         : ops::LowRankControl{};
        };
        ops::lowrank_gdn_gating(ga, gb, u, control(2), control(3), g.a_log, g.dt_bias, gate, beta,
                                s);
    }

    // Whether one sequence's decode column or verification runs its convolution and recurrence on
    // the side stream beside the z projection (neither takes workspace there): Q8 or BF16
    // projections of one piece each. Qwen4-35B-A3B on an RTX 5090: 1.0% a token.
    [[nodiscard]] bool side_convolution(const GdnPlan& g, std::span<const Part> parts,
                                        std::int32_t t, const VisitPlan* loop) const {
        return side_chains() && (t == 1 || verifying) && parts.size() == 1 &&
               branch_capture == nullptr && side_gate_inputs(g, t) && gates_in_convolution(loop) &&
               !gguf_only(g.qkv) && !gguf_only(g.z) && g.qkv.pieces.size() == 1 &&
               g.z.pieces.size() == 1;
    }

    // Whether the graphs that wait on the device for the native host experts' supervisor take
    // neither side chains nor dependent launches: with them the supervisor's expert
    // copies never finished beside the waiting graph (Qwen4-35B-A3B, RTX 5070 Ti, Linux).
    [[nodiscard]] bool plain_graphs() const noexcept { return hybrid != nullptr; }

    // Whether a layer's independent chains run beside each other on the side stream: without
    // tensor parallelism, on the tiers where they measured faster (Qwen4-35B-A3B with Q8
    // projections, a token at one column: 3.5% on an RTX 5090, 2.2% on an RTX A6000). Turing and
    // Volta cards, where they were not measured, run them in stream order, and so do native host
    // experts (plain_graphs).
    [[nodiscard]] bool side_chains() const {
        if (tensor() || plain_graphs()) { return false; }
        const ops::DeviceTier tier = ops::current_device_tier();
        return tier == ops::DeviceTier::Ampere || tier == ops::DeviceTier::Blackwell;
    }

    // Whether a pass's gate inputs a and b project on the side stream: BF16 matrices of one piece
    // each, which linear_together runs as one GEMV launch without workspace up to 16 columns.
    static bool side_gate_inputs(const GdnPlan& g, std::int32_t t) {
        const auto bf16 = [](const Projection& p) {
            return p.pieces.size() == 1 && p.pieces.front().weight.weight.qtype == QType::BF16 &&
                   p.k % 8 == 0;
        };
        return t <= kVectorTokens && bf16(g.a) && bf16(g.b);
    }

    // Whether a pass's plain gates (no loop update of q/k/v, z, a or b) are computed by each part's
    // convolution launch rather than by gdn_gating over every column.
    static bool gates_in_convolution(const VisitPlan* loop) {
        if (loop == nullptr) { return true; }
        for (const LoopLoraRole role :
             {LoopLoraRole::GdnQkv, LoopLoraRole::GdnZ, LoopLoraRole::GdnA, LoopLoraRole::GdnB}) {
            if (loop->update(role) != nullptr) { return false; }
        }
        return true;
    }

    // A loop visit's update of a mixer's output projection: of its input `x` (BF16 [K, count]
    // contiguous) into `y`, the projection's output over the same columns.
    static void add_output_update(const LoraPlan* update, const Tensor& x, Tensor& y,
                                  WorkspaceArena& ws, cudaStream_t s) {
        if (update == nullptr) { return; }
        auto scope = ws.scope();
        std::array<std::int32_t, 1> offset{};
        const Tensor u = project_updates(std::span(&update, 1), x, ws, s, offset);
        ops::lowrank_expand_add(u, 0, update->up, update->gate, y, s);
    }

    // A verification's records of Gated DeltaNet layer `index` as the pass's q/k/v plane, so that
    // the projection writes them in place: a verification's columns lie in the records as in the
    // pass. Null for any other pass.
    [[nodiscard]] void* qkv_records(std::size_t index, const RankState& rank) const {
        if (!verifying) { return nullptr; }
        return rank.records->columns(static_cast<std::int32_t>(gdn_local[index]), 0, 1).conv.data;
    }

    void gdn_part(const LayerPlan& plan, std::size_t index, LayerState& state, RankState& rank,
                  const Part& part, std::int32_t t, bool recurrence = true) {
        const GdnPlan& g     = *plan.gdn;
        WorkspaceArena& ws   = *rank.workspace;
        const bool aside     = std::exchange(rank.side_convolution, false);
        const cudaStream_t s = aside ? rank.side.stream : rank.stream;
        if (aside) { CUDA_CHECK(cudaStreamWaitEvent(s, rank.side.fork)); }
        const GdnPlanes p    = gdn_planes(g, rank, t);
        const auto n         = part.count;
        const auto column    = part.column;
        const auto nk        = g.key_heads;
        const auto nv        = g.value_heads;
        const auto kd = nk * static_cast<std::int32_t>(config.linear_key_head_dim);
        const auto vd = nv * static_cast<std::int32_t>(config.linear_value_head_dim);
        const auto dh = static_cast<std::int32_t>(config.linear_value_head_dim);
        Tensor qkv(columns(p.qkv, g.qkv.rows, column, 2), DType::BF16, {g.qkv.rows, n});
        // A verification records its raw projection (qkv_records, where it was written), the
        // transitions and the gates for the fold that commits a prefix, and leaves the sequence's
        // states as they were.
        std::optional<GdnReplayRecordLayer> record;
        if (verifying) {
            record = rank.records->columns(static_cast<std::int32_t>(gdn_local[index]), column, n);
            qkv    = Tensor(record->conv.data, DType::BF16, {g.qkv.rows, n});
        }
        // Convolution of the projections' q/k/v planes into the part's columns of its own planes.
        Tensor q(columns(p.q, kd, column, 2), DType::BF16, {kd, n});
        Tensor k(columns(p.k, kd, column, 2), DType::BF16, {kd, n});
        Tensor v(columns(p.v, vd, column, 2), DType::BF16, {vd, n});
        const auto window = static_cast<std::int32_t>(config.linear_conv_kernel_dim - 1);
        Tensor conv_state(state.conv.data, DType::BF16, {g.qkv.rows, window});
        Tensor conv_next =
            record ? Tensor(rank.conv_scratch.p, DType::BF16, {g.qkv.rows, window}) : conv_state;
        Tensor gate(p.gate + std::size_t(nv) * std::size_t(column), DType::FP32, {nv, n});
        Tensor beta(p.beta + std::size_t(nv) * std::size_t(column), DType::FP32, {nv, n});
        if (gates_in_convolution(plan.loop ? &*plan.loop : nullptr)) {
            const Tensor ga(columns(p.a, nv, column, 2), DType::BF16, {nv, n}),
                gb(columns(p.b, nv, column, 2), DType::BF16, {nv, n});
            const ops::GdnGatingOperands gating{.a        = &ga,
                                                .b        = &gb,
                                                .A_log    = &g.a_log,
                                                .dt_bias  = &g.dt_bias,
                                                .g        = &gate,
                                                .beta     = &beta,
                                                .a_is_log = config.gdn_a_is_log};
            ops::causal_conv1d_silu_split(qkv, g.convolution, conv_state, conv_next, q, k, v, s,
                                          &gating);
        } else {
            ops::causal_conv1d_silu_split(qkv, g.convolution, conv_state, conv_next, q, k, v, s);
        }
        Tensor q3(q.data, DType::BF16, {dh, nk, n}), k3(k.data, DType::BF16, {dh, nk, n});
        Tensor v3(v.data, DType::BF16, {dh, nv, n});
        Tensor o(columns(p.o, vd, column, 2), DType::BF16, {dh, nv, n});
        const float scale = 1.0F / std::sqrt(float(dh));
        if (record) {
            const Tensor states = rank.gdn->layer_view(gdn_local[index]).recurrent;
            const Tensor slot(static_cast<std::int32_t*>(rank.slot_ids.p) + part.sequence->slot,
                              DType::I32, {1});
            Tensor o4 = o.view({dh, nv, n, 1});
            ops::gated_delta_net_replay_record(q3.view({dh, nk, n, 1}), k3.view({dh, nk, n, 1}),
                                               v3.view({dh, nv, n, 1}), gate.view({nv, n, 1}),
                                               beta.view({nv, n, 1}), scale, states, Tensor{}, slot,
                                               record->key, record->value, record->gate, o4, s);
        } else if (recurrence) {
            Tensor ssm(state.ssm.data, state.ssm.dtype, {dh, dh, nv});
            auto scope = ws.scope();
            step_columns(n, [&](std::int32_t c, std::int32_t m) {
                Tensor to = o.slice(2, c, m);
                ops::gated_delta_net(q3.slice(2, c, m), k3.slice(2, c, m), v3.slice(2, c, m),
                                     gate.slice(1, c, m), beta.slice(1, c, m), scale, true, ws, ssm,
                                     to, s);
            });
        }
        if (aside) {
            CUDA_CHECK(cudaEventRecord(rank.side.join, s));
            CUDA_CHECK(cudaStreamWaitEvent(rank.stream, rank.side.join));
        }
    }

    void gdn_output(const GdnPlan& g, RankState& rank, std::span<const Part> parts, std::int32_t t,
                    float* partial, const VisitPlan* loop = nullptr) {
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const GdnPlanes p    = gdn_planes(g, rank, t);
        const auto nv        = g.value_heads;
        const auto dh = static_cast<std::int32_t>(config.linear_value_head_dim);
        const auto vd = nv * dh;
        const ColumnRun span = covered(parts);
        const Tensor rows_o(columns(p.o, vd, span.column, 2), DType::BF16, {dh, nv * span.count});
        const Tensor rows_z(columns(p.z, vd, span.column, 2), DType::BF16, {dh, nv * span.count});
        Tensor gated_rows(columns(p.gated, vd, span.column, 2), DType::BF16,
                          {dh, nv * span.count});
        ops::gated_rmsnorm(rows_o, g.norm, rows_z,
                           config.gdn_gate_silu ? ops::GateActivation::Silu
                                                : ops::GateActivation::Sigmoid,
                           config.rms_norm_eps, gated_rows, s);
        for (const ColumnRun& group :
             projection_groups(parts, columns_together(g.output), wide_columns(g.output))) {
            const Tensor gated(columns(p.gated, vd, group.column, 2), DType::BF16,
                               {vd, group.count});
            Tensor y = mixer_output(rank, group, partial);
            project(g.output, gated, y, ws, s);
        }
        if (const LoraPlan* update = loop ? loop->update(LoopLoraRole::GdnOutput) : nullptr) {
            const Tensor gated(columns(p.gated, vd, span.column, 2), DType::BF16, {vd, span.count});
            Tensor y = mixer_output(rank, span, partial);
            add_output_update(update, gated, y, ws, s);
        }
    }

    // Whether a layer's recurrences of these parts run as one launch: a decode token each in
    // consecutive columns, every sequence's state its own slot of the rank's pool.
    template <typename StateOf>
    [[nodiscard]] bool recurrences_together(const LayerPlan& plan, std::size_t index,
                                            RankState& rank, std::span<const Part> parts,
                                            const StateOf& state_of) const {
        if (!plan.gdn || verifying || branch_capture != nullptr ||
            parts.size() < 2 || parts.size() > 64 || pass_slots.size() < parts.size()) {
            return false;
        }
        const Tensor pool = rank.gdn->layer_view(gdn_local[index]).recurrent;
        const std::size_t stride = pool.bytes() / std::size_t(pool.ne[3]);
        for (std::size_t k = 0; k < parts.size(); ++k) {
            const Part& part = parts[k];
            if (part.count != 1 || part.column != parts.front().column + std::int32_t(k) ||
                state_of(part).ssm.data !=
                    static_cast<std::byte*>(pool.data) + part.sequence->slot * stride) {
                return false;
            }
        }
        return true;
    }

    // Whether those parts' convolutions run as one launch too (recurrences_together holds): every
    // sequence's window its own slot of the rank's pool, a BF16 kernel.
    template <typename StateOf>
    [[nodiscard]] bool convolutions_together(const LayerPlan& plan, std::size_t index,
                                             RankState& rank, std::span<const Part> parts,
                                             const StateOf& state_of) const {
        if (plan.gdn->convolution.dtype != DType::BF16) { return false; }
        const Tensor pool = rank.gdn->layer_view(gdn_local[index]).conv;
        if (pool.dtype != DType::BF16 || pool.ne[0] != plan.gdn->qkv.rows ||
            pool.ne[1] != static_cast<std::int32_t>(config.linear_conv_kernel_dim - 1)) {
            return false;
        }
        const std::size_t stride = pool.bytes() / std::size_t(pool.ne[2]);
        return std::all_of(parts.begin(), parts.end(), [&](const Part& part) {
            return state_of(part).conv.data ==
                   static_cast<std::byte*>(pool.data) + part.sequence->slot * stride;
        });
    }

    // The pass's slot of each column on the device, staged once a pass.
    void stage_part_slots(RankState& rank) {
        if (rank.part_slots_staged) { return; }
        CUDA_CHECK(cudaMemcpyAsync(rank.part_slots.p, pass_slots.data(), pass_slots.size() * 4,
                                   cudaMemcpyHostToDevice, rank.stream));
        rank.part_slots_staged = true;
    }

    // The convolutions (and plain gates) of a decode step's parts in one launch, each on its
    // sequence's slot; a row's values are those of gdn_part's call.
    void gdn_convolutions(const LayerPlan& plan, std::size_t index, RankState& rank,
                          std::span<const Part> parts, std::int32_t t) {
        const GdnPlan& g     = *plan.gdn;
        const cudaStream_t s = rank.stream;
        const GdnPlanes p    = gdn_planes(g, rank, t);
        const auto b         = static_cast<std::int32_t>(parts.size());
        const auto column    = parts.front().column;
        const auto nk        = g.key_heads;
        const auto nv        = g.value_heads;
        const auto kd = nk * static_cast<std::int32_t>(config.linear_key_head_dim);
        const auto vd = nv * static_cast<std::int32_t>(config.linear_value_head_dim);
        stage_part_slots(rank);
        const Tensor qkv(columns(p.qkv, g.qkv.rows, column, 2), DType::BF16, {g.qkv.rows, b});
        Tensor q(columns(p.q, kd, column, 2), DType::BF16, {kd, b});
        Tensor k(columns(p.k, kd, column, 2), DType::BF16, {kd, b});
        Tensor v(columns(p.v, vd, column, 2), DType::BF16, {vd, b});
        Tensor states = rank.gdn->layer_view(gdn_local[index]).conv;
        const Tensor slots(static_cast<std::int32_t*>(rank.part_slots.p) + column, DType::I32, {b});
        if (!gates_in_convolution(plan.loop ? &*plan.loop : nullptr)) {
            ops::causal_conv1d_silu_split_slots(qkv, g.convolution, states, slots, q, k, v, s);
            return;
        }
        const Tensor ga(columns(p.a, nv, column, 2), DType::BF16, {nv, b}),
            gb(columns(p.b, nv, column, 2), DType::BF16, {nv, b});
        Tensor gate(p.gate + std::size_t(nv) * std::size_t(column), DType::FP32, {nv, b});
        Tensor beta(p.beta + std::size_t(nv) * std::size_t(column), DType::FP32, {nv, b});
        const ops::GdnGatingOperands gating{.a        = &ga,
                                            .b        = &gb,
                                            .A_log    = &g.a_log,
                                            .dt_bias  = &g.dt_bias,
                                            .g        = &gate,
                                            .beta     = &beta,
                                            .a_is_log = config.gdn_a_is_log};
        ops::causal_conv1d_silu_split_slots(qkv, g.convolution, states, slots, q, k, v, s, &gating);
    }

    // The recurrences of a decode step's parts in one launch, each from and into its sequence's
    // slot; a row's arithmetic is that of a call of its own.
    void gdn_recurrences(const LayerPlan& plan, std::size_t index, RankState& rank,
                         std::span<const Part> parts, std::int32_t t) {
        const GdnPlan& g     = *plan.gdn;
        const cudaStream_t s = rank.stream;
        const GdnPlanes p    = gdn_planes(g, rank, t);
        const auto b         = static_cast<std::int32_t>(parts.size());
        const auto column    = parts.front().column;
        const auto nk        = g.key_heads;
        const auto nv        = g.value_heads;
        const auto dh = static_cast<std::int32_t>(config.linear_value_head_dim);
        const auto kd = nk * static_cast<std::int32_t>(config.linear_key_head_dim);
        const auto vd = nv * dh;
        stage_part_slots(rank);
        const Tensor q(columns(p.q, kd, column, 2), DType::BF16, {dh, nk, 1, b});
        const Tensor k(columns(p.k, kd, column, 2), DType::BF16, {dh, nk, 1, b});
        const Tensor v(columns(p.v, vd, column, 2), DType::BF16, {dh, nv, 1, b});
        const Tensor gate(p.gate + std::size_t(nv) * std::size_t(column), DType::FP32, {nv, 1, b});
        const Tensor beta(p.beta + std::size_t(nv) * std::size_t(column), DType::FP32, {nv, 1, b});
        Tensor o(columns(p.o, vd, column, 2), DType::BF16, {dh, nv, 1, b});
        Tensor states = rank.gdn->layer_view(gdn_local[index]).recurrent;
        const Tensor slots(static_cast<std::int32_t*>(rank.part_slots.p) + column, DType::I32, {b});
        ops::gated_delta_net_batch_update(q, k, v, gate, beta, 1.0F / std::sqrt(float(dh)), true,
                                          states, slots, slots, o, s);
    }

    // One part's Gated DeltaNet in a pass of its own.
    void run_gdn(const LayerPlan& plan, std::size_t index, LayerState& state, RankState& rank,
                 const Part& part) {
        const std::span<const Part> parts(&part, 1);
        const std::int32_t t = part.column + part.count;
        const VisitPlan* loop = plan.loop ? &*plan.loop : nullptr;
        void* const records   = qkv_records(index, rank);
        gdn_project(*plan.gdn, rank, parts, t, loop, records);
        gdn_part(plan, index, state, rank, part, t);
        gdn_output(*plan.gdn, rank, parts, t, nullptr, loop);
    }

    // Where a sparse-attention layer finds its positions and keeps its indexer state. By default
    // the staged planes and the sequence's live tail; a verification projects the indexer into its
    // record row and leaves the tail as it was (commit() advances it); an MTP pass reads its cells'
    // positions and, drafting, its scratch tail.
    struct AttentionInputs {
        const std::int32_t* positions = nullptr; // sequence indices: KV slots, causal order
        const std::int32_t* rope      = nullptr; // 1-D RoPE positions
        void* index                   = nullptr; // BF16 [640, count]
        void* tail                    = nullptr; // FP32 [128, 3]
        std::uint32_t first           = 0;       // the first position, as the host knows it
        bool keep_tail                = false;   // pool the call's blocks without moving the tail
    };

    // A verification's indexer record of sparse-attention layer `index` from column `column` of
    // the pass, else null (the rank's plane).
    [[nodiscard]] void* indexer_records(std::size_t index, const RankState& rank,
                                        std::int32_t column) const {
        if (!verifying) { return nullptr; }
        const std::uint64_t rows =
            std::uint64_t(config.indexer_n_heads + 1) * config.indexer_head_dim;
        const std::uint64_t columns = verify_columns;
        return static_cast<std::byte*>(rank.index_records.p) +
               (qsa_local[index] * columns + std::uint64_t(column)) * rows * 2;
    }

    [[nodiscard]] AttentionInputs target_inputs(std::size_t index, const LayerState& state,
                                                const RankState& rank, const Part& part) const {
        return {.positions = rank.positions + part.column,
                .rope      = rank.rope + part.column,
                .index     = indexer_records(index, rank, part.column),
                .tail      = state.tail.p,
                .first     = part.sequence->position + part.offset,
                .keep_tail = verifying};
    }

    // Where a sparse-attention layer keeps a pass's `t` columns in a rank's planes, its indexer
    // projection at `index` (a verification's records) or in the rank's plane; a part's columns
    // are its own columns of every plane. A tensor-parallel rank's KV heads with their query
    // heads.
    struct QsaPlanes {
        void* q         = nullptr;
        void* gate      = nullptr;
        void* k         = nullptr;
        void* v         = nullptr;
        void* index     = nullptr;
        void* qo        = nullptr;
        void* ko        = nullptr;
        void* attention = nullptr;
    };

    [[nodiscard]] DType kv_input_type() const {
        return options.kv_cache == KvCacheStorage::Float16 ? DType::FP32 : DType::BF16;
    }

    [[nodiscard]] QsaPlanes qsa_planes(const QsaPlan& a, const RankState& rank, std::int32_t t,
                                       void* index) const {
        const std::uint64_t kv_bytes =
            round_up(std::uint64_t(config.head_dim) * std::uint64_t(a.kv_heads) * std::uint64_t(t) *
                     dtype_size(kv_input_type()));
        auto* kv = static_cast<std::byte*>(rank.c);
        return {.q         = rank.a,
                .gate      = rank.b,
                .k         = kv,
                .v         = kv + kv_bytes,
                .index     = index != nullptr ? index : kv + 2 * kv_bytes,
                .qo        = rank.d,
                .ko        = rank.e,
                .attention = rank.f};
    }

    [[nodiscard]] std::int32_t query_heads(const QsaPlan& a) const {
        return a.kv_heads *
               static_cast<std::int32_t>(config.num_attention_heads / config.num_key_value_heads);
    }

    // A sparse-attention layer runs in three steps over a pass of `t` columns, `parts` holding
    // them: qsa_project, its projections and the query and key norms and rotation over every
    // column (projection_groups), from the 1-D RoPE positions at `rope` (the pass's first column)
    // or a media prompt's (the key, the value and the indexer alone without an output, whose query
    // and gate planes then hold anything); qsa_part, the KV append, indexer and attention of one
    // part, which read and advance its sequence's state; and qsa_output, the output gate and
    // projection over every column.
    void qsa_project(const QsaPlan& a, RankState& rank, std::span<const Part> parts, std::int32_t t,
                     void* index, const std::int32_t* rope, const VisitPlan* loop = nullptr,
                     bool with_output = true, bool attends = true) {
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const QsaPlanes p    = qsa_planes(a, rank, t, index);
        const auto d         = static_cast<std::int32_t>(config.head_dim);
        const auto nk        = a.kv_heads;
        const auto nq        = query_heads(a);
        const auto kv_type   = kv_input_type();
        const auto kv_bytes  = dtype_size(kv_type);
        int side             = qsa_side(a, t, loop, with_output);
        if (side == 2 && attends && parts.size() == 1 && stream_width == 0) { side = 3; }
        if (side != 0) {
            // The output gate's projection is read only after the attention, so it runs on the
            // side stream beside the chain to it; the key's and value's before it, beside the
            // query's and the index's, where they are plain too. One sequence's pass whose indexer
            // is plain instead runs the indexer's whole chain there, from its projection to the
            // selection (qsa_attend joins it), beside one launch of the other four and their norms.
            const cudaStream_t aside = rank.side.stream;
            CUDA_CHECK(cudaEventRecord(rank.side.fork, s));
            CUDA_CHECK(cudaStreamWaitEvent(aside, rank.side.fork));
            if (side == 3) {
                project_columns({{&a.index, p.index}}, rank.mixed, parts, ws, aside);
                project_columns({{&a.query, p.q},
                                 {&a.key, p.k, kv_type},
                                 {&a.value, p.v, kv_type},
                                 {&a.gate, p.gate}},
                                rank.mixed, parts, ws, s);
                rank.side_index = true;
            } else if (side == 2) {
                project_columns({{&a.key, p.k, kv_type}, {&a.value, p.v, kv_type}}, rank.mixed,
                                parts, ws, aside);
                CUDA_CHECK(cudaEventRecord(rank.side.join, aside));
                project_columns({{&a.query, p.q}, {&a.index, p.index}}, rank.mixed, parts, ws, s);
                CUDA_CHECK(cudaStreamWaitEvent(s, rank.side.join));
                project_columns({{&a.gate, p.gate}}, rank.mixed, parts, ws, aside);
            } else {
                project_columns({{&a.gate, p.gate}}, rank.mixed, parts, ws, aside);
                project_columns({{&a.query, p.q},
                                 {&a.key, p.k, kv_type},
                                 {&a.value, p.v, kv_type},
                                 {&a.index, p.index}},
                                rank.mixed, parts, ws, s);
            }
            if (side != 3) {
                CUDA_CHECK(cudaEventRecord(rank.side.join, aside));
                rank.side_gate = true;
            }
        } else if (!with_output) {
            project_columns({{&a.key, p.k, kv_type}, {&a.value, p.v, kv_type}, {&a.index, p.index}},
                            rank.mixed, parts, ws, s);
        } else {
            project_columns({{&a.query, p.q},
                             {&a.gate, p.gate},
                             {&a.key, p.k, kv_type},
                             {&a.value, p.v, kv_type},
                             {&a.index, p.index}},
                            rank.mixed, parts, ws, s);
        }
        if (loop != nullptr) { add_query_updates(a, rank, parts, t, index, *loop); }
        // The parts' columns; a media prompt's three-axis positions hold every column of the pass.
        const ColumnRun span = mrope ? ColumnRun{.column = 0, .count = t} : covered(parts);
        Tensor q3(columns(p.q, d * nq, span.column, 2), DType::BF16, {d, nq, span.count});
        Tensor k3(columns(p.k, d * nk, span.column, kv_bytes), kv_type, {d, nk, span.count});
        Tensor qo(columns(p.qo, d * nq, span.column, 2), DType::BF16, {d, nq, span.count});
        Tensor ko(columns(p.ko, d * nk, span.column, kv_bytes), kv_type, {d, nk, span.count});
        const ops::RopeYarn& yarn = options.rope_yarn;
        // A tensor-parallel share of the heads leaves the fused norm and rotation's head counts.
        const bool share = nk != static_cast<std::int32_t>(config.num_key_value_heads);
        // The fused norm and rotation fixes theta 1e7 over the first 64 dimensions.
        const bool fused_rotation =
            config.rope_theta == 1.0e7F &&
            static_cast<int>(float(d) * config.partial_rotary_factor) == 64;
        const bool separate = mrope || yarn.active() || share || config.fp32_direct ||
                              !config.norm_unit_offset || kv_type == DType::FP32 || !fused_rotation;
        // An exact wide verification enters kVectorTokens columns a call (qsa_part_wide).
        const std::int32_t entering =
            exact_wide ? std::min(parts.front().count, kVectorTokens) : parts.front().count;
        if (!separate && attends && with_output && parts.size() == 1 && stream_width == 0 &&
            branch_capture == nullptr &&
            ops::sparse_attention_enters(
                kv_view([](std::size_t) { return nullptr; }, kPagedKVPageSize, 1, nullptr, 1, nk),
                nq, entering)) {
            rank.raw_attention = true; // qsa_part joins them with the append
            return;
        }
        if (separate) {
            // A media prompt: the three-axis positions of its images and video, each pair of
            // rotated dimensions on axis i % 3 (the interleaved MRoPE sections). Under YaRN, text
            // too: the fused norm and rotation fixes the unscaled one, so the rotation is its own
            // Op, one tensor at a time (its YaRN forms cover 24 query and 2 key heads that way).
            const Tensor axes(rank.mrope, DType::I32, {t, 3});
            const Tensor line(const_cast<std::int32_t*>(rope) + span.column, DType::I32,
                              {span.count});
            const int rotary = static_cast<int>(float(d) * config.partial_rotary_factor);
            ops::rmsnorm(q3, a.query_norm, config.rms_norm_eps, config.norm_unit_offset, qo, s);
            ops::rmsnorm(k3, a.key_norm, config.rms_norm_eps, config.norm_unit_offset, ko, s);
            if (yarn.active()) {
                ops::rope(mrope ? axes : line, rotary, config.rope_theta, yarn, qo, s);
                ops::rope(mrope ? axes : line, rotary, config.rope_theta, yarn, ko, s);
            } else if (kv_type == DType::FP32) {
                ops::rope(mrope ? axes : line, rotary, config.rope_theta, qo, s);
                ops::rope(mrope ? axes : line, rotary, config.rope_theta, ko, s);
            } else {
                ops::rope(mrope ? axes : line, rotary, config.rope_theta, qo, ko, s);
            }
        } else {
            const Tensor line(const_cast<std::int32_t*>(rope) + span.column, DType::I32,
                              {span.count});
            ops::rmsnorm_rope(line, a.query_norm, a.key_norm, q3, k3, qo, ko, s);
        }
    }

    // A Q8 or BF16 matrix of one piece, whose products take no workspace up to kVectorTokens
    // columns.
    static bool plain(const Projection& p) {
        if (p.pieces.size() != 1 || p.k % 8 != 0) { return false; }
        const QType q = p.pieces.front().weight.weight.qtype;
        return q == QType::Q8_G32_FP16 || q == QType::BF16;
    }

    // Which of a sparse-attention pass's projections run on the side stream: 0 none, 1 the output
    // gate's, 2 the key's and value's too (or, for one sequence's attention, the indexer's chain
    // in their place: qsa_project). Q8 or BF16 matrices of one piece each, whose products take no
    // workspace up to kVectorTokens columns, in a pass with an output and without a loop update of
    // the query.
    [[nodiscard]] int qsa_side(const QsaPlan& a, std::int32_t t, const VisitPlan* loop,
                               bool with_output) const {
        if (!side_chains() || !with_output || t > kVectorTokens || branch_capture != nullptr ||
            (loop != nullptr && loop->update(LoopLoraRole::Query) != nullptr) || !plain(a.gate)) {
            return 0;
        }
        if (plain(a.key) && plain(a.value) && plain(a.query) && plain(a.index) &&
            (loop == nullptr || (loop->update(LoopLoraRole::Key) == nullptr &&
                                 loop->update(LoopLoraRole::Value) == nullptr))) {
            return 2;
        }
        return 1;
    }

    // A loop visit's updates of a sparse-attention layer's query (with its output gate's rows),
    // key and value projections, before their norms and rotation.
    void add_query_updates(const QsaPlan& a, RankState& rank, std::span<const Part> parts,
                           std::int32_t t, void* index, const VisitPlan& loop) {
        const std::array<const LoraPlan*, 3> updates{loop.update(LoopLoraRole::Query),
                                                     loop.update(LoopLoraRole::Key),
                                                     loop.update(LoopLoraRole::Value)};
        if (std::all_of(updates.begin(), updates.end(), [](const LoraPlan* u) { return !u; })) {
            return;
        }
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const QsaPlanes p    = qsa_planes(a, rank, t, index);
        const auto h         = static_cast<std::int32_t>(config.hidden_size);
        const ColumnRun span = covered(parts);
        const auto kv_type   = kv_input_type();
        auto scope           = ws.scope();
        const Tensor x(columns(rank.mixed, h, span.column, 2), DType::BF16, {h, span.count});
        std::array<std::int32_t, 3> offsets{};
        const Tensor u = project_updates(updates, x, ws, s, offsets);
        const auto plane = [&](void* data, const Projection& projection, DType dtype) {
            return Tensor(columns(data, projection.rows, span.column, dtype_size(dtype)), dtype,
                          {projection.rows, span.count});
        };
        Tensor q = plane(p.q, a.query, DType::BF16), gate = plane(p.gate, a.gate, DType::BF16);
        Tensor k = plane(p.k, a.key, kv_type), v = plane(p.v, a.value, kv_type);
        std::vector<ops::LowRankExpansion> list;
        if (const LoraPlan* query = updates[0]) {
            list.push_back({.rank_offset = offsets[0], .up = query->up, .gate = query->gate,
                            .destination = &q});
            if (query->up_gate.data != nullptr) {
                list.push_back({.rank_offset = offsets[0], .up = query->up_gate,
                                .gate = query->gate, .destination = &gate});
            }
        }
        Tensor* const kv[2] = {&k, &v};
        for (std::size_t i = 1; i < 3; ++i) {
            if (updates[i] == nullptr) { continue; }
            list.push_back({.rank_offset = offsets[i], .up = updates[i]->up,
                            .gate = updates[i]->gate, .destination = kv[i - 1]});
        }
        expand_updates(u, list, s);
    }

    // The caches that a decode group's sequences read, one a column of the pass (run_mixer).
    using GroupedCaches = std::array<PagedKVLayerView, std::size_t(kVectorTokens)>;

    // With `kv_only` (a K/V-only last layer, kv_only_pass), only the part's KV and indexer appends
    // run, which leave the sequence's state as the whole step leaves it.
    void qsa_part(const QsaPlan& a, LayerState& state, RankState& rank, const Part& part,
                  std::int32_t t, const AttentionInputs& in, bool kv_only = false,
                  GroupedCaches* rows = nullptr) {
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const QsaPlanes p    = qsa_planes(a, rank, t, nullptr);
        const auto n         = part.count;
        const auto column    = part.column;
        const auto d         = static_cast<std::int32_t>(config.head_dim);
        const auto nk        = a.kv_heads;
        const auto kv_type  = kv_input_type();
        const auto kv_bytes = dtype_size(kv_type);
        const Tensor ko(columns(p.ko, d * nk, column, kv_bytes), kv_type, {d, nk, n});
        const Tensor v3(columns(p.v, d * nk, column, kv_bytes), kv_type, {d, nk, n});
        Tensor index(in.index != nullptr ? in.index : columns(p.index, a.index.rows, column, 2),
                     DType::BF16, {a.index.rows, n});
        auto* const part_positions = const_cast<std::int32_t*>(in.positions);
        const Tensor positions(part_positions, DType::I32, {n});
        const ops::RopeYarn& yarn = options.rope_yarn;
        // The paged KV: device pages, or a streamed layer's host copy. A streamed layer's call of
        // at most stream_width tokens reads its device pool once kv_stream_resolve has made the
        // call's blocks resident there; a wider call (a prompt chunk) reads the rank's staging
        // copy, into which it appends as well, and then drops the blocks it wrote from the pool.
        const auto paged_count = static_cast<std::int32_t>(pages);
        PagedKVLayerView cache = sequence_kv(state, rank, nk);
        auto held              = ws.scope();
        if (const std::size_t window = state.edges.p != nullptr ? kv_window_bytes(nk, n) : 0) {
            cache.edges.key_window   = static_cast<std::uint8_t*>(ws.alloc_bytes(window).data);
            cache.edges.value_window = static_cast<std::uint8_t*>(ws.alloc_bytes(window).data);
        }
        const bool streamed = state.map.table != nullptr;
        const bool pooled_read = streamed && n <= static_cast<std::int32_t>(stream_width);
        if (exact_wide && n > kVectorTokens && !kv_only) {
            PagedKVLayerView read = cache;
            if (streamed) {
                if (rank.kv_staged == &state) { rank.kv_staged = nullptr; }
                read = kv_view([&](std::size_t i) { return state.pool_at[i]; },
                               ops::kKvStreamPageTokens, static_cast<std::int32_t>(stream_slots),
                               state.map.table, state.map.blocks);
            }
            qsa_part_wide(a, state, rank, part, t, in, cache, read, streamed, ko, v3, index);
            return;
        }
        if (!rank.raw_attention) {
            ops::kv_cache_append(ko, v3, positions, cache, s);
            if (seal_appends && n <= kSealedKVStoreColumns) {
                std::vector<ops::SealedKVPage> completed;
                completed_pages(state, nk, in.first, in.first + std::uint32_t(n), completed);
                seal(completed, nk, s);
            }
        } else {
            rank.raw_attention = false;
            const auto nq      = query_heads(a);
            const Tensor q(columns(p.q, d * nq, column, 2), DType::BF16, {d, nq, n});
            const Tensor k(columns(p.k, d * nk, column, 2), DType::BF16, {d, nk, n});
            Tensor qo(columns(p.qo, d * nq, column, 2), DType::BF16, {d, nq, n});
            const Tensor line(const_cast<std::int32_t*>(in.rope), DType::I32, {n});
            ops::sparse_attention_enter({.rope_positions = &line,
                                         .positions      = &positions,
                                         .q_norm         = &a.query_norm,
                                         .k_norm         = &a.key_norm,
                                         .q              = &q,
                                         .k              = &k,
                                         .v              = &v3},
                                        cache, qo, s);
        }
        const auto di = static_cast<std::int32_t>(config.indexer_head_dim);
        Tensor pooled = pooled_tensor(state.index_base(), static_cast<std::int32_t>(pooled_slots));
        Tensor tail(in.tail, DType::FP32,
                    {di, static_cast<std::int32_t>(config.indexer_compress_ratio - 1)});
        const ops::QsaIndexerWeights iw{&a.index_query_norm, &a.index_key_norm,
                                        config.norm_unit_offset};
        // The call's first position is the part's first staged one, read on the device.
        const Tensor first(part_positions, DType::I32, {1});
        if (kv_only) {
            if (streamed) {
                // As the attention's appends leave them: a staging copy that holds the layer's
                // positions before the part takes the part's too, and no pool slot keeps a block
                // older than the host copy.
                if (pooled_read) {
                    if (rank.kv_staged == &state) { rank.kv_staged = nullptr; }
                } else if (rank.kv_staged == &state &&
                           (tensor() ? rank.kv_staged_end == in.first : rank.kv_staged_end >= in.first)) {
                    const PagedKVLayerView staged =
                        kv_view([&](std::size_t i) { return rank.stage_planes[i]; },
                                kPagedKVPageSize, paged_count, rank.block_table.p, paged_count, nk);
                    ops::kv_cache_append(ko, v3, positions, staged, s);
                    rank.kv_staged_end = in.first + std::uint32_t(n);
                }
                ops::kv_stream_evict(state.map, first, n, s);
            }
            if (in.keep_tail) {
                ops::qsa_indexer_pool(index, first, iw, config.rms_norm_eps, yarn, tail, pooled,
                                      s, index_pages(state, rank));
            } else {
                ops::qsa_indexer_append(index, first, iw, config.rms_norm_eps, yarn, pooled, tail,
                                        s, index_pages(state, rank));
            }
            return;
        }
        // The small append can skip most pages. A whole chunk or a staged span
        // keeps the copy it can reuse on the next step.
        const bool selective =
            streamed && !pooled_read && !tensor() && config.indexer_block_budget() == 512 &&
            std::uint32_t(n) < options.prefill_chunk && rank.kv_staged != &state &&
            nk == config.num_key_value_heads &&
            ops::kv_stream_selective_stage(options.kv_cache, nk, in.first, n);
        PagedKVLayerView read = cache;
        if (pooled_read) {
            if (rank.kv_staged == &state) { rank.kv_staged = nullptr; }
            read = kv_view([&](std::size_t i) { return state.pool_at[i]; },
                           ops::kKvStreamPageTokens, static_cast<std::int32_t>(stream_slots),
                           state.map.table, state.map.blocks, nk);
        } else if (streamed) {
            if (!selective) { stage(state, rank, in.first); }
            read = kv_view([&](std::size_t i) { return rank.stage_planes[i]; }, kPagedKVPageSize,
                           paged_count, rank.block_table.p, paged_count, nk);
            if (!selective) {
                ops::kv_cache_append(ko, v3, positions, read, s);
                rank.kv_staged_end = in.first + std::uint32_t(n);
            }
        }
        const cudaStream_t indexing = rank.side_index ? rank.side.stream : s;
        if (in.keep_tail) {
            ops::qsa_indexer_pool(index, first, iw, config.rms_norm_eps, yarn, tail, pooled,
                                  indexing, index_pages(state, rank));
        } else {
            ops::qsa_indexer_append(index, first, iw, config.rms_norm_eps, yarn, pooled, tail,
                                    indexing, index_pages(state, rank));
        }
        qsa_attend(a, state, rank, part, t, index, first, in.first, read,
                   (pooled_read || selective) ? &cache : nullptr, false, selective, rows);
        if (streamed && !pooled_read) {
            ops::kv_stream_evict(state.map, first, n, s);
        }
    }

    // An exact wide verification's part (exact_wide), as verifications of kVectorTokens columns
    // compute it: the KV appends into `cache` (with the query's norm and rotation where a decode
    // step joins them, qsa_project), the indexer's pooling of every column, whose blocks pool
    // alike at any width, then the selection and attention of kVectorTokens queries a call over
    // `read` (a `streamed` layer's pool, which each call resolves from `cache`), each
    // taking the output gate where a decode step's attention does (qsa_side).
    void qsa_part_wide(const QsaPlan& a, LayerState& state, RankState& rank, const Part& part,
                       std::int32_t t, const AttentionInputs& in, const PagedKVLayerView& cache,
                       const PagedKVLayerView& read, bool streamed, const Tensor& ko,
                       const Tensor& v3, const Tensor& index) {
        const cudaStream_t s = rank.stream;
        const QsaPlanes p    = qsa_planes(a, rank, t, nullptr);
        const auto n         = part.count;
        const auto d         = static_cast<std::int32_t>(config.head_dim);
        const auto nk        = a.kv_heads;
        const auto nq        = query_heads(a);
        auto* const positions = const_cast<std::int32_t*>(in.positions);
        if (std::exchange(rank.raw_attention, false)) {
            step_columns(n, [&](std::int32_t c, std::int32_t m) {
                const std::int32_t column = part.column + c;
                const Tensor q(columns(p.q, d * nq, column, 2), DType::BF16, {d, nq, m});
                const Tensor k(columns(p.k, d * nk, column, 2), DType::BF16, {d, nk, m});
                Tensor qo(columns(p.qo, d * nq, column, 2), DType::BF16, {d, nq, m});
                const Tensor v    = v3.slice(2, c, m);
                const Tensor line(const_cast<std::int32_t*>(in.rope) + c, DType::I32, {m});
                const Tensor at(positions + c, DType::I32, {m});
                ops::sparse_attention_enter({.rope_positions = &line,
                                             .positions      = &at,
                                             .q_norm         = &a.query_norm,
                                             .k_norm         = &a.key_norm,
                                             .q              = &q,
                                             .k              = &k,
                                             .v              = &v},
                                            cache, qo, s);
            });
        } else {
            ops::kv_cache_append(ko, v3, Tensor(positions, DType::I32, {n}), cache, s);
        }
        const auto di = static_cast<std::int32_t>(config.indexer_head_dim);
        Tensor pooled = pooled_tensor(state.index_base(), static_cast<std::int32_t>(pooled_slots));
        Tensor tail(in.tail, DType::FP32,
                    {di, static_cast<std::int32_t>(config.indexer_compress_ratio - 1)});
        const ops::QsaIndexerWeights iw{&a.index_query_norm, &a.index_key_norm,
                                        config.norm_unit_offset};
        const Tensor first(positions, DType::I32, {1});
        if (in.keep_tail) {
            ops::qsa_indexer_pool(index, first, iw, config.rms_norm_eps, options.rope_yarn, tail,
                                  pooled, s, index_pages(state, rank));
        } else {
            ops::qsa_indexer_append(index, first, iw, config.rms_norm_eps, options.rope_yarn,
                                    pooled, tail, s, index_pages(state, rank));
        }
        // The gate of a pass of several parts applies to all of their columns at once (qsa_output).
        const bool gated = n == t && qsa_side(a, 1, nullptr, true) != 0;
        step_columns(n, [&](std::int32_t c, std::int32_t m) {
            const Part sub{.sequence = part.sequence,
                           .column   = part.column + c,
                           .count    = m,
                           .offset   = part.offset + std::uint32_t(c)};
            qsa_attend(a, state, rank, sub, t, index.slice(1, c, m),
                       Tensor(positions + c, DType::I32, {1}), in.first + std::uint32_t(c), read,
                       streamed ? &cache : nullptr, gated);
        });
    }

    // The selection and attention of one part's queries, whose rotated rows are in the pass's
    // plane, over the KV in `read` (a streamed layer's pool, resolved from `host`) and the pooled
    // keys, which hold the part's positions; `index` is the part's indexer projection, `first` its
    // first position on the device and `begin` the same on the host. `gated`: the attention takes
    // the output gate of the part's columns (qsa_part_wide).
    void qsa_attend(const QsaPlan& a, LayerState& state, RankState& rank, const Part& part,
                    std::int32_t t, const Tensor& index, const Tensor& first, std::uint32_t begin,
                    const PagedKVLayerView& read, const PagedKVLayerView* host = nullptr,
                    bool gated = false, bool selective = false, GroupedCaches* rows = nullptr) {
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const QsaPlanes p    = qsa_planes(a, rank, t, nullptr);
        const auto n         = part.count;
        const auto d         = static_cast<std::int32_t>(config.head_dim);
        const auto nq        = query_heads(a);
        Tensor qo(columns(p.qo, d * nq, part.column, 2), DType::BF16, {d, nq, n});
        // A prompt call's launches cover the blocks its last query sees; a decode round, which the
        // Graphs replay at later positions, covers the whole context's.
        const std::uint32_t blocks =
            static_cast<std::uint32_t>(n) >= std::max(kPromptSelectTokens, verify_width + 1)
                ? std::min(pooled_slots,
                           (begin + static_cast<std::uint32_t>(n)) / config.indexer_compress_ratio +
                               1)
                : pooled_slots;
        const Tensor pooled =
            pooled_tensor(state.index_base(), static_cast<std::int32_t>(pooled_slots));
        const ops::QsaIndexerWeights iw{&a.index_query_norm, &a.index_key_norm,
                                        config.norm_unit_offset};
        const int row = rows ? part.column : 0;
        Tensor selected(rank.selected + 512 * row, DType::I32,
                        {static_cast<std::int32_t>(config.indexer_block_budget()), n});
        Tensor counts(rank.counts + row, DType::I32, {n});
        {
            auto scope = ws.scope();
            ops::qsa_indexer_select(index, first, iw, config.rms_norm_eps, options.rope_yarn,
                                    pooled, ws, selected, counts,
                                    rank.side_index ? rank.side.stream : s, select_span_bytes,
                                    index_pages(state, rank), static_cast<std::int32_t>(blocks));
        }
        // With the indexer on the side stream, the gate's plane is ready on the rank's own.
        const bool gate_here = std::exchange(rank.side_index, false);
        if (gate_here) {
            CUDA_CHECK(cudaEventRecord(rank.side.join, rank.side.stream));
            CUDA_CHECK(cudaStreamWaitEvent(s, rank.side.join));
        }
        if (drafter.dspine2() && capture.count > 0) {
            const int start = std::max(part.column, capture.first);
            const int end = std::min(part.column + n, capture.first + capture.count);
            const auto& targets = model.dspine()->config().qsa_target_layers;
            for (std::size_t j = 0; start < end && j < targets.size(); ++j) {
                if (!layers[targets[j]].qsa || &a != &*layers[targets[j]].qsa) { continue; }
                const auto dst = (capture.column + start - capture.first) * 5 + j;
                CUDA_CHECK(cudaMemcpy2DAsync(static_cast<int*>(dspine2_selections.p) + dst * 512,
                    5 * 512 * 4, static_cast<int*>(selected.data) + (start - part.column) * 512,
                    512 * 4, 512 * 4, end - start, cudaMemcpyDeviceToDevice, s));
            }
        }
        if (rows) {
            (*rows)[static_cast<std::size_t>(row)] = read;
            return;
        }
        if (host != nullptr) {
            if (selective) {
                // Selection is ready (including the side-stream join above). The host
                // copy already holds the append. A partial stage must never be treated
                // as a complete prefix by the next contiguous stage or KV-only pass.
                auto scope = ws.scope();
                const auto bytes = ops::kv_stream_visited_bytes(static_cast<std::int32_t>(pages));
                ops::kv_stream_stage_selected(first, selected, counts, *host, read,
                                              ws.alloc_bytes(bytes).data, s);
                rank.kv_staged = nullptr;
                rank.kv_staged_end = 0;
            } else {
                ops::kv_stream_resolve(state.map, first, selected, counts, *host, read, s);
            }
        }
        Tensor attention(columns(p.attention, d * nq, part.column, 2), DType::BF16, {d, nq, n});
        auto scope = ws.scope();
        // Such a gate joins the attention's merge (qsa_output then has none left).
        ops::AttentionGate gate;
        if ((rank.side_gate || gate_here) && n == t && n <= kVectorTokens) {
            gate            = {.data = p.gate, .ready = gate_here ? nullptr : rank.side.join};
            rank.side_gate  = false;
            rank.gate_taken = true;
        } else if (gated) {
            gate = {.data = columns(p.gate, d * nq, part.column, 2), .ready = nullptr};
            rank.gate_taken = true;
        }
        const float scale = 1.0F / std::sqrt(float(d));
        ops::sparse_softmax_attention(qo, first, selected, counts, read, scale, ws, attention, s,
                                      gate);
    }

    void qsa_output(const QsaPlan& a, RankState& rank, std::span<const Part> parts,
                    std::int32_t t, float* partial, const VisitPlan* loop = nullptr) {
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const QsaPlanes p    = qsa_planes(a, rank, t, nullptr);
        const auto width     = static_cast<std::int32_t>(config.head_dim) * query_heads(a);
        const ColumnRun span = covered(parts);
        const Tensor gate(columns(p.gate, width, span.column, 2), DType::BF16, {width, span.count});
        Tensor flat(columns(p.attention, width, span.column, 2), DType::BF16, {width, span.count});
        if (std::exchange(rank.side_gate, false)) {
            CUDA_CHECK(cudaStreamWaitEvent(s, rank.side.join));
        }
        if (!std::exchange(rank.gate_taken, false)) { ops::sigmoid_mul(gate, flat, s); }
        for (const ColumnRun& group :
             projection_groups(parts, columns_together(a.output), wide_columns(a.output))) {
            const Tensor in(columns(p.attention, width, group.column, 2), DType::BF16,
                            {width, group.count});
            Tensor y = mixer_output(rank, group, partial);
            project(a.output, in, y, ws, s);
        }
        if (const LoraPlan* update = loop ? loop->update(LoopLoraRole::AttentionOutput) : nullptr) {
            Tensor y = mixer_output(rank, span, partial);
            add_output_update(update, flat, y, ws, s);
        }
    }

    // One part's sparse attention in a pass of its own; with `kv_only`, its appends alone.
    void run_qsa(const LayerPlan& plan, LayerState& state, RankState& rank, const Part& part,
                 const AttentionInputs& in, bool kv_only = false) {
        const std::span<const Part> parts(&part, 1);
        const std::int32_t t = part.column + part.count;
        // The pass's indexer plane, which the part's columns continue.
        void* index = in.index == nullptr
                          ? nullptr
                          : static_cast<std::byte*>(in.index) -
                                std::size_t(plan.qsa->index.rows) * std::size_t(part.column) * 2;
        const VisitPlan* loop = plan.loop ? &*plan.loop : nullptr;
        qsa_project(*plan.qsa, rank, parts, t, index, in.rope - part.column, loop, !kv_only);
        qsa_part(*plan.qsa, state, rank, part, t, in, kv_only);
        if (!kv_only) { qsa_output(*plan.qsa, rank, parts, t, nullptr, loop); }
    }

    // Layer `i`'s mixer over the pass's `parts` (its `t` columns), part k reading and advancing
    // the state `state_of(part)`: the projections and the steps without state over every column at
    // once, the others part by part. In a branch pass the first branch continues the state its
    // sequence holds and leaves a copy in `slot`, from which each later branch starts the layer.
    // Under tensor parallelism into the rank's FP32 `partial`. With `kv_only`, a sparse-attention
    // layer's projections and appends alone (qsa_part), without an output.
    template <typename StateOf>
    void run_mixer(const LayerPlan& plan, std::size_t i, RankState& rank,
                   std::span<const Part> parts, std::int32_t t, std::size_t slot,
                   const StateOf& state_of, float* partial, bool kv_only = false) {
        const std::size_t first_branch = branch_capture != nullptr ? 1 : 0;
        const VisitPlan* loop          = plan.loop ? &*plan.loop : nullptr;
        if (kv_only && plan.gdn) {
            throw std::logic_error("qwen4_exp: a K/V-only layer is a sparse-attention one");
        }
        void* const records = plan.gdn ? qkv_records(i, rank) : nullptr;
        if (plan.gdn) {
            gdn_project(*plan.gdn, rank, parts, t, loop, records);
        } else {
            qsa_project(*plan.qsa, rank, parts, t, indexer_records(i, rank, 0), rank.rope, loop,
                        !kv_only);
        }
        GroupedCaches caches;
        bool grouped = plan.qsa && !kv_only && branch_capture == nullptr && !verifying &&
                       t >= 2 && t <= kVectorTokens && grouped_attention &&
                       parts.size() == std::size_t(t);
        for (int j = 0; grouped && j < t; ++j) {
            grouped = parts[j].column == j && parts[j].count == 1;
        }
        const bool together = recurrences_together(plan, i, rank, parts, state_of);
        const bool convolved =
            together && convolutions_together(plan, i, rank, parts, state_of);
        if (convolved) { gdn_convolutions(plan, i, rank, parts, t); }
        for (std::size_t k = 0; k < parts.size(); ++k) {
            const Part& part  = parts[k];
            LayerState& state = state_of(part);
            if (k > first_branch) { restore_branch_layer(state, slot, rank, kMixerRegions); }
            if (plan.gdn) {
                if (!convolved) { gdn_part(plan, i, state, rank, part, t, !together); }
            } else {
                qsa_part(*plan.qsa, state, rank, part, t, target_inputs(i, state, rank, part),
                         kv_only, grouped ? &caches : nullptr);
            }
            if (k == 0) { capture_branch_layer(state, slot, rank, kMixerRegions); }
        }
        if (grouped) {
            const QsaPlanes p = qsa_planes(*plan.qsa, rank, t, nullptr);
            const auto nq     = query_heads(*plan.qsa);
            const Tensor q(p.qo, DType::BF16, {256, nq, t});
            const Tensor positions(rank.positions, DType::I32, {t});
            const Tensor selected(rank.selected, DType::I32, {512, t});
            const Tensor counts(rank.counts, DType::I32, {t});
            Tensor result(p.attention, DType::BF16, {256, nq, t});
            if (kv_storage_sealed(options.kv_cache)) {
                ops::sparse_decode_rows(q, positions, selected, counts,
                                        std::span(caches.data(), std::size_t(t)), 1.0F / 16.0F,
                                        *rank.workspace, result, rank.stream);
            } else {
                ops::SparseDecodeRows rows{};
                for (int j = 0; j < t; ++j) {
                    const PagedKVLayerView& read = caches[std::size_t(j)];
                    rows.rows[j] = {read.k_pages.data, read.v_pages.data, read.k_scale_pages.data,
                                    read.v_scale_pages.data,
                                    static_cast<const std::int32_t*>(read.block_table.data)};
                }
                const Tensor table(rank.block_table.p, DType::I32,
                                   {static_cast<std::int32_t>(pages)});
                ops::sparse_decode_rows(q, positions, selected, counts, rows, table, 1.0F / 16.0F,
                                        *rank.workspace, result, rank.stream);
            }
        }
        if (together) { gdn_recurrences(plan, i, rank, parts, t); }
        if (kv_only) { return; }
        if (plan.gdn) {
            gdn_output(*plan.gdn, rank, parts, t, partial, loop);
        } else {
            qsa_output(*plan.qsa, rank, parts, t, partial, loop);
        }
    }

    void run_ple(const LayerPlan& plan, LayerState& state, RankState& rank, const Part& part) {
        const PlePlan& p     = *plan.ple;
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const auto t         = part.count;
        const auto h         = static_cast<std::int32_t>(config.hidden_size);
        const auto width     = static_cast<std::int32_t>(config.hc_count * config.hidden_size);
        Tensor stack(rank.stack + std::size_t(width) * std::size_t(part.column), DType::FP32,
                     {h, static_cast<std::int32_t>(config.hc_count), t});
        const bool aside    = rank.projected == &plan;
        const PleInputs in  = ple_inputs(rank, part, aside);
        const Tensor& key   = in.key;
        const Tensor& value = in.value;
        if (!aside) { ple_projections(p, rank, part, in, ws, s); }
        Tensor history(state.history.p, DType::FP32,
                       {width, static_cast<std::int32_t>((config.ple_conv_kernel_size - 1) *
                                                         config.ngram.ngram_size)});
        const ops::PleInjectWeights weights{&p.norm_key, &p.norm_query, &p.norm_conv,
                                            &p.convolution, config.norm_unit_offset};
        auto scope = ws.scope();
        if (verifying) {
            // The history stays; commit() advances it over the kept positions' recorded input.
            Tensor normalized(static_cast<float*>(rank.ple_records.p) +
                                  std::size_t(width) * std::size_t(part.column),
                              DType::FP32, {width, t});
            ops::ple_inject_record(stack, key, value, weights, config.rms_norm_eps, history,
                                   normalized, ws, s);
            return;
        }
        ops::ple_inject(stack, key, value, weights, config.rms_norm_eps, history, ws, s);
    }

    // A wide call over host-resident experts: once its routes reach the host, the routed experts
    // the cache does not hold are copied into the rank's slots, and the experts run from device
    // memory through tables that point at cache slots and pool slots. False, leaving the call to
    // the vector products over the cache's tables, when the pool cannot hold them.
    bool run_through_slots(const LayerPlan& plan, RankState& rank, std::int32_t t,
                           std::size_t index, Tensor& ids, Tensor& weights, const Tensor* shared) {
        SlotPool& pool = slot_pools[rank.rank];
        if (pool.slots == 0) { return false; }
        const cudaStream_t s = rank.stream;
        const std::size_t b        = pool_buffer(index);
        const bool double_buffered = pool.buffers.size() == 2;
        // A span's last chunk may be shorter than kPrefetchTokens, but the pool still holds the
        // layer's experts that its earlier chunks prefetched: it runs from the pool too, rather
        // than copying its routed experts over the pool again, and the next layer's copies start
        // behind it as behind any prefetched call.
        const bool prefetched =
            !prefetches.empty() && prefetches[rank.rank].buffers[b].layer == index;
        if ((t >= kPrefetchTokens || prefetched) && pool.slots >= plan.moe.gate.pointers.size()) {
            PoolPrefetch& state = prefetches[rank.rank];
            auto& buffer        = state.buffers[b];
            if (buffer.layer != index) { prefetch_layer(index); }
            // With two buffers the next layer's copies need only the previous layer's calls done:
            // they run while this layer's experts do.
            if (double_buffered && pooled_layer(index + 1, rank.rank) &&
                state.buffers[1 - b].layer != index + 1) {
                prefetch_layer(index + 1);
            }
            await_prefetch(buffer);
            CUDA_CHECK(cudaStreamWaitEvent(s, buffer.ready, 0));
            const ops::GgufMoeWeights banks =
                plan.moe.pooled(static_cast<const void* const*>(pool.buffers[b].tables.p));
            const auto h = static_cast<std::int32_t>(config.hidden_size);
            const Tensor mixed(rank.mixed, DType::BF16, {h, t});
            Tensor y(rank.y, DType::FP32, {h, t});
            {
                auto scope = rank.workspace->scope();
                run_gguf(plan.moe, mixed, ids, weights, shared, banks, *rank.workspace, y, s);
            }
            CUDA_CHECK(cudaEventRecord(buffer.free, s));
            // A span's later chunks run this layer's experts again from the pool; otherwise the
            // buffer takes the copies of the next text layer on this device that reads it.
            if (span_hold) { return true; }
            const std::size_t next = index + (double_buffered ? 2 : 1);
            if (pooled_layer(next, rank.rank)) {
                prefetch_layer(next);
            } else {
                buffer.layer = ~std::size_t{0};
            }
            return true;
        }
        const auto top       = static_cast<std::int32_t>(config.num_experts_per_tok);
        auto* routes         = static_cast<std::int32_t*>(route_host->data()) +
                               index * std::size_t(top) * options.prefill_chunk;
        CUDA_CHECK(
            cudaMemcpyAsync(routes, ids.data, std::size_t(top) * t * 4, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(ninfer::wait_for_stream(s));
        const MoePlan& m          = plan.moe;
        const std::size_t experts = m.gate.pointers.size();
        // The copies below overwrite the first buffer, so no buffer holds a prefetched layer. They
        // and the call wait for the prefetches' copies, which may have put experts into cache
        // slots that this call reads.
        if (!prefetches.empty()) {
            drain_prefetches();
            // A pool of one buffer (an explicit expert cache, --expert-prefill-buffers 1, or too
            // little free memory for two) leaves the second buffer without events.
            for (auto& buffer : prefetches[rank.rank].buffers) {
                if (buffer.ready != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(s, buffer.ready, 0));
                }
                buffer.layer = ~std::size_t{0};
            }
        }
        std::vector<char> routed(experts, 0);
        for (std::int32_t i = 0; i < top * t; ++i) {
            const std::int32_t e = routes[i];
            if (e >= 0 && std::size_t(e) < experts) { routed[e] = 1; }
        }
        if (pool.slots < experts) { return false; }
        auto* entries     = static_cast<const void**>(slot_entries->data());
        const auto wanted = [&](std::size_t e) { return routed[e] != 0; };
        stage_pool(pool, pool.buffers[0], index, wanted, entries, s);
        CUDA_CHECK(cudaMemcpyAsync(pool.buffers[0].tables.p, entries, 3 * experts * sizeof(void*),
                                   cudaMemcpyHostToDevice, s));
        const ops::GgufMoeWeights banks =
            m.pooled(static_cast<const void* const*>(pool.buffers[0].tables.p));
        const auto h = static_cast<std::int32_t>(config.hidden_size);
        const Tensor mixed(rank.mixed, DType::BF16, {h, t});
        Tensor y(rank.y, DType::FP32, {h, t});
        auto scope = rank.workspace->scope();
        run_gguf(m, mixed, ids, weights, shared, banks, *rank.workspace, y, s);
        // The copier's next copies into the first buffer, which run on the transfer stream, wait
        // for this call: otherwise they can land before this call's copies, which the compute
        // stream has not reached yet, and the prefetched call then reads this call's table, whose
        // unrouted experts have no entry.
        if (!prefetches.empty()) {
            CUDA_CHECK(cudaEventRecord(prefetches[rank.rank].buffers[0].free, s));
        }
        return true;
    }

    // One call over `banks` (device banks, cache slots or a slot pool): Flash-Next's experts, or a
    // latent MoE's through the same routed tables.
    static void run_gguf(const MoePlan& m, const Tensor& mixed, const Tensor& ids,
                         const Tensor& weights, const Tensor* shared,
                         const ops::GgufMoeWeights& banks, WorkspaceArena& ws, Tensor& y,
                         cudaStream_t s) {
        if (m.latent) {
            ops::moe_latent_gguf(mixed, ids, weights, *shared, m.latent_banks(banks), ws, y, s);
            return;
        }
        ops::moe_experts_gguf(mixed, ids, weights, shared, banks, ws, y, s);
    }

    // A latent layer's call over host or disk experts through the misses (served_by_misses): D and
    // the shared expert, then the cached pairs while the missing experts arrive or CPU threads
    // compute them from the pairs' latent inputs, then U.
    void run_latent_misses(const MoePlan& m, RankState& rank, std::int32_t t, std::size_t layer,
                           const Tensor& mixed, const Tensor& ids, const Tensor& weights,
                           const Tensor& shared, Tensor& y) {
        WorkspaceArena& ws       = *rank.workspace;
        const cudaStream_t s     = rank.stream;
        const bool wide          = t > kVectorTokens;
        // A wide call's stages read device memory only: cache slots, staging and the dense banks.
        const auto all           = m.latent_banks(wide ? m.cached() : m.banks());
        const auto stage         = ops::moe_latent_gguf_begin(mixed, ids, shared, all, ws, s,
                                                              wide ? nullptr : &rank.side);
        const Tensor inputs =
            stage.inputs != nullptr
                ? Tensor(stage.inputs, DType::U8,
                         {static_cast<std::int32_t>(
                             ops::moe_latent_gguf_input_bytes(stage.pairs, m.latent->width))})
                : mixed;
        const auto call = misses->begin(layer, ids, inputs, t, m.banks(), s);
        ops::moe_latent_gguf_add(stage, call.cached_ids, weights, all, ws, s);
        const auto missing = m.latent_banks(call.missing_banks);
        std::int32_t products = 0;
        if (wide) {
            products = misses->stage_wide(layer, s, [&](const Tensor& missing_ids) {
                ops::moe_latent_gguf_add(stage, missing_ids, weights, missing, ws, s);
            });
        } else {
            misses->await(layer, s);
            ops::moe_latent_gguf_add(stage, call.missing_ids, weights, missing, ws, s);
            products = call.max_products;
        }
        if (products > 0) {
            ops::moe_latent_gguf_add_products(stage, call.products, call.pairs, call.count,
                                              products, ids, weights, all, s);
        }
        ops::moe_latent_gguf_finish(stage, all, ws, y, s);
    }

    // The rank's router counter: every router call of a rank runs on its stream, one at a time.
    [[nodiscard]] static std::uint32_t* route_done(RankState& rank) {
        return static_cast<std::uint32_t*>(rank.route_done.p);
    }

    // A loop visit's low-rank router update of the MoE input `mixed` (BF16 [hidden, t]), its u in
    // `ws` within the caller's scope; none without one.
    [[nodiscard]] static std::optional<ops::RouteLogitUpdate>
    route_update(const LayerPlan& plan, const Tensor& mixed, WorkspaceArena& ws, cudaStream_t s) {
        const LoraPlan* lora = plan.update(LoopLoraRole::Router);
        if (lora == nullptr) { return std::nullopt; }
        Tensor u = ws.alloc(DType::FP32, {lora->rank(), mixed.ne[1]});
        ops::lowrank_project(mixed, std::span<const Tensor>(&lora->down, 1), u, s);
        return ops::RouteLogitUpdate{.u         = u,
                                     .up        = lora->up,
                                     .pass      = lora->gate.pass,
                                     .remaining = lora->gate.remaining,
                                     .scale     = lora->gate.scale};
    }

    // ops::moe_route of `mixed` with the visit's router update, in a workspace scope of its own.
    void route_call(const LayerPlan& plan, const Tensor& mixed, RankState& rank, Tensor& ids,
                    Tensor& weights, Tensor& shared, const ExpertRouteBias& held = {},
                    bool early = false) {
        auto scope        = rank.workspace->scope();
        const auto update = route_update(plan, mixed, *rank.workspace, rank.stream);
        ops::moe_route(mixed, plan.moe.router, plan.moe.shared_gate, *rank.workspace, ids, weights,
                       shared, rank.stream, route_done(rank), held, update ? &*update : nullptr,
                       early, options.normalization_top);
    }

    // Routes the `t` tokens in the rank's mixed plane: their experts into the call's route record,
    // their weights and the shared expert's gate into the rank's route planes.
    void route(const LayerPlan& plan, RankState& rank, std::int32_t t, std::size_t index,
               bool early = false) {
        const auto h   = static_cast<std::int32_t>(config.hidden_size);
        const auto top = static_cast<std::int32_t>(config.num_experts_per_tok);
        Tensor ids(route_records[index], DType::I32, {top, t});
        Tensor weights(rank.route_weights, DType::FP32, {top, t});
        Tensor shared(rank.route_shared, DType::FP32, {t});
        // The route bias toward the experts the device holds: a text layer's decode and
        // verification calls (HybridExpertOptions::route_bias).
        const float bias = options.hybrid_experts.route_bias;
        const ExpertRouteBias held =
            misses && bias > 0 && index < layers.size() &&
                    (!prompt_pass || options.hybrid_experts.route_bias_prompts)
                ? misses->route_bias(expert_of(index), bias)
                : ExpertRouteBias{};
        // An exact wide verification routes kVectorTokens columns a call, as a decode step's
        // fused route does.
        step_columns(t, [&](std::int32_t c, std::int32_t n) {
            Tensor ids_part = ids.slice(1, c, n), weights_part = weights.slice(1, c, n),
                   shared_part = shared.slice(0, c, n);
            route_call(plan, Tensor(rank.mixed, DType::BF16, {h, t}).slice(1, c, n), rank,
                       ids_part, weights_part, shared_part, held, early);
        });
    }

    // The low-rank updates `list` of the projections of one input, from its u: one launch per run
    // of entries with one rank and destination dtype (ops::lowrank_expand_add_many).
    static void expand_updates(const Tensor& u, std::span<const ops::LowRankExpansion> list,
                               cudaStream_t s) {
        for (std::size_t first = 0; first < list.size();) {
            std::size_t end = first + 1;
            while (end < list.size() && end - first < ops::kLowRankMaximumExpansions &&
                   list[end].up.ne[0] == list[first].up.ne[0] &&
                   list[end].destination->dtype == list[first].destination->dtype) {
                ++end;
            }
            ops::lowrank_expand_add_many(u, list.subspan(first, end - first), s);
            first = end;
        }
    }

    // The u of `updates` (one to four, of one input x BF16 [K, T] contiguous) in `ws`, their rank
    // rows in order; `offsets` receives each one's first row.
    static Tensor project_updates(std::span<const LoraPlan* const> updates, const Tensor& x,
                                  WorkspaceArena& ws, cudaStream_t s,
                                  std::span<std::int32_t> offsets) {
        std::array<Tensor, ops::kLowRankMaximumDowns> downs{};
        std::size_t count  = 0;
        std::int32_t total = 0;
        for (std::size_t i = 0; i < updates.size(); ++i) {
            offsets[i] = total;
            if (updates[i] == nullptr) { continue; }
            downs[count++] = updates[i]->down;
            total += updates[i]->rank();
        }
        Tensor u = ws.alloc(DType::FP32, {total, x.ne[1]});
        ops::lowrank_project(x, std::span<const Tensor>(downs.data(), count), u, s);
        return u;
    }

    // A plan that runs its shared expert itself (LayerPlan::own_shared: a visit with updates of
    // it, or shared_projections): that expert of the MoE input `mixed` (BF16 [hidden, T]
    // contiguous), with the visit's updates, times its gate `score` (FP32 [T]), added to `y` (FP32
    // [hidden, T] contiguous) after the routed call, which left it out. Its gate and up and their
    // updates in FP32, the activation in BF16, the down and its update in FP32
    // (ops::moe_experts_add_scaled).
    void add_shared_expert(const LayerPlan& plan, RankState& rank, const Tensor& mixed,
                           const Tensor& score, Tensor& y) {
        const SharedExpertPlan& p = plan.shared_expert.value();
        WorkspaceArena& ws        = *rank.workspace;
        const cudaStream_t s      = rank.stream;
        const std::int32_t t      = mixed.ne[1];
        auto scope                = ws.scope();
        Tensor gate               = ws.alloc(DType::FP32, {p.gate.rows, t});
        Tensor up                 = ws.alloc(DType::FP32, {p.up.rows, t});
        project_together(std::array{ProjectionInto{&p.gate, &gate}, ProjectionInto{&p.up, &up}},
                         mixed, ws, s);
        const std::array<const LoraPlan*, 2> inputs{plan.update(LoopLoraRole::SharedGate),
                                                    plan.update(LoopLoraRole::SharedUp)};
        if (inputs[0] != nullptr || inputs[1] != nullptr) {
            std::array<std::int32_t, 2> offsets{};
            const Tensor u = project_updates(inputs, mixed, ws, s, offsets);
            std::vector<ops::LowRankExpansion> list;
            Tensor* const outs[2] = {&gate, &up};
            for (std::size_t i = 0; i < 2; ++i) {
                if (inputs[i] == nullptr) { continue; }
                list.push_back({.rank_offset = offsets[i],
                                .up          = inputs[i]->up,
                                .gate        = inputs[i]->gate,
                                .destination = outs[i]});
            }
            expand_updates(u, list, s);
        }
        Tensor activation = ws.alloc(DType::BF16, {p.gate.rows, t});
        ops::silu_mul(gate, up, activation, s);
        Tensor expert = ws.alloc(DType::FP32, {p.down.rows, t});
        project(p.down, activation, expert, ws, s);
        if (const LoraPlan* down = plan.update(LoopLoraRole::SharedDown)) {
            std::array<std::int32_t, 1> offset{};
            const Tensor u = project_updates(std::span(&down, 1), activation, ws, s, offset);
            ops::lowrank_expand_add(u, 0, down->up, down->gate, expert, s);
        }
        ops::moe_experts_add_scaled(expert, score, y, s);
    }

    // The most columns of a call of `d` that give each of `t` columns the bits of a call of its own:
    // all of them when its weights are GGUF (ops::detail::GgufColumnsAlone), else as project.
    [[nodiscard]] static std::int32_t dense_columns(const DensePlan& d, std::int32_t t) {
        std::vector<const Weight*> weights{&d.gate_up.weight, &d.down.weight};
        if (d.up) { weights.push_back(&d.up->weight); }
        if (std::all_of(weights.begin(), weights.end(),
                        [](const Weight* w) { return is_gguf(w->qtype); })) {
            return t;
        }
        for (std::int32_t n = kVectorTokens; n > 1; n /= 2) {
            if (std::all_of(weights.begin(), weights.end(), [&](const Weight* w) {
                    return ops::linear_columns_alone(*w, n);
                })) {
                return n;
            }
        }
        return 1;
    }

    // Dense Qwen4's MLP of `mixed` (BF16 [hidden, n] on the rank) into `y` (FP32 [hidden, n]):
    // the SwiGLU of gate and up into plane a, then down. Under tensor parallelism `y` is the
    // rank's partial: the products of its run of the middle rows.
    void run_dense(const DensePlan& d, RankState& rank, const Tensor& mixed, Tensor& y) {
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        Tensor activation(rank.a, DType::BF16, {d.rows, mixed.ne[1]});
        {
            auto scope = ws.scope();
            if (d.up) {
                ops::linear_swiglu(mixed, d.gate_up.weight, d.up->weight, activation,
                                   d.gate_up.policy, ws, s);
            } else {
                ops::linear_swiglu(mixed, d.gate_up.weight, activation, d.gate_up.policy, ws, s);
            }
        }
        auto scope = ws.scope();
        ops::linear(activation, d.down.weight, y, d.down.policy, ws, s);
    }

    void run_moe(const LayerPlan& plan, RankState& rank, std::int32_t t, std::size_t index) {
        if (plan.dense) {
            const auto h = static_cast<std::int32_t>(config.hidden_size);
            const Tensor mixed(rank.mixed, DType::BF16, {h, t});
            Tensor y(rank.y, DType::FP32, {h, t});
            // An exact wide verification takes an MLP that is not all GGUF in calls whose every
            // column keeps the bits of a call of its own (project).
            const std::int32_t step = exact_wide ? dense_columns(*plan.dense, t) : t;
            for (std::int32_t c = 0; c < t; c += step) {
                const std::int32_t n = std::min(step, t - c);
                Tensor part          = y.slice(1, c, n);
                run_dense(*plan.dense, rank, mixed.slice(1, c, n), part);
            }
            return;
        }
        run_routed(plan, rank, t, index);
        if (!plan.own_shared() || plan.fused_shared(t)) { return; }
        const auto h = static_cast<std::int32_t>(config.hidden_size);
        Tensor y(rank.y, DType::FP32, {h, t});
        add_shared_expert(plan, rank, Tensor(rank.mixed, DType::BF16, {h, t}),
                          Tensor(rank.route_shared, DType::FP32, {t}), y);
    }

    // The call's routing and routed experts into rank.y, with the shared expert unless the plan
    // runs its own (add_shared_expert).
    void run_routed(const LayerPlan& plan, RankState& rank, std::int32_t t, std::size_t index) {
        const MoePlan& m     = plan.moe;
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const auto h         = static_cast<std::int32_t>(config.hidden_size);
        const auto top       = static_cast<std::int32_t>(config.num_experts_per_tok);
        const Tensor mixed(rank.mixed, DType::BF16, {h, t});
        Tensor ids(route_records[index], DType::I32, {top, t});
        Tensor weights(rank.route_weights, DType::FP32, {top, t});
        Tensor shared(rank.route_shared, DType::FP32, {t});
        const Tensor* const with_shared =
            plan.own_shared() && !plan.fused_shared(t) ? nullptr : &shared;
        // The experts' layer: the stored layer of a visit, the MTP block's after the text's.
        const std::size_t layer = expert_of(index);
        // A decode-form call prepares its inputs and sum on the side stream before the routing,
        // so they run beside the router (moe_experts_gguf_decode_open).
        auto call_scope = ws.scope();
        std::optional<ops::GgufMoeDecode> opened;
        if (!m.native && !m.latent && t <= kVectorTokens &&
            ops::moe_experts_gguf_decode_supported(m.banks(), t)) {
            opened = ops::moe_experts_gguf_decode_open(mixed, m.banks(), ws, s, rank.side,
                                                       with_shared != nullptr);
        }
        const ops::GgufMoeDecode* const open = opened ? &*opened : nullptr;
        // The fused decode kernels of device experts wait for the routes before they read
        // anything, so a one-token router starts under the kernel before it (ops::moe_route):
        // Qwen4-35B-A3B UD-IQ4_XS on an RTX 5090, 1.2% a token. The tensor-core form's kernels
        // read ahead of their wait, and there it measured 1.2% slower.
        route(plan, rank, t, index, open != nullptr && !open->tensor_core && !served_by_misses(t));
        // Disk-resident row-scaled FP8: the expert stream makes the routed experts resident (their
        // codes and row scales) and materializes the native kernel's Weight operands in the located
        // tables; the shared expert stays device-resident through the native path.
        // With FP8 text experts the MTP block runs from its device banks.
        if (stream && layer < text_experts() && m.streamed_fp8()) {
            prepare_stream_experts(layer, ids, t, index, s);
            Tensor y(rank.y, DType::FP32, {h, t});
            auto scope = ws.scope();
            const ops::NativeMoeWeights banks{
                {m.gate.format, static_cast<const Weight*>(m.gate.table_p()), false,
                 m.native->gate.e4m3_a16},
                {m.up.format, static_cast<const Weight*>(m.up.table_p()), false,
                 m.native->up.e4m3_a16},
                {m.down.format, static_cast<const Weight*>(m.down.table_p()), false,
                 m.native->down.e4m3_a16},
                m.native->shared_gate.view(), m.native->shared_up.view(),
                m.native->shared_down.view(), m.native->experts};
            ops::moe_experts_native(mixed, ids, weights, with_shared, banks, nullptr, ws, y, s);
            return;
        }
        if (m.native) {
            Tensor y(rank.y, DType::FP32, {h, t});
            if (hybrid) {
                hybrid->run(hybrid_layers[layer], mixed, ids, weights, with_shared,
                            m.native->banks(), t == 1 || verifying, ws, y);
                return;
            }
            auto scope = ws.scope();
            ops::moe_experts_native(mixed, ids, weights, with_shared, m.native->banks(), nullptr, ws,
                                    y, s);
            return;
        }
        if (served_by_misses(t) && !stream_prefetched(index)) {
            // The cached pairs run at once; the missing experts arrive (or the CPU computes them)
            // meanwhile, and run in a second stage.
            Tensor y(rank.y, DType::FP32, {h, t});
            auto scope      = ws.scope();
            if (m.latent) {
                run_latent_misses(m, rank, t, layer, mixed, ids, weights, shared, y);
                return;
            }
            const auto call = misses->begin(layer, ids, mixed, t, m.banks(), s);
            if (t > kVectorTokens) {
                // As over device banks: the cached experts' slots while the missing experts
                // cross the bus, then each round of them, and the CPU's products of the few-pair
                // experts it took (stage_wide).
                const auto stage =
                    ops::moe_experts_gguf_begin(
                        mixed, ws, s, top, m.banks().input_signs, nullptr, m.banks().rotation_block,
                        m.banks().stq);
                ops::moe_experts_gguf_add(stage, mixed, call.cached_ids, weights, with_shared,
                                          m.cached(), ws, s);
                const std::int32_t computed =
                    misses->stage_wide(layer, s, [&](const Tensor& missing_ids) {
                        ops::moe_experts_gguf_add(stage, mixed, missing_ids, weights, nullptr,
                                                  call.missing_banks, ws, s);
                    });
                if (computed > 0) {
                    ops::moe_experts_gguf_add_products(stage, call.products, call.pairs, call.count,
                                                       computed, weights, s);
                }
                ops::moe_experts_gguf_finish(stage, y, s);
                return;
            }
            if (ops::moe_experts_gguf_decode_supported(m.banks(), t)) {
                const auto state = ops::moe_experts_gguf_decode_begin(
                    mixed, call.cached_ids, with_shared, m.banks(), ws, s, &rank.side, open);
                misses->await(layer, s);
                ops::moe_experts_gguf_decode_missing(state, mixed, call.missing_ids,
                                                     call.missing_banks, s);
                ops::moe_experts_gguf_decode_finish(state, call.cached_ids, &call.missing_ids,
                                                    weights, m.banks(), &call.missing_banks,
                                                    call.products, call.pairs, call.count, y, s);
                return;
            }
            const auto stage =
                ops::moe_experts_gguf_begin(
                    mixed, ws, s, top, m.banks().input_signs, nullptr, m.banks().rotation_block,
                    m.banks().stq);
            ops::moe_experts_gguf_add(stage, mixed, call.cached_ids, weights, with_shared,
                                      m.banks(), ws, s);
            misses->await(layer, s);
            ops::moe_experts_gguf_add(stage, mixed, call.missing_ids, weights, nullptr,
                                      call.missing_banks, ws, s);
            if (call.max_products > 0) {
                ops::moe_experts_gguf_add_products(stage, call.products, call.pairs, call.count,
                                                   call.max_products, weights, s);
            }
            ops::moe_experts_gguf_finish(stage, y, s);
            return;
        }
        // The slot pools are sized for the text layers' experts (the MTP block's calls, a draft
        // step's, take the vector products).
        if (t > kVectorTokens && !slot_pools.empty() && index < layers.size() &&
            run_through_slots(plan, rank, t, index, ids, weights, with_shared)) {
            return;
        }
        // The stream has no entry for an MTP block that runs from its device banks.
        if (stream && (layer < text_experts() || mtp_expert_layer()) &&
            !await_stream_prefetch(index, s)) {
            prepare_stream_experts(layer, ids, t, index, s);
        }
        Tensor y(rank.y, DType::FP32, {h, t});
        auto scope = ws.scope();
        if (m.latent) {
            // The shared expert on the side stream beside the latent work at decode widths.
            const ops::GgufLatentWeights banks = m.latent_banks();
            const auto stage = ops::moe_latent_gguf_begin(
                mixed, ids, shared, banks, ws, s, t <= kVectorTokens ? &rank.side : nullptr);
            ops::moe_latent_gguf_add(stage, ids, weights, banks, ws, s);
            ops::moe_latent_gguf_finish(stage, banks, ws, y, s);
            return;
        }
        if (ops::moe_experts_gguf_decode_supported(m.banks(), t)) {
            // The shared expert on the side stream beside the routed pairs, as with staged misses.
            const auto state = ops::moe_experts_gguf_decode_begin(
                mixed, ids, with_shared, m.banks(), ws, s, &rank.side, open);
            ops::moe_experts_gguf_decode_finish(state, ids, nullptr, weights, m.banks(), nullptr,
                                                nullptr, nullptr, nullptr, y, s);
            return;
        }
        // A verification past kVectorTokens, or a step that keeps a decode step's bits, runs the
        // fused decode kernels in calls of up to that many columns: on an RTX 4090 (Qwen4-35B-A3B
        // GSQ-RCO IQ3_S) a round of 14 columns took 17.4 ms so and 20.7 ms through one wide call.
        if ((verifying || exact_wide) && t > kVectorTokens && t <= ops::kGgufMoeSplitTokens &&
            m.banks().device_resident &&
            ops::moe_experts_gguf_decode_supported(m.banks(), kVectorTokens)) {
            const std::int32_t groups = (t + kVectorTokens - 1) / kVectorTokens;
            for (std::int32_t g = 0, first = 0; g < groups; ++g) {
                const std::int32_t n = (t - first + groups - g - 1) / (groups - g);
                auto group_scope     = ws.scope();
                const Tensor group_mixed(columns(rank.mixed, h, first, 2), DType::BF16, {h, n});
                const Tensor group_ids(columns(ids.data, top, first, 4), DType::I32, {top, n});
                const Tensor group_weights(columns(weights.data, top, first, 4), DType::FP32,
                                           {top, n});
                const Tensor group_shared(columns(shared.data, 1, first, 4), DType::FP32, {n});
                Tensor group_y(columns(rank.y, h, first, 4), DType::FP32, {h, n});
                const auto state = ops::moe_experts_gguf_decode_begin(
                    group_mixed, group_ids, with_shared != nullptr ? &group_shared : nullptr,
                    m.banks(), ws, s, &rank.side, nullptr);
                ops::moe_experts_gguf_decode_finish(state, group_ids, nullptr, group_weights,
                                                    m.banks(), nullptr, nullptr, nullptr, nullptr,
                                                    group_y, s);
                first += n;
            }
            return;
        }
        ops::moe_experts_gguf(mixed, ids, weights, with_shared, m.banks(), ws, y, s);
    }

    // Whether the running span's stream made text call `index`'s every expert resident ahead of
    // its calls (prefetch_stream_layer).
    [[nodiscard]] bool stream_prefetched(std::size_t index) const {
        return span_prefetch && index < span_prefetched.size() && span_prefetched[index] != 0 &&
               stream->prefetched(expert_of(index));
    }

    // A call of a prefetched text call waits on `s` for the layer's copies; false for any other.
    bool await_stream_prefetch(std::size_t index, cudaStream_t s) {
        if (!stream_prefetched(index)) { return false; }
        CUDA_CHECK(cudaStreamWaitEvent(s, stream_ready[index % 2], 0));
        return true;
    }

    // A span's text call `index`: the stream reads every expert of its layer that no slot holds
    // and copies them on the transfer stream once the calls two before it are done with the slots
    // they give (stream_done), while the call before runs; that call's experts stay. A pool that
    // cannot hold both layers leaves the call to prepare().
    void prefetch_stream_layer(std::size_t index) {
        const std::size_t keep = expert_of(index == 0 ? 0 : index - 1);
        span_prefetched[index] = stream->prefetch(expert_of(index), keep,
                                                  device.rank(0).transfer_stream,
                                                  stream_done[index % 2], stream_ready[index % 2]);
    }

    // Disk experts: the routes reach the host before the layer's experts can be made resident, and
    // the expert stream reads the missing ones into the layer's slots on the call's stream.
    void prepare_stream_experts(std::size_t layer, const Tensor& ids, std::int32_t t,
                                std::size_t index, cudaStream_t call_stream) {
        const auto top = static_cast<std::int32_t>(config.num_experts_per_tok);
        auto* host = static_cast<std::int32_t*>(route_host->data()) +
                     index * std::size_t(top) * options.prefill_chunk;
        CUDA_CHECK(cudaMemcpyAsync(host, ids.data, std::size_t(top) * t * 4,
                                   cudaMemcpyDeviceToHost, call_stream));
        CUDA_CHECK(ninfer::wait_for_stream(call_stream));
        // The misses' calls before this one count first, in the order the device ran them.
        if (misses) { misses->count_routes(); }
        stream->prepare(layer, std::span<const std::int32_t>(host, std::size_t(top) * t),
                        span_call);
    }

    // The staged tokens' embeddings into `mixed` [hidden, t]: a media prompt's image and video
    // tokens take the tower's merged embeddings (media_runs, as stage_inputs() left them). Under
    // tensor parallelism each rank embeds from its own table and copy of the media's.
    void embed(RankState& rank, std::int32_t t, Tensor& mixed) {
        const auto h = static_cast<std::int32_t>(config.hidden_size);
        const bool own = tensor() && rank.rank > 0;
        ops::embedding(Tensor(rank.ids, DType::I32, {t}),
                       own ? rank_embedding_tables[rank.rank - 1] : embedding_table, mixed,
                       rank.stream);
        // A model without a Vision tower has no media copies on the other ranks.
        if (media_runs.empty()) { return; }
        void* media = own ? rank_vision_embeddings[rank.rank - 1].p : vision_embeddings.p;
        for (const MediaRun& run : media_runs) {
            const Tensor source(static_cast<std::byte*>(media) +
                                    std::size_t(run.source) * std::size_t(h) * 2,
                                DType::BF16, {h, run.count});
            const Tensor columns(rank.scatter + run.offset, DType::I32, {run.count});
            ops::scatter(source, columns, mixed, rank.stream);
        }
    }

    // The calls over `t` columns of an Op whose route changes with the width: f(first, count). An
    // exact wide pass (exact_wide) takes kVectorTokens columns a call, each column on a decode
    // step's route: a wider hyper-connection call multiplies BF16 activations on the tensor cores,
    // a wider recurrence takes the prompt kernels.
    template <typename F>
    void step_columns(std::int32_t t, F&& f) const {
        if (!exact_wide || t <= kVectorTokens) {
            f(0, t);
            return;
        }
        for (std::int32_t c = 0; c < t; c += kVectorTokens) {
            f(c, std::min(kVectorTokens, t - c));
        }
    }

    // ops::hyper_connection_write of a stack [h, hc, t] over step_columns.
    void hc_write(const Tensor& stack, const Tensor& y, const Tensor& inject,
                  cudaStream_t s) const {
        step_columns(stack.ne[2], [&](std::int32_t c, std::int32_t n) {
            Tensor part = stack.slice(2, c, n);
            ops::hyper_connection_write(part, y.slice(1, c, n), inject.slice(1, c, n), s);
        });
    }

    // A second sequence entering a decode round must not change how the first
    // sequence sums its hyper-connections. Target verification follows decode.
    [[nodiscard]] ops::HyperConnectionOrder hc_order() const {
        return !prompt_weights()
                   ? ops::HyperConnectionOrder::Decode
                   : ops::HyperConnectionOrder::Profiled;
    }

    // ops::hyper_connection_read of a stack [h, hc, t] into `mixed`, after the pending write of
    // `y` with `inject`'s old values when given (ops::hyper_connection_write_read, which needs
    // `inject`), over step_columns.
    void hc_read(const Tensor& stack, const Tensor* y, const ops::HyperConnectionWeights& weights,
                 WorkspaceArena& ws, Tensor& mixed, Tensor* inject, cudaStream_t s) const {
        step_columns(stack.ne[2], [&](std::int32_t c, std::int32_t n) {
            Tensor part = stack.slice(2, c, n);
            Tensor out  = mixed.slice(1, c, n);
            std::optional<Tensor> inject_part;
            if (inject != nullptr) { inject_part = inject->slice(1, c, n); }
            Tensor* const into = inject_part ? &*inject_part : nullptr;
            if (y != nullptr) {
                ops::hyper_connection_write_read(part, y->slice(1, c, n), inject_part.value(),
                                                 weights, config.rms_norm_eps, ws, out, into, s,
                                                 hc_order());
            } else {
                ops::hyper_connection_read(part, weights, config.rms_norm_eps, ws, out, into, s,
                                           hc_order());
            }
        });
    }

    // Queues one segment of the pass for the parts' `t` tokens on its rank's stream; with `head`,
    // the logits of the last `logit_rows` tokens (none for 0). In a K/V-only pass the last layer
    // ends after its appends (kv_only_pass).
    void run_segment(std::span<const Part> parts, const Segment& segment, std::int32_t t,
                     std::uint32_t logit_rows) {
        if (tensor()) {
            run_tensor_segment(parts, segment, t, logit_rows);
            return;
        }
        RankState& rank = ranks[segment.rank];
        const auto h    = static_cast<std::int32_t>(config.hidden_size);
        const auto hc   = static_cast<std::int32_t>(config.hc_count);
        Tensor stack(rank.stack, DType::FP32, {h, hc, t});
        Tensor mixed(rank.mixed, DType::BF16, {h, t});
        if (segment.embed) {
            embed(rank, t, mixed);
            ops::hyper_connection_expand(mixed, stack, rank.stream);
        }
        // A layer's MoE output is written into the stack by the next layer's read, which takes
        // the same rounding, unless the PLE comes between.
        Tensor inject(rank.inject, DType::FP32, {hc, t});
        // In a branch pass the first branch continues the state its sequence holds and each later
        // one starts a layer from the origin's; a prompt part ahead of the branches leaves its
        // state there as it goes.
        const std::size_t first_branch = branch_capture != nullptr ? 1 : 0;
        const Tensor moe_out(rank.y, DType::FP32, {h, t});
        bool pending = false;
        // A decode call of up to kVectorTokens tokens reads ahead on a lane beside the rank's
        // stream (ops::weight_read_ahead): at a layer's start, the weights its kernels come to
        // after the mixer's input projections, then the next layer's first. Each kernel then finds
        // its weights in the L2 cache, read while the kernels before it left the memory's
        // bandwidth unused. The launches alternate between two lanes and take turns, so one that
        // runs late stops when the next starts. Not beside staged misses whose service submits a
        // request's device work itself: the call's graph waits on the device for that work, and
        // with a lane's branch in the graph it never finished (copy_kernel_default). With the
        // copy kernel, which serves the calls of up to kReadAheadMissTokens tokens where a rank
        // reads ahead, the service submits none. A rank has a budget only where some call reads
        // ahead (reads_weights_ahead).
        const bool reads_ahead = t <= kVectorTokens && !prompt_weights() && rank.ahead_budget > 0 &&
                                 !(served_by_misses(t) && misses->service_submits(t));
        std::array<bool, 2> ahead_forked{};
        // Whether layer i's launch went out.
        const auto read_ahead = [&](std::size_t i) {
            std::array<ops::WeightSpan, ops::kWeightReadAheadSpans> spans{};
            int count = read_ahead_spans(layers[i], false, spans, 0);
            if (i + 1 < layers.size() && layers[i + 1].rank == segment.rank) {
                count = read_ahead_spans(layers[i + 1], true, spans, count);
            }
            const int kept = read_ahead_fits(rank, spans, count);
            if (kept == 0) { return false; }
            const unsigned id      = ++rank.ahead_launches;
            const std::size_t lane = id & 1u;
            CUDA_CHECK(cudaEventRecord(rank.ahead_fork, rank.stream));
            CUDA_CHECK(cudaStreamWaitEvent(rank.ahead[lane], rank.ahead_fork));
            ops::weight_read_ahead(spans.data(), kept, rank.ahead[lane],
                                   static_cast<unsigned*>(rank.ahead_turn.p), id);
            ahead_forked[lane] = true;
            return true;
        };
        for (std::size_t i = segment.begin; i < segment.end; ++i) {
            const LayerPlan& plan = layers[i];
            const bool kv_only    = kv_only_pass && i + 1 == layers.size();
            const bool ahead      = reads_ahead && !kv_only && read_ahead(i);
            // The loop adapter works on the completed stack.
            if (loop_enters(plan)) {
                if (pending) { hc_write(stack, moe_out, inject, rank.stream); }
                pending = false;
                loop_enter(plan, rank, rank.stack, t, rank.loop);
            }
            if (plan.ple) {
                if (pending) { hc_write(stack, moe_out, inject, rank.stream); }
                pending = false;
                for (std::size_t k = 0; k < parts.size(); ++k) {
                    LayerState& state = parts[k].sequence->layers[i];
                    if (k > first_branch) {
                        restore_branch_layer(state, state_slot(i, rank.rank), rank, kPleRegions);
                    }
                    run_ple(plan, state, rank, parts[k]);
                    if (k == 0) {
                        capture_branch_layer(state, state_slot(i, rank.rank), rank, kPleRegions);
                    }
                }
            }
            {
                auto scope = rank.workspace->scope();
                hc_read(stack, pending ? &moe_out : nullptr,
                        plan.attn_hc.weights(prompt_weights()), *rank.workspace, mixed, &inject,
                        rank.stream);
                pending = false;
            }
            run_mixer(
                plan, i, rank, parts, t, state_slot(i, rank.rank),
                [&](const Part& part) -> LayerState& { return part.sequence->layers[i]; }, nullptr,
                kv_only);
            if (kv_only) { break; }
            {
                auto scope = rank.workspace->scope();
                if (options.directions) {
                    rank.directions.project(plan.layer, DirectionSite::Attention, rank.y, true, t,
                                            rank.lanes, 0, rank.stream);
                }
                const Tensor mixer_y(rank.y, DType::BF16, {h, t});
                hc_read(stack, &mixer_y, plan.mlp_hc.weights(prompt_weights()), *rank.workspace,
                        mixed, &inject, rank.stream);
            }
            // The MoE's tensor-core kernels read their rows the way that suits the read-ahead, in
            // a call of one token. A call of several ran no faster that way on an RTX 5090
            // (Qwen4-35B-A3B NVFP4 with MTP drafts, 571.4 tok/s against 572.3) and slower on an
            // RTX 4090 (317.2 against 322.6).
            rank.side.read_ahead = ahead && t == 1;
            run_moe(plan, rank, t, i);
            if (options.directions) {
                rank.directions.project(plan.layer, DirectionSite::FeedForward, rank.y, false, t,
                                        rank.lanes, 0, rank.stream);
            }
            rank.side.read_ahead = false;
            pending              = true;
            if (loop_exits(plan)) {
                hc_write(stack, moe_out, inject, rank.stream);
                pending = false;
                loop_exit(plan, rank, rank.stack, t, rank.loop, pass_lanes(rank, 0, t));
            }
            if (taps(i)) {
                // The DFlash2 tap reads the completed stack, which takes the deferred write's
                // rounding now.
                if (pending) { hc_write(stack, moe_out, inject, rank.stream); }
                pending = false;
                capture_tap(rank, rank.stack, i);
            }
        }
        if (pending) { hc_write(stack, moe_out, inject, rank.stream); }
        for (std::size_t lane = 0; lane < rank.ahead.size(); ++lane) {
            // A capture ends with every stream it forked joined.
            if (!ahead_forked[lane]) { continue; }
            CUDA_CHECK(cudaEventRecord(rank.ahead_join, rank.ahead[lane]));
            CUDA_CHECK(cudaStreamWaitEvent(rank.stream, rank.ahead_join));
        }
        if (segment.head && logit_rows > 0) { run_head(parts, rank, t, logit_rows); }
    }

    // How many of the first `count` spans one read-ahead launch takes: the cache keeps what was
    // read last, so the prefix that fits the rank's budget.
    [[nodiscard]] static int
    read_ahead_fits(const RankState& rank,
                    const std::array<ops::WeightSpan, ops::kWeightReadAheadSpans>& spans,
                    int count) {
        std::int64_t bytes = 0;
        int kept           = 0;
        while (kept < count && bytes + spans[std::size_t(kept)].bytes <= rank.ahead_budget) {
            bytes += spans[std::size_t(kept++)].bytes;
        }
        return kept;
    }

    // The device spans of a layer's weights that a read-ahead launch takes (run_segment), appended
    // to `spans` from `count` on in the order the layer's kernels read them; the new count.
    // `first`: the attention hyper-connection and the mixer's input projections; otherwise what
    // follows them, the mixer's output projection, the MoE hyper-connection, the router and a
    // device-resident shared expert. A projection gives its Q8, BF16 or GGUF operands.
    [[nodiscard]] int read_ahead_spans(
        const LayerPlan& plan, bool first,
        std::array<ops::WeightSpan, ops::kWeightReadAheadSpans>& spans, int count) const {
        const auto add = [&](const void* data, std::int64_t bytes) {
            if (data == nullptr || bytes <= 0 || count >= ops::kWeightReadAheadSpans) { return; }
            spans[std::size_t(count++)] = {data, bytes};
        };
        const auto add_weight = [&](const Weight& w) {
            if (is_gguf(w.qtype)) {
                if (w.layout == QuantLayout::GgufBlocks) {
                    const auto block = gguf_block_shape(w.qtype);
                    add(w.qdata, std::int64_t(w.n) * (w.k / block.elements) * block.bytes);
                }
                return;
            }
            if (w.layout == QuantLayout::Contiguous) {
                const std::int64_t word = w.qtype == QType::BF16 ? 2 : w.qtype == QType::FP32 ? 4 : 0;
                add(w.qdata, std::int64_t(w.n) * w.k * word);
                return;
            }
            if (!is_row_split(w.layout) || w.qtype != QType::Q8_G32_FP16) { return; }
            add(w.qdata, std::int64_t(w.n) * w.padded_shape[1]);
            add(w.scales, w.scale_nb[1] * w.n);
        };
        const auto add_projection = [&](const Projection& p) {
            for (const Projection::Piece& piece : p.pieces) { add_weight(piece.weight.weight); }
        };
        const std::int64_t hc_elements =
            std::int64_t(config.hc_count) * config.hidden_size * config.hc_lowrank;
        const auto add_hc = [&](const ops::HyperConnectionMatrix& m) {
            switch (m.format) {
            case ops::HyperConnectionMatrix::Format::BF16:
                return add(m.data, hc_elements * 2);
            case ops::HyperConnectionMatrix::Format::Q8_0:
                return add(m.data, hc_elements / 32 * 34);
            case ops::HyperConnectionMatrix::Format::BF16_C12: {
                const auto block = coded_bf16_block_shape(hc_coded_format(config.hidden_size));
                return add(m.data, hc_elements / block.elements * block.bytes);
            }
            }
        };
        const auto add_table = [&](const ExpertTable& table) {
            const auto& entries =
                table.device_pointers.empty() ? table.pointers : table.device_pointers;
            if (!entries.empty()) { add(entries.front(), std::int64_t(table.rows) * table.row_bytes); }
        };
        if (first) {
            add_hc(plan.attn_hc.down);
            add_hc(plan.attn_hc.up);
            if (plan.gdn) {
                add_projection(plan.gdn->qkv);
                add_projection(plan.gdn->z);
                add_projection(plan.gdn->a);
                add_projection(plan.gdn->b);
            }
            if (plan.qsa) {
                add_projection(plan.qsa->query);
                add_projection(plan.qsa->key);
                add_projection(plan.qsa->value);
                add_projection(plan.qsa->index);
                add_projection(plan.qsa->gate);
            }
            return count;
        }
        if (plan.gdn) { add_projection(plan.gdn->output); }
        if (plan.qsa) { add_projection(plan.qsa->output); }
        add_hc(plan.mlp_hc.down);
        add_hc(plan.mlp_hc.up);
        if (!plan.dense && !plan.moe.latent && !plan.moe.native) {
            add(plan.moe.router.data, std::int64_t(plan.moe.router.bytes()));
            if (plan.shared_projections) {
                add_projection(plan.shared_expert->gate);
                add_projection(plan.shared_expert->up);
                add_projection(plan.shared_expert->down);
            } else if (plan.moe.device_resident) {
                add_table(plan.moe.shared_gate_table);
                add_table(plan.moe.shared_up_table);
                add_table(plan.moe.shared_down_table);
            }
        }
        return count;
    }

    // Whether the pass captures layer i's DFlash2 features.
    [[nodiscard]] bool taps(std::size_t i) const {
        return drafter && capture.count > 0 && tap_of[i] >= 0;
    }

    // Layer i's DFlash2 features of the pass columns `capture` names, from the completed stack at
    // `stack` (FP32 [hidden, hc_count, columns]), into the tap's rows of the feature columns from
    // capture.column: the mean of each column's streams, or for a drafter of the attention_read
    // feature the next visit's attention read of them (the final mixer's after the last visit).
    void capture_tap(RankState& rank, const float* stack, std::size_t i) {
        const auto h           = static_cast<std::int32_t>(config.hidden_size);
        const auto hc          = static_cast<std::int32_t>(config.hc_count);
        const std::size_t rows = std::size_t(drafter->taps()) * config.hidden_size;
        const Tensor columns(const_cast<float*>(stack) + std::size_t(capture.first) * hc * h,
                             DType::FP32, {h, hc, capture.count});
        auto* const out = static_cast<std::uint16_t*>(features.p) +
                          std::size_t(capture.column) * rows +
                          std::size_t(tap_of[i]) * config.hidden_size;
        if (!tap_reads) {
            Tensor mean(out, DType::BF16, {h, capture.count});
            mean.nb[1] = std::int64_t(rows) * 2;
            mean.nb[2] = mean.nb[1] * capture.count;
            mean.nb[3] = mean.nb[2];
            ops::hyper_connection_stream_mean(columns, mean, rank.stream);
            return;
        }
        // The read's injection weights serve only the block's own write: it computes none here.
        const HcPlan& mixer = i + 1 < layers.size() ? layers[i + 1].attn_hc : final_mixer;
        ops::HyperConnectionWeights weights = mixer.weights();
        weights.inject                      = {};
        auto scope                          = rank.workspace->scope();
        Tensor mixed = rank.workspace->alloc(DType::BF16, {h, capture.count});
        ops::hyper_connection_read(columns, weights, config.rms_norm_eps, *rank.workspace, mixed,
                                   nullptr, rank.stream, hc_order());
        CUDA_CHECK(cudaMemcpy2DAsync(out, rows * 2, mixed.data, std::size_t(h) * 2,
                                     std::size_t(h) * 2, std::size_t(capture.count),
                                     cudaMemcpyDeviceToDevice, rank.stream));
    }

    // The logits of the last `logit_rows` columns of the head rank's stack, or of each branch's
    // last column in a branch pass.
    void run_head(std::span<const Part> parts, RankState& rank, std::int32_t t,
                  std::uint32_t logit_rows) {
        const Tensor head_mixed = head_input(parts, rank, final_mixer, t, logit_rows);
        Tensor logits(rank.logits, DType::BF16,
                      {static_cast<std::int32_t>(config.vocab_size), head_mixed.ne[1]});
        project(head, head_mixed, logits, *rank.workspace, rank.stream);
    }

    // Tensor parallelism: a prompt pass's logits of more than one gather's columns, which rank 0
    // projects with its whole head, whole_columns columns at a time: gathering the other ranks'
    // rows of so many columns through host memory costs more than their share of the projection.
    void run_whole_head(std::span<const Part> parts, RankState& rank, std::int32_t t,
                        std::uint32_t logit_rows) {
        const auto h            = static_cast<std::int32_t>(config.hidden_size);
        const auto vocab        = static_cast<std::int32_t>(config.vocab_size);
        const Tensor head_mixed = head_input(parts, rank, final_mixer, t, logit_rows);
        const auto columns      = static_cast<std::int32_t>(logit_rows);
        for (std::int32_t c = 0; c < columns; c += whole_columns) {
            const std::int32_t count = std::min(whole_columns, columns - c);
            const Tensor x(static_cast<std::byte*>(head_mixed.data) + std::size_t(c) * h * 2,
                           DType::BF16, {h, count});
            Tensor logits(static_cast<std::byte*>(rank.logits) + std::size_t(c) * vocab * 2,
                          DType::BF16, {vocab, count});
            project(whole_head, x, logits, *rank.workspace, rank.stream);
        }
    }

    // Tensor parallelism: the head divided over the ranks, in every pass but a prompt's of more
    // than head_columns logits (run_whole_head). Each rank reads its own stack (the replicas are
    // equal) through its final mixer and projects its rows of the head; rank 0 places
    // its rows and every other rank's, which come over that rank's link, into the logits,
    // head_columns columns at a time.
    void run_divided_head(std::span<const Part> parts, std::int32_t t, std::uint32_t logit_rows) {
        const std::size_t n = device.size();
        const auto h        = static_cast<std::int32_t>(config.hidden_size);
        const auto vocab    = static_cast<std::size_t>(config.vocab_size);
        const auto columns  = static_cast<std::int32_t>(logit_rows);
        const auto& bounds  = model.weights().head_rows;
        const auto rows_of = [&](std::size_t r) { return static_cast<std::int32_t>(head_rows(r)); };
        const auto on      = [&](std::size_t r, const auto& f) {
            RankBinding bind(device, r);
            f(ranks[r]);
        };
        std::vector<Tensor> mixed(n);
        for (std::size_t r = 0; r < n; ++r) {
            on(r, [&](RankState& rank) {
                mixed[r] = head_input(parts, rank, r == 0 ? final_mixer : rank_final_mixers[r - 1],
                                      t, logit_rows);
            });
        }
        RankState& first    = ranks[0];
        auto scope          = first.workspace->scope();
        std::int32_t widest = 0;
        for (std::size_t r = 0; r < n; ++r) { widest = std::max(widest, rows_of(r)); }
        const Tensor buffer = first.workspace->alloc(DType::BF16, {widest, head_columns});
        std::size_t slot    = 0;
        for (std::int32_t c = 0; c < columns; c += head_columns, slot ^= 1U) {
            const std::int32_t count = std::min(head_columns, columns - c);
            const auto input         = [&](std::size_t r) {
                return Tensor(static_cast<std::byte*>(mixed[r].data) + std::size_t(c) * h * 2,
                              DType::BF16, {h, count});
            };
            for (std::size_t r = 1; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    Tensor part(rank.logits, DType::BF16, {rows_of(r), count});
                    project(rank_heads[r - 1], input(r), part, *rank.workspace, rank.stream);
                    head_links[r - 1].send(part.data, part.bytes(), slot, rank.stream);
                });
            }
            on(0, [&](RankState& rank) {
                const auto place = [&](std::size_t r) {
                    const std::size_t row_bytes = std::size_t(rows_of(r)) * 2;
                    CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(rank.logits) +
                                                     (std::size_t(c) * vocab + bounds[r]) * 2,
                                                 vocab * 2, buffer.data, row_bytes, row_bytes,
                                                 std::size_t(count), cudaMemcpyDeviceToDevice,
                                                 rank.stream));
                };
                Tensor own(buffer.data, DType::BF16, {rows_of(0), count});
                project(head, input(0), own, *rank.workspace, rank.stream);
                place(0);
                for (std::size_t r = 1; r < n; ++r) {
                    head_links[r - 1].recv(buffer.data,
                                           std::size_t(rows_of(r)) * std::size_t(count) * 2, slot,
                                           rank.stream);
                    place(r);
                }
            });
        }
    }

    // The read of the last `logit_rows` columns of `rank`'s stack through `mixer` (the rank's
    // final mixer), or of each branch's last column in a branch pass, which copies those columns
    // to the front of the stack: BF16 [hidden, columns] in rank.mixed.
    Tensor head_input(std::span<const Part> parts, RankState& rank, const HcPlan& mixer,
                      std::int32_t t, std::uint32_t logit_rows) {
        const auto h                   = static_cast<std::int32_t>(config.hidden_size);
        const auto hc                  = static_cast<std::int32_t>(config.hc_count);
        const std::size_t first_branch = branch_capture != nullptr ? 1 : 0;
        const auto n                   = static_cast<std::int32_t>(logit_rows);
        if (branch_origin != nullptr) {
            // Each branch's last column, to the front of the stack in branch order. A branch's
            // last column lies at or past its index, so no copy overwrites a later one's source.
            const std::size_t bytes = std::size_t(hc) * h * 4;
            for (std::size_t b = 0; b + first_branch < parts.size(); ++b) {
                const Part& part       = parts[b + first_branch];
                const std::size_t last = std::size_t(part.column + part.count - 1);
                if (last == b) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(rank.stack + b * std::size_t(hc) * h,
                                           rank.stack + last * std::size_t(hc) * h, bytes,
                                           cudaMemcpyDeviceToDevice, rank.stream));
            }
        }
        const std::size_t first_row = branch_origin != nullptr ? 0 : std::size_t(t - n);
        const Tensor last(rank.stack + std::size_t(hc) * h * first_row, DType::FP32, {h, hc, n});
        Tensor head_mixed(rank.mixed, DType::BF16, {h, n});
        auto scope = rank.workspace->scope();
        hc_read(last, nullptr, mixer.weights(), *rank.workspace, head_mixed, nullptr, rank.stream);
        return head_mixed;
    }

    // Tensor parallelism: one segment on every rank. Each rank runs every layer over its replica
    // of the stack. A layer's mixer and its experts each end in an exchange of the ranks' FP32
    // partials (TensorParallelExchange), whose rank-order sum every rank stores in rank.y: the
    // mixer's rounded to BF16, as one device's output projection stores it, the experts' in FP32.
    // The hyper-connections, the PLE and the router run on every rank from equal inputs, so the
    // replicas stay equal; every rank runs its run of the shared expert and projects its rows of
    // the head (run_divided_head). The other ranks' streams fork from rank 0's and join it again,
    // so a captured segment spans every rank.
    void run_tensor_segment(std::span<const Part> parts, const Segment& segment, std::int32_t t,
                            std::uint32_t logit_rows) {
        if (const std::vector<ColumnRun> pieces = tensor_pieces(parts, t); !pieces.empty()) {
            run_tensor_pieces(parts.front(), segment, t, logit_rows, pieces);
            return;
        }
        const auto h                     = static_cast<std::int32_t>(config.hidden_size);
        const auto hc                    = static_cast<std::int32_t>(config.hc_count);
        const std::size_t n              = this->parts();
        const std::size_t bytes          = std::size_t(h) * std::size_t(t) * 4;
        const std::size_t first_branch   = branch_capture != nullptr ? 1 : 0;
        TensorParallelExchange& exchange = *tensor_exchange;
        const auto on = [&](std::size_t r, const auto& f) {
            RankBinding bind(device, r);
            f(ranks[r]);
        };
        on(0, [&](RankState& rank) { CUDA_CHECK(cudaEventRecord(rank.fork, rank.stream)); });
        for (std::size_t r = 1; r < n; ++r) {
            on(r, [&](RankState& rank) {
                CUDA_CHECK(cudaStreamWaitEvent(rank.stream, ranks[0].fork, 0));
            });
        }
        // One exchange: ranks [0, contributors) write their partials, every rank stores the sum.
        const TensorParallelPartials partials =
            prompt_pass ? options.tensor_parallel_prompt_partials : TensorParallelPartials::Fp32;
        const auto exchange_step = [&](std::size_t contributors, TensorParallelSum sum,
                                       const auto& partial) {
            const std::size_t slot = exchange_next;
            exchange_next ^= 1U;
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    const bool contributes = r < contributors;
                    if (contributes) { partial(r, rank, exchange.partial(r, slot)); }
                    exchange.publish(r, slot, contributes ? bytes : 0, rank.y, rank.stream, sum, {},
                                     partials);
                });
            }
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    exchange.reduce(r, slot, rank.y, std::int64_t(h) * t, contributors, rank.stream,
                                    sum, {}, partials);
                });
            }
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    exchange.complete(r, slot, rank.y, std::int64_t(h) * t, rank.stream, sum, {},
                                      partials);
                });
            }
        };
        const auto stack_of = [&](RankState& rank) {
            return Tensor(rank.stack, DType::FP32, {h, hc, t});
        };
        const auto mixed_of = [&](RankState& rank) {
            return Tensor(rank.mixed, DType::BF16, {h, t});
        };
        const auto inject_of = [&](RankState& rank) {
            return Tensor(rank.inject, DType::FP32, {hc, t});
        };
        if (segment.embed) {
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    Tensor mixed = mixed_of(rank);
                    Tensor stack = stack_of(rank);
                    embed(rank, t, mixed);
                    ops::hyper_connection_expand(mixed, stack, rank.stream);
                });
            }
        }
        // A layer's MoE output is written into the stack by the next layer's read, unless the PLE
        // comes between.
        bool pending = false;
        for (std::size_t i = segment.begin; i < segment.end; ++i) {
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    const LayerPlan& plan = plan_of(r, i);
                    Tensor stack          = stack_of(rank);
                    Tensor mixed          = mixed_of(rank);
                    Tensor inject         = inject_of(rank);
                    const Tensor moe_out(rank.y, DType::FP32, {h, t});
                    bool write_read = pending;
                    if (loop_enters(plan)) {
                        if (write_read) {
                            ops::hyper_connection_write(stack, moe_out, inject, rank.stream);
                        }
                        write_read = false;
                        loop_enter(plan, rank, rank.stack, t, rank.loop);
                    }
                    if (plan.ple) {
                        if (write_read) {
                            ops::hyper_connection_write(stack, moe_out, inject, rank.stream);
                        }
                        write_read = false;
                        for (std::size_t k = 0; k < parts.size(); ++k) {
                            LayerState& state = state_of(*parts[k].sequence, r, i);
                            if (k > first_branch) {
                                restore_branch_layer(state, state_slot(i, r), rank, kPleRegions);
                            }
                            run_ple(plan, state, rank, parts[k]);
                            if (k == 0) {
                                capture_branch_layer(state, state_slot(i, r), rank, kPleRegions);
                            }
                        }
                    }
                    auto scope = rank.workspace->scope();
                    if (write_read) {
                        ops::hyper_connection_write_read(
                            stack, moe_out, inject, plan.attn_hc.weights(prompt_weights()),
                            config.rms_norm_eps, *rank.workspace, mixed, &inject, rank.stream,
                            hc_order());
                    } else {
                        ops::hyper_connection_read(stack, plan.attn_hc.weights(prompt_weights()),
                                                   config.rms_norm_eps, *rank.workspace, mixed,
                                                   &inject, rank.stream, hc_order());
                    }
                });
            }
            // Every rank runs its key heads of a Gated DeltaNet layer; the ranks holding KV heads
            // of a sparse-attention layer run those.
            const std::size_t mixers = layers[i].gdn ? n : model.attention_ranks();
            if (kv_only_pass && i + 1 == layers.size()) {
                // A K/V-only last layer: the ranks holding its KV heads append the pass's keys,
                // values and indexer keys, and no exchange follows.
                for (std::size_t r = 0; r < mixers; ++r) {
                    on(r, [&](RankState& rank) {
                        run_mixer(
                            plan_of(r, i), i, rank, parts, t, state_slot(i, r),
                            [&](const Part& part) -> LayerState& {
                                return state_of(*part.sequence, r, i);
                            },
                            nullptr, true);
                    });
                }
                pending = false;
                break;
            }
            exchange_step(mixers, TensorParallelSum::StoreBf16,
                          [&](std::size_t r, RankState& rank, float* partial) {
                              run_mixer(plan_of(r, i), i, rank, parts, t, state_slot(i, r),
                                        [&](const Part& part) -> LayerState& {
                                            return state_of(*part.sequence, r, i);
                                        },
                                        partial);
                          });
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    Tensor stack  = stack_of(rank);
                    Tensor mixed  = mixed_of(rank);
                    Tensor inject = inject_of(rank);
                    auto scope    = rank.workspace->scope();
                    if (options.directions) {
                        rank.directions.project(layers[i].layer, DirectionSite::Attention, rank.y,
                                                true, t, rank.lanes, 0, rank.stream);
                    }
                    ops::hyper_connection_write_read(
                        stack, Tensor(rank.y, DType::BF16, {h, t}), inject,
                        plan_of(r, i).mlp_hc.weights(prompt_weights()), config.rms_norm_eps,
                        *rank.workspace, mixed, &inject, rank.stream, hc_order());
                });
            }
            exchange_step(n, TensorParallelSum::StoreFp32,
                          [&](std::size_t r, RankState& rank, float* partial) {
                              run_moe_share(plan_of(r, i), rank, i, partial,
                                            ColumnRun{.column = 0, .count = t});
                          });
            if (options.directions) {
                for (std::size_t r = 0; r < n; ++r) {
                    on(r, [&](RankState& rank) {
                        rank.directions.project(layers[i].layer, DirectionSite::FeedForward, rank.y,
                                                false, t, rank.lanes, 0, rank.stream);
                    });
                }
            }
            pending = true;
            if (loop_exits(layers[i])) {
                // Every replica completes its stack and takes the adapter's step.
                for (std::size_t r = 0; r < n; ++r) {
                    on(r, [&](RankState& rank) {
                        Tensor stack  = stack_of(rank);
                        Tensor inject = inject_of(rank);
                        ops::hyper_connection_write(stack, Tensor(rank.y, DType::FP32, {h, t}),
                                                    inject, rank.stream);
                        loop_exit(plan_of(r, i), rank, rank.stack, t, rank.loop,
                                  pass_lanes(rank, 0, t));
                    });
                }
                pending = false;
            }
            if (taps(i)) {
                // Every replica completes its stack; rank 0, the head rank, keeps the features.
                for (std::size_t r = 0; r < n && pending; ++r) {
                    on(r, [&](RankState& rank) {
                        Tensor stack  = stack_of(rank);
                        Tensor inject = inject_of(rank);
                        ops::hyper_connection_write(stack, Tensor(rank.y, DType::FP32, {h, t}),
                                                    inject, rank.stream);
                    });
                }
                pending = false;
                on(0, [&](RankState& rank) { capture_tap(rank, rank.stack, i); });
            }
        }
        for (std::size_t r = 0; r < n && pending; ++r) {
            on(r, [&](RankState& rank) {
                Tensor stack  = stack_of(rank);
                Tensor inject = inject_of(rank);
                ops::hyper_connection_write(stack, Tensor(rank.y, DType::FP32, {h, t}), inject,
                                            rank.stream);
            });
        }
        if (segment.head && prompt_pass && logit_rows > std::uint32_t(head_columns)) {
            on(0, [&](RankState& rank) { run_whole_head(parts, rank, t, logit_rows); });
        } else if (segment.head && logit_rows > 0) {
            run_divided_head(parts, t, logit_rows);
        }
        for (std::size_t r = 1; r < n; ++r) {
            on(r, [&](RankState& rank) { CUDA_CHECK(cudaEventRecord(rank.join, rank.stream)); });
            on(0, [&](RankState& rank) {
                CUDA_CHECK(cudaStreamWaitEvent(rank.stream, ranks[r].join, 0));
            });
        }
    }

    // The pieces of a tensor-parallel pass over one prompt chunk of `t` columns: kTensorPieceColumns
    // each from the chunk's first column, the last one the rest. None for a chunk no wider than one
    // piece, BF16 or 8-bit prompt partials (no mixer_out plane), several parts, a verification, a
    // branch pass or a media prompt (whose three-axis positions hold the whole chunk).
    [[nodiscard]] std::vector<ColumnRun> tensor_pieces(std::span<const Part> parts,
                                                       std::int32_t t) const {
        if (parts.size() != 1 || verifying || branch_origin != nullptr ||
            branch_capture != nullptr || mrope || ranks.front().mixer_out == nullptr ||
            t <= kTensorPieceColumns) {
            return {};
        }
        std::vector<ColumnRun> pieces;
        for (std::int32_t column = 0; column < t; column += kTensorPieceColumns) {
            pieces.push_back(
                {.column = column, .count = std::min(kTensorPieceColumns, t - column)});
        }
        return pieces;
    }

    // run_tensor_segment over one prompt chunk in `pieces` (tensor_pieces): each exchange crosses a
    // piece at a time on the ranks' side streams while their compute streams run the next piece
    // (Pieces in core/tensor_parallel.h), and a rank's next step on a piece first takes back that
    // piece's exchange. A piece runs as a prompt chunk of its own columns does: its mixers carry the
    // Gated DeltaNet, convolution and indexer states and the PLE history on to the next piece, its
    // sparse attention reads the keys up to its own last position, and its experts route and run its
    // own tokens; so the chunk gives what chunks of the pieces' widths give. The mixer's exchange
    // stores into rank.mixer_out, the experts' into rank.y, which a later piece's mixer output
    // there would overlap.
    void run_tensor_pieces(const Part& whole, const Segment& segment, std::int32_t t,
                           std::uint32_t logit_rows, std::span<const ColumnRun> pieces) {
        const auto h                     = static_cast<std::int32_t>(config.hidden_size);
        const auto hc                    = static_cast<std::int32_t>(config.hc_count);
        const std::size_t n              = this->parts();
        TensorParallelExchange& exchange = *tensor_exchange;
        const auto on = [&](std::size_t r, const auto& f) {
            RankBinding bind(device, r);
            f(ranks[r]);
        };
        std::vector<Part> parts;
        for (const ColumnRun& run : pieces) {
            parts.push_back(Part{.sequence = whole.sequence,
                                 .column   = run.column,
                                 .count    = run.count,
                                 .offset   = whole.offset + std::uint32_t(run.column)});
        }
        const auto stack_of = [&](RankState& rank, const ColumnRun& run) {
            return Tensor(rank.stack + std::size_t(hc) * std::size_t(h) * std::size_t(run.column),
                          DType::FP32, {h, hc, run.count});
        };
        const auto mixed_of = [&](RankState& rank, const ColumnRun& run) {
            return Tensor(columns(rank.mixed, h, run.column, 2), DType::BF16, {h, run.count});
        };
        const auto inject_of = [&](RankState& rank, const ColumnRun& run) {
            return Tensor(rank.inject + std::size_t(hc) * std::size_t(run.column), DType::FP32,
                          {hc, run.count});
        };
        const auto moe_out_of = [&](RankState& rank, const ColumnRun& run) {
            return Tensor(static_cast<float*>(rank.y) + std::size_t(h) * std::size_t(run.column),
                          DType::FP32, {h, run.count});
        };
        const auto mixer_out_of = [&](RankState& rank, const ColumnRun& run) {
            return Tensor(columns(rank.mixer_out, h, run.column, 2), DType::BF16, {h, run.count});
        };
        on(0, [&](RankState& rank) { CUDA_CHECK(cudaEventRecord(rank.fork, rank.stream)); });
        for (std::size_t r = 1; r < n; ++r) {
            on(r, [&](RankState& rank) {
                CUDA_CHECK(cudaStreamWaitEvent(rank.stream, ranks[0].fork, 0));
            });
        }
        // Whether the pieces' last exchanges may still be crossing.
        bool crossing        = false;
        const auto take_back = [&](std::size_t r, RankState& rank, std::size_t p) {
            if (crossing) {
                CUDA_CHECK(cudaStreamWaitEvent(rank.stream, exchange.piece_done(r, p), 0));
            }
        };
        // One exchange in pieces: every rank takes back piece p's last exchange and runs
        // `compute(r, rank, p, partial)`, ranks [0, contributors) their share into `partial`, then
        // hands the piece to its side stream, which publishes, reduces and completes it into the
        // piece's columns of `out(rank, run)`, the output plane.
        const TensorParallelPartials partials =
            prompt_pass ? options.tensor_parallel_prompt_partials : TensorParallelPartials::Fp32;
        const auto piece_step = [&](std::size_t contributors, TensorParallelSum sum,
                                    const auto& out, const auto& compute) {
            const std::size_t slot = exchange_next;
            exchange_next ^= 1U;
            for (std::size_t p = 0; p < pieces.size(); ++p) {
                const ColumnRun& run      = pieces[p];
                const std::int64_t values = std::int64_t(h) * run.count;
                const TensorParallelPiece fence{.index  = p,
                                                .offset = std::int64_t(h) * run.column};
                for (std::size_t r = 0; r < n; ++r) {
                    on(r, [&](RankState& rank) {
                        take_back(r, rank, p);
                        const bool contributes = r < contributors;
                        compute(r, rank, p, contributes ? exchange.partial(r, slot) : nullptr);
                        const cudaStream_t side = exchange.side_stream(r);
                        CUDA_CHECK(cudaEventRecord(exchange.piece_ready(r, p), rank.stream));
                        CUDA_CHECK(cudaStreamWaitEvent(side, exchange.piece_ready(r, p), 0));
                        exchange.publish(r, slot, contributes ? std::size_t(values) * 4 : 0,
                                         out(rank, run), side, sum, fence, partials);
                    });
                }
                for (std::size_t r = 0; r < n; ++r) {
                    on(r, [&](RankState& rank) {
                        exchange.reduce(r, slot, out(rank, run), values, contributors,
                                        exchange.side_stream(r), sum, fence, partials);
                    });
                }
                for (std::size_t r = 0; r < n; ++r) {
                    on(r, [&](RankState& rank) {
                        const cudaStream_t side = exchange.side_stream(r);
                        exchange.complete(r, slot, out(rank, run), values, side, sum, fence,
                                          partials);
                        CUDA_CHECK(cudaEventRecord(exchange.piece_done(r, p), side));
                    });
                }
            }
            crossing = true;
        };
        const auto mixer_plane = [&](RankState& rank, const ColumnRun& run) -> void* {
            return mixer_out_of(rank, run).data;
        };
        const auto moe_plane = [&](RankState& rank, const ColumnRun& run) -> void* {
            return moe_out_of(rank, run).data;
        };
        if (segment.embed) {
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    Tensor mixed(rank.mixed, DType::BF16, {h, t});
                    Tensor stack(rank.stack, DType::FP32, {h, hc, t});
                    embed(rank, t, mixed);
                    ops::hyper_connection_expand(mixed, stack, rank.stream);
                });
            }
        }
        // Every piece's experts' output, which the next layer's read writes into its stack unless
        // the PLE comes between.
        bool pending = false;
        for (std::size_t i = segment.begin; i < segment.end; ++i) {
            // Every rank runs its key heads of a Gated DeltaNet layer; the ranks holding KV heads
            // of a sparse-attention layer run those.
            const std::size_t mixers = layers[i].gdn ? n : model.attention_ranks();
            if (kv_only_pass && i + 1 == layers.size()) {
                // A K/V-only last layer: piece by piece, once its experts' exchange is back, the
                // ranks holding the layer's KV heads read the piece's MoE input and append its
                // keys, values and indexer keys; no exchange follows.
                for (std::size_t p = 0; p < pieces.size(); ++p) {
                    for (std::size_t r = 0; r < mixers; ++r) {
                        on(r, [&](RankState& rank) {
                            const ColumnRun& run  = pieces[p];
                            const LayerPlan& plan = plan_of(r, i);
                            Tensor stack          = stack_of(rank, run);
                            Tensor mixed          = mixed_of(rank, run);
                            Tensor inject         = inject_of(rank, run);
                            take_back(r, rank, p);
                            bool write_read = pending;
                            if (loop_enters(plan)) {
                                if (write_read) {
                                    ops::hyper_connection_write(stack, moe_out_of(rank, run),
                                                                inject, rank.stream);
                                }
                                write_read = false;
                                loop_enter(plan, rank, static_cast<float*>(stack.data), run.count,
                                           rank.loop.at(run.column));
                            }
                            {
                                auto scope = rank.workspace->scope();
                                if (write_read) {
                                    ops::hyper_connection_write_read(
                                        stack, moe_out_of(rank, run), inject,
                                        plan.attn_hc.weights(prompt_weights()), config.rms_norm_eps,
                                        *rank.workspace, mixed, &inject, rank.stream, hc_order());
                                } else {
                                    ops::hyper_connection_read(
                                        stack, plan.attn_hc.weights(prompt_weights()),
                                        config.rms_norm_eps, *rank.workspace, mixed, &inject,
                                        rank.stream, hc_order());
                                }
                            }
                            run_mixer(
                                plan, i, rank, std::span<const Part>(&parts[p], 1), t,
                                state_slot(i, r),
                                [&](const Part& part) -> LayerState& {
                                    return state_of(*part.sequence, r, i);
                                },
                                nullptr, true);
                        });
                    }
                }
                pending = false;
                break;
            }
            piece_step(
                mixers, TensorParallelSum::StoreBf16, mixer_plane,
                [&](std::size_t r, RankState& rank, std::size_t p, float* partial) {
                    const ColumnRun& run  = pieces[p];
                    const LayerPlan& plan = plan_of(r, i);
                    Tensor stack          = stack_of(rank, run);
                    Tensor mixed          = mixed_of(rank, run);
                    Tensor inject         = inject_of(rank, run);
                    bool write_read       = pending;
                    if (loop_enters(plan)) {
                        if (write_read) {
                            ops::hyper_connection_write(stack, moe_out_of(rank, run), inject,
                                                        rank.stream);
                        }
                        write_read = false;
                        loop_enter(plan, rank, static_cast<float*>(stack.data), run.count,
                                   rank.loop.at(run.column));
                    }
                    if (plan.ple) {
                        if (write_read) {
                            ops::hyper_connection_write(stack, moe_out_of(rank, run), inject,
                                                        rank.stream);
                        }
                        write_read = false;
                        run_ple(plan, state_of(*whole.sequence, r, i), rank, parts[p]);
                    }
                    {
                        auto scope = rank.workspace->scope();
                        if (write_read) {
                            ops::hyper_connection_write_read(stack, moe_out_of(rank, run), inject,
                                                             plan.attn_hc.weights(prompt_weights()),
                                                             config.rms_norm_eps, *rank.workspace,
                                                             mixed, &inject, rank.stream, hc_order());
                        } else {
                            ops::hyper_connection_read(
                                stack, plan.attn_hc.weights(prompt_weights()), config.rms_norm_eps,
                                *rank.workspace, mixed, &inject, rank.stream, hc_order());
                        }
                    }
                    if (partial == nullptr) { return; }
                    run_mixer(plan, i, rank, std::span<const Part>(&parts[p], 1), t,
                              state_slot(i, r),
                              [&](const Part& part) -> LayerState& {
                                  return state_of(*part.sequence, r, i);
                              },
                              partial);
                });
            piece_step(n, TensorParallelSum::StoreFp32, moe_plane,
                       [&](std::size_t r, RankState& rank, std::size_t p, float* partial) {
                           const ColumnRun& run = pieces[p];
                           Tensor stack         = stack_of(rank, run);
                           Tensor mixed         = mixed_of(rank, run);
                           Tensor inject        = inject_of(rank, run);
                           {
                               auto scope = rank.workspace->scope();
                               if (options.directions) {
                                   rank.directions.project(
                                       layers[i].layer, DirectionSite::Attention,
                                       mixer_out_of(rank, run).data, true, run.count,
                                       rank.lanes + run.column, 0, rank.stream);
                               }
                               ops::hyper_connection_write_read(
                                   stack, mixer_out_of(rank, run), inject,
                                   plan_of(r, i).mlp_hc.weights(prompt_weights()),
                                   config.rms_norm_eps, *rank.workspace, mixed, &inject,
                                   rank.stream, hc_order());
                           }
                           run_moe_share(plan_of(r, i), rank, i, partial, run);
                       });
            if (options.directions) {
                for (std::size_t p = 0; p < pieces.size(); ++p) {
                    for (std::size_t r = 0; r < n; ++r) {
                        on(r, [&](RankState& rank) {
                            take_back(r, rank, p);
                            const auto& run = pieces[p];
                            rank.directions.project(layers[i].layer, DirectionSite::FeedForward,
                                                    moe_out_of(rank, run).data, false, run.count,
                                                    rank.lanes + run.column, 0, rank.stream);
                        });
                    }
                }
            }
            pending = true;
            if (loop_exits(layers[i])) {
                // Every replica completes each piece's stack and takes the adapter's step.
                for (std::size_t p = 0; p < pieces.size(); ++p) {
                    for (std::size_t r = 0; r < n; ++r) {
                        on(r, [&](RankState& rank) {
                            const ColumnRun& run = pieces[p];
                            take_back(r, rank, p);
                            Tensor stack  = stack_of(rank, run);
                            Tensor inject = inject_of(rank, run);
                            ops::hyper_connection_write(stack, moe_out_of(rank, run), inject,
                                                        rank.stream);
                            loop_exit(plan_of(r, i), rank, static_cast<float*>(stack.data),
                                      run.count, rank.loop.at(run.column),
                                      pass_lanes(rank, run.column, run.count));
                        });
                    }
                }
                pending = false;
            }
            if (taps(i)) {
                // Every replica completes its stack; rank 0, the head rank, keeps the features.
                for (std::size_t p = 0; p < pieces.size() && pending; ++p) {
                    for (std::size_t r = 0; r < n; ++r) {
                        on(r, [&](RankState& rank) {
                            take_back(r, rank, p);
                            Tensor stack  = stack_of(rank, pieces[p]);
                            Tensor inject = inject_of(rank, pieces[p]);
                            ops::hyper_connection_write(stack, moe_out_of(rank, pieces[p]), inject,
                                                        rank.stream);
                        });
                    }
                }
                pending = false;
                on(0, [&](RankState& rank) { capture_tap(rank, rank.stack, i); });
            }
        }
        // Each compute stream takes its pieces' last exchanges back before the segment ends.
        for (std::size_t p = 0; p < pieces.size(); ++p) {
            for (std::size_t r = 0; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    take_back(r, rank, p);
                    if (!pending) { return; }
                    Tensor stack  = stack_of(rank, pieces[p]);
                    Tensor inject = inject_of(rank, pieces[p]);
                    ops::hyper_connection_write(stack, moe_out_of(rank, pieces[p]), inject,
                                                rank.stream);
                });
            }
        }
        const std::span<const Part> chunk(&whole, 1);
        if (segment.head && prompt_pass && logit_rows > std::uint32_t(head_columns)) {
            on(0, [&](RankState& rank) { run_whole_head(chunk, rank, t, logit_rows); });
        } else if (segment.head && logit_rows > 0) {
            run_divided_head(chunk, t, logit_rows);
        }
        for (std::size_t r = 1; r < n; ++r) {
            on(r, [&](RankState& rank) { CUDA_CHECK(cudaEventRecord(rank.join, rank.stream)); });
            on(0, [&](RankState& rank) {
                CUDA_CHECK(cudaStreamWaitEvent(rank.stream, ranks[r].join, 0));
            });
        }
    }

    // A rank's share of a layer's experts under tensor parallelism, for the pass's columns `run`
    // (every column, or a prompt piece's). Every rank routes the call itself from the same MoE
    // input, runs the routed pairs of its experts and its run of the shared expert into a 2^-32
    // fixed-point part, and stores the part in those columns of its FP32 `partial` [hidden, t].
    void run_moe_share(const LayerPlan& plan, RankState& rank, std::size_t index, float* partial,
                       const ColumnRun& run) {
        if (plan.dense) {
            const auto h = static_cast<std::int32_t>(config.hidden_size);
            Tensor y(partial + std::size_t(h) * std::size_t(run.column), DType::FP32,
                     {h, run.count});
            run_dense(*plan.dense, rank,
                      Tensor(columns(rank.mixed, h, run.column, 2), DType::BF16, {h, run.count}),
                      y);
            return;
        }
        const MoePlan& m     = plan.moe;
        WorkspaceArena& ws   = *rank.workspace;
        const cudaStream_t s = rank.stream;
        const auto h         = static_cast<std::int32_t>(config.hidden_size);
        const auto top       = static_cast<std::int32_t>(config.num_experts_per_tok);
        const bool first     = rank.rank == 0;
        const std::int32_t n = run.count;
        const Tensor mixed(columns(rank.mixed, h, run.column, 2), DType::BF16, {h, n});
        // Rank 0's routes are the ones the route records keep.
        Tensor ids(columns(first ? route_records[index] : static_cast<void*>(rank.route_ids), top,
                           run.column, 4),
                   DType::I32, {top, n});
        Tensor weights(columns(rank.route_weights, top, run.column, 4), DType::FP32, {top, n});
        Tensor shared(rank.route_shared + run.column, DType::FP32, {n});
        route_call(plan, mixed, rank, ids, weights, shared);
        Tensor y(partial + std::size_t(h) * std::size_t(run.column), DType::FP32, {h, n});
        {
            // A plan that runs its shared expert itself adds its run of it after the part.
            const Tensor* const with_shared = plan.own_shared() ? nullptr : &shared;
            auto scope   = ws.scope();
            Tensor fixed = ws.alloc(DType::I64, {h, n});
            if (m.latent) {
                ops::moe_latent_gguf_part(mixed, ids, weights, with_shared, m.latent_banks(),
                                          static_cast<std::int32_t>(m.group_begin),
                                          static_cast<std::int32_t>(m.group_end), ws, fixed, s,
                                          &rank.side);
            } else {
                ops::moe_experts_gguf_part(mixed, ids, weights, with_shared, m.banks(),
                                           static_cast<std::int32_t>(m.expert_begin),
                                           static_cast<std::int32_t>(m.expert_end), ws, fixed, s,
                                           &rank.side);
            }
            ops::moe_experts_gguf_combine(std::span<const Tensor>(&fixed, 1), y, s);
        }
        if (plan.own_shared()) { add_shared_expert(plan, rank, mixed, shared, y); }
    }

    // Whether a pass over `parts`, `t` tokens in all (a decode step, or a verification while
    // `verifying`), runs from the graphs of `shape`, a graph per segment: false at the shape's
    // first run, else they are captured, or updated, for the parts' sequences (PassGraphs).
    bool bind_segments(PassGraphs& shape, std::span<const Segment> plan,
                       std::span<const Part> parts, std::int32_t t) {
        if (shape.eager || (shape.graphs.empty() && shape.runs++ == 0)) { return false; }
        if (bound_batch(shape, parts)) { return true; }
        shape.segment_plan = plan;
        shape.graphs.resize(plan.size());
        for (std::size_t i = 0; i < plan.size(); ++i) {
            const Segment& segment = plan[i];
            RankBinding bind(device, segment.rank);
            DecodeGraphDefinition definition;
            definition.capture(ranks[segment.rank].stream, [&] {
                std::optional<pdl::ArchScope> dependents;
                if (!plain_graphs()) { dependents.emplace(); }
                run_segment(parts, segment, t, std::uint32_t(t));
            });
            if (shape.graphs[i].ready()) {
                shape.graphs[i].update(definition);
            } else {
                shape.graphs[i].instantiate(definition);
            }
        }
        shape.batch.clear();
        for (const Part& part : parts) { shape.batch.push_back(part.sequence); }
        return true;
    }

    // Whether a prompt pass that leaves no logits may run its last layer K/V-only: the layer is a
    // sparse-attention one, no DFlash2 tap reads it, and no MTP block follows the prompt over the
    // final stacks (mtp_catch_up reads every chunk's).
    [[nodiscard]] bool kv_only_allowed(bool taps_kept = true) const noexcept {
        return !mtp && !layers.empty() && layers.back().qsa &&
               (!drafter || !taps_kept || tap_of[layers.size() - 1] < 0);
    }

    // `none`: the call may leave no logits (a prompt step's).
    void check_tokens(std::span<const std::int32_t> tokens, std::uint32_t logit_rows,
                      bool none = false) const {
        if (tokens.empty() || tokens.size() > options.prefill_chunk) {
            throw std::invalid_argument("qwen4_exp forward: 1..prefill_chunk tokens per call");
        }
        if ((logit_rows == 0 && !none) || logit_rows > tokens.size() ||
            logit_rows > max_logit_rows) {
            throw std::invalid_argument("qwen4_exp forward: invalid logit rows");
        }
        for (const auto token : tokens) {
            if (token < 0 || std::uint32_t(token) >= config.vocab_size) {
                throw std::invalid_argument("qwen4_exp forward: token outside the vocabulary");
            }
        }
    }

    // One pass over `parts`, whose tokens are `tokens` in column order. A pass of one part, a
    // decode step or a verification of up to kVectorTokens tokens, runs from its shape's graphs,
    // and so does a verification of several at a width of plan_batch_widths().
    void pass(std::span<const Part> parts, std::span<const std::int32_t> tokens,
              std::uint32_t logit_rows) {
        const auto t = static_cast<std::int32_t>(tokens.size());
        followed     = {};
        for (const Part& part : parts) {
            if (part.sequence->position + part.offset + std::uint32_t(part.count) >
                reach(*part.sequence)) {
                throw std::invalid_argument(
                    "qwen4_exp forward: the sequence exceeds max_context or its context pages");
            }
        }
        pass_slots.assign(tokens.size(), 0);
        for (const Part& part : parts) {
            std::fill_n(pass_slots.begin() + part.column, part.count,
                        static_cast<std::int32_t>(part.sequence->slot));
        }
        for (RankState& rank : ranks) { rank.part_slots_staged = false; }
        // Captured graph replays do not run the host-side qsa_part bookkeeping.
        // Never reuse a TP staging tag from an earlier pass.
        if (tensor() && stream_slots != 0) {
            for (auto& rank : ranks) {
                rank.kv_staged = nullptr;
                rank.kv_staged_end = 0;
            }
        }
        settle_routes();
        // A copy queued for an earlier pass may predate the cache's last swaps.
        forget_prefetches();
        const bool wide = t > kVectorTokens && !served_by_misses(t);
        if (!wide) { settle_reach(); }
        for (const Part& part : parts) {
            ensure_reach(part.sequence->slot,
                         part.sequence->position + part.offset + std::uint32_t(part.count));
        }
        place_pools(wide);
        if (stream) {
            stream->give_back(0);
            // The tables the misses split by, before the pass (and outside its capture).
            if (misses) {
                stream->publish();
                stream_misses_queued = true;
            }
        }
        if (hybrid) { hybrid->begin(cancelled, !warming); }
        for (const Segment& segment : segments) {
            for (std::size_t r = 0; segment.rows && r < ranks.size(); ++r) {
                if (r != segment.rank && !tensor()) { continue; }
                ranks[r].projected = rows_aside(t) ? &plan_of(r, segment.begin) : nullptr;
            }
        }
        stage_inputs(parts, tokens);
        // Disk-resident experts need the host between a layer's routing and its experts, so their
        // passes stay eager unless a misses service stages the experts. A verification of one
        // sequence replays its graphs while its experts take the vector products. Native host
        // experts coordinate with their supervisor through captured handshakes.
        // Staged misses keep disk experts' decode and verification free of host synchronization.
        const bool host_free = !stream || misses;
        // A K/V-only pass runs eagerly: the decode graphs end in the head.
        const bool decode_graph = options.cuda_graphs && t == 1 && host_free && !verifying &&
                                  branch_origin == nullptr && !kv_only_pass &&
                                  !(config.hc_prefill_inject && prompt_pass);
        // Long copies use the widest round. Capture the ordinary copy width too, so a
        // short match or a rejection does not switch the next full round to eager execution.
        const bool verify_graph =
            options.cuda_graphs && verifying && parts.size() == 1 && host_free &&
            (t <= kVectorTokens ||
             (exact_wide && (std::uint32_t(t) == verify_width ||
                             std::uint32_t(t) == kAutomaticLookupDrafts + 1))) &&
            branch_origin == nullptr;
        // Several sequences verified at one width replay the graphs of the widths that
        // plan_batch_widths() captured.
        const auto batched = options.cuda_graphs && verifying && parts.size() > 1 &&
                                     std::all_of(parts.begin(), parts.end(),
                                                 [&](const Part& part) {
                                                     return part.count == parts.front().count;
                                                 })
                                 ? batch_verify_graphs.find({parts.size(), parts.front().count})
                                 : batch_verify_graphs.end();
        if (misses) { misses->keep_alive(); }
        // Every segment of a tensor-parallel pass makes an even number of exchanges, so each one,
        // captured or not, starts in slot 0.
        exchange_next     = 0;
        PassGraphs* shape = decode_graph   ? &decode_graphs
                            : verify_graph ? &verify_graphs.at(std::size_t(t))
                            : batched != batch_verify_graphs.end() ? &batched->second
                                                                   : nullptr;
        if (!plain_groups.empty() && !shape && !verifying && !prompt_pass && !branch_origin &&
            !kv_only_pass && parts.size() == static_cast<std::size_t>(t)) {
            const auto group = parts.front().sequence->slot / kVectorTokens;
            if (group < plain_groups.size()) {
                auto& candidate = plain_groups[group];
                if (warming || bound_batch(candidate, parts)) { shape = &candidate; }
            }
        }
        const bool short_verify = verify_graph && !short_verify_segments.empty() &&
                                  served_by_misses(t) && misses->service_submits(t);
        const std::span<const Segment> plan = short_verify ? short_verify_segments : segments;
        seal_appends                        = !verifying && shape == nullptr;
        const bool replay = shape != nullptr && bind_segments(*shape, plan, parts, t);
        for (std::size_t i = 0; i < plan.size(); ++i) {
            const Segment& segment = plan[i];
            if (i > 0 && plan[i - 1].rank != segment.rank) {
                cross(plan[i - 1].rank, segment.rank, t);
            }
            RankBinding bind(device, segment.rank);
            // Under tensor parallelism every rank runs the PLE layer and takes its rows.
            for (std::size_t r = 0; segment.rows && table && r < ranks.size(); ++r) {
                if (r != segment.rank && !tensor()) { continue; }
                RankBinding rows(device, r);
                if (ranks[r].projected != nullptr) {
                    project_rows(parts, ranks[r]);
                } else {
                    stage_rows(ranks[r]);
                }
            }
            if (replay) {
                if (tensor()) { fence_uploads(segment.rank); }
                shape->graphs[i].launch(ranks[segment.rank].stream);
            } else {
                run_segment(parts, segment, t, logit_rows);
            }
        }
        if (hybrid) { hybrid->finish(); }
        if (exchange_next != 0) {
            throw std::logic_error("qwen4_exp: a tensor-parallel segment left an exchange unpaired");
        }
        // A verification commits its positions later (commit()).
        if (!verifying) {
            for (const Part& part : parts) {
                const std::uint32_t first = part.sequence->position;
                part.sequence->position += static_cast<std::uint32_t>(part.count);
                if (!seal_appends) {
                    seal_sequence(*part.sequence, first, part.sequence->position,
                                  [](const RankState& rank) { return rank.stream; });
                }
            }
        }
        record_routes(static_cast<std::uint32_t>(t), layers.size() - (kv_only_pass ? 1 : 0));
        // While a staged layer waits on the device for its missing experts, no other launch may
        // load a kernel lazily: loading can wait for the device to go idle, the waiting kernel for
        // the misses' service, and the service's own calls for the loader. The caller's next
        // kernels therefore follow a pass that may have waited.
        if (served_by_misses(t)) { synchronize_ranks(); }
    }

    // Whether the staged misses serve a pass of `t` tokens: a decode step, a verification up to
    // their widest call, the joint one of all sequences included, or a prompt chunk up to
    // prompt_miss_tokens. A wider pass copies its layers' missing experts into the slot pools
    // instead. Either way a call past kVectorTokens takes the matrix kernel, as over device banks.
    [[nodiscard]] bool served_by_misses(std::int32_t t) const {
        return misses && (t <= kVectorTokens || (verifying && std::uint32_t(t) <= miss_tokens) ||
                          std::uint32_t(t) <= prompt_miss_tokens);
    }

    // Whether a prompt chunk of `t` tokens takes the staged misses rather than the slot pool.
    [[nodiscard]] bool narrow_chunk(std::int32_t t) const {
        return t <= kVectorTokens || std::uint32_t(t) <= prompt_miss_tokens;
    }

    // Whether a span runs the experts of a chunk of `t` tokens in a call of its own (group_end):
    // a chunk the staged misses take (narrow_chunk), or one of up to lone_tokens.
    [[nodiscard]] bool lone_chunk(std::int32_t t) const {
        return narrow_chunk(t) || t <= lone_tokens;
    }

    // The widest chunk whose rows' arithmetic depends on the width of its expert call, in every
    // placement. ops::moe_experts_gguf and ops::moe_latent_gguf choose a call's kernels by its
    // width up to ops::kGgufMoeSplitTokens tokens, and GGUF IQ1_M routed experts take the matrix
    // kernel only once a call routes enough rows to each expert (gguf::iq1m_moe_matrix_pays): a
    // chunk that narrow has its rows' arithmetic only in a call of its own width, as forward()
    // runs it, while a wider chunk's rows take the kernels they take in a call of any width.
    [[nodiscard]] std::int32_t widest_lone_chunk() const {
        std::int32_t widest = ops::kGgufMoeSplitTokens;
        if (!options.iq1m_matrix) { return widest; }
        const std::int64_t per_token = config.num_experts_per_tok;
        const std::int64_t experts   = config.num_experts;
        const auto iq1m = [](const ExpertTable& table) { return table.format == QType::GGUF_IQ1_M; };
        for (const LayerPlan& plan : layers) {
            if (plan.dense || plan.moe.native || plan.moe.latent) { continue; }
            for (const bool gate_up : {true, false}) {
                const bool stored = gate_up ? iq1m(plan.moe.gate) || iq1m(plan.moe.up)
                                            : iq1m(plan.moe.down);
                if (!stored) { continue; }
                std::int32_t t = widest;
                while (t < std::int32_t(options.prefill_chunk) &&
                       !ops::gguf::iq1m_moe_matrix_pays(gate_up, (t + 1) * per_token, experts)) {
                    ++t;
                }
                widest = t;
            }
        }
        return widest;
    }

    // A graph replays after the work of the stream it is launched on, not after that of the other
    // ranks' streams, whose work in it hangs off that stream's fork: the inputs each other rank's
    // stream uploaded for the pass (ids, positions, RoPE positions, PLE rows) must be fenced in
    // first, or the graph can read the previous pass's.
    void fence_uploads(std::size_t launcher) {
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            if (r == launcher) { continue; }
            {
                RankBinding bind(device, r);
                CUDA_CHECK(cudaEventRecord(ranks[r].uploaded, ranks[r].stream));
            }
            RankBinding bind(device, launcher);
            CUDA_CHECK(cudaStreamWaitEvent(ranks[launcher].stream, ranks[r].uploaded, 0));
        }
    }

    void synchronize_ranks() {
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        }
    }

    // The tokens a prompt span takes, 0 without spans. Spans need one device and GGUF, latent or
    // streamed FP8 experts: a host layer's wide calls copy every uncached expert of the layer into
    // the pool, and a streamed layer's read the ones its slots lack, which the chunks before them in
    // the span left there; per span instead of per chunk. Device experts run a span's consecutive
    // chunks in one expert call (device_groups), so that several prompts read the layer's experts
    // once; their span is the widest that the memory left beside the caches holds
    // (allocate_device_span), which may be none. Dense Qwen4 has no experts to read once, and its
    // MLP runs per chunk: no spans.
    [[nodiscard]] std::uint32_t planned_span_tokens() const {
        if (options.dspine && model.dspine()->config().version == 2) { return 0; }
        const bool native = std::any_of(layers.begin(), layers.end(), [](const LayerPlan& plan) {
            return plan.moe.native && !plan.moe.streamed_fp8();
        });
        // One device: its segments split only where the PLE layer's rows arrive. A span runs on
        // rank 0 alone, so tensor parallelism, whose layers keep every rank on rank 0's segments,
        // feeds a prompt a chunk at a time, as pipeline stages do.
        const bool one_rank = std::all_of(segments.begin(), segments.end(),
                                          [](const Segment& segment) { return segment.rank == 0; });
        if (config.dense() || native || !one_rank || model.tensor_parallel()) { return 0; }
        const std::uint32_t tokens =
            std::min<std::uint32_t>(options.max_context, span_chunks * options.prefill_chunk);
        return tokens > options.prefill_chunk ? tokens : 0;
    }

    // The chunks a span takes (span_chunks), before anything is sized by it, and the memory the
    // device has free then.
    void plan_span_chunks() {
        span_chunks = kSpanChunks;
        {
            RankBinding bind(device, 0);
            std::size_t total = 0;
            CUDA_CHECK(cudaMemGetInfo(&start_free_bytes, &total));
        }
        const std::uint64_t further =
            std::uint64_t(kLoneSpanChunks - kSpanChunks) * options.prefill_chunk;
        if (options.sequences != 1 || device_groups() ||
            options.max_context <= kSpanChunks * options.prefill_chunk) {
            return;
        }
        // A token's stack, MoE input and injection, and a loop adapter's pass states: nearly all
        // of its planes (allocate_span).
        const std::uint64_t token_bytes =
            std::uint64_t(config.hc_count) * config.hidden_size * 4 + config.hidden_size * 2 +
            config.hc_count * 4 + loop_plane_bytes(1);
        if (further * token_bytes <= start_free_bytes / kLoneSpanShare) {
            span_chunks = kLoneSpanChunks;
        }
    }

    // The chunks one expert call of a span's expert phase takes, with host experts, whose groups
    // run from the pool (see kGroupShare). Latent experts run a group's call in slices, so their
    // groups stay at kGroupTokens' worth: whole spans prefilled Edge0-120B 1% slower.
    [[nodiscard]] std::uint32_t planned_group_chunks() const {
        if (planned_span_tokens() == 0 ||
            (model.options().experts != ExpertResidency::Host && !stream_groups())) {
            return 1;
        }
        const std::uint32_t c     = options.prefill_chunk;
        const std::uint32_t least = std::clamp<std::uint32_t>(kGroupTokens / c, 1, span_chunks);
        if (!gguf_experts()) { return least; }
        for (const std::uint32_t g : {span_chunks, kSpanChunks}) {
            if (g > least && group_workspace(group_tokens(g)) <= start_free_bytes / kGroupShare) {
                return g;
            }
        }
        return least;
    }

    // Whether a span's expert groups run over device banks: any run of consecutive chunks wider
    // than lone_tokens, up to the whole span, takes one expert call (group_end).
    [[nodiscard]] bool device_groups() const {
        return model.options().experts == ExpertResidency::Device;
    }

    // Whether a span's expert groups run over the disk stream's slots, which the stream fills
    // with every expert a group routes to before its call (run_group): GGUF experts, neither
    // latent nor native, on one device.
    [[nodiscard]] bool stream_groups() const {
        return model.options().experts == ExpertResidency::Disk && device.size() == 1 &&
               std::all_of(layers.begin(), layers.end(), [](const LayerPlan& plan) {
                   return !plan.moe.latent && !plan.moe.native;
               });
    }

    // The most tokens a group of `chunks` chunks holds: a span holds no more than its planes do.
    [[nodiscard]] std::uint32_t group_tokens(std::uint32_t chunks) const {
        return std::min(chunks * options.prefill_chunk, planned_span_tokens());
    }

    // Whether a text layer's routed experts are GGUF experts (not latent or native).
    [[nodiscard]] bool gguf_experts() const {
        return std::any_of(layers.begin(), layers.end(), [](const LayerPlan& plan) {
            return !plan.moe.latent && !plan.moe.native;
        });
    }

    // The workspace of a group's wide expert call of `tokens` tokens: none past the other calls'
    // for latent experts, whose calls run in slices.
    [[nodiscard]] std::size_t group_workspace(std::uint32_t tokens) const {
        return gguf_experts() ? expert_workspace(static_cast<std::int32_t>(config.num_experts),
                                                 static_cast<std::int32_t>(tokens))
                              : 0;
    }

    // Host and disk experts' span, sized before the expert cache takes the memory left.
    void allocate_span() {
        const std::uint32_t tokens = planned_span_tokens();
        if (tokens == 0 || device_groups()) { return; }
        span_group = planned_group_chunks();
        allocate_span_planes(tokens, span_group > 1 ? group_tokens(span_group) : 0);
    }

    // Once the context's buffers are in: the lone disk-expert sequence's longer span (see
    // kDiskSpanTokens), whose further planes follow the prompts (ensure_span, settle_reach). A
    // drafter's ring takes the features of two windows of a span at most, as planned.
    void extend_span() {
        const std::uint32_t kept = span_tokens;
        if (kept == 0 || options.sequences != 1 || loops() || !context_grows() ||
            model.options().experts != ExpertResidency::Disk ||
            (drafter && 2 * std::uint64_t(drafter_window()) > kept)) {
            return;
        }
        RankBinding bind(device, 0);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t planes = memory.span_bytes;
        for (const std::uint32_t most : {kDiskSpanTokens, kDiskSpanTokens / 2}) {
            const std::uint32_t tokens = std::min(most, options.max_context);
            if (tokens > kept && planes / kept * (tokens - kept) <= free / kDiskSpanShare) {
                memory.ranks[0].workspace_bytes -= planes;
                span_kept   = kept;
                span_chunks = (tokens + options.prefill_chunk - 1) / options.prefill_chunk;
                allocate_span_planes(tokens, span_group_tokens);
                return;
            }
        }
    }

    // Device experts' span, once the caches and the drafter are in: the widest of kSpanChunks,
    // half and a quarter as many chunks whose planes, group planes and expert-call workspace fit
    // the memory free then, less the Engine's snapshots and holds (snapshot_reserve) and
    // kDeviceSpanReserve or a quarter of the rest (for the graphs and what else the Engine
    // allocates later). Without the snapshots, GSQ-RCO IQ3_S at 32 sequences of 2,048 positions
    // on an RTX 3090 took a 280 MiB span and the snapshots then lacked 15 MiB. None fits: no
    // span, and every prompt call runs alone as it did. Streamed KV copies a layer's whole history
    // to the device once per span, so there a narrower span gives way to a wider one without
    // groups (add_history_span).
    void allocate_device_span() {
        const std::uint32_t planned = planned_span_tokens();
        if (planned == 0 || !device_groups()) { return; }
        RankBinding bind(device, 0);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t snapshots = snapshot_reserve(0);
        if (free <= snapshots) { return; }
        free -= snapshots;
        const std::size_t reserve = std::max<std::size_t>(kDeviceSpanReserve, free / 4);
        if (free <= reserve) { return; }
        for (std::uint32_t chunks = span_chunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(chunks * options.prefill_chunk, planned);
            if (tokens <= options.prefill_chunk) { return; }
            if (stream_slots != 0 && tokens < planned) { return; }
            const std::uint64_t call = gguf_experts() ? group_workspace(tokens) : 0;
            if (span_plane_bytes(tokens, tokens) + call > free - reserve) { continue; }
            allocate_span_planes(tokens, tokens);
            if (call > 0) {
                group_arena = std::make_unique<DeviceArena>(call);
                memory.ranks[0].workspace_bytes += call;
                memory.span_bytes += call;
            }
            return;
        }
    }

    // Device experts with streamed KV and no span yet: the widest span, half and a
    // quarter as many chunks whose planes leave `keep_free_bytes` free, with the widest expert
    // groups beside them that leave it too: the span's tokens, half and a quarter as many, down to
    // two chunks, else none. The span saves copies of each layer's history (stage), one per span
    // instead of one per chunk; a group runs its chunks' experts in one call, as a span without
    // streamed KV runs all of its chunks', where without groups they run one by one. On an RTX
    // 3090, A3B's chunks of 1,024 tokens at 1,048,576 positions took 91 ms each in their own
    // expert calls, 41 in host experts' groups of a span.
    void add_history_span(std::uint64_t keep_free_bytes) {
        if (!device_groups() || !stream_slots || span_tokens != 0) { return; }
        // Size the pool, graphs and snapshots first. A lone text stream with small
        // chunks can now amortize a history copy over up to 4096 tokens. A block
        // drafter already sized its feature columns for the original span.
        if (options.sequences == 1 && !drafter && gguf_experts()) {
            span_chunks = std::max(span_chunks, 4096U / options.prefill_chunk);
        }
        const std::uint32_t planned = planned_span_tokens();
        if (planned == 0) { return; }
        RankBinding bind(device, 0);
        CUDA_CHECK(ninfer::wait_for_device());
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint32_t c = options.prefill_chunk;
        // Only a single rank executes a span. The K stage is a disposable copy
        // of the host plane, separate from the resident KV pool and the text arena.
        auto* const stage_k = ranks[0].stage_planes[0];
        const auto capacity = stage_k ? kv_plane_bytes(0, kPagedKVPageSize, pages) : 0;
        for (std::uint32_t chunks = span_chunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(chunks * c, planned);
            if (tokens <= c) { return; }
            if (span_plane_bytes(tokens, 0) + keep_free_bytes > free) { continue; }
            std::uint32_t group = 0;
            std::uint64_t call  = 0;
            for (std::uint32_t g = tokens; g >= 2 * c; g /= 2) {
                const std::uint64_t workspace = gguf_experts() ? group_workspace(g) : 0;
                const bool reuse = workspace > 0 && workspace <= capacity;
                const auto extra = reuse ? 0 : workspace;
                if (span_plane_bytes(tokens, g) + extra + keep_free_bytes <= free) {
                    group = g;
                    call  = extra;
                    if (reuse) {
                        group_arena = std::make_unique<DeviceArena>(DeviceSpan{stage_k, workspace});
                        group_uses_stage = true;
                    }
                    break;
                }
            }
            const std::uint64_t before = memory.ranks[0].workspace_bytes;
            allocate_span_planes(tokens, group);
            if (call > 0) {
                group_arena = std::make_unique<DeviceArena>(call);
                memory.ranks[0].workspace_bytes += call;
                memory.span_bytes += call;
            }
            memory.workspace_bytes += memory.ranks[0].workspace_bytes - before;
            return;
        }
    }

    // What the widest span add_history_span() would take (device experts) holds with expert groups
    // of all of its chunks: a streamed layer's pool leaves it (fit_stream_pool), so that a larger
    // pool takes no prompt's groups.
    [[nodiscard]] std::uint64_t history_span_bytes() const {
        const std::uint32_t planned = planned_span_tokens();
        if (planned == 0 || !device_groups()) { return 0; }
        const std::uint32_t tokens = std::min(span_chunks * options.prefill_chunk, planned);
        if (tokens <= options.prefill_chunk) { return 0; }
        return span_plane_bytes(tokens, tokens) + (gguf_experts() ? group_workspace(tokens) : 0);
    }

    // What allocate_device_span() takes with streamed KV, where it takes a span: the whole
    // planned span's planes, group planes and expert-call workspace.
    [[nodiscard]] std::uint64_t device_span_bytes() const {
        const std::uint32_t planned = planned_span_tokens();
        if (planned == 0 || !device_groups()) { return 0; }
        const std::uint32_t tokens = std::min(span_chunks * options.prefill_chunk, planned);
        if (tokens <= options.prefill_chunk || tokens < planned) { return 0; }
        return span_plane_bytes(tokens, tokens) + (gguf_experts() ? group_workspace(tokens) : 0);
    }

    // The bytes allocate_span_planes() takes for a span of `tokens` and groups of `group`.
    [[nodiscard]] std::uint64_t span_plane_bytes(std::uint32_t tokens, std::uint32_t group) const {
        const std::uint64_t t = tokens;
        std::uint64_t bytes   = t * (std::uint64_t(config.hc_count) * config.hidden_size * 4 + 4 +
                                   4 + std::uint64_t(config.hidden_size) * 2 + config.hc_count * 4);
        if (has_vision()) { bytes += t * 3 * 4; }
        if (table) { bytes += t * config.ngram_heads() * options.ngram->layout.staged_row_bytes(); }
        bytes += std::uint64_t(group) *
                 (2 * std::uint64_t(config.num_experts_per_tok) * 4 + 4 + config.hidden_size * 4);
        return bytes + loop_plane_bytes(t);
    }

    // A span of `tokens`: its stacks, staged positions and n-gram rows, and with `group` > 0 the
    // routes and output of an expert group of that many tokens.
    void allocate_span_planes(std::uint32_t tokens, std::uint32_t group) {
        span_tokens       = tokens;
        span_reach        = tokens;
        const auto width  = std::size_t(config.hc_count) * config.hidden_size;
        RankBinding bind(device, 0);
        const auto plane = [&](std::size_t bytes) {
            return span_kept != 0 ? context_buffer(bytes, 0) : ElasticBuffer(bytes);
        };
        span_stack          = plane(std::size_t(tokens) * width * 4);
        span_positions = DeviceBuffer(std::size_t(tokens) * 4);
        span_rope      = DeviceBuffer(std::size_t(tokens) * 4);
        span_mixed          = plane(std::size_t(tokens) * config.hidden_size * 2);
        span_inject    = DeviceBuffer(std::size_t(tokens) * config.hc_count * 4);
        std::uint64_t bytes = span_stack.bytes + span_positions.bytes + span_rope.bytes +
                              span_mixed.bytes + span_inject.bytes;
        if (has_vision()) {
            span_mrope = DeviceBuffer(std::size_t(tokens) * 3 * 4);
            bytes += span_mrope.bytes;
        }
        if (table) {
            span_row_bytes =
                std::size_t(config.ngram_heads()) * options.ngram->layout.staged_row_bytes();
            span_rows      = plane(std::size_t(tokens) * span_row_bytes);
            span_host_rows = std::make_unique<PinnedHostBuffer>(span_rows.bytes);
            bytes += span_rows.bytes;
        }
        if (loops()) {
            span_loop_backing = DeviceBuffer(loop_plane_bytes(tokens));
            span_loop         = loop_planes(span_loop_backing.p, tokens);
            bytes += span_loop_backing.bytes;
        }
        if (group > 0) {
            const std::size_t pairs = std::size_t(group) * config.num_experts_per_tok;
            span_ids     = DeviceBuffer(pairs * 4);
            span_weights = DeviceBuffer(pairs * 4);
            span_shared  = DeviceBuffer(std::size_t(group) * 4);
            span_y       = DeviceBuffer(std::size_t(group) * config.hidden_size * 4);
            bytes += span_ids.bytes + span_weights.bytes + span_shared.bytes + span_y.bytes;
            if (stream_groups()) { span_host_ids = std::make_unique<PinnedHostBuffer>(pairs * 4); }
        }
        memory.ranks[0].workspace_bytes += bytes;
        memory.span_tokens = tokens;
        memory.span_bytes  = bytes;
        memory.span_group_tokens = group;
        span_group_tokens        = group;
    }

    // One chunk of a prompt span: `count` tokens of `sequence` from its position `first`, kept from
    // token `at` of the span planes. A span holds its chunks one after another, those of one
    // sequence in order.
    struct SpanChunk {
        SequenceState* sequence = nullptr;
        std::size_t at          = 0;
        std::int32_t count      = 0;
        std::uint32_t first     = 0;
        std::uint32_t state_at  = 0;
        std::span<const std::int32_t> tokens;
    };

    // The chunk after the expert group that starts at chunk `first` of a span. A group needs the
    // full pool and kPrefetchTokens or more, so that it runs from the layer's prefetched pool copy;
    // a chunk of up to lone_tokens, or one the staged misses take (lone_chunk), runs alone, as
    // forward() runs it.
    [[nodiscard]] std::size_t group_end(std::span<const SpanChunk> chunks, std::size_t first) const {
        if (lone_chunk(chunks[first].count)) { return first + 1; }
        if (device_groups()) {
            if (span_y.p == nullptr) { return first + 1; } // add_history_span without groups
            // Over device banks the rows of a chunk wider than lone_tokens have the products and
            // fixed-point sums of the chunk alone in a call of any width, so a group takes any
            // run of such chunks that its planes hold (span_group_tokens: the whole span, or a
            // history span's share).
            std::size_t last = first + 1;
            while (last < chunks.size() && !lone_chunk(chunks[last].count) &&
                   chunks[last].at + std::size_t(chunks[last].count) - chunks[first].at <=
                       span_group_tokens) {
                ++last;
            }
            return last;
        }
        const bool pooled = stream ? stream_groups()
                                   : !slot_pools.empty() && slot_pools[0].slots >= config.num_experts;
        if (span_group == 1 || !pooled) { return first + 1; }
        std::size_t last = std::min<std::size_t>(chunks.size(), first + span_group);
        for (std::size_t j = first + 1; j < last; ++j) {
            if (lone_chunk(chunks[j].count)) {
                last = j;
                break;
            }
        }
        const std::size_t tokens = chunks[last - 1].at + std::size_t(chunks[last - 1].count) -
                                   chunks[first].at;
        return tokens >= std::size_t(kPrefetchTokens) ? last : first + 1;
    }

    // The experts of a span's chunks first..last-1 in one wide call through the pool, into
    // span_y. rank.mixed holds the first chunk's MoE input and the others' follow it. Each chunk
    // is routed on its own, as forward() routes it, into the group's route planes.
    void run_group(const LayerPlan& plan, RankState& rank, std::size_t index,
                   std::span<const SpanChunk> chunks, std::size_t first, std::size_t last) {
        const MoePlan& m      = plan.moe;
        const cudaStream_t st = rank.stream;
        const auto h          = static_cast<std::int32_t>(config.hidden_size);
        const auto top        = static_cast<std::int32_t>(config.num_experts_per_tok);
        auto* const ids_p     = static_cast<std::int32_t*>(span_ids.p);
        auto* const weights_p = static_cast<float*>(span_weights.p);
        auto* const shared_p  = static_cast<float*>(span_shared.p);
        for (std::size_t j = first; j < last; ++j) {
            const auto t         = chunks[j].count;
            const std::size_t at = chunks[j].at - chunks[first].at;
            const Tensor mixed(static_cast<std::byte*>(rank.mixed) + at * std::size_t(h) * 2,
                               DType::BF16, {h, t});
            Tensor ids(ids_p + at * std::size_t(top), DType::I32, {top, t});
            Tensor weights(weights_p + at * std::size_t(top), DType::FP32, {top, t});
            Tensor shared(shared_p + at, DType::FP32, {t});
            route_call(plan, mixed, rank, ids, weights, shared);
        }
        const auto t = static_cast<std::int32_t>(chunks[last - 1].at +
                                                 std::size_t(chunks[last - 1].count) -
                                                 chunks[first].at);
        Tensor ids(ids_p, DType::I32, {top, t});
        Tensor weights(weights_p, DType::FP32, {top, t});
        Tensor shared(shared_p, DType::FP32, {t});
        const Tensor* const with_shared = plan.own_shared() ? nullptr : &shared;
        if (device_groups()) {
            // The group's rows over the device banks, as run_moe() runs a chunk's.
            const Tensor mixed(rank.mixed, DType::BF16, {h, t});
            Tensor y(span_y.p, DType::FP32, {h, t});
            if (m.latent) {
                // In slices of the rank's workspace, as host experts' groups run.
                auto scope = rank.workspace->scope();
                ops::moe_latent_gguf(mixed, ids, weights, shared, m.latent_banks(), *rank.workspace,
                                     y, st);
                return;
            }
            {
                // All attention chunks have joined this stream before their expert
                // phase. Invalidate before the first write, including on failure.
                if (group_uses_stage) {
                    rank.kv_staged     = nullptr;
                    rank.kv_staged_end = 0;
                }
                auto scope = group_arena->scope();
                ops::moe_experts_gguf(mixed, ids, weights, with_shared, m.banks(), *group_arena, y,
                                      st);
            }
            add_group_shared(plan, rank, chunks, first, last);
            return;
        }
        if (stream) {
            // The group's routes reach the host, the stream makes every expert they name resident
            // and the group runs over its tables, as run_moe() runs a chunk's; a prefetched layer
            // waits for its copies instead.
            if (!await_stream_prefetch(index, st)) {
                const std::size_t layer = expert_of(index);
                auto* const host        = static_cast<std::int32_t*>(span_host_ids->data());
                CUDA_CHECK(cudaMemcpyAsync(host, ids.data, std::size_t(top) * t * 4,
                                           cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(ninfer::wait_for_stream(st));
                if (misses) { misses->count_routes(); }
                stream->prepare(layer, std::span<const std::int32_t>(host, std::size_t(top) * t),
                                span_call);
            }
            const Tensor mixed(rank.mixed, DType::BF16, {h, t});
            Tensor y(span_y.p, DType::FP32, {h, t});
            {
                auto scope = rank.workspace->scope();
                ops::moe_experts_gguf(mixed, ids, weights, with_shared, m.banks(), *rank.workspace,
                                      y, st);
            }
            add_group_shared(plan, rank, chunks, first, last);
            return;
        }
        void* const own_y = rank.y;
        rank.y            = span_y.p;
        bool pooled       = false;
        try {
            pooled = run_through_slots(plan, rank, t, index, ids, weights, with_shared);
        } catch (...) {
            rank.y = own_y;
            throw;
        }
        rank.y = own_y;
        if (!pooled) { throw std::logic_error("qwen4_exp: a span group ran outside the pool"); }
        add_group_shared(plan, rank, chunks, first, last);
    }

    // A group's plan that runs its shared expert itself: each chunk's into its rows of
    // span_y, as run_moe() adds a chunk's.
    void add_group_shared(const LayerPlan& plan, RankState& rank, std::span<const SpanChunk> chunks,
                          std::size_t first, std::size_t last) {
        if (!plan.own_shared()) { return; }
        const auto h = static_cast<std::int32_t>(config.hidden_size);
        for (std::size_t j = first; j < last; ++j) {
            const auto t         = chunks[j].count;
            const std::size_t at = chunks[j].at - chunks[first].at;
            const Tensor mixed(static_cast<std::byte*>(rank.mixed) + at * std::size_t(h) * 2,
                               DType::BF16, {h, t});
            Tensor y(static_cast<float*>(span_y.p) + at * std::size_t(h), DType::FP32, {h, t});
            add_shared_expert(plan, rank, mixed,
                              Tensor(static_cast<float*>(span_shared.p) + at, DType::FP32, {t}), y);
        }
    }

    // A prompt span of one sequence's chunks (prompt_step() tokens at most), layer by layer; with
    // a cut, its chunks restart there and cut.state takes the state there (Executor::forward).
    void forward_span(std::uint32_t s, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, std::span<const std::int32_t> next,
                      PromptCut cut, std::uint32_t state_at = 0, const ScoreRows& score = {}) {
        const std::size_t c = score.chunk(options.prefill_chunk, kScoreRows);
        if (span_tokens == 0 || tokens.size() > span_tokens) {
            throw std::invalid_argument("qwen4_exp forward: tokens exceed the prompt span");
        }
        SequenceState& sequence = sequences.at(s);
        if (sequence.position + tokens.size() > reach(sequence)) {
            throw std::invalid_argument(
                "qwen4_exp forward: the sequence exceeds max_context or its context pages");
        }
        std::vector<SpanChunk> chunks;
        const auto chunk_up = [&](std::size_t begin, std::size_t end, std::uint32_t until) {
            for (std::size_t at = begin; at < end; at += c) {
                const auto t = static_cast<std::int32_t>(std::min(c, end - at));
                chunks.push_back({.sequence = &sequence,
                                  .at       = at,
                                  .count    = t,
                                  .first    = sequence.position + std::uint32_t(at),
                                  .state_at = until,
                                  .tokens   = tokens.subspan(at, std::size_t(t))});
                check_tokens(chunks.back().tokens,
                             at + std::size_t(t) == tokens.size() ? logit_rows : 1, true);
            }
        };
        SpanCut span_cut;
        if (cut.state != nullptr) {
            chunk_up(0, cut.tokens, sequence.position + cut.tokens);
            span_cut = {.chunk = chunks.size(), .state = cut.state};
            chunk_up(cut.tokens, tokens.size(), state_at);
        } else {
            chunk_up(0, tokens.size(), state_at);
        }
        const std::size_t last = chunks.size() - 1;
        const char wanted      = logit_rows > 0 ? 1 : 0;
        run_span(chunks, std::span(&last, 1), std::span(&wanted, 1), logit_rows, &sequence, next,
                 span_cut, score);
    }

    // Executor::score.
    void score(std::uint32_t s, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take) {
        const ScoreRows rows{.take = &take, .first = first_row};
        if (span_tokens == 0 || !options.hybrid_experts.record_profile.empty()) {
            score_chunks(tokens, std::min(options.prefill_chunk, kScoreRows), rows,
                         [&](std::span<const std::int32_t> part, std::uint32_t logit_rows) {
                             forward(s, part, logit_rows, {});
                             return row_logits(part.size());
                         });
            return;
        }
        for (std::size_t at = 0; at < tokens.size(); at += span_tokens) {
            forward_span(s, tokens.subspan(at, std::min<std::size_t>(span_tokens, tokens.size() - at)),
                         0, {}, {}, 0, rows.from(at));
        }
    }

    // The first `rows` logit rows of the head's device.
    [[nodiscard]] Tensor row_logits(std::size_t rows) const {
        return Tensor(ranks[model.head_rank()].logits, DType::BF16,
                      {static_cast<std::int32_t>(config.vocab_size),
                       static_cast<std::int32_t>(rows)});
    }

    // Several sequences' prompt tokens in one span (Executor::forward_pieces).
    void forward_pieces(std::span<const PromptPiece> pieces, std::span<const std::int32_t> next) {
        const std::size_t c = options.prefill_chunk;
        if (span_tokens == 0) {
            throw std::invalid_argument("qwen4_exp forward_pieces: prompt spans are off");
        }
        if (pieces.empty() || pieces.size() > max_logit_rows) {
            throw std::invalid_argument("qwen4_exp forward_pieces: 1..max_logit_rows pieces");
        }
        std::size_t total = 0;
        std::vector<SpanChunk> chunks;
        std::vector<std::size_t> lasts;
        std::vector<char> wanted;
        for (const PromptPiece& piece : pieces) {
            SequenceState& sequence = sequences.at(piece.sequence);
            for (const PromptPiece& other : pieces) {
                if (&other != &piece && other.sequence == piece.sequence) {
                    throw std::invalid_argument("qwen4_exp forward_pieces: a sequence in two pieces");
                }
            }
            if (piece.tokens.empty() || sequence.position + piece.tokens.size() > reach(sequence)) {
                throw std::invalid_argument(
                    "qwen4_exp forward_pieces: a piece is empty or exceeds max_context");
            }
            const std::size_t prompt = sequence.media_rope.size() / 3;
            if (pieces.size() > 1 && prompt != 0 && sequence.position < prompt) {
                throw std::invalid_argument(
                    "qwen4_exp forward_pieces: a media prompt prefills in a span of its own");
            }
            for (std::size_t at = 0; at < piece.tokens.size(); at += c) {
                const auto t = static_cast<std::int32_t>(std::min(c, piece.tokens.size() - at));
                chunks.push_back({.sequence = &sequence,
                                  .at       = total + at,
                                  .count    = t,
                                  .first    = sequence.position + std::uint32_t(at),
                                  .state_at = piece.state_at,
                                  .tokens   = piece.tokens.subspan(at, std::size_t(t))});
                check_tokens(chunks.back().tokens, 1);
            }
            total += piece.tokens.size();
            lasts.push_back(chunks.size() - 1);
            wanted.push_back(piece.logits ? 1 : 0);
        }
        if (total > span_tokens || next.size() > prompt_step()) {
            throw std::invalid_argument("qwen4_exp forward_pieces: tokens exceed the prompt span");
        }
        run_span(chunks, lasts, wanted, 1, &sequences.at(pieces.back().sequence), next);
    }

    // A prompt span, layer by layer: every chunk passes a layer before any passes the next, so a
    // wide call's pool copy of the layer's uncached experts serves every chunk. The arithmetic of
    // each chunk is that of forward() over its sequence. The logits are the last `logit_rows` rows
    // of each chunk `lasts` names whose `wanted` entry is set, the chunk's columns in order, chunk
    // after chunk (several chunks take one row each, and an unwanted chunk's place stays as it
    // was); `hinted` then hints the rows of `next`. A `cut` keeps its sequence's state between two
    // of its chunks as each layer, the ring and the MTP block pass there. Where kv_only_allowed(),
    // the last layer's expert calls without a wanted chunk do not run, and their chunks run the
    // layer's appends alone.
    // `score` reads the logits of the span's rows instead (Executor::score).
    void run_span(std::span<const SpanChunk> chunks, std::span<const std::size_t> lasts,
                  std::span<const char> wanted, std::uint32_t logit_rows,
                  const SequenceState* hinted, std::span<const std::int32_t> next,
                  SpanCut cut = {}, const ScoreRows& score = {}) {
        const std::size_t n = chunks.back().at + std::size_t(chunks.back().count);
        if (cut.state != nullptr) {
            if (cut.chunk == 0 || cut.chunk >= chunks.size() ||
                chunks[cut.chunk - 1].sequence != chunks[cut.chunk].sequence) {
                throw std::logic_error("qwen4_exp: a span's cut lies outside its sequence");
            }
            open_snapshot(*chunks[cut.chunk].sequence, *cut.state);
        }
        ensure_span(static_cast<std::uint32_t>(n));
        RankBinding bind(device, 0);
        RankState& rank      = ranks[0];
        const cudaStream_t st = rank.stream;
        const auto h         = static_cast<std::int32_t>(config.hidden_size);
        const auto hc        = static_cast<std::int32_t>(config.hc_count);
        const std::size_t width = std::size_t(hc) * std::size_t(h);
        const auto chunk_stack  = [&](std::size_t k) {
            return static_cast<float*>(span_stack.p) + chunks[k].at * width;
        };
        seal_appends = true;
        settle_routes();
        forget_prefetches();
        for (const SpanChunk& chunk : chunks) {
            ensure_reach(chunk.sequence->slot, chunk.first + std::uint32_t(chunk.count));
        }
        place_pools(true);
        if (stream) {
            // reclaim() rewrites the tables, which the misses of a pass still queued patch.
            if (stream_misses_queued) {
                CUDA_CHECK(ninfer::wait_for_stream(st));
                stream_misses_queued = false;
            }
            stream->reclaim(0);
        }
        rank.projected         = nullptr;
        float* const own_stack = rank.stack;
        // The chunks' inputs, staged one after another as forward() stages them, kept in the
        // span planes; their embeddings start their stacks. The span's n-gram rows are read in
        // one batch while the layers before the first PLE layer run.
        const bool reads_rows =
            table && std::any_of(segments.begin(), segments.end(),
                                 [](const Segment& segment) { return segment.rows; });
        const std::size_t heads = config.ngram_heads();
        if (reads_rows) { span_row_ids.resize(n * heads); }
        // Which chunks of a media prompt rotate at its three-axis positions (span_mrope).
        std::vector<char> chunk_mrope(chunks.size(), 0);
        for (std::size_t k = 0; k < chunks.size(); ++k) {
            const SpanChunk& chunk = chunks[k];
            const std::int32_t t   = chunk.count;
            const std::size_t at   = chunk.at;
            const Part part{.sequence = chunk.sequence, .column = 0, .count = t};
            chunk.sequence->position = chunk.first;
            stage_inputs(std::span(&part, 1), chunk.tokens, false);
            if (cut.state != nullptr && k + 1 == cut.chunk) {
                cut.state->context = chunk.sequence->context;
            }
            if (reads_rows) {
                std::copy(row_ids.begin(), row_ids.end(),
                          span_row_ids.begin() + std::ptrdiff_t(at * heads));
            }
            Tensor mixed(rank.mixed, DType::BF16, {h, t});
            embed(rank, t, mixed);
            Tensor stack(chunk_stack(k), DType::FP32, {h, hc, t});
            ops::hyper_connection_expand(mixed, stack, st);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(span_positions.p) + at,
                                       rank.positions, std::size_t(t) * 4,
                                       cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(span_rope.p) + at, rank.rope,
                                       std::size_t(t) * 4, cudaMemcpyDeviceToDevice, st));
            if (mrope) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(span_mrope.p) + 3 * at,
                                           rank.mrope, 3 * std::size_t(t) * 4,
                                           cudaMemcpyDeviceToDevice, st));
                chunk_mrope[k] = 1;
            }
        }
        // Each sequence stands at its first chunk's position until the span ends.
        for (std::size_t k = chunks.size(); k-- > 0;) {
            chunks[k].sequence->position = chunks[k].first;
        }
        if (reads_rows) {
            table->submit(span_row_ids,
                          std::span(static_cast<std::uint8_t*>(span_host_rows->data()),
                                    n * span_row_bytes));
            rows_waited = false;
        }
        // The next step's rows are read while the device runs this span.
        if (hinted != nullptr) { hint_next(*hinted, next); }
        // The span's expert calls, the same in every layer: the groups and the wider chunks in span
        // order, then the narrow ones (narrow_chunk), whose misses enter cache slots that the
        // layer's pool table may name for the wider calls' experts.
        struct ExpertCall {
            std::size_t first = 0, last = 0;
        };
        std::vector<ExpertCall> calls;
        for (std::size_t k = 0; k < chunks.size();) {
            const std::size_t last = group_end(chunks, k);
            if (!narrow_chunk(chunks[k].count)) { calls.push_back({k, last}); }
            k = last;
        }
        const std::size_t wide = calls.size();
        for (std::size_t k = 0; k < chunks.size(); ++k) {
            if (narrow_chunk(chunks[k].count)) { calls.push_back({k, k + 1}); }
        }
        std::size_t last_group = calls.size(); // the last call that fills span_y, if any does
        for (std::size_t c = 0; c < calls.size(); ++c) {
            if (calls[c].last > calls[c].first + 1) { last_group = c; }
        }
        const SpanChunk& recorded = chunks[calls.back().last - 1];
        // DFlash2: each following sequence's positions within its drafter window before its next
        // kept state (state_at) or the end of its chunks, whichever is later, chunk by chunk; their
        // features take consecutive columns, sequence after sequence. A cut's sequence first takes
        // its last window positions before the cut, which the ring holds there.
        std::vector<Capture> span_capture(chunks.size());
        std::vector<ContextRun> span_runs;
        std::size_t cut_runs = 0; // the runs that end at the cut
        if (drafter) {
            const auto window   = static_cast<std::int64_t>(drafter_window());
            std::int32_t column = 0;
            // The positions of the sequence's chunks among chunks[begin, end) that stay within the
            // drafter window before `target_at` (or the segment's end when 0).
            const auto keep_last = [&](SequenceState* sequence, std::size_t begin,
                                       std::size_t end) {
                std::int32_t total      = 0;
                std::uint32_t last      = 0;
                std::uint32_t target_at = 0;
                for (std::size_t k = begin; k < end; ++k) {
                    if (chunks[k].sequence != sequence) { continue; }
                    total += chunks[k].count;
                    last      = chunks[k].first + std::uint32_t(chunks[k].count);
                    target_at = chunks[k].state_at;
                }
                // A kept state before the segment's end leaves the ring nothing to hold there:
                // nothing copies it before the end (a cut splits the segment).
                const std::int64_t end_at =
                    std::max<std::int64_t>(std::int64_t(last), std::int64_t(target_at));
                const std::int64_t keep_from =
                    std::max<std::int64_t>(end_at - window, std::int64_t(last) - total);
                const std::int32_t keep = static_cast<std::int32_t>(
                    std::max<std::int64_t>(0, std::int64_t(last) - keep_from));
                if (keep == 0) { return; }
                std::int32_t skip = total - keep;
                span_runs.push_back({sequence, column, keep, last - std::uint32_t(keep)});
                for (std::size_t k = begin; k < end; ++k) {
                    if (chunks[k].sequence != sequence) { continue; }
                    const std::int32_t skipped = std::min(skip, chunks[k].count);
                    skip -= skipped;
                    const std::int32_t count = chunks[k].count - skipped;
                    if (count == 0) { continue; }
                    span_capture[k] = {.first = skipped, .count = count, .column = column};
                    column += count;
                }
            };
            std::vector<SequenceState*> seen;
            if (cut.state != nullptr && chunks[cut.chunk].sequence->drafter_follows) {
                SequenceState* sequence = chunks[cut.chunk].sequence;
                seen.push_back(sequence);
                keep_last(sequence, 0, cut.chunk);
                cut_runs = span_runs.size();
                keep_last(sequence, cut.chunk, chunks.size());
            }
            for (const SpanChunk& chunk : chunks) {
                SequenceState* sequence = chunk.sequence;
                if (!sequence->drafter_follows ||
                    std::find(seen.begin(), seen.end(), sequence) != seen.end()) {
                    continue;
                }
                seen.push_back(sequence);
                keep_last(sequence, 0, chunks.size());
            }
            if (std::uint32_t(column) > feature_columns) {
                throw std::logic_error("qwen4_exp: a span's DFlash2 features exceed their columns");
            }
        }
        // The last layer's calls that run, and the chunks that run the whole layer: all, or with a
        // K/V-only last layer those that share a call with a chunk whose logits or last-layer tap
        // are wanted.
        std::vector<char> last_runs(calls.size(), 1), last_whole(chunks.size(), 1);
        if (kv_only_allowed(false)) {
            std::vector<char> read(chunks.size(), 0);
            for (std::size_t p = 0; p < lasts.size(); ++p) {
                if (wanted[p] != 0 && logit_rows > 0) { read[lasts[p]] = 1; }
            }
            for (std::size_t k = 0; k < chunks.size(); ++k) {
                if (score.before(chunks[k].at + std::size_t(chunks[k].count))) { read[k] = 1; }
            }
            if (drafter && tap_of[layers.size() - 1] >= 0) {
                for (std::size_t k = 0; k < chunks.size(); ++k) {
                    if (span_capture[k].count > 0) { read[k] = 1; }
                }
            }
            for (std::size_t c = 0; c < calls.size(); ++c) {
                const auto first = read.begin() + std::ptrdiff_t(calls[c].first);
                const auto end   = read.begin() + std::ptrdiff_t(calls[c].last);
                last_runs[c]     = std::find(first, end, 1) != end ? 1 : 0;
                std::fill(last_whole.begin() + std::ptrdiff_t(calls[c].first),
                          last_whole.begin() + std::ptrdiff_t(calls[c].last), last_runs[c]);
            }
        }
        const std::size_t span_pooled_end =
            layers.size() -
            (std::find(last_runs.begin(), last_runs.end(), 1) == last_runs.end() ? 1 : 0);
        void* const own_mixed   = rank.mixed;
        float* const own_inject = rank.inject;
        // Chunk k's MoE input and injection, kept between a layer's two phases.
        const auto chunk_planes = [&](std::size_t k) {
            rank.mixed  = static_cast<std::byte*>(span_mixed.p) + chunks[k].at * std::size_t(h) * 2;
            rank.inject = static_cast<float*>(span_inject.p) + chunks[k].at * std::size_t(hc);
        };
        try {
            pooled_end = span_pooled_end;
            // Each layer runs in two phases: attention over every chunk of the span, then the
            // experts over every chunk. The next layer's experts are copied into the pool while its
            // attention phase runs, so its first expert call rarely waits for them.
            //
            // The chunks of the last group that filled span_y, where its write is left to the next
            // layer: that layer's first read of each chunk's stack adds its rows.
            ExpertCall owed;
            // A disk span whose widest expert call reaches kPrefetchTokens routes nearly every
            // expert of each layer: the stream copies a layer's missing experts while the layer
            // before runs, and its calls read no routes on the host.
            const bool last_layer_runs =
                std::find(last_runs.begin(), last_runs.end(), 1) != last_runs.end();
            span_prefetch = false;
            if (stream && stream_groups()) {
                std::int32_t widest = 0;
                for (const ExpertCall& call : calls) {
                    widest = std::max(widest, static_cast<std::int32_t>(
                                                  chunks[call.last - 1].at +
                                                  std::size_t(chunks[call.last - 1].count) -
                                                  chunks[call.first].at));
                }
                if (widest >= kPrefetchTokens) {
                    for (cudaEvent_t* event : {&stream_ready[0], &stream_ready[1], &stream_done[0],
                                               &stream_done[1]}) {
                        if (*event == nullptr) {
                            CUDA_CHECK(cudaEventCreateWithFlags(event, cudaEventDisableTiming));
                        }
                    }
                    CUDA_CHECK(cudaEventRecord(stream_done[0], st));
                    CUDA_CHECK(cudaEventRecord(stream_done[1], st));
                    span_prefetched.assign(layers.size(), 0);
                    span_prefetch = true;
                    prefetch_stream_layer(0);
                }
            }
            for (std::size_t i = 0; i < layers.size(); ++i) {
                const LayerPlan& plan = layers[i];
                if (plan.ple && !rows_waited) {
                    await_rows(rank);
                    CUDA_CHECK(cudaMemcpyAsync(span_rows.p, span_host_rows->data(),
                                               n * span_row_bytes, cudaMemcpyHostToDevice, st));
                }
                for (std::size_t k = 0; k < chunks.size(); ++k) {
                    const SpanChunk& chunk = chunks[k];
                    const std::int32_t t   = chunk.count;
                    LayerState& state      = chunk.sequence->layers[i];
                    const Part part{.sequence = chunk.sequence, .column = 0, .count = t};
                    CUDA_CHECK(cudaMemcpyAsync(rank.positions,
                                               static_cast<std::int32_t*>(span_positions.p) +
                                                   chunk.at,
                                               std::size_t(t) * 4, cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(rank.rope,
                                               static_cast<std::int32_t*>(span_rope.p) + chunk.at,
                                               std::size_t(t) * 4, cudaMemcpyDeviceToDevice, st));
                    mrope = chunk_mrope[k] != 0;
                    if (mrope) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            rank.mrope, static_cast<std::int32_t*>(span_mrope.p) + 3 * chunk.at,
                            3 * std::size_t(t) * 4, cudaMemcpyDeviceToDevice, st));
                    }
                    if (plan.ple) {
                        CUDA_CHECK(cudaMemcpyAsync(rank.rows,
                                                   static_cast<std::byte*>(span_rows.p) +
                                                       chunk.at * span_row_bytes,
                                                   std::size_t(t) * span_row_bytes,
                                                   cudaMemcpyDeviceToDevice, st));
                    }
                    rank.stack = chunk_stack(k);
                    chunk_planes(k);
                    Tensor stack(rank.stack, DType::FP32, {h, hc, t});
                    Tensor mixed(rank.mixed, DType::BF16, {h, t});
                    Tensor inject(rank.inject, DType::FP32, {hc, t});
                    if (loop_enters(plan)) {
                        loop_enter(plan, rank, rank.stack, t,
                                   span_loop.at(static_cast<std::int32_t>(chunk.at)));
                    }
                    if (plan.ple) { run_ple(plan, state, rank, part); }
                    {
                        auto scope = rank.workspace->scope();
                        if (k >= owed.first && k < owed.last) {
                            const Tensor y(static_cast<float*>(span_y.p) +
                                               (chunk.at - chunks[owed.first].at) * std::size_t(h),
                                           DType::FP32, {h, t});
                            ops::hyper_connection_write_read(
                                stack, y, inject, plan.attn_hc.weights(true), config.rms_norm_eps,
                                *rank.workspace, mixed, &inject, st);
                        } else {
                            ops::hyper_connection_read(stack, plan.attn_hc.weights(true),
                                                       config.rms_norm_eps, *rank.workspace, mixed,
                                                       &inject, st);
                        }
                    }
                    const bool kv_only = i + 1 == layers.size() && last_whole[k] == 0;
                    if (plan.gdn) {
                        run_gdn(plan, i, state, rank, part);
                    } else {
                        // The sequence stands at its first chunk; this chunk begins at its own.
                        AttentionInputs in = target_inputs(i, state, rank, part);
                        in.first           = chunk.first;
                        run_qsa(plan, state, rank, part, in, kv_only);
                    }
                    if (!kv_only) {
                        auto scope = rank.workspace->scope();
                        if (options.directions) {
                            rank.directions.project(plan.layer, DirectionSite::Attention, rank.y,
                                                    true, t, nullptr, chunk.sequence->slot, st);
                        }
                        ops::hyper_connection_write_read(stack, Tensor(rank.y, DType::BF16, {h, t}),
                                                         inject, plan.mlp_hc.weights(true),
                                                         config.rms_norm_eps, *rank.workspace,
                                                         mixed, &inject, st);
                    }
                    // The layer's state at the cut, before the next chunk moves it on.
                    if (cut.state != nullptr && k + 1 == cut.chunk) {
                        keep_layer(state, cut.state->layers.at(state_slot(i, 0)), st);
                    }
                }
                owed                 = {};
                const bool completes = i + 1 == layers.size() || layers[i + 1].ple ||
                                       loop_enters(layers[i + 1]) || loop_exits(plan) ||
                                       (drafter && tap_of[i] >= 0);
                for (std::size_t c = 0; c < calls.size(); ++c) {
                    if (i + 1 == layers.size() && last_runs[c] == 0) { continue; }
                    const auto [k, last] = calls[c];
                    const auto t         = static_cast<std::int32_t>(
                        chunks[last - 1].at + std::size_t(chunks[last - 1].count) - chunks[k].at);
                    rank.stack = chunk_stack(k);
                    chunk_planes(k);
                    span_hold = c + 1 < wide;
                    span_call = c + 1 == calls.size() ? SpanCall::Last : SpanCall::Inner;
                    Tensor stack(rank.stack, DType::FP32, {h, hc, t});
                    Tensor inject(rank.inject, DType::FP32, {hc, t});
                    if (last == k + 1) {
                        run_moe(plan, rank, t, i);
                        if (options.directions) {
                            rank.directions.project(plan.layer, DirectionSite::FeedForward, rank.y,
                                                    false, t, nullptr, chunks[k].sequence->slot,
                                                    st);
                        }
                        ops::hyper_connection_write(stack, Tensor(rank.y, DType::FP32, {h, t}),
                                                    inject, st);
                    } else {
                        run_group(plan, rank, i, chunks, k, last);
                        if (options.directions) {
                            for (auto j = k; j < last; ++j) {
                                rank.directions.project(plan.layer, DirectionSite::FeedForward,
                                                        static_cast<float*>(span_y.p) +
                                                            (chunks[j].at - chunks[k].at) * h,
                                                        false, chunks[j].count, nullptr,
                                                        chunks[j].sequence->slot, st);
                            }
                        }
                        if (!completes && c == last_group) {
                            owed = calls[c];
                        } else {
                            ops::hyper_connection_write(
                                stack, Tensor(span_y.p, DType::FP32, {h, t}), inject, st);
                        }
                        if (span_call == SpanCall::Last) {
                            // record_routes() reads the last call's last chunk's routes from the
                            // layer's record, where run_moe() leaves them.
                            const auto top = std::size_t(config.num_experts_per_tok);
                            CUDA_CHECK(cudaMemcpyAsync(
                                route_records[i],
                                static_cast<std::int32_t*>(span_ids.p) +
                                    (recorded.at - chunks[k].at) * top,
                                top * std::size_t(recorded.count) * 4, cudaMemcpyDeviceToDevice,
                                st));
                        }
                    }
                }
                if (span_prefetch) {
                    CUDA_CHECK(cudaEventRecord(stream_done[i % 2], st));
                    if (i + 2 < layers.size() || (i + 2 == layers.size() && last_layer_runs)) {
                        prefetch_stream_layer(i + 1);
                    }
                }
                // Every chunk's stack has completed the layer: the adapter's step after it, then
                // its DFlash2 features.
                if (loop_exits(plan)) {
                    for (std::size_t k = 0; k < chunks.size(); ++k) {
                        loop_exit(plan, rank, chunk_stack(k), chunks[k].count,
                                  span_loop.at(static_cast<std::int32_t>(chunks[k].at)),
                                  chunk_lanes(rank, *chunks[k].sequence, chunks[k].count));
                    }
                }
                if (drafter && tap_of[i] >= 0) {
                    for (std::size_t k = 0; k < chunks.size(); ++k) {
                        if (span_capture[k].count == 0) { continue; }
                        capture = span_capture[k];
                        capture_tap(rank, chunk_stack(k), i);
                    }
                    capture = {};
                }
                if (span_progress) {
                    span_progress(std::uint32_t(i + 1), std::uint32_t(layers.size()));
                }
            }
            span_hold   = false;
            span_call   = SpanCall::None;
            rank.mixed  = own_mixed;
            rank.inject = own_inject;
            if (span_prefetch) {
                // The prefetched layers' last routes join the stream's shares, as prepare() would
                // have added the span's calls.
                span_prefetch  = false;
                const auto top = std::size_t(config.num_experts_per_tok);
                auto* host     = static_cast<std::int32_t*>(route_host->data());
                const std::size_t routed = top * std::size_t(recorded.count);
                for (std::size_t i = 0; i < layers.size(); ++i) {
                    if (span_prefetched[i] == 0) { continue; }
                    CUDA_CHECK(cudaMemcpyAsync(host + i * top * options.prefill_chunk,
                                               route_records[i], routed * 4,
                                               cudaMemcpyDeviceToHost, st));
                }
                CUDA_CHECK(ninfer::wait_for_stream(st));
                for (std::size_t i = 0; i < layers.size(); ++i) {
                    if (span_prefetched[i] == 0) { continue; }
                    stream->learn(expert_of(i), std::span<const std::int32_t>(
                                                    host + i * top * options.prefill_chunk, routed));
                }
            }
            // The head reads the last rows of each named chunk, chunk after chunk, so that each
            // gets the logits forward() leaves for it.
            const auto rows      = static_cast<std::int32_t>(logit_rows);
            const auto vocab     = static_cast<std::int32_t>(config.vocab_size);
            const auto read_head = [&](float* stack, std::int32_t n, std::size_t column) {
                const Tensor read(stack, DType::FP32, {h, hc, n});
                Tensor head_mixed(rank.mixed, DType::BF16, {h, n});
                {
                    auto scope = rank.workspace->scope();
                    ops::hyper_connection_read(read, final_mixer.weights(), config.rms_norm_eps,
                                               *rank.workspace, head_mixed, nullptr, st);
                }
                Tensor logits(static_cast<std::byte*>(rank.logits) +
                                  column * std::size_t(vocab) * 2,
                              DType::BF16, {vocab, n});
                project(head, head_mixed, logits, *rank.workspace, st);
            };
            for (std::size_t p = 0; p < lasts.size(); ++p) {
                if (rows == 0 || wanted[p] == 0) { continue; }
                const SpanChunk& chunk = chunks[lasts[p]];
                read_head(chunk_stack(lasts[p]) + width * std::size_t(chunk.count - rows), rows,
                          p * std::size_t(rows));
            }
            for (std::size_t k = 0; k < chunks.size(); ++k) {
                const auto rows_read = std::size_t(chunks[k].count);
                if (!score.before(chunks[k].at + rows_read)) { continue; }
                read_head(chunk_stack(k), chunks[k].count, 0);
                score.hand(chunks[k].at, row_logits(rows_read));
            }
            for (const SpanChunk& chunk : chunks) {
                chunk.sequence->position = chunk.first + std::uint32_t(chunk.count);
            }
            pooled_end = ~std::size_t{0};
            record_routes(std::uint32_t(recorded.count),
                          layers.size() - (last_runs.back() != 0 ? 0 : 1));
            // A cut's ring lane is kept once its run before the cut is in.
            const std::span<const ContextRun> runs(span_runs);
            dflash2_context(runs.first(cut_runs), nullptr, 0);
            if (drafter && cut.state != nullptr) {
                copy_ring(*chunks[cut.chunk].sequence, *cut.state, true);
            }
            dflash2_context(runs.subspan(cut_runs), nullptr, 0);
            // The MTP block catches up chunk by chunk over each chunk's own final stacks; the
            // next pass's MTP cells of each sequence start from its last chunk's stack, which it
            // copied. A cut keeps the block's state after the chunk before it.
            if (mtp) {
                for (std::size_t k = 0; k < chunks.size(); ++k) {
                    rank.stack = chunk_stack(k);
                    const Committed committed{chunks[k].sequence, 0, chunks[k].count,
                                              chunks[k].first, chunks[k].tokens};
                    mtp_catch_up(std::span(&committed, 1));
                    if (cut.state != nullptr && k + 1 == cut.chunk) {
                        copy_mtp(*chunks[k].sequence, *cut.state, true);
                    }
                }
            }
            if (cut.state != nullptr) {
                const SequenceState& sequence = *chunks[cut.chunk].sequence;
                cut.state->position           = chunks[cut.chunk].first;
                cut.state->drafter_follows    = (mtp || drafter) && sequence.drafter_follows;
            }
        } catch (...) {
            rank.stack  = own_stack;
            rank.mixed  = own_mixed;
            rank.inject = own_inject;
            span_hold   = false;
            span_call   = SpanCall::None;
            pooled_end  = ~std::size_t{0};
            // No later call may take this span's layers as resident.
            span_prefetch = false;
            throw;
        }
        rank.stack = own_stack;
    }

    // Tokens one prompt call may take: a span with spans on, else a chunk.
    [[nodiscard]] std::uint32_t prompt_step() const noexcept {
        return span_tokens != 0 ? span_tokens : options.prefill_chunk;
    }

    void forward(std::uint32_t s, std::span<const std::int32_t> tokens, std::uint32_t logit_rows,
                 std::span<const std::int32_t> next, PromptCut cut = {},
                 std::uint32_t state_at = 0) {
        if (next.size() > prompt_step()) {
            throw std::invalid_argument("qwen4_exp forward: more next tokens than a prompt step");
        }
        if (cut.state != nullptr &&
            (span_tokens == 0 || cut.tokens == 0 || cut.tokens >= tokens.size())) {
            throw std::invalid_argument(
                "qwen4_exp forward: a cut needs prompt spans and tokens on both of its sides");
        }
        if (tokens.size() > options.prefill_chunk || cut.state != nullptr) {
            forward_span(s, tokens, logit_rows, next, cut, state_at);
            return;
        }
        check_tokens(tokens, logit_rows, true);
        SequenceState& sequence      = sequences.at(s);
        const std::uint32_t position = sequence.position;
        const Part part{
            .sequence = &sequence, .column = 0, .count = static_cast<std::int32_t>(tokens.size())};
        // DFlash2: the chunk's positions within the drafter window before `state_at` or the
        // chunk's end, whichever is later. A one-token pass runs the decode graphs, which capture
        // its column whether or not the drafter follows.
        const std::int64_t end_at =
            std::max<std::int64_t>(std::int64_t(position) + part.count, std::int64_t(state_at));
        const std::int32_t skip =
            !drafter ? part.count
                     : static_cast<std::int32_t>(std::clamp<std::int64_t>(
                           end_at - std::int64_t(drafter_window()) - std::int64_t(position), 0,
                           part.count));
        const std::int32_t kept = part.count - skip;
        capture                 = {.first = skip, .count = kept, .column = 0};
        prompt_pass             = true;
        kv_only_pass            = logit_rows == 0 && kv_only_allowed(kept > 0);
        pooled_end          = layers.size() - (kv_only_pass ? 1 : 0);
        const auto end_pass = [&] {
            capture      = {};
            prompt_pass  = false;
            kv_only_pass = false;
            pooled_end   = ~std::size_t{0};
        };
        try {
            pass(std::span(&part, 1), tokens, logit_rows);
        } catch (...) {
            end_pass();
            throw;
        }
        end_pass();
        hint_next(sequence, next);
        if (kept > 0 && sequence.drafter_follows) {
            const ContextRun run{&sequence, 0, kept,
                                 position + std::uint32_t(part.count - kept)};
            dflash2_context(std::span(&run, 1), nullptr, 0);
        }
        if (mtp) {
            const Committed committed{&sequence, 0, part.count, position, tokens};
            mtp_catch_up(std::span(&committed, 1));
        }
    }

    // Whether forward_branches() runs: every sparse-attention layer keeps its KV on the device.
    [[nodiscard]] bool runs_branches() const noexcept { return stream_slots == 0; }

    void forward_branches(std::uint32_t s, const SequenceSnapshot& at,
                          std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths) {
        if (!runs_branches()) {
            throw std::logic_error("qwen4_exp forward_branches: a streamed KV layer");
        }
        check_tokens(tokens, static_cast<std::uint32_t>(lengths.size()));
        std::vector<Part> parts;
        parts.reserve(lengths.size());
        std::uint32_t column = 0;
        for (const std::uint32_t length : lengths) {
            if (length == 0) {
                throw std::invalid_argument("qwen4_exp forward_branches: an empty branch");
            }
            parts.push_back({.sequence = &sequences.at(s),
                             .column   = static_cast<std::int32_t>(column),
                             .count    = static_cast<std::int32_t>(length)});
            column += length;
        }
        if (column != tokens.size()) {
            throw std::invalid_argument("qwen4_exp forward_branches: lengths unlike the tokens");
        }
        restore(s, at);
        branch_origin = &at;
        try {
            pass(parts, tokens, static_cast<std::uint32_t>(parts.size()));
        } catch (...) {
            branch_origin = nullptr;
            throw;
        }
        branch_origin = nullptr;
        // The pass advanced the position by every branch; the state is the last branch's, which
        // the MTP block did not follow.
        sequences.at(s).position    = at.position + lengths.back();
        sequences.at(s).drafter_follows = false;
    }

    void forward_prompt_branches(std::uint32_t s, std::uint32_t prompt, SequenceSnapshot& at,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths) {
        if (!runs_branches()) {
            throw std::logic_error("qwen4_exp forward_prompt_branches: a streamed KV layer");
        }
        check_tokens(tokens, static_cast<std::uint32_t>(lengths.size()));
        SequenceState& sequence = sequences.at(s);
        if (prompt == 0 || lengths.empty()) {
            throw std::invalid_argument("qwen4_exp forward_prompt_branches: no prompt or branch");
        }
        std::vector<Part> parts;
        parts.reserve(lengths.size() + 1);
        parts.push_back(
            {.sequence = &sequence, .column = 0, .count = static_cast<std::int32_t>(prompt)});
        std::uint32_t column = prompt;
        for (const std::uint32_t length : lengths) {
            if (length == 0) {
                throw std::invalid_argument("qwen4_exp forward_prompt_branches: an empty branch");
            }
            parts.push_back({.sequence = &sequence,
                             .column   = static_cast<std::int32_t>(column),
                             .count    = static_cast<std::int32_t>(length),
                             .offset   = prompt});
            column += length;
        }
        if (column != tokens.size()) {
            throw std::invalid_argument(
                "qwen4_exp forward_prompt_branches: lengths unlike the tokens");
        }
        open_snapshot(sequence, at);
        const std::uint32_t position = sequence.position;
        at.context                   = sequence.context;
        branch_origin                = &at;
        branch_capture               = &at;
        try {
            pass(parts, tokens, static_cast<std::uint32_t>(lengths.size()));
        } catch (...) {
            branch_origin  = nullptr;
            branch_capture = nullptr;
            throw;
        }
        branch_origin  = nullptr;
        branch_capture = nullptr;
        // The MTP block followed none of the pass's tokens; its state goes along as snapshot()
        // keeps it.
        if (mtp) {
            RankBinding bind(device, model.head_rank());
            const cudaStream_t stream = ranks[model.head_rank()].stream;
            CUDA_CHECK(cudaMemcpyAsync(at.mtp[0].p, sequence.mtp.tail.p, at.mtp[0].bytes,
                                       cudaMemcpyDefault, stream));
            CUDA_CHECK(cudaMemcpyAsync(at.mtp[1].p, sequence.mtp_pending.p, at.mtp[1].bytes,
                                       cudaMemcpyDefault, stream));
        }
        synchronize_ranks();
        at.position          = position + prompt;
        at.drafter_follows       = false;
        sequence.position    = at.position + lengths.back();
        sequence.drafter_follows = false;
    }

    // Each part after a branch pass's first starts a layer from the origin's state of it: its
    // mixers' (Gated DeltaNet, convolution, indexer tail, edge pages) before them, its PLE history
    // before the PLE (recurrent_regions order).
    static constexpr std::array<bool, kRegions> kMixerRegions{true, true, true, false, true};
    static constexpr std::array<bool, kRegions> kPleRegions{false, false, false, true, false};

    // The prompt part's state of a layer on a rank (snapshot layer `slot`, state_slot()), into the
    // snapshot the pass's branches start from.
    void capture_branch_layer(const LayerState& state, std::size_t slot, RankState& rank,
                              const std::array<bool, kRegions>& which) {
        if (branch_capture == nullptr) { return; }
        const auto regions = recurrent_regions(state);
        auto& kept         = branch_capture->layers.at(slot).buffers;
        for (std::size_t k = 0; k < regions.size(); ++k) {
            if (!which[k] || regions[k].first == nullptr || kept[k].bytes == 0) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(kept[k].p, regions[k].first, kept[k].bytes,
                                       cudaMemcpyDefault, rank.stream));
        }
    }

    void restore_branch_layer(const LayerState& state, std::size_t slot, RankState& rank,
                              const std::array<bool, kRegions>& which) {
        if (branch_origin == nullptr) { return; }
        const auto regions = recurrent_regions(state);
        const auto& kept   = branch_origin->layers.at(slot).buffers;
        for (std::size_t k = 0; k < regions.size(); ++k) {
            if (!which[k] || regions[k].first == nullptr || kept[k].bytes == 0) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(regions[k].first, kept[k].p, kept[k].bytes,
                                       cudaMemcpyDefault, rank.stream));
        }
    }

    void decode(std::span<const std::uint32_t> batch, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}) {
        // One token a sequence, or each sequence's own run of them.
        const bool single =
            std::all_of(widths.begin(), widths.end(), [](std::uint32_t w) { return w == 1; });
        std::size_t total = widths.empty() ? batch.size() : 0;
        for (const std::uint32_t width : widths) { total += width; }
        if (batch.empty() || total != tokens.size() ||
            (!widths.empty() && (widths.size() != batch.size() ||
                                 std::find(widths.begin(), widths.end(), 0U) != widths.end()))) {
            throw std::invalid_argument("qwen4_exp decode: one token or more per sequence");
        }
        check_tokens(tokens, static_cast<std::uint32_t>(tokens.size()));
        std::vector<Part> parts;
        parts.reserve(batch.size());
        std::int32_t column = 0;
        for (std::size_t j = 0; j < batch.size(); ++j) {
            SequenceState* sequence = &sequences.at(batch[j]);
            for (const Part& other : parts) {
                if (other.sequence == sequence) {
                    throw std::invalid_argument("qwen4_exp decode: a sequence appears twice");
                }
            }
            const auto count = widths.empty() ? 1 : static_cast<std::int32_t>(widths[j]);
            parts.push_back({.sequence = sequence, .column = column, .count = count});
            column += count;
        }
        std::vector<Committed> committed;
        std::vector<ContextRun> runs;
        for (const Part& part : parts) {
            committed.push_back(
                {part.sequence, part.column, part.count, part.sequence->position,
                 tokens.subspan(std::size_t(part.column), std::size_t(part.count))});
            runs.push_back({part.sequence, part.column,
                            part.sequence->drafter_follows ? part.count : 0,
                            part.sequence->position});
        }
        // The MTP block's catch-up waits for the run of steps of the same sequences to end
        // (DeferredRun), unless the deferred stacks cannot hold two of its steps.
        const bool defers = mtp && single && 2 * parts.size() <= deferred_cells;
        if (deferred.steps != 0 && !(defers && continues_run(batch))) { settle_mtp(); }
        // The decode graphs capture every column's DFlash2 features.
        capture = {.first = 0, .count = drafter ? static_cast<std::int32_t>(tokens.size()) : 0};
        // More than kVectorTokens columns keep a decode step's bits where they can
        // (wide_columns_exact).
        exact_wide = wide_exact_ready && tokens.size() > std::size_t(kVectorTokens) &&
                     tokens.size() <= exact_columns();
        try {
            const ops::detail::GgufColumnsAlone alone(exact_wide);
            pass(parts, tokens, static_cast<std::uint32_t>(tokens.size()));
        } catch (...) {
            exact_wide = false;
            capture    = {};
            throw;
        }
        exact_wide = false;
        capture    = {};
        if (drafter && single) {
            dflash2_context(runs, features.p, 1);
        } else if (drafter) {
            dflash2_context(runs, nullptr, 0);
        }
        if (!mtp) { return; }
        if (!defers) {
            mtp_catch_up(committed);
            return;
        }
        // The step's final stacks, column j's into its block of the deferred stacks.
        RankBinding bind(device, model.head_rank());
        RankState& rank   = ranks[model.head_rank()];
        const auto bytes  = std::size_t(config.hc_count) * config.hidden_size * 4;
        if (deferred.steps == 0) {
            deferred.batch.assign(batch.begin(), batch.end());
            deferred.first.clear();
            for (const Committed& c : committed) { deferred.first.push_back(c.position); }
            deferred.tokens.assign(batch.size(), {});
            deferred.dropped.assign(batch.size(), 0);
            deferred.slots = deferred_cells / static_cast<std::uint32_t>(batch.size());
        }
        for (std::size_t j = 0; j < batch.size(); ++j) { deferred.tokens[j].push_back(tokens[j]); }
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(deferred_stacks.p) +
                                         std::size_t(deferred.steps) * bytes,
                                     std::size_t(deferred.slots) * bytes, rank.stack, bytes, bytes,
                                     batch.size(), cudaMemcpyDeviceToDevice, rank.stream));
        if (++deferred.steps == deferred.slots) { settle_mtp(); }
    }

    // Whether a decode step of `batch` continues the deferred run: the same sequences in the same
    // columns, none reset since, each where the run left it, and a step's room left.
    [[nodiscard]] bool continues_run(std::span<const std::uint32_t> batch) const {
        if (deferred.steps >= deferred.slots || batch.size() != deferred.batch.size()) {
            return false;
        }
        for (std::size_t j = 0; j < batch.size(); ++j) {
            if (batch[j] != deferred.batch[j] || deferred.dropped[j] != 0 ||
                sequences.at(batch[j]).position != deferred.first[j] + deferred.steps) {
                return false;
            }
        }
        return true;
    }

    // Runs the catch-up the deferred run's steps put off: each sequence's cells from its position
    // before the run, their stacks in its block of the deferred stacks, as one catch-up does over
    // a pass that committed them all.
    void settle_mtp() {
        if (deferred.steps == 0) { return; }
        DeferredRun run = std::exchange(deferred, DeferredRun{});
        std::vector<Committed> committed;
        for (std::size_t j = 0; j < run.batch.size(); ++j) {
            if (run.dropped[j] != 0) { continue; }
            committed.push_back({&sequences.at(run.batch[j]),
                                 static_cast<std::int32_t>(j * run.slots),
                                 static_cast<std::int32_t>(run.steps), run.first[j],
                                 run.tokens[j]});
        }
        if (committed.empty()) { return; }
        RankBinding bind(device, model.head_rank());
        RankState& rank        = ranks[model.head_rank()];
        float* const own_stack = rank.stack;
        rank.stack             = static_cast<float*>(deferred_stacks.p);
        try {
            mtp_catch_up(committed);
        } catch (...) {
            rank.stack = own_stack;
            throw;
        }
        rank.stack = own_stack;
    }

    void warm_up() {
        // Any token; the n-gram rows it addresses are read as a request's would be. The expert
        // cache does not count the warm-up's routes, which would fill it with one token's experts.
        constexpr std::int32_t kToken = 13;
        const bool device_experts     = model.options().experts == ExpertResidency::Device;
        const std::uint32_t room      = options.max_context > 1 ? options.max_context - 1 : 1;
        const std::uint32_t chunk = std::min(device_experts ? options.prefill_chunk : 16U, room);
        std::vector<std::int32_t> tokens(std::max<std::uint32_t>(chunk, 16), kToken);
        const auto prefill = [&](std::uint32_t count) {
            reset(0);
            count = std::min(count, room);
            forward(0, std::span(tokens).first(count), 1, {});
        };
        // A shared context store may hold as little as one sequence's max_context: the first
        // sequence holds pages for the chunk, then gives them back for every sequence to hold a
        // step a sequence and its rounds. Those left without pages stay out of the batches. All
        // pages go back at the end.
        const auto hold = [&](std::uint32_t s, std::uint32_t positions) {
            return reserve_context(s, std::min(positions, options.max_context));
        };
        if (!hold(0, std::max({chunk, verify_width, 2U}))) {
            throw std::logic_error("qwen4_exp: the context store holds less than one sequence");
        }
        warming = true;
        prefill(1);
        if (verify_width > 1) { prefill(verify_width); }
        prefill(chunk);
        reset(0);
        std::uint32_t warmed_sequences = options.sequences;
        if (store_pages != 0) {
            release_context(0);
            const std::uint32_t rounds =
                8 * (verify_width + options.draft_tokens + 2) + kPagedKVPageSize;
            warmed_sequences = 0;
            while (warmed_sequences < options.sequences &&
                   hold(warmed_sequences, options.sequences - warmed_sequences + rounds)) {
                ++warmed_sequences;
            }
        }
        prefill(2);
        // Every graph a single sequence's passes may run is captured now, so that requests take
        // no device memory for them: the decode step's, a verification's at each width up to
        // kVectorTokens, and the draft's chains by step count, or its steps under a probability
        // floor, or DFlash2's proposal and its context calls by run length. Each shape's first run
        // is eager (the decode step's was prefill(1)) and its second captures; the device memory
        // the second runs take is the graphs'. The first run also verifies the wider widths, which
        // stay eager, and commits a token.
        const std::uint32_t sequence = 0;
        const auto fits              = [&](std::uint32_t s, std::uint32_t count) {
            return sequences.at(s).position + count <= reach(sequences.at(s));
        };
        // Room for both runs: the commit and the decode step between them take a position each.
        const bool drafting =
            (mtp || drafter) && can_draft(sequence) && fits(sequence, verify_width + 2);
        const auto widest   = std::min<std::uint32_t>(verify_width, kVectorTokens);
        std::vector<std::int32_t> drafts(options.draft_tokens);
        std::vector<std::uint32_t> extents(1);
        const auto shapes = [&](bool first) {
            if (!drafting) { return; }
            for (std::uint32_t w = 1; w <= (first ? verify_width : widest); ++w) {
                verify(std::span(&sequence, 1), std::span(tokens).first(w));
            }
            // An exact wide verification's widest round has its graphs too (pass).
            if (!first && wide_exact_ready && verify_width > widest) {
                if (verify_width > kAutomaticLookupDrafts + 1) {
                    verify(std::span(&sequence, 1),
                           std::span(tokens).first(kAutomaticLookupDrafts + 1));
                }
                verify(std::span(&sequence, 1), std::span(tokens).first(verify_width));
            }
            if (first) {
                const std::uint32_t kept = 1;
                commit(std::span(&sequence, 1), std::span(&kept, 1));
            }
            if (drafter) {
                // One proposal runs every column at once. A commit's context call runs its run
                // length's graph; the verifications above left features in every column, and the
                // reset after the warm-up drops what these calls put in the ring.
                draft(std::span(&sequence, 1), std::span(tokens).first(1), drafts, extents);
                SequenceState& state = sequences.at(sequence);
                for (std::uint32_t count = 1; count <= verify_width; ++count) {
                    const ContextRun run{&state, 0, std::int32_t(count), state.position};
                    dflash2_context(std::span(&run, 1), nullptr, 0);
                }
            } else {
                // The MTP chains of greedy rows, then of sampling ones (their own graphs).
                ops::SamplingConfig sampler;
                sampler.temperature       = 1.0F;
                const std::int32_t length = std::int32_t(sequences.at(sequence).position);
                for (const bool sampling : {false, true}) {
                    const std::span<const ops::SamplingConfig> configs =
                        sampling ? std::span<const ops::SamplingConfig>(&sampler, 1)
                                 : std::span<const ops::SamplingConfig>{};
                    const std::span<const std::int32_t> lengths =
                        sampling ? std::span<const std::int32_t>(&length, 1)
                                 : std::span<const std::int32_t>{};
                    for (std::uint32_t w = 2; w <= options.draft_tokens + 1; ++w) {
                        if (!followable(sequences.at(sequence), w)) { continue; }
                        // Any run the verification could license.
                        verify(std::span(&sequence, 1), std::span(tokens).first(w));
                        RankBinding bind(device, model.head_rank());
                        Tensor run(mtp_ids.p, DType::I32, {std::int32_t(w)});
                        ops::fill_i32_positions(run, 1, ranks[model.head_rank()].stream);
                        follow(sequence, run, run.slice(0, 0, 1), length,
                               sampling ? &sampler : nullptr);
                    }
                    if (options.draft_min_p > 0) {
                        every_step = true;
                        draft(std::span(&sequence, 1), std::span(tokens).first(1), drafts, extents,
                              0, configs, lengths);
                        every_step = false;
                    } else {
                        for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) {
                            draft(std::span(&sequence, 1), std::span(tokens).first(1), drafts, {},
                                  k, configs, lengths);
                        }
                    }
                }
            }
        };
        const auto free_bytes = [&] {
            std::vector<std::uint64_t> out(ranks.size());
            for (std::size_t r = 0; r < ranks.size(); ++r) {
                RankBinding bind(device, r);
                CUDA_CHECK(ninfer::wait_for_device());
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                out[r] = free;
            }
            return out;
        };
        shapes(true);
        if (options.cuda_graphs && fits(sequence, 1)) {
            const auto before = free_bytes();
            decode(std::span(&sequence, 1), std::span(tokens).first(1));
            shapes(false);
            const auto after = free_bytes();
            for (std::size_t r = 0; r < ranks.size(); ++r) {
                const std::uint64_t taken = before[r] > after[r] ? before[r] - after[r] : 0;
                graph_bytes               = std::max(graph_bytes, taken);
            }
        }
        // Load every batch width eagerly before capturing any fixed groups or drafted rounds.
        // Run a plain step of every batch size, then draft and verify the widest round
        // (at most kMaximumSpeculativeRows sequences).
        std::vector<std::uint32_t> batch{sequence};
        for (std::uint32_t s = 1; s < warmed_sequences; ++s) {
            reset(s);
            forward(s, std::span(tokens).first(1), 1, {});
            batch.push_back(s);
            if (std::all_of(batch.begin(), batch.end(), [&](auto b) { return fits(b, 1); })) {
                decode(batch, std::vector<std::int32_t>(batch.size(), kToken));
            }
        }
        const std::span<const std::uint32_t> verified_batch =
            std::span(batch).first(std::min<std::size_t>(batch.size(), speculative_rows()));
        const std::uint32_t widest_row = std::min<std::uint32_t>(
            verify_width, verify_columns / static_cast<std::uint32_t>(
                                               std::max<std::size_t>(verified_batch.size(), 1)));
        const bool round =
            verified_batch.size() > 1 && (mtp || drafter) &&
            std::all_of(verified_batch.begin(), verified_batch.end(),
                        [&](std::uint32_t s) { return can_draft(s) && fits(s, widest_row); });
        if (round) {
            const std::size_t rows = verified_batch.size();
            std::vector<std::int32_t> batch_drafts(rows * options.draft_tokens);
            draft(verified_batch, std::vector<std::int32_t>(rows, kToken), batch_drafts);
            verify(verified_batch, std::vector<std::int32_t>(rows * widest_row, kToken));
            commit(verified_batch, std::vector<std::uint32_t>(rows, 1));
        }
        {
            const auto before = free_bytes();
            plan_batch_widths(batch);
            const auto after = free_bytes();
            std::uint64_t most = 0;
            for (std::size_t r = 0; r < ranks.size(); ++r) {
                const std::uint64_t taken = before[r] > after[r] ? before[r] - after[r] : 0;
                most                      = std::max(most, taken);
            }
            graph_bytes += most;
        }
        // Plain decode groups consume one token per slot. Capture only complete
        // groups with fixed slots. The graph replay never binds a request's host state.
        if (options.cuda_graphs && device.size() == 1 && device_experts && !mtp && !drafter &&
            !stream && !hybrid && !misses && !cache && !config.loop && gguf_experts() &&
            config.hidden_size == 2048 && options.kv_cache == KvCacheStorage::Int8Group64 &&
            batch.size() > 1 && batch.size() == options.sequences &&
            batch.size() <= 2 * kVectorTokens &&
            ops::device_route_schedule("qwen4_plain_graphs/int8/h2048", options.sequences) == "on") {
            if (stream_width == 0 && config.num_key_value_heads == 2 &&
                config.num_attention_heads == 16 && config.indexer_block_budget() == 512) {
                grouped_attention =
                    ops::device_route_schedule("qwen4_sparse_rows/int8/h2048", options.sequences) ==
                    "on";
            }
            for (std::size_t i = 0; i < batch.size(); i += kVectorTokens) {
                const auto group = std::span(batch).subspan(
                    i, std::min<std::size_t>(kVectorTokens, batch.size() - i));
                if (group.size() < 2 ||
                    !std::all_of(group.begin(), group.end(), [&](auto b) { return fits(b, 2); })) {
                    break;
                }
                const auto before = free_bytes().front();
                if (before < kResidentHeadroom) { break; }
                plain_groups.emplace_back();
                for (int pass = 0; pass < 2; ++pass) {
                    decode(group, std::span(tokens).first(group.size()));
                }
                const auto after = free_bytes().front();
                if (before > after) { graph_bytes += before - after; }
            }
        }
        for (const std::uint32_t s : batch) { reset(s); }
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        }
        if (store_pages != 0) {
            for (std::uint32_t s = 0; s < options.sequences; ++s) { release_context(s); }
        }
        warming = false;
        // The counts start here: the disk stream's and the CPU's hold the warm-up's.
        if (misses) { misses->count_routes(); }
        if (maps) { maps->reset(); }
        warmed = expert_stats();
    }

    // The widths at which rounds of one to kBatchGraphRows block-drafted sequences verify
    // (Executor::batch_widths), each captured and timed over `batch`, which the warm-up fed: one
    // draft a sequence, as many tokens as fill one and two expert calls of kVectorTokens columns,
    // and every draft. A shape whose capture could leave the device less than kGraphReserve stays
    // eager.
    void plan_batch_widths(std::span<const std::uint32_t> batch) {
        constexpr std::size_t kGraphReserve = std::size_t(128) << 20U;
        if (!drafter || model.dmtp() || options.draft_tokens == 0 || tensor() || stream_width != 0 ||
            model.options().experts != ExpertResidency::Device) {
            return;
        }
        const std::uint32_t full = options.draft_tokens + 1;
        const auto room          = [&] {
            for (std::size_t r = 0; r < ranks.size(); ++r) {
                RankBinding bind(device, r);
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                if (free < kGraphReserve) { return false; }
            }
            return true;
        };
        for (std::size_t b = 1; b <= std::min<std::size_t>(batch.size(), kBatchGraphRows); ++b) {
            if (b == 1 && (options.draft_min_p <= 0.0F || full <= 2)) { continue; }
            const auto rows = batch.first(b);
            if (!std::all_of(rows.begin(), rows.end(), [&](std::uint32_t s) {
                    return can_draft(s) &&
                           sequences.at(s).position + full <= reach(sequences.at(s));
                })) {
                return;
            }
            const auto rows_n = static_cast<std::uint32_t>(b);
            std::vector<std::uint32_t> widths{2, std::uint32_t(kVectorTokens) / rows_n,
                                              2 * std::uint32_t(kVectorTokens) / rows_n, full};
            // The one-sequence graphs already exist. Measure every permitted width
            // because the next column can cross a kernel or graph boundary.
            if (b == 1) {
                widths.clear();
                for (std::uint32_t width = 2; width <= full; ++width) { widths.push_back(width); }
            }
            for (std::uint32_t& width : widths) { width = std::clamp(width, 2U, full); }
            std::sort(widths.begin(), widths.end());
            widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
            // Tokens of their own in every column, whose routes spread over the experts as text's.
            std::vector<std::int32_t> tokens(b * full);
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                tokens[i] = static_cast<std::int32_t>((1009 + 7919 * i) % domain);
            }
            const auto timed = [&](const auto& run) {
                double least = 0;
                for (int i = 0; i < 4; ++i) { // the eager run, the capture, then two replays
                    const auto start = std::chrono::steady_clock::now();
                    run();
                    synchronize_ranks();
                    const double taken =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                            .count();
                    if (i == 2 || (i == 3 && taken < least)) { least = taken; }
                }
                return least;
            };
            std::vector<std::int32_t> drafts(b * options.draft_tokens);
            if (b > 1 && options.cuda_graphs) {
                batch_proposals[{b, std::int32_t(full)}].eager = !room();
            }
            const double proposal = timed([&] { draft(rows, std::span(tokens).first(b), drafts); });
            for (const std::uint32_t width : widths) {
                if (b > 1 && options.cuda_graphs) {
                    batch_verify_graphs[{b, std::int32_t(width)}].eager = !room();
                }
                batch_widths[b].push_back(
                    {width, proposal + timed([&] {
                         verify(rows, std::span(tokens).first(b * width));
                     })});
            }
        }
    }

    void grow_expert_cache(std::uint64_t keep) {
        if (!cache && !stream && !hybrid) { return; }
        if (hybrid && options.expert_cache_bytes != ExecutorOptions::kAutoExpertCache) { return; }
        std::vector<std::uint64_t> bytes(device.size(), 0);
        for (std::size_t r = 0; r < device.size(); ++r) {
            RankBinding bind(device, r);
            CUDA_CHECK(ninfer::wait_for_device());
            if (!hybrid) { cache_budgets[r].fixed = memory.ranks[r].expert_cache_bytes; }
            if (growing.empty()) {
                const auto room = cache_room(r);
                bytes[r] = hybrid
                               ? ExpertBudget{ExecutorOptions::kAutoExpertCache}.growth(room, keep)
                               : cache_budgets[r].growth(room, keep);
            }
        }
        if (stream && span_stack.p != nullptr) {
            // Of a stack that follows the prompts (extend_span), the part that stays backed.
            const std::uint64_t kept = span_kept != 0 ? span_kept : span_tokens;
            const std::uint64_t lent = stream->lend(
                0, span_stack.p,
                std::min(cache_budgets[0].remaining(), span_stack.bytes / span_tokens * kept));
            cache_budgets[0].fixed += lent;
            bytes[0] = std::min(bytes[0], cache_budgets[0].remaining());
            memory.ranks[0].lent_bytes += lent;
            memory.ranks[0].expert_cache_bytes += lent;
            memory.ranks[0].workspace_bytes -= lent;
            memory.expert_cache_bytes += lent;
            memory.workspace_bytes -= lent;
        }
        if (stream && workspace_lend_from > 0) {
            // The workspace that only a span's expert groups and a streamed Vision item's window
            // reach, as the expert cache borrows it.
            const std::uint64_t lent = stream->lend(
                0, static_cast<std::byte*>(ranks[0].workspace->base()) + workspace_lend_from,
                std::min<std::uint64_t>(cache_budgets[0].remaining(),
                                        ranks[0].workspace->capacity() - workspace_lend_from));
            workspace_lent_to_stream = lent > 0;
            cache_budgets[0].fixed += lent;
            bytes[0] = std::min(bytes[0], cache_budgets[0].remaining());
            memory.ranks[0].lent_bytes += lent;
            memory.ranks[0].expert_cache_bytes += lent;
            memory.ranks[0].workspace_bytes -= lent;
            memory.expert_cache_bytes += lent;
            memory.workspace_bytes -= lent;
        }
        // A cap must leave physical memory free. Count already allocated workspace
        // before allocating any extra pages. lend() rounds down to whole slots.
        std::vector<ExpertCache::Loan> loans;
        if (cache) {
            for (std::size_t r = 0; r < slot_pools.size(); ++r) {
                for (const auto& buffer : slot_pools[r].buffers) {
                    loans.push_back(
                        {.rank = r, .base = buffer.storage.p, .bytes = buffer.storage.bytes});
                }
            }
            if (span_stack.p != nullptr) {
                loans.push_back({.rank = 0, .base = span_stack.p, .bytes = span_stack.bytes});
            }
            if (workspace_lend_from > 0) {
                loans.push_back({.rank  = 0,
                                 .base  = static_cast<std::byte*>(ranks[0].workspace->base()) +
                                          workspace_lend_from,
                                 .bytes = ranks[0].workspace->capacity() - workspace_lend_from});
            }
            for (auto& loan : loans) {
                auto& budget     = cache_budgets[loan.rank];
                loan.bytes       = budget.reserve_loan(loan.bytes);
                bytes[loan.rank] = std::min(bytes[loan.rank], budget.remaining());
            }
            std::erase_if(loans, [](const auto& loan) { return loan.bytes == 0; });
        }
        std::vector<std::uint64_t> added;
        if (!growing.empty()) {
            // The positions no sequence has reached hold experts until one does.
            added.assign(device.size(), 0);
            growth_margin  = keep;
            growth_started = true;
            if (cache) {
                cache->make_elastic();
            } else {
                stream->make_elastic();
            }
            std::vector<std::uint64_t> state(device.size(), 0), stage(device.size(), 0);
            reach_stale = true;
            settle_reach(true);
            for (const GrowingPlane& plane : growing) {
                (plane.slot == kStagePlane || plane.slot == kSpanPlane ? stage
                                                                       : state)[plane.rank] +=
                    plane.buffer->bytes - plane.buffer->prefix_bytes();
            }
            for (const auto& kept : snapshot_regions) {
                if (const auto region = kept.lock()) {
                    memory.growing_bytes += region->buffer.bytes - region->buffer.prefix_bytes();
                }
            }
            for (std::size_t r = 0; r < device.size(); ++r) {
                added[r] = cache ? cache->elastic_bytes(r) : stream->elastic_bytes(r);
                memory.ranks[r].state_bytes -= state[r];
                memory.ranks[r].workspace_bytes -= stage[r];
                memory.state_bytes -= state[r];
                memory.workspace_bytes -= stage[r];
                memory.growing_bytes += state[r] + stage[r];
            }
        } else {
            added = cache ? cache->grow(bytes) : stream ? stream->grow(bytes) : hybrid->grow(bytes);
        }
        for (std::size_t r = 0; r < added.size(); ++r) {
            memory.ranks[r].expert_cache_bytes += added[r];
            memory.expert_cache_bytes += added[r];
        }
        if (cache) {
            // The new slots take the next most routed experts of the profile, as construction's
            // did.
            if (cache_profile) { cache->seed(*cache_profile); }
            if (!loans.empty()) {
                lent_ranks.assign(device.size(), 0);
                for (const auto& loan : loans) { lent_ranks[loan.rank] = 1; }
                const auto lent = cache->lend(loans);
                for (std::size_t r = 0; r < lent.size(); ++r) {
                    cache_budgets[r].fixed =
                        memory.ranks[r].expert_cache_bytes - added[r] + lent[r];
                    memory.ranks[r].lent_bytes += lent[r];
                    memory.ranks[r].expert_cache_bytes += lent[r];
                    memory.ranks[r].workspace_bytes -= lent[r];
                    memory.expert_cache_bytes += lent[r];
                    memory.workspace_bytes -= lent[r];
                }
                pools_lent = true;
            }
        }
        if (!hybrid) {
            for (std::size_t r = 0; r < device.size(); ++r) {
                RankBinding bind(device, r);
                auto room  = cache_room(r);
                auto& rank = memory.ranks[r];
                // Seeding the slots can change residency. Check after their first use.
                if (room.local && !growing.empty() && room.deficit(keep) != 0) {
                    (void)make_room(r, keep);
                    const auto mapped = cache ? cache->elastic_bytes(r) : stream->elastic_bytes(r);
                    rank.expert_cache_bytes -= added[r] - mapped;
                    memory.expert_cache_bytes -= added[r] - mapped;
                    added[r] = mapped;
                    room     = cache_room(r);
                }
                rank.cache_planned = true;
                rank.free_bytes    = room.available();
                rank.local_budget  = room.local.has_value();
                rank.elastic_bytes = growing.empty() ? 0 : added[r];
            }
        }
        // The kernels that split a call's routes read the new blocks as cached.
        if (misses) {
            for (std::size_t i = 0; i < expert_layers().size(); ++i) {
                misses->set_resident(i, resident_blocks(i));
            }
        }
    }

    // The device blocks that hold layer i's cached experts: the host cache's or the disk stream's.
    [[nodiscard]] ExpertCache::Ranges resident_blocks(std::size_t i) const {
        if (cache) { return cache->storage(i); }
        ExpertCache::Ranges out{};
        if (stream) {
            const auto blocks = stream->storage(i);
            std::copy(blocks.begin(), blocks.end(), out.begin());
        }
        return out;
    }

    // ---- MTP speculative decoding ------------------------------------------------------------

    void require_drafts(const char* what) const {
        if (!mtp && !drafter) {
            throw std::logic_error(std::string("qwen4_exp ") + what +
                                   ": the executor has no drafts");
        }
    }

    [[nodiscard]] bool can_draft(std::uint32_t s) const {
        const SequenceState& sequence = sequences.at(s);
        return (mtp || drafter) && sequence.drafter_follows && sequence.position > 0;
    }

    // ---- DFlash2 ------------------------------------------------------------------------------

    // The next pinned staging half, once the upload that last read it is done.
    std::int32_t* dflash2_stage() {
        const std::size_t half = std::exchange(dflash2_next, dflash2_next ^ 1U);
        CUDA_CHECK(ninfer::wait_for_event(dflash2_staged[half]));
        dflash2_next_half = half;
        return static_cast<std::int32_t*>(dflash2_staging[half]->data());
    }

    // Runs one sequence's DFlash2 call on the head rank's stream from its shape's graph: the first
    // run of a shape is eager, so every lazy initialization of its ops happens outside a capture,
    // and the second captures it. Its operands are the staged planes and the ring lanes they name,
    // so one graph serves every sequence.
    template <class Body> void dflash2_replay(PassGraphs& shape, const Body& body,
                                              bool draft_graphs = false) {
        RankState& rank = ranks[model.head_rank()];
        static const bool dspine_trace_env = std::getenv("NINFER_DSPINE_TRACE") != nullptr;
        const bool trace_eager = drafter.dspine2() != nullptr && dspine_trace_env;
        if (trace_eager || (!options.cuda_graphs && !draft_graphs) || shape.eager ||
            (shape.graphs.empty() && shape.runs++ == 0)) {
            body();
            return;
        }
        if (shape.graphs.empty()) {
            DecodeGraphDefinition definition;
            definition.capture(rank.stream, [&] {
                const pdl::ArchScope dependents;
                body();
            });
            shape.graphs.emplace_back().instantiate(definition);
        }
        shape.graphs.front().launch(rank.stream);
    }

    // Uploads `bytes` of the half dflash2_stage() returned to `to` on the head rank's stream.
    void dflash2_upload(void* to, std::size_t bytes) {
        RankState& rank = ranks[model.head_rank()];
        CUDA_CHECK(cudaMemcpyAsync(to, dflash2_staging[dflash2_next_half]->data(), bytes,
                                   cudaMemcpyHostToDevice, rank.stream));
        CUDA_CHECK(cudaEventRecord(dflash2_staged[dflash2_next_half], rank.stream));
    }

    // Projects committed positions' features into their sequences' ring lanes. With `width`,
    // one context call reads the runs as rows of `width` columns from `base` (run j at column
    // j * width, its other columns inert); else one call per run reads its columns of `features`.
    void dflash2_context(std::span<const ContextRun> runs, const void* base, std::int32_t width) {
        if (runs.empty()) { return; }
        RankBinding bind(device, model.head_rank());
        RankState& rank        = ranks[model.head_rank()];
        const std::size_t r    = io_region(options.sequences) / 4;
        const std::size_t rows = std::size_t(drafter->taps()) * config.hidden_size;
        const std::size_t positions_words = io_region(feature_columns) / 4;
        std::int32_t* host     = dflash2_stage();
        std::int32_t* counts   = host + positions_words;
        std::int32_t* lanes    = counts + r;
        std::size_t at         = 0;
        std::uint32_t min_count = ~0U, max_count = 0;
        for (std::size_t j = 0; j < runs.size(); ++j) {
            const ContextRun& run = runs[j];
            const std::int32_t columns = width > 0 ? width : run.count;
            for (std::int32_t i = 0; i < columns; ++i) {
                host[at + std::size_t(i)] = static_cast<std::int32_t>(run.position) + i;
            }
            at += std::size_t(columns);
            counts[j] = run.count;
            lanes[j]  = static_cast<std::int32_t>(run.sequence->slot);
            min_count = std::min(min_count, std::uint32_t(run.count));
            max_count = std::max(max_count, std::uint32_t(run.count));
        }
        dflash2_upload(io.context_positions, (positions_words + 2 * r) * 4);
        if (width > 0) {
            if (max_count == 0) { return; }
            const auto b = static_cast<std::int32_t>(runs.size());
            const DFlash2ContextCall call{
                .features  = Tensor(const_cast<void*>(base), DType::BF16,
                                    {static_cast<std::int32_t>(rows), width, b}),
                .positions = Tensor(io.context_positions, DType::I32, {width, b}),
                .counts    = Tensor(io.context_counts, DType::I32, {b}),
                .lanes     = Tensor(io.context_lanes, DType::I32, {b}),
                .min_count = min_count,
                .max_count = max_count};
            drafter->materialize(call, *rank.workspace, rank.stream);
            return;
        }
        at = 0;
        for (std::size_t j = 0; j < runs.size(); ++j) {
            const ContextRun& run = runs[j];
            if (run.count > 0) {
                const DFlash2ContextCall call{
                    .features =
                        Tensor(static_cast<std::uint16_t*>(features.p) +
                                   std::size_t(run.column) * rows,
                               DType::BF16, {static_cast<std::int32_t>(rows), run.count, 1}),
                    .positions = Tensor(io.context_positions + at, DType::I32, {run.count, 1}),
                    .counts    = Tensor(io.context_counts + j, DType::I32, {1}),
                    .lanes     = Tensor(io.context_lanes + j, DType::I32, {1}),
                    .min_count = std::uint32_t(run.count),
                    .max_count = std::uint32_t(run.count)};
                const auto body = [&] { drafter->materialize(call, *rank.workspace, rank.stream); };
                // A lone run from the first feature column (a verification's or a decode step's
                // commit) replays its length's graph.
                if (runs.size() == 1 && run.column == 0 &&
                    std::size_t(run.count) < dflash2_contexts.size()) {
                    dflash2_replay(dflash2_contexts[std::size_t(run.count)], body);
                } else {
                    body();
                }
            }
            at += std::size_t(run.count);
        }
    }

    // Whether a row of `samplers` (the drafting rows', runtime::draft_sampling) draws by Gumbel at
    // a positive temperature under --gumbel-sampling: then uploads them into dflash2_configs, row
    // j from samplers[j] and the rows past them greedy, and after such a call the greedy rows back,
    // on the head rank's stream.
    bool stage_dflash2_configs(std::span<const ops::SamplingConfig> samplers) {
        const bool coupled =
            options.sampled_drafts &&
            std::any_of(samplers.begin(), samplers.end(), [](const ops::SamplingConfig& c) {
                return c.draw == ops::kSampleDrawGumbel && c.temperature > 0.0F;
            });
        if (!coupled && !dflash2_coupled_configs) { return false; }
        CUDA_CHECK(ninfer::wait_for_event(dflash2_configs_copied));
        auto* host            = static_cast<ops::SamplingConfig*>(dflash2_config_staging->data());
        const std::size_t all = dflash2_configs.bytes / sizeof(ops::SamplingConfig);
        for (std::size_t j = 0; j < all; ++j) {
            host[j] = coupled && j < samplers.size() ? draft_sampler(samplers[j])
                                                     : ops::SamplingConfig{};
        }
        RankState& rank = ranks[model.head_rank()];
        CUDA_CHECK(cudaMemcpyAsync(dflash2_configs.p, host, dflash2_configs.bytes,
                                   cudaMemcpyHostToDevice, rank.stream));
        CUDA_CHECK(cudaEventRecord(dflash2_configs_copied, rank.stream));
        dflash2_coupled_configs = coupled;
        return coupled;
    }

    // One DFlash2 proposal for each of `drafting` (their anchors `anchors`): the block of the
    // anchor and draft_tokens masks against each ring lane, greedy, or for a row of `samplers`
    // that draws by Gumbel (stage_dflash2_configs) the drafter's own draws under the target's
    // keyed noise; the first `k` drafts of each row into `out` (rows `stride` long) and, with
    // `extents`, each row's length up to its first draft whose selector probability is at or
    // below the floor.
    void draft_dflash2(std::span<SequenceState* const> drafting,
                       std::span<const std::int32_t> anchors, std::span<std::int32_t> out,
                       std::span<std::uint32_t> extents, std::size_t k,
                       std::span<const ops::SamplingConfig> samplers) {
        RankBinding bind(device, model.head_rank());
        RankState& rank        = ranks[model.head_rank()];
        const bool coupled     = stage_dflash2_configs(samplers);
        const std::size_t b    = drafting.size();
        const std::size_t kk   = k;
        const auto w           = static_cast<std::int32_t>(k + 1);
        const std::size_t r    = io_region(options.sequences) / 4;
        std::int32_t* host     = dflash2_stage();
        for (std::size_t j = 0; j < b; ++j) {
            host[j]         = anchors[j];
            host[r + j]     = static_cast<std::int32_t>(drafting[j]->position);
            host[2 * r + j] = w;
            host[3 * r + j] = static_cast<std::int32_t>(drafting[j]->slot);
        }
        dflash2_upload(io.anchors, 4 * r * 4);
        const auto n  = static_cast<std::int32_t>(b);
        const auto ki = static_cast<std::int32_t>(kk);
        const DFlash2ProposalCall call{
            .anchors       = Tensor(io.anchors, DType::I32, {n}),
            .frontiers     = Tensor(io.frontiers, DType::I32, {n}),
            .valid_columns = Tensor(io.valid, DType::I32, {n}),
            .lanes         = Tensor(io.lanes, DType::I32, {n}),
            .configs       = static_cast<const ops::SamplingConfig*>(dflash2_configs.p),
            .batch         = n,
            .width         = w,
            .ids           = Tensor(io.ids, DType::I32, {w, n}),
            .positions     = Tensor(io.positions, DType::I32, {w, n}),
            .drafts        = Tensor(io.drafts, DType::I32, {ki, n}),
            .candidates    = Tensor(io.candidates, DType::I32, {drafter.dspine2() ? 1024 : 16, ki, n}),
            .proposal_q    = Tensor(io.q, DType::FP32, {drafter.dspine2() ? 1024 : 16, ki, n}),
            .confidence    = Tensor(io.confidence, DType::FP32, {ki, n}),
            .coupled       = coupled};
        const auto body = [&] { drafter->propose(call, *rank.workspace, rank.stream); };
        static const bool dspine_trace = std::getenv("NINFER_DSPINE_TRACE") != nullptr;
        static const bool draft_trace  = std::getenv("NINFER_DRAFT_TRACE") != nullptr;
        const auto propose_started = std::chrono::steady_clock::now();
        const bool draft_graphs = drafter.dspine2() != nullptr && !dspine_trace;
        if (b == 1) {
            dflash2_replay(
                (coupled ? dflash2_coupled_proposals : dflash2_proposals).at(std::size_t(w)), body,
                draft_graphs);
        } else if (const auto batched = batch_proposals.find({b, w});
                   batched != batch_proposals.end()) {
            if (coupled) {
                const auto [entry, fresh] = coupled_batch_proposals.try_emplace(batched->first);
                if (fresh) { entry->second.eager = batched->second.eager; }
                dflash2_replay(entry->second, body, draft_graphs);
            } else {
                dflash2_replay(batched->second, body, draft_graphs);
            }
        } else {
            body();
        }
        auto* drafts      = static_cast<std::int32_t*>(dflash2_readback->data());
        auto* confidences = reinterpret_cast<float*>(drafts + kk * b);
        CUDA_CHECK(cudaMemcpyAsync(drafts, io.drafts, kk * b * 4, cudaMemcpyDeviceToHost,
                                   rank.stream));
        CUDA_CHECK(cudaMemcpyAsync(confidences, io.confidence, kk * b * 4,
                                   cudaMemcpyDeviceToHost, rank.stream));
        // The expert cache takes the last verification's routes while the device drafts.
        settle_routes();
        CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        if ((dspine_trace && drafter.dspine2()) || draft_trace) {
            const auto propose_done = std::chrono::steady_clock::now();
            std::fprintf(stderr, "[%s] k=%zu propose+readback %.2f ms\n",
                         drafter.dspine2() ? "dspine-trace" : "draft-trace", k,
                         std::chrono::duration<double, std::milli>(
                             propose_done - propose_started).count());
        }
        draft_probabilities.assign(confidences, confidences + kk * b);
        const std::size_t stride = options.draft_tokens;
        for (std::size_t j = 0; j < b; ++j) {
            std::uint32_t length = static_cast<std::uint32_t>(k);
            for (std::size_t i = 0; i < k; ++i) {
                out[j * stride + i] = drafts[j * kk + i];
                const float p       = confidences[j * kk + i];
                if (!std::isfinite(p)) {
                    throw std::runtime_error("qwen4_exp: non-finite masked draft confidence");
                }
                if (options.draft_min_p > 0 && length == k && p <= options.draft_min_p) {
                    length = static_cast<std::uint32_t>(i + 1);
                }
            }
            for (std::size_t i = k; i < stride; ++i) { out[j * stride + i] = -1; }
            if (!extents.empty()) { extents[j] = length; }
        }
        if (draft_prefetch) {
            // The verification's n-gram rows of the anchors and the drafts it can verify: up to
            // the longest row's floor.
            std::vector<NgramContext> contexts;
            for (const auto* sequence : drafting) { contexts.push_back(sequence->context); }
            const std::size_t hinted =
                extents.empty() ? k : *std::max_element(extents.begin(), extents.end());
            settle_verification_prefetch();
            draft_prefetch->begin(std::move(contexts), anchors);
            draft_prefetch->hint(std::span<const std::int32_t>(out.data(), out.size()), stride,
                                 hinted);
        }
    }

    // Uploads an MTP pass's cells to the head rank's chain buffers: their token ids, positions
    // and 1-D RoPE positions, and for a catch-up over media their three-axis RoPE positions and
    // the cells that take a Vision embedding (empty otherwise).
    void stage_mtp(std::span<const std::int32_t> ids, std::span<const std::int32_t> positions,
                   std::span<const std::int32_t> rope, std::span<const std::int32_t> axes = {},
                   std::span<const std::int32_t> scatter = {}) {
        RankState& rank           = ranks[model.head_rank()];
        mtp_turn                  = (mtp_turn + 1) % mtp_staging.size();
        const StagedCells& staged = mtp_staging[mtp_turn];
        CUDA_CHECK(ninfer::wait_for_event(staged.read));
        auto* host                 = static_cast<std::int32_t*>(staged.host->data());
        const std::size_t capacity = mtp_ids.bytes / 4;
        const auto upload = [&](const DeviceBuffer& target, std::size_t at,
                                std::span<const std::int32_t> values) {
            if (values.empty()) { return; }
            std::memcpy(host + at, values.data(), values.size() * 4);
            CUDA_CHECK(cudaMemcpyAsync(target.p, host + at, values.size() * 4,
                                       cudaMemcpyHostToDevice, rank.stream));
        };
        upload(mtp_ids, 0, ids);
        upload(mtp_positions, capacity, positions);
        upload(mtp_rope, 2 * capacity, rope);
        upload(mtp_axes, 3 * capacity, axes);
        upload(mtp_scatter, 6 * capacity, scatter);
        CUDA_CHECK(cudaEventRecord(staged.read, rank.stream));
    }

    // Puts `count` FP32 stacks into an MTP pass's input plane (BF16, plane a of the head rank) from
    // column `column` on.
    void stage_hidden(const void* source, std::int32_t count, std::int32_t column) {
        RankState& rank  = ranks[model.head_rank()];
        const auto width = static_cast<std::int32_t>(config.hc_count * config.hidden_size);
        const Tensor from(const_cast<void*>(source), DType::FP32, {width, count});
        Tensor to(columns(rank.a, width, column, 2), DType::BF16, {width, count});
        ops::cast_fp32_to_bf16(from, to, rank.stream);
    }

    // The token embeddings of `n` cells into `out` (BF16 [hidden, n] on the head rank) from their
    // ids at `ids` (device I32 [n], head rank); a catch-up's `media` runs take the prompt's Vision
    // embeddings into the cells mtp_scatter names. The table and the embeddings live on rank 0, so
    // a split model looks the rows up there and copies them over: those of `staged` cells, whose
    // ids are the host's, right after rank 0's part of the chunk, without waiting for the head
    // rank.
    void embed_cells(const std::int32_t* ids, std::int32_t n, void* out,
                     std::span<const MediaRun> media, const StagedCells* staged) {
        const std::size_t head = model.head_rank();
        const auto h           = static_cast<std::int32_t>(config.hidden_size);
        RankState& last        = ranks[head];
        const auto take_media  = [&](void* rows, std::int32_t* cells, cudaStream_t stream) {
            Tensor to(rows, DType::BF16, {h, n});
            for (const MediaRun& run : media) {
                const Tensor source(static_cast<std::byte*>(vision_embeddings.p) +
                                        std::size_t(run.source) * std::size_t(h) * 2,
                                    DType::BF16, {h, run.count});
                ops::scatter(source, Tensor(cells + run.offset, DType::I32, {run.count}), to,
                             stream);
            }
        };
        if (head == 0) {
            Tensor rows(out, DType::BF16, {h, n});
            ops::embedding(Tensor(const_cast<std::int32_t*>(ids), DType::I32, {n}), embedding_table,
                           rows, last.stream);
            take_media(out, static_cast<std::int32_t*>(mtp_scatter.p), last.stream);
            return;
        }
        RankState& first = ranks[0];
        if (staged != nullptr) {
            const auto* host = static_cast<const std::int32_t*>(staged->host->data());
            {
                RankBinding bind(device, 0);
                CUDA_CHECK(cudaMemcpyAsync(staged->ids.p, host, std::size_t(n) * 4,
                                           cudaMemcpyHostToDevice, first.stream));
                if (!media.empty()) {
                    const auto cells = std::size_t(media.back().offset + media.back().count);
                    CUDA_CHECK(cudaMemcpyAsync(staged->scatter.p, host + 6 * (mtp_ids.bytes / 4),
                                               cells * 4, cudaMemcpyHostToDevice, first.stream));
                }
                Tensor rows(staged->rows.p, DType::BF16, {h, n});
                ops::embedding(Tensor(staged->ids.p, DType::I32, {n}), embedding_table, rows,
                               first.stream);
                take_media(staged->rows.p, static_cast<std::int32_t*>(staged->scatter.p),
                           first.stream);
                CUDA_CHECK(cudaEventRecord(staged->embedded, first.stream));
            }
            CUDA_CHECK(cudaStreamWaitEvent(last.stream, staged->embedded, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(out, device.rank(head).device, staged->rows.p,
                                           device.rank(0).device, std::size_t(h) * n * 2,
                                           last.stream));
            // The turn's buffers, rank 0's included, are free once the rows are over.
            CUDA_CHECK(cudaEventRecord(staged->read, last.stream));
            return;
        }
        CUDA_CHECK(cudaEventRecord(last.done, last.stream));
        {
            RankBinding bind(device, 0);
            CUDA_CHECK(cudaStreamWaitEvent(first.stream, last.done, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(first.ids, device.rank(0).device, ids,
                                           device.rank(head).device, std::size_t(n) * 4,
                                           first.stream));
            if (!media.empty()) {
                const auto cells = std::size_t(media.back().offset + media.back().count);
                CUDA_CHECK(cudaMemcpyPeerAsync(first.scatter, device.rank(0).device,
                                               mtp_scatter.p, device.rank(head).device, cells * 4,
                                               first.stream));
            }
            Tensor rows(first.mixed, DType::BF16, {h, n});
            ops::embedding(Tensor(first.ids, DType::I32, {n}), embedding_table, rows, first.stream);
            take_media(first.mixed, first.scatter, first.stream);
            CUDA_CHECK(cudaEventRecord(first.done, first.stream));
        }
        CUDA_CHECK(cudaStreamWaitEvent(last.stream, first.done, 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(out, device.rank(head).device, first.mixed,
                                       device.rank(0).device, std::size_t(h) * n * 2, last.stream));
        // Catch-up returns with this copy queued. The next prompt chunk can start on rank 0
        // before the head consumes its embeddings, so protect the source until the copy ends.
        CUDA_CHECK(cudaEventRecord(last.done, last.stream));
        {
            RankBinding bind(device, 0);
            CUDA_CHECK(cudaStreamWaitEvent(first.stream, last.done, 0));
        }
    }

    // The stacks an MTP pass's layer reads: for each of the `n` cells whose starting stacks are in
    // the head rank's input plane and whose token ids are at `ids` (device, head rank), the token's
    // normalised embedding, projected, joins every stream of the normalised stack (one norm over
    // all of a cell's streams, then a projection stream by stream) with unit weight. They stay in
    // the rank's stack plane, the layer's attention input in its mixed plane. A catch-up (not
    // `drafting`) over a media prompt's images or video takes their Vision embeddings (`media`).
    void mtp_enter(const std::int32_t* ids, std::int32_t n, bool drafting,
                   std::span<const MediaRun> media = {}, const StagedCells* staged = nullptr) {
        RankState& rank      = ranks[model.head_rank()];
        // MTP can overwrite the head rank's staging between target passes.
        if (tensor() && stream_slots != 0) {
            rank.kv_staged = nullptr;
            rank.kv_staged_end = 0;
        }
        const cudaStream_t s = rank.stream;
        WorkspaceArena& ws   = *rank.workspace;
        const auto h         = static_cast<std::int32_t>(config.hidden_size);
        const auto hc        = static_cast<std::int32_t>(config.hc_count);
        const float eps      = config.rms_norm_eps;
        embed_cells(ids, n, rank.mixed, media, staged);
        Tensor embedded(rank.mixed, DType::BF16, {h, n});
        Tensor embedded_norm(rank.d, DType::BF16, {h, n});
        Tensor token(rank.e, DType::BF16, {h, n});
        // The token's norm and projection run on the side stream beside the stack's.
        const bool beside =
            drafting && side_chains() && n <= kVectorTokens && plain(mtp->fc_embedding);
        const cudaStream_t aside = beside ? rank.side.stream : s;
        if (beside) {
            CUDA_CHECK(cudaEventRecord(rank.side.fork, s));
            CUDA_CHECK(cudaStreamWaitEvent(aside, rank.side.fork));
        }
        ops::rmsnorm(embedded, mtp->embedding_norm, eps, config.norm_unit_offset, embedded_norm,
                     aside);
        project(mtp->fc_embedding, embedded_norm, token, ws, aside);
        Tensor hidden(rank.a, DType::BF16, {hc * h, n});
        Tensor hidden_norm(rank.b, DType::BF16, {hc * h, n});
        ops::rmsnorm(hidden, mtp->hidden_norm, eps, config.norm_unit_offset, hidden_norm, s);
        Tensor streams(rank.c, DType::BF16, {h, hc * n});
        project(mtp->fc_hidden, Tensor(rank.b, DType::BF16, {h, hc * n}), streams, ws, s);
        if (beside) {
            CUDA_CHECK(cudaEventRecord(rank.side.join, aside));
            CUDA_CHECK(cudaStreamWaitEvent(s, rank.side.join));
        }
        Tensor stack(rank.stack, DType::FP32, {h, hc, n});
        ops::hyper_connection_expand(token, Tensor(rank.c, DType::BF16, {h, hc, n}), stack, s);
        Tensor mixed(rank.mixed, DType::BF16, {h, n});
        Tensor inject(rank.inject, DType::FP32, {hc, n});
        auto scope = ws.scope();
        ops::hyper_connection_read(stack, mtp->layer.attn_hc.weights(!drafting), eps, ws, mixed,
                                   &inject, s);
    }

    // The rest of an MTP pass once its attention output is in the rank's output plane: the write of
    // that output into the stacks and the layer's experts, which a catch-up (not `drafting`) only
    // routes to.
    void mtp_leave(std::int32_t n, bool drafting) {
        RankState& rank       = ranks[model.head_rank()];
        const cudaStream_t s  = rank.stream;
        WorkspaceArena& ws    = *rank.workspace;
        const auto h          = static_cast<std::int32_t>(config.hidden_size);
        const auto hc         = static_cast<std::int32_t>(config.hc_count);
        const LayerPlan& plan = mtp->layer;
        Tensor stack(rank.stack, DType::FP32, {h, hc, n});
        Tensor mixed(rank.mixed, DType::BF16, {h, n});
        Tensor inject(rank.inject, DType::FP32, {hc, n});
        {
            auto scope = ws.scope();
            ops::hyper_connection_write_read(stack, Tensor(rank.y, DType::BF16, {h, n}), inject,
                                             plan.mlp_hc.weights(!drafting), config.rms_norm_eps,
                                             ws, mixed, &inject, s);
        }
        if (drafting) {
            run_moe(plan, rank, n, layers.size());
            ops::hyper_connection_write(stack, Tensor(rank.y, DType::FP32, {h, n}), inject, s);
        } else if (!plan.dense) {
            route(plan, rank, n, layers.size());
        }
        record_mtp_routes(n);
    }

    // One MTP pass on the head rank over `n` cells whose starting stacks are in its input plane,
    // their token ids at `ids` and positions at `positions` (device, head rank): mtp_enter, then
    // the block's sparse-attention layer advances the stacks in the head rank's stack plane.
    // Drafting cells run the indexer on the sequences' scratch tails. A catch-up (not drafting)
    // keeps only what the cells leave in the sequences' state, the layer's KV, pooled keys and
    // indexer tail, which its attention input determines: with an expert cache of the block's
    // experts it also runs the attention and the router, whose routes the cache counts, but no
    // expert; else neither.
    // A catch-up over a media prompt's images or video takes their Vision embeddings (`media`)
    // and rotates its cells at the three-axis positions in mtp_axes (`axes`); the cells' 1-D RoPE
    // positions are at `rope`. `staged`: where the host still holds the cells, over pipeline
    // stages.
    void mtp_pass(std::span<const MtpPart> parts, std::int32_t n, const std::int32_t* ids,
                  const std::int32_t* positions, const std::int32_t* rope, bool drafting,
                  std::span<const MediaRun> media = {}, bool axes = false,
                  const StagedCells* staged = nullptr) {
        RankState& rank       = ranks[model.head_rank()];
        const LayerPlan& plan = mtp->layer;
        const bool kv_only    = !drafting && !(cache && mtp_expert_layer());
        mtp_enter(ids, n, drafting, media, staged);
        // The target pass's rotation state, which the cells' replaces until their attention ends.
        const bool target_axes          = std::exchange(mrope, axes);
        std::int32_t* const target_rope = rank.mrope;
        if (axes) { rank.mrope = static_cast<std::int32_t*>(mtp_axes.p); }
        try {
            std::vector<Part> cells;
            for (const MtpPart& part : parts) {
                cells.push_back(
                    {.sequence = part.sequence, .column = part.column, .count = part.count});
            }
            qsa_project(*plan.qsa, rank, cells, n, nullptr, rope, nullptr, !kv_only);
            for (std::size_t k = 0; k < parts.size(); ++k) {
                const MtpPart& part     = parts[k];
                SequenceState& sequence = *part.sequence;
                qsa_part(*plan.qsa, sequence.mtp, rank, cells[k], n,
                         {.positions = positions + part.column,
                          .rope      = rope + part.column,
                          .index     = nullptr,
                          .tail      = drafting ? sequence.mtp_scratch_tail.p : sequence.mtp.tail.p,
                          .first     = part.first},
                         kv_only);
            }
            if (!kv_only) { qsa_output(*plan.qsa, rank, cells, n, nullptr); }
        } catch (...) {
            mrope      = target_axes;
            rank.mrope = target_rope;
            throw;
        }
        mrope      = target_axes;
        rank.mrope = target_rope;
        if (!kv_only) { mtp_leave(n, drafting); }
    }

    // The MTP layer's routes for the expert cache, gathered over the passes between two target
    // passes (beyond a chunk of them the rest go uncounted), when the cache serves the block.
    void record_mtp_routes(std::int32_t n) {
        if (!cache || !mtp_expert_layer() || warming || capturing_draft ||
            mtp_routes + std::uint32_t(n) > options.prefill_chunk) {
            return;
        }
        RankState& rank           = ranks[model.head_rank()];
        const std::uint64_t top   = config.num_experts_per_tok;
        const std::uint64_t pairs = top * options.prefill_chunk;
        auto* host = static_cast<std::int32_t*>(route_host->data()) + layers.size() * pairs +
                     top * mtp_routes;
        CUDA_CHECK(cudaMemcpyAsync(host, route_records[layers.size()], std::size_t(top) * n * 4,
                                   cudaMemcpyDeviceToHost, rank.stream));
        CUDA_CHECK(cudaEventRecord(rank.routes, rank.stream));
        mtp_routes += std::uint32_t(n);
    }

    // The draft of each of the `n` single-cell parts of the last MTP pass: the block's final mixer,
    // the head, and the argmax over the public tokens into `out` (device I32 [n], head rank), or
    // with `sampled_step` (>= 0) the draw of each row's sampler at the step's keys
    // (mtp_draft_configs, mtp_draft_keys).
    void mtp_head(std::int32_t n, std::int32_t* out, std::int32_t* second = nullptr,
                  float* logprobs = nullptr, std::int32_t sampled_step = -1) {
        RankState& rank      = ranks[model.head_rank()];
        const cudaStream_t s = rank.stream;
        WorkspaceArena& ws   = *rank.workspace;
        const auto h         = static_cast<std::int32_t>(config.hidden_size);
        const Tensor stack(rank.stack, DType::FP32,
                           {h, static_cast<std::int32_t>(config.hc_count), n});
        Tensor mixed(rank.mixed, DType::BF16, {h, n});
        {
            auto scope = ws.scope();
            ops::hyper_connection_read(stack, mtp->final_mixer.weights(), config.rms_norm_eps, ws,
                                       mixed, nullptr, s);
        }
        Tensor tokens(out, DType::I32, {n});
        if (mtp->proposal) {
            proposal_head(mixed, tokens, second, logprobs, sampled_step);
            return;
        }
        Tensor logits(rank.logits, DType::BF16, {static_cast<std::int32_t>(config.vocab_size), n});
        if (tensor()) {
            // The multi-block sampler and the rank shortlists use the same total-order keys.
            // Keep the full logits when the caller also reads a probability or runner-up, or a
            // small shard's existing link carries fewer bytes than its shortlist.
            const int picks = sampled_step < 0 ? 1 : kSamplingTopKCap;
            const auto payload =
                std::size_t(std::min(head_columns, n)) * picks * sizeof(std::int64_t);
            const bool ids_only =
                !second && !logprobs &&
                (sampled_step < 0 || ops::sampling_workspace_capacity_bytes(domain, n, n) != 0) &&
                std::all_of(head_links.begin(), head_links.end(),
                            [&](const StageLink& link) { return link.slot_bytes() >= payload; });
            run_divided_mtp_head(mixed, ids_only ? out : nullptr, sampled_step);
            if (ids_only) { return; }
        } else {
            project(mtp->head, mixed, logits, ws, s);
        }
        if (sampled_step < 0 && !second && logprobs) {
            Tensor probabilities(logprobs, DType::FP32, {n});
            ops::argmax_logprobs(logits, nullptr, domain, tokens, probabilities, ws, s);
            return;
        }
        if (sampled_step >= 0) {
            auto scope = ws.scope();
            if (second) {
                // The prefetch reads the head's two best tokens beside the drawn one.
                Tensor best = ws.alloc(DType::I32, {n});
                Tensor alternative(second, DType::I32, {n});
                ops::argmax_top2(logits, best, alternative, domain, s);
            }
            const Tensor keys(static_cast<std::int32_t*>(mtp_draft_keys.p) +
                                  std::int64_t(sampled_step) * n,
                              DType::I32, {n});
            ops::sample(logits, tokens, domain,
                        static_cast<const ops::SamplingConfig*>(mtp_draft_configs.p), keys,
                        ops::kSamplePurposeDecode, ws, s);
        } else if (second) {
            Tensor alternative(second, DType::I32, {n});
            ops::argmax_top2(logits, tokens, alternative, domain, s);
        } else {
            ops::argmax(logits, tokens, domain, s);
        }
        if (logprobs) {
            Tensor probabilities(logprobs, DType::FP32, {n});
            ops::target_logprobs(logits, tokens, domain, probabilities, s);
        }
    }

    // mtp_head through the proposal head: its logits of the shortlisted tokens, whose argmax (and
    // second best) is mapped to public token ids. A sampled row draws over the public tokens from
    // the shortlist's logits (every other token's -inf), each token's draw keyed by its own id as
    // the target's is; a greedy row keeps the shortlist's argmax, whose equal maxima select the
    // lowest shortlist row. `logprobs` is the drafted token's log-probability over the shortlist.
    void proposal_head(const Tensor& mixed, Tensor& tokens, std::int32_t* second,
                       float* logprobs, std::int32_t sampled_step) {
        RankState& rank      = ranks[model.head_rank()];
        const cudaStream_t s = rank.stream;
        WorkspaceArena& ws   = *rank.workspace;
        const std::int32_t n = mixed.ne[1], rows = mtp->proposal_rows;
        const std::int32_t* ids = mtp->proposal_ids;
        Tensor subset(rank.logits, DType::BF16, {rows, n});
        draft_logits(*mtp->proposal, mixed, subset, ws, s);
        auto scope = ws.scope();
        Tensor probabilities(logprobs, DType::FP32, {n});
        if (sampled_step < 0 && !second && logprobs) {
            ops::argmax_logprobs(subset, ids, rows, tokens, probabilities, ws, s);
            return;
        }
        if (second) {
            Tensor alternative(second, DType::I32, {n});
            ops::argmax_top2(subset, tokens, alternative, rows, s);
            ops::proposal_remap_token_ids(alternative, ids, rows, s);
        } else {
            ops::argmax(subset, tokens, rows, s);
        }
        if (logprobs && sampled_step < 0) {
            ops::target_logprobs(subset, tokens, rows, probabilities, s);
        }
        ops::proposal_remap_token_ids(tokens, ids, rows, s);
        if (sampled_step < 0) { return; }
        const auto* configs = static_cast<const ops::SamplingConfig*>(mtp_draft_configs.p);
        Tensor expanded     = ws.alloc(DType::FP32, {domain, n});
        ops::proposal_expand_logits(subset, ids, rows, expanded, s);
        const Tensor keys(static_cast<std::int32_t*>(mtp_draft_keys.p) +
                              std::int64_t(sampled_step) * n,
                          DType::I32, {n});
        Tensor sampled = ws.alloc(DType::I32, {n});
        ops::sample(expanded, sampled, domain, configs, keys, ops::kSamplePurposeDecode, ws, s);
        ops::proposal_select_sampled(tokens, sampled, configs, s);
        if (logprobs) { ops::target_logprobs(expanded, tokens, domain, probabilities, s); }
    }

    // Tensor parallelism: the head of the MTP block's drafts divided over the ranks. Rank 0 sends
    // its read of the block's stack (`mixed`, BF16 [hidden, n]) to every other rank, each rank
    // projects its rows of the head, and rank 0 places its rows and every other rank's, which come
    // over that rank's head link, into the logits, head_columns columns at a time. The other
    // ranks' streams fork from rank 0's and join it again, so a captured draft spans every rank.
    // An ID-only draft exchanges one ordered key per column for greedy, or up to the sampler's
    // top-k cap for a draw. Rank zero draws with the request's original position and global ids.
    void run_divided_mtp_head(const Tensor& mixed, std::int32_t* ids, int sampled_step) {
        const std::size_t n        = device.size();
        const auto h               = static_cast<std::int32_t>(config.hidden_size);
        const auto vocab           = static_cast<std::size_t>(config.vocab_size);
        const std::int32_t columns = mixed.ne[1];
        const auto& bounds         = model.weights().head_rows;
        const auto rows_of = [&](std::size_t r) { return static_cast<std::int32_t>(head_rows(r)); };
        const auto on      = [&](std::size_t r, const auto& f) {
            RankBinding bind(device, r);
            f(ranks[r]);
        };
        const int picks        = sampled_step < 0 ? 1 : kSamplingTopKCap;
        const auto select_keys = [&](const Tensor& part, int first, Tensor& keys, RankState& rank) {
            const int valid = std::clamp(domain - first, 0, part.ne[0]);
            if (sampled_step < 0) {
                Tensor best = keys.view({part.ne[1]});
                ops::argmax_shard(part, first, valid, best, rank.stream);
            } else {
                ops::draft_shard_candidates(part, first, valid, keys, *rank.workspace, rank.stream);
            }
        };
        if (std::size_t(columns) > options.sequences) {
            throw std::logic_error("qwen4_exp: a divided draft head reads one column a sequence");
        }
        on(0, [&](RankState& rank) { CUDA_CHECK(cudaEventRecord(rank.fork, rank.stream)); });
        for (std::size_t r = 1; r < n; ++r) {
            on(0, [&](RankState& rank) {
                draft_links[r - 1].send(mixed.data, mixed.bytes(), 0, rank.stream);
            });
            on(r, [&](RankState& rank) {
                CUDA_CHECK(cudaStreamWaitEvent(rank.stream, ranks[0].fork, 0));
                draft_links[r - 1].recv(rank.mixed, mixed.bytes(), 0, rank.stream);
            });
        }
        RankState& first    = ranks[0];
        auto scope          = first.workspace->scope();
        std::int32_t widest = 0;
        for (std::size_t r = 0; r < n; ++r) { widest = std::max(widest, rows_of(r)); }
        const Tensor buffer = first.workspace->alloc(DType::BF16, {widest, head_columns});
        std::size_t slot    = 0;
        for (std::int32_t c = 0; c < columns; c += head_columns, slot ^= 1U) {
            const std::int32_t count = std::min(head_columns, columns - c);
            const auto input         = [&](std::size_t r) {
                auto* base = static_cast<std::byte*>(r == 0 ? mixed.data : ranks[r].mixed);
                return Tensor(base + std::size_t(c) * h * 2, DType::BF16, {h, count});
            };
            for (std::size_t r = 1; r < n; ++r) {
                on(r, [&](RankState& rank) {
                    Tensor part(rank.logits, DType::BF16, {rows_of(r), count});
                    project(mtp->rank_heads[r - 1], input(r), part, *rank.workspace, rank.stream);
                    if (ids) {
                        auto temp   = rank.workspace->scope();
                        Tensor keys = rank.workspace->alloc(DType::I64, {picks, count});
                        select_keys(part, static_cast<int>(bounds[r]), keys, rank);
                        head_links[r - 1].send(keys.data, keys.bytes(), slot, rank.stream);
                    } else {
                        head_links[r - 1].send(part.data, part.bytes(), slot, rank.stream);
                    }
                });
            }
            on(0, [&](RankState& rank) {
                const auto place = [&](std::size_t r) {
                    const std::size_t row_bytes = std::size_t(rows_of(r)) * 2;
                    CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(rank.logits) +
                                                     (std::size_t(c) * vocab + bounds[r]) * 2,
                                                 vocab * 2, buffer.data, row_bytes, row_bytes,
                                                 std::size_t(count), cudaMemcpyDeviceToDevice,
                                                 rank.stream));
                };
                Tensor own(buffer.data, DType::BF16, {rows_of(0), count});
                project(mtp->head, input(0), own, *rank.workspace, rank.stream);
                if (ids) {
                    auto temp = rank.workspace->scope();
                    Tensor all =
                        rank.workspace->alloc(DType::I64, {picks, count, static_cast<int>(n)});
                    Tensor keys(all.data, DType::I64, {picks, count});
                    select_keys(own, 0, keys, rank);
                    auto* entries = static_cast<std::int64_t*>(all.data);
                    for (std::size_t r = 1; r < n; ++r) {
                        head_links[r - 1].recv(entries + r * count * picks, keys.bytes(), slot,
                                               rank.stream);
                    }
                    Tensor winners(ids + c, DType::I32, {count});
                    if (sampled_step < 0) {
                        ops::argmax_merge_shards(all.view({count, static_cast<int>(n)}), winners,
                                                 rank.stream);
                    } else {
                        const auto* configs =
                            static_cast<const ops::SamplingConfig*>(mtp_draft_configs.p);
                        auto* positions = static_cast<int*>(mtp_draft_keys.p) +
                                          std::int64_t(sampled_step) * columns + c;
                        ops::sample_draft_shards(all, domain, configs + c,
                                                 Tensor(positions, DType::I32, {count}),
                                                 ops::kSamplePurposeDecode, winners, rank.stream);
                    }
                    return;
                }
                place(0);
                for (std::size_t r = 1; r < n; ++r) {
                    head_links[r - 1].recv(buffer.data,
                                           std::size_t(rows_of(r)) * std::size_t(count) * 2, slot,
                                           rank.stream);
                    place(r);
                }
            });
        }
        for (std::size_t r = 1; r < n; ++r) {
            on(r, [&](RankState& rank) { CUDA_CHECK(cudaEventRecord(rank.join, rank.stream)); });
            on(0, [&](RankState& rank) {
                CUDA_CHECK(cudaStreamWaitEvent(rank.stream, ranks[r].join, 0));
            });
        }
    }

    // Each rank projects the drafter's final hidden columns through its own vocabulary rows.
    // Rank zero merges the sixteen best represented scores and global token ids per rank.
    void select_dflash2_shards(const Tensor& hidden, Tensor& ids, Tensor& scores,
                               WorkspaceArena& work, cudaStream_t stream) {
        const int h = hidden.ne[0], columns = hidden.ne[1];
        const int nr      = static_cast<int>(device.size());
        const auto select = [&](int r, const Tensor& input, Tensor& list, WorkspaceArena& ws,
                                cudaStream_t local) {
            auto temp       = ws.scope();
            const int rows  = static_cast<int>(head_rows(r));
            const int begin = static_cast<int>(model.weights().head_rows[r]);
            Tensor logits   = ws.alloc(DType::BF16, {rows, input.ne[1]});
            project(dflash2_rank_heads[r], input, logits, ws, local);
            ops::candidate_topk_shard(logits, begin, std::clamp(domain - begin, 0, rows), list, ws,
                                      local);
        };
        CUDA_CHECK(cudaEventRecord(ranks[0].fork, stream));
        for (int r = 1; r < nr; ++r) {
            RankBinding bind(device, r);
            CUDA_CHECK(cudaStreamWaitEvent(ranks[r].stream, ranks[0].fork, 0));
        }
        std::size_t slot = 0;
        for (int c = 0; c < columns; c += dflash2_head_columns, slot ^= 1U) {
            auto temp       = work.scope();
            const int count = std::min(columns - c, dflash2_head_columns);
            Tensor input(static_cast<std::uint16_t*>(hidden.data) + std::int64_t(c) * h,
                         DType::BF16, {h, count});
            Tensor lists = work.alloc(DType::I64, {kDFlashCandidates, count, nr});
            for (int r = 1; r < nr; ++r) {
                draft_links[r - 1].send(input.data, input.bytes(), slot, stream);
                RankBinding bind(device, r);
                RankState& rank = ranks[r];
                auto scratch    = rank.workspace->scope();
                Tensor copy     = rank.workspace->alloc(DType::BF16, {h, count});
                Tensor list     = rank.workspace->alloc(DType::I64, {kDFlashCandidates, count});
                draft_links[r - 1].recv(copy.data, copy.bytes(), slot, rank.stream);
                select(r, copy, list, *rank.workspace, rank.stream);
                head_links[r - 1].send(list.data, list.bytes(), slot, rank.stream);
            }
            Tensor own(lists.data, DType::I64, {kDFlashCandidates, count});
            select(0, input, own, work, stream);
            for (int r = 1; r < nr; ++r) {
                auto* out = static_cast<std::byte*>(lists.data) + r * own.bytes();
                head_links[r - 1].recv(out, own.bytes(), slot, stream);
            }
            const auto offset = std::int64_t(c) * kDFlashCandidates;
            Tensor id(static_cast<int*>(ids.data) + offset, DType::I32, {kDFlashCandidates, count});
            Tensor score(static_cast<float*>(scores.data) + offset, DType::FP32,
                         {kDFlashCandidates, count});
            ops::candidate_topk_merge(lists, id, score, stream);
        }
        for (int r = 1; r < nr; ++r) {
            {
                RankBinding bind(device, r);
                CUDA_CHECK(cudaEventRecord(ranks[r].join, ranks[r].stream));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, ranks[r].join, 0));
        }
    }

    // Keeps the stack of each sequence's last committed position, which its next MTP cell starts
    // from, out of the head rank's stack plane.
    void keep_stacks(std::span<const Committed> committed) {
        RankState& rank  = ranks[model.head_rank()];
        const auto width = std::size_t(config.hc_count) * config.hidden_size;
        for (const Committed& c : committed) {
            if (!c.sequence->drafter_follows || c.count == 0) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(c.sequence->mtp_pending.p,
                                       rank.stack + width * std::size_t(c.column + c.count - 1),
                                       width * 4, cudaMemcpyDeviceToDevice, rank.stream));
        }
    }

    // Advances the MTP block over what a target pass committed: for each sequence the cells from
    // its last position before the pass (whose stack it kept) to the second to last committed
    // position, each pairing that position's stack with the next token, and keeps the last
    // committed position's stack for the next cell. The target's stacks are still in the head
    // rank's stack plane.
    void mtp_catch_up(std::span<const Committed> committed) {
        RankBinding bind(device, model.head_rank());
        RankState& rank  = ranks[model.head_rank()];
        const auto width = std::size_t(config.hc_count) * config.hidden_size;
        std::vector<MtpPart> parts;
        std::vector<std::int32_t> ids, positions, rope, scatter;
        // A cell rotates at its position's RoPE position as the target does, on three axes in a
        // pass that holds media positions; the cell before a media token takes that token's
        // Vision embedding.
        std::vector<MediaRun> media;
        bool axes      = false;
        std::int32_t n = 0;
        for (const Committed& c : committed) {
            SequenceState& sequence = *c.sequence;
            if (!sequence.drafter_follows || c.count == 0) { continue; }
            // A sequence's first position has no stack before it.
            const bool kept           = c.position > 0;
            const std::int32_t cells  = c.count - (kept ? 0 : 1);
            const std::uint32_t first = kept ? c.position - 1 : 0;
            if (cells == 0) { continue; }
            if (kept) { stage_hidden(sequence.mtp_pending.p, 1, n); }
            if (c.count > 1) {
                stage_hidden(rank.stack + width * std::size_t(c.column), c.count - 1,
                             n + (kept ? 1 : 0));
            }
            parts.push_back({&sequence, n, cells, first});
            ids.insert(ids.end(), c.tokens.begin() + (kept ? 0 : 1), c.tokens.end());
            for (std::int32_t q = 0; q < cells; ++q) {
                const std::size_t at = first + std::size_t(q);
                positions.push_back(static_cast<std::int32_t>(at));
                rope.push_back(rope_at(sequence, at, 0));
                axes = axes || rope_at(sequence, at, 1) != rope.back() ||
                       rope_at(sequence, at, 2) != rope.back();
                const std::int32_t column = at + 1 < sequence.media_columns.size()
                                                ? sequence.media_columns[at + 1]
                                                : -1;
                if (column < 0) { continue; }
                if (!media.empty() && media.back().source + media.back().count == column) {
                    ++media.back().count;
                } else {
                    media.push_back({.source = column,
                                     .count  = 1,
                                     .offset = static_cast<std::int32_t>(scatter.size())});
                }
                scatter.push_back(n + q);
            }
            n += cells;
        }
        // Once the casts above have read the old ones.
        keep_stacks(committed);
        if (n == 0) { return; }
        std::vector<std::int32_t> three;
        if (axes) {
            three.resize(3 * std::size_t(n));
            for (const MtpPart& part : parts) {
                for (std::int32_t q = 0; q < part.count; ++q) {
                    for (std::size_t axis = 0; axis < 3; ++axis) {
                        three[axis * std::size_t(n) + std::size_t(part.column + q)] =
                            rope_at(*part.sequence, part.first + std::size_t(q), axis);
                    }
                }
            }
        }
        stage_mtp(ids, positions, rope, three, scatter);
        mtp_pass(parts, n, static_cast<const std::int32_t*>(mtp_ids.p),
                 static_cast<const std::int32_t*>(mtp_positions.p),
                 static_cast<const std::int32_t*>(mtp_rope.p), false, media, axes,
                 model.head_rank() != 0 ? &mtp_staging[mtp_turn] : nullptr);
    }

    // Runs an MTP chain of one sequence, `body`, on the head rank's stream from its shape's graph
    // (PassGraphs) with `graph`, else eagerly.
    template <class Body>
    void replay_chain(PassGraphs& shape, const SequenceState* sequence, bool graph,
                      const Body& body, const std::function<void()>& prepare = {}) {
        RankState& rank = ranks[model.head_rank()];
        if (!graph || (shape.graphs.empty() && shape.runs++ == 0)) {
            body();
            return;
        }
        if (shape.graphs.empty() || shape.sequence != sequence) {
            DecodeGraphDefinition definition;
            capturing_draft = true;
            try {
                if (prepare) { prepare(); }
                definition.capture(rank.stream, [&] {
                    std::optional<pdl::ArchScope> dependents;
                    if (!plain_graphs()) { dependents.emplace(); }
                    body();
                });
            } catch (...) {
                capturing_draft = false;
                throw;
            }
            capturing_draft = false;
            if (shape.graphs.empty()) {
                shape.graphs.emplace_back().instantiate(definition);
            } else {
                shape.graphs.front().update(definition);
            }
            shape.sequence = sequence;
        }
        shape.graphs.front().launch(rank.stream);
    }

    // ---- Drafts that follow a verification ------------------------------------------------------

    // follow()'s words on the head rank for `drafts` drafts a round, each plane 16-byte aligned:
    // its cells (up to drafts + 2) and steps, and last what the host reads: the column of the run's
    // last token and the number of cells kept, the anchor with the drafts after it (a masked
    // drafter's at kMasked), and the drafts' log-probabilities (its probabilities).
    struct FollowPlanes {
        static constexpr std::size_t kMasked = 4;
        std::int32_t* ids                    = nullptr;
        std::int32_t* positions              = nullptr;
        std::int32_t* rope                   = nullptr;
        std::int32_t* step_positions         = nullptr;
        std::int32_t* step_rope              = nullptr;
        std::int32_t* column                 = nullptr;
        std::int32_t* cells                  = nullptr;
        std::int32_t* step_ids               = nullptr;
        float* logprobs                      = nullptr;

        FollowPlanes(void* words, std::size_t drafts) {
            auto* at        = static_cast<std::int32_t*>(words);
            const auto take = [&](std::size_t n) { return std::exchange(at, at + plane(n)); };
            ids             = take(drafts + 2);
            positions       = take(drafts + 2);
            rope            = take(drafts + 2);
            step_positions  = take(drafts);
            step_rope       = take(drafts);
            column          = take(2);
            cells           = column + 1;
            step_ids        = take(kMasked + drafts);
            logprobs        = reinterpret_cast<float*>(take(drafts));
        }

        [[nodiscard]] static constexpr std::size_t plane(std::size_t n) { return (n + 3) / 4 * 4; }

        [[nodiscard]] static std::size_t result_words(std::size_t drafts) {
            return plane(2) + plane(kMasked + drafts) + plane(drafts);
        }

        [[nodiscard]] static std::size_t words(std::size_t drafts) {
            return 3 * plane(drafts + 2) + 2 * plane(drafts) + result_words(drafts);
        }

        // A masked drafter's live block width (kLanes) and the lanes of every sequence (kLanes
        // each) follow the planes.
        static constexpr std::size_t kLanes = 4;

        [[nodiscard]] static std::int32_t* block_width(void* words, std::size_t drafts) {
            return static_cast<std::int32_t*>(words) + FollowPlanes::words(drafts);
        }
    };

    // Whether the next drafts of a lone sequence may follow its verification (follow()): the MTP
    // block or the masked drafter in CUDA Graphs on one device that holds every expert.
    [[nodiscard]] bool follows() const {
        return !model.dmtp() && (mtp || options.dflash2 || options.dspine) && options.follow_drafts &&
               options.cuda_graphs && device.size() == 1 && !cache && !stream && !hybrid && !misses;
    }

    // Whether follow() takes a verification of `width` tokens of `sequence`: a drafted round's,
    // with room for the next round; with the MTP block its cells are one attention call of vector
    // products, from a position with one RoPE axis.
    [[nodiscard]] bool followable(const SequenceState& sequence, std::uint32_t width) const {
        if (!follows() || width < 2 || width > options.draft_tokens + 1 ||
            !sequence.drafter_follows || sequence.position == 0 ||
            sequence.position + width + options.draft_tokens + 1 > reach(sequence)) {
            return false;
        }
        if (drafter) { return true; }
        if (width + 1 > std::uint32_t(kVectorTokens)) { return false; }
        const std::size_t before = sequence.position - 1;
        const std::int32_t rope  = rope_at(sequence, before, 0);
        return rope_at(sequence, before, 1) == rope && rope_at(sequence, before, 2) == rope;
    }

    // Chains the next round's drafts to the last verify(), of one sequence, before the host knows
    // the run it licenses (Executor::follow).
    bool follow(std::uint32_t s, const Tensor& licensed, const Tensor& count, std::int32_t length,
                const ops::SamplingConfig* sampler) {
        SequenceState& sequence = sequences.at(s);
        if (verified.size() != 1 || verified.front() != &sequence ||
            licensed.ne[0] != verified_widths.front() ||
            !followable(sequence, std::uint32_t(verified_widths.front()))) {
            return false;
        }
        publish_mentions();
        RankBinding bind(device, model.head_rank());
        RankState& rank          = ranks[model.head_rank()];
        const std::int32_t width = verified_widths.front();
        const auto steps         = static_cast<std::int32_t>(options.draft_tokens);
        // A DFlash2 drafter's coupled chain draws under the target's noise at its frontier
        // (stage_dflash2_configs); an MTP block's, at the keys in mtp_draft_keys.
        const bool sampled = options.sampled_drafts && sampler && sampler->temperature > 0.0F &&
                             (drafter ? sampler->draw == ops::kSampleDrawGumbel : mtp.has_value());
        if (drafter) {
            stage_dflash2_configs(sampled ? std::span(sampler, 1)
                                          : std::span<const ops::SamplingConfig>{});
        } else if (sampled) {
            auto* host = static_cast<ops::SamplingConfig*>(mtp_draft_staging->data());
            *host      = draft_sampler(*sampler);
            CUDA_CHECK(cudaMemcpyAsync(mtp_draft_configs.p, host, sizeof(*host),
                                       cudaMemcpyHostToDevice, rank.stream));
        }
        CUDA_CHECK(cudaEventRecord(follow_fork, rank.stream));
        const FollowPlanes f(follow_words.p, options.draft_tokens);
        const auto words = [](std::int32_t* data, std::int32_t n) {
            return Tensor(data, DType::I32, {n});
        };
        ops::MtpFollowOutputs out;
        out.cell_ids       = words(f.ids, width + 1);
        out.cell_positions = words(f.positions, width + 1);
        out.cell_rope      = words(f.rope, width + 1);
        out.column         = words(f.column, 1);
        out.cells          = words(f.cells, 1);
        out.step_ids       = words(f.step_ids, 1);
        out.step_positions = words(f.step_positions, steps);
        out.step_rope      = words(f.step_rope, steps);
        if (sampled && !drafter) {
            out.step_keys = words(static_cast<std::int32_t*>(mtp_draft_keys.p), steps);
        }
        const std::uint32_t position = sequence.position;
        // A masked block rotates by position: its frontier, p + L, takes the steps' RoPE plane.
        const std::int32_t before =
            drafter ? std::int32_t(position) : rope_at(sequence, position - 1, 0);
        const std::int32_t rope =
            drafter ? std::int32_t(position) + 1 : rope_at(sequence, position, 0);
        ops::mtp_prepare_follow(licensed, count, sequence.verify_tokens.front(),
                                std::int32_t(position), before, rope, length, domain, out,
                                rank.stream);
        std::vector<DecodeGraphDefinition> tails;
        const bool conditional = !drafter && mtp_logprobs.p && steps > 1;
        replay_chain((sampled ? sampled_follow_graphs : follow_graphs).at(std::size_t(width)),
                     &sequence, true,
                     [&] {
                         if (drafter) {
                             follow_masked(sequence, width, sampled);
                         } else {
                             follow_chain(sequence, width, sampled, tails);
                         }
                     },
                     [&] {
                         if (!conditional) { return; }
                         FollowWorkspace workspace(rank, follow_stack.p, follow_logits.p);
                         tails.resize(steps - 1);
                         for (int i = 1; i < steps; ++i) {
                             tails[i - 1].capture(rank.stream, [&] {
                                 std::optional<pdl::ArchScope> dependents;
                                 if (!plain_graphs()) { dependents.emplace(); }
                                 follow_step(sequence, f, i, sampled);
                             });
                         }
                     });
        CUDA_CHECK(cudaMemcpyAsync(follow_result->data(), f.column,
                                   FollowPlanes::result_words(options.draft_tokens) * 4,
                                   cudaMemcpyDeviceToHost, rank.stream));
        CUDA_CHECK(cudaEventRecord(follow_done, rank.stream));
        followed = {.sequence = &sequence,
                    .position = position,
                    .width    = width,
                    .length   = length,
                    .sampler  = sampled ? std::optional(draft_sampler(*sampler)) : std::nullopt};
        return true;
    }

    // The masked drafter's chain: the context of the run's tokens into the sequence's ring lane
    // (its columns past the run are inert), then the block from the run's last token, greedy or
    // `coupled` (dflash2_configs' first row).
    void follow_masked(SequenceState& sequence, std::int32_t width, bool coupled) {
        RankState& rank = ranks[model.head_rank()];
        const FollowPlanes f(follow_words.p, options.draft_tokens);
        const auto k       = static_cast<std::int32_t>(options.draft_tokens);
        const auto rows    = static_cast<std::int32_t>(drafter->taps() * config.hidden_size);
        std::int32_t* live = FollowPlanes::block_width(follow_words.p, options.draft_tokens);
        const auto words   = [](std::int32_t* data, std::int32_t n, std::int32_t b = 1) {
            return Tensor(data, DType::I32, {n, b});
        };
        const Tensor lane = words(live + FollowPlanes::kLanes * (1 + sequence.slot), 1);
        drafter->materialize({.features  = Tensor(features.p, DType::BF16, {rows, width, 1}),
                              .positions = words(f.rope, width),
                              .counts    = words(f.column, 1),
                              .lanes     = lane,
                              .min_count = 1,
                              .max_count = std::uint32_t(width)},
                             *rank.workspace, rank.stream);
        drafter->propose({.anchors       = words(f.step_ids, 1),
                          .frontiers     = words(f.step_rope, 1),
                          .valid_columns = words(live, 1),
                          .lanes         = lane,
                          .configs    = static_cast<const ops::SamplingConfig*>(dflash2_configs.p),
                          .batch      = 1,
                          .width      = k + 1,
                          .ids        = words(io.ids, k + 1),
                          .positions  = words(io.positions, k + 1),
                          .drafts     = words(f.step_ids + FollowPlanes::kMasked, k),
                          .candidates = Tensor(io.candidates, DType::I32,
                                               {drafter.dspine2() ? 1024 : 16, k, 1}),
                          .proposal_q = Tensor(io.q, DType::FP32,
                                               {drafter.dspine2() ? 1024 : 16, k, 1}),
                          .confidence = Tensor(f.logprobs, DType::FP32, {k, 1}),
                          .coupled    = coupled},
                         *rank.workspace, rank.stream);
    }

    struct FollowWorkspace {
        RankState& rank;
        float* stack;
        void* logits;

        FollowWorkspace(RankState& r, void* draft_stack, void* draft_logits)
            : rank(r), stack(std::exchange(r.stack, static_cast<float*>(draft_stack))),
              logits(std::exchange(r.logits, draft_logits)) {}

        ~FollowWorkspace() {
            rank.stack  = stack;
            rank.logits = logits;
        }
    };

    void follow_step(SequenceState& sequence, const FollowPlanes& f, int i, bool sampled) {
        RankState& rank = ranks[model.head_rank()];
        const MtpPart part{&sequence, 0, 1, 0};
        stage_hidden(rank.stack, 1, 0);
        mtp_pass(std::span(&part, 1), 1, f.step_ids + i, f.step_positions + i, f.step_rope + i,
                 true);
        mtp_head(1, f.step_ids + i + 1, nullptr, mtp_logprobs.p ? f.logprobs + i : nullptr,
                 sampled ? i : -1);
    }

    // follow()'s MTP chain over the cells that mtp_prepare_follow() wrote. The cell of the position
    // before the verification pairs the stack the sequence kept with the verification's first
    // token; each verified position's cell pairs its stack with the token licensed after it. Every
    // cell appends its KV and pools its blocks: those past the run, which nothing reads, are
    // written again before a query reaches them. The run's last cell alone attends and drafts, and
    // the steps after it follow from its draft, as in draft(). The sequence's indexer tail stays
    // where it was: commit() moves it over the cells of the tokens it keeps.
    void follow_chain(SequenceState& sequence, std::int32_t width, bool sampled,
                      const std::vector<DecodeGraphDefinition>& tails) {
        RankState& rank      = ranks[model.head_rank()];
        const cudaStream_t s = rank.stream;
        const QsaPlan& a     = *mtp->layer.qsa;
        const std::int32_t n = width + 1;
        const FollowPlanes f(follow_words.p, options.draft_tokens);
        stage_hidden(sequence.mtp_pending.p, 1, 0);
        stage_hidden(rank.stack, width, 1);

        // The chain's own stacks and logits: the verification's are commit()'s and the policy's.
        FollowWorkspace verification(rank, follow_stack.p, follow_logits.p);

        const bool ahead = mtp_read_ahead();
        mtp_enter(f.ids, n, true);
        const Part cells{.sequence = &sequence, .column = 0, .count = n};
        qsa_project(a, rank, std::span(&cells, 1), n, follow_index.p, f.rope, nullptr, true, false);
        qsa_part(a, sequence.mtp, rank, cells, n,
                 {.positions = f.positions,
                  .rope      = f.rope,
                  .index     = follow_index.p,
                  .tail      = sequence.mtp.tail.p,
                  .keep_tail = true},
                 true);
        const Tensor column(f.column, DType::I32, {1}), kept(f.cells, DType::I32, {1});
        const ops::QsaTailAdvance tail{.projection = follow_index.p,
                                       .from       = sequence.mtp.tail.p,
                                       .to         = sequence.mtp_scratch_tail.p};
        ops::qsa_indexer_advance(std::span(&tail, 1), Tensor(f.positions, DType::I32, {1}), n,
                                 &kept, s);
        if (std::exchange(rank.side_gate, false)) {
            CUDA_CHECK(cudaStreamWaitEvent(s, rank.side.join));
        }
        // The last cell's row of each plane the rest of its pass reads, into the first column; its
        // indexer row into the query plane, which nothing reads any more.
        const QsaPlanes p       = qsa_planes(a, rank, n, nullptr);
        const std::size_t query = std::size_t(config.head_dim) * std::size_t(query_heads(a)) * 2;
        const std::size_t index = std::size_t(a.index.rows) * 2;
        const std::array<ops::ColumnTake, 5> row{{
            {.from = p.qo, .to = p.qo, .bytes = query},
            {.from = p.gate, .to = p.gate, .bytes = query},
            {.from = follow_index.p, .to = p.q, .bytes = index},
            {.from = rank.inject, .to = rank.inject, .bytes = std::size_t(config.hc_count) * 4},
            {.from  = rank.stack,
             .to    = rank.stack,
             .bytes = std::size_t(config.hc_count) * config.hidden_size * 4},
        }};
        ops::take_columns(row, column, s);
        const Part one{.sequence = &sequence, .column = 0, .count = 1};
        // A streamed MTP layer's query reads its device pool, into which kv_stream_resolve brings
        // the blocks it selects, as a drafting step's does (qsa_part).
        const PagedKVLayerView cache = sequence_kv(sequence.mtp, rank, a.kv_heads);
        const bool streamed          = sequence.mtp.map.table != nullptr;
        const PagedKVLayerView read =
            streamed ? kv_view([&](std::size_t i) { return sequence.mtp.pool_at[i]; },
                               ops::kKvStreamPageTokens, static_cast<std::int32_t>(stream_slots),
                               sequence.mtp.map.table, sequence.mtp.map.blocks, a.kv_heads)
                     : cache;
        qsa_attend(a, sequence.mtp, rank, one, 1, Tensor(p.q, DType::BF16, {a.index.rows, 1}),
                   Tensor(f.step_positions, DType::I32, {1}), sequence.position, read,
                   streamed ? &cache : nullptr);
        qsa_output(a, rank, std::span(&one, 1), 1, nullptr);
        mtp_leave(1, true);
        float* const confidence = mtp_logprobs.p != nullptr ? f.logprobs : nullptr;
        mtp_head(1, f.step_ids + 1, nullptr, confidence, sampled ? 0 : -1);
        for (std::int32_t i = 1; i < std::int32_t(options.draft_tokens); ++i) {
            if (tails.empty()) {
                follow_step(sequence, f, i, sampled);
            } else {
                tails[i - 1].append_if(s, [&](cudaGraphConditionalHandle h) {
                    ops::mtp_continue_if(Tensor(f.logprobs, DType::FP32, {i}),
                                         std::log(options.draft_min_p), h, s);
                });
            }
        }
        if (ahead) {
            CUDA_CHECK(cudaEventRecord(rank.ahead_join, rank.ahead[0]));
            CUDA_CHECK(cudaStreamWaitEvent(s, rank.ahead_join));
        }
    }

    // ops::weight_read_ahead of the MTP block's entry and layer, beside the chain's first kernels;
    // whether it went out.
    bool mtp_read_ahead() {
        RankState& rank = ranks[model.head_rank()];
        if (rank.ahead_budget <= 0) { return false; }
        std::array<ops::WeightSpan, ops::kWeightReadAheadSpans> spans{};
        int count                 = 0;
        const auto add_projection = [&](const Projection& p) {
            for (const Projection::Piece& piece : p.pieces) {
                const Weight& w = piece.weight.weight;
                if (count + 2 > ops::kWeightReadAheadSpans) { return; }
                if (w.layout == QuantLayout::Contiguous && w.qtype == QType::BF16) {
                    spans[std::size_t(count++)] = {w.qdata, std::int64_t(w.n) * w.k * 2};
                } else if (is_row_split(w.layout) && w.qtype == QType::Q8_G32_FP16) {
                    spans[std::size_t(count++)] = {w.qdata, std::int64_t(w.n) * w.padded_shape[1]};
                    spans[std::size_t(count++)] = {w.scales, w.scale_nb[1] * w.n};
                }
            }
        };
        add_projection(mtp->fc_embedding);
        add_projection(mtp->fc_hidden);
        count = read_ahead_spans(mtp->layer, true, spans, count);
        count = read_ahead_fits(rank, spans, read_ahead_spans(mtp->layer, false, spans, count));
        if (count == 0) { return false; }
        CUDA_CHECK(cudaEventRecord(rank.ahead_fork, rank.stream));
        CUDA_CHECK(cudaStreamWaitEvent(rank.ahead[0], rank.ahead_fork));
        ops::weight_read_ahead(spans.data(), count, rank.ahead[0],
                               static_cast<unsigned*>(rank.ahead_turn.p), ++rank.ahead_launches);
        return true;
    }

    // The drafts a follow() chained to the sequence's last round, where they start from the round's
    // last token: draft()'s result for `k` steps after `anchor`, else nothing.
    std::optional<std::uint32_t> take_follow(const SequenceState& sequence, std::int32_t anchor,
                                             std::span<std::int32_t> out,
                                             std::span<std::uint32_t> extents, std::size_t k,
                                             const ops::SamplingConfig* sampler,
                                             std::int32_t length) {
        const Follow from = std::exchange(followed, {});
        if (from.sequence != &sequence || !from.committed ||
            (!drafter && mtp_logprobs.p && options.draft_tokens > 1 && extents.empty())) {
            return std::nullopt;
        }
        CUDA_CHECK(ninfer::wait_for_event(follow_done));
        const auto* words      = static_cast<const std::int32_t*>(follow_result->data());
        const std::int32_t run = words[0];
        // The result's planes start at `column`.
        const FollowPlanes device_planes(follow_words.p, options.draft_tokens);
        const std::int32_t* ids      = words + (device_planes.step_ids - device_planes.column);
        const std::int32_t* proposed = ids + (drafter ? FollowPlanes::kMasked : 1);
        const auto* logprobs =
            reinterpret_cast<const float*>(words) +
            (reinterpret_cast<std::int32_t*>(device_planes.logprobs) - device_planes.column);
        const bool same_sampler =
            from.sampler.has_value() == (sampler != nullptr) &&
            (!sampler || (same_draws(*from.sampler, *sampler) && length == from.length + run));
        if (sequence.position != from.position + std::uint32_t(run) || ids[0] != anchor ||
            !same_sampler) {
            return std::nullopt;
        }
        if (drafter && !batch_widths[1].empty()) {
            draft_probabilities.assign(logprobs, logprobs + k);
        }
        std::size_t ran = k;
        // A masked drafter's confidences are probabilities.
        if ((drafter ? options.draft_min_p > 0 : mtp_logprobs.p != nullptr) && !extents.empty()) {
            const float floor = drafter ? options.draft_min_p : std::log(options.draft_min_p);
            for (std::size_t i = 0; i < ran; ++i) {
                if (!std::isfinite(logprobs[i])) {
                    throw std::runtime_error("qwen4_exp: non-finite draft confidence");
                }
                if (logprobs[i] <= floor) { ran = i + 1; }
            }
        }
        for (std::size_t i = 0; i < k; ++i) { out[i] = i < ran ? proposed[i] : -1; }
        if (!extents.empty()) { extents[0] = static_cast<std::uint32_t>(ran); }
        return static_cast<std::uint32_t>(ran);
    }

    // The sampler a draft draws with: a request's without penalties, counts and masks.
    [[nodiscard]] static ops::SamplingConfig draft_sampler(ops::SamplingConfig c) {
        c.presence_penalty  = 0.0F;
        c.frequency_penalty = 0.0F;
        c.token_counts      = nullptr;
        c.token_mask        = nullptr;
        c.token_mask_stride = 0;
        c.non_finite_token  = 0;
        return c;
    }

    [[nodiscard]] static bool same_draws(const ops::SamplingConfig& a,
                                         const ops::SamplingConfig& b) {
        return a.temperature == b.temperature && a.top_k == b.top_k && a.top_p == b.top_p &&
               a.min_p == b.min_p && a.seed == b.seed && a.draw == b.draw;
    }

    std::uint32_t draft(std::span<const std::uint32_t> batch, std::span<const std::int32_t> anchors,
                        std::span<std::int32_t> out, std::span<std::uint32_t> extents = {},
                        std::uint32_t steps                         = 0,
                        std::span<const ops::SamplingConfig> configs = {},
                        std::span<const std::int32_t> verify_lengths = {}) {
        require_drafts("draft");
        const std::size_t b      = batch.size();
        const std::size_t stride = options.draft_tokens;
        const std::size_t k      = steps == 0 ? stride : steps;
        if (b == 0 || b > sequences.size() || anchors.size() != b || out.size() != b * stride ||
            (!extents.empty() && extents.size() != b) || k > stride ||
            (!configs.empty() && (configs.size() != b || verify_lengths.size() != b))) {
            throw std::invalid_argument("qwen4_exp draft: one anchor and its drafts per sequence");
        }
        std::vector<SequenceState*> drafting;
        for (std::size_t j = 0; j < b; ++j) {
            SequenceState* sequence = &sequences.at(batch[j]);
            if (std::find(drafting.begin(), drafting.end(), sequence) != drafting.end()) {
                throw std::invalid_argument("qwen4_exp draft: a sequence appears twice");
            }
            if (!can_draft(batch[j])) {
                throw std::invalid_argument("qwen4_exp draft: the sequence's drafter does not "
                                            "follow its tokens");
            }
            if (sequence->position + options.draft_tokens + 1 > reach(*sequence)) {
                throw std::invalid_argument("qwen4_exp draft: the round passes max_context");
            }
            if (anchors[j] < 0 || std::uint32_t(anchors[j]) >= config.vocab_size) {
                throw std::invalid_argument("qwen4_exp draft: anchor outside the vocabulary");
            }
            drafting.push_back(sequence);
        }
        publish_mentions();
        if (drafter && !drafter.dmtp()) {
            // A Gumbel row's drafts are the drafter's draws under the target's noise.
            const bool coupled = options.sampled_drafts && !configs.empty() &&
                                 configs.front().draw == ops::kSampleDrawGumbel &&
                                 configs.front().temperature > 0.0F;
            if (b != 1 ||
                !take_follow(*drafting.front(), anchors.front(), out, extents, k,
                             coupled ? &configs.front() : nullptr,
                             coupled && !verify_lengths.empty() ? verify_lengths.front() : 0)) {
                draft_dflash2(drafting, anchors, out, extents, k, configs);
            }
            return static_cast<std::uint32_t>(k);
        }
        RankBinding bind(device, model.head_rank());
        RankState& rank = ranks[model.head_rank()];
        // A chain whose rows sample draws each row's drafts with its sampler at the keys of the
        // verification columns they propose for; an all-greedy chain keeps the argmax.
        const bool sampled = options.sampled_drafts &&
                             std::any_of(configs.begin(), configs.end(),
                                         [](const ops::SamplingConfig& c) {
                                             return c.temperature > 0.0F;
                                         });
        if (b == 1) {
            if (const auto ran = take_follow(*drafting.front(), anchors.front(), out, extents, k,
                                             sampled ? &configs.front() : nullptr,
                                             sampled ? verify_lengths.front() : 0)) {
                return *ran;
            }
        }
        if (sampled) {
            auto* host_configs = static_cast<ops::SamplingConfig*>(mtp_draft_staging->data());
            auto* host_keys    = reinterpret_cast<std::int32_t*>(
                static_cast<std::byte*>(mtp_draft_staging->data()) +
                std::size_t(options.sequences) * sizeof(ops::SamplingConfig));
            for (std::size_t j = 0; j < b; ++j) {
                host_configs[j] = draft_sampler(configs[j]);
                for (std::size_t i = 0; i < k; ++i) {
                    host_keys[i * b + j] = verify_lengths[j] + static_cast<std::int32_t>(i) + 1;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(mtp_draft_configs.p, host_configs,
                                       b * sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice,
                                       rank.stream));
            CUDA_CHECK(cudaMemcpyAsync(mtp_draft_keys.p, host_keys, k * b * 4,
                                       cudaMemcpyHostToDevice, rank.stream));
        }
        // Step i's cell of a sequence sits at its position - 1 + i and pairs the stack before it
        // (the kept one at step 0) with the step's token (the anchor at step 0); it rotates at
        // that position's RoPE position, on one axis past a media prompt's last media token.
        std::vector<std::int32_t> positions(k * b), rope(k * b);
        std::vector<MtpPart> parts;
        for (std::size_t j = 0; j < b; ++j) {
            const std::uint32_t first = drafting[j]->position - 1;
            for (std::size_t i = 0; i < k; ++i) {
                positions[i * b + j] = static_cast<std::int32_t>(first + i);
                rope[i * b + j]      = rope_at(*drafting[j], first + i, 0);
            }
            parts.push_back({drafting[j], std::int32_t(j), 1, first});
        }
        if (hybrid) { hybrid->begin(cancelled, !warming); }
        stage_mtp(anchors, positions, rope);
        if (draft_prefetch) {
            std::vector<NgramContext> contexts;
            for (const auto* sequence : drafting) { contexts.push_back(sequence->context); }
            settle_verification_prefetch();
            draft_prefetch->begin(std::move(contexts), anchors);
        }
        auto* ids        = static_cast<std::int32_t*>(mtp_ids.p);
        const auto* at   = static_cast<const std::int32_t*>(mtp_positions.p);
        const auto* turn = static_cast<const std::int32_t*>(mtp_rope.p);
        const auto n     = static_cast<std::int32_t>(b);
        const auto second = [&](std::size_t i) {
            return draft_prefetch ? static_cast<std::int32_t*>(ngram_prefetch_tokens.p) + i * b
                                  : nullptr;
        };
        if (drafter.dmtp()) {
            const std::size_t pitch = io_region(options.sequences) / 4;
            int* staging            = dflash2_stage();
            std::fill_n(staging, 3 * pitch, 0);
            for (std::size_t j = 0; j < b; ++j) {
                staging[j]             = static_cast<int>(drafting[j]->position);
                staging[2 * pitch + j] = static_cast<int>(drafting[j]->slot);
            }
            dflash2_upload(io.frontiers, 3 * pitch * 4);
        }
        auto* confidence = static_cast<float*>(mtp_logprobs.p);
        // Step i: the MTP pass over the step's cells (the anchors at step 0, with the stacks the
        // sequences kept) and the head's pick for the next one.
        const auto step = [&](std::size_t i) {
            if (i == 0) {
                for (std::size_t j = 0; j < b; ++j) {
                    CUDA_CHECK(cudaMemcpyAsync(drafting[j]->mtp_scratch_tail.p,
                                               drafting[j]->mtp.tail.p, drafting[j]->mtp.tail.bytes,
                                               cudaMemcpyDeviceToDevice, rank.stream));
                    stage_hidden(drafting[j]->mtp_pending.p, 1, std::int32_t(j));
                }
            } else {
                stage_hidden(rank.stack, n, 0);
            }
            mtp_pass(parts, n, ids + i * b, at + i * b, turn + i * b, true);
            mtp_head(n, ids + (i + 1) * b, second(i), confidence ? confidence + i * b : nullptr,
                     sampled ? static_cast<std::int32_t>(i) : -1);
        };
        const auto prefetch = [&](std::size_t i) {
            if (draft_prefetch) {
                draft_prefetch->enqueue(i, ids + (i + 1) * b, second(i), rank.stream);
            }
        };
        // Tokens and positions stay in the staged buffers. Native hybrid experts use the same
        // captured exchange as text decode; GGUF host experts replay too, without counting the
        // draft steps' routes. A chain or step of one sequence runs from its shape's graph
        // (PassGraphs). Under tensor parallelism the MTP block runs on rank 0 alone.
        const bool graph  = options.cuda_graphs && b == 1 &&
                            (device.size() == 1 || tensor()) && (!stream || misses);
        const auto replay = [&](PassGraphs& shape, const auto& body) {
            replay_chain(shape, drafting.front(), graph, body);
        };
        if (stream && misses) {
            stream->publish();
            stream_misses_queued = true;
        }
        if (misses) { misses->keep_alive(); }
        auto* host     = static_cast<std::int32_t*>(mtp_staging[mtp_turn].host->data());
        auto* logprobs = reinterpret_cast<float*>(host + mtp_ids.bytes / 4);
        std::vector<std::uint32_t> lengths(b, static_cast<std::uint32_t>(k));
        std::size_t ran = k;
        if (confidence == nullptr || extents.empty()) {
            replay((sampled ? sampled_draft_graphs : draft_graphs).at(k), [&] {
                if (const auto* dmtp = drafter.dmtp()) {
                    step(0);
                    if (k > 1) {
                        dmtp->extend(ids, Tensor(rank.mixed, DType::BF16, {2048, n}), io.frontiers,
                                     io.lanes,
                                     static_cast<const ops::SamplingConfig*>(dflash2_configs.p),
                                     static_cast<int>(k - 1), *rank.workspace, rank.stream);
                    }
                    // Only T1 has a second choice. Use each continuation itself for the
                    // optional second prefetch, so no uninitialized token reaches the table.
                    for (std::size_t i = 0; i < k && draft_prefetch; ++i) {
                        int* token = ids + (i + 1) * b;
                        draft_prefetch->enqueue(i, token, i == 0 ? second(i) : token, rank.stream);
                    }
                } else {
                    for (std::size_t i = 0; i < k; ++i) {
                        step(i);
                        prefetch(i);
                    }
                }
                if (draft_prefetch) { draft_prefetch->join(rank.stream); }
            });
            // The expert cache takes the last verification's routes while the device drafts; the
            // table uploads it queues follow the draft on the stream, before the next pass.
            settle_routes();
        } else {
            // The chain ends at the first step after which every sequence has drafted at or below
            // the floor: each step runs from its own graph, and the host reads the step's
            // confidences before it starts the next.
            const float floor = std::log(options.draft_min_p);
            std::vector<char> open(b, 1);
            for (std::size_t i = 0; i < k; ++i) {
                replay((sampled ? sampled_step_graphs : step_graphs).at(i), [&] { step(i); });
                prefetch(i);
                CUDA_CHECK(cudaMemcpyAsync(logprobs + i * b, confidence + i * b,
                                           b * sizeof(float), cudaMemcpyDeviceToHost, rank.stream));
                // The expert cache takes the last verification's routes while the first step
                // runs; the MTP block's table uploads it queues precede the next step.
                if (i == 0) { settle_routes(); }
                CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
                bool more = false;
                for (std::size_t j = 0; j < b; ++j) {
                    if (!std::isfinite(logprobs[i * b + j])) {
                        throw std::runtime_error("qwen4_exp: non-finite MTP draft confidence");
                    }
                    if (open[j] && logprobs[i * b + j] <= floor) {
                        open[j]    = 0;
                        lengths[j] = static_cast<std::uint32_t>(i + 1);
                    }
                    more = more || open[j];
                }
                if (!more && !every_step) {
                    ran = i + 1;
                    break;
                }
            }
            if (draft_prefetch) { draft_prefetch->join(rank.stream); }
        }
        CUDA_CHECK(cudaMemcpyAsync(host, ids + b, ran * b * 4, cudaMemcpyDeviceToHost, rank.stream));
        CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        if (hybrid) { hybrid->finish(); }
        if (draft_prefetch) { draft_prefetch->check(); }
        for (std::size_t j = 0; j < b; ++j) {
            // Past the steps run no draft exists; no verification reaches those columns.
            for (std::size_t i = 0; i < k; ++i) {
                out[j * stride + i] = i < ran ? host[i * b + j] : -1;
            }
            if (!extents.empty()) { extents[j] = lengths[j]; }
        }
        return static_cast<std::uint32_t>(ran);
    }

    // Waits for a verification's n-gram prefetch callback that no commit() has waited for (a
    // further verification or a draft before the commit, as the warm-up runs them), so that
    // begin() and begin_verification() replace no host state the callback still reads.
    void settle_verification_prefetch() {
        if (!draft_prefetch || !verification_prefetch_pending) { return; }
        RankBinding bind(device, model.head_rank());
        CUDA_CHECK(ninfer::wait_for_stream(ranks[model.head_rank()].stream));
        verification_prefetch_pending = false;
        draft_prefetch->check();
    }

    // The most columns of a pass that keeps a decode step's bits in every column. NVFP4 experts
    // keep them in a wide verification of one sequence, not in every pass of several.
    [[nodiscard]] std::uint32_t exact_columns() const noexcept {
        return wide_exact_ready && !nvfp4_experts() ? std::uint32_t(ops::gguf::kWideVectorColumns)
                                                    : std::uint32_t(kVectorTokens);
    }

    void verify(std::span<const std::uint32_t> batch, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}, bool exact = false) {
        require_drafts("verify");
        const std::size_t b = batch.size();
        std::vector<std::uint32_t> row_widths(widths.begin(), widths.end());
        if (row_widths.empty() && b != 0) {
            row_widths.assign(b, static_cast<std::uint32_t>(tokens.size() / b));
        }
        std::size_t total = 0;
        std::uint32_t w   = 0;
        for (const std::uint32_t width : row_widths) {
            total += width;
            w = std::max(w, width);
        }
        if (b == 0 || b > speculative_rows() || row_widths.size() != b || w > verify_width ||
            total > verify_columns || tokens.size() != total ||
            std::find(row_widths.begin(), row_widths.end(), 0U) != row_widths.end()) {
            throw std::invalid_argument("qwen4_exp verify: an anchor and its drafts per sequence");
        }
        check_tokens(tokens, static_cast<std::uint32_t>(tokens.size()));
        settle_verification_prefetch();
        active_verify_width = w;
        std::vector<Part> parts;
        verified.clear();
        verified_columns.clear();
        verified_widths.clear();
        std::int32_t column = 0;
        for (std::size_t j = 0; j < b; ++j) {
            SequenceState* sequence = &sequences.at(batch[j]);
            if (std::find(verified.begin(), verified.end(), sequence) != verified.end()) {
                verified.clear();
                throw std::invalid_argument("qwen4_exp verify: a sequence appears twice");
            }
            const auto width = static_cast<std::int32_t>(row_widths[j]);
            parts.push_back({.sequence = sequence, .column = column, .count = width});
            sequence->verify_context = sequence->context;
            sequence->verify_tokens.assign(tokens.begin() + column,
                                           tokens.begin() + column + width);
            verified.push_back(sequence);
            verified_columns.push_back(column);
            verified_widths.push_back(width);
            column += width;
        }
        verifying = true;
        // The verification graphs capture every column's DFlash2 features; commit() takes the
        // kept ones into the ring.
        capture = {.first = 0, .count = drafter ? static_cast<std::int32_t>(tokens.size()) : 0};
        // A verification of more than kVectorTokens columns gives each column a decode step's bits
        // (wide_columns_exact) for one sequence, and for several where the caller asks.
        exact_wide = wide_exact_ready && tokens.size() > std::size_t(kVectorTokens) &&
                     (b == 1 || (exact && tokens.size() <= exact_columns()));
        try {
            {
                const ops::detail::GgufColumnsAlone alone(exact_wide);
                pass(parts, tokens, static_cast<std::uint32_t>(tokens.size()));
            }
            exact_wide = false;
            if (draft_prefetch && !(b == 1 && followable(*verified.front(), w))) {
                RankBinding bind(device, model.head_rank());
                RankState& rank = ranks[model.head_rank()];
                std::vector<NgramContext> contexts;
                for (const auto* sequence : verified) { contexts.push_back(sequence->context); }
                draft_prefetch->begin_verification(std::move(contexts), tokens, verified_widths);
                const auto count = static_cast<std::int32_t>(tokens.size());
                auto* first = static_cast<std::int32_t*>(ngram_prefetch_tokens.p);
                auto* second = first + std::size_t(options.sequences) * w;
                Tensor logits(rank.logits, DType::BF16,
                              {static_cast<std::int32_t>(config.vocab_size), count});
                Tensor winners(first, DType::I32, {count}), alternatives(second, DType::I32, {count});
                ops::argmax_top2(logits, winners, alternatives, domain, rank.stream);
                draft_prefetch->enqueue_verification(first, second, rank.stream);
                draft_prefetch->join(rank.stream);
                verification_prefetch_pending = true;
            }
        } catch (...) {
            capture    = {};
            verifying  = false;
            exact_wide = false;
            verified.clear();
            throw;
        }
        capture   = {};
        verifying = false;
    }

    void commit(std::span<const std::uint32_t> batch, std::span<const std::uint32_t> kept) {
        require_drafts("commit");
        const std::uint32_t w = active_verify_width;
        if (batch.size() != verified.size() || kept.size() != batch.size()) {
            throw std::invalid_argument("qwen4_exp commit: the last verification's sequences");
        }
        for (std::size_t j = 0; j < batch.size(); ++j) {
            if (&sequences.at(batch[j]) != verified[j] || kept[j] == 0 ||
                kept[j] > std::uint32_t(verified_widths[j])) {
                throw std::invalid_argument("qwen4_exp commit: the last verification's sequences, "
                                            "1 to their verified width each");
            }
        }
        if (draft_prefetch && verification_prefetch_pending) {
            RankBinding bind(device, model.head_rank());
            // Captured events encode graph dependencies; wait on the joined stream before
            // reading host callback state. Host synchronization of a captured event is invalid.
            CUDA_CHECK(ninfer::wait_for_stream(ranks[model.head_rank()].stream));
            verification_prefetch_pending = false;
            draft_prefetch->check();
        }
        const std::uint64_t index_rows =
            std::uint64_t(config.indexer_n_heads + 1) * config.indexer_head_dim;
        const std::uint64_t columns = verify_columns;
        const auto stack_width      = std::int32_t(config.hc_count * config.hidden_size);
        // A rank's indexer tails advance over a sequence's kept positions' recorded projections in
        // one launch (the verification pooled the blocks they complete); its first position is
        // still staged.
        std::vector<std::vector<ops::QsaTailAdvance>> tails(ranks.size());
        // The MTP cells of the kept tokens ran in the chain that followed the verification: the
        // layer's tail moves over them as the target's do, one position earlier.
        const bool chained = followed.sequence != nullptr && !followed.committed;
        followed.committed = chained;
        // The chain runs on the rank's stream, and what moves the target's state, which the chain
        // does not read, beside it on the side stream.
        const auto commits_on = [&](const RankState& rank) {
            return chained ? rank.side.stream : rank.stream;
        };
        if (chained) {
            RankState& rank = ranks[model.head_rank()];
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(cudaStreamWaitEvent(rank.side.stream, follow_fork));
            if (mtp) {
                const ops::QsaTailAdvance tail{.projection = follow_index.p,
                                               .from       = verified.front()->mtp.tail.p,
                                               .to         = verified.front()->mtp.tail.p,
                                               .shift      = -1};
                ops::qsa_indexer_advance(
                    std::span(&tail, 1), Tensor(rank.positions, DType::I32, {1}),
                    static_cast<std::int32_t>(kept.front()), nullptr, rank.stream);
            }
        }
        for (std::size_t j = 0; j < verified.size(); ++j) {
            const auto m = static_cast<std::int32_t>(kept[j]);
            for (auto& list : tails) { list.clear(); }
            for (std::size_t i = 0; i < layers.size(); ++i) {
                each_part(
                    *verified[j], i, [&](std::size_t r, const LayerPlan& plan, LayerState& state) {
                        RankState& rank = ranks[r];
                        if (plan.qsa) {
                            tails[r].push_back(
                                {.projection = static_cast<std::byte*>(rank.index_records.p) +
                                               (qsa_local[i] * columns + verified_columns[j]) *
                                                   index_rows * 2,
                                 .from       = state.tail.p,
                                 .to         = state.tail.p});
                        }
                        if (plan.ple) {
                            // The PLE history advances over the kept positions' recorded input.
                            RankBinding bind(device, r);
                            Tensor history(state.history.p, DType::FP32,
                                           {stack_width, static_cast<std::int32_t>(
                                                             (config.ple_conv_kernel_size - 1) *
                                                             config.ngram.ngram_size)});
                            const Tensor normalized(static_cast<float*>(rank.ple_records.p) +
                                                        std::size_t(stack_width) *
                                                            verified_columns[j],
                                                    DType::FP32, {stack_width, m});
                            ops::ple_history_advance(history, normalized, commits_on(rank));
                        }
                    });
            }
            for (RankState& rank : ranks) {
                if (tails[rank.rank].empty()) { continue; }
                RankBinding bind(device, rank.rank);
                const Tensor first(rank.positions + verified_columns[j], DType::I32, {1});
                ops::qsa_indexer_advance(tails[rank.rank], first, m, nullptr, commits_on(rank));
            }
        }
        // The Gated DeltaNet layers replay the kept transitions into each sequence's slot.
        std::vector<ops::GdnReplayFoldRow> rows;
        for (std::size_t j = 0; j < verified.size(); ++j) {
            const auto slot = static_cast<std::int32_t>(verified[j]->slot);
            rows.push_back({slot, slot, static_cast<std::int32_t>(kept[j]), verified_columns[j]});
        }
        for (RankState& rank : ranks) {
            if (!rank.fold) { continue; }
            RankBinding bind(device, rank.rank);
            // A fold takes eight rows.
            for (std::size_t first = 0; first < rows.size(); first += kMaximumSpeculativeRows) {
                rank.fold->execute(
                    std::span(rows).subspan(
                        first, std::min<std::size_t>(rows.size() - first, kMaximumSpeculativeRows)),
                    static_cast<std::int32_t>(w), commits_on(rank));
            }
        }
        for (std::size_t j = 0; j < verified.size(); ++j) {
            const std::uint32_t first = verified[j]->position;
            seal_sequence(*verified[j], first, first + kept[j], commits_on);
        }
        if (chained) {
            RankState& rank = ranks[model.head_rank()];
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(cudaEventRecord(follow_join, rank.side.stream));
            CUDA_CHECK(cudaStreamWaitEvent(rank.stream, follow_join));
        }
        std::vector<Committed> committed;
        std::vector<std::uint64_t> scratch;
        for (std::size_t j = 0; j < verified.size(); ++j) {
            SequenceState& sequence = *verified[j];
            const std::span<const std::int32_t> tokens(sequence.verify_tokens.data(), kept[j]);
            if (table) {
                scratch.resize(tokens.size() * config.ngram_heads());
                ngram_row_ids(ngram, tokens, config.eos_token_id, config.vocab_size,
                              sequence.context, scratch);
            }
            committed.push_back({&sequence, verified_columns[j],
                                 static_cast<std::int32_t>(kept[j]), sequence.position, tokens});
            sequence.position += kept[j];
        }
        verified.clear();
        if (drafter && !chained) {
            std::vector<ContextRun> runs;
            for (const Committed& c : committed) {
                runs.push_back({c.sequence, c.column, c.sequence->drafter_follows ? c.count : 0,
                                c.position});
            }
            if (runs.size() == 1) {
                dflash2_context(runs, nullptr, 0);
            } else {
                // Each sequence's kept columns as a row of the verification's width.
                RankBinding bind(device, model.head_rank());
                const cudaStream_t stream = ranks[model.head_rank()].stream;
                const std::size_t rows = std::size_t(drafter->taps()) * config.hidden_size;
                for (std::size_t j = 0; j < runs.size(); ++j) {
                    if (runs[j].count == 0) { continue; }
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::uint16_t*>(feature_rows.p) + j * w * rows,
                        static_cast<const std::uint16_t*>(features.p) +
                            std::size_t(runs[j].column) * rows,
                        std::size_t(runs[j].count) * rows * 2, cudaMemcpyDeviceToDevice, stream));
                }
                dflash2_context(runs, feature_rows.p, static_cast<std::int32_t>(w));
            }
        }
        if (mtp && chained) {
            RankBinding bind(device, model.head_rank());
            keep_stacks(committed);
        } else if (mtp) {
            mtp_catch_up(committed);
        }
    }

    void snapshot(std::uint32_t s, SequenceSnapshot& out) {
        SequenceState& sequence = sequences.at(s);
        open_snapshot(sequence, out);
        copy_state(sequence, out, true);
        out.position        = sequence.position;
        out.context         = sequence.context;
        out.drafter_follows = (mtp || drafter) && sequence.drafter_follows;
        out.loop_cd_off     = sequence.loop_cd_off;
    }

    // `out` with its buffers, backed: what it is about to keep goes there. Between passes.
    void open_snapshot(const SequenceState& sequence, SequenceSnapshot& out) {
        size_snapshot(sequence, out);
        for (const auto& kept : out.regions) {
            kept->used = true;
            if (!kept->buffer.elastic()) { continue; }
            GrowableRegion& region = kept->buffer.region();
            const auto lacking     = region.unmapped_bytes(0, kept->buffer.bytes);
            if (lacking == 0) { continue; }
            settle_routes();
            forget_prefetches();
            RankBinding bind(device, kept->rank);
            (void)make_room(kept->rank, lacking + growth_margin);
            back_range(region, kept->rank, 0, kept->buffer.bytes, nullptr);
        }
    }

    // Executor::release_snapshot.
    void release_snapshot(SequenceSnapshot& out) {
        for (const auto& kept : out.regions) {
            reach_stale = reach_stale || kept->used;
            kept->used  = false;
        }
        out.position = 0;
    }

    static constexpr std::size_t kSnapshotAlign = 256;

    // Gives `out` its buffers, sized as `sequence`'s regions, unless it has them.
    void size_snapshot(const SequenceState& sequence, SequenceSnapshot& out) {
        if (out.layers.size() != state_count()) {
            out.layers.clear();
            out.regions.clear();
            const auto bytes = snapshot_bytes();
            for (std::size_t r = 0; cache && context_grows() && r < bytes.size(); ++r) {
                if (bytes[r] == 0) { continue; }
                RankBinding bind(device, r);
                out.regions.push_back(std::make_shared<SnapshotRegion>(
                    SnapshotRegion{.buffer = context_buffer(bytes[r], r), .rank = r}));
                snapshot_regions.push_back(out.regions.back());
            }
            for (std::size_t i = 0; i < layers.size(); ++i) {
                each_part(sequence, i,
                          [&](std::size_t r, const LayerPlan&, const LayerState& state) {
                              RankBinding bind(device, r);
                              SequenceSnapshot::Layer layer;
                              for (const auto& [data, bytes] : recurrent_regions(state)) {
                                  layer.buffers.push_back(
                                      snapshot_buffer(data != nullptr ? bytes : 0, r, out));
                              }
                              out.layers.push_back(std::move(layer));
                          });
            }
        }
        if (mtp && out.mtp.empty()) {
            RankBinding bind(device, model.head_rank());
            const std::size_t head = model.head_rank();
            out.mtp.push_back(snapshot_buffer(sequence.mtp.tail.bytes, head, out));
            out.mtp.push_back(snapshot_buffer(sequence.mtp_pending.bytes, head, out));
        }
        if (drafter.dspine2() && out.ring.bytes == 0) {
            RankBinding bind(device, model.head_rank());
            out.ring = snapshot_buffer(dspine2_state.bytes, model.head_rank(), out);
        } else if (drafter && out.ring.bytes == 0) {
            RankBinding bind(device, model.head_rank());
            const auto lane = ring->slot_view(0);
            out.ring = snapshot_buffer((lane.k_layer_bytes + lane.v_layer_bytes) * lane.layers,
                                       model.head_rank(), out);
        }
    }

    // A snapshot's buffer of `bytes` (none for 0): device memory on the bound device of `rank`,
    // in the snapshot's region there if it has one, or pinned host memory with host_snapshots.
    [[nodiscard]] SnapshotBuffer snapshot_buffer(std::size_t bytes, std::size_t rank,
                                                 SequenceSnapshot& snapshot) const {
        SnapshotBuffer out;
        out.bytes = bytes;
        if (bytes == 0) { return out; }
        for (const auto& region : snapshot.regions) {
            if (region->rank != rank) { continue; }
            if (region->taken + bytes > region->buffer.bytes) {
                throw std::logic_error("qwen4_exp snapshot: a region smaller than its buffers");
            }
            out.p = static_cast<std::byte*>(region->buffer.p) + region->taken;
            region->taken += (bytes + kSnapshotAlign - 1) / kSnapshotAlign * kSnapshotAlign;
            return out;
        }
        if (options.host_snapshots) {
            out.host = std::make_unique<PinnedHostBuffer>(bytes);
            out.p    = out.host->data();
        } else {
            out.device = DeviceBuffer(bytes);
            out.p      = out.device.p;
        }
        return out;
    }

    // What prompt calls of up to `tokens` tokens would add to the planes and the workspace, by
    // rank.
    std::vector<std::uint64_t> chunk_growth_bytes(std::uint32_t tokens) {
        const std::uint32_t present = options.prefill_chunk;
        std::vector<std::uint64_t> growth(ranks.size());
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            // Every plane but the logits' holds a call's columns.
            const std::uint64_t logits =
                r == model.head_rank() ? std::uint64_t(config.vocab_size) * max_logit_rows * 2 : 0;
            const std::uint64_t planes =
                ranks[r].activations.bytes -
                std::min<std::uint64_t>(logits, ranks[r].activations.bytes) +
                ranks[r].loop_backing.bytes;
            growth[r] = planes * tokens / present - planes;
            RankBinding bind(device, r);
            const std::uint64_t workspace = workspace_bytes(r);
            options.prefill_chunk         = tokens;
            const std::uint64_t wide      = workspace_bytes(r);
            options.prefill_chunk         = present;
            growth[r] += wide - std::min(wide, workspace);
        }
        return growth;
    }

    // What size_snapshot gives a snapshot of sequence 0 in device memory, by rank (nothing with
    // host_snapshots).
    std::vector<std::uint64_t> snapshot_bytes() {
        std::vector<std::uint64_t> bytes(device.size(), 0);
        if (options.host_snapshots) { return bytes; }
        const auto add = [&](std::size_t r, std::uint64_t size) {
            bytes.at(r) += (size + kSnapshotAlign - 1) / kSnapshotAlign * kSnapshotAlign;
        };
        const SequenceState& sequence = sequences.at(0);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i, [&](std::size_t r, const LayerPlan&, const LayerState& state) {
                for (const auto& [data, size] : recurrent_regions(state)) {
                    if (data != nullptr) { add(r, size); }
                }
            });
        }
        if (mtp) {
            add(model.head_rank(), sequence.mtp.tail.bytes);
            add(model.head_rank(), sequence.mtp_pending.bytes);
        }
        if (drafter.dspine2()) {
            add(model.head_rank(), dspine2_state.bytes);
        } else if (drafter) {
            const auto lane = ring->slot_view(0);
            add(model.head_rank(), (lane.k_layer_bytes + lane.v_layer_bytes) * lane.layers);
        }
        return bytes;
    }

    // What the Engine's snapshot and hold of every sequence take on `rank` (size_snapshot),
    // which it sizes once the executor is in: room that a span or resident KV sized before them
    // leaves free. The hold, which only the context cache and structured output take, counts
    // always.
    [[nodiscard]] std::uint64_t snapshot_reserve(std::size_t rank) {
        return 2 * std::uint64_t(sequences.size()) * snapshot_bytes().at(rank);
    }

    // The device bytes of sequence 0's own state, by rank: its recurrent state, indexer keys, KV
    // (or streamed pool and map) and MTP state, which a sequence fewer gives back.
    std::vector<std::uint64_t> sequence_bytes() {
        std::vector<std::uint64_t> bytes(device.size(), 0);
        if (kv_pages.enabled()) { std::fill(bytes.begin(), bytes.end(), pages * 4); }
        const auto add = [&](std::size_t r, const LayerState& state) {
            for (const auto& [data, size] : recurrent_regions(state)) {
                if (data != nullptr) { bytes.at(r) += size; }
            }
            bytes.at(r) += (state.paged_index ? state.pooled.bytes / kv_physical_pages() * pages
                                              : state.pooled.bytes) +
                           state.map_memory.bytes;
            for (std::size_t i = 0; i < state.kv.size(); ++i) {
                bytes.at(r) += (stream_slots ? 0 : state.kv[i].bytes) + state.pool[i].bytes;
            }
        };
        const SequenceState& sequence = sequences.at(0);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i, [&](std::size_t r, const LayerPlan&, const LayerState& state) {
                add(r, state);
            });
        }
        if (mtp) {
            add(model.head_rank(), sequence.mtp);
            bytes.at(model.head_rank()) += sequence.mtp_pending.bytes;
        }
        return bytes;
    }

    void restore(std::uint32_t s, const SequenceSnapshot& from) {
        if (from.layers.size() != state_count()) {
            throw std::invalid_argument("qwen4_exp restore: the snapshot holds no state");
        }
        SequenceState& sequence = sequences.at(s);
        if (followed.sequence == &sequence) { followed = {}; }
        ensure_reach(s, from.position);
        copy_state(sequence, const_cast<SequenceSnapshot&>(from), false);
        if (tensor() && stream_slots != 0) { forget_streamed_kv(sequence); }
        const auto stable = immutable_kv(from.position);
        remap_kv(s, stable / kPagedKVPageSize, nullptr, stable % kPagedKVPageSize != 0 ||
                                                           stable != from.position);
        sequence.position = from.position;
        sequence.context  = from.context;
        image_floors.lower(s, from.position);
        // A snapshot taken before the drafter followed the sequence leaves it behind.
        sequence.drafter_follows =
            ((mtp && !from.mtp.empty()) || (drafter && from.ring.bytes != 0)) &&
            from.drafter_follows;
        set_loop_cd(s, !from.loop_cd_off);
        // A media prompt that resumes from the state sets its media again (set_media), which
        // skips the items the state already holds.
        sequence.media_columns.clear();
        sequence.media_rope.clear();
        sequence.rope_delta = 0;
    }

    // One region of a sequence image, on its rank: device memory, or a streamed layer's host copy.
    struct ImageRegion {
        void* device      = nullptr;
        std::size_t bytes = 0;
        std::size_t rank  = 0;
    };

    // The blocks an image at `position` starts with.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        static_assert(kImageBlockTokens % kPagedKVPageSize == 0);
        if (!options.image_blocks || kImageBlockTokens % config.indexer_compress_ratio != 0) {
            return 0;
        }
        return whole_image_blocks(position);
    }

    // A sparse-attention state's KV pages and pooled keys of the positions [begin, end), `begin`
    // the start of a block. A sealed KV's last page counts once it is whole: its rows lie in the
    // edge pages until then.
    void attention_regions(const LayerState& state, std::size_t rank, std::uint32_t begin,
                           std::uint32_t end, std::vector<ImageRegion>& out,
                           std::size_t skip = 0) const {
        const std::uint64_t page = begin / kPagedKVPageSize;
        const std::uint64_t partial = state.edges.p != nullptr ? 0 : kPagedKVPageSize - 1;
        const std::uint64_t used    = (std::uint64_t(end) + partial) / kPagedKVPageSize - page;
        for (const KvPlane& plane : state.kv) {
            if (plane.p == nullptr || used == 0) { continue; }
            const std::uint64_t page_bytes = plane.bytes / pages;
            const auto shared =
                state.backing && skip > page ? std::min<std::uint64_t>(skip - page, used) : 0;
            if (shared) { out.push_back({nullptr, std::size_t(shared * page_bytes), rank}); }
            page_runs(state, page + shared, page + used, [&](auto, auto physical, auto count) {
                out.push_back({static_cast<std::byte*>(plane.p) + page_bytes * physical,
                               std::size_t(page_bytes * count), rank});
            });
        }
        const std::uint32_t ratio = config.indexer_compress_ratio;
        const std::size_t key     = pooled_row_bytes();
        auto* base = static_cast<std::byte*>(state.index_base());
        const std::size_t first = begin / ratio;
        const std::size_t past = end / ratio;
        if (!state.paged_index) {
            out.push_back({base + key * first, key * (past - first), rank});
            return;
        }
        // Host offsets stay logical even for a run already resident on the device.
        const std::size_t rows = kPagedKVPageSize / ratio;
        const auto start = std::clamp(skip * rows, first, past);
        if (start > first) { out.push_back({nullptr, key * (start - first), rank}); }
        if (start < past) {
            page_runs(state, start / rows, (past + rows - 1) / rows,
                      [&](auto logical, auto physical, auto count) {
                          const auto length = std::min(past - logical * rows, count * rows);
                          out.push_back({base + key * physical * rows, length * key, rank});
                      });
        }
    }

    void dmtp_regions(const SequenceState& sequence, std::uint32_t begin, std::uint32_t end,
                      std::vector<ImageRegion>& out) const {
        if (!dmtp_full || begin == end) { return; }
        const auto lane       = dmtp_full->slot_view(static_cast<int>(sequence.slot));
        const std::size_t row = 256 * 2;
        for (void* plane : {lane.k_layer0.data, lane.v_layer0.data}) {
            for (std::size_t h = 0; h < 2; ++h) {
                const auto offset = (h * dmtp_full->padded_capacity() + begin) * row;
                out.push_back({static_cast<std::byte*>(plane) + offset, (end - begin) * row,
                               model.head_rank()});
            }
        }
    }

    // One block of the target and its drafter.
    void block_regions(const SequenceState& sequence, std::uint32_t block,
                       std::vector<ImageRegion>& out, std::size_t skip = 0) const {
        const std::uint32_t begin = block * kImageBlockTokens, end = begin + kImageBlockTokens;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i,
                      [&](std::size_t r, const LayerPlan& plan, const LayerState& state) {
                          if (plan.qsa) { attention_regions(state, r, begin, end, out, skip); }
                      });
        }
        if (mtp) { attention_regions(sequence.mtp, model.head_rank(), begin, end, out, skip); }
        dmtp_regions(sequence, begin, end, out);
    }

    // A sequence image's regions at `position`, in the image's byte order: its first `blocks`
    // blocks, then each layer's recurrent state (taken from `at` when given) and the KV pages and
    // pooled keys of its positions past them, then the MTP block's. Positions past `position` in
    // its last page and pooled block come along; the sequence rewrites them before it reads them.
    [[nodiscard]] std::vector<ImageRegion> image_regions(const SequenceState& sequence,
                                                         const SequenceSnapshot* at,
                                                         std::uint32_t position,
                                                         std::uint32_t blocks,
                                                         std::size_t skip = 0) const {
        std::vector<ImageRegion> out;
        for (std::uint32_t block = 0; block < blocks; ++block) {
            block_regions(sequence, block, out, skip);
        }
        const auto attention = [&](const LayerState& state, std::size_t rank) {
            attention_regions(state, rank, blocks * kImageBlockTokens, position, out, skip);
        };
        std::size_t kept = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i,
                      [&](std::size_t r, const LayerPlan& plan, const LayerState& state) {
                          const auto regions = recurrent_regions(state);
                          for (std::size_t k = 0; k < regions.size(); ++k) {
                              if (regions[k].first == nullptr) { continue; }
                              void* source =
                                  at != nullptr ? at->layers[kept].buffers[k].p : regions[k].first;
                              out.push_back({source, regions[k].second, r});
                          }
                          if (plan.qsa) { attention(state, r); }
                          ++kept;
                      });
        }
        if (mtp) {
            const std::size_t head = model.head_rank();
            attention(sequence.mtp, head);
            out.push_back({at != nullptr ? at->mtp[0].p : sequence.mtp.tail.p,
                           sequence.mtp.tail.bytes, head});
            out.push_back({at != nullptr ? at->mtp[1].p : sequence.mtp_pending.p,
                           sequence.mtp_pending.bytes, head});
        }
        dmtp_regions(sequence, blocks * kImageBlockTokens, position, out);
        if (drafter.dspine2()) {
            out.push_back({at ? at->ring.p : dspine2_state.p, dspine2_state.bytes, model.head_rank()});
        } else if (drafter) {
            // The ring lane's slots of the positions before `position` (all of them past the
            // window), each layer's K then V, head by head while they are partly written.
            const std::size_t head = model.head_rank();
            const auto lane        = ring->slot_view(static_cast<std::int32_t>(sequence.slot));
            const std::uint32_t used = std::min(position, ring->capacity());
            const std::size_t row    = std::size_t(ring->head_dim()) * 2;
            const std::size_t pitch  = row * ring->padded_capacity();
            auto* kept               = at != nullptr ? static_cast<std::byte*>(at->ring.p) : nullptr;
            for (std::uint32_t l = 0; l < lane.layers; ++l) {
                const std::array<std::pair<std::byte*, std::size_t>, 2> planes{{
                    {static_cast<std::byte*>(lane.k_layer0.data) + l * lane.k_layer_pitch_bytes,
                     lane.k_layer_bytes},
                    {static_cast<std::byte*>(lane.v_layer0.data) + l * lane.v_layer_pitch_bytes,
                     lane.v_layer_bytes},
                }};
                for (const auto& [live, bytes] : planes) {
                    std::byte* base = kept != nullptr ? kept : live;
                    if (kept != nullptr) { kept += bytes; }
                    if (used == ring->capacity()) {
                        out.push_back({base, bytes, head});
                        continue;
                    }
                    for (std::int32_t h = 0; h < ring->num_kv_heads(); ++h) {
                        if (used == 0) { break; }
                        out.push_back({base + std::size_t(h) * pitch, used * row, head});
                    }
                }
            }
        }
        return out;
    }

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const {
        if (position > options.max_context) { return 0; }
        return region_bytes(image_regions(sequences.front(), nullptr, position, 0));
    }

    [[nodiscard]] std::uint64_t image_stable_bytes(std::uint32_t position) const {
        const std::uint32_t blocks = image_blocks(position);
        if (blocks == 0) { return 0; }
        std::vector<ImageRegion> block;
        block_regions(sequences.front(), 0, block);
        return region_bytes(block) * blocks;
    }

    [[nodiscard]] static std::uint64_t region_bytes(const std::vector<ImageRegion>& regions) {
        std::uint64_t bytes = 0;
        for (const ImageRegion& region : regions) { bytes += region.bytes; }
        return bytes;
    }

    // Copies between a sequence image's regions and host pages (to the host when `save`), from
    // page `first_page` on, on the regions' streams, and waits for the copies. The image runs
    // through the pages in order, each holding `page_bytes` of it.
    std::uint64_t copy_image(const std::vector<ImageRegion>& regions, std::span<std::byte* const> pages,
                    std::size_t page_bytes, bool save, std::size_t first_page = 0) {
        const std::uint64_t total = region_bytes(regions);
        if (page_bytes == 0 || pages.size() < (total + page_bytes - 1) / page_bytes) {
            throw std::invalid_argument("qwen4_exp image: the pages do not hold the image");
        }
        const std::uint64_t begin = std::uint64_t(first_page) * page_bytes;
        std::uint64_t at = 0, skipped = 0;
        for (const ImageRegion& region : regions) {
            if (!region.device) {
                at += region.bytes;
                skipped += region.bytes;
                continue;
            }
            const auto held = static_cast<std::size_t>(
                std::min<std::uint64_t>(region.bytes, begin > at ? begin - at : 0));
            at += held;
            if (held == region.bytes) { continue; }
            RankBinding bind(device, region.rank);
            auto* device_bytes = static_cast<std::byte*>(region.device) + held;
            for (std::size_t left = region.bytes - held; left > 0;) {
                const std::size_t in_page = std::min<std::size_t>(left, page_bytes - at % page_bytes);
                std::byte* host           = pages[at / page_bytes] + at % page_bytes;
                CUDA_CHECK(cudaMemcpyAsync(save ? static_cast<void*>(host) : device_bytes,
                                           save ? static_cast<void*>(device_bytes) : host, in_page,
                                           cudaMemcpyDefault, ranks[region.rank].stream));
                device_bytes += in_page;
                left -= in_page;
                at += in_page;
            }
        }
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        }
        return total - skipped;
    }

    SequenceImage save_image(std::uint32_t s, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page) {
        const SequenceState& sequence = sequences.at(s);
        if (at != nullptr && (at->layers.size() != state_count() || (mtp && at->mtp.size() != 2) ||
                              (drafter && at->ring.bytes == 0))) {
            throw std::invalid_argument("qwen4_exp image: the snapshot holds no state");
        }
        const std::uint32_t position = at != nullptr ? at->position : sequence.position;
        copy_image(image_regions(sequence, at, position, image_blocks(position)), pages,
                   page_bytes, true, first_page);
        return SequenceImage{.position = position,
                             .context  = at != nullptr ? at->context : sequence.context,
                             .drafter_follows = (mtp || drafter) &&
                                                (at != nullptr ? at->drafter_follows
                                                               : sequence.drafter_follows),
                             .loop_cd_off = at != nullptr ? at->loop_cd_off : sequence.loop_cd_off,
                             .prefix = kv_pages.capture(s, immutable_kv(position) / kPagedKVPageSize)};
    }

    std::uint64_t load_image(std::uint32_t s, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes) {
        SequenceState& sequence = sequences.at(s);
        if (image.position > options.max_context) {
            throw std::invalid_argument("qwen4_exp image: the image does not fit the sequence");
        }
        const auto shared = kv_pages.resident(image.prefix);
        remap_kv(s, shared, &image.prefix, false);
        // With a shared context store the pages the image fills past the resident prefix.
        if (!reserve_context(s, image.position)) {
            throw std::runtime_error(
                "qwen4_exp image: the shared context store has too few free pages for the image");
        }
        ensure_reach(s, image.position);
        const auto copied = copy_image(
            image_regions(sequence, nullptr, image.position, image_blocks(image.position), shared),
            pages, page_bytes, false);
        image.prefix = kv_pages.capture(s, immutable_kv(image.position) / kPagedKVPageSize);
        forget_streamed_kv(sequence);
        sequence.position    = image.position;
        image_floors.loaded(s);
        sequence.context     = image.context;
        sequence.drafter_follows = (mtp || drafter) && image.drafter_follows;
        set_loop_cd(s, !image.loop_cd_off);
        sequence.media_columns.clear();
        sequence.media_rope.clear();
        sequence.rope_delta = 0;
        return copied;
    }

    // A layer's recurrent state into a snapshot's layer, on `stream`.
    static void keep_layer(const LayerState& state, SequenceSnapshot::Layer& kept,
                           cudaStream_t stream) {
        const auto regions = recurrent_regions(state);
        for (std::size_t k = 0; k < regions.size(); ++k) {
            if (regions[k].first == nullptr || kept.buffers[k].bytes == 0) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(kept.buffers[k].p, regions[k].first, kept.buffers[k].bytes,
                                       cudaMemcpyDefault, stream));
        }
    }

    // The MTP block's tail and kept stack between a sequence and a snapshot, on the head rank's
    // stream.
    void copy_mtp(SequenceState& sequence, SequenceSnapshot& snapshot, bool save) {
        if (!mtp || snapshot.mtp.size() != 2) { return; }
        RankBinding bind(device, model.head_rank());
        const cudaStream_t stream = ranks[model.head_rank()].stream;
        const std::array<std::pair<void*, SnapshotBuffer*>, 2> pairs{
            {{sequence.mtp.tail.p, &snapshot.mtp[0]}, {sequence.mtp_pending.p, &snapshot.mtp[1]}}};
        for (const auto& [live, kept] : pairs) {
            if (live == nullptr || kept->bytes == 0) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(save ? kept->p : live, save ? live : kept->p, kept->bytes,
                                       cudaMemcpyDefault, stream));
        }
    }

    // The sequence's DFlash2 ring lane, whose slots the positions past the snapshot overwrite,
    // between the sequence and a snapshot, on the head rank's stream.
    void copy_ring(SequenceState& sequence, SequenceSnapshot& snapshot, bool save) {
        if (!drafter || snapshot.ring.bytes == 0) { return; }
        RankBinding bind(device, model.head_rank());
        const cudaStream_t stream = ranks[model.head_rank()].stream;
        if (drafter.dspine2()) {
            auto* live = dspine2_state.p;
            auto* kept = snapshot.ring.p;
            CUDA_CHECK(cudaMemcpyAsync(save ? kept : live, save ? live : kept, dspine2_state.bytes,
                                       cudaMemcpyDefault, stream));
            return;
        }
        const auto lane = ring->slot_view(static_cast<std::int32_t>(sequence.slot));
        auto* kept      = static_cast<std::byte*>(snapshot.ring.p);
        for (std::uint32_t l = 0; l < lane.layers; ++l) {
            const std::array<std::pair<std::byte*, std::size_t>, 2> planes{{
                {static_cast<std::byte*>(lane.k_layer0.data) + l * lane.k_layer_pitch_bytes,
                 lane.k_layer_bytes},
                {static_cast<std::byte*>(lane.v_layer0.data) + l * lane.v_layer_pitch_bytes,
                 lane.v_layer_bytes},
            }};
            for (const auto& [live, bytes] : planes) {
                CUDA_CHECK(cudaMemcpyAsync(save ? kept : live, save ? live : kept, bytes,
                                           cudaMemcpyDefault, stream));
                kept += bytes;
            }
        }
    }

    // Copies the recurrent state between a sequence and a snapshot on the layers' streams, and
    // waits for the copies: the paged KV and the indexer's pooled keys stay where they are, since
    // a sequence only writes positions at or past its own. The MTP block's tail and kept stack
    // go with them.
    void copy_state(SequenceState& sequence, SequenceSnapshot& snapshot, bool save) {
        const auto copy = [&](void* live, SnapshotBuffer& kept, cudaStream_t stream) {
            if (live == nullptr || kept.bytes == 0) { return; }
            CUDA_CHECK(cudaMemcpyAsync(save ? kept.p : live, save ? live : kept.p, kept.bytes,
                                       cudaMemcpyDefault, stream));
        };
        std::size_t kept = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            each_part(sequence, i, [&](std::size_t r, const LayerPlan&, LayerState& state) {
                RankBinding bind(device, r);
                const auto regions = recurrent_regions(state);
                for (std::size_t k = 0; k < regions.size(); ++k) {
                    copy(regions[k].first, snapshot.layers[kept].buffers[k], ranks[r].stream);
                }
                ++kept;
            });
        }
        copy_mtp(sequence, snapshot, save);
        copy_ring(sequence, snapshot, save);
        for (auto& rank : ranks) {
            RankBinding bind(device, rank.rank);
            CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        }
    }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, std::move(options))) {}

Executor::~Executor() = default;

void Executor::set_lora(unsigned slot, std::span<const float> scales,
                        std::array<std::uint64_t, 2> key) {
    lora_keys_.at(slot) = key;
    if (!impl_->options.directions) { return; }
    for (auto& rank : impl_->ranks) {
        RankBinding bind(impl_->device, rank.rank);
        rank.directions.set(slot, scales, rank.stream);
    }
}


const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept { return impl_->memory; }

NgramTableStats Executor::ngram_stats() { return impl_->ngram_stats(); }

std::uint64_t Executor::ngram_resident_bytes() const noexcept {
    return impl_->table ? impl_->table->resident_bytes() : 0;
}

std::string Executor::tensor_parallel_routes() const {
    return impl_->tensor_exchange ? impl_->tensor_exchange->describe() : std::string();
}

void Executor::reset(std::uint32_t sequence) { impl_->reset(sequence); }

bool Executor::shared_context() const noexcept { return impl_->store_pages != 0; }

std::uint32_t Executor::context_pages() const noexcept { return impl_->store_pages; }

std::uint32_t Executor::free_context_pages() const noexcept {
    return impl_->store_pages != 0 ? std::uint32_t(impl_->kv_pages.free_pages()) : 0;
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    if (impl_->store_pages == 0) { return impl_->pages; }
    return std::uint32_t(impl_->kv_pages.held(impl_->sequences.at(sequence).slot));
}

std::uint32_t Executor::attainable_pages(std::span<const std::uint32_t> sequences) const {
    if (impl_->store_pages == 0) { return impl_->pages; }
    std::vector<std::uint32_t> slots;
    for (const std::uint32_t s : sequences) { slots.push_back(impl_->sequences.at(s).slot); }
    return std::uint32_t(impl_->kv_pages.attainable(slots));
}

bool Executor::reserve_context(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->reserve_context(sequence, tokens);
}

void Executor::release_context(std::uint32_t sequence) { impl_->release_context(sequence); }

void Executor::expect_context(std::uint32_t sequence, std::uint32_t tokens) {
    impl_->ensure_reach(sequence, std::min(tokens, impl_->options.max_context));
}

void Executor::mention(std::span<const std::int32_t> tokens) {
    if (impl_->mentions) { impl_->mentions->mention(tokens); }
}
void Executor::set_loop_cd(std::uint32_t sequence, bool on) { impl_->set_loop_cd(sequence, on); }
bool Executor::loop_cd_off(std::uint32_t sequence) const {
    return impl_->sequences.at(sequence).loop_cd_off;
}

void Executor::warm_up() {
    impl_->settle_mtp();
    impl_->warm_up();
}
std::uint32_t Executor::prompt_step() const noexcept { return impl_->prompt_step(); }
void Executor::grow_expert_cache(std::uint64_t keep_free_bytes) {
    impl_->settle_mtp();
    impl_->grow_expert_cache(keep_free_bytes);
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->sequences.at(sequence).position;
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::span<const std::int32_t> next,
                       PromptCut cut, std::uint32_t state_at) {
    impl_->settle_mtp();
    impl_->forward(sequence, tokens, logit_rows, next, cut, state_at);
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    impl_->settle_mtp();
    impl_->score(sequence, tokens, first_row, take);
}

void Executor::add_history_span(std::uint64_t keep_free_bytes) {
    impl_->settle_mtp();
    impl_->add_history_span(keep_free_bytes);
}

bool Executor::packs_prompts() const noexcept { return impl_->span_tokens != 0; }

void Executor::set_span_progress(
    std::function<void(std::uint32_t done, std::uint32_t layers)> progress) {
    impl_->span_progress = std::move(progress);
}
std::uint32_t Executor::narrow_prompt_tokens() const noexcept {
    return impl_->span_tokens == 0
               ? 0
               : std::max(std::uint32_t(kVectorTokens), impl_->prompt_miss_tokens);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces,
                              std::span<const std::int32_t> next) {
    impl_->settle_mtp();
    impl_->forward_pieces(pieces, next);
}

void Executor::forward_branches(std::uint32_t sequence, const SequenceSnapshot& at,
                                std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    impl_->settle_mtp();
    impl_->forward_branches(sequence, at, tokens, lengths);
}

void Executor::forward_prompt_branches(std::uint32_t sequence, std::uint32_t prompt,
                                       SequenceSnapshot& at, std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    impl_->settle_mtp();
    impl_->forward_prompt_branches(sequence, prompt, at, tokens, lengths);
}

bool Executor::runs_branches() const noexcept { return impl_->runs_branches(); }

std::uint32_t Executor::max_logit_rows() const noexcept { return impl_->max_logit_rows; }

std::uint32_t Executor::plain_step_width() const noexcept {
    // A wider resident A3B pass switches from decode vectors to prompt matrices. That
    // rounding change can alter even greedy tokens as unrelated requests join or leave.
    if (impl_->config.hidden_size == 2048 && impl_->device.size() == 1 &&
        impl_->model.options().experts == ExpertResidency::Device && impl_->gguf_experts()) {
        return std::min(impl_->options.sequences, impl_->exact_columns());
    }
    return impl_->options.sequences;
}

std::uint32_t Executor::exact_columns() const noexcept { return impl_->exact_columns(); }

std::uint32_t Executor::speculative_rows() const noexcept { return impl_->speculative_rows(); }

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths) {
    impl_->decode(sequences, tokens, widths);
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    impl_->settle_mtp();
    impl_->snapshot(sequence, out);
}

std::uint64_t Executor::graph_bytes() const { return impl_->graph_bytes; }

void Executor::size_snapshot(SequenceSnapshot& out) {
    impl_->size_snapshot(impl_->sequences.at(0), out);
}

void Executor::release_snapshot(SequenceSnapshot& out) { impl_->release_snapshot(out); }

bool Executor::context_grows() const noexcept { return impl_->growth_started; }

std::vector<std::uint64_t> Executor::snapshot_bytes() const { return impl_->snapshot_bytes(); }

std::vector<std::uint64_t> Executor::chunk_growth_bytes(std::uint32_t tokens) const {
    return impl_->chunk_growth_bytes(tokens);
}

void Executor::keep_snapshots_in_host() noexcept { impl_->options.host_snapshots = true; }

std::vector<std::uint64_t> Executor::sequence_bytes() const { return impl_->sequence_bytes(); }

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& from) {
    impl_->settle_mtp();
    impl_->restore(sequence, from);
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    return impl_->image_bytes(position);
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return impl_->image_stable_bytes(position);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    impl_->settle_mtp();
    auto image = impl_->save_image(sequence, at, pages, page_bytes, first_page);
    image.lora = lora_key(sequence);
    return image;
}

std::uint64_t Executor::shared_kv_tokens() const {
    return impl_->kv_pages.shared() * kPagedKVPageSize;
}

std::uint64_t Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    lora_keys_.at(sequence) = image.lora;
    impl_->settle_mtp();
    return impl_->load_image(sequence, image, pages, page_bytes);
}

MediaRound Executor::set_media(std::uint32_t sequence, std::span<const MediaItem> items,
                               std::vector<std::int32_t> rope_positions,
                               std::int32_t rope_delta, runtime::VisionEmbeddingCache* cache) {
    impl_->settle_mtp();
    return impl_->set_media(sequence, items, std::move(rope_positions), rope_delta, cache);
}

std::size_t Executor::media_wave_workers() const noexcept { return impl_->media_wave_workers(); }

std::uint64_t Executor::encode_media_wave(std::span<const MediaItem> items,
                                          std::span<std::uint16_t> outputs) {
    // Match set_media: deferred draft state must settle before borrowing scratch.
    impl_->settle_mtp();
    return impl_->encode_media_wave(items, outputs);
}

bool Executor::vision() const noexcept { return impl_->has_vision(); }

std::uint32_t Executor::draft_tokens() const noexcept {
    return impl_->mtp || impl_->drafter ? impl_->options.draft_tokens : 0;
}

std::uint32_t Executor::verify_columns() const noexcept { return impl_->verify_columns; }
std::uint32_t Executor::verify_tokens() const noexcept {
    return impl_->verify_width > 0 ? impl_->verify_width - 1 : 0;
}

std::span<const float> Executor::draft_probabilities() const noexcept {
    return impl_->draft_probabilities;
}

std::span<const Executor::BatchWidth> Executor::batch_widths(std::size_t batch) const noexcept {
    if (batch >= impl_->batch_widths.size()) { return {}; }
    return impl_->batch_widths[batch];
}

bool Executor::can_draft(std::uint32_t sequence) const { return impl_->can_draft(sequence); }

bool Executor::follow(std::uint32_t sequence, const Tensor& licensed, const Tensor& count,
                      std::int32_t length, const ops::SamplingConfig* sampler) {
    impl_->settle_mtp();
    return impl_->follow(sequence, licensed, count, length, sampler);
}

void Executor::stop_drafting(std::uint32_t sequence) {
    impl_->sequences.at(sequence).drafter_follows = false;
}

std::uint32_t Executor::draft(std::span<const std::uint32_t> sequences,
                              std::span<const std::int32_t> anchors, std::span<std::int32_t> out,
                              std::span<std::uint32_t> extents, std::uint32_t steps,
                              std::span<const ops::SamplingConfig> configs,
                              std::span<const std::int32_t> lengths) {
    impl_->settle_mtp();
    return impl_->draft(sequences, anchors, out, extents, steps, configs, lengths);
}

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths,
                      bool exact) {
    impl_->settle_mtp();
    impl_->verify(sequences, tokens, widths, exact);
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> columns) {
    impl_->settle_mtp();
    impl_->commit(sequences, columns);
}

Tensor Executor::logits(std::uint32_t rows) const {
    return Tensor(
        impl_->ranks[impl_->model.head_rank()].logits, DType::BF16,
        {static_cast<std::int32_t>(impl_->config.vocab_size), static_cast<std::int32_t>(rows)});
}

std::size_t Executor::head_rank() const noexcept { return impl_->model.head_rank(); }

ExpertCacheStats Executor::expert_cache_stats() const noexcept {
    ExpertCacheStats out = impl_->expert_stats();
    out.routes -= impl_->warmed.routes;
    out.hits -= impl_->warmed.hits;
    out.cpu_routes -= impl_->warmed.cpu_routes;
    return out;
}

ExpertCacheStats Executor::Impl::expert_stats() const noexcept {
    if (hybrid) { return hybrid->stats(); }
    if (stream) {
        const auto disk = stream->stats();
        ExpertCacheStats out{.routes               = disk.routes,
                             .hits                 = disk.hits,
                             .admitted             = disk.routes - disk.hits - disk.served,
                             .copied_bytes         = disk.read_bytes,
                             .slots                = disk.slots,
                             .cache_grown_bytes    = cache_grown,
                             .cache_released_bytes = cache_released};
        // The calls the misses served: their admissions into the stream's slots and staged copies.
        if (misses) {
            const auto staged = misses->stats();
            out.admitted += staged.admitted;
            out.cpu_routes += staged.cpu_pairs;
            out.copied_bytes += staged.staged_bytes;
            out.miss_requests   = staged.requests;
            out.miss_service_ns = std::uint64_t(staged.service_seconds * 1e9);
            out.miss_read_bytes = staged.buffered_bytes;
            out.miss_read_ns    = staged.buffered_read_ns;
        }
        return out;
    }
    ExpertCacheStats out = cache ? cache->stats() : ExpertCacheStats{};
    if (misses) {
        const auto staged = misses->stats();
        out.cpu_routes += staged.cpu_pairs;
        out.copied_bytes += staged.staged_bytes;
        out.miss_requests   = staged.requests;
        out.miss_service_ns = std::uint64_t(staged.service_seconds * 1e9);
        out.miss_read_bytes = staged.buffered_bytes;
        out.miss_read_ns    = staged.buffered_read_ns;
    }
    out.cache_grown_bytes    = cache_grown;
    out.cache_released_bytes = cache_released;
    if (expert_files) { out.cache_read_bytes = expert_files->read_bytes(); }
    return out;
}

cudaStream_t Executor::head_stream() const noexcept {
    return impl_->ranks[impl_->model.head_rank()].stream;
}

std::uint32_t Executor::pipeline_stages() const noexcept {
    return static_cast<std::uint32_t>(impl_->model.stages().stages());
}

std::uint64_t Executor::mark_prompt() {
    RankBinding bind(impl_->device, impl_->model.head_rank());
    if (impl_->prompt_marks.empty()) {
        impl_->prompt_marks.resize(pipeline_stages());
        for (cudaEvent_t& mark : impl_->prompt_marks) {
            CUDA_CHECK(cudaEventCreateWithFlags(&mark, cudaEventDisableTiming));
        }
    }
    const std::uint64_t mark = impl_->prompt_marked++;
    CUDA_CHECK(
        cudaEventRecord(impl_->prompt_marks[mark % impl_->prompt_marks.size()], head_stream()));
    return mark;
}

void Executor::wait_prompt_mark(std::uint64_t mark) {
    CUDA_CHECK(ninfer::wait_for_event(impl_->prompt_marks[mark % impl_->prompt_marks.size()]));
}

std::string Executor::expert_execution_profile() const {
    // Native hybrid banks compute some routed pairs in other arithmetic; a GGUF CPU share computes
    // the GPU's bits (gguf_expert_cpu), so its states are the GPU's.
    if (impl_->hybrid) { return impl_->hybrid->execution_profile(); }
    return "gpu";
}

bool Executor::hybrid_experts() const noexcept { return impl_->hybrid != nullptr; }
std::string Executor::expert_cpu_description() const {
    return impl_->misses ? impl_->misses->cpu_description() : std::string();
}
std::uint32_t Executor::cpu_share_tokens() const noexcept {
    if (!impl_->misses || !impl_->misses->cpu_enabled()) { return 0; }
    // Disk experts' wide calls copy every miss (ExpertMisses::stage_wide).
    if (impl_->model.options().experts != ExpertResidency::Host) { return kNarrowMissTokens; }
    return std::max(kNarrowMissTokens, std::min(impl_->miss_tokens, kCpuMissTokens));
}
void Executor::save_expert_profile() const {
    const auto& path = impl_->options.hybrid_experts.record_profile;
    if (path.empty()) { return; }
    if (impl_->hybrid) {
        write_expert_profile(path, impl_->model.info().artifact_id, impl_->hybrid->route_counts());
    } else if (impl_->cache) {
        write_expert_profile(path, impl_->model.info().artifact_id, impl_->cache->totals());
    }
}
void Executor::bind_cancellation(const std::atomic<bool>* cancelled) noexcept {
    // Also drains partially enqueued work on exception paths before the request's borrowed flag
    // can die. Normal pass/draft boundaries have already drained and propagated any failure.
    if (!cancelled && impl_->hybrid) { try { impl_->hybrid->finish(); } catch (...) {} }
    impl_->cancelled = cancelled;
}

void Executor::raise_service_failure() {
    if (impl_->misses) { impl_->misses->raise_failure(); }
}

void Executor::abort(std::uint32_t sequence) {
    if (impl_->table) { impl_->table->wait(); }
    impl_->rows_waited = true;
    impl_->device.synchronize();
    impl_->pending_routes = 0;
    impl_->pending_decode = true;
    impl_->mtp_routes = 0;
    impl_->verifying = false;
    impl_->verified.clear();
    impl_->reset(sequence);
}

} // namespace ninfer::models::qwen4_exp
