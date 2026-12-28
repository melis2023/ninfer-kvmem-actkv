#pragma once

#include "core/device_buffer.h"
#include "core/qtype.h"
#include "models/qwen3_5/model.h"
#include "models/weight_read_ahead.h"
#include "ninfer/ops/loop.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/weight_input.h"

#include <algorithm>
#include <array>
#include <memory>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

namespace ninfer::models {
struct StqExpertPlan; // models/stq_experts.h
}

namespace ninfer::models::qwen3_5::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline ops::LinearPolicy residual_projection_policy(const LinearParameters& p,
                                                                  bool wide_verification) {
    // Keep the neural path's residual activation precision in wide copy verification.
    return wide_verification && p.weight.qtype == QType::FP8_E4M3FN_ROW_BF16
               ? ops::LinearPolicy::A16Only
               : p.policy;
}

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

struct DenseParameters {
    LinearParameters gate_up;
    LinearParameters down;
    // gate_up policy for Verify-phase calls. --mlp-a8-decode widens this to AllowA8IntDecode
    // independently of --prefill-a8, so long as the profile is eligible; prefill and scoring
    // always use gate_up.policy and never take the decode-width integer route.
    ops::LinearPolicy verify_gate_up_policy = ops::LinearPolicy::A16Only;
    // The up matrix when gate and up are separate GGUF parents; gate_up then holds the gate alone.
    std::optional<LinearParameters> up;
};

struct StreamedMoeParameters {
    // Routed Weight fields contain only the codec profile; all operand addresses come from the
    // delivery tables. Router and shared expert remain immutable resident native operands.
    ops::SparseMoeWeights weights;
    std::size_t delivery_layer = 0;
};

// Expert parallelism: a tensor-parallel rank's share of a MoE layer, whose partial it writes
// (ops::sparse_moe_share).
struct MoeShareParameters {
    ops::SparseMoeWeights weights;
    ops::SparseMoeShare share;
};

// A layer whose routed experts are STQ matrices, resident on its device
// (ops::moe_experts_gguf); its shared expert is a dense FFN of any format.
struct StqMoeParameters {
    Tensor router, shared_gate; // BF16 [hidden, experts] and [hidden]
    DenseParameters shared;
    std::shared_ptr<const StqExpertPlan> experts;
    std::shared_ptr<const DeviceBuffer> gate_up, down; // every expert's tiles
    QType format             = QType::BF16;            // of expert 0
    std::int32_t top         = 8;
    std::int32_t trained_top = 0; // the routes that weights are normalized by, 0: `top`

    [[nodiscard]] std::int32_t hidden() const { return router.ne[0]; }
    [[nodiscard]] std::int32_t count() const { return router.ne[1]; }
    [[nodiscard]] ops::GgufMoeWeights banks() const;
};

using FfnParameters = std::variant<DenseParameters, ops::SparseMoeWeights, StreamedMoeParameters,
                                   MoeShareParameters, StqMoeParameters>;

struct AttentionParameters {
    ops::ProjectionWeights projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
};

struct GdnParameters {
    ops::ProjectionWeights projection;
    ops::ProjectionWeights control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

struct BlockParameters {
    Tensor input_norm, post_attention_norm;
    std::variant<AttentionParameters, GdnParameters> mixer;
    FfnParameters ffn;
    ops::SparseMoeHints projection_prefetch;
    // What a narrow decode pass reads ahead at this layer's start (models::WeightReadAhead), in the
    // order its kernels come to them: the mixer's output matrix, the FFN's resident matrices (a
    // MoE layer's router and shared expert) and the next layer's input projections. Empty where
    // the layers run on several devices.
    models::WeightSpans read_ahead;
    // Which stage's device holds this layer: its weights, its KV cache or recurrent state, and the
    // scratch it runs in. Always 0 on one GPU.
    std::size_t rank = 0;
};

// A loop adapter's operands for one visit of a stored layer (TextConfig::loop): FP32 views of the
// stored parameters, gate rows selected for the visit's pass.
struct LoopLora {
    // [inputs, rank] and [rank, outputs]; null down for a role the visit does not update.
    Tensor down, up;
    // An attention query update: the gate rows, read through the same u.
    Tensor up_gate;
    ops::LowRankGate gate;
};

struct LoopMixer {
    Tensor norm, down, up;
    ops::LoopGateRow kappa, gamma;
};

struct LoopEntry {
    Tensor state_norm, anchor_norm, down, up;
    ops::LoopGateRow state_gate, mix_gate;
};

struct LoopVisitParameters {
    std::uint32_t pass = 0;
    // The visit's residual becomes the anchor before it runs: the first core visit of pass 0.
    bool anchor = false;
    // A later pass's first core visit: the workspace entry replaces the residual first.
    std::optional<LoopEntry> entry;
    // A later pass's core visit: the cross-pass mixer, before the layer.
    std::optional<LoopMixer> mixer;
    // The low-rank updates of the layer's projections, by LoopLoraRole.
    std::array<LoopLora, kLoopLoraRoles> lora;
    bool updates = false;
    // After the visit: pass 0's output is kept as LoopCD's reference (--loop-cd-ref first with
    // three or more passes); the last pass's output is contrasted (LoopCD-Hidden).
    bool keep_first = false;
    bool contrast   = false;

    [[nodiscard]] const LoopLora* update(LoopLoraRole role) const noexcept {
        const LoopLora& lora_role = lora[static_cast<std::size_t>(role)];
        return lora_role.down.data != nullptr ? &lora_role : nullptr;
    }
};

// Calls of at most this many columns (decode, verification) compute a pass's mixer products at
// its entry, beside it; wider ones run each mixer whole (ops::loop_mix).
inline constexpr std::int32_t kLoopMixTogetherColumns = 64;

struct LoopParameters {
    // One per text layer (visit); with tensor parallelism rank 0's, and rank_visits[r - 1] rank
    // r's, each reading its own copy of the adapter's shares.
    std::vector<LoopVisitParameters> visits;
    std::vector<std::vector<LoopVisitParameters>> rank_visits;
    std::uint32_t passes    = 1;
    float cd_omega          = 0;
    bool cd_reference_first = false;
    bool cd_rms_match       = true;

    // The last pass is contrasted (LoopCD-Hidden), by each lane's weight.
    [[nodiscard]] bool contrasts() const noexcept { return passes > 1 && cd_omega != 0; }
    // The most rank rows one pass's mixers hold together: the u that computes them at once
    // (ops::loop_mix_project).
    [[nodiscard]] std::int32_t pass_mixer_rank() const noexcept {
        std::int32_t most = 0, sum = 0;
        std::uint32_t pass = 0;
        for (const LoopVisitParameters& visit : visits) {
            if (visit.pass != pass) {
                pass = visit.pass;
                sum  = 0;
            }
            if (visit.mixer) {
                sum += visit.mixer->down.ne[1];
                most = std::max(most, sum);
            }
        }
        return most;
    }
    // The mixers of the pass that `layer` enters, in visit order: from the entry visit to the
    // pass's last core visit (ops::loop_mix_project's order).
    [[nodiscard]] std::vector<ops::LoopMixDown> pass_mixers(std::size_t rank,
                                                            std::size_t layer) const {
        const std::uint32_t pass = visit(rank, layer).pass;
        const auto& all          = rank == 0 ? visits : rank_visits.at(rank - 1);
        std::vector<ops::LoopMixDown> out;
        for (std::size_t l = layer; l < all.size() && all[l].pass == pass && all[l].mixer; ++l) {
            out.push_back({all[l].mixer->norm, all[l].mixer->down});
        }
        return out;
    }
    [[nodiscard]] const LoopVisitParameters& visit(std::size_t rank, std::size_t layer) const {
        return rank == 0 ? visits.at(layer) : rank_visits.at(rank - 1).at(layer);
    }
};

// A vocabulary head divided over the tensor-parallel ranks: rank r projects rows
// [rows[r], rows[r + 1]) with shares[r] on its own device (TextContext::project_head).
struct HeadShares {
    std::vector<LinearParameters> shares;
    std::vector<std::int64_t> rows;

    [[nodiscard]] bool divided() const noexcept { return !shares.empty(); }
};

struct TextParameters {
    Weight token_embedding;
    // A token table stored in the rotated basis (T2) is restored after the gather with the
    // hidden-width sign vector; empty for an ordinary table.
    Tensor token_embedding_signs;
    LinearParameters output_head;
    // Tensor parallelism: every rank's rows of the output head, for decode and verification.
    HeadShares output_head_shares;
    Tensor final_norm;
    std::vector<BlockParameters> layers;
    // Tensor parallelism: `layers` holds rank 0's share of each layer and rank_layers[r - 1] rank
    // r's, whose attention layers carry no mixer (rank 0 runs attention alone). Empty otherwise.
    std::vector<std::vector<BlockParameters>> rank_layers;
    // Tensor parallelism: each rank's GDN heads and FFN rows or experts. Empty otherwise.
    std::vector<TensorShare> tensor_shares;
    // How many stages the layer loop spans, or how many tensor-parallel ranks share every layer.
    // One is the identity plan and the fast path.
    std::size_t rank_count = 1;
    // Stage s owns layers [stage_begin[s], stage_end(s)).
    std::vector<std::uint32_t> stage_begin{0};
    // A loop adapter: `layers` are its visits, each a copy of its stored layer's operands.
    std::optional<LoopParameters> loop;

    [[nodiscard]] bool split_execution() const noexcept { return rank_count > 1; }
    [[nodiscard]] bool tensor_parallel() const noexcept { return !rank_layers.empty(); }
    [[nodiscard]] std::uint32_t stage_end(std::size_t stage) const {
        return stage + 1 < stage_begin.size() ? stage_begin[stage + 1]
                                              : static_cast<std::uint32_t>(layers.size());
    }

    // The DFlash feature taps among stage `stage`'s layers, in the drafter's order.
    [[nodiscard]] std::vector<std::uint32_t> stage_taps(std::size_t stage,
                                                        std::span<const std::uint32_t> taps) const {
        const std::uint32_t begin = stage_begin.at(stage);
        const std::uint32_t end   = stage_end(stage);
        std::vector<std::uint32_t> out;
        for (const std::uint32_t layer : taps) {
            if (layer >= begin && layer < end) { out.push_back(layer); }
        }
        return out;
    }
};

struct MtpProjectionParameters {
    LinearParameters packed;
    // Dense MTP projects K/V and Q/gate independently in its incremental path.
    // MoE MTP uses its existing complete-parent Attention projection.
    std::optional<std::array<LinearParameters, 4>> rows;
};

struct MtpParameters {
    LinearParameters input_projection;
    Tensor embedding_norm, hidden_norm, input_norm, post_attention_norm, final_norm;
    // The whole attention on rank 0; empty where `rank_attention` divides it.
    MtpProjectionParameters projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    // Tensor parallelism: the attention's share of each rank holding KV heads, rank 0's first (its
    // KV heads, the query heads that read them, and those query heads' columns of the output), and
    // every rank's copy of the input and post-attention norms, rank 0's first
    // (TextContext::mtp_divided_layer). Empty where rank 0 runs the whole attention.
    std::vector<AttentionParameters> rank_attention;
    std::vector<Tensor> rank_input_norm, rank_post_attention_norm;
    // Divided: rank 0's whole K and V rows, which project a prompt chunk's keys and values.
    LinearParameters whole_key, whole_value;
    // Rank 0's rows of the FFN where `rank_ffn` holds the other ranks' (TextContext::mtp_ffn), the
    // whole FFN otherwise.
    FfnParameters ffn;
    std::vector<FfnParameters> rank_ffn;
    LinearParameters output_head;
    // Tensor parallelism without a proposal head: the output head's shares through MTP's input.
    HeadShares output_head_shares;
};

struct NormParameters {
    Tensor weight, bias;
};

struct VisionBlockParameters {
    NormParameters norm1, norm2;
    LinearParameters qkv;
    Tensor qkv_bias;
    LinearParameters output, fc1, fc2;
    Tensor output_bias, fc1_bias, fc2_bias;
};

struct VisionParameters {
    LinearParameters patch_embedding;
    Tensor patch_embedding_bias, position_embedding;
    std::vector<VisionBlockParameters> layers;
    NormParameters merger_norm;
    LinearParameters merger_fc1, merger_fc2;
    Tensor merger_fc1_bias, merger_fc2_bias;
};

struct DynamicConvParameters {
    Tensor base_kernel;
    LinearParameters kernel_projection;
};

struct DraftBlockParameters {
    Tensor input_norm, post_attention_norm;
    LinearParameters query_key_value, context_key, context_value;
    Tensor query_norm, key_norm;
    LinearParameters output;
    DenseParameters mlp;
    std::optional<DynamicConvParameters> attention_conv, mlp_conv;
};

struct SelectorParameters {
    LinearParameters hidden_projection;
    Tensor predecessor_codebook, successor_codebook;
};

struct DraftParameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    std::vector<DraftBlockParameters> layers;
    std::optional<SelectorParameters> selector;
    LinearParameters output_head;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
    // Tensor parallelism: every rank's rows of the head.
    HeadShares head_shares;
};

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source Model.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
class Parameters {
public:
    explicit Parameters(const Model& source);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const Model& model;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<VisionParameters> vision;
    std::optional<DraftParameters> draft;
    std::optional<ProposalParameters> proposal;
    // --spec dspine: the standalone drafter's operands (Model::dspine()); null otherwise.
    const dspine::Model* dspine = nullptr;
};

} // namespace ninfer::models::qwen3_5::execution
