#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"
#include "models/stq_experts.h"
#include "core/device.h"
#include "core/qtype.h"

#include "core/weight_view.h"

#include <array>
#include <limits>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    explicit Prepare(const Model& model) : model_(model) {}

    // The integer-activation route is an sm_86 addition: it feeds groupwise-int weights to the s8
    // tensor cores, which Ampere has and which no A16 route uses. It is registered per exact shape
    // rather than per format, because a registered route exists only for the profiles a kernel was
    // written for; any other projection keeps what its Use permits.
    void integer_route(LinearParameters& p, QType format, std::int32_t n, std::int32_t k) const {
#if defined(NINFER_SM8X_COMPAT)
        if (!model_.options().prefill_a8) { return; }
        if (p.policy == ops::LinearPolicy::A16Only && p.weight.qtype == format &&
            p.weight.n == n && p.weight.k == k) {
            // The cuBLAS route is a superset: it admits everything AllowA8Int does and adds the
            // materialise-and-call-cuBLAS path above its width gate, so the resolver still picks
            // the integer mainloop for narrow calls.
            p.policy = model_.options().prefill_cublas ? ops::LinearPolicy::AllowPrefillCublas
                                                       : ops::LinearPolicy::AllowA8Int;
        }
#else
        (void)p; (void)format; (void)n; (void)k;
#endif
    }

    // Split parents reach their Op as a pair rather than a SingleProjectionWeight, so the pair
    // carries the decision. Keyed on both parents' exact shapes, for the same reason.
    void integer_route_pair(ops::ProjectionWeights& projection, QType first_format,
                            std::int32_t first_rows, QType second_format, std::int32_t second_rows,
                            std::int32_t input_rows) const {
#if defined(NINFER_SM8X_COMPAT)
        if (!model_.options().prefill_a8) { return; }
        auto* pair = std::get_if<ops::PairedProjectionWeights>(&projection);
        if (pair == nullptr || pair->policy != ops::LinearPolicy::A16Only) { return; }
        if (pair->first.qtype == first_format && pair->first.n == first_rows &&
            pair->first.k == input_rows && pair->second.qtype == second_format &&
            pair->second.n == second_rows && pair->second.k == input_rows) {
            // The split projections are the separable half of the trade, so they take the cuBLAS
            // policy only when both settings ask for it.
            pair->policy = model_.options().prefill_cublas &&
                                   model_.options().prefill_cublas_projections
                               ? ops::LinearPolicy::AllowPrefillCublas
                               : ops::LinearPolicy::AllowA8Int;
        }
#else
        (void)projection; (void)first_format; (void)first_rows; (void)second_format;
        (void)second_rows; (void)input_rows;
#endif
    }

    // A tensor-parallel rank's share of a ternary projection -- its rows of gate and up, its
    // columns of down and the mixer outputs -- or the whole projection. The small-T integer kernel
    // reads both dimensions at launch time, so a share of whole 32-row tiles and 512-k slabs (the
    // loader's cuts) takes it inside its band, and the prefill routes wherever the share keeps a
    // registered input width; Linear picks per call. Into an FP32 partial or plane as into BF16.
    void t2_share_route(LinearParameters& p, std::int32_t n, std::int32_t k) const {
#if defined(NINFER_SM8X_COMPAT)
        if (!model_.options().prefill_a8 || p.policy != ops::LinearPolicy::A16Only) { return; }
        if (!t2_shape_or_share(p.weight, n, k)) { return; }
        p.policy = model_.options().prefill_cublas ? ops::LinearPolicy::AllowPrefillCublas
                                                   : ops::LinearPolicy::AllowA8Int;
#else
        (void)p;
        (void)n;
        (void)k;
#endif
    }

    static bool t2_shape_or_share(const Weight& w, std::int32_t n, std::int32_t k) {
        if (w.qtype != QType::T2_G128_FP16 || (w.n % 32) != 0 || (w.k % 512) != 0) { return false; }
        const bool whole        = w.n == n && w.k == k;
        const bool row_share    = w.k == k && w.n > 0 && w.n < n;
        const bool column_share = w.n == n && w.k > 0 && w.k < k;
        return whole || row_share || column_share;
    }

    // A rank's input projection bound as the parts its share is stored in (whole KV heads, or the
    // GDN key heads with their value heads): ternary parts at the hidden width, in whole 32-row
    // tiles, read one quantisation of the input (project_parts).
    void t2_parts_route(ops::ProjectionWeights& projection, std::int32_t k) const {
#if defined(NINFER_SM8X_COMPAT)
        auto* parts = std::get_if<ops::PartProjectionWeights>(&projection);
        if (parts == nullptr || parts->parts.empty() || !model_.options().prefill_a8 ||
            parts->policy != ops::LinearPolicy::A16Only) {
            return;
        }
        for (const auto& part : parts->parts) {
            if (part.weight.qtype != QType::T2_G128_FP16 || part.weight.k != k ||
                part.weight.n <= 0 || (part.weight.n % 32) != 0) {
                return;
            }
        }
        parts->policy = model_.options().prefill_cublas ? ops::LinearPolicy::AllowPrefillCublas
                                                        : ops::LinearPolicy::AllowA8Int;
#else
        (void)projection;
        (void)k;
#endif
    }

    // The NVFP4 int8 route is the W4A8 counterpart of the integer routes above: the stored E2M1
    // codes feed the s8 tensor cores with s8-quantised activations. --nvfp4-w4a8-int is its only
    // switch, and once registered the route serves every width (the wide mainloops pad their last
    // token tile), so prefill and decode are the same decision. Which wide mainloop answers follows
    // the route table: the own table runs MMQ, the unified table the grouped ladder.
    //
    // A card with native FP4 tensor cores stores AllowA4 for an NVFP4 weight, and there the flag
    // replaces that permission: W4A8 keeps activation precision the A4 route trades away, on an s8
    // MMA every sm_80+ part runs. Registered per shape like the integer routes, a tensor-parallel
    // rank's share of the shape included (nvfp4_shape_or_share).
    void nvfp4_int8_route(LinearParameters& p, std::int32_t n, std::int32_t k) const {
        if (!model_.options().nvfp4_w4a8_int || model_.options().nvfp4_w4a16) { return; }
        if (p.policy != ops::LinearPolicy::A16Only && p.policy != ops::LinearPolicy::AllowA4) {
            return;
        }
        if (!nvfp4_shape_or_share(p.weight, n, k)) { return; }
        // The family reads both dimensions at launch time and writes whichever dtype the result
        // names, so a share is a shape it serves. Its alignment is the launcher's: rows a whole
        // 128-tile, K a whole 64-group (four G16 blocks), which the loader's cuts give every share.
        if ((p.weight.n % 128) != 0 || (p.weight.k % 64) != 0) { return; }
        p.policy = ops::LinearPolicy::AllowNvfp4Int8;
    }

    // --nvfp4-w4a16 asks a native-FP4 card for the dequantising A16 routes instead of A4. On every
    // other card the permission was already lowered to A16Only while loading, so the flag is a
    // no-op there: it only ever trades A4 away. A rank's share takes the general A16 route, which
    // reads both dimensions at launch time.
    void nvfp4_w4a16_route(LinearParameters& p, std::int32_t n, std::int32_t k) const {
        if (!model_.options().nvfp4_w4a16) { return; }
        if (p.policy == ops::LinearPolicy::AllowA4 && nvfp4_shape_or_share(p.weight, n, k)) {
            p.policy = ops::LinearPolicy::A16Only;
        }
    }

    // The attention and GDN input projections reach their Op as one fused single parent on NVFP4,
    // or, for a tensor-parallel rank, as the parts its share is stored in. Both carriers hold the
    // policy the Op reads, so the flag promotes whichever the rank was bound as; a part is a
    // segment of the fused parent (whole KV heads, or the GDN key heads with their value heads), so
    // its rows are a whole 128-row tile rather than the parent's exact extent.
    void nvfp4_int8_route_single(ops::ProjectionWeights& projection, std::int32_t n,
                                 std::int32_t k) const {
        if (auto* single = std::get_if<ops::SingleProjectionWeight>(&projection)) {
            nvfp4_int8_route(*single, n, k);
            return;
        }
        auto* parts = std::get_if<ops::PartProjectionWeights>(&projection);
        if (parts == nullptr || parts->parts.empty()) { return; }
        if (!model_.options().nvfp4_w4a8_int || model_.options().nvfp4_w4a16) { return; }
        if (parts->policy != ops::LinearPolicy::A16Only &&
            parts->policy != ops::LinearPolicy::AllowA4) {
            return;
        }
        if (!nvfp4_parts(*parts, k)) { return; }
        parts->policy = ops::LinearPolicy::AllowNvfp4Int8;
    }

    void nvfp4_w4a16_route_single(ops::ProjectionWeights& projection, std::int32_t n,
                                  std::int32_t k) const {
        if (auto* single = std::get_if<ops::SingleProjectionWeight>(&projection)) {
            nvfp4_w4a16_route(*single, n, k);
            return;
        }
        auto* parts = std::get_if<ops::PartProjectionWeights>(&projection);
        if (parts == nullptr || parts->parts.empty() || !model_.options().nvfp4_w4a16) { return; }
        if (parts->policy == ops::LinearPolicy::AllowA4 && nvfp4_parts(*parts, k)) {
            parts->policy = ops::LinearPolicy::A16Only;
        }
    }

    // A tensor-parallel rank binds a projection at its share of the divided dimension: gate and up
    // rows, or the columns of down and the mixer outputs. The share need not divide the parent:
    // --tensor-split sizes the ranks by measured bandwidth.
    static bool nvfp4_shape_or_share(const Weight& w, std::int32_t n, std::int32_t k) {
        if (w.qtype != QType::NVFP4) { return false; }
        const bool whole        = w.n == n && w.k == k;
        const bool column_share = w.k == k && w.n > 0 && w.n < n;
        const bool row_share    = w.n == n && w.k > 0 && w.k < k;
        return whole || column_share || row_share;
    }

    // Every part of a rank's input projection is NVFP4 at the full input width, in whole 128-row
    // tiles; project_parts runs each through plain Linear under the parts' one policy.
    static bool nvfp4_parts(const ops::PartProjectionWeights& parts, std::int32_t k) {
        for (const auto& part : parts.parts) {
            if (part.weight.qtype != QType::NVFP4 || part.weight.k != k || part.weight.n <= 0 ||
                (part.weight.n % 128) != 0) {
                return false;
            }
        }
        return true;
    }

    LinearParameters linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    LinearParameters linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    // A ternary proposal head takes the integer route at decode, verify and draft widths like the
    // text projections (any row count of whole 64-row blocks at the hidden width): it writes BF16
    // logits. The target's head writes FP32 logits (target_logits_dtype), the unrounded sums the
    // sampler, argmax and scoring read, from activations as they are: `target` keeps its Use's
    // policy.
    LinearParameters head(WeightUseId id, bool target = false) const {
        LinearParameters out = rotated_linear(id);
        if (!target) { integer_route(out, QType::T2_G128_FP16, out.weight.n, 5120); }
        return out;
    }

    LinearParameters head(WeightId id, bool target = false) const {
        LinearParameters out = rotated_linear(id);
        if (!target) { integer_route(out, QType::T2_G128_FP16, out.weight.n, 5120); }
        return out;
    }

    // Each rank's rows of a divided head, read as the whole head is: through the Uses when the
    // weights name them, else as the parameters themselves.
    HeadShares head_shares(const HeadShareWeights& w, bool target = false) const {
        HeadShares out;
        for (std::size_t rank = 0; rank < w.shares.size(); ++rank) {
            out.shares.push_back(w.uses.empty() ? head(w.shares[rank], target)
                                                : head(w.uses[rank], target));
        }
        out.rows.assign(w.rows.begin(), w.rows.end());
        return out;
    }

    // Sites whose execution rotates the activation of a Hadamard-rotated matrix.
    LinearParameters rotated_linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.rotated_input(id)); });
    }

    LinearParameters rotated_linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.rotated_input(id)); });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                const auto extent = view.shape[view.shape.size() - 1 - i];
                if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                    throw std::invalid_argument("direct parameter exceeds Tensor extent");
                }
                axes[i] = static_cast<std::int32_t>(extent);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    static bool gguf(const ops::WeightInput& input) {
        return !input.weight.parts.empty() && input.weight.parts.front().parent != nullptr &&
               is_gguf(input.weight.parts.front().parent->geometry.format);
    }

    // GGUF gate and up, joined or two parents; or a tensor-parallel rank's rows of gate and up,
    // two device objects of any format (ops::linear_swiglu's two-parent form).
    DenseParameters dense(const DenseWeights& w) const {
        const auto gate = model_.rotated_input(w.gate);
        const auto up   = model_.rotated_input(w.up);
        if (const std::array inputs{gate, up}; gguf(gate) || !ops::joins(inputs)) {
            return with_context(model_.weight(w.gate).name, [&] {
                DenseParameters out;
                if (ops::joins(inputs)) {
                    out.gate_up = ops::prepare_linear_swiglu_weight(gate, up);
                } else {
                    out.gate_up = ops::prepare_linear_weight(gate);
                    out.up      = ops::prepare_linear_weight(up);
                    // The pair runs under one policy, which an STQ matrix does not read.
                    if (is_stq(out.gate_up.weight.qtype)) { out.gate_up.policy = out.up->policy; }
                }
                out.down = rotated_linear(w.down);
                // A tensor-parallel rank holds gate and up as two parents: its share of the 17408
                // gate rows, and its share of down's 17408 columns. Promote on those parent shapes.
                // The two-parent form runs gate and up through plain Linear into unrounded FP32
                // planes under the gate's policy, so an int8 gate or up takes the family's FP32
                // writer, which is exactly what that plane is.
                nvfp4_w4a16_route(out.gate_up, 17408, 5120);
                nvfp4_w4a16_route(out.down, 5120, 17408);
                nvfp4_int8_route(out.gate_up, 17408, 5120);
                nvfp4_int8_route(out.down, 5120, 17408);
                if (out.up && out.up->weight.qtype == out.gate_up.weight.qtype) {
                    t2_share_route(out.gate_up, 17408, 5120);
                }
                t2_share_route(out.down, 5120, 17408);
                out.verify_gate_up_policy = out.gate_up.policy;
                return out;
            });
        }
        DenseParameters out{with_context(model_.weight(w.gate).name,
                                         [&] { return ops::prepare_linear_swiglu_weight(gate, up); }),
                            rotated_linear(w.down)};
        integer_route(out.gate_up, QType::Q4_G64_FP16, 34816, 5120);
        // The Q4 down projection (Q4 imatrix recipes) reaches the same A8 add route as Q5.
        integer_route(out.down, QType::Q4_G64_FP16, 5120, 17408);
        integer_route(out.down, QType::Q5_G64_FP16, 5120, 17408);
        integer_route(out.gate_up, QType::T2_G128_FP16, 34816, 5120);
        integer_route(out.down, QType::T2_G128_FP16, 5120, 17408);
        nvfp4_w4a16_route(out.gate_up, 34816, 5120);
        nvfp4_w4a16_route(out.down, 5120, 17408);
        nvfp4_int8_route(out.gate_up, 34816, 5120);
        nvfp4_int8_route(out.down, 5120, 17408);
        // --mlp-a8-decode is a separate verify-phase trade from --prefill-a8: it must admit the
        // decode route by this profile's own format/shape, not by whether prefill promotion
        // already ran, so the two flags stay orthogonal as documented.
        out.verify_gate_up_policy = out.gate_up.policy;
#if defined(NINFER_SM8X_COMPAT)
        if (model_.options().mlp_a8_decode && out.gate_up.weight.qtype == QType::Q4_G64_FP16 &&
            out.gate_up.weight.n == 34816 && out.gate_up.weight.k == 5120) {
            out.verify_gate_up_policy = ops::LinearPolicy::AllowA8IntDecode;
        }
#endif
        return out;
    }

    // STQ experts: their pointer tables and the tables of their inputs, on the layer's device.
    StqMoeParameters stq_moe(const MoeWeights& moe, int top) const {
        const auto& router = model_.weight(moe.router);
        const HoldingDeviceBinding bind(memory_device(native_weight(router.view).qdata));
        const auto& score  = model_.weight(moe.shared_score);
        const auto bf16    = [](const BoundWeight& weight, std::initializer_list<std::int32_t> shape) {
            const Weight w = native_weight(weight.view);
            if (w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous) {
                throw std::invalid_argument(weight.name + ": STQ experts need a BF16 router");
            }
            return Tensor(const_cast<void*>(w.qdata), DType::BF16, shape);
        };
        const auto h = dimension(router.view.shape[1]);
        StqMoeParameters out;
        out.router      = bf16(router, {h, dimension(router.view.shape[0])});
        out.shared_gate = bf16(score, {h});
        out.shared      = dense(moe.shared);
        out.top         = top;
        if (model_.options().expert_token_alpha) { out.trained_top = 8; }
        StqBank banks[2];
        std::vector<const void*> tiles[2];
        for (const auto& expert : moe.experts) {
            for (const std::size_t at : {std::size_t(0), std::size_t(1)}) {
                const auto& bound = model_.weight(at == 0 ? expert.gate : expert.down);
                const Weight w    = native_weight(bound.view);
                if (!is_stq(w.qtype)) {
                    throw std::invalid_argument(bound.name +
                                                ": a layer's experts are all STQ matrices or none");
                }
                banks[at].formats.push_back(w.qtype);
                banks[at].norms.push_back(
                    std::uint64_t(static_cast<const std::byte*>(w.scales) -
                                  static_cast<const std::byte*>(w.qdata)));
                tiles[at].push_back(w.qdata);
            }
        }
        const auto table = [](const std::vector<const void*>& pointers) {
            auto buffer = std::make_shared<DeviceBuffer>(pointers.size() * sizeof(void*));
            buffer->copy_from_host(pointers.data(), buffer->bytes);
            return buffer;
        };
        out.format  = banks[0].formats.front();
        out.gate_up = table(tiles[0]);
        out.down    = table(tiles[1]);
        WeightUse input, middle;
        input.rpbh  = moe.input_basis;
        middle.rpbh = moe.middle_basis;
        const auto plan = std::make_shared<StqExpertPlan>(
            banks[0], banks[1], model_.rpbh_input(input, router.rank),
            model_.rpbh_input(middle, router.rank));
        if (out.shared.up && is_stq(out.shared.gate_up.weight.qtype) &&
            is_stq(out.shared.up->weight.qtype) && is_stq(out.shared.down.weight.qtype)) {
            plan->share(out.shared.gate_up.weight, out.shared.up->weight, out.shared.down.weight);
        }
        out.experts = plan;
        return out;
    }

    FfnParameters ffn(const std::variant<DenseWeights, MoeWeights>& w) const {
        if (const auto* d = std::get_if<DenseWeights>(&w)) { return dense(*d); }
        const auto& moe = std::get<MoeWeights>(w);
        const int top = int(std::get<MoeConfig>(model_.config().text.ffn).num_experts_per_tok);
        if (top != 8 && !model_.options().experts_per_token) {
            throw std::invalid_argument("SparseMoe expects eight trained routes");
        }
        if (moe.input_basis) { return stq_moe(moe, top); }
        for (const WeightId id : {moe.shared.gate, moe.shared.up, moe.shared.down}) {
            const auto& stored = model_.weight(id);
            if (is_stq(contiguous_weight_region(stored.view).parent->geometry.format)) {
                throw std::invalid_argument(stored.name + ": an STQ shared expert needs STQ routed "
                                                          "experts in its layer");
            }
        }
        if (moe.delivery_layer) {
            const auto& source = model_.expert_sources().layers.at(*moe.delivery_layer);
            const std::array router{model_.input(moe.router), model_.input(moe.shared_score)};
            ops::SparseMoeWeights out;
            out.top = top;
            out.token_alpha = model_.options().expert_token_alpha;
            out.router_shared_gate = ops::prepare_linear_weight(router).weight;
            out.shared_gate_up = ops::prepare_linear_swiglu_weight(
                model_.input(moe.shared.gate), model_.input(moe.shared.up)).weight;
            out.shared_down = ops::prepare_linear_weight(model_.input(moe.shared.down)).weight;
            out.routed_gate_up.qtype = source.gate_up.format;
            out.routed_down.qtype = source.down.format;
            const auto gu = out.routed_gate_up.qtype, down = out.routed_down.qtype;
            const bool grouped = out.shared_gate_up.qtype == QType::Q8_G32_FP16 &&
                                  out.shared_down.qtype == QType::Q8_G32_FP16 &&
                ((gu == QType::Q4_G64_FP16 &&
                  (down == QType::Q5_G64_FP16 || down == QType::Q6_G64_FP16)) ||
                 (gu == QType::Q8_G32_FP16 && down == QType::Q8_G32_FP16));
            const bool nvfp4 = gu == QType::NVFP4 && down == QType::NVFP4 &&
                                out.shared_gate_up.qtype == QType::NVFP4 &&
                                out.shared_down.qtype == QType::NVFP4;
            if ((!grouped && !nvfp4) || out.router_shared_gate.qtype != QType::BF16 ||
                out.router_shared_gate.n != 257 || out.router_shared_gate.k != 2048 ||
                moe.experts.size() != 256 || out.shared_gate_up.n != 1024 ||
                out.shared_gate_up.k != 2048 || out.shared_down.n != 2048 ||
                out.shared_down.k != 512) {
                throw std::invalid_argument("streamed SparseMoe native geometry/profile differs");
            }
            if (nvfp4) {
#if defined(NINFER_SM8X_COMPAT) && !defined(NINFER_SM120_NVFP4)
                throw std::invalid_argument("SparseMoe NVFP4 expert banks need an sm_120a build");
#endif
                std::optional<float> activation_divisor, down_divisor;
                for (const auto& e : moe.experts) {
                    for (const auto id : {e.gate, e.up, e.down}) {
                        const auto& uses = model_.weight(id).uses;
                        if (uses.size() != 1 || uses[0].policy != ops::LinearPolicy::AllowA4 ||
                            !uses[0].activation_input_divisor) {
                            throw std::invalid_argument("streamed NVFP4 experts require AllowA4");
                        }
                        if (id == e.down) {
                            if (!down_divisor) { down_divisor = uses[0].activation_input_divisor; }
                            if (down_divisor != uses[0].activation_input_divisor) {
                                throw std::invalid_argument("streamed NVFP4 down activation divisors differ");
                            }
                            continue;
                        }
                        if (!activation_divisor) { activation_divisor = uses[0].activation_input_divisor; }
                        if (activation_divisor != uses[0].activation_input_divisor) {
                            throw std::invalid_argument("streamed NVFP4 gate/up activation divisors differ");
                        }
                    }
                }
                out.routed_gate_up.input_scale_divisor = *activation_divisor;
                out.routed_down.input_scale_divisor = *down_divisor;
                if (model_.input(moe.shared.gate).policy != ops::LinearPolicy::AllowA4 ||
                    model_.input(moe.shared.up).policy != ops::LinearPolicy::AllowA4 ||
                    model_.input(moe.shared.down).policy != ops::LinearPolicy::AllowA4 ||
                    *activation_divisor != out.shared_gate_up.input_scale_divisor) {
                    throw std::invalid_argument("streamed NVFP4 shared activation profile differs");
                }
            }
            return StreamedMoeParameters{out, *moe.delivery_layer};
        }
        std::vector<ops::WeightInput> gate_up, down;
        gate_up.reserve(2 * moe.experts.size());
        down.reserve(moe.experts.size());
        for (const auto& expert : moe.experts) {
            gate_up.push_back(model_.input(expert.gate));
            gate_up.push_back(model_.input(expert.up));
            down.push_back(model_.input(expert.down));
        }
        if (moe.share) {
            return with_context(model_.weight(moe.router).name, [&]() -> FfnParameters {
                std::vector<ops::WeightInput> shared;
                if (moe.share->shared_expert) {
                    for (const WeightId id : {moe.shared.gate, moe.shared.up, moe.shared.down}) {
                        shared.push_back(model_.input(id));
                    }
                }
                const auto held = [&](std::size_t i) {
                    return shared.empty() ? nullptr : &shared[i];
                };
                MoeShareParameters out;
                out.weights = ops::prepare_sparse_moe_share_weights(
                    model_.input(moe.router), model_.input(moe.shared_score), gate_up, down,
                    held(0), held(1), held(2));
                out.weights.top = top;
                out.weights.token_alpha = model_.options().expert_token_alpha;
                out.share = {.expert_begin  = static_cast<std::int32_t>(moe.share->expert_begin),
                             .expert_count  = static_cast<std::int32_t>(moe.experts.size()),
                             .shared_expert = moe.share->shared_expert,
                             .intermediate  = moe.share->intermediate != 0
                                                  ? static_cast<std::int32_t>(moe.share->intermediate)
                                                  : 512};
                return out;
            });
        }
        return with_context(model_.weight(moe.router).name, [&] {
            auto weights = ops::prepare_sparse_moe_weights(
                model_.input(moe.router), model_.input(moe.shared_score), gate_up, down,
                model_.input(moe.shared.gate), model_.input(moe.shared.up),
                model_.input(moe.shared.down));
            weights.top = top;
            weights.token_alpha = model_.options().expert_token_alpha;
            return weights;
        });
    }

    // The routes a mixer's projections take, the same for one device's layer and for every
    // tensor-parallel rank's share of it.
    void attention_routes(LinearParameters& output, ops::ProjectionWeights& projection) const {
        integer_route(output, QType::Q4_G64_FP16, 5120, 6144);
        integer_route(output, QType::Q5_G64_FP16, 5120, 6144);
        t2_share_route(output, 5120, 6144);
        nvfp4_w4a16_route(output, 5120, 6144);
        nvfp4_int8_route(output, 5120, 6144);
        nvfp4_w4a16_route_single(projection, 14336, 5120);
        nvfp4_int8_route_single(projection, 14336, 5120);
        integer_route_pair(projection, QType::Q4_G64_FP16, 7168, QType::Q5_G64_FP16, 7168, 5120);
        integer_route_pair(projection, QType::T2_G128_FP16, 7168, QType::T2_G128_FP16, 7168, 5120);
        t2_parts_route(projection, 5120);
    }

    void gdn_routes(LinearParameters& output, ops::ProjectionWeights& projection) const {
        integer_route(output, QType::Q4_G64_FP16, 5120, 6144);
        integer_route(output, QType::Q5_G64_FP16, 5120, 6144);
        t2_share_route(output, 5120, 6144);
        nvfp4_w4a16_route(output, 5120, 6144);
        nvfp4_int8_route(output, 5120, 6144);
        nvfp4_w4a16_route_single(projection, 16384, 5120);
        nvfp4_int8_route_single(projection, 16384, 5120);
        integer_route_pair(projection, QType::Q4_G64_FP16, 4096, QType::Q5_G64_FP16, 12288, 5120);
        integer_route_pair(projection, QType::T2_G128_FP16, 4096, QType::T2_G128_FP16, 12288, 5120);
        t2_parts_route(projection, 5120);
    }

    BlockParameters block(const BlockWeights& w) const {
        BlockParameters out;
        out.input_norm          = tensor(w.input_norm);
        out.post_attention_norm = tensor(w.post_attention_norm);
        out.ffn                 = ffn(w.ffn);
        if (const auto* a = std::get_if<AttentionWeights>(&w.mixer)) {
            LinearParameters attention_output = rotated_linear(a->output);
            ops::ProjectionWeights attention_projection = ops::prepare_attn_input_proj_weights(
                model_.rotated_input(a->query), model_.rotated_input(a->key),
                model_.rotated_input(a->gate), model_.rotated_input(a->value));
            attention_routes(attention_output, attention_projection);
            out.mixer = AttentionParameters{std::move(attention_projection), tensor(a->query_norm),
                                            tensor(a->key_norm), std::move(attention_output)};
            out.projection_prefetch =
                prefetch(std::get<AttentionParameters>(out.mixer).projection, a->query);
        } else {
            const auto& g              = std::get<GdnWeights>(w.mixer);
            LinearParameters gdn_output = rotated_linear(g.output);
            ops::ProjectionWeights gdn_projection = ops::prepare_gdn_input_proj_weights(
                model_.rotated_input(g.query), model_.rotated_input(g.key),
                model_.rotated_input(g.value), model_.rotated_input(g.z));
            gdn_routes(gdn_output, gdn_projection);
            out.mixer = GdnParameters{
                std::move(gdn_projection),
                ops::prepare_gdn_gating_proj_weights(model_.input(g.a_projection),
                                                         model_.input(g.b_projection)),
                tensor(g.a_log),
                tensor(g.dt_bias),
                tensor(g.convolution),
                tensor(g.norm),
                std::move(gdn_output)};
            out.projection_prefetch =
                prefetch(std::get<GdnParameters>(out.mixer).projection, g.query);
        }
        return out;
    }

    // A tensor-parallel rank's share of a layer. An attention layer's share has no mixer when the
    // rank holds no KV heads.
    BlockParameters rank_block(const RankLayerWeights& w) const {
        BlockParameters out;
        out.input_norm          = tensor(w.input_norm);
        out.post_attention_norm = tensor(w.post_attention_norm);
        out.ffn                 = ffn(w.ffn);
        if (w.attention) {
            const AttentionWeights& a         = *w.attention;
            LinearParameters output           = rotated_linear(a.output);
            ops::ProjectionWeights projection = ops::prepare_attn_input_proj_weights(
                model_.rotated_input(a.query), model_.rotated_input(a.key),
                model_.rotated_input(a.gate), model_.rotated_input(a.value));
            attention_routes(output, projection);
            out.mixer = AttentionParameters{std::move(projection), tensor(a.query_norm),
                                            tensor(a.key_norm), std::move(output)};
        }
        if (w.gdn) {
            const GdnWeights& g               = *w.gdn;
            LinearParameters output           = rotated_linear(g.output);
            ops::ProjectionWeights projection = ops::prepare_gdn_input_proj_weights(
                model_.rotated_input(g.query), model_.rotated_input(g.key),
                model_.rotated_input(g.value), model_.rotated_input(g.z));
            gdn_routes(output, projection);
            out.mixer =
                GdnParameters{std::move(projection),
                              ops::prepare_gdn_gating_proj_weights(model_.input(g.a_projection),
                                                                   model_.input(g.b_projection)),
                              tensor(g.a_log),
                              tensor(g.dt_bias),
                              tensor(g.convolution),
                              tensor(g.norm),
                              std::move(output)};
        }
        return out;
    }

    ops::SparseMoeHints prefetch(const ops::ProjectionWeights& projection, WeightId query) const {
        const Weight& weight = std::visit(
            [](const auto& p) -> const Weight& {
                using Kind = std::decay_t<decltype(p)>;
                if constexpr (std::is_same_v<Kind, ops::SingleProjectionWeight>) {
                    return p.weight;
                } else if constexpr (std::is_same_v<Kind, ops::PairedProjectionWeights>) {
                    return p.first;
                } else {
                    return p.parts.front().weight;
                }
            },
            projection);
        const auto& geometry = model_.weight(query).view.parts.front().parent->geometry;
        const auto row_bytes = geometry.layout == QuantLayout::Contiguous
                                   ? std::uint64_t(weight.k) * dtype_size(DType::BF16)
                                   : geometry.code_bytes_per_row;
        return {weight.qdata, static_cast<std::size_t>(row_bytes * weight.n)};
    }

    MtpParameters mtp(const MtpWeights& w) const {
        const auto& a = std::get<AttentionWeights>(w.layer.mixer);
        const std::array inputs{model_.input(a.query), model_.input(a.key), model_.input(a.gate),
                                model_.input(a.value)};
        MtpParameters out;
        out.input_projection    = linear(w.input_projection);
        out.embedding_norm      = tensor(w.embedding_norm);
        out.hidden_norm         = tensor(w.hidden_norm);
        out.input_norm          = tensor(w.layer.input_norm);
        out.post_attention_norm = tensor(w.layer.post_attention_norm);
        out.final_norm          = tensor(w.final_norm);
        out.ffn                 = ffn(w.layer.ffn);
        for (const DenseWeights& share : w.rank_ffn) { out.rank_ffn.push_back(ffn(share)); }
        out.output_head        = head(w.output_head_use);
        out.output_head_shares = head_shares(w.output_head_shares);
        if (!w.rank_attention.empty()) {
            // Divided: each rank projects its heads through the text layers' attention form.
            const auto share = [&](const AttentionWeights& s) {
                return AttentionParameters{
                    ops::prepare_attn_input_proj_weights(model_.input(s.query),
                                                         model_.input(s.key),
                                                         model_.input(s.gate),
                                                         model_.input(s.value)),
                    tensor(s.query_norm), tensor(s.key_norm), linear(s.output)};
            };
            out.rank_attention.push_back(share(a));
            for (const AttentionWeights& s : w.rank_attention) {
                out.rank_attention.push_back(share(s));
            }
            out.query_norm  = tensor(a.query_norm);
            out.key_norm    = tensor(a.key_norm);
            out.whole_key   = linear(w.whole_key);
            out.whole_value = linear(w.whole_value);
            out.rank_input_norm.push_back(out.input_norm);
            out.rank_post_attention_norm.push_back(out.post_attention_norm);
            for (std::size_t rank = 0; rank < w.rank_input_norm.size(); ++rank) {
                out.rank_input_norm.push_back(tensor(w.rank_input_norm[rank]));
                out.rank_post_attention_norm.push_back(tensor(w.rank_post_attention_norm[rank]));
            }
            return out;
        }
        // A bank whose parts share no contiguous parent -- GGUF parts of different block types, or
        // mixed formats such as Q8 K/V beside BF16 Q/gate -- has no packed form, and the dense
        // rows below serve alone.
        const bool packable = ops::joins(inputs);
        if (!packable && model_.config().text.architecture != Architecture::Qwen3_5) {
            throw std::invalid_argument("MTP attention weights share no contiguous parent");
        }
        if (packable) {
            out.projection.packed = ops::prepare_linear_weight(inputs);
            nvfp4_w4a16_route(out.projection.packed, 14336, 5120);
            nvfp4_int8_route(out.projection.packed, 14336, 5120);
        }
        if (model_.config().text.architecture == Architecture::Qwen3_5) {
            out.projection.rows = {linear(a.query), linear(a.key), linear(a.gate), linear(a.value)};
        }
        out.query_norm  = tensor(a.query_norm);
        out.key_norm    = tensor(a.key_norm);
        out.output      = linear(a.output);
        nvfp4_w4a16_route(out.output, 5120, 6144);
        nvfp4_int8_route(out.output, 5120, 6144);
        return out;
    }

    NormParameters norm(const NormWeights& w) const { return {tensor(w.weight), tensor(w.bias)}; }

    std::optional<Tensor> joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& input = model_.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    return std::nullopt;
                }
                view.parts.push_back(part);
            }
        }
        if (count > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Vision bias exceeds Tensor extent");
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    }

    VisionParameters vision(const VisionWeights& w) const {
        VisionParameters out;
        out.patch_embedding      = linear(w.patch_embedding);
        out.patch_embedding_bias = tensor(w.patch_embedding_bias);
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{model_.input(layer.query), model_.input(layer.key),
                                     model_.input(layer.value)};
                const std::array ids{layer.query_bias, layer.key_bias, layer.value_bias};
                const auto bias = joined_bias(ids);
                if (!bias) {
                    throw std::invalid_argument(
                        "Vision QKV bias: this fixed call requires a contiguous bias bank");
                }
                return VisionBlockParameters{norm(layer.norm1),
                                             norm(layer.norm2),
                                             ops::prepare_linear_weight(qkv),
                                             *bias,
                                             linear(layer.output),
                                             linear(layer.fc1),
                                             linear(layer.fc2),
                                             tensor(layer.output_bias),
                                             tensor(layer.fc1_bias),
                                             tensor(layer.fc2_bias)};
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = linear(w.merger_fc1);
        out.merger_fc2      = linear(w.merger_fc2);
        out.merger_fc1_bias = tensor(w.merger_fc1_bias);
        out.merger_fc2_bias = tensor(w.merger_fc2_bias);
        return out;
    }

    DynamicConvParameters convolution(const DynamicConvWeights& w) const {
        return {tensor(w.base_kernel), linear(w.kernel_projection)};
    }

    DraftParameters draft(const DraftWeights& w) const {
        DraftParameters out;
        out.feature_projection = linear(w.feature_projection);
        out.context_norm       = tensor(w.context_norm);
        out.final_norm         = tensor(w.final_norm);
        out.output_head        = head(w.output_head_use);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context(
                std::string(model_.options().speculative_component()) + "/layers/" +
                    std::to_string(i),
                [&] {
                    const auto& layer = w.layers[i];
                    const auto& a     = layer.attention;
                    DraftBlockParameters result;
                    result.input_norm          = tensor(layer.input_norm);
                    result.post_attention_norm = tensor(layer.post_attention_norm);
                    result.query_key_value     = ops::prepare_attn_input_proj_weights(
                        model_.input(a.query), model_.input(a.key), model_.input(a.value));
                    result.context_key   = linear(a.context_key);
                    result.context_value = linear(a.context_value);
                    result.query_norm    = tensor(a.query_norm);
                    result.key_norm      = tensor(a.key_norm);
                    result.output        = linear(a.output);
                    result.mlp           = dense(layer.mlp);
                    if (layer.attention_conv) {
                        result.attention_conv = convolution(*layer.attention_conv);
                    }
                    if (layer.mlp_conv) { result.mlp_conv = convolution(*layer.mlp_conv); }
                    return result;
                }));
        }
        if (w.selector) {
            out.selector = SelectorParameters{linear(w.selector->hidden_projection),
                                              tensor(w.selector->predecessor_codebook),
                                              tensor(w.selector->successor_codebook)};
        }
        return out;
    }

private:
    const Model& model_;
};

// The loop adapter's operands for every visit: the stored parameters' FP32 views and, for a later
// pass, the rows of its gate tables (LoopConfig::pass_slot, remaining_slot).
LoopParameters loop_parameters(const Prepare& prepare, const LoopConfig& config,
                               const LoopWeights& weights) {
    const auto row = [&](WeightId table, std::uint32_t slot) {
        const Tensor t = prepare.tensor(table);
        return t.slice(1, static_cast<std::int32_t>(slot), 1).view({t.ne[0]});
    };
    const auto gate_row = [&](const LoopGateWeights& gate, std::uint32_t pass) {
        return ops::LoopGateRow{prepare.tensor(gate.base), row(gate.pass, config.pass_slot(pass)),
                                row(gate.remaining, config.remaining_slot(pass))};
    };
    LoopParameters out;
    out.passes             = config.passes;
    out.cd_omega           = config.cd_omega;
    out.cd_reference_first = config.cd_reference_first;
    out.cd_rms_match       = config.cd_rms_match;
    out.visits.resize(config.visits.size());
    const std::uint32_t last_core = config.core_end - 1;
    for (std::size_t v = 0; v < config.visits.size(); ++v) {
        const LoopVisit& visit       = config.visits[v];
        LoopVisitParameters& visit_p = out.visits[v];
        visit_p.pass                 = visit.pass;
        const bool core = visit.layer >= config.core_begin && visit.layer < config.core_end;
        if (!config.looping() || visit.layer < config.core_begin || visit.layer >= config.coda_end) {
            continue;
        }
        const LoopLayerWeights& layer = weights.layers.at(visit.layer - config.core_begin);
        if (core) {
            visit_p.anchor     = visit.pass == 0 && visit.layer == config.core_begin;
            visit_p.keep_first = visit.pass == 0 && visit.layer == last_core &&
                                 config.cd_reference_first && config.passes >= 3;
            visit_p.contrast   = visit.pass + 1 == config.passes && visit.layer == last_core &&
                               config.cd_omega != 0;
            if (visit.pass == 0) { continue; }
            if (visit.layer == config.core_begin) {
                visit_p.entry = LoopEntry{prepare.tensor(weights.state_norm),
                                          prepare.tensor(weights.anchor_norm),
                                          prepare.tensor(weights.down), prepare.tensor(weights.up),
                                          gate_row(weights.state_gate, visit.pass),
                                          gate_row(weights.mix_gate, visit.pass)};
            }
            const LoopMixerWeights& mixer = layer.mixer.value();
            visit_p.mixer = LoopMixer{prepare.tensor(mixer.norm), prepare.tensor(mixer.down),
                                      prepare.tensor(mixer.up), gate_row(mixer.kappa, visit.pass),
                                      gate_row(mixer.gamma, visit.pass)};
        }
        for (std::size_t role = 0; role < kLoopLoraRoles; ++role) {
            const auto& stored = layer.lora[role];
            if (!stored) { continue; }
            LoopLora& lora = visit_p.lora[role];
            lora.down      = prepare.tensor(stored->down);
            lora.up        = prepare.tensor(stored->up);
            if (stored->up_gate.index != WeightId{}.index) {
                lora.up_gate = prepare.tensor(stored->up_gate);
            }
            lora.gate.scale = config.lora_scale;
            if (core) {
                lora.gate.pass      = row(stored->pass_gate, config.pass_slot(visit.pass));
                lora.gate.remaining = row(stored->remaining_gate, config.remaining_slot(visit.pass));
            }
            visit_p.updates = true;
        }
    }
    return out;
}

void read_ahead_projection(WeightSpans& spans, const ops::ProjectionWeights& projection) {
    std::visit(
        [&](const auto& p) {
            using Kind = std::decay_t<decltype(p)>;
            if constexpr (std::is_same_v<Kind, ops::SingleProjectionWeight>) {
                spans.add_payload(p.weight);
            } else if constexpr (std::is_same_v<Kind, ops::PairedProjectionWeights>) {
                spans.add_payload(p.first);
                spans.add_payload(p.second);
            } else {
                for (const auto& part : p.parts) { spans.add_payload(part.weight); }
            }
        },
        projection);
}

// BlockParameters::read_ahead of `layer`, which `next` follows on the same device. Nothing for a
// dense layer whose MLP is not ggml blocks: its kernels stream their rows the whole layer long, and
// the lanes take that bandwidth from them. One request without drafts on an RTX 5090:
// Qwen3.8-27B in NVFP4 90.8 tok/s without the lanes and 89.7 with them, where only the mixer's
// output fits their budget; the same model in IQ3_S blocks 111.6 and 119.4.
WeightSpans layer_read_ahead(const BlockParameters& layer, const BlockParameters* next) {
    WeightSpans spans;
    if (const auto* dense = std::get_if<DenseParameters>(&layer.ffn);
        dense != nullptr && !is_gguf(dense->gate_up.weight.qtype) &&
        !is_stq(dense->gate_up.weight.qtype)) {
        return spans;
    }
    std::visit([&](const auto& mixer) { spans.add_payload(mixer.output.weight); }, layer.mixer);
    std::visit(
        [&](const auto& ffn) {
            using Kind = std::decay_t<decltype(ffn)>;
            if constexpr (std::is_same_v<Kind, DenseParameters>) {
                spans.add_payload(ffn.gate_up.weight);
                if (ffn.up) { spans.add_payload(ffn.up->weight); }
                spans.add_payload(ffn.down.weight);
            } else if constexpr (std::is_same_v<Kind, StqMoeParameters>) {
                spans.add_payload(ffn.shared.gate_up.weight);
                if (ffn.shared.up) { spans.add_payload(ffn.shared.up->weight); }
                spans.add_payload(ffn.shared.down.weight);
            } else {
                const ops::SparseMoeWeights* moe = nullptr;
                if constexpr (std::is_same_v<Kind, ops::SparseMoeWeights>) {
                    moe = &ffn;
                } else {
                    moe = &ffn.weights;
                }
                spans.add_payload(moe->router_shared_gate);
                spans.add_payload(moe->shared_gate_up);
                spans.add_payload(moe->shared_down);
            }
        },
        layer.ffn);
    if (next != nullptr) {
        std::visit(
            [&](const auto& mixer) {
                read_ahead_projection(spans, mixer.projection);
                if constexpr (requires { mixer.control; }) {
                    read_ahead_projection(spans, mixer.control);
                }
            },
            next->mixer);
    }
    return spans;
}

} // namespace

Parameters::Parameters(const Model& source) : model(source) {
    const Prepare prepare(model);
    const auto& w        = model.weights();
    text.token_embedding    = model.token_table();
    text.output_head        = prepare.head(w.text.output_head_use, true);
    text.output_head_shares = prepare.head_shares(w.text.output_head_shares, true);
    if (text.token_embedding.qtype == QType::T2_G128_FP16 ||
        text.token_embedding.qtype == QType::T5_G128_FP16 ||
        text.token_embedding.qtype == QType::GGUF_PTQ1_0) {
        // A ternary checkpoint (PrismML's T2, T5 or PTQ1_0 rows) stores its token table rotated by
        // the same hidden-width signs as every 5120-wide input, the output head's among them; the
        // table has no Use of its own.
        if (!rotated(text.output_head.hadamard_signs) ||
            text.output_head.hadamard_signs.ne[0] != text.token_embedding.k) {
            throw std::invalid_argument("a ternary token embedding needs a rotated output head "
                                        "carrying the hidden-width signs");
        }
        text.token_embedding_signs = text.output_head.hadamard_signs;
    }
    text.final_norm      = prepare.tensor(w.text.final_norm);
    text.rank_count = w.text.stages.stages();
    text.stage_begin.clear();
    // With a loop adapter the layers below are its visits: a stage begins at its first layer's
    // first visit.
    const auto& loop_config = model.config().text.loop;
    for (std::size_t stage = 0; stage < w.text.stages.stages(); ++stage) {
        const std::uint32_t begin = w.text.stages.stage_begin(stage);
        text.stage_begin.push_back(loop_config ? loop_config->first_visit_of(begin) : begin);
    }
    text.layers.reserve(w.text.layers.size());
    for (std::size_t i = 0; i < w.text.layers.size(); ++i) {
        text.layers.push_back(with_context("text/layers/" + std::to_string(i),
                                           [&] { return prepare.block(w.text.layers[i]); }));
        text.layers.back().rank = w.text.stages.placement(static_cast<std::uint32_t>(i)).stage;
    }
    if (const auto& loop = model.config().text.loop) {
        text.loop = with_context("loop", [&] { return loop_parameters(prepare, *loop, *w.text.loop); });
        for (std::size_t r = 0; r < w.text.rank_loop.size(); ++r) {
            text.loop->rank_visits.push_back(
                with_context("loop@" + std::to_string(r + 1), [&] {
                    return loop_parameters(prepare, *loop, w.text.rank_loop[r]).visits;
                }));
        }
        // Every visit runs its stored layer's operands.
        std::vector<BlockParameters> stored = std::move(text.layers);
        text.layers.clear();
        text.layers.reserve(loop->visits.size());
        for (const LoopVisit& visit : loop->visits) { text.layers.push_back(stored.at(visit.layer)); }
    }
    if (!w.text.rank_layers.empty()) {
        text.rank_count    = w.text.rank_layers.size() + 1;
        text.tensor_shares = w.text.tensor_shares;
        text.rank_layers.resize(w.text.rank_layers.size());
        for (std::size_t r = 0; r < w.text.rank_layers.size(); ++r) {
            text.rank_layers[r].reserve(w.text.rank_layers[r].size());
            for (std::size_t i = 0; i < w.text.rank_layers[r].size(); ++i) {
                text.rank_layers[r].push_back(
                    with_context("text/layers/" + std::to_string(i) + "@" + std::to_string(r + 1),
                                 [&] { return prepare.rank_block(w.text.rank_layers[r][i]); }));
                text.rank_layers[r].back().rank = r + 1;
            }
            if (const auto& loop = model.config().text.loop) {
                std::vector<BlockParameters> stored = std::move(text.rank_layers[r]);
                text.rank_layers[r].clear();
                text.rank_layers[r].reserve(loop->visits.size());
                for (const LoopVisit& visit : loop->visits) {
                    text.rank_layers[r].push_back(stored.at(visit.layer));
                }
            }
        }
    }
    if (!text.split_execution()) {
        for (std::size_t i = 0; i < text.layers.size(); ++i) {
            text.layers[i].read_ahead = layer_read_ahead(
                text.layers[i], i + 1 < text.layers.size() ? &text.layers[i + 1] : nullptr);
        }
    }
    if (w.mtp) {
        mtp = with_context("mtp", [&] { return prepare.mtp(*w.mtp); });
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
    }
    if (w.draft) {
        draft = with_context(std::string(model.options().speculative_component()),
                             [&] { return prepare.draft(*w.draft); });
    }
    if (w.proposal) {
        proposal = ProposalParameters{prepare.head(w.proposal->head), std::nullopt,
                                      w.proposal->rows, prepare.head_shares(w.proposal->head_shares)};
        if (w.proposal->token_ids) { proposal->token_ids = prepare.tensor(*w.proposal->token_ids); }
        if (w.proposal->head_rows) {
            // The head's rows: every head the drafts project through reads them by token ID.
            const auto* rows = static_cast<const std::int32_t*>(proposal->token_ids->data);
            for (LinearParameters* head : {&proposal->head, mtp ? &mtp->output_head : nullptr,
                                           draft ? &draft->output_head : nullptr}) {
                if (head == nullptr) { continue; }
                head->weight.n           = static_cast<std::int32_t>(w.proposal->rows);
                head->weight.output_rows = rows;
            }
        }
    }
    dspine = model.dspine();
}

} // namespace ninfer::models::qwen3_5::execution
