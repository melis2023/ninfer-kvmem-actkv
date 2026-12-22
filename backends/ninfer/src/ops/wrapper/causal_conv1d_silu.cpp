// ninfer::ops - causal_conv1d wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/causal_conv1d_silu.h"

#include "ninfer/ops/gdn_gating.h"
#include "ops/launcher/causal_conv1d.h" // detail::causal_conv1d_*_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("causal_conv1d: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

void require_x_shape(const Tensor& x) {
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: x must have shape [C,T]");
    }
    if (x.ne[0] <= 0) { throw std::invalid_argument("causal_conv1d: C must be positive"); }
}

void require_snapshot_x_shape(const Tensor& x) {
    constexpr std::int32_t kMaximumBatch = 8;
    constexpr std::int32_t kMaximumWidth = 16;
    const std::int32_t width             = x.ne[1];
    const std::int32_t batch             = x.ne[2];
    if (x.ne[0] <= 0 || width <= 0 || batch <= 0 || batch > kMaximumBatch || x.ne[3] != 1 ||
        (batch > 1 && width > kMaximumWidth)) {
        throw std::invalid_argument("causal_conv1d: unsupported snapshot [C,W,B] shape");
    }
}

void require_weight_shape(const Tensor& weight, std::int32_t C) {
    if (weight.ne[0] != C || weight.ne[1] != 4 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: weight must have shape [C,4]");
    }
}

void require_state_shape(const Tensor& conv_state, std::int32_t C) {
    if (conv_state.ne[0] != C || conv_state.ne[1] != 3 || conv_state.ne[2] != 1 ||
        conv_state.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: conv_state must have shape [C,3]");
    }
}

void require_snapshot_state_shape(const Tensor& conv_states, std::int32_t C, std::int32_t width,
                                  std::int32_t batch) {
    if (conv_states.ne[0] != C || conv_states.ne[1] != 3 || conv_states.ne[2] < width * batch ||
        conv_states.ne[3] != 1) {
        throw std::invalid_argument(
            "causal_conv1d: conv_states must have shape [C,3,S] with S>=B*W");
    }
}

void require_out_shape(const Tensor& x, const Tensor& out) {
    for (int d = 0; d < 4; ++d) {
        if (out.ne[d] != x.ne[d]) {
            throw std::invalid_argument("causal_conv1d: out shape must match x");
        }
    }
}

void require_selector_shape(const Tensor& selector, std::int32_t batch, const char* label) {
    if (selector.ne[0] != batch || selector.ne[1] != 1 || selector.ne[2] != 1 ||
        selector.ne[3] != 1) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " must have shape [B]");
    }
}

std::int64_t validate_common(const Tensor& x, const Tensor& weight, const Tensor& conv_state,
                             const Tensor& out) {
    if (x.dtype != DType::BF16 || (weight.dtype != DType::BF16 && weight.dtype != DType::FP32) ||
        conv_state.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "causal_conv1d: x/conv_state/out must be BF16; weight BF16 or FP32");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(weight, "weight");
    (void)numel_allow_zero(conv_state, "conv_state");
    (void)numel_allow_zero(out, "out");

    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state, x.ne[0]);
    require_out_shape(x, out);
    return n;
}

void require_non_empty_accessible(const Tensor& x, const Tensor& weight, const Tensor& conv_state,
                                  const Tensor& out) {
    if (!x.is_contiguous() || !weight.is_contiguous() || !conv_state.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("causal_conv1d: all tensors must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || conv_state.data == nullptr ||
        out.data == nullptr) {
        throw std::invalid_argument("causal_conv1d: all tensor data pointers must be non-null");
    }
}

void require_metadata_accessible(const Tensor& metadata, const char* label) {
    if (!metadata.is_contiguous()) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label + " must be contiguous");
    }
    if (metadata.data == nullptr) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " data pointer must be non-null");
    }
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    return lhs_begin < rhs_begin + rhs.bytes() && rhs_begin < lhs_begin + lhs.bytes();
}

void require_accessible(const Tensor& tensor, const char* label) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " data pointer must be non-null");
    }
}

detail::CausalConvSplitGeometry resolve_split_geometry(const Tensor& x, const Tensor& out0,
                                                       const Tensor& out1, const Tensor& out2) {
    if (out0.dtype != DType::BF16 || out1.dtype != DType::BF16 || out2.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: split destinations must be BF16");
    }
    if (out0.ne[2] != 1 || out0.ne[3] != 1 || out1.ne[2] != 1 || out1.ne[3] != 1 ||
        out2.ne[2] != 1 || out2.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: split destinations must be rank-2");
    }
    if (out0.ne[1] != x.ne[1] || out1.ne[1] != x.ne[1] || out2.ne[1] != x.ne[1]) {
        throw std::invalid_argument("causal_conv1d: split destinations must match the x column "
                                    "count");
    }
    const detail::CausalConvSplitGeometry rows{out0.ne[0], out1.ne[0], out2.ne[0]};
    if (rows.rows0 <= 0 || rows.rows1 <= 0 || rows.rows2 <= 0 || rows.rows0 % 2 != 0 ||
        rows.rows1 % 2 != 0 || rows.rows2 % 2 != 0 ||
        static_cast<std::int64_t>(rows.rows0) + rows.rows1 + rows.rows2 != x.ne[0]) {
        throw std::invalid_argument(
            "causal_conv1d: split destinations must have positive even rows covering x");
    }
    return rows;
}

// The prefill split route reads and writes __nv_bfloat162. The requirement is stated uniformly for
// the entry rather than per route, so a caller does not have to know which route its column count
// selects.
void require_pair_aligned(const Tensor& tensor, const char* label) {
    constexpr std::uintptr_t kPairBytes = 4; // one BF16 pair
    const auto address                  = reinterpret_cast<std::uintptr_t>(tensor.data);
    if ((address & (kPairBytes - 1)) != 0) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " must be four-byte aligned");
    }
}

// The contract allows the two state arguments to be disjoint or exactly the same storage, and
// nothing in between: every route either reads a state element before publishing it from another
// thread, or declares both pointers restrict.
void require_state_alias_rule(const Tensor& conv_state_in, const Tensor& conv_state_out) {
    if (conv_state_in.data == conv_state_out.data) { return; }
    if (overlaps(conv_state_in, conv_state_out)) {
        throw std::invalid_argument("causal_conv1d: conv_state_in and conv_state_out must be "
                                    "disjoint or exactly the same storage");
    }
}

void require_packed_nonoverlap(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                               const Tensor& conv_state_out, const Tensor& out) {
    const Tensor* const written[2] = {&out, &conv_state_out};
    const Tensor* const others[3]  = {&x, &weight, &conv_state_in};
    for (const Tensor* target : written) {
        for (const Tensor* other : others) {
            // The state pair is governed by require_state_alias_rule, which admits an exact alias.
            if (target == &conv_state_out && other == &conv_state_in) { continue; }
            if (overlaps(*target, *other)) {
                throw std::invalid_argument(
                    "causal_conv1d: out and conv_state_out must not overlap x, weight, or "
                    "conv_state_in");
            }
        }
    }
    if (overlaps(out, conv_state_out)) {
        throw std::invalid_argument("causal_conv1d: out must not overlap conv_state_out");
    }
}

void require_split_nonoverlap(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                              const Tensor& conv_state_out, const Tensor& out0, const Tensor& out1,
                              const Tensor& out2) {
    const Tensor* const writes[4] = {&out0, &out1, &out2, &conv_state_out};
    const Tensor* const others[4] = {&x, &weight, &conv_state_in, &conv_state_out};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (overlaps(*writes[i], *writes[j])) {
                throw std::invalid_argument(
                    "causal_conv1d: split destinations must not overlap each other");
            }
        }
        for (const Tensor* other : others) {
            // The state pair is governed by require_state_alias_rule, which admits an exact alias.
            if (writes[i] == &conv_state_out && other == &conv_state_in) { continue; }
            if (writes[i] == other) { continue; }
            if (overlaps(*writes[i], *other)) {
                throw std::invalid_argument(
                    "causal_conv1d: split destinations must not overlap x, weight, or the state");
            }
        }
    }
}

} // namespace

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                        Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || (weight.dtype != DType::BF16 && weight.dtype != DType::FP32) ||
        conv_state_in.dtype != DType::BF16 || conv_state_out.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "causal_conv1d: x/conv_state/out must be BF16; weight BF16 or FP32");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(weight, "weight");
    (void)numel_allow_zero(conv_state_in, "conv_state_in");
    (void)numel_allow_zero(conv_state_out, "conv_state_out");
    (void)numel_allow_zero(out, "out");

    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state_in, x.ne[0]);
    require_state_shape(conv_state_out, x.ne[0]);
    require_out_shape(x, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_state_in, out);
    if (!conv_state_out.is_contiguous() || conv_state_out.data == nullptr) {
        throw std::invalid_argument(
            "causal_conv1d: conv_state_out must be contiguous and non-null");
    }
    require_state_alias_rule(conv_state_in, conv_state_out);
    require_packed_nonoverlap(x, weight, conv_state_in, conv_state_out, out);
    if (x.ne[1] == 1) {
        detail::causal_conv1d_decode_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    } else {
        detail::causal_conv1d_prefill_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    }
}

void causal_conv1d_silu_split(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                              Tensor& conv_state_out, Tensor& out0, Tensor& out1, Tensor& out2,
                              cudaStream_t stream, const GdnGatingOperands* gating) {
    if (gating != nullptr) {
        // The gates' own contract first (gdn_gating's validation), then the convolution's.
        const GdnGatingOperands& o = *gating;
        if (o.a == nullptr || o.b == nullptr || o.A_log == nullptr || o.dt_bias == nullptr ||
            o.g == nullptr || o.beta == nullptr) {
            throw std::invalid_argument("causal_conv1d: gating operands must all be given");
        }
        const bool fused =
            x.ne[1] <= detail::kCausalConvParallelMaxTokens && weight.dtype == DType::BF16 &&
            x.numel() > 0 && o.g->numel() > 0 && o.a->is_contiguous() && o.b->is_contiguous() &&
            o.g->is_contiguous() && o.beta->is_contiguous() && o.a->dtype == DType::BF16 &&
            o.b->dtype == DType::BF16 && o.g->dtype == DType::FP32 &&
            o.beta->dtype == DType::FP32 && o.A_log->dtype == DType::FP32 &&
            o.dt_bias->dtype == DType::FP32 && o.a->ne[0] == o.A_log->numel() &&
            o.a->numel() == o.g->numel() && o.b->numel() == o.g->numel() &&
            o.beta->numel() == o.g->numel() && o.dt_bias->numel() == o.A_log->numel();
        if (!fused) {
            causal_conv1d_silu_split(x, weight, conv_state_in, conv_state_out, out0, out1, out2,
                                     stream);
            gdn_gating(*o.a, *o.b, *o.A_log, *o.dt_bias, *o.g, *o.beta, stream, o.a_is_log);
            return;
        }
    }
    if (x.dtype != DType::BF16 || (weight.dtype != DType::BF16 && weight.dtype != DType::FP32) ||
        conv_state_in.dtype != DType::BF16 || conv_state_out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "causal_conv1d: x/conv_state must be BF16; weight BF16 or FP32");
    }
    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state_in, x.ne[0]);
    require_state_shape(conv_state_out, x.ne[0]);
    const detail::CausalConvSplitGeometry geometry = resolve_split_geometry(x, out0, out1, out2);

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(weight, "weight");
    (void)numel_allow_zero(conv_state_in, "conv_state_in");
    (void)numel_allow_zero(conv_state_out, "conv_state_out");
    (void)numel_allow_zero(out0, "out0");
    (void)numel_allow_zero(out1, "out1");
    (void)numel_allow_zero(out2, "out2");
    if (n == 0) { return; }

    const std::pair<const Tensor*, const char*> operands[7] = {{&x, "x"},
                                                               {&weight, "weight"},
                                                               {&conv_state_in, "conv_state_in"},
                                                               {&conv_state_out, "conv_state_out"},
                                                               {&out0, "out0"},
                                                               {&out1, "out1"},
                                                               {&out2, "out2"}};
    for (const auto& operand : operands) {
        require_accessible(*operand.first, operand.second);
        require_pair_aligned(*operand.first, operand.second);
    }
    require_state_alias_rule(conv_state_in, conv_state_out);
    require_split_nonoverlap(x, weight, conv_state_in, conv_state_out, out0, out1, out2);

    // Two routes, chosen by measurement. The small-T kernel launches one block of kChannelTile by T
    // threads, so it holds two CTAs per SM to T = 24 and one above that; even at its ceiling of 32
    // it beats the prefill pair, which is flat above it.
    if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        if (gating != nullptr) {
            const GdnGatingOperands& o = *gating;
            const detail::CausalConvGating gates{.a = static_cast<const __nv_bfloat16*>(o.a->data),
                                                 .b = static_cast<const __nv_bfloat16*>(o.b->data),
                                                 .A_log = static_cast<const float*>(o.A_log->data),
                                                 .dt_bias =
                                                     static_cast<const float*>(o.dt_bias->data),
                                                 .g        = static_cast<float*>(o.g->data),
                                                 .beta     = static_cast<float*>(o.beta->data),
                                                 .n        = o.g->numel(),
                                                 .heads    = o.a->ne[0],
                                                 .a_is_log = o.a_is_log};
            detail::causal_conv1d_smallt_split_launch(x, weight, conv_state_in, conv_state_out,
                                                      out0, out1, out2, geometry, stream, &gates);
            return;
        }
        detail::causal_conv1d_smallt_split_launch(x, weight, conv_state_in, conv_state_out, out0,
                                                  out1, out2, geometry, stream);
    } else {
        detail::causal_conv1d_prefill_split_launch(x, weight, conv_state_in, conv_state_out, out0,
                                                   out1, out2, geometry, stream);
    }
}

void causal_conv1d_silu_split_slots(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                    const Tensor& slots, Tensor& out0, Tensor& out1, Tensor& out2,
                                    cudaStream_t stream, const GdnGatingOperands* gating) {
    constexpr std::int32_t kMaximumRows = 64;
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || conv_states.dtype != DType::BF16 ||
        slots.dtype != DType::I32) {
        throw std::invalid_argument(
            "causal_conv1d: the slot form takes BF16 x, weight and states and I32 slots");
    }
    require_x_shape(x);
    const std::int32_t rows = x.ne[1];
    if (rows <= 0 || rows > kMaximumRows) {
        throw std::invalid_argument("causal_conv1d: the slot form takes 1 to 64 sequences");
    }
    require_weight_shape(weight, x.ne[0]);
    if (conv_states.ne[0] != x.ne[0] || conv_states.ne[1] != 3 || conv_states.ne[2] <= 0 ||
        conv_states.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: conv_states must have shape [C,3,Slots]");
    }
    require_selector_shape(slots, rows, "slots");
    const detail::CausalConvSplitGeometry geometry = resolve_split_geometry(x, out0, out1, out2);
    const std::pair<const Tensor*, const char*> operands[7] = {
        {&x, "x"},       {&weight, "weight"}, {&conv_states, "conv_states"}, {&slots, "slots"},
        {&out0, "out0"}, {&out1, "out1"},     {&out2, "out2"}};
    for (const auto& operand : operands) {
        require_accessible(*operand.first, operand.second);
        require_pair_aligned(*operand.first, operand.second);
    }
    require_split_nonoverlap(x, weight, conv_states, conv_states, out0, out1, out2);
    if (overlaps(slots, out0) || overlaps(slots, out1) || overlaps(slots, out2) ||
        overlaps(slots, conv_states)) {
        throw std::invalid_argument("causal_conv1d: slots must not overlap a written operand");
    }
    if (gating == nullptr) {
        detail::causal_conv1d_smallt_split_slots_launch(x, weight, conv_states, slots, out0, out1,
                                                        out2, geometry, stream);
        return;
    }
    const GdnGatingOperands& o = *gating;
    if (o.a == nullptr || o.b == nullptr || o.A_log == nullptr || o.dt_bias == nullptr ||
        o.g == nullptr || o.beta == nullptr) {
        throw std::invalid_argument("causal_conv1d: gating operands must all be given");
    }
    const std::int64_t heads = o.A_log->numel();
    const bool shaped =
        heads > 0 && o.a->is_contiguous() && o.b->is_contiguous() && o.g->is_contiguous() &&
        o.beta->is_contiguous() && o.a->dtype == DType::BF16 && o.b->dtype == DType::BF16 &&
        o.g->dtype == DType::FP32 && o.beta->dtype == DType::FP32 &&
        o.A_log->dtype == DType::FP32 && o.dt_bias->dtype == DType::FP32 && o.a->ne[0] == heads &&
        o.dt_bias->numel() == heads && o.a->numel() == heads * rows &&
        o.b->numel() == heads * rows && o.g->numel() == heads * rows &&
        o.beta->numel() == heads * rows;
    if (!shaped) {
        throw std::invalid_argument(
            "causal_conv1d: the slot form's gates are BF16 a and b and FP32 g and beta [heads,B]");
    }
    const detail::CausalConvGating gates{.a        = static_cast<const __nv_bfloat16*>(o.a->data),
                                         .b        = static_cast<const __nv_bfloat16*>(o.b->data),
                                         .A_log    = static_cast<const float*>(o.A_log->data),
                                         .dt_bias  = static_cast<const float*>(o.dt_bias->data),
                                         .g        = static_cast<float*>(o.g->data),
                                         .beta     = static_cast<float*>(o.beta->data),
                                         .n        = o.g->numel(),
                                         .heads    = static_cast<std::int32_t>(heads),
                                         .a_is_log = o.a_is_log};
    detail::causal_conv1d_smallt_split_slots_launch(x, weight, conv_states, slots, out0, out1, out2,
                                                    geometry, stream, &gates);
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, Tensor& conv_state, Tensor& out,
                        cudaStream_t stream) {
    const std::int64_t n = validate_common(x, weight, conv_state, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_state, out);
    require_packed_nonoverlap(x, weight, conv_state, conv_state, out);
    if (x.ne[1] == 1) {
        detail::causal_conv1d_decode_launch(x, weight, conv_state, conv_state, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_launch(x, weight, conv_state, conv_state, out, stream);
    } else {
        detail::causal_conv1d_prefill_launch(x, weight, conv_state, conv_state, out, stream);
    }
}

void causal_conv1d_silu_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                 const Tensor& valid_columns, const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, Tensor& out,
                                 cudaStream_t stream) {
    const bool masked = valid_columns.data != nullptr;
    if (x.dtype != DType::BF16 || (weight.dtype != DType::BF16 && weight.dtype != DType::FP32) ||
        conv_states.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "causal_conv1d: x/conv_states/out must be BF16; weight BF16 or FP32");
    }
    if (initial_state_slots.dtype != DType::I32 || snapshot_base_slots.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument("causal_conv1d: snapshot selectors must be I32");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(weight, "weight");
    (void)numel_allow_zero(conv_states, "conv_states");
    if (masked) { (void)numel_allow_zero(valid_columns, "valid_columns"); }
    (void)numel_allow_zero(initial_state_slots, "initial_state_slots");
    (void)numel_allow_zero(snapshot_base_slots, "snapshot_base_slots");
    (void)numel_allow_zero(out, "out");

    require_snapshot_x_shape(x);
    const std::int32_t batch = x.ne[2];
    require_weight_shape(weight, x.ne[0]);
    require_snapshot_state_shape(conv_states, x.ne[0], x.ne[1], batch);
    if (masked) { require_selector_shape(valid_columns, batch, "valid_columns"); }
    require_selector_shape(initial_state_slots, batch, "initial_state_slots");
    require_selector_shape(snapshot_base_slots, batch, "snapshot_base_slots");
    require_out_shape(x, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_states, out);
    if (masked) { require_metadata_accessible(valid_columns, "valid_columns"); }
    require_metadata_accessible(initial_state_slots, "initial_state_slots");
    require_metadata_accessible(snapshot_base_slots, "snapshot_base_slots");
    detail::causal_conv1d_snapshot_launch(x, weight, conv_states, valid_columns,
                                          initial_state_slots, snapshot_base_slots, out, stream);
}

} // namespace ninfer::ops
