#include "core/weight.h"
#include "ninfer/ops/sparse_moe.h"
#include "ninfer/expert_limits.h"
#include "ninfer/ops/sparse_moe_read_ahead.h"

#include "core/nvtx.h"
#include "core/qtype.h"
#include "ops/common/device_tier.h"
#include "ops/sparse_moe/laboratory.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHidden         = 2048;
constexpr std::int32_t kExperts        = 256;
constexpr std::int32_t kRouterRows     = kExperts + 1;
constexpr std::int32_t kExpertRows     = 1024;
constexpr std::int32_t kIntermediate   = 512;
constexpr std::int32_t kRoutedGateRows = kExperts * kExpertRows;
constexpr std::int32_t kRoutedDownRows = kExperts * kHidden;
constexpr std::int32_t kSharedGateRows = 2 * kIntermediate;

struct AddressRange {
    std::uintptr_t begin = 0;
    std::uintptr_t end   = 0;
    std::string name;
};

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

AddressRange address_range(const void* pointer, std::size_t bytes, std::string name) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument("sparse_moe: " + name + " storage must be non-empty");
    }
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("sparse_moe: " + name + " address range overflows");
    }
    return {begin, begin + bytes, std::move(name)};
}

void require_disjoint(const std::vector<AddressRange>& ranges) {
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        for (std::size_t j = i + 1; j < ranges.size(); ++j) {
            if (ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end) {
                throw std::invalid_argument("sparse_moe: " + ranges[i].name + " overlaps " +
                                            ranges[j].name);
            }
        }
    }
}

std::int32_t require_tensor(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != kHidden || tensor.ne[1] < 1 ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr || !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid ") + name);
    }
    return tensor.ne[1];
}

void require_matrix_metadata(const Weight& weight, std::int32_t n, std::int32_t k,
                             const char* name) {
    if (weight.ndim != 2 || weight.n != n || weight.k != k || weight.shape[0] != n ||
        weight.shape[1] != k || weight.shape[2] != 1 || weight.shape[3] != 1 ||
        weight.padded_shape[0] != n || weight.padded_shape[1] != k || weight.padded_shape[2] != 1 ||
        weight.padded_shape[3] != 1) {
        throw std::invalid_argument(std::string("sparse_moe: invalid shape for ") + name);
    }
}

void require_router(const Weight& weight, std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, kRouterRows, kHidden, "router_shared_gate");
    const std::size_t bytes = static_cast<std::size_t>(kRouterRows) * kHidden * 2;
    if (weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.payload_bytes < bytes || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(
            "sparse_moe: router_shared_gate must be aligned contiguous BF16");
    }
    ranges.push_back(address_range(weight.qdata, bytes, "router_shared_gate"));
}

struct QuantGeometry {
    std::int32_t group_size;
    std::size_t code_bytes_per_group;
    std::size_t high_bytes_per_group;
};

QuantGeometry quant_geometry(QType qtype) {
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return {64, 32, 0};
    case QType::Q5_G64_FP16:
        return {64, 32, 8};
    case QType::Q6_G64_FP16:
        return {64, 32, 16};
    case QType::Q8_G32_FP16:
        return {32, 32, 0};
    default:
        throw std::invalid_argument("sparse_moe: unsupported quantized weight format");
    }
}

void require_quantized(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                       std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    const QuantGeometry geometry       = quant_geometry(weight.qtype);
    const std::size_t groups           = static_cast<std::size_t>(n) * k / geometry.group_size;
    const std::size_t code_bytes       = groups * geometry.code_bytes_per_group;
    const std::size_t high_bytes       = groups * geometry.high_bytes_per_group;
    const std::size_t scale_bytes      = groups * 2;
    const std::size_t required_payload = code_bytes + high_bytes + scale_bytes;
    if (weight.layout != QuantLayout::RowSplit || weight.scale_dtype != DType::FP16 ||
        weight.group_size != static_cast<std::uint32_t>(geometry.group_size) ||
        weight.group != geometry.group_size || weight.qdata == nullptr ||
        weight.scales == nullptr || weight.payload_bytes < required_payload ||
        weight.high_plane_bytes < high_bytes || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid row-split ") + name);
    }
    if ((high_bytes == 0 && weight.qhigh != nullptr) ||
        (high_bytes != 0 && (weight.qhigh == nullptr || !aligned_to(weight.qhigh, 16)))) {
        throw std::invalid_argument(std::string("sparse_moe: invalid high plane for ") + name);
    }
    ranges.push_back(address_range(weight.qdata, code_bytes, std::string(name) + " code"));
    if (high_bytes != 0) {
        ranges.push_back(address_range(weight.qhigh, high_bytes, std::string(name) + " high"));
    }
    ranges.push_back(address_range(weight.scales, scale_bytes, std::string(name) + " scales"));
}

// The NVFP4 profile is all four expert matrices together: the gate/up epilogue emits the
// encoded intermediate `down` consumes, so the two cannot be mixed with a groupwise codec.
bool nvfp4_profile(const SparseMoeWeights& weights) {
    return weights.routed_gate_up.qtype == QType::NVFP4 &&
           weights.routed_down.qtype == QType::NVFP4 &&
           weights.shared_gate_up.qtype == QType::NVFP4 &&
           weights.shared_down.qtype == QType::NVFP4;
}

void require_nvfp4(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                   std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    // Every expert matrix was quantised on its own, so each of these planes is a stack.
    const detail::Nvfp4WeightGeometry geometry =
        detail::validate_nvfp4_weight(weight, (std::string("sparse_moe ") + name).c_str(), true);
    ranges.push_back(
        address_range(weight.qdata, geometry.code_plane_bytes, std::string(name) + " code"));
    ranges.push_back(
        address_range(weight.scales, geometry.scale_plane_bytes, std::string(name) + " scales"));
}

// The groupwise profile of the routed banks, which a share validates for its own experts too.
void require_groupwise_formats(const SparseMoeWeights& weights, bool shared) {
    if (weights.routed_gate_up.qtype != QType::Q4_G64_FP16 &&
        weights.routed_gate_up.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: routed_gate_up must be Q4 or Q8");
    }
    if (weights.routed_down.qtype != QType::Q5_G64_FP16 &&
        weights.routed_down.qtype != QType::Q6_G64_FP16 &&
        weights.routed_down.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: routed_down must be Q5, Q6, or Q8");
    }
    if (shared && (weights.shared_gate_up.qtype != QType::Q8_G32_FP16 ||
                   weights.shared_down.qtype != QType::Q8_G32_FP16)) {
        throw std::invalid_argument("sparse_moe: shared weights must be Q8");
    }
}

void validate_weights(const SparseMoeWeights& weights, std::vector<AddressRange>& ranges) {
    require_router(weights.router_shared_gate, ranges);
    if (nvfp4_profile(weights)) {
        require_nvfp4(weights.routed_gate_up, kRoutedGateRows, kHidden, "routed_gate_up", ranges);
        require_nvfp4(weights.routed_down, kRoutedDownRows, kIntermediate, "routed_down", ranges);
        require_nvfp4(weights.shared_gate_up, kSharedGateRows, kHidden, "shared_gate_up", ranges);
        require_nvfp4(weights.shared_down, kHidden, kIntermediate, "shared_down", ranges);
        // The prefill route encodes the hidden state once and both gate/up GEMMs read that one
        // plane, each dividing by its own bank's activation divisor. Two different divisors would
        // scale the shared expert's whole contribution by their ratio, silently.
        if (weights.routed_gate_up.input_scale_divisor !=
            weights.shared_gate_up.input_scale_divisor) {
            throw std::invalid_argument(
                "sparse_moe: routed and shared experts must share one activation divisor");
        }
        return;
    }
    if (weights.routed_gate_up.qtype == QType::NVFP4 || weights.routed_down.qtype == QType::NVFP4 ||
        weights.shared_gate_up.qtype == QType::NVFP4 || weights.shared_down.qtype == QType::NVFP4) {
        throw std::invalid_argument("sparse_moe: NVFP4 requires all four expert matrices");
    }
    require_groupwise_formats(weights, true);
    require_quantized(weights.routed_gate_up, kRoutedGateRows, kHidden, "routed_gate_up", ranges);
    require_quantized(weights.routed_down, kRoutedDownRows, kIntermediate, "routed_down", ranges);
    require_quantized(weights.shared_gate_up, kSharedGateRows, kHidden, "shared_gate_up", ranges);
    require_quantized(weights.shared_down, kHidden, kIntermediate, "shared_down", ranges);
}

// A share's banks: its experts' rows of the two routed banks, and the shared expert where it is.
void validate_share_weights(const SparseMoeWeights& weights, const SparseMoeShare& share,
                            std::vector<AddressRange>& ranges) {
    if (share.expert_count < 1 || share.expert_begin < 0 ||
        share.expert_begin > kExperts - share.expert_count) {
        throw std::invalid_argument("sparse_moe share: experts lie outside [0, 256)");
    }
    // A divided expert keeps half its intermediate columns: the down kernels walk whole passes of
    // four 64-column (eight 32-column) groups, which 256 columns still fill.
    if (share.intermediate != kIntermediate && share.intermediate != kIntermediate / 2) {
        throw std::invalid_argument("sparse_moe share: an expert keeps 512 or 256 columns");
    }
    require_router(weights.router_shared_gate, ranges);
    if (weights.routed_gate_up.qtype == QType::NVFP4 || weights.routed_down.qtype == QType::NVFP4) {
        throw std::invalid_argument("sparse_moe share: NVFP4 expert banks have no share");
    }
    require_groupwise_formats(weights, share.shared_expert);
    require_quantized(weights.routed_gate_up, share.expert_count * 2 * share.intermediate,
                      kHidden, "routed_gate_up", ranges);
    require_quantized(weights.routed_down, share.expert_count * kHidden, share.intermediate,
                      "routed_down", ranges);
    if (share.shared_expert) {
        require_quantized(weights.shared_gate_up, 2 * share.intermediate, kHidden,
                          "shared_gate_up", ranges);
        require_quantized(weights.shared_down, kHidden, share.intermediate, "shared_down",
                          ranges);
    }
}

} // namespace

namespace {

// The capacity of every route [min_tokens, max_tokens] reaches when prefill starts at
// `prefill_first`.
std::size_t workspace_capacity(QType routed_gate_up, QType routed_down, std::int32_t min_tokens,
                               std::int32_t max_tokens, std::int32_t prefill_first, int top) {
    if (top < 1 || top > kMaxExpertsPerToken) { throw std::invalid_argument("invalid SparseMoe route count"); }
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("sparse_moe workspace: invalid token interval");
    }
    (void)detail::resolve_sparse_moe_decode_plan(routed_gate_up, routed_down);

    const bool nvfp4_profile = routed_gate_up == QType::NVFP4 && routed_down == QType::NVFP4;

    std::size_t required = 0;
    if (min_tokens == 1 && top == 8) { required = detail::sparse_moe_decode_workspace_bytes(); }

    const std::int32_t small_first = std::max(min_tokens, top == 8 ? detail::kSparseMoeSmallTMin : 1);
    const std::int32_t small_last =
        std::min({max_tokens, detail::kSparseMoeSmallTMax, prefill_first - 1});
    if (small_first <= small_last) {
        required = std::max(required, detail::sparse_moe_small_t_workspace_bytes(small_last, top));
    }

    const std::int32_t prefill_interval_first = std::max(min_tokens, prefill_first);
    if (prefill_interval_first <= max_tokens) {
        // The prefill workspace query has a floor of its own, and the plan allocates to it, so an
        // interval whose top is below that floor still has to promise what execution will take.
        required =
            std::max(required, detail::sparse_moe_prefill_workspace_bytes(
                                   std::max(max_tokens, detail::kSparseMoePrefillWorkspaceMin),
                                   nvfp4_profile, top));
    }
    return required;
}

} // namespace

std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up, QType routed_down,
                                                std::int32_t min_tokens, std::int32_t max_tokens, int top) {
    return workspace_capacity(routed_gate_up, routed_down, min_tokens, max_tokens,
                              detail::sparse_moe_prefill_min_tokens(routed_gate_up, routed_down), top);
}

std::size_t sparse_moe_share_workspace_capacity_bytes(QType routed_gate_up, QType routed_down,
                                                      std::int32_t min_tokens,
                                                      std::int32_t max_tokens, int top) {
    return workspace_capacity(
        routed_gate_up, routed_down, min_tokens, max_tokens,
        detail::sparse_moe_prefill_builtin_min_tokens(routed_gate_up, routed_down), top);
}

std::size_t detail::sparse_moe_candidate_workspace_bytes(QType gate, QType down,
                                                         std::int32_t tokens,
                                                         SparseMoeCandidate candidate) {
    if (!sparse_moe_candidate_supports_tokens(candidate, tokens)) {
        throw std::invalid_argument("sparse_moe: candidate does not support token extent");
    }
    switch (candidate) {
    case SparseMoeCandidate::Automatic:
        return sparse_moe_workspace_capacity_bytes(gate, down, tokens, tokens);
    case SparseMoeCandidate::Decode:
        return resolve_sparse_moe_decode_plan(gate, down).workspace_bytes;
    case SparseMoeCandidate::SmallT:
        return resolve_sparse_moe_small_t_plan(tokens, gate, down).workspace_bytes;
    case SparseMoeCandidate::Prefill:
    case SparseMoeCandidate::PrefillNarrow:
    case SparseMoeCandidate::PrefillWide:
        return resolve_sparse_moe_prefill_plan(tokens, gate, down, candidate).workspace_bytes;
    }
    throw std::invalid_argument("sparse_moe: invalid candidate");
}

// Selects the route for `tokens` and runs it. `share` names a device's experts and its partial;
// the whole Op's default adds to `destination`.
static void sparse_moe_run(const Tensor& x, const SparseMoeWeights& weights, Tensor& destination,
                           const SparseMoeHints& hints, detail::SparseMoeCandidate candidate,
                           WorkspaceArena& workspace, cudaStream_t stream,
                           std::vector<AddressRange>& ranges,
                           const detail::SparseMoeShareArgs& share) {
    const std::int32_t tokens = x.ne[1];
    using Candidate = detail::SparseMoeCandidate;
    const bool automatic = candidate == Candidate::Automatic;
    if (!detail::sparse_moe_candidate_supports_tokens(candidate, tokens)) {
        throw std::invalid_argument("sparse_moe: candidate does not support token extent");
    }
    const int top = weights.top;
    if (top < 1 || top > kMaxExpertsPerToken) { throw std::invalid_argument("invalid SparseMoe route count"); }
    const bool use_small_t = (tokens == 1 && top != 8) || candidate == Candidate::SmallT ||
                             (automatic && detail::sparse_moe_uses_small_t(tokens));
    const bool use_prefill = candidate == Candidate::Prefill ||
                             candidate == Candidate::PrefillNarrow ||
                             candidate == Candidate::PrefillWide ||
                             (automatic && detail::sparse_moe_uses_prefill(
                                 tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype));
    // The NVFP4 prefill route is W4A4 on the Blackwell FP4 tensor cores. Decode and the small-token
    // route are CUDA-core dot products and run on every card; a prefill-sized call has no route on
    // a card that does not run the 120a code.
    if (use_prefill && nvfp4_profile(weights) && !current_device_blackwell()) {
        throw std::invalid_argument(
            "sparse_moe: NVFP4 expert banks prefill only on a card running sm_120a code");
    }
    nvtx::ScopedRange moe_range(use_prefill   ? nvtx::Name::SparseMoePrefill
                                : use_small_t ? nvtx::Name::SparseMoeSmallT
                                              : nvtx::Name::SparseMoeDecode,
                                nvtx::Category::Moe, static_cast<std::uint64_t>(tokens));
    std::size_t required = 0;
    if (use_prefill) {
        required = detail::resolve_sparse_moe_prefill_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype, candidate, top)
                       .workspace_bytes;
    } else if (use_small_t) {
        required = detail::resolve_sparse_moe_small_t_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype, top)
                       .workspace_bytes;
    } else {
        required = detail::resolve_sparse_moe_decode_plan(weights.routed_gate_up.qtype,
                                                          weights.routed_down.qtype)
                       .workspace_bytes;
    }
    if (workspace.base() == nullptr || workspace.capacity() < required ||
        workspace.used() > workspace.capacity() - required) {
        throw std::invalid_argument("sparse_moe: insufficient workspace capacity");
    }
    ranges.push_back(address_range(workspace.base(), workspace.capacity(), "workspace"));
    require_disjoint(ranges);

    auto scope = workspace.scope();
    if (use_prefill) {
        const detail::SparseMoePrefillPlan plan = detail::resolve_sparse_moe_prefill_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype, candidate, top);
        const detail::SparseMoePrefillWorkspace views =
            detail::allocate_sparse_moe_prefill_workspace(workspace, plan.slice_tokens, plan.nvfp4, top);
        detail::sparse_moe_prefill_launch(x, weights, destination, plan, views, stream, share);
        return;
    }
    if (use_small_t) {
        const detail::SparseMoeSmallTPlan plan = detail::resolve_sparse_moe_small_t_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype, top);
        const detail::SparseMoeSmallTWorkspace views =
            detail::allocate_sparse_moe_small_t_workspace(workspace, tokens, top);
        detail::sparse_moe_small_t_launch(x, weights, destination, plan, views, stream, share);
        return;
    }

    const detail::SparseMoeDecodePlan plan = detail::resolve_sparse_moe_decode_plan(
        weights.routed_gate_up.qtype, weights.routed_down.qtype, hints);
    const detail::SparseMoeDecodeWorkspace views =
        detail::allocate_sparse_moe_decode_workspace(workspace);
    for (std::int32_t token = 0; token < tokens; ++token) {
        const Tensor x_column     = x.slice(1, token, 1);
        Tensor destination_column =
            share.partial == nullptr ? destination.slice(1, token, 1) : Tensor{};
        detail::SparseMoeShareArgs column = share;
        if (share.partial != nullptr) {
            column.partial = share.partial + std::int64_t(token) * kHidden;
        }
        detail::sparse_moe_decode_launch(x_column, weights, destination_column, plan, views, stream,
                                         column);
    }
}

static void sparse_moe_impl(const Tensor& x, const SparseMoeWeights& weights,
                            SparseMoeEpilogue epilogue, Tensor& destination,
                            const SparseMoeHints& hints, detail::SparseMoeCandidate candidate,
                            WorkspaceArena& workspace, cudaStream_t stream) {
    if (epilogue != SparseMoeEpilogue::AddResidual) {
        throw std::invalid_argument("sparse_moe: unsupported epilogue");
    }
    const std::int32_t tokens = require_tensor(x, "x");
    if (require_tensor(destination, "destination") != tokens) {
        throw std::invalid_argument("sparse_moe: x and destination token counts must match");
    }

    std::vector<AddressRange> ranges;
    ranges.reserve(16);
    ranges.push_back(address_range(x.data, x.bytes(), "x"));
    ranges.push_back(address_range(destination.data, destination.bytes(), "destination"));
    validate_weights(weights, ranges);
    sparse_moe_run(x, weights, destination, hints, candidate, workspace, stream, ranges, {});
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream) {
    sparse_moe_impl(x, weights, epilogue, destination, {}, detail::SparseMoeCandidate::Automatic,
                    workspace, stream);
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, const SparseMoeHints& hints, WorkspaceArena& workspace,
                cudaStream_t stream) {
    sparse_moe_impl(x, weights, epilogue, destination, hints, detail::SparseMoeCandidate::Automatic,
                    workspace, stream);
}

void sparse_moe_router_scores(const Tensor& x, const SparseMoeWeights& weights, float* scores,
                              cudaStream_t stream) {
    if (require_tensor(x, "x") != 1 || scores == nullptr) {
        throw std::invalid_argument("sparse_moe_router_scores: one column and a scores buffer");
    }
    std::vector<AddressRange> ranges;
    require_router(weights.router_shared_gate, ranges);
    detail::sparse_moe_router_scores_launch(x, weights.router_shared_gate, scores, stream);
}

ExpertPrefetch sparse_moe_expert_spans(const SparseMoeWeights& weights) {
    std::vector<AddressRange> ranges;
    validate_weights(weights, ranges);
    ExpertPrefetch spans;
    spans.experts   = kExperts;
    const auto add = [&](const void* base, std::size_t plane_bytes) {
        if (base == nullptr || plane_bytes == 0) { return; }
        const int j      = spans.projections++;
        spans.bases[j]   = base;
        spans.strides[j] = static_cast<std::int64_t>(plane_bytes / kExperts);
        spans.bytes[j]   = spans.strides[j];
    };
    const auto bank = [&](const Weight& w, std::int32_t rows, std::int32_t k, const char* name) {
        if (w.qtype == QType::NVFP4) {
            const detail::Nvfp4WeightGeometry g = detail::validate_nvfp4_weight(w, name, true);
            add(w.qdata, g.code_plane_bytes);
            add(w.scales, g.scale_plane_bytes);
            return;
        }
        const QuantGeometry g    = quant_geometry(w.qtype);
        const std::size_t groups = static_cast<std::size_t>(rows) * k / g.group_size;
        add(w.qdata, groups * g.code_bytes_per_group);
        add(w.qhigh, groups * g.high_bytes_per_group);
        add(w.scales, groups * 2);
    };
    bank(weights.routed_gate_up, kRoutedGateRows, kHidden, "sparse_moe routed_gate_up");
    bank(weights.routed_down, kRoutedDownRows, kIntermediate, "sparse_moe routed_down");
    return spans;
}

void sparse_moe_share(const Tensor& x, const SparseMoeWeights& weights, const SparseMoeShare& share,
                      Tensor& partial, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = require_tensor(x, "x");
    if (partial.dtype != DType::FP32 || partial.ne[0] != kHidden || partial.ne[1] != tokens ||
        partial.ne[2] != 1 || partial.ne[3] != 1 || !partial.is_contiguous() ||
        !aligned_to(partial.data, 16)) {
        throw std::invalid_argument("sparse_moe share: partial must be contiguous FP32 [2048,T]");
    }
    std::vector<AddressRange> ranges;
    ranges.reserve(16);
    ranges.push_back(address_range(x.data, x.bytes(), "x"));
    ranges.push_back(address_range(partial.data, partial.bytes(), "partial"));
    validate_share_weights(weights, share, ranges);
    // Every device routes its own copy of the tokens, and the shares add up to the Op only when
    // they select the same experts. The route that computes the scores therefore follows the
    // codec's built-in frontier, never a device profile, which may differ between the cards.
    using Candidate         = detail::SparseMoeCandidate;
    const auto prefill_from = detail::sparse_moe_prefill_builtin_min_tokens(
        weights.routed_gate_up.qtype, weights.routed_down.qtype);
    const Candidate candidate = tokens >= prefill_from                    ? Candidate::Prefill
                                : detail::sparse_moe_uses_small_t(tokens) ? Candidate::SmallT
                                                                          : Candidate::Decode;
    Tensor none;
    sparse_moe_run(x, weights, none, {}, candidate, workspace, stream, ranges,
                   {share.expert_begin, share.expert_count, share.shared_expert,
                    static_cast<float*>(partial.data), share.intermediate});
}

void detail::sparse_moe_candidate(const Tensor& x, const SparseMoeWeights& weights,
                                 SparseMoeEpilogue epilogue, Tensor& destination,
                                 SparseMoeCandidate candidate, WorkspaceArena& workspace,
                                 cudaStream_t stream) {
    sparse_moe_impl(x, weights, epilogue, destination, {}, candidate, workspace, stream);
}

} // namespace ninfer::ops
