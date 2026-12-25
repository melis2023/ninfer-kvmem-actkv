#include "ninfer/ops/candidate_selector.h"

#include "core/qtype.h"
#include "ops/candidate_selector/bf16/candidate_selector_path_plan.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kCandidates = 16;
constexpr std::int32_t kRank       = 256;

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::int32_t d0, std::int32_t d1,
                    std::int32_t d2, std::int32_t d3, const char* label) {
    if (tensor.dtype != dtype || tensor.ne[0] != d0 || tensor.ne[1] != d1 || tensor.ne[2] != d2 ||
        tensor.ne[3] != d3 || !tensor.is_contiguous() || !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("candidate_selector_path: invalid ") + label);
    }
}

struct Range {
    const void* pointer;
    std::size_t bytes;
    const char* label;
};

bool overlaps(const Range& lhs, const Range& rhs) {
    const std::uintptr_t lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.pointer);
    const std::uintptr_t rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.pointer);
    if (lhs.bytes > std::numeric_limits<std::uintptr_t>::max() - lhs_begin ||
        rhs.bytes > std::numeric_limits<std::uintptr_t>::max() - rhs_begin) {
        throw std::overflow_error("candidate_selector_path: operand range overflows");
    }
    return lhs_begin < rhs_begin + rhs.bytes && rhs_begin < lhs_begin + lhs.bytes;
}

void require_nonoverlap(const Tensor& candidate_ids, const Tensor& unary_scores,
                        const Tensor& projected_hidden, const Tensor& anchors,
                        const detail::SelectorCodebooks& codebooks,
                        const Tensor& base_positions, const SamplingConfig* configs,
                        const Tensor& drafts, const Tensor& proposal_q) {
    std::vector<Range> ranges{
        {candidate_ids.data, candidate_ids.bytes(), "candidate_ids"},
        {unary_scores.data, unary_scores.bytes(), "unary_scores"},
        {projected_hidden.data, projected_hidden.bytes(), "projected_hidden"},
        {anchors.data, anchors.bytes(), "anchors"},
        {codebooks.predecessor, codebooks.bytes, "predecessor_codebook"},
        {codebooks.successor, codebooks.bytes, "successor_codebook"},
        {base_positions.data, base_positions.bytes(), "base_positions"},
        {configs, static_cast<std::size_t>(candidate_ids.ne[2]) * sizeof(SamplingConfig),
         "configs"},
        {drafts.data, drafts.bytes(), "drafts"},
        {proposal_q.data, proposal_q.bytes(), "proposal_q"},
    };
    if (codebooks.predecessor_short != nullptr) {
        ranges.push_back(
            {codebooks.predecessor_short, codebooks.shortlist_bytes, "predecessor_shortlist"});
        ranges.push_back(
            {codebooks.successor_short, codebooks.shortlist_bytes, "successor_shortlist"});
        ranges.push_back(
            {codebooks.token_to_row, codebooks.token_to_row_bytes, "shortlist_token_to_row"});
    }
    for (std::size_t first = 0; first < ranges.size(); ++first) {
        for (std::size_t second = first + 1; second < ranges.size(); ++second) {
            if (overlaps(ranges[first], ranges[second])) {
                throw std::invalid_argument(std::string("candidate_selector_path: ") +
                                            ranges[first].label + " overlaps " +
                                            ranges[second].label);
            }
        }
    }
}

} // namespace

std::size_t candidate_selector_path_workspace_capacity_bytes(int min_steps, int max_steps,
                                                             int min_batch, int max_batch) {
    if (min_steps < 1 || max_steps > 15 || max_steps < min_steps || min_batch < 1 ||
        max_batch > 8 || max_batch < min_batch)
        throw std::invalid_argument("selector workspace: invalid K/B interval");
    WorkspaceLayoutBuilder layout;
    for (int k = min_steps; k <= max_steps; ++k)
        for (int b = min_batch; b <= max_batch; ++b) {
            auto scope = layout.scope();
            (void)detail::allocate_selector_workspace(
                layout, detail::candidate_selector_path_route(k, b), k, b);
        }
    return layout.peak_bytes();
}

namespace {

void select_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                 const Tensor& projected_hidden, const Tensor& anchors,
                 const detail::SelectorCodebooks& codebooks, const Tensor& base_positions,
                 const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                 Tensor* confidence, float edge_softcap, bool coupled,
                 WorkspaceArena& workspace, cudaStream_t stream, const Tensor* edges = nullptr) {
    if (!(edge_softcap >= 0.0F) || !std::isfinite(edge_softcap)) {
        throw std::invalid_argument("candidate_selector_path: edge_softcap must be finite and "
                                    "nonnegative");
    }
    const std::int32_t batch_size = candidate_ids.ne[2];
    const std::int32_t kSteps     = candidate_ids.ne[1];
    if (kSteps < 1 || kSteps > 15)
        throw std::invalid_argument("candidate_selector_path: K must be in [1,15]");
    if (batch_size < 1 || batch_size > 8) {
        throw std::invalid_argument("candidate_selector_path: B must be in [1,8]");
    }
    require_tensor(candidate_ids, DType::I32, kCandidates, kSteps, batch_size, 1, "candidate_ids");
    require_tensor(unary_scores, DType::FP32, kCandidates, kSteps, batch_size, 1, "unary_scores");
    require_tensor(projected_hidden, DType::BF16, kRank, kSteps, batch_size, 1, "projected_hidden");
    require_tensor(anchors, DType::I32, batch_size, 1, 1, 1, "anchors");
    require_tensor(base_positions, DType::I32, batch_size, 1, 1, 1, "base_positions");
    if (edges) { require_tensor(*edges, DType::FP32, 16, 16, kSteps, batch_size, "edges"); }
    require_tensor(drafts, DType::I32, kSteps, batch_size, 1, 1, "drafts");
    require_tensor(proposal_q, DType::FP32, kCandidates, kSteps, batch_size, 1, "proposal_q");
    if (!aligned_to(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("candidate_selector_path: invalid configs");
    }
    require_nonoverlap(candidate_ids, unary_scores, projected_hidden, anchors, codebooks,
                       base_positions, configs, drafts, proposal_q);
    if (confidence != nullptr) {
        require_tensor(*confidence, DType::FP32, kSteps, batch_size, 1, 1, "confidence");
        const Range out{confidence->data, confidence->bytes(), "confidence"};
        for (const Tensor* other : {&candidate_ids, &unary_scores, &projected_hidden, &anchors,
                                    &base_positions, static_cast<const Tensor*>(&drafts),
                                    static_cast<const Tensor*>(&proposal_q)}) {
            if (overlaps(out, Range{other->data, other->bytes(), "operand"})) {
                throw std::invalid_argument("candidate_selector_path: confidence overlaps an operand");
            }
        }
    }

    detail::candidate_selector_path_dispatch(
        candidate_ids, unary_scores, projected_hidden, anchors, codebooks, base_positions, configs,
        drafts, proposal_q, confidence != nullptr ? static_cast<float*>(confidence->data) : nullptr,
        edge_softcap, coupled, workspace, stream, edges);
}

void require_codebook(const Weight& codebook, const char* label) {
    const bool q4                 = codebook.qtype == QType::GGUF_Q4_0;
    const bool q8                 = codebook.qtype == QType::GGUF_Q8_0;
    const std::uint64_t row_bytes = kRank / 32 * (q4 ? 18 : 34);
    if ((!q4 && !q8) || codebook.n < kCandidates || codebook.k != kRank ||
        codebook.qdata == nullptr || codebook.payload_bytes < row_bytes * codebook.n ||
        codebook.input_columns != nullptr || !aligned_to(codebook.qdata, 2)) {
        throw std::invalid_argument(std::string("candidate_selector_path: invalid ") + label);
    }
}

} // namespace

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, WorkspaceArena& workspace,
                             cudaStream_t stream, Tensor* confidence, float edge_softcap,
                             bool coupled, const Tensor* edges) {
    const std::int32_t rows = predecessor_codebook.ne[1];
    if (rows < kCandidates) {
        throw std::invalid_argument("candidate_selector_path: a codebook holds fewer rows than "
                                    "the candidates");
    }
    require_tensor(predecessor_codebook, DType::BF16, kRank, rows, 1, 1, "predecessor_codebook");
    require_tensor(successor_codebook, DType::BF16, kRank, rows, 1, 1, "successor_codebook");
    const detail::SelectorCodebooks codebooks{predecessor_codebook.data, successor_codebook.data,
                                              predecessor_codebook.bytes(),
                                              detail::kCodebookBf16};
    select_path(candidate_ids, unary_scores, projected_hidden, anchors, codebooks, base_positions,
                configs, drafts, proposal_q, confidence, edge_softcap, coupled, workspace, stream, edges);
}

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q,
                             const Tensor& predecessor_shortlist, const Tensor& successor_shortlist,
                             const Tensor& token_to_row, WorkspaceArena& workspace,
                             cudaStream_t stream, Tensor* confidence, float edge_softcap,
                             bool coupled, const Tensor* edges) {
    const std::int32_t rows = predecessor_codebook.ne[1];
    if (rows < kCandidates) {
        throw std::invalid_argument("candidate_selector_path: a codebook holds fewer rows than "
                                    "the candidates");
    }
    require_tensor(predecessor_codebook, DType::BF16, kRank, rows, 1, 1, "predecessor_codebook");
    require_tensor(successor_codebook, DType::BF16, kRank, rows, 1, 1, "successor_codebook");
    const std::int32_t listed = predecessor_shortlist.ne[1];
    if (listed < 1 || listed > rows) {
        throw std::invalid_argument("candidate_selector_path: invalid shortlist rows");
    }
    require_tensor(predecessor_shortlist, DType::BF16, kRank, listed, 1, 1,
                   "predecessor_shortlist");
    require_tensor(successor_shortlist, DType::BF16, kRank, listed, 1, 1,
                   "successor_shortlist");
    require_tensor(token_to_row, DType::I32, rows, 1, 1, 1, "shortlist_token_to_row");
    detail::SelectorCodebooks codebooks{predecessor_codebook.data, successor_codebook.data,
                                        predecessor_codebook.bytes(),
                                        detail::kCodebookBf16};
    codebooks.predecessor_short =
        predecessor_shortlist.data;
    codebooks.successor_short = successor_shortlist.data;
    codebooks.token_to_row    = static_cast<const std::int32_t*>(token_to_row.data);
    codebooks.shortlist_bytes = static_cast<std::size_t>(kRank) * std::size_t(listed) * 2;
    codebooks.token_to_row_bytes = static_cast<std::size_t>(rows) * sizeof(std::int32_t);
    select_path(candidate_ids, unary_scores, projected_hidden, anchors, codebooks, base_positions,
                configs, drafts, proposal_q, confidence, edge_softcap, coupled, workspace, stream,
                edges);
}

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, WorkspaceArena& workspace,
                             cudaStream_t stream, Tensor* confidence, float edge_softcap,
                             bool coupled) {
    require_codebook(predecessor_codebook, "predecessor_codebook");
    require_codebook(successor_codebook, "successor_codebook");
    if (predecessor_codebook.n != successor_codebook.n) {
        throw std::invalid_argument("candidate_selector_path: codebooks differ in rows");
    }
    if (predecessor_codebook.qtype != successor_codebook.qtype) {
        throw std::invalid_argument("candidate_selector_path: codebooks differ in format");
    }
    const bool q4 = predecessor_codebook.qtype == QType::GGUF_Q4_0;
    const detail::SelectorCodebooks codebooks{
        predecessor_codebook.qdata, successor_codebook.qdata,
        std::size_t(kRank / 32 * (q4 ? 18 : 34)) * predecessor_codebook.n,
        q4 ? detail::kCodebookQ4 : detail::kCodebookQ8};
    select_path(candidate_ids, unary_scores, projected_hidden, anchors, codebooks, base_positions,
                configs, drafts, proposal_q, confidence, edge_softcap, coupled, workspace, stream);
}

} // namespace ninfer::ops
