#pragma once
#include "kvmem/page_softmax_cuda.hpp"
#include "kvmem/mean_key_retrieval.hpp"
#include "kvmem/raw_kv_store.hpp"

namespace ninfer::models {
inline std::vector<double>
legacy_scores(const kvmem::RawKvStore& keys, kvmem::PageSoftmaxCuda* scorer,
              const kvmem::QueryScoreFrame& frame, kvmem::PageQueryView query, const float* sums,
              bool cosine, bool max_heads, const kvmem::GraphSnapshot& graph, double alpha) {
    const auto agg = max_heads ? kvmem::GqaScoreAggregation::Max : kvmem::GqaScoreAggregation::Mean;
    std::vector<double> scores;
    if (cosine) {
        scores = kvmem::mean_key_retrieval_scores(
            keys, uint32_t(frame.starts.size()),
            {sums, query.layer_rows, query.layers, query.head_dim, query.query_heads,
             query.kv_heads, agg});
    } else {
        if (!scorer) throw std::logic_error("Missing KVMem PageSoftmax workspace");
        scores = scorer->score(keys, query, frame, agg);
    }
    if (alpha > 0) scores = kvmem::propagate_query_scores(scores, frame, graph, alpha);
    return scores;
}

template <class Pages>
inline void publish_legacy_feedback(kvmem::GraphSnapshot& graph, kvmem::AttentionFeedback& feedback,
                                    uint32_t begin, uint32_t end, uint32_t accepted,
                                    const std::vector<kvmem::AcceptedAttentionRow>& observations,
                                    const Pages& logical_pages, bool output) {
    auto next_graph = kvmem::prepare_graph_accept(graph, graph.accepted_through, end, observations,
                                                  32u << 20);
    const auto extra = feedback.snapshot().bytes() + observations.size() * 4096u;
    next_graph.reserve_extra(extra);
    auto next_feedback = feedback;
    if (output) {
        for (const auto& row : observations) next_feedback.observe_output(row.mass);
    } else if (!observations.empty()) {
        std::vector<std::uint64_t> exposed;
        for (auto page : logical_pages) exposed.push_back(std::uint64_t(page) * 64);
        std::sort(exposed.begin(), exposed.end());
        exposed.erase(std::unique(exposed.begin(), exposed.end()), exposed.end());
        next_feedback.observe_prefill(begin, end, accepted, observations, exposed);
    }
    next_graph.include_feedback(next_feedback.snapshot().bytes());
    graph    = std::move(next_graph);
    feedback = std::move(next_feedback);
}
} // namespace ninfer::models
