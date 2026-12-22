#pragma once

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "core/tensor.h"
#include "ninfer/base.h"
#include "runtime/contract/execution.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <cuda_runtime.h>

namespace ninfer::runtime {

// Teacher-forced prompt records (ExecutionOptions::prompt_logprobs). A prompt step that keeps the
// logits of each of its tokens hands them here: column j holds the distribution after the step's
// token j and so predicts the prompt token after it. A record holds what a generated token's
// record would from the same logits under the greedy sampling config (temperature 1, no penalties,
// no mask): the kMaximumTokenLogprobs most likely tokens with their log probabilities
// (ops::logprob_topk), and the predicted token's own, from that top set when it is there and
// otherwise its logit less the column's log-sum-exp (ops::target_logprobs). A predicted token
// outside the token domain, or whose logit is -inf, has kLogprobSentinel. A core or Program holds
// one only with EngineOptions::prompt_logprobs.
class PromptScores {
public:
    // Buffers for calls of up to `columns` logits columns over a `domain`-token vocabulary.
    PromptScores(std::uint32_t columns, std::int32_t domain);

    [[nodiscard]] std::uint32_t columns() const noexcept { return columns_; }

    // The first prompt token's record: no position predicts it, so its log probability is NaN and
    // it has no alternatives (top ids -1, values -inf).
    [[nodiscard]] static RawTokenLogprob first(TokenId token);

    // Appends to `out` the records of `predicted`, the tokens that columns [0, predicted.size())
    // of `logits` (BF16 or FP32 [physical_rows, columns]) predict, a call of columns() at a time.
    // Enqueues its work on `stream` and waits for it.
    void read(const Tensor& logits, std::span<const TokenId> predicted, cudaStream_t stream,
              std::vector<RawTokenLogprob>& out);

private:
    std::uint32_t columns_ = 0;
    std::int32_t domain_   = 0;
    DeviceBuffer config_, active_, targets_, top_ids_, top_values_, lse_, target_values_;
    // Per call: the targets, then the top ids, the top values and the targets' log probabilities.
    std::unique_ptr<PinnedHostBuffer> host_;
    std::unique_ptr<WorkspaceArena> workspace_;
};

} // namespace ninfer::runtime
