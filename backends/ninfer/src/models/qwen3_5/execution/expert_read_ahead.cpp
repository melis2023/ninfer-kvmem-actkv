#include "models/qwen3_5/execution/expert_read_ahead.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "models/qwen3_5/execution/parameters.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sparse_moe_read_ahead.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <variant>

namespace ninfer::models::qwen3_5::execution {

namespace {

// The fixed sparse MoE geometry (ops/sparse_moe.h): 256 routed experts, the shared gate's score
// after them.
constexpr int kExperts = 256;
constexpr int kScores  = kExperts + 1;
// The guess's best ranks of the router's eight: its lower ranks miss more often than their reads
// pay for, at a count that differs by codec. On an RTX 5090 greedy decode of Qwen3.6-35B-A3B ran
// 408.2 tok/s reading none and 410.4, 410.9, 409.9, 409.9 and 407.4 reading 2-6 in NVFP4, and
// 409.8 reading none and 415.0, 416.0, 417.4, 418.4 and 414.8 reading 2-6 in the official
// group-wise artifact.
constexpr int kReadsNvfp4     = 3;
constexpr int kReadsGroupwise = 5;
// Byte offsets of the scores (after the BF16 [2048] input) and of the ids (after the scores).
constexpr std::size_t kScoresOffset = 2048 * 2;
constexpr std::size_t kIdsOffset    = (kScores * 4 + 255) / 256 * 256;

} // namespace

std::unique_ptr<ExpertReadAhead> ExpertReadAhead::plan(const Parameters& parameters, int device) {
    const TextParameters& text = parameters.text;
    if (text.split_execution()) { return nullptr; }
    std::vector<ops::ExpertPrefetch> spans(text.layers.size());
    std::size_t largest = 0;
    int reads           = kReadsGroupwise;
    for (std::size_t layer = 0; layer < text.layers.size(); ++layer) {
        const auto* moe = std::get_if<ops::SparseMoeWeights>(&text.layers[layer].ffn);
        if (moe == nullptr) { continue; }
        if (moe->routed_gate_up.qtype == QType::NVFP4) { reads = kReadsNvfp4; }
        spans[layer]      = ops::sparse_moe_expert_spans(*moe);
        std::size_t bytes = 0;
        for (int j = 0; j < spans[layer].projections; ++j) {
            bytes += static_cast<std::size_t>(spans[layer].bytes[j]);
        }
        largest = std::max(largest, bytes);
    }
    const int budget = std::min(ops::moe_prefetch_budget(device, largest), reads);
    if (budget == 0) { return nullptr; }
    return std::unique_ptr<ExpertReadAhead>(
        new ExpertReadAhead(parameters, std::move(spans), budget));
}

ExpertReadAhead::ExpertReadAhead(const Parameters& parameters,
                                 std::vector<ops::ExpertPrefetch> spans, int budget)
    : parameters_(parameters), spans_(std::move(spans)), budget_(budget),
      storage_(kScoresOffset + kIdsOffset + static_cast<std::size_t>(budget) * 4) {
    if (parameters.model.config().text.hidden_size * 2 > kScoresOffset) {
        throw std::logic_error("expert read-ahead: the hidden width exceeds the sparse MoE's");
    }
    auto* base = static_cast<std::byte*>(storage_.p);
    input_     = base;
    scores_    = reinterpret_cast<float*>(base + kScoresOffset);
    ids_       = reinterpret_cast<std::int32_t*>(base + kScoresOffset + kIdsOffset);
    CUDA_CHECK(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&consumed_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
}

ExpertReadAhead::~ExpertReadAhead() {
    if (side_ != nullptr) {
        ninfer::wait_for_stream(side_);
        cudaStreamDestroy(side_);
    }
    if (fork_ != nullptr) { cudaEventDestroy(fork_); }
    if (consumed_ != nullptr) { cudaEventDestroy(consumed_); }
    if (done_ != nullptr) { cudaEventDestroy(done_); }
}

void ExpertReadAhead::guess(std::uint32_t layer, const Tensor& x, cudaStream_t stream) {
    if (!covers(layer) || x.dtype != DType::BF16 || x.ne[1] != 1) { return; }
    const auto& block = parameters_.text.layers[layer];
    const auto& moe   = std::get<ops::SparseMoeWeights>(block.ffn);
    CUDA_CHECK(cudaEventRecord(fork_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(side_, fork_, 0));
    Tensor input(input_, DType::BF16, {x.ne[0], 1});
    ops::rmsnorm(x, block.post_attention_norm, parameters_.model.config().text.rms_norm_eps, true,
                 input, side_);
    CUDA_CHECK(cudaEventRecord(consumed_, side_));
    ops::sparse_moe_router_scores(input, moe, scores_, side_);
    ops::moe_guess_experts(scores_, nullptr, 1, kExperts, budget_, ids_, side_);
    guessed_ = layer;
    holding_ = true;
    forked_  = true;
}

void ExpertReadAhead::read(cudaStream_t stream) {
    if (guessed_ < 0) { return; }
    ops::ExpertPrefetch prefetch = spans_[static_cast<std::size_t>(guessed_)];
    prefetch.ids                 = ids_;
    prefetch.count               = budget_;
    guessed_                     = -1;
    CUDA_CHECK(cudaEventRecord(fork_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(side_, fork_, 0));
    ops::moe_expert_prefetch(prefetch, side_);
}

void ExpertReadAhead::release(cudaStream_t stream) {
    if (!holding_) { return; }
    CUDA_CHECK(cudaStreamWaitEvent(stream, consumed_, 0));
    holding_ = false;
}

void ExpertReadAhead::join(cudaStream_t stream) {
    guessed_ = -1;
    holding_ = false;
    if (!forked_) { return; }
    CUDA_CHECK(cudaEventRecord(done_, side_));
    CUDA_CHECK(cudaStreamWaitEvent(stream, done_, 0));
    forked_ = false;
}

} // namespace ninfer::models::qwen3_5::execution
