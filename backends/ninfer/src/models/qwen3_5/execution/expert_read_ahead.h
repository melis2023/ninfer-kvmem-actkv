#pragma once

#include "core/device_buffer.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_expert_prefetch.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

class Parameters;

// The L2 read-ahead of a one-column decode pass's routed experts (ops/moe_expert_prefetch.h), on
// one device whose MoE layers keep their experts resident (ops::SparseMoeWeights). Once layer l has
// written the residual, guess(l + 1) forks a side stream that normalizes the residual with layer
// l + 1's post-attention norm, scores it with that layer's router and keeps its budget() best
// experts: the router's choices had the mixer of layer l + 1 added nothing. Once that mixer has
// run its input projection, read() reads those experts into L2 beside the rest of the mixer, so
// that the MoE products find most of their bytes there. release() keeps the mixer from writing
// the residual before the guess has read it; join() ends the pass with the side stream joined (a
// captured graph ends joined). No value changes: the reads are discarded.
//
// One pass at a time uses it: the guess's buffers and the pass state are the Program's.
class ExpertReadAhead {
public:
    // Null when no layer keeps resident experts, the layers run on several devices, or the
    // device's L2 cache holds too few experts (ops::moe_prefetch_budget).
    [[nodiscard]] static std::unique_ptr<ExpertReadAhead> plan(const Parameters& parameters,
                                                               int device);
    ~ExpertReadAhead();
    ExpertReadAhead(const ExpertReadAhead&)            = delete;
    ExpertReadAhead& operator=(const ExpertReadAhead&) = delete;

    [[nodiscard]] int budget() const noexcept { return budget_; }
    // Whether layer `layer` keeps resident experts that a guess can read ahead.
    [[nodiscard]] bool covers(std::uint32_t layer) const noexcept {
        return layer < spans_.size() && spans_[layer].projections > 0;
    }

    // Guesses layer `layer`'s experts from the residual x (BF16 [hidden, 1]) on the side stream,
    // after the work `stream` has issued.
    void guess(std::uint32_t layer, const Tensor& x, cudaStream_t stream);
    // Reads the guessed layer's experts into L2 after the work `stream` has issued; nothing
    // without a guess.
    void read(cudaStream_t stream);
    // Makes `stream` wait until the guess has read the residual; nothing without a guess.
    void release(cudaStream_t stream);
    // Makes `stream` wait for everything the side stream holds; nothing if it holds nothing.
    void join(cudaStream_t stream);

private:
    ExpertReadAhead(const Parameters& parameters, std::vector<ops::ExpertPrefetch> spans,
                    int budget);

    const Parameters& parameters_;
    std::vector<ops::ExpertPrefetch> spans_;
    int budget_ = 0;
    cudaStream_t side_    = nullptr;
    cudaEvent_t fork_     = nullptr;
    cudaEvent_t consumed_ = nullptr;
    cudaEvent_t done_     = nullptr;
    // The guess's normalized residual, router scores and expert ids, one allocation.
    DeviceBuffer storage_;
    void* input_ = nullptr;
    float* scores_ = nullptr;
    std::int32_t* ids_ = nullptr;
    // The layer whose guess read() has yet to read, or none.
    std::int64_t guessed_ = -1;
    // A guess may still be reading the residual; the side stream holds work not yet joined.
    bool holding_ = false;
    bool forked_  = false;
};

} // namespace ninfer::models::qwen3_5::execution
