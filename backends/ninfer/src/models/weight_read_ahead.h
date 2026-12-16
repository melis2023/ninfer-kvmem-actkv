#pragma once

#include "core/device_buffer.h"
#include "core/weight.h"
#include "ninfer/ops/moe_expert_prefetch.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>

namespace ninfer::models {

// The widest decode call that reads its weights ahead where an executor launches the lanes at each
// block's start (Gemma 4, Flint, the Qwen3.5 core up to four columns): WeightReadAhead::columns().
// A wider call's own kernels leave the memory less bandwidth to spare, and on a card before
// Blackwell the lanes take it from them. Inkling 2 sizes each launch by the L2 bytes its experts
// leave instead. Gemma 4 26B-A4B, 1, 2, 4 and 8 requests without drafts, tok/s:
//
//   RTX 4090  no lanes 276.1 437.4 626.4 829.2   one row 301.0 437.5 627.4 827.5
//             up to eight rows 300.9 467.4 608.4 797.8
//   RTX 5090  no lanes 448.9 664.9 942.3 1280.0  one row 468.6 666.0 941.4 1277.8
//             up to eight rows 468.5 703.5 966.8 1282.6
//
// Its MTP rounds of four rows: 521.5 / 533.8 tok/s without the lanes and 518.3 / 518.7 with them
// on the RTX 4090, 740.7 / 699.7 and 769.4 / 721.2 on the RTX 5090. No Blackwell card but the
// RTX 5090 and no earlier card with an L2 cache of 16 MiB or more but the RTX 4090 has run it.
inline constexpr int kWeightReadAheadColumns          = 2;
inline constexpr int kWeightReadAheadBlackwellColumns = 8;

// The device spans one read-ahead launch takes, in the order their kernels read them.
struct WeightSpans {
    std::array<ops::WeightSpan, ops::kWeightReadAheadSpans> items{};
    int count = 0;

    // Nothing for a null pointer, no bytes, or a full list.
    void add(const void* data, std::int64_t bytes);
    // A matrix's device bytes: its ggml blocks, its contiguous BF16 or FP32 values, or the codes
    // and scales of row-split Q8 storage. Nothing for another format.
    void add(const Weight& weight);
    // A weight's whole stored payload, in any format: nothing where a span of the list starts at
    // it already (planes of one payload, matrices stored together).
    void add_payload(const Weight& weight);
    // The spans of `other` after these, as many as the list still takes.
    void add(const WeightSpans& other);
    [[nodiscard]] std::int64_t bytes() const noexcept;
};

// The lanes of a decode pass's weight read-ahead on one device (ops::weight_read_ahead): at a
// layer's start the pass reads the weights the layer's kernels come to into the L2 cache beside
// its stream, so each kernel finds its weights there, read while the kernels before it left the
// memory's bandwidth unused. The launches alternate between two lanes and take turns, so one that
// runs late stops when the next starts. No value changes: the reads are discarded.
//
// One pass at a time uses it, and a pass that launched ends with join() (a captured graph ends
// with every stream it forked joined).
class WeightReadAhead {
public:
    // On the current device. Inactive, with no streams, where the device's budget is 0
    // (ops::weight_read_ahead_budget).
    WeightReadAhead();
    ~WeightReadAhead();
    WeightReadAhead(const WeightReadAhead&)            = delete;
    WeightReadAhead& operator=(const WeightReadAhead&) = delete;

    [[nodiscard]] bool active() const noexcept { return budget_ > 0; }
    // The widest decode call that launches: kWeightReadAheadBlackwellColumns on a Blackwell
    // card, kWeightReadAheadColumns on the others.
    [[nodiscard]] int columns() const noexcept { return columns_; }
    // The bytes one launch holds at most: the device's L2 cache (ops::weight_read_ahead_budget).
    [[nodiscard]] std::int64_t budget() const noexcept { return budget_; }

    // Reads the prefix of `spans` that fits the device's budget on the next lane, after the work
    // `stream` has issued. False when no span fits or the lanes are inactive.
    bool launch(const WeightSpans& spans, cudaStream_t stream);
    // Makes `stream` wait for the lanes that launched since the last join.
    void join(cudaStream_t stream);

private:
    std::array<cudaStream_t, 2> lanes_{};
    std::array<bool, 2> forked_{};
    cudaEvent_t fork_ = nullptr, join_ = nullptr;
    DeviceBuffer turn_;
    unsigned launches_   = 0;
    std::int64_t budget_ = 0;
    int columns_         = kWeightReadAheadColumns;
};

} // namespace ninfer::models
