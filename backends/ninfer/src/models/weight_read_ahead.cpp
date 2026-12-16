#include "models/weight_read_ahead.h"

#include "core/device_launch.h"
#include "core/qtype.h"
#include "core/weight_view.h"

#include <cstddef>

namespace ninfer::models {

void WeightSpans::add(const void* data, std::int64_t bytes) {
    if (data == nullptr || bytes <= 0 || count >= ops::kWeightReadAheadSpans) { return; }
    items[std::size_t(count++)] = {data, bytes};
}

void WeightSpans::add(const Weight& w) {
    if (is_gguf(w.qtype)) {
        if (w.layout == QuantLayout::GgufBlocks) {
            const auto block = gguf_block_shape(w.qtype);
            add(w.qdata, std::int64_t(w.n) * (w.k / block.elements) * block.bytes);
        }
        return;
    }
    if (w.layout == QuantLayout::Contiguous) {
        const std::int64_t word = w.qtype == QType::BF16 ? 2 : w.qtype == QType::FP32 ? 4 : 0;
        add(w.qdata, std::int64_t(w.n) * w.k * word);
        return;
    }
    if (!is_row_split(w.layout) || w.qtype != QType::Q8_G32_FP16) { return; }
    add(w.qdata, std::int64_t(w.n) * w.padded_shape[1]);
    add(w.scales, w.scale_nb[1] * w.n);
}

void WeightSpans::add_payload(const Weight& w) {
    for (int i = 0; i < count; ++i) {
        if (items[std::size_t(i)].data == w.payload) { return; }
    }
    add(w.payload, std::int64_t(w.payload_bytes));
}

void WeightSpans::add(const WeightSpans& other) {
    for (int i = 0; i < other.count; ++i) {
        add(other.items[std::size_t(i)].data, other.items[std::size_t(i)].bytes);
    }
}

std::int64_t WeightSpans::bytes() const noexcept {
    std::int64_t total = 0;
    for (int i = 0; i < count; ++i) { total += items[std::size_t(i)].bytes; }
    return total;
}

WeightReadAhead::WeightReadAhead() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    budget_ = ops::weight_read_ahead_budget(device);
    if (budget_ <= 0) { return; }
    int major = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major >= 12) { columns_ = kWeightReadAheadBlackwellColumns; }
    for (cudaStream_t& lane : lanes_) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&lane, cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming));
    turn_ = DeviceBuffer(4);
    turn_.fill(0);
}

WeightReadAhead::~WeightReadAhead() {
    for (const cudaStream_t lane : lanes_) {
        if (lane != nullptr) {
            cudaStreamSynchronize(lane);
            cudaStreamDestroy(lane);
        }
    }
    if (fork_ != nullptr) { cudaEventDestroy(fork_); }
    if (join_ != nullptr) { cudaEventDestroy(join_); }
}

bool WeightReadAhead::launch(const WeightSpans& spans, cudaStream_t stream) {
    if (budget_ <= 0) { return false; }
    // The cache keeps what was read last: the spans' prefix that fits the launch's budget.
    std::int64_t bytes = 0;
    int kept           = 0;
    while (kept < spans.count && bytes + spans.items[std::size_t(kept)].bytes <= budget_) {
        bytes += spans.items[std::size_t(kept++)].bytes;
    }
    if (kept == 0) { return false; }
    const unsigned id      = ++launches_;
    const std::size_t lane = id & 1u;
    CUDA_CHECK(cudaEventRecord(fork_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(lanes_[lane], fork_));
    ops::weight_read_ahead(spans.items.data(), kept, lanes_[lane],
                           static_cast<unsigned*>(turn_.p), id);
    forked_[lane] = true;
    return true;
}

void WeightReadAhead::join(cudaStream_t stream) {
    for (std::size_t lane = 0; lane < lanes_.size(); ++lane) {
        if (!forked_[lane]) { continue; }
        CUDA_CHECK(cudaEventRecord(join_, lanes_[lane]));
        CUDA_CHECK(cudaStreamWaitEvent(stream, join_));
        forked_[lane] = false;
    }
}

} // namespace ninfer::models
