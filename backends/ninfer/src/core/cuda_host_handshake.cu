#include "core/cuda_host_handshake.h"

#include "core/cuda_host_handshake.cuh"
#include "core/device_poll.cuh"
#include "core/device_wait.h"
#include "core/host_service_watch.h"

#include <chrono>
#include <new>
#include <thread>
#include <utility>

namespace ninfer {
namespace {
using handshake::Atomic;
using handshake::DeviceMailbox;
using handshake::Mailbox;

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

void wait_host(Mailbox& box, bool complete) {
    const auto sequence = Atomic(box.requested).load(cuda::memory_order_acquire);
    auto& phase = complete ? box.completed : box.prepared;
    while (Atomic(phase).load(cuda::memory_order_acquire) != sequence) {
        std::this_thread::yield();
    }
}

std::int64_t steady_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

__global__ void publish_request(DeviceMailbox mailbox, std::uint32_t tag, std::uint32_t width,
                                std::uint32_t flags) {
    handshake::publish(mailbox, tag, width, flags);
}

__global__ void wait_phase(DeviceMailbox mailbox, bool complete, std::uint64_t limit_ns) {
    const auto sequence = *mailbox.sequence;
    auto& phase         = complete ? mailbox.box->completed : mailbox.box->prepared;
    core::HostAnswerWait wait(limit_ns);
    while (Atomic(phase).load(cuda::memory_order_acquire) != sequence) { wait.pause(256); }
}

__global__ void retire_request(DeviceMailbox mailbox, std::uint64_t limit_ns) {
    const auto sequence = *mailbox.sequence;
    Atomic(mailbox.box->retired).store(sequence, cuda::memory_order_release);
    core::HostAnswerWait wait(limit_ns);
    while (Atomic(mailbox.box->released).load(cuda::memory_order_acquire) != sequence) {
        wait.pause(256);
    }
}
} // namespace

CudaHostHandshake::CudaHostHandshake(const RankContext& rank, std::uint32_t* sequence,
                                     std::string owner)
    : sequence_(sequence), ordinal_(rank.device), owner_(std::move(owner)),
      phase_since_ns_(steady_ns()) {
    DeviceBinding bind(rank.device);
    CUDA_CHECK(cudaHostAlloc(&host_, sizeof(Mailbox), cudaHostAllocMapped | cudaHostAllocPortable));
    try {
        ::new (host_) Mailbox();
        CUDA_CHECK(cudaHostGetDevicePointer(&device_, host_, 0));
        watch_host_service(ordinal_, this, [this] { return describe(); });
    } catch (...) {
        ninfer::free_host_memory(host_);
        throw;
    }
}
CudaHostHandshake::~CudaHostHandshake() {
    unwatch_host_service(this);
    if (host_) { ninfer::free_host_memory(host_); }
}

void CudaHostHandshake::phase(const char* name) noexcept {
    phase_since_ns_.store(steady_ns(), std::memory_order_relaxed);
    phase_.store(name, std::memory_order_release);
}

std::string CudaHostHandshake::describe() const {
    auto& box = *static_cast<Mailbox*>(host_);
    const auto word = [](std::uint32_t& value) {
        return std::to_string(Atomic(value).load(cuda::memory_order_acquire));
    };
    const std::int64_t since = phase_since_ns_.load(std::memory_order_relaxed);
    return owner_ + ": requested " + word(box.requested) + " (tag " + std::to_string(box.tag) +
           ", width " + std::to_string(box.width) + "), prepared " + word(box.prepared) +
           ", completed " + word(box.completed) + ", retired " + word(box.retired) +
           ", released " + word(box.released) + "; " + phase_.load(std::memory_order_acquire) +
           " for " + std::to_string((steady_ns() - since) / 1'000'000'000) + " s";
}

handshake::DeviceMailbox CudaHostHandshake::device() const noexcept {
    return {static_cast<Mailbox*>(device_), sequence_};
}

void CudaHostHandshake::resume() {
    const auto sequence =
        Atomic(static_cast<Mailbox*>(host_)->requested).load(cuda::memory_order_acquire);
    CUDA_CHECK(
        ninfer::copy_and_wait(sequence_, &sequence, sizeof(sequence), cudaMemcpyHostToDevice));
}

void CudaHostHandshake::publish(std::uint32_t tag, std::uint32_t width, std::uint32_t flags,
                               cudaStream_t stream) {
    publish_request<<<1, 1, 0, stream>>>(device(), tag, width, flags);
    CUDA_CHECK(cudaGetLastError());
}
void CudaHostHandshake::wait_prepared(cudaStream_t stream) {
    if (!capturing(stream)) {
        // A later first-use kernel can make lazy loading synchronize the CUDA context while
        // holding its driver lock. A running GPU wait would then block both that load and the
        // worker's DMA calls. Eager execution waits on the host; graph capture loads its whole
        // kernel set before any wait runs.
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        wait_host(*static_cast<Mailbox*>(host_), false);
        return;
    }
    wait_phase<<<1, 1, 0, stream>>>(device(), false, host_answer_limit_ns());
    CUDA_CHECK(cudaGetLastError());
}
void CudaHostHandshake::wait_completed(cudaStream_t stream) {
    if (!capturing(stream)) {
        wait_host(*static_cast<Mailbox*>(host_), true);
        return;
    }
    wait_phase<<<1, 1, 0, stream>>>(device(), true, host_answer_limit_ns());
    CUDA_CHECK(cudaGetLastError());
}
void CudaHostHandshake::retire(cudaStream_t stream) {
    const bool captured = capturing(stream);
    retire_request<<<1, 1, 0, stream>>>(device(), host_answer_limit_ns());
    CUDA_CHECK(cudaGetLastError());
    // No eager GPU wait may remain when the caller first launches another layer's kernels.
    if (!captured) { CUDA_CHECK(ninfer::wait_for_stream(stream)); }
}
std::optional<CudaHostHandshake::Request> CudaHostHandshake::pending(std::uint32_t last) const noexcept {
    auto& box = *static_cast<Mailbox*>(host_);
    const auto sequence = Atomic(box.requested).load(cuda::memory_order_acquire);
    if (sequence == last) { return std::nullopt; }
    return Request{sequence, box.tag, box.width, box.flags};
}
void CudaHostHandshake::prepared(std::uint32_t sequence) noexcept {
    Atomic(static_cast<Mailbox*>(host_)->prepared).store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
void CudaHostHandshake::completed(std::uint32_t sequence) noexcept {
    Atomic(static_cast<Mailbox*>(host_)->completed).store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
bool CudaHostHandshake::retired(std::uint32_t sequence) const noexcept {
    return Atomic(static_cast<Mailbox*>(host_)->retired).load(cuda::memory_order_acquire) == sequence;
}
void CudaHostHandshake::release(std::uint32_t sequence) noexcept {
    Atomic(static_cast<Mailbox*>(host_)->released).store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
std::size_t CudaHostHandshake::pinned_bytes() const noexcept { return sizeof(Mailbox); }

} // namespace ninfer
