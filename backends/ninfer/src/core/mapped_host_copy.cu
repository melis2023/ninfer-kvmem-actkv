#include "core/mapped_host_copy.h"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/device_poll.cuh"
#include "core/device_wait.h"
#include "core/pinned_memory.h"

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace ninfer {
namespace {

constexpr unsigned kThreads = 256;
constexpr std::size_t kMaximumBlocks = 4096;

__global__ void copy_mapped_bytes(unsigned char* destination, const unsigned char* source,
                                  std::size_t bytes) {
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; at < bytes;
         at += stride) {
        destination[at] = source[at];
    }
}

// One copy of a copy_segments_kernel launch: `bytes` from `source` (device memory, or pinned host
// memory the device reads in place) to `target`, or zeros without a source.
struct CopySegment {
    std::byte* target       = nullptr;
    const std::byte* source = nullptr;
    std::uint64_t bytes     = 0;
};

constexpr int kCopyThreads = 256;
// A block takes eight 16-byte words a thread of a pass over the widest segment.
constexpr std::uint64_t kCopyBlockBytes = std::uint64_t(kCopyThreads) * 16 * 8;
// A launch's blocks, except a wide call's (wide_blocks). On an RTX 4090 (PCIe 4.0 x16) 32 blocks at the greatest priority copied
// pinned host memory at 26.1-26.3 GB/s beside kernels that kept every SM busy, the copy engine's
// rate, and slowed those kernels by at most 1%; a row of 8 blocks for each of 512 segments slowed
// them by 191%.
constexpr std::uint64_t kCopyGridBlocks = 32;

template <class Word>
__device__ void copy_words(std::byte* target, const std::byte* source, std::uint64_t words,
                           std::uint64_t first, std::uint64_t stride) {
    auto* to         = reinterpret_cast<Word*>(target);
    const auto* from = reinterpret_cast<const Word*>(source);
    for (std::uint64_t i = first; i < words; i += stride) { to[i] = from ? from[i] : Word{}; }
}

// The blocks of a grid row stride over one segment's bytes: 16-byte words where target and source
// share their offset in a 16-byte word, else 4-byte words, else bytes, the bytes before the
// target's first whole word and after its last taken one at a time.
__device__ void copy_segment(const CopySegment segment, std::uint64_t first, std::uint64_t stride) {
    std::byte* target         = segment.target;
    const std::byte* source   = segment.source;
    const std::uint64_t bytes = segment.bytes;
    const auto at              = reinterpret_cast<std::uintptr_t>(target);
    const std::uintptr_t skew  = source ? at ^ reinterpret_cast<std::uintptr_t>(source) : 0;
    const std::uint64_t word   = (skew & 15U) == 0 ? 16 : (skew & 3U) == 0 ? 4 : 1;
    const std::uint64_t lead   = (word - (at & (word - 1))) & (word - 1);
    const std::uint64_t head   = lead < bytes ? lead : bytes;
    const std::uint64_t words  = (bytes - head) / word;
    const auto byte_at = [&](std::uint64_t i) { target[i] = source ? source[i] : std::byte{0}; };
    for (std::uint64_t i = first; i < head; i += stride) { byte_at(i); }
    const std::byte* from = source ? source + head : nullptr;
    if (word == 16) {
        copy_words<uint4>(target + head, from, words, first, stride);
    } else if (word == 4) {
        copy_words<std::uint32_t>(target + head, from, words, first, stride);
    } else {
        copy_words<unsigned char>(target + head, from, words, first, stride);
    }
    for (std::uint64_t i = head + words * word + first; i < bytes; i += stride) { byte_at(i); }
}

// The grid's rows stride over the `count` segments.
__global__ void __launch_bounds__(kCopyThreads)
    copy_segments_kernel(const CopySegment* segments, unsigned count) {
    const std::uint64_t first  = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride = std::uint64_t(gridDim.x) * blockDim.x;
    for (unsigned s = blockIdx.y; s < count; s += gridDim.y) {
        copy_segment(segments[s], first, stride);
    }
}

// A published list (SegmentCopies::publish): the host writes count and widest, then the request.
// Each block of the launch that copies it writes when it ended, then that request in `done`; block
// 0 also when it began.
struct PublishedList {
    std::uint32_t request = 0;
    std::uint32_t count   = 0;
    std::uint64_t widest  = 0;
    std::uint64_t started = 0;                // %globaltimer, nanoseconds
    std::uint32_t zero    = 0;                // a request that is always 0 (the warm-up launch)
    std::uint64_t ended[kCopyGridBlocks] = {};
    std::uint32_t done[kCopyGridBlocks]  = {};
};

// What wait_published_kernel saw published, for the copy kernel after it on the stream: in device
// memory, so that the copy kernel's blocks read no host word before they copy. Request 0: nothing
// to copy.
struct PublishedHeader {
    std::uint32_t request = 0;
    std::uint32_t count   = 0;
    std::uint64_t widest  = 0;
};

__device__ __forceinline__ std::uint64_t global_nanoseconds() {
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// Waits until request `*request` (0: none) is published, and hands the copy kernel its request,
// count and widest segment (request 0 for an empty list): one thread, so that neither its blocks
// nor its reads of the host's words take from the kernels beside it.
__global__ void wait_published_kernel(PublishedList* list, const std::uint32_t* request,
                                      PublishedHeader* header) {
    const std::uint32_t wanted = *static_cast<const volatile std::uint32_t*>(request);
    if (wanted == 0) {
        header->request = 0;
        return;
    }
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> published(list->request);
    while (published.load(cuda::memory_order_acquire) != wanted) { core::device_poll_pause(256); }
    const std::uint32_t count = list->count;
    header->request           = count == 0 ? 0 : wanted;
    header->count             = count;
    header->widest            = list->widest;
}

// Copies the segments of the request that wait_published_kernel saw published (`header`): the
// grid's blocks form as many rows of the widest segment's columns as the list fills, as a
// SegmentCopies launch does. The blocks read no host word before they copy: on an RTX 5090, while
// a kernel beside them read Qwen4-35B-A3B's host experts, a launch that read its request, count and
// widest from the host took 15-19 us with nothing to copy.
__global__ void __launch_bounds__(kCopyThreads)
    copy_published_kernel(const CopySegment* segments, PublishedList* list,
                          const PublishedHeader* header) {
    __shared__ std::uint32_t wanted, count;
    __shared__ std::uint64_t widest;
    if (threadIdx.x == 0) {
        wanted = header->request;
        count  = header->count;
        widest = header->widest;
        if (wanted != 0 && blockIdx.x == 0) { list->started = global_nanoseconds(); }
    }
    __syncthreads();
    if (wanted == 0) { return; }
    const std::uint64_t blocks = gridDim.x;
    const std::uint64_t spans  = (widest + kCopyBlockBytes - 1) / kCopyBlockBytes;
    const std::uint64_t columns = spans < 1 ? 1 : spans > blocks ? blocks : spans;
    const std::uint64_t fit     = blocks / columns;
    const std::uint64_t rows    = count < 1 ? 1 : fit > count ? count : fit;
    const std::uint64_t row = blockIdx.x / columns, column = blockIdx.x % columns;
    if (row < rows) {
        const std::uint64_t first  = column * blockDim.x + threadIdx.x;
        const std::uint64_t stride = columns * blockDim.x;
        for (std::uint64_t s = row; s < count; s += rows) {
            copy_segment(segments[s], first, stride);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        list->ended[blockIdx.x] = global_nanoseconds();
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(list->done[blockIdx.x])
            .store(wanted, cuda::memory_order_release);
    }
}

} // namespace

bool serialized_copy_queue() noexcept {
#ifdef _WIN32
    return true;
#else
    // WSL2 reaches the GPU through the dxgkrnl device; a native Linux driver has no such node.
    static const bool wsl = ::access("/dev/dxg", F_OK) == 0;
    return wsl;
#endif
}

MappedHostBuffer::MappedHostBuffer(std::size_t bytes) : size_(bytes) {
    if (bytes == 0) { throw std::invalid_argument("MappedHostBuffer size must be nonzero"); }
    CUDA_CHECK(cudaHostAlloc(&data_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
}

MappedHostBuffer::~MappedHostBuffer() {
    if (data_ != nullptr) { ninfer::free_host_memory(data_); }
}

void MappedHostBuffer::copy_to_device(void* destination, std::size_t bytes,
                                      cudaStream_t stream) const {
    if (bytes > size_) { throw std::out_of_range("mapped host copy exceeds its source"); }
    if (bytes == 0) { return; }
    if (destination == nullptr) { throw std::invalid_argument("mapped host copy has no target"); }
    void* source = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&source, data_, 0));
    const auto blocks =
        static_cast<unsigned>(std::min((bytes - 1) / kThreads + 1, kMaximumBlocks));
    copy_mapped_bytes<<<blocks, kThreads, 0, stream>>>(
        static_cast<unsigned char*>(destination), static_cast<const unsigned char*>(source), bytes);
    CUDA_CHECK(cudaGetLastError());
}

bool copy_kernel_default(bool device_waits, bool branches) {
    const char* value = std::getenv("NINFER_MISS_COPY_KERNEL");
    if (value != nullptr && (value[0] == '0' || value[0] == '1') && value[1] == '\0') {
        return value[0] == '1';
    }
    return device_waits && (branches || serialized_copy_queue());
}

cudaStream_t create_copy_stream(bool kernel) {
    int least    = 0;
    int greatest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking,
                                            kernel ? greatest : least));
    return stream;
}

SegmentCopies::SegmentCopies(cudaStream_t stream, std::size_t capacity)
    : stream_(stream), capacity_(capacity),
      segments_(std::make_unique<PinnedHostBuffer>(capacity * sizeof(CopySegment))),
      published_(std::make_unique<PinnedHostBuffer>(sizeof(PublishedList))),
      header_(std::make_unique<DeviceBuffer>(sizeof(PublishedHeader))) {
    if (capacity == 0) { throw std::invalid_argument("SegmentCopies capacity must be nonzero"); }
    ::new (published_->data()) PublishedList();
    header_->fill(0);
    int device = 0, processors = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device));
    wide_blocks_ = std::uint32_t(std::max(4, processors / 8));
    copy_segments_kernel<<<1, kCopyThreads, 0, stream_>>>(
        static_cast<const CopySegment*>(segments_->data()), 0);
    // Every kernel loads now: a lazy load while a graph waits on the device could wait for it.
    launch_published(stream_, &static_cast<PublishedList*>(published_->data())->zero);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(ninfer::wait_for_stream(stream_));
}

SegmentCopies::~SegmentCopies() = default;

void SegmentCopies::queue(void* target, const void* source, std::uint64_t bytes) {
    if (bytes == 0) { return; }
    if (count_ == capacity_) { drain(); }
    static_cast<CopySegment*>(segments_->data())[count_++] = CopySegment{
        static_cast<std::byte*>(target), static_cast<const std::byte*>(source), bytes};
    widest_ = std::max(widest_, bytes);
}

void SegmentCopies::launch(bool wide) {
    const std::size_t count = count_ - launched_;
    if (count == 0) { return; }
    const std::uint64_t blocks = wide ? wide_blocks_ : kCopyGridBlocks;
    // Columns for the widest segment, rows for the rest of the grid.
    const auto columns = std::clamp<std::uint64_t>(
        (widest_ + kCopyBlockBytes - 1) / kCopyBlockBytes, 1, blocks);
    const auto rows = std::clamp<std::uint64_t>(blocks / columns, 1, count);
    copy_segments_kernel<<<dim3(unsigned(columns), unsigned(rows)), kCopyThreads, 0, stream_>>>(
        static_cast<const CopySegment*>(segments_->data()) + launched_, unsigned(count));
    CUDA_CHECK(cudaGetLastError());
    launched_ = count_;
    widest_   = 0;
}

void SegmentCopies::drain() {
    launch();
    CUDA_CHECK(ninfer::wait_for_stream(stream_));
    restart();
}

void SegmentCopies::restart() noexcept { count_ = launched_ = 0; }

void SegmentCopies::restart_if_idle() {
    if (count_ == 0 || launched_ != count_) { return; }
    const cudaError_t status = cudaStreamQuery(stream_);
    if (status == cudaErrorNotReady) { return; }
    CUDA_CHECK(status);
    restart();
}

void SegmentCopies::discard() noexcept {
    count_  = launched_;
    widest_ = 0;
}

std::size_t SegmentCopies::pinned_bytes() const noexcept {
    return segments_->size() + published_->size();
}

void SegmentCopies::publish(std::uint32_t request) noexcept {
    auto* list   = static_cast<PublishedList*>(published_->data());
    list->count  = std::uint32_t(count_);
    list->widest = widest_;
    launched_    = count_;
    widest_      = 0;
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(list->request)
        .store(request, cuda::memory_order_release);
}

void SegmentCopies::launch_published(cudaStream_t stream, const std::uint32_t* request) const {
    auto* list = static_cast<PublishedList*>(published_->data());
    auto* header = static_cast<PublishedHeader*>(header_->p);
    wait_published_kernel<<<1, 1, 0, stream>>>(list, request, header);
    copy_published_kernel<<<unsigned(kCopyGridBlocks), kCopyThreads, 0, stream>>>(
        static_cast<const CopySegment*>(segments_->data()), list, header);
    CUDA_CHECK(cudaGetLastError());
}

double SegmentCopies::published_microseconds() const noexcept {
    auto* list = static_cast<PublishedList*>(published_->data());
    const std::uint32_t request =
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(list->request)
            .load(cuda::memory_order_relaxed);
    std::uint64_t ended = 0;
    for (std::size_t b = 0; b < kCopyGridBlocks; ++b) {
        const std::uint32_t done =
            cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(list->done[b])
                .load(cuda::memory_order_acquire);
        if (request == 0 || done != request) { return -1; }
        ended = std::max(ended, list->ended[b]);
    }
    return ended < list->started ? -1 : double(ended - list->started) / 1e3;
}

} // namespace ninfer
