#include "core/mapped_host_copy.h"

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/device_poll.cuh"
#include "core/device_wait.h"
#include "core/pinned_memory.h"

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <stdexcept>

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
// A launch's blocks. On an RTX 4090 (PCIe 4.0 x16) 32 blocks at the greatest priority copied pinned
// host memory at 26.1-26.3 GB/s beside kernels that kept every SM busy, the copy engine's rate.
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

// A published list (SegmentCopies::publish): the host writes count and widest, then the request.
// Each block of the launch that copies it writes when it ended, then that request in `done`; block
// 0 also when it began. The wait before that launch writes the request of an empty list in `empty`.
struct PublishedList {
    std::uint64_t request                = 0;
    std::uint64_t widest                 = 0;
    std::uint64_t started                = 0; // %globaltimer, nanoseconds
    std::uint64_t empty                  = 0;
    std::uint64_t ended[kCopyGridBlocks] = {};
    std::uint64_t done[kCopyGridBlocks]  = {};
    std::uint32_t count                  = 0;
    std::uint32_t zero                   = 0; // a word that is always 0 (the warm-up launch)
};

// What wait_published_kernel saw published, for the copy kernel after it on the stream: in device
// memory, so that the copy kernel's blocks read no host word before they copy. Count 0: nothing to
// copy.
struct PublishedHeader {
    std::uint64_t request = 0;
    std::uint64_t widest  = 0;
    std::uint32_t count   = 0;
};

__device__ __forceinline__ std::uint64_t global_nanoseconds() {
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// Waits until request `*word * stride + index` (none where the word is 0) is published, and hands
// the copy kernel its request, count and widest segment: one thread, so that neither its blocks nor
// its reads of the host's words take from the kernels beside it.
__global__ void wait_published_kernel(PublishedList* list, const std::uint32_t* word,
                                      std::uint32_t stride, std::uint32_t index,
                                      PublishedHeader* header, std::uint64_t limit_ns) {
    const std::uint32_t asked = *static_cast<const volatile std::uint32_t*>(word);
    if (asked == 0) {
        header->count = 0;
        return;
    }
    const std::uint64_t wanted = std::uint64_t(asked) * stride + index;
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system> published(list->request);
    core::HostAnswerWait wait(limit_ns);
    while (published.load(cuda::memory_order_acquire) != wanted) { wait.pause(256); }
    const std::uint32_t count = list->count;
    header->request           = wanted;
    header->count             = count;
    header->widest            = list->widest;
    if (count == 0) {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(list->empty)
            .store(wanted, cuda::memory_order_release);
    }
}

// Copies the segments of the request that wait_published_kernel saw published (`header`): the
// grid's blocks form as many rows of the widest segment's columns as the list fills. The blocks
// read no host word before they copy: on an RTX 5090, while a kernel beside them read
// Qwen4-35B-A3B's host experts, a launch that read its request, count and widest from the host took
// 15-19 us with nothing to copy.
__global__ void __launch_bounds__(kCopyThreads)
    copy_published_kernel(const CopySegment* segments, PublishedList* list,
                          const PublishedHeader* header) {
    __shared__ std::uint64_t wanted, widest;
    __shared__ std::uint32_t count;
    if (threadIdx.x == 0) {
        wanted = header->request;
        count  = header->count;
        widest = header->widest;
        if (count != 0 && blockIdx.x == 0) { list->started = global_nanoseconds(); }
    }
    __syncthreads();
    if (count == 0) { return; }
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
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(list->done[blockIdx.x])
            .store(wanted, cuda::memory_order_release);
    }
}

} // namespace

void copy_from_mapped(void* destination, const void* source, std::size_t bytes,
                      cudaStream_t stream) {
    if (bytes == 0) { return; }
    const auto blocks = static_cast<unsigned>(std::min((bytes - 1) / kThreads + 1, kMaximumBlocks));
    copy_mapped_bytes<<<blocks, kThreads, 0, stream>>>(
        static_cast<unsigned char*>(destination), static_cast<const unsigned char*>(source), bytes);
    CUDA_CHECK(cudaGetLastError());
}

void load_mapped_copy() {
    cudaFuncAttributes attributes;
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, copy_mapped_bytes));
}

MappedHostBuffer::MappedHostBuffer(std::size_t bytes) : size_(bytes) {
    if (bytes == 0) { throw std::invalid_argument("MappedHostBuffer size must be nonzero"); }
    load_mapped_copy();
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
    copy_from_mapped(destination, source, bytes, stream);
}

bool constrained_expert_copies(int compute_capability) noexcept {
    // Before Ampere CUDA exposes no separate copy connection limit. Even with the default
    // connections a replay stalled during decode on Turing. Keep the exchange in the graph
    // so the service cannot wait for a copy queued behind the device's wait for the service.
    if (compute_capability < 80 || serialized_copy_queue()) { return true; }
    // A reduced connection limit can also put the two streams on one queue.
    const auto reduced = [](const char* name) {
        const char* value = std::getenv(name);
        if (value == nullptr) { return false; }
        char* end = nullptr;
        const long count = std::strtol(value, &end, 10);
        return *end == '\0' && count > 0 && count < 8;
    };
    return reduced("CUDA_DEVICE_MAX_CONNECTIONS") || reduced("CUDA_DEVICE_MAX_COPY_CONNECTIONS");
}

bool constrained_expert_copies(const DeviceContext& device) {
    for (std::size_t i = 0; i < device.size(); ++i) {
        if (constrained_expert_copies(device.rank(i).compute_capability())) { return true; }
    }
    return false;
}

bool copy_kernel_default(bool device_waits, bool constrained, bool branches) {
    const char* value = std::getenv("NINFER_MISS_COPY_KERNEL");
    if (value != nullptr && (value[0] == '0' || value[0] == '1') && value[1] == '\0') {
        return value[0] == '1';
    }
    return device_waits && (branches || constrained);
}

cudaStream_t create_copy_stream() {
    int least    = 0;
    int greatest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least));
    return stream;
}

SegmentCopies::SegmentCopies(cudaStream_t stream, std::size_t capacity)
    : capacity_(capacity),
      segments_(std::make_unique<PinnedHostBuffer>(capacity * sizeof(CopySegment))),
      published_(std::make_unique<PinnedHostBuffer>(sizeof(PublishedList))),
      header_(std::make_unique<DeviceBuffer>(sizeof(PublishedHeader))) {
    if (capacity == 0) { throw std::invalid_argument("SegmentCopies capacity must be nonzero"); }
    ::new (published_->data()) PublishedList();
    header_->fill(0);
    // Every kernel loads now: a lazy load while a graph waits on the device could wait for it.
    launch_published(stream, &static_cast<PublishedList*>(published_->data())->zero);
    CUDA_CHECK(ninfer::wait_for_stream(stream));
}

SegmentCopies::~SegmentCopies() = default;

void SegmentCopies::queue(void* target, const void* source, std::uint64_t bytes) {
    if (bytes == 0) { return; }
    if (count_ == capacity_) { throw std::length_error("SegmentCopies: the list is full"); }
    static_cast<CopySegment*>(segments_->data())[count_++] = CopySegment{
        static_cast<std::byte*>(target), static_cast<const std::byte*>(source), bytes};
    widest_ = std::max(widest_, bytes);
}

void SegmentCopies::restart() noexcept {
    count_  = 0;
    widest_ = 0;
}

std::size_t SegmentCopies::pinned_bytes() const noexcept {
    return segments_->size() + published_->size();
}

void SegmentCopies::publish(std::uint64_t request) noexcept {
    auto* list   = static_cast<PublishedList*>(published_->data());
    list->count  = std::uint32_t(count_);
    list->widest = widest_;
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(list->request)
        .store(request, cuda::memory_order_release);
}

void SegmentCopies::launch_published(cudaStream_t stream, const std::uint32_t* word,
                                     std::uint32_t stride, std::uint32_t index) const {
    auto* list = static_cast<PublishedList*>(published_->data());
    auto* header = static_cast<PublishedHeader*>(header_->p);
    wait_published_kernel<<<1, 1, 0, stream>>>(list, word, stride, index, header,
                                               host_answer_limit_ns());
    copy_published_kernel<<<unsigned(kCopyGridBlocks), kCopyThreads, 0, stream>>>(
        static_cast<const CopySegment*>(segments_->data()), list, header);
    CUDA_CHECK(cudaGetLastError());
}

bool SegmentCopies::taken(std::uint64_t request) const noexcept {
    auto* list         = static_cast<PublishedList*>(published_->data());
    const auto written = [request](std::uint64_t& word) {
        return cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(word).load(
                   cuda::memory_order_acquire) == request;
    };
    // The published count: the list may already be filling again.
    if (list->count == 0) { return written(list->empty); }
    return std::all_of(std::begin(list->done), std::end(list->done), written);
}

double SegmentCopies::published_microseconds() const noexcept {
    auto* list = static_cast<PublishedList*>(published_->data());
    const std::uint64_t request =
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(list->request)
            .load(cuda::memory_order_relaxed);
    std::uint64_t ended = 0;
    for (std::size_t b = 0; b < kCopyGridBlocks; ++b) {
        const std::uint64_t done =
            cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(list->done[b])
                .load(cuda::memory_order_acquire);
        if (request == 0 || done != request) { return -1; }
        ended = std::max(ended, list->ended[b]);
    }
    return ended < list->started ? -1 : double(ended - list->started) / 1e3;
}

} // namespace ninfer
