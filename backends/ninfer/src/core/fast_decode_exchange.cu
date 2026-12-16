#include "core/fast_decode_exchange.h"

#include "core/device_poll.cuh"
#include "core/device_wait.h"

#include <cuda/atomic>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

constexpr std::size_t kAlignBytes = 256;
constexpr int kDownThreads        = 512;
constexpr int kUpThreads          = 256;

constexpr std::size_t round_up_bytes(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1) / a * a;
}

// Cache-line isolated (128B per flag) header in mapped pinned host memory.
struct FastHostHeader {
    alignas(128) std::uint64_t failed;
    std::uint64_t timeout_ns; // read only by a wait that has already spun for a while
    alignas(128) std::uint64_t down_flag[2][16];
    alignas(128) std::uint64_t drained_flag[2][FastDecodeExchange::kMaxRanks][16];
    alignas(128)
        std::uint64_t up_flag[2][FastDecodeExchange::kMaxRanks][FastDecodeExchange::kUpBlocks][16];
    alignas(128) std::uint64_t collect_flag[2][FastDecodeExchange::kUpBlocks][16];
};

__device__ __forceinline__ unsigned long long fast_clock() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

using Flag = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>;

__device__ bool await_epoch(FastHostHeader& hdr, std::uint64_t& word, std::uint64_t target) {
    const auto begun = fast_clock();
    for (unsigned spins = 0;; ++spins) {
        if (Flag(hdr.failed).load(cuda::memory_order_acquire)) { return false; }
        if (Flag(word).load(cuda::memory_order_acquire) >= target) { return true; }
        if ((spins & 4095U) == 4095U && fast_clock() - begun > hdr.timeout_ns) {
            Flag(hdr.failed).store(1, cuda::memory_order_release);
            return false;
        }
        core::device_poll_pause(50);
    }
}

struct SendDownArgs {
    FastDecodeExchange::DownPiece pieces[FastDecodeExchange::kMaxDownPieces];
    int piece_count;
    std::uint32_t active_peer_mask;
    std::uint8_t* host_base;
    std::size_t down_buf_offset;
    std::size_t down_stride;
    std::uint64_t* dev_epoch;
};

__global__ void __launch_bounds__(kDownThreads) fast_send_down_kernel(SendDownArgs a) {
    auto* hdr             = reinterpret_cast<FastHostHeader*>(a.host_base);
    const std::uint64_t e = a.dev_epoch[0] + 1ULL;
    const int slot        = static_cast<int>(e & 1ULL);

    const unsigned r = threadIdx.x;
    bool ok          = true;
    if (r >= 1 && r < FastDecodeExchange::kMaxRanks && ((a.active_peer_mask >> r) & 1U)) {
        ok = await_epoch(*hdr, hdr->drained_flag[slot][r][0], e > 2 ? e - 2 : 0);
    }
    if (!__syncthreads_and(ok)) { return; }
    std::uint8_t* dst_base =
        a.host_base + a.down_buf_offset + static_cast<std::size_t>(slot) * a.down_stride;
    for (int p = 0; p < a.piece_count; ++p) {
        const auto* src         = static_cast<const std::uint8_t*>(a.pieces[p].src);
        std::uint8_t* dst       = dst_base + a.pieces[p].dst_offset;
        const std::size_t bytes = a.pieces[p].bytes;
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) &
             15U) == 0U;
        std::size_t tail = 0;
        if (vec16) {
            const std::size_t quads = bytes / 16U;
            for (std::size_t i = threadIdx.x; i < quads; i += blockDim.x) {
                reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
            tail = quads * 16U;
        }
        const std::size_t words = (bytes - tail) / 4U;
        for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
            reinterpret_cast<std::uint32_t*>(dst + tail)[i] =
                reinterpret_cast<const std::uint32_t*>(src + tail)[i];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        Flag(hdr->down_flag[slot][0]).store(e, cuda::memory_order_release);
        a.dev_epoch[0] = e;
    }
}

__global__ void __launch_bounds__(kDownThreads)
    fast_recv_down_kernel(std::uint8_t* __restrict__ host_base, std::size_t down_buf_offset,
                          std::size_t down_stride, std::uint8_t* __restrict__ dst,
                          std::size_t total_bytes, int rank,
                          std::uint64_t* __restrict__ dev_epoch) {
    auto* hdr             = reinterpret_cast<FastHostHeader*>(host_base);
    const std::uint64_t e = dev_epoch[0] + 1ULL;
    const int slot        = static_cast<int>(e & 1ULL);

    const bool ok = threadIdx.x != 0 || await_epoch(*hdr, hdr->down_flag[slot][0], e);
    if (!__syncthreads_and(ok)) {
        // Downstream graph nodes still run. Never hand them uninitialized routing indices.
        for (std::size_t i = threadIdx.x; i < total_bytes; i += blockDim.x) { dst[i] = 0; }
        return;
    }

    const std::uint8_t* src =
        host_base + down_buf_offset + static_cast<std::size_t>(slot) * down_stride;
    const std::size_t quads = total_bytes / 16U;
    for (std::size_t i = threadIdx.x; i < quads; i += blockDim.x) {
        reinterpret_cast<uint4*>(dst)[i] = __ldcv(reinterpret_cast<const uint4*>(src) + i);
    }
    const std::size_t tail  = quads * 16U;
    const std::size_t words = (total_bytes - tail) / 4U;
    for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
        reinterpret_cast<std::uint32_t*>(dst + tail)[i] =
            __ldcv(reinterpret_cast<const std::uint32_t*>(src + tail) + i);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        Flag(hdr->drained_flag[slot][rank][0]).store(e, cuda::memory_order_release);
        dev_epoch[0] = e;
    }
}

__global__ void __launch_bounds__(kUpThreads)
    fast_reply_kernel(std::uint8_t* base, std::size_t offset, std::size_t stride,
                      const unsigned long long* src, std::size_t count, int rank,
                      std::uint64_t* epochs) {
    auto& hdr      = *reinterpret_cast<FastHostHeader*>(base);
    const int b    = int(blockIdx.x);
    const auto e   = epochs[1 + b] + 1ULL;
    const int slot = int(e & 1ULL);
    const bool ok =
        threadIdx.x != 0 || await_epoch(hdr, hdr.collect_flag[slot][b][0], e > 2 ? e - 2 : 0);
    if (!__syncthreads_and(ok)) { return; }
    auto* dst = reinterpret_cast<uint4*>(base + offset +
                                         (slot * FastDecodeExchange::kMaxRanks + rank) * stride);
    // Each vector keeps its block (and acknowledgement) across batch size changes.
    const std::size_t first = b * blockDim.x + threadIdx.x;
    const std::size_t step  = blockDim.x * gridDim.x;
    for (auto q = first; q < count / 2; q += step) {
        dst[q] = reinterpret_cast<const uint4*>(src)[q];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Flag(hdr.up_flag[slot][rank][b][0]).store(e, cuda::memory_order_release);
        epochs[1 + b] = e;
    }
}

__global__ void __launch_bounds__(kUpThreads)
    fast_collect_kernel(std::uint8_t* base, std::size_t offset, std::size_t stride,
                        FastDecodeExchange::Destinations dst, std::size_t count, std::uint32_t mask,
                        std::uint64_t* epochs) {
    auto& hdr        = *reinterpret_cast<FastHostHeader*>(base);
    const int b      = int(blockIdx.x);
    const auto e     = epochs[1 + b] + 1ULL;
    const int slot   = int(e & 1ULL);
    const unsigned r = threadIdx.x;
    bool ok          = true;
    if (r > 0 && r < FastDecodeExchange::kMaxRanks && ((mask >> r) & 1U)) {
        ok = await_epoch(hdr, hdr.up_flag[slot][r][b][0], e);
    }
    const bool ready        = __syncthreads_and(ok);
    const std::size_t first = b * blockDim.x + threadIdx.x;
    const std::size_t step  = blockDim.x * gridDim.x;
    for (unsigned peer = 1; peer < FastDecodeExchange::kMaxRanks; ++peer) {
        if (!((mask >> peer) & 1U)) { continue; }
        const auto* src = reinterpret_cast<const uint4*>(
            base + offset + (slot * FastDecodeExchange::kMaxRanks + peer) * stride);
        auto* out = reinterpret_cast<uint4*>(dst.parts[peer]);
        for (auto q = first; q < count / 2; q += step) {
            out[q] = ready ? __ldcv(src + q) : uint4{};
        }
    }
    if (!ready) { return; }
    __syncthreads();
    if (threadIdx.x == 0) {
        Flag(hdr.collect_flag[slot][b][0]).store(e, cuda::memory_order_release);
        epochs[1 + b] = e;
    }
}

void destroy_event(cudaEvent_t& ev) noexcept {
    if (ev != nullptr) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
    }
}

} // namespace

FastDecodeExchange::FastDecodeExchange(const DeviceContext& context, std::size_t max_down_bytes,
                                       std::size_t max_up_floats)
    : ranks_(context.size()), max_down_bytes_(round_up_bytes(max_down_bytes, kAlignBytes)),
      max_up_floats_(max_up_floats) {
    if (ranks_ < 2 || ranks_ > kMaxRanks) {
        throw std::invalid_argument("FastDecodeExchange: rank count must be 2..8");
    }
    if (max_down_bytes_ == 0 || max_up_floats_ == 0 || (max_up_floats_ % 4) != 0) {
        throw std::invalid_argument("FastDecodeExchange: invalid buffer dimensions");
    }
    down_buf_offset_ = round_up_bytes(sizeof(FastHostHeader), kAlignBytes);
    down_stride_     = max_down_bytes_;
    up_buf_offset_   = down_buf_offset_ + 2U * down_stride_;
    up_stride_       = round_up_bytes(max_up_floats_ * sizeof(unsigned long long), kAlignBytes);
    const std::size_t total_host_bytes = up_buf_offset_ + 2U * kMaxRanks * up_stride_;

    CUDA_CHECK(
        cudaHostAlloc(&host_mem_, total_host_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    std::memset(host_mem_, 0, total_host_bytes);
    set_timeout(kProbeTimeoutNs);

    try {
        for (std::size_t r = 0; r < ranks_; ++r) {
            devices_[r] = context.rank(r).device;
            DeviceBinding bind(devices_[r]);
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_mem_[r], host_mem_, 0));
            epochs_[r] = DeviceBuffer((1U + kUpBlocks) * sizeof(std::uint64_t));
            epochs_[r].fill(0);
            if (r == 0) {
                CUDA_CHECK(cudaEventCreateWithFlags(&fork_event_, cudaEventDisableTiming));
            } else {
                peer_down_[r] = DeviceBuffer(max_down_bytes_);
                CUDA_CHECK(cudaEventCreateWithFlags(&join_events_[r], cudaEventDisableTiming));
            }
        }
    } catch (...) {
        release_resources();
        throw;
    }
}

FastDecodeExchange::~FastDecodeExchange() {
    cancel();
    release_resources();
}

void FastDecodeExchange::release_resources() noexcept {
    for (std::size_t r = 0; r < ranks_; ++r) {
        auto& event = r == 0 ? fork_event_ : join_events_[r];
        if (!event) { continue; }
        DeviceBinding bind(devices_[r]);
        destroy_event(event);
    }
    if (host_mem_ != nullptr) {
        (void)cudaFreeHost(host_mem_);
        host_mem_ = nullptr;
    }
}

void* FastDecodeExchange::peer_down_buffer(std::size_t rank) const {
    if (rank == 0 || rank >= ranks_) {
        throw std::out_of_range("FastDecodeExchange: invalid peer rank");
    }
    return peer_down_[rank].p;
}

void FastDecodeExchange::begin_pass(cudaStream_t root_stream,
                                    std::span<const cudaStream_t> peer_streams,
                                    std::uint32_t active_peer_mask) {
    {
        DeviceBinding bind(devices_[0]);
        CUDA_CHECK(cudaEventRecord(fork_event_, root_stream));
    }
    for (std::size_t r = 1; r < ranks_; ++r) {
        if (((active_peer_mask >> r) & 1U) == 0U) { continue; }
        DeviceBinding bind(devices_[r]);
        CUDA_CHECK(cudaStreamWaitEvent(peer_streams[r], fork_event_, 0));
    }
}

void FastDecodeExchange::end_pass(cudaStream_t root_stream,
                                  std::span<const cudaStream_t> peer_streams,
                                  std::uint32_t active_peer_mask) {
    for (std::size_t r = 1; r < ranks_; ++r) {
        if (((active_peer_mask >> r) & 1U) == 0U) { continue; }
        DeviceBinding bind(devices_[r]);
        CUDA_CHECK(cudaEventRecord(join_events_[r], peer_streams[r]));
    }
    {
        DeviceBinding bind(devices_[0]);
        for (std::size_t r = 1; r < ranks_; ++r) {
            if (((active_peer_mask >> r) & 1U) == 0U) { continue; }
            CUDA_CHECK(cudaStreamWaitEvent(root_stream, join_events_[r], 0));
        }
    }
}

void FastDecodeExchange::send_down(std::span<const DownPiece> pieces,
                                   std::uint32_t active_peer_mask, cudaStream_t root_stream) {
    if (pieces.empty() || pieces.size() > kMaxDownPieces) {
        throw std::invalid_argument("FastDecodeExchange::send_down: invalid piece count");
    }
    SendDownArgs args{};
    args.piece_count      = static_cast<int>(pieces.size());
    args.active_peer_mask = active_peer_mask;
    args.host_base        = static_cast<std::uint8_t*>(dev_mem_[0]);
    args.down_buf_offset  = down_buf_offset_;
    args.down_stride      = down_stride_;
    args.dev_epoch        = static_cast<std::uint64_t*>(epochs_[0].p);
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].dst_offset + pieces[i].bytes > max_down_bytes_ ||
            (pieces[i].bytes % 4) != 0) {
            throw std::invalid_argument("FastDecodeExchange::send_down: piece out of range");
        }
        args.pieces[i] = pieces[i];
    }
    DeviceBinding bind(devices_[0]);
    fast_send_down_kernel<<<1, kDownThreads, 0, root_stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void* FastDecodeExchange::recv_down(std::size_t rank, std::size_t total_bytes,
                                    cudaStream_t peer_stream) {
    if (rank == 0 || rank >= ranks_ || total_bytes > max_down_bytes_ || (total_bytes % 4) != 0) {
        throw std::invalid_argument("FastDecodeExchange::recv_down: invalid arguments");
    }
    DeviceBinding bind(devices_[rank]);
    fast_recv_down_kernel<<<1, kDownThreads, 0, peer_stream>>>(
        static_cast<std::uint8_t*>(dev_mem_[rank]), down_buf_offset_, down_stride_,
        static_cast<std::uint8_t*>(peer_down_[rank].p), total_bytes, static_cast<int>(rank),
        static_cast<std::uint64_t*>(epochs_[rank].p));
    CUDA_CHECK(cudaGetLastError());
    return peer_down_[rank].p;
}

void FastDecodeExchange::reply_fixed(std::size_t rank, const unsigned long long* fixed,
                                     std::size_t count, cudaStream_t stream) {
    if (rank == 0 || rank >= ranks_ || count > max_up_floats_ || count % 2 != 0 || !fixed ||
        (reinterpret_cast<std::uintptr_t>(fixed) & 15U)) {
        throw std::invalid_argument("FastDecodeExchange::reply_fixed: invalid arguments");
    }
    DeviceBinding bind(devices_[rank]);
    fast_reply_kernel<<<kUpBlocks, kUpThreads, 0, stream>>>(
        static_cast<std::uint8_t*>(dev_mem_[rank]), up_buf_offset_, up_stride_, fixed, count,
        static_cast<int>(rank), static_cast<std::uint64_t*>(epochs_[rank].p));
    CUDA_CHECK(cudaGetLastError());
}

void FastDecodeExchange::collect_fixed(Destinations dst, std::size_t count, std::uint32_t mask,
                                       cudaStream_t stream) {
    if (count > max_up_floats_ || count % 2 != 0) {
        throw std::invalid_argument("FastDecodeExchange::collect_fixed: invalid arguments");
    }
    for (std::size_t r = 1; r < ranks_; ++r) {
        if (!dst.parts[r] || (reinterpret_cast<std::uintptr_t>(dst.parts[r]) & 15U)) {
            throw std::invalid_argument("FastDecodeExchange: missing or misaligned reply buffer");
        }
    }
    DeviceBinding bind(devices_[0]);
    fast_collect_kernel<<<kUpBlocks, kUpThreads, 0, stream>>>(
        static_cast<std::uint8_t*>(dev_mem_[0]), up_buf_offset_, up_stride_, dst, count, mask,
        static_cast<std::uint64_t*>(epochs_[0].p));
    CUDA_CHECK(cudaGetLastError());
}

void FastDecodeExchange::set_timeout(std::uint64_t ns) noexcept {
    static_cast<FastHostHeader*>(host_mem_)->timeout_ns = ns;
}

void FastDecodeExchange::cancel() noexcept {
    Flag(static_cast<FastHostHeader*>(host_mem_)->failed).store(1, cuda::memory_order_release);
}

void FastDecodeExchange::check() const {
    if (Flag(static_cast<FastHostHeader*>(host_mem_)->failed).load(cuda::memory_order_acquire)) {
        throw std::runtime_error(
            "FastDecodeExchange timed out or was cancelled; recreate executor");
    }
}

} // namespace ninfer
