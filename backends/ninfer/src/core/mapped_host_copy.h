#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer {

class DeviceBuffer;
struct DeviceContext;
class PinnedHostBuffer;

// Whether the driver model queues a device's memory copies behind one another whatever their
// streams: WDDM, which is every Windows build and, through /dev/dxg, a Linux build under WSL2.
// There a copy a stream queued behind a kernel that waits for a host worker also holds back that
// worker's own copies on another stream, so the two wait for each other. Work that puts a
// host-to-device copy behind such a wait uses MappedHostBuffer instead where this is true. The
// device layer defines it (device_wait.cu): its watch asks too, and that archive links alone.
[[nodiscard]] bool serialized_copy_queue() noexcept;

// Expert graphs must not wait for work on a stream that can share their queue. This also covers
// pre-Ampere devices and reduced CUDA connection limits. The driver's memory model is separate.
[[nodiscard]] bool constrained_expert_copies(int compute_capability) noexcept;
[[nodiscard]] bool constrained_expert_copies(const DeviceContext& device);

// Copies `bytes` to `destination`, memory of the current device, with a kernel on `stream`.
// `source` is pinned host memory at its device address (cudaHostGetDevicePointer). The kernel reads
// the host bytes when it runs, as a queued cudaMemcpyAsync does, but it waits for no copy of
// another stream.
void copy_from_mapped(void* destination, const void* source, std::size_t bytes,
                      cudaStream_t stream);
// Loads that kernel on the current device. A load waits for the device, so a first launch must not
// come while a kernel there waits for the host.
void load_mapped_copy();

// Pinned host memory that every device also maps into its address space, so a kernel reads it in
// place: its copy to device memory is an exact, capturable kernel launch on the compute queue.
class MappedHostBuffer {
public:
    explicit MappedHostBuffer(std::size_t bytes);
    ~MappedHostBuffer();
    MappedHostBuffer(const MappedHostBuffer&)            = delete;
    MappedHostBuffer& operator=(const MappedHostBuffer&) = delete;

    [[nodiscard]] void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    // Copies the first `bytes` to `destination`, memory of the current device, with a kernel on
    // `stream`. The kernel reads the host bytes when it runs, as a queued cudaMemcpyAsync does.
    void copy_to_device(void* destination, std::size_t bytes, cudaStream_t stream) const;

private:
    void* data_       = nullptr;
    std::size_t size_ = 0;
};

// Whether a host service's copies for a replayed graph run in that graph (SegmentCopies) instead of
// on the copy engine:
// NINFER_MISS_COPY_KERNEL=0|1 forces either copy for A/B runs and diagnosis; else where a replayed
// graph may wait on the device for the service (`device_waits`) and either its queues are constrained
// or that graph has a branch beside its wait (`branches`): the device work the service
// submitted for an expert's admission then never finished, with its table patch as a kernel and as
// copy-engine copies alike (Qwen3.8-Flash-Next and Qwen4-35B-A3B host experts beside the weight
// read-ahead, RTX 5090, Linux, CUDA 13.4). Without CUDA Graphs only the host waits for the
// service, so no copy-engine copy can sit behind a device-side wait.
[[nodiscard]] bool copy_kernel_default(bool device_waits, bool constrained,
                                       bool branches = false);

// A non-blocking stream of the least priority for such a service's copies on the current device.
[[nodiscard]] cudaStream_t create_copy_stream();

// Lists of copies that kernels of the consumer's own stream run once the host has published them,
// so the host submits no device work and waits for none: where serialized_copy_queue() holds, a
// copy the host submitted while a replayed graph waited on the device for that host never ran, by
// the copy engine as by kernel (#357, #444). A launch reads its sources in place when it runs:
// device memory, or pinned host memory at its device address. It is a small fixed grid whose blocks
// stride over the segments, which run in no particular order. The segment list is pinned host
// memory; one host thread at a time uses it.
class SegmentCopies {
public:
    // Up to `capacity` segments a list. `stream`: an idle one, on which the constructor launches
    // the kernels once, so a lazy load never waits for a graph's device-side wait.
    SegmentCopies(cudaStream_t stream, std::size_t capacity);
    ~SegmentCopies();
    SegmentCopies(const SegmentCopies&)            = delete;
    SegmentCopies& operator=(const SegmentCopies&) = delete;

    // `bytes` from `source` to `target`, or zeros without a source, in the next list. Throws past
    // the capacity.
    void queue(void* target, const void* source, std::uint64_t bytes);
    // A new list, once the launches of the published ones have ended.
    void restart() noexcept;
    // The segment list's pinned bytes.
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

    // Publishes the segments queued since the last restart as `request`. The list stays the
    // launch's until that has ended: restart only after the consumer waited for it, or once
    // taken(request).
    void publish(std::uint64_t request) noexcept;
    // Enqueues on `stream` (capturable) a wait of one thread, which reads the word `*word` when it
    // runs (pinned or device memory written before it), and a copy of 32 blocks: nothing when the
    // word is 0, else the wait ends once the request `*word * stride + index` is published, and the
    // copy copies its segments. Several launches of one list with other indices take its requests
    // in turn.
    void launch_published(cudaStream_t stream, const std::uint32_t* word, std::uint32_t stride = 1,
                          std::uint32_t index = 0) const;
    // Whether the launch that takes the published `request` has ended.
    [[nodiscard]] bool taken(std::uint64_t request) const noexcept;
    // The device time of the last published launch that copied, in microseconds, once every
    // block of it ended; negative before.
    [[nodiscard]] double published_microseconds() const noexcept;

private:
    std::size_t capacity_ = 0, count_ = 0;
    std::uint64_t widest_ = 0;
    std::unique_ptr<PinnedHostBuffer> segments_;
    // A published list's words: the host's (request, count, widest) and the device's times.
    std::unique_ptr<PinnedHostBuffer> published_;
    // The published request the wait hands its copy (device memory).
    std::unique_ptr<DeviceBuffer> header_;
};

} // namespace ninfer
