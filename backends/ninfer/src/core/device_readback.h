#pragma once

// Copies gigabytes of device memory into ordinary host memory, for a caller that keeps the bytes
// longer than it may keep memory page-locked (a session slot file). The driver's own copy into
// pageable memory moves them through one thread, which also faults in memory nobody wrote: 1.6
// GiB/s on an EPYC host with an RTX 3090 at PCIe 4.0 x8, where eight threads behind a ring of eight
// page-locked pieces reach 7 GiB/s.

#include "core/device.h"
#include "core/pinned_memory.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ninfer {

class DeviceReadback {
public:
    // Pieces hold `piece_bytes` each. `total_bytes` is about what the caller will copy and sets the
    // number of threads. The device copies go on `streams`, one stream of each rank of `device`.
    DeviceReadback(const DeviceContext& device, RankStreams streams, std::size_t piece_bytes,
                   std::uint64_t total_bytes);
    // Waits for everything issued.
    ~DeviceReadback();

    DeviceReadback(const DeviceReadback&)            = delete;
    DeviceReadback& operator=(const DeviceReadback&) = delete;

    [[nodiscard]] std::size_t piece_bytes() const noexcept { return piece_bytes_; }

    // `issue(staging)` enqueues the device copies that fill the first `bytes` (at most
    // piece_bytes()) of a page-locked piece; they reach `destination` by the time finish() returns.
    // Waits while every piece is in use. What `issue` throws reaches the caller.
    void read(void* destination, std::size_t bytes,
              const std::function<void(std::byte* staging)>& issue);

    // A copy between host addresses on the same threads. `source` stays as it is until finish().
    void copy(void* destination, const void* source, std::size_t bytes);

    // Waits for every copy; rethrows the first failure of one.
    void finish();

private:
    static constexpr std::size_t kMaximumPieces = 8;

    struct Piece {
        Piece(const DeviceContext& device, std::size_t bytes) : memory(bytes), landed(device) {}

        PinnedHostBuffer memory;
        RankFenceSet landed;
    };

    struct Job {
        void* destination  = nullptr;
        const void* source = nullptr;
        std::size_t bytes  = 0;
        Piece* piece       = nullptr; // whose copies land before it starts and which it frees
    };

    [[nodiscard]] Piece& take_piece();
    void add(Job job);
    void work();

    const DeviceContext& device_;
    RankStreams streams_;
    std::size_t piece_bytes_;
    std::size_t piece_limit_ = kMaximumPieces;
    std::vector<std::unique_ptr<Piece>> pieces_;

    std::mutex mutex_;
    std::condition_variable jobs_changed_;
    std::condition_variable progressed_;
    std::deque<Job> jobs_;
    std::vector<Piece*> free_;
    std::size_t unfinished_ = 0;
    bool closing_           = false;
    std::exception_ptr failure_;
    std::vector<std::thread> threads_;
};

} // namespace ninfer
