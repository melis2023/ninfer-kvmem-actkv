#pragma once

// Tensor parallelism of Muse Glimmer (LoadOptions::tensor_split). Each rank runs its share of an
// Executor call on a host thread of its own, through the same code one device runs; the ranks meet
// where a block's output projection needs every rank's partial, and at the forks and joins of their
// streams. Rank 0 runs on the caller's thread.
//
// At a meeting the last rank to arrive issues what the meeting does on every rank's stream (an
// exchange: every rank's publish, then every rank's reduce and complete, in the order
// core/tensor_parallel.h requires), and then every rank goes on. The ranks call the meetings in the
// same order, since each runs the same calls on the same sequences. A rank that fails releases the
// others: each throws at its next meeting, and run() rethrows the first failure.
//
// Events alternate between two copies, so a rank records one again only after a later meeting,
// which every other rank reaches after its wait on the earlier record.

#include "core/device.h"
#include "core/tensor_parallel.h"

#include <cuda_runtime.h>

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ninfer::models::muse_glimmer {

class RankTeam {
public:
    RankTeam(const DeviceContext& context, const TensorParallelExchangeOptions& exchange);
    ~RankTeam();
    RankTeam(const RankTeam&)            = delete;
    RankTeam& operator=(const RankTeam&) = delete;

    [[nodiscard]] std::size_t ranks() const noexcept { return streams_.size(); }
    [[nodiscard]] const TensorParallelExchange& exchange() const noexcept { return *exchange_; }

    // Runs work(rank) for every rank at once, each with its device current, and returns once all
    // have returned; rethrows the first failure.
    void run(const std::function<void(std::size_t)>& work);

    // The meetings, which every rank calls in the same order inside run().
    // Waits for every rank; `once` runs on one thread before any rank goes on.
    void meet(std::size_t rank, const std::function<void()>& once = {});
    // Whether `value` holds on every rank.
    [[nodiscard]] bool all(std::size_t rank, bool value);
    // Where `rank` writes its FP32 partial of the next exchange.
    [[nodiscard]] float* partial(std::size_t rank) const;
    // Stores the sum of the partials ranks [0, contributors) wrote, `count` FP32 values, at `out` on
    // every rank (TensorParallelSum::StoreFp32), each rank's `out` its own.
    void exchange(std::size_t rank, float* out, std::int64_t count, std::size_t contributors);
    // Rank 0's `bytes` at its `buffer`, written on its stream, into every other rank's `buffer`;
    // rank 0's stream goes on once every copy has read them.
    void broadcast(std::size_t rank, void* buffer, std::size_t bytes);
    // Every other rank's stream waits for what rank 0's stream holds so far.
    void fork(std::size_t rank);
    // Rank 0's stream waits for what every other rank's stream holds so far.
    void join(std::size_t rank);
    // The same on the caller's thread outside run(), after work issued rank by rank.
    void serial_join();

private:
    struct Aborted {};

    [[nodiscard]] cudaStream_t stream(std::size_t rank) const { return streams_[rank]; }
    void work_loop(std::size_t rank);
    void finish(std::exception_ptr error);

    const DeviceContext& context_;
    std::vector<cudaStream_t> streams_;
    std::unique_ptr<TensorParallelExchange> exchange_;
    std::size_t exchanges_ = 0;
    // Per kind, rank and copy: rank 0's records that the others wait for (a fork, a broadcast's
    // source) and each other rank's that rank 0 waits for (a join, a broadcast's copy).
    enum Kind : std::size_t { kFork, kJoin, kBroadcast, kSerial, kKinds };
    std::array<std::vector<std::array<cudaEvent_t, 2>>, kKinds> marks_;
    std::size_t forks_ = 0, joins_ = 0, broadcasts_ = 0, serials_ = 0;
    // What each rank brings to the meeting in progress.
    std::vector<void*> pending_;
    std::vector<char> votes_;

    std::mutex mutex_;
    std::condition_variable meeting_, jobs_, finished_;
    std::size_t arrived_ = 0, done_ = 0;
    std::uint64_t meetings_ = 0, job_ = 0;
    bool failed_ = false, stop_ = false;
    std::exception_ptr error_;
    const std::function<void(std::size_t)>* work_ = nullptr;
    std::vector<std::thread> threads_;
};

} // namespace ninfer::models::muse_glimmer
