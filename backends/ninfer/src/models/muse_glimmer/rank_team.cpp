#include "models/muse_glimmer/rank_team.h"

#include "core/device_launch.h"

#include <stdexcept>
#include <utility>

namespace ninfer::models::muse_glimmer {

RankTeam::RankTeam(const DeviceContext& context, const TensorParallelExchangeOptions& exchange)
    : context_(context) {
    const std::size_t ranks = context.size();
    if (ranks < 2) { throw std::invalid_argument("a rank team needs two ranks or more"); }
    for (std::size_t r = 0; r < ranks; ++r) { streams_.push_back(context.rank(r).stream); }
    exchange_ = std::make_unique<TensorParallelExchange>(context, exchange);
    for (auto& kind : marks_) {
        kind.resize(ranks);
        for (std::size_t r = 0; r < ranks; ++r) {
            const RankBinding bind(context, r);
            for (cudaEvent_t& event : kind[r]) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
        }
    }
    pending_.assign(ranks, nullptr);
    votes_.assign(ranks, 0);
    for (std::size_t r = 1; r < ranks; ++r) {
        threads_.emplace_back([this, r] { work_loop(r); });
    }
}

RankTeam::~RankTeam() {
    {
        const std::lock_guard lock(mutex_);
        stop_ = true;
    }
    jobs_.notify_all();
    for (std::thread& thread : threads_) { thread.join(); }
    for (auto& kind : marks_) {
        for (std::size_t r = 0; r < kind.size(); ++r) {
            const RankBinding bind(context_, r);
            for (cudaEvent_t event : kind[r]) {
                if (event != nullptr) { cudaEventDestroy(event); }
            }
        }
    }
}

void RankTeam::work_loop(std::size_t rank) {
    const RankBinding bind(context_, rank);
    std::uint64_t seen = 0;
    for (;;) {
        const std::function<void(std::size_t)>* work = nullptr;
        {
            std::unique_lock lock(mutex_);
            jobs_.wait(lock, [&] { return stop_ || job_ != seen; });
            if (stop_) { return; }
            seen = job_;
            work = work_;
        }
        std::exception_ptr error;
        try {
            (*work)(rank);
        } catch (const Aborted&) {
        } catch (...) { error = std::current_exception(); }
        finish(error);
    }
}

void RankTeam::finish(std::exception_ptr error) {
    const std::lock_guard lock(mutex_);
    if (error) {
        if (!error_) { error_ = error; }
        failed_ = true;
        meeting_.notify_all();
    }
    if (++done_ == ranks()) { finished_.notify_all(); }
}

void RankTeam::run(const std::function<void(std::size_t)>& work) {
    {
        const std::lock_guard lock(mutex_);
        work_    = &work;
        done_    = 0;
        arrived_ = 0;
        failed_  = false;
        error_   = nullptr;
        ++job_;
    }
    jobs_.notify_all();
    std::exception_ptr error;
    try {
        const RankBinding bind(context_, 0);
        work(0);
    } catch (const Aborted&) {
    } catch (...) { error = std::current_exception(); }
    finish(error);
    std::unique_lock lock(mutex_);
    finished_.wait(lock, [&] { return done_ == ranks(); });
    work_ = nullptr;
    if (error_) { std::rethrow_exception(error_); }
}

void RankTeam::meet(std::size_t rank, const std::function<void()>& once) {
    (void)rank;
    std::unique_lock lock(mutex_);
    if (failed_) { throw Aborted{}; }
    const std::uint64_t meeting = meetings_;
    if (++arrived_ == ranks()) {
        arrived_ = 0;
        if (once) {
            try {
                once();
            } catch (...) {
                failed_ = true;
                meeting_.notify_all();
                throw;
            }
        }
        ++meetings_;
        meeting_.notify_all();
        return;
    }
    meeting_.wait(lock, [&] { return meetings_ != meeting || failed_; });
    if (meetings_ == meeting) { throw Aborted{}; }
}

bool RankTeam::all(std::size_t rank, bool value) {
    votes_[rank] = value ? 1 : 0;
    bool result  = true;
    meet(rank, [&] {
        for (const char vote : votes_) { result = result && vote != 0; }
        votes_.assign(ranks(), char(result ? 1 : 0));
    });
    // Every rank reads the outcome the meeting wrote before the next one can change it.
    return votes_[rank] != 0;
}

float* RankTeam::partial(std::size_t rank) const {
    return exchange_->partial(rank, exchanges_ % TensorParallelExchange::kSlots);
}

void RankTeam::exchange(std::size_t rank, float* out, std::int64_t count,
                        std::size_t contributors) {
    pending_[rank] = out;
    meet(rank, [&] {
        const std::size_t slot  = exchanges_ % TensorParallelExchange::kSlots;
        const std::size_t bytes = std::size_t(count) * sizeof(float);
        constexpr auto sum      = TensorParallelSum::StoreFp32;
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->publish(r, slot, r < contributors ? bytes : 0, pending_[r], stream(r), sum);
        }
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->reduce(r, slot, pending_[r], count, contributors, stream(r), sum);
        }
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->complete(r, slot, pending_[r], count, stream(r), sum);
        }
        ++exchanges_;
    });
}

void RankTeam::broadcast(std::size_t rank, void* buffer, std::size_t bytes) {
    const std::size_t copy = broadcasts_ % 2;
    pending_[rank]         = buffer;
    auto& marks            = marks_[kBroadcast];
    if (rank == 0) { CUDA_CHECK(cudaEventRecord(marks[0][copy], stream(0))); }
    meet(rank, [&] { ++broadcasts_; });
    if (rank != 0) {
        CUDA_CHECK(cudaStreamWaitEvent(stream(rank), marks[0][copy], 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(buffer, context_.rank(rank).device, pending_[0],
                                       context_.rank(0).device, bytes, stream(rank)));
        CUDA_CHECK(cudaEventRecord(marks[rank][copy], stream(rank)));
    }
    meet(rank);
    if (rank == 0) {
        for (std::size_t r = 1; r < ranks(); ++r) {
            CUDA_CHECK(cudaStreamWaitEvent(stream(0), marks[r][copy], 0));
        }
    }
}

void RankTeam::fork(std::size_t rank) {
    const std::size_t copy = forks_ % 2;
    auto& marks            = marks_[kFork];
    if (rank == 0) { CUDA_CHECK(cudaEventRecord(marks[0][copy], stream(0))); }
    meet(rank, [&] { ++forks_; });
    if (rank != 0) { CUDA_CHECK(cudaStreamWaitEvent(stream(rank), marks[0][copy], 0)); }
}

void RankTeam::join(std::size_t rank) {
    const std::size_t copy = joins_ % 2;
    auto& marks            = marks_[kJoin];
    if (rank != 0) { CUDA_CHECK(cudaEventRecord(marks[rank][copy], stream(rank))); }
    meet(rank, [&] { ++joins_; });
    if (rank == 0) {
        for (std::size_t r = 1; r < ranks(); ++r) {
            CUDA_CHECK(cudaStreamWaitEvent(stream(0), marks[r][copy], 0));
        }
    }
}

void RankTeam::serial_join() {
    const std::size_t copy = serials_++ % 2;
    auto& marks            = marks_[kSerial];
    for (std::size_t r = 1; r < ranks(); ++r) {
        const RankBinding bind(context_, r);
        CUDA_CHECK(cudaEventRecord(marks[r][copy], stream(r)));
    }
    const RankBinding bind(context_, 0);
    for (std::size_t r = 1; r < ranks(); ++r) {
        CUDA_CHECK(cudaStreamWaitEvent(stream(0), marks[r][copy], 0));
    }
}

} // namespace ninfer::models::muse_glimmer
