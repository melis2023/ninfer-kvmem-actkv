#include "core/device_readback.h"

#include "core/snapshot_file.h"

#include <cstring>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ninfer {

DeviceReadback::DeviceReadback(const DeviceContext& device, RankStreams streams,
                               std::size_t piece_bytes, std::uint64_t total_bytes)
    : device_(device), streams_(streams), piece_bytes_(piece_bytes) {
    if (piece_bytes == 0) { throw std::invalid_argument("device readback pieces are empty"); }
    const std::size_t threads = host_copy_threads(total_bytes);
    threads_.reserve(threads);
    try {
        for (std::size_t i = 0; i < threads; ++i) {
            threads_.emplace_back([this] { work(); });
        }
    } catch (const std::system_error&) {
        // With fewer threads the rest take more pieces.
        if (threads_.empty()) { throw; }
    }
}

DeviceReadback::~DeviceReadback() {
    {
        std::scoped_lock lock(mutex_);
        closing_ = true;
    }
    jobs_changed_.notify_all();
    for (std::thread& thread : threads_) { thread.join(); }
}

DeviceReadback::Piece& DeviceReadback::take_piece() {
    {
        std::scoped_lock lock(mutex_);
        if (!free_.empty()) {
            Piece* const piece = free_.back();
            free_.pop_back();
            return *piece;
        }
    }
    if (pieces_.size() < piece_limit_) {
        try {
            pieces_.push_back(std::make_unique<Piece>(device_, piece_bytes_));
            return *pieces_.back();
        } catch (const std::runtime_error&) {
            // The host locks no more memory (Windows charges it to the GPU's shared segment): the
            // pieces it did lock carry the rest, slower.
            if (pieces_.empty()) { throw; }
            piece_limit_ = pieces_.size();
        }
    }
    std::unique_lock lock(mutex_);
    progressed_.wait(lock, [&] { return !free_.empty(); });
    Piece* const piece = free_.back();
    free_.pop_back();
    return *piece;
}

void DeviceReadback::read(void* destination, std::size_t bytes,
                          const std::function<void(std::byte* staging)>& issue) {
    if (bytes > piece_bytes_) { throw std::invalid_argument("device readback exceeds its piece"); }
    if (bytes == 0) { return; }
    Piece& piece       = take_piece();
    auto* const memory = static_cast<std::byte*>(piece.memory.data());
    try {
        issue(memory);
    } catch (...) {
        // The copies it did enqueue land in the piece before anybody takes it again.
        piece.landed.record(streams_);
        add(Job{.piece = &piece});
        throw;
    }
    piece.landed.record(streams_);
    add(Job{.destination = destination, .source = memory, .bytes = bytes, .piece = &piece});
}

void DeviceReadback::copy(void* destination, const void* source, std::size_t bytes) {
    if (bytes == 0) { return; }
    add(Job{.destination = destination, .source = source, .bytes = bytes});
}

void DeviceReadback::finish() {
    std::unique_lock lock(mutex_);
    progressed_.wait(lock, [&] { return unfinished_ == 0; });
    if (failure_) { std::rethrow_exception(std::exchange(failure_, nullptr)); }
}

void DeviceReadback::add(Job job) {
    {
        std::scoped_lock lock(mutex_);
        jobs_.push_back(job);
        ++unfinished_;
    }
    jobs_changed_.notify_one();
}

void DeviceReadback::work() {
    std::unique_lock lock(mutex_);
    for (;;) {
        jobs_changed_.wait(lock, [&] { return closing_ || !jobs_.empty(); });
        if (jobs_.empty()) { return; }
        const Job job = jobs_.front();
        jobs_.pop_front();
        lock.unlock();
        std::exception_ptr failure;
        try {
            if (job.piece != nullptr) { job.piece->landed.synchronize(); }
            if (job.bytes != 0) { std::memcpy(job.destination, job.source, job.bytes); }
        } catch (...) { failure = std::current_exception(); }
        lock.lock();
        if (failure && !failure_) { failure_ = failure; }
        if (job.piece != nullptr) { free_.push_back(job.piece); }
        --unfinished_;
        progressed_.notify_all();
    }
}

} // namespace ninfer
