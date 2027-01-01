#include "core/read_pool.h"

#include "core/cpu_spin_pool.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {

ReadPool::ReadPool(std::size_t threads, const char* name, std::size_t batches, std::size_t extra,
                   std::vector<int> cpus)
    : threads_(threads), name_(name), most_(batches) {
    for (std::size_t i = 0; i < threads + extra; ++i) {
        workers_.start([this, i, cpus] { work(i >= threads_, cpus); });
    }
}

ReadPool::~ReadPool() = default;

void ReadPool::widen(bool wide) {
    std::lock_guard lock(mutex_);
    wide_ = wide;
}

void ReadPool::start(std::size_t count, std::function<void(std::size_t)> read) {
    bool wide = false;
    {
        std::lock_guard lock(mutex_);
        if (batches_.size() >= most_) {
            throw std::logic_error(std::string("ReadPool: the previous batch has not finished (") +
                                   name_ + ", " + std::to_string(batches_.front().remaining) +
                                   " of " + std::to_string(batches_.front().count) + " left)");
        }
        if (count == 0) { return; }
        batches_.push_back({std::move(read), count, 0, count, nullptr});
        wide = wide_;
    }
    // As many workers as the batch has indices: the rest would wake only to find none left.
    if (count >= threads_) {
        ready_.notify_all();
        if (wide && count > threads_) { more_.notify_all(); }
    } else {
        for (std::size_t i = 0; i < count; ++i) { ready_.notify_one(); }
    }
}

void ReadPool::finish() {
    std::unique_lock lock(mutex_);
    if (batches_.empty()) { return; }
    Batch& batch = batches_.front();
    while (batch.next < batch.count) { take(batch, lock); }
    done_.wait(lock, [&] { return batch.remaining == 0; });
    const std::exception_ptr failure = batch.failure;
    batches_.pop_front();
    if (failure) { std::rethrow_exception(failure); }
}

void ReadPool::run(std::size_t count, std::function<void(std::size_t)> read) {
    start(count, std::move(read));
    finish();
}

ReadPool::Batch* ReadPool::open() {
    for (Batch& batch : batches_) {
        if (batch.next < batch.count) { return &batch; }
    }
    return nullptr;
}

void ReadPool::take(Batch& batch, std::unique_lock<std::mutex>& lock) {
    const std::size_t index = batch.next++;
    lock.unlock();
    std::exception_ptr failure;
    try {
        batch.read(index);
    } catch (...) { failure = std::current_exception(); }
    lock.lock();
    if (failure && !batch.failure) { batch.failure = failure; }
    if (--batch.remaining == 0) { done_.notify_all(); }
}

void ReadPool::work(bool extra, const std::vector<int>& cpus) {
    if (!cpus.empty()) { keep_on(cpus); }
    std::unique_lock lock(mutex_);
    for (;;) {
        Batch* batch = nullptr;
        (extra ? more_ : ready_).wait(lock, [&] {
            return stop_ || ((!extra || wide_) && (batch = open()) != nullptr);
        });
        if (stop_) { return; }
        take(*batch, lock);
    }
}

} // namespace ninfer
