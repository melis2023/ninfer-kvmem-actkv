#pragma once

// A pool's last member, after everything a worker can touch. If the owner fails
// to construct, its destructor does not run. This member still wakes and joins
// all the threads that started, while their queues and stop flag are alive.

#include "core/thread_batch.h"

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <utility>

namespace ninfer {

template<class Flag = bool>
class WorkerGroup {
public:
    WorkerGroup(std::mutex& mutex, Flag& stopping, std::condition_variable& ready,
                std::condition_variable* extra = nullptr)
        : mutex_(mutex), stopping_(stopping), ready_(ready), extra_(extra) {}

    ~WorkerGroup() { stop(); }
    WorkerGroup(const WorkerGroup&)            = delete;
    WorkerGroup& operator=(const WorkerGroup&) = delete;

    void reserve(std::size_t count) { threads_.reserve(count); }
    [[nodiscard]] std::size_t size() const noexcept { return threads_.size(); }

    template<class Task>
    void start(Task&& task) {
        threads_.start(std::forward<Task>(task));
    }

    // Some owners must drain their workers before publishing the final state.
    void stop() noexcept {
        if (threads_.size() == 0) { return; }
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        if (extra_) { extra_->notify_all(); }
        threads_.join();
    }

private:
    std::mutex& mutex_;
    Flag& stopping_;
    std::condition_variable& ready_;
    std::condition_variable* extra_;
    ThreadBatch threads_;
};

} // namespace ninfer
