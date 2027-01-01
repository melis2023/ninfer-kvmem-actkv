#include "core/host_page_feeder.h"

#include "core/host_memory.h"

#include <exception>
#include <stdexcept>
#include <utility>

namespace ninfer {
namespace {

// What a growing cache leaves of the host's available memory.
constexpr std::size_t kHostRoomBytes = std::size_t{1} << 30;

std::unique_ptr<HostPages> pin_within_host_room(std::size_t bytes) {
    const auto available = available_host_memory_bytes();
    if (available && (*available < kHostRoomBytes || *available - kHostRoomBytes < bytes)) {
        throw std::runtime_error("the host has no room for more pinned memory");
    }
    return HostPages::allocate_pinned(bytes);
}

} // namespace

HostPageFeeder::HostPageFeeder(std::function<void()> bind)
    : thread_([this, bind = std::move(bind)] { run(bind); }) {}

HostPageFeeder::~HostPageFeeder() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

void HostPageFeeder::ask(std::size_t bytes) {
    {
        std::lock_guard lock(mutex_);
        wanted_.push_back(bytes);
        outstanding_ += bytes;
    }
    changed_.notify_all();
}

std::size_t HostPageFeeder::outstanding() const {
    std::lock_guard lock(mutex_);
    return outstanding_;
}

std::vector<std::unique_ptr<HostPages>> HostPageFeeder::take(std::size_t bytes) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] {
        return ready_bytes_ >= bytes || refused_ || (wanted_.empty() && !busy_);
    });
    outstanding_ -= std::exchange(ready_bytes_, 0);
    return std::exchange(ready_, {});
}

void HostPageFeeder::cancel() {
    std::unique_lock lock(mutex_);
    for (const std::size_t bytes : wanted_) { outstanding_ -= bytes; }
    wanted_.clear();
    changed_.wait(lock, [&] { return !busy_; });
}

bool HostPageFeeder::refused() {
    std::lock_guard lock(mutex_);
    return std::exchange(refused_, false);
}

void HostPageFeeder::run(const std::function<void()>& bind) {
    bool bound = true;
    try {
        if (bind) { bind(); }
    } catch (const std::exception&) { bound = false; }
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock, [&] { return stop_ || !wanted_.empty(); });
        if (stop_) { return; }
        const std::size_t bytes = wanted_.front();
        wanted_.pop_front();
        std::unique_ptr<HostPages> block;
        if (bound) {
            busy_ = true;
            lock.unlock();
            try {
                block = pin_within_host_room(bytes);
            } catch (const std::exception&) { block.reset(); }
            lock.lock();
            busy_ = false;
        }
        if (block) {
            ready_.push_back(std::move(block));
            ready_bytes_ += bytes;
        } else {
            refused_ = true;
            outstanding_ -= bytes;
            for (const std::size_t later : wanted_) { outstanding_ -= later; }
            wanted_.clear();
        }
        changed_.notify_all();
    }
}

} // namespace ninfer
