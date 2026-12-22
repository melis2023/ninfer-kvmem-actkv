#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace ninfer::serve {

// The requests a server holds at once (preparing, waiting, running or sending their response) and
// how soon a full one has room again.
class RequestCapacity {
public:
    // The longest Retry-After a client is given: OpenAI's and Anthropic's SDKs ignore a longer one.
    static constexpr std::uint32_t kLongestRetrySeconds = 60;

    explicit RequestCapacity(std::size_t maximum) : maximum_(maximum) {}

    // Takes a place, or returns false when every one is taken.
    [[nodiscard]] bool acquire() {
        std::lock_guard lock(mutex_);
        if (active_ >= maximum_) { return false; }
        ++active_;
        peak_ = std::max(peak_, active_);
        return true;
    }

    // Returns a place that was held for `seconds`.
    void release(double seconds) {
        std::lock_guard lock(mutex_);
        --active_;
        mean_seconds_ =
            mean_seconds_ < 0 ? seconds : mean_seconds_ + (seconds - mean_seconds_) * kNewest;
    }

    [[nodiscard]] std::size_t active() const {
        std::lock_guard lock(mutex_);
        return active_;
    }

    // The most places taken at once.
    [[nodiscard]] std::size_t peak() const {
        std::lock_guard lock(mutex_);
        return peak_;
    }

    // Whole seconds until a full server is expected to free a place. Requests that hold their
    // places for a mean of T seconds leave `maximum` places one every T / maximum seconds. One
    // second before any request has finished.
    [[nodiscard]] std::uint32_t retry_after_seconds() const {
        std::lock_guard lock(mutex_);
        if (mean_seconds_ <= 0 || maximum_ == 0) { return 1; }
        const double next = std::ceil(mean_seconds_ / static_cast<double>(maximum_));
        return static_cast<std::uint32_t>(
            std::clamp(next, 1.0, static_cast<double>(kLongestRetrySeconds)));
    }

private:
    // The newest request's weight in the mean, which so follows about the last eight.
    static constexpr double kNewest = 0.125;

    mutable std::mutex mutex_;
    std::size_t active_ = 0;
    std::size_t peak_   = 0;
    const std::size_t maximum_;
    double mean_seconds_ = -1;
};

} // namespace ninfer::serve
