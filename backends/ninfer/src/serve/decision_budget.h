#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::serve {

// One admission history per HTTP server. The input is the sorted list of question indices
// that passed the uncertainty test. Count every question, including confident answers.
// The caller starts generation only after the reservation has completed.
class DecisionBudget {
public:
    DecisionBudget(std::optional<double> share, std::size_t window)
        : share_(share.value_or(1.0)), window_(window) {
        if (!std::isfinite(share_) || share_ < 0 || share_ > 1) {
            throw std::invalid_argument("decision reasoning share must be between 0 and 1");
        }
    }

    void reserve(std::size_t count, std::vector<std::size_t>& candidates) {
        if (share_ == 1) { return; }
        if (share_ == 0) {
            candidates.clear();
            return;
        }
        // Advancing the window once per batch lets a long batch spend every slot at its
        // front and ignores reservations that should still count for its first questions.
        std::lock_guard lock(mutex_);
        std::size_t next = 0, kept = 0;
        for (std::size_t q = 0; q < count; ++q) {
            const bool wants = next < candidates.size() && candidates[next] == q;
            if (wants) { ++next; }
            if (window_ && recent_.size() == window_) {
                used_ -= recent_.front();
                recent_.pop_front();
            }
            const auto length = window_ ? recent_.size() + 1 : ++total_;
            const bool admit = wants && static_cast<double>(used_) <
                                            std::ceil(share_ * static_cast<double>(length) - 1e-9);
            if (window_) { recent_.push_back(admit); }
            if (admit) {
                ++used_;
                candidates[kept++] = q;
            }
        }
        candidates.resize(kept);
    }

private:
    const double share_;
    const std::size_t window_;
    std::mutex mutex_;
    std::deque<std::uint8_t> recent_;
    std::uint64_t total_ = 0, used_ = 0;
};

} // namespace ninfer::serve
