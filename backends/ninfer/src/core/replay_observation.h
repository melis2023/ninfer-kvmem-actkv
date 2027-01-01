#pragma once

#include <atomic>

namespace ninfer {

// Captures can still consult a qualified schedule after demand
// collection ends. A replay has no route choice left to make.
inline thread_local const std::atomic<bool>* replay_enabled = nullptr;
inline thread_local bool observing_replay = false;

inline bool replay_observed() noexcept {
    return !replay_enabled || replay_enabled->load(std::memory_order_relaxed);
}

} // namespace ninfer
