#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <utility>

namespace ninfer {

// The producer defines the format and the two equivalent schedules. A trace
// holds only dimensions and multiplicities, never operands or graph handles.
struct WorkShape {
    // Nonnegative values are the producer's GGML block numbers.
    static constexpr int bf16 = -1, fp8 = -2, nvfp4 = -3;
    int format, rows, inner, width;
    bool fused;
    bool fp32 = false;
    int stride = 0;
    bool operator==(const WorkShape&) const = default;
};

struct WorkTrace {
    struct Entry {
        WorkShape shape;
        unsigned count;
    };
    std::array<Entry, 32> entries{};
    unsigned size = 0;

    void add(WorkShape shape) noexcept {
        for (unsigned i = 0; i < size; ++i) {
            if (entries[i].shape == shape) {
                ++entries[i].count;
                return;
            }
        }
        if (size < entries.size()) { entries[size++] = {shape, 1}; }
    }
};

struct WorkObserver {
    virtual ~WorkObserver() = default;
    // -1 keeps the existing selection. Zero calls let a capture consult
    // previously qualified decisions without counting it as a replay.
    virtual int select(WorkShape shape, unsigned calls) noexcept = 0;
    static inline thread_local WorkObserver* current = nullptr;
    static inline thread_local WorkTrace* capture = nullptr;

    static int choose(WorkShape shape) noexcept {
        if (!current) { return -1; }
        if (capture) { capture->add(shape); }
        return current->select(shape, capture ? 0 : 1);
    }
};

struct WorkScope {
    explicit WorkScope(WorkObserver* target)
        : previous(std::exchange(WorkObserver::current, target)) {}
    ~WorkScope() { WorkObserver::current = previous; }
    WorkObserver* previous;
};

} // namespace ninfer
