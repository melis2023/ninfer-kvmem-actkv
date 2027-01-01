#pragma once

#include "core/host_pages.h"

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ninfer {

// Pins blocks of host memory on a thread of its own, one after another in the order asked, so that
// a cache grows while requests run and none of them waits for its pages (HostPages::allocate_pinned).
// It refuses a block that would leave the host less than 1 GiB of available memory. The owner calls
// from one thread.
class HostPageFeeder {
public:
    // `bind` makes the owner's device current on the thread.
    explicit HostPageFeeder(std::function<void()> bind);
    // Finishes the block in progress and forgets the others.
    ~HostPageFeeder();
    HostPageFeeder(const HostPageFeeder&)            = delete;
    HostPageFeeder& operator=(const HostPageFeeder&) = delete;

    void ask(std::size_t bytes);

    // Bytes asked for and not taken yet.
    [[nodiscard]] std::size_t outstanding() const;

    // The blocks pinned so far, in the order asked, waiting until they hold at least `bytes`, all
    // of what was asked arrived, or the host refused a block.
    [[nodiscard]] std::vector<std::unique_ptr<HostPages>> take(std::size_t bytes = 0);

    // Forgets the blocks not begun and waits for the one in progress.
    void cancel();

    // Whether the host refused a block since the last call. The blocks asked after it are forgotten.
    [[nodiscard]] bool refused();

private:
    void run(const std::function<void()>& bind);

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::size_t> wanted_;
    std::vector<std::unique_ptr<HostPages>> ready_;
    std::size_t outstanding_ = 0;
    std::size_t ready_bytes_ = 0;
    bool busy_               = false;
    bool refused_            = false;
    bool stop_               = false;
    std::thread thread_;
};

} // namespace ninfer
