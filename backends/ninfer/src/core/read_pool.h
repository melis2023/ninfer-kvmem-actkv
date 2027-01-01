#pragma once

// Blocking reads of local files reach a drive's bandwidth only with several requests in flight. A
// few threads run batches of indexed reads: start() hands a batch to them and returns, finish()
// runs what is left of the oldest batch on the calling thread too, waits for the rest and rethrows
// its first failure. A pool made for several batches takes the next one while the last reads of the
// one before are under way, so its threads do not wait for each batch's slowest read. Extra threads
// read along while widen(true) holds: a drive wants more requests than copies from RAM do. The
// threads keep to the CPUs `cpus`, where given.

#include "core/worker_group.h"

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <vector>

namespace ninfer {

class ReadPool {
public:
    // The name says which pool a misuse came from; nothing reads it otherwise.
    explicit ReadPool(std::size_t threads, const char* name = "read pool", std::size_t batches = 1,
                      std::size_t extra = 0, std::vector<int> cpus = {});
    ~ReadPool();
    ReadPool(const ReadPool&)            = delete;
    ReadPool& operator=(const ReadPool&) = delete;

    // Starts read(i) for every i < count, after the reads of the batches before. Fewer than the
    // pool's batches may be unfinished. A batch without reads needs no finish().
    void start(std::size_t count, std::function<void(std::size_t)> read);
    void finish();
    // Whether the extra threads take reads of the batches started from now on.
    void widen(bool wide);
    // start() and finish().
    void run(std::size_t count, std::function<void(std::size_t)> read);

private:
    struct Batch {
        std::function<void(std::size_t)> read;
        std::size_t count     = 0;
        std::size_t next      = 0;
        std::size_t remaining = 0;
        std::exception_ptr failure;
    };

    void work(bool extra, const std::vector<int>& cpus);
    // The oldest batch with reads not begun; none: null.
    [[nodiscard]] Batch* open();
    // Runs the batch's next read without the lock.
    void take(Batch& batch, std::unique_lock<std::mutex>& lock);

    std::mutex mutex_;
    std::condition_variable ready_, more_, done_; // more_: the extra threads' ready_
    std::deque<Batch> batches_; // a batch keeps its address while others come and go
    bool stop_ = false, wide_ = false;
    std::size_t threads_; // of the workers, those that are not extra
    const char* name_;
    std::size_t most_;
    WorkerGroup<> workers_{mutex_, stop_, ready_, &more_};
};

} // namespace ninfer
