#pragma once

// Buffered positioned reads of disk experts on several threads: the copy of a range that the OS page
// cache holds runs on the thread that reads it, and a drive reaches its bandwidth only with several
// requests in flight. FileReadQueue submits such reads from one thread, which then copies every
// cached range itself, and a container's seccomp profile commonly refuses its io_uring.

#include "core/read_pool.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ninfer {

struct FileRead {
    std::size_t file = 0;
    std::uint64_t offset = 0;
    std::span<std::uint8_t> destination;
    // Where host memory already holds the bytes (a locked block, MaterializedArtifact::locked_bytes):
    // they are copied from there instead of read from the file.
    const std::uint8_t* source = nullptr;
};

class FileReadPool {
public:
    // `cpus`: where the threads read; empty: on any (cpu_spin_pool.h: file_pool_place()).
    explicit FileReadPool(std::span<const std::filesystem::path> paths, std::vector<int> cpus = {});
    ~FileReadPool();
    FileReadPool(const FileReadPool&)            = delete;
    FileReadPool& operator=(const FileReadPool&) = delete;

    // The batches that may be under way at once.
    static constexpr std::size_t kBatches = 4;

    // One batch, with none under way: begin() and land().
    void read(std::span<const FileRead> reads,
              const std::function<void(std::size_t)>& landed = {});
    // Hands a batch to the threads, which read it after the batches before, and returns. Output
    // ranges under way must not overlap.
    void begin(std::span<const FileRead> reads);
    // Ends the oldest batch. `landed` runs on the calling thread for each of its reads in turn once
    // the bytes have arrived, while later reads are under way. A failed read or what `landed`
    // throws ends the batch, and no thread writes to its outputs afterwards; the batches behind it
    // stay under way until land() or drop().
    void land(const std::function<void(std::size_t)>& landed = {});
    // Ends every batch under way; reads not begun are left out.
    void drop() noexcept;

    // Whether the last batches came from a drive rather than the page cache.
    [[nodiscard]] bool from_drive() const noexcept { return wide_; }

    // Learns that from `reads` reads of `bytes` in all by other threads, which took `busy_ns` of
    // their time.
    void note(std::size_t bytes, std::size_t reads, std::uint64_t busy_ns);

private:
    struct File;
    struct Part {
        std::size_t read = 0, begin = 0, bytes = 0;
    };

    struct Batch {
        std::vector<FileRead> reads;
        std::vector<Part> parts;
        std::unique_ptr<std::atomic<std::uint32_t>[]> left; // of each read, the parts under way
        std::size_t capacity = 0;
        std::atomic<bool> failed{false}; // the parts not yet begun read nothing
        bool wide         = false;       // begun while the extra threads read
        std::size_t bytes = 0, file_parts = 0; // what comes from the files
        std::atomic<std::uint64_t> busy_ns{0}; // the threads' time in them
    };

    void run(Batch& batch, std::size_t part);

    std::vector<std::unique_ptr<File>> files_;
    std::array<Batch, kBatches> batches_;
    std::size_t oldest_ = 0, under_way_ = 0;
    bool wide_ = false; // the last batches came from a drive
    ReadPool pool_;
};

} // namespace ninfer
