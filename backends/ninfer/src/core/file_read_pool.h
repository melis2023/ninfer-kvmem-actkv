#pragma once

// Buffered positioned reads of disk experts on several threads: the copy of a range that the OS page
// cache holds runs on the thread that reads it, and a drive reaches its bandwidth only with several
// requests in flight. FileReadQueue submits such reads from one thread, which then copies every
// cached range itself, and a container's seccomp profile commonly refuses its io_uring.

#include "core/read_pool.h"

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
    explicit FileReadPool(std::span<const std::filesystem::path> paths);
    ~FileReadPool();
    FileReadPool(const FileReadPool&)            = delete;
    FileReadPool& operator=(const FileReadPool&) = delete;

    // One batch at a time. Output ranges must not overlap. `landed` runs on the calling thread for
    // every read in turn once its bytes have arrived, while later reads are under way. A failed
    // read or what `landed` throws ends the batch; no thread writes to an output afterwards.
    void read(std::span<const FileRead> reads,
              const std::function<void(std::size_t)>& landed = {});

private:
    struct File;
    struct Part {
        std::size_t read = 0, begin = 0, bytes = 0;
    };

    std::vector<std::unique_ptr<File>> files_;
    std::vector<Part> parts_;
    std::unique_ptr<std::atomic<std::uint32_t>[]> left_; // of each read, the parts under way
    std::size_t capacity_ = 0;
    ReadPool pool_;
};

} // namespace ninfer
