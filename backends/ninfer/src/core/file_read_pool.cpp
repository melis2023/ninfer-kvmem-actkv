#include "core/file_read_pool.h"

#include "core/file_read_error.h"
#include "core/stream_copy.h"
#include "core/windows_read.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef _WIN32
#    include <cerrno>
#    include <cstring>
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace ninfer {
namespace {

// Copies out of the page cache run as fast with 8 threads as with more, in large parts. A drive's
// reads also take the threads' time (new pages, then the copy) and wait, so twice the threads with
// parts half as large keep it busier. Below kDrive bytes a second a batch came from a drive, above
// kCached from the page cache; between them the threads stay as they are.
constexpr std::size_t kThreads = 8, kExtra = 8, kPart = 512ULL << 10, kPage = 4096;
constexpr double kDrive = 10e9, kCached = 12e9;

} // namespace

struct FileReadPool::File {
    std::filesystem::path path;
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;

    explicit File(std::filesystem::path name) : path(std::move(name)) {
        handle = CreateFileW(
            path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("file read pool: cannot open " + path.string() + " (error " +
                                     std::to_string(GetLastError()) + ")");
        }
    }
    ~File() { CloseHandle(handle); }
#else
    int handle = -1;

    explicit File(std::filesystem::path name) : path(std::move(name)) {
        handle = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (handle < 0) {
            throw std::runtime_error("file read pool: cannot open " + path.string() + ": " +
                                     std::strerror(errno));
        }
#    if defined(POSIX_FADV_RANDOM)
        // One request for each whole part, not pieces of the kernel's read-ahead.
        (void)::posix_fadvise(handle, 0, 0, POSIX_FADV_RANDOM);
#    endif
    }
    ~File() { ::close(handle); }
#endif
    File(const File&)            = delete;
    File& operator=(const File&) = delete;

    void read(std::uint64_t offset, std::uint8_t* out, std::size_t bytes) const {
        while (bytes != 0) {
            const std::size_t got = some(offset, out, bytes);
            if (got == 0) { throw FileReadError("file read pool: " + path.string() + " ends early"); }
            offset += got;
            out += got;
            bytes -= got;
        }
    }

private:
    [[nodiscard]] std::size_t some(std::uint64_t offset, std::uint8_t* out,
                                   std::size_t bytes) const {
#ifdef _WIN32
        const auto got = read_overlapped(handle, offset, out, bytes);
        if (!got) {
            throw FileReadError("file read pool: " + path.string() + " read failed (error " +
                                std::to_string(GetLastError()) + ")");
        }
        return *got;
    }
#else
        for (;;) {
            const auto got = ::pread(handle, out, bytes, static_cast<off_t>(offset));
            if (got >= 0) { return static_cast<std::size_t>(got); }
            if (errno == EINTR) { continue; }
            throw FileReadError("file read pool: " + path.string() +
                                " read failed: " + std::strerror(errno));
        }
    }
#endif
};

FileReadPool::FileReadPool(std::span<const std::filesystem::path> paths, std::vector<int> cpus)
    : pool_(kThreads, "file reads", kBatches, kExtra, std::move(cpus)) {
    for (const auto& path : paths) { files_.push_back(std::make_unique<File>(path)); }
}

FileReadPool::~FileReadPool() = default;

void FileReadPool::read(std::span<const FileRead> reads,
                        const std::function<void(std::size_t)>& landed) {
    if (under_way_ != 0) { throw std::logic_error("file read pool: batches are under way"); }
    begin(reads);
    land(landed);
}

void FileReadPool::begin(std::span<const FileRead> reads) {
    if (under_way_ == kBatches) { throw std::logic_error("file read pool: no batch is free"); }
    Batch& batch = batches_[(oldest_ + under_way_) % kBatches];
    if (reads.size() > batch.capacity) {
        batch.left     = std::make_unique<std::atomic<std::uint32_t>[]>(reads.size());
        batch.capacity = reads.size();
    }
    batch.reads.assign(reads.begin(), reads.end());
    batch.parts.clear();
    batch.failed.store(false, std::memory_order_relaxed);
    batch.busy_ns.store(0, std::memory_order_relaxed);
    batch.bytes = batch.file_parts = 0;
    batch.wide                     = wide_;
    const std::size_t most         = wide_ ? kPart / 2 : kPart;
    for (std::size_t i = 0; i < reads.size(); ++i) {
        const auto& read        = reads[i];
        const std::size_t whole = read.destination.size();
        if ((read.source == nullptr && read.file >= files_.size()) ||
            read.offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()) - whole) {
            throw std::invalid_argument("file read pool: invalid file or offset");
        }
        std::uint32_t count = 0;
        for (std::size_t at = 0; at < whole; ++count) {
            // Parts end on a page of the file, so no two threads read the same one.
            const std::size_t room  = most - std::size_t((read.offset + at) % kPage);
            const std::size_t bytes = std::min(room, whole - at);
            batch.parts.push_back({i, at, bytes});
            at += bytes;
        }
        batch.left[i].store(count, std::memory_order_relaxed);
        if (read.source == nullptr) {
            batch.bytes += whole;
            batch.file_parts += count;
        }
    }
    pool_.start(batch.parts.size(), [this, &batch](std::size_t p) { run(batch, p); });
    ++under_way_;
}

void FileReadPool::run(Batch& batch, std::size_t p) {
    const Part& part = batch.parts[p];
    const auto& read = batch.reads[part.read];
    const auto done  = [&] {
        auto& left = batch.left[part.read];
        if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) { left.notify_one(); }
    };
    try {
        if (!batch.failed.load(std::memory_order_relaxed) && read.source != nullptr) {
            stream_copy(read.destination.data() + part.begin, read.source + part.begin, part.bytes);
        } else if (!batch.failed.load(std::memory_order_relaxed)) {
            const auto begun = std::chrono::steady_clock::now();
            files_[read.file]->read(read.offset + part.begin, read.destination.data() + part.begin,
                                    part.bytes);
            const std::chrono::nanoseconds took = std::chrono::steady_clock::now() - begun;
            batch.busy_ns.fetch_add(std::uint64_t(took.count()), std::memory_order_relaxed);
        }
    } catch (...) {
        batch.failed.store(true, std::memory_order_relaxed);
        done();
        throw;
    }
    done();
}

void FileReadPool::land(const std::function<void(std::size_t)>& landed) {
    if (under_way_ == 0) { throw std::logic_error("file read pool: no batch is under way"); }
    Batch& batch     = batches_[oldest_];
    const auto leave = [&] {
        oldest_ = (oldest_ + 1) % kBatches;
        --under_way_;
        if (batch.parts.empty()) { return; } // the pool holds no batch without parts
        pool_.finish();
        // Batches begun at the other width or cut short say nothing.
        if (batch.wide == wide_ && !batch.failed.load(std::memory_order_relaxed)) {
            note(batch.bytes, batch.file_parts, batch.busy_ns.load(std::memory_order_relaxed));
        }
    };
    try {
        for (std::size_t i = 0; landed && i < batch.reads.size(); ++i) {
            for (auto left = batch.left[i].load(std::memory_order_acquire); left != 0;
                 left      = batch.left[i].load(std::memory_order_acquire)) {
                batch.left[i].wait(left, std::memory_order_acquire);
            }
            if (batch.failed.load(std::memory_order_relaxed)) { break; }
            if (!batch.reads[i].destination.empty()) { landed(i); }
        }
    } catch (...) {
        batch.failed.store(true, std::memory_order_relaxed);
        try {
            leave();
        } catch (...) {}
        throw;
    }
    leave();
}

void FileReadPool::note(std::size_t bytes, std::size_t reads, std::uint64_t busy_ns) {
    if (reads < kThreads) { return; } // a few say nothing
    // As many threads read as there are reads, at most all of them.
    const std::size_t threads = std::min(reads, wide_ ? kThreads + kExtra : kThreads);
    const bool wide =
        double(bytes) * double(threads) < (wide_ ? kCached : kDrive) * double(busy_ns) * 1e-9;
    if (wide != wide_) { pool_.widen(wide_ = wide); }
}

void FileReadPool::drop() noexcept {
    for (std::size_t i = 0; i < under_way_; ++i) {
        batches_[(oldest_ + i) % kBatches].failed.store(true, std::memory_order_relaxed);
    }
    while (under_way_ != 0) {
        try {
            land();
        } catch (...) {}
    }
}

} // namespace ninfer
