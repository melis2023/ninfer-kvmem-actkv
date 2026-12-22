#include "core/file_read_pool.h"

#include "core/file_read_error.h"
#include "core/stream_copy.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <cstring>
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace ninfer {
namespace {

constexpr std::size_t kThreads = 8, kPart = 512ULL << 10, kPage = 4096;

} // namespace

struct FileReadPool::File {
    std::filesystem::path path;
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;

    explicit File(std::filesystem::path name) : path(std::move(name)) {
        // Overlapped: reads of a synchronous handle run one after another.
        handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                             nullptr);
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
        struct Event {
            HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ~Event() {
                if (handle != nullptr) { CloseHandle(handle); }
            }
        };
        static thread_local const Event event;
        OVERLAPPED position{};
        position.Offset     = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32U);
        position.hEvent     = event.handle;
        DWORD got           = 0;
        if (event.handle == nullptr) { fail(GetLastError()); }
        if (!ReadFile(handle, out, static_cast<DWORD>(bytes), nullptr, &position)) {
            const DWORD error = GetLastError();
            if (error == ERROR_HANDLE_EOF) { return 0; }
            if (error != ERROR_IO_PENDING) { fail(error); }
        }
        if (!GetOverlappedResult(handle, &position, &got, TRUE)) {
            const DWORD error = GetLastError();
            if (error == ERROR_HANDLE_EOF) { return 0; }
            fail(error);
        }
        return got;
    }

    [[noreturn]] void fail(DWORD error) const {
        throw FileReadError("file read pool: " + path.string() + " read failed (error " +
                            std::to_string(error) + ")");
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

FileReadPool::FileReadPool(std::span<const std::filesystem::path> paths)
    : pool_(kThreads, "file reads") {
    for (const auto& path : paths) { files_.push_back(std::make_unique<File>(path)); }
}

FileReadPool::~FileReadPool() = default;

void FileReadPool::read(std::span<const FileRead> reads,
                        const std::function<void(std::size_t)>& landed) {
    if (reads.size() > capacity_) {
        left_     = std::make_unique<std::atomic<std::uint32_t>[]>(reads.size());
        capacity_ = reads.size();
    }
    parts_.clear();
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
            const std::size_t room  = kPart - std::size_t((read.offset + at) % kPage);
            const std::size_t bytes = std::min(room, whole - at);
            parts_.push_back({i, at, bytes});
            at += bytes;
        }
        left_[i].store(count, std::memory_order_relaxed);
    }
    std::atomic<bool> failed{false};
    pool_.start(parts_.size(), [&](std::size_t p) {
        const Part& part = parts_[p];
        const auto& read = reads[part.read];
        const auto done  = [&] {
            auto& left = left_[part.read];
            if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) { left.notify_one(); }
        };
        try {
            if (!failed.load(std::memory_order_relaxed) && read.source != nullptr) {
                stream_copy(read.destination.data() + part.begin, read.source + part.begin,
                            part.bytes);
            } else if (!failed.load(std::memory_order_relaxed)) {
                files_[read.file]->read(read.offset + part.begin,
                                        read.destination.data() + part.begin, part.bytes);
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            done();
            throw;
        }
        done();
    });
    try {
        for (std::size_t i = 0; landed && i < reads.size(); ++i) {
            for (auto left = left_[i].load(std::memory_order_acquire); left != 0;
                 left      = left_[i].load(std::memory_order_acquire)) {
                left_[i].wait(left, std::memory_order_acquire);
            }
            if (failed.load(std::memory_order_relaxed)) { break; }
            if (!reads[i].destination.empty()) { landed(i); }
        }
    } catch (...) {
        failed.store(true, std::memory_order_relaxed); // the parts not yet begun read nothing
        try {
            pool_.finish();
        } catch (...) {}
        throw;
    }
    pool_.finish();
}

} // namespace ninfer
