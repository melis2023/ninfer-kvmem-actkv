#include "models/qwen4_exp/expert_files.h"

#include "core/device_wait.h"
#include "core/expert_mirror.h"
#include "core/file_read_error.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::size_t kHalf = 64ULL << 20;
// Reads in flight at once, and the bytes of one: an NVMe drive reaches its bandwidth only with
// several requests queued, and a page cache's copies only on several threads.
constexpr std::size_t kThreads = 8;
constexpr std::size_t kPiece   = 512ULL << 10;

} // namespace

class ExpertFiles::File {
public:
    explicit File(const std::filesystem::path& path) {
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("expert files: cannot open " + path.string());
        }
#else
        descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor_ < 0) {
            throw std::runtime_error("expert files: cannot open " + path.string() + ": " +
                                     std::strerror(errno));
        }
#    if defined(POSIX_FADV_RANDOM)
        (void)::posix_fadvise(descriptor_, 0, 0, POSIX_FADV_RANDOM);
#    endif
#endif
    }

    ~File() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) { CloseHandle(handle_); }
#else
        if (descriptor_ >= 0) { ::close(descriptor_); }
#endif
    }

    File(const File&)            = delete;
    File& operator=(const File&) = delete;

    void read(std::uint64_t offset, std::byte* out, std::size_t bytes) const {
        while (bytes > 0) {
#ifdef _WIN32
            OVERLAPPED at{};
            at.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
            at.OffsetHigh = static_cast<DWORD>(offset >> 32U);
            DWORD done    = 0;
            if (!ReadFile(handle_, out, static_cast<DWORD>(bytes), &done, &at) || done == 0) {
                throw FileReadError("expert files: read failed");
            }
#else
            const ssize_t done = ::pread(descriptor_, out, bytes, static_cast<off_t>(offset));
            if (done < 0 && errno == EINTR) { continue; }
            if (done <= 0) {
                throw FileReadError(std::string("expert files: read failed: ") +
                                    (done < 0 ? std::strerror(errno) : "end of file"));
            }
#endif
            out += done;
            offset += static_cast<std::uint64_t>(done);
            bytes -= static_cast<std::size_t>(done);
        }
    }

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int descriptor_ = -1;
#endif
};

ExpertFiles::ExpertFiles(DeviceContext& device, std::span<const std::filesystem::path> files,
                         const std::filesystem::path& mirror)
    : device_(device), originals_(files.size()), rings_(device.size()),
      pool_(kThreads, "expert files") {
    for (const auto& path : files) { files_.push_back(std::make_unique<File>(path)); }
    for (const auto& path : expert_mirror_files(files, mirror)) {
        files_.push_back(std::make_unique<File>(path));
        mirrored_ = true;
    }
    for (std::size_t rank = 0; rank < rings_.size(); ++rank) {
        RankBinding bind(device_, rank);
        Ring& ring  = rings_[rank];
        ring.memory = std::make_unique<PinnedHostBuffer>(2 * kHalf);
        for (cudaEvent_t& event : ring.copied) {
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ring.joined, cudaEventDisableTiming));
        CUDA_CHECK(cudaStreamCreateWithFlags(&ring.stream, cudaStreamNonBlocking));
    }
}

ExpertFiles::~ExpertFiles() {
    for (std::size_t rank = 0; rank < rings_.size(); ++rank) {
        const Ring& ring = rings_[rank];
        RankBinding bind(device_, rank);
        (void)ninfer::wait_for_stream(ring.stream);
        cudaStreamDestroy(ring.stream);
        for (const cudaEvent_t event : ring.copied) { cudaEventDestroy(event); }
        cudaEventDestroy(ring.joined);
    }
}

void ExpertFiles::plan(const ExpertLocation& location, std::byte* out,
                       std::vector<Read>& reads) const {
    for (const auto& run : location.runs) {
        const std::size_t file =
            run.file + (mirrored_ && expert_mirror_copy(run.offset) == 1 ? originals_ : 0);
        for (std::uint64_t at = 0; at < run.bytes;) {
            const std::size_t bytes = std::size_t(std::min<std::uint64_t>(kPiece, run.bytes - at));
            reads.push_back({file, run.offset + at, out, bytes});
            out += bytes;
            at += bytes;
        }
    }
}

void ExpertFiles::run(const Read& read) const {
    files_.at(read.file)->read(read.offset, read.out, read.bytes);
}

void ExpertFiles::follow(std::size_t rank, cudaStream_t stream) {
    std::lock_guard lock(mutex_);
    RankBinding bind(device_, rank);
    const Ring& own = rings_.at(rank);
    CUDA_CHECK(cudaEventRecord(own.joined, stream));
    CUDA_CHECK(cudaStreamWaitEvent(own.stream, own.joined, 0));
}

void ExpertFiles::copy(std::size_t rank, std::span<const Item> items, cudaStream_t stream) {
    if (items.empty()) { return; }
    std::lock_guard lock(mutex_);
    RankBinding bind(device_, rank);
    Ring& own = rings_.at(rank);
    struct Copy {
        std::byte* target       = nullptr;
        const std::byte* source = nullptr;
        std::size_t bytes       = 0;
    };
    std::vector<Copy> copies;
    for (std::size_t next = 0; next < items.size();) {
        // The half's copies of two turns ago have left it.
        CUDA_CHECK(ninfer::wait_for_event(own.copied[own.half]));
        std::byte* const base = static_cast<std::byte*>(own.memory->data()) + own.half * kHalf;
        std::size_t used      = 0;
        reads_.clear();
        copies.clear();
        for (; next < items.size(); ++next) {
            const Item& item        = items[next];
            const std::size_t bytes = std::size_t(item.location->bytes);
            if (bytes > kHalf) { throw std::logic_error("expert files: an expert exceeds the ring"); }
            if (used + bytes > kHalf) { break; }
            plan(*item.location, base + used, reads_);
            // Neighbours in device memory make one copy.
            if (!copies.empty() && copies.back().target + copies.back().bytes == item.target) {
                copies.back().bytes += bytes;
            } else {
                copies.push_back({item.target, base + used, bytes});
            }
            used += bytes;
        }
        try {
            pool_.run(reads_.size(), [this](std::size_t i) { run(reads_[i]); });
        } catch (...) {
            // The caller gives the targets away: the copies queued so far leave them first.
            (void)ninfer::wait_for_stream(own.stream);
            throw;
        }
        read_bytes_ += used;
        for (const Copy& copy : copies) {
            CUDA_CHECK(cudaMemcpyAsync(copy.target, copy.source, copy.bytes, cudaMemcpyHostToDevice,
                                       own.stream));
        }
        CUDA_CHECK(cudaEventRecord(own.copied[own.half], own.stream));
        own.half ^= 1U;
    }
    CUDA_CHECK(cudaEventRecord(own.joined, own.stream));
    CUDA_CHECK(cudaStreamWaitEvent(stream, own.joined, 0));
}

std::uint64_t ExpertFiles::read_bytes() const noexcept {
    std::lock_guard lock(mutex_);
    return read_bytes_;
}

} // namespace ninfer::models::qwen4_exp
