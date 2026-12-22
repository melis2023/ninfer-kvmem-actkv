#include "models/qwen4_exp/expert_files.h"

#include "artifact/schema.h"
#include "core/device_wait.h"
#include "core/expert_mirror.h"
#include "core/file_read_error.h"
#include "core/stream_copy.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::size_t kHalf = 64ULL << 20;
// Reads in flight at once, and the bytes of one: an NVMe drive reaches its bandwidth only with
// several requests queued, and a page cache's copies only on several threads.
constexpr std::size_t kThreads = 8;
#ifdef _WIN32
// An A3B IQ4 projection (544 or 576 KiB) fits in a single overlapped read.
constexpr std::size_t kPiece = 1ULL << 20;
#else
constexpr std::size_t kPiece = 512ULL << 10;
#endif

} // namespace

ExpertReader::ExpertReader(std::span<const std::filesystem::path> files,
                           const std::filesystem::path& mirror)
    : originals_(files.size()) {
    const auto open = [&](const std::filesystem::path& path) {
        using artifact::InputFile;
        files_.push_back(std::make_unique<InputFile>(path, InputFile::Access::Random));
    };
    for (const auto& path : files) { open(path); }
    for (const auto& path : expert_mirror_files(files, mirror)) {
        open(path);
        mirrored_ = true;
    }
}

ExpertFiles::ExpertFiles(DeviceContext& device, std::span<const std::filesystem::path> files,
                         const std::filesystem::path& mirror)
    : device_(device), reader_(files, mirror), rings_(device.size()),
      pool_(kThreads, "expert files") {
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

void ExpertReader::plan(const ExpertLocation& location, std::byte* out,
                        std::vector<Read>& reads) const {
    if (location.locked != nullptr) {
        for (std::uint64_t at = 0; at < location.bytes;) {
            const std::size_t bytes =
                std::size_t(std::min<std::uint64_t>(kPiece, location.bytes - at));
            reads.push_back({0, 0, out + at, bytes, location.locked + at});
            at += bytes;
        }
        return;
    }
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

void ExpertReader::run(const Read& read) const {
    if (read.source != nullptr) {
        stream_copy(read.out, read.source, read.bytes);
        return;
    }
    try {
        files_.at(read.file)->read_exact(read.offset, {read.out, read.bytes});
    } catch (const artifact::ArtifactError& error) { throw FileReadError(error.what()); }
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
            reader_.plan(*item.location, base + used, reads_);
            // Neighbours in device memory make one copy.
            if (!copies.empty() && copies.back().target + copies.back().bytes == item.target) {
                copies.back().bytes += bytes;
            } else {
                copies.push_back({item.target, base + used, bytes});
            }
            used += bytes;
        }
        try {
            pool_.run(reads_.size(), [this](std::size_t i) { reader_.run(reads_[i]); });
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
