#pragma once

// Host experts that the pinned block could not hold stay in the artifact's files. ExpertFiles reads
// them, several requests at once, and copies them to device memory through a page-locked ring: the
// expert cache's slots and the prompt calls' slot pools take such experts from here and the others
// from the pinned block. The reads use the OS page cache, or with a drive mirror go to both drives
// (core/expert_mirror.h).

#include "artifact/file_io.h"
#include "core/device.h"
#include "core/pinned_memory.h"
#include "core/read_pool.h"
#include "models/qwen4_exp/expert_location.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp {

// Shared positional reads. Each caller owns its queue and destination memory.
class ExpertReader {
public:
    ExpertReader(std::span<const std::filesystem::path> files, const std::filesystem::path& mirror);

    // A piece of an item: at most kPiece bytes of one file, or of the locked block that holds it.
    struct Read {
        std::size_t file     = 0; // an artifact file, or past those a mirror's copy
        std::uint64_t offset = 0;
        std::byte* out       = nullptr;
        std::size_t bytes    = 0;
        const std::byte* source = nullptr; // ExpertLocation::locked: copied from there
    };

    // Appends the reads of an expert's projection into host memory at `out` (copies from the
    // locked block where that holds it), and runs one; any thread may run any read.
    void plan(const ExpertLocation& location, std::byte* out, std::vector<Read>& reads) const;
    void run(const Read& read) const;

private:
    std::vector<std::unique_ptr<artifact::InputFile>> files_;
    std::size_t originals_ = 0;
    bool mirrored_         = false;
};

class ExpertFiles {
public:
    ExpertFiles(DeviceContext& device, std::span<const std::filesystem::path> files,
                const std::filesystem::path& mirror);
    ~ExpertFiles();
    ExpertFiles(const ExpertFiles&)            = delete;
    ExpertFiles& operator=(const ExpertFiles&) = delete;

    // One projection of an expert and where its bytes go.
    struct Item {
        const ExpertLocation* location = nullptr;
        std::byte* target              = nullptr;
    };

    [[nodiscard]] const ExpertReader& reader() const noexcept { return reader_; }

    // Reads `items` and queues their copies to device memory on a stream of `rank`'s own; returns
    // once the last copy is queued. Work queued on `stream` after the call follows the copies.
    // Callers on several threads take turns.
    void copy(std::size_t rank, std::span<const Item> items, cudaStream_t stream);
    // The next copies to `rank`'s memory follow the work queued on `stream` so far.
    void follow(std::size_t rank, cudaStream_t stream);

    [[nodiscard]] std::uint64_t read_bytes() const noexcept;

private:
    // A rank's page-locked ring: one half fills from the files while the other's copies run.
    struct Ring {
        std::unique_ptr<PinnedHostBuffer> memory;
        std::array<cudaEvent_t, 2> copied{};
        cudaEvent_t joined  = nullptr;
        cudaStream_t stream = nullptr;
        std::size_t half    = 0;
    };

    DeviceContext& device_;
    ExpertReader reader_;
    mutable std::mutex mutex_;
    std::vector<Ring> rings_;
    ReadPool pool_;
    std::vector<ExpertReader::Read> reads_;
    std::uint64_t read_bytes_ = 0;
};

} // namespace ninfer::models::qwen4_exp
