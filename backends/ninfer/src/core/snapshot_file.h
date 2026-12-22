#pragma once

// Session slot files (Engine::save_slot, Engine::restore_slot): a saved session's bytes, then a
// trailer with their size and checksum, which a restore verifies before anything reads the bytes.
//
// A deep session holds gigabytes, so its bytes are hashed, and a file is read, in blocks by several
// threads at once, and memory that a file or a device fills is not zeroed first.

#include "core/snapshot_checksum.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ninfer {

// Host memory whose bytes are indeterminate until somebody writes them; the writers' threads fault
// it in.
class HostBytes {
public:
    HostBytes() = default;
    explicit HostBytes(std::size_t bytes);

    [[nodiscard]] std::uint8_t* data() const noexcept { return data_.get(); }

    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

    [[nodiscard]] std::span<const std::uint8_t> span() const noexcept {
        return {data_.get(), bytes_};
    }

    // The bytes from `offset` on, which keep the whole block alive.
    [[nodiscard]] std::shared_ptr<const std::uint8_t> share(std::size_t offset) const noexcept {
        return {data_, data_.get() + offset};
    }

private:
    std::shared_ptr<std::uint8_t[]> data_;
    std::size_t bytes_ = 0;
};

// A saved session's bytes in file order, as pieces of host memory that stay where they are: the
// metadata a save writes, the block a device's state was copied into, the pinned pages of a context
// cache.
class SnapshotBytes {
public:
    struct Piece {
        std::shared_ptr<const std::uint8_t> data;
        std::size_t bytes = 0;
    };

    void append(std::vector<std::uint8_t> bytes);
    void append(std::shared_ptr<const std::uint8_t> data, std::size_t bytes);
    void append(SnapshotBytes rest);

    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }

    [[nodiscard]] const std::vector<Piece>& pieces() const noexcept { return pieces_; }

private:
    std::vector<Piece> pieces_;
    std::uint64_t size_ = 0;
};

// Runs `work(k)` for every k below `count` on up to `threads` threads, the caller's included, each
// taking the next k as it finishes one. Rethrows the first exception after every thread ended.
void for_each_block(std::size_t count, std::size_t threads,
                    const std::function<void(std::size_t)>& work);

// The threads a copy, hash or read of `bytes` is worth: one per 64 MiB, up to 8 and half the
// host's hardware threads.
[[nodiscard]] std::size_t host_copy_threads(std::uint64_t bytes) noexcept;

// The checksum of a slot file over `bytes`: snapshot_checksum of each kSnapshotBlockBytes block,
// folded in order.
[[nodiscard]] std::uint64_t snapshot_blocks_checksum(const SnapshotBytes& bytes);

// The size of a slot file that holds `bytes`.
[[nodiscard]] std::uint64_t snapshot_file_bytes(std::uint64_t bytes) noexcept;

// Writes a slot file beside `path` and renames it there, so a torn write never shadows a good
// snapshot; returns its size. Throws std::invalid_argument when the file cannot be written.
std::uint64_t write_snapshot_file(const std::filesystem::path& path, const SnapshotBytes& bytes);

// The bytes of a slot file, checked against its trailer. Throws std::invalid_argument when the
// file cannot be read, is no slot file of this build's format or is corrupt.
[[nodiscard]] HostBytes read_snapshot_file(const std::filesystem::path& path);

} // namespace ninfer
