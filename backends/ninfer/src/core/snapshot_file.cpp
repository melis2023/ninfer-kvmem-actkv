#include "core/snapshot_file.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace ninfer {
namespace {

// The last bytes of a slot file.
struct Trailer {
    char magic[8]          = {'N', 'I', 'N', 'F', 'S', 'U', 'M', '2'};
    std::uint64_t bytes    = 0; // before the trailer
    std::uint64_t checksum = 0;
};

static_assert(sizeof(Trailer) == 24);

[[nodiscard]] std::size_t blocks_of(std::uint64_t bytes) noexcept {
    return static_cast<std::size_t>((bytes + kSnapshotBlockBytes - 1) / kSnapshotBlockBytes);
}

// The checksum of the blocks' hashes.
[[nodiscard]] std::uint64_t fold(const std::vector<std::uint64_t>& hashes) noexcept {
    SnapshotChecksum sum;
    sum.add({reinterpret_cast<const std::uint8_t*>(hashes.data()),
             hashes.size() * sizeof(std::uint64_t)});
    return sum.finish();
}

[[nodiscard]] std::uint64_t hash_block(std::span<const std::uint8_t> bytes) noexcept {
    SnapshotChecksum sum;
    sum.add(bytes);
    return sum.finish();
}

// Written first at its own name.
[[nodiscard]] std::filesystem::path staging_path(const std::filesystem::path& path) {
    // With the thread's number, so concurrent writers of one path never share a file.
    return std::filesystem::path(path).concat(
        ".tmp." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
}

} // namespace

HostBytes::HostBytes(std::size_t bytes)
    : data_(std::make_shared_for_overwrite<std::uint8_t[]>(bytes)), bytes_(bytes) {}

void SnapshotBytes::append(std::vector<std::uint8_t> bytes) {
    if (bytes.empty()) { return; }
    const auto held         = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
    const std::size_t count = held->size();
    append(std::shared_ptr<const std::uint8_t>(held, held->data()), count);
}

void SnapshotBytes::append(std::shared_ptr<const std::uint8_t> data, std::size_t bytes) {
    if (bytes == 0) { return; }
    pieces_.push_back(Piece{std::move(data), bytes});
    size_ += bytes;
}

void SnapshotBytes::append(SnapshotBytes rest) {
    pieces_.insert(pieces_.end(), std::make_move_iterator(rest.pieces_.begin()),
                   std::make_move_iterator(rest.pieces_.end()));
    size_ += rest.size_;
}

void for_each_block(std::size_t count, std::size_t threads,
                    const std::function<void(std::size_t)>& work) {
    std::atomic<std::size_t> next{0};
    std::mutex mutex;
    std::exception_ptr failure;
    const auto run = [&] {
        try {
            for (std::size_t k = next.fetch_add(1); k < count; k = next.fetch_add(1)) { work(k); }
        } catch (...) {
            next.store(count);
            std::scoped_lock lock(mutex);
            if (!failure) { failure = std::current_exception(); }
        }
    };
    std::vector<std::thread> helpers;
    try {
        for (std::size_t i = 1; i < std::min(threads, count); ++i) { helpers.emplace_back(run); }
    } catch (const std::system_error&) {
        // With fewer threads the rest take more blocks.
    }
    run();
    for (std::thread& helper : helpers) { helper.join(); }
    if (failure) { std::rethrow_exception(failure); }
}

std::size_t host_copy_threads(std::uint64_t bytes) noexcept {
    const std::size_t host = std::max(1U, std::thread::hardware_concurrency() / 2U);
    return std::clamp<std::size_t>(static_cast<std::size_t>(bytes >> 26U), 1,
                                   std::min<std::size_t>(host, 8));
}

std::uint64_t snapshot_blocks_checksum(const SnapshotBytes& bytes) {
    const std::vector<SnapshotBytes::Piece>& pieces = bytes.pieces();
    std::vector<std::uint64_t> ends(pieces.size());
    std::uint64_t end = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) { ends[i] = end += pieces[i].bytes; }
    std::vector<std::uint64_t> hashes(blocks_of(bytes.size()));
    for_each_block(hashes.size(), host_copy_threads(bytes.size()), [&](std::size_t k) {
        SnapshotChecksum sum;
        std::uint64_t at         = std::uint64_t{k} * kSnapshotBlockBytes;
        const std::uint64_t stop = std::min<std::uint64_t>(at + kSnapshotBlockBytes, bytes.size());
        auto i = static_cast<std::size_t>(std::ranges::upper_bound(ends, at) - ends.begin());
        for (; at < stop; ++i) {
            const std::uint64_t begin = ends[i] - pieces[i].bytes;
            const std::uint64_t last  = std::min(stop, ends[i]);
            sum.add({pieces[i].data.get() + (at - begin), static_cast<std::size_t>(last - at)});
            at = last;
        }
        hashes[k] = sum.finish();
    });
    return fold(hashes);
}

std::uint64_t snapshot_file_bytes(std::uint64_t bytes) noexcept { return bytes + sizeof(Trailer); }

std::uint64_t write_snapshot_file(const std::filesystem::path& path, const SnapshotBytes& bytes) {
    const std::filesystem::path staging = staging_path(path);
    const auto give_up                  = [&](const std::string& why) {
        std::error_code ignored;
        std::filesystem::remove(staging, ignored);
        throw std::invalid_argument(why);
    };
    {
        // One thread writes, since a file system takes one writer of a file at a time, while
        // others hash.
        Trailer trailer{.bytes = bytes.size()};
        std::exception_ptr failure;
        std::ofstream file(staging, std::ios::binary | std::ios::trunc);
        std::thread hasher([&] {
            try {
                trailer.checksum = snapshot_blocks_checksum(bytes);
            } catch (...) { failure = std::current_exception(); }
        });
        for (const SnapshotBytes::Piece& piece : bytes.pieces()) {
            if (!file) { break; }
            file.write(reinterpret_cast<const char*>(piece.data.get()),
                       static_cast<std::streamsize>(piece.bytes));
        }
        hasher.join();
        if (failure) {
            file.close();
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
            std::rethrow_exception(failure);
        }
        file.write(reinterpret_cast<const char*>(&trailer), sizeof(trailer));
        file.close();
        if (!file) { give_up("failed to write session snapshot file"); }
    }
    std::error_code error;
    std::filesystem::rename(staging, path, error);
    if (error) { give_up("failed to publish session snapshot file: " + error.message()); }
    return snapshot_file_bytes(bytes.size());
}

HostBytes read_snapshot_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) { throw std::invalid_argument("session snapshot file is unavailable"); }
    const std::streamoff size = file.tellg();
    Trailer trailer;
    const Trailer expected;
    if (size < static_cast<std::streamoff>(sizeof(trailer)) ||
        !file.seekg(size - static_cast<std::streamoff>(sizeof(trailer))) ||
        !file.read(reinterpret_cast<char*>(&trailer), sizeof(trailer)) ||
        std::memcmp(trailer.magic, expected.magic, sizeof(trailer.magic)) != 0 ||
        trailer.bytes != static_cast<std::uint64_t>(size) - sizeof(trailer)) {
        throw std::invalid_argument(
            "file is not a session snapshot of this NInfer version, or is truncated");
    }
    file.close();

    HostBytes out(static_cast<std::size_t>(trailer.bytes));
    std::vector<std::uint64_t> hashes(blocks_of(trailer.bytes));
    for_each_block(hashes.size(), host_copy_threads(trailer.bytes), [&](std::size_t k) {
        // Each block through a stream of its own, so the threads' positions are apart.
        std::ifstream part(path, std::ios::binary);
        const std::size_t at    = k * kSnapshotBlockBytes;
        const std::size_t count = std::min(kSnapshotBlockBytes, out.size() - at);
        if (!part.seekg(static_cast<std::streamoff>(at)) ||
            !part.read(reinterpret_cast<char*>(out.data() + at),
                       static_cast<std::streamsize>(count))) {
            throw std::invalid_argument("failed to read session snapshot file");
        }
        hashes[k] = hash_block({out.data() + at, count});
    });
    if (fold(hashes) != trailer.checksum) {
        throw std::invalid_argument("session snapshot is corrupt: checksum mismatch");
    }
    return out;
}

} // namespace ninfer
