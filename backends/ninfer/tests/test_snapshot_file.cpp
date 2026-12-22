// Session slot files (core/snapshot_file.h): the bytes of a snapshot come back whole whatever
// pieces it was given in, and a file that is damaged, cut or no slot file is refused.

#include "core/snapshot_file.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::HostBytes;
using ninfer::kSnapshotBlockBytes;
using ninfer::SnapshotBytes;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::vector<std::uint8_t> noise(std::size_t bytes, std::uint32_t seed) {
    std::mt19937 random(seed);
    std::vector<std::uint8_t> out(bytes);
    for (std::uint8_t& byte : out) { byte = static_cast<std::uint8_t>(random()); }
    return out;
}

// `bytes` in pieces of the given sizes, over and over; every second one lies in a shared block.
SnapshotBytes in_pieces(const std::vector<std::uint8_t>& bytes,
                        const std::vector<std::size_t>& sizes) {
    const HostBytes block(bytes.size());
    std::copy(bytes.begin(), bytes.end(), block.data());
    SnapshotBytes out;
    std::size_t at = 0;
    for (std::size_t i = 0; at < bytes.size(); ++i) {
        const std::size_t count = std::min(sizes[i % sizes.size()], bytes.size() - at);
        if (i % 2 == 0) {
            out.append(std::vector<std::uint8_t>(bytes.begin() + at, bytes.begin() + at + count));
        } else {
            SnapshotBytes part;
            part.append(block.share(at), count);
            out.append(std::move(part));
        }
        at += count;
    }
    return out;
}

bool refused(const std::filesystem::path& path) {
    try {
        (void)ninfer::read_snapshot_file(path);
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

void round_trips(const std::filesystem::path& root) {
    const std::filesystem::path path = root / "slot.bin";
    const std::vector<std::vector<std::size_t>> cuts{
        {std::size_t{1} << 30U},                                 // one piece
        {1, 7, 8, 9, 4093, 100'003},                             // odd ones
        {kSnapshotBlockBytes - 1, 1, 1, kSnapshotBlockBytes, 3}, // at the blocks' ends
    };
    for (const std::size_t bytes : {std::size_t{1}, std::size_t{4099}, kSnapshotBlockBytes,
                                    kSnapshotBlockBytes + 5, 17 * kSnapshotBlockBytes + 12'345}) {
        const std::vector<std::uint8_t> expected = noise(bytes, static_cast<std::uint32_t>(bytes));
        std::uint64_t checksum                   = 0;
        for (std::size_t i = 0; i < cuts.size(); ++i) {
            const std::string name     = std::to_string(bytes) + " bytes, cut " + std::to_string(i);
            const SnapshotBytes pieces = in_pieces(expected, cuts[i]);
            check(pieces.size() == bytes, name + ": size");
            const std::uint64_t sum = ninfer::snapshot_blocks_checksum(pieces);
            check(i == 0 || sum == checksum, name + ": the checksum depends on the pieces");
            checksum                    = sum;
            const std::uint64_t written = ninfer::write_snapshot_file(path, pieces);
            check(written == std::filesystem::file_size(path) &&
                      written == ninfer::snapshot_file_bytes(bytes),
                  name + ": file size");
            const HostBytes read = ninfer::read_snapshot_file(path);
            check(std::ranges::equal(read.span(), expected), name + ": bytes");
        }
    }
    check(std::distance(std::filesystem::directory_iterator(root), {}) == 1,
          "a write leaves no staging file");
}

void damage_is_refused(const std::filesystem::path& root) {
    const std::filesystem::path path = root / "slot.bin";
    const std::size_t bytes          = 2 * kSnapshotBlockBytes + 777;
    (void)ninfer::write_snapshot_file(path, in_pieces(noise(bytes, 3), {bytes}));
    const std::uintmax_t size = std::filesystem::file_size(path);

    const auto flip = [&](std::uintmax_t at) {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekg(static_cast<std::streamoff>(at));
        const char byte = static_cast<char>(file.get() ^ 0x10);
        file.seekp(static_cast<std::streamoff>(at));
        file.put(byte);
    };
    for (const std::uintmax_t at : {std::uintmax_t{0}, std::uintmax_t{kSnapshotBlockBytes},
                                    std::uintmax_t{bytes - 1}, size - 24, size - 1}) {
        flip(at);
        check(refused(path), "a flipped bit at " + std::to_string(at) + " is refused");
        flip(at);
    }
    check(!refused(path), "the repaired file reads again");

    for (const std::uintmax_t cut :
         {size - 1, size - kSnapshotBlockBytes, std::uintmax_t{5}, std::uintmax_t{0}}) {
        std::filesystem::resize_file(path, cut);
        check(refused(path), "a file cut to " + std::to_string(cut) + " bytes is refused");
    }
    check(refused(root / "missing.bin"), "a missing file is refused");
}

void failed_write_keeps_the_old_file(const std::filesystem::path& root) {
    bool threw = false;
    try {
        (void)ninfer::write_snapshot_file(root / "missing" / "slot.bin",
                                          in_pieces(noise(100, 1), {100}));
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a write into a missing directory fails");

    // A directory in the file's place takes no rename.
    const std::filesystem::path taken = root / "taken";
    std::filesystem::create_directories(taken / "inside");
    threw = false;
    try {
        (void)ninfer::write_snapshot_file(taken, in_pieces(noise(100, 1), {100}));
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw && std::filesystem::is_directory(taken / "inside"),
          "a publication that fails leaves what was there");
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
        check(entry.path().filename().string().find(".tmp.") == std::string::npos,
              "a failed write leaves no staging file");
    }
}

} // namespace

int main() {
    try {
        const std::filesystem::path root =
            std::filesystem::temp_directory_path() / "ninfer-snapshot-file-test";
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
        round_trips(root);
        damage_is_refused(root);
        failed_write_keeps_the_old_file(root);
        std::filesystem::remove_all(root);
    } catch (const std::exception& error) {
        std::cerr << "snapshot file test: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "snapshot file: round trips, damage and failed writes ok\n";
    return 0;
}
