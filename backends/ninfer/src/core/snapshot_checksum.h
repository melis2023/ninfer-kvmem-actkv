#pragma once

// Integrity check of a session slot file (core/snapshot_file.h). A bit flip that keeps every length
// and domain valid would otherwise restore silently corrupted KV or state. Word-wise, so a multi-GB
// snapshot hashes at memory speed, and over blocks of kSnapshotBlockBytes, whose hashes are folded
// in order, so several threads can share the work; not cryptographic, since the files are trusted
// local state and the threat is corruption, not tampering.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace ninfer {

inline constexpr std::size_t kSnapshotBlockBytes = std::size_t{8} << 20U;

// The hash of a byte sequence given in parts of any size.
class SnapshotChecksum {
public:
    void add(std::span<const std::uint8_t> bytes) noexcept {
        total_ += bytes.size();
        while (held_ != 0 && !bytes.empty()) {
            word_[held_++] = bytes.front();
            bytes          = bytes.subspan(1);
            if (held_ == sizeof(word_)) { take(word_); }
        }
        for (; bytes.size() >= sizeof(word_); bytes = bytes.subspan(sizeof(word_))) {
            take(bytes.data());
        }
        for (const std::uint8_t byte : bytes) { word_[held_++] = byte; }
    }

    // A last part of a word counts padded with zeros, and the length with it.
    [[nodiscard]] std::uint64_t finish() noexcept {
        if (held_ != 0) {
            std::memset(word_ + held_, 0, sizeof(word_) - held_);
            take(word_);
        }
        const std::uint64_t total = total_;
        take(reinterpret_cast<const std::uint8_t*>(&total));
        return hash_;
    }

private:
    void take(const std::uint8_t* bytes) noexcept {
        std::uint64_t word = 0;
        std::memcpy(&word, bytes, sizeof(word));
        hash_ = (hash_ ^ word) * 0xff51afd7ed558ccdULL;
        hash_ ^= hash_ >> 32U;
        held_ = 0;
    }

    std::uint64_t hash_  = 0x9e3779b97f4a7c15ULL;
    std::uint64_t total_ = 0;
    std::uint8_t word_[sizeof(std::uint64_t)]{};
    std::size_t held_ = 0;
};

} // namespace ninfer
