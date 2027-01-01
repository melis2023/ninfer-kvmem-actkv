#pragma once

// An expert map file (core/expert_map.h) as a viewer reads it, for the tests of the caches that
// count in one.

#include "core/expert_map.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test {

struct ExpertMapFile {
    ExpertMap::Header header{};
    std::vector<std::uint64_t> counts;

    explicit ExpertMapFile(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        const std::vector<char> bytes{std::istreambuf_iterator<char>(in), {}};
        if (bytes.size() < sizeof(header)) { throw std::runtime_error("expert map: no file"); }
        std::memcpy(&header, bytes.data(), sizeof(header));
        counts.resize(std::size_t(header.layers) * header.experts * ExpertMap::kServed);
        if (bytes.size() != sizeof(header) + counts.size() * 8 ||
            std::memcmp(header.magic, ExpertMap::kMagic, 8) != 0) {
            throw std::runtime_error("expert map: not a map of its size");
        }
        std::memcpy(counts.data(), bytes.data() + sizeof(header), counts.size() * 8);
    }

    // An expert's counts: cache hits, cache misses, CPU-computed token pairs.
    [[nodiscard]] std::array<std::uint64_t, 3> of(std::size_t layer, std::size_t expert) const {
        const auto* at = &counts.at((layer * header.experts + expert) * ExpertMap::kServed);
        return {at[0], at[1], at[2]};
    }

    [[nodiscard]] std::array<std::uint64_t, 3> sums() const {
        std::array<std::uint64_t, 3> out{};
        for (std::size_t i = 0; i < counts.size(); ++i) { out[i % ExpertMap::kServed] += counts[i]; }
        return out;
    }

    [[nodiscard]] std::uint64_t routes() const {
        const auto all = sums();
        return all[0] + all[1];
    }
};

inline std::filesystem::path expert_map_path() {
    return std::filesystem::temp_directory_path() /
           ("ninfer_qwen4_map_" + std::to_string(std::random_device{}()));
}

} // namespace ninfer::test
