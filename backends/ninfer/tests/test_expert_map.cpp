// The expert map's file (core/expert_map.h) as a viewer sees it, on either platform. No device: the
// counts a delivery puts there are test_expert_delivery.cu's.
#include "core/expert_map.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

using ninfer::ExpertMap;
namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) { return; }
    ++failures;
    std::printf("FAIL: %s\n", what);
}

std::vector<char> bytes_of(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

std::uint64_t count(const std::vector<char>& bytes, std::size_t cell) {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data() + sizeof(ExpertMap::Header) + cell * 8, 8);
    return value;
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path directory =
        fs::temp_directory_path() /
        ("ninfer-expert-map-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(directory);
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ignored; fs::remove_all(path, ignored); }
    } cleanup{directory};
    const auto file            = directory / "map";
    constexpr std::size_t kLayers = 3, kExperts = 5;
    constexpr std::size_t kCells = kLayers * kExperts * ExpertMap::kServed;

    check(ExpertMap::path_of(file, 0) == file, "the first device's file is not the path given");
    check(ExpertMap::path_of(file, 2).filename() == "map.2", "a further device's file name");
    {
        const auto map = ExpertMap::create(file, 0, kLayers, kExperts);
        check(map != nullptr, "no map at a free path");
        if (!map) { return 1; }
        auto bytes = bytes_of(file); // read while the server holds it
        check(bytes.size() == sizeof(ExpertMap::Header) + kCells * 8, "the file's size");
        if (bytes.size() != sizeof(ExpertMap::Header) + kCells * 8) { return 1; }
        ExpertMap::Header header{};
        std::memcpy(&header, bytes.data(), sizeof(header));
        check(std::memcmp(header.magic, "NINFXMAP", 8) == 0 && header.version == 1 &&
                  header.layers == kLayers && header.experts == kExperts && header.pid != 0 &&
                  header.calls == 0 && header.rank == 0,
              "the header");
        bool zero = true;
        for (std::size_t c = 0; c < kCells; ++c) { zero = zero && count(bytes, c) == 0; }
        check(zero, "a new map's counts are not zero");

        map->add(0, 0, ExpertMap::Served::Cached, 7);
        map->add(2, 4, ExpertMap::Served::Cpu, 0xffffffffU);
        map->add(2, 4, ExpertMap::Served::Cpu, 1);
        map->add(1, 3, ExpertMap::Served::Missed, 9);
        map->end_call();
        bytes = bytes_of(file);
        std::memcpy(&header, bytes.data(), sizeof(header));
        std::uint64_t sum = 0;
        for (std::size_t c = 0; c < kCells; ++c) { sum += count(bytes, c); }
        check(header.calls == 1 && count(bytes, 0) == 7 && count(bytes, (1 * 5 + 3) * 3 + 1) == 9 &&
                  count(bytes, kCells - 1) == (1ULL << 32) && sum == (1ULL << 32) + 16,
              "a count is not in its own cell, or not 64 bits wide");

        map->reset();
        bytes = bytes_of(file);
        std::memcpy(&header, bytes.data(), sizeof(header));
        sum = header.calls;
        for (std::size_t c = 0; c < kCells; ++c) { sum += count(bytes, c); }
        check(sum == 0 && header.layers == kLayers, "a reset map's counts are not zero");

        // Concurrent writers (e.g. cache lookups and CPU miss workers) lose no updates.
        constexpr int kThreads = 4, kIters = 1000;
        std::vector<std::thread> writers;
        for (int t = 0; t < kThreads; ++t) {
            writers.emplace_back([&] {
                for (int i = 0; i < kIters; ++i) {
                    map->add(1, 2, ExpertMap::Served::Missed, 1);
                    map->add(1, 2, ExpertMap::Served::Cpu, 2);
                    map->end_call();
                }
            });
        }
        for (auto& w : writers) { w.join(); }
        bytes = bytes_of(file);
        std::memcpy(&header, bytes.data(), sizeof(header));
        const std::size_t cell = (1 * kExperts + 2) * ExpertMap::kServed;
        check(header.calls == std::uint64_t(kThreads * kIters) &&
                  count(bytes, cell + 1) == std::uint64_t(kThreads * kIters) &&
                  count(bytes, cell + 2) == std::uint64_t(2 * kThreads * kIters),
              "concurrent updates lost a count");
    }
    check(!fs::exists(file), "the map outlived its server");
    {
        const auto second = ExpertMap::create(file, 1, kLayers, kExperts);
        ExpertMap::Header header{};
        const auto bytes = bytes_of(directory / "map.1");
        if (bytes.size() >= sizeof(header)) { std::memcpy(&header, bytes.data(), sizeof(header)); }
        check(second && header.rank == 1 && !fs::exists(file), "the second device's map");
    }
    {
        // What a killed server leaves behind.
        std::ofstream(file, std::ios::binary) << "NINFXMAP and old counts";
        const auto map = ExpertMap::create(file, 0, kLayers, kExperts);
        check(map && bytes_of(file).size() == sizeof(ExpertMap::Header) + kCells * 8,
              "an old map was not replaced");
    }
    {
        // Two servers with one path: the later one takes it where the platform lets it, and the
        // earlier one's exit leaves the later one's file.
        auto first        = ExpertMap::create(file, 0, kLayers, kExperts);
        const auto second = ExpertMap::create(file, 0, kLayers, kExperts);
        first->add(0, 0, ExpertMap::Served::Cached, 1);
        first.reset();
        check(fs::exists(file) == (second != nullptr), "a server removed another one's map");
    }
    check(!fs::exists(file), "a map stayed after both servers");
    for (const char* text : {"someone else's file", "short", ""}) {
        std::ofstream(file, std::ios::binary | std::ios::trunc) << text;
        check(ExpertMap::create(file, 0, kLayers, kExperts) == nullptr, "took a foreign file");
        const auto kept = bytes_of(file);
        check(std::string(kept.begin(), kept.end()) == text, "changed a foreign file");
    }
    fs::remove(file);
    {
        // A reader that writes to the header must not move the server's writes.
        const auto map = ExpertMap::create(file, 0, kLayers, kExperts);
        {
            std::fstream out(file, std::ios::binary | std::ios::in | std::ios::out);
            const std::uint32_t huge = 0xffffffffU;
            out.seekp(offsetof(ExpertMap::Header, layers));
            for (int i = 0; i < 2; ++i) { out.write(reinterpret_cast<const char*>(&huge), 4); }
        }
        map->add(2, 4, ExpertMap::Served::Cpu, 5);
        check(count(bytes_of(file), kCells - 1) == 5, "the file's header moved a count");
    }
    {
        // A link stays, even to another server's map, and so does that map.
        const auto target = directory / "target";
        std::ofstream(target, std::ios::binary) << "NINFXMAP and counts";
        std::error_code unsupported; // Windows needs a privilege for it
        fs::create_symlink(target, file, unsupported);
        if (!unsupported) {
            check(ExpertMap::create(file, 0, kLayers, kExperts) == nullptr && fs::is_symlink(file) &&
                      fs::exists(target),
                  "replaced a link");
        }
        fs::remove(file, unsupported);
    }
    check(ExpertMap::create(directory / u8"none" / u8"\u5c08\u5bb6", 0, kLayers, kExperts) == nullptr,
          "made a map under a name outside the code page");
    check(ExpertMap::create(directory, 0, kLayers, kExperts) == nullptr && fs::exists(directory),
          "took a directory");
    check(ExpertMap::create(directory / "none" / "map", 0, kLayers, kExperts) == nullptr,
          "made a map in a missing directory");
    std::printf("expert map: %s\n", failures ? "FAIL" : "PASS");
    return failures != 0;
}
