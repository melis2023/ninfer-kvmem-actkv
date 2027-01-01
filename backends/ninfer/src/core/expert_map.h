#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace ninfer {

// The routes every expert of one device took, in a file that a viewer in another process maps and
// reads while the server runs (--expert-map). The file is Header, then 64-bit counts
// [layer][expert][Served] in the host's byte order, of the calls since warm-up.
//
// Cached and Missed count cache lookups (Cached + Missed == total lookups); Cpu counts token pairs
// computed on the CPU, separately from cache lookups. Summed over the file(s), Cached matches
// /stats `experts.hits`, Cached + Missed matches `experts.routes`, and Cpu matches
// `experts.cpu_routes` (for ExpertDelivery: pair_hits, pairs and cpu_pairs).
//
// A viewer never costs an answer: nothing here blocks or throws once the map exists, and create()
// returns null where the file cannot be made.
class ExpertMap {
public:
    // Cache lookup outcomes (Cached, Missed) and CPU-computed token pairs (Cpu, separate from
    // lookups). Where cache lookups are token pairs (ExpertDelivery, HybridExperts), Missed - Cpu
    // is the GPU-served misses.
    enum class Served : std::size_t { Cached, Missed, Cpu };
    static constexpr std::size_t kServed = 3;

    struct Header {
        char magic[8]; // kMagic, written last: a file without it is not ready
        std::uint32_t version, layers, experts, pid;
        std::uint64_t calls; // the calls counted
        std::uint32_t rank;  // the device's place in the server's list
        std::uint32_t reserved32;
        std::uint64_t reserved[3];
    };
    static_assert(sizeof(Header) == 64);
    static constexpr char kMagic[9]          = "NINFXMAP";
    static constexpr std::uint32_t kVersion = 1;

    // The file of device `rank`: `file` for the first, `file`.1, `file`.2 and so on for the others.
    [[nodiscard]] static std::filesystem::path path_of(std::filesystem::path file, std::size_t rank);

    // Makes path_of(file, rank). A map that an earlier server left there is replaced; any other file
    // stays as it is. Null, after one line on stderr, when the file cannot be made.
    [[nodiscard]] static std::unique_ptr<ExpertMap> create(const std::filesystem::path& file,
                                                           std::size_t rank, std::size_t layers,
                                                           std::size_t experts);
    // Removes the file, unless another server has put its own there.
    ~ExpertMap();
    ExpertMap(const ExpertMap&)            = delete;
    ExpertMap& operator=(const ExpertMap&) = delete;

    // Every count and the number of calls start over: once warm-up is done (ExpertDelivery::prime).
    void reset() noexcept;

    // Safe from concurrent writers (e.g. cache lookups and CPU miss workers); a reader sees whole
    // counts, some a call newer than others.
    void add(std::size_t layer, std::size_t expert, Served by, std::uint32_t routes) noexcept;
    void end_call() noexcept;

private:
    struct File; // the mapping, as the platform makes it
    ExpertMap(std::unique_ptr<File> made, std::size_t layers, std::size_t experts);

    std::unique_ptr<File> file_;
    Header* header_        = nullptr;
    std::uint64_t* counts_ = nullptr;
    // The table's size, never read back from the file, where another process might change it.
    std::size_t layers_ = 0, experts_ = 0;
};

} // namespace ninfer
