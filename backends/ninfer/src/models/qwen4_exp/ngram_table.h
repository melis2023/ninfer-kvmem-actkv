#pragma once

// Row reads from the Qwen3.8-Flash-Next n-gram table. By default the table stays in its files and
// the rows each pass addresses are read from there, `depth` at once: positioned reads through the
// OS page cache (NgramIo::Buffered), aligned reads past it (Direct), or copies out of a read-only
// mapping (Mapped). Disk caches recently read rows within its RAM budget. The Ram residency reads
// the whole table into RAM at startup; RamHot reads the
// rows a hot-row profile ranks most frequent, as many as a budget holds, and reads the rest from
// the files. Every mode returns the staged rows. NF4 expands to BF16 after the read.

#include "core/file_read_queue.h"
#include "core/read_pool.h"
#include "ninfer/model_enums.h"
#include "ninfer/observability/resources.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_exp {

// One file's share of the table's bytes; a table split across an artifact's part files has one
// per part, in order, and a row may straddle two of them.
struct NgramTableSegment {
    std::filesystem::path path;
    std::uint64_t file_offset = 0; // where the segment's first table byte is in the file
    std::uint64_t bytes       = 0;
};

struct NgramTableLayout {
    std::vector<NgramTableSegment> segments; // the table's bytes, in order
    std::uint32_t row_bytes = 0;
    std::uint64_t rows      = 0; // addressable rows
    std::uint32_t page_bytes = 0; // zero for dense rows

    // NF4 carries one BF16 word for each (scale, code) of each equal-size shard.
    static constexpr std::size_t kShardBytes = 127 * 16 * 2;
    std::vector<std::byte> nf4_lut{};

    [[nodiscard]] std::uint32_t staged_row_bytes() const noexcept {
        return nf4_lut.empty() ? row_bytes : row_bytes / 9 * 32;
    }

    [[nodiscard]] std::uint64_t stored_bytes() const noexcept {
        if (!page_bytes) { return rows * row_bytes; }
        return (1 + (rows - 1) / (page_bytes / row_bytes)) * page_bytes;
    }

    [[nodiscard]] std::uint64_t position(std::uint64_t row) const noexcept {
        if (!page_bytes) { return row * row_bytes; }
        const auto per = page_bytes / row_bytes;
        return row / per * page_bytes + row % per * row_bytes;
    }
};

struct NgramReadOptions {
    NgramResidency residency = NgramResidency::Disk;
    NgramIo io               = NgramIo::Buffered;
    // Disk: cached rows and their index, zero disables caching. RamHot: resident rows and index.
    std::uint64_t budget_bytes = 0;
    // RamHot: most frequent first; the leading rows that fit become resident.
    std::vector<std::uint32_t> hot_rows;
    bool lock           = false; // keep the resident rows in physical memory
    std::uint32_t depth = 64;    // reads in flight
    // A batch's rows that the files serve are read once each however often the batch addresses
    // them (repeated n-grams, image positions); the others get copies.
    bool dedupe = true;
    // Ram and RamHot take their memory and leave its rows zero (EngineOptions::memory_plan).
    bool zero_rows = false;
};

class NgramTableReader {
public:
    // Opens the files and checks that they hold every row; Ram and RamHot read their rows now.
    NgramTableReader(NgramTableLayout layout, const NgramReadOptions& options);
    ~NgramTableReader();
    NgramTableReader(const NgramTableReader&)            = delete;
    NgramTableReader& operator=(const NgramTableReader&) = delete;

    [[nodiscard]] const NgramTableLayout& layout() const noexcept { return layout_; }

    [[nodiscard]] const NgramReadOptions& options() const noexcept { return options_; }

    // Rows held in RAM and allocated capacity including the index; Disk fills on demand.
    [[nodiscard]] std::uint64_t resident_rows() const noexcept {
        return resident_rows_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t resident_bytes() const noexcept;

    // Physical reader selected on this OS; a restricted Linux host may disable io_uring.
    [[nodiscard]] const char* io_backend() const noexcept;

    // Starts copying the rows `row_ids` addresses, in order, into `out` (row_ids.size() *
    // staged_row_bytes()); the resident rows are copied before it returns. Both spans stay
    // untouched by the caller until wait(), which also copies a row the batch repeats
    // (options().dedupe). One batch at a time. A row id past the table throws std::out_of_range.
    void submit(std::span<const std::uint64_t> row_ids, std::span<std::uint8_t> out);
    // Waits for the batch submit() started, reading with the pool, and rethrows a failed read as
    // std::runtime_error.
    void wait();

    // Whether the batch submit() started came from memory whole: wait() then waits for no read.
    [[nodiscard]] bool in_memory() const noexcept { return misses_.empty(); }
    // submit() and wait().
    void read_rows(std::span<const std::uint64_t> row_ids, std::span<std::uint8_t> out);

    // Advisory lookahead: OS hints for Linux buffered/mapped and Windows mapped reads;
    // up to depth direct reads (also Windows buffered reads) into
    // bounded staging. Hints do not change demand counters or admit rows to the resident cache.
    // A batch of more than kInlineHints page ranges is hinted by a worker thread and dropped
    // while the worker still hints the previous one. Unlike submit/wait, it may run on another
    // thread while the owner reads.
    void prefetch(std::span<const std::uint64_t> row_ids);
    static constexpr std::size_t kInlineHints = 256;
    // prefetch() on a worker thread of its own: checks and copies the row ids and returns at
    // once, for callers that hold the GPU (a CUDA stream callback, a host node of a graph, the
    // thread that queues a speculative round). Batches that arrive while the worker hints merge
    // into its next one, up to kDeferredRows rows past which the older ones are dropped.
    void prefetch_deferred(std::span<const std::uint64_t> row_ids);
    static constexpr std::size_t kDeferredRows = 1 << 20;

    // Reads the table once into the OS page cache, on a thread of its own at idle I/O priority, so
    // that later rows come from memory: Linux, buffered reads, while the host keeps
    // `reserve_bytes` available past the table. The pages stay the OS's to reclaim. Returns whether
    // it started.
    bool warm(std::uint64_t reserve_bytes);
    static constexpr std::uint64_t kWarmReserve = 8ULL << 30;

    // The counters of every finished batch; any thread may read them.
    [[nodiscard]] NgramTableStats counters() const;

private:
    void expand_nf4();
    struct File;
    class Memory;
    class RowCache;
    class Lookahead;
    class Hints;
    class Deferred;
    class Warmer;

    // Reads `bytes` of the table at table offset `offset`, across segments, from the files.
    void read_physical(std::uint64_t offset, std::uint8_t* destination, std::size_t bytes) const;
    void read(std::uint64_t offset, std::uint8_t* destination, std::size_t bytes) const;
    // Copies [first, first + count) table rows into `destination` for a residency's load.
    void load(std::uint64_t first, std::uint64_t count, std::uint8_t* destination) const;
    void load_resident();
    void load_hot();
    [[nodiscard]] std::int64_t hot_slot(std::uint64_t row) const noexcept;

    NgramTableLayout layout_;
    NgramReadOptions options_;
    std::vector<std::unique_ptr<File>> files_; // one per segment
    std::vector<std::uint64_t> starts_;        // table offset of each segment
    std::unique_ptr<Memory> resident_;         // Ram: the table; RamHot: the hot rows by row id
    std::unique_ptr<RowCache> cache_;          // Disk: bounded rows, populated after successful reads
    mutable std::mutex cache_mutex_;           // cache_ between the owner and prefetch()
    std::atomic<std::uint64_t> resident_rows_{0};
    // RamHot: bit per table row, and the hot rows before each 512-row block.
    std::vector<std::uint64_t> hot_bits_;
    std::vector<std::uint32_t> hot_blocks_;
    std::unique_ptr<ReadPool> pool_;
    std::unique_ptr<FileReadQueue> queue_;
    std::vector<QueuedFileRead> reads_;
    std::unique_ptr<Lookahead> lookahead_;
    std::unique_ptr<Hints> hints_;

    // The batch in flight: the rows the files serve (index into the batch), with dedupe the
    // batch's repeats of them (index, the index whose row it copies), and its start.
    std::vector<std::uint32_t> misses_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> copies_;
    // Dedupe's (row, index) pairs, and its radix sort's scratch.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> order_, order_scratch_;
    std::vector<std::uint32_t> radix_counts_;
    std::vector<std::uint32_t> admissions_;
    std::vector<std::size_t> page_groups_;
    std::span<const std::uint64_t> batch_ids_;
    std::span<std::uint8_t> batch_out_;
    std::chrono::steady_clock::time_point batch_start_;
    bool pending_ = false;

    std::atomic<std::uint64_t> rows_{0}, resident_hits_{0}, batches_{0}, latency_ns_{0};
    std::array<std::atomic<std::uint64_t>, NgramTableStats::kLatencyBuckets> histogram_{};
    // Last, so that their threads stop before any member they read goes.
    std::unique_ptr<Deferred> deferred_;
    std::unique_ptr<Warmer> warmer_;
};

} // namespace ninfer::models::qwen4_exp
