#pragma once

#include "core/disk_kv_bridge.h"
#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stop_token>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

// One queued request owns the candidate list and the missing suffix. Failed
// longer candidates leave verified pages available to their shorter ancestors.
struct DiskBranchRead {
    using Clock = std::chrono::steady_clock;
    struct Candidate {
        DiskKVIdentity key;
        Clock::time_point deadline;
    };
    std::vector<DiskKVIdentity> keys;
    std::vector<Candidate> candidates;
    // Storage belongs to the engine. The read holds the free KV slabs until
    // publication or cancellation. Staging for one state and tail is fixed.
    std::vector<std::byte*> pages;
    // A device-only restore has no cache slabs. It can stage at most
    // one image worth of KV in the disk arena while this holds its state.
    std::unique_ptr<std::byte[]> device_image;
    std::byte* image = nullptr;
    std::byte* tail = nullptr;
    std::byte* backend_tail = nullptr;
    std::size_t backend_offset = 0;
    std::size_t complete = 0;
    double state_check_seconds = 0;
    std::size_t first = 0;
    std::size_t next = 0;
    std::size_t main = 0;
    std::size_t backend = 0;
    std::size_t image_bytes = 0;
    std::uint32_t frontier = 0;
    Clock::time_point expires{};
    std::atomic<bool> cancelled{false};

    // Only the worker touches the result until the future is ready.
    void run(DiskKVBridge& bridge, std::stop_token stop = {}) {
        const auto stride = main + backend;
        const auto expired = [&](Clock::time_point end) {
            return stop.stop_requested() || cancelled.load(std::memory_order_relaxed) ||
                   Clock::now() >= end;
        };
        const auto read = [&](std::span<const DiskKVIdentity> ids,
                              std::span<std::byte* const> dst, Clock::time_point deadline) {
            if (expired(deadline) || !bridge.restore_scattered(ids, DiskKVKind::MainKV, dst)) {
                return false;
            }
            if (!backend) { return true; }
            std::array<std::byte*, DiskKVBridge::kReaders> other{};
            for (std::size_t n = 0; n < dst.size(); ++n) { other[n] = dst[n] + backend_offset; }
            return !expired(deadline) && bridge.restore_scattered(
                ids, DiskKVKind::BackendKV, std::span(other).first(dst.size()));
        };
        Clock::duration io{};
        std::size_t transferred = 0;
        complete = std::max(complete, first);
        frontier = 0;
        while (next < candidates.size() && !expired(expires)) {
            const auto [key, deadline] = candidates[next++];
            const std::size_t blocks = key.frontier / runtime::prefix_cache::kBlockTokens;
            const bool partial = key.frontier % runtime::prefix_cache::kBlockTokens != 0;
            if (blocks > first + pages.size() || expired(deadline) || !bridge.contains(key, DiskKVKind::StateImage)) { continue; }
            const auto affordable = [&] {
                const auto remaining = (blocks - std::min(blocks, complete) + partial) * stride;
                const auto left = std::chrono::duration<double>(deadline - Clock::now()).count() -
                                  state_check_seconds;
                return left > 0 && (!transferred ||
                       std::chrono::duration<double>(io).count() * remaining <= left * transferred);
            };
            while (complete < blocks && affordable() && !expired(deadline)) {
                const auto count = std::min(DiskKVBridge::kReaders, blocks - complete);
                const auto ids = std::span(keys).subspan(complete + 1U, count);
                const auto data = std::span(pages).subspan(complete - first, count);
                const auto start = Clock::now();
                if (!read(ids, data, deadline)) { break; }
                io += Clock::now() - start;
                transferred += count * stride;
                complete += count;
            }
            if (complete < blocks || !affordable() || expired(deadline)) { continue; }
            if (partial) {
                if (!bridge.restore_page(key, DiskKVKind::MainKV, {tail, main}) ||
                    (backend && !bridge.restore_page(key, DiskKVKind::BackendKV,
                                                     {backend_tail, backend}))) { continue; }
            }
            if (expired(deadline) || !bridge.restore_pages({&key, 1}, DiskKVKind::StateImage,
                {image, image_bytes}) || expired(deadline)) { continue; }
            frontier = key.frontier;
            return;
        }
    }
};

} // namespace ninfer::models::qwen3_5::detail
