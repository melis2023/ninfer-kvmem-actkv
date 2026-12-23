#include "models/kv_page_pool.h"

#include "core/device_launch.h"
#include "core/device_buffer.h"
#include "core/vmm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models {

KvPagePool::KvPagePool(std::size_t budget, int device, std::uint32_t owners, std::uint32_t tile)
    : tile_(std::max<std::uint32_t>(tile, 1)), owners_(owners), granted_(owners, 0),
      held_(owners, 0) {
    const std::size_t granule = vmm::granularity(device);
    if (granule == 0) {
        throw std::invalid_argument("--kv-page-budget requires CUDA virtual memory management");
    }
    if (budget < granule) {
        throw std::invalid_argument("--kv-page-budget holds no page of " +
                                    std::to_string(granule >> 20) + " MiB");
    }
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (budget / granule * granule > free) {
        throw DeviceMemoryExhausted("--kv-page-budget: " + std::to_string(budget >> 20) +
                                    " MiB of KV pages, and " + std::to_string(free >> 20) +
                                    " MiB are free on the device");
    }
    granules_ = std::make_unique<GranulePool>(budget / granule, device);
}

GrowableRegion::Options KvPagePool::region_options() const noexcept {
    return {.device = granules_->device(), .pool = granules_.get(), .host = &host_budget_};
}

void KvPagePool::add(std::uint32_t owner, GrowableRegion& region, std::size_t offset,
                     std::uint32_t rows, std::size_t stride, std::size_t position_bytes,
                     std::uint32_t capacity) {
    if (region.granule() != granules_->granule()) {
        throw std::invalid_argument("KV page pool: a region of another device");
    }
    owners_.at(owner).push_back({.region = &region,
                                 .offset = offset,
                                 .stride = stride,
                                 .entry  = position_bytes,
                                 .limit  = std::size_t(capacity) * position_bytes,
                                 .rows   = rows,
                                 .ratio  = 1});
    if (std::find(regions_.begin(), regions_.end(), &region) == regions_.end()) {
        regions_.push_back(&region);
    }
}

void KvPagePool::set_host_granules(std::size_t count) noexcept {
    host_budget_.set_total(count);
}

std::size_t KvPagePool::host_granules() const noexcept { return host_budget_.used(); }

void KvPagePool::add_compressed(std::uint32_t owner, GrowableRegion& region, std::size_t offset,
                                std::size_t entry_bytes, std::uint32_t ratio,
                                std::size_t row_bytes) {
    if (region.granule() != granules_->granule()) {
        throw std::invalid_argument("KV page pool: a region of another device");
    }
    owners_.at(owner).push_back({.region = &region,
                                 .offset = offset,
                                 .stride = 0,
                                 .entry  = entry_bytes,
                                 .limit  = row_bytes,
                                 .rows   = 1,
                                 .ratio  = std::max<std::uint32_t>(ratio, 1)});
    if (std::find(regions_.begin(), regions_.end(), &region) == regions_.end()) {
        regions_.push_back(&region);
    }
}

void KvPagePool::require_sequence(const std::string& family) const {
    std::uint32_t most = 0;
    for (std::uint32_t o = 0; o < owners_.size(); ++o) {
        std::uint32_t row_positions = 0;
        for (const Rows& r : owners_[o]) { row_positions = std::max(row_positions, r.capacity()); }
        most = std::max(most, pages_for(o, row_positions));
    }
    if (most > capacity()) {
        throw std::invalid_argument("--kv-page-budget: one " + family +
                                    " sequence of --max-context positions needs " +
                                    std::to_string((std::uint64_t(most) * page_bytes()) >> 20) +
                                    " MiB of KV pages; the budget holds " +
                                    std::to_string((std::uint64_t(pages()) * page_bytes()) >> 20) +
                                    " MiB");
    }
}

std::uint32_t KvPagePool::pages() const noexcept {
    return static_cast<std::uint32_t>(granules_->total());
}

std::uint32_t KvPagePool::capacity() const noexcept {
    const std::uint64_t total = std::uint64_t(pages()) + host_budget_.total();
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(total, std::numeric_limits<std::uint32_t>::max()));
}

std::uint32_t KvPagePool::round(std::uint32_t positions) const noexcept {
    return static_cast<std::uint32_t>((std::uint64_t(positions) + tile_ - 1) / tile_ * tile_);
}

std::uint32_t KvPagePool::pages_for(std::uint32_t owner, std::uint32_t positions) const {
    positions = round(positions);
    if (positions == 0) { return 0; }
    const std::size_t g = granules_->granule();
    // The granule ranges of the owner's rows, region by region, merged.
    std::vector<std::pair<const GrowableRegion*, std::pair<std::size_t, std::size_t>>> spans;
    for (const Rows& r : owners_.at(owner)) {
        const std::size_t bytes = r.extent(positions);
        if (bytes == 0) { continue; }
        for (std::uint32_t i = 0; i < r.rows; ++i) {
            const std::size_t lo = r.offset + std::size_t(i) * r.stride;
            spans.push_back({r.region, {lo / g, (lo + bytes + g - 1) / g}});
        }
    }
    std::sort(spans.begin(), spans.end());
    std::uint64_t pages = 0;
    for (std::size_t i = 0; i < spans.size();) {
        const GrowableRegion* region = spans[i].first;
        std::size_t begin = spans[i].second.first, end = spans[i].second.second;
        for (++i; i < spans.size() && spans[i].first == region; ++i) {
            if (spans[i].second.first > end) {
                pages += end - begin;
                begin = spans[i].second.first;
            }
            end = std::max(end, spans[i].second.second);
        }
        pages += end - begin;
    }
    return static_cast<std::uint32_t>(pages);
}

bool KvPagePool::reserve(std::uint32_t owner, std::uint32_t positions, cudaStream_t zero) {
    positions = round(positions);
    if (positions <= granted_.at(owner)) { return true; }
    const std::uint32_t need = pages_for(owner, positions);
    // Host tier: a spilled granule stays readable in pinned host memory, so the logical
    // capacity is the device pool plus the host limit; map_granule() moves granules to the
    // host as the device pool runs out.
    if (counted_ - held_[owner] + need > capacity()) { return false; }
    for (const Rows& r : owners_[owner]) {
        const std::size_t bytes = r.extent(positions);
        if (bytes == 0) { continue; }
        for (std::uint32_t i = 0; i < r.rows; ++i) {
            // The pages held never undercount the granules mapped, so the pool cannot run dry here.
            if (!r.region->map(r.offset + std::size_t(i) * r.stride, bytes, zero)) {
                throw std::logic_error("KV page pool: fewer granules than pages counted");
            }
        }
    }
    counted_ = counted_ - held_[owner] + need;
    held_[owner]    = need;
    granted_[owner] = positions;
    return true;
}

bool KvPagePool::reached(const GrowableRegion* region, std::size_t lo, std::size_t hi) const {
    for (std::size_t o = 0; o < owners_.size(); ++o) {
        for (const Rows& r : owners_[o]) {
            if (r.region != region) { continue; }
            const std::size_t bytes = r.extent(granted_[o]);
            if (bytes == 0) { continue; }
            for (std::uint32_t i = 0; i < r.rows; ++i) {
                const std::size_t row = r.offset + std::size_t(i) * r.stride;
                if (row < hi && lo < row + bytes) { return true; }
            }
        }
    }
    return false;
}

void KvPagePool::trim(std::uint32_t owner, std::uint32_t positions) {
    positions               = round(positions);
    const std::uint32_t was = granted_.at(owner);
    if (positions >= was) { return; }
    granted_[owner]      = positions;
    const std::size_t g  = granules_->granule();
    for (const Rows& r : owners_[owner]) {
        const std::size_t from = r.extent(positions);
        const std::size_t to   = r.extent(was);
        for (std::uint32_t i = 0; i < r.rows; ++i) {
            const std::size_t row = r.offset + std::size_t(i) * r.stride;
            for (std::size_t at = (row + from) / g * g; at < row + to; at += g) {
                if (!reached(r.region, at, at + g)) { r.region->unmap(at, g); }
            }
        }
    }
    const std::uint32_t need = pages_for(owner, positions);
    counted_                 = counted_ - held_[owner] + need;
    held_[owner]             = need;
}

std::uint32_t KvPagePool::positions(std::uint32_t owner) const {
    std::uint32_t row_positions = 0;
    for (const Rows& r : owners_.at(owner)) {
        row_positions = std::max(row_positions, r.capacity());
    }
    std::uint32_t lo = 0, hi = round(row_positions) / tile_;
    while (lo < hi) {
        const std::uint32_t mid = lo + (hi - lo + 1) / 2;
        if (pages_for(owner, mid * tile_) <= pages()) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return std::min(lo * tile_, row_positions);
}

bool KvPagePool::block_hosted(std::uint32_t owner, std::uint32_t first,
                              std::uint32_t tokens) const {
    if (tokens == 0) { return true; }
    const std::size_t g = granules_->granule();
    for (const Rows& r : owners_.at(owner)) {
        const std::size_t from = r.extent(first);
        const std::size_t to   = r.extent(first + tokens);
        if (to == from) { continue; }
        for (std::uint32_t i = 0; i < r.rows; ++i) {
            const std::size_t row = r.offset + std::size_t(i) * r.stride;
            for (std::size_t at = (row + from) / g * g; at < row + to; at += g) {
                const std::size_t index = at / g;
                if (!r.region->mapped_granule(index) || !r.region->host_granule(index)) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool KvPagePool::spill_block(std::uint32_t first, std::uint32_t tokens, cudaStream_t stream) {
    const std::size_t g = granules_->granule();
    for (std::uint32_t owner = 0; owner < owners(); ++owner) {
        for (const Rows& r : owners_.at(owner)) {
            const std::size_t from = r.extent(first);
            const std::size_t to   = r.extent(first + tokens);
            if (to == from) { continue; }
            for (std::uint32_t i = 0; i < r.rows; ++i) {
                const std::size_t row = r.offset + std::size_t(i) * r.stride;
                for (std::size_t at = (row + from) / g * g; at < row + to; at += g) {
                    const std::size_t index = at / g;
                    if (r.region->host_granule(index)) { continue; }
                    if (!r.region->spill_granule(index, stream)) { return false; }
                }
            }
        }
    }
    return true;
}

bool KvPagePool::restore_block(std::uint32_t first, std::uint32_t tokens, cudaStream_t stream) {
    const std::size_t g = granules_->granule();
    for (std::uint32_t owner = 0; owner < owners(); ++owner) {
        for (const Rows& r : owners_.at(owner)) {
            const std::size_t from = r.extent(first);
            const std::size_t to   = r.extent(first + tokens);
            if (to == from) { continue; }
            for (std::uint32_t i = 0; i < r.rows; ++i) {
                const std::size_t row = r.offset + std::size_t(i) * r.stride;
                for (std::size_t at = (row + from) / g * g; at < row + to; at += g) {
                    const std::size_t index = at / g;
                    if (!r.region->host_granule(index)) { continue; }
                    if (!r.region->restore_granule(index, stream)) { return false; }
                }
            }
        }
    }
    return true;
}

std::uint64_t KvPagePool::mapped_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const GrowableRegion* region : regions_) { bytes += region->mapped_bytes(); }
    return bytes;
}

} // namespace ninfer::models
