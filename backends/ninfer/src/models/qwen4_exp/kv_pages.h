#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4_exp {

// One page number addresses the target KV and scales in every layer and rank.
// A saved image names immutable pages weakly. Reusing the same physical address
// after a rewind cannot revive an old name, even in a different executor.
using KvPrefix = std::vector<std::weak_ptr<const std::int32_t>>;

// Without a capacity every slot owns `pages` physical pages from the start, and a page that
// stops being shared returns to a free list that copy-on-write draws from. With a capacity
// (ExecutorOptions::context_capacity) the pool holds that many pages plus a spare one for all
// slots: a slot holds none until reserve(), its unheld entries name the spare page, and release()
// returns what it held. A shared page counts once however many slots read it.
class KvPages {
public:
    void allocate(std::uint32_t slots, std::uint32_t pages, std::uint32_t capacity = 0) {
        rows_.resize(slots);
        if (capacity == 0) {
            physical_.resize(std::size_t(slots) * pages);
            free_.reserve(physical_.size());
            std::int32_t next = 0;
            for (auto& row : rows_) {
                row.resize(pages);
                for (auto& page : row) { page = next++; }
            }
            return;
        }
        capacity_ = capacity;
        spare_    = static_cast<std::int32_t>(capacity);
        physical_.resize(std::size_t(capacity) + 1);
        for (auto& page : physical_) { page.refs = 0; }
        free_.reserve(capacity);
        // Popped from the back: the lowest pages go first.
        for (std::uint32_t page = capacity; page-- > 0;) {
            free_.push_back(static_cast<std::int32_t>(page));
        }
        for (auto& row : rows_) { row.assign(pages, spare_); }
    }

    bool enabled() const { return !rows_.empty(); }
    const auto& row(std::uint32_t slot) const { return rows_[slot]; }

    // Logical positions' worth of pages that more than one slot reads.
    std::size_t shared() const {
        if (capacity_ == 0) { return free_.size(); }
        return held_ - (capacity_ - free_.size());
    }

    // The capacity mode: the pages of the pool (without the spare), the free ones, the spare
    // page unheld entries name, and a slot's held pages.
    std::uint32_t capacity() const { return capacity_; }

    std::size_t free_pages() const { return free_.size(); }

    std::int32_t spare() const { return spare_; }

    std::size_t held(std::uint32_t slot) const {
        if (capacity_ == 0) { return rows_[slot].size(); }
        std::size_t count = 0;
        for (const auto page : rows_[slot]) { count += page != spare_; }
        return count;
    }

    // The pages one of `slots` can hold once the others have released theirs: the free ones and
    // those that no slot outside `slots` reads. Reserving up to that many for it succeeds then,
    // whatever it shares with the slots outside or a rewind gives up.
    std::size_t attainable(std::span<const std::uint32_t> slots) const {
        std::vector<std::uint32_t> readers(physical_.size());
        std::size_t count = free_.size();
        for (const std::uint32_t slot : slots) {
            for (const auto page : rows_[slot]) {
                if (page != spare_) { count += ++readers[page] == physical_[page].refs; }
            }
        }
        return count;
    }

    // Logical pages from the first that the slot holds without a gap.
    std::size_t leading(std::uint32_t slot) const {
        const auto& table = rows_[slot];
        if (capacity_ == 0) { return table.size(); }
        std::size_t count = 0;
        while (count < table.size() && table[count] != spare_) { ++count; }
        return count;
    }

    // Gives the slot every logical page below `count` it lacks, or changes nothing and returns
    // false where too few pages are free. Always true without a capacity.
    bool reserve(std::uint32_t slot, std::size_t count) {
        if (capacity_ == 0) { return true; }
        auto& table         = rows_[slot];
        count               = std::min(count, table.size());
        std::size_t lacking = 0;
        for (std::size_t i = 0; i < count; ++i) { lacking += table[i] == spare_; }
        if (lacking > free_.size()) { return false; }
        for (std::size_t i = 0; i < count; ++i) {
            if (table[i] != spare_) { continue; }
            table[i] = free_.back();
            free_.pop_back();
            physical_[table[i]].refs = 1;
            ++held_;
        }
        return true;
    }

    // Returns what the slot holds; a page other slots still read stays theirs.
    bool release(std::uint32_t slot) {
        if (capacity_ == 0) { return false; }
        bool changed = false;
        for (auto& page : rows_[slot]) {
            if (page == spare_) { continue; }
            drop(page);
            page    = spare_;
            changed = true;
        }
        return changed;
    }

    KvPrefix capture(std::uint32_t slot, std::size_t count) {
        KvPrefix prefix;
        if (!enabled()) { return prefix; }
        prefix.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto page = row(slot)[i];
            if (capacity_ != 0 && page == spare_) { break; }
            auto& name = physical_[page].name;
            if (!name) { name = std::make_shared<const std::int32_t>(page); }
            prefix.emplace_back(name);
        }
        return prefix;
    }

    // The longest run still resident in this pool. A miss restores from the
    // image and gives the next reader new names for the restored pages.
    std::size_t resident(const KvPrefix& prefix) const {
        std::size_t count = 0;
        for (const auto& weak : prefix) {
            auto name = weak.lock();
            if (!name || std::size_t(*name) >= physical_.size() ||
                physical_[*name].name != name) { break; }
            ++count;
        }
        return count;
    }

    // Keep the first 'keep' pages as they are on rewind, or take them from
    // the image. Every other page becomes writable. Only a rewind into the
    // middle of a shared page needs a copy, before its first new write.
    // With a capacity a shared page past `keep` takes a free page where one is left and is
    // otherwise given up (reserve() fills the gap later); the copied page must find one.
    template <class Copy>
    bool remap(std::uint32_t slot, std::size_t keep, const KvPrefix* prefix,
               bool partial, Copy copy) {
        bool changed = false;
        auto& table = rows_[slot];
        // Release contiguous ranges in reverse order so a subsequent detachment
        // takes them in ascending order and can stage them with one copy per plane.
        if (prefix) {
            for (std::size_t i = keep; i-- > 0;) {
                auto& page = table[i];
                const auto source = *(*prefix)[i].lock();
                if (source == page) { continue; }
                if (capacity_ == 0 || page != spare_) { drop(page); }
                page = source;
                ++physical_[page].refs;
                if (capacity_ != 0) { ++held_; }
                changed = true;
            }
        }
        if (capacity_ != 0 && partial && keep < table.size() && table[keep] != spare_ &&
            physical_[table[keep]].refs > 1 && free_.empty()) {
            throw std::runtime_error(
                "qwen4_exp: the shared context store has no free page for a rewind");
        }
        for (std::size_t i = keep; i < table.size(); ++i) {
            auto& page = table[i];
            if (capacity_ != 0 && page == spare_) { continue; }
            auto& old = physical_[page];
            if (old.refs == 1) {
                old.name.reset();
                continue;
            }
            if (capacity_ != 0 && free_.empty()) {
                // Only with a capacity: the page stays the other readers'.
                --old.refs;
                --held_;
                page    = spare_;
                changed = true;
                continue;
            }
            const auto next = free_.back();
            if (partial && i == keep) { copy(page, next); }
            free_.pop_back();
            --old.refs;
            page = next;
            physical_[page].refs = 1;
            if (capacity_ != 0) { physical_[page].name.reset(); }
            changed = true;
        }
        return changed;
    }

private:
    struct Physical {
        std::uint32_t refs = 1;
        std::shared_ptr<const std::int32_t> name;
    };

    // One reader fewer: a page nobody reads goes back to the free list.
    void drop(std::int32_t page) {
        auto& old = physical_[page];
        if (capacity_ != 0) { --held_; }
        if (--old.refs == 0) {
            old.name.reset();
            free_.push_back(page);
        }
    }

    std::uint32_t capacity_ = 0;
    std::int32_t spare_     = -1;
    std::size_t held_       = 0; // capacity mode: held entries over every slot
    std::vector<Physical> physical_;
    std::vector<std::int32_t> free_;
    std::vector<std::vector<std::int32_t>> rows_;
};

} // namespace ninfer::models::qwen4_exp
