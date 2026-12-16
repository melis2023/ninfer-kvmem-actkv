#include "models/qwen4_exp/kv_pages.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using ninfer::models::qwen4_exp::KvPages;

int main() {
    KvPages pool;
    pool.allocate(4, 8);
    const auto check = [](bool ok) {
        if (!ok) { throw std::runtime_error("shared KV page invariant failed"); }
    };
    const auto no_copy = [](auto, auto) { throw std::runtime_error("unexpected page copy"); };
    auto prefix = pool.capture(0, 5);
    for (unsigned s = 1; s < 4; ++s) {
        pool.remap(s, pool.resident(prefix), &prefix, false, no_copy);
        check(std::equal(pool.row(s).begin(), pool.row(s).begin() + 5, pool.row(0).begin()));
        for (unsigned t = 0; t < s; ++t) { check(pool.row(s)[5] != pool.row(t)[5]); }
    }
    check(pool.shared() == 15);
    // The writer is the first to branch, inside page 2. Readers still see all five pages.
    int copies = 0;
    pool.remap(0, 2, nullptr, true, [&](auto from, auto to) {
        check(from == 2 && to != from);
        ++copies;
    });
    check(copies == 1 && pool.row(0)[2] != 2 && pool.resident(prefix) == 5);
    check(pool.shared() == 12);
    for (unsigned s = 1; s < 4; ++s) { pool.remap(s, 0, nullptr, false, no_copy); }
    check(pool.shared() == 0 && pool.resident(prefix) == 2);
    pool.remap(0, 0, nullptr, false, no_copy);
    auto next = pool.capture(0, 5);
    check(pool.resident(prefix) == 0 && pool.resident(next) == 5);
    KvPages other;
    other.allocate(4, 8);
    check(other.resident(next) == 0);
    std::vector<int> owners(32);
    for (unsigned s = 0; s < 4; ++s) {
        for (auto page : pool.row(s)) { check(++owners.at(page) == 1); }
    }
    // A capacity of 12 pages for three slots of 8: pages are held on demand, a shared prefix
    // counts once and a page given up on a full store leaves a gap that reserve() fills.
    KvPages store;
    store.allocate(3, 8, 12);
    const auto spare = store.spare();
    check(store.held(0) == 0 && store.free_pages() == 12 && store.row(0)[0] == spare);
    check(store.reserve(0, 5) && store.held(0) == 5 && store.free_pages() == 7);
    auto base = store.capture(0, 5);
    check(store.reserve(1, 3) && store.free_pages() == 4);
    store.remap(1, store.resident(base), &base, false, no_copy);
    check(store.held(1) == 5 && store.free_pages() == 7 && store.shared() == 5);
    check(std::equal(store.row(1).begin(), store.row(1).begin() + 5, store.row(0).begin()));
    check(store.reserve(1, 8) && store.free_pages() == 4 && store.leading(1) == 8);
    check(!store.reserve(2, 8) && store.held(2) == 0 && store.free_pages() == 4);
    // Slots 0 and 1 share five pages, and slot 1 reads three alone: an idle slot's release frees
    // only the pages no busy slot reads.
    const auto attainable = [&](std::vector<std::uint32_t> slots) {
        return store.attainable(slots);
    };
    check(attainable({2}) == 4 && attainable({0, 2}) == 4 && attainable({1, 2}) == 7);
    check(attainable({0, 1, 2}) == 12);
    store.release(0);
    check(store.held(0) == 0 && store.free_pages() == 4 && store.resident(base) == 5);
    check(store.shared() == 0);
    check(store.reserve(2, 4) && store.free_pages() == 0);
    auto longer = store.capture(1, 8);
    store.remap(2, 4, &longer, false, no_copy);
    check(store.free_pages() == 4 && store.shared() == 4);
    check(store.reserve(2, 6) && store.free_pages() == 2);
    // Slot 1 rewinds into its page 1: the page is copied, page 2 takes the last free page and
    // page 3 is given up to slot 2.
    copies = 0;
    store.remap(1, 1, nullptr, true, [&](auto from, auto to) {
        check(from == store.row(2)[1] && to != from);
        ++copies;
    });
    check(copies == 1 && store.free_pages() == 0 && store.leading(1) == 3 && store.held(1) == 7);
    check(store.row(1)[3] == spare && store.row(1)[1] != store.row(2)[1]);
    check(!store.reserve(1, 8));
    // A copy with no free page fails before changing anything.
    bool refused = false;
    try {
        store.remap(2, 0, nullptr, true, no_copy);
    } catch (const std::runtime_error&) { refused = true; }
    check(refused && store.held(2) == 6 && store.row(2)[0] == store.row(1)[0]);
    store.release(2);
    check(store.free_pages() == 5 && store.held(1) == 7);
    check(store.reserve(1, 8) && store.leading(1) == 8 && store.free_pages() == 4);
    std::vector<int> held(13);
    for (unsigned s = 0; s < 3; ++s) {
        for (auto page : store.row(s)) {
            if (page != spare) { check(++held.at(page) == 1); }
        }
    }
    store.release(1);
    check(store.free_pages() == 12 && store.shared() == 0);
    std::puts("Qwen4 KV pages passed");
    return 0;
}
