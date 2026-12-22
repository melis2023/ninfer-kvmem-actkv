// Admission to the shared KV page pool (--kv-page-budget): the positions a request is granted,
// whether a grant fits beside the busy sequences, and which idle sequences give their pages back.

#include "runtime/engine/kv_page_pool.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::runtime::grant_kv_pages;
using ninfer::runtime::kv_page_grant;
using ninfer::runtime::kv_pages_fit;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// A pool of `pool` pages of 64 positions; sequence i holds held[i] of them.
struct Pool {
    std::uint32_t pool = 0;
    std::vector<std::uint32_t> held;

    [[nodiscard]] std::uint32_t pages_for(std::uint32_t, std::uint32_t tokens) const {
        return (tokens + 63) / 64;
    }
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t i) const { return held.at(i); }
    [[nodiscard]] std::uint32_t kv_pool_pages() const { return pool; }
    [[nodiscard]] bool reserve_pages(std::uint32_t s, std::uint32_t tokens) {
        std::uint64_t others = 0;
        for (std::uint32_t i = 0; i < held.size(); ++i) {
            if (i != s) { others += held[i]; }
        }
        const std::uint32_t need = pages_for(s, tokens);
        if (others + need > pool) { return false; }
        held[s] = std::max(held[s], need);
        return true;
    }
};

struct Slot {
    bool request = false;
    std::uint64_t last_used = 0;
};

int test_grant() {
    int failures = 0;
    // Prompt, output and one round's drafts.
    failures += check(kv_page_grant(100, 50, 4096, 4) == 154, "prompt 100 + output 50 + drafts 4");
    // The output is bounded by the context left after the prompt, with the extra position.
    failures += check(kv_page_grant(4000, 1000, 4096, 0) == 4097,
                      "a long output is cut at the context and its extra position");
    // Drafts past the context end are not granted either.
    failures += check(kv_page_grant(4000, 97, 4096, 8) == 4097,
                      "drafts past the context end are not granted");
    failures += check(kv_page_grant(10, 0, 4096, 0) == 10, "no output: the prompt alone");
    return failures;
}

int test_fit() {
    int failures = 0;
    Pool pool{.pool = 10, .held = {4, 3, 2, 0}};
    std::vector<Slot> slots{{.request = true}, {.request = false}, {.request = true}, {}};
    // Busy sequences 0 and 2 hold 6 pages; sequence 1's pages are idle and can go back.
    failures += check(kv_pages_fit(pool, slots, 3, 4 * 64), "4 pages beside 6 busy ones fit");
    failures += check(!kv_pages_fit(pool, slots, 3, 4 * 64 + 1),
                      "5 pages beside 6 busy ones do not fit");
    // A sequence's own pages do not count against its grant.
    failures += check(kv_pages_fit(pool, slots, 0, 8 * 64), "sequence 0 may grow to 8 pages");
    return failures;
}

int test_release_least_recently_used() {
    int failures = 0;
    Pool pool{.pool = 10, .held = {3, 3, 3, 0}};
    std::vector<Slot> slots{{.request = false, .last_used = 7},
                            {.request = true, .last_used = 1},
                            {.request = false, .last_used = 2},
                            {}};
    std::vector<std::uint32_t> released;
    const auto release = [&](std::uint32_t i) {
        released.push_back(i);
        pool.held[i] = 0;
    };
    // 6 pages for sequence 3: the busy sequence 1 keeps its 3, idle sequence 2 (older) goes first,
    // and then idle sequence 0.
    grant_kv_pages(pool, slots, 3, 6 * 64, release);
    failures += check(released == std::vector<std::uint32_t>{2, 0},
                      "idle sequences go back least recently used first, as many as needed");
    failures += check(pool.held[1] == 3 && pool.held[3] == 6, "the busy sequence keeps its pages");

    // A grant that fits gives nothing back.
    released.clear();
    pool.held = {3, 3, 0, 0};
    grant_kv_pages(pool, slots, 2, 4 * 64, release);
    failures += check(released.empty(), "a grant that fits releases nothing");
    return failures;
}

int test_inconsistent_grant() {
    Pool pool{.pool = 4, .held = {4, 0}};
    std::vector<Slot> slots{{.request = true}, {}};
    try {
        grant_kv_pages(pool, slots, 1, 64, [&](std::uint32_t) {});
    } catch (const std::logic_error&) {
        return 0;
    }
    return check(false, "a grant beyond the busy sequences' pages throws");
}

} // namespace

int main() {
    int failures = test_grant() + test_fit() + test_release_least_recently_used() +
                   test_inconsistent_grant();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "kv page admission: all passed\n";
    return 0;
}
