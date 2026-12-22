// Admission to growing attention caches that share the device's room beside an elastic expert
// cache (runtime/engine/shared_context.h): what a sequence holds, whether a grant fits beside the
// running requests, which idle sequences give their rows back, and the refusal when none can.

#include "runtime/engine/shared_context.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

using ninfer::RequestError;
using ninfer::RequestErrorKind;
using ninfer::runtime::hold_shared_context;
using ninfer::runtime::shared_context_fits;
using ninfer::runtime::shared_context_held;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// Caches of 1,000 bytes a 256-position tile, `room` bytes shared; sequence i backed to backed[i].
struct Caches {
    std::uint64_t room = 0;
    std::vector<std::uint32_t> backed;

    [[nodiscard]] std::uint64_t shared_bytes() const { return room; }
    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const {
        return std::uint64_t(positions + 255) / 256 * 1000;
    }
    [[nodiscard]] std::uint32_t backed_positions(std::uint32_t s) const { return backed.at(s); }
};

// A request is the positions of its grant.
struct Slot {
    std::optional<std::uint32_t> request;
    std::uint64_t last_used = 0;
};

const auto grant = [](std::uint32_t positions) { return positions; };

int test_held() {
    int failures = 0;
    const Caches caches{.room = 10'000, .backed = {512, 300, 0}};
    std::vector<Slot> slots{{.request = 1000}, {}, {}};
    // A busy sequence holds its grant's tiles even before its rows reach them.
    failures += check(shared_context_held(caches, slots, 0, 0, grant) == 4000,
                      "a running request holds its whole grant");
    // An idle sequence holds what it is backed to.
    failures += check(shared_context_held(caches, slots, 1, 0, grant) == 2000,
                      "an idle sequence holds its backed rows");
    failures += check(shared_context_held(caches, slots, 2, 600, grant) == 3000,
                      "a new grant counts its own tiles");
    return failures;
}

int test_fit() {
    int failures = 0;
    const Caches caches{.room = 6000, .backed = {1024, 768, 256, 0}};
    std::vector<Slot> slots{{.request = 1024}, {}, {.request = 256}, {}};
    // Busy sequences 0 and 2 hold 5,000 bytes; sequence 1's 3,000 are idle and can go back.
    failures += check(shared_context_fits(caches, slots, 3, 256, grant),
                      "one tile beside 5,000 busy bytes fits");
    failures += check(!shared_context_fits(caches, slots, 3, 257, grant),
                      "two tiles beside 5,000 busy bytes do not fit");
    // An idle sequence's rows past the grant can go back too.
    failures += check(shared_context_fits(caches, slots, 1, 256, grant),
                      "an idle sequence's own rows past its grant do not count");
    // Nothing shared: every grant fits.
    const Caches unshared{.room = 0, .backed = {1024, 768, 256, 0}};
    failures += check(shared_context_fits(unshared, slots, 3, 1u << 30, grant),
                      "without shared room every grant fits");
    return failures;
}

int test_release_least_recently_used() {
    int failures = 0;
    Caches caches{.room = 8000, .backed = {768, 768, 768, 0}};
    std::vector<Slot> slots{{.last_used = 7}, {.request = 768, .last_used = 1}, {.last_used = 2}, {}};
    std::vector<std::uint32_t> released;
    const auto release = [&](std::uint32_t i) {
        released.push_back(i);
        caches.backed[i] = 0;
    };
    // 5,000 bytes for sequence 3 beside 9,000 held: idle sequence 2 (older) goes first, then 0.
    hold_shared_context(caches, slots, 3, 1280, grant, release);
    failures += check(released == std::vector<std::uint32_t>{2, 0},
                      "idle sequences go back least recently used first, as many as needed");
    failures += check(caches.backed[1] == 768, "the busy sequence keeps its rows");

    // A grant that fits gives nothing back.
    released.clear();
    caches.backed = {768, 768, 0, 0};
    hold_shared_context(caches, slots, 2, 512, grant, release);
    failures += check(released.empty(), "a grant that fits releases nothing");

    // With no other idle rows, the target's own rows past its grant go last.
    released.clear();
    caches.backed = {0, 768, 1024, 0};
    slots[0].request = 768;
    hold_shared_context(caches, slots, 2, 256, grant, release);
    failures += check(released == std::vector<std::uint32_t>{2},
                      "an idle target gives back its rows past the grant when nothing else can");
    return failures;
}

int test_overloaded() {
    Caches caches{.room = 4000, .backed = {1024, 0}};
    std::vector<Slot> slots{{.request = 1024}, {}};
    try {
        hold_shared_context(caches, slots, 1, 256, grant, [](std::uint32_t) {});
    } catch (const RequestError& error) {
        return check(error.kind() == RequestErrorKind::Overloaded,
                     "a grant the running requests leave no room for is Overloaded");
    }
    return check(false, "a grant beyond the running requests' room throws");
}

} // namespace

int main() {
    const int failures =
        test_held() + test_fit() + test_release_least_recently_used() + test_overloaded();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "shared context admission: all passed\n";
    return 0;
}
