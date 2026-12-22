#pragma once

// Admission to growing attention caches that share the device's room beside an elastic expert
// cache, for an Engine core whose executor reports shared_bytes(), context_bytes(positions) and
// backed_positions(sequence) (Flint, Gemma 4, DeepSeek-V4.1 and Mistral 5 with share_context):
// where the sequences' whole contexts do not fit at startup, they share the memory there is, as
// Qwen3.8-Flash-Next's sequences share their sparse-attention KV. A request holds the bytes of its
// grant (its prompt, output and a speculative round past them) while it runs; an idle sequence
// keeps the rows it is backed to until a grant needs them, then gives them back, least recently used
// first, its prefix going to the store first; and the head of the queue waits while the busy
// requests' grants leave too little room.

#include <ninfer/request.h>

#include "ninfer/request.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace ninfer::runtime {

// The bytes sequence `s` holds of the shared room with `positions` of its own: those its caches are
// backed to, and while a request runs on it, those of the request's grant (`grant(request)`).
template <class Executor, class Slots, class Grant>
[[nodiscard]] std::uint64_t shared_context_held(const Executor& executor, const Slots& slots,
                                                std::uint32_t s, std::uint32_t positions,
                                                Grant&& grant) {
    positions = std::max(positions, executor.backed_positions(s));
    if (slots[s].request) { positions = std::max(positions, grant(*slots[s].request)); }
    return executor.context_bytes(positions);
}

// Whether sequence `s` can hold `positions` beside the running requests' grants, the idle
// sequences giving theirs back, `s` its rows past `positions` too. Always true where nothing is
// shared.
template <class Executor, class Slots, class Grant>
[[nodiscard]] bool shared_context_fits(const Executor& executor, const Slots& slots,
                                       std::uint32_t s, std::uint32_t positions, Grant&& grant) {
    const std::uint64_t room = executor.shared_bytes();
    if (room == 0) { return true; }
    if (slots[s].request) { positions = std::max(positions, grant(*slots[s].request)); }
    std::uint64_t held = executor.context_bytes(positions);
    for (std::uint32_t t = 0; t < slots.size(); ++t) {
        if (t != s && slots[t].request) { held += shared_context_held(executor, slots, t, 0, grant); }
    }
    return held <= room;
}

// Gives sequence `s` room for its first `positions` positions, taking it from the idle sequences,
// the least recently used first, and last from the rows of idle `s` past `positions`:
// `release(t)` keeps what sequence t holds in the prefix store and clears it. Overloaded where the
// running requests leave too little.
template <class Executor, class Slots, class Grant, class Release>
void hold_shared_context(const Executor& executor, const Slots& slots, std::uint32_t s,
                         std::uint32_t positions, Grant&& grant, Release&& release) {
    const std::uint64_t room = executor.shared_bytes();
    if (room == 0) { return; }
    for (;;) {
        std::uint64_t held = shared_context_held(executor, slots, s, positions, grant);
        std::optional<std::uint32_t> victim;
        for (std::uint32_t t = 0; t < slots.size(); ++t) {
            if (t == s) { continue; }
            const std::uint64_t bytes = shared_context_held(executor, slots, t, 0, grant);
            held += bytes;
            if (slots[t].request || bytes == 0) { continue; }
            if (!victim || slots[t].last_used < slots[*victim].last_used) { victim = t; }
        }
        if (held <= room) { return; }
        if (!victim && !slots[s].request && executor.backed_positions(s) > positions) {
            victim = s;
        }
        if (!victim) {
            throw RequestError(RequestErrorKind::Overloaded,
                               "the sequences' shared attention caches have no room left");
        }
        release(*victim);
    }
}

} // namespace ninfer::runtime
