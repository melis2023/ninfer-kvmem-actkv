#pragma once

// Admission to the shared KV page pool (--kv-page-budget) of an Engine core whose executor keeps
// its sequences' full-attention KV in pages of one pool: paged_kv(), kv_pool_pages(),
// pages_for(sequence, tokens), held_pages(sequence), reserve_pages(sequence, tokens),
// trim_pages(sequence, tokens) and reset(sequence, keep_pages). A request is granted the positions
// it can write before any work on its sequence and keeps them to its end; an idle sequence's
// pages go back, its prefix to the store first, least recently used first, when a grant needs
// them; and the head of the queue waits while the busy sequences' grants leave too few pages.

#include "runtime/engine/effective_thinking_budget.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace ninfer::runtime {

// The positions a request can write: its prompt, its output and the drafts of a speculative round
// past the last returned token, at most the context and its extra position.
[[nodiscard]] constexpr std::uint32_t kv_page_grant(std::uint32_t prompt,
                                                    std::uint32_t requested_output,
                                                    std::uint32_t max_context,
                                                    std::uint32_t drafts) noexcept {
    const std::uint32_t output = effective_output_capacity(requested_output, max_context, prompt);
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
        std::uint64_t(max_context) + 1, std::uint64_t(prompt) + output + drafts));
}

// Whether the pool holds `tokens` positions for idle sequence `s` beside the busy sequences'
// grants; the idle sequences' pages can go back.
template <class Executor, class Slots>
[[nodiscard]] bool kv_pages_fit(const Executor& executor, const Slots& slots, std::uint32_t s,
                                std::uint32_t tokens) {
    std::uint64_t needed = executor.pages_for(s, tokens);
    for (std::uint32_t i = 0; i < slots.size(); ++i) {
        if (i != s && slots[i].request) { needed += executor.held_pages(i); }
    }
    return needed <= executor.kv_pool_pages();
}

// Grants `tokens` positions to sequence `s`, giving idle sequences' pages back least recently used
// first: `release(i)` keeps what sequence i holds in the prefix store and clears it. Admission
// checked kv_pages_fit(), so the busy grants leave room.
template <class Executor, class Slots, class Release>
void grant_kv_pages(Executor& executor, const Slots& slots, std::uint32_t s, std::uint32_t tokens,
                    Release&& release) {
    while (!executor.reserve_pages(s, tokens)) {
        std::optional<std::uint32_t> victim;
        for (std::uint32_t i = 0; i < slots.size(); ++i) {
            if (i == s || slots[i].request || executor.held_pages(i) == 0) { continue; }
            if (!victim || slots[i].last_used < slots[*victim].last_used) { victim = i; }
        }
        if (!victim) { throw std::logic_error("inconsistent KV page grant"); }
        release(*victim);
    }
}

} // namespace ninfer::runtime
