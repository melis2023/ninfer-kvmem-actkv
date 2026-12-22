#pragma once

#include "ninfer/base.h"
#include "ninfer/engine_options.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::runtime {

// Context-lookup drafting: propose the continuation that followed the last time this n-gram
// appeared.
//
// A draft model guesses what comes next from weights; this guesses it from the text already in
// front of it, which costs no device work at all. It is worthless on free-form prose and close to
// perfect wherever the output repeats the input -- summarising, editing, answering from a retrieved
// passage, or emitting code that reuses names and structure already on screen. Those are the cases
// a draft head is weakest on, which is why the two are complements rather than alternatives.
//
// It is exact. The proposal is one-hot, the verify step accepts the longest correct prefix and
// commits the target model's own argmax at the first mismatch, so a wrong guess costs throughput
// and never changes a token.
//
// MEASURED, 2026-09-19, Qwen3.8-27B on one 3090, `-pg 4096,256`, MTP with the optimised draft head,
// lookup preferred over the head's proposal whenever it matches:
//
//   n-gram    2      3      4      6      8     16     off
//   decode  135.6  148.9  143.5  145.2  148.7  148.5  144.9 tok/s
//   accept   0.87   1.00   0.96   0.97   1.00   1.00   0.964
//
// **Short n-grams lose.** At 2 the proposal is worse than the draft head's and decode drops 7%: a
// two-token context matches all over the place and the continuations disagree. From 8 up every
// match that fires is correct -- acceptance is exactly 1.0 -- and decode gains ~3%.
//
// **The gain is small because there was little to win.** The draft head already accepts 95-96% on
// this model, so a perfect drafter is worth +5.5% at K=3 and +13% at K=5 and no more; this takes
// about half of that (K=5: 182.7 -> 191.0 tok/s). Anyone expecting the large numbers reported for
// lookup drafting elsewhere should check the baseline's acceptance first -- against a weak drafter
// the same technique is transformative, and against this one it is a trim.
//
// **Where the headroom was:** at 100% acceptance tokens per round is set by the draft window, which
// was capped at five (K=3/4/5: 148.9/169.3/191.0 tok/s). The cap is now kMtpDecodeMaximumDrafts =
// 15, and the lookup proposes up to the same window. MEASURED, 2026-09-28, same card and model,
// rk4v4, 512 tokens of a "rename an identifier, return the whole file" answer: K=15 decodes at
// 262.6 tok/s without lookup and 262.4 with --lookup-ngram 8, at the same 12.46 tokens per round.
// On output that copies its input the draft head copies too, so the wider window, not the lookup,
// is what pays there; the lookup's remaining value is the case the head misses.
//
// **A copy keeps its source.** When the text occurs several times (two versions of a file, a passage
// quoted twice), the newest occurrence of the last N tokens is often not the one the output is
// copying: the newest version wins every tie and the round fails at each place the versions differ.
// The cursor's `lag` remembers the copy a sequence followed, as the distance from the ledger's end
// to the copy's next source token. While that source still matches the last N tokens it is proposed
// again, and the newest occurrence only when it does not. A wrong lag costs nothing: the source is
// compared before it is proposed, so a stale value from another request, a rewound ledger or a
// rejected round finds no match and falls back to the scan. Simulated with the Qwen3.5 tokenizer and
// greedy acceptance on six of this repository's files, each shown as two versions (three
// identifiers renamed, small numbers changed) and then copied again, 400 tokens each; rounds
// newest-first / keeping the copy / an oracle that takes the best of every occurrence (an n-gram
// tree's ceiling):
//
//   N, drafts           two versions       one file, one identifier renamed
//   4, 7                381 / 312 / 306    461 / 438 / 430
//   8, 7                363 / 331 / 330    581 / 581 / 578
//   8, 15               208 / 185 / 180    457 / 454 / 453
//
// **An edit does not end the copy.** Output that copies its input with changes (renamed
// identifiers, changed lines, a few inserted or deleted ones) breaks the N-gram at every change, and
// the scan finds the source again only once N tokens past the change match. `cursor` keeps the copy's
// source through such misses for kLookupHotSpan tokens past its last match, and re-acquires it as
// soon as the last kLookupHotNgram tokens match within kLookupHotWindow positions of where the source
// would be: a changed token or line resumes the copy four tokens past it instead of N. Simulated with
// greedy acceptance on six of this repository's files split into words, spaces and punctuation (not
// the model's tokens), each copied with three identifiers renamed, six lines changed, two short
// insertions and two deletions (12,171 tokens), N = 8, rounds without and with the re-acquisition:
//
//   drafts       7              15             31
//   rounds    2,558 / 2,258  1,873 / 1,557  1,537 / 1,214   (-12%, -17%, -21%)
//
// with 23 / 28, 18 / 24 and 15 / 21 proposals that the first token already refuted.
//
// Returns the number of drafts written, and zero when the n-gram has not been seen before -- which
// the round already treats as a plain decode step. `cursor` is the sequence's own; a default one is
// "none".
struct LookupCursor {
    // The distance from the ledger's end to the copy's next source token; zero: no copy.
    std::size_t lag = 0;
    // The ledger's size when the copy's source last matched.
    std::size_t matched = 0;
};

// The re-acquisition of a copy after an edit (see above): the tokens that must match near the copy's
// source, how far from it they may, and for how many tokens past its last match.
inline constexpr std::uint32_t kLookupHotNgram = 4;
inline constexpr std::size_t kLookupHotWindow  = 64;
inline constexpr std::size_t kLookupHotSpan    = 64;

// A request only indexes complete n-grams before its tail, so a temporary last
// token cannot enter the chains. Reset before replacing any committed prefix,
// even if the replacement has the same length.
class LookupIndex {
public:
    void reset() noexcept { *this = {}; }

    template<class Matches>
    std::size_t latest(std::span<const TokenId> ledger, std::size_t n, Matches matches) {
        const auto count         = ledger.size() - n;
        const std::size_t stride = n >= 8 ? 4 : 1;
        if (count < indexed_ || n != ngram_) {
            reset();
            ngram_ = n;
        }
        // Every n-gram starting at 4i through 4i+3 contains [4i+3,4i+n).
        // One chain entry for this shared slice covers all four starts. Even
        // in the last partial group the slice ends before the temporary tail
        // token. Short n-grams keep one entry per start.
        const auto groups = (count + stride - 1) / stride;
        if (count >= kMinimum && count <= UINT32_MAX && misses_ == 2 && prepare(groups)) {
            const auto bucket = [&](std::size_t i) {
                const auto key = std::uint32_t(ledger[i]) * 0x9e3779b1U +
                                 std::uint32_t(ledger[i + n - stride]) * 0x85ebca77U;
                return (key ^ (key >> 16)) & (kBuckets - 1);
            };
            for (auto i = previous_.size(); i < groups; ++i) {
                auto& head = heads_[bucket(stride * i + stride - 1)];
                previous_.push_back(head);
                head = static_cast<std::uint32_t>(i + 1);
            }
            indexed_ = count;
            // Each offset has its own newest-first chain. An older match in
            // the first chain must not hide a newer one at another offset.
            std::size_t best = count;
            for (std::size_t d = 0; d < stride; ++d) {
                const auto head = heads_[bucket(count + d)];
                for (auto link = head; link; link = previous_[link - 1]) {
                    const auto start = stride * std::size_t(link) - 1 - d;
                    if (start >= count) { continue; }
                    if (best != count && start <= best) { break; }
                    if (matches(start, n)) {
                        best = start;
                        break;
                    }
                }
            }
            return best;
        }
        // Batch the last-token comparisons in the initial scans. Verify
        // candidates in reverse order, including overlapping copies.
        std::size_t end = count;
        while (end >= 8) {
            unsigned mask = 0;
            for (unsigned j = 0; j < 8; ++j) {
                mask |= unsigned(ledger[end + n - 2 - j] == ledger.back()) << j;
            }
            if (mask != 0) {
                for (unsigned j = 0; j < 8; ++j) {
                    if ((mask & (1U << j)) && matches(end - 1 - j, n)) { return end - 1 - j; }
                }
            }
            end -= 8;
        }
        while (end > 0) {
            --end;
            if (matches(end, n)) { return end; }
        }
        if (count >= kMinimum && misses_ < 2) { ++misses_; }
        return count;
    }

private:
    static constexpr std::size_t kMinimum = 16384;
    static constexpr std::size_t kBuckets = 16384;
    std::vector<std::uint32_t> heads_, previous_;
    std::size_t ngram_ = 0, indexed_ = 0;
    unsigned misses_   = 0;

    bool prepare(std::size_t count) {
        try {
            if (heads_.empty()) { heads_.resize(kBuckets); }
            if (count > previous_.capacity()) {
                previous_.reserve(std::max(count + 1024, previous_.capacity() * 2));
            }
            return true;
        } catch (const std::bad_alloc&) {
            reset();
            return false;
        }
    }
};

[[nodiscard]] inline std::uint32_t lookup_draft(std::span<const TokenId> ledger,
                                                std::uint32_t ngram, std::uint32_t max_drafts,
                                                TokenId* out, LookupCursor& cursor,
                                                LookupIndex* index = nullptr) {
    if (ngram == 0 || max_drafts == 0 || out == nullptr) { return 0; }
    const std::size_t size = ledger.size();
    if (size <= ngram) { return 0; }

    // Whether the n tokens from `start` are the ledger's last n, whose last token is the one just
    // committed.
    const auto matches = [&](std::size_t start, std::size_t n) {
        const TokenId* const tail = ledger.data() + (size - n);
        for (std::size_t j = 0; j < n; ++j) {
            if (ledger[start + j] != tail[j]) { return false; }
        }
        return true;
    };
    const auto propose = [&](std::size_t follow) {
        const std::size_t available = size - follow;
        const auto count =
            static_cast<std::uint32_t>(available < max_drafts ? available : max_drafts);
        for (std::uint32_t j = 0; j < count; ++j) { out[j] = ledger[follow + j]; }
        cursor.lag     = size - follow;
        cursor.matched = size;
        return count;
    };

    // The copy this sequence followed, where its source has advanced with the ledger, else near it.
    if (cursor.lag > 0 && cursor.lag < size && cursor.matched <= size) {
        const std::size_t follow = size - cursor.lag;
        if (follow >= ngram && matches(follow - ngram, ngram)) { return propose(follow); }
        if (ngram > kLookupHotNgram && size - cursor.matched <= kLookupHotSpan) {
            const std::size_t hot = kLookupHotNgram;
            for (std::size_t d = 0; d <= kLookupHotWindow; ++d) {
                // Ahead of the source first (a deletion), then behind it (an insertion).
                if (const std::size_t e = follow + d; e >= hot && e < size && matches(e - hot, hot)) {
                    return propose(e);
                }
                if (d > 0 && d <= follow) {
                    if (const std::size_t e = follow - d; e >= hot && matches(e - hot, hot)) {
                        return propose(e);
                    }
                }
            }
        }
    }

    if (index != nullptr) {
        const auto start = index->latest(ledger, ngram, matches);
        if (start < size - ngram) { return propose(start + ngram); }
    } else {
        for (std::size_t start = size - ngram; start-- > 0;) {
            if (matches(start, ngram)) { return propose(start + ngram); }
        }
    }
    if (cursor.matched > size || size - cursor.matched > kLookupHotSpan) { cursor = {}; }
    return 0;
}

// A model proposal may already end in a copy. Extend it only from committed tokens.
// Search for a strong match without adding speculative tokens to the request's index.
inline void extend_copy(std::span<const TokenId> history, TokenId anchor,
                        std::vector<TokenId>& proposal, std::uint32_t ngram, std::uint32_t limit) {
    const auto model = static_cast<std::uint32_t>(proposal.size());
    const std::size_t n = std::max<std::size_t>(12, ngram);
    if (model == 0 || model >= limit || history.size() <= n) { return; }
    // Match the end of [history, anchor, proposal]. At most n tokens are needed.
    const std::size_t prefix = n > model ? n - model - 1 : 0;
    const auto tail = history.last(prefix);
    const auto suffix = std::span<const TokenId>(proposal).last(std::min<std::size_t>(n, model));
    for (std::size_t end = history.size(); end-- > n;) {
        if (history[end - 1] != proposal.back()) { continue; }
        const auto candidate = history.subspan(end - n, n);
        if (n > model && (candidate[prefix] != anchor ||
                          !std::equal(tail.begin(), tail.end(), candidate.begin()))) {
            continue;
        }
        if (!std::equal(suffix.begin(), suffix.end(), candidate.last(suffix.size()).begin())) {
            continue;
        }
        const auto copy = history.subspan(
            end, std::min<std::size_t>(history.size() - end, limit - model));
        proposal.insert(proposal.end(), copy.begin(), copy.end());
        break;
    }
}

// Whether the ledger's last `tokens` tokens are those before `cursor`'s source: after a lookup that
// matched N of them, whether the sequence has followed the source for that long.
[[nodiscard]] inline bool lookup_copies(std::span<const TokenId> ledger, const LookupCursor& cursor,
                                        std::size_t tokens) noexcept {
    if (cursor.lag == 0 || ledger.size() < tokens + cursor.lag) { return false; }
    const TokenId* const end = ledger.data() + ledger.size();
    return std::equal(end - tokens, end, end - tokens - cursor.lag);
}

// The most drafts a context lookup proposes a round: 0 without --lookup-ngram, else
// --lookup-draft-tokens within `widest`, the family's widest verification, or the family's
// `automatic` width. The width is the lookup's own: a drafter's rounds keep --draft-tokens, and a
// round verifies as many drafts as its rows propose.
[[nodiscard]] inline std::uint32_t lookup_round_width(const SpeculativeOptions& speculative,
                                                      std::uint32_t widest, std::uint32_t automatic,
                                                      const std::string& family) {
    if (speculative.lookup_ngram == 0) {
        if (speculative.lookup_draft_tokens != 0) {
            throw std::invalid_argument("--lookup-draft-tokens requires --lookup-ngram");
        }
        return 0;
    }
    if (speculative.lookup_draft_tokens > widest) {
        throw std::invalid_argument(family + " verifies 1 to " + std::to_string(widest) +
                                    " drafts of a context lookup a round (--lookup-draft-tokens)");
    }
    return speculative.lookup_draft_tokens != 0 ? speculative.lookup_draft_tokens
                                                : std::min(automatic, widest);
}

} // namespace ninfer::runtime
