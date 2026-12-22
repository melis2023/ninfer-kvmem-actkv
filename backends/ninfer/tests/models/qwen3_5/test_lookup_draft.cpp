// Context-lookup drafting is exact by construction -- the verify step rejects a wrong guess -- so
// what these checks defend is not correctness of output but the properties the round economics
// depend on: that a miss reports zero rather than a stale or partial draft, that the *most recent*
// occurrence is the one continued unless the sequence is already copying another, that a stale copy
// source falls back to the scan, and that a proposal never runs off the end of the ledger.

#include "runtime/contract/draft_round.h"
#include "runtime/contract/lookup_draft.h"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::runtime;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void continues_the_earlier_occurrence() {
    LookupCursor lag;
    const std::vector<TokenId> ledger{1, 2, 3, 4, 1, 2};
    TokenId out[8]{};
    // The earlier "1 2" was followed by "3 4", then by the tail itself.
    require(lookup_draft(ledger, 2, 4, out, lag) == 4, "expected four drafts");
    require(out[0] == 3 && out[1] == 4 && out[2] == 1 && out[3] == 2, "wrong continuation");
}

void extends_only_strong_matches_in_committed_history() {
    const std::vector<TokenId> history{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                                       1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 77, 78,
                                       1, 2, 3, 4};
    const std::vector<TokenId> seven{6, 7, 8, 9, 10, 11, 12};
    auto proposal = seven;
    extend_copy(history, 5, proposal, 8, 8);
    require(proposal.size() == 8 && proposal.back() == 77, "latest match and context limit");
    proposal = seven;
    extend_copy(history, 0, proposal, 8, 63);
    require(proposal == seven, "ignored the anchor in a short proposal");
    extend_copy(history, 5, proposal, 13, 63);
    require(proposal == seven, "ignored a longer requested n-gram");
    proposal = {77, 88, 99, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    extend_copy(history, 0, proposal, 8, 63);
    require(proposal.size() == 21 && proposal[15] == 77 && proposal.back() == 4,
            "long proposal did not stop at the committed history boundary");
}

void a_miss_reports_zero() {
    LookupCursor lag;
    const std::vector<TokenId> ledger{1, 2, 3, 4, 5, 6};
    TokenId out[8]{};
    // No earlier "5 6": the round must see zero and fall back to a plain step.
    require(lookup_draft(ledger, 2, 4, out, lag) == 0, "a miss must report zero");
}

void the_most_recent_occurrence_wins() {
    LookupCursor lag;
    // Two earlier "9 9" runs. The nearer one was followed by 7, the older by 5; in repetitive text
    // the nearer copy is the better guess, so the scan runs backwards.
    const std::vector<TokenId> ledger{9, 9, 5, 9, 9, 7, 0, 9, 9};
    TokenId out[8]{};
    require(lookup_draft(ledger, 2, 2, out, lag) == 2, "expected two drafts");
    require(out[0] == 7 && out[1] == 0, "took an older occurrence over a nearer one");
}

void a_proposal_never_runs_past_the_ledger() {
    LookupCursor lag;
    const std::vector<TokenId> ledger{4, 5, 6, 4, 5};
    TokenId out[8]{};
    // Only three tokens followed the earlier "4 5", however many were asked for.
    require(lookup_draft(ledger, 2, 8, out, lag) == 3, "clamp to what actually followed");
    require(out[0] == 6 && out[1] == 4 && out[2] == 5, "wrong clamped continuation");
}

void degenerate_arguments_are_refused() {
    LookupCursor lag;
    const std::vector<TokenId> ledger{1, 2, 3};
    TokenId out[4]{};
    require(lookup_draft(ledger, 0, 4, out, lag) == 0, "a zero n-gram matches everything; refuse it");
    require(lookup_draft(ledger, 2, 0, out, lag) == 0, "no room for drafts");
    require(lookup_draft(ledger, 2, 4, nullptr, lag) == 0, "no destination");
    const std::vector<TokenId> shorter{1, 2};
    require(lookup_draft(shorter, 3, 2, out, lag) == 0, "ledger shorter than the n-gram");
    const std::vector<TokenId> exact{1, 2};
    require(lookup_draft(exact, 2, 2, out, lag) == 0, "nothing precedes the tail to match against");
}

void a_copy_keeps_its_source() {
    // Two versions of one passage: "10 11 12 13" and the newer "10 11 12 14". The sequence copies the
    // older one, which only the token before "10" tells apart.
    std::vector<TokenId> ledger{5, 10, 11, 12, 13, 7, 10, 11, 12, 14, 8, 5, 10};
    TokenId out[8]{};
    LookupCursor lag;
    require(lookup_draft(ledger, 2, 3, out, lag) == 3 && out[0] == 11 && out[2] == 13,
            "the only occurrence of \"5 10\" starts the copy");
    // "10 11" and then "11 12" occur in both versions; the newer one would win a scan.
    ledger.push_back(11);
    require(lookup_draft(ledger, 2, 2, out, lag) == 2 && out[0] == 12 && out[1] == 13,
            "the copy left its source for the newer version");
    ledger.push_back(12);
    require(lookup_draft(ledger, 2, 1, out, lag) == 1 && out[0] == 13, "the copy lost its source");
    LookupCursor fresh;
    require(lookup_draft(ledger, 2, 1, out, fresh) == 1 && out[0] == 14,
            "without a copy the newest occurrence wins");
}

void a_stale_source_falls_back_to_the_scan() {
    const std::vector<TokenId> ledger{9, 9, 5, 9, 9, 7, 0, 9, 9};
    TokenId out[8]{};
    // Beyond the ledger (another request's value), and an earlier position whose tokens differ.
    for (const std::size_t stale : {std::size_t{1000}, std::size_t{9}, std::size_t{6}}) {
        LookupCursor lag{.lag = stale};
        require(lookup_draft(ledger, 2, 2, out, lag) == 2 && out[0] == 7 && out[1] == 0,
                "a stale copy source was proposed");
        require(lag.lag == 4, "the scan's occurrence is the new copy source");
    }
    // A miss keeps the source for kLookupHotSpan tokens past its last match, then forgets it.
    std::vector<TokenId> unique{1, 2, 3, 4, 5, 6};
    LookupCursor lag{.lag = 3, .matched = 6};
    require(lookup_draft(unique, 2, 4, out, lag) == 0 && lag.lag == 3, "a miss forgot the source");
    for (TokenId t = 100; unique.size() <= 6 + kLookupHotSpan; ++t) { unique.push_back(t); }
    require(lookup_draft(unique, 2, 4, out, lag) == 0 && lag.lag == 0,
            "a miss past the span must forget the source");
    // A source matched in a longer ledger (another request's, a rewound one) is forgotten too.
    LookupCursor rewound{.lag = 3, .matched = 50};
    const std::vector<TokenId> shorter{1, 2, 3, 4, 5, 6};
    require(lookup_draft(shorter, 2, 4, out, rewound) == 0 && rewound.lag == 0,
            "a source from a longer ledger must be forgotten");
}

// An edit inside a copy: the copy resumes near its source once the last kLookupHotNgram tokens
// match there, before the N-gram matches again and before a newer occurrence elsewhere.
void an_edit_resumes_the_copy() {
    // The source: 20..39. A later, unrelated occurrence of 33..36 followed by 90 91.
    std::vector<TokenId> ledger;
    for (TokenId t = 20; t < 40; ++t) { ledger.push_back(t); }
    ledger.insert(ledger.end(), {7, 33, 34, 35, 36, 90, 91, 7});
    // The output copies 20..27 (an 8-gram), so the copy's source is position 8.
    for (TokenId t = 20; t < 28; ++t) { ledger.push_back(t); }
    TokenId out[8]{};
    LookupCursor cursor;
    require(lookup_draft(ledger, 8, 4, out, cursor) == 4 && out[0] == 28, "the copy starts");
    // The output changes 28 to 128 and goes on with 29 30 31: three tokens past the change the
    // last four do not match yet.
    ledger.insert(ledger.end(), {128, 29, 30});
    require(lookup_draft(ledger, 8, 4, out, cursor) == 0, "too few tokens past the change");
    // Four tokens past the change (29 30 31 32 at the source), the copy resumes at 33.
    ledger.insert(ledger.end(), {31, 32});
    require(lookup_draft(ledger, 8, 4, out, cursor) == 4 && out[0] == 33 && out[3] == 36,
            "the copy did not resume past the change");
    // An inserted token: the source stays behind the output by one, and is found again.
    ledger.insert(ledger.end(), {33, 34, 77, 35, 36, 37, 38});
    require(lookup_draft(ledger, 8, 2, out, cursor) == 2 && out[0] == 39 && out[1] == 7,
            "the copy did not resume past an insertion");
    // Without a copy, the four tokens 35 36 37 38 alone never propose: N stays 8.
    LookupCursor none;
    require(lookup_draft(ledger, 8, 2, out, none) == 0, "a cold lookup took a short n-gram");
}

// A lookup's width a round: its own option within the family's widest verification, else the
// family's automatic width within it, nothing without a lookup.
void a_lookup_round_has_its_own_width() {
    SpeculativeOptions speculative;
    require(lookup_round_width(speculative, 7, 3, "test") == 0, "no lookup, no width");
    speculative.lookup_ngram = 4;
    require(lookup_round_width(speculative, 15, 7, "test") == 7, "the family's automatic width");
    require(lookup_round_width(speculative, 7, 3, "test") == 3,
            "another family's automatic width");
    require(lookup_round_width(speculative, 4, 7, "test") == 4,
            "the automatic width within the family's widest");
    speculative.draft_tokens        = 2;
    speculative.lookup_draft_tokens = 5;
    require(lookup_round_width(speculative, 7, 3, "test") == 5,
            "the lookup's own width, apart from the drafter's");
    speculative.lookup_draft_tokens = 8;
    bool refused = false;
    try {
        (void)lookup_round_width(speculative, 7, 3, "test");
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a width past the family's widest must be refused");
    speculative.lookup_ngram        = 0;
    speculative.lookup_draft_tokens = 3;
    refused                         = false;
    try {
        (void)lookup_round_width(speculative, 15, 7, "test");
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a width without a lookup must be refused");
}

void replacement_and_rewind_drop_old_links() {
    LookupIndex index;
    LookupCursor cursor;
    TokenId out[8]{};
    std::vector<TokenId> ledger(20000, 0);
    const auto lookup = [&] { return lookup_draft(ledger, 3, 8, out, cursor, &index); };
    for (int generation = 1; generation <= 2; ++generation) {
        index.reset();
        cursor = {};
        std::fill(ledger.begin(), ledger.end(), 0);
        const auto at = std::size_t(generation * 100);
        for (auto i : {at, at + 50}) {
            ledger[i] = 3;
            ledger[i + 1] = 4;
            ledger[i + 2] = 5;
            ledger[i + 3] = static_cast<TokenId>(i);
        }
        ledger[at + 90] = 3;
        ledger[at + 91] = 9;
        ledger[at + 92] = 5; // Same endpoints, different middle.
        for (int i = 1; i <= 3; ++i) {
            ledger.back() = 50 + i;
            require(lookup() == 0, "indexed miss proposed tokens");
        }
        ledger.insert(ledger.end(), {3, 4, 5});
        require(lookup() == 8 && out[0] == static_cast<TokenId>(at + 50),
                "lookup lost the newest match after replacing a prefix");
    }
    ledger.resize(18000);
    cursor = {};
    ledger[190] = 6;
    ledger[191] = 7;
    ledger[192] = 8;
    ledger[193] = 9;
    ledger.insert(ledger.end(), {6, 7, 8});
    require(lookup() == 8 && out[0] == 9, "a rewind left an indexed suffix");
}

void latest_match_across_offsets() {
    // All four offsets and a partial last group. A newer near match has the
    // same internal tokens but different ends. The last token is provisional.
    const std::vector<TokenId> key{3, 5, 7, 9, 11, 13, 15, 17};
    for (int offset = 0; offset < 4; ++offset) {
        for (int remainder = 0; remainder < 4; ++remainder) {
            std::vector<TokenId> ledger(20000 + remainder, 0);
            for (const int at : {103, 512 + offset, 823}) {
                std::copy(key.begin(), key.end(), ledger.begin() + at);
                ledger[at + key.size()] = at;
            }
            ledger[823] = 4;
            ledger.insert(ledger.end(), key.begin(), key.end());
            LookupIndex index;
            LookupCursor cursor;
            TokenId out[8]{};
            for (int miss = 0; miss < 3; ++miss) {
                ledger.back() = 50 + miss;
                require(lookup_draft(ledger, 8, 8, out, cursor, &index) == 0,
                        "a partial match must not propose tokens");
            }
            ledger.back() = key.back();
            require(lookup_draft(ledger, 8, 8, out, cursor, &index) == 8 && out[0] == 512 + offset,
                    "the newest full match wins across chain offsets");
            // A run of equal tokens ends with a match one position back.
            ledger.insert(ledger.end(), 9, 77);
            cursor = {};
            require(lookup_draft(ledger, 8, 8, out, cursor, &index) == 1 && out[0] == 77,
                    "the last overlapping match remains eligible");
        }
    }
}

void a_copy_is_as_long_as_it_agrees() {
    LookupCursor cursor;
    std::vector<TokenId> ledger{9, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4};
    TokenId out[4]{};
    require(!lookup_copies(ledger, cursor, 2), "no source, no copy");
    require(lookup_draft(ledger, 2, 4, out, cursor) == 4 && out[0] == 5, "wrong source");
    require(lookup_copies(ledger, cursor, 4), "the last four tokens are the source's");
    require(!lookup_copies(ledger, cursor, 5), "the fifth one back is not");
    require(!lookup_copies(ledger, cursor, 6), "a source without that many tokens before it");
    ledger.push_back(5);
    require(lookup_copies(ledger, cursor, 5), "the copy grows with the ledger");
    ledger.push_back(60);
    require(!lookup_copies(ledger, cursor, 1), "a changed token ends it");
}

void indexed_proposals_match_the_scan() {
    LookupIndex index;
    for (const std::uint32_t n : {1U, 4U, 7U, 8U, 9U, 16U}) {
        index.reset();
        LookupCursor scan, fast;
        std::vector<TokenId> ledger;
        for (int i = 0; i < 65537; ++i) { ledger.push_back((i * 53 + i / 11) % 211); }
        for (int i = 0; i < 300; ++i) {
            ledger.push_back(i < 5 || i % 53 == 0 ? 300 + i : ledger[i * 3 / 149 * 311 + i]);
            TokenId a[31]{}, b[31]{};
            const auto m = lookup_draft(ledger, n, 31, a, scan);
            const auto k = lookup_draft(ledger, n, 31, b, fast, &index);
            require(m == k && std::equal(a, a + m, b) && scan.lag == fast.lag &&
                        scan.matched == fast.matched, "lookup differs after indexing");
        }
    }
}

void verification_fits_one_round() {
    for (unsigned slots = 1; slots <= 64; ++slots) {
        for (unsigned width = 0; width <= 15; ++width) {
            const auto rows = verification_rows(slots, width);
            const auto peak = width ? std::max(width, std::min(slots, 3U)) : 0U;
            require(rows == peak, "verification storage must follow active requests");
            for (unsigned n = 1; n <= slots; ++n) {
                require(n * round_drafts(n, width) <= rows, "a verification round must fit");
            }
        }
    }
}

} // namespace

int main() {
    try {
        verification_fits_one_round();
        latest_match_across_offsets();
        indexed_proposals_match_the_scan();
        replacement_and_rewind_drop_old_links();
        continues_the_earlier_occurrence();
        extends_only_strong_matches_in_committed_history();
        a_miss_reports_zero();
        the_most_recent_occurrence_wins();
        a_proposal_never_runs_past_the_ledger();
        degenerate_arguments_are_refused();
        a_copy_keeps_its_source();
        a_stale_source_falls_back_to_the_scan();
        an_edit_resumes_the_copy();
        a_copy_is_as_long_as_it_agrees();
        a_lookup_round_has_its_own_width();
        std::printf("lookup draft checks passed\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
