// Muse Glimmer over two devices (one card twice where the machine has one): the head and the
// DFlash2 drafter divided over the ranks against both on rank 0, on a real artifact (skipped
// without one):
//   NINFER_MUSE_ARTIFACT  a .ninfer of the family with its drafter
//   NINFER_TEST_KV        the full-attention blocks' --kv-dtype (F16 without it)
//
// A row of the head is the same product on either rank, so the logits of prompt passes (of one
// sequence, of two, and of branches), of decode steps of one and two sequences, and of
// verifications are the same bits. The drafter's ranks sum
// two FP32 partials where one device sums a row, so its drafts may differ where two candidates
// nearly tie: a round's first draft must agree in 9 of 10 rounds and the drafts of the divided
// drafter must be accepted nearly as often as the other's. A second pass over the same rounds,
// from captured graphs, gives the first one's drafts and logits.
#include "core/device.h"
#include "models/muse_glimmer/executor.h"
#include "../real_test_env.h"
#include "../shared_prompt_check.h"
#include "../wide_decode_check.h"
#include "largest_error.h"
#include "real_load.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

constexpr std::uint32_t kDrafts = 7, kRounds = 40, kLookup = 39;

struct Trace {
    std::vector<std::vector<float>> logits;
    std::vector<std::int32_t> text;                // the greedy continuation
    std::vector<std::array<std::int32_t, kDrafts>> drafts; // of each round
    std::uint32_t accepted = 0;
};

std::int32_t argmax(const std::vector<float>& row) {
    return std::int32_t(std::max_element(row.begin(), row.end()) - row.begin());
}

// Rounds over one sequence, each kept whole: a round's anchor and drafts are verified and the text
// goes on with its accepted drafts. Then two sequences together.
Trace trace(models::muse_glimmer::Executor& e) {
    Trace out;
    const std::uint32_t slots[] = {0, 1};
    const std::span<const std::uint32_t> one(slots, 1), two(slots, 2);
    const auto keep = [&](std::uint32_t rows) {
        auto logits = test::shared_logits(e, rows);
        out.logits.insert(out.logits.end(), logits.begin(), logits.end());
        return logits;
    };
    // 700 tokens in two chunks.
    const auto prompt = [&] {
        const auto tokens = test::wide_tokens(700, 11);
        e.reset(0);
        e.forward(0, std::span(tokens).first(512), 0);
        e.forward(0, std::span(tokens).subspan(512), 1);
    };
    e.reset(1);
    prompt();
    std::int32_t anchor = argmax(keep(1).front());
    for (std::uint32_t round = 0; round < kRounds; ++round) {
        std::array<std::int32_t, kDrafts> drafts{};
        std::array<float, kDrafts> confidence{};
        e.draft(one, {&anchor, 1}, kDrafts, drafts, confidence);
        std::vector<std::int32_t> row{anchor};
        row.insert(row.end(), drafts.begin(), drafts.end());
        e.verify(one, row);
        const auto logits = test::shared_logits(e, kDrafts + 1);
        std::uint32_t kept = 1;
        out.text.push_back(anchor);
        anchor = argmax(logits.front());
        while (kept <= kDrafts && drafts[kept - 1] == anchor) {
            out.text.push_back(anchor);
            anchor = argmax(logits[kept++]);
        }
        e.commit(one, {&kept, 1});
        out.drafts.push_back(drafts);
        out.accepted += kept - 1;
    }
    // Fixed tokens from here on: every pass's rows are the same on both models.
    prompt();
    keep(1);
    e.forward(1, test::wide_tokens(90, 12), 1);
    keep(1);
    const auto next = test::wide_tokens(64, 13);
    e.verify(one, std::span(next).first(kDrafts + 1));
    keep(kDrafts + 1);
    std::uint32_t kept = 3;
    e.commit(one, {&kept, 1});
    for (int step = 0; step < 3; ++step) {
        e.decode(two, std::span(next).subspan(20 + 2 * step, 2));
        keep(2);
        e.decode(one, std::span(next).subspan(30 + step, 1));
        keep(1);
    }
    std::array<std::int32_t, 2 * kDrafts> drafts{};
    std::array<float, 2 * kDrafts> confidence{};
    e.draft(two, std::span(next).subspan(40, 2), kDrafts, drafts, confidence);
    for (int j = 0; j < 2; ++j) {
        out.drafts.emplace_back();
        std::copy_n(drafts.begin() + j * kDrafts, kDrafts, out.drafts.back().begin());
    }
    // A verification of more rows than one pass of a divided head takes.
    e.verify(one, std::span(next).first(kLookup + 1));
    keep(kLookup + 1);
    e.commit(one, {&kept, 1});
    // A round of both sequences, each its anchor and drafts, reads what each reads alone, up to the
    // rounding a round of as many rows of one sequence has: a product's route follows its width.
    constexpr std::uint32_t kRow = kDrafts + 1;
    const auto gap = [](const std::vector<float>& x, const std::vector<float>& y) {
        float most = 0;
        for (std::size_t v = 0; v < x.size(); ++v) {
            ninfer::test::keep_largest(most, std::fabs(x[v] - y[v]));
        }
        return most;
    };
    e.verify(two, std::span(next).first(2 * kRow));
    const auto shared = keep(2 * kRow);
    e.verify(one, std::span(next).first(2 * kRow));
    const auto wide = test::shared_logits(e, 2 * kRow);
    float apart = 0, rounding = 0;
    for (std::uint32_t j = 0; j < 2; ++j) {
        e.verify({&two[j], 1}, std::span(next).subspan(j * kRow, kRow));
        const auto alone = test::shared_logits(e, kRow);
        for (std::uint32_t r = 0; r < kRow; ++r) {
            const auto& row = shared[j * kRow + r];
            test::shared_expect(argmax(row) == argmax(alone[r]), "a shared round's greedy token");
            ninfer::test::keep_largest(apart, gap(row, alone[r]));
            if (j == 0) { ninfer::test::keep_largest(rounding, gap(wide[r], alone[r])); }
        }
    }
    std::cout << "a shared round's logits lie within " << apart << " of each sequence's alone, a "
              << "wider round's of one sequence within " << rounding << '\n';
    test::shared_expect(std::isfinite(rounding) && apart <= 2 * rounding,
                        "a shared round's logits");
    e.verify(two, std::span(next).first(2 * kRow));
    const std::array<std::uint32_t, 2> both{3, 1};
    e.commit(two, both);
    // Both sequences' next tokens in one prompt pass, then two branches after a shared prefix.
    const auto pieces = std::array{
        models::muse_glimmer::PromptPiece{0, std::span(next).first(30), true},
        models::muse_glimmer::PromptPiece{1, std::span(next).subspan(30, 21), true}};
    e.forward_pieces(pieces);
    keep(2);
    const std::uint32_t lengths[] = {9, 14};
    e.forward_branches(0, std::span(next).first(23), lengths);
    keep(2);
    // The drafter's rings go with a checkpoint and with an image, on every rank: the same drafts
    // after a restore, and in another sequence after a load.
    const auto propose = [&](std::uint32_t s) {
        out.drafts.emplace_back();
        std::array<float, kDrafts> scores{};
        e.draft({&s, 1}, {&next[50], 1}, kDrafts, out.drafts.back(), scores);
        return out.drafts.back();
    };
    models::muse_glimmer::SequenceSnapshot checkpoint;
    e.snapshot(0, checkpoint);
    const std::uint32_t position = e.position(0);
    std::vector<std::byte> bytes(e.image_bytes(position));
    std::byte* const page = bytes.data();
    const auto image      = e.save_image(0, nullptr, {&page, 1}, bytes.size());
    CUDA_CHECK(cudaStreamSynchronize(e.head_stream()));
    const auto before = propose(0);
    e.forward(0, std::span(next).first(40), 1);
    e.restore(0, checkpoint);
    test::shared_expect(propose(0) == before, "the drafts after a checkpoint's restore");
    e.reset(1);
    e.load_image(1, image, {&page, 1}, bytes.size());
    test::shared_expect(propose(1) == before, "the drafts after an image's load");
    CUDA_CHECK(cudaStreamSynchronize(e.head_stream()));
    return out;
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_MUSE_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP Muse Glimmer divided head: NINFER_MUSE_ARTIFACT unset\n";
        return 77;
    }
    const artifact::Reader reader(path);
    if (!models::muse_glimmer::has_dflash2(reader)) {
        std::cout << "SKIP Muse Glimmer divided head: the artifact has no drafter\n";
        return 77;
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    const std::array<int, 2> devices{0, count > 1 ? 1 : 0};
    DeviceContext device{std::span<const int>(devices)};
    device.bind_to_current_thread();
    std::array<std::vector<Trace>, 2> traces; // divided, then on rank 0
    for (const bool divided : {true, false}) {
        models::muse_glimmer::LoadOptions load;
        load.artifact     = path;
        load.dflash2      = true;
        load.tensor_split = {1.0, 1.0};
        load.divide_head  = divided;
        const auto model  = models::muse_glimmer::load_model(reader, load, device);
        test::shared_expect(model->head_divided() == divided, "the head's place");
        models::muse_glimmer::ExecutorOptions options;
        options.max_context   = 2048;
        options.prefill_chunk = 512;
        options.sequences     = 2;
        options.dflash2       = true;
        options.draft_tokens  = kDrafts;
        options.lookup_tokens = kLookup;
        options.shared_rows   = 2 * (kDrafts + 1);
        options.kv_cache      = test::kv_from_env();
        models::muse_glimmer::Executor executor(*model, device, options);
        for (int pass = 0; pass < 2; ++pass) {
            traces[divided ? 0 : 1].push_back(trace(executor));
        }
    }
    const Trace &shares = traces[0][0], &whole = traces[1][0];
    test::shared_expect(shares.logits == traces[0][1].logits && shares.drafts == traces[0][1].drafts,
                        "the divided model's second pass over the rounds repeats its first");
    test::shared_expect(shares.logits == whole.logits,
                        "a divided head's logits are the whole head's, bit for bit");
    for (std::size_t r = 0; r < std::min(shares.logits.size(), whole.logits.size()); ++r) {
        const auto &x = shares.logits[r], &y = whole.logits[r];
        std::size_t differ = 0, first = x.size(), last = 0;
        float most = 0;
        for (std::size_t v = 0; v < x.size(); ++v) {
            if (x[v] == y[v]) { continue; }
            ++differ;
            first = std::min(first, v);
            last  = v;
            most  = std::max(most, std::fabs(x[v] - y[v]));
        }
        if (differ != 0) {
            std::cerr << "logit row " << r << ": " << differ << " values differ, in [" << first << ", "
                      << last << "], by up to " << most << '\n';
        }
    }
    const std::size_t text = std::min(shares.text.size(), whole.text.size());
    test::shared_expect(std::equal(shares.text.begin(), shares.text.begin() + std::ptrdiff_t(text),
                                   whole.text.begin()),
                        "the same greedy text with either drafter");
    // Rounds line up while both drafters have the same accepted counts; compare those, and the two
    // sequences' last proposals, which follow the same calls on both.
    std::uint32_t compared = 0, first = 0, same = 0;
    std::size_t at = 0;
    while (at < kRounds && shares.drafts[at] == whole.drafts[at]) { ++at; }
    for (std::size_t r = 0; r < shares.drafts.size(); ++r) {
        if (r > at && r < kRounds) { continue; }
        ++compared;
        first += shares.drafts[r][0] == whole.drafts[r][0];
        same += shares.drafts[r] == whole.drafts[r];
    }
    std::cout << "Muse Glimmer divided head: " << shares.logits.size() << " logit rows; accepted "
              << shares.accepted << " drafts in " << kRounds << " rounds, " << whole.accepted
              << " with the drafter on rank 0; " << same << " of " << compared
              << " comparable proposals equal, " << first << " first drafts\n";
    test::shared_expect(10 * first >= 9 * compared, "the first drafts agree");
    test::shared_expect(10 * shares.accepted + 3 * kRounds >= 9 * whole.accepted,
                        "the divided drafter's drafts are accepted as often");
    if (test::shared_failures == 0) { std::cout << "Muse Glimmer divided head: ok\n"; }
    return test::shared_failures == 0 ? 0 : 1;
}
