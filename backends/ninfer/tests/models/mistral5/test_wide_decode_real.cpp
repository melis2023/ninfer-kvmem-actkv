// Mistral 5 Nano: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_MISTRAL5_ARTIFACT  a .ninfer of the family
//   NINFER_MISTRAL5_EXPERTS   host or disk places the routed experts
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "largest_error.h"
#include "real_load.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <utility>
#include <vector>

namespace {

// One to three live requests among sixteen slots. Reject both drafts in the two-slot
// graph, in either order. The three-slot call also rewinds its middle request to a
// banned-word hold. Every next logit must match a decode that saw only the anchors.
template <std::size_t N>
auto continue_after_round(ninfer::models::mistral5::Executor& executor,
                          std::array<unsigned, N> slots, bool speculate, bool short_first) {
    std::array<int, N> anchors{}, next{};
    std::vector<int> proposals;
    std::array<unsigned, N> widths{}, kept{};
    for (std::size_t i = 0; i < N; ++i) {
        anchors[i] = 1001 + int(i);
        next[i]    = 3001 + int(i);
        widths[i]  = short_first && i == 0 ? 1U : 2U;
        kept[i]    = 1;
        proposals.push_back(anchors[i]);
        if (widths[i] == 2) { proposals.push_back(2001 + int(i)); }
    }
    for (auto slot : slots) {
        executor.reset(slot);
        executor.forward(slot, ninfer::test::wide_tokens(24, slot + 1), 1);
    }
    if (speculate) {
        executor.verify(slots, proposals, widths);
        if constexpr (N == 3) {
            executor.hold(slots[1], 25);
            kept[1] = 2;
        }
        executor.commit(slots, kept);
        if constexpr (N == 3) {
            ninfer::test::wide_expect(executor.rewind(slots[1], 1), "rewind to the middle of a round");
        }
    } else {
        executor.decode(slots, anchors);
    }
    executor.decode(slots, next);
    const auto logits = executor.logits(std::uint32_t(N));
    std::vector<std::uint16_t> bits(std::size_t(logits.ne[0]) * slots.size());
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    CUDA_CHECK(cudaMemcpy(bits.data(), logits.data, bits.size() * sizeof(bits[0]),
                          cudaMemcpyDeviceToHost));
    return bits;
}

// Three rounds of `slots`, whose prompts differ in length: drafts, their verification, a commit
// that keeps part of them. The drafts and their probabilities, a slot's side by side.
auto draft_rounds(ninfer::models::mistral5::Executor& executor, std::vector<unsigned> slots,
                  std::uint32_t steps) {
    std::pair<std::vector<int>, std::vector<float>> out;
    std::vector<int> anchors;
    for (auto slot : slots) {
        executor.reset(slot);
        executor.forward(slot, ninfer::test::wide_tokens(24 + 13 * slot, slot + 1), 1);
        anchors.push_back(1001 + int(slot));
    }
    for (unsigned round = 0; round < 3; ++round) {
        std::vector<int> drafts(slots.size() * steps), proposals;
        std::vector<float> confidence(drafts.size());
        executor.draft(slots, anchors, steps, drafts, confidence);
        out.first.insert(out.first.end(), drafts.begin(), drafts.end());
        out.second.insert(out.second.end(), confidence.begin(), confidence.end());
        std::vector<unsigned> widths(slots.size(), steps + 1), kept;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            proposals.push_back(anchors[i]);
            proposals.insert(proposals.end(), drafts.begin() + std::ptrdiff_t(i * steps),
                             drafts.begin() + std::ptrdiff_t((i + 1) * steps));
            kept.push_back(1 + (slots[i] + round) % (steps + 1));
            anchors[i] = 2001 + 100 * int(round) + int(slots[i]);
        }
        executor.verify(slots, proposals, widths);
        executor.commit(slots, kept);
        // As the Engine, which reads a round's tokens before its next call: a prompt's kernels may
        // not load while a replayed verification waits for the experts' service.
        CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    }
    return out;
}

} // namespace

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 wide decode: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    const bool mtp = reader.directory().components.contains("mtp");
    auto model     = test::load_mistral5(
        reader, artifact_path, test::experts_from_env("NINFER_MISTRAL5_EXPERTS"), device, mtp);
    const auto domain = std::int32_t(model->resources().public_token_count);
    constexpr std::uint32_t kSequences = 16;
    models::mistral5::Options options;
    options.max_context   = 512;
    options.prefill_chunk = 512;
    options.sequences     = kSequences;
    options.lookup_tokens = 7;
    options.trail_rows    = 8;
    options.mtp_tokens    = mtp ? 3 : 0;
    options.holds         = true;
    options.cuda_graphs   = true;
    models::mistral5::Executor executor(*model, device, options);
    executor.warm_up();
    const auto check_round = [&](auto slots, bool short_first = false) {
        const auto anchors = continue_after_round(executor, slots, false, short_first);
        test::wide_expect(continue_after_round(executor, slots, true, short_first) == anchors,
                          "rejection and rewind preserve each sequence's state");
    };
    check_round(std::array{15U, 0U, 6U});
    check_round(std::array{0U, 1U});
    check_round(std::array{1U, 0U});
    // A one-token first row leaves the first rollback row to the second slot.
    check_round(std::array{1U, 0U}, true);
    check_round(std::array{1U});
    // Slots that draft in one pass get the drafts that each gets alone: two of them with a
    // verification they share, three and eight whose rows take several passes.
    for (const auto& [count, steps] : {std::pair{2U, 3U}, {3U, 2U}, {8U, 1U}}) {
        if (!mtp) { break; }
        std::vector<unsigned> slots(count);
        std::iota(slots.rbegin(), slots.rend(), 0U);
        const auto together = draft_rounds(executor, slots, steps);
        std::size_t same    = 0;
        float apart         = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto alone = draft_rounds(executor, {slots[i]}, steps);
            for (std::size_t round = 0; round < 3; ++round) {
                for (std::size_t j = 0; j < steps; ++j) {
                    const std::size_t at = (round * count + i) * steps + j;
                    same += together.first[at] == alone.first[round * steps + j];
                    ninfer::test::keep_largest(
                        apart, std::fabs(together.second[at] - alone.second[round * steps + j]));
                }
            }
        }
        std::cout << count << " slots, " << steps << " drafts: " << same << " of "
                  << 3 * count * steps << " as alone, probabilities within " << apart << '\n';
        test::wide_expect(same == 3 * count * steps && apart < 0.01F,
                          "slots that draft together get the drafts of each alone");
    }
    const int failures = test::wide_decode_check(executor, kSequences, domain);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Mistral 5 wide decode\n";
    return failures == 0 ? 0 : 1;
}
