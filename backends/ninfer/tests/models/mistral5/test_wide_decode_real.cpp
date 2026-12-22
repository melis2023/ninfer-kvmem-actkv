// Mistral 5 Nano: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_MISTRAL5_ARTIFACT  a .ninfer of the family
//   NINFER_MISTRAL5_EXPERTS   host or disk places the routed experts
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "real_load.h"

#include <array>
#include <cstdlib>
#include <vector>
#include <iostream>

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
    auto model = test::load_mistral5(reader, artifact_path,
                                     test::experts_from_env("NINFER_MISTRAL5_EXPERTS"), device);
    const auto domain = std::int32_t(model->resources().public_token_count);
    constexpr std::uint32_t kSequences = 16;
    models::mistral5::Options options;
    options.max_context   = 512;
    options.prefill_chunk = 512;
    options.sequences     = kSequences;
    options.lookup_tokens = 7;
    options.trail_rows    = 7;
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
    const int failures = test::wide_decode_check(executor, kSequences, domain);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Mistral 5 wide decode\n";
    return failures == 0 ? 0 : 1;
}
