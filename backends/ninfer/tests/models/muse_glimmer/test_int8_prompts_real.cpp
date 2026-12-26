// Muse Glimmer: the int8 prompt passes of --prefill-cublas on a real artifact (skipped without one and
// on cards whose prompts keep their routes), on one device and, where CUDA shows two, on both, whose
// ranks hold the int8 forms of two matrices at once:
//   NINFER_MUSE_ARTIFACT  a .ninfer of the family with NVFP4 text blocks
//   NINFER_TEST_KV        the full-attention blocks' --kv-dtype (F16 without it)
// The widest passes fit into the workspace their plan reserves (the arena refuses more) and leave
// logits near the default routes' without repeating them; so does a pass that two sequences share. A
// pass as wide as a decode round keeps the default's bits.
#include "core/device.h"
#include "models/muse_glimmer/executor.h"
#include "../real_test_env.h"
#include "../shared_prompt_check.h"
#include "../wide_decode_check.h"
#include "real_load.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace muse = models::muse_glimmer;
using Rows     = std::vector<std::vector<float>>;

// The relative L2 distance of two calls' logits.
double distance(const Rows& a, const Rows& b) {
    double difference = 0.0, reference = 0.0;
    for (std::size_t r = 0; r < a.size(); ++r) {
        for (std::size_t v = 0; v < a[r].size(); ++v) {
            const double d = double(a[r][v]) - double(b[r][v]);
            difference += d * d;
            reference += double(b[r][v]) * double(b[r][v]);
        }
    }
    return std::sqrt(difference / reference);
}

struct Run {
    Rows wide, shared, narrow;
};

constexpr std::uint32_t kChunk = 2048, kRows = 16;

Run run(muse::Executor& executor) {
    Run out;
    const auto prompt = test::wide_tokens(2 * kChunk, 11);
    for (const std::uint32_t at : {0U, kChunk}) {
        executor.forward(0, std::span(prompt).subspan(at, kChunk), kRows);
    }
    out.wide = test::shared_logits(executor, kRows);
    executor.reset(0);
    const std::array<muse::PromptPiece, 2> pieces{
        muse::PromptPiece{.sequence = 0, .tokens = std::span(prompt).first(700), .logits = true},
        muse::PromptPiece{.sequence = 1, .tokens = std::span(prompt).subspan(700, 900),
                          .logits = true}};
    executor.forward_pieces(pieces);
    out.shared = test::shared_logits(executor, 2);
    for (const std::uint32_t s : {0U, 1U}) { executor.reset(s); }
    executor.forward(0, std::span(prompt).first(128), kRows);
    out.narrow = test::shared_logits(executor, kRows);
    executor.reset(0);
    return out;
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_MUSE_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP Muse Glimmer int8 prompts: NINFER_MUSE_ARTIFACT unset\n";
        return 77;
    }
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess) { visible = 1; }
    int failures = 0;
    bool taken   = false;
    for (const std::size_t ranks : {std::size_t{1}, std::size_t{2}}) {
        if (int(ranks) > visible) { break; }
        const std::array<int, 2> devices{0, 1};
        const std::span<const int> used(devices.data(), ranks);
        DeviceContext device(used);
        device.bind_to_current_thread();
        const artifact::Reader reader(path);
        muse::LoadOptions load;
        load.artifact = path;
        if (ranks > 1) { load.tensor_split.assign(ranks, 1.0); }
        const auto model = muse::load_model(reader, load, device);
        muse::ExecutorOptions options;
        options.max_context   = 2 * kChunk + 64;
        options.prefill_chunk = kChunk;
        options.sequences     = 2;
        options.kv_cache      = test::kv_from_env();
        const auto runs       = [&](bool int8) {
            options.fast_prefill = int8;
            const auto executor  = std::make_unique<muse::Executor>(*model, device, options);
            executor->warm_up();
            taken = executor->int8_prompts();
            return run(*executor);
        };
        const Run fast = runs(true);
        if (!taken) {
            std::cout << "SKIP Muse Glimmer int8 prompts: this card keeps its prompt routes\n";
            return 77;
        }
        const Run plain = runs(false);
        const auto compare = [&](const Rows& a, const Rows& b, const std::string& what) {
            const double d = distance(a, b);
            std::cout << ranks << " device(s), " << what << ": logits " << d
                      << " from the default's (relative L2)\n";
            if (!(d > 0.0 && d < 0.2)) { ++failures; }
        };
        compare(fast.wide, plain.wide, "two passes of 2048 rows");
        compare(fast.shared, plain.shared, "a pass of two sequences");
        if (fast.narrow != plain.narrow) {
            std::cerr << "FAIL a pass of 128 rows changed\n";
            ++failures;
        }
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Muse Glimmer int8 prompts\n";
    return failures == 0 ? 0 : 1;
}
