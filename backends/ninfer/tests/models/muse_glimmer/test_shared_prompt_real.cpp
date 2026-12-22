// Muse Glimmer: a shared prompt pass on a real artifact (skipped without one), as
// tests/models/shared_prompt_check.h checks it, one history longer than the sliding blocks' window
// of 2,048 positions (its rings wrap before the pass); again with the DFlash2 drafter (4 drafts)
// when the artifact carries it:
//   NINFER_MUSE_ARTIFACT  a .ninfer of the family
//   NINFER_TEST_KV        the full-attention blocks' --kv-dtype (F16 without it)
#include "core/device.h"
#include "models/muse_glimmer/executor.h"
#include "../real_test_env.h"
#include "../shared_prompt_check.h"
#include "real_load.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_MUSE_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Muse Glimmer shared prompt pass: NINFER_MUSE_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    const bool drafter          = models::muse_glimmer::has_dflash2(reader);
    auto model                  = test::load_muse(reader, artifact_path, device, drafter);
    const auto domain           = std::int32_t(model->resources().public_token_count);
    const std::uint32_t history = model->config().sliding_window + 100;
    int failures                = 0;
    for (const bool drafts : {false, true}) {
        if (drafts && !drafter) { break; }
        models::muse_glimmer::ExecutorOptions options;
        options.max_context   = history + 512;
        options.prefill_chunk = 512;
        options.sequences     = 4;
        options.kv_cache      = test::kv_from_env();
        options.dflash2       = drafts;
        options.draft_tokens  = drafts ? 4 : 0;
        models::muse_glimmer::Executor executor(*model, device, options);
        executor.warm_up();
        std::cout << (drafts ? "with" : "without") << " the DFlash2 drafter\n";
        failures +=
            test::shared_prompt_check<models::muse_glimmer::Executor, models::muse_glimmer::PromptPiece>(
                executor, domain, history, options.prefill_chunk, options.draft_tokens);
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Muse Glimmer shared prompt pass\n";
    return failures == 0 ? 0 : 1;
}
