// Inkling: a shared prompt pass on a real artifact (skipped without one), as
// tests/models/shared_prompt_check.h checks it; again with the DFlash2 drafter (4 drafts) when the
// artifact carries it:
//   NINFER_INKLING_ARTIFACT  a .ninfer of the family
//   NINFER_INKLING_EXPERTS   host or disk places the routed experts
//   NINFER_TEST_KV           the KV storage by its --kv-dtype name (F16 by default)
#include "artifact/reader.h"
#include "core/device.h"
#include "models/inkling2/executor.h"
#include "models/inkling2/model.h"
#include "../real_test_env.h"
#include "../shared_prompt_check.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_INKLING_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Inkling shared prompt pass: NINFER_INKLING_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    models::inkling2::LoadOptions load{.artifact = artifact_path};
    load.experts                 = test::experts_from_env("NINFER_INKLING_EXPERTS");
    load.dflash2                 = models::inkling2::has_dflash2(reader);
    auto model                   = models::inkling2::load_model(reader, load, device);
    const auto domain            = std::int32_t(model->resources().public_token_count);
    const std::uint32_t history  = model->config().sliding_window + 100;
    int failures                 = 0;
    for (const bool drafts : {false, true}) {
        if (drafts && !load.dflash2) { break; }
        models::inkling2::ExecutorOptions options;
        options.max_context   = history + 512;
        options.prefill_chunk = 512;
        options.sequences     = 4;
        options.kv_cache      = test::kv_from_env();
        options.dflash2       = drafts;
        options.draft_tokens  = drafts ? 4 : 0;
        models::inkling2::Executor executor(*model, device, options);
        executor.warm_up();
        std::cout << (drafts ? "with" : "without") << " the DFlash2 drafter\n";
        using Executor = models::inkling2::Executor;
        failures += test::shared_prompt_check<Executor, models::inkling2::PromptPiece>(
            executor, domain, history, options.prefill_chunk, options.draft_tokens);
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Inkling shared prompt pass\n";
    return failures == 0 ? 0 : 1;
}
