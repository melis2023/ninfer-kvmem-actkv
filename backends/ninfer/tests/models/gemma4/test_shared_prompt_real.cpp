// Gemma: a shared prompt pass on a real artifact (skipped without one), as
// tests/models/shared_prompt_check.h checks it; again with the artifact's DFlash drafter (4 drafts)
// when it carries one:
//   NINFER_GEMMA4_ARTIFACT  a .ninfer of the family
#include "artifact/reader.h"
#include "core/device.h"
#include "models/gemma4/executor.h"
#include "models/gemma4/model.h"
#include "../shared_prompt_check.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_GEMMA4_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Gemma shared prompt pass: NINFER_GEMMA4_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    const bool drafter = models::gemma4::has_dflash(reader, "dflash");
    auto model         = models::gemma4::load_model(
        reader, {.artifact = artifact_path, .dflash = drafter ? "dflash" : ""}, device);
    const auto domain            = std::int32_t(model->resources().public_token_count);
    const std::uint32_t history  = model->config().sliding_window + 100;
    int failures                 = 0;
    for (const bool drafts : {false, true}) {
        if (drafts && !drafter) { break; }
        models::gemma4::ExecutorOptions options;
        options.max_context   = history + 512;
        options.prefill_chunk = 512;
        options.sequences     = 4;
        options.dspine        = drafts;
        options.draft_tokens  = drafts ? 4 : 0;
        models::gemma4::Executor executor(*model, device, options);
        executor.warm_up();
        std::cout << (drafts ? "with" : "without") << " the DFlash drafter\n";
        using Executor = models::gemma4::Executor;
        failures += test::shared_prompt_check<Executor, models::gemma4::PromptPiece>(
            executor, domain, history, options.prefill_chunk, options.draft_tokens);
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Gemma shared prompt pass\n";
    return failures == 0 ? 0 : 1;
}
