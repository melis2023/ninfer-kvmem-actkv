// Mistral 5 Nano: a shared prompt pass on a real artifact (skipped without one), as
// tests/models/shared_prompt_check.h checks it, one history longer than the 2,048 positions the
// attention's index selects:
//   NINFER_MISTRAL5_ARTIFACT  a .ninfer of the family
//   NINFER_MISTRAL5_EXPERTS   host or disk places the routed experts
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "models/mistral5/weights.h"
#include "../real_test_env.h"
#include "../shared_prompt_check.h"
#include "real_load.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 shared prompt pass: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    auto model = test::load_mistral5(reader, artifact_path,
                                     test::experts_from_env("NINFER_MISTRAL5_EXPERTS"), device);
    const auto domain           = std::int32_t(model->resources().public_token_count);
    const std::uint32_t history = models::mistral5::index_top + 100;
    models::mistral5::Options options;
    options.max_context   = history + 512;
    options.prefill_chunk = 512;
    options.sequences     = 4;
    models::mistral5::Executor executor(*model, device, options);
    executor.warm_up();
    const int failures = test::shared_prompt_check<models::mistral5::Executor, models::mistral5::Piece>(
        executor, domain, history, options.prefill_chunk);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Mistral 5 shared prompt pass\n";
    return failures == 0 ? 0 : 1;
}
