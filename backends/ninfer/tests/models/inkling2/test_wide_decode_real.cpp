// Inkling: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_INKLING_ARTIFACT  a .ninfer of the family
//   NINFER_INKLING_EXPERTS   host or disk places the routed experts
//   NINFER_TEST_KV           the KV storage by its --kv-dtype name (F16 by default)
#include "artifact/reader.h"
#include "core/device.h"
#include "models/inkling2/executor.h"
#include "models/inkling2/model.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_INKLING_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Inkling wide decode: NINFER_INKLING_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    models::inkling2::LoadOptions load{.artifact = artifact_path};
    load.experts                       = test::experts_from_env("NINFER_INKLING_EXPERTS");
    auto model                         = models::inkling2::load_model(reader, load, device);
    const auto domain = std::int32_t(model->resources().public_token_count);
    constexpr std::uint32_t kSequences = 16;
    models::inkling2::ExecutorOptions options;
    options.max_context   = 512;
    options.prefill_chunk = 512;
    options.sequences     = kSequences;
    options.kv_cache      = test::kv_from_env();
    models::inkling2::Executor executor(*model, device, options);
    executor.warm_up();
    const int failures = test::wide_decode_check(executor, kSequences, domain);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Inkling wide decode\n";
    return failures == 0 ? 0 : 1;
}
