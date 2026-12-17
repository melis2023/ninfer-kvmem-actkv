// Inkling: prompt spans with host or disk experts on a real artifact (skipped without one), as
// tests/models/prompt_span_check.h checks them:
//   NINFER_INKLING_ARTIFACT  a .ninfer of the family
//   NINFER_TEST_KV           the KV storage by its --kv-dtype name (F16 by default)
//   NINFER_SPAN_EXPERTS  host (the default) or disk
//   NINFER_SPAN_CACHE_MIB  a fixed expert cache (its span rows then live in the workspace);
//                          unset, an automatic cache (elastic where the device allows), which
//                          lends a span its rows
//   NINFER_SPAN_HOLD_MIB  device memory held before the model loads, so that an automatic cache
//                         lacks experts (beside a cache that would hold them all, spans are off)
#include "artifact/reader.h"
#include "core/device.h"
#include "models/inkling2/executor.h"
#include "models/inkling2/model.h"
#include "../real_test_env.h"
#include "../prompt_span_check.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_INKLING_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Inkling prompt spans: NINFER_INKLING_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    void* held = nullptr;
    if (const char* mib = std::getenv("NINFER_SPAN_HOLD_MIB")) {
        CUDA_CHECK(cudaMalloc(&held, std::size_t(std::stoull(mib)) << 20));
    }
    const artifact::Reader reader(artifact_path);
    models::inkling2::LoadOptions load{.artifact = artifact_path};
    const char* place = std::getenv("NINFER_SPAN_EXPERTS");
    load.experts      = place != nullptr && std::string_view(place) == "disk" ? ExpertResidency::Disk
                                                                              : ExpertResidency::Host;
    auto model = models::inkling2::load_model(reader, load, device);
    const std::uint32_t history = model->config().sliding_window + 100;
    models::inkling2::ExecutorOptions options;
    options.prefill_chunk = 512;
    options.max_context   = history + 8 * options.prefill_chunk;
    options.sequences     = 1;
    if (const char* mib = std::getenv("NINFER_SPAN_CACHE_MIB")) {
        options.expert_cache_bytes = std::stoull(mib) << 20;
    }
    options.kv_cache = test::kv_from_env();
    models::inkling2::Executor executor(*model, device, options);
    executor.warm_up();
    const int failures = test::prompt_span_check(executor, history, options.prefill_chunk);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Inkling prompt spans\n";
    return failures == 0 ? 0 : 1;
}
