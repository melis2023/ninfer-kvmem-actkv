// Mistral 5 Nano: prompt spans with host or disk experts on a real artifact (skipped without one),
// as tests/models/prompt_span_check.h checks them, after a history longer than the 2,048
// positions the attention's index selects, in chunks of 512 tokens and of 8192 (the default, whose
// chunks borrow their workspace from an automatic expert cache):
//   NINFER_MISTRAL5_ARTIFACT  a .ninfer of the family
//   NINFER_SPAN_EXPERTS       host (the default) or disk
//   NINFER_SPAN_CACHE_MIB     a fixed expert cache; unset, an automatic cache
//   NINFER_SPAN_HOLD_MIB      device memory held before the model loads, so that an automatic cache
//                             lacks experts (beside a cache that would hold them all, spans are off)
#include "core/device.h"
#include "core/device_launch.h"
#include "models/mistral5/executor.h"
#include "models/mistral5/weights.h"
#include "../prompt_span_check.h"
#include "real_load.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 prompt spans: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    void* held = nullptr;
    if (const char* mib = std::getenv("NINFER_SPAN_HOLD_MIB")) {
        CUDA_CHECK(cudaMalloc(&held, std::size_t(std::stoull(mib)) << 20));
    }
    const artifact::Reader reader(artifact_path);
    const char* place = std::getenv("NINFER_SPAN_EXPERTS");
    auto model = test::load_mistral5(reader, artifact_path,
                                     place != nullptr && std::string_view(place) == "disk"
                                         ? ExpertResidency::Disk
                                         : ExpertResidency::Host,
                                     device);
    const std::uint32_t history = models::mistral5::index_top + 100;
    int failures                = 0;
    for (const std::uint32_t chunk : {512U, 8192U}) {
        models::mistral5::Options options;
        options.prefill_chunk = chunk;
        options.max_context   = history + 8 * options.prefill_chunk;
        options.sequences     = 1;
        if (const char* mib = std::getenv("NINFER_SPAN_CACHE_MIB")) {
            options.expert_cache_bytes = std::stoull(mib) << 20;
        }
        models::mistral5::Executor executor(*model, device, options);
        executor.warm_up();
        failures += test::prompt_span_check(executor, history, options.prefill_chunk);
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Mistral 5 prompt spans\n";
    return failures == 0 ? 0 : 1;
}
