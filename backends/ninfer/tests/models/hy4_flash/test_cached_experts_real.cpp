// A wide prompt must preserve every routed expert's contribution as the device cache fills.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

int main() {
    using namespace ninfer;
    namespace hy4 = models::hy4_flash;
    const char* path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP Hy4-Flash cached experts: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(path);
    auto model = hy4::load_model(reader, {.artifact = path, .experts = ExpertResidency::Disk}, device);
    constexpr std::array<std::int32_t, 9> prompt{1, 7, 3, 5, 2, 8, 6, 4, 9};
    hy4::ExecutorOptions options;
    options.max_context = options.prefill_chunk = 32;
    options.expert_dma_share = 1.0F;
    if (model->config().engram.enabled()) {
        const auto table = hy4::engram_table_source(reader, path, model->config(), {}, false);
        options.engram_table = table.layout;
        options.engram_format = table.row_format;
    }
    std::vector<std::uint16_t> reference;
    for (const std::uint64_t cache : {0ULL, 512ULL << 20}) {
        options.expert_cache_bytes = cache;
        hy4::Executor executor(*model, device, options);
        executor.warm_up();
        for (int repeat = 0; repeat < 3; ++repeat) {
            executor.reset(0);
            executor.forward(0, prompt, 1);
            const auto logits = executor.logits(1);
            std::vector<std::uint16_t> values(logits.ne[0]);
            CUDA_CHECK(cudaMemcpyAsync(values.data(), logits.data, values.size() * sizeof(values[0]),
                                       cudaMemcpyDeviceToHost, executor.head_stream()));
            CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
            if (reference.empty()) { reference = values; }
            if (values != reference) {
                std::cerr << "FAIL Hy4-Flash expert sum at cache " << cache
                          << " bytes on pass " << repeat + 1 << '\n';
                return 1;
            }
        }
        if (cache && !executor.expert_stats().hits) {
            std::cerr << "FAIL Hy4-Flash prompt did not reuse a cached expert\n";
            return 1;
        }
    }
    std::cout << "PASS Hy4-Flash cached expert prompt logits\n";
    return 0;
}
