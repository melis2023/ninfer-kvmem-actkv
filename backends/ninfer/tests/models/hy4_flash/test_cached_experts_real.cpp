// A wide prompt and the narrow calls after it must preserve every routed expert's contribution: as
// the device cache of disk and host experts fills, and with the experts divided over ranks, whose
// narrow calls are CUDA graphs:
//   NINFER_HY4_FLASH_ARTIFACT        a .ninfer of the family (skipped without one)
//   NINFER_HY4_FLASH_DEVICE_EXPERTS  also divide the experts: over these devices ("0,1,2,3"), or
//                                    over two ranks of one with a single number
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
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4 = models::hy4_flash;

constexpr std::array<std::int32_t, 9> kPrompt{1, 7, 3, 5, 2, 8, 6, 4, 9};

struct Placement {
    std::string name;
    ExpertResidency experts = ExpertResidency::Device;
    std::vector<std::optional<std::uint64_t>> caches; // an executor each
    std::vector<double> split;                        // the ranks' shares
    std::vector<int> devices;                         // the ranks' devices, 0 each when empty
};

// The logits of a prompt, of single-token steps (the first captures their graph, the others replay
// it) and of a verified round, one after another.
std::vector<std::uint16_t> run_logits(hy4::Executor& executor) {
    std::vector<std::uint16_t> values;
    const auto keep = [&](std::uint32_t rows) {
        const auto logits       = executor.logits(rows);
        const std::size_t first = values.size(), count = std::size_t(logits.ne[0]) * rows;
        values.resize(first + count);
        CUDA_CHECK(cudaMemcpyAsync(values.data() + first, logits.data, count * sizeof(values[0]),
                                   cudaMemcpyDeviceToHost, executor.head_stream()));
        CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    };
    const std::uint32_t slot = 0, kept = 2;
    executor.reset(slot);
    executor.forward(slot, kPrompt, 1);
    keep(1);
    for (const std::int32_t token : {11, 12, 13, 14}) {
        executor.decode({&slot, 1}, {&token, 1});
        keep(1);
    }
    const std::array<std::int32_t, 3> round{15, 16, 17};
    executor.verify({&slot, 1}, round);
    keep(3);
    executor.commit({&slot, 1}, {&kept, 1});
    const std::int32_t last = 18;
    executor.decode({&slot, 1}, {&last, 1});
    keep(1);
    return values;
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP Hy4-Flash cached experts: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    const artifact::Reader reader(path);
    std::vector<Placement> placements = {
        {"disk", ExpertResidency::Disk, {0ULL, 512ULL << 20}, {}},
        {"host", ExpertResidency::Host, {0ULL, 512ULL << 20}, {}},
    };
    // Divided experts stay on the devices: for artifacts that fit this one.
    if (std::getenv("NINFER_HY4_FLASH_DEVICE_EXPERTS") != nullptr) {
        std::vector<int> devices;
        std::istringstream list(std::getenv("NINFER_HY4_FLASH_DEVICE_EXPERTS"));
        for (std::string id; std::getline(list, id, ',');) { devices.push_back(std::stoi(id)); }
        const bool several = devices.size() > 1;
        placements.push_back(
            {"divided",
             ExpertResidency::Device,
             {std::nullopt},
             several ? std::vector<double>(devices.size(), 1.0) : std::vector<double>{0.6, 0.4},
             several ? devices : std::vector<int>{}});
    }
    std::vector<std::uint16_t> reference;
    for (const Placement& placement : placements) {
        const std::vector<int> ranks =
            !placement.devices.empty()
                ? placement.devices
                : std::vector<int>(placement.split.empty() ? 1 : placement.split.size(), 0);
        DeviceContext device(ranks);
        device.bind_to_current_thread();
        hy4::LoadOptions load{.artifact = path, .experts = placement.experts};
        load.expert_split = placement.split;
        const auto model  = hy4::load_model(reader, load, device);
        hy4::ExecutorOptions options;
        options.max_context = options.prefill_chunk = 32;
        options.draft_tokens                        = 2;
        options.expert_dma_share                    = 1.0F;
        if (model->config().engram.enabled()) {
            const auto table = hy4::engram_table_source(reader, path, model->config(), {}, false);
            options.engram_table  = table.layout;
            options.engram_format = table.row_format;
        }
        for (const auto& cache : placement.caches) {
            options.expert_cache_bytes = cache;
            hy4::Executor executor(*model, device, options);
            executor.warm_up();
            for (int repeat = 0; repeat < 3; ++repeat) {
                const auto values = run_logits(executor);
                if (reference.empty()) { reference = values; }
                if (values != reference) {
                    std::cerr << "FAIL Hy4-Flash expert sum of " << placement.name << " experts at cache "
                              << cache.value_or(0) << " bytes on pass " << repeat + 1 << '\n';
                    return 1;
                }
            }
            if (cache.value_or(0) && !executor.expert_stats().hits) {
                std::cerr << "FAIL Hy4-Flash did not reuse a cached expert\n";
                return 1;
            }
        }
    }
    std::cout << "PASS Hy4-Flash cached expert logits, " << placements.size() << " placements\n";
    return 0;
}
