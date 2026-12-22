#pragma once

#include "core/device_buffer.h"
#include "ninfer/base.h"
#include "ninfer/types_fwd.h"
#include <cuda_runtime_api.h>
#include <array>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models {
namespace qwen3_5 {
struct Steering;
}

enum class DirectionModel { Qwen4_35B, Inkling2Mini, DeepSeek1214 };
enum class DirectionSite { Attention, FeedForward };

struct DirectionPlan {
    struct Range {
        int first = 0, count = 0;
    };

    std::vector<std::array<Range, 2>> layers;
    std::vector<float> basis, factors;
    std::vector<int> owners;
    int width = 0, adapters = 0;
};

// One immutable plan per model. The frontend keeps the file identities and default scales.
std::shared_ptr<const DirectionPlan> load_directions(DirectionModel model, unsigned width,
                                                     unsigned layers,
                                                     const std::vector<LoraAdapterSource>& sources,
                                                     qwen3_5::Steering& steering);

// One copy per device. Captured launches read the current slot scales through stable addresses.
class DirectionState {
public:
    void init(const DirectionPlan* plan, unsigned slots);
    void set(unsigned slot, std::span<const float> scales, cudaStream_t stream);
    void project(unsigned layer, DirectionSite site, void* values, bool bf16, int rows,
                 const int* lanes, int slot, cudaStream_t stream) const;

private:
    const DirectionPlan* plan_ = nullptr;
    DeviceBuffer basis_, factors_, owners_, scales_;
};
} // namespace ninfer::models
