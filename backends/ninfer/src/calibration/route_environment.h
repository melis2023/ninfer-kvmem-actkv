#pragma once

#include "ops/common/device_tier.h"

#include <cuda_runtime_api.h>

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::calibration {

// Local records belong to a physical GPU (CUDA UUID, driver and runtime versions) and carry a
// revision per route key. The revision folds in the build's route catalog digest, so a profile
// calibrated against another catalog is not applied.
struct RouteStamp {
    std::string revision;
    std::vector<double> rates;
    unsigned dependencies = 0;
};

struct RouteEnvironment {
    std::string uuid;
    int driver = 0, runtime = 0;
    std::string catalog_digest;

    [[nodiscard]] RouteStamp stamp(std::string_view key) const;
    [[nodiscard]] std::optional<double> distance(std::string_view key, const RouteStamp& previous) const;
    [[nodiscard]] bool accepts(std::string_view key, const RouteStamp& previous) const {
        return distance(key, previous).has_value();
    }
};

[[nodiscard]] RouteEnvironment route_environment(ops::DeviceTier tier, int compute_capability,
                                                 const cudaDeviceProp& properties);

} // namespace ninfer::calibration
