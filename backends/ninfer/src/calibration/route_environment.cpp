#include "calibration/route_environment.h"

#include "calibration/route_catalog.h"

#include <cuda_runtime_api.h>

namespace ninfer::calibration {

RouteStamp RouteEnvironment::stamp(std::string_view key) const {
    RouteStamp result;
    result.revision = catalog_digest + ":" + std::string(key);
    return result;
}

std::optional<double> RouteEnvironment::distance(std::string_view key,
                                                 const RouteStamp& previous) const {
    if (previous.revision.empty() || previous.revision != stamp(key).revision) {
        return std::nullopt;
    }
    return 0.0;
}

RouteEnvironment route_environment(ops::DeviceTier tier, int compute_capability,
                                   const cudaDeviceProp& properties) {
    RouteEnvironment env;
    env.catalog_digest = calibration_route_catalog_digest(tier, compute_capability);
    if (cudaDriverGetVersion(&env.driver) != cudaSuccess) {
        (void)cudaGetLastError();
        env.driver = 0;
    }
    if (cudaRuntimeGetVersion(&env.runtime) != cudaSuccess) {
        (void)cudaGetLastError();
        env.runtime = 0;
    }
    constexpr char digits[] = "0123456789abcdef";
    bool valid = false;
    for (const unsigned char c : properties.uuid.bytes) {
        valid |= c != 0;
        env.uuid += digits[c >> 4];
        env.uuid += digits[c & 15];
    }
    if (!valid) { env.uuid.clear(); }
    return env;
}

} // namespace ninfer::calibration
