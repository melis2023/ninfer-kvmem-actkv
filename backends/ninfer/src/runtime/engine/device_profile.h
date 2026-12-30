#pragma once

// Device route profiles on disk and in the binary, and their installation at Engine startup.
//
// Built-ins expand a shared template and apply explicit overrides (null removes a key).
// Local results belong to a physical UUID and carry a separate validity stamp per key.
// An empty schedule is a measured choice of the compiled route.

#include "calibration/route_environment.h"
#include "ops/common/device_route.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime {

// Which binary measured an entry, against which route catalog, on which driver, and when. The SM
// count and the bus width are the entry's multiprocessors and memory_bus_bits.
struct DeviceProfileCalibration {
    std::string route_catalog; // calibration::calibration_route_catalog_digest() of the binary
    std::string ninfer_build;  // NINFER_BUILD_ID
    int cuda_driver  = 0;      // cudaDriverGetVersion, e.g. 12080
    int cuda_runtime = 0;      // cudaRuntimeGetVersion
    std::string date;          // UTC, ISO 8601
    std::string uuid;
    std::map<std::string, calibration::RouteStamp, std::less<>> stamps;
};

struct DeviceProfileEntry {
    ops::DeviceRouteProfile profile;
    std::optional<DeviceProfileCalibration> calibration; // set on calibrated entries
};

[[nodiscard]] std::vector<DeviceProfileEntry>
parse_device_route_profiles(std::string_view json, std::string_view source_name);
[[nodiscard]] std::string
serialize_device_route_profiles(const std::vector<DeviceProfileEntry>& entries);

// $NINFER_DEVICE_PROFILES, else $XDG_CACHE_HOME/ninfer/device-profiles.json, else
// ~/.cache/ninfer/device-profiles.json (%LOCALAPPDATA% on Windows).
[[nodiscard]] std::filesystem::path default_device_profile_path();

// The build id this binary was stamped with (cmake/GenerateBuildId.cmake).
[[nodiscard]] std::string_view ninfer_build_id();

// A calibrated entry for the routes calibration just measured on the current device: their
// provenance is this binary's build id, the CUDA driver and runtime versions, and the current date.
[[nodiscard]] DeviceProfileEntry calibrated_device_profile_entry(ops::DeviceRouteProfile measured,
                                                                 std::string route_catalog,
                                                                 const calibration::RouteEnvironment& env);

// `upper` over `lower`, per route key: a key only one names keeps its bands; for a key both name,
// `upper`'s bands answer up to their last width and `lower`'s past it. The hardware class, SM
// count and bus width are `upper`'s.
[[nodiscard]] ops::DeviceRouteProfile
layer_device_route_profiles(const ops::DeviceRouteProfile& upper,
                            const ops::DeviceRouteProfile& lower);

// The compiled table's entry for this hardware class, SM count and memory bus width.
[[nodiscard]] std::optional<ops::DeviceRouteProfile>
compiled_device_route_profile(std::string_view hardware_class, int multiprocessors,
                              int memory_bus_bits);

// A diagnostic file explicitly names a complete schedule for a target geometry.
[[nodiscard]] ops::DeviceRouteProfile
diagnostic_device_route_profile(std::string_view hardware_class, int multiprocessors,
                                int memory_bus_bits, const std::filesystem::path& path);

// Returns only the usable local keys. Missing, stale or unreadable records cannot shadow built-ins.
[[nodiscard]] std::optional<ops::DeviceRouteProfile>
local_device_route_profile(std::string_view hardware_class, int multiprocessors, int memory_bus_bits,
                           const std::filesystem::path& path, const calibration::RouteEnvironment& env,
                           const std::function<void(const std::string&)>& log = {});

// Save newly measured keys atomically. Untouched keys keep their own measurement stamps.
DeviceProfileEntry upsert_device_route_profile_atomic(const std::filesystem::path& path,
                                                      const DeviceProfileEntry& entry,
                                                      const calibration::RouteEnvironment& env);

} // namespace ninfer::runtime
