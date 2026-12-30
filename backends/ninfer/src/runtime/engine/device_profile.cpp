#include "runtime/engine/device_profile.h"

#include "runtime/engine/device_profiles_builtin.h"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <fcntl.h>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <system_error>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#include <sys/locking.h>
#include <sys/stat.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

namespace ninfer::runtime {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kSchema = "ninfer.device-route-profiles";
// Shared templates and UUID-bound local measurements.
constexpr int kSchemaVersion = 3;

int process_id() noexcept {
#if defined(_WIN32)
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

// The data file is replaced on every successful save. Lock a stable sibling inode
// across the entire read/merge/rename, so two simultaneous first starts keep both GPUs.
class ProfileWriteLock {
public:
    explicit ProfileWriteLock(std::filesystem::path path) {
        path += ".lock";
#if defined(_WIN32)
        fd_ = _wopen(path.c_str(), _O_CREAT | _O_RDWR | _O_BINARY | _O_NOINHERIT,
                     _S_IREAD | _S_IWRITE);
        if (fd_ >= 0 && _locking(fd_, _LK_LOCK, 1) == 0) { return; }
#else
        fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd_ >= 0 && ::flock(fd_, LOCK_EX) == 0) { return; }
#endif
        const int error = errno;
        close_file();
        throw std::system_error(error, std::generic_category(), "lock " + path.string());
    }
    ProfileWriteLock(const ProfileWriteLock&) = delete;
    ProfileWriteLock& operator=(const ProfileWriteLock&) = delete;
    ~ProfileWriteLock() {
#if defined(_WIN32)
        (void)_locking(fd_, _LK_UNLCK, 1);
#endif
        close_file();
    }

private:
    void close_file() noexcept {
        if (fd_ < 0) { return; }
#if defined(_WIN32)
        (void)_close(fd_);
#else
        (void)::close(fd_);
#endif
    }
    int fd_ = -1;
};

[[noreturn]] void fail(std::string_view source, const std::string& message) {
    throw std::invalid_argument(std::string(source) + ": " + message);
}

DeviceProfileEntry parse_device(const Json& entry, std::string_view source) {
    if (!entry.is_object() || !entry.contains("hardware_class") || !entry.contains("routes")) {
        fail(source, "a device entry needs hardware_class and routes");
    }
    DeviceProfileEntry parsed_entry;
    ops::DeviceRouteProfile& profile = parsed_entry.profile;
    profile.hardware_class = entry.at("hardware_class").get<std::string>();
    if (profile.hardware_class.empty()) { fail(source, "hardware_class is empty"); }
    profile.multiprocessors = entry.value("multiprocessors", 0);
    profile.memory_bus_bits = entry.value("memory_bus_bits", 0);
    profile.origin          = entry.value("origin", std::string(source));
    if (entry.contains("calibration")) {
        const Json& block = entry.at("calibration");
        if (!block.is_object() || !block.contains("route_catalog") ||
            !block.at("route_catalog").is_string() ||
            block.at("route_catalog").get<std::string>().empty()) {
            fail(source, profile.hardware_class + ": calibration needs a route_catalog");
        }
        DeviceProfileCalibration calibration;
        calibration.route_catalog = block.at("route_catalog").get<std::string>();
        calibration.ninfer_build  = block.value("ninfer_build", std::string());
        calibration.cuda_driver   = block.value("cuda_driver", 0);
        calibration.cuda_runtime  = block.value("cuda_runtime", 0);
        calibration.date          = block.value("date", std::string());
        calibration.uuid = block.at("uuid").get<std::string>();
        if (calibration.uuid.empty()) { fail(source, "empty device UUID"); }
        for (const auto& [key, stamp] : block.at("stamps").items()) {
            calibration.stamps[key] = {stamp.at("revision").get<std::string>(),
                                       stamp.at("rates").get<std::vector<double>>()};
        }
        parsed_entry.calibration  = std::move(calibration);
    }
    const Json& routes      = entry.at("routes");
    if (!routes.is_object()) { fail(source, "routes must be an object"); }
    for (const auto& [key, bands] : routes.items()) {
        if (!bands.is_array() || bands.empty()) { fail(source, key + ": bands must be a nonempty array"); }
        std::vector<ops::DeviceRouteBand> parsed;
        std::int64_t previous = 0;
        for (const Json& band : bands) {
            if (!band.is_array() || band.size() != 2 || !band[0].is_number_integer() ||
                !band[1].is_string()) {
                fail(source, key + ": a band is [last, schedule]");
            }
            const std::int64_t last = band[0].get<std::int64_t>();
            if (last <= previous || last > std::numeric_limits<std::int32_t>::max()) {
                fail(source, key + ": band bounds must increase");
            }
            previous = last;
            parsed.push_back({static_cast<std::int32_t>(last), band[1].get<std::string>()});
        }
        profile.routes.emplace(key, std::move(parsed));
    }
    return parsed_entry;
}

Json device_json(const DeviceProfileEntry& entry) {
    const ops::DeviceRouteProfile& profile = entry.profile;
    Json routes = Json::object();
    for (const auto& [key, bands] : profile.routes) {
        Json list = Json::array();
        for (const ops::DeviceRouteBand& band : bands) { list.push_back(Json::array({band.last, band.schedule})); }
        routes[key] = std::move(list);
    }
    Json device{{"hardware_class", profile.hardware_class},
                {"multiprocessors", profile.multiprocessors},
                {"origin", profile.origin}};
    if (profile.memory_bus_bits != 0) { device["memory_bus_bits"] = profile.memory_bus_bits; }
    if (entry.calibration) {
        device["calibration"] = Json{{"route_catalog", entry.calibration->route_catalog},
                                     {"ninfer_build", entry.calibration->ninfer_build},
                                     {"cuda_driver", entry.calibration->cuda_driver},
                                     {"cuda_runtime", entry.calibration->cuda_runtime},
                                     {"date", entry.calibration->date},
                                     {"uuid", entry.calibration->uuid}};
        Json stamps = Json::object();
        for (const auto& [key, stamp] : entry.calibration->stamps) {
            if (profile.routes.contains(key)) {
                stamps[key] = Json{{"revision", stamp.revision}, {"rates", stamp.rates}};
            }
        }
        device["calibration"]["stamps"] = std::move(stamps);
    }
    device["routes"] = std::move(routes);
    return device;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("failed to open device profiles: " + path.string()); }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

// The entry of the card's own bus width, else the first that records none; for a card that reports
// no width, the first that records none, else the first.
const DeviceProfileEntry* find_in(const std::vector<DeviceProfileEntry>& entries,
                                  std::string_view hardware_class, int multiprocessors,
                                  int memory_bus_bits) {
    const DeviceProfileEntry* any = nullptr;
    for (const DeviceProfileEntry& entry : entries) {
        const ops::DeviceRouteProfile& profile = entry.profile;
        if (profile.hardware_class != hardware_class ||
            (profile.multiprocessors != 0 && profile.multiprocessors != multiprocessors)) {
            continue;
        }
        if (profile.memory_bus_bits == memory_bus_bits) { return &entry; }
        if (any == nullptr && (memory_bus_bits == 0 || profile.memory_bus_bits == 0)) {
            any = &entry;
        }
    }
    return any;
}

// A ninfer.device-route-profiles document of another schema_version than this build's.
class OtherSchemaVersion : public std::invalid_argument {
public:
    OtherSchemaVersion(const std::string& message, bool older)
        : std::invalid_argument(message), older(older) {}
    bool older; // written by an older build (or with no version at all)
};

std::string utc_now_iso8601() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return text;
}

Json parse_document(std::string_view json, std::string_view source_name) {
    Json document;
    try {
        document = Json::parse(json.begin(), json.end());
    } catch (const nlohmann::json::exception& error) {
        fail(source_name, std::string("invalid JSON: ") + error.what());
    }
    if (!document.is_object() || document.value("schema", std::string()) != kSchema) {
        fail(source_name, "not a ninfer.device-route-profiles document");
    }
    const Json version =
        document.contains("schema_version") ? document.at("schema_version") : Json();
    if (!version.is_number_integer() || version.get<int>() != kSchemaVersion) {
        throw OtherSchemaVersion(
            std::string(source_name) + ": device profiles of schema_version " + version.dump() +
            ", this build reads only version " + std::to_string(kSchemaVersion) +
            "; recalibrate (ninfer-calibrate, or --device-profile calibrate), which replaces the file",
            !version.is_number_integer() || version.get<int>() < kSchemaVersion);
    }
    if (!document.contains("devices") || !document.at("devices").is_array()) {
        fail(source_name, "devices must be an array");
    }
    return document;
}

std::vector<DeviceProfileEntry> expand_profiles(const Json& document, std::string_view source_name,
                                                 std::string_view hardware_class = {}) {
    std::vector<DeviceProfileEntry> entries;
    for (const Json& entry : document.at("devices")) {
        if (!hardware_class.empty()) {
            const auto& name = entry.at("hardware_class").get_ref<const std::string&>();
            if (std::string_view(name) != hardware_class) { continue; }
        }
        if (!entry.contains("template")) {
            entries.push_back(parse_device(entry, source_name));
            continue;
        }
        auto parsed = entry;
        Json routes = document.at("templates").at(entry.at("template").get<std::string>());
        if (!routes.is_object() || !entry.at("routes").is_object()) {
            fail(source_name, "expected route objects");
        }
        routes.merge_patch(entry.at("routes"));
        parsed["routes"] = std::move(routes);
        entries.push_back(parse_device(parsed, source_name));
    }
    return entries;
}

} // namespace

std::vector<DeviceProfileEntry> parse_device_route_profiles(std::string_view json,
                                                            std::string_view source_name) {
    return expand_profiles(parse_document(json, source_name), source_name);
}

std::string serialize_device_route_profiles(const std::vector<DeviceProfileEntry>& entries) {
    Json devices = Json::array();
    for (const DeviceProfileEntry& entry : entries) { devices.push_back(device_json(entry)); }
    const Json document{{"schema", kSchema}, {"schema_version", kSchemaVersion}, {"devices", std::move(devices)}};
    return document.dump(1) + '\n';
}

std::filesystem::path default_device_profile_path() {
    if (const char* explicit_path = std::getenv("NINFER_DEVICE_PROFILES");
        explicit_path != nullptr && explicit_path[0] != '\0') {
        return explicit_path;
    }
#if defined(_WIN32)
    if (const char* local = std::getenv("LOCALAPPDATA"); local != nullptr && local[0] != '\0') {
        return std::filesystem::path(local) / "ninfer" / "device-profiles.json";
    }
#endif
    if (const char* cache = std::getenv("XDG_CACHE_HOME"); cache != nullptr && cache[0] != '\0') {
        return std::filesystem::path(cache) / "ninfer" / "device-profiles.json";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::filesystem::path(home) / ".cache" / "ninfer" / "device-profiles.json";
    }
    return std::filesystem::path("device-profiles.json");
}

DeviceProfileEntry calibrated_device_profile_entry(ops::DeviceRouteProfile measured,
                                                   std::string route_catalog,
                                                   const calibration::RouteEnvironment& env) {
    DeviceProfileEntry entry;
    entry.profile = std::move(measured);
    DeviceProfileCalibration calibration;
    calibration.route_catalog = std::move(route_catalog);
    calibration.ninfer_build  = std::string(ninfer_build_id());
    calibration.cuda_driver = env.driver;
    calibration.cuda_runtime = env.runtime;
    calibration.uuid = env.uuid;
    for (const auto& [key, bands] : entry.profile.routes) {
        calibration.stamps[key] = env.stamp(key);
    }
    calibration.date  = utc_now_iso8601();
    entry.calibration = std::move(calibration);
    return entry;
}

ops::DeviceRouteProfile layer_device_route_profiles(const ops::DeviceRouteProfile& upper,
                                                    const ops::DeviceRouteProfile& lower) {
    ops::DeviceRouteProfile layered = lower;
    layered.hardware_class          = upper.hardware_class;
    layered.multiprocessors         = upper.multiprocessors;
    layered.memory_bus_bits         = upper.memory_bus_bits;
    layered.origin                  = upper.origin + " over " + lower.origin;
    for (const auto& [key, bands] : upper.routes) {
        const auto found = layered.routes.find(key);
        if (found == layered.routes.end() || bands.empty()) {
            layered.routes.insert_or_assign(key, bands);
            continue;
        }
        // Past the upper layer's last band, the lower layer's bands answer; the first one kept is
        // clipped to start after that band, as bands start after their predecessor.
        std::vector<ops::DeviceRouteBand> merged = bands;
        for (const ops::DeviceRouteBand& band : found->second) {
            if (band.last <= merged.back().last) { continue; }
            if (band.schedule == merged.back().schedule) {
                merged.back().last = band.last;
            } else {
                merged.push_back(band);
            }
        }
        found->second = std::move(merged);
    }
    return layered;
}

std::optional<ops::DeviceRouteProfile>
compiled_device_route_profile(std::string_view hardware_class, int multiprocessors,
                              int memory_bus_bits) {
    // Keep the shared templates compressed. A single-card process expands one class only.
    constexpr auto source = "compiled device profiles";
    static const Json document = parse_document(compiled_device_route_profiles_json(), source);
    const auto compiled = expand_profiles(document, source, hardware_class);
    if (const DeviceProfileEntry* found =
            find_in(compiled, hardware_class, multiprocessors, memory_bus_bits)) {
        return found->profile;
    }
    return std::nullopt;
}

ops::DeviceRouteProfile
diagnostic_device_route_profile(std::string_view hardware_class, int multiprocessors,
                                int memory_bus_bits, const std::filesystem::path& path) {
    auto entries = parse_device_route_profiles(read_file(path), path.string());
    for (auto& entry : entries) {
        if (!entry.calibration && entry.profile.hardware_class == hardware_class &&
            entry.profile.multiprocessors == multiprocessors &&
            entry.profile.memory_bus_bits == memory_bus_bits) {
            return std::move(entry.profile);
        }
    }
    throw std::invalid_argument("no diagnostic routes for this GPU in " + path.string());
}

std::optional<ops::DeviceRouteProfile>
local_device_route_profile(std::string_view hardware_class, int multiprocessors, int memory_bus_bits,
                           const std::filesystem::path& path, const calibration::RouteEnvironment& env,
                           const std::function<void(const std::string&)>& log) {
    std::error_code error;
    if (path.empty() || env.uuid.empty() || !std::filesystem::exists(path, error)) {
        return std::nullopt;
    }
    try {
        auto entries = parse_device_route_profiles(read_file(path), path.string());
        std::erase_if(entries, [&](const auto& entry) {
            return !entry.calibration || entry.calibration->uuid != env.uuid ||
                   entry.calibration->cuda_driver != env.driver ||
                   entry.calibration->cuda_runtime != env.runtime;
        });
        const auto* part = find_in(entries, hardware_class, multiprocessors, memory_bus_bits);
        if (!part) { return std::nullopt; }
        auto profile = part->profile;
        profile.routes.clear();
        // One incompatible family must not hide another family's still usable measurements.
        // Ties go to the last writer. Count a stale key only when no variant can supply it.
        std::map<std::string, std::optional<double>> best;
        for (const auto& entry : entries) {
            if (entry.profile.hardware_class != hardware_class ||
                entry.profile.multiprocessors != part->profile.multiprocessors ||
                entry.profile.memory_bus_bits != part->profile.memory_bus_bits) { continue; }
            const auto& stamps = entry.calibration->stamps;
            for (const auto& [key, bands] : entry.profile.routes) {
                auto& score = best[key];
                const auto it = stamps.find(key);
                if (it == stamps.end()) { continue; }
                const auto distance = env.distance(key, it->second);
                if (distance && (!score || *distance <= *score)) {
                    score = distance;
                    profile.routes.insert_or_assign(key, bands);
                }
            }
        }
        const auto removed = best.size() - profile.routes.size();
        if (removed && log) {
            log("Recalibrate stale device routes: " + std::to_string(removed) + " keys skipped");
        }
        if (!profile.routes.empty()) { return profile; }
    } catch (const std::exception& failure) {
        if (log) { log(std::string("device profile file skipped: ") + failure.what()); }
    }
    return std::nullopt;
}

DeviceProfileEntry upsert_device_route_profile_atomic(const std::filesystem::path& path,
                                                      const DeviceProfileEntry& entry,
                                                      const calibration::RouteEnvironment& env) {
    if (!entry.calibration || entry.calibration->uuid.empty() || entry.calibration->uuid != env.uuid ||
        entry.calibration->cuda_driver != env.driver || entry.calibration->cuda_runtime != env.runtime) {
        throw std::invalid_argument("cannot store a local calibration without a matching device environment");
    }
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    const ProfileWriteLock lock(path);
    std::vector<DeviceProfileEntry> entries;
    std::error_code error;
    if (std::filesystem::exists(path, error)) {
        try {
            entries = parse_device_route_profiles(read_file(path), path.string());
        } catch (const OtherSchemaVersion& outdated) {
            if (!outdated.older) { throw; }
            entries.clear(); // unusable by this build; replaced by this entry
        }
    }
    const ops::DeviceRouteProfile& profile = entry.profile;
    // Compare the entire existing group with the live environment, even when the new
    // model measures disjoint keys. A partial write cannot erase another configuration.
    auto existing = entries.end();
    double best = std::numeric_limits<double>::infinity();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const auto& c = it->calibration;
        if (!c || c->uuid != env.uuid || c->cuda_driver != env.driver ||
            c->cuda_runtime != env.runtime || it->profile.hardware_class != profile.hardware_class ||
            it->profile.multiprocessors != profile.multiprocessors ||
            (it->profile.memory_bus_bits && it->profile.memory_bus_bits != profile.memory_bus_bits)) {
            continue;
        }
        double score = 0;
        const bool compatible = std::ranges::all_of(it->profile.routes, [&](const auto& item) {
            const auto stamp = c->stamps.find(item.first);
            if (stamp == c->stamps.end()) { return false; }
            const auto distance = env.distance(item.first, stamp->second);
            if (!distance) { return false; }
            score = std::max(score, *distance);
            return true;
        });
        if (!compatible) { continue; }
        // Prefer exact bus geometry to an entry which did not record the width.
        if (it->profile.memory_bus_bits != profile.memory_bus_bits) { score += 2; }
        if (score <= best) {
            best = score;
            existing = it;
        }
    }
    DeviceProfileEntry stored = entry;
    if (existing != entries.end()) {
        for (const auto& [key, bands] : existing->profile.routes) {
            if (stored.profile.routes.try_emplace(key, bands).second) {
                stored.calibration->stamps[key] = existing->calibration->stamps.at(key);
            }
        }
        entries.erase(existing);
    }
    entries.push_back(stored);
    const std::string serialized = serialize_device_route_profiles(entries);
    std::filesystem::path temporary = path;
    temporary += ".tmp." + std::to_string(process_id()) + "." +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) { throw std::runtime_error("failed to write device profiles: " + temporary.string()); }
        output.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
        if (!output) { throw std::runtime_error("failed to write device profiles: " + temporary.string()); }
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw std::filesystem::filesystem_error("replace device profile", path, error);
    }
    return stored;
}

} // namespace ninfer::runtime
