#include "runtime/engine/startup_profile.h"

#include "calibration/route_bands.h"
#include "calibration/route_catalog.h"
#include "core/device_launch.h"
#include "core/gpu_telemetry.h"
#include "ops/softmax_attention/dense/causal_cache/pv_route.h"
#include "ops/softmax_attention/dense/causal_cache/geometry.cuh"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/device_profile.h"
#include "runtime/engine/idle_profile.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::runtime {
namespace {
using Clock = std::chrono::steady_clock;

bool pending(calibration::StartupWork& work) {
    if (ops::current_device_pre_turing() || !ops::detail::pv_coding_name(work.storage) ||
        !ops::causal_attention_geometry_supported(work.query_heads, work.kv_heads)) {
        work.kv_heads = 0;
    }
    if (!ops::current_device_fp8_mma()) { work.fp8.clear(); }
    if (ops::turing_shapes_here() || ops::current_device_pre_turing()) { work.nvfp4.clear(); }
    const int maximum = std::min(work.chunk, 2048);
    if (work.kv_heads) {
        auto check = [&](bool prompt) {
            const auto key = ops::detail::pv_key(prompt, work.storage, work.query_heads, work.kv_heads);
            return work.needs(key);
        };
        if (check(false) || (!ops::turing_shapes_here() && ops::detail::prompt_pv_supported(work.storage) &&
                            check(true))) { return true; }
        work.kv_heads = 0;
    }
    for (const auto& [n, k] : work.nvfp4) {
        const auto key = "nvfp4_general_prefill/" + std::to_string(n) + "x" + std::to_string(k);
        if (maximum >= 256 && work.needs(key, std::min(work.chunk, 4096))) { return true; }
    }
    for (const auto& [n, k] : work.fp8) {
        const auto shape = std::to_string(n) + "x" + std::to_string(k);
        if (maximum >= 32 && (work.needs("fp8_a8/linear/" + shape, maximum) ||
            (n == 34816 && work.needs("fp8_a8/swiglu/" + shape, maximum)) ||
            (n == 5120 && work.needs("fp8_a8/add/" + shape, maximum)))) { return true; }
    }
    for (const auto& [n, k] : work.bf16) {
        if (ops::current_device_pre_turing() || maximum < 17) { break; }
        for (const bool fp32 : {false, true}) {
            const auto shape = (fp32 ? "fp32/" : "bf16/") + std::to_string(n) + "x" + std::to_string(k);
            const auto wide = "bf16_projection/" + shape + "/" + std::to_string(n) +
                              "/m" + std::to_string(maximum);
            if (work.needs_bf16_product("bf16_product/" + shape, n, k, fp32) ||
                work.needs_bf16_projection(wide, maximum)) {
                return true;
            }
        }
    }
    for (const auto& fmt : work.gguf) {
        if (work.needs("gguf_vector/" + fmt)) { return true; }
    }
    return false;
}
} // namespace

DeviceRates install_startup_profile(int device, std::string_view mode,
                                   const std::filesystem::path& path,
                                   calibration::StartupWork work, bool transfers,
                                   const std::function<void(bool, const std::string&)>& log) {
    if (mode == "off") {
        ops::install_device_route_profile(device, nullptr);
        return {};
    }
    if (mode != "auto" && mode != "startup" && mode != "calibrate") {
        throw std::invalid_argument("device_profile must be auto, startup, off or calibrate");
    }
    const auto start = Clock::now();
    // An override wins over the route selector, including DeviceRouteForce. Never record
    // such timings as the outcome of an automatic comparison.
    if (ops::detail::pv_coding_name(work.storage)) {
        if (std::getenv("NINFER_PROMPT_PV_F16") || std::getenv("NINFER_PROMPT_FAST") ||
            std::getenv("NINFER_PROMPT_PACK_GQA")) {
            work.covered[ops::detail::pv_key(true, work.storage, work.query_heads, work.kv_heads)] = 1;
        }
        if (std::getenv("NINFER_SMALLT_PV_F16")) {
            work.covered[ops::detail::pv_key(false, work.storage, work.query_heads, work.kv_heads)] = 1;
        }
    }
    if (std::getenv("NINFER_LINEAR_ROUTES")) {
        work.fp8.clear();
        work.nvfp4.clear();
    }
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, device));
    const auto hardware = context_cost_hardware_class(p.name, p.major, p.minor);
    const auto tier = ops::device_tier(device);
    const bool manual = mode == "calibrate";
    const bool detail = manual && std::getenv("NINFER_PROFILE_DETAIL") != nullptr;
    calibration::CalibrationMonitor monitor(device, [&](const std::string& line) {
        if (log) { log(false, line); }
    }, detail);
    if (manual) { monitor.begin(); }
    auto rates = manual && !transfers ? monitor.baseline : probe_device_rates(transfers);
    if (manual) {
        monitor.baseline.h2d = rates.h2d;
        monitor.baseline.d2h = rates.d2h;
        rates = monitor.baseline;
    } else if (rates.d2d > 0 && rates.spread > 0.30) {
        rates = probe_device_rates(transfers, std::chrono::milliseconds(20));
    }
    GpuReading reading;
    for (const auto& gpu : read_gpu_telemetry()) {
        if (gpu.device == device) { reading = gpu; }
    }
    const double limit = manual ? monitor.power_limit : reading.configured_limit_watts.value_or(0);
    auto env = calibration::route_environment(tier, rates, limit);
    const auto compiled = compiled_device_route_profile(hardware, p.multiProcessorCount, p.memoryBusWidth);
    auto profile = compiled.value_or(ops::DeviceRouteProfile{});
    profile.hardware_class = hardware;
    profile.multiprocessors = p.multiProcessorCount;
    profile.memory_bus_bits = p.memoryBusWidth;
    if (!compiled) { profile.origin = "compiled kernels"; }
    const auto warn = [&](const std::string& line) { if (log) { log(true, line); } };
    // A full calibration runs before the weights consume memory. Only then can
    // the model supply its actual tensor-parallel cuts. Keep the first pass.
    const bool supplement = manual && work.rank_shares();
    if (supplement) {
        const auto previous = ops::installed_device_route_profile();
        if (previous) { profile = *previous; }
        if (std::getenv("NINFER_LINEAR_ROUTES") || rates.free_bytes < (1536ULL << 20)) {
            warn("rank calibration skipped because of a linear route override or low free memory");
            return rates;
        }
    }
    // The pipeline fixture deliberately compares different cards' routes. This is a separate
    // read-only input. A foreign calibration can never enter the user's cache through it.
    if (const char* diagnostic = std::getenv("NINFER_DIAGNOSTIC_ROUTES");
        !manual && diagnostic && *diagnostic) {
        auto forced = diagnostic_device_route_profile(hardware, p.multiProcessorCount,
                                                       p.memoryBusWidth, diagnostic);
        warn("using diagnostic device routes from " + std::string(diagnostic));
        ops::install_device_route_profile(device,
            std::make_shared<const ops::DeviceRouteProfile>(std::move(forced)));
        return rates;
    }
    std::size_t reused = 0, measured = 0;
    const bool drift = consume_gpu_drift(device);
    // The quick probe can read an idle GPU at an intermediate clock. Pay for loaded windows, once,
    // only where a decision depends on them: a lower rate rejected a stored key, or trials follow.
    bool settled = manual;
    const auto settle = [&] {
        settled = true;
        const auto window = calibration::settled_window([](std::chrono::milliseconds load) {
            calibration::ProbeWindow w{};
            w.rates = probe_device_rates(false, load, &w.gpu);
            return w;
        });
        if (!calibration::compatible_reading(window.rates, limit, window.gpu)) { return false; }
        const double h2d = rates.h2d, d2h = rates.d2h;
        rates = window.rates;
        rates.h2d = h2d;
        rates.d2h = d2h;
        env.rates = rates;
        reading = window.gpu;
        return true;
    };
    if (!manual && !drift) {
        bool cold_miss = false;
        auto local = local_device_route_profile(hardware, p.multiProcessorCount, p.memoryBusWidth,
                                                path, env, warn, &cold_miss);
        if (cold_miss && !reading.thermal_slowdown()) {
            if (settle()) {
                if (log) { log(false, "device profile: rechecked lower probe rates under load"); }
                local = local_device_route_profile(hardware, p.multiProcessorCount, p.memoryBusWidth,
                                                   path, env, warn);
            } else {
                warn("GPU probe did not settle. Keeping only compatible local routes.");
            }
        }
        if (local) {
            for (const auto& [key, bands] : local->routes) {
                work.covered[key] = bands.back().last;
                if (work.chunk <= 64 && key.starts_with("bf16_product/") && !work.needs(key, work.chunk)) {
                    work.bf16_crossovers.routes.emplace(key, bands);
                }
            }
            reused = local->routes.size();
            profile = layer_device_route_profiles(*local, profile);
        }
    }
    // Compare the actual built-in BF16 path with this card's alternatives, including
    // after a power or thermal change. Only the local layer can cover that measurement.
    if (compiled) {
        const auto library = "lt/" + std::to_string(env.lt) + "/";
        const int width = std::min(work.chunk, 2048);
        for (const auto& [key, bands] : compiled->routes) {
            if (key.starts_with("gguf_vector/") && !drift) { work.covered[key] = INT32_MAX; }
            constexpr std::string_view split = "bf16_split/";
            if (!key.starts_with("bf16_projection/") && !key.starts_with(split)) { continue; }
            for (const auto& band : bands) {
                if (width > band.last) { continue; }
                if (band.schedule.find(library) != std::string::npos) {
                    auto projection = key;
                    if (key.starts_with(split)) {
                        const auto shape = key.substr(split.size());
                        projection = "bf16_projection/bf16/" + shape + "/" +
                                     shape.substr(0, shape.find('x'));
                    }
                    const auto suffix = "/m" + std::to_string(width);
                    if (projection.ends_with(suffix)) { work.bf16_plans.insert(projection); }
                    else if (projection.find("/m") == std::string::npos) {
                        work.bf16_plans.insert(projection + suffix);
                    }
                }
                break;
            }
        }
    }
    bool stable = calibration::usable_probe(rates) && !reading.thermal_slowdown();
    // Keep the ordinary startup pass even when the background worker
    // cannot run or the scheduler never has a quiet interval.
    const bool sweep = manual || (stable && rates.free_bytes >= (1536ULL << 20) && pending(work));
    if (sweep && !settled) { (void)settle(); }
    const auto probe_end = Clock::now();
    if (sweep) {
        calibration::CalibrationOptions options;
        options.defaults = compiled ? &*compiled : nullptr;
        if (manual) { options.monitor = &monitor; }
        if (supplement) { options.startup = &work; }
        if (!manual) {
            options.startup = &work;
            options.warmup = 1;
            options.repeat = 3;
            options.margin = 0.05;
            options.deadline = probe_end + std::chrono::seconds(compiled ? 3 : 10);
        }
        try {
            CalibrationCheckpoint progress;
            std::string catalog;
            if (manual) {
                catalog = calibration::calibration_route_catalog_digest(tier, p.major * 10 + p.minor);
                options.log = [&](const std::string& line) { if (log) { log(false, line); } };
                progress.prepare(path, env, catalog, hardware, p.multiProcessorCount, p.memoryBusWidth, options);
                if (!detail) { options.log = {}; }
            }
            auto result = calibration::calibrate_device_routes(options);
            result.hardware_class = hardware;
            measured = result.routes.size();
            if (measured || !options.resumed.empty()) {
                if (!manual) {
                    GpuReading loaded{};
                    auto after = probe_device_rates(false, std::chrono::milliseconds(3), &loaded);
                    stable = calibration::compatible_trial(rates, limit, after, loaded);
                    if (!stable) {
                        // Between the trials and this check the card can leave its operating
                        // point, and 3 ms is far too little to bring it back: on an RTX 3090 at
                        // the stock 280 W limit that burst measures lower clocks than the ones
                        // stamped in env, so the abort discarded every measurement of the run
                        // and marked the card unstable, which also disabled the background
                        // worker. Re-check under a load long enough to reach the operating point,
                        // as the calibration monitor does, and abort only if that still agrees
                        // with nothing.
                        GpuReading warm{};
                        after = probe_device_rates(false, std::chrono::milliseconds(300), &warm);
                        stable = calibration::compatible_trial(rates, limit, after, warm);
                        if (!stable) {
                            measured = 0;
                            throw std::runtime_error("GPU conditions changed during startup trials");
                        }
                        if (log) { log(false, "device profile: startup trials verified under load"); }
                    }
                    catalog = calibration::calibration_route_catalog_digest(tier, p.major * 10 + p.minor);
                }
                auto entry = progress.combine(calibrated_device_profile_entry(std::move(result), catalog, env));
                reused += entry.profile.routes.size() - measured;
                // Resolve retained widths against the built-in, never against a
                // previous local winner that this sweep failed to confirm.
                calibration::apply_decisions(profile, entry.profile, options.defaults);
                try {
                    upsert_device_route_profile_atomic(path, entry, env);
                    progress.finish();
                } catch (const std::exception& e) {
                    warn("device profile not saved to " + path.string() + ": " + e.what());
                }
            }
        } catch (const std::exception& e) {
            if (manual) { throw; }
            warn(std::string("startup calibration skipped: ") + e.what());
        }
    }
    if (log) {
        char line[768];
        std::snprintf(line, sizeof(line),
            "device profile %s: %zu keys, %zu local, %zu measured, image sm%d, "
            "%zu/%zu MiB free, SM/memory %u/%u MHz, limit %.0f W, PCIe gen%u x%u, "
            "FP32/F16/F16-F32/BF16/I8/FP8 %.2f/%.2f/%.2f/%.2f/%.2f/%.2f TOP/s, "
            "D2D/H2D/D2H %.1f/%.1f/%.1f GB/s, spread %.2f%s%s, probe %.1f ms, total %.1f ms",
            hardware.c_str(), profile.routes.size(), reused, measured, rates.image,
            rates.free_bytes >> 20, p.totalGlobalMem >> 20, reading.sm_clock_mhz.value_or(0),
            reading.memory_clock_mhz.value_or(0), env.power_limit, reading.pcie_generation.value_or(0),
            reading.pcie_width.value_or(0), rates.simt, rates.half, rates.mixed, rates.bf16,
            rates.int8, rates.fp8, rates.d2d, rates.h2d, rates.d2h, rates.spread,
            drift ? ", sustained change" : "", stable ? "" : ", unstable",
            std::chrono::duration<double, std::milli>(probe_end - start).count(),
            std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        log(false, line);
    }
    ops::install_device_route_profile(device,
        std::make_shared<const ops::DeviceRouteProfile>(std::move(profile)));
    if (mode == "auto" && IdleProfile::bound && stable &&
        reading.configured_limit_watts && reading.temperature_celsius &&
        *reading.temperature_celsius < 84 && rates.free_bytes >= (1536ULL << 20)) {
        IdleProfile::bound->configure(env, path, stable);
    }
    return rates;
}
} // namespace ninfer::runtime
