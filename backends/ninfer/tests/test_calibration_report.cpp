#include "report.h"

#include "calibration/device_calibration.h"
#include "runtime/engine/device_profile.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>

int main() {
    using namespace ninfer;
    using calibration::CalibrationMonitor;
    using calibration::ProbeWindow;
    using namespace std::chrono_literals;
    DeviceRates hot{};
    hot.simt = 70;
    hot.int8 = 625;
    hot.d2d = 456;
    DeviceRates cold = hot;
    cold.int8 = 390;
    auto fails = [](auto fn, std::string_view metric) {
        try {
            fn();
        } catch (const std::runtime_error& e) {
            return std::string_view(e.what()).find(metric) != std::string_view::npos;
        }
        return false;
    };

    // Three identical cold readings once passed the gate. The same boost can
    // arrive late with a constant power limit or without any NVML fields.
    int passes = 0;
    GpuReading board{};
    board.configured_limit_watts = board.power_limit_watts = 280;
    board.memory_clock_mhz = 9501;
    CalibrationMonitor monitor([&](auto load) {
        const bool idle = ++passes <= 15;
        board.sm_clock_mhz = idle ? 540 : 1725;
        if (passes <= 20 && load < 100ms) { throw std::runtime_error("short cold warmup"); }
        return ProbeWindow{idle ? cold : hot, board};
    });
    monitor.begin();
    if (passes < 26 || monitor.baseline.int8 != 625 || monitor.power_limit != 280) { return 1; }
    if (!monitor.check("first", false) || !monitor.check("last", false)) { return 1; }

    int count = 0;
    CalibrationMonitor blind([&](auto) { return ProbeWindow{++count <= 12 ? cold : hot, {}}; });
    blind.begin();
    if (blind.baseline.int8 != 625 || blind.power_limit || !blind.check("blind", false)) { return 1; }

    // Laptop readings from #1712. The effective cap can also be the only available cap.
    for (bool management : {false, true}) {
        GpuReading laptop{};
        if (management) { laptop.configured_limit_watts = 115; }
        laptop.power_limit_watts = 115;
        laptop.sm_clock_mhz = 2655;
        CalibrationMonitor portable([&](auto) { return ProbeWindow{hot, laptop}; });
        portable.begin();
        for (double cap : {138.30, 135.03, 133.8, 135.6, 140.0}) {
            laptop.power_limit_watts = cap;
            if (!portable.check("boost", false)) { return 1; }
        }
        laptop.configured_limit_watts.reset();
        if (!portable.check("missing", false)) { return 1; }
        if (management) {
            laptop.configured_limit_watts = 80;
            if (!fails([&] { (void)portable.check("loaded", false); }, "configured limit")) { return 1; }
        }
    }

    // A 2080 Ti at its steady thermal limit still measures within tolerance.
    board.utilization_percent = 99;
    board.sm_clock_mhz = 1875;
    board.configured_limit_watts = 250;
    DeviceRates turing = hot;
    turing.int8 = 237;
    int warnings = 0;
    CalibrationMonitor limited([&](auto) { return ProbeWindow{turing, board}; },
        [&](const std::string& line) { warnings += line.find("warning: thermal") != std::string::npos; });
    limited.begin();
    board.sm_clock_mhz = 1560;
    board.clock_events = 0x20;
    board.temperature_celsius = 84;
    board.configured_limit_watts = 249;
    turing.int8 = 220;
    if (!limited.check("quantized projections", false) || warnings != 1) { return 1; }
    turing.int8 = 171;
    if (!fails([&] { (void)limited.check("overheat", false); }, "INT8")) { return 1; }
    board = {};
    board.configured_limit_watts = 280;
    if (!calibration::compatible_trial(hot, 281, hot, board) ||
        calibration::compatible_trial(cold, 280, hot, board) ||
        calibration::compatible_trial(hot, 210, hot, board)) { return 1; }

    // The first loaded windows of an idle GTX 1070. The second and third FP32 rates agree while
    // the clock still rises, so a sweep stamped there fails its closing check.
    struct Loaded { double simt; unsigned clock; };
    constexpr std::array<Loaded, 8> ramp{{{5.29, 1594}, {5.72, 1594}, {5.76, 1759}, {6.30, 1936},
                                          {6.32, 1936}, {6.34, 1974}, {6.38, 1974}, {6.47, 1961}}};
    for (bool telemetry : {true, false}) {
        std::size_t windows = 0;
        const auto trace = [&](auto) {
            const auto& now = ramp.at(std::min(windows++, ramp.size() - 1));
            ProbeWindow w{hot, {}};
            w.rates.simt = now.simt;
            if (telemetry) { w.gpu.sm_clock_mhz = now.clock; }
            return w;
        };
        const auto window = calibration::settled_window(trace);
        if (windows != 6 || window.rates.simt != 6.32) { return 1; }
        DeviceRates after = hot;
        after.simt = 6.47;
        DeviceRates first = hot;
        first.simt = 5.12;
        if (!calibration::compatible_trial(window.rates, 0, after, {}) ||
            calibration::compatible_trial(first, 0, after, {})) { return 1; }
        // A GPU already at its operating point pays for three windows only.
        windows = ramp.size() - 1;
        if (calibration::settled_window(trace).rates.simt != 6.47 || windows != ramp.size() + 2) { return 1; }
    }
    // Without a plateau the last usable window stands, and the closing check decides.
    count = 0;
    const auto unsettled = calibration::settled_window([&](auto) {
        ProbeWindow w{++count % 2 ? cold : hot, {}};
        if (count == 10) { w.rates.spread = 1; }
        return w;
    });
    if (count != 10 || unsettled.rates.int8 != cold.int8) { return 1; }

    ProbeWindow sample{hot, {}};
    int bad = 0;
    CalibrationMonitor recovery([&](auto) {
        if (bad > 0) { --bad; return ProbeWindow{cold, {}}; }
        return sample;
    });
    recovery.begin();
    ops::DeviceRouteProfile complete;
    complete.routes["first"] = {{1, "kept"}};
    calibration::CalibrationOptions trial;
    calibration::Confirmations votes;
    trial.confirmations = &votes;
    trial.monitor = &recovery;
    int attempts = 0;
    bad = 3;
    auto run = [&](auto& pending, const auto& settings) {
        ++attempts;
        pending.routes["next"] = {{1, attempts == 1 ? "discard" : "valid"}};
        ++(*settings.confirmations)["next"].pairs;
    };
    calibration::measure_group(complete, trial, "next", run);
    if (attempts != 2 || votes.at("next").pairs != 1 || complete.routes.size() != 2 ||
        complete.routes.at("first")[0].schedule != "kept" ||
        complete.routes.at("next")[0].schedule != "valid") { return 1; }
    sample.rates = cold;
    if (!fails([&] { calibration::measure_group(complete, trial, "persistent", run); }, "INT8") ||
        votes.at("next").pairs != 1 || attempts != 3) { return 1; }
    sample.rates = hot;
    sample.gpu.clock_events = 0x40;
    if (!recovery.check("limited", true)) { return 1; }
    // A heavy group throttles the card on every pass, so the check that follows it reads the
    // throttled rate even though the card recovered in between. The verdict has to come from the
    // recovered reading: aborting on the transient the group itself causes loses the whole run.
    // Only the short check (10 ms of load) sees the throttle; the warm one (100 ms) does not.
    CalibrationMonitor throttled([&](std::chrono::milliseconds load) {
        return ProbeWindow{load >= 100ms ? hot : cold, {}};
    });
    throttled.begin();
    ops::DeviceRouteProfile heavy;
    calibration::CalibrationOptions heavy_settings;
    heavy_settings.monitor = &throttled;
    int heavy_runs = 0;
    calibration::measure_group(heavy, heavy_settings, "moe", [&](auto& pending, const auto&) {
        pending.routes["moe"] = {{1, "kept"}};
        ++heavy_runs;
    });
    if (heavy_runs != 2 || heavy.routes.size() != 1 ||
        heavy.routes.at("moe")[0].schedule != "kept") { return 1; }
    CalibrationMonitor unstable([&](auto) { return ProbeWindow{++passes % 2 ? cold : hot, {}}; });
    if (!fails([&] { unstable.begin(); }, "INT8")) { return 1; }
    // A restart can restore only validated groups from the same environment.
    // The local checkpoint never supplies keys to the report for the new run.
    {
        const auto path = std::filesystem::temp_directory_path() /
            ("ninfer-resume-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        calibration::RouteEnvironment machine;
        machine.uuid = "local-id";
        machine.power_limit = 280;
        machine.rates = hot;
        auto prepare = [&](runtime::CalibrationCheckpoint& p, calibration::CalibrationOptions& o,
                           const auto& env, bool fresh = false) {
            o.monitor = &monitor;
            p.prepare(path, env, "local-catalog", "test", 82, 384, o, fresh);
        };
        const std::string key = "attn_pv_f16/decode";
        {
            runtime::CalibrationCheckpoint p;
            calibration::CalibrationOptions o;
            prepare(p, o, machine);
            ops::DeviceRouteProfile group;
            group.routes[key] = {{1, "on"}};
            o.checkpoint("saved", group);
        }
        if (std::filesystem::exists(path)) { return 1; }
        for (int which = 0; which < 4; ++which) {
            runtime::CalibrationCheckpoint p;
            calibration::CalibrationOptions o;
            auto other = machine;
            if (which == 0) { other.power_limit = 160; }
            if (which == 1) { other.rates = cold; }
            if (which == 2) { ++o.repeat; }
            prepare(p, o, other, which == 3);
            if (!o.resumed.empty()) { return 1; }
        }
        runtime::CalibrationCheckpoint second;
        calibration::CalibrationOptions resume;
        prepare(second, resume, machine);
        if (!resume.resumed.contains("saved") || !resume.resumed.at("saved")->routes.contains(key)) {
            return 1;
        }
        ops::DeviceRouteProfile measured;
        calibration::measure_group(measured, resume, "saved", [](auto&, const auto&) {
            throw std::runtime_error("repeated a validated group");
        });
        measured.routes["attn_pv_f16/prompt"] = {{2, "on"}};
        const auto fresh = runtime::calibrated_device_profile_entry(measured, "local-catalog", machine);
        const auto combined = second.combine(fresh);
        if (combined.profile.routes.size() != 2 || !combined.calibration->stamps.contains(key) ||
            fresh.profile.routes.contains(key)) { return 1; }
        const auto report = nlohmann::json::parse(calibrate::report_body(fresh, machine, resume, 1, "local"));
        if (report.at("full") != false || report.at("routes").contains(key)) { return 1; }
        second.finish();
        runtime::CalibrationCheckpoint cleared;
        calibration::CalibrationOptions again;
        prepare(cleared, again, machine);
        if (!again.resumed.empty()) { return 1; }
    }
    runtime::DeviceProfileEntry entry;
    auto& p = entry.profile;
    p.hardware_class = "nvidia-test-sm86";
    p.multiprocessors = 82;
    p.memory_bus_bits = 384;
    p.origin = "/private/file";
    p.routes["attn_pv_f16/decode"] = {{1, ""}, {4, "on"}};
    auto& meta = entry.calibration.emplace();
    meta.uuid = "private-uuid";
    meta.date = "private-time";
    meta.ninfer_build = "2026-12-29.2-19-g4a3bfa7e55";
    meta.cuda_driver = 13050;
    meta.cuda_runtime = 13040;
    meta.route_catalog = "0123456789abcdef";
    meta.stamps["attn_pv_f16/decode"].revision = "1/2/abc";
    meta.stamps["attn_pv_f16/decode"].dependencies = 13;
    meta.stamps["private-old-key"].revision = "old";
    calibration::RouteEnvironment env;
    env.power_limit = 300;
    env.rates.h2d = 777777;
    env.rates.half = 420;
    calibration::CalibrationOptions options;
    options.monitor = &monitor;
    options.only = "private-filter";
    calibration::Confirmations checks = {{"attn_pv_f16/decode", {3, 1, 2, -4, 201}},
                                         {"private-old-key", {2, 0, 0, 101, 42}}};
    options.confirmations = &checks;
    auto body = [&](std::string_view version) {
        return calibrate::report_body(entry, env, options, 22ULL << 30, version);
    };
    ops::DeviceRouteProfile defaults;
    defaults.routes["attn_pv_f16/decode"] = {{8, "on"}};
    ops::DeviceRouteProfile references;
    references.routes["attn_pv_f16/decode"] = {{1, "on"}, {2, ""}, {8, "on"}};
    options.report_references = &references;
    options.defaults = &defaults;
    p.routes["attn_pv_f16/decode"] = {{2, "builtin"}, {4, "on"}};
    const auto text = body("2026-12-29.2");
    const auto j = nlohmann::json::parse(text);
    if (j.at("routes").at("attn_pv_f16/decode") != nlohmann::json::parse(R"([[1,"on"],[2,""],[4,"on"]])") ||
        text.find("private") != std::string::npos || text.find("777777") != std::string::npos ||
        j.at("confirmations").at("attn_pv_f16/decode") != nlohmann::json::array({3, 1, 2, -4, 201}) ||
        j.at("version") != 2 || j.at("quality") != nlohmann::json::array({monitor.quality.windows, 4, 0}) ||
        j.at("dependencies").at("attn_pv_f16/decode") != 13 ||
        j.at("full") != false || j.at("memory_mib") != 22528 || j.at("rates").at("half") != 420 ||
        j.at("revisions").size() != 1 || j.at("ninfer_build") != meta.ninfer_build ||
        j.at("ninfer_version") != "2026-12-29.2" ||
        j.at("routes").at("attn_pv_f16/decode").at(2).at(1) != "on") {
        std::cerr << "unexpected contribution or disclosure\n";
        return 1;
    }
    options.only.clear();
    meta.ninfer_build = "private-user";
    const auto clean = body("private-version");
    if (clean.find("private") != std::string::npos ||
        nlohmann::json::parse(clean).at("full") != true) {
        return 1;
    }
    p.routes.clear();
    try {
        (void)body("untagged");
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 1;
}
