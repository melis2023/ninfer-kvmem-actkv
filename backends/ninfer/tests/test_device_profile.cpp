#include "calibration/device_calibration.h"
#include "calibration/route_catalog.h"
#include "ops/common/device_route.h"
#include "ops/linear/common/route_table.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/device_profile.h"
#include "runtime/engine/device_profiles_builtin.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

constexpr std::string_view kCatalog = "0123456789abcdef";

ninfer::ops::DeviceRouteProfile sample_profile() {
    ninfer::ops::DeviceRouteProfile profile;
    profile.hardware_class  = "test-gpu-sm86";
    profile.multiprocessors = 82;
    profile.origin          = "unit test";
    profile.routes["attn_i8_small/h24/rk8v4/w2"] = {{65536, ""}, {1048576, "4x2x32e"}};
    profile.routes["attn_pv_f16"]                = {{1, "on"}};
    return profile;
}

ninfer::runtime::DeviceProfileEntry sample_entry(std::string_view catalog = kCatalog) {
    ninfer::runtime::DeviceProfileEntry entry;
    entry.profile     = sample_profile();
    entry.calibration = ninfer::runtime::DeviceProfileCalibration{
        std::string(catalog), "v0.0.0-test", 12080, 12080, "2026-10-02T00:00:00Z"};
    return entry;
}

bool same_bands(const std::vector<ninfer::ops::DeviceRouteBand>& a,
                const std::vector<ninfer::ops::DeviceRouteBand>& b) {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].last != b[i].last || a[i].schedule != b[i].schedule) { return false; }
    }
    return true;
}

std::filesystem::path temporary_profile_path(const char* tag) {
    return std::filesystem::temp_directory_path() /
           (std::string("ninfer-device-profile-") + tag + "-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
}

void write_text(const std::filesystem::path& path, std::string_view text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void test_round_trip() {
    const ninfer::runtime::DeviceProfileEntry entry = sample_entry();
    const std::string text = ninfer::runtime::serialize_device_route_profiles({entry});
    const auto parsed      = ninfer::runtime::parse_device_route_profiles(text, "round trip");
    expect(parsed.size() == 1, "one device parses back");
    expect(parsed[0].profile.hardware_class == entry.profile.hardware_class, "hardware class survives");
    expect(parsed[0].profile.multiprocessors == 82, "SM count survives");
    bool same = parsed[0].profile.routes.size() == entry.profile.routes.size();
    for (const auto& [key, bands] : entry.profile.routes) {
        const auto found = parsed[0].profile.routes.find(key);
        same = same && found != parsed[0].profile.routes.end() && same_bands(found->second, bands);
    }
    expect(same, "route bands survive");
    expect(parsed[0].calibration && parsed[0].calibration->route_catalog == kCatalog &&
               parsed[0].calibration->ninfer_build == "v0.0.0-test" &&
               parsed[0].calibration->cuda_driver == 12080 &&
               parsed[0].calibration->cuda_runtime == 12080 &&
               parsed[0].calibration->date == "2026-10-02T00:00:00Z",
           "the calibration provenance survives");
}

void test_rejects_other_documents() {
    const auto refused = [](std::string_view text, std::string_view needle) {
        try {
            (void)ninfer::runtime::parse_device_route_profiles(text, "document");
        } catch (const std::exception& error) {
            return std::string_view(error.what()).find(needle) != std::string_view::npos;
        }
        return false;
    };
    expect(refused(R"({"schema": "other", "devices": []})", "not a ninfer.device-route-profiles"),
           "a document of another schema is refused");
    expect(refused(R"({"schema": "ninfer.device-route-profiles", "schema_version": 1, "devices": []})",
                   "recalibrate"),
           "a schema_version 1 document is refused with a message to recalibrate");
    expect(refused(R"({"schema": "ninfer.device-route-profiles", "schema_version": 2, "devices": [
                      {"hardware_class": "x", "calibration": {"ninfer_build": "b"}, "routes": {}}]})",
                   "route_catalog"),
           "a calibration block without a route catalog is refused");
}

void test_compiled_table_parses() {
    const auto compiled = ninfer::runtime::parse_device_route_profiles(
        ninfer::runtime::compiled_device_route_profiles_json(), "compiled");
    for (const auto& entry : compiled) {
        expect(!entry.profile.hardware_class.empty(), "every compiled entry names its hardware class");
        expect(entry.profile.multiprocessors > 0, "every compiled entry names its SM count");
    }
}

// The code tier a compiled entry's card runs (its hardware class ends in its compute capability).
ninfer::ops::DeviceTier compiled_entry_tier(const std::string& hardware_class) {
    using ninfer::ops::DeviceTier;
    if (hardware_class.ends_with("-sm60") || hardware_class.ends_with("-sm61")) {
        return DeviceTier::Pascal;
    }
    if (hardware_class.ends_with("-sm70")) { return DeviceTier::Volta; }
    if (hardware_class.ends_with("-sm75")) { return DeviceTier::Turing; }
    if (hardware_class.ends_with("-sm120")) { return DeviceTier::Blackwell; }
    return DeviceTier::Ampere;
}

// The compiled table may only name, for a key calibration measures, schedules calibration knows on
// the entry's card: a schedule the catalog dropped or renamed would silently keep the compiled
// route.
void test_compiled_table_names_catalog_schedules() {
    using ninfer::ops::DeviceTier;
    for (const auto tier :
         {DeviceTier::Pascal, DeviceTier::Volta, DeviceTier::Turing, DeviceTier::Ampere}) {
        expect(ninfer::calibration::calibration_candidates("gguf_vector/q4_0", tier) ==
                   std::vector<std::string>{"w1"},
               "Q4_0 single-warp schedule is available below sm_90");
        expect(ninfer::calibration::calibration_candidates("gguf_vector/q5_0", tier) ==
                   std::vector<std::string>{"w1"},
               "Q5_0 single-warp schedule is available below sm_90");
        expect(ninfer::calibration::calibration_candidates("gguf_vector/q8_0", tier) ==
                   std::vector<std::string>{"w1", "aligned_w1"},
               "Q8_0 single-warp schedules are available below sm_90");
        expect(ninfer::calibration::calibration_candidates("gguf_vector_fused/q8_0", tier) ==
                   std::vector<std::string>{"w1", "aligned_w1"},
               "Q8_0 fused single-warp schedules are available below sm_90");
    }
    const auto& blackwell = ninfer::calibration::calibration_route_catalog(DeviceTier::Blackwell);
    expect(std::none_of(blackwell.begin(), blackwell.end(),
                        [](const auto& entry) {
                            return entry.key == "gguf_vector/q4_0" ||
                                   entry.key == "gguf_vector/q5_0" ||
                                   entry.key == "gguf_vector/q8_0" ||
                                   entry.key == "gguf_vector_fused/q8_0";
                        }),
           "Blackwell keeps the compiled four-warp Q4_0, Q5_0 and Q8_0 vector routes");
    const auto compiled = ninfer::runtime::parse_device_route_profiles(
        ninfer::runtime::compiled_device_route_profiles_json(), "compiled");
    for (const auto& entry : compiled) {
        const auto& catalog = ninfer::calibration::calibration_route_catalog(
            compiled_entry_tier(entry.profile.hardware_class));
        for (const auto& [key, bands] : entry.profile.routes) {
            const auto found = std::find_if(catalog.begin(), catalog.end(),
                                            [&](const auto& item) { return item.key == key; });
            if (found == catalog.end()) {
                // Calibration measures every route of the products over routed experts, so one it
                // does not know would steer nothing.
                expect(
                    !key.starts_with("gguf_moe_columns/") && !key.starts_with("gguf_moe_vector/"),
                    "a compiled route of the products over routed experts is one of the catalog's");
                continue;
            }
            for (const auto& band : bands) {
                const bool known =
                    band.schedule.empty() ||
                    std::find(found->candidates.begin(), found->candidates.end(), band.schedule) !=
                        found->candidates.end();
                if (!known) {
                    std::cerr << entry.profile.hardware_class << ' ' << key << ' ' << band.schedule << '\n';
                }
                expect(known, "a compiled route names a catalog candidate");
            }
        }
    }
    for (const DeviceTier tier : {DeviceTier::Pascal, DeviceTier::Volta, DeviceTier::Turing,
                                  DeviceTier::Ampere, DeviceTier::Blackwell}) {
        const auto& dense =
            ninfer::calibration::calibration_candidates("gguf_grouped_columns/q5_k", tier);
        const auto& sparse =
            ninfer::calibration::calibration_candidates("gguf_moe_columns/q5_k/whole/up", tier);
        expect(dense == std::vector<std::string>{"four", "eight"} &&
                   sparse == std::vector<std::string>{"one"} &&
                   ninfer::calibration::calibration_candidates("gguf_vector/q5_k", tier) ==
                       std::vector<std::string>{"scalar", "cooperative"},
               "dense Q5_K tiles, cooperative Q5_K loads and sparse MoE columns have separate schedules");
        const std::string& digest = ninfer::calibration::calibration_route_catalog_digest(tier);
        expect(digest.size() == 16 &&
                   digest.find_first_not_of("0123456789abcdef") == std::string::npos,
               "the route catalog digest is 16 hex digits");
    }
    // A 12.0 card runs Blackwell's code from a build with 120a and Ampere's from one without; a
    // profile it calibrated under either applies under the other.
    using ninfer::calibration::calibration_route_catalog_digest;
    expect(calibration_route_catalog_digest(DeviceTier::Ampere, 120) ==
               calibration_route_catalog_digest(DeviceTier::Blackwell, 120),
           "a 12.0 card has one route catalog whichever tier runs it");
    for (const DeviceTier tier : {DeviceTier::Ampere, DeviceTier::Blackwell}) {
        const auto& ternary = ninfer::calibration::calibration_candidates("gguf_vector/ptq1_0", tier);
        const auto& wide    = ninfer::calibration::calibration_candidates(
            "nvfp4_general_prefill/8704x6656", tier);
        expect(ternary == std::vector<std::string>{"staged"} &&
                   wide == std::vector<std::string>{"packed"},
               "every card with sm_80 tensor cores or newer measures the staged PTQ1_0 and the "
               "packed NVFP4 schedules");
    }
    expect(calibration_route_catalog_digest(DeviceTier::Ampere, 89) !=
               calibration_route_catalog_digest(DeviceTier::Ampere, 90),
           "only pre-sm_90 profiles include the Q8_0 vector schedules");
    expect(ninfer::calibration::calibration_route_catalog_digest(DeviceTier::Pascal) !=
                   ninfer::calibration::calibration_route_catalog_digest(DeviceTier::Volta) &&
               ninfer::calibration::calibration_route_catalog_digest(DeviceTier::Turing) !=
                   ninfer::calibration::calibration_route_catalog_digest(DeviceTier::Ampere) &&
               ninfer::calibration::calibration_route_catalog_digest(DeviceTier::Volta) !=
                   ninfer::calibration::calibration_route_catalog_digest(DeviceTier::Turing),
           "the Pascal, Volta, Turing and Ampere catalogs differ");
}

// The engine names the number of route keys a profile lacks at startup: only keys that a
// calibration of the card would add.
void test_route_coverage() {
    using ninfer::calibration::calibration_route_catalog;
    using ninfer::calibration::route_coverage;
    using ninfer::ops::DeviceTier;

    struct Card {
        DeviceTier tier;
        int compute_capability;
    };

    for (const Card card : {Card{DeviceTier::Pascal, 61}, Card{DeviceTier::Volta, 70},
                            Card{DeviceTier::Turing, 75}, Card{DeviceTier::Ampere, 86},
                            Card{DeviceTier::Blackwell, 120}, Card{DeviceTier::Ampere, 120}}) {
        const auto coverage = [&](const ninfer::ops::DeviceRouteProfile& profile) {
            return route_coverage(profile, card.tier, card.compute_capability);
        };
        ninfer::ops::DeviceRouteProfile profile;
        expect(coverage(profile).measured > 0 &&
                   coverage(profile).lacking == coverage(profile).measured,
               "an empty profile lacks every measured key");
        for (const auto& entry : calibration_route_catalog(card.tier)) {
            profile.routes[entry.key] = {{1, ""}};
        }
        expect(coverage(profile).lacking == 0, "a profile with the whole catalog lacks nothing");
        // Chosen by whole-model runs, so a calibration cannot add it.
        profile.routes.erase("gguf_shared_middle/q8_0/2048");
        expect(coverage(profile).lacking == 0,
               "a key that calibration never measures is not lacking");
        profile.routes.erase("gguf_vector/q4_k");
        profile.routes.erase("moe_route/bf16/2048");
        expect(coverage(profile).lacking == 2, "each measured key that the profile misses counts");
        if (card.compute_capability < 75) { continue; }
        profile.routes.erase("attn_prompt_split");
        profile.routes["attn_prompt_fast"] = {{1, ""}};
        expect(coverage(profile).lacking == 2,
               "the splits of a prompt kernel that the card does not run are not measured");
        profile.routes["attn_prompt_fast"] = {{1, "on"}};
        expect(coverage(profile).lacking == 3, "where the kernel runs, its splits count");
    }
    ninfer::ops::DeviceRouteProfile ampere;
    for (const auto& entry : calibration_route_catalog(DeviceTier::Ampere)) {
        if (!entry.key.starts_with("hyper_connection/")) { ampere.routes[entry.key] = {{1, ""}}; }
    }
    expect(route_coverage(ampere, DeviceTier::Ampere, 86).lacking == 0 &&
               route_coverage(ampere, DeviceTier::Ampere, 120).lacking != 0,
           "only cards with thread-block clusters measure the hyper-connection reads");
}

// Calibration judges the products that one key steers by their summed time.
void test_beats_reference() {
    const auto replaces = [](std::vector<double> compiled, std::vector<double> candidate) {
        return ninfer::calibration::beats_reference(compiled, candidate, 0.03);
    };
    expect(replaces({100, 120}, {86, 122}), "a product may take slightly longer where the sum wins");
    expect(!replaces({100, 120}, {70, 125}), "no product may take over 3 % longer");
    expect(!replaces({100, 120}, {98, 118}), "a sum within the margin keeps the compiled route");
    expect(!replaces({100, 120}, {80, std::numeric_limits<double>::infinity()}),
           "a schedule that one product cannot run is not taken");
    expect(replaces({100}, {96}) && !replaces({100}, {98}), "one product answers to the margin alone");
}

void test_route_timing() {
    using namespace ninfer::calibration::timing;
    float samples[] = {7, 6, 6, 6, 8, 7, 6, 7, 6, 100, 1};
    expect(std::abs(block_time(samples, false) - (6.0 + 3.0 / 7)) < 1e-8,
           "central samples resolve adjacent timing bins and exclude both tails");
    expect(block_time(samples, true) == 6, "startup keeps its median");
    float short_block[] = {3, 900, 2};
    expect(block_time(short_block, false) == 3, "a short block ignores a single outlier");

    const Times base{100};
    std::vector<Trial> trials{{"near", {97.1}, {96}, {96}}, {"fast", {96}, {95}, {99}},
                              {"far", {99}, {90}, {90}}};
    auto startup = trials;
    shortlist(startup, base, 0.03, true);
    expect(startup.size() == 1 && startup.front().name == "fast",
           "startup only confirms the fastest qualifying schedule");
    shortlist(trials, base, 0.03, false);
    expect(trials.size() == 2 && refine(trials, base, 0.03),
           "a near miss and a near tie both receive fresh measurements");
    if (trials.size() != 2) { return; }
    const auto near = confirm(base, base, trials[0], 0.03);
    const auto fast = confirm(base, base, trials[1], 0.03);
    expect(near.accepted && near.gain_bp == 400 && near.spread_bp == 0 &&
               fast.split && !fast.accepted && fast.spread_bp == 400 &&
               winner(trials) == &trials[0],
           "the screen leader can lose and a confirmed runner-up can replace it");

    std::vector<Trial> ties{{"first", {85}, {83}, {87}}, {"second", {84.4}, {83.9}, {84.9}},
                            {"third", {84}, {84}, {84}}};
    shortlist(ties, base, 0.03, false);
    for (auto& trial : ties) { confirm(base, base, trial, 0.03); }
    expect(ties.size() == 3 && winner(ties) == &ties[1],
           "resolve near ties in catalog order relative to the fastest confirmed schedule");
    if (ties.size() != 3) { return; }
    ties[1].first = {84.2};
    confirm(base, base, ties[1], 0.03);
    expect(winner(ties) == &ties[2],
           "a small repeatable advantage beats catalog order when both passes separate the times");
    std::vector<Trial> clear{{"solo", {80}, {80}, {80}}};
    expect(!refine(clear, base, 0.03), "an unambiguous lead needs no extra samples");
    Trial unstable{"swing", {90}, {86}, {100}};
    expect(!confirm(base, base, unstable, 0.03).accepted && !winner({unstable}),
           "an average gain cannot hide a tied reverse pass");
    Trial shared{"joint", {60, 100}, {60, 101}, {60, 106}};
    expect(!confirm({100, 100}, {100, 100}, shared, 0.03).accepted,
           "a joint win cannot hide a slowdown over three percent in one product");
    const double inf = std::numeric_limits<double>::infinity();
    expect(!confirm(base, {inf}, clear.front(), 0.03).accepted && !winner(clear),
           "a failed reference pass is not evidence of a speedup");
    clear.front().second = {inf};
    expect(!confirm(base, base, clear.front(), 0.03).accepted && !winner(clear),
           "a failed second launch invalidates the candidate");
}

// The cards that ship a measured profile, by the name and compute capability the driver reports, so
// a change to the hardware-class slug cannot silently orphan their entries.
void test_builtin_parts() {
    struct Part {
        const char* name;
        int major;
        int minor;
        int multiprocessors;
        int memory_bus_bits = 0; // named where it tells two cards apart
    };

    const Part parts[] = {
        {"NVIDIA GeForce RTX 3090", 8, 6, 82},
        {"NVIDIA GeForce RTX 4090", 8, 9, 128},
        {"NVIDIA GeForce RTX 5090", 12, 0, 170},
        {"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 188},
        {"NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 12, 0, 188},
        {"NVIDIA RTX PRO 6000 Blackwell Server Edition", 12, 0, 188},
        {"Tesla V100-SXM2-16GB", 7, 0, 80},
        {"Tesla V100-SXM2-32GB", 7, 0, 80},
        {"Tesla V100-PCIE-32GB", 7, 0, 80},
        {"NVIDIA GeForce RTX 5060", 12, 0, 30},
        {"NVIDIA GeForce RTX 5060 Ti", 12, 0, 36},
        {"NVIDIA GeForce RTX 5070", 12, 0, 48},
        {"NVIDIA GeForce RTX 5070 Ti", 12, 0, 70},
        {"NVIDIA GeForce RTX 5080", 12, 0, 84},
        {"NVIDIA GeForce RTX 5090 D v2", 12, 0, 170},
        {"NVIDIA RTX PRO 4000 Blackwell", 12, 0, 70},
        {"NVIDIA RTX PRO 4500 Blackwell", 12, 0, 82},
        {"NVIDIA RTX PRO 4500 Blackwell Server Edition", 12, 0, 82},
        {"NVIDIA RTX PRO 5000 Blackwell", 12, 0, 110},
        {"NVIDIA GeForce RTX 4060", 8, 9, 24},
        {"NVIDIA GeForce RTX 4060 Ti", 8, 9, 34},
        {"NVIDIA GeForce RTX 4070", 8, 9, 46},
        {"NVIDIA GeForce RTX 4070 Ti", 8, 9, 60},
        {"NVIDIA GeForce RTX 4070 Ti SUPER", 8, 9, 66},
        {"NVIDIA GeForce RTX 4080", 8, 9, 76},
        {"NVIDIA GeForce RTX 4080 SUPER", 8, 9, 80},
        {"NVIDIA GeForce RTX 4070 SUPER", 8, 9, 56},
        {"NVIDIA L4", 8, 9, 58},
        {"NVIDIA L40", 8, 9, 142},
        {"NVIDIA L40S", 8, 9, 142},
        {"NVIDIA RTX 4000 Ada Generation", 8, 9, 48},
        {"NVIDIA RTX 4500 Ada Generation", 8, 9, 60},
        {"NVIDIA RTX 5000 Ada Generation", 8, 9, 100},
        {"NVIDIA RTX 5880 Ada Generation", 8, 9, 110},
        {"NVIDIA RTX 6000 Ada Generation", 8, 9, 142},
        {"NVIDIA A10", 8, 6, 72},
        {"NVIDIA A40", 8, 6, 84},
        {"NVIDIA GeForce RTX 3050", 8, 6, 18},
        {"NVIDIA GeForce RTX 3060", 8, 6, 28, 192},
        {"NVIDIA GeForce RTX 3060", 8, 6, 28, 128}, // 8 GB
        {"NVIDIA GeForce RTX 3060 Ti", 8, 6, 38},
        {"NVIDIA GeForce RTX 3070", 8, 6, 46},
        {"NVIDIA GeForce RTX 3070 Ti", 8, 6, 48},
        {"NVIDIA GeForce RTX 3080", 8, 6, 68},
        {"NVIDIA GeForce RTX 3080 Ti", 8, 6, 80},
        {"NVIDIA GeForce RTX 3090 Ti", 8, 6, 84},
        {"NVIDIA RTX A2000 12GB", 8, 6, 26},
        {"NVIDIA RTX A4000", 8, 6, 48},
        {"NVIDIA RTX A5000", 8, 6, 64},
        {"NVIDIA A100 80GB PCIe", 8, 0, 108},
        {"NVIDIA A100-PCIE-40GB", 8, 0, 108},
        {"NVIDIA A100-SXM4-40GB", 8, 0, 108},
        {"NVIDIA A100-SXM4-80GB", 8, 0, 108},
        {"NVIDIA CMP 170HX", 8, 0, 74},
        {"NVIDIA GeForce RTX 2060", 7, 5, 34},
        {"NVIDIA GeForce RTX 2060 SUPER", 7, 5, 34},
        {"NVIDIA GeForce RTX 2070", 7, 5, 36},
        {"NVIDIA GeForce RTX 2070 SUPER", 7, 5, 40},
        {"NVIDIA GeForce RTX 2080 Ti", 7, 5, 68},
        {"Quadro RTX 4000", 7, 5, 36},
        {"Quadro RTX 6000", 7, 5, 72},
        {"Quadro RTX 8000", 7, 5, 72},
        {"Tesla T4", 7, 5, 40},
        {"NVIDIA GeForce GTX 1080 Ti", 6, 1, 28},
        {"Tesla P40", 6, 1, 30},
    };
    for (const Part& part : parts) {
        const auto found = ninfer::runtime::find_device_route_profile(
            ninfer::runtime::context_cost_hardware_class(part.name, part.major, part.minor),
            part.multiprocessors, part.memory_bus_bits, {}, kCatalog);
        expect(found.has_value() && !found->routes.empty(), part.name);
    }
}

void test_layering() {
    ninfer::ops::DeviceRouteProfile lower;
    lower.hardware_class = "test-gpu-sm86";
    lower.origin         = "built in";
    lower.routes["only_lower"] = {{64, "a"}};
    lower.routes["both"]       = {{8, "x"}, {64, "y"}, {1024, "z"}};
    lower.routes["covered"]    = {{16, "x"}};
    ninfer::ops::DeviceRouteProfile upper;
    upper.hardware_class  = "test-gpu-sm86";
    upper.multiprocessors = 82;
    upper.origin          = "calibration";
    upper.routes["only_upper"] = {{4, "b"}};
    upper.routes["both"]       = {{16, ""}, {32, "y"}};
    upper.routes["covered"]    = {{32, ""}};
    const auto layered = ninfer::runtime::layer_device_route_profiles(upper, lower);
    expect(layered.multiprocessors == 82, "the layered profile takes the upper SM count");
    expect(same_bands(layered.routes.at("only_lower"), {{64, "a"}}), "a lower-only key survives");
    expect(same_bands(layered.routes.at("only_upper"), {{4, "b"}}), "an upper-only key applies");
    expect(same_bands(layered.routes.at("both"), {{16, ""}, {64, "y"}, {1024, "z"}}),
           "the upper bands answer to their last width, the lower ones past it");
    expect(same_bands(layered.routes.at("covered"), {{32, ""}}),
           "a measured compiled route overrides the lower layer's choice");
}

void test_file_lookup() {
    const std::filesystem::path path = temporary_profile_path("lookup");
    (void)ninfer::runtime::upsert_device_route_profile_atomic(path, sample_entry());
    auto found =
        ninfer::runtime::find_device_route_profile("test-gpu-sm86", 82, 384, path, kCatalog);
    expect(found.has_value(), "the stored profile is found");
    expect(found && found->routes.count("attn_pv_f16") == 1, "its routes come back");
    expect(!ninfer::runtime::find_device_route_profile("test-gpu-sm86", 84, 384, path, kCatalog)
                .has_value(),
           "a part with another SM count does not take the entry");

    std::vector<std::string> lines;
    const auto log = [&](const std::string& line) { lines.push_back(line); };
    expect(!ninfer::runtime::find_device_route_profile("test-gpu-sm86", 82, 384, path,
                                                       "fedcba9876543210", log)
                .has_value(),
           "an entry of another route catalog is not applied");
    expect(lines.size() == 1 && lines[0].find("Recalibrate") != std::string::npos,
           "an ignored entry is logged with the remedy");

    // A calibration over the same catalog that measured only some keys keeps the others.
    ninfer::runtime::DeviceProfileEntry partial = sample_entry();
    partial.profile.routes.erase("attn_pv_f16");
    partial.profile.routes["attn_i8_small/h24/rk8v4/w2"] = {{1048576, ""}};
    const auto stored = ninfer::runtime::upsert_device_route_profile_atomic(path, partial);
    found = ninfer::runtime::find_device_route_profile("test-gpu-sm86", 82, 384, path, kCatalog);
    expect(stored.profile.routes.count("attn_pv_f16") == 1 && found &&
               found->routes.count("attn_pv_f16") == 1 &&
               same_bands(found->routes.at("attn_i8_small/h24/rk8v4/w2"), {{1048576, ""}}),
           "an upsert over the same catalog replaces the measured keys and keeps the rest");

    // A calibration over another catalog replaces the entry.
    ninfer::runtime::DeviceProfileEntry other = sample_entry("fedcba9876543210");
    other.profile.routes.erase("attn_pv_f16");
    (void)ninfer::runtime::upsert_device_route_profile_atomic(path, other);
    found = ninfer::runtime::find_device_route_profile("test-gpu-sm86", 82, 384, path,
                                                       "fedcba9876543210");
    expect(found && found->routes.count("attn_pv_f16") == 0,
           "an upsert over another catalog replaces the entry");
    std::filesystem::remove(path);
}

// A profile file never shadows a built-in key it does not name, so calibrating a part with a
// built-in profile keeps every key calibration does not measure.
void test_file_layers_over_builtin() {
    const std::string rtx3090 =
        ninfer::runtime::context_cost_hardware_class("NVIDIA GeForce RTX 3090", 8, 6);
    const auto builtin = ninfer::runtime::compiled_device_route_profile(rtx3090, 82, 384);
    expect(builtin.has_value(), "the RTX 3090 has a built-in profile");
    if (!builtin) { return; }
    ninfer::runtime::DeviceProfileEntry entry = sample_entry();
    entry.profile.hardware_class = rtx3090;
    entry.profile.routes.clear();
    entry.profile.routes["attn_pv_f16"] = {{1, ""}};
    const std::filesystem::path path = temporary_profile_path("layer");
    (void)ninfer::runtime::upsert_device_route_profile_atomic(path, entry);
    const auto found = ninfer::runtime::find_device_route_profile(rtx3090, 82, 384, path, kCatalog);
    bool kept = found.has_value();
    for (const auto& [key, bands] : builtin->routes) {
        if (key == "attn_pv_f16") { continue; }
        kept = kept && found->routes.count(key) == 1 && same_bands(found->routes.at(key), bands);
    }
    expect(kept, "every built-in key the file does not name keeps its bands");
    expect(found && same_bands(found->routes.at("attn_pv_f16"), {{1, ""}}), "the file's key wins");

    // A stale entry leaves the built-in profile in force.
    const auto stale =
        ninfer::runtime::find_device_route_profile(rtx3090, 82, 384, path, "fedcba9876543210");
    expect(stale && stale->routes.size() == builtin->routes.size(),
           "an entry of another catalog falls back to the built-in profile");
    std::filesystem::remove(path);
}

// Two cards of one name and SM count whose memory buses differ (the RTX 3060 of 12 and of 8 GB)
// keep their own entries; an entry that records no width answers for any card without one of its
// own.
void test_memory_bus_width() {
    const auto width = [](int bits, const char* route) {
        ninfer::runtime::DeviceProfileEntry entry = sample_entry();
        entry.profile.memory_bus_bits             = bits;
        entry.profile.routes["attn_pv_f16"]       = {{1, route}};
        return entry;
    };
    const std::filesystem::path path = temporary_profile_path("bus");
    const auto route                 = [&](int bits) -> std::string {
        const auto found =
            ninfer::runtime::find_device_route_profile("test-gpu-sm86", 82, bits, path, kCatalog);
        return found ? found->routes.at("attn_pv_f16").front().schedule : "none";
    };
    (void)ninfer::runtime::upsert_device_route_profile_atomic(path, width(192, "wide"));
    expect(route(192) == "wide", "an entry answers for the bus width it records");
    expect(route(128) == "none", "an entry does not answer for a card of another bus width");
    (void)ninfer::runtime::upsert_device_route_profile_atomic(path, width(128, "narrow"));
    expect(route(192) == "wide" && route(128) == "narrow",
           "cards of two bus widths keep an entry each");
    expect(route(0) == "wide", "a card that reports no width takes the first entry");
    (void)ninfer::runtime::upsert_device_route_profile_atomic(path, width(0, "unknown"));
    expect(route(0) == "unknown" && route(192) == "wide" && route(128) == "narrow",
           "and its own entry once it has one");

    write_text(path, ninfer::runtime::serialize_device_route_profiles(
                         {width(0, "any"), width(128, "narrow")}));
    expect(route(128) == "narrow", "the entry of the card's width goes before one without a width");
    expect(route(192) == "any", "an entry without a width answers for the other cards");

    // Calibrating a card that has its own entry merges into that one alone.
    ninfer::runtime::DeviceProfileEntry again = width(128, "again");
    again.profile.routes.erase("attn_i8_small/h24/rk8v4/w2");
    again = ninfer::runtime::upsert_device_route_profile_atomic(path, again);
    expect(again.profile.routes.count("attn_i8_small/h24/rk8v4/w2") == 1 && route(128) == "again" &&
               route(192) == "any",
           "an upsert replaces the card's own entry and leaves the one without a width");

    // Calibrating the card again gives an entry stored without a width the card's.
    ninfer::runtime::DeviceProfileEntry partial = width(192, "wide");
    partial.profile.routes.erase("attn_i8_small/h24/rk8v4/w2");
    const auto stored = ninfer::runtime::upsert_device_route_profile_atomic(path, partial);
    expect(stored.profile.memory_bus_bits == 192 &&
               stored.profile.routes.count("attn_i8_small/h24/rk8v4/w2") == 1,
           "an upsert replaces the entry without a width and keeps its other keys");
    expect(route(192) == "wide" && route(128) == "again" && route(256) == "none",
           "and leaves the entry of another width alone");
    std::filesystem::remove(path);

    const std::string rtx3060 =
        ninfer::runtime::context_cost_hardware_class("NVIDIA GeForce RTX 3060", 8, 6);
    const auto twelve = ninfer::runtime::compiled_device_route_profile(rtx3060, 28, 192);
    const auto eight  = ninfer::runtime::compiled_device_route_profile(rtx3060, 28, 128);
    expect(twelve && eight && twelve->origin != eight->origin,
           "the RTX 3060 of 12 GB and the one of 8 GB have a built-in profile each");
}

void test_schema_versions_on_disk() {
    const std::filesystem::path path = temporary_profile_path("schema");
    write_text(path, R"({"schema": "ninfer.device-route-profiles", "schema_version": 1, "devices": [
        {"hardware_class": "test-gpu-sm86", "multiprocessors": 82, "routes": {"attn_pv_f16": [[1, "on"]]}}]})");
    std::vector<std::string> lines;
    const auto log = [&](const std::string& line) { lines.push_back(line); };
    expect(
        !ninfer::runtime::find_device_route_profile("test-gpu-sm86", 82, 384, path, kCatalog, log)
             .has_value(),
        "a schema_version 1 file is not applied");
    expect(lines.size() == 1 && lines[0].find("recalibrate") != std::string::npos,
           "a schema_version 1 file is reported with the remedy");
    (void)ninfer::runtime::upsert_device_route_profile_atomic(path, sample_entry());
    expect(ninfer::runtime::find_device_route_profile("test-gpu-sm86", 82, 384, path, kCatalog)
               .has_value(),
           "calibrating replaces a schema_version 1 file");

    write_text(path, R"({"schema": "ninfer.device-route-profiles", "schema_version": 3, "devices": []})");
    bool threw = false;
    try {
        (void)ninfer::runtime::upsert_device_route_profile_atomic(path, sample_entry());
    } catch (const std::exception&) { threw = true; }
    expect(threw, "a file of a newer schema_version is not overwritten");
    std::filesystem::remove(path);
}

void test_bands_and_force() {
    using ninfer::ops::device_route_schedule;
    ninfer::ops::install_device_route_profile(
        std::make_shared<const ninfer::ops::DeviceRouteProfile>(sample_profile()));
    expect(device_route_schedule("attn_i8_small/h24/rk8v4/w2", 8192).empty(),
           "a width in a compiled band keeps the compiled route");
    expect(device_route_schedule("attn_i8_small/h24/rk8v4/w2", 262144) == "4x2x32e",
           "a width in a routed band takes its schedule");
    expect(device_route_schedule("attn_i8_small/h24/rk8v4/w2", 2000000).empty(),
           "a width past the last band keeps the compiled route");
    expect(device_route_schedule("unknown/key", 1).empty(), "an unknown key keeps the compiled route");
    {
        const ninfer::ops::DeviceRouteForce force("attn_pv_f16", "");
        expect(device_route_schedule("attn_pv_f16", 1).empty(), "a forced route wins over the profile");
    }
    expect(device_route_schedule("attn_pv_f16", 1) == "on", "the profile returns after the force ends");
    ninfer::ops::install_device_route_profile(nullptr);
    expect(device_route_schedule("attn_pv_f16", 1).empty(), "removing the profile restores the tables");
}

// Past the widths the route bands were measured at, a call takes the table its Op names for wide
// calls unless a profile band reaches the width; FP8 A16 calls name the unified one.
void test_wide_tables() {
    using ninfer::ops::detail::fused_route_table;
    using ninfer::ops::detail::kRouteBandsMeasuredTo;
    using ninfer::ops::detail::LinearRouteFamily;
    using ninfer::ops::detail::linear_route_table;
    using ninfer::ops::detail::LinearRouteTable;
    using ninfer::ops::detail::fp8_wide_route_table;
    using ninfer::ops::LinearPolicy;
    expect(fp8_wide_route_table(LinearPolicy::A16Only) == LinearRouteTable::Unified &&
               fp8_wide_route_table(LinearPolicy::AllowA8Int) == LinearRouteTable::Unified &&
               fp8_wide_route_table(LinearPolicy::AllowA8) == LinearRouteTable::Legacy,
           "an FP8 A16 call names the unified table for wide calls, an A8 call the legacy one");
    if (!ninfer::ops::detail::unified_linear_routes_here()) {
        expect(linear_route_table(LinearRouteFamily::Fp8, 4096, LinearRouteTable::Unified) ==
                   LinearRouteTable::Legacy,
               "a card without the unified table takes the legacy one at every width");
        return;
    }
    constexpr auto kUnified = LinearRouteTable::Unified;
    constexpr auto kLegacy  = LinearRouteTable::Legacy;
    const std::int32_t past = kRouteBandsMeasuredTo + 1;
    expect(linear_route_table(LinearRouteFamily::Fp8, past, kUnified) == kUnified &&
               linear_route_table(LinearRouteFamily::Fp8, 1 << 20, kUnified) == kUnified,
           "a wide FP8 width takes the table named for wide calls");
    expect(linear_route_table(LinearRouteFamily::Fp8, past) == kLegacy &&
               linear_route_table(LinearRouteFamily::Q4, 4096) == kLegacy,
           "a wide width takes the legacy table by default");

    ninfer::ops::DeviceRouteProfile profile = sample_profile();
    profile.routes["unified/fp8_linear_add"] = {{4, ""}, {1024, "unified"}};
    profile.routes["unified/measured_wide"]  = {{8192, ""}};
    ninfer::ops::install_device_route_profile(
        std::make_shared<const ninfer::ops::DeviceRouteProfile>(profile));
    expect(fused_route_table("unified/fp8_linear_add", 2, kUnified) == kLegacy &&
               fused_route_table("unified/fp8_linear_add", 1024, kUnified) == kUnified,
           "a width in a profile band takes the band's table");
    expect(fused_route_table("unified/fp8_linear_add", past) == kLegacy &&
               fused_route_table("unified/fp8_linear_add", past, kUnified) == kUnified,
           "a width past the profile's bands takes the table named for wide calls");
    expect(fused_route_table("unified/missing", 512, kUnified) == kLegacy &&
               fused_route_table("unified/missing", 4096, kUnified) == kUnified,
           "a key the profile lacks keeps the legacy table up to the measured widths only");
    expect(fused_route_table("unified/measured_wide", 4096, kUnified) == kLegacy,
           "a profile band that reaches a wide width answers for it");
    {
        const ninfer::ops::DeviceRouteForce force("unified/missing", "");
        expect(fused_route_table("unified/missing", 4096, kUnified) == kLegacy,
               "a forced route answers at any width");
    }
    ninfer::ops::install_device_route_profile(nullptr);
}

// A workspace plan asks whether some width of a span takes a schedule; the bands before it, the
// compiled ones of an empty name among them, do not end the search.
void test_spans() {
    using ninfer::ops::device_route_takes;
    ninfer::ops::DeviceRouteProfile profile = sample_profile();
    profile.routes["span"] = {{256, ""}, {1024, "bf16"}, {2048, ""}, {4096, "bf16"}};
    ninfer::ops::install_device_route_profile(
        std::make_shared<const ninfer::ops::DeviceRouteProfile>(profile));
    expect(device_route_takes("span", "bf16", 129, 2048) &&
               device_route_takes("span", "bf16", 1024, 1024) &&
               device_route_takes("span", "bf16", 1, 257) &&
               device_route_takes("span", "bf16", 1025, 2049),
           "a span finds the schedule of a band behind an empty one");
    expect(!device_route_takes("span", "bf16", 1, 256) &&
               !device_route_takes("span", "bf16", 1025, 2048) &&
               !device_route_takes("span", "bf16", 4097, 8192) &&
               !device_route_takes("span", "bf16", 2049, 2048),
           "a span without a width of the schedule finds none");
    expect(!device_route_takes("span", "packed", 1, 4096) &&
               !device_route_takes("missing", "bf16", 1, 4096),
           "a span knows neither another schedule nor another key");
    {
        const ninfer::ops::DeviceRouteForce force("missing", "bf16");
        expect(device_route_takes("missing", "bf16", 1, 1), "a forced route answers for a span");
    }
    ninfer::ops::install_device_route_profile(nullptr);
    expect(!device_route_takes("span", "bf16", 1, 4096), "no profile, no schedule");
}

} // namespace

int main() {
    test_round_trip();
    test_rejects_other_documents();
    test_compiled_table_parses();
    test_compiled_table_names_catalog_schedules();
    test_route_coverage();
    test_beats_reference();
    test_route_timing();
    test_builtin_parts();
    test_layering();
    test_file_lookup();
    test_file_layers_over_builtin();
    test_memory_bus_width();
    test_schema_versions_on_disk();
    test_bands_and_force();
    test_wide_tables();
    test_spans();
    if (failures != 0) {
        std::cerr << failures << " device profile check(s) failed\n";
        return 1;
    }
    std::cout << "device profile tests passed\n";
    return 0;
}
