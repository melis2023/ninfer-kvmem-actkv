#include "runtime/engine/idle_profile.h"

#include "calibration/probe_stability.h"
#include "calibration/route_catalog.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_wait.h"
#include "core/pinned_memory.h"
#include "ops/common/device_route_scope.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "runtime/engine/device_profile.h"
#include "runtime/engine/idle_policy.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ninfer {

// Request lifetimes can outlive the server. Keep just the admission
// counters alive, independent of the model, worker and CUDA context.
class RequestActivity {
public:
    explicit RequestActivity(std::shared_ptr<runtime::IdleGate> gate) : gate_(std::move(gate)) {
        gate_->enter();
    }
    RequestActivity(const RequestActivity&) = delete;
    ~RequestActivity() { gate_->leave(); }
private:
    std::shared_ptr<runtime::IdleGate> gate_;
};

} // namespace ninfer

namespace ninfer::runtime {
namespace {
namespace gg = ops::gguf;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr std::size_t MiB = 1U << 20;
constexpr int maximum = 40960;
constexpr std::size_t result_bytes = 2 * maximum * 8 * sizeof(float);
std::array<std::atomic<unsigned>, 64> engines{};

bool on_mains() {
#ifdef _WIN32
    SYSTEM_POWER_STATUS status{};
    return GetSystemPowerStatus(&status) && status.ACLineStatus == 1;
#else
    const std::filesystem::path path("/sys/class/power_supply");
    if (!std::filesystem::exists(path)) { return true; }
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        std::string type, state;
        std::ifstream(entry.path() / "type") >> type;
        if (type != "Battery") { continue; }
        std::ifstream(entry.path() / "status") >> state;
        if (state != "Charging" && state != "Full") { return false; }
    }
    return true;
#endif
}

// A pair is tied to the exact operation. It never replaces a general
// catalog band, a different output type, or a wider call.
std::string_view alternate(WorkShape s) {
    if (s.format == WorkShape::bf16) { return "four_warps"; }
    if (s.format == WorkShape::fp8) { return s.width == 1 ? "four_warps" : "one_stage"; }
    if (s.format == WorkShape::nvfp4) {
        if (s.inner == 4096 || s.inner == 6656 || s.inner == 19968) {
            return s.width <= 2 ? "cached" : "one_tile";
        }
        return "one_stage";
    }
    switch (gg::GgmlType(s.format)) {
    case gg::GgmlType::Q4_K:
    case gg::GgmlType::Q5_K:
    case gg::GgmlType::Q6_K: return "cooperative";
    case gg::GgmlType::PTQ1_0: return "staged";
    default: return "half_grid";
    }
}

std::string format_name(WorkShape s) {
    if (s.format == WorkShape::bf16) { return "bf16"; }
    if (s.format == WorkShape::fp8) { return "fp8"; }
    if (s.format == WorkShape::nvfp4) { return "nvfp4"; }
    switch (gg::GgmlType(s.format)) {
    case gg::GgmlType::Q1_0: return "q1_0";
    case gg::GgmlType::Q2_0: return "q2_0";
    case gg::GgmlType::Q4_0: return "q4_0";
    case gg::GgmlType::Q4_1: return "q4_1";
    case gg::GgmlType::Q5_0: return "q5_0";
    case gg::GgmlType::Q5_1: return "q5_1";
    case gg::GgmlType::Q8_0: return "q8_0";
    case gg::GgmlType::Q2_K: return "q2_k";
    case gg::GgmlType::Q3_K: return "q3_k";
    case gg::GgmlType::Q4_K: return "q4_k";
    case gg::GgmlType::Q5_K: return "q5_k";
    case gg::GgmlType::Q6_K: return "q6_k";
    case gg::GgmlType::IQ2_XXS: return "iq2_xxs";
    case gg::GgmlType::IQ2_XS: return "iq2_xs";
    case gg::GgmlType::IQ2_S: return "iq2_s";
    case gg::GgmlType::IQ3_XXS: return "iq3_xxs";
    case gg::GgmlType::IQ3_S: return "iq3_s";
    case gg::GgmlType::IQ1_S: return "iq1_s";
    case gg::GgmlType::IQ1_M: return "iq1_m";
    case gg::GgmlType::IQ4_NL: return "iq4_nl";
    case gg::GgmlType::IQ4_XS: return "iq4_xs";
    case gg::GgmlType::MXFP4: return "mxfp4";
    case gg::GgmlType::NVFP4: return "nvfp4";
    case gg::GgmlType::PTQ1_0: return "ptq1_0";
    default: throw std::invalid_argument("unsupported dense product");
    }
}

int baseline_arm(WorkShape s) {
    const auto name = alternate(s);
    if (name != "cooperative" && name != "staged") { return 0; }
    return ops::device_route_schedule("gguf_vector/" + format_name(s), s.width) == name;
}

std::string key(WorkShape s) {
    const char* prefix = s.format == WorkShape::bf16 ? "bf16_product/idle/"
                         : s.format == WorkShape::fp8 ? "fp8_vector/idle/"
                         : s.format == WorkShape::nvfp4 ? "nvfp4_vector/idle/"
                                                        : "gguf_vector/idle/";
    return prefix + format_name(s) + "/" + std::to_string(s.rows) + "x" +
           std::to_string(s.inner) + (s.fused ? "/fused/" : "/plain/") + std::to_string(s.width) +
           (s.fp32 ? "/fp32/" : "/bf16/") + std::to_string(s.stride);
}

std::size_t row_bytes(WorkShape shape) {
    if (shape.format == WorkShape::bf16) { return std::size_t(shape.inner) * 2; }
    if (shape.format == WorkShape::fp8) { return shape.inner + 2; }
    if (shape.format == WorkShape::nvfp4) { return shape.inner / 2 + shape.inner / 16; }
    const auto block = gg::block_shape(gg::GgmlType(shape.format));
    if (block.elements < 1 || shape.inner % block.elements != 0) {
        throw std::invalid_argument("incomplete vector block");
    }
    return std::size_t(shape.inner / block.elements) * block.bytes;
}

std::size_t footprint(WorkShape s) {
    return row_bytes(s) * s.rows * (s.fused ? 2 : 1);
}

// The worker owns a dedicated thread. Override only its own synthetic
// product, through the same call site that applies a cached decision.
struct TrialArm final : WorkObserver {
    int selected = 0;
    int select(WorkShape, unsigned) noexcept override { return selected; }
};

struct Demand {
    WorkShape shape{};
    std::size_t bytes = 0;
    std::atomic<std::uint64_t> calls{0};
    std::atomic<int> selected{-1};
    bool tested = false;
    bool cached = false, captured = false;
};

// Capture and time entire vector operations on private storage. No model
// pointer, allocation from the Program, or request data enters either graph.
struct Trial {
    explicit Trial(std::size_t capacity) : weights(capacity) {}
    DeviceBuffer weights, input{MiB}, activation{MiB}, output{result_bytes};
    PinnedHostBuffer staging{result_bytes};
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    DecodeGraphDefinition definition[2];
    DecodeGraphExecutable executable[2];
    TrialArm arm;
    std::size_t prepared = 0;
    double device_ms = 0;
    int submitted = 0;

    void init() {
        int low = 0, high = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, low));
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
    }

    ~Trial() {
        if (stream) { (void)wait_for_stream(stream); }
        if (begin) { (void)cudaEventDestroy(begin); }
        if (end) { (void)cudaEventDestroy(end); }
        if (stream) { (void)cudaStreamDestroy(stream); }
    }

    void reset() {
        for (auto& e : executable) { e.reset(); }
        for (auto& d : definition) { d.reset(); }
    }

    void synthetic_input() {
        // Each adjacent pair is finite as a little-endian half scale and
        // as a BF16 input. Use a fixed integer sequence outside the model RNG.
        auto* words = static_cast<std::uint16_t*>(staging.data());
        std::uint32_t x = 611;
        for (std::size_t i = 0; i < MiB / 2; ++i) {
            x = x * 1664525u + 1013904223u;
            // Either byte can be an NVFP4 or MXFP4 scale. Keep both
            // positive, finite, and valid also as PTQ1_0 trits. IQ1_M
            // reconstructs its half scale from four high nibbles.
            words[i] = std::uint16_t(0x3860u + ((x >> 16) & 0x030fu));
        }
    }

    void product(WorkShape s, int selected, bool whole, int slot) {
        arm.selected = selected;
        auto* out = static_cast<__nv_bfloat16*>(output.p) + slot * maximum * 16;
        if (s.format < 0) {
            Tensor x(input.p, DType::BF16, {s.inner, s.width});
            Tensor y(out, s.fp32 ? DType::FP32 : DType::BF16, {s.rows, s.width});
            Weight w{};
            w.qdata = weights.p;
            w.n = s.rows;
            w.k = s.inner;
            const auto count = std::size_t(w.n) * w.k;
            const auto* base = static_cast<const std::uint8_t*>(w.qdata);
            if (s.format == WorkShape::fp8) {
                w.scales = base + count;
                ops::detail::fp8_general_a16(x, w, y, stream);
            } else if (s.format == WorkShape::nvfp4) {
                w.scales = base + count / 2;
                w.weight_scale_divisor = 1.0f;
                ops::detail::nvfp4_general_a16(x, w, y, stream);
            } else {
                ops::detail::select_bf16_general_launch(s.width)(x, w, y, stream);
            }
            return;
        }
        const auto type = gg::GgmlType(s.format);
        if (whole) {
            gg::quantize_vector_activation(static_cast<const __nv_bfloat16*>(input.p),
                s.inner, s.width, nullptr, activation.p, stream,
                gg::vector_activation_transposed(type, s.width));
        }
        const int stride = s.stride ? s.stride : s.rows;
        if (s.fused) {
            gg::vector_swiglu(type, weights.p, row_bytes(s), s.rows, s.inner, activation.p,
                              s.width, out, stride, stream);
        } else {
            gg::vector_product(type, weights.p, row_bytes(s), s.rows, s.inner, activation.p,
                               s.width, {.bf16 = s.fp32 ? nullptr : out,
                                         .f32 = s.fp32 ? reinterpret_cast<float*>(out) : nullptr,
                                         .column_stride = stride}, stream);
        }
    }
};

struct Interrupted {};
struct Limit {};

} // namespace

struct IdleProfile::Impl {
    int device = 0;
    bool graphs = true;
    std::atomic<bool> armed{false};
    std::shared_ptr<IdleGate> gate = std::make_shared<IdleGate>();
    std::array<Demand, 64> demand{};
    std::atomic<unsigned> used{0};
    std::array<std::atomic<unsigned>, 128> index{};
    std::atomic_flag inserting{};
    std::shared_ptr<const ops::DeviceRouteProfile> original;
    calibration::RouteEnvironment env;
    std::string catalog;
    std::filesystem::path path;
    std::unique_ptr<Trial> buffers;
    std::jthread worker;
    std::uint64_t ticket = 0;
    int attempts = 0, interruptions = 0;
    OperatingPoint point;
    bool drifted = false;
    const char* stage = "start";
    const bool detail = std::getenv("NINFER_PROFILE_DETAIL") != nullptr;

    std::string local_key(WorkShape s, bool captured) const {
        return key(s) + (captured ? "/graph" : "/eager");
    }

    int observe(WorkShape shape, unsigned calls) noexcept {
        if (!original || shape.rows < 1 || shape.rows > maximum || shape.inner < 8 ||
            shape.inner > maximum ||
            shape.stride > maximum || (shape.stride && shape.stride < shape.rows) ||
            (shape.format < 0 &&
             (shape.fused || shape.inner % 8 || shape.stride != shape.rows)) ||
            shape.width < 1 || shape.width > 8) { return -1; }
        const bool captured = WorkObserver::capture || observing_replay;
        if (captured && !graphs) { return -1; }
        unsigned hash = unsigned(shape.rows) * 2654435761u + unsigned(shape.inner) * 40503u +
                        unsigned(shape.format * 37 + shape.width * 11 + shape.fused + shape.fp32 * 2);
        hash ^= (hash >> 16) ^ unsigned(captured) * 67u ^ unsigned(shape.stride);
        unsigned bucket = hash % index.size();
        for (unsigned slot; (slot = index[bucket].load(std::memory_order_acquire)) != 0;
             bucket = (bucket + 1) % index.size()) {
            Demand& d = demand[slot - 1];
            if (d.shape != shape || d.captured != captured) { continue; }
            if (calls && armed) { d.calls.fetch_add(calls, std::memory_order_relaxed); }
            return d.selected.load(std::memory_order_relaxed);
        }
        const unsigned n = used.load();
        if (n >= demand.size() || inserting.test_and_set()) { return -1; }
        int choice = -1;
        try {
            const auto bytes = footprint(shape);
            if (used == n && !index[bucket] && bytes <= kMaxIdleMatrix) {
                auto& d = demand[n];
                d.shape = shape;
                d.bytes = bytes;
                d.captured = captured;
                const auto it = original->routes.find(local_key(shape, d.captured));
                if (!drifted && it != original->routes.end() && it->second.size() == 1 &&
                    it->second[0].last == 1) {
                    const auto& value = it->second[0].schedule;
                    if (value.empty() || value == alternate(shape)) {
                        choice = value.empty() ? 0 : 1;
                        d.cached = true;
                    }
                }
                d.selected = choice;
                if (calls && armed) { d.calls = calls; }
                index[bucket].store(n + 1, std::memory_order_release);
                used.store(n + 1);
            }
        } catch (...) {}
        inserting.clear();
        return choice;
    }

    Demand* next() noexcept {
        Demand* best = nullptr;
        double priority = 0;
        for (unsigned i = 0, n = used.load(); i < n; ++i) {
            auto& d = demand[i];
            const auto calls = d.calls.load();
            if (calls < 4 || d.tested || d.bytes > buffers->weights.bytes ||
                (d.cached && !drifted)) { continue; }
            const double cost = double(d.shape.inner) * d.shape.rows * (d.shape.fused ? 2 : 1);
            const double benefit = cost * calls * (d.shape.width + 2);
            if (benefit > priority) { best = &d; priority = benefit; }
        }
        return best;
    }

    bool quiet() const noexcept {
        return gate->open(ticket) && engines[device].load() == 1;
    }

    void check(const char* step) {
        stage = step;
        if (!quiet()) { throw Interrupted{}; }
        if (buffers->device_ms >= 50 || buffers->submitted >= 2048) { throw Limit{}; }
    }

    void wait() {
        auto& t = *buffers;
        ++t.submitted;
        CUDA_CHECK(wait_for_stream(t.stream));
        if (!quiet()) { throw Interrupted{}; }
    }

    void prepare(WorkShape s) {
        auto& t = *buffers;
        t.synthetic_input();
        for (; t.prepared < footprint(s); t.prepared += MiB) {
            check("weights");
            CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(t.weights.p) + t.prepared,
                                       t.staging.data(), MiB, cudaMemcpyHostToDevice, t.stream));
            wait();
        }
        check("activation");
        CUDA_CHECK(cudaMemcpyAsync(t.input.p, t.staging.data(), 2ULL * s.inner * s.width,
                                   cudaMemcpyHostToDevice, t.stream));
        wait();
        if (s.format < 0) { return; }
        check("quantize");
        gg::quantize_vector_activation(static_cast<const __nv_bfloat16*>(t.input.p), s.inner,
            s.width, nullptr, t.activation.p, t.stream,
            gg::vector_activation_transposed(gg::GgmlType(s.format), s.width));
        wait();
    }

    void build(WorkShape s, int baseline, bool whole) {
        auto& t = *buffers;
        for (int i = 0; i < 2; ++i) {
            check("capture");
            t.definition[i].capture(t.stream, [&] { t.product(s, baseline ^ i, whole, i); });
            check(t.executable[i].ready() ? "update" : "instantiate");
            if (t.executable[i].ready()) { t.executable[i].update(t.definition[i]); }
            else { t.executable[i].instantiate(t.definition[i]); }
            check("upload");
            t.executable[i].upload(t.stream);
            wait();
        }
    }

    double sample(WorkShape s, int baseline, bool whole, bool captured, int i) {
        auto& t = *buffers;
        check(whole ? "pipeline" : "product");
        CUDA_CHECK(cudaEventRecord(t.begin, t.stream));
        if (captured) { t.executable[i].launch(t.stream); }
        else { t.product(s, baseline ^ i, whole, i); }
        CUDA_CHECK(cudaEventRecord(t.end, t.stream));
        wait();
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t.begin, t.end));
        t.device_ms += ms;
        if (ms > 0.5 || !(ms > 0)) { throw Limit{}; }
        return ms * 1000;
    }

    bool equal(WorkShape s) {
        auto& t = *buffers;
        const int stride = s.stride ? s.stride : s.rows;
        const auto pitch = std::size_t(stride) * (s.fp32 ? 4 : 2);
        const auto width = std::size_t(s.rows) * (s.fp32 ? 4 : 2);
        const std::size_t bytes = width * s.width;
        auto* host = static_cast<unsigned char*>(t.staging.data());
        for (int i = 0; i < 2; ++i) {
            check("compare");
            CUDA_CHECK(cudaMemcpy2DAsync(host + i * bytes, width,
                static_cast<unsigned char*>(t.output.p) + i * maximum * 32,
                pitch, width, s.width, cudaMemcpyDeviceToHost, t.stream));
            wait();
        }
        if (std::memcmp(host, host + bytes, bytes)) { return false; }
        bool nonzero = false;
        for (std::size_t i = 0; i < bytes; i += s.fp32 ? 4 : 2) {
            std::uint16_t high;
            std::memcpy(&high, host + i + (s.fp32 ? 2 : 0), sizeof(high));
            if ((high & 0x7f80) == 0x7f80) { return false; }
            nonzero |= (high & 0x7fff) != 0;
        }
        return nonzero;
    }

    GpuReading reading() const {
        for (const auto& r : read_gpu_telemetry()) {
            if (r.device == device) { return r; }
        }
        return {};
    }

    bool compatible_power() const {
        if (!on_mains()) { return false; }
        const auto r = reading();
        return r.configured_limit_watts && r.temperature_celsius && !r.thermal_slowdown() &&
               *r.temperature_celsius < 84 &&
               OperatingPoint::close(r.configured_limit_watts.value_or(0), point.power, 0.05);
    }

    struct Progress {
        Demand* target = nullptr;
        int baseline = 0;
        bool whole = false;
        IdleComparison comparison;
    };

    void measure(Progress& p) {
        auto& t = *buffers;
        auto& d = *p.target;
        const auto shape = d.shape;
        prepare(shape);
        for (;;) {
            if (d.captured) { build(shape, p.baseline, p.whole); }
            // After a pause rewarm both arms and discard the interrupted
            // block. Only complete pairs can span two idle periods.
            for (int i = 0; i < 8; ++i) { sample(shape, p.baseline, p.whole, d.captured, i % 2); }
            if (!equal(shape)) {
                std::fprintf(stderr, "idle profile: output check failed for %s\n", key(shape).c_str());
                return;
            }
            auto& score = p.comparison;
            while (score.count < IdleComparison::blocks) {
                const int b = score.count % 2;
                double x[4];
                for (int i : {0, 1, 2, 3}) {
                    x[i] = sample(shape, p.baseline, p.whole, d.captured, b ^ (i == 1 || i == 2));
                }
                if (!quiet()) { throw Interrupted{}; }
                if (b) { score.add(x[1], x[0], x[3], x[2]); }
                else { score.add(x[0], x[1], x[2], x[3]); }
            }
            if (detail) {
                auto sorted = score.gains;
                std::sort(sorted.begin(), sorted.end());
                std::fprintf(stderr, "idle profile: %s %s calls=%llu median=%+.2f%% %s\n",
                             local_key(shape, d.captured).c_str(), p.whole ? "pipeline" : "product",
                             static_cast<unsigned long long>(d.calls.load()), sorted[score.blocks / 2] * 100,
                             score.wins(p.whole) ? "passed" : "kept baseline");
            }
            if (!score.wins(p.whole)) { return; }
            if (p.whole) { break; }
            p.whole = true;
            score = {};
        }
        check("qualify");
        if (!compatible_power()) { return; }
        check("publish");
        const int chosen = 1 - p.baseline;
        // Already instantiated graphs keep their original definitions.
        // The worker observes a complete, single decision on a later
        // eager launch or a natural recapture. No address is patched.
        d.selected = chosen;
        if (drifted || !env.power_limit || !quiet()) { return; }
        ops::DeviceRouteProfile profile;
        profile.hardware_class = original->hardware_class;
        profile.multiprocessors = original->multiprocessors;
        profile.memory_bus_bits = original->memory_bus_bits;
        profile.origin = "idle";
        profile.routes[local_key(shape, d.captured)] = {{1, chosen ? std::string(alternate(shape)) : ""}};
        const auto entry = calibrated_device_profile_entry(std::move(profile), catalog, env);
        if (!quiet()) { return; }
        upsert_device_route_profile_atomic(path, entry, env);
    }

    void run(std::stop_token stop) {
        auto& t = *buffers;
        Progress p;
        auto since = Clock::now();
        auto poll = since;
        point.power = env.power_limit;
        bool retired = false;
        std::condition_variable_any wake;
        std::mutex mutex;
        std::unique_lock lock(mutex);
        while (!gate->stopped) {
            if (retired) {
                // Keep watching for drift only if a decision can still be used.
                bool live = false;
                for (unsigned i = 0, n = used.load(); i < n; ++i) {
                    if (demand[i].selected >= 0) { live = true; break; }
                }
                if (!live && (drifted || std::ranges::none_of(original->routes, [](const auto& route) {
                        return route.first.find("/idle/") != std::string::npos;
                    }))) { break; }
                wake.wait_for(lock, stop, 2s, [] { return false; });
            } else if (!used.load(std::memory_order_relaxed)) {
                wake.wait_for(lock, stop, 200ms, [] { return false; });
            } else {
                std::this_thread::sleep_for(20ms);
            }
            if (gate->stopped) { break; }
            auto now = Clock::now();
            if (now >= poll && used.load()) {
                poll = now + 2s;
                const auto r = reading();
                const bool loaded = !gate->parked && r.utilization_percent.value_or(0) >= 50;
                if (r.thermal_slowdown() || !r.temperature_celsius || *r.temperature_celsius >= 84 ||
                    !r.configured_limit_watts) {
                    since = now;
                    continue;
                }
                if (point.observe(r.configured_limit_watts.value_or(0), r.sm_clock_mhz.value_or(0),
                                  r.memory_clock_mhz.value_or(0), loaded)) {
                    // The initial rate vector no longer describes this point.
                    // Remeasure locally. A fresh Engine can stamp the new point.
                    // A concurrent first encounter must not import an old
                    // cached decision after this reset. Only the worker waits.
                    while (inserting.test_and_set()) { std::this_thread::yield(); }
                    drifted = true;
                    for (unsigned i = 0, n = used.load(); i < n; ++i) {
                        demand[i].selected = -1;
                        demand[i].tested = false;
                    }
                    inserting.clear();
                    p = {};
                    since = now;
                }
            }
            if (retired) { continue; }
            if ((!p.target && attempts >= 12) || interruptions >= 48) {
                retired = true;
                armed = false;
                continue;
            }
            if (!quiet()) {
                since = now;
                ticket = gate->epoch.load();
                continue;
            }
            if (now - since < 1500ms) { continue; }
            if (!p.target) {
                auto* d = next();
                if (!d) { continue; }
                p.target = d;
                p.baseline = baseline_arm(d->shape);
                ++attempts;
            }
            try {
                check("resume");
                if (!compatible_power()) { since = now; p = {}; --attempts; continue; }
                measure(p);
                p.target->tested = true;
                p = {};
                t.reset();
                since = now;
            } catch (const Interrupted&) {
                ++interruptions;
                if (detail) {
                    std::fprintf(stderr, "idle profile: interrupted at %s, retained %d blocks\n",
                                 stage, p.comparison.count);
                }
                since = Clock::now();
            } catch (const Limit&) {
                retired = true;
                armed = false;
            }
        }
        if (!detail) { return; }
        std::uint64_t calls = 0;
        for (unsigned i = 0; i < used.load(); ++i) { calls += demand[i].calls.load(); }
        std::fprintf(stderr, "idle profile: observed %u shapes, %llu calls, %u registered engines, "
                     "%u admissions, %llu epochs\n", used.load(),
                     static_cast<unsigned long long>(calls), engines[device].load(),
                     gate->ingress.load(), static_cast<unsigned long long>(gate->epoch.load()));
        std::fprintf(stderr, "idle profile: %d shapes, %d interruptions, %d units, %.3f ms measured\n",
                     attempts, interruptions, t.submitted, t.device_ms);
    }
};

IdleProfile::IdleProfile() = default;

IdleProfile::~IdleProfile() {
    stop();
    if (impl_ && impl_->worker.joinable()) { impl_->worker.join(); }
    impl_.reset();
    for (unsigned i = 0; i < engines.size(); ++i) {
        if (registered_ & (std::uint64_t{1} << i)) { --engines[i]; }
    }
}

void IdleProfile::enable(std::span<const int> devices, bool requested, bool graphs) noexcept {
    for (const int id : devices) {
        if (id < 0 || std::size_t(id) >= engines.size()) { continue; }
        const auto bit = std::uint64_t{1} << id;
        if (!(registered_ & bit)) { ++engines[id]; registered_ |= bit; }
    }
    if (!requested || devices.size() != 1 || !registered_ || engines[devices.front()] != 1 ||
        std::getenv("NINFER_LINEAR_ROUTES") || std::getenv("NINFER_DIAGNOSTIC_ROUTES")) { return; }
    try {
        if (!on_mains()) { return; }
        impl_ = std::make_unique<Impl>();
        impl_->device = devices.front();
        // On Blackwell even losing trial graphs slowed later model replays.
        // Leave those captures on startup routes. Direct calls, including
        // graph fallbacks, can still qualify through the eager path.
        impl_->graphs = graphs && !ops::current_device_blackwell();
    } catch (...) {}
}

void IdleProfile::configure(const calibration::RouteEnvironment& env,
                            const std::filesystem::path& path, bool stable) noexcept {
    if (!impl_ || !stable || !calibration::usable_probe(env.rates)) { return; }
    try {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, impl_->device));
        impl_->catalog = calibration::calibration_route_catalog_digest(
            ops::device_tier(impl_->device), 10 * p.major + p.minor);
        impl_->env = env;
        impl_->path = path;
        impl_->original = ops::installed_device_route_profile();
    } catch (...) { impl_->original.reset(); }
}

void IdleProfile::start() noexcept {
    if (!impl_ || !impl_->original) { return; }
    try {
        auto& i = *impl_;
        DeviceBinding binding(i.device);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        if (free < 1024 * MiB || engines[i.device] != 1) {
            std::fprintf(stderr, "idle profile: GPU shared or less than 1 GiB free after load, "
                                 "keeping existing routes\n");
            return;
        }
        const auto capacity = idle_matrix_capacity(free, i.env.rates.d2d);
        if (!capacity) { return; }
        i.buffers = std::make_unique<Trial>(capacity);
        i.buffers->init();
        i.armed = true;
        i.worker = std::jthread([&i, profiles = ops::DeviceRouteScope::capture()](std::stop_token stop) {
            try {
                DeviceBinding device(i.device);
                ops::DeviceRouteScope routes(profiles);
                WorkScope scope(&i.buffers->arm);
                ops::bind_kernel_work_observer(&i.buffers->arm);
                i.run(stop);
                ops::bind_kernel_work_observer(nullptr);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "idle profile stopped: %s\n", e.what());
            } catch (...) {}
            i.armed = false;
        });
    } catch (const std::exception& e) {
        impl_->armed = false;
        impl_->buffers.reset();
        std::fprintf(stderr, "idle profile unavailable: %s\n", e.what());
    }
}

const std::atomic<bool>* IdleProfile::collecting() const noexcept {
    static const std::atomic<bool> disabled{false};
    return impl_ && impl_->graphs ? &impl_->armed : &disabled;
}

std::shared_ptr<RequestActivity> IdleProfile::begin_ingress() const {
    if (!impl_ || !impl_->armed) { return {}; }
    return std::make_shared<RequestActivity>(impl_->gate);
}

void IdleProfile::stop() noexcept {
    if (impl_) {
        impl_->gate->stopped = true;
        impl_->worker.request_stop();
    }
}

int IdleProfile::select(WorkShape s, unsigned calls) noexcept {
    // A separate kernel DLL cannot see the Runtime's TLS capture. Its
    // callback carries one eager call. Count it only on an actual replay.
    if (calls && WorkObserver::capture) {
        WorkObserver::capture->add(s);
        calls = 0;
    }
    return impl_ ? impl_->observe(s, calls) : -1;
}

void IdleProfile::park(bool ready) noexcept {
    if (impl_) { impl_->gate->park(ready); }
}

IdleProfile::Admission::Admission(IdleProfile& value) noexcept : owner(value) {
    if (owner.impl_) { owner.impl_->gate->enter(); }
}

IdleProfile::Admission::~Admission() {
    if (owner.impl_) { owner.impl_->gate->leave(); }
}

} // namespace ninfer::runtime
