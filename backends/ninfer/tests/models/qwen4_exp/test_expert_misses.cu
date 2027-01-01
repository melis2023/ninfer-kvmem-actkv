// The expert-miss service (qwen4_exp ExpertMisses) serves a call whose request the device posts
// after the call's keep-alive has lapsed and the service has gone to sleep: eagerly, the host
// waiting for the call (a prompt span's narrow chunk behind the span's attention and wide calls),
// and replayed from a CUDA graph, only the device waiting. Without and with a CPU share. Every call
// routes one token to ten uncached Q8_0 experts at Flash-Next's shapes (eight at Qwen4-35B-A3B's,
// which a shorter pass also covers); the service stages them (or
// the CPU computes its share) and releases the call, which must return within seconds. On Linux an
// idle service and its CPU workers sleep: the process then uses almost no CPU time.
//
// A wide call (more than kNarrowMissTokens tokens) brings the missing experts the GPU runs into
// device memory in rounds that alternate between the staging's halves, with zeros after each down.
// With a CPU share, the CPU takes its share of the missing experts with at most
// ops::kGgufMoeVectorPairs pairs (the vector products' experts, which its products reproduce) and
// none of the others (the matrix kernel's): a call whose experts all have more takes no CPU share.
// A narrow call after it is served as before. Disk experts take the same wide call (and the narrow
// one), read from a file whose first expert starts inside a 4 KiB block of the second 1 MiB stripe:
// through host staging, striped over a drive mirror, and by the direct path's host window, which
// runs every step of direct reads but the kernel modules' DMA; each staged projection must hold
// its expert's bytes. With a third of the experts pinned as well, the CPU's share of a wide call is
// of those alone.
//
// Beside an expert cache the misses of both places enter free slots, whose entries then name their
// bytes; an expert in the file has a null entry while no slot holds it. A failed read surfaces at
// the next call and leaves its experts out of the cache.
//
// Beside the disk stream's one pool of two layers, the second one's downs half as long: a call's
// misses enter the free slots and then those of the other layer's experts, whose entries the
// admission sets to null, every entry naming its expert's bytes with zeros after a down (the
// shorter downs too, in slots a longer one held), and every slot holding one expert. A failed read
// surfaces, and after the stream's next publish() no entry names a slot whose bytes the request
// did not copy.
//
// Narrow calls copy with the copy engine and with the copy kernel (MissOptions::copy_kernel); the
// narrow call after a wide one stages experts whose host bytes start 1, 4 and 0 bytes past a
// 16-byte boundary, and each staged projection must hold its expert's bytes. A replayed call's
// graph copies to the host after the call's wait, as a decode graph does: where a device's copies
// queue behind one another (WDDM), a copy-engine service would wait behind that copy, so there
// only the copy kernel runs. NINFER_MISS_COPY_KERNEL=0|1 runs only the copy it names. A service
// whose calls read weights ahead (MissOptions::read_ahead) copies calls of up to
// kReadAheadMissTokens tokens with the copy kernel and wider narrow calls with the copy engine:
// calls of both kinds follow one another on one service, eager and replayed.

#include "expert_map_file.h"
#include "models/qwen4_exp/expert_demand.h"
#include "models/qwen4_exp/expert_misses.h"
#include "models/qwen4_exp/expert_stream.h"

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_poll.cuh"
#include "core/host_pages.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/tensor.h"

#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#    include <sys/resource.h>
#endif

namespace {

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

// The expert geometry under test (use_geometry): Qwen3.8-Flash-Next's or Qwen4-35B-A3B's.
int kHidden = 2560, kWidth = 640, kTop = 10;
constexpr int kExperts = 16;
// The device stays busy this long before a call posts its request: past the call's keep-alive.
constexpr auto kLate = kMissKeepAlive + 300ms;
// A call that has not returned by then has lost its request.
constexpr auto kHang = 20s;

int failures = 0;

void expect(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

// Holds the device for `nanoseconds` of its global timer.
__global__ void busy_kernel(unsigned long long nanoseconds) {
    unsigned long long start = 0, now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        ninfer::core::device_poll_pause(100000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < nanoseconds);
}

void busy(cudaStream_t stream) {
    busy_kernel<<<1, 1, 0, stream>>>(
        static_cast<unsigned long long>(std::chrono::nanoseconds(kLate).count()));
    CUDA_CHECK(cudaGetLastError());
}

// Ends the process when a step does not finish in time: a lost request waits forever, on the host
// or on the device.
class Watchdog {
public:
    explicit Watchdog(std::string step) : step_(std::move(step)), thread_([this] { watch(); }) {}
    ~Watchdog() {
        {
            std::lock_guard lock(mutex_);
            done_ = true;
        }
        done_changed_.notify_all();
        thread_.join();
    }
    Watchdog(const Watchdog&)            = delete;
    Watchdog& operator=(const Watchdog&) = delete;

private:
    void watch() {
        std::unique_lock lock(mutex_);
        if (!done_changed_.wait_for(lock, kHang, [this] { return done_; })) {
            std::cerr << "FAIL: " << step_ << " did not return within " << kHang.count()
                      << " s: the service lost the request\n";
            std::_Exit(1);
        }
    }

    std::string step_;
    std::mutex mutex_;
    std::condition_variable done_changed_;
    bool done_ = false;
    std::thread thread_; // last: the members it reads exist before it starts
};

// One layer of 16 Q8_0 experts at Flash-Next's shapes. Every byte is zero, so the CPU's products
// are zero; every expert shares one matrix per projection. The gate table names no cached storage,
// so all routed experts are missing.
struct Fixture {
    std::array<std::unique_ptr<PinnedHostBuffer>, 3> matrices;
    std::array<std::unique_ptr<HostPages>, 3> registered_matrices;
    DeviceBuffer gate_table, ids, input;
    std::unique_ptr<ExpertMisses> misses;

    Fixture(DeviceContext& device, double cpu_share, std::optional<bool> copy_kernel,
            bool registered = false, bool read_ahead = false, std::vector<float> middle_signs = {}) {
        MissLayer layer;
        layer.middle_signs = std::move(middle_signs);
        layer.rank    = 0;
        layer.experts = kExperts;
        layer.top     = kTop;
        const std::array<int, 3> rows = {kWidth, kWidth, kHidden}, ks = {kHidden, kHidden, kWidth};
        for (std::size_t p = 0; p < 3; ++p) {
            auto& projection        = layer.projections[p];
            projection.format       = QType::GGUF_Q8_0; // 34 bytes a block of 32 values
            projection.row_bytes    = std::int64_t(ks[p] / 32) * 34;
            projection.rows         = rows[p];
            projection.k            = ks[p];
            projection.expert_bytes = projection.row_bytes * rows[p];
            if (registered) {
                registered_matrices[p] = std::make_unique<HostPages>(std::size_t(projection.expert_bytes));
                std::memset(registered_matrices[p]->data(), 0, registered_matrices[p]->size());
                registered_matrices[p]->pin(true);
                projection.host.assign(kExperts, registered_matrices[p]->data());
                void* alias = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&alias, registered_matrices[p]->data(), 0));
                projection.device.assign(kExperts, alias);
            } else {
                matrices[p] = std::make_unique<PinnedHostBuffer>(std::size_t(projection.expert_bytes));
                std::memset(matrices[p]->data(), 0, matrices[p]->size());
                projection.host.assign(kExperts, matrices[p]->data());
            }
        }
        gate_table = DeviceBuffer(kExperts * sizeof(void*));
        gate_table.fill(0);
        layer.gate_table = static_cast<const void* const*>(gate_table.p);
        // Every token of a call routes experts 0..kTop - 1.
        std::vector<std::int32_t> routed(std::size_t(kTop) * kNarrowMissTokens, 0);
        for (std::size_t i = 0; i < routed.size(); ++i) { routed[i] = std::int32_t(i % kTop); }
        ids = DeviceBuffer(routed.size() * 4);
        ids.copy_from_host(routed.data(), routed.size() * 4);
        input = DeviceBuffer(std::size_t(kHidden) * 2 * kNarrowMissTokens);
        input.fill(0);
        MissOptions options;
        options.cpu_share   = cpu_share;
        options.cpu_threads = 2;
        options.copy_kernel = copy_kernel;
        options.read_ahead  = read_ahead;
        std::vector<MissLayer> layers;
        layers.push_back(std::move(layer));
        misses = std::make_unique<ExpertMisses>(device, std::move(layers),
                                                std::vector<std::filesystem::path>{}, options,
                                                nullptr);
    }

    ExpertMisses::Call begin(cudaStream_t stream, int tokens = 1) {
        const Tensor routed(ids.p, DType::I32, {kTop, tokens});
        const Tensor m(input.p, DType::BF16, {kHidden, tokens});
        return misses->begin(0, routed, m, tokens, ops::GgufMoeWeights{}, stream);
    }
};

// What the service did for the last call: the second stage's missing pairs (the GPU's share) and
// the count of CPU products.
void check_served(const Fixture& f, const ExpertMisses::Call& call, const MissStats& before,
                  bool cpu, const std::string& label, int tokens = 1) {
    const MissStats after = f.misses->stats();
    const auto computed   = after.computed - before.computed;
    const auto staged     = after.staged + after.mapped - before.staged - before.mapped;
    expect(after.requests == before.requests + 1, label + ": the request was served");
    expect(computed == (cpu ? std::uint64_t(kTop / 2) : 0U), label + ": the CPU computed its share");
    expect(computed + staged == std::uint64_t(kTop), label + ": every missing expert was served");
    std::vector<std::int32_t> missing(std::size_t(kTop) * std::size_t(tokens), 0);
    CUDA_CHECK(cudaMemcpy(missing.data(), call.missing_ids.data, missing.size() * 4,
                          cudaMemcpyDeviceToHost));
    std::uint64_t on_gpu = 0;
    for (std::size_t p = 0; p < missing.size(); ++p) {
        const std::int32_t id = missing[p];
        expect(id == -1 || id == std::int32_t(p % kTop), label + ": a missing pair keeps its expert");
        on_gpu += id != -1;
    }
    expect(on_gpu == staged * std::uint64_t(tokens), label + ": the second stage takes the GPU's share");
    expect(*call.count == std::int32_t(computed) * tokens,
           label + ": one CPU product a computed pair");
    f.misses->raise_failure();
}

// The host waits for the call, whose request the device posts after the keep-alive begin() armed.
void eager_late(Fixture& f, cudaStream_t stream, bool cpu, const std::string& label,
                int tokens = 1) {
    const MissStats before = f.misses->stats();
    busy(stream);
    const auto started = Clock::now();
    const auto call    = f.begin(stream, tokens);
    {
        Watchdog guard(label + ": an eager await");
        f.misses->await(0, stream);
    }
    const auto waited = Clock::now() - started;
    expect(waited > kMissKeepAlive, label + ": the request came after the keep-alive");
    expect(waited < kLate + 1s, label + ": the service took the request at once");
    check_served(f, call, before, cpu, label, tokens);
}

// Only the device waits: a replayed graph posts the request after the keep-alive its launch armed.
void replay_late(Fixture& f, cudaStream_t stream, bool cpu, const std::string& label,
                 int tokens = 1) {
    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t exec  = nullptr;
    PinnedHostBuffer landed(sizeof(std::int32_t));
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    busy(stream);
    const auto call = f.begin(stream, tokens);
    f.misses->await(0, stream);
    // A copy queued after the wait, as a decode graph's head and draft copies are.
    CUDA_CHECK(cudaMemcpyAsync(landed.data(), call.missing_ids.data, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    const MissStats before = f.misses->stats();
    // As a pass does before it launches its graphs.
    f.misses->keep_alive();
    const auto started = Clock::now();
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    {
        Watchdog guard(label + ": a replayed wait");
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const auto waited = Clock::now() - started;
    expect(waited > kMissKeepAlive, label + ": the request came after the keep-alive");
    expect(waited < kLate + 1s, label + ": the sleeping service found the request");
    check_served(f, call, before, cpu, label, tokens);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

// Where a fixture's experts are: in pinned host memory, or in a file (disk), read through host
// staging or the direct path's host window, with or without a drive mirror.
// The CPU's products of rotated experts (MissLayer::middle_signs) against FP64: down reads H D middle,
// where begin() is given the input the gate and up read. Every expert holds the same matrices.
void rotated_products(DeviceContext& device, cudaStream_t stream) {
    const std::string label = "rotated experts on the CPU";
    std::mt19937 random(5);
    std::vector<float> signs(static_cast<std::size_t>(kWidth));
    for (float& sign : signs) { sign = (random() & 1U) != 0 ? 1.0F : -1.0F; }
    Fixture f(device, 0.5, true, false, false, signs);
    const std::array<int, 3> rows = {kWidth, kWidth, kHidden}, ks = {kHidden, kHidden, kWidth};
    std::array<std::vector<double>, 3> weights;
    for (std::size_t p = 0; p < 3; ++p) {
        auto* block = static_cast<unsigned char*>(f.matrices[p]->data());
        weights[p].reserve(std::size_t(rows[p]) * ks[p]);
        for (int b = 0; b < rows[p] * (ks[p] / 32); ++b, block += 34) {
            const std::uint16_t scale = 0x1400; // 2^-10 in FP16
            std::memcpy(block, &scale, 2);
            for (int i = 0; i < 32; ++i) {
                const int code = int(random() % 201) - 100;
                block[2 + i]   = static_cast<unsigned char>(code & 255);
                weights[p].push_back(code / 1024.0);
            }
        }
    }
    std::vector<double> x;
    std::vector<std::uint16_t> words;
    for (int i = 0; i < kHidden; ++i) {
        const float value = float(int(random() % 255) - 127) / 64.0F; // exact in BF16
        x.push_back(value);
        words.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16));
    }
    f.input.copy_from_host(words.data(), words.size() * 2);
    const auto product = [&](std::size_t p, const std::vector<double>& in) {
        std::vector<double> out(std::size_t(rows[p]), 0.0);
        for (std::size_t r = 0; r < out.size(); ++r) {
            for (std::size_t c = 0; c < in.size(); ++c) { out[r] += weights[p][r * in.size() + c] * in[c]; }
        }
        return out;
    };
    const auto gate = product(0, x), up = product(1, x);
    std::vector<double> turned(gate.size(), 0.0);
    for (std::size_t i = 0; i < turned.size(); ++i) {
        for (std::size_t j = i / 128 * 128; j < i / 128 * 128 + 128; ++j) {
            const double middle = gate[j] / (1.0 + std::exp(-gate[j])) * up[j] * signs[j];
            turned[i] += (std::popcount(i & j & 127U) % 2 != 0 ? -middle : middle) / std::sqrt(128.0);
        }
    }
    const auto expected = product(2, turned);
    const auto call     = f.begin(stream);
    {
        Watchdog guard(label);
        f.misses->await(0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    expect(*call.count == kTop / 2, label + ": the CPU computed its share");
    for (std::int32_t i = 0; i < *call.count; ++i) {
        double error = 0.0, norm = 0.0;
        for (std::size_t r = 0; r < expected.size(); ++r) {
            const double d = call.products[std::size_t(i) * expected.size() + r] - expected[r];
            error += d * d;
            norm += expected[r] * expected[r];
        }
        // Q8 activations: under 1% of the sum's norm; the product of the unrotated middle: 141%.
        expect(std::sqrt(error / norm) < 0.03, label + ": relative error " +
                                                   std::to_string(std::sqrt(error / norm)));
    }
    f.misses->raise_failure();
}

struct DiskMode {
    bool disk   = false;
    bool mirror = false;
    bool direct = false;
    bool pinned = false; // every third expert is in pinned memory too

    [[nodiscard]] bool held(int e) const { return !disk || (pinned && e % 3 == 0); }
};

// One layer of 16 Q8_0 experts at Flash-Next's shapes, each its own bytes (every byte of expert
// e's projection k is 1 + 3e + k), behind a staging of two experts a half: a wide call of 16
// tokens routes all 16, none cached. Uniform: token j to experts j..j + 9 mod 16, ten pairs each.
// Mixed: every token to experts 0..5 (16 pairs each) and four of experts 6..15 in turn (six or
// seven pairs each). At Qwen4-35B-A3B's eight routes, 32 tokens: 16 pairs each, or 32 for
// experts 0..5 and two of experts 6..15 in turn (six or seven pairs each).
struct WideFixture {
    // Every expert of a plain call routes more pairs than the vector kernel takes: 16 tokens of
    // ten routes, 32 of eight.
    static inline int kTokens = 16;
    // T3_2 experts at Qwen4-35B-A3B's shapes, every other one's down in the longer P5_1 rows.
    static inline bool kTernary = false;
    static constexpr int kHot   = 6; // mixed: the experts every token routes
    [[nodiscard]] static std::int32_t route(bool mixed, int token, int slot) {
        if (!mixed) { return (token + slot) % kExperts; }
        return slot < kHot ? slot : kHot + (token * (kTop - kHot) + slot - kHot) % (kExperts - kHot);
    }
    std::vector<std::unique_ptr<PinnedHostBuffer>> matrices; // [expert][projection]
    // Disk experts: the file, the mirror directory and each projection's locations.
    std::vector<std::filesystem::path> paths;
    std::filesystem::path mirror;
    std::array<std::vector<ExpertLocation>, 3> locations;
    DeviceBuffer gate_table, ids, input;
    // With `slots`: an expert cache that admits the misses, its tables and its map.
    std::filesystem::path map_path;
    std::unique_ptr<ExpertMaps> maps;
    std::array<DeviceBuffer, 3> tables;
    std::unique_ptr<ExpertFiles> files;
    std::unique_ptr<ExpertCache> cache;
    std::unique_ptr<ExpertMisses> misses;
    std::array<std::int64_t, 3> bytes{};
    std::array<P51Experts, 3> p51;

    [[nodiscard]] std::int64_t bytes_of(int e, int p) const {
        return p51[std::size_t(p)].bytes_of(std::size_t(e), bytes[std::size_t(p)]);
    }

    // Host experts: expert e's bytes start this far past a 16-byte boundary.
    [[nodiscard]] static std::size_t skew(int e) {
        constexpr std::array<std::size_t, 3> kSkews = {1, 4, 0};
        const std::size_t at                        = kSkews[std::size_t(e) % kSkews.size()];
        return kTernary ? at & ~std::size_t{3} : at; // entries with marks have even addresses
    }

    WideFixture(DeviceContext& device, double cpu_share, bool mixed, const DiskMode& disk,
                std::optional<bool> copy_kernel, std::uint64_t slots = 0) {
        MissLayer layer;
        layer.rank    = 0;
        layer.experts = kExperts;
        layer.top     = kTop;
        const std::array<int, 3> rows = {kWidth, kWidth, kHidden}, ks = {kHidden, kHidden, kWidth};
        for (std::size_t p = 0; p < 3; ++p) {
            auto& projection        = layer.projections[p];
            projection.format       = kTernary ? QType::GGUF_T3_2 : QType::GGUF_Q8_0;
            projection.row_bytes =
                kTernary ? std::int64_t(ks[p] / 512) * 108 : std::int64_t(ks[p] / 32) * 34;
            projection.rows         = rows[p];
            projection.k            = ks[p];
            projection.expert_bytes = projection.row_bytes * rows[p];
            bytes[p]                = projection.expert_bytes;
        }
        if (kTernary) {
            p51[2].bytes = std::int64_t(kWidth / 128) * 40 * kHidden;
            for (int e = 0; e < kExperts; ++e) { p51[2].mask.push_back(e % 2); }
            layer.projections[2].p51 = p51[2];
        }
        if (disk.disk) {
            write_experts(layer, disk);
        } else {
            for (int e = 0; e < kExperts; ++e) {
                for (std::size_t p = 0; p < 3; ++p) {
                    layer.projections[p].host.push_back(pinned_bytes(e, int(p)));
                }
            }
        }
        gate_table = DeviceBuffer(kExperts * sizeof(void*));
        gate_table.fill(0);
        layer.gate_table = static_cast<const void* const*>(gate_table.p);
        if (slots != 0) { add_cache(device, layer, slots); }
        std::vector<std::int32_t> routed(std::size_t(kTop) * kTokens);
        for (int j = 0; j < kTokens; ++j) {
            for (int i = 0; i < kTop; ++i) { routed[std::size_t(j * kTop + i)] = route(mixed, j, i); }
        }
        ids = DeviceBuffer(routed.size() * 4);
        ids.copy_from_host(routed.data(), routed.size() * 4);
        input = DeviceBuffer(std::size_t(kHidden) * 2 * kTokens);
        input.fill(0);
        MissOptions options;
        options.token_capacity = kTokens;
        options.cpu_share      = cpu_share;
        options.cpu_threads    = 2;
        options.staging_bytes  = 0; // the least: two of the largest experts a half
        if (disk.mirror) { options.disk.mirror = mirror; }
        options.disk.direct      = disk.direct ? ExpertDirect::On : ExpertDirect::Off;
        options.disk.host_window = disk.direct;
        options.copy_kernel      = copy_kernel;
        options.map              = maps.get();
        std::vector<MissLayer> layers;
        layers.push_back(std::move(layer));
        misses =
            std::make_unique<ExpertMisses>(device, std::move(layers), paths, options, cache.get());
    }

    // Pinned memory with the bytes of expert e's projection p.
    const unsigned char* pinned_bytes(int e, int p) {
        auto matrix = std::make_unique<PinnedHostBuffer>(std::size_t(bytes_of(e, p)) + 16);
        std::memset(matrix->data(), 0, matrix->size());
        auto* at = static_cast<unsigned char*>(matrix->data()) + skew(e);
        std::memset(at, 1 + 3 * e + p, std::size_t(bytes_of(e, p)));
        matrices.push_back(std::move(matrix));
        return at;
    }

    void add_cache(DeviceContext& device, MissLayer& layer, std::uint64_t slots) {
        std::array<ExpertBank, 3> banks;
        std::uint64_t slot_bytes = 256; // zeros after a down
        for (std::size_t p = 0; p < 3; ++p) {
            std::vector<const void*> host, entries;
            for (const auto& location : locations[p]) {
                entries.push_back(p51[p].entry(location.pinned, host.size()));
                host.push_back(location.pinned);
            }
            tables[p] = DeviceBuffer(kExperts * sizeof(void*));
            tables[p].copy_from_host(entries.data(), entries.size() * sizeof(void*));
            banks[p] = {.expert_bytes = bytes[p],
                        .host         = host,
                        .table        = tables[p].p,
                        .device       = entries,
                        .located      = locations[p],
                        .p51          = p51[p]};
            slot_bytes += (std::uint64_t(banks[p].slot_bytes()) + 255) / 256 * 256;
        }
        files = std::make_unique<ExpertFiles>(device, paths, mirror);
        std::vector<ExpertCacheLayer> layers;
        layers.push_back({.rank   = 0,
                          .stream = device.stream,
                          .gate   = banks[0],
                          .up     = banks[1],
                          .down   = banks[2]});
        cache = std::make_unique<ExpertCache>(device, std::move(layers),
                                              std::vector<std::uint64_t>{slots * slot_bytes},
                                              nullptr, false, ExpertTierOptions{}, files.get());
        map_path = test::expert_map_path();
        maps     = std::make_unique<ExpertMaps>(map_path,
                                                std::vector<ExpertMaps::Layer>{{0, kExperts}});
        cache->map_routes(maps.get());
        cache->hand_over(0);
        layer.gate_table = static_cast<const void* const*>(tables[0].p);
        layer.resident   = cache->storage(0);
        layer.admit      = true;
    }

    ~WideFixture() {
        misses.reset();
        cache.reset();
        maps.reset();
        files.reset();
        std::error_code error;
        for (const auto& path : paths) { std::filesystem::remove(path, error); }
        if (!mirror.empty()) { std::filesystem::remove_all(mirror, error); }
    }

    WideFixture(const WideFixture&)            = delete;
    WideFixture& operator=(const WideFixture&) = delete;

    // The experts in one file, in order, after 1 MiB + 123 bytes of zeros, every byte of expert
    // e's projection k 1 + 3e + k; with a mirror, a copy in a directory beside it.
    void write_experts(MissLayer& layer, const DiskMode& disk) {
        const auto stem = std::filesystem::current_path() /
                          ("ninfer_misses_" + std::to_string(std::random_device{}()));
        paths.push_back(stem.string() + ".experts");
        std::uint64_t offset = (1ULL << 20) + 123;
        {
            std::ofstream file(paths[0], std::ios::binary);
            const std::vector<char> zeros(std::size_t(offset), 0);
            file.write(zeros.data(), std::streamsize(zeros.size()));
            for (int e = 0; e < kExperts; ++e) {
                for (std::size_t p = 0; p < 3; ++p) {
                    const std::uint64_t size = std::uint64_t(bytes_of(e, int(p)));
                    const std::vector<char> data(std::size_t(size), char(1 + 3 * e + int(p)));
                    file.write(data.data(), std::streamsize(data.size()));
                    ExpertLocation location;
                    location.runs[0] = {0, offset, size};
                    location.bytes   = size;
                    location.format =
                        p51[p].has(std::size_t(e)) ? QType::GGUF_P5_1 : layer.projections[p].format;
                    location.rows      = layer.projections[p].rows;
                    location.row_bytes = std::int64_t(size) / location.rows;
                    if (disk.held(e)) {
                        location.pinned =
                            reinterpret_cast<const std::byte*>(pinned_bytes(e, int(p)));
                    }
                    locations[p].push_back(location);
                    offset += size;
                }
            }
            if (!file) { throw std::runtime_error("cannot write the disk experts"); }
        }
        for (std::size_t p = 0; p < 3; ++p) { layer.projections[p].located = locations[p]; }
        if (disk.mirror) {
            mirror = stem.string() + ".mirror";
            std::filesystem::create_directory(mirror);
            std::filesystem::copy_file(paths[0], mirror / paths[0].filename());
        }
    }
};

// Whether projection k of expert e at the table entry `entry` holds the expert's bytes, every one
// of them, with zeros after a down, and the entry carries a P5_1 matrix's mark.
bool holds_expert(const WideFixture& f, int e, int k, const void* entry) {
    const void* at = P51Experts::address(entry);
    if ((at != entry && WideFixture::kTernary) != f.p51[std::size_t(k)].has(std::size_t(e))) {
        return false;
    }
    if (!WideFixture::kTernary) { at = entry; }
    const std::size_t size = std::size_t(f.bytes_of(e, k));
    std::vector<unsigned char> copy(size + (k == 2 ? 256 : 0));
    CUDA_CHECK(cudaMemcpy(copy.data(), at, copy.size(), cudaMemcpyDefault));
    const auto expected = static_cast<unsigned char>(1 + 3 * e + k);
    for (std::size_t i = 0; i < copy.size(); ++i) {
        if (copy[i] != (i < size ? expected : 0)) { return false; }
    }
    return true;
}

void wide_call(DeviceContext& device, cudaStream_t stream, double cpu_share, bool mixed,
               const std::string& label, const DiskMode& disk, std::optional<bool> copy_kernel) {
    WideFixture f(device, cpu_share, mixed, disk, copy_kernel);
    const int tokens = WideFixture::kTokens;
    const MissStats before = f.misses->stats();
    const Tensor routed(f.ids.p, DType::I32, {kTop, tokens});
    const Tensor m(f.input.p, DType::BF16, {kHidden, tokens});
    const auto call = f.misses->begin(0, routed, m, tokens, ops::GgufMoeWeights{}, stream);
    expect(call.missing_banks.device_resident, label + ": the missing banks are device banks");
    expect(call.max_products == 0, label + ": products are counted by stage_wide");
    std::array<int, kExperts> uses{};
    for (int j = 0; j < tokens; ++j) {
        for (int i = 0; i < kTop; ++i) { ++uses[std::size_t(WideFixture::route(mixed, j, i))]; }
    }
    int few = 0;
    for (const int n : uses) { few += n <= ops::kGgufMoeVectorPairs; }
    expect(few == (mixed ? kExperts - WideFixture::kHot : 0), label + ": the fixture's few-pair experts");
    // The fixed share: half of the few-pair experts in pinned memory, rounded.
    int shared = 0;
    for (int e = 0; e < kExperts; ++e) {
        shared += uses[std::size_t(e)] <= ops::kGgufMoeVectorPairs && disk.held(e);
    }
    const int cpu_experts = cpu_share > 0 ? int(std::lround(shared * cpu_share)) : 0;
    const int gpu_experts = kExperts - cpu_experts;
    std::vector<std::int32_t> cached(std::size_t(kTop) * tokens);
    std::vector<int> served(std::size_t(kTop) * tokens, 0);
    std::array<int, kExperts> rounds_of{};
    int rounds = 0;
    std::int32_t computed = 0;
    {
        Watchdog guard(label + ": the rounds");
        computed = f.misses->stage_wide(0, stream, [&](const Tensor& missing_ids) {
            CUDA_CHECK(cudaStreamSynchronize(stream)); // the round's copies have landed
            std::vector<std::int32_t> round(cached.size());
            CUDA_CHECK(cudaMemcpy(round.data(), missing_ids.data, round.size() * 4,
                                  cudaMemcpyDeviceToHost));
            std::array<bool, kExperts> in_round{};
            for (std::size_t p = 0; p < round.size(); ++p) {
                const std::int32_t e = round[p];
                if (e < 0) { continue; }
                expect(e == WideFixture::route(mixed, int(p / kTop), int(p % kTop)),
                       label + ": a round's pair keeps its expert");
                ++served[p];
                in_round[std::size_t(e)] = true;
            }
            for (int e = 0; e < kExperts; ++e) {
                if (!in_round[std::size_t(e)]) { continue; }
                ++rounds_of[std::size_t(e)];
                for (int k = 0; k < 3; ++k) {
                    const auto* tables = k == 0   ? call.missing_banks.gate.experts
                                         : k == 1 ? call.missing_banks.up.experts
                                                  : call.missing_banks.down.experts;
                    expect(f.p51[std::size_t(k)].entry(P51Experts::address(tables[e]),
                                                       std::size_t(e)) == tables[e],
                           label + ": a P5_1 matrix's entry carries its mark");
                    const void* at = P51Experts::address(tables[e]);
                    cudaPointerAttributes attributes{};
                    CUDA_CHECK(cudaPointerGetAttributes(&attributes, at));
                    expect(attributes.type == cudaMemoryTypeDevice,
                           label + ": a staged expert sits in device memory");
                    const auto expected = static_cast<unsigned char>(1 + 3 * e + k);
                    const std::size_t size = std::size_t(f.bytes_of(e, k));
                    std::array<unsigned char, 2> ends{};
                    CUDA_CHECK(cudaMemcpy(&ends[0], at, 1, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&ends[1], static_cast<const unsigned char*>(at) + size - 1,
                                          1, cudaMemcpyDeviceToHost));
                    expect(ends[0] == expected && ends[1] == expected,
                           label + ": a staged projection holds its expert's bytes");
                    if (k == 2) {
                        std::array<unsigned char, 256> tail{};
                        CUDA_CHECK(cudaMemcpy(tail.data(),
                                              static_cast<const unsigned char*>(at) + size,
                                              tail.size(), cudaMemcpyDeviceToHost));
                        bool zero = true;
                        for (const auto byte : tail) { zero = zero && byte == 0; }
                        expect(zero, label + ": zeros follow a staged down");
                    }
                }
            }
            ++rounds;
        });
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(cached.data(), call.cached_ids.data, cached.size() * 4,
                          cudaMemcpyDeviceToHost));
    // The CPU's pairs: those of its experts, each listed once beside its product.
    std::array<bool, kExperts> on_cpu{};
    expect(computed == (cpu_experts == 0 ? 0 : *call.count), label + ": the products' count");
    for (std::int32_t i = 0; i < computed; ++i) {
        const std::int32_t p = call.pairs[i];
        expect(p >= 0 && p < kTop * tokens, label + ": a product names a pair");
        if (p < 0 || p >= kTop * tokens) { continue; }
        const std::int32_t e = WideFixture::route(mixed, p / kTop, p % kTop);
        expect(uses[std::size_t(e)] <= ops::kGgufMoeVectorPairs,
               label + ": the CPU computes only few-pair experts");
        expect(disk.held(e), label + ": the CPU computes only pinned experts");
        on_cpu[std::size_t(e)] = true;
        ++served[std::size_t(p)];
    }
    int cpu_count = 0;
    for (const bool b : on_cpu) { cpu_count += b; }
    expect(cpu_count == cpu_experts, label + ": the CPU's share, " + std::to_string(cpu_count) +
                                         " experts");
    for (std::size_t p = 0; p < served.size(); ++p) {
        expect(cached[p] == -1, label + ": no pair is cached");
        expect(served[p] == 1, label + ": every pair runs in exactly one round or on the CPU");
    }
    for (int e = 0; e < kExperts; ++e) {
        expect(rounds_of[std::size_t(e)] == (on_cpu[std::size_t(e)] ? 0 : 1),
               label + ": a GPU expert takes one round");
    }
    expect(rounds == (gpu_experts + 1) / 2, label + ": two experts a round, " +
                                                std::to_string(rounds) + " rounds");
    const MissStats after = f.misses->stats();
    expect(after.requests == before.requests + 1, label + ": the call counts as a request");
    if (disk.disk && !disk.direct) {
        expect(after.buffered_bytes > before.buffered_bytes, label + ": buffered expert reads");
    } else if (!disk.disk) {
        expect(after.buffered_bytes == before.buffered_bytes, label + ": all projections pinned");
    }
    expect(after.staged == before.staged + std::uint64_t(gpu_experts),
           label + ": the GPU's missing experts were staged");
    expect(after.mapped == before.mapped, label + ": nothing read across the bus");
    expect(after.computed == before.computed + std::uint64_t(cpu_experts),
           label + ": the CPU computed its share");
    f.misses->raise_failure();

    // A narrow call after the wide one: token 0's experts, served by the service.
    const Tensor one(f.ids.p, DType::I32, {kTop, 1});
    const Tensor one_m(f.input.p, DType::BF16, {kHidden, 1});
    const MissStats narrow_before = f.misses->stats();
    const auto narrow = f.misses->begin(0, one, one_m, 1, ops::GgufMoeWeights{}, stream);
    {
        Watchdog guard(label + ": a narrow call after a wide one");
        f.misses->await(0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const MissStats narrow_after = f.misses->stats();
    expect(!narrow.missing_banks.device_resident, label + ": a narrow call reads its banks as mapped");
    expect(narrow_after.requests == narrow_before.requests + 1, label + ": the narrow call was served");
    expect(narrow_after.computed - narrow_before.computed ==
               (cpu_share > 0 ? std::uint64_t(kTop / 2) : 0U),
           label + ": the CPU takes its share of the narrow call");
    // The GPU's share: the staged experts in device memory hold their bytes; the others are read
    // across the bus where they are.
    std::vector<std::int32_t> narrow_missing(std::size_t(kTop), 0);
    CUDA_CHECK(cudaMemcpy(narrow_missing.data(), narrow.missing_ids.data, narrow_missing.size() * 4,
                          cudaMemcpyDeviceToHost));
    std::uint64_t staged = 0;
    for (const std::int32_t e : narrow_missing) {
        if (e < 0) { continue; }
        for (int k = 0; k < 3; ++k) {
            const auto* tables = k == 0   ? narrow.missing_banks.gate.experts
                                 : k == 1 ? narrow.missing_banks.up.experts
                                          : narrow.missing_banks.down.experts;
            const void* at     = tables[e];
            cudaPointerAttributes attributes{};
            CUDA_CHECK(cudaPointerGetAttributes(&attributes, P51Experts::address(at)));
            if (attributes.type != cudaMemoryTypeDevice) { continue; }
            staged += k == 0;
            expect(holds_expert(f, e, k, at),
                   label + ": a narrow call's staged projection holds its expert's bytes");
        }
    }
    expect(staged == narrow_after.staged - narrow_before.staged,
           label + ": the narrow call's staged experts sit in device memory");
    f.misses->raise_failure();
}

// Misses beside a cache with `slots` free slots, two of three experts in a file.
void cached_calls(DeviceContext& device, cudaStream_t stream, double cpu_share, std::uint64_t slots,
                  const std::string& label, std::optional<bool> copy_kernel) {
    const DiskMode disk{.disk = true, .pinned = true};
    WideFixture f(device, cpu_share, false, disk, copy_kernel, slots);
    // Every entry names a slot with its expert's bytes, or the expert's pinned bytes, or nothing;
    // the experts in slots.
    const auto entries = [&](const std::string& when) {
        std::array<bool, kExperts> held{};
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int k = 0; k < 3; ++k) {
            std::array<const void*, kExperts> table{};
            f.tables[std::size_t(k)].copy_to_host(table.data(), sizeof(table));
            for (int e = 0; e < kExperts; ++e) {
                const void* home = f.p51[std::size_t(k)].entry(
                    f.locations[std::size_t(k)][std::size_t(e)].pinned, std::size_t(e));
                const void* slot = f.cache->cached(0, k, e);
                held[std::size_t(e)] = slot != nullptr;
                expect(table[std::size_t(e)] == (slot != nullptr ? slot : home),
                       label + ", " + when + ": an entry names its expert's slot or pinned bytes");
                expect(slot == nullptr || holds_expert(f, e, k, slot),
                       label + ", " + when + ": a slot holds its expert's bytes");
            }
        }
        return held;
    };
    const auto call = [&](int token, const std::string& when) {
        const Tensor ids(static_cast<std::int32_t*>(f.ids.p) + token * kTop, DType::I32, {kTop, 1});
        const Tensor m(f.input.p, DType::BF16, {kHidden, 1});
        const MissStats before = f.misses->stats();
        (void)f.misses->begin(0, ids, m, 1, ops::GgufMoeWeights{}, stream);
        {
            Watchdog guard(label + ", " + when);
            f.misses->await(0, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        MissStats after = f.misses->stats();
        after.staged -= before.staged;
        after.mapped -= before.mapped;
        after.computed -= before.computed;
        after.admitted -= before.admitted;
        return after;
    };
    const int on_cpu = cpu_share > 0 ? kTop / 2 : 0;
    const auto first = call(0, "the first call");
    f.misses->raise_failure();
    const int expected = std::min(int(slots), kTop - on_cpu);
    expect(first.admitted == std::uint64_t(expected) && first.computed == std::uint64_t(on_cpu) &&
               first.staged + first.mapped == std::uint64_t(kTop - on_cpu),
           label + ": the misses the GPU runs enter the free slots");
    auto held = entries("the first call");
    expect(std::count(held.begin(), held.end(), true) == expected,
           label + ": every admitted expert is cached");
    const auto again = call(0, "the second call");
    f.misses->raise_failure();
    expect(again.staged + again.mapped + again.computed == std::uint64_t(kTop - expected),
           label + ": cached experts are not missing");
    (void)entries("the second call");
    // Token 0 routes experts 0..kTop - 1 once a call: the CPU's pairs enter the map directly.
    const std::uint64_t total = f.misses->stats().cpu_pairs;
    {
        const test::ExpertMapFile map(f.map_path);
        std::uint64_t computed = 0;
        for (int e = 0; e < kExperts; ++e) {
            const std::uint64_t pairs = map.of(0, std::size_t(e))[2];
            expect(pairs <= (e < kTop ? 2ULL : 0ULL),
                   label + ": the CPU's pairs in the map name experts it was given");
            computed += pairs;
        }
        expect(computed == first.computed + again.computed && computed == total &&
                   map.sums()[2] == total,
               label + ": the CPU's pairs in the map add up to its count");
    }

    // A wide call: the free slots left take its most used experts, the rest go round by round.
    const int tokens = WideFixture::kTokens;
    const Tensor routed(f.ids.p, DType::I32, {kTop, tokens});
    const Tensor m(f.input.p, DType::BF16, {kHidden, tokens});
    held            = entries("before the wide call");
    const auto wide = f.misses->begin(0, routed, m, tokens, ops::GgufMoeWeights{}, stream);
    std::array<int, kExperts> rounds_of{};
    {
        Watchdog guard(label + ": the wide call");
        (void)f.misses->stage_wide(0, stream, [&](const Tensor& missing_ids) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::int32_t> round(std::size_t(kTop) * tokens);
            CUDA_CHECK(cudaMemcpy(round.data(), missing_ids.data, round.size() * 4,
                                  cudaMemcpyDeviceToHost));
            std::array<bool, kExperts> in_round{};
            for (const std::int32_t e : round) {
                if (e >= 0) { in_round[std::size_t(e)] = true; }
            }
            for (int e = 0; e < kExperts; ++e) {
                if (!in_round[std::size_t(e)]) { continue; }
                ++rounds_of[std::size_t(e)];
                expect(holds_expert(f, e, 0, wide.missing_banks.gate.experts[e]) &&
                           holds_expert(f, e, 1, wide.missing_banks.up.experts[e]) &&
                           holds_expert(f, e, 2, wide.missing_banks.down.experts[e]),
                       label + ": a wide call's staged expert holds its bytes");
            }
        });
    }
    for (int e = 0; e < kExperts; ++e) {
        expect(rounds_of[std::size_t(e)] == (held[std::size_t(e)] ? 0 : 1),
               label + ": an uncached expert takes one round of the wide call");
    }
    held = entries("after the wide call");
    expect(std::count(held.begin(), held.end(), true) == std::min(int(slots), kExperts),
           label + ": a wide call's misses fill the free slots");
    const std::uint64_t all = f.misses->stats().cpu_pairs;
    expect(test::ExpertMapFile(f.map_path).sums()[2] == all,
           label + ": a wide call's CPU pairs in the map add up to its count");
}

// Two host-resident layers (layer 0 text with admission, layer 1 MTP without) sharing an expert
// map: tests warm-up subtraction, a two-chunk long prompt whose cache observes only the last chunk,
// a decode call, and replayed MTP draft graphs whose cache observes nothing. Across all of them,
// the map's Cached, Cached + Missed and Cpu sums match /stats (hits, routes and cpu_routes), with
// CPU pairs attributed to the exact layer and experts that ran.
void host_map_scenarios(DeviceContext& device, cudaStream_t stream, const std::string& label,
                        std::optional<bool> copy_kernel) {
    constexpr int kLayers = 2;
    const int tokens      = WideFixture::kTokens;
    const std::array<int, 3> rows = {kWidth, kWidth, kHidden}, ks = {kHidden, kHidden, kWidth};
    std::array<std::unique_ptr<PinnedHostBuffer>, 3> matrices;
    std::array<std::int64_t, 3> bytes{};
    std::uint64_t slot_bytes = 256;
    for (std::size_t p = 0; p < 3; ++p) {
        const std::int64_t row_bytes = std::int64_t(ks[p] / 32) * 34;
        bytes[p]                     = row_bytes * rows[p];
        matrices[p]                  = std::make_unique<PinnedHostBuffer>(std::size_t(bytes[p]));
        std::memset(matrices[p]->data(), 0, matrices[p]->size());
        slot_bytes += (std::uint64_t(bytes[p]) + 255) / 256 * 256;
    }
    std::array<DeviceBuffer, kLayers * 3> tables;
    std::vector<ExpertCacheLayer> cache_layers;
    std::vector<MissLayer> miss_layers;
    for (int l = 0; l < kLayers; ++l) {
        std::array<ExpertBank, 3> banks;
        MissLayer mlayer;
        mlayer.rank    = 0;
        mlayer.experts = kExperts;
        mlayer.top     = kTop;
        for (std::size_t p = 0; p < 3; ++p) {
            const std::size_t ti = std::size_t(l) * 3 + p;
            std::vector<const void*> ptrs(kExperts, matrices[p]->data());
            tables[ti] = DeviceBuffer(kExperts * sizeof(void*));
            tables[ti].copy_from_host(ptrs.data(), ptrs.size() * sizeof(void*));
            banks[p] = {.expert_bytes = bytes[p],
                        .host         = ptrs,
                        .table        = tables[ti].p,
                        .device       = ptrs};
            auto& proj        = mlayer.projections[p];
            proj.format       = QType::GGUF_Q8_0;
            proj.row_bytes    = std::int64_t(ks[p] / 32) * 34;
            proj.rows         = rows[p];
            proj.k            = ks[p];
            proj.expert_bytes = bytes[p];
            proj.host         = ptrs;
        }
        cache_layers.push_back({.rank   = 0,
                                .stream = stream,
                                .gate   = banks[0],
                                .up     = banks[1],
                                .down   = banks[2]});
        mlayer.gate_table = static_cast<const void* const*>(tables[std::size_t(l) * 3].p);
        mlayer.admit      = l == 0;
        miss_layers.push_back(std::move(mlayer));
    }
    const auto map_path = test::expert_map_path();
    ExpertMaps maps(map_path, std::vector<ExpertMaps::Layer>(kLayers, {0, kExperts}));
    ExpertCache cache(device, std::move(cache_layers),
                      std::vector<std::uint64_t>{std::uint64_t(kLayers) * 4 * slot_bytes}, nullptr,
                      true);
    cache.map_routes(&maps);
    cache.hand_over(0);
    for (int l = 0; l < kLayers; ++l) {
        miss_layers[std::size_t(l)].resident = cache.storage(std::size_t(l));
    }
    MissOptions options;
    options.token_capacity = std::uint32_t(tokens);
    options.cpu_share      = 0.5;
    options.cpu_threads    = 2;
    options.staging_bytes  = 0;
    options.copy_kernel    = copy_kernel;
    options.map            = &maps;
    ExpertMisses misses(device, std::move(miss_layers), std::vector<std::filesystem::path>{},
                        options, &cache);

    std::vector<std::int32_t> wide_routes(std::size_t(kTop) * std::size_t(tokens));
    for (int j = 0; j < tokens; ++j) {
        for (int i = 0; i < kTop; ++i) {
            wide_routes[std::size_t(j * kTop + i)] = WideFixture::route(true, j, i);
        }
    }
    // Layer 1 (MTP draft) routes the top kTop experts (kExperts - kTop .. kExperts - 1).
    const int draft_first = kExperts - kTop;
    std::vector<std::int32_t> draft_routes(static_cast<std::size_t>(kTop));
    for (int i = 0; i < kTop; ++i) { draft_routes[std::size_t(i)] = draft_first + i; }
    DeviceBuffer wide_ids(wide_routes.size() * 4), draft_ids(draft_routes.size() * 4);
    wide_ids.copy_from_host(wide_routes.data(), wide_ids.bytes);
    draft_ids.copy_from_host(draft_routes.data(), draft_ids.bytes);
    DeviceBuffer input(std::size_t(kHidden) * 2 * std::size_t(tokens));
    input.fill(0);

    const Tensor wide_t(wide_ids.p, DType::I32, {kTop, tokens});
    const Tensor wide_m(input.p, DType::BF16, {kHidden, tokens});
    const Tensor one_t(wide_ids.p, DType::I32, {kTop, 1});
    const Tensor draft_t(draft_ids.p, DType::I32, {kTop, 1});
    const Tensor one_m(input.p, DType::BF16, {kHidden, 1});

    // Warm-up on both layers, then reset the map and snapshot the baseline as Executor::warm_up().
    for (int l = 0; l < kLayers; ++l) {
        (void)misses.begin(std::size_t(l), l == 0 ? one_t : draft_t, one_m, 1,
                           ops::GgufMoeWeights{}, stream);
        Watchdog guard(label + ": warm-up");
        misses.await(std::size_t(l), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const std::uint64_t warmed_cpu = misses.stats().cpu_pairs;
    const auto warmed_cache        = cache.stats();
    expect(warmed_cpu > 0, label + ": warm-up computed CPU pairs");
    maps.reset();
    {
        const test::ExpertMapFile reset_map(map_path);
        const auto sums = reset_map.sums();
        expect(sums[0] == 0 && sums[1] == 0 && sums[2] == 0, label + ": reset zeroes the map");
    }

    // Long prompt (2 wide chunks on layer 0): only the last chunk's lookups are observed by the
    // cache, while both chunks' CPU pairs enter the map and /stats.
    (void)misses.begin(0, wide_t, wide_m, tokens, ops::GgufMoeWeights{}, stream);
    {
        Watchdog guard(label + ": prompt chunk 0");
        (void)misses.stage_wide(0, stream, [](const Tensor&) {});
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const std::uint64_t chunk0_cpu = misses.stats().cpu_pairs - warmed_cpu;
    expect(chunk0_cpu > 0, label + ": prompt chunk 0 ran CPU pairs");
    expect(test::ExpertMapFile(map_path).sums()[2] == chunk0_cpu,
           label + ": prompt chunk 0 CPU pairs entered the map before observe");

    (void)misses.begin(0, wide_t, wide_m, tokens, ops::GgufMoeWeights{}, stream);
    {
        Watchdog guard(label + ": prompt chunk 1");
        (void)misses.stage_wide(0, stream, [](const Tensor&) {});
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cache.observe(0, wide_routes, false);

    // One decode call on layer 0 so layer 0 exercises Cached hits, Missed misses and narrow Cpu.
    (void)misses.begin(0, one_t, one_m, 1, ops::GgufMoeWeights{}, stream);
    {
        Watchdog guard(label + ": decode step");
        misses.await(0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cache.observe(0, std::span(wide_routes).first(std::size_t(kTop)), true);
    {
        const test::ExpertMapFile map(map_path);
        const auto cs         = cache.stats();
        const auto cpu_total  = misses.stats().cpu_pairs - warmed_cpu;
        expect(cpu_total > chunk0_cpu, label + ": both prompt chunks contributed CPU pairs");
        expect(map.sums()[0] == cs.hits - warmed_cache.hits &&
                   map.routes() == cs.routes - warmed_cache.routes && map.sums()[2] == cpu_total,
               label + ": long prompt + decode map totals match /stats");
        std::uint64_t l1_any = 0;
        for (int e = 0; e < kExperts; ++e) {
            const auto c = map.of(1, std::size_t(e));
            l1_any += c[0] + c[1] + c[2];
        }
        expect(l1_any == 0, label + ": layer 1 stays zero before drafts run");
    }

    // Replayed MTP draft CUDA Graph on layer 1 (4 replays, no cache.observe on layer 1):
    // layer 1 gets zero lookup rows and exact CPU pair attribution.
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    (void)misses.begin(1, draft_t, one_m, 1, ops::GgufMoeWeights{}, stream);
    misses.await(1, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    constexpr std::uint64_t kDraftReplays = 4;
    for (std::uint64_t r = 0; r < kDraftReplays; ++r) {
        misses.keep_alive();
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        Watchdog guard(label + ": MTP draft replay");
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    misses.raise_failure();

    const test::ExpertMapFile map(map_path);
    const auto cs        = cache.stats();
    const auto cpu_total = misses.stats().cpu_pairs - warmed_cpu;
    std::uint64_t l1_cached = 0, l1_missed = 0, l1_cpu = 0;
    for (int e = 0; e < kExperts; ++e) {
        const auto c = map.of(1, std::size_t(e));
        l1_cached += c[0];
        l1_missed += c[1];
        l1_cpu += c[2];
        if (e < draft_first) {
            expect(c[2] == 0, label + ": unrouted MTP experts have zero CPU pairs");
        }
    }
    expect(l1_cached == 0 && l1_missed == 0,
           label + ": replayed MTP drafts add no cache lookup rows");
    expect(l1_cpu == kDraftReplays * std::uint64_t(kTop / 2),
           label + ": replayed MTP drafts attribute exact CPU pairs to layer 1");
    expect(map.sums()[0] == cs.hits - warmed_cache.hits &&
               map.routes() == cs.routes - warmed_cache.routes && map.sums()[2] == cpu_total,
           label + ": host map totals match /stats after long prompt and MTP draft replays");
}

// A read that fails: the error surfaces, its experts stay out of the cache with null entries, and
// the service serves the next call.
void failed_read(DeviceContext& device, cudaStream_t stream, const std::string& label,
                 std::optional<bool> copy_kernel) {
    WideFixture f(device, 0.0, false, {.disk = true, .pinned = true}, copy_kernel, kExperts);
    try {
        std::filesystem::resize_file(f.paths[0], 0);
    } catch (const std::exception&) {
        // Windows keeps the fixture's files open without write sharing; skip there.
        return;
    }
    const Tensor ids(f.ids.p, DType::I32, {kTop, 1});
    const Tensor m(f.input.p, DType::BF16, {kHidden, 1});
    bool failed = false;
    try {
        (void)f.misses->begin(0, ids, m, 1, ops::GgufMoeWeights{}, stream);
        Watchdog guard(label + ": a call whose read fails");
        f.misses->await(0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        f.misses->raise_failure();
    } catch (const std::exception&) { failed = true; }
    expect(failed, label + ": a failed read surfaces");
    CUDA_CHECK(cudaDeviceSynchronize());
    std::array<const void*, kExperts> table{};
    f.tables[0].copy_to_host(table.data(), sizeof(table));
    for (int e = 0; e < kExperts; ++e) {
        if (f.locations[0][std::size_t(e)].pinned != nullptr) { continue; }
        expect(f.cache->cached(0, 0, e) == nullptr && table[std::size_t(e)] == nullptr,
               label + ": an expert whose read failed is out of the cache");
    }
}

// Two disk layers of the same file over one stream pool of kTop + 2 slots; layer 1's downs are the
// first half of layer 0's rows.
struct StreamFixture {
    static constexpr int kLayers = 2;
    WideFixture& f;
    std::array<std::vector<ExpertLocation>, kLayers * 3> located;
    std::array<DeviceBuffer, kLayers * 3> tables;
    std::array<std::int64_t, kLayers * 3> bytes{};
    std::filesystem::path map_path = test::expert_map_path();
    ExpertMaps maps{map_path, std::vector<ExpertMaps::Layer>(kLayers, {0, kExperts})};
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<ExpertMisses> misses;
    int slots = kTop + 2;

    StreamFixture(DeviceContext& device, WideFixture& fixture, std::optional<bool> copy_kernel,
                  double cpu_share = 0.0)
        : f(fixture) {
        const auto aligned = [](std::uint64_t v) { return (v + 255) / 256 * 256; };
        std::vector<ExpertStreamLayer> stream_layers;
        std::vector<MissLayer> layers;
        for (int l = 0; l < kLayers; ++l) {
            MissLayer layer;
            layer.rank    = 0;
            layer.experts = kExperts;
            layer.top     = kTop;
            const std::array<int, 3> rows = {
                kWidth, kWidth, (l == 0 || cpu_share > 0.0) ? kHidden : kHidden / 2};
            const std::array<int, 3> ks   = {kHidden, kHidden, kWidth};
            for (std::size_t p = 0; p < 3; ++p) {
                const std::size_t i     = std::size_t(l) * 3 + p;
                auto& projection        = layer.projections[p];
                projection.format       = QType::GGUF_Q8_0;
                projection.row_bytes    = std::int64_t(ks[p] / 32) * 34;
                projection.rows         = rows[p];
                projection.k            = ks[p];
                projection.expert_bytes = projection.row_bytes * rows[p];
                bytes[i]                = projection.expert_bytes;
                for (ExpertLocation location : f.locations[p]) {
                    location.bytes   = std::uint64_t(bytes[i]);
                    location.rows    = rows[p];
                    location.runs[0].bytes = std::uint64_t(bytes[i]);
                    located[i].push_back(location);
                }
                projection.located = located[i];
                tables[i]          = DeviceBuffer(kExperts * sizeof(void*));
                tables[i].fill(0);
            }
            stream_layers.push_back(ExpertStreamLayer{
                .rank        = 0,
                .stream      = device.stream,
                .experts     = {located[l * 3], located[l * 3 + 1], located[l * 3 + 2]},
                .tables      = {tables[l * 3].p, tables[l * 3 + 1].p, tables[l * 3 + 2].p},
                .widest_call = std::size_t(kTop)});
            layer.gate_table = static_cast<const void* const*>(tables[l * 3].p);
            layer.admit      = true;
            layers.push_back(std::move(layer));
        }
        const std::uint64_t slot_bytes =
            aligned(std::uint64_t(bytes[0])) + aligned(std::uint64_t(bytes[1])) +
            aligned(std::uint64_t(bytes[2]) + 256);
        stream = std::make_unique<ExpertStream>(
            device, f.paths, std::move(stream_layers),
            std::vector<std::uint64_t>{std::uint64_t(slots) * slot_bytes});
        expect(stream->stats().slots == std::uint32_t(slots), "the stream has kTop + 2 slots");
        for (int l = 0; l < kLayers; ++l) {
            const auto blocks = stream->storage(std::size_t(l));
            std::copy(blocks.begin(), blocks.end(), layers[std::size_t(l)].resident.begin());
        }
        MissOptions options;
        options.token_capacity = WideFixture::kTokens;
        options.cpu_share      = cpu_share;
        options.cpu_threads    = 2;
        options.staging_bytes  = 0;
        options.copy_kernel    = copy_kernel;
        options.map            = &maps;
        stream->map_routes(&maps);
        misses = std::make_unique<ExpertMisses>(device, std::move(layers), f.paths, options,
                                                nullptr, stream.get());
    }

    // The map has every lookup that the stream's statistics have and every CPU pair that the
    // misses counted (less any warm-up baseline).
    void check_map(const std::string& label, std::uint64_t warmed_routes = 0,
                   std::uint64_t warmed_hits = 0, std::uint64_t warmed_cpu = 0) const {
        misses->count_routes();
        const test::ExpertMapFile map(map_path);
        const auto stats = stream->stats();
        const auto cpu   = misses->stats().cpu_pairs;
        expect(map.routes() == stats.routes - warmed_routes &&
                   map.sums()[0] == stats.hits - warmed_hits &&
                   map.sums()[2] == cpu - warmed_cpu,
               label + ": the map's sums match the stream's and CPU's counts");
    }

    ~StreamFixture() {
        misses.reset();
        stream.reset();
    }

    StreamFixture(const StreamFixture&)            = delete;
    StreamFixture& operator=(const StreamFixture&) = delete;

    // Whether projection k of layer l's expert e at `at` holds its bytes, then a down's zeros.
    [[nodiscard]] bool holds(int l, int e, int k, const void* at) const {
        const std::size_t size = std::size_t(bytes[std::size_t(l) * 3 + std::size_t(k)]);
        std::vector<unsigned char> copy(size + (k == 2 ? 256 : 0));
        CUDA_CHECK(cudaMemcpy(copy.data(), at, copy.size(), cudaMemcpyDefault));
        const auto expected = static_cast<unsigned char>(1 + 3 * e + k);
        for (std::size_t i = 0; i < copy.size(); ++i) {
            if (copy[i] != (i < size ? expected : 0)) { return false; }
        }
        return true;
    }

    // Every entry of both layers null or naming its expert's bytes in a slot of its own; the
    // experts each layer holds.
    std::array<std::array<bool, kExperts>, kLayers> entries(const std::string& label) const {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::array<std::array<bool, kExperts>, kLayers> held{};
        std::vector<const void*> gates;
        for (int l = 0; l < kLayers; ++l) {
            std::array<std::array<const void*, kExperts>, 3> table{};
            for (int k = 0; k < 3; ++k) {
                tables[std::size_t(l * 3 + k)].copy_to_host(table[std::size_t(k)].data(),
                                                            sizeof(table[0]));
            }
            for (int e = 0; e < kExperts; ++e) {
                const bool named = table[0][std::size_t(e)] != nullptr;
                held[std::size_t(l)][std::size_t(e)] = named;
                for (int k = 0; k < 3; ++k) {
                    const void* at = table[std::size_t(k)][std::size_t(e)];
                    expect((at != nullptr) == named,
                           label + ": an expert's three entries name a slot or none");
                    expect(at == nullptr || holds(l, e, k, at),
                           label + ": an entry names its expert's bytes");
                }
                if (named) { gates.push_back(table[0][std::size_t(e)]); }
            }
        }
        std::sort(gates.begin(), gates.end());
        expect(std::adjacent_find(gates.begin(), gates.end()) == gates.end(),
               label + ": no two entries name one slot");
        return held;
    }

    MissStats call(int layer, int token, cudaStream_t stream_, const std::string& label) {
        const Tensor ids(static_cast<std::int32_t*>(f.ids.p) + token * kTop, DType::I32, {kTop, 1});
        const Tensor m(f.input.p, DType::BF16, {kHidden, 1});
        const MissStats before = misses->stats();
        (void)misses->begin(std::size_t(layer), ids, m, 1, ops::GgufMoeWeights{}, stream_);
        {
            Watchdog guard(label);
            misses->await(std::size_t(layer), stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        MissStats after = misses->stats();
        after.staged -= before.staged;
        after.mapped -= before.mapped;
        after.computed -= before.computed;
        after.admitted -= before.admitted;
        return after;
    }
};

int count(const std::array<bool, kExperts>& held) {
    return int(std::count(held.begin(), held.end(), true));
}

// Replayed, a call without CPU products waits for its copies alone: who served its misses is in the
// map by then. The two layers take the slots from each other, so each replay misses. A service that
// counts too late fails this only when it is slow between the two.
void stream_replays(StreamFixture& s, cudaStream_t stream, const std::string& label) {
    std::array<cudaGraph_t, 2> graphs{};
    std::array<cudaGraphExec_t, 2> execs{};
    for (std::size_t l = 0; l < 2; ++l) {
        const Tensor ids(s.f.ids.p, DType::I32, {kTop, 1});
        const Tensor m(s.f.input.p, DType::BF16, {kHidden, 1});
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        (void)s.misses->begin(l, ids, m, 1, ops::GgufMoeWeights{}, stream);
        s.misses->await(l, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graphs[l]));
        CUDA_CHECK(cudaGraphInstantiate(&execs[l], graphs[l], 0));
    }
    constexpr std::uint64_t kPasses = 32;
    const auto before = s.misses->stats().requests;
    for (std::uint64_t pass = 0; pass < kPasses; ++pass) {
        s.misses->keep_alive();
        CUDA_CHECK(cudaGraphLaunch(execs[pass % 2], stream));
        {
            Watchdog guard(label + ": a replayed call");
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        s.check_map(label + ", replay " + std::to_string(pass));
    }
    s.misses->raise_failure();
    // The service counts a request after it lets the device go on.
    const auto deadline = Clock::now() + 5s;
    while (s.misses->stats().requests < before + kPasses && Clock::now() < deadline) {
        std::this_thread::yield();
    }
    expect(s.misses->stats().requests == before + kPasses, label + ": every replay misses experts");
    for (std::size_t l = 0; l < 2; ++l) {
        CUDA_CHECK(cudaGraphExecDestroy(execs[l]));
        CUDA_CHECK(cudaGraphDestroy(graphs[l]));
    }
}

void stream_calls(DeviceContext& device, cudaStream_t stream, const std::string& label,
                  std::optional<bool> copy_kernel) {
    WideFixture f(device, 0.0, false, {.disk = true, .pinned = true}, copy_kernel);
    StreamFixture s(device, f, copy_kernel);
    // Token 0 routes experts 0..kTop - 1, token 1 experts 1..kTop.
    const auto first = s.call(0, 0, stream, label + ", layer 0");
    s.misses->raise_failure();
    expect(first.admitted == std::uint64_t(kTop) && first.mapped == 0,
           label + ": layer 0's misses enter free slots");
    auto held = s.entries(label + ", layer 0");
    expect(count(held[0]) == kTop && count(held[1]) == 0, label + ": layer 0 holds its experts");
    // A call whose experts are all resident posts no request; its routes count all the same.
    const ExpertStreamStats counted = s.stream->stats();
    const auto again = s.call(0, 0, stream, label + ", layer 0 again, every expert resident");
    s.misses->raise_failure();
    s.misses->count_routes();
    expect(again.admitted == 0 && s.stream->stats().routes - counted.routes == std::uint64_t(kTop) &&
               s.stream->stats().hits - counted.hits == std::uint64_t(kTop),
           label + ": a call without misses counts its routes");
    const auto second = s.call(1, 0, stream, label + ", layer 1");
    s.misses->raise_failure();
    expect(second.admitted == std::uint64_t(kTop),
           label + ": layer 1's misses take the free slots and layer 0's");
    held = s.entries(label + ", layer 1");
    expect(count(held[1]) == kTop && count(held[0]) == s.slots - kTop,
           label + ": the experts that left have null entries");
    const auto third = s.call(0, 1, stream, label + ", layer 0 again");
    s.misses->raise_failure();
    const int kept = int(std::count(held[0].begin() + 1, held[0].begin() + kTop + 1, true));
    expect(third.admitted == std::uint64_t(kTop - kept),
           label + ": layer 0's misses take slots of experts the call does not route");
    held = s.entries(label + ", layer 0 again");
    expect(std::all_of(held[0].begin() + 1, held[0].begin() + kTop + 1, [](bool h) { return h; }),
           label + ": layer 0 holds the call's experts");
    expect(count(held[0]) + count(held[1]) == s.slots, label + ": every slot holds one expert");
    s.check_map(label + ", eager calls");
    stream_replays(s, stream, label);
}

// Disk experts with a CPU share: multi-token narrow calls (eager and graph-replayed) count
// distinct per-call expert lookups in Cached/Missed while counting token-level CPU pairs in Cpu,
// so Cpu exceeds Missed on multi-token calls while all three sums match /stats after warm-up.
void stream_cpu_calls(DeviceContext& device, cudaStream_t stream, const std::string& label,
                      std::optional<bool> copy_kernel) {
    WideFixture f(device, 0.5, false, {.disk = true, .pinned = false}, copy_kernel);
    StreamFixture s(device, f, copy_kernel, 0.5);
    constexpr int kMulti = 4; // narrow (<= kNarrowMissTokens), multiple pairs per expert
    std::vector<std::int32_t> multi(std::size_t(kTop) * kMulti);
    for (std::size_t i = 0; i < multi.size(); ++i) { multi[i] = std::int32_t(i % kTop); }
    DeviceBuffer multi_ids(multi.size() * 4);
    multi_ids.copy_from_host(multi.data(), multi_ids.bytes);
    const Tensor ids(multi_ids.p, DType::I32, {kTop, kMulti});
    const Tensor m(f.input.p, DType::BF16, {kHidden, kMulti});

    // Warm-up on layer 0, then reset the map and snapshot baseline stats.
    (void)s.call(0, 0, stream, label + ", warm-up");
    s.misses->count_routes();
    const auto warmed_stream        = s.stream->stats();
    const std::uint64_t warmed_cpu  = s.misses->stats().cpu_pairs;
    expect(warmed_cpu > 0, label + ": warm-up computed disk CPU pairs");
    s.maps.reset();

    // Eager multi-token calls on layer 1 (cold) and layer 0 (partially evicted).
    for (int l : {1, 0}) {
        (void)s.misses->begin(std::size_t(l), ids, m, kMulti, ops::GgufMoeWeights{}, stream);
        Watchdog guard(label + ": eager multi-token call");
        s.misses->await(std::size_t(l), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    s.misses->raise_failure();
    s.check_map(label + ", eager multi-token", warmed_stream.routes, warmed_stream.hits,
                warmed_cpu);
    {
        const auto sums = test::ExpertMapFile(s.map_path).sums();
        expect(sums[2] > sums[1],
               label + ": multi-token disk CPU pairs exceed per-call distinct expert misses");
    }

    // Graph-replayed multi-token calls alternating layers 0 and 1.
    std::array<cudaGraph_t, 2> graphs{};
    std::array<cudaGraphExec_t, 2> execs{};
    for (std::size_t l = 0; l < 2; ++l) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        (void)s.misses->begin(l, ids, m, kMulti, ops::GgufMoeWeights{}, stream);
        s.misses->await(l, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graphs[l]));
        CUDA_CHECK(cudaGraphInstantiate(&execs[l], graphs[l], 0));
    }
    for (int pass = 0; pass < 8; ++pass) {
        s.misses->keep_alive();
        CUDA_CHECK(cudaGraphLaunch(execs[std::size_t(pass % 2)], stream));
        Watchdog guard(label + ": replayed multi-token call");
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    for (std::size_t l = 0; l < 2; ++l) {
        CUDA_CHECK(cudaGraphExecDestroy(execs[l]));
        CUDA_CHECK(cudaGraphDestroy(graphs[l]));
    }
    s.misses->raise_failure();
    s.check_map(label + ", replayed multi-token", warmed_stream.routes, warmed_stream.hits,
                warmed_cpu);
    const test::ExpertMapFile map(s.map_path);
    for (int l = 0; l < 2; ++l) {
        std::uint64_t l_cached = 0, l_missed = 0, l_cpu = 0;
        for (int e = 0; e < kExperts; ++e) {
            const auto c = map.of(std::size_t(l), std::size_t(e));
            l_cached += c[0];
            l_missed += c[1];
            l_cpu += c[2];
        }
        expect(l_cached > 0 && l_missed > 0 && l_cpu > 0,
               label + ": both disk layers record hits, misses and CPU pairs");
    }
    const auto sums = map.sums();
    expect(sums[2] > sums[1],
           label + ": replayed disk CPU token pairs exceed per-call distinct expert misses");
}

// A read that fails beside the stream: the error surfaces, and after publish() an entry names a
// slot only where its bytes were copied.
void stream_failed_read(DeviceContext& device, cudaStream_t stream, const std::string& label,
                        std::optional<bool> copy_kernel) {
    WideFixture f(device, 0.0, false, {.disk = true, .pinned = true}, copy_kernel);
    StreamFixture s(device, f, copy_kernel);
    try {
        std::filesystem::resize_file(f.paths[0], 0);
    } catch (const std::exception&) {
        // Windows keeps the fixture's files open without write sharing; skip there.
        return;
    }
    bool failed = false;
    try {
        (void)s.call(0, 0, stream, label + ": a call whose read fails");
        s.misses->raise_failure();
    } catch (const std::exception&) { failed = true; }
    expect(failed, label + ": a failed read surfaces");
    s.check_map(label + ", after a failed read");
    s.stream->publish();
    const auto held = s.entries(label + ", after publish()");
    for (int e = 0; e < kExperts; ++e) {
        if (f.locations[0][std::size_t(e)].pinned != nullptr) { continue; }
        expect(!held[0][std::size_t(e)], label + ": an expert whose read failed has no slot");
    }
    // A wide call's reads fail on the caller's thread. The service's failure, which the wait above
    // may have left, is not its.
    try {
        s.misses->raise_failure();
    } catch (const std::exception&) {}
    const int tokens = WideFixture::kTokens;
    const Tensor ids(f.ids.p, DType::I32, {kTop, tokens});
    const Tensor m(f.input.p, DType::BF16, {kHidden, tokens});
    const auto routes = s.stream->stats().routes;
    failed            = false;
    (void)s.misses->begin(1, ids, m, tokens, ops::GgufMoeWeights{}, stream);
    try {
        Watchdog guard(label + ": a wide call whose read fails");
        (void)s.misses->stage_wide(1, stream, [](const Tensor&) {});
    } catch (const std::exception&) { failed = true; }
    expect(failed, label + ": a wide call's failed read surfaces");
    expect(s.stream->stats().routes > routes, label + ": the failed wide call's routes count");
    s.check_map(label + ", after a wide call's failed read");
}

#ifdef __linux__
double process_cpu_seconds() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
           1e-6 * double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec);
}

// Past the keep-alive the service and its workers sleep, looking for requests now and then.
void idle_sleeps(const std::string& label) {
    std::this_thread::sleep_for(kMissKeepAlive + 200ms);
    const double before = process_cpu_seconds();
    std::this_thread::sleep_for(1s);
    const double used = process_cpu_seconds() - before;
    expect(used < 0.1, label + ": an idle service sleeps (" + std::to_string(used) +
                           " s of CPU time in a second)");
}
#endif

// Qwen3.8-Flash-Next's expert geometry (hidden 2560) or Qwen4-35B-A3B's (2048).
void use_geometry(int hidden) {
    const bool a3b         = hidden == 2048;
    kHidden                = hidden;
    kWidth                 = a3b ? 512 : 640;
    kTop                   = a3b ? 8 : 10;
    WideFixture::kTokens   = a3b ? 32 : 16;
}

// Among equal pairs the experts routed most so far come first, then the split kernel's ascending
// order. The cache must protect experts
// that the split excludes from the miss list, even if a rank also has no local expert.
void check_demand() {
    const std::int32_t ids[] = {7, 3, 511, -1, 0, 3, 7, 511, 9, 511, 0, 3};
    const std::int32_t missing[] = {0, 3, 7, 511};
    RoutedExperts in_use{};
    std::array<float, ninfer::models::qwen4_exp::kMaxExperts> past{};
    const auto order = expert_demand(ids, missing, past, in_use);
    const std::vector<std::pair<int, std::int32_t>> expected = {{3, 3}, {3, 511}, {2, 0}, {2, 7}};
    past[7]                                                  = 1.5F;
    past[0]                                                  = 1.0F;
    past[511]                                                = 0.5F;
    const auto warm = expert_demand(ids, missing, past, in_use);
    const std::vector<std::pair<int, std::int32_t>> warmest = {{3, 511}, {3, 3}, {2, 7}, {2, 0}};
    if (order != expected || warm != warmest || !in_use[9] || !in_use[511] || in_use[1]) {
        throw std::runtime_error("Incorrect expert demand order or eviction protection");
    }
}

int run() {
    check_demand();
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (ninfer::test::cuda_unavailable(status) || (status == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(status);
    DeviceContext device;
    RankBinding bind(device, 0);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Registered VirtualAlloc pages can have distinct host and device addresses. The CPU must
    // read the host address while the copy kernel reads the device alias in the same request.
    {
        Fixture f(device, 0.5, true, true);
        eager_late(f, stream, true, "registered pages, mixed CPU and kernel copies");
    }
    rotated_products(device, stream);
    // The copies a narrow call takes: the one the environment forces, else the copy kernel and,
    // where copies do not queue behind one another, the copy engine too.
    std::vector<std::optional<bool>> copies;
    if (std::getenv("NINFER_MISS_COPY_KERNEL") != nullptr) {
        copies.push_back(std::nullopt);
    } else {
        if (!serialized_copy_queue()) { copies.push_back(false); }
        copies.push_back(true);
    }
    for (const std::optional<bool> copy_kernel : copies) {
        const std::string copy = !copy_kernel ? "copies as forced"
                                 : *copy_kernel ? "copy kernel"
                                                : "copy engine";
        for (const bool cpu : {false, true}) {
            const std::string label = copy + ", " + (cpu ? "CPU share" : "GPU only");
            Fixture f(device, cpu ? 0.5 : 0.0, copy_kernel);
            expect(f.misses->cpu_enabled() == cpu, label + ": the CPU share as configured");
            eager_late(f, stream, cpu, label + ", eager");
            replay_late(f, stream, cpu, label + ", replayed");
#ifdef __linux__
            idle_sleeps(label);
#endif
            wide_call(device, stream, cpu ? 0.5 : 0.0, false, label + ", wide", {}, copy_kernel);
            wide_call(device, stream, cpu ? 0.5 : 0.0, true, label + ", wide with few-pair experts",
                      {}, copy_kernel);
        }
        // Disk experts: a wide call of disk experts runs every missing expert on the GPU.
        for (const DiskMode mode : {DiskMode{true, false, false}, DiskMode{true, true, false},
                                    DiskMode{true, false, true}, DiskMode{true, true, true}}) {
            const std::string label = copy + ", disk" + (mode.mirror ? ", mirror" : "") +
                                      (mode.direct ? ", direct (host window)" : "");
            wide_call(device, stream, 0.0, false, label + ", wide", mode, copy_kernel);
            wide_call(device, stream, 0.0, true, label + ", wide with few-pair experts", mode,
                      copy_kernel);
        }
        // Experts of which pinned memory holds a third, the others in the file.
        for (const double share : {0.0, 0.5}) {
            const std::string label =
                copy + ", partly pinned, " + (share > 0 ? "CPU share" : "GPU only");
            wide_call(device, stream, share, false, label + ", wide", {.disk = true, .pinned = true},
                      copy_kernel);
            wide_call(device, stream, share, true, label + ", wide with few-pair experts",
                      {.disk = true, .pinned = true}, copy_kernel);
            for (const std::uint64_t slots : {4, 12}) {
                cached_calls(device, stream, share, slots,
                             label + ", " + std::to_string(slots) + " slots", copy_kernel);
            }
        }
        failed_read(device, stream, copy + ", a failed read", copy_kernel);
        host_map_scenarios(device, stream, copy + ", host map", copy_kernel);
        stream_calls(device, stream, copy + ", the disk stream", copy_kernel);
        stream_cpu_calls(device, stream, copy + ", the disk stream with CPU share", copy_kernel);
        stream_failed_read(device, stream, copy + ", the disk stream, a failed read", copy_kernel);
    }
    // A service beside the weight read-ahead: the copy kernel up to kReadAheadMissTokens tokens,
    // the copy engine in the wider narrow calls, one kind after the other.
    if (std::getenv("NINFER_MISS_COPY_KERNEL") == nullptr && !serialized_copy_queue()) {
        const int narrow = int(kReadAheadMissTokens);
        for (const bool cpu : {false, true}) {
            const std::string label =
                std::string("read-ahead copies, ") + (cpu ? "CPU share" : "GPU only");
            Fixture f(device, cpu ? 0.5 : 0.0, std::nullopt, false, true);
            expect(!f.misses->service_submits(1) && !f.misses->service_submits(narrow),
                   label + ": the copy kernel serves the calls that read ahead");
            expect(f.misses->service_submits(narrow + 1) &&
                       f.misses->service_submits(int(kNarrowMissTokens)),
                   label + ": the copy engine serves the wider narrow calls");
            for (const int tokens : {1, narrow + 1, narrow, int(kNarrowMissTokens), 1}) {
                const std::string width = ", " + std::to_string(tokens) + " tokens";
                eager_late(f, stream, cpu, label + ", eager" + width, tokens);
                replay_late(f, stream, cpu, label + ", replayed" + width, tokens);
            }
        }
    }
    // Qwen4-35B-A3B's geometry (hidden 2048, eight 512-wide experts a token): the narrow calls
    // with and without the CPU share, and wide calls of host and disk experts.
    use_geometry(2048);
    for (const bool cpu : {false, true}) {
        const std::string label = std::string("A3B, ") + (cpu ? "CPU share" : "GPU only");
        Fixture f(device, cpu ? 0.5 : 0.0, true);
        eager_late(f, stream, cpu, label + ", eager");
        replay_late(f, stream, cpu, label + ", replayed");
        wide_call(device, stream, cpu ? 0.5 : 0.0, false, label + ", wide", {}, true);
        wide_call(device, stream, cpu ? 0.5 : 0.0, true, label + ", wide with few-pair experts", {},
                  true);
    }
    wide_call(device, stream, 0.0, true, "A3B, disk, wide with few-pair experts",
              DiskMode{true, false, false}, true);
    host_map_scenarios(device, stream, "A3B, host map", true);
    stream_calls(device, stream, "A3B, the disk stream", true);
    stream_cpu_calls(device, stream, "A3B, the disk stream with CPU share", true);
    // TernaryNet's banks: the down matrices of two formats and sizes.
    WideFixture::kTernary = true;
    for (const double share : {0.0, 0.5}) {
        const std::string label = std::string("ternary, ") + (share > 0 ? "CPU share" : "GPU only");
        for (const bool few : {false, true}) {
            const std::string wide = few ? ", wide with few-pair experts" : ", wide";
            wide_call(device, stream, share, few, label + wide, {}, true);
            wide_call(device, stream, share, few, label + ", partly pinned" + wide,
                      {.disk = true, .pinned = true}, true);
        }
        for (const std::uint64_t slots : {4, 12}) {
            cached_calls(device, stream, share, slots,
                         label + ", " + std::to_string(slots) + " slots", true);
        }
    }
    WideFixture::kTernary = false;
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (failures != 0) { return 1; }
    std::cout << "PASS qwen4_exp expert misses\n";
    return 0;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
