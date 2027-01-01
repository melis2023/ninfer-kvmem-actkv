#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"
#include "core/vmm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
namespace {

// How the disk fixtures' experts are read (a drive mirror, direct reads into a host window); the
// Fixture copies its files into the mirror directory.
ExpertDiskReads disk_reads;
// How every scenario's delivery copies (ExpertDeliveryOptions::copy_kernel): main() runs them with
// the copy engine and with the copy kernel.
std::optional<bool> copy_kernel;

const char* disk_label(bool disk) {
    if (!disk) { return "host"; }
    const bool direct = disk_reads.direct == ExpertDirect::On;
    if (disk_reads.mirror.empty()) { return direct ? "disk direct" : "disk"; }
    return direct ? "disk mirror direct" : "disk mirror";
}
constexpr int kLayers = 4, kExperts = 16, kPairs = 2048, kTail = 512;
constexpr std::uint64_t kGu = 131072, kDown = 98304;

__host__ __device__ unsigned char signature(int layer, int expert, int blob, std::uint64_t at) {
    auto x = std::uint32_t(at) * 0x27d4eb2du ^ std::uint32_t(layer + 1) * 0x9e3779b1u ^
             std::uint32_t(expert + 1) * 0x85ebca77u ^ std::uint32_t(blob + 1) * 0xc2b2ae3du;
    x ^= x >> 15;
    return static_cast<unsigned char>(x);
}

// Layer l's down blobs are `step` bytes shorter than layer l - 1's, and those of a layer's experts
// `mix` bytes apart in turns of three (Fixture).
__host__ __device__ std::uint64_t down_bytes(int layer, int expert, std::uint64_t step,
                                             std::uint64_t mix) {
    return kDown - std::uint64_t(layer) * step - std::uint64_t(expert % 3) * mix;
}

__global__ void inspect(const void* const* table, const std::int32_t* ids, int pairs, int layer,
                        unsigned long long* failures, unsigned long long* visited,
                        std::uint64_t step = 256, std::uint64_t mix = 0) {
    const int p = blockIdx.x;
    if (p >= pairs || ids[p] < 0) { return; }
    const int expert = ids[p];
    if (threadIdx.x == 0) { atomicAdd(visited, 1ull); }
    for (int b = 0; b < 2; ++b) {
        const auto* data = static_cast<const unsigned char*>(table[(b ? 3 : 2) * kExperts + expert]);
        if (!data) { if (!threadIdx.x) { atomicAdd(failures, 1ull); } continue; }
        const auto bytes = b ? down_bytes(layer, expert, step, mix) : kGu;
        // Every represented byte, its last byte, and every tail byte.
        for (std::uint64_t at = threadIdx.x; at < bytes; at += blockDim.x) {
            if (data[at] != signature(layer, expert, b, at)) { atomicAdd(failures, 1ull); }
        }
        if (data[bytes - 1] != signature(layer, expert, b, bytes - 1)) { atomicAdd(failures, 1ull); }
        // A kernel may read kTail bytes past a blob: zeros, or in a layer bank the next expert of
        // the same layer and blob, laid out as in a resident bank.
        for (int at = threadIdx.x; at < kTail; at += blockDim.x) {
            const unsigned char value = data[bytes + at];
            if (value && (expert + 1 == kExperts || value != signature(layer, expert + 1, b, at))) {
                atomicAdd(failures, 1ull);
            }
        }
        if (!b && !threadIdx.x) {
            if (table[expert] != data || table[kExperts + expert] != data + kGu / 2) {
                atomicAdd(failures, 1ull);
            }
            if (reinterpret_cast<std::uintptr_t>(data) % 256) { atomicAdd(failures, 1ull); }
        }
    }
}

// A set's list (its count, then its experts ascending) against its pairs: exactly the experts some
// pair of the set routes to.
__global__ void listed(const std::int32_t* set, int pairs, const std::int32_t* list,
                       unsigned long long* failures) {
    __shared__ int routed[kExperts];
    for (int e = threadIdx.x; e < kExperts; e += blockDim.x) { routed[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        if (set[p] >= 0 && set[p] < kExperts) { routed[set[p]] = 1; }
    }
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    int count = 0;
    for (int e = 0; e < kExperts; ++e) {
        if (!routed[e]) { continue; }
        if (count >= list[0] || list[1 + count] != e) {
            atomicAdd(failures, 1ull);
            return;
        }
        ++count;
    }
    if (count != list[0]) { atomicAdd(failures, 1ull); }
}

// Four layers of sixteen experts, each a [gate; up] blob and a down blob whose layer l is `step`
// bytes shorter than layer l - 1's: with the default step every layer's slots need their own room.
// With a `mix` a layer's own experts need rooms of three sizes.
struct Fixture {
    std::vector<std::unique_ptr<PinnedHostBuffer>> pinned;
    std::vector<ExpertDeliveryLayer> layers;
    std::vector<std::filesystem::path> paths;

    explicit Fixture(bool disk, const std::filesystem::path& directory, std::uint64_t step = 256,
                     std::uint64_t mix = 0) {
        std::array<std::ofstream, 2> output;
        if (disk) {
            for (int i = 0; i < 2; ++i) {
                paths.push_back(directory / ("part-" + std::to_string(i)));
                output[i].open(paths[i], std::ios::binary);
                if (!output[i]) { throw std::runtime_error("fixture open failed"); }
            }
        }
        std::uint64_t file_offsets[2]{};
        for (int l = 0; l < kLayers; ++l) {
            ExpertDeliveryLayer layer;
            layer.aliases = {{0, 0}, {0, kGu / 2}, {0, 0}, {1, 0}};
            // Host blobs of one layer and blob index share an allocation, experts in order, as a
            // model's pinned parent does: runs of them copy as one.
            std::array<std::byte*, 2> host{};
            if (!disk) {
                for (int b = 0; b < 2; ++b) {
                    pinned.push_back(std::make_unique<PinnedHostBuffer>(
                        kExperts * (b ? kDown - std::uint64_t(l) * step : kGu)));
                    host[b] = static_cast<std::byte*>(pinned.back()->data());
                }
            }
            std::array<std::uint64_t, 2> at{};
            for (int e = 0; e < kExperts; ++e) {
                std::vector<ExpertBlob> expert;
                for (int b = 0; b < 2; ++b) {
                    ExpertBlob blob;
                    blob.bytes     = b ? down_bytes(l, e, step, mix) : kGu;
                    blob.zero_tail = kTail;
                    std::vector<unsigned char> data(blob.bytes);
                    for (std::uint64_t i = 0; i < blob.bytes; ++i) { data[i] = signature(l, e, b, i); }
                    if (disk) {
                        const auto split = blob.bytes / 3;
                        output[0].write(reinterpret_cast<const char*>(data.data()), split);
                        output[1].write(reinterpret_cast<const char*>(data.data() + split), blob.bytes - split);
                        blob.extents = {{0, file_offsets[0], split},
                                        {1, file_offsets[1], blob.bytes - split}};
                        file_offsets[0] += split;
                        file_offsets[1] += blob.bytes - split;
                    } else {
                        auto* target = host[b] + at[std::size_t(b)];
                        at[std::size_t(b)] += blob.bytes;
                        std::memcpy(target, data.data(), data.size());
                        blob.pinned = target;
                        blob.pinned_region = reinterpret_cast<std::uintptr_t>(host[b]);
                    }
                    expert.push_back(std::move(blob));
                }
                layer.experts.push_back(std::move(expert));
            }
            layers.push_back(std::move(layer));
        }
        for (auto& file : output) { file.close(); }
        if (disk && !disk_reads.mirror.empty()) {
            std::filesystem::create_directories(disk_reads.mirror);
            for (const auto& path : paths) {
                std::filesystem::copy_file(path, disk_reads.mirror / path.filename(),
                                           std::filesystem::copy_options::overwrite_existing);
            }
        }
    }
};

int resident_preload(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    ExpertDeliveryOptions options;
    options.copy_kernel   = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 64ULL << 20;
    options.staging_bytes = 512ULL << 10; // force reuse of both halves inside one layer
    options.direct_bytes  = 512ULL << 10;
    options.disk          = disk_reads;
    options.suspendable   = !disk && vmm::granularity(device.device) != 0;
    Fixture fixture(disk, path);
    ExpertDelivery full(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    Fixture small_fixture(false, path);
    auto small_options        = options;
    small_options.cache_bytes = 6ULL << 20;
    small_options.suspendable = false;
    ExpertDelivery small(device.rank(0), {}, std::move(small_fixture.layers), small_options);
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts));
    profile[0][0] = 1;
    small.prime(&profile);
    const auto partial = small.stats();
    const void* held   = nullptr;
    CUDA_CHECK(cudaMemcpy(&held, small.tables(0), sizeof(held), cudaMemcpyDeviceToHost));
    std::array<ExpertDelivery*, 4> ranks{nullptr, &small, &full, &full};
    ExpertDelivery::preload_ranks(ranks);
    if (!full.fully_resident() || small.fully_resident() || small.preload_all()) { return 1; }
    const void* after = nullptr;
    CUDA_CHECK(cudaMemcpy(&after, small.tables(0), sizeof(after), cudaMemcpyDeviceToHost));
    if (!held || held != after || partial.admissions != 1 || small.stats().admissions != 1) {
        return 1;
    }
    std::uint64_t bytes = 0;
    for (int l = 0; l < kLayers; ++l) { bytes += kExperts * (kGu + kDown - 256 * l); }
    const auto before = full.stats();
    if (before.admissions != kLayers * kExperts || before.copied_bytes != bytes ||
        before.read_bytes != (disk ? bytes : 0) || !full.preload_all()) {
        return 1;
    }
    full.prime(&profile);
    full.prime(nullptr);
    if (!full.fully_resident() || full.stats().admissions != before.admissions ||
        full.stats().copied_bytes != bytes || full.stats().read_bytes != before.read_bytes) {
        return 1;
    }
    std::array<std::int32_t, kExperts> indices{};
    for (int i = 0; i < kExperts; ++i) { indices[i] = i; }
    DeviceBuffer ids(sizeof(indices)), failures(8), visited(8);
    ids.copy_from_host(indices.data(), sizeof(indices));
    failures.fill();
    visited.fill();
    for (int l = 0; l < kLayers; ++l) {
        inspect<<<kExperts, 128, 0, device.stream>>>(
            full.tables(l), static_cast<const std::int32_t*>(ids.p), kExperts, l,
            static_cast<unsigned long long*>(failures.p),
            static_cast<unsigned long long*>(visited.p));
    }
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, sizeof(bad));
    visited.copy_to_host(&count, sizeof(count));
    std::printf("resident preload %s: visited=%llu errors=%llu\n", disk_label(disk), count, bad);
    if (bad != 0 || count != kLayers * kExperts) { return 1; }
    if (options.suspendable) {
        full.release_device_backing();
        if (full.fully_resident() || full.preload_all()) { return 1; }
        full.restore_device_backing();
    } else {
        full.invalidate();
    }
    if (full.fully_resident() || !full.preload_all()) { return 1; }
    return full.stats().admissions != 2 * before.admissions ||
           full.stats().read_bytes != 2 * before.read_bytes;
}

int preload_error(DeviceContext& device, const std::filesystem::path& path) {
    ExpertDeliveryOptions options;
    options.copy_kernel   = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 64ULL << 20;
    options.staging_bytes = 512ULL << 10;
    options.disk.direct   = ExpertDirect::Off; // deterministic short read on every host
    Fixture healthy(false, path);
    ExpertDelivery other(device.rank(0), {}, std::move(healthy.layers), options);
    bool caught = false;
    {
        Fixture truncated(true, path);
        // Windows does not allow truncating a file held open by the delivery.
        // Fail in the last layer, after earlier layers have already launched transfers.
        const auto& file = truncated.paths.back();
        std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
        ExpertDelivery broken(device.rank(0), truncated.paths, std::move(truncated.layers),
                              options);
        std::array<ExpertDelivery*, 2> ranks{&broken, &other};
        try {
            ExpertDelivery::preload_ranks(ranks);
        } catch (const std::runtime_error& error) {
            std::printf("preload error propagated: %s\n", error.what());
            caught = true;
        }
        if (!caught || broken.fully_resident() || !other.fully_resident() ||
            broken.stats().admissions || broken.stats().read_bytes) {
            return 1;
        }
        // No partial table may be visible. A new read of a valid expert must not replay the
        // stale final extent or reuse an occupied slot from the failed preload.
        std::array<const void*, 4 * kExperts> table{};
        for (int l = 0; l < kLayers; ++l) {
            CUDA_CHECK(
                cudaMemcpy(table.data(), broken.tables(l), sizeof(table), cudaMemcpyDeviceToHost));
            for (const auto* entry : table) {
                if (entry != nullptr) { return 1; }
            }
        }
        std::vector<std::vector<std::uint64_t>> profile(kLayers,
                                                        std::vector<std::uint64_t>(kExperts));
        profile[0][0] = 1;
        broken.prime(&profile);
        if (broken.stats().admissions != 1 || broken.stats().read_bytes != kGu + kDown) {
            return 1;
        }
    }
    // Rebuild the failed delivery with a fresh, complete source, as on an executor restart.
    return resident_preload(device, true, path);
}

int run(DeviceContext& device, bool disk, std::uint64_t cache, const std::filesystem::path& path,
        bool shifting = false, std::uint64_t mix = 0) {
    Fixture fixture(disk, path, 256, mix);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes = cache;
    options.staging_bytes = 4096; // exercise repeated DMA half reuse inside one blob
    options.direct_bytes  = 4096;
    options.suspendable = true;
    options.map         = path / "expert-map";
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    const auto pass = [&] {
        for (int l = 0; l < kLayers; ++l) {
            const auto call = delivery.begin(l, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p), 256, mix);
            listed<<<1, 256, 0, device.stream>>>(call.cached_ids, kPairs, call.cached_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p), 256, mix);
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            CUDA_CHECK(cudaGetLastError());
        }
    };
    std::vector<std::int32_t> routes(kPairs);
    for (int i = 0; i < kPairs; ++i) { routes[i] = i % 5; }
    ids.copy_from_host(routes.data(), ids.bytes);
    pass(); // load all kernels before a captured GPU wait can run
    // As a family's start does: the warm-up's calls leave the map, which then agrees with the
    // requests' counts.
    delivery.drain();
    delivery.prime(nullptr);
    const auto warm_up = delivery.stats();
    std::vector<std::uint64_t> expected(kExperts, 0);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    pass();
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    constexpr int repeats = 12;
    for (int iteration = 0; iteration < repeats; ++iteration) {
        for (int p = 0; p < kPairs; ++p) {
            if (shifting) {
                // Narrow calls whose five experts move by three every replay, and a wide call every
                // fourth: once the cache is full, admissions and the tier's rounds evict experts of
                // every layer while the GPU reads the next call's cached pairs.
                routes[p] = iteration % 4 == 3 ? p % kExperts : (3 * iteration + p % 5) % kExperts;
            } else {
                routes[p] = iteration % 3 == 0 ? p % 5 : (p + iteration) % kExperts;
            }
        }
        for (const auto e : routes) { expected[std::size_t(e)] += iteration == 7 ? 2 : 1; }
        ids.copy_from_host(routes.data(), ids.bytes);
        CUDA_CHECK(cudaGraphLaunch(executable, device.stream));
        delivery.drain();
        if (iteration == 5) {
            const auto* addresses = delivery.tables(0);
            const auto bytes = delivery.state_backing_bytes();
            if (!bytes) { throw std::runtime_error("suspend did not account device backing"); }
            delivery.release_device_backing();
            delivery.restore_device_backing();
            if (delivery.tables(0) != addresses) {
                throw std::runtime_error("suspend changed graph table address");
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const auto stats = delivery.stats();
    const auto memory = delivery.memory();
    // Two of three replays route all sixteen experts of every layer (wide calls): without a cache
    // the next layer's bank is prefetched and reused; with one, wide calls promote by device copies.
    const bool ok = !bad && count == std::uint64_t(repeats + 1) * kLayers * kPairs &&
                    stats.routes == stats.hits + stats.misses && stats.misses &&
                    (cache ? stats.hits != 0 : stats.hits == 0) &&
                    (disk ? stats.read_bytes == stats.copied_bytes : stats.read_bytes == 0) &&
                    (cache ? memory.cache_bytes != 0 : memory.cache_bytes == 0) &&
                    memory.banks == 2 &&
                    (cache ? shifting || stats.promoted_bytes != 0
                           : stats.prefetched_layers != 0 && stats.bank_reuses != 0) &&
                    (!shifting || stats.evictions != 0);
    std::printf("%s%s%s cache=%llu bad=%llu pairs=%llu hits=%llu misses=%llu evictions=%llu "
                "admissions=%llu bank_reuses=%llu prefetched=%llu read=%llu copied=%llu "
                "promoted=%llu banks=%u %s\n",
                disk_label(disk), shifting ? " shifting" : "", mix ? " mixed" : "", (unsigned long long)cache, bad,
                count, (unsigned long long)stats.hits, (unsigned long long)stats.misses,
                (unsigned long long)stats.evictions, (unsigned long long)stats.admissions,
                (unsigned long long)stats.bank_reuses, (unsigned long long)stats.prefetched_layers,
                (unsigned long long)stats.read_bytes, (unsigned long long)stats.copied_bytes,
                (unsigned long long)stats.promoted_bytes, memory.banks, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Prompt spans (each layer's wide calls one after another, layer by layer) with four decode passes
// between them to lend the banks, no cache: the second span prefetches every layer after the first
// while the layer before it runs, through the decode pass, and a layer's repeated calls and its
// prefetched bank serve every miss.
int span_prefetch(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 0;
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer wide(kPairs * 4), narrow(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    std::vector<std::int32_t> routes(kPairs);
    for (int p = 0; p < kPairs; ++p) { routes[p] = p % kExperts; }
    wide.copy_from_host(routes.data(), wide.bytes);
    for (int p = 0; p < kPairs; ++p) { routes[p] = p % 5; }
    narrow.copy_from_host(routes.data(), narrow.bytes);
    const auto call = [&](int l, const DeviceBuffer& ids) {
        const auto* pairs = static_cast<const std::int32_t*>(ids.p);
        const auto c      = delivery.begin(l, pairs, kPairs, device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), c.cached_ids, kPairs, l,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        delivery.await(device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), c.missing_ids, kPairs, l,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        CUDA_CHECK(cudaGetLastError());
    };
    const auto span = [&] {
        for (int l = 0; l < kLayers; ++l) {
            for (int chunk = 0; chunk < 2; ++chunk) { call(l, wide); }
        }
    };
    const auto decode = [&] {
        for (int l = 0; l < kLayers; ++l) { call(l, narrow); }
    };
    span();
    for (int pass = 0; pass < 4; ++pass) { decode(); }
    delivery.drain();
    const auto before = delivery.stats();
    span();
    delivery.drain();
    const auto after = delivery.stats();
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const auto prefetched = after.prefetched_layers - before.prefetched_layers;
    const auto reuses     = after.bank_reuses - before.bank_reuses;
    const bool ok = !bad && before.lent_admissions != 0 && count == std::uint64_t(8) * kLayers * kPairs &&
                    prefetched == kLayers - 1 && reuses == std::uint64_t(2 * kLayers - 1) * kExperts;
    std::printf("%s span prefetch bad=%llu pairs=%llu prefetched=%llu bank_reuses=%llu %s\n",
                disk_label(disk), bad, count, (unsigned long long)prefetched,
                (unsigned long long)reuses, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// A routing profile fills the cache with the lowest of experts 0..7 of every layer, seeding the
// tier's counts with top_k; a prompt (a wide call) routing layer 0's experts 8..15 joins its routes to them. The
// next narrow call, routing the cached experts 0 and 1 only (no misses), settles the cache: with
// top_k the prompt's experts take layer 0's other slots, copied behind that call, so a call routing
// experts 8 and 9 finds them in the cache (its split read the table before they landed, so they
// count as misses that need no admission) and the next such call hits them. Without top_k nothing
// moves: a miss takes a slot only from the coldest experts as the last pass ended, and no pass has
// ended since prime(), so both calls routing experts 8 and 9 miss them.
int prompt_settle(DeviceContext& device, bool disk, std::uint32_t top_k,
                  const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 6ULL << 20;
    options.top_k         = top_k;
    options.tier          = {.every = 4, .decay = 0.75F};
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    // Expert e < 8 routed 100 - e times: a layer holds its lowest experts, the highest of them
    // coldest, so a settle replaces them highest first and never reaches 0 and 1.
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 1));
    for (auto& layer : profile) {
        for (int e = 0; e < 8; ++e) { layer[std::size_t(e)] = 100 - std::uint64_t(e); }
    }
    delivery.prime(&profile);
    const auto primed = delivery.memory();
    DeviceBuffer prompt(kPairs * 4), cached(kPairs * 4), reply(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    std::vector<std::int32_t> routes(kPairs);
    const auto fill = [&](DeviceBuffer& ids, int first, int count) {
        for (int p = 0; p < kPairs; ++p) { routes[p] = first + p % count; }
        ids.copy_from_host(routes.data(), ids.bytes);
    };
    fill(prompt, 8, 8);
    fill(cached, 0, 2);
    fill(reply, 8, 2);
    const auto call = [&](const DeviceBuffer& ids) {
        const auto* pairs = static_cast<const std::int32_t*>(ids.p);
        const auto c      = delivery.begin(0, pairs, kPairs, device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(0), c.cached_ids, kPairs, 0,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        delivery.await(device.stream);
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(0), c.missing_ids, kPairs, 0,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
    };
    call(prompt);
    const auto before_cached = delivery.stats();
    call(cached);
    const auto settled = delivery.stats() - before_cached;
    const auto before_first = delivery.stats();
    call(reply);
    const auto first = delivery.stats() - before_first;
    const auto before_reply = delivery.stats();
    call(reply);
    const auto answered = delivery.stats() - before_reply;
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    // Every layer holds about as many slots as any other; the call routing 0 and 1 keeps theirs.
    const std::uint64_t per_layer = primed.cache_slots / kLayers;
    const bool placed = top_k != 0 ? settled.admissions >= 2 && answered.hits == 2 &&
                                         answered.misses == 0
                                   : settled.admissions == 0 && answered.hits == 0 &&
                                         answered.misses == 2;
    const bool ok = !bad && count == 4ULL * kPairs && per_layer >= 4 && per_layer < 8 &&
                    settled.hits == 2 && settled.misses == 0 && first.misses == 2 &&
                    first.admissions == 0 && placed;
    std::printf("%s prompt settle top_k=%u bad=%llu pairs=%llu slots=%u settled %llu, first reply "
                "admitted %llu, next reply hits=%llu misses=%llu %s\n",
                disk_label(disk), top_k, bad, count, primed.cache_slots,
                (unsigned long long)settled.admissions, (unsigned long long)first.admissions,
                (unsigned long long)answered.hits, (unsigned long long)answered.misses,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// A round swaps an expert that a lent slot holds into the full cache while narrow calls keep
// routing it beside a new miss each pass. A call's cached pairs read the table as its split found
// it, so the expert's lent slot keeps its bytes for the whole call that routes it, whenever its
// copy lands; a wide call then finds it in the cache.
int lent_landing(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 3 * kLayers * (kGu + kDown + 2 * kTail + 512);
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    options.tier.every    = 1; // a round at every pass
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    const int slots = int(delivery.memory().cache_slots) / kLayers;
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8), split_table(4 * kExperts * sizeof(void*));
    failures.fill();
    visited.fill();
    const auto* pairs = static_cast<const std::int32_t*>(ids.p);
    std::vector<std::int32_t> routes;
    // One call of `layer` over `experts`, a pair each; its cached pairs are inspected through the
    // table as the call's split read it (the table the preceding drained call left).
    const auto call = [&](int layer, std::vector<std::int32_t> experts) {
        routes = std::move(experts);
        ids.copy_from_host(routes.data(), routes.size() * 4);
        const int n = int(routes.size());
        CUDA_CHECK(cudaMemcpyAsync(split_table.p, delivery.tables(layer), split_table.bytes,
                                   cudaMemcpyDeviceToDevice, device.stream));
        const auto c = delivery.begin(layer, pairs, std::uint32_t(n), device.stream);
        delivery.await(device.stream);
        inspect<<<n, 32, 0, device.stream>>>(static_cast<const void* const*>(split_table.p),
            c.cached_ids, n, layer, static_cast<unsigned long long*>(failures.p),
            static_cast<unsigned long long*>(visited.p));
        inspect<<<n, 32, 0, device.stream>>>(delivery.tables(layer), c.missing_ids, n, layer,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        CUDA_CHECK(cudaGetLastError());
        delivery.drain();
        std::vector<std::int32_t> cached(kExperts + 1);
        CUDA_CHECK(cudaMemcpy(cached.data(), c.cached_experts, cached.size() * 4, cudaMemcpyDeviceToHost));
        return cached;
    };
    std::vector<std::int32_t> held(slots);
    for (int e = 0; e < slots; ++e) { held[e] = e; }
    // Two passes fill both layers' slots; from the third the banks are lent, and layer 1's expert
    // x takes a free lent slot before any expert leaves the cache.
    const int x = slots;
    for (int pass = 0; pass < 2; ++pass) {
        call(0, held);
        call(1, held);
    }
    call(0, held);
    call(1, {x});
    const auto before = delivery.stats();
    // Then x and a new miss y each pass, while the held experts cool: a round swaps x in.
    int bad_steps = 0;
    for (int y = x + 1; y < kExperts; ++y) {
        call(0, held);
        call(1, {x, y});
    }
    const auto rounds = delivery.stats() - before;
    std::vector<std::int32_t> wide(kExperts);
    for (int e = 0; e < kExperts; ++e) { wide[e] = e; }
    const auto cached = call(1, wide);
    const bool in_cache = std::find(cached.begin() + 1, cached.begin() + 1 + cached[0], x) !=
                          cached.begin() + 1 + cached[0];
    if (slots < 1 || 2 * (slots + 1) > kExperts) { ++bad_steps; }
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const bool ok = !bad_steps && !bad && rounds.admissions != 0 && rounds.lent_admissions != 0 &&
                    in_cache;
    std::printf("%s lent landing slots=%d bad=%llu pairs=%llu round_admissions=%llu "
                "lent_admissions=%llu x_cached=%d %s\n",
                disk_label(disk), slots, bad, count, (unsigned long long)rounds.admissions,
                (unsigned long long)rounds.lent_admissions, int(in_cache), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int failure_control(DeviceContext& device, const std::filesystem::path& path, bool omit_wait) {
    Fixture fixture(true, path);
    // Keep the original extents but shorten the file before opening read handles: Windows
    // share-read handles forbid resize_file. The first service read still fails asynchronously
    // and must release the GPU wait without publishing an incomplete expert.
    if (!omit_wait) { std::filesystem::resize_file(fixture.paths.front(), 0); }
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes = 0;
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    std::vector<std::int32_t> routes(kPairs, -1);
    ids.copy_from_host(routes.data(), ids.bytes);
    // Load inspect before an asynchronous transfer can start.
    inspect<<<1, 32, 0, device.stream>>>(delivery.tables(0), static_cast<const std::int32_t*>(ids.p),
        1, 0, static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::fill(routes.begin(), routes.end(), 0);
    ids.copy_from_host(routes.data(), ids.bytes);
    const auto call = delivery.begin(0, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
    if (omit_wait) {
        inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(0), call.missing_ids, kPairs, 0,
            static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
        delivery.await(device.stream);
        delivery.drain();
        unsigned long long bad = 0;
        failures.copy_to_host(&bad, 8);
        std::printf("positive control without ready dependency: %llu mismatches\n", bad);
        return bad ? 1 : 0; // this intentionally broken execution must fail
    }
    try { delivery.await(device.stream); }
    catch (const std::exception&) {
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::puts("truncated source: error propagated and GPU wait released PASS");
        return 0;
    }
    std::puts("FAIL truncated source was accepted");
    return 1;
}

int admission_boundaries(DeviceContext& device) {
    PinnedHostBuffer source(256);
    std::memset(source.data(), 0, source.size());
    ExpertDeliveryLayer layer;
    layer.experts = {{ExpertBlob{.pinned = source.data(), .bytes = 256}}};
    layer.aliases = {{0, 0}};
    for (const bool suspendable : {false, true}) {
        ExpertDeliveryOptions options;
        options.copy_kernel = copy_kernel;
        options.pair_capacity = 1;
        options.suspendable = suspendable;
        options.banks = 1;
        // Every miss needs a layer bank: with nothing available it is refused before allocation.
        options.keep_free_bytes = std::numeric_limits<std::uint64_t>::max();
        options.cache_bytes = 0;
        options.residents   = expert_residents(3ULL << 30, 1ULL << 30);
        bool rejected = false;
        try { ExpertDelivery delivery(device.rank(0), {}, {layer}, options); }
        catch (const DeviceMemoryExhausted& error) {
            const std::string what = error.what();
            // The error names the device it ran short on and what its owner placed there.
            rejected = what.find("expert delivery: a layer bank") == 0 &&
                       what.find("CUDA device " + std::to_string(device.device) + " (") !=
                           std::string::npos &&
                       what.find(", 3072 MiB of weights, 1024 MiB of attention caches and "
                                 "states among them") != std::string::npos;
            if (!rejected) { throw std::runtime_error(what); }
        }
        if (!rejected) { throw std::runtime_error("a layer bank consumed the reserved budget"); }
        // The exact zero-cache boundary remains valid, both explicitly and automatically.
        options.residents.clear();
        options.keep_free_bytes = 0;
        std::uint64_t mandatory_backing = 0;
        {
            ExpertDelivery delivery(device.rank(0), {}, {layer}, options);
            if (delivery.memory().cache_bytes || delivery.memory().banks != 1) {
                throw std::runtime_error("zero cache allocated backing");
            }
            mandatory_backing = delivery.state_backing_bytes();
        }
        // With available room, report the physical size of a sub-granule slot, not its 256-byte
        // logical size.
        options.cache_bytes = 256;
        {
            ExpertDelivery delivery(device.rank(0), {}, {layer}, options);
            const auto granule = suspendable ? vmm::granularity(device.device) : 1;
            const auto expected = (256 + granule - 1) / granule * granule;
            if (delivery.memory().cache_bytes != expected || delivery.memory().cache_slots != 1) {
                throw std::runtime_error("sub-granule cache did not report its physical backing");
            }
        }
#ifndef _WIN32
        // Linux pinned buffers do not consume device backing. Use the observed mandatory
        // footprint, without assuming its allocation layout, to leave 256 bytes for the cache.
        // The logical slot fits; its VMM granule must be refused, and auto must choose zero.
        if (suspendable) {
            const auto granule = vmm::granularity(device.device);
            if (granule > 256) {
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                if (free <= mandatory_backing + granule) {
                    throw std::runtime_error("insufficient free memory for cache admission boundary test");
                }
                options.keep_free_bytes = free - mandatory_backing - 256;
                rejected = false;
                try { ExpertDelivery delivery(device.rank(0), {}, {layer}, options); }
                catch (const std::invalid_argument& error) {
                    const std::string what = error.what();
                    rejected = what.find("has only 256 bytes left") != std::string::npos &&
                               what.find("for layer banks and ") != std::string::npos &&
                               what.find("for metadata") != std::string::npos &&
                               what.find("uses 0 bytes for layer banks") == std::string::npos;
                    if (!rejected) { throw std::runtime_error(error.what()); }
                }
                if (!rejected) { throw std::runtime_error("VMM cache rounding consumed the reserve"); }
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                options.keep_free_bytes = free - mandatory_backing - (granule - 1);
                options.cache_bytes.reset();
                ExpertDelivery delivery(device.rank(0), {}, {layer}, options);
                if (delivery.memory().cache_bytes) {
                    throw std::runtime_error("auto cache rounded past its physical remainder");
                }
            }
        }
#endif
        std::printf("cache admission suspendable=%d bank reject, zero/auto accept, "
                    "physical rounding PASS\n", int(suspendable));
    }
    return 0;
}

// Two layers of twelve experts with a four-slot cache, every call narrow: misses fill the free
// slots; once they are full, a miss takes the slot of the coldest expert of either layer, by routes
// and age, that its call does not route.
int tier_policy(DeviceContext& device) {
    constexpr int experts = 12, slots = 4;
    std::vector<std::unique_ptr<PinnedHostBuffer>> sources;
    std::vector<ExpertDeliveryLayer> layers(2);
    for (auto& layer : layers) {
        layer.aliases = {{0, 0}};
        sources.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(experts) * 256));
        std::memset(sources.back()->data(), 0, sources.back()->size());
        for (int e = 0; e < experts; ++e) {
            auto* data = static_cast<std::byte*>(sources.back()->data()) + std::size_t(e) * 256;
            layer.experts.push_back({ExpertBlob{.pinned = data,
                .pinned_region = reinterpret_cast<std::uintptr_t>(sources.back()->data()), .bytes = 256}});
        }
    }
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = 64;
    options.cache_bytes = slots * 256;
    options.lend_banks    = false;
    options.tier.every    = 0; // admissions only
    ExpertDelivery delivery(device.rank(0), {}, layers, options);
    if (delivery.memory().cache_slots != slots) { throw std::runtime_error("tier: slot count"); }
    DeviceBuffer ids(64 * 4);
    const auto call = [&](int layer, const std::vector<std::int32_t>& routed) {
        ids.copy_from_host(routed.data(), routed.size() * 4);
        (void)delivery.begin(layer, static_cast<const std::int32_t*>(ids.p), std::uint32_t(routed.size()),
                             device.stream);
        delivery.await(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
        return delivery.stats();
    };
    int failures = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("tier policy: %s\n", what);
            ++failures;
        }
    };
    // Pass 1 fills the four slots.
    call(0, {0, 1});
    auto stats = call(1, {0, 1});
    expect(stats.admissions == 4 && stats.evictions == 0, "free slots take every miss");
    // Pass 2 routes layer 0's experts again: a new one takes the slot of layer 1's expert 0.
    call(0, {0, 1});
    stats = call(0, {2});
    expect(stats.evictions == 1 && stats.admissions == 5, "a miss takes the coldest slot");
    auto after = call(1, {1});
    expect(after.hits - stats.hits == 1 && after.evictions == 1, "one expert left");
    // Pass 3: every expert layer 0 holds was routed in this pass, expert 2 the fewest times, and
    // layer 1's call routes its own expert 1.
    stats = call(0, {0, 1, 2});
    expect(stats.hits - after.hits == 3, "the admitted expert hits");
    after = call(1, {1, 9});
    expect(after.hits - stats.hits == 1 && after.evictions == 2 && after.admissions == 6,
           "a miss never takes a slot of its call's experts");
    stats = call(0, {0, 1});
    expect(stats.hits - after.hits == 2, "the experts routed more often stay");
    stats = call(1, {1, 9});
    expect(stats.hits - after.hits == 4 && stats.evictions == 2, "layer 1 holds its two");
    std::printf("tier policy admissions=%llu evictions=%llu hits=%llu %s\n",
                (unsigned long long)stats.admissions, (unsigned long long)stats.evictions,
                (unsigned long long)stats.pair_hits, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

// The CPU's products partition a call with the cache and the copies, a narrow or a wide one (half
// the layer's experts or more, a decode round of many requests): every pair is cached,
// missing or computed on the CPU, which reads each expert's stored bytes (pinned or from the
// files) and the call's inputs, joined in order; and a routing profile seeds the cache, so the
// first call of its experts hits.
class PairEcho final : public ExpertCpuProducts {
public:
    bool supports(std::size_t) const override { return true; }

    Done compute(const Work& work) override {
        auto* out = reinterpret_cast<std::int32_t*>(work.products);
        const auto* inputs = reinterpret_cast<const std::int32_t*>(work.inputs);
        for (std::size_t p = 0; p < work.ids.size(); ++p) {
            out[p] = -1;
            if (inputs[p] != work.ids[p]) { ++bad; }
            for (std::size_t i = 0; i < work.experts.size(); ++i) {
                if (work.experts[i] == work.ids[p]) { out[p] = work.ids[p]; }
            }
        }
        for (std::size_t i = 0; i < work.experts.size(); ++i) {
            for (int b = 0; b < 2; ++b) {
                const auto bytes = b ? kDown - std::uint64_t(work.layer) * 256 : kGu;
                const auto* data = reinterpret_cast<const unsigned char*>(work.blobs[i][std::size_t(b)]);
                for (const std::uint64_t at : {std::uint64_t(0), bytes / 2, bytes - 1}) {
                    if (data[at] != signature(int(work.layer), work.experts[i], b, at)) { ++bad; }
                }
            }
        }
        ++calls;
        return {work.ids.size() * 4, 1.0};
    }
    std::uint64_t bad = 0, calls = 0;
};

__global__ void partition(const std::int32_t* ids, const std::int32_t* cached, const std::int32_t* missing,
                          const std::int32_t* products, const std::int32_t* cpu, int pairs,
                          unsigned long long* failures, unsigned long long* cpu_pairs) {
    const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= pairs) { return; }
    const int e = ids[p];
    const bool c = cached[p] >= 0, m = missing[p] >= 0, u = *cpu != 0 && products[p] >= 0;
    if (int(c) + int(m) + int(u) != 1 || (c && cached[p] != e) || (m && missing[p] != e) ||
        (u && products[p] != e)) {
        atomicAdd(failures, 1ull);
    }
    if (u) { atomicAdd(cpu_pairs, 1ull); }
}

// With every miss on the CPU, only the profile and the tier's rounds fill the cache. Wide calls
// (`routed` ten of the sixteen experts) leave the CPU its share too and bring in no other layer's
// bank.
int cpu_share(DeviceContext& device, bool disk, double share, const std::filesystem::path& path,
              int routed = 6, std::uint64_t staging_bytes = 0) {
    Fixture fixture(disk, path);
    PairEcho echo;
    ExpertDeliveryOptions options;
    if (staging_bytes != 0) { options.staging_bytes = staging_bytes; }
    options.copy_kernel = copy_kernel;
    options.disk              = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes = 6ULL << 20;
    options.cpu.products = &echo;
    options.cpu.input_bytes = kPairs * 4;
    options.cpu.product_bytes = kPairs * 4;
    options.cpu.share = share;
    options.cpu.threads = 2;
    options.map         = path / "expert-map";
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    // A profile of layer 0's experts 0..2 seeds the cache.
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    profile[0] = {9, 8, 7};
    profile[0].resize(kExperts, 0);
    delivery.prime(&profile);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8), cpu_pairs(8);
    failures.fill();
    visited.fill();
    cpu_pairs.fill();
    std::vector<std::int32_t> routes(kPairs);
    std::vector<std::uint64_t> expected(kExperts, 0);
    std::uint64_t seeded_hits = 0;
    for (int iteration = 0; iteration < 8; ++iteration) {
        // Narrow calls of six experts or wide calls of ten, one shifted each time.
        for (int p = 0; p < kPairs; ++p) {
            routes[p] = (iteration + p % routed) % kExperts;
            ++expected[std::size_t(routes[p])];
        }
        ids.copy_from_host(routes.data(), ids.bytes);
        for (int l = 0; l < kLayers; ++l) {
            const auto before = delivery.stats();
            // The ids as three inputs, which the CPU reads joined.
            const auto* id          = static_cast<const std::int32_t*>(ids.p);
            const std::size_t third = kPairs / 3;
            const ExpertDelivery::Input inputs[3]{{id, third * 4},
                                                  {id + third, third * 4},
                                                  {id + 2 * third, (kPairs - 2 * third) * 4}};
            const auto call = delivery.begin(l, id, kPairs, device.stream, {inputs, 3});
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            // Without the CPU's experts: the list the host rewrote.
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            partition<<<kPairs / 256, 256, 0, device.stream>>>(
                static_cast<const std::int32_t*>(ids.p), call.cached_ids, call.missing_ids,
                static_cast<const std::int32_t*>(call.products), call.cpu, kPairs,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(cpu_pairs.p));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            delivery.drain();
            if (iteration == 0 && l == 0) { seeded_hits = delivery.stats().hits - before.hits; }
        }
    }
    unsigned long long bad = 0, computed = 0;
    failures.copy_to_host(&bad, 8);
    cpu_pairs.copy_to_host(&computed, 8);
    const auto stats = delivery.stats();
    // Seeded experts 0..2 of layer 0 serve six routed experts' calls; with every miss on the CPU,
    // more hits come only from slots a round filled (narrow calls teach the tier, wide ones do not).
    const bool wide = 2 * routed >= kExperts;
    const bool ok = !bad && !echo.bad && echo.calls != 0 && computed == stats.cpu_pairs &&
                    stats.cpu_experts != 0 && seeded_hits == 3 &&
                    (wide ? stats.prefetched_layers == 0 : share < 1 || stats.hits > 6) &&
                    delivery.cpu_description().find("2 ") == 0 &&
                    map_matches(options.map, stats, expected);
    std::printf(
        "%s cpu share %.1f %s bad=%llu echo_bad=%llu cpu_experts=%llu cpu_pairs=%llu hits=%llu "
        "seeded_hits=%llu prefetched=%llu %s\n",
        disk_label(disk), share, wide ? "wide" : "narrow", bad, (unsigned long long)echo.bad,
        (unsigned long long)stats.cpu_experts, computed, (unsigned long long)stats.hits,
        (unsigned long long)seeded_hits, (unsigned long long)stats.prefetched_layers,
        ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// An elastic cache of one pool under a graph captured before it changes: narrow passes over
// experts 0..4 of every layer (four times) and 5..7 (once) fill it; giving back all but two
// granules keeps the most routed experts that fit; giving back everything leaves every expert to
// the banks; growing takes the slots back. Every replay reads every pair's bytes.
int elastic_cache(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    // Every layer's slots alike, so the cache is one pool of interchangeable slots.
    Fixture fixture(disk, path, 0);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 64ULL << 20; // every expert
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    options.suspendable   = true;
    options.elastic       = true;
    options.lend_banks    = false; // the banks serve every miss the cache's slots do not hold
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    if (delivery.preload_all() || delivery.fully_resident()) { return 1; }
    constexpr std::uint64_t slot = 131584 + 98816; // each blob and its tail, 256-byte aligned
    const std::uint64_t granule  = vmm::granularity(device.device);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    const auto pass = [&] {
        for (int l = 0; l < kLayers; ++l) {
            const auto call = delivery.begin(l, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            listed<<<1, 256, 0, device.stream>>>(call.cached_ids, kPairs, call.cached_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(
                delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p),
                static_cast<unsigned long long*>(visited.p), 0);
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            CUDA_CHECK(cudaGetLastError());
        }
    };
    std::vector<std::int32_t> routes(kPairs);
    const auto route = [&](int first, int count) {
        for (int p = 0; p < kPairs; ++p) { routes[p] = first + p % count; }
        ids.copy_from_host(routes.data(), ids.bytes);
    };
    route(0, 5);
    pass();
    delivery.drain();
    delivery.prime(nullptr);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    pass();
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    int replays = 0;
    const auto replay = [&](int first, int count) {
        route(first, count);
        const auto before = delivery.stats();
        CUDA_CHECK(cudaGraphLaunch(executable, device.stream));
        delivery.drain();
        ++replays;
        return delivery.stats() - before;
    };
    int bad_steps = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("elastic cache: %s\n", what);
            ++bad_steps;
        }
    };
    for (int i = 0; i < 4; ++i) { replay(0, 5); }
    replay(5, 3);
    const auto full = delivery.memory();
    expect(full.cache_slots == kLayers * kExperts, "the cache holds every expert");
    // All but two granules go back.
    const auto freed = delivery.shrink_cache(full.cache_bytes - 2 * granule);
    const auto kept = delivery.memory();
    const auto keep = std::min<std::uint64_t>(full.cache_slots, 2 * granule / slot);
    expect(freed == full.cache_bytes - 2 * granule && kept.cache_bytes == 2 * granule &&
           kept.cache_slots == keep, "shrinking keeps the slots of two granules");
    // The hottest experts stayed: experts 0..4 of the four layers, as many as fit.
    const auto hot = replay(0, 5);
    expect(hot.hits == std::min<std::uint64_t>(keep, kLayers * 5), "the most routed experts stay");
    delivery.shrink_cache(std::uint64_t(1) << 40);
    expect(delivery.memory().cache_slots == 0 && delivery.memory().cache_bytes == 0,
           "everything goes back");
    const auto empty = replay(0, 5);
    expect(empty.hits == 0 && empty.misses == kLayers * 5, "an empty cache serves from the banks");
    // Then the second bank goes too, never the last.
    const auto bank = full.bank_bytes / 2;
    expect(full.banks == 2 && delivery.make_room(bank) == bank && delivery.make_room(1) == 0 &&
               delivery.memory().banks == 1 && delivery.memory().bank_bytes == bank,
           "an empty cache makes room with its second bank");
    const auto one = replay(0, 5);
    expect(one.hits == 0 && one.misses == kLayers * 5, "one bank serves every miss");
    const auto grown = delivery.grow_cache();
    expect(grown == bank + full.cache_bytes &&
               delivery.memory().cache_slots == kLayers * kExperts && delivery.memory().banks == 2,
           "growing takes both back");
    {
        // What the bank frees beyond the request stays in slots, and the bank returns from free
        // memory that comes in pieces smaller than it is.
        const auto wanted = full.cache_bytes + 1;
        const auto room   = delivery.make_room(wanted);
        const auto fewer  = delivery.memory();
        expect(room >= wanted && room < wanted + granule && fewer.banks == 1 && fewer.cache_slots != 0,
               "the slots keep what the bank frees beyond the request");
        replay(0, 5);
        const auto piece = [&] {
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            delivery.set_keep_free_bytes(free - granule - granule / 2);
            delivery.grow_cache();
            return delivery.memory();
        };
        const auto first = piece();
        expect(first.banks == 1 && first.cache_slots > fewer.cache_slots, "a piece becomes slots");
        const auto second = piece();
        expect(second.banks == 2 && second.cache_slots != 0 && second.cache_slots < first.cache_slots,
               "with enough of them the bank returns");
        replay(0, 5);
        delivery.set_keep_free_bytes(options.keep_free_bytes);
        delivery.grow_cache();
        expect(delivery.memory().cache_slots == kLayers * kExperts && delivery.memory().banks == 2,
               "and the slots again");
    }
    {
        // Idle memory changes hands: the slots pay only for what the device lacks.
        const auto held = delivery.memory().cache_bytes;
        expect(delivery.give_way(granule) == 0 && delivery.memory().cache_bytes == held,
               "free memory spares the slots");
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        delivery.set_keep_free_bytes(total);
        const auto given = delivery.give_way(granule);
        expect(given >= granule && delivery.memory().cache_bytes == held - given,
               "without any the slots give way");
        delivery.set_keep_free_bytes(options.keep_free_bytes);
        delivery.grow_cache();
        expect(delivery.memory().cache_slots == kLayers * kExperts, "and come back");
    }
    // A copy that has not landed when the next call starts serves only a later one.
    for (int i = 0; i < 4; ++i) { replay(0, 5); }
    const auto again = replay(0, 5);
    expect(again.hits == kLayers * 5, "the grown slots fill and hit");
    const auto* addresses = delivery.tables(0);
    delivery.release_device_backing();
    delivery.restore_device_backing();
    expect(delivery.tables(0) == addresses && delivery.memory().cache_slots == kLayers * kExperts,
           "suspend keeps the grown cache");
    replay(5, 3);
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const bool ok = !bad_steps && !bad && count == std::uint64_t(replays + 1) * kLayers * kPairs;
    std::printf("%s elastic cache keep=%llu hot_hits=%llu bad=%llu pairs=%llu %s\n",
                disk_label(disk), (unsigned long long)keep, (unsigned long long)hot.hits, bad,
                count, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
// Lent banks under a captured graph, with no cache: narrow passes over five experts of every layer
// lend both banks after two passes, and their misses then stay in lent slots and hit; a wide pass
// takes the banks back, reading every expert's bytes; narrow passes lend them again. Every replay
// reads every pair's bytes.
int lent_banks(DeviceContext& device, bool disk, const std::filesystem::path& path) {
    Fixture fixture(disk, path);
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.disk          = disk_reads;
    options.pair_capacity = kPairs;
    options.cache_bytes   = 0;
    options.staging_bytes = 4096;
    options.direct_bytes  = 4096;
    options.suspendable   = true;
    ExpertDelivery delivery(device.rank(0), fixture.paths, std::move(fixture.layers), options);
    DeviceBuffer ids(kPairs * 4), failures(8), visited(8);
    failures.fill();
    visited.fill();
    const auto pass = [&] {
        for (int l = 0; l < kLayers; ++l) {
            const auto call = delivery.begin(l, static_cast<const std::int32_t*>(ids.p), kPairs, device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.cached_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            listed<<<1, 256, 0, device.stream>>>(call.cached_ids, kPairs, call.cached_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            delivery.await(device.stream);
            inspect<<<kPairs, 32, 0, device.stream>>>(delivery.tables(l), call.missing_ids, kPairs, l,
                static_cast<unsigned long long*>(failures.p), static_cast<unsigned long long*>(visited.p));
            listed<<<1, 256, 0, device.stream>>>(call.missing_ids, kPairs, call.missing_experts,
                                                 static_cast<unsigned long long*>(failures.p));
            CUDA_CHECK(cudaGetLastError());
        }
    };
    std::vector<std::int32_t> routes(kPairs);
    const auto route = [&](int first, int count) {
        for (int p = 0; p < kPairs; ++p) { routes[p] = (first + p % count) % kExperts; }
        ids.copy_from_host(routes.data(), ids.bytes);
    };
    route(0, 5);
    pass();
    delivery.drain();
    delivery.prime(nullptr);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    pass();
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    int replays = 0;
    const auto replay = [&](int first, int count) {
        route(first, count);
        const auto before = delivery.stats();
        CUDA_CHECK(cudaGraphLaunch(executable, device.stream));
        delivery.drain();
        ++replays;
        return delivery.stats() - before;
    };
    int bad_steps = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("lent banks: %s\n", what);
            ++bad_steps;
        }
    };
    replay(0, 5);
    replay(0, 5);
    expect(delivery.memory().lent_slots == 0, "two narrow passes lend nothing");
    const auto lending = replay(0, 5);
    const auto lent = delivery.memory().lent_slots;
    expect(lent >= kExperts && lending.lent_admissions == kLayers * 5,
           "the third narrow pass lends both banks and its misses enter them");
    const auto held = replay(0, 5);
    expect(held.hits == kLayers * 5 && held.misses == 0, "lent slots hit");
    const auto moved = replay(3, 5);
    expect(moved.misses == kLayers * 3 && moved.lent_admissions == kLayers * 3,
           "new experts enter free lent slots");
    const auto wide = replay(0, kExperts);
    expect(wide.hits == 0 && delivery.memory().lent_slots == 0 && wide.lent_evictions != 0,
           "a wide pass reads lent slots as misses and takes the banks back");
    replay(0, 5);
    replay(0, 5);
    const auto again = replay(0, 5);
    expect(delivery.memory().lent_slots == lent && again.hits == kLayers * 5,
           "narrow passes lend the banks again");
    const auto* addresses = delivery.tables(0);
    delivery.release_device_backing();
    delivery.restore_device_backing();
    expect(delivery.tables(0) == addresses && delivery.memory().lent_slots == 0,
           "suspend returns the banks");
    replay(5, 5);
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    unsigned long long bad = 0, count = 0;
    failures.copy_to_host(&bad, 8);
    visited.copy_to_host(&count, 8);
    const auto stats = delivery.stats();
    const bool ok = !bad_steps && !bad && count == std::uint64_t(replays + 1) * kLayers * kPairs;
    std::printf(
        "%s lent banks slots=%u lent_admissions=%llu lent_evictions=%llu bad=%llu pairs=%llu %s\n",
        disk_label(disk), lent, (unsigned long long)stats.lent_admissions,
        (unsigned long long)stats.lent_evictions, bad, count, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Every pair's expert at its table entry: its first, middle and last byte of blob 0.
__global__ void sampled(const void* const* table, const std::int32_t* ids, int pairs, int layer,
                        std::uint64_t even, std::uint64_t odd, unsigned long long* failures) {
    const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= pairs || ids[p] < 0) { return; }
    const auto* data = static_cast<const unsigned char*>(table[ids[p]]);
    if (!data) {
        atomicAdd(failures, 1ull);
        return;
    }
    const std::uint64_t bytes = ids[p] % 2 ? odd : even; // by the expert's number
    const std::uint64_t at[3]{0, bytes / 2, bytes - 1};
    for (const auto a : at) {
        if (data[a] != signature(layer, ids[p], 0, a)) { atomicAdd(failures, 1ull); }
    }
}

// Experts of two sizes, 64 per layer: 64 KiB in layers 0 and 1 and 32 KiB in layers 2 and 3, or
// with `mixed` 32 KiB for the even experts of every layer and 64 KiB for the odd ones. The cache
// gives both sizes slots for the same share of their experts, and an expert enters only a slot of
// its size. An explicit cache of eight slots per layer holds 32 slots where slots of the largest
// expert would hold 24; once every layer's eight experts fill them, a miss of layer 2 takes a slot
// of its own pool and the experts of the other size keep theirs. An elastic cache of every expert
// gives back at least what is asked and keeps each layer's routed experts; it gives back
// everything and takes it again. Every pair reads its expert's bytes, in calls of every expert too.
int slot_pools(DeviceContext& device, bool mixed) {
    constexpr int layer_count = 4, experts = 64;
    const auto size = [mixed](int layer, int expert) {
        return std::uint64_t((mixed ? expert % 2 != 0 : layer < 2) ? 65536 : 32768);
    };
    std::vector<std::unique_ptr<PinnedHostBuffer>> sources;
    std::vector<ExpertDeliveryLayer> layers(layer_count);
    for (int l = 0; l < layer_count; ++l) {
        auto& layer   = layers[std::size_t(l)];
        layer.aliases = {{0, 0}};
        std::uint64_t total = 0;
        for (int e = 0; e < experts; ++e) { total += size(l, e); }
        sources.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(total)));
        auto* base = static_cast<std::byte*>(sources.back()->data());
        auto* data = base;
        for (int e = 0; e < experts; ++e) {
            for (std::uint64_t at = 0; at < size(l, e); ++at) {
                data[at] = std::byte(signature(l, e, 0, at));
            }
            layer.experts.push_back(
                {ExpertBlob{.pinned        = data,
                            .pinned_region = reinterpret_cast<std::uintptr_t>(base),
                            .bytes         = size(l, e)}});
            data += size(l, e);
        }
    }
    int failures      = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("slot pools: %s\n", what);
            ++failures;
        }
    };
    DeviceBuffer ids(64 * 4), bad(8);
    bad.fill();
    const auto run_call = [&](ExpertDelivery& delivery, int layer,
                              const std::vector<std::int32_t>& routed) {
        ids.copy_from_host(routed.data(), routed.size() * 4);
        const auto before = delivery.stats();
        const auto call =
            delivery.begin(std::size_t(layer), static_cast<const std::int32_t*>(ids.p),
                           std::uint32_t(routed.size()), device.stream);
        sampled<<<1, 64, 0, device.stream>>>(delivery.tables(std::size_t(layer)), call.cached_ids,
                                             int(routed.size()), layer, size(layer, 0),
                                             size(layer, 1),
                                             static_cast<unsigned long long*>(bad.p));
        delivery.await(device.stream);
        sampled<<<1, 64, 0, device.stream>>>(delivery.tables(std::size_t(layer)), call.missing_ids,
                                             int(routed.size()), layer, size(layer, 0),
                                             size(layer, 1),
                                             static_cast<unsigned long long*>(bad.p));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
        return delivery.stats() - before;
    };
    const std::vector<std::int32_t> eight{0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<std::int32_t> every(experts);
    for (int e = 0; e < experts; ++e) { every[std::size_t(e)] = e; }
    const auto pass = [&](ExpertDelivery& delivery) {
        ExpertDeliveryStats total;
        for (int l = 0; l < layer_count; ++l) { total = total + run_call(delivery, l, eight); }
        return total;
    };
    {
        ExpertDeliveryOptions options;
        options.copy_kernel = copy_kernel;
        options.pair_capacity = 64;
        options.cache_bytes   = 16 * 65536 + 16 * 32768;
        options.lend_banks    = false;
        options.tier.every    = 0; // admissions only
        ExpertDelivery delivery(device.rank(0), {}, layers, options);
        expect(delivery.memory().cache_slots == 32, "sixteen slots of each size");
        expect(pass(delivery).admissions == 32, "every layer's eight experts enter free slots");
        expect(pass(delivery).hits == 32, "and hit");
        // Of layer 2: 32 KiB, or with mixed layers 64 KiB.
        const auto miss = run_call(delivery, 2, {9});
        expect(miss.admissions == 1 && miss.evictions == 1, "a miss takes a slot");
        ExpertDeliveryStats others, own;
        if (mixed) {
            for (int l = 0; l < layer_count; ++l) {
                others = others + run_call(delivery, l, {0, 2, 4, 6});
            }
            for (int l = 0; l < layer_count; ++l) {
                own = own + run_call(delivery, l, {1, 3, 5, 7});
            }
        } else {
            for (int l = 0; l < 2; ++l) { others = others + run_call(delivery, l, eight); }
            for (int l = 2; l < 4; ++l) { own = own + run_call(delivery, l, eight); }
        }
        expect(others.hits == 16 && own.misses != 0, "it took one of its own size");
    }
    {
        ExpertDeliveryOptions options;
        options.copy_kernel = copy_kernel;
        options.pair_capacity = 64;
        options.cache_bytes   = 64ULL << 20; // every expert
        options.suspendable   = true;
        options.elastic       = true;
        options.lend_banks    = false;
        ExpertDelivery delivery(device.rank(0), {}, layers, options);
        delivery.prime(nullptr);
        const auto full = delivery.memory();
        expect(full.cache_slots == layer_count * experts, "the elastic cache holds every expert");
        pass(delivery);
        expect(pass(delivery).hits == 32, "the routed experts hit");
        const std::uint64_t ask = 4ULL << 20;
        const auto freed        = delivery.shrink_cache(ask);
        const auto kept         = delivery.memory();
        expect(freed >= ask && kept.cache_bytes == full.cache_bytes - freed &&
                   kept.cache_slots < full.cache_slots,
               "shrinking gives back what is asked");
        expect(pass(delivery).hits == 32, "every layer keeps its routed experts");
        delivery.shrink_cache(std::uint64_t(1) << 40);
        expect(delivery.memory().cache_slots == 0 && delivery.memory().cache_bytes == 0,
               "everything goes back");
        expect(pass(delivery).hits == 0, "an empty cache serves from the banks");
        for (int l = 0; l < layer_count; ++l) {
            expect(run_call(delivery, l, every).misses == experts, "and a call of every expert");
        }
        expect(delivery.grow_cache() == full.cache_bytes &&
                   delivery.memory().cache_slots == full.cache_slots,
               "growing takes it back");
        pass(delivery);
        expect(pass(delivery).hits == 32, "the grown slots fill and hit");
    }
    {
        // A bank lent to narrow calls goes back to the device with the experts in its slots.
        ExpertDeliveryOptions options;
        options.copy_kernel   = copy_kernel;
        options.pair_capacity = 64;
        options.cache_bytes   = 0;
        options.elastic       = true;
        ExpertDelivery delivery(device.rank(0), {}, layers, options);
        for (int p = 0; p < 4; ++p) { pass(delivery); }
        const auto full = delivery.memory();
        expect(full.banks == 2 && full.lent_slots != 0 && pass(delivery).misses == 0,
               "two lent banks hold the routed experts");
        expect(delivery.make_room(1) == full.bank_bytes / 2 &&
                   delivery.memory().lent_slots == full.lent_slots / 2,
               "one goes back");
        for (int p = 0; p < 3; ++p) { pass(delivery); }
        for (int l = 0; l < layer_count; ++l) { run_call(delivery, l, every); }
        expect(delivery.grow_cache() == full.bank_bytes / 2 && delivery.memory().banks == 2,
               "and comes again");
        for (int l = 0; l < layer_count; ++l) { run_call(delivery, l, every); }
        for (int p = 0; p < 4; ++p) { pass(delivery); }
        expect(delivery.memory().lent_slots == full.lent_slots, "both are lent again");
    }
    unsigned long long wrong = 0;
    bad.copy_to_host(&wrong, 8);
    expect(wrong == 0, "every pair reads its expert");
    std::printf("slot pools%s bad=%llu %s\n", mixed ? " of mixed layers" : "", wrong,
                failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

// Lent banks where one of a layer's 64 experts takes 64 KiB and the others 16 KiB. Packed, a layer
// fills 1,072 KiB, sixteen slots of the widest expert; a bank lent to narrow calls has room for half
// of the layer's experts, and a call of every expert takes it back. Every pair reads its expert's
// bytes.
int lent_uneven(DeviceContext& device) {
    constexpr int layer_count = 4, experts = 64;
    const auto size = [](int expert) { return std::uint64_t(expert == 1 ? 65536 : 16384); };
    std::vector<std::unique_ptr<PinnedHostBuffer>> sources;
    std::vector<ExpertDeliveryLayer> layers(layer_count);
    for (int l = 0; l < layer_count; ++l) {
        auto& layer   = layers[std::size_t(l)];
        layer.aliases = {{0, 0}};
        sources.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(63 * 16384 + 65536)));
        auto* base = static_cast<std::byte*>(sources.back()->data());
        auto* data = base;
        for (int e = 0; e < experts; ++e) {
            for (std::uint64_t at = 0; at < size(e); ++at) {
                data[at] = std::byte(signature(l, e, 0, at));
            }
            layer.experts.push_back(
                {ExpertBlob{.pinned        = data,
                            .pinned_region = reinterpret_cast<std::uintptr_t>(base),
                            .bytes         = size(e)}});
            data += size(e);
        }
    }
    ExpertDeliveryOptions options;
    options.copy_kernel   = copy_kernel;
    options.pair_capacity = experts;
    options.cache_bytes   = 0;
    ExpertDelivery delivery(device.rank(0), {}, layers, options);
    DeviceBuffer ids(experts * 4), bad(8);
    bad.fill();
    const auto pass = [&](int count) {
        std::vector<std::int32_t> routed(experts, -1);
        for (int e = 0; e < count; ++e) { routed[std::size_t(e)] = e; }
        ids.copy_from_host(routed.data(), ids.bytes);
        const auto before = delivery.stats();
        for (int l = 0; l < layer_count; ++l) {
            const auto call = delivery.begin(std::size_t(l), static_cast<const std::int32_t*>(ids.p),
                                             std::uint32_t(count), device.stream);
            // The widest expert's first 16 KiB with the others'.
            sampled<<<1, 64, 0, device.stream>>>(delivery.tables(std::size_t(l)), call.cached_ids,
                                                 count, l, size(0), size(3),
                                                 static_cast<unsigned long long*>(bad.p));
            delivery.await(device.stream);
            sampled<<<1, 64, 0, device.stream>>>(delivery.tables(std::size_t(l)), call.missing_ids,
                                                 count, l, size(0), size(3),
                                                 static_cast<unsigned long long*>(bad.p));
            CUDA_CHECK(cudaGetLastError());
        }
        delivery.drain();
        return delivery.stats() - before;
    };
    int failures      = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("lent banks of uneven experts: %s\n", what);
            ++failures;
        }
    };
    for (int i = 0; i < 3; ++i) { pass(8); }
    const auto lent = delivery.memory().lent_slots;
    expect(lent == delivery.memory().banks * experts / 2, "each bank lends half a layer's slots");
    expect(pass(8).hits == layer_count * 8, "and its slots hit");
    expect(pass(experts).lent_evictions != 0 && delivery.memory().lent_slots == 0,
           "a call of every expert takes them back");
    unsigned long long wrong = 0;
    bad.copy_to_host(&wrong, 8);
    expect(wrong == 0, "every pair reads its expert");
    std::printf("lent banks of uneven experts slots=%u bad=%llu %s\n", lent, wrong,
                failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

// Entries of alias `alias` (of `experts` per alias) that are set and not a multiple of `bytes`.
__global__ void misaligned(const void* const* table, int alias, int experts, std::uint64_t bytes,
                           unsigned long long* count) {
    const int e = threadIdx.x;
    if (e >= experts) { return; }
    const void* entry = table[alias * experts + e];
    if (entry && reinterpret_cast<std::uintptr_t>(entry) % bytes) { atomicAdd(count, 1ull); }
}

// alias_aligned() against the entries the delivery writes, in its banks (a wide call), cache slots
// and lent slots (narrow calls): layer 0 has equal 4,096-byte blobs; layer 1 equal 1,028-byte
// [gate; up] blobs, a bank stride of whole 4 bytes but not of 16; layer 2 its up alias 8 bytes in;
// layer 3 blobs of unequal sizes that are not whole 16 bytes, which the banks place at a rounded
// stride.
int alignment(DeviceContext& device) {
    constexpr int layer_count = 4, experts = 8, aliases = 4;
    const auto bytes = [](int layer, int expert, int blob) -> std::uint64_t {
        if (layer == 1) { return blob ? 2048 : 1028; }
        if (layer == 3) { return 1000 + 4 * std::uint64_t(expert) + 12 * std::uint64_t(blob); }
        return 4096;
    };
    std::vector<std::unique_ptr<PinnedHostBuffer>> sources;
    std::vector<ExpertDeliveryLayer> layers(layer_count);
    for (int l = 0; l < layer_count; ++l) {
        auto& layer   = layers[std::size_t(l)];
        layer.aliases = {{0, 0}, {0, l == 2 ? 8u : 512u}, {0, 0}, {1, 0}};
        for (int b = 0; b < 2; ++b) {
            std::uint64_t total = 0;
            for (int e = 0; e < experts; ++e) { total += bytes(l, e, b); }
            sources.push_back(std::make_unique<PinnedHostBuffer>(std::size_t(total)));
        }
        auto* gate_up = static_cast<std::byte*>(sources[sources.size() - 2]->data());
        auto* down    = static_cast<std::byte*>(sources.back()->data());
        std::byte* at[2] = {gate_up, down};
        for (int e = 0; e < experts; ++e) {
            std::vector<ExpertBlob> expert;
            for (int b = 0; b < 2; ++b) {
                std::memset(at[b], 0, bytes(l, e, b));
                expert.push_back(ExpertBlob{
                    .pinned        = at[b],
                    .pinned_region = reinterpret_cast<std::uintptr_t>(b ? down : gate_up),
                    .bytes         = bytes(l, e, b),
                    .zero_tail     = 256});
                at[b] += bytes(l, e, b);
            }
            layer.experts.push_back(std::move(expert));
        }
    }
    int failures      = 0;
    const auto expect = [&](bool condition, const char* what) {
        if (!condition) {
            std::printf("alignment: %s\n", what);
            ++failures;
        }
    };
    ExpertDeliveryOptions options;
    options.copy_kernel = copy_kernel;
    options.pair_capacity = 64;
    options.cache_bytes   = 64ULL << 10; // fewer slots than experts: narrow calls also lend banks
    ExpertDelivery delivery(device.rank(0), {}, layers, options);
    bool predicted[layer_count][aliases];
    for (int l = 0; l < layer_count; ++l) {
        for (int a = 0; a < aliases; ++a) { predicted[l][a] = delivery.alias_aligned(l, a, 16); }
    }
    expect(predicted[0][0] && predicted[0][1] && predicted[0][2] && predicted[0][3],
           "equal 4,096-byte blobs are aligned");
    expect(!predicted[1][0] && !predicted[1][1] && !predicted[1][2] && predicted[1][3],
           "a 1,028-byte stride is not, the down blob's 2,048 is");
    expect(delivery.alias_aligned(1, 0, 4), "a 1,028-byte stride is a whole number of 4 bytes");
    expect(predicted[2][0] && !predicted[2][1] && predicted[2][2] && predicted[2][3],
           "an alias 8 bytes in is not");
    expect(predicted[3][0] && predicted[3][1] && predicted[3][2] && predicted[3][3],
           "unequal blobs sit at a rounded stride");
    DeviceBuffer ids(64 * 4), counts(layer_count * aliases * 8);
    counts.fill();
    const auto call = [&](int layer, const std::vector<std::int32_t>& routed) {
        ids.copy_from_host(routed.data(), routed.size() * 4);
        (void)delivery.begin(std::size_t(layer), static_cast<const std::int32_t*>(ids.p),
                             std::uint32_t(routed.size()), device.stream);
        delivery.await(device.stream);
        for (int a = 0; a < aliases; ++a) {
            misaligned<<<1, experts, 0, device.stream>>>(
                delivery.tables(std::size_t(layer)), a, experts, 16,
                static_cast<unsigned long long*>(counts.p) + layer * aliases + a);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        delivery.drain();
    };
    for (int round = 0; round < 3; ++round) {
        for (int l = 0; l < layer_count; ++l) {
            call(l, {0, 1, 2, 3, 4, 5, 6, 7}); // wide: the layer bank
            call(l, {1, 2});                     // narrow: slots
            call(l, {5, 6, 7});
        }
    }
    unsigned long long count[layer_count][aliases]{};
    counts.copy_to_host(count, sizeof(count));
    for (int l = 0; l < layer_count; ++l) {
        for (int a = 0; a < aliases; ++a) {
            if (predicted[l][a]) {
                expect(count[l][a] == 0, "an entry of an aligned alias is not");
            }
        }
    }
    expect(count[1][0] != 0 && count[2][1] != 0, "the refused aliases do hold unaligned entries");
    std::printf("alignment unaligned entries: layer 1 gate %llu, layer 2 up %llu %s\n", count[1][0],
                count[2][1], failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    try {
        DeviceContext device(0);
        if (argc == 2 && std::string(argv[1]) == "--admission-only") {
            return admission_boundaries(device);
        }
        const auto path = std::filesystem::temp_directory_path() /
            ("ninfer-expert-delivery-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
        struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{path};
        if (argc == 2 && std::string(argv[1]) == "--no-ready-wait") {
            return failure_control(device, path, true);
        }
        // Every scenario with the copy engine and with the copy kernel. Where copies queue behind
        // one another (serialized_copy_queue) the graph replays' engine copies could wait for
        // ever, so only the kernel runs; NINFER_MISS_COPY_KERNEL=0|1 runs only the copy it names.
        std::vector<std::optional<bool>> copies{false, true};
        if (std::getenv("NINFER_MISS_COPY_KERNEL") != nullptr) {
            copies = {std::nullopt};
        } else if (serialized_copy_queue()) {
            copies = {true};
        }
        int failures = 0;
        for (const auto copy : copies) {
            copy_kernel = copy;
            std::printf("-- %s\n", !copy ? "copies as forced" : *copy ? "copy kernel" : "copy engine");
            failures += resident_preload(device, false, path);
            failures += preload_error(device, path);
            const auto mirror = path / "mirror";
            for (const auto& reads : {ExpertDiskReads{{}, ExpertDirect::On, true},
                                      ExpertDiskReads{mirror, ExpertDirect::Off, false},
                                      ExpertDiskReads{mirror, ExpertDirect::On, true}}) {
                disk_reads = reads;
                failures += resident_preload(device, true, path);
            }
            disk_reads = {};
            if (argc == 2 && std::string(argv[1]) == "--preload-only") { continue; }
            failures += admission_boundaries(device);
            failures += tier_policy(device);
            for (const bool mixed : {false, true}) { failures += slot_pools(device, mixed); }
            failures += lent_uneven(device);
            failures += alignment(device);
            for (bool disk : {false, true}) {
                for (auto cache : {0ULL, 6ULL << 20, 64ULL << 20}) {
                    failures += run(device, disk, cache, path);
                }
                failures += run(device, disk, 6ULL << 20, path, true);
                for (auto cache : {0ULL, 6ULL << 20}) {
                    failures += run(device, disk, cache, path, cache != 0, 256);
                }
                for (const double share : {0.5, 1.0}) {
                    for (const int routed : {6, 10}) {
                        failures += cpu_share(device, disk, share, path, routed);
                    }
                }
                failures += elastic_cache(device, disk, path);
                failures += lent_banks(device, disk, path);
                failures += span_prefetch(device, disk, path);
                failures += lent_landing(device, disk, path);
                for (const std::uint32_t top_k : {0U, 8U}) { failures += prompt_settle(device, disk, top_k, path); }
            }
            // Disk experts read directly (into the host window), from a drive mirror, and both.
            for (const auto& reads : {ExpertDiskReads{{}, ExpertDirect::On, true},
                                      ExpertDiskReads{mirror, ExpertDirect::Off, false},
                                      ExpertDiskReads{mirror, ExpertDirect::On, true}}) {
                disk_reads = reads;
                for (auto cache : {0ULL, 6ULL << 20}) { failures += run(device, true, cache, path); }
                failures += run(device, true, 6ULL << 20, path, true);
                failures += cpu_share(device, true, 0.5, path);
                // The share's reads join the last of many parts.
                failures += cpu_share(device, true, 0.5, path, 6, 4096);
                failures += lent_banks(device, true, path);
                failures += span_prefetch(device, true, path);
            }
            disk_reads = {};
            failures += failure_control(device, path, false);
        }
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
