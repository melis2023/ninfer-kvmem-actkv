// Contract of Variant::mtp_graph_profiles: profiles whose attention calls launch different node
// sequences (another route, or another number of small-T chunks past eight columns) must not
// share a topology class, because instantiate_graph_family instantiates one cudaGraphExec_t per
// class and installs every other profile of that class through cudaGraphExecUpdate, which cannot
// cross a change of node count.

#include "core/sealed_kv.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/kv_cache_storage.h"
#include "ops/softmax_attention/dense/causal_cache/route.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>

namespace {

using ninfer::KvCacheStorage;
using ninfer::ops::AttentionHeadGeometry;
using ninfer::ops::CausalAttentionExecutionEnvelope;
using ninfer::ops::detail::causal_attention_resolve_route;
using ninfer::ops::detail::causal_attention_route_name;
using ninfer::ops::detail::CausalAttentionRoute;
// Both registered attention geometries: the 27B models (Qwen3.6/3.8-27B, Ternary Bonsai 2) and
// Qwen3.6-35B-A3B. Their route tables differ, and the 27B one turns on the storage below a cutoff.
constexpr AttentionHeadGeometry kGeometries[] = {
    {256, 24, 4}, {256, 16, 2}, {256, 16, 4}, {256, 8, 2}};

// Every KV storage the engine can be configured with. The route table branches on storage, so a
// planner that is right for one of them is not thereby right for the rest.
constexpr KvCacheStorage kStorages[] = {
    KvCacheStorage::BFloat16,
    KvCacheStorage::Int8Group64,
    KvCacheStorage::Fp8E4M3Row256,
    KvCacheStorage::Nvfp4Group16,
    KvCacheStorage::Fp8KeyNvfp4Value,
    KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
    KvCacheStorage::RotatedLloyd4KeyInt4Value,
    KvCacheStorage::RotatedInt4KeyInt4ValueE8,
    KvCacheStorage::RotatedE8RootKeyInt4Value,
    KvCacheStorage::SealedK4V4,
    KvCacheStorage::SealedK4V2,
    KvCacheStorage::SealedK2V2,
};

// Rounds of one request and of several: a single request alone takes the prompt route.
constexpr std::uint32_t kBatchSizes[] = {1, 2, 8};

CausalAttentionRoute route_at(AttentionHeadGeometry geometry, std::uint32_t capacity,
                              std::uint32_t draft_window, std::uint32_t frontier,
                              KvCacheStorage storage, std::uint32_t batch_size) {
    const std::uint64_t target =
        std::min<std::uint64_t>(capacity, static_cast<std::uint64_t>(frontier) + draft_window + 1);
    return causal_attention_resolve_route(
        geometry.query_heads, geometry.kv_heads, static_cast<std::int32_t>(draft_window) + 1,
        static_cast<std::int32_t>(batch_size), storage,
        CausalAttentionExecutionEnvelope{1U, static_cast<std::uint32_t>(target)});
}

// The small-T launches of the verify call at a frontier: its chunk count past eight columns.
int launches_at(AttentionHeadGeometry geometry, std::uint32_t capacity, std::uint32_t draft_window,
                std::uint32_t frontier, KvCacheStorage storage, std::uint32_t batch_size) {
    const std::uint64_t target =
        std::min<std::uint64_t>(capacity, static_cast<std::uint64_t>(frontier) + draft_window + 1);
    return ninfer::ops::causal_softmax_attention_small_t_launches(
        geometry, storage, CausalAttentionExecutionEnvelope{1U, static_cast<std::uint32_t>(target)},
        static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(draft_window) + 1);
}

int failures = 0;

// The profiles planned for `--kv-dtype planned`, against the calls over a cache of `storage`.
void check(AttentionHeadGeometry geometry, std::uint32_t capacity, std::uint32_t draft_window,
           KvCacheStorage planned, KvCacheStorage storage, std::uint32_t batch_size) {
    const int kv        = static_cast<int>(storage);
    const auto profiles = ninfer::models::qwen3_5::detail::mtp_graph_profiles(
        capacity, draft_window, draft_window, geometry, planned, batch_size);
    if (profiles.empty()) {
        std::cerr << "capacity=" << capacity << " k=" << draft_window << ": no profiles\n";
        ++failures;
        return;
    }

    std::uint32_t expected_min = 0;
    for (const auto& profile : profiles) {
        if (profile.min != expected_min || profile.max < profile.min) {
            std::cerr << "capacity=" << capacity << " k=" << draft_window
                      << ": frontier coverage has a hole at [" << profile.min << "," << profile.max
                      << "]\n";
            ++failures;
        }
        expected_min = profile.max + 1;
    }
    if (profiles.back().max != capacity - 1) {
        std::cerr << "capacity=" << capacity << " k=" << draft_window << ": coverage stops at "
                  << profiles.back().max << "\n";
        ++failures;
    }

    // 1. one route per profile: the executable installed for a profile is replayed across the
    //    whole frontier range of that profile.
    for (const auto& profile : profiles) {
        const CausalAttentionRoute lo =
            route_at(geometry, capacity, draft_window, profile.min, storage, batch_size);
        const CausalAttentionRoute hi =
            route_at(geometry, capacity, draft_window, profile.max, storage, batch_size);
        if (lo != hi) {
            std::cerr << "heads=" << geometry.query_heads << " capacity=" << capacity
                      << " k=" << draft_window << " kv=" << kv << ": profile [" << profile.min
                      << "," << profile.max << "] class "
                      << profile.topology_class << " spans a route flip "
                      << causal_attention_route_name(lo) << " -> "
                      << causal_attention_route_name(hi) << "\n";
            ++failures;
        }
    }

    // 2. one class per route: profiles of different routes must not share an executable.
    std::map<std::uint32_t, CausalAttentionRoute> route_of_class;
    for (const auto& profile : profiles) {
        const CausalAttentionRoute route =
            route_at(geometry, capacity, draft_window, profile.max, storage, batch_size);
        const auto [it, inserted]        = route_of_class.emplace(profile.topology_class, route);
        if (!inserted && it->second != route) {
            std::cerr << "heads=" << geometry.query_heads << " capacity=" << capacity
                      << " k=" << draft_window << " kv=" << kv << ": class "
                      << profile.topology_class << " carries both "
                      << causal_attention_route_name(it->second) << " and "
                      << causal_attention_route_name(route) << " (profile [" << profile.min << ","
                      << profile.max << "])\n";
            ++failures;
        }
    }

    // 3. one small-T launch count per class: past eight columns the chunk width can change with
    //    the window (INT8 at 9 or 10 columns over more than 4096 keys).
    std::map<std::uint32_t, int> launches_of_class;
    for (const auto& profile : profiles) {
        const int launches =
            launches_at(geometry, capacity, draft_window, profile.max, storage, batch_size);
        const auto [it, inserted] = launches_of_class.emplace(profile.topology_class, launches);
        if (!inserted && it->second != launches) {
            std::cerr << "heads=" << geometry.query_heads << " capacity=" << capacity
                      << " k=" << draft_window << " kv=" << kv << ": class "
                      << profile.topology_class << " carries " << it->second << " and "
                      << launches << " small-T launches (profile [" << profile.min << ","
                      << profile.max << "])\n";
            ++failures;
        }
    }

    // 4. the autoregressive draft steps (one column each, up to max + K + 1 + step) take one route
    //    per class too, since the class's executable captures them as well.
    std::map<std::uint32_t, std::vector<CausalAttentionRoute>> steps_of_class;
    for (const auto& profile : profiles) {
        std::vector<CausalAttentionRoute> steps;
        for (std::uint32_t step = 0; step + 1 < draft_window; ++step) {
            const std::uint64_t target = std::min<std::uint64_t>(
                capacity, static_cast<std::uint64_t>(profile.max) + draft_window + step + 2);
            steps.push_back(causal_attention_resolve_route(
                geometry.query_heads, geometry.kv_heads, 1, static_cast<std::int32_t>(batch_size),
                storage, CausalAttentionExecutionEnvelope{1U, static_cast<std::uint32_t>(target)}));
        }
        const auto [it, inserted] = steps_of_class.emplace(profile.topology_class, steps);
        if (!inserted && it->second != steps) {
            std::cerr << "heads=" << geometry.query_heads << " capacity=" << capacity
                      << " k=" << draft_window << " kv=" << kv << ": class "
                      << profile.topology_class << " mixes draft-step routes (profile ["
                      << profile.min << "," << profile.max << "])\n";
            ++failures;
        }
    }
}

// One-token decode shares one executable per class in the same way, so its classes must follow
// the route of each profile's window as well (a BF16 cache takes the prompt kernel up to 128 keys).
void check_ordinary(AttentionHeadGeometry geometry, std::uint32_t capacity, KvCacheStorage storage,
                    std::uint32_t batch_size) {
    const auto profiles = ninfer::models::qwen3_5::detail::ordinary_graph_profiles(
        capacity, geometry, storage, batch_size);
    std::map<std::uint32_t, CausalAttentionRoute> route_of_class;
    for (const auto& profile : profiles) {
        const CausalAttentionRoute route = causal_attention_resolve_route(
            geometry.query_heads, geometry.kv_heads, 1, static_cast<std::int32_t>(batch_size),
            storage, CausalAttentionExecutionEnvelope{profile.min + 1U, profile.max + 1U});
        const auto [it, inserted] = route_of_class.emplace(profile.topology_class, route);
        if (!inserted && it->second != route) {
            std::cerr << "ordinary heads=" << geometry.query_heads << " capacity=" << capacity
                      << " kv=" << static_cast<int>(storage) << ": class "
                      << profile.topology_class << " carries both "
                      << causal_attention_route_name(it->second) << " and "
                      << causal_attention_route_name(route) << "\n";
            ++failures;
        }
    }
}

} // namespace

int main() {
    // One past the widest window any registered verify path can request today
    // (kMtpDecodeMaximumDrafts and kDFlashDecodeMaximumDrafts are both 15), so the guard that adds
    // the route-flip boundary is itself covered rather than trusted.
    constexpr std::uint32_t kSweptDraftWindows =
        ninfer::models::qwen3_5::kDFlashDecodeMaximumDrafts + 1U;
    for (const std::uint32_t capacity : {2048U, 16384U, 65536U, 262144U}) {
        for (std::uint32_t draft_window = 1; draft_window <= kSweptDraftWindows; ++draft_window) {
            for (const KvCacheStorage storage : kStorages) {
                for (const AttentionHeadGeometry geometry : kGeometries) {
                    for (const std::uint32_t batch_size : kBatchSizes) {
                        check(geometry, capacity, draft_window, storage, storage, batch_size);
                        // The MTP block's own cache beside a sealed one.
                        if (ninfer::kv_storage_sealed(storage)) {
                            check(geometry, capacity, draft_window, storage,
                                  ninfer::unsealed_kv_storage(storage), batch_size);
                        }
                    }
                }
            }
        }
        for (const KvCacheStorage storage : kStorages) {
            for (const AttentionHeadGeometry geometry : kGeometries) {
                for (const std::uint32_t batch_size : kBatchSizes) {
                    check_ordinary(geometry, capacity, storage, batch_size);
                }
            }
        }
    }
    if (failures != 0) {
        std::cerr << failures << " MTP graph-profile contract violation(s)\n";
        return 1;
    }
    std::cout << "MTP and one-token graph profiles keep one attention route per topology class\n";
    return 0;
}
