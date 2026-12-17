// The SoloSpec draft block's full-visible cached attention: every query column attends every
// committed prefix key and every draft block key, whatever its own position. Compared against one
// ordinary causal column at the block's last position over the same cache.

#include "core/arena.h"
#include "core/paged_kv_view.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/kv_cache/d256_profile.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHeadDim     = 256;
constexpr std::int32_t kPrefix      = 100;
constexpr std::int32_t kWidth       = 32;
constexpr std::int32_t kQHeads      = 24;
constexpr std::int32_t kKvHeads     = 4;
constexpr float kScale              = 0.0625f;
constexpr std::int32_t kPageTokens  = 64;
constexpr std::int32_t kLogicalPages = 4;
constexpr std::int32_t kPhysicalPages = 5;

struct TestCache {
    GuardedDeviceBuffer k_pages, v_pages, k_scales, v_scales, block_table;
    ops::D256KVCacheProfile profile{};
    PagedKVLayerView view;
};

TestCache make_cache(KvCacheStorage storage) {
    const ops::D256KVCacheProfile profile =
        ops::d256_kv_cache_profile(storage == KvCacheStorage::BFloat16 ? DType::BF16 : DType::I8,
                                   storage == KvCacheStorage::BFloat16 ? DType::BF16 : DType::I8);
    const std::size_t k_bytes = static_cast<std::size_t>(profile.key_leading_extent) * kPageTokens *
                                kKvHeads * kPhysicalPages * dtype_size(profile.key_code_dtype);
    const std::size_t v_bytes = static_cast<std::size_t>(profile.value_leading_extent) * kPageTokens *
                                kKvHeads * kPhysicalPages * dtype_size(profile.value_code_dtype);
    const std::size_t ks_bytes =
        profile.scale_leading_extent == 0
            ? 0
            : static_cast<std::size_t>(profile.scale_leading_extent) * kPageTokens * kKvHeads *
                  kPhysicalPages * dtype_size(profile.key_scale_dtype);
    const std::size_t vs_bytes =
        profile.value_scale_leading_extent == 0
            ? 0
            : static_cast<std::size_t>(profile.value_scale_leading_extent) * kPageTokens *
                  kKvHeads * kPhysicalPages * dtype_size(profile.value_scale_dtype);
    TestCache out{
        GuardedDeviceBuffer(std::max<std::size_t>(k_bytes, 16)),
        GuardedDeviceBuffer(std::max<std::size_t>(v_bytes, 16)),
        GuardedDeviceBuffer(std::max<std::size_t>(ks_bytes, 16)),
        GuardedDeviceBuffer(std::max<std::size_t>(vs_bytes, 16)),
        GuardedDeviceBuffer(static_cast<std::size_t>(kLogicalPages) * sizeof(std::int32_t)),
        profile};
    if (k_bytes != 0) { out.k_pages.fill(0); }
    if (v_bytes != 0) { out.v_pages.fill(0); }
    if (ks_bytes != 0) { out.k_scales.fill(0); }
    if (vs_bytes != 0) { out.v_scales.fill(0); }
    const std::int32_t table[kLogicalPages] = {1, 3, 0, 2};
    out.block_table.copy_from_host(table, sizeof(table));
    out.view.k_pages = Tensor(out.k_pages.data(), profile.key_code_dtype,
                              {profile.key_leading_extent, kPageTokens, kKvHeads, kPhysicalPages});
    out.view.v_pages = Tensor(out.v_pages.data(), profile.value_code_dtype,
                              {profile.value_leading_extent, kPageTokens, kKvHeads, kPhysicalPages});
    if (ks_bytes != 0) {
        out.view.k_scale_pages =
            Tensor(out.k_scales.data(), profile.key_scale_dtype,
                   {profile.scale_leading_extent, kPageTokens, kKvHeads, kPhysicalPages});
    }
    if (vs_bytes != 0) {
        out.view.v_scale_pages =
            Tensor(out.v_scales.data(), profile.value_scale_dtype,
                   {profile.value_scale_leading_extent, kPageTokens, kKvHeads, kPhysicalPages});
    }
    out.view.block_table = Tensor(out.block_table.data(), DType::I32, {kLogicalPages});
    out.view.head_dim     = kHeadDim;
    out.view.num_kv_heads = kKvHeads;
    out.view.storage      = storage;
    return out;
}

int run_storage(KvCacheStorage storage, const char* name) {
    TestCache cache = make_cache(storage);
    const std::int32_t position = kPrefix + kWidth - 1;
    const std::int32_t total    = position + 1;
    std::mt19937 rng(20261217U + static_cast<unsigned>(kPrefix));
    std::normal_distribution<float> normal(0.0f, 0.5f);
    const auto round_bf16 = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
    const std::size_t kv_count = static_cast<std::size_t>(kHeadDim) * kKvHeads * total;
    std::vector<float> k_host(kv_count), v_host(kv_count), q_host(
        static_cast<std::size_t>(kHeadDim) * kQHeads * kWidth);
    for (float& value : k_host) { value = round_bf16(normal(rng)); }
    for (float& value : v_host) { value = round_bf16(normal(rng)); }
    for (float& value : q_host) { value = round_bf16(normal(rng)); }
    std::vector<__nv_bfloat16> k_bf16(kv_count), v_bf16(kv_count), q_bf16(q_host.size());
    for (std::size_t i = 0; i < kv_count; ++i) {
        k_bf16[i] = __float2bfloat16_rn(k_host[i]);
        v_bf16[i] = __float2bfloat16_rn(v_host[i]);
    }
    for (std::size_t i = 0; i < q_host.size(); ++i) { q_bf16[i] = __float2bfloat16_rn(q_host[i]); }
    GuardedDeviceBuffer kd(k_bf16.size() * 2), vd(v_bf16.size() * 2), qd(q_bf16.size() * 2),
        positions_d(total * 4), out_d(static_cast<std::size_t>(kHeadDim) * kQHeads * kWidth * 2);
    kd.copy_from_host(k_bf16.data(), kd.bytes());
    vd.copy_from_host(v_bf16.data(), vd.bytes());
    qd.copy_from_host(q_bf16.data(), qd.bytes());
    std::vector<std::int32_t> positions_host(total);
    for (std::int32_t i = 0; i < total; ++i) { positions_host[i] = i; }
    positions_d.copy_from_host(positions_host.data(), positions_d.bytes());
    Tensor k_view(kd.data(), DType::BF16, {kHeadDim, kKvHeads, total});
    Tensor v_view(vd.data(), DType::BF16, {kHeadDim, kKvHeads, total});
    Tensor pos_view(positions_d.data(), DType::I32, {total});
    ops::kv_cache_append(k_view, v_view, pos_view, cache.view, nullptr);
    cuda_synchronize();

    const ops::AttentionHeadGeometry geometry{kHeadDim, kQHeads, kKvHeads};
    const ops::CausalAttentionExecutionEnvelope envelope{
        .min_visible_keys = static_cast<std::uint32_t>(total),
        .max_visible_keys = static_cast<std::uint32_t>(total),
        .full_visible     = true};
    int failures = 0;
    if (ops::causal_softmax_attention_route_family(geometry, storage, envelope, 1, kWidth) != 1) {
        std::cout << "  FAIL " << name << ": full-visible width did not take chunked small-T\n";
        ++failures;
    }
    const int launches =
        ops::causal_softmax_attention_small_t_launches(geometry, storage, envelope, 1, kWidth);
    if (launches <= 1) {
        std::cout << "  FAIL " << name << ": expected chunked launches, got " << launches << '\n';
        ++failures;
    }
    try {
        std::vector<std::int32_t> uniform_host(kWidth, position);
        GuardedDeviceBuffer uniform_d(kWidth * 4);
        uniform_d.copy_from_host(uniform_host.data(), uniform_d.bytes());
        Tensor uniform(uniform_d.data(), DType::I32, {kWidth});
        Tensor q(qd.data(), DType::BF16, {kHeadDim, kQHeads, kWidth});
        Tensor out(out_d.data(), DType::BF16, {kHeadDim, kQHeads, kWidth});
        const std::size_t capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
            geometry, storage, envelope, 1, kWidth, kWidth);
        WorkspaceArena workspace(std::max<std::size_t>(capacity, 4096));
        ops::causal_softmax_attention_cached(q, uniform, geometry, kScale, cache.view, envelope,
                                             workspace, out, nullptr);
        cuda_synchronize();
        std::vector<__nv_bfloat16> got(out.ne[0] * out.ne[1] * kWidth);
        out_d.copy_to_host(got.data(), got.size() * 2);

        // Oracle: each column alone, at the block's last position, takes the ordinary causal
        // small-T route over the same cache.
        GuardedDeviceBuffer oracle_d(got.size() * 2), column_pos_d(4);
        std::vector<std::int32_t> column_pos = {position};
        column_pos_d.copy_from_host(column_pos.data(), 4);
        Tensor column_positions(column_pos_d.data(), DType::I32, {1});
        double error = 0.0, signal = 0.0;
        const ops::CausalAttentionExecutionEnvelope column_envelope{
            .min_visible_keys = static_cast<std::uint32_t>(total),
            .max_visible_keys = static_cast<std::uint32_t>(total)};
        const std::size_t column_capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
            geometry, storage, column_envelope, 1, 1, 1);
        WorkspaceArena column_workspace(std::max<std::size_t>(column_capacity, 4096));
        for (std::int32_t column = 0; column < kWidth; ++column) {
            Tensor q_column = q.slice(2, column, 1);
            Tensor out_column =
                Tensor(oracle_d.data(), DType::BF16, {kHeadDim, kQHeads, 1});
            ops::causal_softmax_attention_cached(q_column, column_positions, geometry, kScale,
                                                 cache.view, column_envelope, column_workspace,
                                                 out_column, nullptr);
            column_workspace.reset();
            std::vector<__nv_bfloat16> column_out(static_cast<std::size_t>(kHeadDim) * kQHeads);
            oracle_d.copy_to_host(column_out.data(), column_out.size() * 2);
            for (std::int32_t head = 0; head < kQHeads; ++head) {
                for (std::int32_t d = 0; d < kHeadDim; ++d) {
                    const std::size_t at = static_cast<std::size_t>(d) +
                                           kHeadDim * (head + kQHeads * column);
                    const std::size_t src =
                        static_cast<std::size_t>(d) + kHeadDim * head;
                    const double a = __bfloat162float(got[at]);
                    const double b = __bfloat162float(column_out[src]);
                    error += (a - b) * (a - b);
                    signal += b * b;
                }
            }
        }
        cuda_synchronize();
        const double rel = std::sqrt(error / std::max(signal, 1e-30));
        std::cout << "  " << name << ": width " << kWidth << " over " << total
                  << " keys, launches " << launches << ", relative L2 " << rel << '\n';
        if (!(rel <= 5.0e-3)) {
            std::cout << "  FAIL " << name << ": full-visible output differs from the oracle\n";
            ++failures;
        }
    } catch (const std::exception& error) {
        std::cout << "  FAIL " << name << ": " << error.what() << '\n';
        ++failures;
    }

    // A full-visible call on the prompt entry point and with fixed segments is refused.
    try {
        const ops::CausalAttentionExecutionEnvelope segmented{
            .min_visible_keys = static_cast<std::uint32_t>(total),
            .max_visible_keys = static_cast<std::uint32_t>(total),
            .invariant_segment_keys = 64,
            .full_visible = true};
        std::vector<std::int32_t> uniform_host(kWidth, position);
        GuardedDeviceBuffer uniform_d(kWidth * 4);
        uniform_d.copy_from_host(uniform_host.data(), uniform_d.bytes());
        Tensor uniform(uniform_d.data(), DType::I32, {kWidth});
        Tensor q(qd.data(), DType::BF16, {kHeadDim, kQHeads, kWidth});
        Tensor out(out_d.data(), DType::BF16, {kHeadDim, kQHeads, kWidth});
        WorkspaceArena workspace(1 << 20);
        ops::causal_softmax_attention_cached(q, uniform, geometry, kScale, cache.view, segmented,
                                             workspace, out, nullptr);
        std::cout << "  FAIL " << name << ": a segmented full-visible call was accepted\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_storage(KvCacheStorage::BFloat16, "bf16");
    failures += run_storage(KvCacheStorage::Int8Group64, "int8");
    std::cout << (failures == 0 ? "PASS" : "FAIL")
              << " solospec full-visible attention failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
