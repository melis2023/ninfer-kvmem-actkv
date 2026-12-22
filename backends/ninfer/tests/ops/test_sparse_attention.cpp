// sparse_softmax_attention against an FP64 oracle over the selected blocks and the query's own
// incomplete block, through a fragmented paged cache: a full 512-block selection at long context,
// short contexts where every block is selected, and every tail length 0..3, both for up to eight
// queries (positions split over CTAs, partial softmaxes merged) and for wider calls (on tensor
// cores where the device's tier, the storage and the query heads per KV head select them).
//
// A BF16 cache is written directly. Every quantized storage is written by kv_cache_append and its
// planes are decoded back on the host, independently of the kernel, to the represented keys and
// values: keys in the rotated basis the append stores them in, scored against the query under the
// same normalized Hadamard transform, and values as stored, which for NVFP4 and K8V4 are rotated
// too, so the oracle takes the transform back from the result.
#include "core/device_launch.h"
#include "core/paged_kv_storage.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/kv_stream.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/sparse_attention.h"
#include "ops/common/device_route.h"
#include "ops/kv_bf16p_host.h"
#include "ops/kv_cache_e8_root_host.h"
#include "ops/kv_cache_lloyd4_oracle.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDim = 256, kQHeads = 24, kKvHeads = 2, kTop = 512, kPage = 64;

namespace codec = ninfer::test::quantized_weight::detail;

// The normalized Sylvester transform H256/16, in FP64; it is its own inverse.
void hadamard(double* x) {
    for (int stride = 1; stride < kDim; stride *= 2) {
        for (int base = 0; base < kDim; base += 2 * stride) {
            for (int offset = 0; offset < stride; ++offset) {
                const double low  = x[base + offset];
                const double high = x[base + offset + stride];
                x[base + offset]          = low + high;
                x[base + offset + stride] = low - high;
            }
        }
    }
    for (int d = 0; d < kDim; ++d) x[d] *= 0x1p-4;
}

const char* storage_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16: return "bf16";
    case KvCacheStorage::Float16:
        return "fp16";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return "rk8v4";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value: return "k8v4";
    case KvCacheStorage::RotatedLloyd4KeyInt4Value: return "rk4v4";
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8: return "rk4v4-e8";
    case KvCacheStorage::RotatedE8RootKeyInt4Value: return "rk2v4-e8";
    case KvCacheStorage::Bf16Packed: return "bf16p";
    case KvCacheStorage::SealedK4V4:
        return "sk4v4";
    case KvCacheStorage::SealedK4V2:
        return "sk4v2";
    case KvCacheStorage::SealedK2V2:
        return "sk2v2";
    case KvCacheStorage::Mxfp8: return "mxfp8";
    }
    return "?";
}

std::int8_t signed_nibble(std::uint8_t byte, int d) {
    const unsigned nibble = (d & 1) != 0 ? (byte >> 4) : (byte & 0x0fu);
    return static_cast<std::int8_t>(static_cast<int>(nibble ^ 8u) - 8);
}

std::uint8_t nibble(std::uint8_t byte, int d) {
    return static_cast<std::uint8_t>((d & 1) != 0 ? (byte >> 4) : (byte & 0x0fu));
}

// One plane read back from the device, addressed like the kernels address it.
struct HostPlane {
    std::vector<std::uint8_t> bytes;
    std::int32_t leading = 0;
    std::size_t element  = 1;
    int heads            = kKvHeads;

    // Byte offset of a row.
    std::size_t offset(int page, int head, int slot) const {
        return ((static_cast<std::size_t>(page) * heads + head) * kPage + slot) * leading * element;
    }

    template <class T>
    T at(int page, int head, int slot, int index) const {
        const std::size_t offset =
            ((static_cast<std::size_t>(page) * heads + head) * kPage + slot) * leading + index;
        T value;
        std::memcpy(&value, bytes.data() + offset * element, sizeof(T));
        return value;
    }
};

// Decodes the represented key (rotated basis) and value of one row.
void decode_row(KvCacheStorage storage, const HostPlane& k, const HostPlane& v,
                const HostPlane& ks, const HostPlane& vs, int page, int head, int slot,
                double* key, double* value) {
    using S = KvCacheStorage;
    const auto f16 = [](std::uint16_t bits) { return double(codec::f16_to_f32(bits)); };
    for (int d = 0; d < kDim; ++d) {
        switch (storage) {
        case S::Int8Group64:
        case S::RotatedInt8KeyInt4ValueGroup64:
            key[d] = double(k.at<std::int8_t>(page, head, slot, d)) *
                     f16(ks.at<std::uint16_t>(page, head, slot, d / 64));
            break;
        case S::RotatedLloyd4KeyInt4Value:
            key[d] = double(lloyd4_code(nibble(k.at<std::uint8_t>(page, head, slot, d / 2), d))) *
                     f16(ks.at<std::uint16_t>(page, head, slot, d / 64));
            break;
        case S::RotatedInt4KeyInt4ValueE8:
            key[d] = double(signed_nibble(k.at<std::uint8_t>(page, head, slot, d / 2), d)) *
                     f16(ks.at<std::uint16_t>(page, head, slot, d / 64));
            break;
        case S::RotatedE8RootKeyInt4Value: {
            const e8_root::Code code{k.at<std::uint8_t>(page, head, slot, 2 * (d / 8)),
                                     k.at<std::uint8_t>(page, head, slot, 2 * (d / 8) + 1)};
            key[d] = double(e8_root::decode(code)[static_cast<std::size_t>(d % 8)]) *
                     f16(ks.at<std::uint16_t>(page, head, slot, d / 64));
            break;
        }
        case S::Fp8E4M3Row256:
        case S::Fp8KeyNvfp4Value:
            key[d] = codec::decode_e4m3fn(k.at<std::uint8_t>(page, head, slot, d)) *
                     f16(ks.at<std::uint16_t>(page, head, slot, 0));
            break;
        case S::Nvfp4Group16:
            key[d] = codec::decode_e2m1(nibble(k.at<std::uint8_t>(page, head, slot, d / 2), d)) *
                     codec::decode_e4m3fn(ks.at<std::uint8_t>(page, head, slot, d / 16));
            break;
        case S::Bf16Packed:
            key[d] = double(bf16_to_f32(bf16p::decode(&k.bytes[k.offset(page, head, slot)],
                                                      &ks.bytes[ks.offset(page, head, slot)], d)));
            break;
        case S::Float16:
            key[d] = f16(k.at<std::uint16_t>(page, head, slot, d));
            break;
        case S::BFloat16:
        case S::Mxfp8:
        case S::SealedK4V4:
        case S::SealedK4V2:
        case S::SealedK2V2:
            break;
        }
        switch (storage) {
        case S::Int8Group64:
            value[d] = double(v.at<std::int8_t>(page, head, slot, d)) *
                       f16(vs.at<std::uint16_t>(page, head, slot, d / 64));
            break;
        case S::RotatedInt8KeyInt4ValueGroup64:
        case S::RotatedLloyd4KeyInt4Value:
        case S::RotatedInt4KeyInt4ValueE8:
        case S::RotatedE8RootKeyInt4Value:
            value[d] = double(signed_nibble(v.at<std::uint8_t>(page, head, slot, d / 2), d)) *
                       f16(vs.at<std::uint16_t>(page, head, slot, d / 32));
            break;
        case S::Fp8E4M3Row256:
            value[d] = codec::decode_e4m3fn(v.at<std::uint8_t>(page, head, slot, d)) *
                       f16(vs.at<std::uint16_t>(page, head, slot, 0));
            break;
        case S::Nvfp4Group16:
        case S::Fp8KeyNvfp4Value:
            value[d] = codec::decode_e2m1(nibble(v.at<std::uint8_t>(page, head, slot, d / 2), d)) *
                       codec::decode_e4m3fn(vs.at<std::uint8_t>(page, head, slot, d / 16));
            break;
        case S::Bf16Packed:
            value[d] = double(bf16_to_f32(bf16p::decode(&v.bytes[v.offset(page, head, slot)],
                                                        &vs.bytes[vs.offset(page, head, slot)], d)));
            break;
        case S::Float16:
            value[d] = f16(v.at<std::uint16_t>(page, head, slot, d));
            break;
        case S::BFloat16:
        case S::Mxfp8:
        case S::SealedK4V4:
        case S::SealedK4V2:
        case S::SealedK2V2:
            break;
        }
    }
}

// `group` query heads per KV head: 12 for Qwen3.8-Flash-Next's two KV heads, 8 for
// Qwen4-35B-A3B's two, 6 for dense Qwen4's four. Fewer `kv_heads` than the layer's are a tensor-parallel share with their query heads.
int run(KvCacheStorage storage, int first_position, int tokens, std::uint32_t seed,
        int kv_heads = kKvHeads, int group = kQHeads / kKvHeads, bool streamed = false,
        bool packed = false) {
    const int q_heads = group * kv_heads;
    // Native half and bf16p also go through append, but neither rotates keys.
    const bool append_cache = storage != KvCacheStorage::BFloat16;
    const bool native_half  = storage == KvCacheStorage::Float16;
    const bool rotated_keys = append_cache && !native_half && storage != KvCacheStorage::Bf16Packed;
    const bool rotated_values = storage == KvCacheStorage::Nvfp4Group16 ||
                                storage == KvCacheStorage::Fp8KeyNvfp4Value;
    const int length = first_position + tokens;
    const int pages  = (length + kPage - 1) / kPage;
    // Fragmented table: logical page i lives at physical page perm[i].
    std::vector<int> table(pages);
    std::iota(table.begin(), table.end(), 0);
    std::mt19937 random(seed);
    std::shuffle(table.begin(), table.end(), random);
    // Logical K and V, [position][head][dim], and the queries.
    std::vector<float> k(static_cast<std::size_t>(length) * kv_heads * kDim), v(k.size()),
        q(static_cast<std::size_t>(tokens) * q_heads * kDim);
    fill_uniform(k, seed + 1, -1.0f, 1.0f);
    fill_uniform(v, seed + 2, -2.0f, 2.0f);
    fill_uniform(q, seed + 3, -1.0f, 1.0f);
    if (!native_half) {
        round_to_bf16(k);
        round_to_bf16(v);
    }
    round_to_bf16(q);
    const auto logical = [kv_heads](int position, int head) {
        return (static_cast<std::size_t>(position) * kv_heads + head) * kDim;
    };
    const auto encode = [](const std::vector<float>& values) {
        std::vector<std::uint16_t> bits(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
        return bits;
    };

    const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, kDim);
    const auto plane_elements = [&](std::int32_t leading) {
        return static_cast<std::size_t>(leading) * kPage * kv_heads * pages;
    };
    const auto buffer = [&](std::int32_t leading, DType dtype) {
        return std::make_unique<GuardedDeviceBuffer>(
            std::max<std::size_t>(plane_elements(leading) * dtype_size(dtype), 1));
    };
    auto d_k = buffer(layout.key.data_leading_extent, layout.key.data_dtype);
    auto d_v = buffer(layout.value.data_leading_extent, layout.value.data_dtype);
    auto d_ks = buffer(layout.key.has_scale() ? layout.key.scale_leading_extent : 1,
                       layout.key.scale_dtype);
    auto d_vs = buffer(layout.value.has_scale() ? layout.value.scale_leading_extent : 1,
                       layout.value.scale_dtype);
    GuardedDeviceBuffer d_q(q.size() * 2), d_out(q.size() * 2), d_table(table.size() * 4),
        d_first(4);
    d_table.copy_from_host(table.data(), d_table.bytes());
    d_first.copy_from_host(&first_position, 4);
    const auto plane = [&](GuardedDeviceBuffer& memory, std::int32_t leading, DType dtype) {
        return Tensor(memory.data(), dtype, {leading, kPage, kv_heads, pages});
    };
    PagedKVLayerView cache{};
    cache.k_pages = plane(*d_k, layout.key.data_leading_extent, layout.key.data_dtype);
    cache.v_pages = plane(*d_v, layout.value.data_leading_extent, layout.value.data_dtype);
    if (layout.key.has_scale()) {
        cache.k_scale_pages = plane(*d_ks, layout.key.scale_leading_extent, layout.key.scale_dtype);
    }
    if (layout.value.has_scale()) {
        cache.v_scale_pages =
            plane(*d_vs, layout.value.scale_leading_extent, layout.value.scale_dtype);
    }
    cache.block_table  = Tensor(d_table.data(), DType::I32, {pages});
    cache.head_dim     = kDim;
    cache.num_kv_heads = kv_heads;
    cache.storage      = storage;

    // The represented cache the oracle reads, [position][head][dim].
    std::vector<double> key(k.size()), value(v.size());
    if (!append_cache) {
        std::vector<std::uint16_t> paged_k(plane_elements(kDim)), paged_v(paged_k.size());
        for (int p = 0; p < length; ++p) {
            for (int h = 0; h < kv_heads; ++h) {
                for (int d = 0; d < kDim; ++d) {
                    const std::size_t paged =
                        ((static_cast<std::size_t>(table[p / kPage]) * kv_heads + h) * kPage +
                         p % kPage) * kDim + d;
                    paged_k[paged] = f32_to_bf16(k[logical(p, h) + d]);
                    paged_v[paged] = f32_to_bf16(v[logical(p, h) + d]);
                    key[logical(p, h) + d]   = k[logical(p, h) + d];
                    value[logical(p, h) + d] = v[logical(p, h) + d];
                }
            }
        }
        d_k->copy_from_host(paged_k.data(), paged_k.size() * 2);
        d_v->copy_from_host(paged_v.data(), paged_v.size() * 2);
    } else {
        // The append writes the cache in calls of at most 1,024 positions, as a prefill would.
        const auto kb = encode(k), vb = encode(v);
        const auto input_type  = native_half ? DType::FP32 : DType::BF16;
        const auto input_bytes = dtype_size(input_type);
        GuardedDeviceBuffer d_kin(k.size() * input_bytes), d_vin(v.size() * input_bytes),
            d_positions(length * 4);
        d_kin.copy_from_host(native_half ? static_cast<const void*>(k.data()) : kb.data(),
                             d_kin.bytes());
        d_vin.copy_from_host(native_half ? static_cast<const void*>(v.data()) : vb.data(),
                             d_vin.bytes());
        std::vector<std::int32_t> positions(static_cast<std::size_t>(length));
        std::iota(positions.begin(), positions.end(), 0);
        d_positions.copy_from_host(positions.data(), d_positions.bytes());
        for (int begin = 0; begin < length; begin += 1024) {
            const int count = std::min(1024, length - begin);
            const Tensor kin(static_cast<std::byte*>(d_kin.data()) +
                                 logical(begin, 0) * input_bytes,
                             input_type, {kDim, kv_heads, count});
            const Tensor vin(static_cast<std::byte*>(d_vin.data()) +
                                 logical(begin, 0) * input_bytes,
                             input_type, {kDim, kv_heads, count});
            const Tensor at(static_cast<std::int32_t*>(d_positions.data()) + begin, DType::I32,
                            {count});
            ops::kv_cache_append(kin, vin, at, cache, nullptr);
        }
        cuda_synchronize();
        const auto read = [&](GuardedDeviceBuffer& memory, std::int32_t leading, DType dtype) {
            HostPlane out;
            out.leading = leading;
            out.element = dtype_size(dtype);
            out.heads   = kv_heads;
            out.bytes   = from_device<std::uint8_t>(memory.data(),
                                                    plane_elements(leading) * out.element);
            return out;
        };
        const HostPlane hk = read(*d_k, layout.key.data_leading_extent, layout.key.data_dtype);
        const HostPlane hv =
            read(*d_v, layout.value.data_leading_extent, layout.value.data_dtype);
        const HostPlane hks = read(*d_ks, layout.key.scale_leading_extent, layout.key.scale_dtype);
        const HostPlane hvs =
            read(*d_vs, layout.value.scale_leading_extent, layout.value.scale_dtype);
        for (int p = 0; p < length; ++p) {
            for (int h = 0; h < kv_heads; ++h) {
                decode_row(storage, hk, hv, hks, hvs, table[p / kPage], h, p % kPage,
                           &key[logical(p, h)], &value[logical(p, h)]);
            }
        }
    }

    // Selections: every block when there are at most 512, else 512 distinct random ones.
    std::vector<int> selected(static_cast<std::size_t>(kTop) * tokens, -1), counts(tokens);
    for (int t = 0; t < tokens; ++t) {
        const int blocks = (first_position + t + 1) / 4;
        std::vector<int> all(blocks);
        std::iota(all.begin(), all.end(), 0);
        if (blocks > kTop) {
            std::shuffle(all.begin(), all.end(), random);
            all.resize(kTop);
            std::sort(all.begin(), all.end());
        }
        counts[t] = static_cast<int>(all.size());
        std::copy(all.begin(), all.end(), selected.begin() + static_cast<std::ptrdiff_t>(t) * kTop);
    }
    const float scale = 1.0f / 16.0f;
    std::vector<double> expected(q.size());
    for (int t = 0; t < tokens; ++t) {
        const int p = first_position + t, tail = (p + 1) / 4 * 4;
        std::vector<int> positions;
        for (int i = 0; i < counts[t]; ++i)
            for (int j = 0; j < 4; ++j) positions.push_back(selected[static_cast<std::size_t>(t) * kTop + i] * 4 + j);
        for (int j = tail; j <= p; ++j) positions.push_back(j);
        for (int h = 0; h < q_heads; ++h) {
            const int kv = h / group;
            std::array<double, kDim> query{};
            for (int d = 0; d < kDim; ++d) query[d] = q[(static_cast<std::size_t>(t) * q_heads + h) * kDim + d];
            if (rotated_keys) hadamard(query.data());
            std::vector<double> logits(positions.size());
            double maximum = -INFINITY;
            for (std::size_t i = 0; i < positions.size(); ++i) {
                double dot = 0;
                for (int d = 0; d < kDim; ++d) dot += query[d] * key[logical(positions[i], kv) + d];
                logits[i] = dot * scale;
                maximum   = std::max(maximum, logits[i]);
            }
            double sum = 0;
            for (double& l : logits) sum += (l = std::exp(l - maximum));
            std::array<double, kDim> output{};
            for (int d = 0; d < kDim; ++d) {
                double o = 0;
                for (std::size_t i = 0; i < positions.size(); ++i) o += logits[i] * value[logical(positions[i], kv) + d];
                output[d] = o / sum;
            }
            if (rotated_values) hadamard(output.data());
            for (int d = 0; d < kDim; ++d) expected[(static_cast<std::size_t>(t) * q_heads + h) * kDim + d] = output[d];
        }
    }
    std::vector<std::unique_ptr<GuardedDeviceBuffer>> pool;
    if (streamed) {
        // Reorder the same represented rows into a fragmented four-position pool.
        constexpr int page_size = ops::kKvStreamPageTokens;
        const int slots = (length + page_size - 1) / page_size;
        std::vector<std::int32_t> slot_table(slots);
        std::iota(slot_table.rbegin(), slot_table.rend(), 0);
        const auto reblock = [&](Tensor& plane) {
            if (plane.data == nullptr) { return; }
            const auto row_bytes = std::size_t(plane.ne[0]) * dtype_size(plane.dtype);
            const auto original = from_device<std::uint8_t>(plane.data, plane.numel() *
                                                                       dtype_size(plane.dtype));
            std::vector<std::uint8_t> bytes(std::size_t(slots) * kv_heads * page_size * row_bytes);
            for (int p = 0; p < length; ++p) {
                for (int h = 0; h < kv_heads; ++h) {
                    const auto src = (std::size_t(table[p / kPage]) * kv_heads + h) * kPage +
                                     p % kPage;
                    const auto dst = (std::size_t(slot_table[p / page_size]) * kv_heads + h) *
                                         page_size + p % page_size;
                    std::memcpy(bytes.data() + dst * row_bytes, original.data() + src * row_bytes,
                                row_bytes);
                }
            }
            pool.push_back(std::make_unique<GuardedDeviceBuffer>(bytes.size()));
            pool.back()->copy_from_host(bytes.data(), bytes.size());
            plane = Tensor(pool.back()->data(), plane.dtype, {plane.ne[0], page_size, kv_heads,
                                                               slots});
        };
        reblock(cache.k_pages);
        reblock(cache.v_pages);
        reblock(cache.k_scale_pages);
        reblock(cache.v_scale_pages);
        pool.push_back(std::make_unique<GuardedDeviceBuffer>(slot_table.size() * sizeof(int)));
        pool.back()->copy_from_host(slot_table.data(), pool.back()->bytes());
        cache.block_table = Tensor(pool.back()->data(), DType::I32, {slots});
    }
    GuardedDeviceBuffer d_selected(selected.size() * 4), d_counts(counts.size() * 4);
    const auto qb = encode(q);
    d_q.copy_from_host(qb.data(), d_q.bytes());
    d_selected.copy_from_host(selected.data(), d_selected.bytes());
    d_counts.copy_from_host(counts.data(), d_counts.bytes());
    Tensor t_q(d_q.data(), DType::BF16, {kDim, q_heads, tokens});
    Tensor t_out(d_out.data(), DType::BF16, {kDim, q_heads, tokens});
    Tensor t_selected(d_selected.data(), DType::I32, {kTop, tokens});
    Tensor t_counts(d_counts.data(), DType::I32, {tokens});
    const Tensor t_first(d_first.data(), DType::I32, {1});
    WorkspaceArena workspace(ops::sparse_softmax_attention_workspace_bytes(tokens));
    const auto attend = [&] {
        ops::sparse_softmax_attention(t_q, t_first, t_selected, t_counts, cache, scale, workspace,
                                      t_out, nullptr);
        cuda_synchronize();
    };
    std::vector<std::uint16_t> scalar;
    if (packed) {
        const std::string key = std::string("sparse_attention/") + storage_name(storage) +
            (streamed ? "/4/" : "/64/") + std::to_string(kv_heads) + "x" + std::to_string(group) +
            (tokens <= 8 ? "/split" : "/simt");
        {
            const ops::DeviceRouteForce force(key, "scalar");
            attend();
            scalar = from_device<std::uint16_t>(d_out.data(), q.size());
        }
        const ops::DeviceRouteForce force(key, "packed");
        attend();
    } else {
        attend();
    }
    const std::string label = std::string("sparse attention ") + storage_name(storage) +
                              " p=" + std::to_string(first_position) + " T=" + std::to_string(tokens) +
                              " kv_heads=" + std::to_string(kv_heads) +
                              " group=" + std::to_string(group) +
                              (streamed ? " streamed" : "") + (packed ? " packed" : "");
    int failures = verify_reduction(label, from_device_bf16(d_out.data(), q.size()), expected,
                                    {4.0e-3, 1.0e-4, 2.0 * 3.90625e-3});
    if (packed) {
        failures += verify_exact(label.c_str(), from_device<std::uint16_t>(d_out.data(), q.size()),
                                 scalar);
    }
    if (storage == KvCacheStorage::Int8Group64 && tokens >= 2 && tokens <= 8 &&
        kv_heads == 2 && group == 8 && !streamed) {
        std::vector<std::int32_t> pos(tokens);
        std::iota(pos.begin(), pos.end(), first_position);
        DeviceBuffer positions = to_device(pos);
        Tensor at(positions.p, DType::I32, {tokens});
        ops::SparseDecodeRows rows{};
        std::vector<std::uint8_t> zeros(d_v->bytes(), 0);
        DeviceBuffer empty = to_device(zeros);
        // The nonzero rows require their shuffled table. Odd rows have zero values
        // and use the identity fallback, as a call without per-sequence mappings would.
        auto fallback = table;
        std::iota(fallback.begin(), fallback.end(), 0);
        DeviceBuffer identity = to_device(fallback);
        auto reference = expected;
        for (int j = 0; j < tokens; ++j) {
            rows.rows[j] = {cache.k_pages.data, j % 2 ? empty.p : cache.v_pages.data,
                            cache.k_scale_pages.data, cache.v_scale_pages.data,
                            j % 2 ? nullptr : static_cast<const std::int32_t*>(d_table.data())};
            if (j % 2) {
                std::fill_n(reference.begin() + j * kDim * q_heads, kDim * q_heads, 0.0);
            }
        }
        ops::sparse_decode_rows(t_q, at, t_selected, t_counts, rows,
                                Tensor(identity.p, DType::I32, {pages}), scale, workspace, t_out, nullptr);
        cuda_synchronize();
        failures += verify_reduction(label + " rows", from_device_bf16(d_out.data(), q.size()),
                                     reference, {4.0e-3, 1.0e-4, 2.0 * 3.90625e-3});
        attend();
    }
    if (tokens <= 8) {
        // The merge with an output gate writes the bytes of sigmoid_mul after the call above.
        std::vector<float> gate(q.size());
        fill_uniform(gate, seed + 4, -6.0f, 6.0f);
        const auto gb = encode(gate);
        GuardedDeviceBuffer d_gate(gb.size() * 2), d_gated(q.size() * 2);
        d_gate.copy_from_host(gb.data(), d_gate.bytes());
        Tensor flat(d_out.data(), DType::BF16, {kDim * q_heads, tokens});
        ops::sigmoid_mul(Tensor(d_gate.data(), DType::BF16, {kDim * q_heads, tokens}), flat,
                         nullptr);
        Tensor t_gated(d_gated.data(), DType::BF16, {kDim, q_heads, tokens});
        ops::sparse_softmax_attention(t_q, t_first, t_selected, t_counts, cache, scale, workspace,
                                      t_gated, nullptr, {.data = d_gate.data()});
        cuda_synchronize();
        failures += verify_exact((label + " gated").c_str(),
                                 from_device<std::uint16_t>(d_gated.data(), q.size()),
                                 from_device<std::uint16_t>(d_out.data(), q.size()));
        failures += d_gate.verify_guards(label.c_str()) + d_gated.verify_guards(label.c_str());
    }
    for (const auto& memory : pool) { failures += memory->verify_guards(label.c_str()); }
    for (auto* memory : {d_k.get(), d_v.get(), d_ks.get(), d_vs.get(), &d_q, &d_out, &d_selected,
                         &d_counts, &d_table, &d_first}) {
        failures += memory->verify_guards(label.c_str());
    }
    return failures;
}

// sparse_attention_enter writes the queries and the cache rows of rmsnorm_rope and kv_cache_append,
// byte for byte, over a page boundary too, and nothing else of the cache.
int enter(int first_position, int tokens, int kv_heads, int group, std::uint32_t seed) {
    const int q_heads = group * kv_heads, pages = (first_position + tokens + kPage - 1) / kPage;
    const std::string label = "sparse attention entry p=" + std::to_string(first_position) +
                              " T=" + std::to_string(tokens) + " heads=" + std::to_string(q_heads) +
                              "/" + std::to_string(kv_heads);
    const std::size_t plane = std::size_t(kDim) * kPage * kv_heads * pages;
    const auto random       = [&](std::size_t count, float low, float high) {
        std::vector<float> values(count);
        fill_uniform(values, seed++, low, high);
        std::vector<std::uint16_t> bits(count);
        for (std::size_t i = 0; i < count; ++i) bits[i] = f32_to_bf16(values[i]);
        return bits;
    };
    const std::size_t q_count = std::size_t(kDim) * q_heads * tokens,
                      k_count = std::size_t(kDim) * kv_heads * tokens;
    DeviceBuffer d_q          = to_device(random(q_count, -3.0f, 3.0f)),
                 d_k          = to_device(random(k_count, -3.0f, 3.0f)),
                 d_v          = to_device(random(k_count, -2.0f, 2.0f)),
                 d_qn         = to_device(random(kDim, 0.2f, 1.8f)),
                 d_kn         = to_device(random(kDim, 0.2f, 1.8f));
    std::vector<std::int32_t> table(pages), positions(tokens), rope(tokens);
    std::iota(table.rbegin(), table.rend(), 0);
    std::iota(positions.begin(), positions.end(), first_position);
    std::iota(rope.begin(), rope.end(), first_position + 11);
    DeviceBuffer d_table = to_device(table), d_positions = to_device(positions),
                 d_rope = to_device(rope);

    struct Side {
        GuardedDeviceBuffer k, v, q;
        PagedKVLayerView cache{};

        Side(std::size_t plane, std::size_t queries) : k(plane * 2), v(plane * 2), q(queries * 2) {
            k.fill(0x5a);
            v.fill(0x5a);
            q.fill(0x5a);
        }
    };

    Side apart(plane, q_count), joined(plane, q_count);
    for (Side* side : {&apart, &joined}) {
        side->cache.k_pages = Tensor(side->k.data(), DType::BF16, {kDim, kPage, kv_heads, pages});
        side->cache.v_pages = Tensor(side->v.data(), DType::BF16, {kDim, kPage, kv_heads, pages});
        side->cache.block_table  = Tensor(d_table.p, DType::I32, {pages});
        side->cache.head_dim     = kDim;
        side->cache.num_kv_heads = kv_heads;
        side->cache.storage      = KvCacheStorage::BFloat16;
    }
    if (!ops::sparse_attention_enters(joined.cache, q_heads, tokens)) {
        std::cout << "SKIP " << label << ": not on this device\n";
        return 0;
    }
    const Tensor t_rope(d_rope.p, DType::I32, {tokens}), t_at(d_positions.p, DType::I32, {tokens}),
        q_norm(d_qn.p, DType::BF16, {kDim}), k_norm(d_kn.p, DType::BF16, {kDim});
    Tensor q(d_q.p, DType::BF16, {kDim, q_heads, tokens}),
        k(d_k.p, DType::BF16, {kDim, kv_heads, tokens}),
        v(d_v.p, DType::BF16, {kDim, kv_heads, tokens});
    Tensor q_joined(joined.q.data(), DType::BF16, {kDim, q_heads, tokens});
    ops::sparse_attention_enter({.rope_positions = &t_rope,
                                 .positions      = &t_at,
                                 .q_norm         = &q_norm,
                                 .k_norm         = &k_norm,
                                 .q              = &q,
                                 .k              = &k,
                                 .v              = &v},
                                joined.cache, q_joined, nullptr);
    DeviceBuffer d_key(k_count * 2);
    Tensor q_apart(apart.q.data(), DType::BF16, {kDim, q_heads, tokens}),
        key(d_key.p, DType::BF16, {kDim, kv_heads, tokens});
    ops::rmsnorm_rope(t_rope, q_norm, k_norm, q, k, q_apart, key, nullptr);
    ops::kv_cache_append(key, v, t_at, apart.cache, nullptr);
    cuda_synchronize();
    int failures    = 0;
    const auto same = [&](const char* what, GuardedDeviceBuffer& a, GuardedDeviceBuffer& b) {
        failures += verify_exact((label + what).c_str(),
                                 from_device<std::uint16_t>(a.data(), a.bytes() / 2),
                                 from_device<std::uint16_t>(b.data(), b.bytes() / 2));
        failures += a.verify_guards(label.c_str());
    };
    same(" queries", joined.q, apart.q);
    same(" keys", joined.k, apart.k);
    same(" values", joined.v, apart.v);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (int n : {2, 4, 7, 8}) {
        failures += run(KvCacheStorage::Int8Group64, 59, n, 9362u + n, 2, 8);
    }
    for (const KvCacheStorage storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
          KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, KvCacheStorage::Nvfp4Group16,
          KvCacheStorage::Fp8KeyNvfp4Value, KvCacheStorage::RotatedLloyd4KeyInt4Value,
          KvCacheStorage::RotatedInt4KeyInt4ValueE8, KvCacheStorage::RotatedE8RootKeyInt4Value,
          KvCacheStorage::Bf16Packed, KvCacheStorage::Float16}) {
        failures += run(storage, 0, 1, 9100u);    // one key: the query itself
        failures += run(storage, 5, 4, 9101u);    // short context, tails 2,3,0,1
        failures += run(storage, 2047, 9, 9102u); // across the 512-block edge
        failures += run(storage, 4096, 3, 9103u); // a full selection
        failures += run(storage, 9000, 1, 9104u);
        failures += run(storage, 6001, 8, 9105u); // the widest split call, every split busy
        failures += run(storage, 0, 12, 9108u);   // a wide call within one partial tile
        failures += run(storage, 6001, 24, 9109u); // a wide call over full selections
        // A tensor-parallel share of one KV head: an unsplit and a split call.
        failures += run(storage, 2047, 9, 9106u, 1);
        failures += run(storage, 6001, 8, 9107u, 1);
        // Dense Qwen4's four KV heads of six query heads each: the layer, unsplit and split, and
        // the two wide calls above.
        failures += run(storage, 2047, 9, 9130u, 4, 6);
        failures += run(storage, 6001, 8, 9131u, 4, 6);
        failures += run(storage, 0, 12, 9132u, 4, 6);
        failures += run(storage, 6001, 24, 9133u, 4, 6);
        // Qwen4-35B-A3B's two KV heads of eight query heads each, and a tensor-parallel share of
        // one: unsplit, split and the two wide calls.
        failures += run(storage, 2047, 9, 9140u, 2, 8);
        failures += run(storage, 6001, 8, 9141u, 2, 8);
        failures += run(storage, 0, 12, 9142u, 2, 8);
        failures += run(storage, 6001, 24, 9143u, 2, 8);
        failures += run(storage, 2047, 9, 9144u, 1, 8);
        failures += run(storage, 6001, 24, 9145u, 1, 8);
        // Dense Qwen4 4B's four query heads per KV head (4x4 = 16, 2x4 = 8, and TP share 1x4 = 4).
        failures += run(storage, 2047, 9, 9150u, 4, 4);
        failures += run(storage, 6001, 8, 9151u, 4, 4);
        failures += run(storage, 0, 12, 9152u, 4, 4);
        failures += run(storage, 6001, 24, 9153u, 4, 4);
        failures += run(storage, 2047, 9, 9154u, 2, 4);
        failures += run(storage, 6001, 8, 9155u, 1, 4);
    }
    for (const auto& [kv_heads, group] : {std::pair{2, 8}, std::pair{2, 12}, std::pair{4, 6}}) {
        for (const int tokens : {1, 2, 3, 5, 8}) {
            failures += enter(61, tokens, kv_heads, group, 9300u);
            failures += enter(0, tokens, kv_heads, group, 9400u);
        }
    }
    // Tensor-parallel shares of dense Qwen4's KV heads: three, two and one of them, so the merge
    // runs at 18, 12 and 6 query heads (and 12, 8 and 4 for query_group = 4).
    for (const KvCacheStorage storage : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64}) {
        for (const int kv_heads : {3, 2, 1}) {
            failures += run(storage, 2047, 9, 9110u + kv_heads, kv_heads, 6);
            failures += run(storage, 6001, 8, 9120u + kv_heads, kv_heads, 6);
            failures += run(storage, 2047, 9, 9160u + kv_heads, kv_heads, 4);
            failures += run(storage, 6001, 8, 9170u + kv_heads, kv_heads, 4);
        }
    }
    for (const auto storage : {KvCacheStorage::Int8Group64,
                               KvCacheStorage::RotatedInt8KeyInt4ValueGroup64}) {
        for (const int group : {4, 6, 8, 12}) {
            for (const bool streamed : {false, true}) {
                for (const int tokens : {8, 9}) {
                    failures += run(storage, 137, tokens, 9500u + group, 1, group, streamed, true);
                }
            }
        }
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " sparse_softmax_attention\n";
    return failures == 0 ? 0 : 1;
}
