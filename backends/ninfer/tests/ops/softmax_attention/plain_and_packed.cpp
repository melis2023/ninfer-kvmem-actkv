#include "ninfer/ops/softmax_attention.h"

#include "core/arena.h"
#include "core/device_buffer.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// The registered profiles: D=64 (the Inkling 2, DeepSeek-V4.1 and small Qwen3.5 towers), D=72 (the
// Qwen3.5 and Gemma 4 towers), D=96 (Muse Glimmer's tower) and D=128 (Mistral 5's Pixtral tower),
// 16 heads or, in Qwen3.5-0.8B's tower, 12, scale 1/sqrt(D).
constexpr int kHeads = 16;

ops::AttentionHeadGeometry geometry_of(int dim, int heads = kHeads) { return {dim, heads, heads}; }

float scale_of(int dim) {
    return dim == 64   ? 0.125F
           : dim == 72 ? 0.11785113019775792073F
           : dim == 96 ? 0.10206207261596575410F
                       : 0.08838834764831844055F;
}

constexpr ReductionCriterion kPackedAttentionBf16Criterion{
    .relative_l2                     = 2.5e-3,
    .gross_absolute                  = 1e-3,
    .gross_relative_to_max_reference = kBf16GrossRelativeFloor,
};

std::size_t index_of(int dim, int heads, int token, int head, int d) {
    return (static_cast<std::size_t>(token) * static_cast<std::size_t>(heads) +
            static_cast<std::size_t>(head)) *
               static_cast<std::size_t>(dim) +
           static_cast<std::size_t>(d);
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

void packed_attention_oracle(int dim, int heads, const std::vector<float>& q,
                             const std::vector<float>& k, const std::vector<float>& v,
                             const std::vector<int>& cu_seqlens, std::vector<double>& out) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    out.assign(q.size(), 0.0);

    for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
        const int begin = cu_seqlens[segment];
        const int end   = cu_seqlens[segment + 1];
        naive_dense_softmax_attention(
            geometry_of(dim, heads), end - begin, end - begin, scale,
            [&](int d, int head, int token) {
                return static_cast<double>(q[index_of(dim, heads, begin + token, head, d)]);
            },
            [&](int d, int head, int token) {
                return static_cast<double>(k[index_of(dim, heads, begin + token, head, d)]);
            },
            [&](int d, int head, int token) {
                return static_cast<double>(v[index_of(dim, heads, begin + token, head, d)]);
            },
            [](int, int) { return true; },
            [&](int d, int head, int token, double value) {
                out[index_of(dim, heads, begin + token, head, d)] = value;
            });
    }
}

enum class StorageProfile {
    Contiguous,
    InterleavedQkv,
};

enum class PublicEntry {
    Plain,
    CuSeqlensArena,
    UniformSegments,
};

enum class InputProfile {
    Random,
    SegmentIsolation,
};

const char* storage_name(StorageProfile profile) {
    return profile == StorageProfile::Contiguous ? "contiguous" : "interleaved-qkv";
}

const char* entry_name(PublicEntry entry) {
    switch (entry) {
    case PublicEntry::Plain:
        return "plain";
    case PublicEntry::CuSeqlensArena:
        return "cu-arena";
    case PublicEntry::UniformSegments:
        return "uniform";
    }
    return "unknown";
}

int run_case(int dim, const std::vector<int>& cu_seqlens, std::uint32_t seed,
             StorageProfile storage_profile, PublicEntry entry,
             InputProfile input_profile = InputProfile::Random, int heads = kHeads) {
    const ops::AttentionHeadGeometry geometry = geometry_of(dim, heads);
    const float scale                         = scale_of(dim);
    const int tokens                          = cu_seqlens.back();
    const std::size_t token_plane             = static_cast<std::size_t>(heads) * dim;
    const std::size_t value_count = static_cast<std::size_t>(tokens) * token_plane;
    std::vector<float> q(value_count);
    std::vector<float> k(value_count);
    std::vector<float> v(value_count);
    fill_uniform(q, seed, -1.0f, 1.0f);
    fill_uniform(k, seed + 1, -1.0f, 1.0f);
    fill_uniform(v, seed + 2, -2.0f, 2.0f);
    if (input_profile == InputProfile::SegmentIsolation) {
        std::fill(q.begin(), q.end(), 0.0f);
        std::fill(k.begin(), k.end(), 0.0f);
        for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
            const float segment_value = (segment & 1u) == 0 ? 4.0f : -3.0f;
            for (int token = cu_seqlens[segment]; token < cu_seqlens[segment + 1]; ++token) {
                std::fill_n(v.data() + static_cast<std::size_t>(token) * token_plane, token_plane,
                            segment_value);
            }
        }
    }
    round_to_bf16(q);
    round_to_bf16(k);
    round_to_bf16(v);

    std::vector<double> reference;
    packed_attention_oracle(dim, heads, q, k, v, cu_seqlens, reference);

    const auto q_expected = bf16_bits(q);
    const auto k_expected = bf16_bits(k);
    const auto v_expected = bf16_bits(v);

    DeviceBuffer q_storage;
    DeviceBuffer k_storage;
    DeviceBuffer v_storage;
    DeviceBuffer interleaved_storage;
    Tensor q_tensor;
    Tensor k_tensor;
    Tensor v_tensor;
    std::vector<std::uint16_t> interleaved_expected;

    if (storage_profile == StorageProfile::Contiguous) {
        q_storage = to_device(q_expected);
        k_storage = to_device(k_expected);
        v_storage = to_device(v_expected);
        q_tensor  = Tensor(q_storage.p, DType::BF16, {dim, heads, tokens});
        k_tensor  = Tensor(k_storage.p, DType::BF16, {dim, heads, tokens});
        v_tensor  = Tensor(v_storage.p, DType::BF16, {dim, heads, tokens});
    } else {
        interleaved_expected.resize(value_count * 3);
        for (int token = 0; token < tokens; ++token) {
            const std::size_t source = static_cast<std::size_t>(token) * token_plane;
            const std::size_t target = static_cast<std::size_t>(token) * token_plane * 3;
            std::copy_n(q_expected.data() + source, token_plane,
                        interleaved_expected.data() + target);
            std::copy_n(k_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane);
            std::copy_n(v_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane * 2);
        }
        interleaved_storage = to_device(interleaved_expected);
        q_tensor            = Tensor(interleaved_storage.p, DType::BF16, {dim, heads, tokens});
        q_tensor.nb[2]      = static_cast<std::int64_t>(token_plane * 3 * sizeof(std::uint16_t));
        k_tensor            = q_tensor;
        v_tensor            = q_tensor;
        k_tensor.data =
            static_cast<std::uint8_t*>(interleaved_storage.p) + token_plane * sizeof(std::uint16_t);
        v_tensor.data = static_cast<std::uint8_t*>(interleaved_storage.p) +
                        token_plane * 2 * sizeof(std::uint16_t);
    }

    DeviceBuffer d_cu_seqlens = to_device_i32(cu_seqlens);
    Tensor cu_tensor(d_cu_seqlens.p, DType::I32, {static_cast<std::int32_t>(cu_seqlens.size())});
    GuardedDeviceBuffer d_out(value_count * sizeof(std::uint16_t));
    d_out.fill(0x7f);
    Tensor out_tensor(d_out.data(), DType::BF16, {dim, heads, tokens});

    const std::int32_t segments       = static_cast<std::int32_t>(cu_seqlens.size()) - 1;
    const std::size_t workspace_bytes = ops::packed_softmax_attention_workspace_capacity_bytes(
        geometry, tokens, tokens, segments, segments);
    DeviceArena workspace(std::max<std::size_t>(256, workspace_bytes));

    if (entry == PublicEntry::Plain) {
        if (cu_seqlens.size() != 2) {
            throw std::logic_error("plain case requires exactly one segment");
        }
        ops::softmax_attention(q_tensor, k_tensor, v_tensor, geometry, scale, workspace,
                               out_tensor, nullptr);
    } else if (entry == PublicEntry::CuSeqlensArena) {
        ops::packed_softmax_attention(q_tensor, k_tensor, v_tensor, geometry, scale, cu_tensor,
                                      workspace, out_tensor, nullptr);
    } else {
        const int segment_length = cu_seqlens[1] - cu_seqlens[0];
        for (std::size_t segment = 1; segment + 1 < cu_seqlens.size(); ++segment) {
            if (cu_seqlens[segment + 1] - cu_seqlens[segment] != segment_length) {
                throw std::logic_error("uniform case requires equal segments");
            }
        }
        ops::packed_softmax_attention(q_tensor, k_tensor, v_tensor, geometry, scale,
                                      segment_length, out_tensor, nullptr);
    }
    cuda_synchronize();

    const std::string label = "packed_softmax_attention D=" + std::to_string(dim) +
                              " H=" + std::to_string(heads) + " T=" + std::to_string(tokens) +
                              " S=" + std::to_string(cu_seqlens.size() - 1) + " " +
                              storage_name(storage_profile) + " " + entry_name(entry);
    const std::string qualified_label =
        input_profile == InputProfile::SegmentIsolation ? label + " segment-isolation" : label;
    int failures =
        verify_reduction(qualified_label.c_str(), from_device_bf16(d_out.data(), value_count),
                         reference, kPackedAttentionBf16Criterion);
    failures += d_out.verify_guards((qualified_label + " output guards").c_str());
    if (storage_profile == StorageProfile::Contiguous) {
        failures += verify_exact((qualified_label + " q unchanged").c_str(),
                                 from_device<std::uint16_t>(q_storage, value_count), q_expected);
        failures += verify_exact((qualified_label + " k unchanged").c_str(),
                                 from_device<std::uint16_t>(k_storage, value_count), k_expected);
        failures += verify_exact((qualified_label + " v unchanged").c_str(),
                                 from_device<std::uint16_t>(v_storage, value_count), v_expected);
    } else {
        failures += verify_exact(
            (qualified_label + " qkv storage unchanged").c_str(),
            from_device<std::uint16_t>(interleaved_storage, interleaved_expected.size()),
            interleaved_expected);
    }
    if (entry != PublicEntry::UniformSegments) {
        failures += verify_exact((qualified_label + " cu_seqlens unchanged").c_str(),
                                 from_device<int>(d_cu_seqlens, cu_seqlens.size()), cu_seqlens);
        if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
            std::cerr << qualified_label << ": workspace query/execution high-water mismatch\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int run_softmax_attention_plain_and_packed_tests() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }

    int failures = 0;
    for (const int dim : {64, 72, 96, 128}) {
        const ops::AttentionHeadGeometry geometry = geometry_of(dim);
        if (ops::packed_softmax_attention_workspace_capacity_bytes(geometry, 4, 194, 1, 1) != 0 ||
            ops::packed_softmax_attention_workspace_capacity_bytes(geometry, 4, 194, 1, 3) !=
                ops::packed_softmax_attention_workspace_capacity_bytes(geometry, 194, 194, 3, 3)) {
            std::cerr << "packed_softmax_attention D=" << dim
                      << " rectangular capacity missed its maximal legal pair\n";
            ++failures;
        }
        try {
            (void)ops::packed_softmax_attention_workspace_capacity_bytes(geometry, 1, 2, 3, 4);
            std::cerr << "packed_softmax_attention accepted an envelope without a legal segment "
                         "pair\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
        failures += run_case(dim, {0, 4}, 11u, StorageProfile::Contiguous, PublicEntry::Plain);
        failures +=
            run_case(dim, {0, 4}, 1u, StorageProfile::Contiguous, PublicEntry::CuSeqlensArena);
        failures += run_case(dim, {0, 4, 11}, 7u, StorageProfile::InterleavedQkv,
                             PublicEntry::CuSeqlensArena, InputProfile::SegmentIsolation);
        failures += run_case(dim, {0, 64, 129, 194}, 31u, StorageProfile::InterleavedQkv,
                             PublicEntry::CuSeqlensArena);
        failures += run_case(dim, {0, 68, 136}, 101u, StorageProfile::InterleavedQkv,
                             PublicEntry::UniformSegments);
        failures += run_case(dim, {0, 256}, 2026u, StorageProfile::InterleavedQkv,
                             PublicEntry::CuSeqlensArena);
    }
    // The towers' shapes: one image's patches in one segment, a partial last tile of 64; Inkling
    // 2's class row makes its count odd, its Q, K and V rows interleaved.
    failures += run_case(128, {0, 1100}, 6440u, StorageProfile::Contiguous, PublicEntry::Plain);
    failures +=
        run_case(128, {0, 1100}, 1610u, StorageProfile::Contiguous, PublicEntry::UniformSegments);
    failures +=
        run_case(64, {0, 1025}, 4097u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments);
    // Qwen3.5-0.8B's tower: twelve heads, one image's patches and a clip's frames.
    for (const auto entry : {PublicEntry::Plain, PublicEntry::CuSeqlensArena}) {
        failures += run_case(64, {0, 1036}, 1036u, StorageProfile::InterleavedQkv, entry,
                             InputProfile::Random, 12);
    }
    failures += run_case(64, {0, 252, 504, 700}, 700u, StorageProfile::InterleavedQkv,
                         PublicEntry::CuSeqlensArena, InputProfile::SegmentIsolation, 12);
    failures += run_case(64, {0, 260, 520}, 520u, StorageProfile::InterleavedQkv,
                         PublicEntry::UniformSegments, InputProfile::Random, 12);
    for (const ops::AttentionHeadGeometry refused :
         {ops::AttentionHeadGeometry{64, 8, 8}, ops::AttentionHeadGeometry{64, 16, 12}}) {
        try {
            (void)ops::packed_softmax_attention_workspace_capacity_bytes(refused, 4, 4, 1, 1);
            std::cerr << "packed_softmax_attention accepted " << refused.query_heads << " over "
                      << refused.kv_heads << " heads\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    // Muse Glimmer's tower: a 54 x 36 grid of patches in window order, its 32 x 32 window, the
    // 22 x 32, 32 x 4 and 22 x 4 remainders as segments, then the whole grid in one; Q, K and V
    // interleaved.
    failures += run_case(96, {0, 1024, 1728, 1856, 1944}, 1944u, StorageProfile::InterleavedQkv,
                         PublicEntry::CuSeqlensArena);
    failures += run_case(96, {0, 1944}, 4099u, StorageProfile::InterleavedQkv, PublicEntry::Plain);
    for (const auto [dim, scale] : {std::pair{64, 0.11785113019775792073F},
                                    std::pair{72, 0.08838834764831844055F},
                                    std::pair{128, 0.11785113019775792073F},
                                    std::pair{96, 0.08838834764831844055F},
                                    std::pair{80, 0.11180339887498948482F}}) {
        try {
            (void)ops::packed_softmax_attention_workspace_capacity_bytes(
                geometry_of(dim), 4, 4, 1, 1);
            if (dim == 80) {
                std::cerr << "packed_softmax_attention accepted head dimension 80\n";
                ++failures;
            }
        } catch (const std::invalid_argument&) {
            if (dim != 80) {
                std::cerr << "packed_softmax_attention refused head dimension " << dim << '\n';
                ++failures;
            }
        }
        DeviceBuffer storage = to_device(std::vector<std::uint16_t>(std::size_t(dim) * kHeads * 4));
        Tensor tensor(storage.p, DType::BF16, {dim, kHeads, 4});
        DeviceArena workspace(256);
        try {
            ops::softmax_attention(tensor, tensor, tensor, geometry_of(dim), scale, workspace,
                                   tensor, nullptr);
            std::cerr << "packed_softmax_attention accepted D=" << dim << " with scale " << scale
                      << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
    }

    if (failures != 0) {
        std::cerr << "packed_softmax_attention failures=" << failures << '\n';
        return 1;
    }
    std::cout << "packed_softmax_attention: PASS\n";
    return 0;
}
