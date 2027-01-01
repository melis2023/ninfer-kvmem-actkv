// Gemma 4's routed experts over Q4_0 banks through the GGUF bridge, driven as its executor drives
// them: a [gate; up] parent of 2 x 704 rows over 2816 inputs with a GeLU-tanh gate, and a down
// projection of 2816 rows over 704 inputs, a K that is no whole number of the matrix kernel's
// 256-value steps (its last step reads the next row, then the zero tail after the bank). Up to
// eight tokens take the vector kernels, wider calls the matrix kernel. Each stage is held against
// an FP64 product of the weights decoded on the host: the [gate; up] rows, the down rows of the
// middle the products themselves rounded to BF16, and the routed weighted sum. Expert-parallel
// parts (each over the pairs moe_keep_experts keeps and tables that hold only its experts, runs of
// consecutive experts or scattered sets) add up to the whole call's 2^-32 fixed-point sum bit for
// bit; a matrix call's whole sum is
// moe_weighted_rows of its rows, held against the same sum taken on the host. The decode kernels
// over a grouped call (moe_grouped_up, moe_grouped_down), whole and in two stages of its experts,
// give the vector kernels' middles, activations and sums bit for bit, at Gemma 4's widths and at
// Flint's (2048 and 512, a SiLU gate).

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/pinned_memory.h"
#include "largest_error.h"
#include "ops/common/fixed_point.cuh"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gguf = ops::gguf;

constexpr int kHidden = 2816, kWidth = 704, kExperts = 16, kTopK = 8;
constexpr int kBlock = 18, kBlockValues = 32; // Q4_0
constexpr std::size_t kTail = 512;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Q4_0 blocks with finite binary16 scales; their exact values decoded on the host.
struct Bank {
    int rows = 0, k = 0;
    std::int64_t row_bytes = 0, expert_bytes = 0;
    DeviceBuffer bytes;
    std::unique_ptr<PinnedHostBuffer> pinned;
    std::vector<float> exact; // [experts][rows][k]

    Bank(int rows_, int k_, std::mt19937& rng) : rows(rows_), k(k_) {
        row_bytes    = std::int64_t(k / kBlockValues) * kBlock;
        expert_bytes = row_bytes * rows;
        std::vector<std::uint8_t> host(std::size_t(expert_bytes) * kExperts);
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> scale(0.002f, 0.02f);
        exact.resize(std::size_t(kExperts) * rows * k);
        for (std::size_t b = 0; b < host.size() / kBlock; ++b) {
            std::uint8_t* block = host.data() + b * kBlock;
            const __half d      = __float2half(scale(rng));
            std::memcpy(block, &d, 2);
            for (int i = 2; i < kBlock; ++i) { block[i] = std::uint8_t(byte(rng)); }
            const float dv = __half2float(d);
            for (int j = 0; j < 16; ++j) {
                exact[b * kBlockValues + j]      = dv * float((block[2 + j] & 15) - 8);
                exact[b * kBlockValues + j + 16] = dv * float((block[2 + j] >> 4) - 8);
            }
        }
        pinned = std::make_unique<PinnedHostBuffer>(host.size());
        std::memcpy(pinned->data(), host.data(), host.size());
        bytes = DeviceBuffer(host.size() + kTail);
        check(cudaMemset(bytes.p, 0, host.size() + kTail), "zero a bank");
        bytes.copy_from_host(host.data(), host.size());
    }

    [[nodiscard]] const float* row(int expert, int r) const {
        return exact.data() + (std::size_t(expert) * rows + r) * k;
    }

    // Device table of expert bases, offset by `first_row` rows; entries of experts outside `held`
    // are null.
    [[nodiscard]] DeviceBuffer table(int first_row) const {
        std::vector<int> every(kExperts);
        std::iota(every.begin(), every.end(), 0);
        return table(first_row, every);
    }
    [[nodiscard]] DeviceBuffer table(int first_row, const std::vector<int>& held) const {
        std::vector<const void*> pointers(kExperts, nullptr);
        for (const int e : held) {
            pointers[e] = static_cast<const std::uint8_t*>(bytes.p) + e * expert_bytes +
                          first_row * row_bytes;
        }
        DeviceBuffer out(pointers.size() * sizeof(void*));
        out.copy_from_host(pointers.data(), pointers.size() * sizeof(void*));
        return out;
    }
};

double gelu_tanh(double x) {
    return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

struct Error {
    double rms = 0, max = 0;
};
Error compare(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0, den = 0, worst = 0, scale = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double d = double(got[i]) - want[i];
        num += d * d;
        den += want[i] * want[i];
        ninfer::test::keep_largest(worst, std::abs(d));
        scale = std::max(scale, std::abs(want[i]));
    }
    return {std::sqrt(num / std::max(den, 1e-30)), worst / std::max(scale, 1e-30)};
}

int report(const char* what, int tokens, const Error& e, double rms_bound, double max_bound) {
    const bool ok = std::isfinite(e.rms) && e.rms < rms_bound && e.max < max_bound;
    std::cout << (ok ? "OK   " : "FAIL ") << what << " T=" << tokens << " rms=" << e.rms
              << " max=" << e.max << '\n';
    return ok ? 0 : 1;
}

// Expert parallelism over the call of run(): `rows` are the whole call's down rows (the matrix
// path's, over `middle`, the BF16 middle of every pair).
int run_parts(int tokens, const Bank& gate_up, const Bank& down, const DeviceBuffer& d_x,
              const DeviceBuffer& d_ids, const DeviceBuffer& d_w, const DeviceBuffer& d_middle,
              const std::vector<float>& rows, const std::vector<float>& weights,
              const std::vector<std::int32_t>& ids) {
    const int pairs        = tokens * kTopK;
    const bool vector      = tokens <= gguf::kMaxVectorColumns;
    const int chunk        = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8;
    const std::size_t sums = std::size_t(tokens) * kHidden;
    const auto* x          = static_cast<const __nv_bfloat16*>(d_x.p);
    const auto* w          = static_cast<const float*>(d_w.p);
    DeviceBuffer act(vector ? gguf::vector_activation_bytes(kHidden, tokens)
                            : gguf::moe_matrix_activation_bytes(kHidden, pairs));
    if (vector) { gguf::quantize_vector_activation(x, kHidden, tokens, nullptr, act.p, nullptr); }
    // One part: the experts `held` into `fixed`, with `ids` kept as -1 outside them.
    const auto part = [&](const std::int32_t* routed, const std::vector<int>& held,
                          unsigned long long* fixed, std::vector<float>* part_rows) {
        DeviceBuffer kept(std::size_t(pairs) * 4), space(gguf::moe_routing_bytes(kExperts, pairs));
        auto* kept_p = static_cast<std::int32_t*>(kept.p);
        std::vector<std::int32_t> flags(kExperts, 0);
        for (const int e : held) { flags[e] = 1; }
        DeviceBuffer d_flags(flags.size() * 4);
        d_flags.copy_from_host(flags.data(), flags.size() * 4);
        gguf::moe_keep_experts(routed, pairs, static_cast<const std::int32_t*>(d_flags.p), kept_p,
                               nullptr);
        const gguf::MoeRouting routing =
            gguf::moe_sort_routes(kept_p, pairs, kExperts, space.p, nullptr);
        const int max_active      = std::max(1, std::min(pairs, int(held.size())));
        const DeviceBuffer gate_t = gate_up.table(0, held), up_t = gate_up.table(kWidth, held),
                           down_t = down.table(0, held);
        const gguf::MoeTable t_gu{static_cast<const void* const*>(gate_t.p), gate_up.row_bytes,
                                  2 * kWidth, kHidden};
        const gguf::MoeTable t_gate{static_cast<const void* const*>(gate_t.p), gate_up.row_bytes,
                                    kWidth, kHidden};
        const gguf::MoeTable t_up{static_cast<const void* const*>(up_t.p), gate_up.row_bytes,
                                  kWidth, kHidden};
        const gguf::MoeTable t_down{static_cast<const void* const*>(down_t.p), down.row_bytes,
                                    kHidden, kWidth};
        if (vector) {
            DeviceBuffer middle(std::size_t(pairs) * kWidth * 2),
                act2(gguf::vector_activation_bytes(kWidth, pairs));
            gguf::moe_vector_swiglu(gguf::GgmlType::Q4_0, t_gate, t_up, routing, max_active, kTopK,
                                    kTopK, act.p, tokens, static_cast<__nv_bfloat16*>(middle.p),
                                    chunk, nullptr, gguf::GateActivation::GeluTanh);
            gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(middle.p), kWidth,
                                             pairs, nullptr, act2.p, nullptr);
            check(cudaMemset(fixed, 0, sums * 8), "zero a part");
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights  = w;
            gguf::moe_vector_product(gguf::GgmlType::Q4_0, t_down, routing, max_active, 1, kTopK,
                                     act2.p, pairs, out, chunk, nullptr);
            return;
        }
        // The [gate; up] rows of the kept pairs, then the down rows of the whole call's middle.
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(gguf::GgmlType::Q4_0, kHidden, false), x, routing, pairs,
            kTopK, act.p, nullptr);
        DeviceBuffer d_gu(std::size_t(pairs) * 2 * kWidth * 4);
        gguf::moe_matrix_product(gguf::GgmlType::Q4_0, t_gu, routing, max_active, pairs, true,
                                 act.p, static_cast<float*>(d_gu.p), nullptr);
        DeviceBuffer act2(gguf::moe_matrix_activation_bytes(kWidth, pairs));
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(gguf::GgmlType::Q4_0, kWidth, false),
            static_cast<const __nv_bfloat16*>(d_middle.p), routing, pairs, 1, act2.p, nullptr);
        DeviceBuffer d_rows(std::size_t(pairs) * kHidden * 4);
        gguf::moe_matrix_product(gguf::GgmlType::Q4_0, t_down, routing, max_active, pairs, true,
                                 act2.p, static_cast<float*>(d_rows.p), nullptr);
        gguf::moe_weighted_rows(static_cast<const float*>(d_rows.p), kept_p, w, tokens, kTopK,
                                kHidden, fixed, nullptr);
        check(cudaDeviceSynchronize(), "matrix part");
        if (part_rows != nullptr) {
            part_rows->resize(std::size_t(pairs) * kHidden);
            d_rows.copy_to_host(part_rows->data(), part_rows->size() * 4);
        }
    };
    int failures = 0;
    // The whole call's sum: every expert in one part.
    DeviceBuffer d_whole(sums * 8);
    auto* whole_p = static_cast<unsigned long long*>(d_whole.p);
    std::vector<float> whole_rows;
    std::vector<int> every(kExperts);
    std::iota(every.begin(), every.end(), 0);
    part(static_cast<const std::int32_t*>(d_ids.p), every, whole_p,
         vector ? nullptr : &whole_rows);
    check(cudaDeviceSynchronize(), "whole part");
    std::vector<std::uint64_t> whole(sums);
    d_whole.copy_to_host(whole.data(), sums * 8);
    if (!vector) {
        // moe_weighted_rows against the host's fixed-point sum of the same rows (an exact oracle),
        // and the rows of one part over every expert against run()'s.
        std::vector<std::uint64_t> want(sums, 0);
        for (int p = 0; p < pairs; ++p) {
            for (int r = 0; r < kHidden; ++r) {
                want[std::size_t(p / kTopK) * kHidden + r] += static_cast<std::uint64_t>(
                    ops::fixed_product(whole_rows[std::size_t(p) * kHidden + r], weights[p]));
            }
        }
        const bool exact =
            want == whole && std::memcmp(whole_rows.data(), rows.data(), rows.size() * 4) == 0;
        std::cout << (exact ? "OK   " : "FAIL ") << "matrix weighted rows T=" << tokens
                  << (exact ? ": exact" : ": differ") << '\n';
        failures += exact ? 0 : 1;
    }
    (void)ids;
    // Runs of consecutive experts, and scattered sets (a profile's most routed on rank 0).
    const auto run_of = [](int begin, int end) {
        std::vector<int> held(std::size_t(end - begin));
        std::iota(held.begin(), held.end(), begin);
        return held;
    };
    const std::vector<std::vector<std::vector<int>>> divisions{
        {run_of(0, 5), run_of(5, 16)},
        {run_of(0, 1), run_of(1, 9), run_of(9, 16)},
        {{0, 3, 6, 9, 12, 15}, {1, 2, 4, 5, 7, 8, 10, 11, 13, 14}},
        {{2, 13}, {0, 4, 5, 8, 11, 15}, {1, 3, 6, 7, 9, 10, 12, 14}}};
    for (const auto& division : divisions) {
        std::vector<DeviceBuffer> parts;
        std::vector<const unsigned long long*> received;
        for (const auto& held : division) {
            parts.emplace_back(sums * 8);
            part(static_cast<const std::int32_t*>(d_ids.p), held,
                 static_cast<unsigned long long*>(parts.back().p), nullptr);
        }
        for (std::size_t r = 1; r < parts.size(); ++r) {
            received.push_back(static_cast<const unsigned long long*>(parts[r].p));
        }
        gguf::add_fixed_parts(static_cast<unsigned long long*>(parts[0].p), received.data(),
                              int(received.size()), std::int64_t(sums), nullptr);
        check(cudaDeviceSynchronize(), "expert-parallel parts");
        std::vector<std::uint64_t> got(sums);
        parts[0].copy_to_host(got.data(), sums * 8);
        const bool same = got == whole;
        std::cout << (same ? "OK   " : "FAIL ") << (vector ? "vector" : "matrix") << " T=" << tokens
                  << ": " << division.size() << " expert-parallel parts "
                  << (same ? "equal" : "differ from") << " the whole sum\n";
        failures += same ? 0 : 1;
    }
    return failures;
}

int run(int tokens, const Bank& gate_up, const Bank& down, std::mt19937& rng,
        ExpertDelivery* delivery = nullptr) {
    const int pairs = tokens * kTopK;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.05f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(tokens) * kHidden);
    for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
    std::vector<std::int32_t> ids(pairs);
    std::vector<float> weights(pairs);
    std::vector<int> pool(kExperts);
    std::iota(pool.begin(), pool.end(), 0);
    for (int t = 0; t < tokens; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < kTopK; ++j) {
            ids[t * kTopK + j]     = pool[j];
            weights[t * kTopK + j] = unit(rng);
        }
    }

    // FP64 [gate; up] rows of every pair.
    std::vector<double> want_gu(std::size_t(pairs) * 2 * kWidth);
    for (int p = 0; p < pairs; ++p) {
        const __nv_bfloat16* xt = x.data() + std::size_t(p / kTopK) * kHidden;
        for (int r = 0; r < 2 * kWidth; ++r) {
            const float* w = gate_up.row(ids[p], r);
            double acc     = 0;
            for (int i = 0; i < kHidden; ++i) { acc += double(w[i]) * __bfloat162float(xt[i]); }
            want_gu[std::size_t(p) * 2 * kWidth + r] = acc;
        }
    }
    std::vector<double> want_middle(std::size_t(pairs) * kWidth);
    for (int p = 0; p < pairs; ++p) {
        for (int r = 0; r < kWidth; ++r) {
            const double* row = want_gu.data() + std::size_t(p) * 2 * kWidth;
            want_middle[std::size_t(p) * kWidth + r] = gelu_tanh(row[r]) * row[kWidth + r];
        }
    }

    DeviceBuffer d_x(x.size() * 2), d_ids(pairs * 4), d_w(pairs * 4);
    d_x.copy_from_host(x.data(), x.size() * 2);
    d_ids.copy_from_host(ids.data(), pairs * 4);
    d_w.copy_from_host(weights.data(), pairs * 4);
    DeviceBuffer routing_space(gguf::moe_routing_bytes(kExperts, pairs));
    const gguf::MoeRouting routing = gguf::moe_sort_routes(
        static_cast<const std::int32_t*>(d_ids.p), pairs, kExperts, routing_space.p, nullptr);
    const int max_active = std::min(pairs, kExperts);
    const DeviceBuffer gu_table = gate_up.table(0), gate_table = gate_up.table(0),
                       up_table = gate_up.table(kWidth), down_table = down.table(0);
    if (delivery) {
        (void)delivery->begin(0, static_cast<const std::int32_t*>(d_ids.p), pairs, nullptr);
        delivery->await(nullptr);
    }
    const auto* delivered = delivery ? delivery->tables(0) : nullptr;
    const gguf::MoeTable t_gu{delivered ? delivered + 2 * kExperts : static_cast<const void* const*>(gu_table.p), gate_up.row_bytes,
                              2 * kWidth, kHidden};
    const gguf::MoeTable t_gate{delivered ? delivered : static_cast<const void* const*>(gate_table.p), gate_up.row_bytes,
                                kWidth, kHidden};
    const gguf::MoeTable t_up{delivered ? delivered + kExperts : static_cast<const void* const*>(up_table.p), gate_up.row_bytes,
                              kWidth, kHidden};
    const gguf::MoeTable t_down{delivered ? delivered + 3 * kExperts : static_cast<const void* const*>(down_table.p), down.row_bytes,
                                kHidden, kWidth};
    DeviceBuffer d_middle(std::size_t(pairs) * kWidth * 2);
    std::vector<__nv_bfloat16> middle(std::size_t(pairs) * kWidth);
    std::vector<float> got_rows(std::size_t(pairs) * kHidden);
    std::vector<float> got_sum(std::size_t(tokens) * kHidden);
    int failures = 0;

    if (tokens <= gguf::kMaxVectorColumns) {
        const int chunk = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8;
        DeviceBuffer act(gguf::vector_activation_bytes(kHidden, tokens));
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), kHidden, tokens,
                                         nullptr, act.p, nullptr);
        gguf::moe_vector_swiglu(gguf::GgmlType::Q4_0, t_gate, t_up, routing, max_active, kTopK,
                                kTopK, act.p, tokens, static_cast<__nv_bfloat16*>(d_middle.p),
                                chunk, nullptr, gguf::GateActivation::GeluTanh);
        check(cudaDeviceSynchronize(), "vector geglu");
        d_middle.copy_to_host(middle.data(), middle.size() * 2);
        DeviceBuffer act2(gguf::vector_activation_bytes(kWidth, pairs));
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_middle.p), kWidth,
                                         pairs, nullptr, act2.p, nullptr);
        DeviceBuffer d_rows(got_rows.size() * 4), d_fixed(got_sum.size() * 8);
        gguf::MoeOutput rows_out;
        rows_out.f32 = static_cast<float*>(d_rows.p);
        gguf::moe_vector_product(gguf::GgmlType::Q4_0, t_down, routing, max_active, 1, kTopK,
                                 act2.p, pairs, rows_out, chunk, nullptr);
        check(cudaMemset(d_fixed.p, 0, got_sum.size() * 8), "zero sum");
        gguf::MoeOutput sum_out;
        sum_out.weighted = static_cast<unsigned long long*>(d_fixed.p);
        sum_out.weights  = static_cast<const float*>(d_w.p);
        gguf::moe_vector_product(gguf::GgmlType::Q4_0, t_down, routing, max_active, 1, kTopK,
                                 act2.p, pairs, sum_out, chunk, nullptr);
        check(cudaDeviceSynchronize(), "vector down");
        d_rows.copy_to_host(got_rows.data(), got_rows.size() * 4);
        std::vector<std::int64_t> fixed(got_sum.size());
        d_fixed.copy_to_host(fixed.data(), fixed.size() * 8);
        for (std::size_t i = 0; i < fixed.size(); ++i) {
            got_sum[i] = float(double(fixed[i]) / 4294967296.0);
        }
        std::vector<float> got_middle(middle.size());
        for (std::size_t i = 0; i < middle.size(); ++i) {
            got_middle[i] = __bfloat162float(middle[i]);
        }
        failures += report("vector geglu", tokens, compare(got_middle, want_middle), 4e-2, 1.6e-1);
    } else {
        DeviceBuffer act(gguf::moe_matrix_activation_bytes(kHidden, pairs));
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(gguf::GgmlType::Q4_0, kHidden, false),
            static_cast<const __nv_bfloat16*>(d_x.p), routing, pairs, kTopK, act.p, nullptr);
        DeviceBuffer d_gu(std::size_t(pairs) * 2 * kWidth * 4);
        gguf::moe_matrix_product(gguf::GgmlType::Q4_0, t_gu, routing, max_active, pairs, true,
                                 act.p, static_cast<float*>(d_gu.p), nullptr);
        check(cudaDeviceSynchronize(), "matrix gate_up");
        std::vector<float> gu(std::size_t(pairs) * 2 * kWidth);
        d_gu.copy_to_host(gu.data(), gu.size() * 4);
        failures += report("matrix gate_up", tokens, compare(gu, want_gu), 2e-2, 8e-2);
        for (int p = 0; p < pairs; ++p) {
            for (int r = 0; r < kWidth; ++r) {
                const float* row = gu.data() + std::size_t(p) * 2 * kWidth;
                middle[std::size_t(p) * kWidth + r] =
                    __float2bfloat16(float(gelu_tanh(row[r]) * row[kWidth + r]));
            }
        }
        d_middle.copy_from_host(middle.data(), middle.size() * 2);
        DeviceBuffer act2(gguf::moe_matrix_activation_bytes(kWidth, pairs));
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(gguf::GgmlType::Q4_0, kWidth, false),
            static_cast<const __nv_bfloat16*>(d_middle.p), routing, pairs, 1, act2.p, nullptr);
        DeviceBuffer d_rows(got_rows.size() * 4);
        gguf::moe_matrix_product(gguf::GgmlType::Q4_0, t_down, routing, max_active, pairs, true,
                                 act2.p, static_cast<float*>(d_rows.p), nullptr);
        check(cudaDeviceSynchronize(), "matrix down");
        d_rows.copy_to_host(got_rows.data(), got_rows.size() * 4);
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < kHidden; ++r) {
                double s = 0;
                for (int j = 0; j < kTopK; ++j) {
                    const int p = t * kTopK + j;
                    s += double(weights[p]) * got_rows[std::size_t(p) * kHidden + r];
                }
                got_sum[std::size_t(t) * kHidden + r] = float(s);
            }
        }
    }

    // The down rows of the BF16 middle the products produced, and the routed sum.
    std::vector<double> want_rows(std::size_t(pairs) * kHidden);
    std::vector<double> want_sum(std::size_t(tokens) * kHidden, 0.0);
    for (int p = 0; p < pairs; ++p) {
        const __nv_bfloat16* m = middle.data() + std::size_t(p) * kWidth;
        for (int r = 0; r < kHidden; ++r) {
            const float* w = down.row(ids[p], r);
            double acc     = 0;
            for (int i = 0; i < kWidth; ++i) { acc += double(w[i]) * __bfloat162float(m[i]); }
            want_rows[std::size_t(p) * kHidden + r] = acc;
            want_sum[std::size_t(p / kTopK) * kHidden + r] += weights[p] * acc;
        }
    }
    const char* path = tokens <= gguf::kMaxVectorColumns ? "vector" : "matrix";
    failures += report((std::string(path) + " down").c_str(), tokens,
                       compare(got_rows, want_rows), 2e-2, 8e-2);
    failures += report((std::string(path) + " weighted sum").c_str(), tokens,
                       compare(got_sum, want_sum), 2e-2, 8e-2);
    if (delivery == nullptr) {
        failures +=
            run_parts(tokens, gate_up, down, d_x, d_ids, d_w, d_middle, got_rows, weights, ids);
    }
    return failures;
}

// The grouped decode kernels against the vector kernels run() holds to its oracle.
int run_grouped(int hidden, int width, gguf::GateActivation activation, int tokens,
                std::mt19937& rng) {
    constexpr auto kType = gguf::GgmlType::Q4_0;
    const Bank gate_up(2 * width, hidden, rng), down(hidden, width, rng);
    const int pairs = tokens * kTopK, chunk = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.05f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(tokens) * hidden);
    for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    std::vector<int> pool(kExperts);
    std::iota(pool.begin(), pool.end(), 0);
    for (int t = 0; t < tokens; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        ids.insert(ids.end(), pool.begin(), pool.begin() + kTopK);
        for (int j = 0; j < kTopK; ++j) { weights.push_back(unit(rng)); }
    }
    DeviceBuffer d_x(x.size() * 2), d_ids(ids.size() * 4), d_w(weights.size() * 4);
    d_x.copy_from_host(x.data(), x.size() * 2);
    d_ids.copy_from_host(ids.data(), ids.size() * 4);
    d_w.copy_from_host(weights.data(), weights.size() * 4);
    DeviceBuffer space(gguf::moe_routing_bytes(kExperts, pairs));
    const gguf::MoeRouting routing = gguf::moe_sort_routes(static_cast<const std::int32_t*>(d_ids.p),
                                                           pairs, kExperts, space.p, nullptr);
    const DeviceBuffer gate_t = gate_up.table(0), up_t = gate_up.table(width), down_t = down.table(0);
    const gguf::MoeTable t_gate{static_cast<const void* const*>(gate_t.p), gate_up.row_bytes, width,
                                hidden};
    const gguf::MoeTable t_up{static_cast<const void* const*>(up_t.p), gate_up.row_bytes, width, hidden};
    const gguf::MoeTable t_down{static_cast<const void* const*>(down_t.p), down.row_bytes, hidden, width};
    DeviceBuffer act(gguf::vector_activation_bytes(hidden, tokens));
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), hidden, tokens,
                                     nullptr, act.p, nullptr);
    const std::size_t middle_bytes = std::size_t(pairs) * width * 2, sums = std::size_t(tokens) * hidden;
    const std::size_t act2_bytes = gguf::vector_activation_bytes(width, pairs);
    const auto host = [](const DeviceBuffer& b, std::size_t bytes) {
        check(cudaDeviceSynchronize(), "grouped experts");
        std::vector<std::uint8_t> out(bytes);
        b.copy_to_host(out.data(), bytes);
        return out;
    };
    DeviceBuffer middle(middle_bytes), act2(act2_bytes), fixed(sums * 8);
    const int max_active = std::min(pairs, kExperts);
    check(cudaMemset(act2.p, 0, act2_bytes), "zero the activation");
    check(cudaMemset(fixed.p, 0, sums * 8), "zero the sum");
    gguf::moe_vector_swiglu(kType, t_gate, t_up, routing, max_active, kTopK, kTopK, act.p,
                            tokens, static_cast<__nv_bfloat16*>(middle.p), chunk, nullptr,
                            activation);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(middle.p), width, pairs,
                                     nullptr, act2.p, nullptr);
    gguf::MoeOutput out;
    out.weighted = static_cast<unsigned long long*>(fixed.p);
    out.weights  = static_cast<const float*>(d_w.p);
    gguf::moe_vector_product(kType, t_down, routing, max_active, 1, kTopK, act2.p, pairs, out, chunk,
                             nullptr);
    const auto want_middle = host(middle, middle_bytes), want_act = host(act2, act2_bytes),
               want_sum = host(fixed, sums * 8);
    // The call's experts in two stages, each a count and its list.
    check(cudaDeviceSynchronize(), "routing");
    std::int32_t active = 0;
    std::vector<std::int32_t> list(kExperts);
    check(cudaMemcpy(&active, routing.active_count, 4, cudaMemcpyDeviceToHost), "active count");
    check(cudaMemcpy(list.data(), routing.active, list.size() * 4, cudaMemcpyDeviceToHost), "active");
    std::vector<std::int32_t> sets(2 * (kExperts + 1), 0);
    for (int i = 0; i < active; ++i) {
        std::int32_t* set = sets.data() + (i % 3 == 0 ? 0 : kExperts + 1);
        set[++set[0]]     = list[std::size_t(i)];
    }
    DeviceBuffer d_sets(sets.size() * 4), state(gguf::moe_grouped_state_bytes(kTopK, width));
    d_sets.copy_from_host(sets.data(), sets.size() * 4);
    state.fill(0);
    int failures = 0;
    if (!gguf::moe_grouped_supported(kType, kType, hidden, width, tokens, kTopK, activation)) { ++failures; }
    for (const bool staged : {false, true}) {
        for (const bool quantize : {true, false}) {
            check(cudaMemset(middle.p, 0, middle_bytes), "zero the middles");
            check(cudaMemset(act2.p, 0, act2_bytes), "zero the activation");
            check(cudaMemset(fixed.p, 0, sums * 8), "zero the sum");
            for (int s = 0; s < (staged ? 2 : 1); ++s) {
                gguf::MoeRouting part = routing;
                if (staged) {
                    part.active_count = static_cast<const std::int32_t*>(d_sets.p) + s * (kExperts + 1);
                    part.active       = part.active_count + 1;
                }
                const gguf::MoeGroupedCall call{
                    kType, kType, t_gate, t_up, t_down, part, tokens, kTopK, act.p,
                    static_cast<__nv_bfloat16*>(middle.p), act2.p, state.p,
                    static_cast<const float*>(d_w.p), static_cast<unsigned long long*>(fixed.p)};
                gguf::moe_grouped_up(call, quantize, nullptr);
                if (!quantize) {
                    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(middle.p),
                                                     width, pairs, nullptr, act2.p, nullptr);
                }
                gguf::moe_grouped_down(call, nullptr);
            }
            const bool same = host(middle, middle_bytes) == want_middle &&
                              host(act2, act2_bytes) == want_act && host(fixed, sums * 8) == want_sum;
            std::cout << (same ? "OK   " : "FAIL ") << "grouped " << hidden << "x" << width
                      << " T=" << tokens << (staged ? " two stages" : " one stage")
                      << (quantize ? "" : ", activation apart") << '\n';
            failures += same ? 0 : 1;
        }
    }
    return failures;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 rng(4242);
        const Bank gate_up(2 * kWidth, kHidden, rng);
        const Bank down(kHidden, kWidth, rng);
        int failures = 0;
        for (const int tokens : {1, 3, 8, 9, 26, 130}) { failures += run(tokens, gate_up, down, rng); }
        for (const int tokens : {2, 3, 4, 8}) {
            failures += run_grouped(kHidden, kWidth, gguf::GateActivation::GeluTanh, tokens, rng);
            failures += run_grouped(2048, 512, gguf::GateActivation::Silu, tokens, rng);
        }
        DeviceContext device(0);
        RankContext rank = device.rank(0);
        rank.stream = nullptr; // the oracle harness deliberately uses the legacy stream
        const auto path = std::filesystem::temp_directory_path() /
            ("ninfer-gemma-adapter-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
        struct Cleanup { std::filesystem::path p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{path};
        for (bool disk : {false, true}) {
            ExpertDeliveryLayer layer;
            layer.aliases = {{0, 0}, {0, std::uint64_t(kWidth * gate_up.row_bytes)}, {0, 0}, {1, 0}};
            std::vector<std::filesystem::path> files;
            for (const Bank* bank : {&gate_up, &down}) {
                if (disk) {
                    files.push_back(path / std::to_string(files.size()));
                    std::ofstream file(files.back(), std::ios::binary);
                    file.write(static_cast<const char*>(bank->pinned->data()), bank->pinned->size());
                    if (!file) { throw std::runtime_error("adapter fixture write failed"); }
                }
            }
            for (int e = 0; e < kExperts; ++e) {
                std::vector<ExpertBlob> blobs;
                for (const Bank* bank : {&gate_up, &down}) {
                    ExpertBlob blob;
                    blob.bytes = bank->expert_bytes;
                    blob.zero_tail = kTail;
                    if (disk) {
                        blob.extents = {{blobs.size(), std::uint64_t(e * bank->expert_bytes), blob.bytes}};
                    } else {
                        blob.pinned = static_cast<const std::byte*>(bank->pinned->data()) + e * bank->expert_bytes;
                        blob.pinned_region = reinterpret_cast<std::uintptr_t>(bank->pinned->data());
                    }
                    blobs.push_back(std::move(blob));
                }
                layer.experts.push_back(std::move(blobs));
            }
            ExpertDeliveryOptions options;
            options.pair_capacity = 9 * kTopK;
            options.cache_bytes = 8ULL << 20;
            ExpertDelivery delivery(rank, files, {std::move(layer)}, options);
            std::cout << (disk ? "disk" : "host") << " delivered Gemma FP64 oracle\n";
            for (int tokens : {1, 8, 9}) { failures += run(tokens, gate_up, down, rng, &delivery); }
            delivery.drain();
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " GGUF MoE GeGLU\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "GGUF MoE GeGLU: " << error.what() << '\n';
        return 1;
    }
}
