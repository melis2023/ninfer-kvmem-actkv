// The vector kernels' products against the CPU's scalar expert rows (gguf_cpu_rows), which compute
// the GPU's decode arithmetic bit for bit and which test_gguf_expert_cpu holds against FP64 from
// independently decoded blocks. Every value must equal the CPU's to the bit, for every format with
// a CPU product.
// The products over routed experts (moe_vector_product, moe_vector_swiglu) in calls of one, two,
// three and eight tokens: FP32 rows, fused and gated BF16 middles and the weighted 2^-32
// fixed-point sums, by the compiled routes and with every product's device profile route at one
// column a pass and, in Q4_K and Q6_K, at cooperative loads. MXFP4, which has no CPU product, is
// held to its own rows by the compiled routes.
// The dense form (vector_product, vector_swiglu) at one, three and eight columns and in its wide
// form at 9, 20 and 64: FP32 rows and fused BF16 middles; gguf_project within GgufColumnsAlone at
// 9, 32 and 64 columns, which takes the wide form.
// K covers whole lane passes (K/32 a multiple of 32) and K whose last pass leaves lanes idle, whose
// last slices the kernels spread over the lanes in one to three rounds (K 640, 704, 1152, 1280,
// 1792, 2304, 2560, 2816); the row counts end in part of a warp's rows.
// Gate and up of two formats (a mixed-format GGUF's Gemma 4 MLP): gate's FP32 rows, then up's rows
// times their GELU, equal the CPU's rows and GeGLU and, in one format, the fused middles.

#include "calibration/route_catalog.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/common/device_route.h"
#include "ops/common/device_tier.h"
#include "ops/common/fixed_point.cuh"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/moe_experts/gguf_expert_cpu.h"
#include "ninfer/ops/moe_experts.h"
#include "ops/ternary_blocks.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gguf = ops::gguf;

// As many experts as a call of eight tokens routes pairs, for its columns a pass to have a route.
constexpr int kTopK = 4, kExperts = 8 * kTopK, kDistinct = 3;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

std::uint16_t half_bits(float value) {
    const __half h = __float2half(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// The binary16 multipliers of a block, as test_moe_experts_gguf sets them.
std::vector<int> half_fields(QType q) {
    switch (q) {
    case QType::GGUF_Q2_K: return {80, 82};
    case QType::GGUF_Q3_K: return {108};
    case QType::GGUF_Q4_1:
    case QType::GGUF_Q5_1:
    case QType::GGUF_Q4_K:
    case QType::GGUF_Q5_K: return {0, 2};
    case QType::GGUF_Q6_K: return {208};
    case QType::GGUF_P5_1:
        return {38};
    case QType::GGUF_IQ1_M:
    case QType::GGUF_MXFP4:
    case QType::GGUF_T3_2:
    case QType::GGUF_NVFP4: return {};
    default: return {0};
    }
}

// Random codes; the multipliers at sizes a quantizer writes (Q6_K's a hundred times smaller),
// IQ1_M's spread over its scale words, NVFP4's UE4M3 scale bytes 1..31, MXFP4's scales 2^-12 ..
// 2^-7.
std::vector<std::uint8_t> random_blocks(QType q, int rows, int k, std::mt19937& rng) {
    const auto block         = gguf_block_shape(q);
    const std::int64_t count = std::int64_t(rows) * (k / block.elements);
    std::vector<std::uint8_t> bytes(count * block.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    const float least = q == QType::GGUF_Q6_K ? 2e-5f : 0.002f;
    std::uniform_real_distribution<float> scale(least, 10 * least);
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (std::int64_t i = 0; i < count; ++i) {
        std::uint8_t* base = bytes.data() + i * block.bytes;
        for (const int offset : half_fields(q)) {
            const std::uint16_t bits = half_bits(scale(rng));
            std::memcpy(base + offset, &bits, sizeof(bits));
        }
        if (q == QType::GGUF_IQ1_M) {
            const std::uint16_t d = half_bits(scale(rng));
            for (int j = 0; j < 4; ++j) {
                std::uint16_t word;
                std::memcpy(&word, base + 48 + 2 * j, 2);
                word = static_cast<std::uint16_t>((word & 0x0fff) | (((d >> (4 * j)) & 0xf) << 12));
                std::memcpy(base + 48 + 2 * j, &word, 2);
            }
        }
        if (q == QType::GGUF_NVFP4) {
            for (int s = 0; s < 4; ++s) { base[s] = static_cast<std::uint8_t>(1 + byte(rng) % 31); }
        }
        if (q == QType::GGUF_T3_2) {
            ninfer::test::random_t3_2_scales(base, t3_2_grid, least, rng);
        }
        if (q == QType::GGUF_MXFP4) { base[0] = static_cast<std::uint8_t>(115 + byte(rng) % 6); }
    }
    return bytes;
}

std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }

// A profile that runs every product over routed experts with the schedule `schedule` of the routes
// `family`.
std::shared_ptr<const ops::DeviceRouteProfile> every_product(const std::string& family,
                                                             const char* schedule) {
    auto profile = std::make_shared<ops::DeviceRouteProfile>();
    for (const auto& entry : calibration::calibration_route_catalog(ops::current_device_tier())) {
        if (entry.key.starts_with(family)) { profile->routes[entry.key] = {{8, schedule}}; }
    }
    require(!profile->routes.empty(), "the route catalog has no key " + family + "...");
    return profile;
}

// The stored format of distinct matrix i of a bank: a GGUF_T3_2 bank also holds P5_1 experts, which
// its table marks (ops::kGgufP51Expert).
QType matrix_format(QType format, int i) {
    return format == QType::GGUF_T3_2 && i % 2 != 0 ? QType::GGUF_P5_1 : format;
}

const void* marked(const void* base, QType stored) {
    const auto at = reinterpret_cast<std::uintptr_t>(base);
    return reinterpret_cast<const void*>(stored == QType::GGUF_P5_1 ? at | ops::kGgufP51Expert
                                                                    : at);
}

// The CPU's rows of every pair from the GPU's own quantized activation of `columns` columns: pair p
// takes its expert's matrix and column p / column_group.
std::vector<float> pair_rows(QType format, const std::vector<std::vector<std::uint8_t>>& banks,
                             int rows, int k, const std::vector<std::int32_t>& ids,
                             const DeviceBuffer& activation, int columns, int column_group) {
    std::vector<std::uint8_t> q(gguf::vector_activation_bytes(k, columns));
    activation.copy_to_host(q.data(), q.size());
    ops::GgufCpuActivation in(1, k);
    std::vector<float> out(ids.size() * std::size_t(rows));
    for (std::size_t p = 0; p < ids.size(); ++p) {
        const std::vector<int> column{static_cast<int>(p) / column_group};
        const int matrix   = ids[p] % kDistinct;
        const QType stored = matrix_format(format, matrix);
        const auto block   = gguf_block_shape(stored);
        in.load_q8_1(stored, reinterpret_cast<const std::int8_t*>(q.data()),
                     reinterpret_cast<const std::uint16_t*>(
                         q.data() + gguf::vector_activation_scales_offset(k, columns)),
                     column);
        ops::gguf_cpu_rows({stored, banks[std::size_t(matrix)].data(),
                            std::int64_t(k / block.elements) * block.bytes, rows, k},
                           in, 0, rows, out.data() + p * std::size_t(rows), std::size_t(rows),
                           ops::GgufCpuBackend::Scalar);
    }
    return out;
}

struct MoeRows {
    std::vector<float> gate;                // [pairs][rows]
    std::vector<std::uint16_t> fused;       // [pairs][rows], one launch over gate and up
    std::vector<std::uint16_t> gated;       // [pairs][rows], up's launch over `gate`
    std::vector<unsigned long long> summed; // [tokens][rows]
};

// The products over routed experts of a call of `tokens` tokens.
void run_case(const char* name, QType format, int k, int tokens, std::mt19937& rng) {
    // Fewer rows where the CPU computes more pairs.
    const int rows               = tokens == 1 ? 70 : 38;
    const auto block             = gguf_block_shape(format);
    const std::int64_t row_bytes = std::int64_t(k / block.elements) * block.bytes;
    const gguf::GgmlType type    = ops::detail::gguf_type(format);
    const int pairs              = tokens * kTopK;
    const int chunk              = tokens <= 2 ? tokens : tokens <= 4 ? 4 : 8;
    // Two projections of the same shape: gate rows and up (or plain) rows.
    std::vector<std::vector<std::uint8_t>> gate, up;
    std::vector<DeviceBuffer> banks;
    for (int i = 0; i < kDistinct; ++i) {
        for (auto* set : {&gate, &up}) {
            set->push_back(random_blocks(matrix_format(format, i), rows, k, rng));
            banks.emplace_back(set->back().size() + 256);
            check(cudaMemset(banks.back().p, 0, set->back().size() + 256), "zero a bank");
            banks.back().copy_from_host(set->back().data(), set->back().size());
        }
    }
    std::vector<const void*> table(2 * std::size_t(kExperts));
    for (int e = 0; e < kExperts; ++e) {
        const QType stored    = matrix_format(format, e % kDistinct);
        table[std::size_t(e)] = marked(banks[2 * std::size_t(e % kDistinct)].p, stored);
        table[std::size_t(kExperts + e)] =
            marked(banks[2 * std::size_t(e % kDistinct) + 1].p, stored);
    }
    DeviceBuffer d_table(table.size() * sizeof(void*));
    d_table.copy_from_host(table.data(), table.size() * sizeof(void*));
    const auto* tables = static_cast<const void* const*>(d_table.p);
    const gguf::MoeTable gate_table{tables, row_bytes, rows, k};
    const gguf::MoeTable up_table{tables + kExperts, row_bytes, rows, k};

    // Every token routed to kTopK of six experts, which a call's tokens so share.
    std::vector<std::int32_t> ids, pool{5, 1, 7, 2, 30, 12};
    for (int t = 0; t < tokens; ++t) {
        ids.insert(ids.end(), pool.begin(), pool.begin() + kTopK);
        std::shuffle(pool.begin(), pool.end(), rng);
    }
    std::uniform_real_distribution<float> unit(0.05f, 2.5f);
    std::vector<float> weights(ids.size());
    for (auto& w : weights) { w = unit(rng); }
    DeviceBuffer d_ids(ids.size() * 4), d_w(weights.size() * 4);
    d_ids.copy_from_host(ids.data(), ids.size() * 4);
    d_w.copy_from_host(weights.data(), weights.size() * 4);
    DeviceBuffer d_routing(gguf::moe_routing_bytes(kExperts, pairs));
    const gguf::MoeRouting routing = gguf::moe_sort_routes(
        static_cast<const std::int32_t*>(d_ids.p), pairs, kExperts, d_routing.p, nullptr);
    // A column a token for the first two projections, one a pair for the summed one.
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const auto activation = [&](int columns) {
        std::vector<__nv_bfloat16> x(std::size_t(k) * columns);
        for (auto& v : x) { v = __float2bfloat16(2.0f * normal(rng)); }
        DeviceBuffer d_x(x.size() * 2), d_xq(gguf::vector_activation_bytes(k, columns));
        d_x.copy_from_host(x.data(), x.size() * 2);
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), k, columns,
                                         nullptr, d_xq.p, nullptr);
        check(cudaDeviceSynchronize(), "quantize the activation");
        return d_xq;
    };
    const DeviceBuffer token_x = activation(tokens), pair_x = activation(pairs);

    const std::size_t plane = std::size_t(pairs) * rows, sums = std::size_t(tokens) * rows;
    DeviceBuffer d_gate(plane * 4), d_fused(plane * 2), d_gated(plane * 2), d_summed(sums * 8);
    const auto products = [&] {
        for (DeviceBuffer* out : {&d_gate, &d_fused, &d_gated}) { out->fill(0xff); }
        d_summed.fill(0);
        gguf::MoeOutput gate_out;
        gate_out.f32 = static_cast<float*>(d_gate.p);
        gguf::moe_vector_product(type, gate_table, routing, pairs, kTopK, kTopK, token_x.p, tokens,
                                 gate_out, chunk, nullptr);
        gguf::moe_vector_swiglu(type, gate_table, up_table, routing, pairs, kTopK, kTopK,
                                token_x.p, tokens, static_cast<__nv_bfloat16*>(d_fused.p), chunk,
                                nullptr);
        gguf::MoeOutput gated;
        gated.bf16 = static_cast<__nv_bfloat16*>(d_gated.p);
        gated.gate = static_cast<const float*>(d_gate.p);
        gguf::moe_vector_product(type, up_table, routing, pairs, kTopK, kTopK, token_x.p, tokens,
                                 gated, chunk, nullptr);
        gguf::MoeOutput weighted;
        weighted.weighted = static_cast<unsigned long long*>(d_summed.p);
        weighted.weights  = static_cast<const float*>(d_w.p);
        gguf::moe_vector_product(type, up_table, routing, pairs, 1, kTopK, pair_x.p, pairs,
                                 weighted, chunk, nullptr);
        check(cudaDeviceSynchronize(), "the products");
        MoeRows got{std::vector<float>(plane), std::vector<std::uint16_t>(plane),
                    std::vector<std::uint16_t>(plane), std::vector<unsigned long long>(sums)};
        d_gate.copy_to_host(got.gate.data(), plane * 4);
        d_fused.copy_to_host(got.fused.data(), plane * 2);
        d_gated.copy_to_host(got.gated.data(), plane * 2);
        d_summed.copy_to_host(got.summed.data(), sums * 8);
        return got;
    };
    const MoeRows asked = products();

    MoeRows want = asked;
    if (ops::gguf_cpu_supported(format)) {
        want.gate    = pair_rows(format, gate, rows, k, ids, token_x, tokens, kTopK);
        const auto u = pair_rows(format, up, rows, k, ids, token_x, tokens, kTopK);
        ops::gguf_cpu_swiglu_bf16(want.gate.data(), u.data(), plane, want.fused.data(),
                                  ops::GgufCpuBackend::Scalar);
        const auto v = pair_rows(format, up, rows, k, ids, pair_x, pairs, 1);
        std::fill(want.summed.begin(), want.summed.end(), 0ULL);
        for (std::size_t at = 0; at < plane; ++at) {
            const std::size_t p = at / rows;
            want.summed[p / kTopK * rows + at % rows] +=
                static_cast<unsigned long long>(ops::fixed_product(v[at], weights[p]));
        }
    }
    const auto compare = [&](const MoeRows& got, const char* route) {
        std::size_t wrong_gate = 0, wrong_fused = 0, wrong_gated = 0, wrong_summed = 0;
        for (std::size_t at = 0; at < plane; ++at) {
            wrong_gate += bits(got.gate[at]) != bits(want.gate[at]) ? 1 : 0;
            wrong_fused += got.fused[at] != want.fused[at] ? 1 : 0;
            wrong_gated += got.gated[at] != want.fused[at] ? 1 : 0;
        }
        for (std::size_t at = 0; at < sums; ++at) {
            wrong_summed += got.summed[at] != want.summed[at] ? 1 : 0;
        }
        std::cout << "  " << name << " rows " << rows << " k " << k << " tokens " << tokens << ", "
                  << route << ": " << wrong_gate << " FP32, " << wrong_fused << " fused BF16, "
                  << wrong_gated << " gated BF16, " << wrong_summed << " fixed-point rows differ\n";
        require(wrong_gate == 0 && wrong_fused == 0 && wrong_gated == 0 && wrong_summed == 0,
                "a product over routed experts has other bits than the CPU's rows");
    };
    compare(asked, "as asked");
    const auto compare_route = [&](const char* family, const char* schedule, const char* what) {
        const auto saved = ops::installed_device_route_profile();
        ops::install_device_route_profile(every_product(family, schedule));
        const MoeRows got = products();
        ops::install_device_route_profile(saved);
        compare(got, what);
    };
    if (chunk > 1) { compare_route("gguf_moe_columns/", "one", "one column a pass"); }
    if (format == QType::GGUF_Q4_K || format == QType::GGUF_Q6_K) {
        compare_route("gguf_moe_vector/", "cooperative", "cooperative loads");
    }
}

// vector_product (FP32 rows) and vector_swiglu (BF16 middles) of `columns` columns against the
// CPU's rows of the same quantized activation.
void dense_case(const char* name, QType format, int rows, int k, int columns, std::mt19937& rng) {
    const auto block             = gguf_block_shape(format);
    const std::int64_t row_bytes = std::int64_t(k / block.elements) * block.bytes;
    const gguf::GgmlType type    = ops::detail::gguf_type(format);
    // [gate; up]: 2 rows rows; the plain product takes the first `rows` of them.
    const auto weight = random_blocks(format, 2 * rows, k, rng);
    DeviceBuffer d_weight(weight.size() + 256);
    check(cudaMemset(d_weight.p, 0, weight.size() + 256), "zero the weight");
    d_weight.copy_from_host(weight.data(), weight.size());
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(k) * columns);
    for (auto& v : x) { v = __float2bfloat16(2.0f * normal(rng)); }
    DeviceBuffer d_x(x.size() * 2), d_xq(gguf::vector_activation_bytes(k, columns));
    d_x.copy_from_host(x.data(), x.size() * 2);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), k, columns, nullptr,
                                     d_xq.p, nullptr);
    const std::size_t plane = std::size_t(rows) * columns;
    DeviceBuffer d_y(plane * 4), d_m(plane * 2);
    gguf::VectorOutput out;
    out.f32           = static_cast<float*>(d_y.p);
    out.column_stride = rows;
    gguf::vector_product(type, d_weight.p, row_bytes, rows, k, d_xq.p, columns, out, nullptr);
    gguf::vector_swiglu(type, d_weight.p, row_bytes, rows, k, d_xq.p, columns,
                        static_cast<__nv_bfloat16*>(d_m.p), rows, nullptr);
    check(cudaDeviceSynchronize(), "the dense products");
    std::vector<float> got_y(plane);
    std::vector<std::uint16_t> got_m(plane);
    d_y.copy_to_host(got_y.data(), plane * 4);
    d_m.copy_to_host(got_m.data(), plane * 2);

    std::vector<std::uint8_t> q(gguf::vector_activation_bytes(k, columns));
    d_xq.copy_to_host(q.data(), q.size());
    ops::GgufCpuActivation in(columns, k);
    std::vector<int> order(static_cast<std::size_t>(columns));
    for (int c = 0; c < columns; ++c) { order[std::size_t(c)] = c; }
    in.load_q8_1(format, reinterpret_cast<const std::int8_t*>(q.data()),
                 reinterpret_cast<const std::uint16_t*>(
                     q.data() + gguf::vector_activation_scales_offset(k, columns)),
                 order);
    std::vector<float> g(plane), u(plane);
    ops::gguf_cpu_rows({format, weight.data(), row_bytes, rows, k}, in, 0, rows, g.data(),
                       std::size_t(rows), ops::GgufCpuBackend::Scalar);
    ops::gguf_cpu_rows({format, weight.data() + std::size_t(rows) * row_bytes, row_bytes, rows, k},
                       in, 0, rows, u.data(), std::size_t(rows), ops::GgufCpuBackend::Scalar);
    std::vector<std::uint16_t> m(plane);
    ops::gguf_cpu_swiglu_bf16(g.data(), u.data(), plane, m.data(), ops::GgufCpuBackend::Scalar);
    std::size_t wrong_y = 0, wrong_m = 0;
    for (std::size_t i = 0; i < plane; ++i) {
        wrong_y += bits(got_y[i]) != bits(g[i]) ? 1 : 0;
        wrong_m += got_m[i] != m[i] ? 1 : 0;
    }
    std::cout << "  dense " << name << " rows " << rows << " k " << k << " columns " << columns
              << ": " << wrong_y << " FP32, " << wrong_m << " fused BF16 values differ\n";
    require(wrong_y == 0 && wrong_m == 0, "a dense vector product differs from the CPU's rows");
}

// gguf_project of `columns` columns within ops::detail::GgufColumnsAlone, which past eight columns
// takes the vector kernel's wide form in place of the matrix kernel: every FP32 row must equal the
// CPU's row of its column, as a call of that column alone gives it.
void alone_case(const char* name, QType format, int rows, int k, int columns, std::mt19937& rng) {
    const auto block             = gguf_block_shape(format);
    const std::int64_t row_bytes = std::int64_t(k / block.elements) * block.bytes;
    const auto host              = random_blocks(format, rows, k, rng);
    DeviceBuffer d_weight(host.size() + 256);
    check(cudaMemset(d_weight.p, 0, host.size() + 256), "zero the weight");
    d_weight.copy_from_host(host.data(), host.size());
    Weight w;
    w.qtype   = format;
    w.layout  = QuantLayout::GgufBlocks;
    w.qdata   = d_weight.p;
    w.payload = d_weight.p;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim       = 2;
    w.group_size = static_cast<std::uint32_t>(block.elements);
    w.group      = block.elements;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(k) * columns);
    for (auto& v : x) { v = __float2bfloat16(2.0f * normal(rng)); }
    DeviceBuffer d_x(x.size() * 2), d_xq(gguf::vector_activation_bytes(k, columns));
    d_x.copy_from_host(x.data(), x.size() * 2);
    const std::size_t plane = std::size_t(rows) * columns;
    DeviceBuffer d_y(plane * 4);
    const Tensor input(d_x.p, DType::BF16, {k, columns});
    Tensor out(d_y.p, DType::FP32, {rows, columns});
    const ops::detail::GgufProduct product{.weight   = &w,
                                           .out      = &out,
                                           .f32      = static_cast<float*>(d_y.p),
                                           .f32_rows = rows};
    const ops::detail::GgufShape shape{format, rows, k};
    WorkspaceArena workspace(ops::detail::gguf_project_workspace_bytes(std::span(&shape, 1), 1,
                                                                       columns) +
                             (1U << 20));
    {
        const ops::detail::GgufColumnsAlone alone(true);
        ops::detail::gguf_project(input, std::span(&product, 1), workspace, nullptr);
    }
    // The CPU's rows read the activation the kernel quantized, which is the same for every width.
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), k, columns, nullptr,
                                     d_xq.p, nullptr);
    check(cudaDeviceSynchronize(), "the projection within GgufColumnsAlone");
    std::vector<float> got(plane);
    d_y.copy_to_host(got.data(), plane * 4);
    std::vector<std::uint8_t> q(gguf::vector_activation_bytes(k, columns));
    d_xq.copy_to_host(q.data(), q.size());
    ops::GgufCpuActivation in(columns, k);
    std::vector<int> order(static_cast<std::size_t>(columns));
    for (int c = 0; c < columns; ++c) { order[std::size_t(c)] = c; }
    in.load_q8_1(format, reinterpret_cast<const std::int8_t*>(q.data()),
                 reinterpret_cast<const std::uint16_t*>(
                     q.data() + gguf::vector_activation_scales_offset(k, columns)),
                 order);
    std::vector<float> want(plane);
    ops::gguf_cpu_rows({format, host.data(), row_bytes, rows, k}, in, 0, rows, want.data(),
                       std::size_t(rows), ops::GgufCpuBackend::Scalar);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < plane; ++i) { wrong += bits(got[i]) != bits(want[i]) ? 1 : 0; }
    std::cout << "  alone " << name << " rows " << rows << " k " << k << " columns " << columns
              << ": " << wrong << " FP32 values differ\n";
    require(wrong == 0, "a projection within GgufColumnsAlone differs from the CPU's rows");
}

// A GeGLU's middles from a gate and an up matrix stored apart, each in its own format:
// gguf_vector_project of gate into an FP32 plane, then of up with the GateProduct epilogue (the
// Gemma 4 MLP of a mixed-format GGUF), against the CPU's rows of each format and its GeGLU. In one
// format the fused kernel's middles of the [gate; up] parent are the same bits.
void apart_case(const char* gate_name, QType gate_format, const char* up_name, QType up_format,
                int rows, int k, int columns, std::mt19937& rng) {
    const QType formats[2] = {gate_format, up_format};
    std::vector<std::uint8_t> host[2];
    std::int64_t row_bytes[2];
    DeviceBuffer device[2];
    Weight weights[2];
    for (int i = 0; i < 2; ++i) {
        const auto block = gguf_block_shape(formats[i]);
        row_bytes[i]     = std::int64_t(k / block.elements) * block.bytes;
        host[i]          = random_blocks(formats[i], rows, k, rng);
        device[i]        = DeviceBuffer(host[i].size() + 256);
        check(cudaMemset(device[i].p, 0, host[i].size() + 256), "zero the weight");
        device[i].copy_from_host(host[i].data(), host[i].size());
        Weight& w = weights[i];
        w.qtype   = formats[i];
        w.layout  = QuantLayout::GgufBlocks;
        w.qdata   = device[i].p;
        w.payload = device[i].p;
        w.n = w.shape[0] = w.padded_shape[0] = rows;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim       = 2;
        w.group_size = static_cast<std::uint32_t>(block.elements);
        w.group      = block.elements;
    }
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x(std::size_t(k) * columns);
    for (auto& v : x) { v = __float2bfloat16(2.0f * normal(rng)); }
    DeviceBuffer d_x(x.size() * 2), d_xq(gguf::vector_activation_bytes(k, columns));
    d_x.copy_from_host(x.data(), x.size() * 2);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), k, columns, nullptr,
                                     d_xq.p, nullptr);
    const std::size_t plane = std::size_t(rows) * columns;
    DeviceBuffer d_gate(plane * 4), d_m(plane * 2);
    ops::detail::GgufVectorProduct parts[2];
    parts[0].weight                 = &weights[0];
    parts[0].activation             = d_xq.p;
    parts[0].out.f32                = static_cast<float*>(d_gate.p);
    parts[0].out.column_stride      = rows;
    parts[1].weight                 = &weights[1];
    parts[1].activation             = d_xq.p;
    parts[1].out.bf16               = static_cast<__nv_bfloat16*>(d_m.p);
    parts[1].out.column_stride      = rows;
    parts[1].out.epilogue           = gguf::Epilogue::GateProduct;
    parts[1].out.gate               = static_cast<const float*>(d_gate.p);
    parts[1].out.gate_column_stride = rows;
    parts[1].out.activation         = gguf::GateActivation::GeluTanh;
    ops::detail::gguf_vector_project(parts, columns, nullptr);
    check(cudaDeviceSynchronize(), "gate and up apart");
    std::vector<std::uint16_t> got(plane);
    d_m.copy_to_host(got.data(), plane * 2);

    std::vector<std::uint8_t> q(gguf::vector_activation_bytes(k, columns));
    d_xq.copy_to_host(q.data(), q.size());
    std::vector<int> order(static_cast<std::size_t>(columns));
    for (int c = 0; c < columns; ++c) { order[std::size_t(c)] = c; }
    std::vector<float> sums[2];
    for (int i = 0; i < 2; ++i) {
        ops::GgufCpuActivation in(columns, k);
        in.load_q8_1(formats[i], reinterpret_cast<const std::int8_t*>(q.data()),
                     reinterpret_cast<const std::uint16_t*>(
                         q.data() + gguf::vector_activation_scales_offset(k, columns)),
                     order);
        sums[i].resize(plane);
        ops::gguf_cpu_rows({formats[i], host[i].data(), row_bytes[i], rows, k}, in, 0, rows,
                           sums[i].data(), std::size_t(rows), ops::GgufCpuBackend::Scalar);
    }
    std::vector<std::uint16_t> want(plane);
    ops::gguf_cpu_geglu_bf16(sums[0].data(), sums[1].data(), plane, want.data(),
                             ops::GgufCpuBackend::Scalar);
    std::size_t wrong = 0, wrong_fused = 0;
    for (std::size_t i = 0; i < plane; ++i) { wrong += got[i] != want[i] ? 1 : 0; }
    if (gate_format == up_format) {
        std::vector<std::uint8_t> parent = host[0];
        parent.insert(parent.end(), host[1].begin(), host[1].end());
        DeviceBuffer d_parent(parent.size() + 256), d_fused(plane * 2);
        check(cudaMemset(d_parent.p, 0, parent.size() + 256), "zero the parent");
        d_parent.copy_from_host(parent.data(), parent.size());
        gguf::vector_swiglu(ops::detail::gguf_type(gate_format), d_parent.p, row_bytes[0], rows, k,
                            d_xq.p, columns, static_cast<__nv_bfloat16*>(d_fused.p), rows, nullptr,
                            gguf::GateActivation::GeluTanh);
        check(cudaDeviceSynchronize(), "the fused GeGLU");
        std::vector<std::uint16_t> fused(plane);
        d_fused.copy_to_host(fused.data(), plane * 2);
        for (std::size_t i = 0; i < plane; ++i) { wrong_fused += got[i] != fused[i] ? 1 : 0; }
    }
    std::cout << "  apart " << gate_name << " gate, " << up_name << " up, rows " << rows << " k "
              << k << " columns " << columns << ": " << wrong << " GeGLU BF16 values differ";
    if (gate_format == up_format) { std::cout << ", " << wrong_fused << " from the fused kernel"; }
    std::cout << '\n';
    require(wrong == 0, "gate and up apart differ from the CPU's GeGLU of their rows");
    require(wrong_fused == 0, "gate and up apart differ from their parent's fused GeGLU");
}

} // namespace

int main() {
    try {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            std::cout << "gguf_vector_rows: no CUDA device, skipped\n";
            return 0;
        }
        std::mt19937 rng(20261123);
        const struct {
            const char* name;
            QType format;
        } formats[] = {{"Q2_0", QType::GGUF_Q2_0},       {"Q4_0", QType::GGUF_Q4_0},
                       {"Q5_0", QType::GGUF_Q5_0},       {"Q8_0", QType::GGUF_Q8_0},
                       {"Q3_K", QType::GGUF_Q3_K},       {"Q4_K", QType::GGUF_Q4_K},
                       {"Q5_K", QType::GGUF_Q5_K},       {"Q6_K", QType::GGUF_Q6_K},
                       {"IQ4_NL", QType::GGUF_IQ4_NL},   {"IQ1_S", QType::GGUF_IQ1_S},
                       {"IQ1_M", QType::GGUF_IQ1_M},     {"IQ2_XXS", QType::GGUF_IQ2_XXS},
                       {"IQ2_XS", QType::GGUF_IQ2_XS},   {"IQ2_S", QType::GGUF_IQ2_S},
                       {"IQ3_XXS", QType::GGUF_IQ3_XXS}, {"IQ3_S", QType::GGUF_IQ3_S},
                       {"IQ4_XS", QType::GGUF_IQ4_XS},   {"NVFP4", QType::GGUF_NVFP4},
                       {"Q2_K", QType::GGUF_Q2_K},       {"Q1_0", QType::GGUF_Q1_0},
                       {"Q4_1", QType::GGUF_Q4_1},       {"Q5_1", QType::GGUF_Q5_1}};
        const int ks[] = {640, 704, 1024, 1152, 1280, 1792, 2048, 2304, 2560, 2816};
        for (const auto& [name, format] : formats) {
            require(ops::gguf_cpu_supported(format), "a format has no CPU product");
            for (const int k : ks) {
                if (k % gguf_block_shape(format).elements != 0) { continue; }
                for (const int tokens : {1, 2, 3, 8}) { run_case(name, format, k, tokens, rng); }
                // Past eight columns the vector kernel's wide form, eight a pass.
                for (const int columns : {1, 3, 8, 9, 20, 64}) {
                    dense_case(name, format, 70, k, columns, rng);
                }
            }
            const int k = 2048 % gguf_block_shape(format).elements == 0 ? 2048 : 2304;
            for (const int columns : {9, 32, 64}) { alone_case(name, format, 70, k, columns, rng); }
        }

        // The other formats of routed experts.
        const struct {
            const char* name;
            QType format;
        } routed[] = {{"MXFP4", QType::GGUF_MXFP4}, {"TQ2_T", QType::GGUF_TQ2_T},
                      {"TQK6", QType::GGUF_TQK6},   {"TQK7", QType::GGUF_TQK7},
                      {"TQP5", QType::GGUF_TQP5},   {"TQP6", QType::GGUF_TQP6},
                      {"TQP7", QType::GGUF_TQP7},   {"T3_2 beside P5_1", QType::GGUF_T3_2}};

        for (const auto& [name, format] : routed) {
            for (const int k : ks) {
                if (k % gguf_block_shape(format).elements != 0) { continue; }
                for (const int tokens : {1, 2, 3, 8}) { run_case(name, format, k, tokens, rng); }
            }
        }
        // Gemma 4's hidden sizes (26B 2816, 31B 5376) and what a Q4_K_M or Q4_0 release mixes.
        const struct {
            const char* gate_name;
            QType gate;
            const char* up_name;
            QType up;
        } apart[] = {{"Q4_K", QType::GGUF_Q4_K, "Q6_K", QType::GGUF_Q6_K},
                     {"Q6_K", QType::GGUF_Q6_K, "Q4_K", QType::GGUF_Q4_K},
                     {"Q4_0", QType::GGUF_Q4_0, "Q8_0", QType::GGUF_Q8_0},
                     {"Q4_K", QType::GGUF_Q4_K, "Q4_K", QType::GGUF_Q4_K},
                     {"Q6_K", QType::GGUF_Q6_K, "Q6_K", QType::GGUF_Q6_K},
                     {"Q4_0", QType::GGUF_Q4_0, "Q4_0", QType::GGUF_Q4_0}};
        // Rows that end in part of a warp's, and the two MLPs' own [width, hidden].
        const struct {
            int rows, k;
        } shapes[] = {{70, 2816}, {70, 5376}, {2112, 2816}, {21504, 5376}};
        for (const auto& c : apart) {
            for (const auto& shape : shapes) {
                for (const int columns : {1, 3, 8}) {
                    apart_case(c.gate_name, c.gate, c.up_name, c.up, shape.rows, shape.k, columns,
                               rng);
                }
            }
        }
        std::cout << "gguf_vector_rows: OK\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gguf_vector_rows: " << error.what() << '\n';
        return 1;
    }
}
