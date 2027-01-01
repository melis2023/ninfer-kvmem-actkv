// NVFP4 matrices with a multiplier of their own (Weight::multiplier) and NVFP4 experts with factors
// (gguf::moe_vector_swiglu's scales), as an NVFP4 GGUF's `.scale` tensors give them. The products of
// the same blocks without a multiplier are qualified against the exact weights by test_gguf.cpp;
// here their FP32 sums, multiplied on the host, are the oracle:
//  - the vector kernels' FP32 and BF16 outputs equal the multiplied sums (rounded once), bit for bit;
//    the matrix kernels multiply the parts of a row that two blocks of the grid sum before they add
//    them, so their FP32 outputs are within FP32 rounding of the largest sum;
//  - the accumulated, gated and SwiGLU outputs match them on both, at a K of whole 256-value steps
//    and one that is not;
//  - the experts' middles match silu(gate * s0) * (up * s1) of each expert's own dense products, and
//    the grouped decode kernels give the vector kernels' bits;
//  - a multiplier on another block type is refused.

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "largest_error.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gguf   = ops::gguf;
namespace detail = ops::detail;

constexpr auto kType     = gguf::GgmlType::NVFP4;
constexpr int kBlock     = 36; // four E4M3 sub-block scales, then 64 E2M1 codes
constexpr int kValues    = 64;
constexpr std::size_t kTail = 512;

int failures = 0;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void report(bool ok, const std::string& what) {
    std::cout << (ok ? "OK   " : "FAIL ") << what << '\n';
    failures += ok ? 0 : 1;
}

std::int64_t row_bytes(int k) { return std::int64_t(k / kValues) * kBlock; }

// Rows of NVFP4 blocks and the zeros a last step may read. The sub-block scales are as large as a
// checkpoint's whose multipliers are about 1e-5.
DeviceBuffer blocks(std::int64_t rows, int k, std::mt19937& rng) {
    std::vector<std::uint8_t> host(std::size_t(rows * row_bytes(k)));
    std::uniform_int_distribution<int> byte(0, 255), scale(0x48, 0x68);
    for (std::size_t b = 0; b < host.size(); b += kBlock) {
        for (int i = 0; i < 4; ++i) { host[b + i] = std::uint8_t(scale(rng)); }
        for (int i = 4; i < kBlock; ++i) { host[b + i] = std::uint8_t(byte(rng)); }
    }
    DeviceBuffer out(host.size() + kTail);
    check(cudaMemset(out.p, 0, out.bytes), "zero the blocks");
    out.copy_from_host(host.data(), host.size());
    return out;
}

Weight weight(const void* data, int rows, int k, float multiplier) {
    Weight w;
    w.qtype   = QType::GGUF_NVFP4;
    w.layout  = QuantLayout::GgufBlocks;
    w.qdata   = data;
    w.payload = data;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim       = 2;
    w.group_size = kValues;
    w.group      = kValues;
    w.multiplier = multiplier;
    return w;
}

template <class T>
std::vector<T> host(const DeviceBuffer& b, std::size_t n) {
    check(cudaDeviceSynchronize(), "kernel");
    std::vector<T> out(n);
    b.copy_to_host(out.data(), n * sizeof(T));
    return out;
}

std::vector<__nv_bfloat16> normal_bf16(std::size_t n, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> out(n);
    for (auto& v : out) { v = __float2bfloat16(normal(rng)); }
    return out;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

// The worst difference over the largest magnitude.
double worst(const std::vector<__nv_bfloat16>& got, const std::vector<double>& want) {
    double most = 0, scale = 1e-30;
    for (std::size_t i = 0; i < want.size(); ++i) {
        ninfer::test::keep_largest(most, std::abs(double(__bfloat162float(got[i])) - want[i]));
        scale = std::max(scale, std::abs(want[i]));
    }
    return std::isfinite(most) ? most / scale : 1.0;
}

void dense(int k, int t, std::mt19937& rng) {
    constexpr int rows = 256;
    constexpr float m  = 1.226e-5f;
    const DeviceBuffer data = blocks(2 * rows, k, rng);
    const auto* upper       = static_cast<const std::uint8_t*>(data.p) + rows * row_bytes(k);
    const Weight plain = weight(data.p, rows, k, 1.0f), plain_up = weight(upper, rows, k, 1.0f);
    const Weight w = weight(data.p, rows, k, m), up = weight(upper, rows, k, 2.0f * m),
                 both = weight(data.p, 2 * rows, k, m);
    const std::size_t n = std::size_t(rows) * t;
    const auto x        = normal_bf16(std::size_t(k) * t, rng);
    DeviceBuffer dx(x.size() * 2), f32(n * 4), f32_up(n * 4), scaled(n * 4), out(n * 2), sum(n * 2),
        gated(n * 2), swiglu(n * 2);
    dx.copy_from_host(x.data(), dx.bytes);
    const auto start = normal_bf16(n, rng);
    sum.copy_from_host(start.data(), sum.bytes);
    const Tensor tx(dx.p, DType::BF16, {k, t});
    Tensor t_out(out.p, DType::BF16, {rows, t}), t_sum(sum.p, DType::BF16, {rows, t}),
        t_gated(gated.p, DType::BF16, {rows, t}), t_swiglu(swiglu.p, DType::BF16, {rows, t});
    const detail::GgufShape shape{QType::GGUF_NVFP4, rows, k},
        pair{QType::GGUF_NVFP4, 2 * rows, k};
    const detail::GgufShape shapes[] = {shape, shape, shape, shape};
    WorkspaceArena workspace(std::max(detail::gguf_project_workspace_bytes(shapes, t, t),
                                      detail::gguf_swiglu_workspace_bytes(pair, nullptr, t, t)) +
                             4096);
    const auto f32_product = [&](const Weight& matrix, const DeviceBuffer& to) {
        detail::GgufProduct p;
        p.weight   = &matrix;
        p.f32      = static_cast<float*>(to.p);
        p.f32_rows = rows;
        return p;
    };
    const detail::GgufProduct unscaled[] = {f32_product(plain, f32), f32_product(plain_up, f32_up)};
    detail::gguf_project(tx, unscaled, workspace, nullptr);
    workspace.reset();
    detail::GgufProduct store, accumulate;
    store.weight        = &w;
    store.out           = &t_out;
    accumulate.weight   = &w;
    accumulate.out      = &t_sum;
    accumulate.epilogue = detail::GgufEpilogue::Accumulate;
    const detail::GgufProduct multiplied[] = {f32_product(w, scaled), store, accumulate};
    detail::gguf_project(tx, multiplied, workspace, nullptr);
    workspace.reset();
    detail::GgufProduct product;
    product.weight   = &up;
    product.out      = &t_gated;
    product.epilogue = detail::GgufEpilogue::GateProduct;
    product.gate     = static_cast<const float*>(scaled.p);
    detail::gguf_project(tx, std::span<const detail::GgufProduct>(&product, 1), workspace, nullptr);
    workspace.reset();
    detail::gguf_swiglu(tx, both, nullptr, t_swiglu, workspace, nullptr);

    const auto s = host<float>(f32, n), s_up = host<float>(f32_up, n), got = host<float>(scaled, n);
    const auto stored = host<__nv_bfloat16>(out, n);
    bool same_f32 = true, same_bf16 = true;
    double largest = 0, difference = 0;
    std::vector<double> want_sum(n), want_gated(n), want_swiglu(n), want_bf16(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float v         = s[i] * m;
        const __nv_bfloat16 r = __float2bfloat16(v);
        same_f32              = same_f32 && got[i] == v;
        same_bf16             = same_bf16 && std::memcmp(&r, &stored[i], 2) == 0;
        largest               = std::max(largest, double(std::fabs(v)));
        ninfer::test::keep_largest(difference, std::abs(double(got[i]) - v));
        want_bf16[i]          = v;
        want_sum[i]    = double(__bfloat162float(start[i])) + v;
        want_gated[i]  = silu(v) * double(s_up[i]) * 2.0 * m;
        want_swiglu[i] = silu(v) * double(s_up[i]) * m;
    }
    const std::string at = " K=" + std::to_string(k) + " T=" + std::to_string(t);
    report(largest > 0.05 && largest < 1e3, "sums of a checkpoint's size" + at);
    if (t <= gguf::kMaxVectorColumns) {
        report(same_f32, "FP32 output" + at);
        report(same_bf16, "BF16 output" + at);
    } else {
        report(difference <= 5e-7 * largest, "FP32 output within " +
                                                 std::to_string(difference / largest * 1e7) +
                                                 "e-7 of the largest sum" + at);
        report(worst(stored, want_bf16) < 4e-3, "BF16 output" + at);
    }
    report(worst(host<__nv_bfloat16>(sum, n), want_sum) < 5e-3, "accumulated output" + at);
    report(worst(host<__nv_bfloat16>(gated, n), want_gated) < 5e-3, "gated output" + at);
    report(worst(host<__nv_bfloat16>(swiglu, n), want_swiglu) < 5e-3, "SwiGLU" + at);
}

void experts(int tokens, std::mt19937& rng) {
    constexpr int kHidden = 2048, kWidth = 512, kExperts = 16, kTopK = 6;
    const DeviceBuffer gate_up = blocks(std::int64_t(kExperts) * 2 * kWidth, kHidden, rng),
                       down    = blocks(std::int64_t(kExperts) * kHidden, kWidth, rng);
    std::vector<float> scales(3 * kExperts);
    std::uniform_real_distribution<float> factor(3e-6f, 2e-5f), unit(0.05f, 1.0f);
    for (auto& v : scales) { v = factor(rng); }
    const int pairs = tokens * kTopK, chunk = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    std::vector<int> pool(kExperts);
    for (int e = 0; e < kExperts; ++e) { pool[e] = e; }
    for (int t = 0; t < tokens; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < kTopK; ++j) {
            ids.push_back(pool[j]);
            weights.push_back(unit(rng) * scales[3 * std::size_t(pool[j]) + 2]);
        }
    }
    const auto x = normal_bf16(std::size_t(tokens) * kHidden, rng);
    DeviceBuffer dx(x.size() * 2), d_ids(ids.size() * 4), d_w(weights.size() * 4),
        d_scales(scales.size() * 4), space(gguf::moe_routing_bytes(kExperts, pairs)),
        act(gguf::vector_activation_bytes(kHidden, tokens));
    dx.copy_from_host(x.data(), dx.bytes);
    d_ids.copy_from_host(ids.data(), d_ids.bytes);
    d_w.copy_from_host(weights.data(), d_w.bytes);
    d_scales.copy_from_host(scales.data(), d_scales.bytes);
    const auto* factors = static_cast<const float*>(d_scales.p);
    const auto table    = [&](const DeviceBuffer& bank, int rows, int k, int first) {
        std::vector<const void*> pointers(kExperts);
        for (int e = 0; e < kExperts; ++e) {
            pointers[e] = static_cast<const std::uint8_t*>(bank.p) +
                          (std::int64_t(e) * rows + first) * row_bytes(k);
        }
        DeviceBuffer out(pointers.size() * sizeof(void*));
        out.copy_from_host(pointers.data(), out.bytes);
        return out;
    };
    const DeviceBuffer gate_t = table(gate_up, 2 * kWidth, kHidden, 0),
                       up_t   = table(gate_up, 2 * kWidth, kHidden, kWidth),
                       down_t = table(down, kHidden, kWidth, 0);
    const auto at = [](const DeviceBuffer& t) { return static_cast<const void* const*>(t.p); };
    const gguf::MoeTable t_gate{at(gate_t), row_bytes(kHidden), kWidth, kHidden},
        t_up{at(up_t), row_bytes(kHidden), kWidth, kHidden},
        t_down{at(down_t), row_bytes(kWidth), kHidden, kWidth};
    const gguf::MoeRouting routing = gguf::moe_sort_routes(
        static_cast<const std::int32_t*>(d_ids.p), pairs, kExperts, space.p, nullptr);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(dx.p), kHidden, tokens,
                                     nullptr, act.p, nullptr);
    // Each expert's own [gate; up] sums of every token.
    std::vector<std::vector<float>> sums(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        DeviceBuffer rows(std::size_t(2 * kWidth) * tokens * 4);
        gguf::VectorOutput o;
        o.f32           = static_cast<float*>(rows.p);
        o.column_stride = 2 * kWidth;
        gguf::vector_product(kType,
                             static_cast<const std::uint8_t*>(gate_up.p) +
                                 std::int64_t(e) * 2 * kWidth * row_bytes(kHidden),
                             row_bytes(kHidden), 2 * kWidth, kHidden, act.p, tokens, o, nullptr);
        sums[e] = host<float>(rows, std::size_t(2 * kWidth) * tokens);
    }
    const std::size_t n = std::size_t(pairs) * kWidth, out_n = std::size_t(tokens) * kHidden;
    DeviceBuffer middle(n * 2), act2(gguf::vector_activation_bytes(kWidth, pairs)), fixed(out_n * 8);
    act2.fill(0);
    fixed.fill(0);
    const int max_active = std::min(pairs, kExperts);
    gguf::moe_vector_swiglu(kType, t_gate, t_up, routing, max_active, kTopK, kTopK, act.p,
                            tokens, static_cast<__nv_bfloat16*>(middle.p), chunk, nullptr,
                            gguf::GateActivation::Silu, factors);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(middle.p), kWidth, pairs,
                                     nullptr, act2.p, nullptr);
    gguf::MoeOutput out;
    out.weighted = static_cast<unsigned long long*>(fixed.p);
    out.weights  = static_cast<const float*>(d_w.p);
    gguf::moe_vector_product(kType, t_down, routing, max_active, 1, kTopK, act2.p, pairs, out, chunk,
                             nullptr);
    const auto want_middle = host<__nv_bfloat16>(middle, n);
    const auto want_sum    = host<unsigned long long>(fixed, out_n);
    std::vector<double> want(n);
    for (int p = 0; p < pairs; ++p) {
        const std::size_t e = std::size_t(ids[p]), column = std::size_t(p / kTopK) * 2 * kWidth;
        for (int r = 0; r < kWidth; ++r) {
            want[std::size_t(p) * kWidth + r] =
                silu(double(sums[e][column + r]) * scales[3 * e]) *
                (double(sums[e][column + kWidth + r]) * scales[3 * e + 1]);
        }
    }
    const std::string label = " T=" + std::to_string(tokens);
    report(worst(want_middle, want) < 5e-3, "experts' middles" + label);
    if (tokens < 2 || !gguf::moe_grouped_supported(kType, kType, kHidden, kWidth, tokens, kTopK,
                                                  gguf::GateActivation::Silu)) {
        return;
    }
    DeviceBuffer state(gguf::moe_grouped_state_bytes(kTopK, kWidth));
    state.fill(0);
    middle.fill(0);
    act2.fill(0);
    fixed.fill(0);
    const gguf::MoeGroupedCall call{kType, kType, t_gate, t_up, t_down, routing, tokens, kTopK,
                                    act.p, static_cast<__nv_bfloat16*>(middle.p), act2.p, state.p,
                                    static_cast<const float*>(d_w.p),
                                    static_cast<unsigned long long*>(fixed.p), factors};
    gguf::moe_grouped_up(call, true, nullptr);
    gguf::moe_grouped_down(call, nullptr);
    const auto got = host<__nv_bfloat16>(middle, n);
    report(std::memcmp(got.data(), want_middle.data(), n * 2) == 0 &&
               host<unsigned long long>(fixed, out_n) == want_sum,
           "grouped experts" + label);
}

void refusal() {
    Weight w     = weight(reinterpret_cast<const void*>(256), 32, 256, 0.5f);
    w.qtype      = QType::GGUF_Q8_0;
    w.group_size = 32;
    w.group      = 32;
    bool refused = false;
    try {
        detail::require_gguf(w, "test");
    } catch (const std::invalid_argument&) { refused = true; }
    report(refused, "a multiplier on Q8_0 blocks is refused");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 rng(77);
        for (const int k : {2048, 4096, 704}) {
            for (const int t : {1, 2, 5, 8, 9, 40, 300}) { dense(k, t, rng); }
        }
        for (const int tokens : {1, 2, 4, 8}) { experts(tokens, rng); }
        refusal();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " GGUF multipliers\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "GGUF multipliers: " << error.what() << '\n';
        return 1;
    }
}
