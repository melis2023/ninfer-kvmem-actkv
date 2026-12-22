// Correctness cover for the cuBLAS prefill route, reached through the public Ops with
// LinearPolicy::AllowPrefillCublas: linear_swiglu (Q4 gate_up), linear_add (Q5 down and the mixer
// output projection), and the attention and GDN split input projections.
//
// The oracle is independent of the route: an FP64 dot product over the exactly decoded group-64
// weight and the represented BF16 activation, not another kernel and not the integer route. What
// the route computes differs from it by design -- one int8 scale per weight row, one per token, and
// a channel equalisation between them -- so the pass bound is the fork's A8 activation allowance
// rather than a rounding bound, and the observed relative L2 is printed on every case so drift
// inside the allowance stays visible.
//
// What the bound cannot see, the sampling is built to: every destination range of the split
// projections (a row that lands in the wrong destination still produces plausible numbers in the
// others), token counts that are not a multiple of anything, and the tokens either side of each
// tile edge, since the epilogues index by `token_base`. The last case of each family sends the
// route one token past a tile so that a stale or short second tile shows up as a wrong value.
//
// Below kCublasPrefillMinTokens the route declines; those widths are checked too, because a policy
// that silently produced garbage for a narrow call would pass everything above. A device profile
// moves that gate per Op and per alternative route, never to the decode floor or below it, and the
// capacity queries reserve for the route wherever the profile sends a width to it.

#include "core/arena.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/common/device_route.h"
#include "ops/common/device_tier.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using ninfer::test::ReductionCriterion;
using ninfer::test::ReductionStats;
using ninfer::test::compute_reduction_stats;
using ninfer::test::verify_reduction;
using ninfer::test::quantized_weight::PackedWeight;
namespace qw = ninfer::test::quantized_weight;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;
// The A8 activation-quantisation allowance tests/ops/linear/linear_test_common.cpp holds the
// integer-activation routes to. The route's weight side (one scale per row) adds to it rather than
// replacing it, and the equalisation keeps the sum inside it on this fixture.
constexpr double kAllowance = 0.04;
constexpr ReductionCriterion kCriterion{kAllowance, kBf16UnitRoundoff, 1.5 * kAllowance};

constexpr ops::LinearPolicy kPolicy = ops::LinearPolicy::AllowPrefillCublas;

// Roughly Gaussian hidden states with a few fixed channels an order of magnitude larger. Those
// outlier channels are what per-token activation scaling gets wrong and what the equalisation
// exists to absorb, so they belong in the fixture.
std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u); // round to nearest even, as the kernel reads it
    return static_cast<std::uint16_t>(bits >> 16);
}

std::vector<std::uint16_t> make_activation(std::int32_t rows, std::int32_t tokens,
                                           std::uint32_t seed, float scale = 1.0F) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(rows) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t r = 0; r < rows; ++r) {
            const std::uint64_t h = qw::detail::mix64(
                (static_cast<std::uint64_t>(t) << 32) ^ static_cast<std::uint64_t>(r) ^ seed);
            float v = static_cast<float>(static_cast<std::int32_t>(h & 0xffffu) - 32768) / 32768.0F;
            if ((r % 431) == 7) { v *= 24.0F; }
            out[static_cast<std::size_t>(t) * rows + r] = to_bf16(v * scale);
        }
    }
    return out;
}

// Whether the route ran, judged from outside: it materialises the weight as int8 in the
// caller's workspace, so peak use of at least one weight matrix means it did, and its absence below
// the width gate means the call went to the integer or A16 route as documented. Accuracy alone
// cannot say, since an exact A16 fallback would pass every bound in this file.
int expect_route(const std::string& label, const WorkspaceArena& workspace,
                 std::size_t weight_bytes, std::int32_t tokens, bool expected) {
    if (ops::current_device_pre_turing()) {
        // Pre-Turing cards (Pascal and Volta) take their own routes at every width
        // (ops/linear/sm60, ops/linear/sm70): FP16 weight slabs into cuBLAS above the small-T
        // widths, never the int8 materialisation. Only accuracy applies there.
        return 0;
    }
    // Turing declines to the FP16 projections, whose slabs may be as large; finish() tells the two
    // routes apart there.
    if (ops::current_device_turing()) { return 0; }
    const bool engaged = workspace.peak_used() >= weight_bytes;
    if (engaged == expected) { return 0; }
    std::cerr << label << ": cuBLAS route " << (engaged ? "ran" : "did not run") << " at T=" << tokens
              << ", expected it to " << (expected ? "run" : "decline") << " (peak workspace "
              << workspace.peak_used() << " bytes, one weight " << weight_bytes << ")\n";
    return 1;
}

float bf16_value(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<double> read_bf16(const test::GuardedDeviceBuffer& buffer, std::size_t elements) {
    std::vector<std::uint16_t> host(elements);
    buffer.copy_to_host(host.data(), elements * sizeof(std::uint16_t));
    std::vector<double> out(elements);
    for (std::size_t i = 0; i < elements; ++i) { out[i] = bf16_value(host[i]); }
    return out;
}

std::vector<float> token_column(const std::vector<std::uint16_t>& activation, std::int32_t rows,
                                std::int32_t token) {
    std::vector<float> column(static_cast<std::size_t>(rows));
    for (std::int32_t r = 0; r < rows; ++r) {
        column[static_cast<std::size_t>(r)] =
            bf16_value(activation[static_cast<std::size_t>(token) * rows + r]);
    }
    return column;
}

// Tokens to check: the ends, the tokens either side of every tile edge the route can use at the
// registered shapes (gate_up 1920, the split projections 5376, the down/out projections 13056,
// sm_70's column passes 8192), and a deterministic scatter. Edges past `tokens` drop out.
std::vector<std::int32_t> sample_tokens(std::int32_t tokens, std::uint32_t seed) {
    std::vector<std::int32_t> picks = {0,    1,    127,  128,  1919,  1920,  1921,  3839,  3840,
                                       3841, 5375, 5376, 5377, 8191,  8192,  8193,  13055, 13056,
                                       13057};
    picks.push_back(tokens - 1);
    for (std::uint32_t i = 0; i < 12; ++i) {
        picks.push_back(static_cast<std::int32_t>(qw::detail::mix64(seed + i * 7919U) %
                                                  static_cast<std::uint64_t>(tokens)));
    }
    picks.erase(std::remove_if(picks.begin(), picks.end(),
                               [&](std::int32_t t) { return t < 0 || t >= tokens; }),
                picks.end());
    std::sort(picks.begin(), picks.end());
    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
    return picks;
}

std::int32_t pick_row(std::uint32_t salt, std::int32_t token, std::int32_t rows) {
    return static_cast<std::int32_t>(qw::detail::mix64(salt * 104729ULL + token * 65521ULL + 11U) %
                                     static_cast<std::uint64_t>(rows));
}

struct Samples {
    std::vector<double> actual;
    std::vector<double> reference;
};

int finish(const std::string& label, const Samples& samples, bool expected) {
    const ReductionStats stats = compute_reduction_stats(
        samples.actual.data(), samples.reference.data(),
        static_cast<std::int64_t>(samples.actual.size()));
    std::cout << "  " << label << " relative_l2=" << stats.relative_l2 << " (allowance "
              << kAllowance << ", " << samples.actual.size() << " samples)\n";
    // The FP16 projections stay below 0.002 on this fixture and the INT8 activations above 0.01.
    if (ops::current_device_turing() && (stats.relative_l2 > 0.005) != expected) {
        std::cerr << label << ": expected the INT8 route to " << (expected ? "run" : "decline")
                  << '\n';
        return 1;
    }
    return verify_reduction(label, samples.actual, samples.reference, kCriterion);
}

struct DeviceWeight {
    PackedWeight host;
    test::GuardedDeviceBuffer device;
    Weight weight;
    DeviceWeight(QType qtype, std::int32_t rows, std::int32_t cols, std::uint32_t seed)
        : host(qw::make_patterned_weight(qtype, rows, cols, seed)), device(host.payload.size()) {
        device.copy_from_host(host.payload.data(), host.payload.size());
        weight = host.device_weight(device.data());
    }
};

// Whether the route takes `tokens` columns without a device profile.
bool compiled_gate(std::int32_t tokens) { return tokens >= ops::kCublasPrefillMinTokens; }

int run_gate_up(std::int32_t tokens, bool expected) {
    constexpr std::int32_t kRows = 34816;
    constexpr std::int32_t kCols = 5120;
    constexpr std::int32_t kOut  = kRows / 2;

    DeviceWeight w(QType::Q4_G64_FP16, kRows, kCols, 4801U);
    const std::vector<std::uint16_t> activation = make_activation(kCols, tokens, 91U);
    test::GuardedDeviceBuffer device_x(activation.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(activation.data(), activation.size() * sizeof(std::uint16_t));
    const std::size_t out_elements = static_cast<std::size_t>(kOut) * tokens;
    test::GuardedDeviceBuffer output(out_elements * sizeof(std::uint16_t));
    output.fill(0xff);

    // Sized by the public query, so a route that takes more than it reports throws here.
    WorkspaceArena workspace(std::max<std::size_t>(
        ops::linear_swiglu_workspace_capacity_bytes(QType::Q4_G64_FP16, kRows, kCols, kPolicy,
                                                    tokens, tokens),
        256));
    Tensor x(device_x.data(), DType::BF16, {kCols, tokens});
    Tensor destination(output.data(), DType::BF16, {kOut, tokens});
    ops::linear_swiglu(x, w.weight, destination, kPolicy, workspace, nullptr);
    test::cuda_check(cudaDeviceSynchronize(), "synchronize cublas linear_swiglu");

    const std::string label = "LinearSwiGLU Q4 cuBLAS T=" + std::to_string(tokens);
    int failures            = output.verify_guards(label);
    failures +=
        expect_route(label, workspace, static_cast<std::size_t>(kRows) * kCols, tokens, expected);
    const std::vector<double> got = read_bf16(output, out_elements);
    Samples s;
    for (const std::int32_t token : sample_tokens(tokens, 3U)) {
        const std::vector<float> input = token_column(activation, kCols, token);
        for (std::uint32_t r = 0; r < 3; ++r) {
            const std::int32_t row = pick_row(r, token, kOut);
            const double gate      = qw::dot_fp64(w.host, row, input.data(), kCols);
            const double up        = qw::dot_fp64(w.host, kOut + row, input.data(), kCols);
            s.reference.push_back(gate / (1.0 + std::exp(-gate)) * up);
            s.actual.push_back(got[static_cast<std::size_t>(token) * kOut + row]);
        }
    }
    return failures + finish(label, s, expected);
}

// kCols selects the registered profile: 17408 is mlp/down, 6144 the attention o_proj and GDN
// out_proj. Both go through one route, so both widths are held to the oracle.
int run_down(std::int32_t tokens, std::int32_t kCols, bool expected) {
    constexpr std::int32_t kRows = 5120;

    DeviceWeight w(QType::Q5_G64_FP16, kRows, kCols, 5501U);
    const std::vector<std::uint16_t> activation = make_activation(kCols, tokens, 77U);
    // Scaled by a power of two, so exact, to put the residual on the order of the product: the
    // unscaled fixture leaves it a thousandth of the result, where a route that overwrote instead
    // of accumulating would still pass.
    const std::vector<std::uint16_t> residual0 = make_activation(kRows, tokens, 13U, 1024.0F);
    test::GuardedDeviceBuffer device_x(activation.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(activation.data(), activation.size() * sizeof(std::uint16_t));
    const std::size_t res_elements = static_cast<std::size_t>(kRows) * tokens;
    test::GuardedDeviceBuffer device_residual(res_elements * sizeof(std::uint16_t));
    device_residual.copy_from_host(residual0.data(), res_elements * sizeof(std::uint16_t));

    WorkspaceArena workspace(std::max<std::size_t>(
        ops::linear_add_workspace_capacity_bytes(QType::Q5_G64_FP16, kRows, kCols, kPolicy,
                                                 tokens, tokens),
        256));
    Tensor x(device_x.data(), DType::BF16, {kCols, tokens});
    Tensor residual(device_residual.data(), DType::BF16, {kRows, tokens});
    ops::linear_add(x, w.weight, residual, kPolicy, workspace, nullptr);
    test::cuda_check(cudaDeviceSynchronize(), "synchronize cublas linear_add");

    const std::string label =
        "LinearAdd Q5 cuBLAS K=" + std::to_string(kCols) + " T=" + std::to_string(tokens);
    int failures            = device_residual.verify_guards(label);
    const std::vector<double> got = read_bf16(device_residual, res_elements);
    Samples s;
    double acc_sq = 0.0, base_sq = 0.0;
    for (const std::int32_t token : sample_tokens(tokens, 5U)) {
        const std::vector<float> input = token_column(activation, kCols, token);
        for (std::uint32_t r = 0; r < 3; ++r) {
            const std::int32_t row = pick_row(r, token, kRows);
            const double base =
                bf16_value(residual0[static_cast<std::size_t>(token) * kRows + row]);
            const double acc = qw::dot_fp64(w.host, row, input.data(), kCols);
            acc_sq += acc * acc;
            base_sq += base * base;
            // The add is in place, so a route that wrote instead of accumulated, or accumulated
            // twice, shows as a residual that is not `residual0 + acc`.
            s.reference.push_back(base + acc);
            s.actual.push_back(got[static_cast<std::size_t>(token) * kRows + row]);
        }
    }
    // The fixture is only sensitive to a route that wrote instead of accumulated, or accumulated
    // twice, if the residual is a real share of the result.
    if (base_sq < 0.1 * acc_sq) {
        std::cerr << label << ": fixture residual is negligible next to the product\n";
        ++failures;
    }
    failures +=
        expect_route(label, workspace, static_cast<std::size_t>(kRows) * kCols, tokens, expected);
    return failures + finish(label, s, expected);
}

// Two parents over one activation, scattered into three destinations: qk -> qkv[0,4096), value_z
// rows [0,6144) -> qkv[4096,10240) (a destination offset into a wider tensor), rows [6144,12288)
// -> z. The destination row offset is the part nothing but this test exercises.
int run_gdn_input(std::int32_t tokens, bool expected) {
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kQkRows     = 4096;
    constexpr std::int32_t kValueRows  = 6144;
    constexpr std::int32_t kZRows      = 6144;
    constexpr std::int32_t kQkvRows    = kQkRows + kValueRows;
    constexpr std::int32_t kParentRows = kValueRows + kZRows;

    DeviceWeight qk(QType::Q4_G64_FP16, kQkRows, kHidden, 909U);
    DeviceWeight vz(QType::Q5_G64_FP16, kParentRows, kHidden, 313U);
    const std::vector<std::uint16_t> activation = make_activation(kHidden, tokens, 41U);
    test::GuardedDeviceBuffer device_x(activation.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(activation.data(), activation.size() * sizeof(std::uint16_t));
    test::GuardedDeviceBuffer device_qkv(static_cast<std::size_t>(kQkvRows) * tokens *
                                         sizeof(std::uint16_t));
    test::GuardedDeviceBuffer device_z(static_cast<std::size_t>(kZRows) * tokens *
                                       sizeof(std::uint16_t));
    device_qkv.fill(0xff);
    device_z.fill(0xff);

    WorkspaceArena workspace(std::max<std::size_t>(
        ops::gdn_input_proj_split_workspace_capacity_bytes(QType::Q4_G64_FP16, kQkRows,
                                                           QType::Q5_G64_FP16, kParentRows, kHidden,
                                                           kPolicy, tokens, tokens),
        256));
    Tensor x(device_x.data(), DType::BF16, {kHidden, tokens});
    Tensor qkv(device_qkv.data(), DType::BF16, {kQkvRows, tokens});
    Tensor z(device_z.data(), DType::BF16, {kZRows, tokens});
    ops::gdn_input_proj(x, qk.weight, vz.weight, qkv, z, kPolicy, workspace, nullptr);
    test::cuda_check(cudaDeviceSynchronize(), "synchronize cublas gdn input");

    const std::string label = "GdnInputProj cuBLAS T=" + std::to_string(tokens);
    int failures            = device_qkv.verify_guards(label) + device_z.verify_guards(label);
    failures += expect_route(label, workspace, static_cast<std::size_t>(kParentRows) * kHidden,
                             tokens, expected);
    const std::vector<double> got_qkv =
        read_bf16(device_qkv, static_cast<std::size_t>(kQkvRows) * tokens);
    const std::vector<double> got_z = read_bf16(device_z, static_cast<std::size_t>(kZRows) * tokens);

    Samples s;
    for (const std::int32_t token : sample_tokens(tokens, 7U)) {
        const std::vector<float> input = token_column(activation, kHidden, token);
        const auto qkv_at = [&](std::int32_t row) {
            return got_qkv[static_cast<std::size_t>(token) * kQkvRows + row];
        };
        // First and last row of each destination range, then a scattered one: an off-by-a-range
        // mapping is caught at the edges, a wrong stride in the middle.
        const std::int32_t qk_rows[] = {0, kQkRows - 1, pick_row(0, token, kQkRows)};
        for (const std::int32_t row : qk_rows) {
            s.reference.push_back(qw::dot_fp64(qk.host, row, input.data(), kHidden));
            s.actual.push_back(qkv_at(row));
        }
        const std::int32_t value_rows[] = {0, kValueRows - 1, pick_row(1, token, kValueRows)};
        for (const std::int32_t row : value_rows) {
            s.reference.push_back(qw::dot_fp64(vz.host, row, input.data(), kHidden));
            s.actual.push_back(qkv_at(kQkRows + row));
        }
        const std::int32_t z_rows[] = {0, kZRows - 1, pick_row(2, token, kZRows)};
        for (const std::int32_t row : z_rows) {
            s.reference.push_back(qw::dot_fp64(vz.host, kValueRows + row, input.data(), kHidden));
            s.actual.push_back(got_z[static_cast<std::size_t>(token) * kZRows + row]);
        }
    }
    return failures + finish(label, s, expected);
}

// Two parents over one activation, each split into a wide half and a 1024-row half, four
// destinations. The narrow halves start mid-parent (row 6144) and are the smallest destinations the
// route writes.
int run_attn_input(std::int32_t tokens, bool expected) {
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kQRows      = 6144;
    constexpr std::int32_t kKvRows     = 1024;
    constexpr std::int32_t kParentRows = kQRows + kKvRows;

    DeviceWeight qk(QType::Q4_G64_FP16, kParentRows, kHidden, 4441U);
    DeviceWeight gv(QType::Q5_G64_FP16, kParentRows, kHidden, 977U);
    const std::vector<std::uint16_t> activation = make_activation(kHidden, tokens, 59U);
    test::GuardedDeviceBuffer device_x(activation.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(activation.data(), activation.size() * sizeof(std::uint16_t));
    const std::size_t q_elements  = static_cast<std::size_t>(kQRows) * tokens;
    const std::size_t kv_elements = static_cast<std::size_t>(kKvRows) * tokens;
    test::GuardedDeviceBuffer device_q(q_elements * sizeof(std::uint16_t));
    test::GuardedDeviceBuffer device_gate(q_elements * sizeof(std::uint16_t));
    test::GuardedDeviceBuffer device_k(kv_elements * sizeof(std::uint16_t));
    test::GuardedDeviceBuffer device_v(kv_elements * sizeof(std::uint16_t));
    device_q.fill(0xff);
    device_gate.fill(0xff);
    device_k.fill(0xff);
    device_v.fill(0xff);

    WorkspaceArena workspace(std::max<std::size_t>(
        ops::attn_input_proj_split_workspace_capacity_bytes(QType::Q4_G64_FP16, kParentRows,
                                                            QType::Q5_G64_FP16, kParentRows,
                                                            kHidden, kPolicy, tokens, tokens),
        256));
    Tensor x(device_x.data(), DType::BF16, {kHidden, tokens});
    Tensor q(device_q.data(), DType::BF16, {kQRows, tokens});
    Tensor gate(device_gate.data(), DType::BF16, {kQRows, tokens});
    Tensor k(device_k.data(), DType::BF16, {kKvRows, tokens});
    Tensor v(device_v.data(), DType::BF16, {kKvRows, tokens});
    ops::attn_input_proj(x, qk.weight, gv.weight, q, gate, k, v, kPolicy, workspace, nullptr);
    test::cuda_check(cudaDeviceSynchronize(), "synchronize cublas attn input");

    const std::string label = "AttnInputProj cuBLAS T=" + std::to_string(tokens);
    int failures = device_q.verify_guards(label) + device_gate.verify_guards(label) +
                   device_k.verify_guards(label) + device_v.verify_guards(label);
    failures += expect_route(label, workspace, static_cast<std::size_t>(kParentRows) * kHidden,
                             tokens, expected);
    const std::vector<double> got_q    = read_bf16(device_q, q_elements);
    const std::vector<double> got_gate = read_bf16(device_gate, q_elements);
    const std::vector<double> got_k    = read_bf16(device_k, kv_elements);
    const std::vector<double> got_v    = read_bf16(device_v, kv_elements);

    Samples s;
    for (const std::int32_t token : sample_tokens(tokens, 11U)) {
        const std::vector<float> input = token_column(activation, kHidden, token);
        const std::int32_t wide[]   = {0, kQRows - 1, pick_row(0, token, kQRows)};
        const std::int32_t narrow[] = {0, kKvRows - 1, pick_row(1, token, kKvRows)};
        for (const std::int32_t row : wide) {
            s.reference.push_back(qw::dot_fp64(qk.host, row, input.data(), kHidden));
            s.actual.push_back(got_q[static_cast<std::size_t>(token) * kQRows + row]);
            s.reference.push_back(qw::dot_fp64(gv.host, row, input.data(), kHidden));
            s.actual.push_back(got_gate[static_cast<std::size_t>(token) * kQRows + row]);
        }
        for (const std::int32_t row : narrow) {
            s.reference.push_back(qw::dot_fp64(qk.host, kQRows + row, input.data(), kHidden));
            s.actual.push_back(got_k[static_cast<std::size_t>(token) * kKvRows + row]);
            s.reference.push_back(qw::dot_fp64(gv.host, kQRows + row, input.data(), kHidden));
            s.actual.push_back(got_v[static_cast<std::size_t>(token) * kKvRows + row]);
        }
    }
    return failures + finish(label, s, expected);
}

// A profile that sends every Op's widths the integer route cannot take to the route up to 300 and
// keeps the multiples of its tile off it up to 640, with a band that asks for the route at 128.
int run_profile_gates() {
    if (ops::current_device_pre_turing()) { return 0; }
    auto profile = std::make_shared<ops::DeviceRouteProfile>();
    for (const char* family : {"w4_cublas/q4_linear_swiglu", "w4_cublas/linear_add/5120x17408",
                               "w4_cublas/linear_add/5120x6144", "w4_cublas/q4_q5_gdn_input",
                               "w4_cublas/q4_q5_attn_input"}) {
        profile->routes[family]                      = {{300, "on"}};
        profile->routes[std::string(family) + "/a8"] = {{128, "on"}, {640, "off"}};
    }
    ops::install_device_route_profile(profile);
    int failures = 0;
    // 200 is below the compiled gate and taken; 512 is the compiled gate and kept on the integer
    // route; 128 is the widest decode round, which no band moves onto the route.
    for (const auto& [tokens, expected] :
         {std::pair{200, true}, std::pair{512, false}, std::pair{128, false}}) {
        failures += run_gate_up(tokens, expected);
        failures += run_down(tokens, 17408, expected);
        failures += run_down(tokens, 6144, expected);
        failures += run_gdn_input(tokens, expected);
        failures += run_attn_input(tokens, expected);
    }
    // Planning follows the same profile: an interval that reaches only the integer route's 512
    // holds no materialised weight, one that reaches 200 holds it.
    const std::size_t weight = std::size_t{34816} * 5120;
    const std::size_t taken = ops::linear_swiglu_workspace_capacity_bytes(QType::Q4_G64_FP16, 34816,
                                                                          5120, kPolicy, 129, 256);
    const std::size_t kept  = ops::linear_swiglu_workspace_capacity_bytes(QType::Q4_G64_FP16, 34816,
                                                                          5120, kPolicy, 512, 512);
    if (taken < weight || kept >= weight) {
        std::cerr << "cuBLAS prefill workspace does not follow the profile: " << taken
                  << " bytes for 129..256, " << kept << " for 512\n";
        ++failures;
    }
    ops::install_device_route_profile(nullptr);
    return failures;
}

} // namespace

int main() {
    try {
        int failures = 0;
        // 128 is below the width gate, so the policy must resolve to a route that still answers
        // correctly; 512 is the gate; 1000 and 1921 are unaligned, and 1921 puts one token in a
        // second gate_up tile.
        for (const std::int32_t tokens : {128, 512, 1000, 1921}) {
            failures += run_gate_up(tokens, compiled_gate(tokens));
            failures += run_down(tokens, 17408, compiled_gate(tokens));
            failures += run_down(tokens, 6144, compiled_gate(tokens));
        }
        // Three tiles at gate_up's 1920: two full and a partial. The larger shapes need far more
        // tokens to tile, so they get their own.
        failures += run_gate_up(4133, true);
        failures += run_down(13057, 6144, true);
        // sm_70's wide route passes over more than 8,192 columns (a Vision item's patches): two
        // passes, the second partial.
        failures += run_gate_up(8192 + 263, true);
        for (const std::int32_t tokens : {128, 512, 1000, 5377}) {
            failures += run_gdn_input(tokens, compiled_gate(tokens));
            failures += run_attn_input(tokens, compiled_gate(tokens));
        }
        failures += run_profile_gates();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " cuBLAS prefill route correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "cuBLAS prefill route test failed: " << error.what() << '\n';
        return 1;
    }
}
