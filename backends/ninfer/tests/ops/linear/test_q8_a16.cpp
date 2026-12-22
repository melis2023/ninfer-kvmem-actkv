#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/linear/common/route_table.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace ninfer::test::linear;

struct Geometry {
    std::int32_t n;
    std::int32_t k;
    std::uint32_t seed;
};

constexpr std::array kGeometries{
    Geometry{1024, 2048, 257U},  Geometry{1024, 5120, 223U},  Geometry{2048, 4096, 251U},
    Geometry{2048, 4608, 271U},  Geometry{2048, 16384, 283U}, Geometry{4608, 4608, 277U},
    Geometry{5120, 4608, 281U},  Geometry{5120, 6144, 239U},  Geometry{5120, 10240, 211U},
    Geometry{5120, 17408, 241U}, Geometry{5120, 25600, 293U}, Geometry{6144, 5120, 227U},
    Geometry{9216, 2048, 263U},  Geometry{12288, 2048, 269U}, Geometry{14336, 5120, 229U},
    Geometry{17408, 5120, 243U}, Geometry{34816, 5120, 233U}, Geometry{248320, 5120, 197U}};

int q8_a16_conformance() {
    int failures = 0;
    for (const auto& shape : kGeometries) {
        std::vector<Invocation> calls;
        // Cover live-column tails and the transitions from K-split to tiled contractions.
        for (int t : {1,  2,  3,  4,  5,   7,   8,   9,   15,  16,  17,  23,  24,  25,  31,  32,
                      33, 39, 40, 41, 44,  47,  48,  49,  55,  56,  57,  63,  64,  65,  79,  80,
                      81, 95, 96, 97, 127, 128, 129, 159, 160, 161, 191, 192, 193, 256, 1024}) {
            calls.push_back({t});
        }
        // Route boundaries of the unified-template tables.
        if (shape.n == 2048 && shape.k == 4096) {
            for (int t : {895, 896, 897}) calls.push_back({t});
        }
        if (shape.n == 6144 && shape.k == 5120) {
            for (int t : {191, 192, 193}) calls.push_back({t});
        }
        if (shape.k == 4608) {
            for (int t : {6, 11, 12, 13, 14, 19, 20, 21, 27, 28, 29}) calls.push_back({t});
            if (shape.n == 2048) {
                for (int t : {870, 871, 872}) calls.push_back({t});
            }
            if (shape.n == 4608) {
                for (int t : {255, 257}) calls.push_back({t});
            }
        }
        if (shape.n == 9216 && shape.k == 2048) {
            for (int t : {12, 13, 14}) calls.push_back({t});
        }
        if (shape.n == 248320) calls.push_back({34});
        if (shape.n == 2048 && shape.k == 16384) {
            for (int t : {383,  384,  385,  479,  480,  481,  639,  640,  641,  703,
                          704,  705,  959,  960,  961,  1343, 1344, 1345, 1679, 1680,
                          1681, 2015, 2016, 2017, 2111, 2112, 2113, 4096}) {
                calls.push_back({t});
            }
        }
        for (int t : {1, 8, 16, 32, 48, 64, 65, 128}) {
            calls.push_back({t, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true});
        }
        for (int t : {1, 16, 64, 128}) calls.push_back({t, CallForm::A16Convenience});
        calls.push_back({17, CallForm::Policy, ninfer::ops::LinearPolicy::AllowA8});
        calls.push_back({64, CallForm::Policy, ninfer::ops::LinearPolicy::AllowA4});
        failures += run_shape("Q8_A16", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {shape.n, shape.k, shape.seed, Comparison::SampledRows, true, calls});
    }
    return failures;
}

// Every shape the shipped Qwen3.8-27B v3 artifact actually stores as `q8_g32_fp16`, read off its
// object records (thirty tensors, ten distinct shapes). Nine of them are here; `dflash2/layers/*/
// attention/output` at [5120, 4096] has no shape table of its own and is left to the generic
// dispatch the geometries above already cover.
//
//   [248320, 5120]  text/output_head, text/token_embedding -- the only ones on the target model's
//                   own output path, so the only ones whose error is not absorbed by verification
//   [5120, 25600]   dflash2/feature_projection
//   [5120, 17408]   dflash2/layers/{0..4}/mlp/down, mtp/layer/mlp/down
//   [34816, 5120]   dflash2/layers/{0..4}/mlp/gate_up, mtp/layer/mlp/gate_up
//   [6144, 5120]    dflash2/layers/{0..4}/attention/query_key_value
//   [14336, 5120]   mtp/layer/attention/query_key_gate_value
//   [5120, 10240]   mtp/input_projection
//   [5120, 6144]    mtp/layer/attention/output
//   [4608, 4608]    vision/merger/fc1        [5120, 4608] vision/merger/fc2
//
// Every other Q8 geometry above is a shape the dispatcher admits rather than one an artifact
// carries. These nine are run a second time against an all-one-sign activation, because a centered
// one cannot tell a weight decode that rounds from one that does not: see ActivationSigns. The
// widths are each table's tiled bands plus the K-split rung below the first of them, so a step at a
// route boundary shows up as a step rather than as a single number.
constexpr std::array kBiasedGeometries{Geometry{4608, 4608, 307U},  Geometry{5120, 4608, 311U},
                                       Geometry{5120, 6144, 313U},  Geometry{5120, 10240, 317U},
                                       Geometry{5120, 17408, 331U}, Geometry{5120, 25600, 337U},
                                       Geometry{6144, 5120, 347U},  Geometry{14336, 5120, 349U},
                                       Geometry{34816, 5120, 353U}, Geometry{248320, 5120, 359U}};

int q8_a16_biased_activation() {
    int failures = 0;
    for (const auto& shape : kBiasedGeometries) {
        std::vector<Invocation> calls;
        for (int t : {1,  8,  16,  24,  32,  40,  48,  49,  56,  64,  65,
                      80, 96, 112, 128, 129, 160, 192, 193, 256, 512, 1024}) {
            calls.push_back({t});
        }
        failures += run_shape("Q8_A16_biased", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {shape.n, shape.k, shape.seed, Comparison::SampledRows, false, calls,
                               ActivationSigns::Biased});
    }
    return failures;
}

// The DFlash2 drafter's shapes with activations past FP16's range in some tiles and not others, at
// the drafter's widths and across the K-split and tiled routes: on Turing the tiles split between
// FP16 MMA and the BF16 emulation's per-output path, and every output must still meet the oracle.
constexpr std::array kWideRangeGeometries{Geometry{5120, 17408, 401U}, Geometry{5120, 25600, 409U},
                                          Geometry{6144, 5120, 419U}, Geometry{34816, 5120, 421U},
                                          Geometry{5120, 4608, 431U}};

int q8_a16_wide_range_activation() {
    int failures = 0;
    for (const auto& shape : kWideRangeGeometries) {
        std::vector<Invocation> calls;
        for (int t : {1, 2, 4, 6, 8, 9, 16, 17, 32, 64, 65, 128}) calls.push_back({t});
        failures += run_shape("Q8_A16_wide_range", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {shape.n, shape.k, shape.seed, Comparison::SampledRows, false, calls,
                               ActivationSigns::CenteredWideRange});
    }
    return failures;
}

// The rows route (ops/linear/q8/q8_a16_rows.cuh) where the dispatcher takes it: K of 2048 and 4096
// at one to eight columns, into BF16 and FP32. Every row of matrices whose rows fill no warp, no
// block and several blocks with a remainder, sampled rows of Qwen4-35B-A3B's projections and of a
// vocabulary head of its width, on both sides of the route's last width and in a captured graph;
// then each column of a call against the call of that column alone, byte for byte.
int q8_a16_rows() {
    using ninfer::DType;
    int failures = 0;
    std::vector<Invocation> calls;
    for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17}) calls.push_back({t});
    for (int t : {1, 5, 8, 9}) {
        calls.push_back({t, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true});
    }
    std::uint32_t seed = 601U;
    for (const DType out : {DType::BF16, DType::FP32}) {
        for (const auto& [n, k] : std::vector<std::pair<int, int>>{
                 {3, 2048}, {37, 2048}, {384, 4096}, {401, 4096}}) {
            failures += run_shape("Q8_A16_rows", ActivationCompute::A16, make_q8_g32_fp16_weight,
                                  {n, k, seed++, Comparison::Full, true, calls,
                                   ActivationSigns::Centered, out});
        }
        for (const auto& [n, k] : std::vector<std::pair<int, int>>{
                 {2048, 4096}, {8192, 2048}, {12288, 2048}}) {
            failures += run_shape("Q8_A16_rows", ActivationCompute::A16, make_q8_g32_fp16_weight,
                                  {n, k, seed++, Comparison::SampledRows, false, calls,
                                   ActivationSigns::Biased, out});
        }
        for (const auto& [n, k] : std::vector<std::pair<int, int>>{
                 {37, 2048}, {1024, 2048}, {2048, 4096}, {401, 4096}}) {
            // Eight columns where the rows kernel takes them all, four where the tiles start at
            // five.
            for (const std::int32_t columns : {8, 4}) {
                failures += run_columns_alone("Q8_A16_rows columns", make_q8_g32_fp16_weight, n, k,
                                              seed++, columns, out);
            }
        }
    }
    // A DFlash2 drafter's context, joined features and MLP outputs at that width.
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{2048, 6144}, {2048, 10240}}) {
        failures += run_shape(
            "Q8_A16_rows drafter", ActivationCompute::A16, make_q8_g32_fp16_weight,
            {n, k, seed++, Comparison::SampledRows, true, calls, ActivationSigns::Biased});
    }
    failures += run_shape("Q8_A16_rows head", ActivationCompute::A16, make_q8_g32_fp16_weight,
                          {248320, 2048, seed++, Comparison::SampledRows, false, calls,
                           ActivationSigns::Centered, DType::FP32});
    return failures;
}

// ops::linear_together over Q8 problems writes into every output the bytes of its own linear call,
// where they share a launch and where they do not: matrices of several widths of one K, one of them
// into FP32, at every width of the rows and tile routes and past them, eager and captured; and the
// same bytes into its rows of one wider output (LinearInto::row), whose other rows stay.
int q8_a16_together() {
    using namespace ninfer;
    using namespace ninfer::test;

    struct Problem {
        std::int32_t rows = 0;
        bool fp32         = false;
    };

    struct Case {
        std::int32_t k = 0;
        std::vector<Problem> problems;
    };

    const std::vector<Case> cases = {
        {2048, {{4096}, {512}, {512}, {4096}}},     // Qwen4-35B-A3B's query, key, value and gate
        {2048, {{4096}, {512, true}, {512, true}}}, // with an FP32 key and value
        {2048, {{512}, {512}, {512}, {512}, {512}, {512}, {512}, {512}, {512}, {512}}},
        {4096, {{384}, {401}, {33}}}, // rows that fill no block
    };
    DeviceContext context;
    int failures       = 0;
    std::uint32_t seed = 701U;
    for (const Case& c : cases) {
        std::vector<quantized_weight::PackedWeight> hosts;
        std::vector<DeviceBuffer> payloads;
        std::vector<Weight> weights;
        for (const Problem& problem : c.problems) {
            hosts.push_back(make_q8_g32_fp16_weight(problem.rows, c.k, seed++));
            payloads.push_back(to_device(hosts.back().payload));
            weights.push_back(hosts.back().device_weight(payloads.back().p));
        }
        for (const std::int32_t tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
            std::vector<float> values(std::size_t(c.k) * std::size_t(tokens));
            fill_uniform(values, seed++, -2.0f, 2.0f);
            std::vector<std::uint16_t> bits(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
            DeviceBuffer input = to_device(bits);
            const Tensor x(input.p, DType::BF16, {c.k, tokens});
            std::size_t capacity = 256;
            for (const Problem& problem : c.problems) {
                capacity = std::max(capacity, ops::linear_workspace_capacity_bytes(
                                                  QType::Q8_G32_FP16, problem.rows, c.k,
                                                  ops::LinearPolicy::A16Only, tokens, tokens));
            }
            DeviceArena scratch(capacity);
            std::vector<std::unique_ptr<GuardedDeviceBuffer>> own, together;
            std::vector<Tensor> own_out, together_out;
            for (const Problem& problem : c.problems) {
                const DType dtype = problem.fp32 ? DType::FP32 : DType::BF16;
                const std::size_t bytes =
                    std::size_t(problem.rows) * std::size_t(tokens) * dtype_size(dtype);
                own.push_back(std::make_unique<GuardedDeviceBuffer>(bytes));
                together.push_back(std::make_unique<GuardedDeviceBuffer>(bytes));
                own.back()->fill(0xff);
                own_out.emplace_back(own.back()->data(), dtype,
                                     std::initializer_list<std::int32_t>{problem.rows, tokens});
                together_out.emplace_back(
                    together.back()->data(), dtype,
                    std::initializer_list<std::int32_t>{problem.rows, tokens});
            }
            std::vector<ops::LinearInto> list;
            for (std::size_t i = 0; i < c.problems.size(); ++i) {
                ops::linear(x, weights[i], own_out[i], ops::LinearPolicy::A16Only, scratch,
                            context.stream);
                list.push_back({.weight = &weights[i],
                                .out    = &together_out[i],
                                .policy = ops::LinearPolicy::A16Only});
            }
            for (const bool replay : {false, true}) {
                for (auto& buffer : together) { buffer->fill(0xff); }
                if (replay) {
                    DecodeGraphDefinition definition;
                    DecodeGraphExecutable graph;
                    definition.capture(context.stream, [&] {
                        ops::linear_together(x, list, scratch, context.stream);
                    });
                    graph.instantiate(definition);
                    graph.launch(context.stream);
                    cuda_synchronize(context.stream);
                } else {
                    ops::linear_together(x, list, scratch, context.stream);
                    cuda_synchronize(context.stream);
                }
                for (std::size_t i = 0; i < c.problems.size(); ++i) {
                    const std::string what = "Q8 linear_together K=" + std::to_string(c.k) +
                                             " T=" + std::to_string(tokens) +
                                             (replay ? " graph" : " eager") +
                                             " rows=" + std::to_string(c.problems[i].rows) +
                                             (c.problems[i].fp32 ? " fp32" : "");
                    failures += together[i]->verify_guards(what) + own[i]->verify_guards(what);
                    if (from_device<std::uint8_t>(together[i]->data(), together[i]->bytes()) !=
                        from_device<std::uint8_t>(own[i]->data(), own[i]->bytes())) {
                        std::cerr << what << ": differs from its own linear call\n";
                        ++failures;
                    }
                }
            }
            for (const DType dtype : {DType::BF16, DType::FP32}) {
                // A row of gaps before each problem's rows and after the last.
                std::int32_t rows = 1;
                std::vector<ops::LinearInto> parts;
                std::vector<std::size_t> problems;
                for (std::size_t i = 0; i < c.problems.size(); ++i) {
                    if (own_out[i].dtype != dtype) { continue; }
                    parts.push_back({.weight = &weights[i],
                                     .policy = ops::LinearPolicy::A16Only,
                                     .row    = rows});
                    problems.push_back(i);
                    rows += c.problems[i].rows + 1;
                }
                if (parts.empty()) { continue; }
                const std::size_t element = dtype_size(dtype);
                GuardedDeviceBuffer joined(std::size_t(rows) * std::size_t(tokens) * element);
                joined.fill(0xff);
                Tensor joined_out(joined.data(), dtype, {rows, tokens});
                for (auto& part : parts) { part.out = &joined_out; }
                DeviceArena space(capacity + joined.bytes() + 256);
                ops::linear_together(x, parts, space, context.stream);
                cuda_synchronize(context.stream);
                std::vector<std::uint8_t> want(joined.bytes(), 0xff);
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    const auto bytes = from_device<std::uint8_t>(own[problems[i]]->data(),
                                                                 own[problems[i]]->bytes());
                    const std::size_t column = std::size_t(parts[i].weight->n) * element;
                    for (std::int32_t t = 0; t < tokens; ++t) {
                        std::copy_n(bytes.begin() + std::ptrdiff_t(column * t), column,
                                    want.begin() + std::ptrdiff_t((std::size_t(t) * rows +
                                                                   std::size_t(parts[i].row)) *
                                                                  element));
                    }
                }
                const std::string what = "Q8 linear_together parts K=" + std::to_string(c.k) +
                                         " T=" + std::to_string(tokens) +
                                         (dtype == DType::FP32 ? " fp32" : "");
                failures += joined.verify_guards(what);
                if (from_device<std::uint8_t>(joined.data(), joined.bytes()) != want) {
                    std::cerr << what << ": differs from the problems' own linear calls\n";
                    ++failures;
                }
            }
        }
    }
    return failures;
}
} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        using ninfer::ops::detail::LinearRouteTable;
        int failures = 0;
        for (const LinearRouteTable table : {LinearRouteTable::Legacy, LinearRouteTable::Unified}) {
            if (table == LinearRouteTable::Unified &&
                !ninfer::ops::detail::unified_linear_routes_here()) {
                continue;
            }
            ninfer::ops::detail::force_linear_route_table(table);
            const int table_failures = q8_a16_conformance() + q8_a16_biased_activation() +
                                       q8_a16_wide_range_activation() + q8_a16_rows() +
                                       q8_a16_together();
            std::cout << (table_failures == 0 ? "OK" : "FAIL") << " Q8_A16 Linear ("
                      << (table == LinearRouteTable::Legacy ? "legacy" : "unified") << " routes)\n";
            failures += table_failures;
        }
        ninfer::ops::detail::force_linear_route_table(std::nullopt);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q8_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
