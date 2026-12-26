#include "ops/common/device_route.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/common/device_tier.h"
#include "ops/direct_bf16_weight.h"
#include "ops/linear/sm70/sm70_project.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr ReductionCriterion kA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
// An FP32 result keeps the FP32 accumulation unrounded: its reduction-order error only.
constexpr ReductionCriterion kFp32Tolerance{1.0e-5, 1.0e-6, 2.0e-5};

std::vector<std::uint16_t> make_activation_bits(std::int32_t hidden, std::int32_t tokens) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t column = 0; column < hidden; ++column) {
            const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
            result[static_cast<std::size_t>(token) * hidden + column] =
                f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
        }
    }
    return result;
}

std::vector<float> materialize(std::span<const std::uint16_t> bits) {
    std::vector<float> result(bits.size());
    for (std::size_t index = 0; index < bits.size(); ++index) {
        result[index] = bf16_to_f32(bits[index]);
    }
    return result;
}

std::vector<double> oracle_all_rows(const HostWeight& weight, std::span<const float> activation) {
    std::vector<double> result(static_cast<std::size_t>(weight.n));
    const unsigned available   = std::max(1U, std::thread::hardware_concurrency());
    const std::int32_t threads = std::min(weight.n, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(weight.n) * thread) / threads);
        const std::int32_t end = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(weight.n) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) {
                result[static_cast<std::size_t>(row)] = dot_fp64(weight, row, activation);
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t rows) {
    std::vector<std::int32_t> result{0, 1, rows / 4, rows / 2, (3 * rows) / 4, rows - 2, rows - 1};
    if (rows == 14336) {
        result.insert(result.end(), {1023, 6143, 6144, 7167, 7168, 13311, 13312});
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) {
        std::vector<std::int32_t> result(static_cast<std::size_t>(tokens));
        for (std::int32_t token = 0; token < tokens; ++token) {
            result[static_cast<std::size_t>(token)] = token;
        }
        return result;
    }
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    if (tokens > 8192) { result.insert(result.end(), {8191, 8192}); }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

int run_bf16_linear_case(DeviceWeight& weight, std::int32_t tokens, bool replay = false,
                         bool fp32 = false, bool eager_first = true) {
    const std::int32_t rows                    = weight.host.n;
    const std::int32_t hidden                  = weight.host.k;
    std::vector<std::uint16_t> activation_bits = make_activation_bits(hidden, tokens);
    std::vector<float> activation              = materialize(activation_bits);
    DeviceBuffer device_activation             = to_device(activation_bits);
    const std::size_t element                  = fp32 ? sizeof(float) : sizeof(std::uint16_t);
    GuardedDeviceBuffer guarded_output(static_cast<std::size_t>(rows) * tokens * element);
    guarded_output.fill(0xff);

    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor output(guarded_output.data(), fp32 ? DType::FP32 : DType::BF16, {rows, tokens});
    // The A16 routes hold no workspace except sm_70's wide route (ops/linear/sm70).
    DeviceArena workspace(std::max<std::size_t>(
        256, ops::linear_workspace_capacity_bytes(QType::BF16, rows, hidden,
                                                  ops::LinearPolicy::A16Only, tokens, tokens)));
    if (eager_first) {
        ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace, nullptr);
        cuda_synchronize();
    }

    if (replay) {
        DeviceContext context;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(context.stream, [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace,
                        context.stream);
        });
        graph.instantiate(definition);
        graph.launch(context.stream);
        cuda_synchronize();
        for (auto& bits : activation_bits) bits ^= 0x8000;
        activation = materialize(activation_bits);
        device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
        guarded_output.fill(0xff);
        cuda_synchronize();
        graph.launch(context.stream);
        cuda_synchronize();
    }
    const std::string suffix = " T=" + std::to_string(tokens) + (replay ? " graph" : " eager") +
                               (fp32 ? " fp32" : "");
    int failures             = guarded_output.verify_guards("BF16_A16 Linear output" + suffix);
    const std::size_t count  = static_cast<std::size_t>(rows) * tokens;
    std::vector<float> output_values(count);
    if (fp32) {
        output_values = from_device<float>(guarded_output.data(), count);
    } else {
        const auto bits = from_device<std::uint16_t>(guarded_output.data(), count);
        for (std::size_t index = 0; index < count; ++index) {
            output_values[index] = bf16_to_f32(bits[index]);
        }
    }
    for (std::size_t index = 0; index < output_values.size(); ++index) {
        if (!std::isfinite(output_values[index])) {
            std::cerr << "BF16_A16 Linear output" << suffix << " element " << index
                      << " is not finite\n";
            ++failures;
            break;
        }
    }

    std::vector<double> actual;
    std::vector<double> expected;
    if (tokens == 1) {
        const std::vector<double> complete =
            oracle_all_rows(weight.host, std::span<const float>(activation));
        actual.assign(output_values.begin(), output_values.end());
        expected = complete;
    } else {
        const std::vector<std::int32_t> sampled       = sampled_rows(rows);
        const std::vector<std::int32_t> token_samples = sampled_tokens(tokens);
        actual.reserve(sampled.size() * token_samples.size());
        expected.reserve(actual.capacity());
        for (const std::int32_t row : sampled) {
            for (const std::int32_t token : token_samples) {
                actual.push_back(output_values[static_cast<std::size_t>(token) * rows + row]);
                expected.push_back(dot_fp64(
                    weight.host, row,
                    std::span<const float>(
                        activation.data() + static_cast<std::size_t>(token) * hidden, hidden)));
            }
        }
    }
    failures += verify_reduction("BF16_A16 Linear [" + std::to_string(rows) + "," +
                                     std::to_string(hidden) + "]" + suffix,
                                 actual, expected, fp32 ? kFp32Tolerance : kA16Tolerance);
    const std::vector<std::uint16_t> activation_after =
        from_device<std::uint16_t>(device_activation, activation_bits.size());
    if (activation_after != activation_bits) {
        std::cerr << "BF16_A16 Linear" << suffix << " modified its activation\n";
        ++failures;
    }
    failures += weight.verify_preserved("BF16_A16 Linear weight" + suffix);
    return failures;
}

int run_selector_linear() {
    constexpr int n = 256, k = 5120, max_t = 2048;
    DeviceWeight weight(make_patterned(n, k, 419U));
    const auto bits       = make_activation_bits(k, max_t);
    const auto activation = materialize(bits);
    std::vector<double> oracle(n * max_t);
    std::vector<std::thread> workers;
    const int threads = std::min(32U, std::max(1U, std::thread::hardware_concurrency()));
    for (int worker = 0; worker < threads; ++worker)
        workers.emplace_back([&, worker] {
            for (int index = worker; index < n * max_t; index += threads) {
                const int token = index / n, row = index % n;
                oracle[index] = dot_fp64(weight.host, row,
                                         std::span<const float>(activation.data() + token * k, k));
            }
        });
    for (auto& worker : workers) worker.join();
    DeviceBuffer input = to_device(bits);
    auto negative      = bits;
    for (auto& value : negative) value ^= 0x8000;
    DeviceContext context;
    int failures   = 0;
    const auto run = [&](int tokens, bool replay) {
        const auto capacity = ops::linear_workspace_capacity_bytes(
            QType::BF16, n, k, ops::LinearPolicy::A16Only, tokens, tokens);
        DeviceArena scratch(std::max<std::size_t>(capacity, 256));
        GuardedDeviceBuffer output_buffer(static_cast<std::size_t>(n) * tokens * 2);
        Tensor x(input.p, DType::BF16, {k, tokens});
        Tensor output(output_buffer.data(), DType::BF16, {n, tokens});
        const auto launch = [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, scratch,
                        context.stream);
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        cuda_synchronize();
        if (replay) {
            definition.capture(context.stream, launch);
            graph.instantiate(definition);
        }
        const std::string label =
            "BF16 selector T=" + std::to_string(tokens) + (replay ? " graph" : " eager");
        for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
            const auto& represented = phase == 0 ? bits : negative;
            if (phase) input.copy_from_host(represented.data(), input.bytes);
            output_buffer.fill(0xff);
            cuda_synchronize();
            if (replay)
                graph.launch(context.stream);
            else
                launch();
            cuda_synchronize(context.stream);
            failures += output_buffer.verify_guards(label);
            if (scratch.peak_used() > capacity || scratch.used() != 0) {
                std::cerr << label << ": workspace query/scope mismatch\n";
                ++failures;
            }
            const auto actual_bits = from_device<std::uint16_t>(output_buffer.data(), n * tokens);
            std::vector<double> actual(actual_bits.size()),
                expected(oracle.begin(), oracle.begin() + n * tokens);
            for (std::size_t i = 0; i < actual.size(); ++i) actual[i] = bf16_to_f32(actual_bits[i]);
            if (phase)
                for (auto& value : expected) value = -value;
            failures += verify_reduction(label, actual, expected, kA16Tolerance);
            if (from_device<std::uint16_t>(input, bits.size()) != represented) {
                std::cerr << label << ": modified input\n";
                ++failures;
            }
        }
        if (replay) input.copy_from_host(bits.data(), input.bytes);
    };
    for (int tokens = 1; tokens <= 120; ++tokens) run(tokens, false);
    for (int tokens : {121, 127, 128,  129,  159,  160,  161,  162,  256,  639,  640,
                       641, 642, 1023, 1024, 1025, 1026, 1279, 1280, 1281, 1282, 2048})
        run(tokens, false);
    for (int tokens : {1,   7,   8,   15,  16,  63,  64,  65,   76,   77,   80,   81,
                       119, 120, 129, 160, 161, 640, 641, 1024, 1025, 1280, 1281, 2048})
        run(tokens, true);
    failures += weight.verify_preserved("BF16 selector weight");
    return failures;
}

int run_general_bf16_linear() {
    // Shapes outside the specialised table (14336/5120, 5120/6144, 256/5120) route to the general
    // runtime-shape GEMM: up to 16 tokens its GEMV form when K is a multiple of 8 and the SIMT tile
    // for another K, and cuBLAS's GEMM past them on the cards with BF16 tensor cores (from 64 tokens
    // on elsewhere, with the GEMV form 16 tokens a launch below). Cover the minimal tile,
    // non-tile-aligned extents (the row/column boundary guards), multi-tile grids, the QAT
    // full-precision vocab head's real shape, Qwen3.8-Flash-Next's BF16 projections (the Gated
    // DeltaNet a/b rows and the sparse-attention indexer), the Gemma 4 vision tower's (the
    // patch projection, a block's Q/K/V, [gate; up] and down, the projection into the text model),
    // a DSpine drafter's code bridge (read, projection, write) and Muse Glimmer's DFlash2 drafter
    // (the convolutions' coefficients and the selector's projection), with BF16 results and,
    // through every form of the GEMM, FP32 ones.
    int failures = 0;
    const std::vector<std::pair<int, int>> shapes = {
        {32, 32},   // exactly one 32x32 tile
        {50, 70},   // not a multiple of 32 in either extent; K not a multiple of 8 (no GEMV)
        {63, 33},   // odd extents
        {128, 256}, // multiple tiles
        {32, 2560},     // Flash-Next GDN a / b
        {640, 2560},    // Flash-Next indexer q/k
        {248320, 5120},  // QAT bf16 lm_head [vocab, hidden]
        {1152, 768},     // Gemma 4 vision patch projection
        {3456, 1152},    // Gemma 4 vision Q/K/V
        {8608, 1152},    // Gemma 4 vision [gate; up]
        {1152, 4304},    // Gemma 4 vision down
        {2816, 1152},    // Gemma 4 vision projection into the text model
        {1024, 5120},    // DSpine bridge read
        {1536, 1024},    // DSpine bridge projection
        {5120, 512},     // DSpine bridge write
        {1664, 6656},    // DFlash2 convolution coefficients
        {256, 6656},     // DFlash2 selector projection
    };
    for (const auto& [n, k] : shapes) {
        DeviceWeight weight(make_patterned(n, k, 421U));
        // The vocab head's host reference is costly, so it covers decode widths only; the vision
        // shapes take a few tower widths (a 70-token frame has 630 patches).
        const std::vector<int> widths =
            n > 4096 && k > 4096 ? std::vector<int>{1, 2}
            : k == 1152 || k == 768 || k == 4304 ? std::vector<int>{9, 63, 64, 70, 630}
                                                 : std::vector<int>{1,  2,  3,  7,  8,  9,  12, 15,
                                                                    16, 17, 24, 32, 33, 48, 63, 128};
        for (int tokens : widths) { failures += run_bf16_linear_case(weight, tokens); }
        // FP32 results: the vision tower's projections at its widths and the small shapes at the
        // GEMV and cuBLAS widths.
        if (n <= 4096 || k <= 4096) {
            for (int tokens : k == 1152 || k == 768 || k == 4304 ? std::vector<int>{9, 64, 630}
                                                                 : std::vector<int>{1, 8, 9, 16, 17, 33,
                                                                                    128}) {
                failures += run_bf16_linear_case(weight, tokens, false, true);
            }
        }
    }
    // A Qwen3.5 Vision item of 16,384 tokens projects 65,536 patches at once; sm_70's wide route
    // takes such a call in passes of kWideColumns columns. Two passes, the second partial.
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{4304, 1152}, {1152, 4304}}) {
        DeviceWeight weight(make_patterned(n, k, 425U));
        failures += run_bf16_linear_case(weight, 8192 + 263);
    }
    // A registered shape with an FP32 result takes the runtime-shape GEMM.
    DeviceWeight registered(make_patterned(256, 5120, 423U));
    for (int tokens : {1, 33, 64}) {
        failures += run_bf16_linear_case(registered, tokens, false, true);
    }
    return failures;
}

// The GEMV form gives each column the bits a one-token call on that column gives it, at every
// width of its launches (1..16), into BF16 and FP32 outputs: a verification's columns and a decode
// step read the same products. A card whose FP16 routes (ops/linear/sm70) take these widths has no
// GEMV form there.
int run_gemv_column_identity() {
    int failures = 0;
    const auto fp16 = ops::detail::sm70::band(QType::BF16, ops::detail::sm70::Product::Linear);
    if (fp16.first > 0 && fp16.first <= 16) { return 0; }
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{1024, 5120}, {5120, 512}, {640, 2560}}) {
        DeviceWeight weight(make_patterned(n, k, 433U));
        // The caller's question (ops::linear_columns_alone) has the answer this case checks.
        if (!ops::linear_columns_alone(weight.view(), 8) ||
            !ops::linear_columns_alone(weight.view(), 15) ||
            ops::linear_columns_alone(weight.view(), 0)) {
            std::cerr << "BF16 GEMV [" << n << "," << k
                      << "]: linear_columns_alone refuses the widths the form takes\n";
            ++failures;
        }
        for (const bool fp32 : {false, true}) {
            const std::size_t element = fp32 ? sizeof(float) : sizeof(std::uint16_t);
            const DType dtype         = fp32 ? DType::FP32 : DType::BF16;
            for (const std::int32_t tokens : {2, 8, 9, 15, 16}) {
                const auto bits    = make_activation_bits(k, tokens);
                DeviceBuffer input = to_device(bits);
                Tensor x(input.p, DType::BF16, {k, tokens});
                DeviceArena workspace(std::max<std::size_t>(
                    256, ops::linear_workspace_capacity_bytes(QType::BF16, n, k,
                                                              ops::LinearPolicy::A16Only, 1,
                                                              tokens)));
                GuardedDeviceBuffer wide(std::size_t(n) * std::size_t(tokens) * element);
                Tensor wide_out(wide.data(), dtype, {n, tokens});
                ops::linear(x, weight.view(), wide_out, ops::LinearPolicy::A16Only, workspace,
                            nullptr);
                cuda_synchronize();
                const auto all = from_device<std::uint8_t>(wide.data(), wide.bytes());
                for (std::int32_t column = 0; column < tokens; ++column) {
                    Tensor one_x(static_cast<std::byte*>(input.p) +
                                     std::size_t(column) * std::size_t(k) * sizeof(std::uint16_t),
                                 DType::BF16, {k, 1});
                    GuardedDeviceBuffer single(std::size_t(n) * element);
                    Tensor one_out(single.data(), dtype, {n, 1});
                    ops::linear(one_x, weight.view(), one_out, ops::LinearPolicy::A16Only,
                                workspace, nullptr);
                    cuda_synchronize();
                    const auto one = from_device<std::uint8_t>(single.data(), single.bytes());
                    const auto* begin = all.data() + std::size_t(column) * one.size();
                    if (!std::equal(one.begin(), one.end(), begin)) {
                        std::cerr << "BF16 GEMV [" << n << "," << k << "] T=" << tokens
                                  << (fp32 ? " fp32" : "") << " column " << column
                                  << " differs from its one-token call\n";
                        ++failures;
                    }
                }
            }
        }
    }
    return failures;
}

// linear_together writes into every output the bytes of that output's own linear call: the
// GEMV-form BF16 problems in shared launches (six of them at K=2560: two launches), a registered
// shape, an FP32 result and the widths past the GEMV form, eager and in a
// captured graph.
int run_linear_together() {
    struct Problem {
        std::int32_t rows = 0;
        bool fp32         = false;
    };
    struct Case {
        std::int32_t k = 0;
        std::vector<Problem> problems;
    };
    const std::vector<Case> cases = {
        // Flash-Next's Gated DeltaNet a and b and its indexer, odd row counts, an FP32 result.
        {2560, {{32}, {32}, {640}, {50}, {32, true}, {7}, {33}}},
        // A registered shape beside two that take the GEMV form.
        {5120, {{256}, {48}, {32}}},
    };
    DeviceContext context;
    int failures       = 0;
    std::uint32_t seed = 431U;
    for (const Case& c : cases) {
        std::vector<std::unique_ptr<DeviceWeight>> weights;
        std::vector<Weight> views;
        for (const Problem& problem : c.problems) {
            weights.push_back(
                std::make_unique<DeviceWeight>(make_patterned(problem.rows, c.k, seed++)));
            views.push_back(weights.back()->view());
        }
        for (const std::int32_t tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 33}) {
            const auto bits    = make_activation_bits(c.k, tokens);
            DeviceBuffer input = to_device(bits);
            Tensor x(input.p, DType::BF16, {c.k, tokens});
            std::size_t capacity = 256;
            for (const Problem& problem : c.problems) {
                capacity = std::max(capacity, ops::linear_workspace_capacity_bytes(
                                                  QType::BF16, problem.rows, c.k,
                                                  ops::LinearPolicy::A16Only, tokens, tokens));
            }
            DeviceArena scratch(capacity);
            std::vector<std::unique_ptr<GuardedDeviceBuffer>> own, together;
            std::vector<Tensor> own_out, together_out;
            std::vector<std::size_t> bytes;
            for (const Problem& problem : c.problems) {
                bytes.push_back(std::size_t(problem.rows) * std::size_t(tokens) *
                                (problem.fp32 ? sizeof(float) : sizeof(std::uint16_t)));
                const DType dtype = problem.fp32 ? DType::FP32 : DType::BF16;
                own.push_back(std::make_unique<GuardedDeviceBuffer>(bytes.back()));
                together.push_back(std::make_unique<GuardedDeviceBuffer>(bytes.back()));
                own.back()->fill(0xff);
                own_out.push_back(Tensor(own.back()->data(), dtype, {problem.rows, tokens}));
                together_out.push_back(
                    Tensor(together.back()->data(), dtype, {problem.rows, tokens}));
            }
            std::vector<ops::LinearInto> list;
            for (std::size_t i = 0; i < c.problems.size(); ++i) {
                ops::linear(x, views[i], own_out[i], ops::LinearPolicy::A16Only, scratch,
                            context.stream);
                list.push_back({.weight = &views[i],
                                .out    = &together_out[i],
                                .policy = ops::LinearPolicy::A16Only});
            }
            cuda_synchronize(context.stream);
            const std::string label =
                "BF16 linear_together K=" + std::to_string(c.k) + " T=" + std::to_string(tokens);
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
                } else {
                    ops::linear_together(x, list, scratch, context.stream);
                }
                cuda_synchronize(context.stream);
                if (scratch.used() != 0) {
                    std::cerr << label << ": workspace scope mismatch\n";
                    ++failures;
                }
                for (std::size_t i = 0; i < c.problems.size(); ++i) {
                    const std::string what = label + (replay ? " graph" : " eager") +
                                             " rows=" + std::to_string(c.problems[i].rows) +
                                             (c.problems[i].fp32 ? " fp32" : "");
                    failures += together[i]->verify_guards(what);
                    failures += own[i]->verify_guards(what + " own call");
                    if (from_device<std::uint8_t>(together[i]->data(), bytes[i]) !=
                        from_device<std::uint8_t>(own[i]->data(), bytes[i])) {
                        std::cerr << what << ": differs from its own linear call\n";
                        ++failures;
                    }
                }
            }
            if (from_device<std::uint16_t>(input, bits.size()) != bits) {
                std::cerr << label << ": modified input\n";
                ++failures;
            }
        }
        for (const auto& weight : weights) {
            failures += weight->verify_preserved("BF16 linear_together weight");
        }
    }
    return failures;
}

int run_partial_rows() {
    constexpr int k = 2048, pitch = 207, first = 3, second = 138;
    // One power of two per row makes the FP64 dot exactly representable in both result types.
    auto sparse = [](int rows, int phase) {
        HostWeight w{rows, k, std::vector<std::uint16_t>(std::size_t(rows) * k)};
        for (int r = 0; r < rows; ++r) {
            w.bits[std::size_t(r) * k + ((17 * r + phase) % k)] =
                f32_to_bf16((r + phase) % 2 ? 2.0F : -4.0F);
        }
        return w;
    };
    DeviceWeight left(sparse(128, 7)), right(sparse(64, 46));
    const Weight a = left.view(), b = right.view();
    DeviceContext context;
    int failures = 0;
    for (const int tokens : {1, 3, 8, 16, 17}) {
        const auto bits = make_activation_bits(k, tokens);
        const auto values = materialize(bits);
        DeviceBuffer input = to_device(bits);
        Tensor x(input.p, DType::BF16, {k, tokens});
        const auto capacity = [&](int n) {
            return ops::linear_workspace_capacity_bytes(QType::BF16, n, k,
                        ops::LinearPolicy::A16Only, tokens, tokens);
        };
        // The individual fallback may allocate a packed result before its own workspace.
        DeviceArena scratch(std::size_t(a.n) * tokens * sizeof(float) + 256 +
                            std::max(capacity(a.n), capacity(b.n)));
        const auto cells = std::size_t(pitch) * tokens;
        GuardedDeviceBuffer bf16(cells * 2), fp32(cells * 4);
        Tensor out16(bf16.data(), DType::BF16, {pitch, tokens});
        Tensor out32(fp32.data(), DType::FP32, {pitch, tokens});
        const ops::LinearInto products[] = {{&a, &out16, ops::LinearPolicy::A16Only, first},
                                            {&a, &out32, ops::LinearPolicy::A16Only, first},
                                            {&b, &out16, ops::LinearPolicy::A16Only, second},
                                            {&b, &out32, ops::LinearPolicy::A16Only, second}};
        std::vector<std::uint16_t> expected16(cells, 0xa5a5);
        std::vector<std::uint32_t> expected32(cells, 0xa5a5a5a5U);
        for (int t = 0; t < tokens; ++t) {
            const auto column = std::span(values).subspan(std::size_t(t) * k, k);
            for (const auto* weight : {&left.host, &right.host}) {
                const int start = weight == &left.host ? first : second;
                for (int r = 0; r < weight->n; ++r) {
                    const auto index = std::size_t(t) * pitch + start + r;
                    const float dot = static_cast<float>(dot_fp64(*weight, r, column));
                    expected16[index] = f32_to_bf16(dot);
                    expected32[index] = std::bit_cast<std::uint32_t>(dot);
                }
            }
        }
        const auto run = [&] { ops::linear_together(x, products, scratch, context.stream); };
        for (const bool replay : {false, true}) {
            bf16.fill(0xa5);
            fp32.fill(0xa5);
            if (replay) {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable graph;
                definition.capture(context.stream, run);
                graph.instantiate(definition);
                graph.launch(context.stream);
            } else {
                run();
            }
            cuda_synchronize(context.stream);
            failures += bf16.verify_guards("BF16 partial rows");
            failures += fp32.verify_guards("FP32 partial rows");
            if (from_device<std::uint16_t>(bf16.data(), cells) != expected16 ||
                from_device<std::uint32_t>(fp32.data(), cells) != expected32) {
                std::cerr << "Partial rows differ from FP64 or changed a gap at T=" << tokens
                          << " graph=" << replay << '\n';
                ++failures;
            }
        }
        if (tokens == 3) {
            auto reject = [&](Tensor shape, int row) {
                const ops::LinearInto invalid{&a, &shape, ops::LinearPolicy::A16Only, row};
                try {
                    ops::linear_together(x, {&invalid, 1}, scratch, context.stream);
                } catch (const std::invalid_argument&) {
                    return;
                }
                std::cerr << "Partial rows accepted an invalid output\n";
                ++failures;
            };
            reject(Tensor(out16.data, out16.dtype, {pitch, 2}), first);
            GuardedDeviceBuffer extra_plane(out16.bytes() * 2);
            reject(Tensor(extra_plane.data(), out16.dtype, {pitch, tokens, 2}), first);
            reject(out16, -1);
            reject(out16, pitch - a.n + 1);
        }
    }
    return failures;
}

int run_bf16_linear() {
    int failures = 0;
    {
        // The process's first cuBLAS product inside a stream capture (it creates the handle
        // there): a DSpine drafter's bridge read over eight rows of sixteen block columns. Runs
        // before every other case, which would create the handle eagerly.
        DeviceWeight bridge_read(make_patterned(1024, 5120, 427U));
        failures += run_bf16_linear_case(bridge_read, 128, true, false, false);
    }
    DeviceWeight attention_weight(make_patterned(14336, 5120, 401U));
    DeviceWeight output_weight(make_patterned(5120, 6144, 409U));
    for (DeviceWeight* weight : {&attention_weight, &output_weight}) {
        for (int tokens = 1; tokens <= 33; ++tokens) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens :
             {63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024, 1536}) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens : {3, 7, 13, 19, 23, 25, 29, 33, 64, 65, 97, 129, 193}) {
            failures += run_bf16_linear_case(*weight, tokens, true);
        }
    }
    failures += run_selector_linear();
    failures += run_general_bf16_linear();
    {
        DeviceWeight vision(make_patterned(1152, 768, 422U));
        const ops::DeviceRouteForce force("bf16_projection/bf16/1152x768/1152", "lt");
        failures += run_bf16_linear_case(vision, 64);
    }
    {
        DeviceWeight indexer(make_patterned(640, 2560, 426U));
        const ops::DeviceRouteForce force("bf16_projection/fp32/640x2560/640", "lt");
        failures += run_bf16_linear_case(indexer, 129, false, true);
    }
    failures += run_gemv_column_identity();
    failures += run_linear_together();
    failures += run_partial_rows();
    return failures;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = run_bf16_linear();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " BF16_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "BF16_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
