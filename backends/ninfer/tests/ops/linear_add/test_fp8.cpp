#include "core/qtype.h"
#include "core/weight.h"
#include "ninfer/ops/linear_add.h"
#include "core/device_launch.h"

#include "ops/linear/sm70/sm70_project.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

// The A8 workspace contracts describe the parts that run FP8 A8 (its TMA split-K partials are
// sized there); a build without the 120a block-scaled and the sm_89 plain-E4M3 code never admits
// A8 and does not carry those schedules.
#if defined(NINFER_SM8X_COMPAT) && !defined(NINFER_SM120_FP8) && !defined(NINFER_SM89_FP8)
constexpr bool kA8Executable = false;
#else
constexpr bool kA8Executable = true;
#endif

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;
constexpr ReductionCriterion kA16Tolerance{
    kBf16UnitRoundoff,
    kBf16UnitRoundoff,
    2.0 * kBf16UnitRoundoff,
};
constexpr ReductionCriterion kA8Tolerance{0.04, kBf16UnitRoundoff, 0.06};

struct Invocation {
    std::int32_t tokens;
    ops::LinearPolicy policy;
};

std::vector<std::int32_t> sampled_indices(std::int32_t extent) {
    std::vector<std::int32_t> result;
    constexpr std::int32_t kSamples = 32;
    for (std::int32_t sample = 0; sample < kSamples; ++sample) {
        const std::int32_t index = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(extent - 1) * sample) / (kSamples - 1));
        if (index >= 0 && index < extent &&
            std::find(result.begin(), result.end(), index) == result.end()) {
            result.push_back(index);
        }
    }
    return result;
}

std::vector<std::uint16_t> make_activation(std::int32_t rows, std::int32_t tokens,
                                           std::uint32_t seed) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(rows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < rows; ++row) {
            std::uint32_t value = seed ^ (static_cast<std::uint32_t>(row) * 0x9e3779b9U) ^
                                  (static_cast<std::uint32_t>(token) * 0x85ebca6bU);
            value ^= value >> 16;
            value *= 0x7feb352dU;
            value ^= value >> 15;
            const float represented =
                static_cast<float>(static_cast<int>(value & 0xffU) - 128) * (1.0F / 256.0F);
            result[static_cast<std::size_t>(token) * rows + row] = f32_to_bf16(represented);
        }
    }
    return result;
}

std::vector<std::uint16_t> make_residual(std::int32_t rows, std::int32_t tokens,
                                         std::uint32_t seed) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(rows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::uint32_t coordinate = static_cast<std::uint32_t>(row) * 23U +
                                             static_cast<std::uint32_t>(token) * 41U + seed * 7U;
            const float represented =
                static_cast<float>(static_cast<int>(coordinate & 0xffU) - 128) * (1.0F / 128.0F);
            result[static_cast<std::size_t>(token) * rows + row] = f32_to_bf16(represented);
        }
    }
    return result;
}

int verify_preserved(const GuardedDeviceBuffer& device, std::span<const std::uint8_t> expected,
                     std::string_view label) {
    std::vector<std::uint8_t> actual(expected.size());
    device.copy_to_host(actual.data(), actual.size());
    if (std::equal(actual.begin(), actual.end(), expected.begin(), expected.end())) { return 0; }
    std::cerr << label << ": payload was modified\n";
    return 1;
}

// `cancellation` runs the A8 routes up to 128 columns on inputs whose product the residual almost
// exactly cancels: unit weight codes keep the Tensor Core dot exact, zero/one activations have no
// A8 representation error, and the residual is minus the exact product, so the final BF16 store
// exposes whether a column's scaled update was contracted into one FMA or rounded as MUL+ADD.
int run_shape(std::int32_t n, std::int32_t k, std::int32_t first_a8, std::uint32_t seed,
              bool wide_only, bool cancellation = false) {
    std::vector<Invocation> invocations{
        Invocation{1, ops::LinearPolicy::A16Only},
        Invocation{2, ops::LinearPolicy::A16Only},
        Invocation{first_a8 - 1, ops::LinearPolicy::AllowA8},
        Invocation{first_a8, ops::LinearPolicy::AllowA8},
        Invocation{48, ops::LinearPolicy::AllowA8},
        Invocation{65, ops::LinearPolicy::AllowA8},
        Invocation{1024, ops::LinearPolicy::AllowA8},
        Invocation{8, ops::LinearPolicy::AllowA8},
        Invocation{16, ops::LinearPolicy::AllowA8},
        Invocation{32, ops::LinearPolicy::AllowA8},
        Invocation{64, ops::LinearPolicy::AllowA8},
        Invocation{96, ops::LinearPolicy::AllowA8},
        Invocation{128, ops::LinearPolicy::AllowA8},
        Invocation{129, ops::LinearPolicy::AllowA8},
    };
    if (wide_only) { invocations.clear(); }
    for (int columns = wide_only ? 33 : 2; columns <= (wide_only ? 64 : 32); ++columns) {
        invocations.push_back({columns, ops::LinearPolicy::A16Only});
    }
    if (!wide_only && !cancellation) {
        for (int columns : {63, 64, 65, 127, 128, 129, 1024})
            invocations.push_back({columns, ops::LinearPolicy::A16Only});
        // Upstream's TMA split-K boundaries for the A8 routes.
        for (int columns : {17, 18, 191, 192, 193, 255, 256, 257, 383, 384, 385, 511, 512, 513,
                            767, 768, 769, 1023, 1025})
            invocations.push_back({columns, ops::LinearPolicy::AllowA8});
    }
    if (cancellation) {
        std::erase_if(invocations, [&](Invocation invocation) {
            return invocation.policy != ops::LinearPolicy::AllowA8 ||
                   invocation.tokens < first_a8 || invocation.tokens > 128;
        });
    }
    const std::int32_t kMaximumTokens = wide_only ? 64 : cancellation ? 128 : 1025;
    quantized_weight::PackedWeight host_weight =
        quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, n, k, seed);
    if (cancellation) {
        for (std::size_t i = 0; i < host_weight.code_plane_bytes; ++i) {
            host_weight.payload[i] = (host_weight.payload[i] & 0x80U) | 0x38U;
        }
        for (int row = 0; row < n; ++row) {
            const auto scale =
                f32_to_bf16(0.005F * (1.0F + static_cast<float>(row % 127) / 128.0F));
            quantized_weight::detail::store_u16_le(
                host_weight.payload,
                host_weight.scale_plane_offset + static_cast<std::size_t>(row) * 2, scale);
        }
    }
    const std::vector<std::int32_t> rows = sampled_indices(n);
    const std::vector<float> materialized_weight =
        quantized_weight::materialize_rows_fp32(host_weight, rows);
    std::vector<std::uint16_t> activation       = make_activation(k, kMaximumTokens, seed + 1U);
    std::vector<std::uint16_t> initial_residual = make_residual(n, kMaximumTokens, seed + 2U);
    if (cancellation) {
        for (auto& value : activation) {
            value = value & 0x8000U ? f32_to_bf16(0) : f32_to_bf16(1);
        }
        for (std::size_t sampled_row = 0; sampled_row < rows.size(); ++sampled_row) {
            for (int token = 0; token < kMaximumTokens; ++token) {
                double sum = 0;
                for (int column = 0; column < k; ++column) {
                    sum += static_cast<double>(materialized_weight[sampled_row * k + column]) *
                           bf16_to_f32(activation[static_cast<std::size_t>(token) * k + column]);
                }
                initial_residual[static_cast<std::size_t>(token) * n + rows[sampled_row]] =
                    f32_to_bf16(static_cast<float>(-sum));
            }
        }
    }

    GuardedDeviceBuffer device_activation(activation.size() * sizeof(std::uint16_t));
    device_activation.copy_from_host(activation.data(), device_activation.bytes());
    GuardedDeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), host_weight.payload.size());
    const Weight weight = host_weight.device_weight(device_weight.data());

    int failures = 0;
    for (const Invocation invocation : invocations) {
        const std::size_t output_words = static_cast<std::size_t>(n) * invocation.tokens;
        GuardedDeviceBuffer output(output_words * sizeof(std::uint16_t));
        output.copy_from_host(initial_residual.data(), output.bytes());
        Tensor x(device_activation.data(), DType::BF16, {k, invocation.tokens});
        Tensor residual(output.data(), DType::BF16, {n, invocation.tokens});
        const std::size_t capacity = ops::linear_add_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, n, k, invocation.policy, invocation.tokens,
            invocation.tokens);
        GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
        WorkspaceArena workspace(DeviceSpan{scratch.data(), std::max<std::size_t>(capacity, 256)});
        const bool replay_changed_input =
            !cancellation &&
            (invocation.tokens == 4 || invocation.tokens == 128 ||
             ((invocation.tokens == 32 || invocation.tokens == 64) &&
              invocation.policy == ops::LinearPolicy::A16Only) ||
             (invocation.policy == ops::LinearPolicy::AllowA8 &&
              (invocation.tokens == 193 || invocation.tokens == 257 || invocation.tokens == 512 ||
               invocation.tokens == 513 || invocation.tokens == 1025)));
        try {
            ops::linear_add(x, weight, residual, invocation.policy, workspace, nullptr);
            cuda_check(cudaDeviceSynchronize(), "synchronize FP8 linear_add");
        } catch (const std::exception& error) {
            if (!unsupported_arch_refusal(error)) { throw; }
            std::cout << "SKIP FP8 linear_add T=" << invocation.tokens << ": "
                      << error.what() << "\n";
            continue;
        }

        if (replay_changed_input) {
            cudaStream_t stream;
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            ops::linear_add(x, weight, residual, invocation.policy, workspace, stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            auto negative_activation = activation;
            for (auto& value : negative_activation) value ^= 0x8000;
            for (int replay = 0; replay < 2; ++replay) {
                const auto& input = replay ? negative_activation : activation;
                CUDA_CHECK(cudaMemcpyAsync(device_activation.data(), input.data(),
                                           device_activation.bytes(), cudaMemcpyHostToDevice,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(output.data(), initial_residual.data(), output.bytes(),
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(executable, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            CUDA_CHECK(cudaGraphExecDestroy(executable));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(stream));
            device_activation.copy_from_host(activation.data(), device_activation.bytes());
        }

        const bool a8 =
            invocation.policy == ops::LinearPolicy::AllowA8 && invocation.tokens >= first_a8;
        const std::string label = "FP8 linear_add [" + std::to_string(n) + "," + std::to_string(k) +
                                  "] " + (a8 ? "A8" : "A16") +
                                  " T=" + std::to_string(invocation.tokens);
        if (workspace.used() != 0 || workspace.peak_used() != capacity) {
            std::cerr << label << ": workspace query/execution high-water mismatch\n";
            ++failures;
        }
        failures += output.verify_guards(label);
        failures += scratch.verify_guards(label);

        std::vector<std::uint16_t> actual_bits(output_words);
        output.copy_to_host(actual_bits.data(), output.bytes());
        const std::vector<std::int32_t> tokens = sampled_indices(invocation.tokens);
        std::vector<double> actual;
        std::vector<double> expected;
        actual.reserve(rows.size() * tokens.size());
        expected.reserve(rows.size() * tokens.size());
        for (std::size_t sampled_row = 0; sampled_row < rows.size(); ++sampled_row) {
            const std::int32_t row = rows[sampled_row];
            const float* weight_row =
                materialized_weight.data() + sampled_row * static_cast<std::size_t>(k);
            for (const std::int32_t token : tokens) {
                double sum = 0.0;
                const std::uint16_t* activation_row =
                    activation.data() + static_cast<std::size_t>(token) * k;
                for (std::int32_t column = 0; column < k; ++column) {
                    sum += static_cast<double>(weight_row[column]) *
                           static_cast<double>(bf16_to_f32(activation_row[column]));
                }
                const std::size_t index = static_cast<std::size_t>(token) * n + row;
                actual.push_back(static_cast<double>(bf16_to_f32(actual_bits[index])));
                expected.push_back((replay_changed_input ? -sum : sum) +
                                   static_cast<double>(bf16_to_f32(initial_residual[index])));
            }
        }
        failures += verify_reduction(label, actual, expected, a8 ? kA8Tolerance : kA16Tolerance);
        if (a8 && cancellation && invocation.tokens == 64) {
            // A column's residual update must not depend on whether its launch is predicated: the
            // same 63 columns run as a partial launch (T = 63) must store exactly what the full
            // launch stored.
            output.copy_from_host(initial_residual.data(), output.bytes());
            Tensor partial_input  = x.slice(1, 0, 63);
            Tensor partial_output = residual.slice(1, 0, 63);
            ops::linear_add(partial_input, weight, partial_output, invocation.policy, workspace,
                            nullptr);
            cuda_check(cudaDeviceSynchronize(), "synchronize FP8 partial-launch residual update");
            std::vector<std::uint16_t> partial(output_words);
            output.copy_to_host(partial.data(), output.bytes());
            if (!std::equal(partial.begin(), partial.begin() + static_cast<std::ptrdiff_t>(n) * 63,
                            actual_bits.begin())) {
                std::cerr << label << ": a partial launch stored different residual columns\n";
                ++failures;
            }
            failures += output.verify_guards(label + " partial launch");
        }
    }

    failures += device_activation.verify_guards("FP8 linear_add activation");
    failures += device_weight.verify_guards("FP8 linear_add weight");
    failures += verify_preserved(
        device_activation,
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(activation.data()),
                                      activation.size() * sizeof(std::uint16_t)),
        "FP8 linear_add activation");
    failures += verify_preserved(device_weight, host_weight.payload, "FP8 linear_add weight");

    const std::size_t a16_interval = ops::linear_add_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, n, k, ops::LinearPolicy::A16Only, 1, 2048);
    const std::size_t pre_boundary = ops::linear_add_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, n, k, ops::LinearPolicy::AllowA8, 1, first_a8 - 1);
    const std::size_t hot_interval = ops::linear_add_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, n, k, ops::LinearPolicy::AllowA8, 1, 48);
    const std::size_t exact_48 = ops::linear_add_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, n, k, ops::LinearPolicy::AllowA8, 48, 48);
    const std::size_t through_1024 = ops::linear_add_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, n, k, ops::LinearPolicy::AllowA8, 1, 1024);
    const std::size_t exact_1024 = ops::linear_add_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, n, k, ops::LinearPolicy::AllowA8, 1024, 1024);
    // A card whose FP16 routes take FP8 holds their workspace too (ops/linear/sm70).
    if (kA8Executable &&
        ops::detail::sm70::band(QType::FP8_E4M3FN_ROW_BF16, ops::detail::sm70::Product::Add)
                .first <= 0 &&
        (a16_interval != 0 || pre_boundary != 0 || hot_interval != exact_48 ||
         through_1024 != exact_1024 || exact_1024 <= exact_48)) {
        std::cerr << "FP8 linear_add [" << n << ',' << k
                  << "]: workspace interval contract mismatch\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    const bool wide_only = argc == 2 && std::string_view(argv[1]) == "--wide-only";
    if (argc != 1 && !wide_only) {
        std::cerr << "usage: " << argv[0] << " [--wide-only]\n";
        return 2;
    }
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_shape(5120, 6144, 17, 861U, wide_only);
    failures += run_shape(5120, 17408, 20, 863U, wide_only);
    if (!wide_only) {
        failures += run_shape(5120, 6144, 17, 877U, false, true);
        failures += run_shape(5120, 17408, 20, 881U, false, true);
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " FP8 linear_add\n";
    return failures == 0 ? 0 : 1;
}
