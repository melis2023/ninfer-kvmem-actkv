#include "core/device_launch.h"
#include "core/device.h"
#include "core/decode_graph.h"
#include "largest_error.h"
#include "ninfer/ops/rope.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr float kTextTheta   = 1.0e7F;
constexpr float kVisionTheta = 10'000.0F;

// Either member of a rotated pair can approach zero through cancellation. The scale-invariant
// RoPE BF16 profile therefore bounds each output by the FP64 norm of its public input pair rather
// than by the cancelled output value.
constexpr double kRopePointwisePairRtol = 6.9e-3;
constexpr double kRopeFp32Roundoff      = 8 * std::numeric_limits<float>::epsilon();

struct Geometry {
    const char* label;
    int head_dim;
    int rotary_dim;
    int axes;
    int tokens;
    float theta;
    // Above one: YaRN over a native window of native_context positions.
    float yarn_factor  = 1.0F;
    int native_context = 0;
    // Above one: linear position interpolation past interpolation_threshold.
    float interpolation_factor  = 1.0F;
    int interpolation_threshold = 0;
    // The oracle turns by the FP32 frequencies the kernels store rather than by theta's powers:
    // past the native window their difference times the position exceeds the BF16 profile.
    bool stored_frequency = false;

    [[nodiscard]] ops::RopeYarn yarn() const {
        return {yarn_factor, static_cast<std::uint32_t>(native_context), interpolation_factor,
                static_cast<std::uint32_t>(interpolation_threshold)};
    }

    [[nodiscard]] double rotated_position(int position) const {
        if (!(interpolation_factor > 1.0F) || position <= interpolation_threshold) {
            return position;
        }
        return interpolation_threshold +
               static_cast<double>(position - interpolation_threshold) / interpolation_factor;
    }
};

// Hugging Face's `yarn` inverse frequency with beta_fast=32 and beta_slow=1: the correction range
// is where a wavelength fits between 32 times and once into the native window, rounded outward, and
// the interpolated frequency theta^(-2i/R)/s blends in linearly across it by pair index.
double yarn_frequency(const Geometry& geometry, int pair, double frequency) {
    if (!(geometry.yarn_factor > 1.0F)) { return frequency; }
    constexpr double kPi  = 3.14159265358979323846;
    const double dim      = geometry.rotary_dim;
    const auto correction = [&](double rotations) {
        return dim *
               std::log(static_cast<double>(geometry.native_context) / (rotations * 2.0 * kPi)) /
               (2.0 * std::log(static_cast<double>(geometry.theta)));
    };
    const double lo = std::max(std::floor(correction(32.0)), 0.0);
    double hi       = std::min(std::ceil(correction(1.0)), dim - 1.0);
    if (hi == lo) { hi += 0.001; }
    const double ramp = std::clamp((pair - lo) / (hi - lo), 0.0, 1.0);
    return frequency / geometry.yarn_factor * ramp + frequency * (1.0 - ramp);
}

double yarn_attention_factor(const Geometry& geometry) {
    return geometry.yarn_factor > 1.0F
               ? 0.1 * std::log(static_cast<double>(geometry.yarn_factor)) + 1.0
               : 1.0;
}

// rope_yarn_frequencies over a schedule theta^(-2i/dim) of `pairs` rotated pairs against the
// oracle above with that dim: Qwen's quarter-head rotation (64 dims, 32 pairs), Gemma 4's
// proportional RoPE (the 512-wide head, its first 64 pairs) and the unscaled factor of one.
int run_frequency_case(const char* label, int dim, int pairs, float theta, float factor,
                       int native) {
    const Geometry geometry{label, dim, dim, 1, 1, theta, factor, native};
    const ops::RopeYarnFrequencies got =
        ops::rope_yarn_frequencies(dim, pairs, theta, geometry.yarn());
    int failures = 0;
    if (got.pairs != pairs) {
        std::cerr << "FAIL " << label << ": pairs " << got.pairs << " != " << pairs << '\n';
        ++failures;
    }
    for (int pair = 0; pair < pairs; ++pair) {
        const double plain     = std::pow(static_cast<double>(theta), -2.0 * pair / dim);
        const double expected  = yarn_frequency(geometry, pair, plain);
        const double tolerance = 2e-7 * expected;
        if (!(std::fabs(static_cast<double>(got.inverse_frequency[pair]) - expected) <=
              tolerance)) {
            std::cerr << "FAIL " << label << ": pair " << pair << " frequency "
                      << got.inverse_frequency[pair] << " != " << expected << '\n';
            ++failures;
        }
    }
    for (int pair = pairs; pair < 128; ++pair) {
        if (got.inverse_frequency[pair] != 0.0F) {
            std::cerr << "FAIL " << label << ": pair " << pair << " past the schedule is set\n";
            ++failures;
            break;
        }
    }
    const double attention = yarn_attention_factor(geometry);
    if (std::fabs(static_cast<double>(got.attention_factor) - attention) > 1e-6) {
        std::cerr << "FAIL " << label << ": attention factor " << got.attention_factor
                  << " != " << attention << '\n';
        ++failures;
    }
    return failures;
}

int run_frequency_refusals() {
    int failures = 0;
    const auto refused = [&](const char* label, auto&& call) {
        try {
            call();
            std::cerr << "FAIL rope_yarn_frequencies accepts " << label << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
    };
    const ops::RopeYarn yarn{2.0F, 262'144};
    refused("more pairs than dim/2", [&] { (void)ops::rope_yarn_frequencies(64, 33, 1e7F, yarn); });
    refused("an odd dim", [&] { (void)ops::rope_yarn_frequencies(65, 32, 1e7F, yarn); });
    refused("past 128 pairs", [&] { (void)ops::rope_yarn_frequencies(512, 129, 1e6F, yarn); });
    refused("a factor below one", [&] {
        (void)ops::rope_yarn_frequencies(64, 32, 1e7F, ops::RopeYarn{0.5F, 262'144});
    });
    refused("no native window", [&] {
        (void)ops::rope_yarn_frequencies(64, 32, 1e7F, ops::RopeYarn{2.0F, 0});
    });
    refused("position interpolation", [&] {
        (void)ops::rope_yarn_frequencies(64, 32, 1e7F, ops::RopeYarn{1.0F, 262'144, 2.0F, 4096});
    });
    return failures;
}

std::size_t dense_elements(int head_dim, int heads, int tokens) {
    return static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(heads) *
           static_cast<std::size_t>(tokens);
}

std::size_t dense_index(int head_dim, int heads, int token, int head, int dim) {
    return (static_cast<std::size_t>(token) * static_cast<std::size_t>(heads) +
            static_cast<std::size_t>(head)) *
               static_cast<std::size_t>(head_dim) +
           static_cast<std::size_t>(dim);
}

std::vector<float> make_bf16_input(std::size_t elements, std::uint32_t seed) {
    std::vector<float> input(elements);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-4.0F, 4.0F);
    for (float& value : input) { value = bf16_to_f32(f32_to_bf16(distribution(generator))); }
    return input;
}

std::vector<std::uint16_t> to_bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(),
                   [](float value) { return f32_to_bf16(value); });
    return bits;
}

std::vector<int> make_positions(int axes, int tokens, int first_position) {
    std::vector<int> positions(static_cast<std::size_t>(axes) * tokens);
    for (int axis = 0; axis < axes; ++axis) {
        for (int token = 0; token < tokens; ++token) {
            const int step = 2 * axis + 1;
            positions[static_cast<std::size_t>(axis) * tokens + token] =
                first_position + 97 * axis + step * token;
        }
    }
    return positions;
}

// This is the sole RoPE oracle. It consumes the exact logical floating values represented by the
// public input and evaluates the documented split-half rotation naively in FP64. It does not
// reproduce output storage rounding, production staging, coefficient tables, range reduction,
// kernel split, or reduction order.
std::vector<double> rope_oracle(const std::vector<float>& input, const std::vector<int>& positions,
                                const Geometry& geometry, int heads) {
    std::vector<double> output(input.begin(), input.end());
    const int half = geometry.rotary_dim / 2;
    for (int token = 0; token < geometry.tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int pair = 0; pair < half; ++pair) {
                int axis        = 0;
                double exponent = 0.0;
                if (geometry.axes == 2) {
                    const int axis_pairs = geometry.rotary_dim / 4;
                    axis                 = pair / axis_pairs;
                    exponent = -2.0 * static_cast<double>(pair % axis_pairs) / (2.0 * axis_pairs);
                } else {
                    axis     = geometry.axes == 3 ? pair % 3 : 0;
                    exponent = -2.0 * static_cast<double>(pair) / geometry.rotary_dim;
                }
                double frequency = yarn_frequency(
                    geometry, pair, std::pow(static_cast<double>(geometry.theta), exponent));
                if (geometry.stored_frequency) { frequency = static_cast<float>(frequency); }
                const double phase =
                    geometry.rotated_position(
                        positions[static_cast<std::size_t>(axis) * geometry.tokens + token]) *
                    frequency;
                const double cosine  = std::cos(phase) * yarn_attention_factor(geometry);
                const double sine    = std::sin(phase) * yarn_attention_factor(geometry);
                const std::size_t lo = dense_index(geometry.head_dim, heads, token, head, pair);
                const std::size_t hi =
                    dense_index(geometry.head_dim, heads, token, head, pair + half);
                const double first  = static_cast<double>(input[lo]);
                const double second = static_cast<double>(input[hi]);
                output[lo]          = first * cosine - second * sine;
                output[hi]          = second * cosine + first * sine;
            }
        }
    }
    return output;
}

std::vector<std::uint16_t> make_strided_storage(const std::vector<std::uint16_t>& dense,
                                                int dense_token_elements, int token_stride,
                                                int tokens, std::uint16_t padding) {
    std::vector<std::uint16_t> storage(static_cast<std::size_t>(token_stride) * tokens, padding);
    for (int token = 0; token < tokens; ++token) {
        std::copy_n(dense.data() + static_cast<std::size_t>(token) * dense_token_elements,
                    dense_token_elements,
                    storage.data() + static_cast<std::size_t>(token) * token_stride);
    }
    return storage;
}

std::vector<double> gather_dense(const std::vector<std::uint16_t>& storage,
                                 int dense_token_elements, int token_stride, int tokens) {
    std::vector<double> dense(static_cast<std::size_t>(dense_token_elements) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int element = 0; element < dense_token_elements; ++element) {
            dense[static_cast<std::size_t>(token) * dense_token_elements + element] =
                static_cast<double>(
                    bf16_to_f32(storage[static_cast<std::size_t>(token) * token_stride + element]));
        }
    }
    return dense;
}

int verify_rope_profile(const std::string& label, const std::vector<double>& got,
                        const std::vector<double>& expected, const std::vector<float>& input,
                        const Geometry& geometry, int heads) {
    if (got.size() != expected.size() || got.size() != input.size()) {
        std::cerr << label << ": profile input size mismatch\n";
        return 1;
    }

    double case_max_abs            = 0.0;
    double case_required_pair_rtol = 0.0;
    int violations                 = 0;
    const int half                 = geometry.rotary_dim / 2;
    for (int token = 0; token < geometry.tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int dim = 0; dim < geometry.rotary_dim; ++dim) {
                const int pair          = dim < half ? dim : dim - half;
                const std::size_t index = dense_index(geometry.head_dim, heads, token, head, dim);
                const std::size_t lo    = dense_index(geometry.head_dim, heads, token, head, pair);
                const std::size_t hi =
                    dense_index(geometry.head_dim, heads, token, head, pair + half);
                if (!std::isfinite(got[index]) || !std::isfinite(expected[index])) {
                    std::cerr << label << ": non-finite output at index=" << index << '\n';
                    return 1;
                }
                const double abs_error = std::abs(got[index] - expected[index]);
                const double pair_norm =
                    std::hypot(static_cast<double>(input[lo]), static_cast<double>(input[hi]));
                const double required_pair_rtol =
                    pair_norm == 0.0
                        ? (abs_error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                        : abs_error / pair_norm;
                if (required_pair_rtol > case_required_pair_rtol) {
                    case_required_pair_rtol = required_pair_rtol;
                }
                ninfer::test::keep_largest(case_max_abs, abs_error);
                if (abs_error > kRopePointwisePairRtol * pair_norm) {
                    ++violations;
                    if (violations == 1) {
                        std::cerr << label << ": pointwise BF16 profile mismatch at index=" << index
                                  << " abs_error=" << abs_error << " pair_norm=" << pair_norm
                                  << '\n';
                    }
                }
            }
        }
    }

    report_scaled_pointwise_stats(
        label, static_cast<std::int64_t>(geometry.tokens) * heads * geometry.rotary_dim,
        case_max_abs, case_required_pair_rtol, kRopePointwisePairRtol);
    if (violations != 0) {
        std::cerr << label << ": " << violations << " values exceed the unified RoPE profile\n";
        return 1;
    }
    return 0;
}

int verify_passthrough(const std::string& label, const std::vector<std::uint16_t>& got_storage,
                       const std::vector<std::uint16_t>& before_dense, int head_dim, int heads,
                       int tokens, int rotary_dim, int token_stride) {
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int dim = rotary_dim; dim < head_dim; ++dim) {
                const std::size_t dense  = dense_index(head_dim, heads, token, head, dim);
                const std::size_t stored = static_cast<std::size_t>(token) * token_stride +
                                           static_cast<std::size_t>(head) * head_dim + dim;
                if (got_storage[stored] != before_dense[dense]) {
                    std::cerr << label << ": non-rotary dimension changed at token=" << token
                              << " head=" << head << " dim=" << dim << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}

int verify_padding(const std::string& label, const std::vector<std::uint16_t>& storage,
                   int dense_token_elements, int token_stride, int tokens, std::uint16_t padding) {
    for (int token = 0; token < tokens; ++token) {
        for (int element = dense_token_elements; element < token_stride; ++element) {
            if (storage[static_cast<std::size_t>(token) * token_stride + element] != padding) {
                std::cerr << label << ": token padding changed at token=" << token
                          << " element=" << element << '\n';
                return 1;
            }
        }
    }
    return 0;
}

int run_pair_case(const Geometry& geometry, int q_heads, int k_heads, int first_position,
                  int q_padding = 0, int k_padding = 0, int lane_width = 0, bool graph = false) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int q_dense_per_token      = geometry.head_dim * q_heads;
    const int k_dense_per_token      = geometry.head_dim * k_heads;
    const int q_stride               = q_dense_per_token + q_padding;
    const int k_stride               = k_dense_per_token + k_padding;

    const auto q =
        make_bf16_input(dense_elements(geometry.head_dim, q_heads, geometry.tokens), 0x1001U);
    const auto k =
        make_bf16_input(dense_elements(geometry.head_dim, k_heads, geometry.tokens), 0x2001U);
    const auto q_before = to_bf16_bits(q);
    const auto k_before = to_bf16_bits(k);
    const auto q_storage =
        make_strided_storage(q_before, q_dense_per_token, q_stride, geometry.tokens, kPadding);
    const auto k_storage =
        make_strided_storage(k_before, k_dense_per_token, k_stride, geometry.tokens, kPadding);
    auto positions = make_positions(geometry.axes, geometry.tokens, first_position);
    if (lane_width != 0) {
        for (int axis = 0; axis < geometry.axes; ++axis)
            for (int t = 0; t < geometry.tokens; ++t)
                positions[axis * geometry.tokens + t] = first_position +
                    1009 * (t / lane_width) + 97 * axis + (2 * axis + 1) * (t % lane_width);
    }
    const auto q_expected = rope_oracle(q, positions, geometry, q_heads);
    const auto k_expected = rope_oracle(k, positions, geometry, k_heads);

    GuardedDeviceBuffer q_device(q_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_device(k_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    q_device.copy_from_host(q_storage.data(), q_device.bytes());
    k_device.copy_from_host(k_storage.data(), k_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {geometry.tokens, geometry.axes});
    Tensor q_tensor(q_device.data(), DType::BF16, {geometry.head_dim, q_heads, geometry.tokens});
    Tensor k_tensor(k_device.data(), DType::BF16, {geometry.head_dim, k_heads, geometry.tokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(q_stride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(k_stride) * sizeof(std::uint16_t);

    ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, geometry.yarn(), q_tensor,
              k_tensor, nullptr);
    cuda_synchronize();

    if (graph) {
        cudaStream_t stream;
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, geometry.yarn(), q_tensor,
                  k_tensor, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay) {
            CUDA_CHECK(cudaMemcpyAsync(q_device.data(), q_storage.data(), q_device.bytes(),
                cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_device.data(), k_storage.data(), k_device.bytes(),
                cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    const auto q_got        = from_device<std::uint16_t>(q_device.data(), q_storage.size());
    const auto k_got        = from_device<std::uint16_t>(k_device.data(), k_storage.size());
    const std::string label = geometry.label;
    int failures            = 0;
    failures += verify_rope_profile(
        label + " q", gather_dense(q_got, q_dense_per_token, q_stride, geometry.tokens), q_expected,
        q, geometry, q_heads);
    failures += verify_rope_profile(
        label + " k", gather_dense(k_got, k_dense_per_token, k_stride, geometry.tokens), k_expected,
        k, geometry, k_heads);
    failures += verify_passthrough(label + " q", q_got, q_before, geometry.head_dim, q_heads,
                                   geometry.tokens, geometry.rotary_dim, q_stride);
    failures += verify_passthrough(label + " k", k_got, k_before, geometry.head_dim, k_heads,
                                   geometry.tokens, geometry.rotary_dim, k_stride);
    failures +=
        verify_padding(label + " q", q_got, q_dense_per_token, q_stride, geometry.tokens, kPadding);
    failures +=
        verify_padding(label + " k", k_got, k_dense_per_token, k_stride, geometry.tokens, kPadding);
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += q_device.verify_guards((label + " q guards").c_str());
    failures += k_device.verify_guards((label + " k guards").c_str());
    failures += position_device.verify_guards((label + " position guards").c_str());
    return failures;
}

int run_single_case(const Geometry& geometry, int heads, int first_position, int padding = 0) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int dense_per_token        = geometry.head_dim * heads;
    const int token_stride           = dense_per_token + padding;
    const auto input =
        make_bf16_input(dense_elements(geometry.head_dim, heads, geometry.tokens), 0x3001U);
    const auto before = to_bf16_bits(input);
    const auto storage =
        make_strided_storage(before, dense_per_token, token_stride, geometry.tokens, kPadding);
    const auto positions = make_positions(geometry.axes, geometry.tokens, first_position);
    const auto expected  = rope_oracle(input, positions, geometry, heads);

    GuardedDeviceBuffer device(storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    device.copy_from_host(storage.data(), device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {geometry.tokens, geometry.axes});
    Tensor tensor(device.data(), DType::BF16, {geometry.head_dim, heads, geometry.tokens});
    tensor.nb[2] = static_cast<std::int64_t>(token_stride) * sizeof(std::uint16_t);
    ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, geometry.yarn(), tensor,
              nullptr);
    cuda_synchronize();

    const auto got          = from_device<std::uint16_t>(device.data(), storage.size());
    const std::string label = std::string(geometry.label) + " single";
    int failures            = 0;
    failures += verify_rope_profile(
        label, gather_dense(got, dense_per_token, token_stride, geometry.tokens), expected, input,
        geometry, heads);
    failures += verify_passthrough(label, got, before, geometry.head_dim, heads, geometry.tokens,
                                   geometry.rotary_dim, token_stride);
    failures +=
        verify_padding(label, got, dense_per_token, token_stride, geometry.tokens, kPadding);
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += device.verify_guards((label + " guards").c_str());
    failures += position_device.verify_guards((label + " position guards").c_str());
    return failures;
}

// With stored_frequency the angle is exact, so only sin, cos and the products round.
int run_fp32_case(const Geometry& geometry, int heads, int first_position) {
    const int dense = geometry.head_dim * heads, stride = dense + 8;
    std::vector<float> input(dense_elements(geometry.head_dim, heads, geometry.tokens));
    fill_uniform(input, 0x3011U, -4.f, 4.f);
    input[geometry.rotary_dim] = -0.f;
    std::vector<float> storage(std::size_t(stride) * geometry.tokens, 123.125f);
    for (int t = 0; t < geometry.tokens; ++t)
        std::copy_n(input.data() + std::size_t(t) * dense, dense,
                    storage.data() + std::size_t(t) * stride);
    const auto positions = make_positions(geometry.axes, geometry.tokens, first_position);
    const auto expected  = rope_oracle(input, positions, geometry, heads);
    GuardedDeviceBuffer dx(storage.size() * sizeof(float)), dp(positions.size() * sizeof(int));
    dx.copy_from_host(storage.data(), dx.bytes());
    dp.copy_from_host(positions.data(), dp.bytes());
    const Tensor p(dp.data(), DType::I32, {geometry.tokens, geometry.axes});
    Tensor x(dx.data(), DType::FP32, {geometry.head_dim, heads, geometry.tokens});
    x.nb[2] = stride * sizeof(float);
    DeviceContext device;
    DecodeGraphDefinition definition;
    definition.capture(device.stream, [&] {
        ops::rope(p, geometry.rotary_dim, geometry.theta, geometry.yarn(), x, device.stream);
    });
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    graph.launch(device.stream);
    cuda_synchronize(device.stream);
    const auto got = from_device<float>(dx.data(), storage.size());
    int failures   = 0;
    for (int t = 0; t < geometry.tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < geometry.head_dim; ++d) {
                const auto at      = dense_index(geometry.head_dim, heads, t, h, d);
                const float actual = got[std::size_t(t) * stride + h * geometry.head_dim + d];
                if (d >= geometry.rotary_dim) {
                    if (std::bit_cast<std::uint32_t>(actual) !=
                        std::bit_cast<std::uint32_t>(input[at]))
                        ++failures;
                    continue;
                }
                const int pair         = d % (geometry.rotary_dim / 2);
                const auto lo          = dense_index(geometry.head_dim, heads, t, h, pair);
                const auto hi          = lo + geometry.rotary_dim / 2;
                const int axis         = geometry.axes == 3 ? pair % 3 : 0;
                const double frequency = yarn_frequency(
                    geometry, pair,
                    std::pow(double(geometry.theta), -2.0 * pair / geometry.rotary_dim));
                const double phase =
                    geometry.rotated_position(positions[axis * geometry.tokens + t]) * frequency;
                // Float frequency/phase rounding grows with absolute position; cancellation is
                // bounded by the input pair norm rather than by a near-zero rotated coordinate.
                const double bound =
                    kRopeFp32Roundoff * (geometry.stored_frequency ? 1 : 1 + std::abs(phase)) *
                    std::hypot(input[lo], input[hi]) * yarn_attention_factor(geometry);
                if (!std::isfinite(actual) || std::abs(actual - expected[at]) > bound) ++failures;
            }
        }
        for (int d = dense; d < stride; ++d)
            if (got[std::size_t(t) * stride + d] != 123.125f) ++failures;
    }
    failures += verify_exact("rope FP32 positions", from_device<int>(dp.data(), positions.size()),
                             positions);
    if (failures) std::cerr << geometry.label << " FP32 failures=" << failures << '\n';
    return failures + dx.verify_guards("rope FP32") + dp.verify_guards("rope FP32 positions");
}

int run_vision_packed_case(int head_dim, int heads) {
    constexpr int kTokens = 11;
    const int plane       = head_dim * heads;
    const int stride      = 3 * plane;
    const Geometry geometry{"vision packed qkv", head_dim, head_dim, 2, kTokens, kVisionTheta};

    const auto q      = make_bf16_input(dense_elements(head_dim, heads, kTokens), 0x4001U);
    const auto k      = make_bf16_input(dense_elements(head_dim, heads, kTokens), 0x4002U);
    const auto v      = make_bf16_input(dense_elements(head_dim, heads, kTokens), 0x4003U);
    const auto q_bits = to_bf16_bits(q);
    const auto k_bits = to_bf16_bits(k);
    const auto v_bits = to_bf16_bits(v);
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(stride) * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t dense_base  = static_cast<std::size_t>(token) * plane;
        const std::size_t packed_base = static_cast<std::size_t>(token) * stride;
        std::copy_n(q_bits.data() + dense_base, plane, packed.data() + packed_base);
        std::copy_n(k_bits.data() + dense_base, plane, packed.data() + packed_base + plane);
        std::copy_n(v_bits.data() + dense_base, plane, packed.data() + packed_base + 2 * plane);
    }
    std::vector<int> positions(2 * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        positions[token]           = token / 4;
        positions[kTokens + token] = token % 4;
    }
    const auto q_expected = rope_oracle(q, positions, geometry, heads);
    const auto k_expected = rope_oracle(k, positions, geometry, heads);

    GuardedDeviceBuffer packed_device(packed.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    packed_device.copy_from_host(packed.data(), packed_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    auto* packed_data = static_cast<std::uint16_t*>(packed_device.data());
    Tensor position_tensor(position_device.data(), DType::I32, {kTokens, 2});
    Tensor q_tensor(packed_data, DType::BF16, {head_dim, heads, kTokens});
    Tensor k_tensor(packed_data + plane, DType::BF16, {head_dim, heads, kTokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(stride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(stride) * sizeof(std::uint16_t);
    ops::rope(position_tensor, head_dim, kVisionTheta, q_tensor, k_tensor, nullptr);
    cuda_synchronize();

    const auto got = from_device<std::uint16_t>(packed_device.data(), packed.size());
    std::vector<std::uint16_t> q_storage(static_cast<std::size_t>(stride) * kTokens);
    std::vector<std::uint16_t> k_storage(static_cast<std::size_t>(stride) * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t packed_base = static_cast<std::size_t>(token) * stride;
        std::copy_n(got.data() + packed_base, plane, q_storage.data() + packed_base);
        std::copy_n(got.data() + packed_base + plane, plane, k_storage.data() + packed_base);
    }

    int failures = 0;
    failures +=
        verify_rope_profile("vision packed q", gather_dense(q_storage, plane, stride, kTokens),
                            q_expected, q, geometry, heads);
    failures +=
        verify_rope_profile("vision packed k", gather_dense(k_storage, plane, stride, kTokens),
                            k_expected, k, geometry, heads);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t dense_base  = static_cast<std::size_t>(token) * plane;
        const std::size_t packed_base = static_cast<std::size_t>(token) * stride;
        if (!std::equal(v_bits.begin() + static_cast<std::ptrdiff_t>(dense_base),
                        v_bits.begin() + static_cast<std::ptrdiff_t>(dense_base + plane),
                        got.begin() + static_cast<std::ptrdiff_t>(packed_base + 2 * plane))) {
            std::cerr << "vision packed qkv: V plane changed at token=" << token << '\n';
            ++failures;
            break;
        }
    }
    failures += verify_exact("vision packed positions",
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += packed_device.verify_guards("vision packed qkv guards");
    failures += position_device.verify_guards("vision packed position guards");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;

    for (int axes : {1, 3}) {
        failures += run_single_case(
            {"Flash-Next TP Q YaRN", 256, 64, axes, 9, kTextTheta, 2.25f, 262144}, 12, 4096);
        failures += run_single_case(
            {"Flash-Next TP K YaRN", 256, 64, axes, 9, kTextTheta, 2.25f, 262144}, 1, 4096);
        for (int tokens : {1, 8, 9, 128})
            failures += run_fp32_case({"Flash-Next K", 256, 64, axes, tokens, kTextTheta}, 2, 31);
        failures += run_fp32_case({"Flash-Next K long", 256, 64, axes, 9, kTextTheta}, 1, 200000);
        // The exact angle at any position, as the query kernels turn by it.
        for (int first : {31, 262'130, 1'048'000}) {
            Geometry exact{"Flash-Next K exact angles", 256, 64, axes, 128, kTextTheta};
            exact.stored_frequency = true;
            failures += run_fp32_case(exact, 2, first);
            exact.label = "text exact angles";
            failures += run_pair_case(exact, 24, 4, first);
            failures += run_pair_case(exact, 16, 2, first);
            failures += run_single_case(exact, 2, first);
            exact.label          = "text exact angles yarn";
            exact.yarn_factor    = 4.0F;
            exact.native_context = 262'144;
            failures += run_pair_case(exact, 24, 4, first);
            failures += run_fp32_case(exact, 2, first);
        }
        failures += run_fp32_case(
            {"Flash-Next K YaRN", 256, 64, axes, 9, kTextTheta, 2.25f, 262144}, 2, 4096);
        failures += run_fp32_case(
            {"Flash-Next K interpolation", 256, 64, axes, 9, kTextTheta, 1.f, 0, 2.f, 4096}, 1,
            4089);
    }

    // Text pair form: both registered checkpoint geometries, decode/prefill, and 1-D/MRoPE.
    for (int axes : {1, 3}) {
        for (int width : {2, 7, 16}) {
            for (int batch : {1, 8}) {
                failures += run_pair_case({"27b dflash2 lanes", 256, 64, axes, width * batch, kTextTheta},
                    24, 4, 131072, batch == 8 ? 16 : 0, batch == 8 ? 8 : 0,
                    width, width == 16 && batch == 8);
            }
        }
    }
    failures += run_pair_case({"27b text decode", 256, 64, 1, 1, kTextTheta}, 24, 4, 31);
    failures += run_pair_case({"27b text mrope prefill", 256, 64, 3, 128, kTextTheta}, 24, 4, 4096);
    failures +=
        run_pair_case({"35b text native-context tail", 256, 64, 1, 7, kTextTheta}, 16, 2, 262'137);
    failures += run_pair_case({"35b text mrope", 256, 64, 3, 7, kTextTheta}, 16, 2, 2048, 16, 8);
    // Qwen3.5 9B and 4B rotate 16 query and 4 key heads, 2B and 0.8B 8 and 2.
    for (int axes : {1, 3}) {
        for (int tokens : {1, 7, 128}) {
            failures += run_pair_case({"9b text", 256, 64, axes, tokens, kTextTheta}, 16, 4, 4096);
            failures += run_pair_case({"2b text", 256, 64, axes, tokens, kTextTheta}, 8, 2, 4096);
        }
        failures += run_single_case({"2b mtp q", 256, 64, axes, 9, kTextTheta}, 8, 8192);
    }

    // YaRN at four times a 262,144-token window, for both head geometries, 1-D and MRoPE, and the
    // single-tensor form. Positions stay low: the phase is formed in FP32 as in the unscaled table.
    failures +=
        run_pair_case({"27b text yarn", 256, 64, 1, 128, kTextTheta, 4.0F, 262'144}, 24, 4, 4096);
    failures += run_pair_case({"27b text mrope yarn", 256, 64, 3, 7, kTextTheta, 4.0F, 262'144}, 24,
                              4, 2048);
    failures += run_pair_case({"35b text yarn", 256, 64, 1, 5, kTextTheta, 2.5F, 262'144}, 16, 2,
                              31, 16, 8);
    failures +=
        run_single_case({"27b mtp k yarn", 256, 64, 1, 128, kTextTheta, 4.0F, 262'144}, 4, 8192);
    // Qwen3.8-Flash-Next under YaRN rotates its 24 query and 2 key heads with the single-tensor
    // form, 1-D and MRoPE, at the factor of its 589,824-token window over 262,144.
    failures +=
        run_single_case({"flash q yarn", 256, 64, 1, 128, kTextTheta, 2.25F, 262'144}, 24, 4096);
    failures +=
        run_single_case({"flash k yarn", 256, 64, 1, 128, kTextTheta, 2.25F, 262'144}, 2, 4096);
    failures += run_single_case({"flash q mrope yarn", 256, 64, 3, 7, kTextTheta, 2.25F, 262'144},
                                24, 2048);
    failures += run_single_case({"flash k mrope yarn", 256, 64, 3, 7, kTextTheta, 2.25F, 262'144},
                                2, 2048);
    // Tensor-parallel shares under YaRN rotate run-time head counts: Qwen3.8-27B's 24/4 heads
    // split 3:1 (18/3 and 6/1) and evenly (12/2), Qwen3.6-35B's 16/2 split evenly (8/1), in the
    // pair form and the single-tensor form, 1-D and MRoPE, decode and prompt widths.
    for (int axes : {1, 3}) {
        for (const auto& [q_heads, k_heads] :
             {std::pair{18, 3}, std::pair{12, 2}, std::pair{6, 1}, std::pair{8, 1}}) {
            const std::string label = "tp share yarn " + std::to_string(q_heads) + "/" +
                                      std::to_string(k_heads);
            failures += run_pair_case(
                {label.c_str(), 256, 64, axes, 1, kTextTheta, 4.0F, 262'144}, q_heads, k_heads, 31);
            failures += run_pair_case(
                {label.c_str(), 256, 64, axes, 128, kTextTheta, 4.0F, 262'144}, q_heads, k_heads,
                4096, 16, 8);
        }
        for (int heads : {18, 12, 8, 6, 1}) {
            const std::string label = "tp share yarn single " + std::to_string(heads);
            failures += run_single_case(
                {label.c_str(), 256, 64, axes, 9, kTextTheta, 4.0F, 262'144}, heads, 8192, 8);
        }
    }

    // Linear position interpolation past a threshold the positions cross, 1-D, MRoPE and the
    // single-tensor form: positions up to the threshold keep their angles.
    failures += run_pair_case(
        {"27b text interpolation", 256, 64, 1, 128, kTextTheta, 1.0F, 0, 2.5F, 2048}, 24, 4, 2000);
    failures += run_pair_case(
        {"27b text mrope interpolation", 256, 64, 3, 7, kTextTheta, 1.0F, 0, 3.0F, 2050}, 24, 4,
        2048);
    failures += run_single_case(
        {"27b mtp k interpolation", 256, 64, 1, 128, kTextTheta, 1.0F, 0, 2.0F, 8200}, 4, 8192);

    // MTP bulk K append uses the single-tensor form; proposal tail uses the pair form above.
    failures += run_single_case({"27b mtp k mrope", 256, 64, 3, 128, kTextTheta}, 4, 8192);
    failures += run_single_case({"35b mtp k text", 256, 64, 1, 5, kTextTheta}, 2, 16384, 8);

    // The Qwen3.5 tower, and those of Qwen3.5 4B and 2B, and of 0.8B.
    for (const auto& [head_dim, heads] :
         {std::pair{72, 16}, std::pair{64, 16}, std::pair{64, 12}}) {
        failures += run_vision_packed_case(head_dim, heads);
    }

    // The frequency schedules the in-kernel rotations take: Flash-Next's indexer at Qwen's quarter
    // head, Gemma 4's full-attention blocks at their proportional schedule, and factor one.
    failures += run_frequency_case("qwen indexer yarn frequencies", 64, 32, kTextTheta, 2.25F,
                                   262'144);
    failures += run_frequency_case("qwen yarn frequencies factor 4", 64, 32, kTextTheta, 4.0F,
                                   262'144);
    failures += run_frequency_case("gemma 4 proportional yarn frequencies", 512, 64, 1.0e6F,
                                   2.0F, 262'144);
    failures += run_frequency_case("gemma 4 proportional yarn frequencies factor 4", 512, 64,
                                   1.0e6F, 4.0F, 262'144);
    failures += run_frequency_case("gemma 4 proportional unscaled", 512, 64, 1.0e6F, 1.0F,
                                   262'144);
    failures += run_frequency_refusals();

    // DFlash proposal consumes 2..16 tokens; context append uses the single-K form.
    failures += run_pair_case({"35b dflash proposal", 128, 128, 1, 16, kTextTheta}, 32, 8, 262'128);
    failures +=
        run_single_case({"35b dflash context k", 128, 128, 1, 128, kTextTheta}, 8, 131'072, 16);

    std::cout << (failures == 0 ? "OK" : "FAIL") << " rope correctness\n";
    return failures == 0 ? 0 : 1;
}
