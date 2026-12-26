#include "ninfer/ops/hadamard_transform.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ops/op_tester.h"
#include "core/device.h"
#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_fp16.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// The transform is orthonormal, so FP32 butterflies add ~1e-6 relative error and the BF16 output
// rounding dominates: the same reduction criterion the norms use.
constexpr ReductionCriterion hadamard_bf16_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ kBf16GrossRelativeFloor};
}

// Naive definition: out[i] = B^-1/2 * sum_j (-1)^popcount(i&j) * (signs applied before or after),
// for blocks of B = `size` values.
std::vector<double> hadamard_oracle(const std::vector<float>& input,
                                    const std::vector<float>& signs, std::int32_t k,
                                    std::int64_t columns, bool inverse, int size) {
    std::vector<double> output(input.size());
    const int blocks   = k / size;
    const double scale = 1.0 / std::sqrt(static_cast<double>(size));
    for (std::int64_t column = 0; column < columns; ++column) {
        for (int block = 0; block < blocks; ++block) {
            const std::size_t base =
                static_cast<std::size_t>(column) * k + static_cast<std::size_t>(block) * size;
            for (int i = 0; i < size; ++i) {
                double sum = 0.0;
                for (int j = 0; j < size; ++j) {
                    const double sign_before =
                        inverse ? 1.0 : static_cast<double>(signs[block * size + j]);
                    const double value = static_cast<double>(input[base + j]) * sign_before;
                    sum += (std::popcount(static_cast<unsigned>(i & j)) & 1) ? -value : value;
                }
                const double sign_after =
                    inverse ? static_cast<double>(signs[block * size + i]) : 1.0;
                output[base + i] = sum * scale * sign_after;
            }
        }
    }
    return output;
}

// Butterfly evaluation in double for large cases; validated against the naive oracle below.
std::vector<double> hadamard_butterfly_oracle(const std::vector<float>& input,
                                              const std::vector<float>& signs, std::int32_t k,
                                              std::int64_t columns, bool inverse, int size) {
    std::vector<double> output(input.size());
    const int blocks   = k / size;
    const double scale = 1.0 / std::sqrt(static_cast<double>(size));
    std::vector<double> work(static_cast<std::size_t>(size));
    for (std::int64_t column = 0; column < columns; ++column) {
        for (int block = 0; block < blocks; ++block) {
            const std::size_t base =
                static_cast<std::size_t>(column) * k + static_cast<std::size_t>(block) * size;
            for (int j = 0; j < size; ++j) {
                work[j] = static_cast<double>(input[base + j]) *
                          (inverse ? 1.0 : static_cast<double>(signs[block * size + j]));
            }
            for (int stride = 1; stride < size; stride <<= 1) {
                for (int i = 0; i < size; ++i) {
                    if ((i & stride) == 0) {
                        const double low  = work[i];
                        const double high = work[i + stride];
                        work[i]           = low + high;
                        work[i + stride]  = low - high;
                    }
                }
            }
            for (int i = 0; i < size; ++i) {
                output[base + i] = work[i] * scale *
                                   (inverse ? static_cast<double>(signs[block * size + i]) : 1.0);
            }
        }
    }
    return output;
}

std::string block_label(int block) {
    return block == 1024 ? "" : " block=" + std::to_string(block);
}

int verify_oracles_agree(int size) {
    std::vector<float> input(static_cast<std::size_t>(2 * size)),
        signs(static_cast<std::size_t>(size));
    fill_uniform(input, 77U, -4.0F, 4.0F);
    fill_uniform(signs, 78U, -1.0F, 1.0F);
    for (auto& sign : signs) sign = sign < 0.0F ? -1.0F : 1.0F;
    round_to_bf16(input);
    int failures = 0;
    for (bool inverse : {false, true}) {
        const auto naive     = hadamard_oracle(input, signs, size, 2, inverse, size);
        const auto butterfly = hadamard_butterfly_oracle(input, signs, size, 2, inverse, size);
        failures += verify_pointwise(inverse ? "oracle agreement inverse" : "oracle agreement",
                                     butterfly, naive, {1.0e-9, 1.0e-12});
    }
    return failures;
}

int run_case(const std::string& label, std::int32_t k, std::int64_t columns, bool inverse,
             bool in_place, bool replay, std::uint32_t seed, int block = 1024) {
    const std::size_t count = static_cast<std::size_t>(k) * static_cast<std::size_t>(columns);
    std::vector<float> input(count), signs(static_cast<std::size_t>(k));
    fill_uniform(input, seed, -4.0F, 4.0F);
    fill_uniform(signs, seed + 1U, -1.0F, 1.0F);
    for (auto& sign : signs) sign = sign < 0.0F ? -1.0F : 1.0F;
    signs[0] = -1.0F; // both signs are always present
    signs[1] = 1.0F;
    round_to_bf16(input);

    std::vector<std::uint16_t> input_words(count), sign_words(static_cast<std::size_t>(k));
    for (std::size_t i = 0; i < count; ++i) input_words[i] = f32_to_bf16(input[i]);
    for (std::size_t i = 0; i < sign_words.size(); ++i) sign_words[i] = f32_to_bf16(signs[i]);
    GuardedDeviceBuffer device_input(count * sizeof(std::uint16_t));
    device_input.copy_from_host(input_words.data(), count * sizeof(std::uint16_t));
    DeviceBuffer device_signs = to_device(sign_words);
    GuardedDeviceBuffer output(count * sizeof(std::uint16_t));
    output.fill(0xff);

    Tensor x(device_input.data(), DType::BF16, {k, static_cast<std::int32_t>(columns)});
    const HadamardSigns sign_tensor{Tensor(device_signs.p, DType::BF16, {k}), block};
    Tensor out(in_place ? device_input.data() : output.data(), DType::BF16,
               {k, static_cast<std::int32_t>(columns)});

    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] {
        ops::hadamard_transform(x, sign_tensor, inverse, out, device.stream);
    };
    int failures = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        if (phase) {
            for (auto& value : input) value = -value;
            for (std::size_t i = 0; i < count; ++i) input_words[i] = f32_to_bf16(input[i]);
        }
        device_input.copy_from_host(input_words.data(), count * sizeof(std::uint16_t));
        if (!in_place) output.fill(0xff);
        cuda_synchronize();
        if (replay && phase == 0) {
            definition.capture(device.stream, launch);
            graph.instantiate(definition);
        }
        if (replay) {
            graph.launch(device.stream);
        } else {
            launch();
        }
        cuda_synchronize(device.stream);
        const auto reference = hadamard_butterfly_oracle(input, signs, k, columns, inverse, block);
        const void* result   = in_place ? device_input.data() : output.data();
        failures += verify_reduction(label, from_device_bf16(result, count), reference,
                                     hadamard_bf16_criterion());
        failures += device_input.verify_guards(label + " input guards");
        failures += output.verify_guards(label + " output guards");
        if (!in_place) {
            failures +=
                verify_exact((label + " preserves input").c_str(),
                             from_device<std::uint16_t>(device_input.data(), count), input_words);
        }
        failures +=
            verify_exact((label + " preserves signs").c_str(),
                         from_device<std::uint16_t>(device_signs, sign_words.size()), sign_words);
    }
    return failures;
}

// forward then inverse must return the input up to two BF16 roundings.
int run_round_trip(std::int32_t k, std::int64_t columns, std::uint32_t seed, int block = 1024) {
    const std::size_t count = static_cast<std::size_t>(k) * static_cast<std::size_t>(columns);
    std::vector<float> input(count), signs(static_cast<std::size_t>(k));
    fill_uniform(input, seed, -4.0F, 4.0F);
    fill_uniform(signs, seed + 1U, -1.0F, 1.0F);
    for (auto& sign : signs) sign = sign < 0.0F ? -1.0F : 1.0F;
    round_to_bf16(input);
    std::vector<std::uint16_t> sign_words(static_cast<std::size_t>(k));
    for (std::size_t i = 0; i < sign_words.size(); ++i) sign_words[i] = f32_to_bf16(signs[i]);
    DeviceBuffer device_input = to_device_bf16(input);
    DeviceBuffer device_signs = to_device(sign_words);
    DeviceBuffer rotated(count * sizeof(std::uint16_t));
    DeviceBuffer restored(count * sizeof(std::uint16_t));
    Tensor x(device_input.p, DType::BF16, {k, static_cast<std::int32_t>(columns)});
    const HadamardSigns sign_tensor{Tensor(device_signs.p, DType::BF16, {k}), block};
    Tensor y(rotated.p, DType::BF16, {k, static_cast<std::int32_t>(columns)});
    Tensor z(restored.p, DType::BF16, {k, static_cast<std::int32_t>(columns)});
    DeviceContext device;
    ops::hadamard_transform(x, sign_tensor, false, y, device.stream);
    ops::hadamard_transform(y, sign_tensor, true, z, device.stream);
    cuda_synchronize(device.stream);
    std::vector<double> reference(count);
    for (std::size_t i = 0; i < count; ++i) reference[i] = static_cast<double>(input[i]);
    const std::string label = "hadamard round trip K=" + std::to_string(k) +
                              " T=" + std::to_string(columns) + block_label(block);
    return verify_reduction(label, from_device_bf16(restored, count), reference,
                            {/*relative_l2*/ 3.7e-3, /*gross_absolute*/ 1.0e-5,
                             /*gross_relative_to_max_reference*/ 2.0 * kBf16GrossRelativeFloor});
}

// A producer handed a q8 activation (`run(vector_input, transposed)`, which writes `out` again)
// stores the same out and, beside it, the bytes gguf::quantize_vector_activation writes from that
// out, in the planar and the transposed form.
int check_vector_input(const std::string& label, const void* out, std::int32_t width,
                       std::int64_t columns, const std::function<void(void*, bool)>& run,
                       cudaStream_t stream) {
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(columns);
    const auto columns32    = static_cast<int>(columns);
    const std::size_t bytes = ops::gguf::vector_activation_bytes(width, columns32);
    const auto before       = from_device<std::uint16_t>(out, count);
    int failures            = 0;
    for (const bool transposed : {false, true}) {
        const std::string form = label + (transposed ? " q8 transposed" : " q8");
        GuardedDeviceBuffer q8(bytes);
        q8.fill(0xff);
        DeviceBuffer reference(bytes);
        run(q8.data(), transposed);
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(out), width,
                                              columns32, nullptr, reference.p, stream, transposed);
        cuda_synchronize(stream);
        failures += verify_exact((form + " keeps out").c_str(),
                                 from_device<std::uint16_t>(out, count), before);
        failures += verify_exact(form.c_str(), from_device<std::uint8_t>(q8.data(), bytes),
                                 from_device<std::uint8_t>(reference, bytes));
        failures += q8.verify_guards(form + " guards");
    }
    return failures;
}

// silu(gate) * up rounded to BF16, then the forward transform: the composition's definition.
int run_silu_mul_case(std::int32_t width, std::int64_t columns, bool replay, std::uint32_t seed,
                      int block = 1024) {
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(columns);
    std::vector<float> plane(2 * count), signs(static_cast<std::size_t>(width));
    fill_uniform(plane, seed, -4.0F, 4.0F);
    fill_uniform(signs, seed + 1U, -1.0F, 1.0F);
    for (auto& sign : signs) sign = sign < 0.0F ? -1.0F : 1.0F;
    signs[0] = -1.0F;
    signs[1] = 1.0F;
    round_to_bf16(plane);
    std::vector<float> activation(count);
    for (std::int64_t column = 0; column < columns; ++column) {
        for (std::int32_t i = 0; i < width; ++i) {
            const float gate = plane[static_cast<std::size_t>(column) * 2 * width + i];
            const float up   = plane[static_cast<std::size_t>(column) * 2 * width + width + i];
            const float silu = gate / (1.0F + std::exp(-gate));
            activation[static_cast<std::size_t>(column) * width + i] =
                bf16_to_f32(f32_to_bf16(silu * up));
        }
    }
    std::vector<std::uint16_t> sign_words(static_cast<std::size_t>(width));
    for (std::size_t i = 0; i < sign_words.size(); ++i) sign_words[i] = f32_to_bf16(signs[i]);
    DeviceBuffer device_plane = to_device_bf16(plane);
    DeviceBuffer device_signs = to_device(sign_words);
    GuardedDeviceBuffer output(count * sizeof(std::uint16_t));
    output.fill(0xff);
    Tensor plane_tensor(device_plane.p, DType::BF16,
                        {2 * width, static_cast<std::int32_t>(columns)});
    const HadamardSigns sign_tensor{Tensor(device_signs.p, DType::BF16, {width}), block};
    Tensor out(output.data(), DType::BF16, {width, static_cast<std::int32_t>(columns)});
    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] {
        ops::silu_mul_hadamard(plane_tensor, sign_tensor, out, device.stream);
    };
    if (replay) {
        definition.capture(device.stream, launch);
        graph.instantiate(definition);
        graph.launch(device.stream);
    } else {
        launch();
    }
    cuda_synchronize(device.stream);
    const auto reference =
        hadamard_butterfly_oracle(activation, signs, width, columns, false, block);
    const std::string label = "silu_mul_hadamard I=" + std::to_string(width) +
                              " T=" + std::to_string(columns) + block_label(block);
    int failures = verify_reduction(label, from_device_bf16(output.data(), count), reference,
                                    hadamard_bf16_criterion());
    failures += output.verify_guards(label + " output guards");
    failures +=
        verify_exact((label + " preserves signs").c_str(),
                     from_device<std::uint16_t>(device_signs, sign_words.size()), sign_words);
    failures += check_vector_input(
        label, output.data(), width, columns,
        [&](void* q8, bool transposed) {
            ops::silu_mul_hadamard(plane_tensor, sign_tensor, out, device.stream, q8, transposed);
        },
        device.stream);
    return failures;
}

std::vector<float> random_signs(std::int32_t width, std::uint32_t seed) {
    std::vector<float> signs(static_cast<std::size_t>(width));
    fill_uniform(signs, seed, -1.0F, 1.0F);
    for (auto& sign : signs) sign = sign < 0.0F ? -1.0F : 1.0F;
    signs[0] = -1.0F;
    signs[1] = 1.0F;
    return signs;
}

std::vector<std::uint16_t> device_words(const DeviceBuffer& buffer, std::size_t count) {
    return from_device<std::uint16_t>(buffer, count);
}

// The forward transform that also writes its q8 activation stores the words it stores without.
// With `sparse` the input is a multiple of the signs: only the first value of each block of the
// transform is not zero, so most 32-value groups of the activation have no scale.
int run_transform_activation_case(std::int32_t width, std::int64_t columns, bool in_place,
                                  std::uint32_t seed, int block = 1024, bool sparse = false) {
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(columns);
    const auto signs        = random_signs(width, seed + 1U);
    std::vector<float> x(count);
    fill_uniform(x, seed, -4.0F, 4.0F);
    for (std::size_t i = 0; sparse && i < count; ++i) {
        x[i] = 1.5F * signs[i % static_cast<std::size_t>(width)];
    }
    round_to_bf16(x);
    DeviceBuffer device_x     = to_device_bf16(x);
    DeviceBuffer device_signs = to_device_bf16(signs);
    DeviceBuffer plain(count * 2);
    const auto t = static_cast<std::int32_t>(columns);
    const HadamardSigns ts{Tensor(device_signs.p, DType::BF16, {width}), block};
    Tensor tx(device_x.p, DType::BF16, {width, t}), out(plain.p, DType::BF16, {width, t});
    DeviceContext device;
    cuda_synchronize();
    ops::hadamard_transform(tx, ts, false, out, device.stream);
    cuda_synchronize(device.stream);
    const std::string label = "hadamard_transform K=" + std::to_string(width) +
                              " T=" + std::to_string(columns) + block_label(block) +
                              (in_place ? " in place" : "") + (sparse ? " sparse" : "");
    return check_vector_input(
        label, plain.p, width, columns,
        [&](void* q8, bool transposed) {
            if (!in_place) {
                CUDA_CHECK(cudaMemsetAsync(plain.p, 0xff, count * 2, device.stream));
                ops::hadamard_transform(tx, ts, false, out, device.stream, q8, transposed);
                return;
            }
            CUDA_CHECK(cudaMemcpyAsync(plain.p, device_x.p, count * 2, cudaMemcpyDeviceToDevice,
                                       device.stream));
            ops::hadamard_transform(out, ts, false, out, device.stream, q8, transposed);
        },
        device.stream);
}

// The inverse form writes no q8 activation, and only the fused route takes a column order.
int run_refusals() {
    DeviceBuffer x(2048 * 2), z(2048 * 2), out(2048 * 2), weight(128 * 2), signs(2048 * 2);
    DeviceBuffer q8(ops::gguf::vector_activation_bytes(2048, 1)), order(2048 * 4);
    const HadamardSigns rotation{Tensor(signs.p, DType::BF16, {2048}), 512};
    Tensor tx(x.p, DType::BF16, {2048}), tout(out.p, DType::BF16, {2048});
    DeviceContext device;
    const auto refused = [](const char* label, const auto& call) {
        try {
            call();
        } catch (const std::invalid_argument&) { return 0; }
        std::cerr << "FAIL " << label << ": not refused\n";
        return 1;
    };
    int failures = refused("an inverse transform with a q8 activation", [&] {
        ops::hadamard_transform(tx, rotation, true, tout, device.stream, q8.p);
    });
    // 32 rows of 64 values: the fused route takes rows of 128.
    Tensor rows(x.p, DType::BF16, {64, 32}), gate(z.p, DType::BF16, {64, 32}),
        norm(weight.p, DType::BF16, {64});
    failures += refused("a column order on the composed route", [&] {
        ops::gated_rmsnorm_hadamard(rows, norm, gate, 1.0e-6F, rotation, tout, device.stream,
                                    nullptr, false, static_cast<const std::int32_t*>(order.p));
    });
    return failures;
}

// rmsnorm_hadamard must equal rmsnorm followed by hadamard_transform word for word.
int run_rmsnorm_hadamard_case(std::int32_t width, std::int64_t columns, bool unit_offset,
                              bool replay, std::uint32_t seed, int block = 1024) {
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(columns);
    std::vector<float> x(count), weight(static_cast<std::size_t>(width));
    fill_uniform(x, seed, -3.0F, 3.0F);
    fill_uniform(weight, seed + 1U, -0.5F, 0.5F);
    round_to_bf16(x);
    round_to_bf16(weight);
    const auto signs           = random_signs(width, seed + 2U);
    DeviceBuffer device_x      = to_device_bf16(x);
    DeviceBuffer device_weight = to_device_bf16(weight);
    DeviceBuffer device_signs  = to_device_bf16(signs);
    DeviceBuffer normalized(count * 2), composed(count * 2);
    GuardedDeviceBuffer fused(count * 2);
    fused.fill(0xff);
    const std::int32_t t = static_cast<std::int32_t>(columns);
    const HadamardSigns ts{Tensor(device_signs.p, DType::BF16, {width}), block};
    Tensor tx(device_x.p, DType::BF16, {width, t}), tw(device_weight.p, DType::BF16, {width}),
        tn(normalized.p, DType::BF16, {width, t}), tc(composed.p, DType::BF16, {width, t}),
        tf(fused.data(), DType::BF16, {width, t});
    DeviceContext device;
    ops::rmsnorm(tx, tw, 1.0e-6F, unit_offset, tn, device.stream);
    ops::hadamard_transform(tn, ts, false, tc, device.stream);
    const auto launch = [&] {
        ops::rmsnorm_hadamard(tx, tw, 1.0e-6F, unit_offset, ts, tf, device.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (replay) {
        definition.capture(device.stream, launch);
        graph.instantiate(definition);
        graph.launch(device.stream);
    } else {
        launch();
    }
    cuda_synchronize(device.stream);
    const std::string label = std::string("rmsnorm_hadamard K=") + std::to_string(width) +
                              " T=" + std::to_string(columns) + (unit_offset ? " offset" : "") +
                              block_label(block);
    int failures            = verify_exact((label + " matches the composition").c_str(),
                                           from_device<std::uint16_t>(fused.data(), count),
                                           device_words(composed, count));
    failures += fused.verify_guards(label + " guards");
    failures += check_vector_input(
        label, fused.data(), width, columns,
        [&](void* q8, bool transposed) {
            ops::rmsnorm_hadamard(tx, tw, 1.0e-6F, unit_offset, ts, tf, device.stream, q8,
                                  transposed);
        },
        device.stream);
    return failures;
}

// gated_rmsnorm_hadamard over [128, heads, T] must equal gated_rmsnorm then the transform of each
// [128 * heads] column word for word.
int run_gated_rmsnorm_hadamard_case(std::int32_t heads, std::int64_t columns, std::uint32_t seed,
                                    int block = 1024) {
    constexpr std::int32_t kD = 128;
    const std::int32_t width  = kD * heads;
    const std::size_t count   = static_cast<std::size_t>(width) * static_cast<std::size_t>(columns);
    std::vector<float> x(count), z(count), weight(kD);
    fill_uniform(x, seed, -3.0F, 3.0F);
    fill_uniform(z, seed + 1U, -4.0F, 4.0F);
    fill_uniform(weight, seed + 2U, 0.5F, 1.5F);
    round_to_bf16(x);
    round_to_bf16(z);
    round_to_bf16(weight);
    const auto signs           = random_signs(width, seed + 3U);
    DeviceBuffer device_x      = to_device_bf16(x);
    DeviceBuffer device_z      = to_device_bf16(z);
    DeviceBuffer device_weight = to_device_bf16(weight);
    DeviceBuffer device_signs  = to_device_bf16(signs);
    DeviceBuffer normalized(count * 2), composed(count * 2);
    GuardedDeviceBuffer fused(count * 2);
    fused.fill(0xff);
    const std::int32_t t = static_cast<std::int32_t>(columns);
    const HadamardSigns ts{Tensor(device_signs.p, DType::BF16, {width}), block};
    Tensor tx(device_x.p, DType::BF16, {kD, heads, t}), tz(device_z.p, DType::BF16, {kD, heads, t}),
        tw(device_weight.p, DType::BF16, {kD}), tn(normalized.p, DType::BF16, {kD, heads, t}),
        tc(composed.p, DType::BF16, {width, t}), tf(fused.data(), DType::BF16, {width, t});
    DeviceContext device;
    ops::gated_rmsnorm(tx, tw, tz, ops::GateActivation::Silu, 1.0e-6F, tn, device.stream);
    Tensor tn_columns = tn.view({width, t});
    ops::hadamard_transform(tn_columns, ts, false, tc, device.stream);
    ops::gated_rmsnorm_hadamard(tx, tw, tz, 1.0e-6F, ts, tf, device.stream);
    cuda_synchronize(device.stream);
    const std::string label = "gated_rmsnorm_hadamard heads=" + std::to_string(heads) +
                              " T=" + std::to_string(columns) + block_label(block);
    int failures = verify_exact((label + " matches the composition").c_str(),
                                from_device<std::uint16_t>(fused.data(), count),
                                device_words(composed, count));
    failures += fused.verify_guards(label + " guards");
    failures += check_vector_input(
        label, fused.data(), width, columns,
        [&](void* q8, bool transposed) {
            ops::gated_rmsnorm_hadamard(tx, tw, tz, 1.0e-6F, ts, tf, device.stream, q8,
                                        transposed);
        },
        device.stream);
    if (!ops::gated_rmsnorm_hadamard_fused(kD, heads, block)) { return failures; }
    // A matrix that stores its input columns by heads in another order: the same as gathering the
    // norm's output between the two ops.
    std::vector<std::int32_t> order(static_cast<std::size_t>(width));
    for (std::int32_t c = 0; c < width; ++c) {
        const std::int32_t head = c / kD, half = heads / 2;
        order[static_cast<std::size_t>(c)] = (head % half * 2 + head / half) * kD + c % kD;
    }
    DeviceBuffer device_order = to_device(order);
    const auto normal         = device_words(normalized, count);
    std::vector<std::uint16_t> moved(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t column = i / static_cast<std::size_t>(width);
        moved[i] = normal[column * static_cast<std::size_t>(width) +
                          static_cast<std::size_t>(order[i % static_cast<std::size_t>(width)])];
    }
    CUDA_CHECK(cudaMemcpy(normalized.p, moved.data(), count * 2, cudaMemcpyHostToDevice));
    cuda_synchronize(); // a copy from pageable memory may return before it reaches the device
    ops::hadamard_transform(tn_columns, ts, false, tc, device.stream);
    const auto ordered = [&](void* q8, bool transposed) {
        ops::gated_rmsnorm_hadamard(tx, tw, tz, 1.0e-6F, ts, tf, device.stream, q8, transposed,
                                    static_cast<const std::int32_t*>(device_order.p));
    };
    fused.fill(0xff);
    ordered(nullptr, false);
    cuda_synchronize(device.stream);
    failures += verify_exact((label + " of ordered heads matches the composition").c_str(),
                             from_device<std::uint16_t>(fused.data(), count),
                             device_words(composed, count));
    failures += check_vector_input(label + " of ordered heads", fused.data(), width, columns,
                                   ordered, device.stream);
    return failures;
}

// sigmoid_mul_hadamard must equal sigmoid_mul then the transform, in place or not.
int run_sigmoid_mul_hadamard_case(std::int32_t width, std::int64_t columns, bool in_place,
                                  std::uint32_t seed, int block = 1024) {
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(columns);
    std::vector<float> gate(count), x(count);
    fill_uniform(gate, seed, -6.0F, 6.0F);
    fill_uniform(x, seed + 1U, -3.0F, 3.0F);
    round_to_bf16(gate);
    round_to_bf16(x);
    const auto signs          = random_signs(width, seed + 2U);
    DeviceBuffer device_gate  = to_device_bf16(gate);
    DeviceBuffer device_x     = to_device_bf16(x);
    DeviceBuffer gated        = to_device_bf16(x);
    DeviceBuffer device_signs = to_device_bf16(signs);
    DeviceBuffer composed(count * 2);
    GuardedDeviceBuffer fused(count * 2);
    fused.fill(0xff);
    const std::int32_t t = static_cast<std::int32_t>(columns);
    const HadamardSigns ts{Tensor(device_signs.p, DType::BF16, {width}), block};
    Tensor tg(device_gate.p, DType::BF16, {width, t}), tx(device_x.p, DType::BF16, {width, t}),
        tm(gated.p, DType::BF16, {width, t}), tc(composed.p, DType::BF16, {width, t}),
        tf(in_place ? device_x.p : fused.data(), DType::BF16, {width, t});
    DeviceContext device;
    ops::sigmoid_mul(tg, tm, device.stream);
    ops::hadamard_transform(tm, ts, false, tc, device.stream);
    ops::sigmoid_mul_hadamard(tg, tx, ts, tf, device.stream);
    cuda_synchronize(device.stream);
    const std::string label = "sigmoid_mul_hadamard K=" + std::to_string(width) +
                              " T=" + std::to_string(columns) + (in_place ? " in place" : "") +
                              block_label(block);
    const void* result      = in_place ? device_x.p : fused.data();
    int failures =
        verify_exact((label + " matches the composition").c_str(),
                     from_device<std::uint16_t>(result, count), device_words(composed, count));
    if (!in_place) {
        failures += fused.verify_guards(label + " guards");
        failures += check_vector_input(
            label, fused.data(), width, columns,
            [&](void* q8, bool transposed) {
                ops::sigmoid_mul_hadamard(tg, tx, ts, tf, device.stream, q8, transposed);
            },
            device.stream);
    }
    return failures;
}

std::uint16_t half_word(float value) {
    const __half h = __float2half_rn(value);
    std::uint16_t word;
    std::memcpy(&word, &h, sizeof(word));
    return word;
}

// A ternary table of `vocab` rows and `k` columns: trits {-1, 0, 1} times one FP16 scale per 128
// columns, stored as a row-split T2 plane (codes and scales) or as PTQ1_0 blocks, and gathered by
// embedding_rotated at `ids`. The oracle restores the trits times their scales with the FP64
// butterfly, independently of the stored encoding.
int run_embedding_rotated_case(QType format, std::int32_t vocab, std::int32_t k,
                               const std::vector<std::int32_t>& ids, std::uint32_t seed,
                               int block = 1024) {
    const std::size_t values = static_cast<std::size_t>(vocab) * k;
    const std::int32_t groups = k / 128;
    std::vector<int> trits(values);
    std::vector<float> scales(static_cast<std::size_t>(vocab) * groups);
    std::uint32_t state = seed * 2654435761U + 1U;
    const auto draw = [&] {
        state = state * 1664525U + 1013904223U;
        return state >> 8;
    };
    for (auto& trit : trits) trit = static_cast<int>(draw() % 3U) - 1;
    for (auto& scale : scales) {
        // Positive and negative binary16 scales over four octaves, every one exact in FP16.
        const float magnitude = std::ldexp(1.0F + static_cast<float>(draw() % 1024U) / 1024.0F,
                                           -4 - static_cast<int>(draw() % 4U));
        scale                 = draw() % 5U == 0 ? -magnitude : magnitude;
    }
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scale_words;
    Weight table;
    table.qtype = format;
    table.n     = vocab;
    table.k     = k;
    if (format == QType::T2_G128_FP16) {
        codes.assign(values / 4, 0);
        for (std::size_t i = 0; i < values; ++i) {
            codes[i / 4] |= static_cast<std::uint8_t>((trits[i] & 3) << (2 * (i % 4)));
        }
        for (const float scale : scales) scale_words.push_back(half_word(scale));
        table.layout      = QuantLayout::RowSplit;
        table.scale_dtype = DType::FP16;
    } else {
        // ggml-common.h block_ptq1_0: value 16 t + i is base-3 digit t of qs[i], 80 + 8 t + i digit
        // t of qs[16 + i], 120 + 2 t + h digit t of qh[h]; a byte holds ceil(v * 256 / 243) for
        // its digits read as v = sum (trit + 1) 3^(4 - t), a four-digit byte's fifth digit zero.
        codes.assign(static_cast<std::size_t>(vocab) * groups * 28, 0);
        for (std::int32_t row = 0; row < vocab; ++row) {
            for (std::int32_t g = 0; g < groups; ++g) {
                const std::size_t first = static_cast<std::size_t>(row) * k + 128 * g;
                std::uint8_t* stored =
                    codes.data() + (static_cast<std::size_t>(row) * groups + g) * 28;
                const auto pack = [&](const int (&elements)[5], int digits) {
                    int v = 0;
                    for (int t = 0; t < 5; ++t) {
                        v = 3 * v + (t < digits ? trits[first + elements[t]] + 1 : 0);
                    }
                    return static_cast<std::uint8_t>((v * 256 + 242) / 243);
                };
                for (int i = 0; i < 16; ++i) {
                    const int elements[5] = {i, 16 + i, 32 + i, 48 + i, 64 + i};
                    stored[i]             = pack(elements, 5);
                }
                for (int i = 0; i < 8; ++i) {
                    const int elements[5] = {80 + i, 88 + i, 96 + i, 104 + i, 112 + i};
                    stored[16 + i]        = pack(elements, 5);
                }
                for (int h = 0; h < 2; ++h) {
                    const int elements[5] = {120 + h, 122 + h, 124 + h, 126 + h, 0};
                    stored[24 + h]        = pack(elements, 4);
                }
                const std::uint16_t d = half_word(scales[static_cast<std::size_t>(row) * groups + g]);
                std::memcpy(stored + 26, &d, sizeof(d));
            }
        }
        table.layout = QuantLayout::GgufBlocks;
    }
    std::vector<float> signs(static_cast<std::size_t>(k));
    fill_uniform(signs, seed + 1U, -1.0F, 1.0F);
    for (auto& sign : signs) sign = sign < 0.0F ? -1.0F : 1.0F;
    std::vector<std::uint16_t> sign_words(signs.size());
    for (std::size_t i = 0; i < signs.size(); ++i) sign_words[i] = f32_to_bf16(signs[i]);

    const std::int32_t tokens = static_cast<std::int32_t>(ids.size());
    std::vector<float> rows(static_cast<std::size_t>(tokens) * k);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t i = 0; i < k; ++i) {
            const std::size_t at = static_cast<std::size_t>(ids[t]) * k + i;
            rows[static_cast<std::size_t>(t) * k + i] =
                static_cast<float>(trits[at]) *
                scales[static_cast<std::size_t>(ids[t]) * groups + i / 128];
        }
    }
    const auto reference = hadamard_butterfly_oracle(rows, signs, k, tokens, true, block);

    DeviceBuffer device_codes  = to_device(codes);
    DeviceBuffer device_scales = scale_words.empty() ? DeviceBuffer(16) : to_device(scale_words);
    DeviceBuffer device_signs  = to_device(sign_words);
    DeviceBuffer device_ids    = to_device(ids);
    const std::size_t count    = static_cast<std::size_t>(tokens) * k;
    GuardedDeviceBuffer output(count * sizeof(std::uint16_t));
    output.fill(0xff);
    table.qdata = device_codes.p;
    if (format == QType::T2_G128_FP16) table.scales = device_scales.p;
    Tensor id_tensor(device_ids.p, DType::I32, {tokens});
    const HadamardSigns sign_tensor{Tensor(device_signs.p, DType::BF16, {k}), block};
    Tensor out(output.data(), DType::BF16, {k, tokens});
    DeviceContext device;
    ops::embedding_rotated(id_tensor, table, sign_tensor, out, device.stream);
    cuda_synchronize(device.stream);
    const std::string label =
        std::string("embedding_rotated ") + (format == QType::T2_G128_FP16 ? "t2" : "ptq1_0") +
        " K=" + std::to_string(k) + " T=" + std::to_string(tokens) + block_label(block);
    int failures = verify_reduction(label, from_device_bf16(output.data(), count), reference,
                                    hadamard_bf16_criterion());
    failures += output.verify_guards(label + " output guards");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    for (const int block : {512, 1024, 4096}) failures += verify_oracles_agree(block);
    const std::int32_t widths[]  = {1024, 5120, 6144, 17408};
    const std::int64_t columns[] = {1, 2, 7, 8, 15, 16, 31, 32, 64, 128, 1024};
    std::uint32_t seed           = 3100U;
    for (const std::int32_t k : widths) {
        for (const std::int64_t t : columns) {
            const bool replay       = t == 1 || t == 8 || t == 16 || t == 32 || t == 128;
            const bool in_place     = t == 2 || t == 15 || t == 64;
            const std::string label = "hadamard K=" + std::to_string(k) + " T=" + std::to_string(t);
            failures += run_case(label + " forward", k, t, false, in_place, replay, seed++);
            if (t == 1 || t == 7 || t == 16 || t == 1024) {
                failures += run_case(label + " inverse", k, t, true, false, false, seed++);
            }
        }
    }
    failures += run_case("hadamard K=5120 T=1 in-place replay", 5120, 1, false, true, true, seed++);
    failures +=
        run_case("hadamard K=17408 T=32 in-place inverse", 17408, 32, true, true, false, seed++);
    for (const std::int32_t k : widths) failures += run_round_trip(k, 5, seed++);
    for (const std::int64_t t : {1, 4, 8, 9, 33}) {
        failures += run_silu_mul_case(17408, t, t == 8, seed++);
    }
    failures += run_silu_mul_case(1024, 3, false, seed++);
    for (const std::int64_t t : {1, 2, 4, 7, 8, 9, 16, 33, 1024}) {
        failures += run_rmsnorm_hadamard_case(5120, t, true, t == 1 || t == 8, seed++);
        failures += run_rmsnorm_hadamard_case(5120, t, false, false, seed++);
    }
    failures += run_rmsnorm_hadamard_case(6144, 3, true, false, seed++);
    for (const std::int64_t t : {1, 2, 5, 8, 16, 40}) {
        failures += run_gated_rmsnorm_hadamard_case(48, t, seed++);
        failures += run_gated_rmsnorm_hadamard_case(32, t, seed++);
        failures += run_transform_activation_case(2048, t, t == 1, seed++);
        failures += run_transform_activation_case(2560, t, t != 1, seed++, 512);
        failures += run_transform_activation_case(12288, t, t == 2, seed++, 4096);
    }
    for (const int block : {512, 1024, 4096}) {
        failures += run_transform_activation_case(4096, 3, false, seed++, block, true);
    }
    failures += run_refusals();
    failures += run_gated_rmsnorm_hadamard_case(8, 3, seed++);
    for (const std::int64_t t : {1, 4, 8, 9, 64}) {
        failures += run_sigmoid_mul_hadamard_case(6144, t, false, seed++);
        failures += run_sigmoid_mul_hadamard_case(6144, t, true, seed++);
    }

    for (const QType format : {QType::T2_G128_FP16, QType::GGUF_PTQ1_0}) {
        failures += run_embedding_rotated_case(format, 37, 5120, {0, 36, 7, 7, 19}, seed++);
        failures += run_embedding_rotated_case(format, 9, 1024, {8}, seed++);
        failures += run_embedding_rotated_case(format, 11, 6144, {3, 0, 10, 5, 3, 1, 2, 9}, seed++);
    }

    // Blocks of 512 and 4,096 values, at the widths of the 2B, 4B and 9B Ternary Bonsai 2: 2,560
    // and 512 leave a unit of one block behind.
    struct BlockWidths {
        int block;
        std::vector<std::int32_t> widths;
    };

    for (const auto& [block, block_widths] :
         {BlockWidths{512, {512, 2048, 2560, 9216}}, BlockWidths{4096, {4096, 12288}}}) {
        for (const std::int32_t k : block_widths) {
            for (const std::int64_t t : {1, 3, 16, 130}) {
                const std::string label = "hadamard K=" + std::to_string(k) +
                                          " T=" + std::to_string(t) + block_label(block);
                failures +=
                    run_case(label + " forward", k, t, false, t == 3, t == 1, seed++, block);
                failures += run_case(label + " inverse", k, t, true, t == 16, false, seed++, block);
                failures += run_silu_mul_case(k, t, t == 1, seed++, block);
                failures += run_sigmoid_mul_hadamard_case(k, t, t == 3, seed++, block);
                failures += run_rmsnorm_hadamard_case(k, t, true, t == 1, seed++, block);
            }
            failures += run_round_trip(k, 5, seed++, block);
            failures += run_embedding_rotated_case(QType::GGUF_PTQ1_0, 11, k, {3, 0, 10, 3, 5},
                                                   seed++, block);
        }
    }
    for (const std::int64_t t : {1, 5, 40}) {
        for (const std::int32_t heads : {16, 32}) {
            failures += run_gated_rmsnorm_hadamard_case(heads, t, seed++, 512);
        }
        failures += run_gated_rmsnorm_hadamard_case(32, t, seed++, 4096);
    }

    std::cout << (failures ? "FAIL" : "OK") << " hadamard_transform\n";
    return failures ? 1 : 0;
}
