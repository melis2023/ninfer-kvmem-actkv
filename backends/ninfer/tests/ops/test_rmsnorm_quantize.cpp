// ops::rmsnorm_quantize on every route that writes the q8 form: its BF16 output word for word what
// rmsnorm (or gated_rmsnorm) writes, and its q8_1 vector activation byte for byte what
// gguf::quantize_vector_activation makes of that output, in the planar form (which an exact host
// encoding of the same BF16 values, ggml's q8_1: d = max|x| / 127, q = round(x / d), the
// unquantized sum in the kernel's xor-tree order, also gives) and, where k is a multiple of 128,
// PTQ1_0's transposed one.

#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr float kEps = 1.0e-6F;

float bf16_value(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

// The planar q8_1 activation of `values` read as [k, columns] (gguf::vector_activation_bytes).
std::vector<std::uint8_t> host_q8(const std::vector<std::uint16_t>& values, int k, int columns) {
    const std::size_t scales = ops::gguf::vector_activation_scales_offset(k, columns);
    std::vector<std::uint8_t> out(ops::gguf::vector_activation_bytes(k, columns), 0);
    for (int column = 0; column < columns; ++column) {
        for (int block = 0; block < k / 32; ++block) {
            float x[32];
            float amax = 0.0F;
            for (int i = 0; i < 32; ++i) {
                x[i] = bf16_value(values[std::size_t(column) * k + 32 * block + i]);
                amax = std::max(amax, std::fabs(x[i]));
            }
            const float d = amax / 127.0F;
            for (int i = 0; i < 32; ++i) {
                const auto q = amax == 0.0F ? 0 : static_cast<std::int8_t>(std::roundf(x[i] / d));
                out[std::size_t(column) * k + 32 * block + i] = static_cast<std::uint8_t>(q);
            }
            float sum[32];
            std::copy(x, x + 32, sum);
            for (int offset = 16; offset > 0; offset >>= 1) {
                float next[32];
                for (int i = 0; i < 32; ++i) { next[i] = sum[i] + sum[i ^ offset]; }
                std::copy(next, next + 32, sum);
            }
            const half2 pair = __halves2half2(__float2half(d), __float2half(sum[0]));
            std::memcpy(out.data() + scales + (std::size_t(column) * (k / 32) + block) * sizeof(pair),
                        &pair, sizeof(pair));
        }
    }
    return out;
}

// rows of d values (k values a column, columns = rows * d / k), gated by z when `gated`.
int run_form(int d, int rows, int k, bool unit_offset, bool gated, std::uint32_t seed,
             bool replay, bool transposed) {
    const std::string label = "rmsnorm_quantize d=" + std::to_string(d) + " rows=" +
                              std::to_string(rows) + " k=" + std::to_string(k) +
                              (gated ? " gated" : unit_offset ? " offset" : " plain") +
                              (transposed ? " transposed" : "");
    const std::size_t count = std::size_t(d) * rows;
    const int columns       = static_cast<int>(count / k);
    std::vector<float> x(count), z(count), weight(d);
    fill_uniform(x, seed, -4.0F, 4.0F);
    fill_uniform(z, seed + 1, -3.0F, 3.0F);
    fill_uniform(weight, seed + 2, -1.5F, 1.5F);
    // A block of zeros (d = 0 there) and one value far above the rest of its block.
    std::fill(x.begin() + 64, x.begin() + 96, 0.0F);
    x[200] = 3000.0F;
    if (gated) { std::fill(z.begin() + 64, z.begin() + 96, 0.0F); }
    round_to_bf16(x);
    round_to_bf16(z);
    round_to_bf16(weight);
    std::vector<std::uint16_t> x_bits(count), z_bits(count), w_bits(d);
    for (std::size_t i = 0; i < count; ++i) {
        x_bits[i] = f32_to_bf16(x[i]);
        z_bits[i] = f32_to_bf16(z[i]);
    }
    for (int i = 0; i < d; ++i) { w_bits[i] = f32_to_bf16(weight[i]); }
    DeviceBuffer dx = to_device(x_bits), dz = to_device(z_bits), dw = to_device(w_bits);
    DeviceBuffer reference(count * 2), reference_q8(ops::gguf::vector_activation_bytes(k, columns));
    GuardedDeviceBuffer out(count * 2), q8(ops::gguf::vector_activation_bytes(k, columns));
    out.fill(0xff);
    q8.fill(0xff);
    const Tensor tx(dx.p, DType::BF16, {d, rows}), tz(dz.p, DType::BF16, {d, rows});
    const Tensor tw(dw.p, DType::BF16, {d});
    Tensor tref(reference.p, DType::BF16, {d, rows}), tout(out.data(), DType::BF16, {d, rows});

    int failures = 0;
    if (!ops::rmsnorm_quantize_supported(tw, unit_offset, gated)) {
        std::cerr << label << ": route not admitted\n";
        return 1;
    }
    DeviceContext device;
    if (gated) {
        ops::gated_rmsnorm(tx, tw, tz, ops::GateActivation::Silu, kEps, tref, device.stream);
    } else {
        ops::rmsnorm(tx, tw, kEps, unit_offset, tref, device.stream);
    }
    ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(reference.p), k,
                                          columns, nullptr, reference_q8.p, device.stream,
                                          transposed);
    const auto launch = [&] {
        ops::rmsnorm_quantize(tx, tw, kEps, unit_offset, gated ? &tz : nullptr, tout, q8.data(), k,
                              device.stream, transposed);
    };
    if (replay) {
        DecodeGraphDefinition definition;
        definition.capture(device.stream, launch);
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        graph.launch(device.stream);
    } else {
        launch();
    }
    cuda_synchronize(device.stream);
    const auto stored = from_device<std::uint16_t>(reference, count);
    failures += verify_exact((label + " out").c_str(), from_device<std::uint16_t>(out.data(), count),
                             stored);
    const auto bytes = from_device<std::uint8_t>(q8.data(), q8.bytes());
    failures += verify_exact((label + " q8").c_str(), bytes,
                             from_device<std::uint8_t>(reference_q8, q8.bytes()));
    if (!transposed) {
        failures += verify_exact((label + " q8 host encoding").c_str(), bytes,
                                 host_q8(stored, k, columns));
    }
    failures += out.verify_guards(label + " out");
    failures += q8.verify_guards(label + " q8");
    return failures;
}

int run_case(int d, int rows, int k, bool unit_offset, bool gated, std::uint32_t seed,
             bool replay = false) {
    int failures = run_form(d, rows, k, unit_offset, gated, seed, replay, false);
    if (k % 128 == 0) { failures += run_form(d, rows, k, unit_offset, gated, seed, replay, true); }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // The 27B's hidden rows (the D = 5120 CTA route), decode widths 1..8.
    for (int tokens : {1, 2, 3, 8}) {
        failures += run_case(5120, tokens, 5120, true, false, 7100U + tokens, tokens == 2);
        failures += run_case(5120, tokens, 5120, false, false, 7200U + tokens);
    }
    // The 512..3072 CTA route (Qwen3.6-35B-A3B's 2048 with its unit offset).
    failures += run_case(2048, 3, 2048, true, false, 7301U);
    failures += run_case(1024, 2, 1024, false, false, 7302U);
    failures += run_case(3072, 2, 3072, true, false, 7303U);
    failures += run_case(2048, 2, 2048, false, true, 7304U);
    // The GDN output norm: 48 gated heads of 128 a column of 6144, through the prefetch boundary.
    for (int tokens : {1, 2, 8})
        failures += run_case(128, 48 * tokens, 6144, false, true, 7400U + tokens, tokens == 8);
    failures += run_case(128, 48 * 64, 6144, false, true, 7464U);
    // The one-warp-a-row routes: D = 256 with its unit offset, 64 and 192 plain.
    failures += run_case(256, 24, 1536, true, false, 7501U);
    failures += run_case(64, 32, 2048, false, false, 7502U);
    failures += run_case(192, 4, 768, false, false, 7503U);
    std::cout << (failures == 0 ? "OK" : "FAIL") << " rmsnorm_quantize\n";
    return failures == 0 ? 0 : 1;
}
