#include "core/decode_graph.h"
#include "core/device.h"
#include "core/qtype.h"
#include "ops/linear/gguf/scaled_hadamard.h"
#include "ops/op_tester.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

using Bytes = std::vector<std::uint8_t>;

// Form the represented weights alongside their encoding. Use base-three integers,
// independent of the product's modular byte decoder.
Bytes pack(QType type, std::vector<double>& values) {
    std::mt19937 rng(9143);
    Bytes data;
    if (type == QType::GGUF_TQ1_G) {
        for (std::size_t base = 0; base < values.size(); base += 256) {
            const int s[]          = {int(rng() % 256), int(rng() % 256)};
            constexpr float gain[] = {.62F, .86F, 1.12F, 1.48F};
            const auto digits      = [&](int start, int lanes, int count) {
                for (int j = 0; j < lanes; ++j) {
                    int word = 0, radix = 1;
                    for (int d = 0; d < count; ++d) {
                        const int i = start + d * lanes + j, t = int(rng() % 3);
                        word = 3 * word + t;
                        radix *= 3;
                        const float scale = float(std::exp2((s[i / 128] - 128) / 24.0));
                        values[base + i]  = (t - 1) * (gain[i / 16 % 4] * scale);
                    }
                    data.push_back(std::uint8_t((word * 256 + radix - 1) / radix));
                }
            };
            digits(0, 32, 5);
            digits(160, 16, 5);
            digits(240, 4, 4);
            data.insert(data.end(), 4, 0xe4);
            for (int code : s) { data.push_back(std::uint8_t(code)); }
        }
        return data;
    }
    for (std::size_t base = 0; base < values.size(); base += 32) {
        data.insert(data.end(), {0, 0x30}); // d = 1/8
        if (type == QType::GGUF_Q8_0) {
            for (int j = 0; j < 32; ++j) {
                const int v = int(rng() % 256) - 128;
                data.push_back(std::uint8_t(v));
                values[base + j] = v / 8.0;
            }
        } else {
            const bool affine = type == QType::GGUF_Q4_1;
            if (affine) { data.insert(data.end(), {0, 0xba}); } // m = -3/4
            for (int j = 0; j < 16; ++j) {
                const int lo = int(rng() % 16), hi = int(rng() % 16);
                data.push_back(std::uint8_t(lo + 16 * hi));
                values[base + j]      = lo / 8.0 - (affine ? .75 : 1.);
                values[base + 16 + j] = hi / 8.0 - (affine ? .75 : 1.);
            }
        }
    }
    return data;
}

double sign(int i, int j) { return std::popcount(unsigned(i & j)) % 2 ? -1. : 1.; }

// FP32 forward error in butterflies and the longest (19968-term) dot product.
constexpr ReductionCriterion fp32_error{1.e-5, 1.e-6, 2.e-5};

int check(QType type, int k, int block, int t, int n = 7) {
    const std::string label = "scaled Hadamard type=" + std::to_string(int(type)) +
                              " K=" + std::to_string(k) + " T=" + std::to_string(t);
    const bool ternary      = type == QType::GGUF_TQ1_G;
    const int stride        = n + 3;
    std::vector<double> matrix(n * k), expected(t * stride, -37.);
    auto data = to_device(pack(type, matrix));
    std::vector<float> factors(k), gains(n), x(t * k);
    fill_uniform(factors, 42, -1.1F, 1.4F);
    fill_uniform(gains, 103, -.5F, .8F);
    fill_uniform(x, 101, -.7F, .6F);
    round_to_bf16(x);
    auto input = to_device_bf16(x), in = to_device(factors), out = to_device(gains);
    auto y = to_device(std::vector<float>(t * stride, -37.F));
    Weight w;
    w.layout = QuantLayout::GgufBlocks;
    w.qtype  = type;
    w.qdata  = data.p;
    w.n      = n;
    w.k      = k;
    const ScaledHadamard scales{static_cast<const float*>(in.p),
                                ternary ? static_cast<const float*>(out.p) : nullptr, block};
    WorkspaceArena work(ops::detail::scaled_project_bytes(w, t));
    DeviceContext device;
    const auto launch = [&] {
        ops::detail::scaled_project(w, scales, static_cast<const __nv_bfloat16*>(input.p), t,
                                    static_cast<float*>(y.p), stride, work, device.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (t == 8) {
        definition.capture(device.stream, launch);
        graph.instantiate(definition);
        graph.launch(device.stream);
    } else {
        launch();
    }
    // Compute diagonal * W * H * diagonal * x in double by the Sylvester definition.
    std::vector<double> rotated(k);
    for (int c = 0; c < t; ++c) {
        for (int i = 0; i < k; ++i) {
            double sum = 0;
            for (int j = 0; j < block; ++j) {
                const int at = i / block * block + j;
                sum += sign(i % block, j) * factors[at] * x[c * k + at];
            }
            rotated[i] = sum / std::sqrt(block);
        }
        for (int r = 0; r < n; ++r) {
            double sum = 0;
            for (int i = 0; i < k; ++i) { sum += matrix[r * k + i] * rotated[i]; }
            expected[c * stride + r] = ternary ? sum * gains[r] : sum;
        }
    }
    cuda_synchronize(device.stream);
    const auto got = from_device_f32(y, expected.size());
    std::vector<double> actual, ref;
    for (int i = 0; i < t * stride; ++i) {
        if (i % stride < n) {
            actual.push_back(got[i]);
            ref.push_back(expected[i]);
        } else if (got[i] != -37.) {
            return 1;
        }
    }
    int failures = verify_reduction(label, actual, ref, fp32_error);
    if (type != QType::GGUF_Q4_1) { return failures; }
    const std::vector<std::int32_t> ids{n - 1, 0, n - 1};
    auto tokens = to_device(ids);
    std::vector<double> embedding(ids.size() * k);
    for (std::size_t c = 0; c < ids.size(); ++c) {
        for (int i = 0; i < k; ++i) {
            double sum = 0;
            for (int j = 0; j < block; ++j) {
                sum += sign(i % block, j) * matrix[ids[c] * k + i / block * block + j];
            }
            embedding[c * k + i] = sum / std::sqrt(block) * factors[i];
        }
    }
    DeviceBuffer rows(embedding.size() * 4), draft(embedding.size() * 2);
    for (const bool bf16 : {false, true}) {
        ops::detail::scaled_embed(w, scales, static_cast<const int*>(tokens.p), int(ids.size()),
                                  bf16 ? nullptr : static_cast<float*>(rows.p),
                                  bf16 ? static_cast<__nv_bfloat16*>(draft.p) : nullptr,
                                  device.stream);
    }
    cuda_synchronize(device.stream);
    failures += verify_reduction(label + " embedding", from_device_f32(rows, embedding.size()),
                                 embedding, fp32_error);
    failures += verify_reduction(label + " draft", from_device_bf16(draft, embedding.size()),
                                 embedding, {1.85e-3, 1.e-5, kBf16GrossRelativeFloor});
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) { return 77; }
    int failures = 0;
    for (int t : {1, 2, 3, 8, 31, 32, 33}) { failures += check(QType::GGUF_TQ1_G, 6656, 512, t); }
    failures += check(QType::GGUF_TQ1_G, 512, 512, 3, 4097);
    failures += check(QType::GGUF_TQ1_G, 512, 512, 7, 4097);
    failures += check(QType::GGUF_TQ1_G, 19968, 512, 1);
    failures += check(QType::GGUF_TQ1_G, 4096, 512, 34, 2049); // partial second slab
    failures += check(QType::GGUF_Q8_0, 6656, 512, 33);
    failures += check(QType::GGUF_Q8_0, 6656, 512, 8);
    failures += check(QType::GGUF_Q4_0, 2048, 1024, 1);
    failures += check(QType::GGUF_Q4_1, 6656, 512, 1);
    failures += check(QType::GGUF_Q4_1, 4096, 4096, 33);
    return failures ? 1 : 0;
}
