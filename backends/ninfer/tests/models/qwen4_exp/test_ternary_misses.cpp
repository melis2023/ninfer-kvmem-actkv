// The CPU's products of TernaryNet's routed experts in the expert-miss service (qwen4_exp
// ExpertMisses): T3_2 gates and ups, and downs of which every other expert's is the longer P5_1.
// A narrow call of one or four tokens leaves every missing expert to the CPU (a CPU share of 1);
// each product is compared with FP64 from the definition of the blocks (ops/ternary_blocks.h).
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "cuda_availability.h"
#include "models/qwen4_exp/expert_misses.h"
#include "ops/ternary_blocks.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "largest_error.h"

#include <cuda_runtime.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

// Qwen4-35B-A3B's experts.
constexpr int kHidden = 2048, kWidth = 512, kTop = 8, kExperts = 16;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Matrix {
    std::unique_ptr<PinnedHostBuffer> bytes;
    std::vector<double> values; // [rows, k]

    Matrix(bool p51, int rows, int k, std::mt19937& random) {
        const int width = p51 ? 128 : 512, size = p51 ? 40 : 108, blocks = rows * (k / width);
        bytes = std::make_unique<PinnedHostBuffer>(std::size_t(blocks) * size);
        values.resize(std::size_t(rows) * k);
        auto* block = static_cast<std::uint8_t*>(bytes->data());
        for (int b = 0; b < blocks; ++b, block += size) {
            for (int i = 0; i < size; ++i) { block[i] = std::uint8_t(random()); }
            double* const out = values.data() + std::size_t(b) * width;
            if (p51) {
                const auto scale = std::uint16_t(0x1800 | (random() & 0x3ff)); // 2^-9 to 2^-8
                std::memcpy(block + 38, &scale, 2);
                test::p5_1_values(block, out);
            } else {
                test::random_t3_2_scales(block, t3_2_grid, 0.002F, random);
                test::t3_2_values(block, t3_2_grid, out);
            }
        }
    }

    [[nodiscard]] std::vector<double> times(const std::vector<double>& x) const {
        std::vector<double> out(values.size() / x.size(), 0.0);
        for (std::size_t r = 0; r < out.size(); ++r) {
            for (std::size_t c = 0; c < x.size(); ++c) {
                out[r] += values[r * x.size() + c] * x[c];
            }
        }
        return out;
    }
};

void products(DeviceContext& device, int tokens) {
    const std::string label = std::to_string(tokens) + " tokens";
    std::mt19937 random(7100u + unsigned(tokens));
    MissLayer layer;
    layer.rank                    = 0;
    layer.experts                 = kExperts;
    layer.top                     = kTop;
    const std::array<int, 3> rows = {kWidth, kWidth, kHidden}, ks = {kHidden, kHidden, kWidth};
    std::array<std::vector<Matrix>, 3> matrices;
    P51Experts p51{.bytes = std::int64_t(kWidth / 128) * 40 * kHidden, .mask = {}};
    for (int e = 0; e < kExperts; ++e) { p51.mask.push_back(e % 2); }
    for (std::size_t p = 0; p < 3; ++p) {
        auto& projection        = layer.projections[p];
        projection.format       = QType::GGUF_T3_2;
        projection.row_bytes    = std::int64_t(ks[p] / 512) * 108;
        projection.rows         = rows[p];
        projection.k            = ks[p];
        projection.expert_bytes = projection.row_bytes * rows[p];
        if (p == 2) { projection.p51 = p51; }
        for (int e = 0; e < kExperts; ++e) {
            matrices[p].emplace_back(p == 2 && p51.has(std::size_t(e)), rows[p], ks[p], random);
            projection.host.push_back(matrices[p].back().bytes->data());
        }
    }
    DeviceBuffer gate_table(kExperts * sizeof(void*)); // no expert is cached
    gate_table.fill(0);
    layer.gate_table = static_cast<const void* const*>(gate_table.p);

    std::vector<std::int32_t> routed;
    std::vector<std::vector<double>> inputs;
    std::vector<std::uint16_t> words;
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < kTop; ++i) { routed.push_back((3 * t + i) % kExperts); }
        inputs.emplace_back();
        for (int i = 0; i < kHidden; ++i) {
            const float value = float(int(random() % 255) - 127) / 64.0F; // exact in BF16
            inputs.back().push_back(value);
            words.push_back(std::uint16_t(std::bit_cast<std::uint32_t>(value) >> 16));
        }
    }
    DeviceBuffer ids(routed.size() * 4), input(words.size() * 2);
    ids.copy_from_host(routed.data(), ids.bytes);
    input.copy_from_host(words.data(), input.bytes);

    MissOptions options;
    options.cpu_share   = 1.0;
    options.cpu_threads = 2;
    std::vector<MissLayer> layers;
    layers.push_back(std::move(layer));
    ExpertMisses misses(device, std::move(layers), std::vector<std::filesystem::path>{}, options,
                        nullptr);
    const Tensor routes(ids.p, DType::I32, {kTop, tokens});
    const Tensor m(input.p, DType::BF16, {kHidden, tokens});
    const auto call = misses.begin(0, routes, m, tokens, ops::GgufMoeWeights{}, device.stream);
    misses.await(0, device.stream);
    device.synchronize();
    misses.raise_failure();
    require(*call.count == kTop * tokens,
            label + ": the CPU computes every pair, " + std::to_string(*call.count) + " of them");
    std::vector<int> seen(routed.size(), 0);
    double worst = 0.0;
    for (std::int32_t i = 0; i < *call.count; ++i) {
        const std::int32_t pair = call.pairs[i];
        require(pair >= 0 && pair < kTop * tokens && seen[std::size_t(pair)]++ == 0,
                label + ": a product names a pair of its own");
        const auto e  = std::size_t(routed[std::size_t(pair)]);
        const auto& x = inputs[std::size_t(pair / kTop)];
        auto middle   = matrices[0][e].times(x);
        const auto up = matrices[1][e].times(x);
        for (std::size_t r = 0; r < middle.size(); ++r) {
            middle[r] = middle[r] / (1.0 + std::exp(-middle[r])) * up[r];
        }
        const auto expected = matrices[2][e].times(middle);
        double error = 0.0, norm = 0.0;
        for (std::size_t r = 0; r < expected.size(); ++r) {
            const double d = call.products[std::size_t(i) * expected.size() + r] - expected[r];
            error += d * d;
            norm += expected[r] * expected[r];
        }
        require(norm > 0.0, label + ": the products are not zero");
        ninfer::test::keep_largest(worst, std::sqrt(error / norm));
    }
    // The activations' eight bits leave under 1% of the norm; another expert's matrix, 141%.
    require(worst < 0.03, label + ": relative error " + std::to_string(worst));
    std::cout << label << ": relative error " << worst << " at most\n";
}

int run() {
    int count                = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (test::cuda_unavailable(status) || (status == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    DeviceContext device;
    RankBinding bind(device, 0);
    for (const int tokens : {1, 4}) { products(device, tokens); }
    std::cout << "PASS ternary expert misses\n";
    return 0;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
