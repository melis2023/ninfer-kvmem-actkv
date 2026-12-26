// Dense token-major Q5_K groups against the existing routed product, including the last
// partial tile of columns. Compare the bits before any conversion of the FP32 output.
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/grouped_q5.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
namespace gguf = ops::gguf;

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

void compare(int groups, int rows, int k, std::mt19937& rng) {
    const auto block = gguf_block_shape(QType::GGUF_Q5_K);
    const int stride = k / block.elements * block.bytes;
    std::vector<std::uint8_t> weights(groups * rows * stride);
    for (auto& byte : weights) { byte = static_cast<std::uint8_t>(rng()); }
    for (std::size_t i = 0; i < weights.size(); i += block.bytes) {
        const __half scales[] = {__float2half(0.02f), __float2half(0.01f)};
        std::memcpy(weights.data() + i, scales, sizeof(scales));
    }
    DeviceBuffer bank(weights.size()), pointers(groups * sizeof(void*));
    bank.copy_from_host(weights.data(), weights.size());
    std::vector<const void*> bases(groups);
    for (int g = 0; g < groups; ++g) {
        bases[g] = static_cast<const std::uint8_t*>(bank.p) + g * rows * stride;
    }
    pointers.copy_from_host(bases.data(), pointers.bytes);
    const gguf::MoeTable table{static_cast<const void* const*>(pointers.p), stride, rows, k};
    std::vector<float> input(groups * 8 * k);
    std::uniform_real_distribution<float> values(-1.f, 1.f);
    for (auto& x : input) { x = values(rng); }
    DeviceBuffer x(input.size() * sizeof(float));
    x.copy_from_host(input.data(), x.bytes);
    for (int t = 1; t <= 8; ++t) {
        const int pairs = t * groups;
        std::vector<std::int32_t> ids(pairs);
        for (int i = 0; i < pairs; ++i) { ids[i] = i % groups; }
        DeviceBuffer indices(pairs * sizeof(std::int32_t)),
            routes(gguf::moe_routing_bytes(groups, pairs));
        indices.copy_from_host(ids.data(), indices.bytes);
        const auto routing = gguf::moe_sort_routes(static_cast<const std::int32_t*>(indices.p),
                                                   pairs, groups, routes.p, nullptr);
        DeviceBuffer activation(gguf::vector_activation_bytes(k, pairs));
        gguf::quantize_vector_activation_f32(static_cast<const float*>(x.p), k, pairs, nullptr,
                                             nullptr, activation.p, nullptr);
        DeviceBuffer output(rows * pairs * sizeof(float));
        gguf::MoeOutput out;
        out.f32 = static_cast<float*>(output.p);
        std::vector<std::uint32_t> expected(rows * pairs), got(rows * pairs);
        const int chunk = t == 1 ? 1 : t == 2 ? 2 : t <= 4 ? 4 : 8;
        gguf::moe_vector_product(gguf::GgmlType::Q5_K, table, routing, groups, 1, 1, activation.p,
                                 pairs, out, chunk, nullptr);
        output.copy_to_host(expected.data(), output.bytes);
        const auto run = [&](const gguf::MoeTable& shape, int count, int tokens) {
            return gguf::try_grouped_q5(shape, count, tokens, activation.p, out.f32, nullptr);
        };
        require(!run(table, groups, t), "missing key must fall back");
        for (const std::string name : {"four", "eight"}) {
            const ops::DeviceRouteForce force(gguf::kGroupedQ5Key, name);
            output.fill(0xff);
            const bool ran = run(table, groups, t);
            require(ran == (t > 1 && rows % (name == "four" ? 4 : 16) == 0), "unexpected dispatch");
            if (ran) {
                output.copy_to_host(got.data(), output.bytes);
                require(got == expected, name + " mismatch at groups=" + std::to_string(groups) +
                                             " rows=" + std::to_string(rows) +
                                             " K=" + std::to_string(k) + " T=" + std::to_string(t));
            }
            if (t == 2) {
                auto bad = table;
                bad.row_bytes += block.bytes;
                require(!run(bad, groups, t), "padded stride");
                bad = table;
                bad.k -= 32;
                require(!run(bad, groups, t), "partial block");
                require(!run(table, 0, t) && !run(table, 65536, t) && !run(table, groups, 9),
                        "invalid grid or width");
                require(ops::device_route_schedule("gguf_moe_columns/q5_k/whole/up", 4) == "one",
                        "grouped override leaked to sparse route");
            }
        }
    }
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    const auto saved = ninfer::ops::installed_device_route_profile();
    try {
        auto profile = std::make_shared<ninfer::ops::DeviceRouteProfile>();
        profile->routes["gguf_moe_columns/q5_k/whole/up"] = {{8, "one"}};
        ninfer::ops::install_device_route_profile(profile);
        std::mt19937 rng(832);
        for (int groups : {1, 4, 8, 16}) {
            for (int rows : {128, 512, 1024}) {
                for (int k : {256, 1024, 4096}) { compare(groups, rows, k, rng); }
            }
        }
        compare(3, 48, 1280, rng);
        compare(3, 124, 768, rng);
        compare(3, 127, 1024, rng);
        ninfer::ops::install_device_route_profile(saved);
        std::cout << "grouped Q5_K: bit-exact\n";
        return 0;
    } catch (const std::exception& error) {
        ninfer::ops::install_device_route_profile(saved);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
