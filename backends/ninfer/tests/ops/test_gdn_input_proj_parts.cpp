// The GDN input projection's part form over BF16 and row-split parts: a tensor-parallel rank's q,
// k, value and z rows, each its own device object of any of those formats; and over GGUF parts
// beside BF16 ones, as mixed-format GGUFs store them. Oracle: each output row is the FP64 product
// of its part's decoded row; the output is BF16. One column writes a part's rows in place; wider
// calls reach rows inside the q/k/value plane through a copy.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ops/direct_bf16_weight.h"
#include "ops/gguf_q8_0_weight.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
namespace qw  = test::quantized_weight;
namespace bfw = test::direct_bf16_weight;

constexpr test::ReductionCriterion kCriterion{1.0 / 256.0, 0.0, test::kBf16GrossRelativeFloor};
// GGUF parts, and ternary ones on the integer route, quantise x to int8 per token and 32- or 64-k
// group: the A8 activation allowance of the Linear suites.
constexpr test::ReductionCriterion kA8Criterion{0.04, 0.0, 0.06};
constexpr std::int32_t kHidden = 2048;

struct Part {
    std::vector<double> logical; // [n, kHidden]
    DeviceBuffer device;
    ops::ProjectionPart part;

    Part(QType qtype, std::int32_t n, std::uint32_t seed, std::int32_t output, std::int32_t row) {
        logical.resize(static_cast<std::size_t>(n) * kHidden);
        part.output = output;
        part.row    = row;
        if (qtype == QType::BF16) {
            const bfw::HostWeight host = bfw::make_patterned(n, kHidden, seed);
            for (std::size_t i = 0; i < host.bits.size(); ++i) {
                logical[i] = test::bf16_to_f32(host.bits[i]);
            }
            device = DeviceBuffer(host.bits.size() * sizeof(std::uint16_t));
            device.copy_from_host(host.bits.data(), device.bytes);
            part.weight = host.device_weight(device.p);
            return;
        }
        if (qtype == QType::GGUF_Q8_0) {
            const test::gguf_q8_0::HostWeight host(n, kHidden, seed);
            logical = host.logical;
            device  = DeviceBuffer(host.payload.size());
            device.copy_from_host(host.payload.data(), device.bytes);
            part.weight = host.device_weight(device.p);
            return;
        }
        const qw::PackedWeight host =
            qw::make_patterned_weight(qtype, n, kHidden, seed,
                                      {qw::RowSplitScalePattern::Small, qw::RowSplitCodePattern::Hashed});
        for (std::int32_t r = 0; r < n; ++r) {
            for (std::int32_t column = 0; column < kHidden; ++column) {
                logical[static_cast<std::size_t>(r) * kHidden + column] =
                    qw::logical_weight_fp64(host, r, column);
            }
        }
        device = DeviceBuffer(host.payload.size());
        device.copy_from_host(host.payload.data(), device.bytes);
        part.weight = host.device_weight(device.p);
    }
};

struct PartSpec {
    QType qtype;
    std::int32_t n;
    std::uint32_t seed;
    std::int32_t output;
    std::int32_t row;
};

// A rank's 4 key heads of 128 (q and k 512 rows), 12 value heads (1536 rows in two parts) and z
// (two parts), through the parts' one policy.
int run_parts(const char* title, std::span<const PartSpec> specs, ops::LinearPolicy policy) {
    std::vector<Part> parts;
    parts.reserve(specs.size());
    for (const PartSpec& spec : specs) {
        parts.emplace_back(spec.qtype, spec.n, spec.seed, spec.output, spec.row);
    }
    constexpr std::int32_t kQkv = 2560;
    constexpr std::int32_t kZ   = 1536;
    ops::PartProjectionWeights weights;
    weights.policy = policy;
    for (const Part& part : parts) { weights.parts.push_back(part.part); }

    constexpr std::int32_t kMaxT = 65;
    std::vector<std::uint16_t> x_bits(static_cast<std::size_t>(kHidden) * kMaxT);
    for (std::size_t i = 0; i < x_bits.size(); ++i) {
        const std::uint64_t mixed = qw::detail::mix64(0x6d0ULL << 32 | i);
        x_bits[i] = test::f32_to_bf16(static_cast<float>(static_cast<int>(mixed & 0xffU) - 128) *
                                      (1.0F / 256.0F));
    }
    std::vector<double> qkv_reference(static_cast<std::size_t>(kQkv) * kMaxT);
    std::vector<double> z_reference(static_cast<std::size_t>(kZ) * kMaxT);
    for (const Part& part : parts) {
        auto& reference      = part.part.output == 0 ? qkv_reference : z_reference;
        const std::int32_t n = part.part.output == 0 ? kQkv : kZ;
        for (std::int32_t t = 0; t < kMaxT; ++t) {
            for (std::int32_t r = 0; r < part.part.weight.n; ++r) {
                double sum = 0.0;
                for (std::int32_t column = 0; column < kHidden; ++column) {
                    sum +=
                        part.logical[static_cast<std::size_t>(r) * kHidden + column] *
                        test::bf16_to_f32(x_bits[static_cast<std::size_t>(t) * kHidden + column]);
                }
                reference[static_cast<std::size_t>(t) * n + part.part.row + r] = sum;
            }
        }
    }

    DeviceBuffer x_device(x_bits.size() * sizeof(std::uint16_t));
    x_device.copy_from_host(x_bits.data(), x_device.bytes);
    DeviceBuffer qkv_device(static_cast<std::size_t>(kQkv) * kMaxT * sizeof(std::uint16_t));
    DeviceBuffer z_device(static_cast<std::size_t>(kZ) * kMaxT * sizeof(std::uint16_t));
    WorkspaceArena workspace(std::max<std::size_t>(
        ops::gdn_input_proj_workspace_capacity_bytes(weights, 1, kMaxT), 256));

    int failures = 0;
    for (const std::int32_t t : {1, 2, 7, 9, 33, 65}) {
        for (const bool replay : {false, true}) {
            const std::string label =
                std::string(title) + " T=" + std::to_string(t) + (replay ? " graph" : "");
            Tensor x(x_device.p, DType::BF16, {kHidden, t});
            Tensor qkv(qkv_device.p, DType::BF16, {kQkv, t});
            Tensor z(z_device.p, DType::BF16, {kZ, t});
            qkv_device.fill(0xff);
            z_device.fill(0xff);
            workspace.reset();
            workspace.reset_peak();
            DeviceContext context;
            const auto launch = [&] {
                ops::gdn_input_proj(x, weights, qkv, z, workspace, context.stream);
            };
            test::cuda_check(cudaDeviceSynchronize(), "finish setup");
            if (replay) {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable graph;
                definition.capture(context.stream, launch);
                graph.instantiate(definition);
                graph.launch(context.stream);
            } else {
                launch();
            }
            test::cuda_check(cudaStreamSynchronize(context.stream), "project parts");
            if (workspace.used() != 0 ||
                workspace.peak_used() >
                    ops::gdn_input_proj_workspace_capacity_bytes(weights, t, t)) {
                std::cerr << label << ": workspace query/execution mismatch\n";
                ++failures;
            }
            std::vector<std::uint16_t> qkv_bits(static_cast<std::size_t>(kQkv) * t);
            std::vector<std::uint16_t> z_bits(static_cast<std::size_t>(kZ) * t);
            qkv_device.copy_to_host(qkv_bits.data(), qkv_bits.size() * sizeof(std::uint16_t));
            z_device.copy_to_host(z_bits.data(), z_bits.size() * sizeof(std::uint16_t));
            // Every part by its own format's criterion.
            for (std::size_t p = 0; p < parts.size(); ++p) {
                const auto& part      = parts[p].part;
                const bool qkv_part   = part.output == 0;
                const auto& bits      = qkv_part ? qkv_bits : z_bits;
                const auto& reference = qkv_part ? qkv_reference : z_reference;
                const std::size_t n   = qkv_part ? kQkv : kZ;
                std::vector<double> got, want;
                for (std::int32_t column = 0; column < t; ++column) {
                    for (std::int32_t row = part.row; row < part.row + part.weight.n; ++row) {
                        const std::size_t at = static_cast<std::size_t>(column) * n + row;
                        got.push_back(test::bf16_to_f32(bits[at]));
                        want.push_back(reference[at]);
                    }
                }
                const bool a8 = is_gguf(part.weight.qtype) || policy != ops::LinearPolicy::A16Only;
                failures += test::verify_reduction(label + " part " + std::to_string(p), got, want,
                                                   a8 ? kA8Criterion : kCriterion);
            }
        }
    }
    std::cout << (failures == 0 ? "OK " : "FAIL ") << title << '\n';
    return failures;
}

} // namespace

int main() {
    if (test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        // Parts of mixed formats, one ternary.
        constexpr std::array<PartSpec, 6> kMixed{{{QType::Q4_G64_FP16, 512, 11U, 0, 0},
                                                  {QType::Q5_G64_FP16, 512, 13U, 0, 512},
                                                  {QType::BF16, 768, 17U, 0, 1024},
                                                  {QType::Q6_G64_FP16, 768, 19U, 0, 1792},
                                                  {QType::Q8_G32_FP16, 768, 23U, 1, 0},
                                                  {QType::T2_G128_FP16, 768, 29U, 1, 768}}};
        // Every part ternary: under the integer policy they read one quantisation of x inside the
        // small-T band (2048 is no registered input width, so past it the A16 route answers).
        constexpr std::array<PartSpec, 6> kTernary{{{QType::T2_G128_FP16, 512, 31U, 0, 0},
                                                    {QType::T2_G128_FP16, 512, 37U, 0, 512},
                                                    {QType::T2_G128_FP16, 768, 41U, 0, 1024},
                                                    {QType::T2_G128_FP16, 768, 43U, 0, 1792},
                                                    {QType::T2_G128_FP16, 768, 47U, 1, 0},
                                                    {QType::T2_G128_FP16, 768, 53U, 1, 768}}};
        // GGUF q, k and value rows beside BF16 z rows, and the other way round; the blocks quantize
        // x to int8 as llama.cpp does.
        constexpr std::array<PartSpec, 3> kBlocksAndGate{{{QType::GGUF_Q8_0, 1024, 59U, 0, 0},
                                                          {QType::GGUF_Q8_0, 1536, 61U, 0, 1024},
                                                          {QType::BF16, 1536, 67U, 1, 0}}};
        constexpr std::array<PartSpec, 4> kBlocksAndRows{{{QType::BF16, 512, 71U, 0, 0},
                                                          {QType::GGUF_Q8_0, 512, 73U, 0, 512},
                                                          {QType::BF16, 1536, 79U, 0, 1024},
                                                          {QType::GGUF_Q8_0, 1536, 83U, 1, 0}}};
        int failures = 0;
        failures += run_parts("gdn_input_proj blocks beside a BF16 gate", kBlocksAndGate,
                              ops::LinearPolicy::A16Only);
        failures += run_parts("gdn_input_proj blocks beside BF16 rows", kBlocksAndRows,
                              ops::LinearPolicy::A16Only);
        failures += run_parts("gdn_input_proj native parts", kMixed, ops::LinearPolicy::A16Only);
        failures += run_parts("gdn_input_proj ternary parts", kTernary, ops::LinearPolicy::A16Only);
        failures +=
            run_parts("gdn_input_proj ternary parts A8", kTernary, ops::LinearPolicy::AllowA8Int);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gdn_input_proj native parts: " << error.what() << '\n';
        return 1;
    }
}
