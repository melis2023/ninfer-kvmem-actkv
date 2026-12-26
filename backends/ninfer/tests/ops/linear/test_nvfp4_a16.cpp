#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "ops/common/device_route.h"
#include "ops/common/device_tier.h"
#include "ops/linear/nvfp4/nvfp4_general_routes.h"
#include "ops/linear/linear_test_common.h"
#include "ops/linear_swiglu/q4cublas/cublas_prefill_gate.h"
#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

int test_nvfp4_pairs();

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

int run_nvfp4_a16() {
    std::vector<Invocation> invocations;
    for (int t = 1; t <= 33; ++t) invocations.push_back({t});
    for (int t : {63, 64, 65, 95, 96, 97, 127, 128, 129, 512, 1024}) invocations.push_back({t});
    for (int t : {3, 7, 11, 15, 19, 23, 27, 31, 33})
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    invocations.push_back({1, CallForm::A16Convenience});
    invocations.push_back({33, CallForm::Policy, ops::LinearPolicy::AllowA8});
    int failures = 0;
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {14336, 5120, 701U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {16384, 5120, 703U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {34816, 5120, 704U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 6144, 705U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 17408, 707U, Comparison::SampledRows, true, invocations});
    for (auto [n, k] : {std::pair{14336, 5120}, std::pair{16384, 5120}, std::pair{34816, 5120},
                        std::pair{5120, 6144}, std::pair{5120, 17408}}) {
        failures += verify_workspace_envelopes(QType::NVFP4, n, k);
    }

    // Every valid scale word, 0x00 through 0x7E, under a divisor that is not a power of two. A
    // production artifact's scales reach 0x7E; the default fixture's eight small words stay at the
    // bottom of the exponent range. The widths add the boundaries a speculative round or a prompt
    // chunk puts in front of each route table's kernels. The route tables run different kernels
    // with different K splits, so each answers to the oracle on its own: this test runs the device
    // profile's table, its legacy_routes and unified_routes variants run each table.
    const WeightGenerator valid_scale_words = [](std::int32_t n, std::int32_t k,
                                                 std::uint32_t seed) {
        return make_nvfp4_weight(n, k, seed, 0.1F, /*wide_scale_range=*/true);
    };
    std::vector<Invocation> wide_invocations;
    for (int t : {1,  2,  3,  4,   5,   6,   7,   8,   9,   12,  15,  16,  17,  24,  32,  48,  63,
                  64, 65, 96, 104, 105, 106, 107, 108, 112, 120, 127, 128, 129, 130, 512, 1024}) {
        wide_invocations.push_back({t});
    }
    for (const auto [n, k, seed] : {std::tuple{14336, 5120, 7301U}, std::tuple{16384, 5120, 7303U},
                                    std::tuple{34816, 5120, 7307U}, std::tuple{5120, 6144, 7311U},
                                    std::tuple{5120, 17408, 7309U}}) {
        failures +=
            run_shape("NVFP4_A16 valid scale words", ActivationCompute::A16, valid_scale_words,
                      {n, k, seed, Comparison::SampledRows, false, wide_invocations});
    }
    return failures;
}

// Muse Glimmer writes its projections into FP32. Test the attention output into BF16 too.
// These are the routes this card's profile names; run_nvfp4_general_routes takes each by name.
int run_nvfp4_a16_static_k() {
    std::vector<Invocation> invocations;
    // Cover a full gate/up plane and a prompt with one more token in a partial tile.
    for (int t : {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 24, 25, 31, 32, 33, 40, 41, 48, 49, 56, 57,
                  63, 64, 65, 129, 512, 513}) {
        invocations.push_back({t});
    }
    for (int t : {1, 2, 8, 16}) {
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    }
    struct Projection {
        std::int32_t n;
        std::int32_t k;
        std::uint32_t seed;
        DType out;
    };
    int failures = 0;
    for (const Projection projection :
         {Projection{8704, 6656, 751U, DType::FP32}, Projection{6656, 4096, 753U, DType::FP32},
          Projection{39936, 6656, 755U, DType::FP32}, Projection{6656, 19968, 757U, DType::FP32},
          Projection{6656, 4096, 759U, DType::BF16}}) {
        failures += run_shape("NVFP4_A16 static K", ActivationCompute::A16, make_nvfp4_weight,
                              {projection.n, projection.k, projection.seed,
                               Comparison::SampledRows, true, invocations,
                               ActivationSigns::Centered, projection.out});
    }
    // A SwiGLU product into the down projection: every activation of one sign.
    failures += run_shape("NVFP4_A16 static K", ActivationCompute::A16, make_nvfp4_weight,
                          {6656, 19968, 761U, Comparison::SampledRows, false, invocations,
                           ActivationSigns::Biased, DType::FP32});
    return failures;
}

// Every device-profile route of the runtime-shape products (nvfp4_general_routes.h) at the widths
// it serves, over a static and a runtime K, into FP32 and BF16.
int run_nvfp4_general_routes() {
    if (ops::current_device_pre_turing() || ops::turing_shapes_here()) { return 0; }
    struct Projection {
        std::int32_t n, k;
        std::uint32_t seed;
        DType out;
    };
    int failures = 0;
    for (const Projection projection :
         {Projection{6656, 4096, 771U, DType::FP32}, Projection{8704, 6656, 773U, DType::FP32},
          Projection{6656, 19968, 775U, DType::FP32}, Projection{7168, 5120, 777U, DType::FP32},
          Projection{7168, 5120, 779U, DType::BF16}, Projection{4608, 2560, 781U, DType::FP32}}) {
        const auto& mid     = ops::detail::nvfp4_general_shape(projection.n, projection.k, false);
        const auto& prefill = ops::detail::nvfp4_general_shape(projection.n, projection.k, true);
        const auto run      = [&](std::string_view key, const char* schedule,
                             std::initializer_list<int> widths) {
            const ops::DeviceRouteForce force(std::string(key), schedule);
            std::vector<Invocation> invocations;
            for (const int t : widths) { invocations.push_back({t}); }
            failures += run_shape(schedule, ActivationCompute::A16, make_nvfp4_weight,
                                  {projection.n, projection.k, projection.seed,
                                   Comparison::SampledRows, false, invocations,
                                   ActivationSigns::Centered, projection.out});
        };
        run(mid.mid, "c24", {17, 23, 24, 25});
        run(mid.mid, "c32", {17, 25, 32, 33});
        run(mid.mid, "c40", {32, 33, 40, 41});
        run(mid.mid, "c48", {33, 41, 48, 49});
        run(mid.mid, "c56", {33, 49, 56, 57});
        run(mid.mid, "c64", {33, 57, 63, 64});
        run(prefill.prefill, "packed", {129, 192, 255, 256, 513, 1024});
        // BF16 rows through cuBLAS: a slab, several of them, and the kernels below the floor. The
        // route takes the shapes it was measured on and leaves the kernels to every other one.
        const bool measured = !prefill.cublas.empty() && prefill.rows == projection.n &&
                              prefill.k == projection.k;
        {
            const ops::DeviceRouteForce force(std::string(prefill.cublas), "bf16");
            const auto takes = [&](std::int32_t rows, std::int32_t last) {
                return ops::detail::nvfp4_cublas_exact_takes(rows, projection.k, 1, last);
            };
            if (takes(projection.n, 129) != measured || takes(projection.n, 128) ||
                takes(projection.n / 2, 4096)) {
                std::cerr << projection.n << 'x' << projection.k
                          << ": cuBLAS takes other calls than its shapes' past 128 columns\n";
                ++failures;
            }
        }
        if (measured) { run(prefill.cublas, "bf16", {128, 129, 256, 513, 1024}); }
    }
    return failures;
}

// Slabs of a matrix's rows side by side in one output, as Muse Glimmer's MLP takes a slab of its
// gate rows and the same up rows (nvfp4_cublas_exact with a first row and a leading dimension of
// its own), against the FP64 product of the decoded codes; and the room such a call asks for.
int run_nvfp4_cublas_slabs() {
    if (ops::current_device_pre_turing() || ops::turing_shapes_here()) { return 0; }
    constexpr std::int32_t half = 384, n = 2 * half, k = 640, t = 150;
    int failures = 0;
    for (const DType dtype : {DType::FP32, DType::BF16}) {
        const auto fixture = make_nvfp4_weight(n, k, 791U, 0.3F, true);
        DeviceBuffer payload(fixture.payload.size());
        payload.copy_from_host(fixture.payload.data(), payload.bytes);
        const Weight weight = fixture.device_weight(payload.p);
        std::vector<std::uint16_t> bits(std::size_t(k) * t);
        std::vector<float> x(bits.size());
        for (std::size_t i = 0; i < bits.size(); ++i) {
            bits[i] = test::f32_to_bf16(std::sin(float(i) * 0.7F) * (1.0F + float(i % 11)));
            x[i]    = test::bf16_to_f32(bits[i]);
        }
        DeviceBuffer rows(bits.size() * 2);
        rows.copy_from_host(bits.data(), rows.bytes);
        // The products and the sums of their terms' magnitudes, which bound the rounding of a sum.
        std::vector<float> weights(std::size_t(n) * k);
        for (std::int32_t row = 0; row < n; ++row) {
            for (std::int32_t column = 0; column < k; ++column) {
                weights[std::size_t(row) * k + column] =
                    float(test::quantized_weight::logical_weight_fp64(fixture, row, column));
            }
        }
        std::vector<double> want(std::size_t(n) * t), size(want.size());
        cpu_linear_gemm_fp64(weights.data(), x.data(), want.data(), n, k, t);
        for (float& v : weights) { v = std::fabs(v); }
        for (float& v : x) { v = std::fabs(v); }
        cpu_linear_gemm_fp64(weights.data(), x.data(), size.data(), n, k, t);
        const std::size_t room = ops::detail::nvfp4_cublas_exact_bytes(128, k);
        WorkspaceArena arena(room), narrow(room - 256);
        if (!ops::detail::nvfp4_cublas_exact_fits(arena, 128, k) ||
            ops::detail::nvfp4_cublas_exact_fits(narrow, 128, k)) {
            std::cerr << "NVFP4 slabs: the room of a call is not what it takes\n";
            ++failures;
        }
        const Tensor in(rows.p, DType::BF16, {k, t});
        const std::size_t value = dtype_size(dtype);
        std::size_t wrong       = 0;
        for (std::int32_t row = 0; row < half; row += 128) {
            // [t][gate slab; up slab]
            DeviceBuffer out(std::size_t(t) * 256 * value);
            auto* up = static_cast<std::byte*>(out.p) + 128 * value;
            ops::detail::nvfp4_cublas_exact(in, weight, row, 128, out.p, dtype, 256, arena,
                                            nullptr);
            ops::detail::nvfp4_cublas_exact(in, weight, half + row, 128, up, dtype, 256, arena,
                                            nullptr);
            test::cuda_check(cudaDeviceSynchronize(), "NVFP4 slabs");
            std::vector<std::byte> host(out.bytes);
            out.copy_to_host(host.data(), out.bytes);
            for (std::int32_t token = 0; token < t; ++token) {
                for (std::int32_t column = 0; column < 256; ++column) {
                    const int source     = row + column + (column < 128 ? 0 : half - 128);
                    const std::size_t at = std::size_t(token) * 256 + column;
                    float got            = 0;
                    if (dtype == DType::FP32) {
                        std::memcpy(&got, host.data() + at * 4, 4);
                    } else {
                        std::uint16_t word = 0;
                        std::memcpy(&word, host.data() + at * 2, 2);
                        got = test::bf16_to_f32(word);
                    }
                    const std::size_t oracle = std::size_t(token) * n + source;
                    const double rounding =
                        dtype == DType::BF16 ? std::fabs(want[oracle]) / 256 : 0.0;
                    wrong += std::fabs(got - want[oracle]) > size[oracle] * 2e-6 + rounding;
                }
            }
        }
        if (wrong != 0) {
            std::cerr << "NVFP4 slabs: " << wrong << " products off the FP64 oracle\n";
            ++failures;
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
        int failures = test_nvfp4_pairs() + run_nvfp4_a16() + run_nvfp4_a16_static_k() +
                       run_nvfp4_general_routes() + run_nvfp4_cublas_slabs();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
