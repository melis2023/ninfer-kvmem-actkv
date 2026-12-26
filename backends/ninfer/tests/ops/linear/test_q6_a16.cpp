#include "ops/common/device_route.h"
#include "ops/linear/common/route_table.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace {
using namespace ninfer::test::linear;
using ninfer::DType;

constexpr Invocation a16(std::int32_t t) { return {t}; }

constexpr Invocation convenience(std::int32_t t) { return {t, CallForm::A16Convenience}; }

constexpr Invocation graph(std::int32_t t) {
    return {t, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true};
}

int q6_a16_conformance() {
    int failures = 0;
    constexpr std::array kN248320K5120{
        a16(1),    a16(2),   a16(3),   a16(4),   a16(7),    a16(8),    a16(9),     a16(12),
        a16(15),   a16(16),  a16(17),  a16(24),  a16(31),   a16(32),   a16(33),    a16(40),
        a16(47),   a16(48),  a16(49),  a16(55),  a16(56),   a16(57),   a16(63),    a16(64),
        a16(65),   a16(72),  a16(79),  a16(80),  a16(81),   a16(88),   a16(95),    a16(96),
        a16(97),   a16(104), a16(111), a16(112), a16(113),  a16(128),  a16(129),   a16(512),
        a16(1024), graph(2), graph(3), graph(9), graph(17), graph(48), graph(112),
    };
    // The vocabulary head in BF16 and as the FP32 logits the sampler reads.
    for (const DType out : {DType::BF16, DType::FP32}) {
        failures += run_shape("Q6_A16", ActivationCompute::A16, make_q6_g64_fp16_weight,
                              {248320, 5120, 191U, Comparison::SampledRows, false, kN248320K5120,
                               ActivationSigns::Centered, out});
    }

    constexpr std::array kN34816K5120{
        a16(1),  a16(4),  a16(5),   a16(6),   a16(7),   a16(8),    a16(9),
        a16(16), a16(17), a16(24),  a16(25),  a16(32),  a16(33),   a16(48),
        a16(49), a16(50), a16(128), a16(129), graph(5), graph(17), graph(48),
    };
    failures += run_shape("Q6_A16", ActivationCompute::A16, make_q6_g64_fp16_weight,
                          {34816, 5120, 199U, Comparison::SampledRows, false, kN34816K5120});

    constexpr std::array kN248320K2048{
        a16(1),   a16(2),    a16(3),   a16(4),   a16(8),    a16(15),   a16(16),    a16(17),
        a16(24),  a16(31),   a16(32),  a16(33),  a16(39),   a16(40),   a16(41),    a16(47),
        a16(48),  a16(49),   a16(55),  a16(56),  a16(57),   a16(63),   a16(64),    a16(65),
        a16(71),  a16(72),   a16(73),  a16(79),  a16(80),   a16(81),   a16(95),    a16(96),
        a16(97),  a16(104),  a16(111), a16(112), a16(113),  a16(127),  a16(128),   a16(129),
        a16(512), a16(1024), graph(1), graph(2), graph(17), graph(57), graph(128),
    };
    failures += run_shape("Q6_A16", ActivationCompute::A16, make_q6_g64_fp16_weight,
                          {248320, 2048, 193U, Comparison::SampledRows, false, kN248320K2048});

    constexpr std::array kVisionFull{
        convenience(4), a16(8),  a16(16),  a16(20),   a16(24),   a16(28),
        a16(80),        a16(84), graph(8), graph(24), graph(28), graph(84),
    };
    failures += run_shape("Q6_A16", ActivationCompute::A16, make_q6_g64_fp16_weight,
                          {1152, 1536, 197U, Comparison::Full, true, kVisionFull});

    constexpr std::array kVisionLarge{
        a16(128),  a16(132),  a16(192),  a16(256),    a16(380),   a16(384),    a16(388),
        a16(512),  a16(704),  a16(708),  a16(1024),   a16(1028),  a16(1148),   a16(1152),
        a16(1156), a16(1280), a16(2048), a16(131072), graph(388), graph(1024), graph(1156),
    };
    failures += run_shape("Q6_A16", ActivationCompute::A16, make_q6_g64_fp16_weight,
                          {1152, 1536, 197U, Comparison::SampledRows, false, kVisionLarge});
    return failures;
}

// The vocabulary head's profile-routed schedules, forced over their whole width domains so the
// GEMV (T=1..2) and the small-T MMA's one-, two- and four-tile variants (T=1..32) are qualified
// whatever the installed profile routes, in BF16 and FP32.
int q6_head_routed_schedules(DType out) {
    int failures = 0;
    {
        const ninfer::ops::DeviceRouteForce force("q6_head/248320x5120", "gemv");
        constexpr std::array kGemv{a16(1), a16(2), graph(1), graph(2)};
        failures += run_shape("Q6_A16 head gemv", ActivationCompute::A16, make_q6_g64_fp16_weight,
                              {248320, 5120, 211U, Comparison::SampledRows, false, kGemv,
                               ActivationSigns::Centered, out});
    }
    {
        const ninfer::ops::DeviceRouteForce force("q6_head/248320x5120", "small_t");
        constexpr std::array kSmallT{a16(1),  a16(2),   a16(3),   a16(4),    a16(7),   a16(8),
                                     a16(9),  a16(15),  a16(16),  a16(17),   a16(24),  a16(31),
                                     a16(32), graph(4), graph(8), graph(16), graph(32)};
        failures +=
            run_shape("Q6_A16 head small-T", ActivationCompute::A16, make_q6_g64_fp16_weight,
                      {248320, 5120, 223U, Comparison::SampledRows, false, kSmallT,
                       ActivationSigns::Centered, out});
    }
    for (const char* schedule : {"gemv", "small_t"}) {
        const ninfer::ops::DeviceRouteForce force("q6_head/248320x2048", schedule);
        constexpr std::array widths{a16(1), a16(2), a16(3), a16(4),   a16(5),
                                    a16(6), a16(7), a16(8), graph(2), graph(8)};
        const auto all = std::span(widths);
        failures +=
            run_shape("Q6_A16 2048-wide head", ActivationCompute::A16, make_q6_g64_fp16_weight,
                      {248320, 2048, 227U, Comparison::SampledRows, false,
                       std::string_view(schedule) == "gemv" ? all.first(2) : all,
                       ActivationSigns::Centered, out});
    }
    return failures;
}

// In an exact verification's scope several columns of a head take a form of its one-column route:
// each gets the bits it gets alone. The small-T route takes 32, the others eight.
int q6_columns_alone() {
    const ninfer::ops::detail::GgufColumnsAlone alone(true);
    int failures = 0;
    for (const std::int32_t k : {2048, 5120}) {
        const std::string key = "q6_head/248320x" + std::to_string(k);
        for (const char* schedule : {"", "gemv", "small_t"}) {
            std::optional<ninfer::ops::DeviceRouteForce> force;
            if (*schedule != '\0') { force.emplace(key, schedule); }
            const std::int32_t columns = std::string_view(schedule) == "small_t" ? 32 : 8;
            failures += run_columns_alone("Q6_A16 head columns", make_q6_g64_fp16_weight, 248320, k,
                                          229U, columns, DType::BF16);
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
        using ninfer::ops::detail::LinearRouteTable;
        int failures = 0;
        for (const LinearRouteTable table : {LinearRouteTable::Legacy, LinearRouteTable::Unified}) {
            if (table == LinearRouteTable::Unified &&
                !ninfer::ops::detail::unified_linear_routes_here()) {
                continue;
            }
            ninfer::ops::detail::force_linear_route_table(table);
            const int table_failures = q6_a16_conformance();
            std::cout << (table_failures == 0 ? "OK" : "FAIL") << " Q6_A16 Linear ("
                      << (table == LinearRouteTable::Legacy ? "legacy" : "unified") << " routes)\n";
            failures += table_failures;
            const int alone_failures = q6_columns_alone();
            std::cout << (alone_failures == 0 ? "OK" : "FAIL") << " Q6_A16 columns alone\n";
            failures += alone_failures;
        }
        ninfer::ops::detail::force_linear_route_table(std::nullopt);
        for (const DType out : {DType::BF16, DType::FP32}) {
            const int head_failures = q6_head_routed_schedules(out);
            std::cout << (head_failures == 0 ? "OK" : "FAIL") << " Q6_A16 head routed schedules ("
                      << (out == DType::BF16 ? "BF16" : "FP32") << ")\n";
            failures += head_failures;
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q6_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
