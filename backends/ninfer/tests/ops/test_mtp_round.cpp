#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "ninfer/ops/mtp_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

int run_case(int k, int proposal_k, const std::vector<std::int32_t>& accepted) {
    const int batch           = static_cast<int>(accepted.size());
    const int T               = k + 1;
    constexpr int max_context = 128;

    std::vector<std::int32_t> verify(static_cast<std::size_t>(T * batch));
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> frontiers(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> budgets(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> licensed(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> rope_deltas(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> expected_alignment(static_cast<std::size_t>(T * batch));
    std::vector<std::int32_t> expected_extents(static_cast<std::size_t>(batch));
    const int steps = std::max(proposal_k - 1, 1);
    std::vector<std::int32_t> expected_positions(static_cast<std::size_t>(batch * steps));
    std::vector<std::int32_t> expected_rope_positions(static_cast<std::size_t>(batch * steps));
    std::vector<std::int32_t> expected_valid(static_cast<std::size_t>(batch * steps));
    for (int b = 0; b < batch; ++b) {
        anchors[static_cast<std::size_t>(b)]  = 90000 + 31 * b;
        licensed[static_cast<std::size_t>(b)] = accepted[static_cast<std::size_t>(b)] + 1;
        frontiers[static_cast<std::size_t>(b)] =
            20 + 17 * b + licensed[static_cast<std::size_t>(b)];
        budgets[static_cast<std::size_t>(b)] =
            b == batch - 1 ? licensed[static_cast<std::size_t>(b)] : k + 7 - b;
        rope_deltas[static_cast<std::size_t>(b)] = 3 * b - 2;
        for (int j = 0; j < T; ++j) {
            verify[static_cast<std::size_t>(b * T + j)] = 1000 + 101 * b + 7 * j;
        }
        for (int j = 0; j < T; ++j) {
            expected_alignment[static_cast<std::size_t>(b * T + j)] =
                j < accepted[static_cast<std::size_t>(b)]
                    ? verify[static_cast<std::size_t>(b * T + j + 1)]
                    : anchors[static_cast<std::size_t>(b)];
        }
        const int budget_extent = std::max(
            budgets[static_cast<std::size_t>(b)] - licensed[static_cast<std::size_t>(b)] - 1, 0);
        const int context_extent =
            std::max(max_context - frontiers[static_cast<std::size_t>(b)] - 1, 0);
        expected_extents[static_cast<std::size_t>(b)] =
            std::min({proposal_k, budget_extent, context_extent});
        for (int s = 0; s < steps; ++s) {
            const std::size_t offset   = static_cast<std::size_t>(s * batch + b);
            expected_positions[offset] = frontiers[static_cast<std::size_t>(b)] + s;
            expected_rope_positions[offset] =
                expected_positions[offset] + rope_deltas[static_cast<std::size_t>(b)];
            expected_valid[offset] = s + 1 < expected_extents[static_cast<std::size_t>(b)] ? 1 : 0;
        }
    }

    DeviceBuffer d_verify      = to_device(verify);
    DeviceBuffer d_anchors     = to_device(anchors);
    DeviceBuffer d_accepted    = to_device(accepted);
    DeviceBuffer d_frontiers   = to_device(frontiers);
    DeviceBuffer d_budgets     = to_device(budgets);
    DeviceBuffer d_licensed    = to_device(licensed);
    DeviceBuffer d_rope_deltas = to_device(rope_deltas);
    GuardedDeviceBuffer d_alignment(expected_alignment.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_extents(expected_extents.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_positions(expected_positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_rope_positions(expected_rope_positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_valid(expected_valid.size() * sizeof(std::int32_t));
    d_alignment.fill(0xcd);
    d_extents.fill(0xcd);
    d_positions.fill(0xcd);
    d_rope_positions.fill(0xcd);
    d_valid.fill(0xcd);

    Tensor t_verify(d_verify.p, DType::I32, {T, batch});
    Tensor t_anchors(d_anchors.p, DType::I32, {batch});
    Tensor t_accepted(d_accepted.p, DType::I32, {batch});
    Tensor t_frontiers(d_frontiers.p, DType::I32, {batch});
    Tensor t_budgets(d_budgets.p, DType::I32, {batch});
    Tensor t_licensed(d_licensed.p, DType::I32, {batch});
    Tensor t_rope_deltas(d_rope_deltas.p, DType::I32, {batch});
    Tensor t_alignment(d_alignment.data(), DType::I32, {T, batch});
    Tensor t_extents(d_extents.data(), DType::I32, {batch});
    Tensor t_positions(d_positions.data(), DType::I32, {batch, steps});
    Tensor t_rope_positions(d_rope_positions.data(), DType::I32, {batch, steps});
    Tensor t_valid(d_valid.data(), DType::I32, {batch, steps});
    ops::mtp_prepare_next_round(t_verify, t_anchors, t_accepted, t_frontiers, t_budgets, t_licensed,
                                t_rope_deltas, t_alignment, t_extents, t_positions,
                                t_rope_positions, t_valid, proposal_k, max_context, nullptr);
    cuda_synchronize();

    int invalid_failures = 0;
    if (((k == 15 && proposal_k == 3) || (k == 5 && proposal_k == 5)) && batch == 1 &&
        accepted[0] == k) {
        for (const int invalid_limit : {-1, 0, 16}) {
            bool rejected = false;
            try {
                ops::mtp_prepare_next_round(t_verify, t_anchors, t_accepted, t_frontiers, t_budgets,
                                            t_licensed, t_rope_deltas, t_alignment, t_extents,
                                            t_positions, t_rope_positions, t_valid, invalid_limit,
                                            max_context, nullptr);
            } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) { ++invalid_failures; }
        }
        for (const int invalid_width : {1, 65}) {
            auto invalid  = t_verify;
            invalid.ne[0] = invalid_width;
            bool rejected = false;
            try {
                ops::mtp_prepare_next_round(invalid, t_anchors, t_accepted, t_frontiers, t_budgets,
                                            t_licensed, t_rope_deltas, t_alignment, t_extents,
                                            t_positions, t_rope_positions, t_valid, proposal_k,
                                            max_context, nullptr);
            } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) { ++invalid_failures; }
        }
    }
    const std::string label = "mtp next round K=" + std::to_string(k) +
                              " P=" + std::to_string(proposal_k) + " B=" + std::to_string(batch);
    int failures =
        verify_exact((label + " alignment").c_str(),
                     from_device<std::int32_t>(d_alignment.data(), expected_alignment.size()),
                     expected_alignment);
    failures += verify_exact((label + " next extents").c_str(),
                             from_device<std::int32_t>(d_extents.data(), expected_extents.size()),
                             expected_extents);
    failures +=
        verify_exact((label + " AR positions").c_str(),
                     from_device<std::int32_t>(d_positions.data(), expected_positions.size()),
                     expected_positions);
    failures += verify_exact(
        (label + " AR rope positions").c_str(),
        from_device<std::int32_t>(d_rope_positions.data(), expected_rope_positions.size()),
        expected_rope_positions);
    failures += verify_exact((label + " AR valid columns").c_str(),
                             from_device<std::int32_t>(d_valid.data(), expected_valid.size()),
                             expected_valid);
    failures += d_alignment.verify_guards((label + " alignment guards").c_str());
    failures += d_extents.verify_guards((label + " extent guards").c_str());
    failures += d_positions.verify_guards((label + " position guards").c_str());
    failures += d_rope_positions.verify_guards((label + " rope position guards").c_str());
    failures += d_valid.verify_guards((label + " valid guards").c_str());
    return failures + invalid_failures;
}

// mtp_prepare_follow against its definition; `count` and the licensed ids may be out of range.
int follow_case(const std::vector<std::int32_t>& licensed, std::int32_t count, int steps,
                bool keys) {
    constexpr int kAnchor = 7, kPosition = 41, kBefore = 30, kRope = 33, kLength = 900;
    constexpr int kDomain = 1000;
    const int width       = static_cast<int>(licensed.size());
    const int run         = std::clamp(count, 1, width);
    const auto token      = [&](int i) {
        const std::int32_t y = licensed[std::size_t(i - 1)];
        return y >= 0 && y < kDomain ? y : 0;
    };
    // cell ids, positions and RoPE positions, column, cells, step id, positions, RoPE, keys.
    std::vector<std::int32_t> expected;
    for (int i = 0; i <= width; ++i) {
        expected.push_back(i == 0 ? kAnchor : (i <= run ? token(i) : 0));
    }
    for (int i = 0; i <= width; ++i) { expected.push_back(kPosition - 1 + i); }
    for (int i = 0; i <= width; ++i) { expected.push_back(i == 0 ? kBefore : kRope + i - 1); }
    expected.insert(expected.end(), {run, run + 1, token(run)});
    for (int s = 0; s < steps; ++s) { expected.push_back(kPosition + run - 1 + s); }
    for (int s = 0; s < steps; ++s) { expected.push_back(kRope + run - 1 + s); }
    for (int s = 0; s < (keys ? steps : 0); ++s) { expected.push_back(kLength + run + s + 1); }
    DeviceBuffer d_licensed = to_device(licensed);
    DeviceBuffer d_count    = to_device(std::vector<std::int32_t>{count});
    GuardedDeviceBuffer out(expected.size() * sizeof(std::int32_t));
    out.fill(0xcd);
    auto* at        = static_cast<std::int32_t*>(out.data());
    const auto take = [&](int n) {
        Tensor t(at, DType::I32, {n});
        at += n;
        return t;
    };
    ops::MtpFollowOutputs outputs;
    outputs.cell_ids       = take(width + 1);
    outputs.cell_positions = take(width + 1);
    outputs.cell_rope      = take(width + 1);
    outputs.column         = take(1);
    outputs.cells          = take(1);
    outputs.step_ids       = take(1);
    outputs.step_positions = take(steps);
    outputs.step_rope      = take(steps);
    if (keys) { outputs.step_keys = take(steps); }
    ops::mtp_prepare_follow(Tensor(d_licensed.p, DType::I32, {width}),
                            Tensor(d_count.p, DType::I32, {1}), kAnchor, kPosition, kBefore, kRope,
                            kLength, kDomain, outputs, nullptr);
    cuda_synchronize();
    const std::string label = "mtp follow T=" + std::to_string(width) +
                              " count=" + std::to_string(count) + " P=" + std::to_string(steps);
    return verify_exact(label.c_str(), from_device<std::int32_t>(out.data(), expected.size()),
                        expected) +
           out.verify_guards((label + " guards").c_str());
}

// take_columns: one plane read into a buffer of its own, one into its first column.
int take_case(int column) {
    constexpr int kColumns         = 5;
    constexpr std::size_t kWords[] = {4, 10240, 1028};
    std::vector<std::vector<std::int32_t>> planes;
    std::vector<DeviceBuffer> buffers;
    for (const std::size_t words : kWords) {
        std::vector<std::int32_t> plane(words * kColumns);
        for (std::size_t i = 0; i < plane.size(); ++i) {
            plane[i] = static_cast<std::int32_t>(i * 2654435761U + words);
        }
        buffers.push_back(to_device(plane));
        planes.push_back(std::move(plane));
    }
    GuardedDeviceBuffer first(kWords[0] * 4), last(kWords[2] * 4);
    const ops::ColumnTake takes[] = {
        {.from = buffers[0].p, .to = first.data(), .bytes = kWords[0] * 4},
        {.from = buffers[1].p, .to = buffers[1].p, .bytes = kWords[1] * 4},
        {.from = buffers[2].p, .to = last.data(), .bytes = kWords[2] * 4},
    };
    DeviceBuffer d_column = to_device(std::vector<std::int32_t>{column});
    ops::take_columns(takes, Tensor(d_column.p, DType::I32, {1}), nullptr);
    cuda_synchronize();
    const auto taken = [&](std::size_t plane) {
        const auto begin = planes[plane].begin() + std::ptrdiff_t(kWords[plane]) * column;
        return std::vector<std::int32_t>(begin, begin + std::ptrdiff_t(kWords[plane]));
    };
    std::vector<std::int32_t> in_place     = planes[1];
    const std::vector<std::int32_t> second = taken(1);
    std::copy(second.begin(), second.end(), in_place.begin());
    const std::string label = "take columns " + std::to_string(column);
    return verify_exact(label.c_str(), from_device<std::int32_t>(first.data(), kWords[0]),
                        taken(0)) +
           verify_exact(label.c_str(), from_device<std::int32_t>(buffers[1].p, in_place.size()),
                        in_place) +
           verify_exact(label.c_str(), from_device<std::int32_t>(last.data(), kWords[2]),
                        taken(2)) +
           first.verify_guards(label.c_str()) + last.verify_guards(label.c_str());
}

// A stopped suffix can contain values left by a previous replay. Check the prefix and
// the values on the floor, then run the same graph with new inputs in both directions.
int conditional_prefix_case() {
    DeviceContext device(0);
    DeviceBuffer logprobs(16 * sizeof(float)), result(sizeof(std::uint32_t));
    int failures = 0;
    DecodeGraphDefinition body;
    body.capture(device.stream, [&] {
        CUDA_CHECK(cudaMemsetAsync(result.p, 0x11, sizeof(std::uint32_t), device.stream));
    });
    DecodeGraphDefinition definition;
    definition.capture(device.stream, [&] {
        body.append_if(device.stream, [&](cudaGraphConditionalHandle handle) {
            const Tensor prefix(logprobs.p, DType::FP32, {3});
            const auto expect_rejection = [&](const Tensor& tensor, float floor) {
                try {
                    ops::mtp_continue_if(tensor, floor, handle, device.stream);
                    ++failures;
                } catch (const std::invalid_argument&) {}
            };
            for (float floor : {0.01F, std::numeric_limits<float>::quiet_NaN(),
                                -std::numeric_limits<float>::infinity()}) {
                expect_rejection(prefix, floor);
            }
            expect_rejection(Tensor(logprobs.p, DType::I32, {3}), -1.0F);
            expect_rejection(Tensor(logprobs.p, DType::FP32, {16}), -1.0F);
            expect_rejection(Tensor(logprobs.p, DType::FP32, {3, 2}), -1.0F);
            ops::mtp_continue_if(prefix, -1.0F, handle, device.stream);
        });
    });
    DecodeGraphExecutable executable;
    executable.instantiate(definition);
    for (const float p :
         {0.0F, -1.0F, std::nextafter(-1.0F, 0.0F), -2.0F, std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity(), -0.5F}) {
        for (int position = 0; position < 3; ++position) {
            std::array<float, 3> input{-0.5F, -0.5F, -0.5F};
            input[position] = p;
            logprobs.copy_from_host(input.data(), sizeof(input));
            CUDA_CHECK(cudaMemsetAsync(result.p, 0x77, sizeof(std::uint32_t), device.stream));
            executable.launch(device.stream);
            device.synchronize();
            const auto actual            = from_device<std::uint32_t>(result.p, 1);
            const std::uint32_t expected = std::isfinite(p) && p > -1.0F ? 0x11111111 : 0x77777777;
            failures += verify_exact("conditional draft prefix", actual, {expected});
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "mtp_round: SKIP (CUDA unavailable)\n";
        return 77;
    }

    int failures = 0;
    failures += conditional_prefix_case();
    failures += run_case(1, 1, {0});
    failures += run_case(5, 5, {0, 2, 5});
    failures += run_case(15, 15, {0, 7, 15});
    failures += run_case(3, 15, {0, 2, 3});
    // Copy rounds verify up to 63 drafts, and proposals stay at the neural window.
    for (int k = 1; k <= 63; ++k) {
        for (const int proposal_k : {1, 2, 3, 5, 8, 15}) {
            for (int a = 0; a <= k; ++a) { failures += run_case(k, proposal_k, {a}); }
            if (k <= 31) { failures += run_case(k, proposal_k, {0, k / 2, k, 0, 1, k, k / 2, k}); }
        }
    }

    for (const int steps : {1, 2, 3, 15}) {
        for (const int count : {-1, 1, 2, 3, 9}) {
            failures += follow_case({11, 12, 13}, count, steps, steps != 2);
        }
        failures += follow_case({5}, 1, steps, true);
        failures += follow_case({11, -1, 1000}, 2, steps, true);
        failures += follow_case({11, 12, 1000}, 3, steps, true);
        std::vector<std::int32_t> widest(63);
        for (int i = 0; i < 63; ++i) { widest[std::size_t(i)] = 100 + i; }
        failures += follow_case(widest, 40, steps, true);
        failures += follow_case(widest, 63, steps, true);
    }
    for (const int column : {1, 2, 4}) { failures += take_case(column); }

    if (failures != 0) {
        std::cerr << "mtp_round failures=" << failures << '\n';
        return 1;
    }
    std::cout << "mtp_round: PASS\n";
    return 0;
}
