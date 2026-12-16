#include "ninfer/ops/gated_delta_net.h"

#include "core/device_buffer.h"
#include "ops/gated_delta_net_stops.h"
#include "ops/gdn_ref.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kStateDim = 128;

constexpr ReductionCriterion gated_delta_net_output_bf16_criterion() {
    return {/*relative_l2=*/4.1e-3, /*gross_absolute=*/5.0e-6,
            /*gross_relative_to_max_reference=*/kBf16GrossRelativeFloor};
}

// The state output is FP32, so #20's BF16 floor was left off it on the grounds that dtype rounding
// of the *output* cannot be its floor. That is true and beside the point: measured, the error's
// source is BF16 anyway, and the floor does reach it.
//
// NINFER_OP_REPORT_STATS=1 over the whole matrix splits cleanly in two:
//
//     path                                  max_abs    max_reference   steps
//     decode / small-T / batch update      1.2e-8 .. 3.5e-8   ~0.09     0.00
//     exact chunk / chunk-tail / two-chunk 4.6e-4 .. 8.1e-4   ~0.23     0.53-0.88
//
// The non-chunked paths are exact to eight decimal places -- there is no accumulation to speak of.
// Everything above 1e-4 comes from the chunked recurrence, where the carried state crosses a BF16
// intermediate at each chunk boundary. Slightly under one BF16 rounding step of the state's own
// magnitude is exactly what one such round-trip costs, so this *is* the BF16 argument, arriving
// through the carried state rather than through the output dtype.
//
// That makes the previous 3.9e-3 the same mistake #20 was written to fix. It is about 1.0 rounding
// step, and the observed worst case is 0.88 of one -- 12% headroom, and the bound and the error
// are the same quantity. Use `kBf16GrossRelativeFloor` (two steps) like every other criterion the
// audit touched, which puts the worst observed case at 0.44 of its limit.
//
// `relative_l2` is untouched at 2.7e-3 against a measured 2.582e-3. It sits at 0.96, which is
// tight, but it is the criterion that constrains kernel accuracy and #20's convention leaves it
// alone deliberately -- loosening it would stop the chunked recurrence being checked at all.
constexpr ReductionCriterion gated_delta_net_state_fp32_criterion() {
    return {/*relative_l2=*/2.7e-3, /*gross_absolute=*/1.0e-5,
            /*gross_relative_to_max_reference=*/kBf16GrossRelativeFloor};
}

struct Case {
    const char* name;
    int qk_heads;
    int value_heads;
    int tokens;
    bool normalize_qk;
    bool near_zero_qk = false;
};

void fill_uniform(std::vector<float>& values, std::mt19937& generator, float low, float high) {
    std::uniform_real_distribution<float> distribution(low, high);
    for (float& value : values) { value = distribution(generator); }
}

void normalize_rows(std::vector<float>& values, int width) {
    const std::size_t rows = values.size() / static_cast<std::size_t>(width);
    for (std::size_t row = 0; row < rows; ++row) {
        float* base  = values.data() + row * static_cast<std::size_t>(width);
        double sumsq = 0.0;
        for (int d = 0; d < width; ++d) {
            const double value = static_cast<double>(base[d]);
            sumsq += value * value;
        }
        const double inv = 1.0 / std::sqrt(sumsq);
        for (int d = 0; d < width; ++d) {
            base[d] = static_cast<float>(static_cast<double>(base[d]) * inv);
        }
    }
}

gdn_ref::Inputs make_inputs(const Case& test_case, std::uint32_t seed) {
    gdn_ref::Inputs in;
    in.head_dim    = kStateDim;
    in.qk_heads    = test_case.qk_heads;
    in.value_heads = test_case.value_heads;
    in.tokens      = test_case.tokens;

    const std::size_t qk_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * test_case.tokens);
    const std::size_t value_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * test_case.tokens);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);
    in.q.resize(qk_size);
    in.k.resize(qk_size);
    in.v.resize(value_size);
    in.g.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.beta.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.state.resize(state_size);

    std::mt19937 generator(seed);
    fill_uniform(in.q, generator, -1.0f, 1.0f);
    fill_uniform(in.k, generator, -1.0f, 1.0f);
    fill_uniform(in.v, generator, -0.5f, 0.5f);
    fill_uniform(in.g, generator, -0.10f, -0.005f);
    fill_uniform(in.beta, generator, 0.05f, 0.95f);
    fill_uniform(in.state, generator, -0.02f, 0.02f);

    if (test_case.near_zero_qk) {
        for (float& value : in.q) { value *= 1.0e-4f; }
        for (float& value : in.k) { value *= 1.0e-4f; }
    } else if (!test_case.normalize_qk) {
        // Raw-Q/K mode still receives a stable, entirely valid public input. This host-side
        // generation choice is not part of the oracle.
        normalize_rows(in.q, kStateDim);
        normalize_rows(in.k, kStateDim);
    }

    round_to_bf16(in.q);
    round_to_bf16(in.k);
    round_to_bf16(in.v);
    return in;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

std::vector<double> doubles(const std::vector<float>& values) {
    return std::vector<double>(values.begin(), values.end());
}

template <typename T>
int verify_exact(const std::string& label, const std::vector<T>& got,
                 const std::vector<T>& expected) {
    return ninfer::test::verify_exact(label.c_str(), got, expected);
}

int verify_recurrence(const std::string& label, const std::vector<double>& got,
                      const std::vector<double>& expected, const ReductionCriterion& criterion) {
    return verify_reduction(label.c_str(), got, expected, criterion);
}

std::vector<double> read_f32(const void* device, std::size_t count) {
    return doubles(from_device<float>(device, count));
}

int verify_common_inputs_unchanged(const std::string& label, const gdn_ref::Inputs& in,
                                   const DeviceBuffer& q, const DeviceBuffer& k,
                                   const DeviceBuffer& v, const DeviceBuffer& g,
                                   const DeviceBuffer& beta) {
    int failures = 0;
    failures += verify_exact(label + " q unchanged", from_device<std::uint16_t>(q, in.q.size()),
                             bf16_bits(in.q));
    failures += verify_exact(label + " k unchanged", from_device<std::uint16_t>(k, in.k.size()),
                             bf16_bits(in.k));
    failures += verify_exact(label + " v unchanged", from_device<std::uint16_t>(v, in.v.size()),
                             bf16_bits(in.v));
    failures += verify_exact(label + " g unchanged", from_device<float>(g, in.g.size()), in.g);
    failures +=
        verify_exact(label + " beta unchanged", from_device<float>(beta, in.beta.size()), in.beta);
    return failures;
}

struct DeviceInputs {
    explicit DeviceInputs(const gdn_ref::Inputs& in)
        : q(to_device_bf16(in.q)), k(to_device_bf16(in.k)), v(to_device_bf16(in.v)),
          g(to_device_f32(in.g)), beta(to_device_f32(in.beta)) {}

    DeviceBuffer q;
    DeviceBuffer k;
    DeviceBuffer v;
    DeviceBuffer g;
    DeviceBuffer beta;
};

int inplace_case(const Case& test_case, std::uint32_t seed) {
    const gdn_ref::Inputs in = make_inputs(test_case, seed);
    const float scale        = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const gdn_ref::Result ref =
        gdn_ref::evaluate(in, static_cast<double>(scale), test_case.normalize_qk);
    DeviceInputs device(in);
    GuardedDeviceBuffer state(in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state.copy_from_host(in.state.data(), state.bytes());
    out.fill(0xff);

    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor state_tensor(state.data(), DType::FP32, {kStateDim, kStateDim, test_case.value_heads});
    Tensor out_tensor(out.data(), DType::BF16,
                      {kStateDim, test_case.value_heads, test_case.tokens});
    const std::size_t workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, test_case.normalize_qk, test_case.tokens,
        test_case.tokens);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    ops::gated_delta_net(q, k, v, g, beta, scale, test_case.normalize_qk, workspace, state_tensor,
                         out_tensor, nullptr);
    cuda_synchronize();

    const std::string label = std::string(test_case.name) + " inplace";
    int failures            = 0;
    failures += verify_recurrence(label + " out", from_device_bf16(out.data(), in.v.size()),
                                  ref.out, gated_delta_net_output_bf16_criterion());
    failures += verify_recurrence(label + " state", read_f32(state.data(), in.state.size()),
                                  ref.final_state, gated_delta_net_state_fp32_criterion());
    failures += state.verify_guards((label + " state").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g,
                                               device.beta);
    if (workspace.used() != 0 || workspace.peak_used() > workspace_bytes) {
        std::cerr << label << ": workspace was not released or exceeded its capacity query\n";
        ++failures;
    }
    return failures;
}

int distinct_state_case(const Case& test_case, std::uint32_t seed) {
    const gdn_ref::Inputs in = make_inputs(test_case, seed);
    const float scale        = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const gdn_ref::Result ref =
        gdn_ref::evaluate(in, static_cast<double>(scale), test_case.normalize_qk);
    DeviceInputs device(in);
    GuardedDeviceBuffer state_in(in.state.size() * sizeof(float));
    GuardedDeviceBuffer state_out(in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state_in.copy_from_host(in.state.data(), state_in.bytes());
    state_out.fill(0xff);
    out.fill(0xff);

    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor state_in_tensor(state_in.data(), DType::FP32,
                           {kStateDim, kStateDim, test_case.value_heads});
    Tensor state_out_tensor(state_out.data(), DType::FP32,
                            {kStateDim, kStateDim, test_case.value_heads});
    Tensor out_tensor(out.data(), DType::BF16,
                      {kStateDim, test_case.value_heads, test_case.tokens});
    const std::size_t workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, test_case.normalize_qk, test_case.tokens,
        test_case.tokens);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    ops::gated_delta_net(q, k, v, g, beta, scale, test_case.normalize_qk, workspace,
                         state_in_tensor, state_out_tensor, out_tensor, nullptr);
    cuda_synchronize();

    const std::string label = std::string(test_case.name) + " distinct-state";
    int failures            = 0;
    failures += verify_recurrence(label + " out", from_device_bf16(out.data(), in.v.size()),
                                  ref.out, gated_delta_net_output_bf16_criterion());
    failures += verify_recurrence(label + " state", read_f32(state_out.data(), in.state.size()),
                                  ref.final_state, gated_delta_net_state_fp32_criterion());
    failures += verify_exact(label + " state-in unchanged",
                             from_device<float>(state_in.data(), in.state.size()), in.state);
    failures += state_in.verify_guards((label + " state-in").c_str());
    failures += state_out.verify_guards((label + " state-out").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g,
                                               device.beta);
    if (workspace.used() != 0 || workspace.peak_used() > workspace_bytes) {
        std::cerr << label << ": workspace was not released or exceeded its capacity query\n";
        ++failures;
    }
    return failures;
}

// Chunked-route accuracy in the regime real text produces: strongly correlated keys and slow
// decay, where the delta rule's corrections cancel. BF16 storage of U/v_new, BF16-normalized q/k,
// and truncated TF32 operands once gave 1.9e-2 relative L2 error here; the qualified route stays
// near the BF16 output floor.
int correlated_chunked_accuracy_case(const char* name, int qk_heads, int value_heads, int tokens,
                                     std::uint32_t seed) {
    constexpr float kCorrelation    = 0.95f;
    constexpr double kMaxRelativeL2 = 6.0e-3;
    gdn_ref::Inputs in;
    in.head_dim    = kStateDim;
    in.qk_heads    = qk_heads;
    in.value_heads = value_heads;
    in.tokens      = tokens;
    std::mt19937 generator(seed);
    const std::size_t qk_size = static_cast<std::size_t>(kStateDim) * qk_heads * tokens;
    std::vector<float> shared_q(static_cast<std::size_t>(kStateDim) * qk_heads);
    std::vector<float> shared_k(shared_q.size());
    fill_uniform(shared_q, generator, -1.0f, 1.0f);
    fill_uniform(shared_k, generator, -1.0f, 1.0f);
    in.q.resize(qk_size);
    in.k.resize(qk_size);
    fill_uniform(in.q, generator, -1.0f, 1.0f);
    fill_uniform(in.k, generator, -1.0f, 1.0f);
    for (std::size_t i = 0; i < qk_size; ++i) {
        const std::size_t j = i % shared_q.size();
        in.q[i]             = kCorrelation * shared_q[j] + (1.0f - kCorrelation) * in.q[i];
        in.k[i]             = kCorrelation * shared_k[j] + (1.0f - kCorrelation) * in.k[i];
    }
    in.v.resize(static_cast<std::size_t>(kStateDim) * value_heads * tokens);
    in.g.resize(static_cast<std::size_t>(value_heads) * tokens);
    in.beta.resize(in.g.size());
    in.state.assign(static_cast<std::size_t>(kStateDim) * kStateDim * value_heads, 0.0f);
    fill_uniform(in.v, generator, -0.5f, 0.5f);
    fill_uniform(in.g, generator, -0.002f, -0.0005f);
    fill_uniform(in.beta, generator, 0.05f, 0.95f);
    round_to_bf16(in.q);
    round_to_bf16(in.k);
    round_to_bf16(in.v);

    const float scale         = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const gdn_ref::Result ref = gdn_ref::evaluate(in, static_cast<double>(scale), true);
    DeviceInputs device(in);
    DeviceBuffer state(in.state.size() * sizeof(float));
    DeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state.copy_from_host(in.state.data(), state.bytes);
    Tensor q(device.q.p, DType::BF16, {kStateDim, qk_heads, tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, qk_heads, tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, value_heads, tokens});
    Tensor g(device.g.p, DType::FP32, {value_heads, tokens});
    Tensor beta(device.beta.p, DType::FP32, {value_heads, tokens});
    Tensor state_tensor(state.p, DType::FP32, {kStateDim, kStateDim, value_heads});
    Tensor out_tensor(out.p, DType::BF16, {kStateDim, value_heads, tokens});
    WorkspaceArena workspace(std::max<std::size_t>(
        ops::gated_delta_net_workspace_capacity_bytes(qk_heads, value_heads, true, tokens, tokens),
        256));
    ops::gated_delta_net(q, k, v, g, beta, scale, true, workspace, state_tensor, out_tensor,
                         nullptr);
    cuda_synchronize();

    const std::vector<double> got = from_device_bf16(out.p, in.v.size());
    double error = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        error += (got[i] - ref.out[i]) * (got[i] - ref.out[i]);
        norm += ref.out[i] * ref.out[i];
    }
    const double relative = std::sqrt(error / norm);
    if (!(relative <= kMaxRelativeL2)) {
        std::cerr << name << " correlated chunked accuracy: relative L2 " << relative << " > "
                  << kMaxRelativeL2 << '\n';
        return 1;
    }
    return 0;
}

// Prefill chunking must not change results. A single call and the same sequence split into
// 64-aligned calls (the final call carrying the tail) evaluate every token with the same route,
// so outputs and final state are bit-identical. Before, a call with full chunks ran its tail on
// q/k already normalized to BF16 while a tail-only call normalized raw q/k in-kernel, so the
// result depended on where prefill was chunked.
int split_invariance_case(const Case& test_case, const std::vector<int>& ends, std::uint32_t seed) {
    const gdn_ref::Inputs in = make_inputs(test_case, seed);
    const float scale        = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    DeviceInputs device(in);
    const std::size_t workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, test_case.normalize_qk, 1, test_case.tokens);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    const auto run = [&](const std::vector<int>& call_ends, std::vector<double>& out_host,
                         std::vector<double>& state_host) {
        DeviceBuffer state(in.state.size() * sizeof(float));
        DeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
        state.copy_from_host(in.state.data(), state.bytes);
        const auto at = [](const DeviceBuffer& buffer, std::size_t elements, std::size_t size) {
            return static_cast<char*>(buffer.p) + elements * size;
        };
        int begin = 0;
        for (const int end : call_ends) {
            const int n         = end - begin;
            const auto qk_first = static_cast<std::size_t>(begin) * kStateDim * test_case.qk_heads;
            const auto v_first =
                static_cast<std::size_t>(begin) * kStateDim * test_case.value_heads;
            const auto g_first = static_cast<std::size_t>(begin) * test_case.value_heads;
            Tensor q(at(device.q, qk_first, 2), DType::BF16, {kStateDim, test_case.qk_heads, n});
            Tensor k(at(device.k, qk_first, 2), DType::BF16, {kStateDim, test_case.qk_heads, n});
            Tensor v(at(device.v, v_first, 2), DType::BF16, {kStateDim, test_case.value_heads, n});
            Tensor g(at(device.g, g_first, 4), DType::FP32, {test_case.value_heads, n});
            Tensor beta(at(device.beta, g_first, 4), DType::FP32, {test_case.value_heads, n});
            Tensor state_tensor(state.p, DType::FP32,
                                {kStateDim, kStateDim, test_case.value_heads});
            Tensor out_tensor(at(out, v_first, 2), DType::BF16,
                              {kStateDim, test_case.value_heads, n});
            ops::gated_delta_net(q, k, v, g, beta, scale, test_case.normalize_qk, workspace,
                                 state_tensor, out_tensor, nullptr);
            begin = end;
        }
        cuda_synchronize();
        out_host   = from_device_bf16(out, in.v.size());
        state_host = read_f32(state.p, in.state.size());
    };

    std::vector<double> single_out, single_state, split_out, split_state;
    run({test_case.tokens}, single_out, single_state);
    run(ends, split_out, split_state);
    const std::string label = std::string(test_case.name) + " split-invariance";
    return verify_exact(label + " out", split_out, single_out) +
           verify_exact(label + " state", split_state, single_state);
}

// The bit patterns of FP32 values, so an exact comparison also tells -0 from +0 and NaNs apart.
std::vector<std::uint32_t> float_bits(const std::vector<float>& values) {
    std::vector<std::uint32_t> bits(values.size());
    std::memcpy(bits.data(), values.data(), values.size() * sizeof(float));
    return bits;
}

// A batched update's rows do not depend on one another: each row's output and final state are the
// bits that row gets alone, at B=1 over a pool of one slot.
int batch_row_independence_case(const Case& test_case, int batch, std::uint32_t seed) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const std::size_t value_row_size =
        static_cast<std::size_t>(kStateDim) * static_cast<std::size_t>(test_case.value_heads);
    const std::size_t state_size = static_cast<std::size_t>(kStateDim * kStateDim) *
                                   static_cast<std::size_t>(test_case.value_heads);
    const auto run = [&](const gdn_ref::Inputs& inputs, const std::vector<float>& states, int rows,
                         std::vector<std::uint16_t>& out_bits, std::vector<float>& state_values) {
        DeviceInputs device(inputs);
        DeviceBuffer state_buffer = to_device(states);
        DeviceBuffer out(inputs.v.size() * sizeof(std::uint16_t));
        std::vector<int> slots(static_cast<std::size_t>(rows));
        for (int row = 0; row < rows; ++row) { slots[static_cast<std::size_t>(row)] = row; }
        DeviceBuffer selectors = to_device(slots);
        Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, 1, rows});
        Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, 1, rows});
        Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, 1, rows});
        Tensor g(device.g.p, DType::FP32, {test_case.value_heads, 1, rows});
        Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, 1, rows});
        Tensor states_tensor(state_buffer.p, DType::FP32,
                             {kStateDim, kStateDim, test_case.value_heads, rows});
        Tensor selector_tensor(selectors.p, DType::I32, {rows});
        Tensor out_tensor(out.p, DType::BF16, {kStateDim, test_case.value_heads, 1, rows});
        ops::gated_delta_net_batch_update(q, k, v, g, beta, scale, test_case.normalize_qk,
                                          states_tensor, selector_tensor, selector_tensor,
                                          out_tensor, nullptr);
        cuda_synchronize();
        out_bits     = from_device<std::uint16_t>(out, inputs.v.size());
        state_values = from_device<float>(state_buffer, states.size());
    };

    gdn_ref::Inputs aggregate;
    aggregate.head_dim    = kStateDim;
    aggregate.qk_heads    = test_case.qk_heads;
    aggregate.value_heads = test_case.value_heads;
    aggregate.tokens      = batch;
    std::vector<gdn_ref::Inputs> rows;
    std::vector<float> states;
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Inputs input =
            make_inputs(test_case, seed + static_cast<std::uint32_t>(row) * 97U);
        aggregate.q.insert(aggregate.q.end(), input.q.begin(), input.q.end());
        aggregate.k.insert(aggregate.k.end(), input.k.begin(), input.k.end());
        aggregate.v.insert(aggregate.v.end(), input.v.begin(), input.v.end());
        aggregate.g.insert(aggregate.g.end(), input.g.begin(), input.g.end());
        aggregate.beta.insert(aggregate.beta.end(), input.beta.begin(), input.beta.end());
        states.insert(states.end(), input.state.begin(), input.state.end());
        rows.push_back(std::move(input));
    }
    std::vector<std::uint16_t> batched_out;
    std::vector<float> batched_states;
    run(aggregate, states, batch, batched_out, batched_states);

    const std::string label = std::string(test_case.name) + " B=" + std::to_string(batch);
    int failures            = 0;
    for (int row = 0; row < batch; ++row) {
        const gdn_ref::Inputs& input = rows[static_cast<std::size_t>(row)];
        std::vector<std::uint16_t> alone_out;
        std::vector<float> alone_state;
        run(input, input.state, 1, alone_out, alone_state);
        const std::size_t out_begin   = static_cast<std::size_t>(row) * value_row_size;
        const std::size_t state_begin = static_cast<std::size_t>(row) * state_size;
        failures += verify_exact(
            label + " row " + std::to_string(row) + " out alone",
            std::vector<std::uint16_t>(batched_out.begin() + out_begin,
                                       batched_out.begin() + out_begin + value_row_size),
            alone_out);
        failures += verify_exact(
            label + " row " + std::to_string(row) + " state alone",
            float_bits(std::vector<float>(batched_states.begin() + state_begin,
                                              batched_states.begin() + state_begin + state_size)),
            float_bits(alone_state));
    }
    return failures;
}

int batch_update_case(const Case& test_case, const std::vector<int>& source_slots,
                      const std::vector<int>& destination_slots, int slots, std::uint32_t seed) {
    if (test_case.tokens != 1) { throw std::logic_error("batch_update_case requires W=1"); }
    if (source_slots.size() != destination_slots.size()) {
        throw std::logic_error("batch_update_case selector sizes differ");
    }
    const int batch   = static_cast<int>(source_slots.size());
    const int width   = 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const std::size_t qk_row_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * width);
    const std::size_t value_row_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * width);
    const std::size_t gate_row_size = static_cast<std::size_t>(test_case.value_heads * width);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);

    gdn_ref::Inputs aggregate;
    aggregate.head_dim    = kStateDim;
    aggregate.qk_heads    = test_case.qk_heads;
    aggregate.value_heads = test_case.value_heads;
    aggregate.tokens      = static_cast<std::int64_t>(width) * batch;
    aggregate.q.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.k.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.v.reserve(value_row_size * static_cast<std::size_t>(batch));
    aggregate.g.reserve(gate_row_size * static_cast<std::size_t>(batch));
    aggregate.beta.reserve(gate_row_size * static_cast<std::size_t>(batch));

    std::vector<gdn_ref::Inputs> rows;
    rows.reserve(static_cast<std::size_t>(batch));
    std::vector<float> initial_states(state_size * static_cast<std::size_t>(slots), 0.125f);
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Inputs input =
            make_inputs(test_case, seed + static_cast<std::uint32_t>(row) * 97U);
        aggregate.q.insert(aggregate.q.end(), input.q.begin(), input.q.end());
        aggregate.k.insert(aggregate.k.end(), input.k.begin(), input.k.end());
        aggregate.v.insert(aggregate.v.end(), input.v.begin(), input.v.end());
        aggregate.g.insert(aggregate.g.end(), input.g.begin(), input.g.end());
        aggregate.beta.insert(aggregate.beta.end(), input.beta.begin(), input.beta.end());
        std::copy(input.state.begin(), input.state.end(),
                  initial_states.begin() +
                      static_cast<std::size_t>(source_slots[static_cast<std::size_t>(row)]) *
                          state_size);
        rows.push_back(std::move(input));
    }

    std::vector<gdn_ref::Result> references;
    references.reserve(static_cast<std::size_t>(batch));
    std::vector<double> expected_output(value_row_size * static_cast<std::size_t>(batch), 0.0);
    std::vector<bool> written_slots(static_cast<std::size_t>(slots), false);
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Result reference =
            gdn_ref::evaluate(rows[static_cast<std::size_t>(row)], static_cast<double>(scale),
                              test_case.normalize_qk);
        std::copy(reference.out.begin(), reference.out.end(),
                  expected_output.begin() + static_cast<std::size_t>(row) * value_row_size);
        written_slots[static_cast<std::size_t>(destination_slots[static_cast<std::size_t>(row)])] =
            true;
        references.push_back(std::move(reference));
    }

    DeviceInputs device(aggregate);
    GuardedDeviceBuffer states(initial_states.size() * sizeof(float));
    GuardedDeviceBuffer out(aggregate.v.size() * sizeof(std::uint16_t));
    states.copy_from_host(initial_states.data(), states.bytes());
    out.fill(0xff);
    DeviceBuffer device_source_slots      = to_device(source_slots);
    DeviceBuffer device_destination_slots = to_device(destination_slots);

    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor states_tensor(states.data(), DType::FP32,
                         {kStateDim, kStateDim, test_case.value_heads, slots});
    Tensor source_slots_tensor(device_source_slots.p, DType::I32, {batch});
    Tensor destination_slots_tensor(device_destination_slots.p, DType::I32, {batch});
    Tensor out_tensor(out.data(), DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    ops::gated_delta_net_batch_update(q, k, v, g, beta, scale, test_case.normalize_qk,
                                      states_tensor, source_slots_tensor, destination_slots_tensor,
                                      out_tensor, nullptr);
    cuda_synchronize();

    const std::string label =
        std::string(test_case.name) + " batch update B=" + std::to_string(batch);
    int failures                         = 0;
    const std::vector<double> got_output = from_device_bf16(out.data(), aggregate.v.size());
    failures += verify_recurrence(label + " out", got_output, expected_output,
                                  gated_delta_net_output_bf16_criterion());

    const std::vector<float> got_states = from_device<float>(states.data(), initial_states.size());
    for (int row = 0; row < batch; ++row) {
        const std::size_t begin =
            static_cast<std::size_t>(destination_slots[static_cast<std::size_t>(row)]) * state_size;
        failures +=
            verify_recurrence(label + " row " + std::to_string(row) + " final state",
                              doubles(std::vector<float>(got_states.begin() + begin,
                                                         got_states.begin() + begin + state_size)),
                              references[static_cast<std::size_t>(row)].final_state,
                              gated_delta_net_state_fp32_criterion());
    }
    for (int slot = 0; slot < slots; ++slot) {
        if (written_slots[static_cast<std::size_t>(slot)]) continue;
        const std::size_t begin = static_cast<std::size_t>(slot) * state_size;
        failures += verify_exact(
            label + " untouched slot " + std::to_string(slot),
            std::vector<float>(got_states.begin() + begin, got_states.begin() + begin + state_size),
            std::vector<float>(initial_states.begin() + begin,
                               initial_states.begin() + begin + state_size));
    }
    failures +=
        verify_exact(label + " source selectors unchanged",
                     from_device_i32(device_source_slots, source_slots.size()), source_slots);
    failures += verify_exact(label + " destination selectors unchanged",
                             from_device_i32(device_destination_slots, destination_slots.size()),
                             destination_slots);
    failures += states.verify_guards((label + " states").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, aggregate, device.q, device.k, device.v,
                                               device.g, device.beta);
    return failures;
}

int contract_rejection_cases() {
    DeviceBuffer q_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer k_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer v_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer g_buffer(8 * sizeof(float));
    DeviceBuffer beta_buffer(8 * sizeof(float));
    DeviceBuffer state_buffer(kStateDim * kStateDim * 8 * sizeof(float));
    DeviceBuffer out_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    WorkspaceArena workspace(256);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));

    auto is_rejected = [&](int activation_dim, int state_dim, int qk_heads, int value_heads) {
        Tensor q(q_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor k(k_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor v(v_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        Tensor g(g_buffer.p, DType::FP32, {value_heads, 1});
        Tensor beta(beta_buffer.p, DType::FP32, {value_heads, 1});
        Tensor state(state_buffer.p, DType::FP32, {state_dim, state_dim, value_heads});
        Tensor out(out_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        try {
            ops::gated_delta_net(q, k, v, g, beta, scale, true, workspace, state, out, nullptr);
        } catch (const std::invalid_argument&) { return true; }
        cuda_synchronize();
        return false;
    };

    int failures = 0;
    if (!is_rejected(64, kStateDim, 4, 8)) {
        std::cerr << "gated_delta_net accepted Q/K/V head dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, 64, 4, 8)) {
        std::cerr << "gated_delta_net accepted state dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, kStateDim, 4, 6)) {
        std::cerr << "gated_delta_net accepted a non-divisible head map\n";
        ++failures;
    }
    {
        // A distinct-state call whose read and write views differ in dtype is rejected before
        // any launch: the FP32-only chunked kernels would otherwise misread an FP16 view.
        DeviceBuffer state_in_buffer(kStateDim * kStateDim * 8 * sizeof(std::uint16_t));
        Tensor q(q_buffer.p, DType::BF16, {kStateDim, 4, 1});
        Tensor k(k_buffer.p, DType::BF16, {kStateDim, 4, 1});
        Tensor v(v_buffer.p, DType::BF16, {kStateDim, 8, 1});
        Tensor g(g_buffer.p, DType::FP32, {8, 1});
        Tensor beta(beta_buffer.p, DType::FP32, {8, 1});
        Tensor state_in(state_in_buffer.p, DType::FP16, {kStateDim, kStateDim, 8});
        Tensor state_out(state_buffer.p, DType::FP32, {kStateDim, kStateDim, 8});
        Tensor out(out_buffer.p, DType::BF16, {kStateDim, 8, 1});
        bool rejected = false;
        try {
            ops::gated_delta_net(q, k, v, g, beta, scale, true, workspace, state_in, state_out,
                                 out, nullptr);
        } catch (const std::invalid_argument&) { rejected = true; }
        cuda_synchronize();
        if (!rejected) {
            std::cerr << "gated_delta_net accepted FP16-in/FP32-out state views\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    // This suite qualifies the WY/state-passing prefill whatever the device profile routes;
    // ninfer_gated_delta_net_two_stage_test qualifies the two-stage one. Read once, at first use.
#ifdef _WIN32
    _putenv_s("NINFER_GDN_TWO_STAGE", "0");
#else
    setenv("NINFER_GDN_TWO_STAGE", "0", 1);
#endif

    int failures = 0;

    for (const bool normalize_qk : {false, true}) {
        const std::size_t interval =
            ops::gated_delta_net_workspace_capacity_bytes(16, 48, normalize_qk, 63, 65);
        const std::size_t witness =
            ops::gated_delta_net_workspace_capacity_bytes(16, 48, normalize_qk, 65, 65);
        if (interval != witness) {
            std::cerr << "gated_delta_net interval capacity missed the chunk boundary\n";
            ++failures;
        }
    }
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(16, 48, true, 0, 65);
        std::cerr << "gated_delta_net accepted an invalid token interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(4, 6, true, 1, 65);
        std::cerr << "gated_delta_net workspace accepted a non-divisible head map\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += contract_rejection_cases();

    // Registered 27B/35B-A3B geometries, public state forms, and the recurrent/chunk/tail route
    // boundary are all qualified directly against the same complete FP64 recurrence.
    failures += inplace_case({"27b decode fused-qk-norm", 16, 48, 1, true}, 12001u);
    failures += distinct_state_case({"27b raw-qk small-T", 16, 48, 7, false}, 12007u);
    failures += distinct_state_case({"35b pre-chunk fused-qk-norm", 16, 32, 63, true}, 12063u);
    failures += distinct_state_case({"27b exact chunk fused-qk-norm", 16, 48, 64, true}, 12064u);
    failures += distinct_state_case({"27b exact chunk raw-qk", 16, 48, 64, false}, 12164u);
    failures += inplace_case({"35b chunk-tail fused-qk-norm", 16, 32, 65, true}, 12065u);
    failures += distinct_state_case({"generic grouped-map chunk-tail", 3, 12, 65, true}, 12365u);
    failures += distinct_state_case({"27b two-chunk fused-qk-norm", 16, 48, 128, true}, 12128u);
    failures += inplace_case({"35b two-chunk raw-qk", 16, 32, 128, false}, 12228u);
    failures += distinct_state_case({"dexter-1 fused-qk-norm", 16, 16, 1114, true}, 13114u);

    // Chunk-aligned prefill splits reproduce one call bit-exactly, including a multi-chunk call
    // whose long tail follows full chunks.
    failures += split_invariance_case(
        {"27b multi-chunk long-tail fused-qk-norm", 16, 48, 313, true}, {256, 313}, 12313u);
    failures += split_invariance_case(
        {"27b multi-chunk long-tail fused-qk-norm", 16, 48, 313, true}, {128, 256, 313}, 12313u);
    failures += split_invariance_case({"35b chunk-tail fused-qk-norm", 16, 32, 200, true},
                                      {64, 200}, 12200u);
    failures += correlated_chunked_accuracy_case("48-value-head", 16, 48, 384, 12384u);
    failures += correlated_chunked_accuracy_case("32-value-head", 16, 32, 384, 12484u);

    // The production decode path updates selected state-pool slots in place at width one.
    failures += batch_update_case({"27b selected-slot fused-qk-norm", 16, 48, 1, true}, {7}, {7}, 8,
                                  12101u);
    failures += batch_update_case({"35b selected-slot near-zero", 16, 32, 1, true, true}, {6}, {6},
                                  8, 12201u);
    failures += batch_update_case({"35b ordinary", 16, 32, 1, true}, {8, 9, 10, 11, 12, 13, 14, 15},
                                  {8, 9, 10, 11, 12, 13, 14, 15}, 16, 13001u);
    failures += batch_update_case({"35b mixed fork destinations", 16, 32, 1, true}, {0, 2, 4, 6},
                                  {1, 3, 5, 7}, 8, 13101u);
    // Ordinary decode rounds of more than eight requests (ops::kMaximumDecodeRows): even rows in
    // place, odd rows forked to slots past the batch.
    for (const int batch : {9, 16, 33, 64}) {
        std::vector<int> sources(static_cast<std::size_t>(batch));
        std::vector<int> destinations(static_cast<std::size_t>(batch));
        for (int row = 0; row < batch; ++row) {
            sources[static_cast<std::size_t>(row)]      = row;
            destinations[static_cast<std::size_t>(row)] = row % 2 == 0 ? row : batch + row / 2;
        }
        const int slots = batch + batch / 2;
        failures += batch_update_case({"27b wide decode", 16, 48, 1, true}, sources, destinations,
                                      slots, 14000u + static_cast<std::uint32_t>(batch));
        failures += batch_update_case({"35b wide decode", 16, 32, 1, true}, sources, destinations,
                                      slots, 15000u + static_cast<std::uint32_t>(batch));
    }
    failures += batch_row_independence_case({"27b row independence", 16, 48, 1, true}, 64, 16001u);
    failures += batch_row_independence_case({"35b row independence", 16, 32, 1, true}, 33, 16101u);
    failures += check_gdn_stops();

    std::cout << (failures == 0 ? "OK" : "FAIL") << " gated_delta_net correctness\n";
    return failures == 0 ? 0 : 1;
}
