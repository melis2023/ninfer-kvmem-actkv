#include "ninfer/ops/sliding_window_attention.h"

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device_buffer.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kD       = 128;
constexpr float kScale = 0.08838834764831844055f;
// The registered head geometry under test: 32 query heads over 8 KV heads, then 16 over 2.
int g_query_heads = 32;
int g_kv_heads    = 8;

ops::AttentionHeadGeometry geometry() { return {kD, g_query_heads, g_kv_heads}; }

constexpr ReductionCriterion kSlidingWindowBf16Criterion{
    .relative_l2                     = 3.95e-3,
    .gross_absolute                  = 3e-4,
    .gross_relative_to_max_reference = kBf16GrossRelativeFloor,
};

std::size_t q_index(int d, int q_head, int token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(q_head) +
                static_cast<std::size_t>(g_query_heads) * static_cast<std::size_t>(token));
}

std::size_t query_kv_index(int d, int kv_head, int token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(kv_head) +
                static_cast<std::size_t>(g_kv_heads) * static_cast<std::size_t>(token));
}

std::size_t context_index(int window, int d, int kv_head, int slot) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(slot) +
                static_cast<std::size_t>(window) * static_cast<std::size_t>(kv_head));
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

// The visible keys of live query `token`: the context positions within window - 1 before it, then
// the live query rows (every one, or under the causal mask those at or before it).
void sliding_window_attention_oracle(int window, ops::SlidingWindowMask mask,
                                     const std::vector<float>& q, const std::vector<float>& query_k,
                                     const std::vector<float>& query_v,
                                     const std::vector<float>& context_k,
                                     const std::vector<float>& context_v,
                                     const std::vector<int>& positions, int context_length,
                                     int valid_columns, std::vector<double>& out) {
    const int tokens = static_cast<int>(positions.size());
    out.assign(static_cast<std::size_t>(kD) * g_query_heads * tokens, 0.0);

    for (int token = 0; token < valid_columns; ++token) {
        const int query_position = positions[static_cast<std::size_t>(token)];
        const int context_begin  = std::max(0, query_position - (window - 1));
        const int context_keys   = std::max(0, context_length - context_begin);
        const int query_keys =
            mask == ops::SlidingWindowMask::Causal ? token + 1 : valid_columns;
        const int key_count = context_keys + query_keys;
        naive_dense_softmax_attention(
            geometry(), 1, key_count, static_cast<double>(kScale),
            [&](int d, int head, int) { return static_cast<double>(q[q_index(d, head, token)]); },
            [&](int d, int head, int key) {
                return key < context_keys
                           ? static_cast<double>(context_k[context_index(
                                 window, d, head, (context_begin + key) & (window - 1))])
                           : static_cast<double>(
                                 query_k[query_kv_index(d, head, key - context_keys)]);
            },
            [&](int d, int head, int key) {
                return key < context_keys
                           ? static_cast<double>(context_v[context_index(
                                 window, d, head, (context_begin + key) & (window - 1))])
                           : static_cast<double>(
                                 query_v[query_kv_index(d, head, key - context_keys)]);
            },
            [](int, int) { return true; },
            [&](int d, int head, int, double value) { out[q_index(d, head, token)] = value; });
    }
}

CyclicKVCacheLayerView make_context_view(int window, DeviceBuffer& k, DeviceBuffer& v,
                                         int lane_capacity = 1) {
    return {
        .k               = Tensor(k.p, DType::BF16, {kD, window, g_kv_heads, lane_capacity}),
        .v               = Tensor(v.p, DType::BF16, {kD, window, g_kv_heads, lane_capacity}),
        .capacity        = static_cast<std::uint32_t>(window),
        .padded_capacity = static_cast<std::uint32_t>(window),
        .num_kv_heads    = g_kv_heads,
        .head_dim        = kD,
        .lane_capacity   = lane_capacity,
    };
}

enum class InputProfile {
    Random,
    WindowBoundary,
};

struct Profile {
    int window                  = 4096;
    ops::SlidingWindowMask mask = ops::SlidingWindowMask::Symmetric;
};

int run_case(Profile p, int tokens, int context_length, InputProfile profile = InputProfile::Random,
             int envelope_max = -1, int valid_columns = -1) {
    const int kWindow = p.window;
    if (envelope_max < 0) envelope_max = context_length;
    if (valid_columns < 0) valid_columns = tokens;
    const std::size_t q_count        = static_cast<std::size_t>(kD) * g_query_heads * tokens;
    const std::size_t query_kv_count = static_cast<std::size_t>(kD) * g_kv_heads * tokens;
    const std::size_t context_count  = static_cast<std::size_t>(kD) * kWindow * g_kv_heads;

    std::vector<float> q(q_count);
    std::vector<float> query_k(query_kv_count);
    std::vector<float> query_v(query_kv_count);
    std::vector<float> context_k(context_count);
    std::vector<float> context_v(context_count);
    const auto seed = static_cast<unsigned>(tokens * 131 + context_length * 17);
    fill_uniform(q, 101u + seed, -0.35f, 0.35f);
    fill_uniform(query_k, 211u + seed, -0.4f, 0.4f);
    fill_uniform(query_v, 307u + seed, -0.8f, 0.8f);
    fill_uniform(context_k, 401u + seed, -0.4f, 0.4f);
    fill_uniform(context_v, 503u + seed, -0.8f, 0.8f);

    if (profile == InputProfile::WindowBoundary) {
        std::fill(q.begin(), q.end(), 0.0f);
        std::fill(query_k.begin(), query_k.end(), 0.0f);
        std::fill(query_v.begin(), query_v.end(), 0.0f);
        std::fill(context_k.begin(), context_k.end(), 0.0f);
        std::fill(context_v.begin(), context_v.end(), 0.0f);
        for (int kv_head = 0; kv_head < g_kv_heads; ++kv_head) {
            for (int d = 0; d < kD; ++d) {
                context_v[context_index(kWindow, d, kv_head, 0)] = 512.0f;
                context_v[context_index(kWindow, d, kv_head, 1)] = 256.0f;
                query_v[query_kv_index(d, kv_head, tokens - 1)] = 1.0f;
            }
        }
    }

    round_to_bf16(q);
    round_to_bf16(query_k);
    round_to_bf16(query_v);
    round_to_bf16(context_k);
    round_to_bf16(context_v);

    std::vector<int> positions(static_cast<std::size_t>(tokens));
    for (int token = 0; token < tokens; ++token) {
        positions[static_cast<std::size_t>(token)] = context_length + token;
    }
    std::vector<double> reference;
    sliding_window_attention_oracle(kWindow, p.mask, q, query_k, query_v, context_k, context_v,
                                    positions, context_length, valid_columns, reference);

    const auto q_expected         = bf16_bits(q);
    const auto query_k_expected   = bf16_bits(query_k);
    const auto query_v_expected   = bf16_bits(query_v);
    const auto context_k_expected = bf16_bits(context_k);
    const auto context_v_expected = bf16_bits(context_v);
    const std::vector<int> valid_expected{valid_columns};
    const std::vector<int> lane_expected{0};

    DeviceBuffer d_q         = to_device(q_expected);
    DeviceBuffer d_query_k   = to_device(query_k_expected);
    DeviceBuffer d_query_v   = to_device(query_v_expected);
    DeviceBuffer d_context_k = to_device(context_k_expected);
    DeviceBuffer d_context_v = to_device(context_v_expected);
    DeviceBuffer d_positions = to_device_i32(positions);
    DeviceBuffer d_valid     = to_device(valid_expected);
    DeviceBuffer d_lane      = to_device(lane_expected);
    GuardedDeviceBuffer d_out(q_count * sizeof(std::uint16_t));
    d_out.fill(0x7f);

    Tensor q_tensor(d_q.p, DType::BF16, {kD, g_query_heads, tokens, 1});
    Tensor query_k_tensor(d_query_k.p, DType::BF16, {kD, g_kv_heads, tokens, 1});
    Tensor query_v_tensor(d_query_v.p, DType::BF16, {kD, g_kv_heads, tokens, 1});
    Tensor positions_tensor(d_positions.p, DType::I32, {tokens, 1});
    Tensor valid_tensor(d_valid.p, DType::I32, {1});
    Tensor lane_tensor(d_lane.p, DType::I32, {1});
    Tensor out_tensor(d_out.data(), DType::BF16, {kD, g_query_heads, tokens, 1});
    CyclicKVCacheLayerView context = make_context_view(kWindow, d_context_k, d_context_v);
    const ops::SlidingWindowAttentionExecutionEnvelope envelope{
        0, static_cast<std::uint32_t>(envelope_max)};
    const std::size_t workspace_bytes = ops::sliding_window_attention_workspace_capacity_bytes(
        geometry(), kWindow, envelope, tokens, tokens, 1);
    // Direct-route shapes need no split partials, so this is legitimately zero.
    DeviceArena workspace(std::max<std::size_t>(workspace_bytes, 1));

    ops::sliding_window_attention(q_tensor, query_k_tensor, query_v_tensor, positions_tensor,
                                  valid_tensor, lane_tensor, geometry(), kWindow, p.mask, kScale,
                                  context, envelope, workspace, out_tensor, nullptr);
    cuda_synchronize();

    std::string label = "sliding_window_attention W=" + std::to_string(kWindow) +
                        (p.mask == ops::SlidingWindowMask::Causal ? " causal" : "") +
                        " T=" + std::to_string(tokens) +
                        " V=" + std::to_string(valid_columns) +
                        " L=" + std::to_string(context_length);
    if (envelope_max != context_length) {
        label += " envelope=[0," + std::to_string(envelope_max) + "]";
    }
    if (profile == InputProfile::WindowBoundary) label += " window-boundary";

    int failures =
        valid_columns == 0
            ? verify_exact(label.c_str(), from_device<std::uint16_t>(d_out.data(), q_count),
                           std::vector<std::uint16_t>(q_count, 0))
            : verify_reduction(label.c_str(), from_device_bf16(d_out.data(), q_count), reference,
                               kSlidingWindowBf16Criterion);
    failures += d_out.verify_guards((label + " output guards").c_str());
    failures += verify_exact((label + " q unchanged").c_str(),
                             from_device<std::uint16_t>(d_q, q_count), q_expected);
    failures +=
        verify_exact((label + " query k unchanged").c_str(),
                     from_device<std::uint16_t>(d_query_k, query_kv_count), query_k_expected);
    failures +=
        verify_exact((label + " query v unchanged").c_str(),
                     from_device<std::uint16_t>(d_query_v, query_kv_count), query_v_expected);
    failures += verify_exact((label + " positions unchanged").c_str(),
                             from_device<int>(d_positions, positions.size()), positions);
    failures += verify_exact((label + " valid columns unchanged").c_str(),
                             from_device<int>(d_valid, 1), valid_expected);
    failures += verify_exact((label + " lane unchanged").c_str(), from_device<int>(d_lane, 1),
                             lane_expected);
    failures +=
        verify_exact((label + " context k unchanged").c_str(),
                     from_device<std::uint16_t>(d_context_k, context_count), context_k_expected);
    failures +=
        verify_exact((label + " context v unchanged").c_str(),
                     from_device<std::uint16_t>(d_context_v, context_count), context_v_expected);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int run_batch_case(Profile p) {
    const int kWindow                    = p.window;
    constexpr int tokens                 = 2;
    constexpr int batch                  = 2;
    const std::size_t row_q_count        = static_cast<std::size_t>(kD) * g_query_heads * tokens;
    const std::size_t row_kv_count       = static_cast<std::size_t>(kD) * g_kv_heads * tokens;
    const std::size_t lane_context_count = static_cast<std::size_t>(kD) * kWindow * g_kv_heads;
    std::vector<float> q(row_q_count * batch);
    std::vector<float> query_k(row_kv_count * batch);
    std::vector<float> query_v(row_kv_count * batch);
    std::vector<float> context_k(lane_context_count * batch);
    std::vector<float> context_v(lane_context_count * batch);
    std::fill(q.begin(), q.end(), 0.0f);
    std::fill(query_k.begin(), query_k.end(), 0.0f);
    std::fill(context_k.begin(), context_k.end(), 0.0f);
    std::fill(context_v.begin(), context_v.begin() + lane_context_count, 0.25f);
    std::fill(context_v.begin() + lane_context_count, context_v.end(), -0.5f);
    std::fill(query_v.begin(), query_v.begin() + row_kv_count, -0.5f);
    std::fill(query_v.begin() + row_kv_count, query_v.end(), 0.25f);
    round_to_bf16(q);
    round_to_bf16(query_k);
    round_to_bf16(query_v);
    round_to_bf16(context_k);
    round_to_bf16(context_v);

    const std::vector<int> positions{kWindow, kWindow + 1, 65, 65};
    const std::vector<std::int32_t> valid{2, 1};
    const std::vector<std::int32_t> lanes{1, 0};

    DeviceBuffer d_q         = to_device(bf16_bits(q));
    DeviceBuffer d_query_k   = to_device(bf16_bits(query_k));
    DeviceBuffer d_query_v   = to_device(bf16_bits(query_v));
    DeviceBuffer d_context_k = to_device(bf16_bits(context_k));
    DeviceBuffer d_context_v = to_device(bf16_bits(context_v));
    DeviceBuffer d_positions = to_device_i32(positions);
    DeviceBuffer d_valid     = to_device(valid);
    DeviceBuffer d_lanes     = to_device(lanes);
    GuardedDeviceBuffer d_out(row_q_count * batch * sizeof(std::uint16_t));
    d_out.fill(0x7f);

    Tensor q_tensor(d_q.p, DType::BF16, {kD, g_query_heads, tokens, batch});
    Tensor query_k_tensor(d_query_k.p, DType::BF16, {kD, g_kv_heads, tokens, batch});
    Tensor query_v_tensor(d_query_v.p, DType::BF16, {kD, g_kv_heads, tokens, batch});
    Tensor positions_tensor(d_positions.p, DType::I32, {tokens, batch});
    Tensor valid_tensor(d_valid.p, DType::I32, {batch});
    Tensor lanes_tensor(d_lanes.p, DType::I32, {batch});
    Tensor out_tensor(d_out.data(), DType::BF16, {kD, g_query_heads, tokens, batch});
    const ops::SlidingWindowAttentionExecutionEnvelope envelope{
        0, static_cast<std::uint32_t>(kWindow)};
    DeviceArena workspace(
        std::max<std::size_t>(ops::sliding_window_attention_workspace_capacity_bytes(
                                  geometry(), kWindow, envelope, tokens, tokens, batch),
                              1));
    auto context = make_context_view(kWindow, d_context_k, d_context_v, batch);

    std::vector<double> expected(row_q_count * batch);
    for (int b = 0; b < batch; ++b) {
        const auto q_begin       = q.begin() + static_cast<std::ptrdiff_t>(b * row_q_count);
        const auto query_k_begin = query_k.begin() + static_cast<std::ptrdiff_t>(b * row_kv_count);
        const auto query_v_begin = query_v.begin() + static_cast<std::ptrdiff_t>(b * row_kv_count);
        const int lane           = lanes[static_cast<std::size_t>(b)];
        const auto context_k_begin =
            context_k.begin() + static_cast<std::ptrdiff_t>(lane * lane_context_count);
        const auto context_v_begin =
            context_v.begin() + static_cast<std::ptrdiff_t>(lane * lane_context_count);
        const auto positions_begin = positions.begin() + static_cast<std::ptrdiff_t>(b * tokens);
        const std::vector<float> row_q(q_begin, q_begin + row_q_count);
        const std::vector<float> row_query_k(query_k_begin, query_k_begin + row_kv_count);
        const std::vector<float> row_query_v(query_v_begin, query_v_begin + row_kv_count);
        const std::vector<float> row_context_k(context_k_begin,
                                               context_k_begin + lane_context_count);
        const std::vector<float> row_context_v(context_v_begin,
                                               context_v_begin + lane_context_count);
        const std::vector<int> row_positions(positions_begin, positions_begin + tokens);
        std::vector<double> row_expected;
        sliding_window_attention_oracle(kWindow, p.mask, row_q, row_query_k, row_query_v,
                                        row_context_k, row_context_v, row_positions,
                                        row_positions.front(), valid[static_cast<std::size_t>(b)],
                                        row_expected);
        std::copy(row_expected.begin(), row_expected.end(),
                  expected.begin() + static_cast<std::ptrdiff_t>(b * row_q_count));
    }

    ops::sliding_window_attention(q_tensor, query_k_tensor, query_v_tensor, positions_tensor,
                                  valid_tensor, lanes_tensor, geometry(), kWindow, p.mask, kScale,
                                  context, envelope, workspace, out_tensor, nullptr);
    cuda_synchronize();

    const std::string label = "sliding_window_attention W=" + std::to_string(kWindow) +
                              (p.mask == ops::SlidingWindowMask::Causal ? " causal" : "") +
                              " B=2 mixed lengths and lanes";
    int failures = verify_reduction(label.c_str(),
                                    from_device_bf16(d_out.data(), row_q_count * batch), expected,
                                    kSlidingWindowBf16Criterion);
    failures += d_out.verify_guards((label + " output guards").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }

    int failures = 0;
    constexpr ops::SlidingWindowAttentionExecutionEnvelope capacity_envelope{0, 8194};
    const std::size_t interval = ops::sliding_window_attention_workspace_capacity_bytes(
        geometry(), 4096, capacity_envelope, 1, 16, 1);
    const std::size_t endpoint = ops::sliding_window_attention_workspace_capacity_bytes(
        geometry(), 4096, capacity_envelope, 16, 16, 1);
    if (interval != endpoint) {
        std::cerr << "sliding_window_attention interval capacity did not resolve to its monotonic "
                     "endpoint\n";
        ++failures;
    }
    try {
        (void)ops::sliding_window_attention_workspace_capacity_bytes(geometry(), 4096,
                                                                     capacity_envelope, 0, 16, 1);
        std::cerr << "sliding_window_attention accepted an invalid token interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    // Report a throw instead of letting it reach terminate: an uncaught exception here exits
    // with STATUS_STACK_BUFFER_OVERRUN and no output at all, which says nothing about the cause.
    try {
    const Profile dflash{};
    failures += run_case(dflash, 1, 0);
    failures += run_case(dflash, 16, 1);
    failures += run_case(dflash, 8, 96, InputProfile::Random, 4096);
    failures += run_case(dflash, 16, 4096);
    failures += run_case(dflash, 2, 4096, InputProfile::WindowBoundary);
    failures += run_case(dflash, 2, 8194);
    failures += run_case(dflash, 8, 65, InputProfile::Random, 96);
    failures += run_case(dflash, 8, 65, InputProfile::Random, 96, 0);
    failures += run_case(dflash, 8, 4096, InputProfile::Random, 4096, 0);
    failures += run_batch_case(dflash);
    // The DSpine block: causal inside the block, an 8192 window (and the causal mask at 4096).
    const Profile dspine{8192, ops::SlidingWindowMask::Causal};
    failures += run_case(dspine, 1, 0);
    failures += run_case(dspine, 16, 0);
    failures += run_case(dspine, 16, 1);
    failures += run_case(dspine, 16, 37, InputProfile::Random, 96);
    failures += run_case(dspine, 11, 5000);
    failures += run_case(dspine, 16, 8191);
    failures += run_case(dspine, 16, 8192);
    failures += run_case(dspine, 2, 8192, InputProfile::WindowBoundary);
    failures += run_case(dspine, 16, 20000);
    failures += run_case(dspine, 16, 9000, InputProfile::Random, 20000, 7);
    failures += run_case(dspine, 8, 9000, InputProfile::Random, 9000, 0);
    failures += run_batch_case(dspine);
    failures += run_case({8192, ops::SlidingWindowMask::Symmetric}, 16, 8300);
    failures += run_case({4096, ops::SlidingWindowMask::Causal}, 16, 4500);
    // 16 query heads over 4 KV heads: half of the 32 over 8, what one of two tensor-parallel ranks
    // runs of Muse Glimmer's DFlash2 drafter.
    g_query_heads = 16;
    g_kv_heads    = 4;
    for (const auto mask : {ops::SlidingWindowMask::Symmetric, ops::SlidingWindowMask::Causal}) {
        const Profile half{2048, mask};
        failures += run_case(half, 1, 0);
        failures += run_case(half, 8, 1);
        failures += run_case(half, 8, 65, InputProfile::Random, 96, 5);
        failures += run_case(half, 5, 2047);
        failures += run_case(half, 8, 2048);
        failures += run_case(half, 16, 5000);
        failures += run_case(half, 2, 2048, InputProfile::WindowBoundary);
        failures += run_batch_case(half);
    }
    // 16 query heads over 2 KV heads (a query head group of 8, T up to 8): Qwen4-35B-A3B's DFlash2
    // drafter over its 2048 window, causal inside the block as its config declares, and symmetric.
    g_query_heads = 16;
    g_kv_heads    = 2;
    for (const auto mask : {ops::SlidingWindowMask::Causal, ops::SlidingWindowMask::Symmetric}) {
        const Profile narrow{2048, mask};
        failures += run_case(narrow, 1, 0);
        failures += run_case(narrow, 8, 1);
        failures += run_case(narrow, 7, 65, InputProfile::Random, 96);
        failures += run_case(narrow, 8, 65, InputProfile::Random, 96, 5);
        failures += run_case(narrow, 8, 2047);
        failures += run_case(narrow, 8, 2048);
        failures += run_case(narrow, 3, 5000, InputProfile::Random, 5000, 0);
        failures += run_case(narrow, 2, 2048, InputProfile::WindowBoundary);
        failures += run_batch_case(narrow);
    }
    try {
        (void)ops::sliding_window_attention_workspace_capacity_bytes(geometry(), 2048,
                                                                     capacity_envelope, 1, 9, 1);
        std::cerr << "sliding_window_attention accepted T=9 at 16x2 heads\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    } catch (const std::exception& error) {
        std::cerr << "sliding_window_attention threw: " << error.what() << (char)10;
        return 1;
    }

    if (failures != 0) {
        std::cerr << "sliding_window_attention failures=" << failures << '\n';
        return 1;
    }
    std::cout << "sliding_window_attention: PASS\n";
    return 0;
}
