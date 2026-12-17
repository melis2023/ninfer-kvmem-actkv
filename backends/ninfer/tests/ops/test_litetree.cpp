// The LiteTree head's ops against a naive host oracle: top-20 candidates of each draft row,
// the conditioned 31 x 21 x 20 score lattice, and its greedy root-to-leaf chain.

#include "ninfer/ops/litetree.h"

#include "core/arena.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int K      = 20;
constexpr int SLOTS  = 21;
constexpr int ROWS   = 31;
constexpr int HID    = 5120;
constexpr int R      = 512;
constexpr int MH     = 32;
constexpr int NO     = 22;
constexpr int VOCAB  = 64;
constexpr int MASK   = 7;
constexpr int ROOT   = 5;

float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

struct Buffer {
    GuardedDeviceBuffer device;
    Tensor view;
    explicit Buffer(DType dtype, std::vector<std::int32_t> shape, std::size_t count,
                    const void* host = nullptr)
        : device(std::max<std::size_t>(count * dtype_size(dtype), 16)) {
        if (host != nullptr) { device.copy_from_host(host, count * dtype_size(dtype)); }
        view = Tensor(device.data(), dtype, {shape[0], shape[1]});
    }
    Buffer(DType dtype, std::int32_t a, std::int32_t b) : Buffer(dtype, {a, b}, a * b) {}
};

float dot(const float* a, const float* b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { sum += static_cast<double>(a[i]) * b[i]; }
    return static_cast<float>(sum);
}

int run() {
    std::mt19937 rng(12345U);
    std::normal_distribution<float> normal(0.0f, 0.25f);
    const auto fill = [&](std::vector<float>& values, float scale = 0.05f) {
        for (float& value : values) { value = normal(rng) * scale; }
    };
    std::vector<float> unary(VOCAB), child(VOCAB * R), parent(VOCAB * R);
    fill(unary);
    fill(child);
    fill(parent);
    std::vector<float> row_weight(104 * R), slot_weight(SLOTS * R), parent_log_p(R),
        parent_rank(SLOTS * R), b1(R), second_weight(NO * R), b2(NO), mix(R * (R + MH)),
        g(ROWS * R), gh(ROWS * R), T(ROWS * SLOTS * K), eq(ROWS), bn(ROWS), log_a(ROWS),
        q_next(SLOTS), q_prev(SLOTS);
    fill(row_weight);
    fill(slot_weight);
    fill(parent_log_p);
    fill(parent_rank);
    fill(b1);
    fill(second_weight);
    fill(b2);
    fill(mix);
    fill(g);
    fill(gh);
    fill(T);
    fill(eq);
    fill(bn);
    fill(log_a);
    fill(q_next);
    fill(q_prev);
    for (float& value : log_a) { value *= 0.25f; }
    std::vector<std::uint16_t> hidden_weight(512 * HID);
    for (float& value : b2) { value *= 0.1f; }
    std::vector<float> hidden_weight_f(512 * HID);
    fill(hidden_weight_f);
    for (std::size_t i = 0; i < hidden_weight_f.size(); ++i) {
        hidden_weight_f[i] = round_bf16(hidden_weight_f[i]);
        const __nv_bfloat16 b = __float2bfloat16_rn(hidden_weight_f[i]);
        hidden_weight[i]      = *reinterpret_cast<const std::uint16_t*>(&b);
    }

    // Draft logits: [vocab, rows] contiguous; the mask token scores highest in every row.
    std::vector<float> logits(static_cast<std::size_t>(VOCAB) * ROWS);
    for (int j = 0; j < ROWS; ++j) {
        for (int v = 0; v < VOCAB; ++v) {
            logits[static_cast<std::size_t>(j) * VOCAB + v] = normal(rng) * 2.0f;
        }
        logits[static_cast<std::size_t>(j) * VOCAB + MASK] = 100.0f + j;
    }
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(ROWS) * HID);
    std::vector<float> hidden_f(static_cast<std::size_t>(ROWS) * HID);
    for (float& value : hidden_f) {
        value = round_bf16(normal(rng));
    }
    for (std::size_t i = 0; i < hidden_f.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(hidden_f[i]);
        hidden[i]             = *reinterpret_cast<const std::uint16_t*>(&b);
    }

    Buffer logits_d(DType::FP32, VOCAB, ROWS);
    logits_d.device.copy_from_host(logits.data(), logits_d.device.bytes());
    Buffer ids_d(DType::I32, K, ROWS);
    Buffer lp_d(DType::FP32, K, ROWS);
    ops::litetree_topk(logits_d.view, ids_d.view, lp_d.view, ROWS, MASK, nullptr);
    cuda_check(cudaDeviceSynchronize(), "litetree topk");

    std::vector<std::int32_t> ids(K * ROWS);
    std::vector<float> lp(K * ROWS);
    ids_d.device.copy_to_host(ids.data(), ids_d.device.bytes());
    lp_d.device.copy_to_host(lp.data(), lp_d.device.bytes());

    int failures = 0;
    // Top-k oracle in double.
    for (int j = 0; j < ROWS; ++j) {
        const float* row = logits.data() + static_cast<std::size_t>(j) * VOCAB;
        std::vector<std::pair<float, int>> candidates;
        for (int v = 0; v < VOCAB; ++v) {
            if (v != MASK) { candidates.emplace_back(row[v], v); }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) {
                      return a.first != b.first ? a.first > b.first : a.second < b.second;
                  });
        double maximum = candidates.front().first;
        double sum     = 0.0;
        for (const auto& c : candidates) { sum += std::exp(static_cast<double>(c.first) - maximum); }
        const double lse = maximum + std::log(sum);
        for (int k = 0; k < K; ++k) {
            if (ids[j * K + k] != candidates[k].second) {
                std::cout << "  FAIL: topk order row " << j << " pos " << k << '\n';
                ++failures;
                break;
            }
            const double expected = candidates[k].first - lse;
            if (std::abs(expected - lp[j * K + k]) > 2.0e-3) {
                std::cout << "  FAIL: topk log prob row " << j << " pos " << k << " got "
                          << lp[j * K + k] << " expected " << expected << '\n';
                ++failures;
                break;
            }
        }
    }

    Buffer b_unary(DType::FP32, VOCAB, 1), b_child(DType::FP32, R, VOCAB),
        b_parent(DType::FP32, R, VOCAB), b_row(DType::FP32, 104, R),
        b_slot(DType::FP32, SLOTS, R), b_plp(DType::FP32, R, 1),
        b_prank(DType::FP32, SLOTS, R), b_b1(DType::FP32, R, 1),
        b_second(DType::FP32, NO, R), b_b2(DType::FP32, NO, 1),
        b_hw(DType::BF16, HID, 512), b_mix(DType::FP32, 1, R * (R + MH)),
        b_g(DType::FP32, R, ROWS), b_gh(DType::FP32, R, ROWS),
        b_T(DType::FP32, 1, ROWS * SLOTS * K), b_eq(DType::FP32, ROWS, 1),
        b_bn(DType::FP32, ROWS, 1), b_loga(DType::FP32, ROWS, 1),
        b_qn(DType::FP32, SLOTS, 1), b_qp(DType::FP32, SLOTS, 1), b_hidden(DType::BF16, HID, ROWS);
    b_unary.device.copy_from_host(unary.data(), unary.size() * 4);
    b_child.device.copy_from_host(child.data(), child.size() * 4);
    b_parent.device.copy_from_host(parent.data(), parent.size() * 4);
    b_row.device.copy_from_host(row_weight.data(), row_weight.size() * 4);
    b_slot.device.copy_from_host(slot_weight.data(), slot_weight.size() * 4);
    b_plp.device.copy_from_host(parent_log_p.data(), parent_log_p.size() * 4);
    b_prank.device.copy_from_host(parent_rank.data(), parent_rank.size() * 4);
    b_b1.device.copy_from_host(b1.data(), b1.size() * 4);
    b_second.device.copy_from_host(second_weight.data(), second_weight.size() * 4);
    b_b2.device.copy_from_host(b2.data(), b2.size() * 4);
    b_hw.device.copy_from_host(hidden_weight.data(), hidden_weight.size() * 2);
    b_mix.device.copy_from_host(mix.data(), mix.size() * 4);
    b_g.device.copy_from_host(g.data(), g.size() * 4);
    b_gh.device.copy_from_host(gh.data(), gh.size() * 4);
    b_T.device.copy_from_host(T.data(), T.size() * 4);
    b_eq.device.copy_from_host(eq.data(), eq.size() * 4);
    b_bn.device.copy_from_host(bn.data(), bn.size() * 4);
    b_loga.device.copy_from_host(log_a.data(), log_a.size() * 4);
    b_qn.device.copy_from_host(q_next.data(), q_next.size() * 4);
    b_qp.device.copy_from_host(q_prev.data(), q_prev.size() * 4);
    b_hidden.device.copy_from_host(hidden.data(), hidden.size() * 2);

    ops::LiteTreeWeights weights{};
    weights.unary         = b_unary.view;
    weights.child         = b_child.view;
    weights.parent        = b_parent.view;
    weights.row_weight    = b_row.view;
    weights.slot_weight   = b_slot.view;
    weights.parent_log_p  = b_plp.view;
    weights.parent_rank   = b_prank.view;
    weights.b1            = b_b1.view;
    weights.second_weight = b_second.view;
    weights.b2            = b_b2.view;
    weights.hidden_weight = b_hw.view;
    weights.mix           = b_mix.view;
    weights.g             = b_g.view;
    weights.gh            = b_gh.view;
    weights.T             = b_T.view;
    weights.eq            = b_eq.view;
    weights.bn            = b_bn.view;
    weights.log_a         = b_loga.view;
    weights.q_next        = b_qn.view;
    weights.q_prev        = b_qp.view;
    weights.vocab         = VOCAB;

    const std::size_t score_capacity = ops::litetree_scores_workspace_bytes();
    WorkspaceArena workspace(score_capacity + (1 << 20));
    Buffer scores_d(DType::FP32, 20, 21 * ROWS);
    Buffer root_d(DType::I32, 1, 1);
    const std::int32_t root_host = ROOT;
    root_d.device.copy_from_host(&root_host, sizeof(root_host));
    ops::litetree_scores(weights, b_hidden.view, ids_d.view, lp_d.view, root_d.view, workspace,
                         scores_d.view, nullptr);
    cuda_check(cudaDeviceSynchronize(), "litetree scores");
    std::vector<float> scores(K * SLOTS * ROWS);
    scores_d.device.copy_to_host(scores.data(), scores.size() * 4);

    // Host oracle in double, keeping the reference's BF16 boundaries for norm and raw.
    std::vector<float> norm(ROWS * HID);
    for (int j = 0; j < ROWS; ++j) {
        double sum = 0.0;
        for (int d = 0; d < HID; ++d) {
            const double v = hidden_f[j * HID + d];
            sum += v * v;
        }
        const float r = static_cast<float>(1.0 / std::sqrt(sum / HID + 1e-5));
        for (int d = 0; d < HID; ++d) {
            norm[j * HID + d] = round_bf16(static_cast<float>(hidden_f[j * HID + d] * r));
        }
    }
    std::vector<float> raw(ROWS * R), hp(ROWS * R), mixed(ROWS * (R + MH));
    for (int j = 0; j < ROWS; ++j) {
        for (int o = 0; o < R; ++o) {
            double sum = 0.0;
            for (int i = 0; i < HID; ++i) {
                sum += static_cast<double>(norm[j * HID + i]) *
                       static_cast<double>(hidden_weight_f[o * HID + i]);
            }
            raw[j * R + o] = round_bf16(static_cast<float>(sum));
        }
        double mean = 0.0;
        for (int o = 0; o < R; ++o) { mean += raw[j * R + o]; }
        mean /= R;
        double var = 0.0;
        for (int o = 0; o < R; ++o) {
            const double d = raw[j * R + o] - mean;
            var += d * d;
        }
        const float inverse = static_cast<float>(1.0 / std::sqrt(var / R + 1e-5));
        for (int o = 0; o < R; ++o) {
            hp[j * R + o] = static_cast<float>((raw[j * R + o] - mean) * inverse);
        }
        for (int col = 0; col < R + MH; ++col) {
            double sum = 0.0;
            for (int k = 0; k < R; ++k) {
                sum += static_cast<double>(hp[j * R + k]) *
                       static_cast<double>(mix[k * (R + MH) + col]);
            }
            mixed[j * (R + MH) + col] = static_cast<float>(sum);
        }
    }
    std::vector<float> none0(ROWS);
    for (int j = 0; j < ROWS; ++j) {
        float maximum = -INFINITY;
        for (int c = 0; c < K; ++c) { maximum = std::max(maximum, lp[j * K + c]); }
        double sum = 0.0;
        for (int c = 0; c < K; ++c) { sum += std::exp(lp[j * K + c] - maximum); }
        const float mass = std::min(static_cast<float>(std::log(sum) + maximum), 0.0f);
        none0[j]         = std::log(std::max(-std::expm1(mass), 1.0e-6f));
    }
    double max_diff = 0.0;
    int max_at[3]{};
    for (int j = 0; j < ROWS; ++j) {
        const int* ids_j  = ids.data() + j * K;
        const float* lp_j = lp.data() + j * K;
        for (int s = 0; s < SLOTS; ++s) {
            const bool has_parent = j >= 1 && s < K;
            const int ptok        = has_parent ? ids[(j - 1) * K + s] : ROOT;
            const float plp       = has_parent ? lp[(j - 1) * K + s] : 0.0f;
            int pin               = K;
            for (int c = 0; c < K; ++c) {
                if (ids_j[c] == ptok) { pin = c; break; }
            }
            std::vector<float> a(R);
            for (int h = 0; h < R; ++h) {
                double value = b1[h] + row_weight[(41 + j) * R + h];
                for (int i0 = 0; i0 < K; ++i0) {
                    value += lp_j[i0] * row_weight[i0 * R + h];
                }
                if (j >= 1) {
                    for (int i0 = 0; i0 < K; ++i0) {
                        value += lp[(j - 1) * K + i0] * row_weight[(K + i0) * R + h];
                    }
                }
                value += none0[j] * row_weight[(2 * K) * R + h];
                for (int im = 0; im < MH; ++im) {
                    value += mixed[j * (R + MH) + R + im] * row_weight[(72 + im) * R + h];
                }
                a[h] = static_cast<float>(value);
            }
            std::vector<double> act(R);
            for (int h = 0; h < R; ++h) {
                const float pre = a[h] + slot_weight[s * R + h] + plp * parent_log_p[h] +
                                  parent_rank[pin * R + h];
                act[h] = pre / (1.0 + std::exp(-static_cast<double>(pre)));
            }
            std::vector<float> acc(NO, b2[0]);
            for (int o = 0; o < NO; ++o) {
                double sum = b2[o];
                for (int h = 0; h < R; ++h) {
                    sum += act[h] * second_weight[o * R + h];
                }
                acc[o] = static_cast<float>(sum);
            }
            std::vector<double> q(R);
            for (int r = 0; r < R; ++r) {
                q[r] = static_cast<double>(parent[ptok * R + r]) *
                           (g[j * R + r] + mixed[j * (R + MH) + r]) +
                       static_cast<double>(gh[j * R + r]) * hp[j * R + r];
            }
            std::vector<float> z(K);
            const float temp = std::exp(log_a[j] + acc[K + 1]);
            for (int c = 0; c < K; ++c) {
                double aq = 0.0;
                for (int r = 0; r < R; ++r) {
                    aq += q[r] * child[ids_j[c] * R + r];
                }
                int rn = K;
                if (j + 1 < ROWS) {
                    for (int cc = 0; cc < K; ++cc) {
                        if (ids[(j + 1) * K + cc] == ids_j[c]) { rn = cc; break; }
                    }
                }
                int rp = K;
                if (j >= 1) {
                    for (int cc = 0; cc < K; ++cc) {
                        if (ids[(j - 1) * K + cc] == ids_j[c]) { rp = cc; break; }
                    }
                }
                double value = temp * lp_j[c] + acc[c] +
                               T[(j * SLOTS + s) * K + c] + unary[ids_j[c]] +
                               q_next[rn] + q_prev[rp];
                if (ids_j[c] == ptok) { value += eq[j]; }
                value += aq / std::sqrt(static_cast<double>(R));
                z[c] = static_cast<float>(value);
            }
            const float zn = none0[j] + bn[j] + acc[K];
            float maximum  = zn;
            for (int c = 0; c < K; ++c) { maximum = std::max(maximum, z[c]); }
            double sum = std::exp(static_cast<double>(zn - maximum));
            for (int c = 0; c < K; ++c) {
                sum += std::exp(static_cast<double>(z[c] - maximum));
            }
            const float lse = maximum + static_cast<float>(std::log(sum));
            for (int c = 0; c < K; ++c) {
                const float expected = z[c] - lse;
                const float got      = scores[(j * SLOTS + s) * K + c];
                const double diff    = std::abs(static_cast<double>(got - expected));
                if (diff > max_diff) {
                    max_diff = diff;
                    max_at[0] = j;
                    max_at[1] = s;
                    max_at[2] = c;
                }
            }
        }
    }
    std::cout << "  scores max abs difference " << max_diff << " at row " << max_at[0]
              << " slot " << max_at[1] << " candidate " << max_at[2] << '\n';
    if (max_diff > 2.0e-2) {
        std::cout << "  FAIL: score lattice differs from the oracle\n";
        ++failures;
    }

    Buffer chain_d(DType::I32, ROWS, 1);
    ops::litetree_chain(scores_d.view, ids_d.view, chain_d.view, nullptr);
    cuda_check(cudaDeviceSynchronize(), "litetree chain");
    std::vector<std::int32_t> chain(ROWS);
    chain_d.device.copy_to_host(chain.data(), chain.size() * 4);
    int slot = SLOTS - 1;
    for (int j = 0; j < ROWS; ++j) {
        int best = 0;
        for (int c = 1; c < K; ++c) {
            if (scores[(j * SLOTS + slot) * K + c] > scores[(j * SLOTS + slot) * K + best]) {
                best = c;
            }
        }
        if (chain[j] != ids[j * K + best]) {
            std::cout << "  FAIL: chain row " << j << " got " << chain[j] << " expected "
                      << ids[j * K + best] << '\n';
            ++failures;
            break;
        }
        slot = best;
    }
    std::cout << "  chain: " << ROWS << " nodes from root " << ROOT << '\n';
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const int failures = run();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " litetree failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
