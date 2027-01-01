// Muse Glimmer's own kernels against FP64 oracles, at Muse Glimmer 1.5's shapes (hidden 6656, 32
// query heads over 2 KV heads of width 128, a 2048-position window, an MLP of 19968, a vocabulary
// of 202048 in head planes of 202112):
//  - embed: the NVFP4 token table's rows (E2M1 codes, E4M3 scales in K16M128x4 tiles, the matrix
//    divisor) decoded independently, rows of both scale tiles; the weightless norm of the release's
//    embedding, and the raw BF16 rows (exact where the divisor is a power of two).
//  - rms_norm with and without a gain, BF16 and FP32 rows; tail: the ablation's projection, the
//    post-norm into the FP32 residual and the next block's input, with and without a direction.
//  - qkv_post: per-head norms without a gain, Q times the release's scale, NeoX rotation at theta
//    500000 (none on the full blocks), K and V at their cache slots (ring, two sequences, a branch
//    pass's own slots).
//  - gate over FP32 and BF16 attention rows (in place); swiglu over whole rows and over a slab of
//    them; softcap over padded head planes wider than the vocabulary; scatter_rows; f32_to_bf16.
//  - build_mask of a prompt chunk (linear, ring) and of a branch pass; ring_copy between rings.
//  - decode_attention over the F16 cache (linear and ring, one to 128 splits, short and long
//    contexts, two sequences, a verification's consecutive rows) and over the quantized planes
//    (int8, rk8v4, rk4v4, rk4v4-e8 and rk2v4-e8 with rotated keys, fp8, nvfp4, k8v4, mxfp8)
//    against an FP64 attention over the host decode of the stored codes and scales, gated;
//    refused over a ring.
//  - kv_store and kv_load: codes near the F16 rows they encode (rotated: H x / 8), other slots
//    untouched; kv_load's halves equal to the host decode rounded to F16.

#include "../../ops/kv_cache_e8_root_host.h"
#include "../../ops/kv_cache_lloyd4_oracle.h"
#include "../../ops/kv_row128_hadamard_oracle.h"
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "largest_error.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/kv_format.h"
#include "ninfer/ops/linear.h"
#include "ops/common/device_route.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace k  = ninfer::models::muse_glimmer::kernels;
namespace mg = ninfer::models::muse_glimmer;
using mg::KvCoding;

constexpr int kHidden = 6656, kQuery = 32, kKv = 2, kD = 128, kWindow = 2048, kMlp = 19968;
constexpr int kVocab = 202048, kPlane = 202112;
constexpr double kTheta = 500000.0;
constexpr float kQScale = 3.87f;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

int failures = 0;

void report(bool ok, const std::string& what) {
    std::cout << (ok ? "OK   " : "FAIL ") << what << '\n';
    failures += ok ? 0 : 1;
}

std::string num(double x) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g", x);
    return text;
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& values) {
    DeviceBuffer buffer(std::max<std::size_t>(values.size() * sizeof(T), 16));
    if (!values.empty()) { buffer.copy_from_host(values.data(), values.size() * sizeof(T)); }
    return buffer;
}

template <typename T>
std::vector<T> download(const DeviceBuffer& buffer, std::size_t count) {
    std::vector<T> values(count);
    buffer.copy_to_host(values.data(), count * sizeof(T));
    return values;
}

template <typename T>
T* ptr(DeviceBuffer& b) {
    return static_cast<T*>(b.p);
}

double bf(__nv_bfloat16 x) { return double(__bfloat162float(x)); }

// Whether a BF16 result is the oracle rounded once (half an ulp, 2^-9 relative), with room for
// the FP32 arithmetic before the rounding.
bool near_bf16(double got, double want) {
    return std::fabs(got - want) <= std::ldexp(std::fabs(want), -8) + 1e-6;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::vector<float> gaussian(std::size_t n, float sigma, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> v(n);
    for (auto& x : v) { x = d(rng); }
    return v;
}

// ---- embed ---------------------------------------------------------------------------------------

// E2M1: sign, two exponent bits, one mantissa bit; the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
double e2m1_value(unsigned nibble) {
    const unsigned e = (nibble >> 1) & 3u, m = nibble & 1u;
    const double v   = e == 0 ? 0.5 * m : std::ldexp(1.0 + 0.5 * m, int(e) - 1);
    return (nibble & 8u) != 0 ? -v : v;
}

// E4M3 (fn): bias 7, subnormals m / 8 * 2^-6.
double e4m3_value(unsigned byte) {
    const unsigned e = (byte >> 3) & 15u, m = byte & 7u;
    const double v   = e == 0 ? std::ldexp(double(m) / 8.0, -6) : std::ldexp(1.0 + m / 8.0, int(e) - 7);
    return (byte & 0x80u) != 0 ? -v : v;
}

// The K16M128x4 layout: 512-byte tiles of 128 rows by four 16-value groups, in row tiles of k / 64
// such tiles; within a tile, the four rows 32 apart share one 16-byte line, group g & 3 its byte.
std::size_t scale_at(int row, int group, int k) {
    const std::size_t tile = std::size_t(row / 128) * std::size_t(k / 64) + std::size_t(group / 4);
    const int r            = row % 128;
    return tile * 512 + std::size_t(r % 32) * 16 + std::size_t(r / 32) * 4 + std::size_t(group % 4);
}

// Decode the source words independently of the GPU decoder. Use a ragged final block of
// output rows and cross the warp, token and group boundaries of each execution path.
void fractional_case() {
    constexpr int n = 80, width = kHidden, groups = width / 256;
    std::mt19937 rng(914);
    std::vector<std::uint8_t> bytes(n * groups * 132);
    std::vector<__nv_bfloat16> decoded(n * width);
    for (int i = 0; i < n * groups; ++i) {
        auto* raw = bytes.data() + i * 132;
        for (int j = 0; j < 128; ++j) { raw[j] = std::uint8_t(rng()); }
        const __half params[] = {__float2half(float(i % 23 + 1) / 93.f),
                                 __float2half(float(i % 13) / 8.f - 8.5625f)};
        std::memcpy(raw + 128, params, 4);
        for (int j = 0; j < 256; ++j) {
            const int code = (raw[j / 2] >> (4 * (j % 2))) & 15;
            decoded[i * 256 + j] =
                __float2bfloat16((float(code) + __half2float(params[1])) * __half2float(params[0]));
        }
    }
    auto packed = bytes;
    for (int i = 0; i < n * groups; ++i) {
        for (int j = 0; j < 128; ++j) {
            packed[132 * i + 16 * (j / 16) + 4 * (j % 4) + (j / 4) % 4] = bytes[132 * i + j];
        }
    }
    auto tiles = upload(packed);
    auto data = upload(bytes);
    const std::vector<std::int32_t> ids{79, 0, 7};
    auto indices = upload(ids);
    DeviceBuffer rows(ids.size() * width * 2), norm(ids.size() * width * 4);
    k::TokenRows table{.codes = ptr<std::uint8_t>(data), .rows = n, .k = width, .fractional = true};
    k::embed(table, ptr<std::int32_t>(indices), int(ids.size()), 1e-5f, ptr<float>(norm),
             ptr<__nv_bfloat16>(rows), nullptr);
    const auto raw = download<__nv_bfloat16>(rows, ids.size() * width);
    const auto h   = download<float>(norm, ids.size() * width);
    bool exact     = true;
    for (std::size_t t = 0; t < ids.size(); ++t) {
        const auto* ref = decoded.data() + ids[t] * width;
        exact &= std::memcmp(raw.data() + t * width, ref, width * 2) == 0;
        double sq = 0;
        for (int j = 0; j < width; ++j) { sq += bf(ref[j]) * bf(ref[j]); }
        for (int j = 0; j < width; ++j) {
            exact &= std::abs(h[t * width + j] - bf(ref[j]) / std::sqrt(sq / width + 1e-5)) < 2e-5;
        }
    }
    report(exact, "fractional Q4 token rows and normalization");
    Weight weight{};
    weight.qtype  = QType::FRACTIONAL_Q4_G256;
    weight.layout = QuantLayout::RowBlocks;
    weight.qdata  = data.p;
    weight.group  = 256;
    weight.n      = n;
    weight.k      = width;
    for (auto [k_in, t] : std::vector<std::pair<int, int>>{{width, 1},
                                                           {width, 2},
                                                           {width, 8},
                                                           {width, 9},
                                                           {width, 16},
                                                           {width, 17},
                                                           {width, 65},
                                                           {width, 128},
                                                           {width, 164},
                                                           {4096, 65},
                                                           {19968, 16}}) {
        weight.qtype = QType::FRACTIONAL_Q4_G256;
        weight.qdata = data.p;
        weight.k          = k_in;
        weight.n          = std::min(n, int(decoded.size()) / k_in / 16 * 16);
        const int outputs = weight.n * t;
        std::vector<__nv_bfloat16> values(t * k_in);
        for (auto& v : values) { v = __float2bfloat16(float(int(rng() % 511) - 255) / 256.f); }
        auto x = upload(values);
        DeviceBuffer y(outputs * 4);
        const Tensor input(x.p, DType::BF16, {k_in, t});
        Tensor out(y.p, DType::FP32, {weight.n, t});
        ops::linear(input, weight, out, nullptr);
        const auto actual = download<float>(y, outputs);
        Tensor rounded(y.p, DType::BF16, {weight.n, t});
        ops::linear(input, weight, rounded, nullptr);
        const auto half = download<__nv_bfloat16>(y, outputs);
        weight.qtype = QType::FRACTIONAL_Q4_G256_MMA;
        weight.qdata = tiles.p;
        ops::linear(input, weight, out, nullptr);
        const auto reordered = download<float>(y, outputs);
        report(reordered == actual, "fractional Q4 MMA matches row order T=" + std::to_string(t));
        for (const auto& [key, route] : {std::pair<std::string, std::string>{"vector", "r2"},
                                         {"vector", "r4"},
                                         {"vector", "r8"},
                                         {"matrix", "prefetch4"}}) {
            const ops::DeviceRouteForce force("fractional_q4/" + key, route);
            for (const bool mma : {false, true}) {
                weight.qtype = mma ? QType::FRACTIONAL_Q4_G256_MMA : QType::FRACTIONAL_Q4_G256;
                weight.qdata = mma ? tiles.p : data.p;
                ops::linear(input, weight, out, nullptr);
                report(download<float>(y, outputs) == actual,
                       "fractional Q4 " + route + (mma ? " MMA" : "") + " T=" + std::to_string(t));
            }
        }
        bool rounded_ok = true;
        double error = 0, power = 0;
        for (int i = 0; i < outputs; ++i) {
            double dot = 0;
            for (int j = 0; j < k_in; ++j) {
                dot +=
                    bf(values[(i / weight.n) * k_in + j]) * bf(decoded[(i % weight.n) * k_in + j]);
            }
            rounded_ok &= bf(half[i]) == bf(__float2bfloat16(actual[i]));
            error += (actual[i] - dot) * (actual[i] - dot);
            power += dot * dot;
        }
        const double rms = std::sqrt(error / power);
        report(rounded_ok && rms < 1e-4, "fractional Q4 K=" + std::to_string(k_in) +
                                             " T=" + std::to_string(t) + " RMS " + num(rms));
    }
}

// The MMA packing with INT8 activations against exact sums of the stored codes and activations
// quantized here: a token's largest magnitude over 127 as binary16, codes rounded to even.
void fractional_int8_case() {
    std::mt19937 rng(77);
    for (auto [n, k, t] : std::vector<std::array<int, 3>>{{80, kHidden, 1},
                                                          {80, kHidden, 2},
                                                          {80, kHidden, 8},
                                                          {80, kHidden, 16},
                                                          {80, kHidden, 17},
                                                          {80, kHidden, 33},
                                                          {80, kHidden, 65},
                                                          {80, kHidden, 128},
                                                          {80, kHidden, 150},
                                                          {208, 4096, 270},
                                                          {16, 19968, 1},
                                                          {16, 19968, 40},
                                                          {16, 256, 3}}) {
        const int groups = k / 256;
        std::vector<std::uint8_t> packed(std::size_t(n) * groups * 132);
        std::vector<double> weights(std::size_t(n) * k);
        for (int i = 0; i < n * groups; ++i) {
            auto* raw            = packed.data() + std::size_t(i) * 132;
            const __half params[] = {__float2half(float(i % 23 + 1) / 93.f),
                                     __float2half(float(i % 13) / 8.f - 8.5625f)};
            for (int j = 0; j < 128; ++j) {
                const auto byte = std::uint8_t(rng());
                raw[16 * (j / 16) + 4 * (j % 4) + (j / 4) % 4] = byte;
                for (int half = 0; half < 2; ++half) {
                    weights[std::size_t(i) * 256 + 2 * j + half] =
                        (double((byte >> (4 * half)) & 15) + double(__half2float(params[1]))) *
                        double(__half2float(params[0]));
                }
            }
            std::memcpy(raw + 128, params, 4);
        }
        // Token 0 is zero but for one input where several tokens run; the others differ in range.
        std::vector<__nv_bfloat16> values(std::size_t(t) * k, __float2bfloat16(0.0f));
        for (int i = 0; i < t; ++i) {
            const float range = std::ldexp(1.0f, i % 11 - 6);
            for (int j = 0; j < k; ++j) {
                if (i == 0 && t > 1 && j != 5) { continue; }
                values[std::size_t(i) * k + j] =
                    __float2bfloat16(range * float(int(rng() % 4001) - 2000) / 512.f);
            }
        }
        auto x = upload(values), codes = upload(packed);
        Weight weight{};
        weight.qtype  = QType::FRACTIONAL_Q4_G256_MMA;
        weight.layout = QuantLayout::RowBlocks;
        weight.qdata  = codes.p;
        weight.group  = 256;
        weight.n      = n;
        weight.k      = k;
        WorkspaceArena workspace(ops::linear_workspace_capacity_bytes(
            weight.qtype, n, k, ops::LinearPolicy::AllowA8Int, 1, t));
        DeviceBuffer y(std::size_t(n) * t * 4);
        const Tensor input(x.p, DType::BF16, {k, t});
        Tensor out(y.p, DType::FP32, {n, t});
        ops::linear(input, weight, out, ops::LinearPolicy::AllowA8Int, workspace, nullptr);
        const auto actual = download<float>(y, std::size_t(n) * t);
        Tensor half(y.p, DType::BF16, {n, t});
        ops::linear(input, weight, half, ops::LinearPolicy::AllowA8Int, workspace, nullptr);
        const auto rounded = download<__nv_bfloat16>(y, std::size_t(n) * t);
        double worst       = 0;
        bool same          = true;
        for (int i = 0; i < t; ++i) {
            double most = 0;
            for (int j = 0; j < k; ++j) {
                most = std::max(most, std::fabs(bf(values[std::size_t(i) * k + j])));
            }
            const double scale = __half2float(
                __float2half(float(std::max(most / 127.0, std::ldexp(1.0, -24)))));
            std::vector<double> a(k);
            for (int j = 0; j < k; ++j) {
                a[j] = std::clamp(std::nearbyint(bf(values[std::size_t(i) * k + j]) / scale),
                                  -127.0, 127.0);
            }
            double error = 0, power = 0;
            for (int r = 0; r < n; ++r) {
                double dot = 0;
                for (int j = 0; j < k; ++j) { dot += a[j] * weights[std::size_t(r) * k + j]; }
                const std::size_t at = std::size_t(i) * n + r;
                error += (actual[at] - dot * scale) * (actual[at] - dot * scale);
                power += dot * scale * dot * scale;
                same &= bf(rounded[at]) == bf(__float2bfloat16(actual[at]));
            }
            ninfer::test::keep_largest(worst, std::sqrt(error / power));
        }
        report(same && worst < 2e-6, "fractional Q4 INT8 N=" + std::to_string(n) +
                                         " K=" + std::to_string(k) + " T=" + std::to_string(t) +
                                         " RMS " + num(worst));
    }
}

void embed_case(bool exact, std::mt19937& rng) {
    const int rows = 200, k = kHidden, groups = k / 16;
    std::uniform_int_distribution<int> byte(0, 255), exponent(1, 14), mantissa(0, 7);
    std::vector<std::uint8_t> codes(std::size_t(rows) * (k / 2));
    for (auto& c : codes) { c = std::uint8_t(byte(rng)); }
    std::vector<std::uint8_t> scales(std::size_t((rows + 127) / 128) * 128 * groups, 0);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            scales[scale_at(r, g, k)] = std::uint8_t(exponent(rng) << 3 | mantissa(rng));
        }
    }
    const float inverse = exact ? std::ldexp(1.0f, -10) : 1.0f / (448.0f * 6.0f * 1.37f);
    const std::vector<std::int32_t> ids = {0, 1, 127, 128, 199, 5, 128};
    const int t                         = int(ids.size());
    DeviceBuffer d_codes = upload(codes), d_scales = upload(scales), d_ids = upload(ids),
                 d_h(std::size_t(t) * k * 4), d_raw(std::size_t(t) * k * 2);
    k::TokenRows table{.codes           = ptr<std::uint8_t>(d_codes),
                       .scales          = ptr<std::uint8_t>(d_scales),
                       .rows            = rows,
                       .k               = k,
                       .inverse_divisor = inverse};
    k::embed(table, ptr<std::int32_t>(d_ids), t, 1e-5f, ptr<float>(d_h), ptr<__nv_bfloat16>(d_raw),
             nullptr);
    check(cudaDeviceSynchronize(), "embed");
    const auto h   = download<float>(d_h, std::size_t(t) * k);
    const auto raw = download<__nv_bfloat16>(d_raw, std::size_t(t) * k);
    double worst_h = 0;
    std::size_t wrong_raw = 0;
    for (int i = 0; i < t; ++i) {
        std::vector<double> e(k);
        double sq = 0;
        for (int j = 0; j < k; ++j) {
            const std::uint8_t pair = codes[std::size_t(ids[i]) * (k / 2) + j / 2];
            e[j] = e2m1_value(j % 2 != 0 ? pair >> 4 : pair & 15u) *
                   e4m3_value(scales[scale_at(ids[i], j / 16, k)]) * double(inverse);
            sq += e[j] * e[j];
        }
        const double inv = 1.0 / std::sqrt(sq / k + 1e-5);
        for (int j = 0; j < k; ++j) {
            const std::size_t at = std::size_t(i) * k + j;
            ninfer::test::keep_largest(worst_h, std::fabs(h[at] - e[j] * inv));
            const bool ok        = exact ? bf(raw[at]) == e[j] : near_bf16(bf(raw[at]), e[j]);
            wrong_raw += ok ? 0 : 1;
        }
    }
    report(worst_h < 2e-5 && wrong_raw == 0,
           std::string("embed ") + (exact ? "power-of-two divisor" : "divisor") + " h max err " +
               num(worst_h) + ", raw wrong " + std::to_string(wrong_raw));
}

// A GGUF's BF16 table: raw rows are its words, h their RMS-normed values.
void bf16_embed_case(std::mt19937& rng) {
    const int rows = 200, k = kHidden;
    const auto drawn = gaussian(std::size_t(rows) * k, 0.02f, rng);
    std::vector<__nv_bfloat16> words(drawn.size());
    std::transform(drawn.begin(), drawn.end(), words.begin(),
                   [](float v) { return __float2bfloat16(v); });
    const std::vector<std::int32_t> ids = {0, 1, 127, 128, 199, 5, 128};
    const int t                         = int(ids.size());
    DeviceBuffer d_words = upload(words), d_ids = upload(ids), d_h(std::size_t(t) * k * 4),
                 d_raw(std::size_t(t) * k * 2);
    k::TokenRows table{.codes = ptr<std::uint8_t>(d_words), .rows = rows, .k = k, .bf16 = true};
    k::embed(table, ptr<std::int32_t>(d_ids), t, 1e-5f, ptr<float>(d_h), ptr<__nv_bfloat16>(d_raw),
             nullptr);
    check(cudaDeviceSynchronize(), "embed");
    const auto h   = download<float>(d_h, std::size_t(t) * k);
    const auto raw = download<__nv_bfloat16>(d_raw, std::size_t(t) * k);
    bool exact     = true;
    double worst   = 0;
    for (int i = 0; i < t; ++i) {
        const auto* ref = words.data() + std::size_t(ids[i]) * k;
        exact &= std::memcmp(raw.data() + std::size_t(i) * k, ref, std::size_t(k) * 2) == 0;
        double sq = 0;
        for (int j = 0; j < k; ++j) { sq += double(bf(ref[j])) * bf(ref[j]); }
        const double inv = 1.0 / std::sqrt(sq / k + 1e-5);
        for (int j = 0; j < k; ++j) {
            ninfer::test::keep_largest(worst,
                                       std::fabs(h[std::size_t(i) * k + j] - bf(ref[j]) * inv));
        }
    }
    report(exact && worst < 2e-5, "embed BF16 table h max err " + num(worst));
}

// ---- rows ----------------------------------------------------------------------------------------

void norm_case(bool gain, std::mt19937& rng) {
    const int t = 4;
    auto x      = gaussian(std::size_t(t) * kHidden, 3.0f, rng);
    auto w      = gaussian(kHidden, 0.25f, rng);
    for (auto& v : w) { v += 1.0f; }
    DeviceBuffer d_x = upload(x), d_w = upload(w), d_out(std::size_t(t) * kHidden * 2),
                 d_f(std::size_t(t) * kHidden * 4);
    k::rms_norm(ptr<float>(d_x), gain ? ptr<float>(d_w) : nullptr, kHidden, t, 1e-5f,
                ptr<__nv_bfloat16>(d_out), ptr<float>(d_f), nullptr);
    check(cudaDeviceSynchronize(), "rms_norm");
    const auto out = download<__nv_bfloat16>(d_out, std::size_t(t) * kHidden);
    const auto f   = download<float>(d_f, std::size_t(t) * kHidden);
    double worst   = 0;
    std::size_t wrong = 0;
    for (int i = 0; i < t; ++i) {
        double sq = 0;
        for (int j = 0; j < kHidden; ++j) { sq += double(x[i * kHidden + j]) * x[i * kHidden + j]; }
        const double inv = 1.0 / std::sqrt(sq / kHidden + 1e-5);
        for (int j = 0; j < kHidden; ++j) {
            const std::size_t at = std::size_t(i) * kHidden + j;
            const double want    = x[at] * inv * (gain ? w[j] : 1.0);
            ninfer::test::keep_largest(worst, std::fabs(f[at] - want) / (std::fabs(want) + 1.0));
            wrong += near_bf16(bf(out[at]), want) ? 0 : 1;
        }
    }
    report(worst < 1e-5 && wrong == 0, std::string("rms_norm ") + (gain ? "with" : "without") +
                                           " gain: FP32 err " + num(worst) + ", BF16 wrong " +
                                           std::to_string(wrong));
}

void tail_case(bool ablate, std::mt19937& rng, bool lora = false) {
    const int t = 3;
    auto h      = gaussian(std::size_t(t) * kHidden, 2.0f, rng);
    auto y      = gaussian(std::size_t(t) * kHidden, 0.5f, rng);
    auto d      = gaussian(kHidden, 1.0f, rng);
    double dn   = 0;
    for (const float v : d) { dn += double(v) * v; }
    for (auto& v : d) { v = float(v / std::sqrt(dn)); }
    // A strong component along the direction, which the ablation takes out.
    for (int i = 0; i < t; ++i) {
        for (int j = 0; j < kHidden; ++j) { y[i * kHidden + j] += 4.0f * d[j]; }
    }
    auto post = gaussian(kHidden, 0.3f, rng), next = gaussian(kHidden, 0.3f, rng);
    for (auto& v : post) { v += 1.0f; }
    for (auto& v : next) { v += 1.0f; }
    const float strength = 0.75f;
    DeviceBuffer d_h = upload(h), d_y = upload(y), d_d = upload(d), d_post = upload(post),
                 d_next = upload(next), d_out(std::size_t(t) * kHidden * 2),
                 d_f(std::size_t(t) * kHidden * 4);
    k::TailArgs a;
    a.h         = ptr<float>(d_h);
    a.y         = ptr<float>(d_y);
    a.hidden    = kHidden;
    a.tokens    = t;
    a.direction = ablate ? ptr<float>(d_d) : nullptr;
    a.strength  = strength;
    a.post_norm = ptr<float>(d_post);
    a.post_eps  = 1e-8f;
    a.next_norm = ptr<float>(d_next);
    a.next_eps  = 1e-5f;
    a.next_out  = ptr<__nv_bfloat16>(d_out);
    a.next_f32  = ptr<float>(d_f);
    // Two adapters share this direction. Their projections must both use the original y.
    // The three rows select slots in a different order, including an unedited slot.
    std::vector<float> vectors = d;
    vectors.insert(vectors.end(), d.begin(), d.end());
    auto directions = upload(vectors);
    auto owners     = upload(std::vector<std::uint32_t>{1, 0});
    auto scales     = upload(std::vector<float>{0.25f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f});
    auto slots      = upload(std::vector<std::int32_t>{2, 0, 1});
    if (lora) {
        a.lora = {ptr<float>(directions),
                  ptr<std::uint32_t>(owners),
                  ptr<float>(scales),
                  ptr<std::int32_t>(slots),
                  2,
                  2};
    }
    k::tail(a, nullptr);
    check(cudaDeviceSynchronize(), "tail");
    const auto got_h = download<float>(d_h, std::size_t(t) * kHidden);
    const auto out   = download<__nv_bfloat16>(d_out, std::size_t(t) * kHidden);
    const auto f     = download<float>(d_f, std::size_t(t) * kHidden);
    double worst_h = 0, worst_f = 0;
    std::size_t wrong = 0;
    for (int i = 0; i < t; ++i) {
        std::vector<double> yy(kHidden), hh(kHidden);
        const double factor = lora ? (i == 0   ? 1.0
                                      : i == 1 ? 0.5
                                               : 0.0)
                                   : (ablate ? double(strength) : 0.0);
        double dy = 0;
        for (int j = 0; j < kHidden; ++j) { dy += double(d[j]) * y[i * kHidden + j]; }
        double sq = 0;
        for (int j = 0; j < kHidden; ++j) {
            yy[j] = y[i * kHidden + j] - factor * d[j] * dy;
            sq += yy[j] * yy[j];
        }
        const double inv = 1.0 / std::sqrt(sq / kHidden + 1e-8);
        double hq        = 0;
        for (int j = 0; j < kHidden; ++j) {
            hh[j] = h[i * kHidden + j] + yy[j] * inv * post[j];
            hq += hh[j] * hh[j];
        }
        const double next_inv = 1.0 / std::sqrt(hq / kHidden + 1e-5);
        for (int j = 0; j < kHidden; ++j) {
            const std::size_t at = std::size_t(i) * kHidden + j;
            ninfer::test::keep_largest(worst_h,
                                       std::fabs(got_h[at] - hh[j]) / (std::fabs(hh[j]) + 1.0));
            const double want = hh[j] * next_inv * next[j];
            ninfer::test::keep_largest(worst_f, std::fabs(f[at] - want) / (std::fabs(want) + 1.0));
            wrong += near_bf16(bf(out[at]), want) ? 0 : 1;
        }
    }
    report(worst_h < 1e-5 && worst_f < 1e-5 && wrong == 0,
           std::string("tail ") +
               (lora     ? "mixed LoRA"
                : ablate ? "with the ablation"
                         : "without a direction") +
               ": h err " + num(worst_h) + ", next FP32 err " + num(worst_f) + ", BF16 wrong " +
               std::to_string(wrong));
}

// ---- attention input -----------------------------------------------------------------------------

void qkv_case(bool rotate, int ring, const std::vector<int>& positions, std::mt19937& rng,
              const std::vector<int>& stored = {}, int sequences = 1) {
    const std::vector<int>& at_slot = stored.empty() ? positions : stored;
    const int t      = int(positions.size());
    const int stride = 2 * (kQuery + kKv) * kD;
    const int slots  = ring != 0 ? ring : *std::max_element(at_slot.begin(), at_slot.end()) + 1;
    auto qkvg        = gaussian(std::size_t(t) * stride, 3.0f, rng);
    std::vector<float> inv_freq(kD / 2);
    for (int i = 0; i < kD / 2; ++i) {
        inv_freq[i] = float(1.0 / std::pow(kTheta, double(2 * i) / double(kD)));
    }
    std::vector<std::int32_t> pos(positions.begin(), positions.end()),
        slot_of(at_slot.begin(), at_slot.end()), seq(t);
    for (int i = 0; i < t; ++i) { seq[i] = i % sequences; }
    const std::int64_t head_stride = std::int64_t(slots) * kD, seq_stride = head_stride * kKv;
    const std::size_t cache        = std::size_t(seq_stride) * sequences;
    DeviceBuffer d_qkvg = upload(qkvg), d_f = upload(inv_freq), d_pos = upload(pos),
                 d_slots = upload(slot_of), d_seq = upload(seq),
                 d_q(std::size_t(t) * kQuery * kD * 4), d_k(cache * 2), d_v(cache * 2);
    d_k.fill(0);
    d_v.fill(0);
    k::QkvArgs a;
    a.qkvg        = ptr<float>(d_qkvg);
    a.tokens      = t;
    a.query_heads = kQuery;
    a.kv_heads    = kKv;
    a.eps         = 1e-5f;
    a.q_scale     = kQScale;
    a.positions   = ptr<std::int32_t>(d_pos);
    a.inv_freq    = rotate ? ptr<float>(d_f) : nullptr;
    a.q_out       = ptr<float>(d_q);
    a.k_cache     = ptr<__half>(d_k);
    a.v_cache     = ptr<__half>(d_v);
    a.seq_stride  = seq_stride;
    a.head_stride = head_stride;
    a.sequences   = sequences > 1 ? ptr<std::int32_t>(d_seq) : nullptr;
    a.ring        = ring;
    if (!stored.empty()) { a.slots = ptr<std::int32_t>(d_slots); }
    k::qkv_post(a, nullptr);
    check(cudaDeviceSynchronize(), "qkv_post");
    const auto q  = download<float>(d_q, std::size_t(t) * kQuery * kD);
    const auto kk = download<__half>(d_k, cache);
    const auto vv = download<__half>(d_v, cache);
    // One head of `x` normalized (times `scale`) and rotated at `position`: element i.
    const auto expect = [&](const float* x, double scale, int position, int i) {
        double sum = 0.0;
        for (int j = 0; j < kD; ++j) { sum += double(x[j]) * x[j]; }
        const double inv = scale / std::sqrt(sum / kD + 1e-5);
        const int pair   = i % (kD / 2);
        const double n0 = x[pair] * inv, n1 = x[pair + kD / 2] * inv;
        double c = 1.0, s = 0.0;
        if (rotate) {
            const double angle = double(position) * double(inv_freq[pair]);
            c                  = std::cos(angle);
            s                  = std::sin(angle);
        }
        return i < kD / 2 ? n0 * c - n1 * s : n1 * c + n0 * s;
    };
    double worst_q = 0, worst_k = 0;
    int wrong_v = 0, written = 0;
    for (int token = 0; token < t; ++token) {
        const float* row = qkvg.data() + std::size_t(token) * stride;
        for (int h = 0; h < kQuery; ++h) {
            for (int i = 0; i < kD; ++i) {
                const double e   = expect(row + h * kD, kQScale, positions[token], i);
                const double got = q[(std::size_t(token) * kQuery + h) * kD + i];
                ninfer::test::keep_largest(worst_q, std::fabs(got - e) / (std::fabs(e) + 4e-2));
            }
        }
        const int slot = ring != 0 ? at_slot[token] % ring : at_slot[token];
        for (int h = 0; h < kKv; ++h) {
            const std::size_t at = seq[token] * seq_stride + h * head_stride + std::size_t(slot) * kD;
            for (int i = 0; i < kD; ++i) {
                const double e = expect(row + (kQuery + h) * kD, 1.0, positions[token], i);
                ninfer::test::keep_largest(worst_k, std::fabs(__half2float(kk[at + i]) - e) /
                                                        (std::fabs(e) + 1e-1));
                const float v = row[(kQuery + kKv + h) * kD + i];
                wrong_v += __half2float(vv[at + i]) != __half2float(__float2half(v)) ? 1 : 0;
            }
        }
    }
    // Every other slot keeps its zeroes.
    for (std::size_t i = 0; i < cache; ++i) { written += __half2float(vv[i]) != 0.0f ? 1 : 0; }
    const int expected_written = [&] {
        std::vector<std::pair<int, int>> used;
        for (int token = 0; token < t; ++token) {
            used.emplace_back(seq[token], ring != 0 ? at_slot[token] % ring : at_slot[token]);
        }
        std::sort(used.begin(), used.end());
        used.erase(std::unique(used.begin(), used.end()), used.end());
        return int(used.size()) * kKv * kD;
    }();
    const std::string name = std::string("qkv_post ") + (rotate ? "rotated" : "unrotated") +
                             " ring " + std::to_string(ring) + " sequences " +
                             std::to_string(sequences) + (stored.empty() ? "" : " branch slots");
    report(worst_q <= 5e-5 && worst_k <= 2e-3 && wrong_v == 0 && written <= expected_written,
           name + ": q " + num(worst_q) + " k " + num(worst_k) + " v wrong " +
               std::to_string(wrong_v) + " values written " + std::to_string(written) + " of " +
               std::to_string(expected_written));
}

void gate_case(bool bf16_rows, std::mt19937& rng) {
    const int t = 3, width = kQuery * kD, stride = 2 * (kQuery + kKv) * kD,
              gate_at = (kQuery + 2 * kKv) * kD;
    auto attn = gaussian(std::size_t(t) * width, 1.0f, rng);
    auto qkvg = gaussian(std::size_t(t) * stride, 2.0f, rng);
    std::vector<__nv_bfloat16> attn16(attn.size());
    for (std::size_t i = 0; i < attn.size(); ++i) {
        attn16[i] = __float2bfloat16(attn[i]);
        attn[i]   = bf16_rows ? __bfloat162float(attn16[i]) : attn[i];
    }
    DeviceBuffer d_attn = upload(attn), d_attn16 = upload(attn16), d_qkvg = upload(qkvg),
                 d_out(std::size_t(t) * width * 2);
    k::GateArgs a;
    a.attn        = bf16_rows ? nullptr : ptr<float>(d_attn);
    a.attn_bf16   = bf16_rows ? ptr<__nv_bfloat16>(d_attn16) : nullptr;
    a.qkvg        = ptr<float>(d_qkvg);
    a.qkvg_stride = stride;
    a.gate        = gate_at;
    a.width       = width;
    a.tokens      = t;
    a.out         = bf16_rows ? ptr<__nv_bfloat16>(d_attn16) : ptr<__nv_bfloat16>(d_out);
    k::gate(a, nullptr);
    check(cudaDeviceSynchronize(), "gate");
    const auto out = download<__nv_bfloat16>(bf16_rows ? d_attn16 : d_out, std::size_t(t) * width);
    std::size_t wrong = 0;
    for (int i = 0; i < t; ++i) {
        for (int j = 0; j < width; ++j) {
            const double want =
                double(attn[i * width + j]) * sigmoid(qkvg[std::size_t(i) * stride + gate_at + j]);
            wrong += near_bf16(bf(out[std::size_t(i) * width + j]), want) ? 0 : 1;
        }
    }
    report(wrong == 0, std::string("gate over ") + (bf16_rows ? "BF16 rows in place" : "FP32 rows") +
                           ": wrong " + std::to_string(wrong));
}

// ---- prompt masks --------------------------------------------------------------------------------

// Which position a ring slot holds after positions up to `last` were written: the latest one.
int ring_position(int slot, int last, int ring) {
    if (slot > last) { return -1; }
    return slot + ((last - slot) / ring) * ring;
}

void mask_case(int tokens, int first, int ring, int window, bool branches, int shared = 0) {
    const int slots = ring != 0 ? ring : first + tokens;
    std::vector<std::int32_t> starts(tokens, 0);
    if (branches) {
        // Rows [0, shared) the shared prompt's end; then two branches of equal length.
        const int each = (tokens - shared) / 2;
        for (int t = shared; t < tokens; ++t) { starts[t] = t < shared + each ? shared : shared + each; }
    }
    DeviceBuffer d_mask(std::size_t(tokens) * slots * 2), d_starts = upload(starts);
    k::build_mask(ptr<__half>(d_mask), tokens, slots, first, ring, window, nullptr,
                  branches ? ptr<std::int32_t>(d_starts) : nullptr, shared);
    check(cudaDeviceSynchronize(), "build_mask");
    const auto mask = download<__half>(d_mask, std::size_t(tokens) * slots);
    const int last  = first + tokens - 1;
    std::size_t wrong = 0;
    for (int t = 0; t < tokens; ++t) {
        const int query = first + t;
        // The query's place in its own sequence: a branch's rows follow the shared prefix.
        const bool own_branch = branches && t >= shared;
        const int own         = first + starts[t];
        const int base        = first + shared;
        const int logical_q   = own_branch ? base + (query - own) : query;
        for (int s = 0; s < slots; ++s) {
            const int p = ring != 0 ? ring_position(s, last, ring) : s;
            bool visible = false;
            if (p >= 0) {
                int logical_p = -1;
                if (!own_branch) {
                    logical_p = p <= query ? p : -1;
                } else if (p < base) {
                    logical_p = p;
                } else if (p >= own && p <= query) {
                    logical_p = base + (p - own);
                }
                visible = logical_p >= 0 && logical_p <= logical_q &&
                          (ring == 0 || logical_p > logical_q - window);
            }
            const float got = __half2float(mask[std::size_t(t) * slots + s]);
            wrong += (visible ? got == 0.0f : std::isinf(got) && got < 0) ? 0 : 1;
        }
    }
    report(wrong == 0, "build_mask tokens " + std::to_string(tokens) + " first " +
                           std::to_string(first) + " ring " + std::to_string(ring) +
                           (branches ? " branches after " + std::to_string(shared) : "") +
                           ": wrong " + std::to_string(wrong));
}

void ring_copy_case(std::mt19937& rng) {
    const int src_ring = 4096, dst_ring = 2560, begin = 1000, end = 3500;
    std::uniform_int_distribution<int> bits(0, 0x7BFF);
    std::vector<std::uint16_t> sk(std::size_t(kKv) * src_ring * kD), sv(sk.size()),
        dk(std::size_t(kKv) * dst_ring * kD), dv(dk.size());
    for (auto* v : {&sk, &sv, &dk, &dv}) {
        for (auto& x : *v) { x = std::uint16_t(bits(rng)); }
    }
    DeviceBuffer d_sk = upload(sk), d_sv = upload(sv), d_dk = upload(dk), d_dv = upload(dv);
    k::RingCopyArgs a;
    a.src_k           = ptr<__half>(d_sk);
    a.src_v           = ptr<__half>(d_sv);
    a.dst_k           = ptr<__half>(d_dk);
    a.dst_v           = ptr<__half>(d_dv);
    a.src_head_stride = std::int64_t(src_ring) * kD;
    a.dst_head_stride = std::int64_t(dst_ring) * kD;
    a.src_ring        = src_ring;
    a.dst_ring        = dst_ring;
    a.kv_heads        = kKv;
    a.head_dim        = kD;
    a.begin           = begin;
    a.end             = end;
    k::ring_copy(a, nullptr);
    check(cudaDeviceSynchronize(), "ring_copy");
    const auto gk = download<std::uint16_t>(d_dk, dk.size());
    const auto gv = download<std::uint16_t>(d_dv, dv.size());
    std::size_t wrong = 0;
    for (int h = 0; h < kKv; ++h) {
        for (int slot = 0; slot < dst_ring; ++slot) {
            // The position copied into the slot, if any.
            int p = -1;
            for (int q = begin; q < end; ++q) {
                if (q % dst_ring == slot) { p = q; }
            }
            for (int i = 0; i < kD; ++i) {
                const std::size_t at = (std::size_t(h) * dst_ring + slot) * kD + i;
                const std::size_t from =
                    p < 0 ? at : (std::size_t(h) * src_ring + std::size_t(p % src_ring)) * kD + i;
                wrong += gk[at] == (p < 0 ? dk[at] : sk[from]) ? 0 : 1;
                wrong += gv[at] == (p < 0 ? dv[at] : sv[from]) ? 0 : 1;
            }
        }
    }
    report(wrong == 0, "ring_copy positions [1000, 3500) from 4096 slots into 2560: wrong " +
                           std::to_string(wrong));
}

// ---- elementwise ---------------------------------------------------------------------------------

void swiglu_case(std::mt19937& rng) {
    // Whole rows, and a slab of them between two that the call leaves alone.
    const int t = 3;
    for (const auto& [width, first] : {std::pair{kMlp, 0}, std::pair{4992, 4992}}) {
        const auto x     = gaussian(std::size_t(t) * 2 * width, 2.5f, rng);
        DeviceBuffer d_x = upload(x), d_out(std::size_t(t) * kMlp * 2);
        check(cudaMemset(d_out.p, 0x5a, d_out.bytes), "swiglu");
        k::swiglu(ptr<float>(d_x), t, width, ptr<__nv_bfloat16>(d_out) + first, kMlp, nullptr);
        check(cudaDeviceSynchronize(), "swiglu");
        const auto out = download<__nv_bfloat16>(d_out, std::size_t(t) * kMlp);
        std::size_t wrong = 0;
        for (int i = 0; i < t; ++i) {
            for (int r = 0; r < kMlp; ++r) {
                const __nv_bfloat16 got = out[std::size_t(i) * kMlp + r];
                if (r < first || r >= first + width) {
                    std::uint16_t word = 0;
                    std::memcpy(&word, &got, sizeof(word));
                    wrong += word != 0x5a5a;
                    continue;
                }
                const std::size_t at = std::size_t(i) * 2 * width + r - first;
                const double g = x[at], u = x[at + width];
                wrong += near_bf16(bf(got), g * sigmoid(g) * u) ? 0 : 1;
            }
        }
        report(wrong == 0, "swiglu width " + std::to_string(width) + " at " +
                               std::to_string(first) + " of rows of 19968: wrong " +
                               std::to_string(wrong));
    }
}

void logits_case(std::mt19937& rng) {
    const int columns = 3;
    const float multiplier = 0.19611613513818404f, cap = 20.0f;
    auto plane = gaussian(std::size_t(columns) * kPlane, 60.0f, rng);
    DeviceBuffer d_plane = upload(plane), d_cap(std::size_t(columns) * kVocab * 2);
    k::softcap(ptr<float>(d_plane), kPlane, kVocab, columns, multiplier, cap,
               ptr<__nv_bfloat16>(d_cap), kVocab, nullptr);
    check(cudaDeviceSynchronize(), "logits");
    const auto capped = download<__nv_bfloat16>(d_cap, std::size_t(columns) * kVocab);
    // The same columns from two runs of rows, as a divided head writes its own beside another's.
    constexpr int kFirst = 101120;
    d_cap.fill(0);
    k::softcap(ptr<float>(d_plane), kPlane, kFirst, columns, multiplier, cap,
               ptr<__nv_bfloat16>(d_cap), kVocab, nullptr);
    k::softcap(ptr<float>(d_plane) + kFirst, kPlane, kVocab - kFirst, columns, multiplier, cap,
               ptr<__nv_bfloat16>(d_cap) + kFirst, kVocab, nullptr);
    check(cudaDeviceSynchronize(), "logits in runs of rows");
    const auto parts = download<__nv_bfloat16>(d_cap, std::size_t(columns) * kVocab);
    report(std::memcmp(parts.data(), capped.data(), capped.size() * 2) == 0,
           "softcap in two runs of rows");
    std::size_t wrong = 0;
    for (int c = 0; c < columns; ++c) {
        for (int i = 0; i < kVocab; ++i) {
            const double x = double(plane[std::size_t(c) * kPlane + i]) * multiplier;
            const double want = cap * std::tanh(x / cap);
            const double got = bf(capped[std::size_t(c) * kVocab + i]);
            wrong += std::fabs(got - want) <= std::ldexp(std::fabs(want), -8) + 1e-5 ? 0 : 1;
        }
    }
    report(wrong == 0, "softcap (cap 20) over planes of 202112: wrong " + std::to_string(wrong));
}

void scatter_and_convert_case(std::mt19937& rng) {
    const int rows = 10, count = 3;
    auto h   = gaussian(std::size_t(rows) * kHidden, 1.0f, rng);
    auto src = gaussian(std::size_t(count) * kHidden, 1.0f, rng);
    const std::vector<std::int32_t> at = {7, 0, 4};
    DeviceBuffer d_h = upload(h), d_src = upload(src), d_at = upload(at),
                 d_b(std::size_t(rows) * kHidden * 2);
    k::scatter_rows(ptr<float>(d_src), ptr<std::int32_t>(d_at), count, kHidden, ptr<float>(d_h),
                    nullptr);
    k::f32_to_bf16(ptr<float>(d_h), ptr<__nv_bfloat16>(d_b), std::int64_t(rows) * kHidden, nullptr);
    check(cudaDeviceSynchronize(), "scatter_rows");
    const auto got = download<float>(d_h, std::size_t(rows) * kHidden);
    const auto b   = download<__nv_bfloat16>(d_b, std::size_t(rows) * kHidden);
    std::size_t wrong = 0;
    for (int r = 0; r < rows; ++r) {
        const auto it = std::find(at.begin(), at.end(), r);
        for (int j = 0; j < kHidden; ++j) {
            const float want = it == at.end() ? h[std::size_t(r) * kHidden + j]
                                              : src[std::size_t(it - at.begin()) * kHidden + j];
            const std::size_t i = std::size_t(r) * kHidden + j;
            wrong += got[i] == want ? 0 : 1;
            wrong += __bfloat162float(b[i]) == __bfloat162float(__float2bfloat16(want)) ? 0 : 1;
        }
    }
    report(wrong == 0, "scatter_rows and f32_to_bf16: wrong " + std::to_string(wrong));
}

// ---- decode attention over the F16 cache ---------------------------------------------------------

struct AttentionCase {
    int ring, window, splits;
    std::vector<int> positions; // one per batch row
    int group = 1; // rows per sequence
    std::vector<std::vector<int>> paths{}; // explicit ancestor lists for a tree
};

// The FP64 gated attention of row r's query head h over keys k(slot) and values v(slot).
template <typename Key, typename Value>
double attention_error(int b, const std::vector<int>& positions, int ring, int window,
                       const std::vector<float>& q, const std::vector<float>& gates, float scale,
                       const std::vector<__nv_bfloat16>& got, Key key, Value value,
                       const std::vector<std::int32_t>& seqs,
                       const std::vector<std::vector<int>>& paths = {}) {
    double num_ = 0, den = 0;
    const int width = kQuery * kD;
    for (int r = 0; r < b; ++r) {
        const int p  = positions[r];
        auto address = [&](int j) {
            if (!paths.empty() && j >= positions.front()) {
                j = positions.front() + paths.at(r).at(j - positions.front());
            }
            return ring ? j % ring : j;
        };
        const int lo = ring != 0 ? std::max(0, p - window + 1) : 0;
        for (int h = 0; h < kQuery; ++h) {
            const int kv    = h / (kQuery / kKv);
            const float* qh = q.data() + (std::size_t(r) * kQuery + h) * kD;
            std::vector<double> score;
            double m = -INFINITY;
            for (int j = lo; j <= p; ++j) {
                const int slot = address(j);
                double s       = 0;
                for (int i = 0; i < kD; ++i) { s += double(qh[i]) * key(seqs[r], kv, slot, i); }
                score.push_back(s * scale);
                m = std::max(m, score.back());
            }
            double l = 0;
            for (auto& s : score) {
                s = std::exp(s - m);
                l += s;
            }
            for (int i = 0; i < kD; ++i) {
                double o = 0;
                for (int j = lo; j <= p; ++j) {
                    o += score[j - lo] * value(seqs[r], kv, address(j), i);
                }
                const std::size_t at = std::size_t(r) * width + std::size_t(h) * kD + i;
                o = o / l * sigmoid(gates[at]);
                const double e = bf(got[at]) - o;
                num_ += e * e;
                den += o * o;
            }
        }
    }
    return std::sqrt(num_ / den);
}

void attention_case(const AttentionCase& c, std::mt19937& rng) {
    const int b       = int(c.positions.size());
    const int max_pos = *std::max_element(c.positions.begin(), c.positions.end());
    const int slots   = c.ring != 0 ? c.ring : (c.paths.empty() ? max_pos + 1 : c.positions.front() + b);
    const int seqs_n  = (b + c.group - 1) / c.group;
    const std::int64_t head_stride = std::int64_t(slots) * kD, seq_stride = head_stride * kKv;
    const float scale              = 1.0f / std::sqrt(float(kD));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__half> kc(std::size_t(seq_stride) * seqs_n), vc(kc.size());
    for (auto& v : kc) { v = __float2half(2.0f * normal(rng)); }
    for (auto& v : vc) { v = __float2half(normal(rng)); }
    auto q     = gaussian(std::size_t(b) * kQuery * kD, 1.0f, rng);
    auto gates = gaussian(std::size_t(b) * kQuery * kD, 2.0f, rng);
    std::vector<std::int32_t> seqs(b), pos(c.positions.begin(), c.positions.end());
    for (int r = 0; r < b; ++r) { seqs[r] = r / c.group; }
    DeviceBuffer dk = upload(kc), dv = upload(vc), dq = upload(q), dg = upload(gates),
                 ds = upload(seqs), dp = upload(pos),
                 partial(k::decode_attention_workspace_floats(b, kQuery, c.splits) * 4),
                 out(std::size_t(b) * kQuery * kD * 2);
    std::vector<std::int32_t> masks(b);
    for (std::size_t i = 0; i < c.paths.size(); ++i) {
        for (int ancestor : c.paths[i]) { masks[i] |= 1 << ancestor; }
    }
    DeviceBuffer dm = upload(masks);
    k::DecodeAttentionArgs a;
    if (!c.paths.empty()) { a.paths = ptr<std::int32_t>(dm); }
    a.q           = ptr<float>(dq);
    a.k_cache     = ptr<__half>(dk);
    a.v_cache     = ptr<__half>(dv);
    a.seq_stride  = seq_stride;
    a.head_stride = head_stride;
    a.sequences   = ptr<std::int32_t>(ds);
    a.positions   = ptr<std::int32_t>(dp);
    a.batch       = b;
    a.query_heads = kQuery;
    a.kv_heads    = kKv;
    a.ring        = c.ring;
    a.window      = c.window;
    a.splits      = c.splits;
    a.scale       = scale;
    a.gate        = ptr<float>(dg);
    a.gate_stride = kQuery * kD;
    a.partial     = ptr<float>(partial);
    a.out         = ptr<__nv_bfloat16>(out);
    k::decode_attention(a, nullptr);
    check(cudaDeviceSynchronize(), "decode_attention");
    const auto got = download<__nv_bfloat16>(out, std::size_t(b) * kQuery * kD);
    const auto at  = [&](const std::vector<__half>& cache, int s, int kv, int slot, int i) {
        return double(__half2float(cache[std::size_t(s) * seq_stride + kv * head_stride +
                                         std::int64_t(slot) * kD + i]));
    };
    const double rms = attention_error(
        b, c.positions, c.ring, c.window, q, gates, scale, got,
        [&](int s, int kv, int slot, int i) { return at(kc, s, kv, slot, i); },
        [&](int s, int kv, int slot, int i) { return at(vc, s, kv, slot, i); }, seqs, c.paths);
    report(rms < 6e-3, "decode_attention F16 ring " + std::to_string(c.ring) + " splits " +
                           std::to_string(c.splits) + " pos " + std::to_string(max_pos) +
                           (c.group > 1 ? " rows of one sequence " + std::to_string(c.group) : "") +
                           " rms " + num(rms));
}

// ---- quantized planes ----------------------------------------------------------------------------

double half_at(const std::uint8_t* scales, int group) {
    std::uint16_t bits;
    std::memcpy(&bits, scales + 2 * group, 2);
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

// An E4M3 code's value.
double e4m3_value(std::uint8_t code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const double magnitude =
        e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (code & 0x80) != 0 ? -magnitude : magnitude;
}

// One plane row's represented values from its codes and stored scales, decoded as each coding
// specifies (ops/kv_cache/kv_row.h).
std::vector<double> decode_row(KvCoding coding, const std::uint8_t* codes,
                               const std::uint8_t* scales) {
    static constexpr double kE2m1[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    std::vector<double> x(kD);
    for (int d = 0; d < kD; ++d) {
        const int nibble = d % 2 != 0 ? codes[d / 2] >> 4 : codes[d / 2] & 15;
        switch (coding) {
        case KvCoding::Int8G64: x[d] = double(std::int8_t(codes[d])) * half_at(scales, d / 64); break;
        case KvCoding::Int4G32: x[d] = double((nibble ^ 8) - 8) * half_at(scales, d / 32); break;
        case KvCoding::Int4E8: x[d] = double((nibble ^ 8) - 8) * half_at(scales, d / 64); break;
        case KvCoding::Lloyd4:
            x[d] = double(test::lloyd4_code(std::uint8_t(nibble))) * half_at(scales, d / 64);
            break;
        case KvCoding::Fp8Row: x[d] = e4m3_value(codes[d]) * half_at(scales, 0); break;
        case KvCoding::Mxfp8:
            x[d] = e4m3_value(codes[d]) * std::ldexp(1.0, int(scales[d / 32]) - 127);
            break;
        case KvCoding::Nvfp4G16:
            x[d] = ((nibble & 8) != 0 ? -1 : 1) * kE2m1[nibble & 7] * e4m3_value(scales[d / 16]);
            break;
        case KvCoding::RootE8: {
            const test::e8_root::Code code{codes[2 * (d / 8)], codes[2 * (d / 8) + 1]};
            x[d] = double(test::e8_root::decode(code)[d % 8]) * half_at(scales, d / 64);
            break;
        }
        default: throw std::logic_error("not a Muse Glimmer plane coding");
        }
    }
    return x;
}

// A plane of `sequences` x kKv rows of `slots` slots, as the executor lays it out.
struct Plane {
    KvCoding coding;
    int sequences, slots;
    bool rotated;
    DeviceBuffer codes, scales;
    Plane(KvCoding c, int s, int n, bool r = false)
        : coding(c), sequences(s), slots(n), rotated(r),
          codes(std::size_t(s) * kKv * n * mg::kv_code_bytes(c)),
          scales(std::size_t(s) * kKv * n * mg::kv_scale_bytes(c)) {}
    [[nodiscard]] std::size_t rows() const { return std::size_t(sequences) * kKv * slots; }
    [[nodiscard]] mg::KvPlaneView view() {
        mg::KvPlaneView v;
        v.codes      = static_cast<std::uint8_t*>(codes.p);
        v.scales     = static_cast<std::uint8_t*>(scales.p);
        v.code_row   = mg::kv_code_bytes(coding);
        v.scale_row  = mg::kv_scale_bytes(coding);
        v.code_head  = std::int64_t(slots) * v.code_row;
        v.scale_head = std::int64_t(slots) * v.scale_row;
        v.code_seq   = v.code_head * kKv;
        v.scale_seq  = v.scale_head * kKv;
        v.coding     = coding;
        v.rotated    = rotated;
        return v;
    }
    [[nodiscard]] std::size_t row(int sequence, int head, int slot) const {
        return (std::size_t(sequence) * kKv + std::size_t(head)) * std::size_t(slots) +
               std::size_t(slot);
    }
};

struct HostPlane {
    std::vector<std::uint8_t> codes, scales;
    std::vector<double> values; // [row][128]
    explicit HostPlane(const Plane& p)
        : codes(download<std::uint8_t>(p.codes, p.rows() * mg::kv_code_bytes(p.coding))),
          scales(download<std::uint8_t>(p.scales, p.rows() * mg::kv_scale_bytes(p.coding))),
          values(p.rows() * kD) {
        for (std::size_t r = 0; r < p.rows(); ++r) {
            const auto x = decode_row(p.coding, codes.data() + r * mg::kv_code_bytes(p.coding),
                                      scales.data() + r * mg::kv_scale_bytes(p.coding));
            std::copy(x.begin(), x.end(), values.begin() + std::ptrdiff_t(r * kD));
        }
    }
    // The value as the planes' readers see it: the decode rounded to FP16.
    [[nodiscard]] double half(std::size_t row, int d) const {
        return __half2float(__float2half(float(values[row * kD + std::size_t(d)])));
    }
};

// Stores a prompt chunk's rows of sequence 0 (slots [first, slots)) and decode rows of sequence 1
// at shuffled slots [3, slots); returns the F16 rows written, [sequence][head][slot] (zero where
// none was).
std::vector<__half> fill_plane(Plane& plane, float sigma, int first, std::mt19937& rng,
                               std::vector<bool>& written) {
    std::normal_distribution<float> d(0.0f, sigma);
    const std::size_t per_seq = std::size_t(kKv) * plane.slots * kD;
    std::vector<__half> rows(per_seq * 2, __float2half(0.0f));
    written.assign(plane.rows(), false);
    std::vector<__half> chunk(per_seq);
    for (auto& x : chunk) { x = __float2half(d(rng)); }
    std::vector<std::int32_t> slots(std::size_t(plane.slots - 3));
    std::iota(slots.begin(), slots.end(), 3);
    std::shuffle(slots.begin(), slots.end(), rng);
    const int n = int(slots.size());
    std::vector<__half> decode(std::size_t(kKv) * n * kD);
    for (auto& x : decode) { x = __float2half(d(rng)); }
    check(cudaMemset(plane.codes.p, 0, plane.codes.bytes), "codes");
    check(cudaMemset(plane.scales.p, 0, plane.scales.bytes), "scales");
    DeviceBuffer d_chunk = upload(chunk), d_decode = upload(decode), d_slots = upload(slots),
                 d_seqs = upload(std::vector<std::int32_t>(std::size_t(n), 1));
    k::KvStoreArgs a;
    a.src             = ptr<__half>(d_chunk);
    a.src_head_stride = std::int64_t(plane.slots) * kD;
    a.src_first       = first;
    a.dst_first       = first;
    a.sequence        = 0;
    a.rows            = plane.slots - first;
    a.heads           = kKv;
    a.dst             = plane.view();
    k::kv_store(a, nullptr);
    a                 = {};
    a.src             = ptr<__half>(d_decode);
    a.src_head_stride = std::int64_t(n) * kD;
    a.dst_slots       = ptr<std::int32_t>(d_slots);
    a.sequences       = ptr<std::int32_t>(d_seqs);
    a.rows            = n;
    a.heads           = kKv;
    a.dst             = plane.view();
    k::kv_store(a, nullptr);
    check(cudaDeviceSynchronize(), "kv_store");
    for (int h = 0; h < kKv; ++h) {
        for (int s = first; s < plane.slots; ++s) {
            std::copy_n(chunk.data() + (std::size_t(h) * plane.slots + s) * kD, kD,
                        rows.data() + (std::size_t(h) * plane.slots + s) * kD);
            written[plane.row(0, h, s)] = true;
        }
        for (int r = 0; r < n; ++r) {
            std::copy_n(decode.data() + (std::size_t(h) * n + r) * kD, kD,
                        rows.data() + per_seq + (std::size_t(h) * plane.slots + slots[r]) * kD);
            written[plane.row(1, h, slots[r])] = true;
        }
    }
    return rows;
}

void store_case(const char* name, KvCoding coding, bool rotated, double bound, std::mt19937& rng) {
    Plane plane(coding, 2, 300, rotated);
    std::vector<bool> written;
    const auto rows = fill_plane(plane, rotated ? 1.5f : 1.0f, 40, rng, written);
    const HostPlane host(plane);
    double num_ = 0, den = 0;
    std::size_t untouched = 0, unwritten = 0;
    for (std::size_t r = 0; r < plane.rows(); ++r) {
        if (!written[r]) {
            ++unwritten;
            bool zero = true;
            for (std::size_t b = 0; b < std::size_t(mg::kv_code_bytes(coding)); ++b) {
                zero &= host.codes[r * mg::kv_code_bytes(coding) + b] == 0;
            }
            untouched += zero ? 1 : 0;
            continue;
        }
        std::vector<double> x(kD);
        for (int i = 0; i < kD; ++i) { x[i] = __half2float(rows[r * kD + i]); }
        if (rotated) {
            x = test::hadamard128(x.data());
            for (auto& v : x) { v /= 8.0; }
        }
        for (int i = 0; i < kD; ++i) {
            const double e = host.values[r * kD + i] - x[i];
            num_ += e * e;
            den += x[i] * x[i];
        }
    }
    const double rel = std::sqrt(num_ / den);
    report(rel < bound && untouched == unwritten,
           std::string(name) + " kv_store: rel RMS err " + num(rel) + ", unwritten rows zero " +
               std::to_string(untouched) + " of " + std::to_string(unwritten));
}

void load_case(const char* name, KvCoding coding, std::mt19937& rng) {
    Plane plane(coding, 2, 300);
    std::vector<bool> written;
    (void)fill_plane(plane, 1.0f, 0, rng, written);
    const HostPlane host(plane);
    const int begin = 17, end = 260, sequence = 1;
    std::vector<__half> pattern(std::size_t(kKv) * plane.slots * kD);
    for (std::size_t i = 0; i < pattern.size(); ++i) { pattern[i] = __float2half(float(i % 97) - 48); }
    DeviceBuffer d_dst = upload(pattern);
    k::KvLoadArgs a;
    a.src             = plane.view();
    a.sequence        = sequence;
    a.begin           = begin;
    a.end             = end;
    a.heads           = kKv;
    a.dst             = ptr<__half>(d_dst);
    a.dst_head_stride = std::int64_t(plane.slots) * kD;
    k::kv_load(a, nullptr);
    check(cudaDeviceSynchronize(), "kv_load");
    const auto got = download<__half>(d_dst, pattern.size());
    std::size_t wrong = 0;
    for (int h = 0; h < kKv; ++h) {
        for (int s = 0; s < plane.slots; ++s) {
            for (int i = 0; i < kD; ++i) {
                const std::size_t at = (std::size_t(h) * plane.slots + s) * kD + i;
                const double want    = s >= begin && s < end
                                           ? host.half(plane.row(sequence, h, s), i)
                                           : double(__half2float(pattern[at]));
                wrong += double(__half2float(got[at])) == want ? 0 : 1;
            }
        }
    }
    report(wrong == 0, std::string(name) + " kv_load slots [17, 260): wrong " + std::to_string(wrong));
}

void plane_attention_case(const char* name, KvCoding key, KvCoding value, bool rotated,
                          const std::vector<int>& positions, const std::vector<int>& sequences,
                          int splits, std::mt19937& rng) {
    const int b = int(positions.size());
    Plane kp(key, 2, *std::max_element(positions.begin(), positions.end()) + 1, rotated),
        vp(value, 2, kp.slots);
    std::vector<bool> written;
    (void)fill_plane(kp, 1.5f, 0, rng, written);
    (void)fill_plane(vp, 1.0f, 0, rng, written);
    const HostPlane hk(kp), hv(vp);
    auto q     = gaussian(std::size_t(b) * kQuery * kD, 1.0f, rng);
    auto gates = gaussian(std::size_t(b) * kQuery * kD, 2.0f, rng);
    std::vector<std::int32_t> seqs(sequences.begin(), sequences.end()), pos(positions.begin(), positions.end());
    const float scale = 1.0f / std::sqrt(float(kD));
    DeviceBuffer dq = upload(q), dg = upload(gates), ds = upload(seqs), dp = upload(pos),
                 partial(k::decode_attention_workspace_floats(b, kQuery, splits) * 4),
                 out(std::size_t(b) * kQuery * kD * 2);
    k::DecodeAttentionArgs a;
    a.q           = ptr<float>(dq);
    a.k_plane     = kp.view();
    a.v_plane     = vp.view();
    a.sequences   = ptr<std::int32_t>(ds);
    a.positions   = ptr<std::int32_t>(dp);
    a.batch       = b;
    a.query_heads = kQuery;
    a.kv_heads    = kKv;
    a.splits      = splits;
    a.scale       = scale;
    a.gate        = ptr<float>(dg);
    a.gate_stride = kQuery * kD;
    a.partial     = ptr<float>(partial);
    a.out         = ptr<__nv_bfloat16>(out);
    const bool paired = key == KvCoding::Int8G64 && value == KvCoding::Int8G64;
    if (paired) { partial.fill(); } // inactive splits are untouched
    k::decode_attention(a, nullptr);
    check(cudaDeviceSynchronize(), "decode_attention planes");
    const auto got = download<__nv_bfloat16>(out, std::size_t(b) * kQuery * kD);
    if (paired) {
        const auto sums = download<float>(partial, partial.bytes / sizeof(float));
        partial.fill();
        out.fill();
        a.pair_rows = true;
        k::decode_attention(a, nullptr);
        check(cudaDeviceSynchronize(), "paired INT8 attention");
        const auto paired_sums = download<float>(partial, sums.size());
        const auto result      = download<__nv_bfloat16>(out, got.size());
        report(std::memcmp(sums.data(), paired_sums.data(), partial.bytes) == 0 &&
                   std::memcmp(got.data(), result.data(), out.bytes) == 0,
               "INT8 paired and single splits and outputs agree bit for bit");
    }
    const double rms = attention_error(
        b, positions, 0, 0, q, gates, scale, got,
        [&](int s, int kv, int slot, int i) { return hk.half(kp.row(s, kv, slot), i); },
        [&](int s, int kv, int slot, int i) { return hv.half(vp.row(s, kv, slot), i); }, seqs);
    report(rms < 6e-3, std::string(name) + " decode_attention rows " + std::to_string(b) +
                           " splits " + std::to_string(splits) + " rms " + num(rms));
    bool refused = false;
    a.ring       = 2048;
    a.window     = kWindow;
    try {
        k::decode_attention(a, nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    if (key == KvCoding::Int8G64 && value == KvCoding::Int8G64) {
        report(refused, "decode_attention refuses quantized planes over a ring");
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 rng(1218);
        fractional_case();
        fractional_int8_case();
        embed_case(true, rng);
        embed_case(false, rng);
        bf16_embed_case(rng);
        norm_case(true, rng);
        norm_case(false, rng);
        tail_case(true, rng);
        tail_case(false, rng);
        auto lora_rng = rng;
        tail_case(false, lora_rng, true);

        qkv_case(true, 2560, {0, 1, 2047, 2048, 5000}, rng);
        qkv_case(false, 0, {0, 1, 700, 4000, 4001}, rng);
        qkv_case(true, 2560, {10, 10, 11, 11}, rng, {}, 2);
        qkv_case(true, 2560, {3000, 3001, 3000, 3001}, rng, {3000, 3001, 3002, 3003});
        gate_case(false, rng);
        gate_case(true, rng);

        mask_case(37, 0, 0, 0, false);
        mask_case(64, 3000, 0, 0, false);
        mask_case(64, 3000, 2560, kWindow, false);
        mask_case(300, 2400, 2560, kWindow, false);
        mask_case(20, 1000, 0, 0, true, 4);
        mask_case(20, 2600, 2560, kWindow, true, 4);
        ring_copy_case(rng);
        swiglu_case(rng);
        logits_case(rng);
        scatter_and_convert_case(rng);

        // Sliding blocks: the window in a ring of 2560 slots, short and long contexts, one and
        // sixteen splits, two sequences; a verification's rows across the window's edge.
        const std::vector<std::vector<int>> paths{
            {0}, {0, 1}, {0, 2}, {0, 1, 3}, {0, 2, 4}, {0, 2, 4, 5}};
        attention_case({0, 0, 1, {0, 1, 1, 2, 2, 3}, 6, paths}, rng);
        attention_case({2560, kWindow, 16, {2558, 2559, 2559, 2560, 2560, 2561}, 6, paths}, rng);
        attention_case({2560, kWindow, 16, {0}}, rng);
        attention_case({2560, kWindow, 16, {5, 2047}}, rng);
        attention_case({2560, kWindow, 16, {2048, 5000}}, rng);
        attention_case({2560, kWindow, 1, {3001}}, rng);
        attention_case({2560, kWindow, 16, {2046, 2047, 2048, 2049, 2050, 2051, 2052, 2053}, 8}, rng);
        // Full blocks: a linear cache, splits from one to 128 with empty ones past the keys.
        attention_case({0, 0, 1, {0}}, rng);
        attention_case({0, 0, 64, {40, 4999}}, rng);
        attention_case({0, 0, 128, {6000}}, rng);
        attention_case({0, 0, 60, {999}}, rng);
        attention_case({0, 0, 12, {199, 200, 201, 202}, 4}, rng);

        store_case("int8", KvCoding::Int8G64, false, 8.0e-3, rng);
        store_case("Int4G32", KvCoding::Int4G32, false, 1.1e-1, rng);
        store_case("Lloyd4 rotated", KvCoding::Lloyd4, true, 1.2e-1, rng);
        store_case("Fp8Row", KvCoding::Fp8Row, false, 6.0e-2, rng);
        store_case("Mxfp8", KvCoding::Mxfp8, false, 6.0e-2, rng);
        store_case("Nvfp4G16", KvCoding::Nvfp4G16, false, 1.5e-1, rng);
        store_case("Int4E8 rotated", KvCoding::Int4E8, true, 2.0e-1, rng);
        store_case("RootE8 rotated", KvCoding::RootE8, true, 5.7e-1, rng);
        for (const auto& [name, coding] :
             {std::pair{"int8", KvCoding::Int8G64}, std::pair{"Int4G32", KvCoding::Int4G32},
              std::pair{"Lloyd4", KvCoding::Lloyd4}, std::pair{"Fp8Row", KvCoding::Fp8Row},
              std::pair{"Mxfp8", KvCoding::Mxfp8}, std::pair{"Nvfp4G16", KvCoding::Nvfp4G16},
              std::pair{"Int4E8", KvCoding::Int4E8}, std::pair{"RootE8", KvCoding::RootE8}}) {
            load_case(name, coding, rng);
        }
        // A pair across a split-size change, an equal-position pair from different
        // sequences and an unpaired row. The next case has a shared prefix and causal tails.
        constexpr auto i8 = KvCoding::Int8G64;
        plane_attention_case("int8", i8, i8, false, {2047, 2048, 2050, 2050, 2051},
                             {0, 0, 0, 1, 1}, 128, rng);
        // The 3090 has 82 splits. The first pair straddles the change from three
        // tiles per split to four, while the other pairs can still share full splits.
        plane_attention_case("int8", i8, i8, false,
                             {3935, 3936, 3937, 3938, 3939, 3940, 3941, 3942},
                             std::vector<int>(8), 82, rng);
        std::vector<int> positions(16);
        std::iota(positions.begin(), positions.end(), 4096);
        plane_attention_case("int8", i8, i8, false, positions, std::vector<int>(16), 128, rng);
        for (const auto& [name, key, value, rotated] :
             {std::tuple{"int8", KvCoding::Int8G64, KvCoding::Int8G64, false},
              std::tuple{"rk8v4", KvCoding::Int8G64, KvCoding::Int4G32, false},
              std::tuple{"rk4v4", KvCoding::Lloyd4, KvCoding::Int4G32, true},
              std::tuple{"fp8", KvCoding::Fp8Row, KvCoding::Fp8Row, false},
              std::tuple{"nvfp4", KvCoding::Nvfp4G16, KvCoding::Nvfp4G16, false},
              std::tuple{"k8v4", KvCoding::Fp8Row, KvCoding::Nvfp4G16, false},
              std::tuple{"mxfp8", KvCoding::Mxfp8, KvCoding::Mxfp8, false},
              std::tuple{"rk4v4-e8", KvCoding::Int4E8, KvCoding::Int4G32, true},
              std::tuple{"rk2v4-e8", KvCoding::RootE8, KvCoding::Int4G32, true}}) {
            plane_attention_case(name, key, value, rotated, {0, 900}, {0, 1}, 1, rng);
            plane_attention_case(name, key, value, rotated, {40, 1999}, {1, 0}, 64, rng);
            plane_attention_case(name, key, value, rotated, {1200, 1201, 1202, 1203}, {0, 0, 0, 0},
                                 16, rng);
        }
    } catch (const std::exception& error) {
        std::cout << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "all passed" : std::to_string(failures) + " failed") << '\n';
    return failures == 0 ? 0 : 1;
}
