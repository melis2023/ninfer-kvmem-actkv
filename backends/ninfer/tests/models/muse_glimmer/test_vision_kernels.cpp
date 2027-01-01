// The Muse Glimmer vision tower's own kernels against independent host oracles, at the tower's
// shapes (hidden 1536, 16 heads of width 96, a 32 x 32 position table, an MLP of 8960):
//  - decode_mxfp8: E4M3 codes times E8M0 exponents, exact, over padded code and scale rows.
//  - embed: the position table sampled at each patch's center in the release's FP32 arithmetic
//    (taps outside the table dropped), rounded to BF16, added to the patch projection and
//    normalized (FP64 LayerNorm), for grids smaller and larger than the table, rows in a permuted
//    order.
//  - layer_norm into BF16 and FP32 rows, in place and scattered; qkv_rope's 2D rotation over the
//    biased products; residual; gelu with and without a bias; merge with and without a video's
//    2 x 2 pooling; overlay.

#include "core/device_buffer.h"
#include "largest_error.h"
#include "models/muse_glimmer/vision_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace vk = ninfer::models::muse_glimmer::vision_kernels;

constexpr int kHidden = 1536, kHeads = 16, kD = 96, kTable = 32, kMlp = 8960;
constexpr float kEps = 1e-5f;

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

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& values) {
    DeviceBuffer buffer(std::max<std::size_t>(values.size() * sizeof(T), 16));
    if (!values.empty()) { buffer.copy_from_host(values.data(), values.size() * sizeof(T)); }
    return buffer;
}

template <typename T>
std::vector<T> download(const DeviceBuffer& buffer, std::size_t count) {
    check(cudaDeviceSynchronize(), "kernel");
    std::vector<T> values(count);
    buffer.copy_to_host(values.data(), count * sizeof(T));
    return values;
}

template <typename T>
T* ptr(DeviceBuffer& b) {
    return static_cast<T*>(b.p);
}

double bf(__nv_bfloat16 x) { return double(__bfloat162float(x)); }
float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// A BF16 result within half an ulp of the oracle (2^-9 relative, doubled for the FP32 arithmetic
// before the rounding), with `floor` of absolute room for cancellation.
bool near_bf16(double got, double want, double floor = 1e-6) {
    return std::fabs(got - want) <= std::ldexp(std::fabs(want), -8) + floor;
}

std::vector<float> gaussian(std::size_t n, float sigma, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> v(n);
    for (auto& x : v) { x = d(rng); }
    return v;
}

// Each step rounded to FP32, never fused: the release's numpy arithmetic.
float fmul(float a, float b) {
    volatile float r = a * b;
    return r;
}
float fadd(float a, float b) {
    volatile float r = a + b;
    return r;
}
float fsub(float a, float b) {
    volatile float r = a - b;
    return r;
}

// E4M3 (fn): bias 7, subnormals m / 8 * 2^-6.
double e4m3_value(unsigned byte) {
    const unsigned e = (byte >> 3) & 15u, m = byte & 7u;
    const double v   = e == 0 ? std::ldexp(double(m) / 8.0, -6) : std::ldexp(1.0 + m / 8.0, int(e) - 7);
    return (byte & 0x80u) != 0 ? -v : v;
}

// ---- decode_mxfp8 ---------------------------------------------------------------------------------

void mxfp8_case(int rows, int k, int code_row, std::mt19937& rng) {
    const int scale_row = code_row / 32;
    std::vector<std::uint8_t> codes(std::size_t(rows) * code_row), scales(std::size_t(rows) * scale_row);
    std::uniform_int_distribution<int> byte(0, 255), exponent(100, 150);
    for (auto& c : codes) {
        do { c = std::uint8_t(byte(rng)); } while ((c & 0x7F) == 0x7F); // no NaN
    }
    for (auto& s : scales) { s = std::uint8_t(exponent(rng)); }
    auto d_codes = upload(codes), d_scales = upload(scales);
    DeviceBuffer out(std::size_t(rows) * k * 2);
    vk::decode_mxfp8(ptr<std::uint8_t>(d_codes), code_row, ptr<std::uint8_t>(d_scales), scale_row,
                     rows, k, ptr<__nv_bfloat16>(out), nullptr);
    const auto got = download<__nv_bfloat16>(out, std::size_t(rows) * k);
    std::size_t wrong = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < k; ++c) {
            const double want = e4m3_value(codes[std::size_t(r) * code_row + c]) *
                                std::ldexp(1.0, int(scales[std::size_t(r) * scale_row + c / 32]) - 127);
            wrong += bf(got[std::size_t(r) * k + c]) == want ? 0 : 1;
        }
    }
    report(wrong == 0, "decode_mxfp8 rows " + std::to_string(rows) + " k " + std::to_string(k) +
                           " padded to " + std::to_string(code_row) + ": " +
                           std::to_string(wrong) + " inexact");
}

// ---- embed ----------------------------------------------------------------------------------------

struct Tap {
    int low, high;
    float frac;
    bool low_valid, high_valid;
};

Tap axis_tap(int i, float scale, int size) {
    const float g = fsub(fmul(fadd(float(i), 0.5f), scale), 0.5f);
    const float f = std::floor(g);
    Tap t{int(f), int(f) + 1, fsub(g, f), false, false};
    t.low_valid  = t.low >= 0 && t.low < size;
    t.high_valid = t.high >= 0 && t.high < size;
    t.low        = std::clamp(t.low, 0, size - 1);
    t.high       = std::clamp(t.high, 0, size - 1);
    return t;
}

void embed_case(int grid_h, int grid_w, std::mt19937& rng) {
    const int n = grid_h * grid_w;
    const auto proj = gaussian(std::size_t(n) * kHidden, 1.0f, rng);
    const auto values = gaussian(std::size_t(kTable) * kTable * kHidden, 0.5f, rng);
    std::vector<__nv_bfloat16> table(values.size());
    std::transform(values.begin(), values.end(), table.begin(),
                   [](float v) { return __float2bfloat16_rn(v); });
    const auto w = gaussian(kHidden, 1.0f, rng), b = gaussian(kHidden, 0.1f, rng);
    std::vector<std::int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    auto d_proj = upload(proj), d_table = upload(table), d_order = upload(order);
    auto d_w = upload(w), d_b = upload(b);
    DeviceBuffer out(std::size_t(n) * kHidden * 4);
    vk::embed(ptr<float>(d_proj), ptr<__nv_bfloat16>(d_table), ptr<std::int32_t>(d_order), grid_h,
              grid_w, kTable, kTable, kHidden, ptr<float>(d_w), ptr<float>(d_b), kEps, ptr<float>(out),
              nullptr);
    const auto got = download<float>(out, std::size_t(n) * kHidden);
    const float scale_h = float(double(kTable) / grid_h), scale_w = float(double(kTable) / grid_w);
    double worst = 0;
    std::vector<double> v(kHidden);
    for (int r = 0; r < n; ++r) {
        const int p   = order[r];
        const Tap th  = axis_tap(p / grid_w, scale_h, kTable);
        const Tap tw  = axis_tap(p % grid_w, scale_w, kTable);
        const float oh = fsub(1.0f, th.frac), ow = fsub(1.0f, tw.frac);
        const float weight[4] = {th.low_valid && tw.low_valid ? fmul(oh, ow) : 0.0f,
                                 th.low_valid && tw.high_valid ? fmul(oh, tw.frac) : 0.0f,
                                 th.high_valid && tw.low_valid ? fmul(th.frac, ow) : 0.0f,
                                 th.high_valid && tw.high_valid ? fmul(th.frac, tw.frac) : 0.0f};
        const int index[4] = {th.low * kTable + tw.low, th.low * kTable + tw.high,
                              th.high * kTable + tw.low, th.high * kTable + tw.high};
        double mean = 0;
        for (int c = 0; c < kHidden; ++c) {
            float pos = 0.0f;
            for (int t = 0; t < 4; ++t) {
                pos = fadd(pos, fmul(__bfloat162float(table[std::size_t(index[t]) * kHidden + c]),
                                     weight[t]));
            }
            v[c] = double(proj[std::size_t(p) * kHidden + c]) + double(bf16_round(pos));
            mean += v[c];
        }
        mean /= kHidden;
        double var = 0;
        for (int c = 0; c < kHidden; ++c) { var += (v[c] - mean) * (v[c] - mean); }
        const double inv = 1.0 / std::sqrt(var / kHidden + double(kEps));
        for (int c = 0; c < kHidden; ++c) {
            const double want = (v[c] - mean) * inv * w[c] + b[c];
            ninfer::test::keep_largest(worst, std::fabs(got[std::size_t(r) * kHidden + c] - want) /
                                                  (std::fabs(want) + 1.0));
        }
    }
    report(worst < 2e-5, "embed grid " + std::to_string(grid_h) + "x" + std::to_string(grid_w) +
                             " worst " + num(worst));
}

// ---- layer_norm -----------------------------------------------------------------------------------

void layer_norm_case(bool scatter, bool in_place, std::mt19937& rng) {
    const int rows = 7;
    auto x         = gaussian(std::size_t(rows) * kHidden, 3.0f, rng);
    for (int c = 0; c < kHidden; ++c) { x[c] += 40.0f; } // a large mean
    const auto w = gaussian(kHidden, 1.0f, rng), b = gaussian(kHidden, 0.2f, rng);
    std::vector<std::int32_t> to(rows);
    std::iota(to.begin(), to.end(), 0);
    if (scatter) { std::shuffle(to.begin(), to.end(), rng); }
    auto d_x = upload(x), d_w = upload(w), d_b = upload(b), d_to = upload(to);
    DeviceBuffer out(std::size_t(rows) * kHidden * 2), f32(std::size_t(rows) * kHidden * 4);
    vk::layer_norm(ptr<float>(d_x), ptr<float>(d_w), ptr<float>(d_b), rows, kHidden, kEps,
                   ptr<__nv_bfloat16>(out), in_place ? ptr<float>(d_x) : ptr<float>(f32),
                   scatter ? ptr<std::int32_t>(d_to) : nullptr, nullptr);
    const auto got16 = download<__nv_bfloat16>(out, std::size_t(rows) * kHidden);
    const auto got32 = download<float>(in_place ? d_x : f32, std::size_t(rows) * kHidden);
    double worst = 0;
    bool rounded = true;
    for (int r = 0; r < rows; ++r) {
        double mean = 0, var = 0;
        for (int c = 0; c < kHidden; ++c) { mean += x[std::size_t(r) * kHidden + c]; }
        mean /= kHidden;
        for (int c = 0; c < kHidden; ++c) {
            const double d = x[std::size_t(r) * kHidden + c] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / kHidden + double(kEps));
        for (int c = 0; c < kHidden; ++c) {
            const double want = (x[std::size_t(r) * kHidden + c] - mean) * inv * w[c] + b[c];
            const std::size_t at = std::size_t(to[r]) * kHidden + c;
            ninfer::test::keep_largest(worst,
                                       std::fabs(got32[at] - want) / (std::fabs(want) + 1.0));
            rounded = rounded && near_bf16(bf(got16[at]), want, 1e-5);
        }
    }
    report(worst < 2e-5 && rounded, std::string("layer_norm") + (scatter ? " scattered" : "") +
                                        (in_place ? " in place" : "") + " worst " + num(worst));
}

// ---- qkv_rope -------------------------------------------------------------------------------------

void qkv_rope_case(int grid_h, int grid_w, int first, int rows, std::mt19937& rng) {
    const int n = grid_h * grid_w;
    std::vector<std::int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    const auto qkv = gaussian(std::size_t(rows) * 3 * kHidden, 2.0f, rng);
    const auto qb = gaussian(kHidden, 0.5f, rng), kb = gaussian(kHidden, 0.5f, rng),
               vb = gaussian(kHidden, 0.5f, rng);
    std::vector<float> inv_freq(kD / 4);
    for (int i = 0; i < kD / 4; ++i) {
        inv_freq[i] = float(1.0 / std::pow(10000.0, double(2 * i) / double(kD / 2)));
    }
    auto d_qkv = upload(qkv), d_qb = upload(qb), d_kb = upload(kb), d_vb = upload(vb);
    auto d_order = upload(order), d_inv = upload(inv_freq);
    DeviceBuffer out(std::size_t(rows) * 3 * kHidden * 2);
    vk::qkv_rope(ptr<float>(d_qkv), ptr<float>(d_qb), ptr<float>(d_kb), ptr<float>(d_vb),
                 ptr<std::int32_t>(d_order), first, rows, grid_w, kHidden, kD, ptr<float>(d_inv),
                 ptr<__nv_bfloat16>(out), nullptr);
    const auto got = download<__nv_bfloat16>(out, std::size_t(rows) * 3 * kHidden);
    std::size_t wrong = 0;
    for (int r = 0; r < rows; ++r) {
        const int p = order[first + r];
        for (int part = 0; part < 3; ++part) {
            const auto& bias = part == 0 ? qb : part == 1 ? kb : vb;
            const std::size_t base = std::size_t(r) * 3 * kHidden + std::size_t(part) * kHidden;
            for (int head = 0; head < kHeads; ++head) {
                for (int i = 0; i < kD / 2; ++i) {
                    const int j0 = head * kD + i, j1 = j0 + kD / 2;
                    const double x0 = double(qkv[base + j0]) + bias[j0];
                    const double x1 = double(qkv[base + j1]) + bias[j1];
                    double y0 = x0, y1 = x1;
                    if (part < 2) {
                        const double a = i < kD / 4 ? double(p % grid_w + 1) * inv_freq[i]
                                                    : double(p / grid_w + 1) * inv_freq[i - kD / 4];
                        y0 = x0 * std::cos(a) - x1 * std::sin(a);
                        y1 = x1 * std::cos(a) + x0 * std::sin(a);
                    }
                    const double room = 1e-5 * (std::fabs(x0) + std::fabs(x1));
                    wrong += near_bf16(bf(got[base + j0]), y0, room) ? 0 : 1;
                    wrong += near_bf16(bf(got[base + j1]), y1, room) ? 0 : 1;
                }
            }
        }
    }
    report(wrong == 0, "qkv_rope grid " + std::to_string(grid_h) + "x" + std::to_string(grid_w) +
                           " rows " + std::to_string(first) + "+" + std::to_string(rows) + ": " +
                           std::to_string(wrong) + " off");
}

// ---- residual, gelu, overlay ----------------------------------------------------------------------

void residual_case(std::mt19937& rng) {
    const int rows = 5;
    const auto h = gaussian(std::size_t(rows) * kHidden, 3.0f, rng),
               y = gaussian(std::size_t(rows) * kHidden, 1.0f, rng), b = gaussian(kHidden, 0.3f, rng);
    auto d_h = upload(h), d_y = upload(y), d_b = upload(b);
    vk::residual(ptr<float>(d_h), ptr<float>(d_y), ptr<float>(d_b), rows, kHidden, nullptr);
    const auto got = download<float>(d_h, std::size_t(rows) * kHidden);
    double worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double want = double(h[i]) + double(y[i]) + double(b[i % kHidden]);
        ninfer::test::keep_largest(worst, std::fabs(got[i] - want) / (std::fabs(want) + 1.0));
    }
    report(worst < 1e-6, "residual worst " + num(worst));
}

void gelu_case(bool bias, std::mt19937& rng) {
    const int rows = 3;
    const auto x = gaussian(std::size_t(rows) * kMlp, 3.0f, rng), b = gaussian(kMlp, 0.5f, rng);
    auto d_x = upload(x), d_b = upload(b);
    DeviceBuffer out(std::size_t(rows) * kMlp * 2);
    vk::gelu(ptr<float>(d_x), bias ? ptr<float>(d_b) : nullptr, rows, kMlp,
             ptr<__nv_bfloat16>(out), nullptr);
    const auto got = download<__nv_bfloat16>(out, std::size_t(rows) * kMlp);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double v    = double(x[i]) + (bias ? double(b[i % kMlp]) : 0.0);
        const double want = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
        wrong += near_bf16(bf(got[i]), want, 1e-6) ? 0 : 1;
    }
    report(wrong == 0, std::string("gelu") + (bias ? " with a bias" : "") + ": " +
                           std::to_string(wrong) + " off");
}

void overlay_case(std::mt19937& rng) {
    const int count = 6;
    const auto values = gaussian(std::size_t(count) * kHidden, 2.0f, rng);
    std::vector<__nv_bfloat16> rows(values.size());
    std::transform(values.begin(), values.end(), rows.begin(),
                   [](float v) { return __float2bfloat16_rn(v); });
    auto d_rows = upload(rows);
    DeviceBuffer h(std::size_t(count + 2) * kHidden * 4);
    check(cudaMemset(h.p, 0x7F, std::size_t(count + 2) * kHidden * 4), "memset");
    vk::overlay(ptr<float>(h) + kHidden, ptr<__nv_bfloat16>(d_rows), count, kHidden, nullptr);
    const auto got = download<float>(h, std::size_t(count + 2) * kHidden);
    std::size_t wrong = 0;
    float untouched;
    std::memset(&untouched, 0x7F, sizeof(untouched));
    for (std::size_t i = 0; i < got.size(); ++i) {
        const bool inside = i >= std::size_t(kHidden) && i < std::size_t(count + 1) * kHidden;
        const float want  = inside ? __bfloat162float(rows[i - kHidden]) : untouched;
        wrong += std::memcmp(&got[i], &want, 4) == 0 ? 0 : 1;
    }
    report(wrong == 0, "overlay: " + std::to_string(wrong) + " wrong");
}

// ---- merge ----------------------------------------------------------------------------------------

void merge_case(int grid_h, int grid_w, int pool, std::mt19937& rng) {
    const auto h = gaussian(std::size_t(grid_h) * grid_w * kHidden, 2.0f, rng);
    auto d_h     = upload(h);
    const int cells_h = grid_h / (2 * pool), cells_w = grid_w / (2 * pool);
    const std::size_t width = 4 * std::size_t(kHidden);
    DeviceBuffer out(std::size_t(cells_h) * cells_w * width * 2);
    vk::merge(ptr<float>(d_h), grid_h, grid_w, pool, kHidden, ptr<__nv_bfloat16>(out), nullptr);
    const auto got = download<__nv_bfloat16>(out, std::size_t(cells_h) * cells_w * width);
    std::size_t wrong = 0;
    for (int Y = 0; Y < cells_h; ++Y) {
        for (int X = 0; X < cells_w; ++X) {
            for (int c = 0; c < kHidden; ++c) {
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        // Pooled patch (2Y + dy, 2X + dx): the mean of its pool x pool patches,
                        // each rounded to BF16 first.
                        double sum = 0;
                        for (int a = 0; a < pool; ++a) {
                            for (int b = 0; b < pool; ++b) {
                                const int y = (2 * Y + dy) * pool + a, x = (2 * X + dx) * pool + b;
                                sum += bf16_round(h[(std::size_t(y) * grid_w + x) * kHidden + c]);
                            }
                        }
                        const double want = sum / double(pool * pool);
                        const std::size_t at = (std::size_t(Y) * cells_w + X) * width +
                                               std::size_t(c) * 4 + std::size_t(dy) * 2 + dx;
                        wrong += near_bf16(bf(got[at]), want, 1e-6) ? 0 : 1;
                    }
                }
            }
        }
    }
    report(wrong == 0, "merge grid " + std::to_string(grid_h) + "x" + std::to_string(grid_w) +
                           " pool " + std::to_string(pool) + ": " + std::to_string(wrong) + " off");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 rng(1219);
        mxfp8_case(5, 1536, 1536, rng);
        mxfp8_case(3, 1184, 1280, rng); // a width that is not a multiple of 128
        embed_case(6, 10, rng);         // smaller than the table: taps past its edges dropped
        embed_case(40, 44, rng);        // larger
        embed_case(32, 32, rng);        // equal: each patch its own row
        layer_norm_case(false, false, rng);
        layer_norm_case(true, false, rng);
        layer_norm_case(false, true, rng);
        qkv_rope_case(6, 8, 0, 48, rng);
        qkv_rope_case(64, 70, 1000, 37, rng);
        residual_case(rng);
        gelu_case(true, rng);
        gelu_case(false, rng);
        overlay_case(rng);
        merge_case(4, 6, 1, rng);
        merge_case(8, 12, 2, rng);
    } catch (const std::exception& error) {
        std::cout << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "all passed" : std::to_string(failures) + " failed") << '\n';
    return failures == 0 ? 0 : 1;
}
