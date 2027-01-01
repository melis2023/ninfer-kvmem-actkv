// Hy4-Flash's vision kernels against FP64 oracles, at the tower's widths (hidden 1152, MLP 4304,
// projector cells of 2 x 2 patches of 4608 values, text width 3072):
//  - embed: the patch projection's output, its bias and the learned 128 x 128 position grid
//    resampled bilinearly, for grids smaller and larger than the learned one and one patch wide;
//  - layer_norm, rms_norm, also of a row whose mean dwarfs its spread;
//  - add_bias, accumulate;
//  - gelu_tanh and gelu_erf, their negative tails too;
//  - merge of 2 x 2 patches into a cell's channel-major row;
//  - span: the projector's rows plus their bias and the newline row after each row of cells;
//  - place_rows: an image's rows into every stream-0 slot of the text residual.
// A BF16 output is compared with the oracle's rounding of its exact value; the two may differ by a
// step where the FP32 arithmetic lands on the other side of a rounding boundary. Values that only
// move (merge, the newline rows, place_rows) must match bit for bit.

#include "largest_error.h"
#include "models/hy4_flash/kernels.h"
#include "models/hy4_flash/vision_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace vk = ninfer::models::hy4_flash::vision_kernels;
using bf16   = __nv_bfloat16;

constexpr int kHidden = 1152, kWidth = 4304, kMerge = 2, kText = 3072, kGrid = 128;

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

template <class T>
struct Device {
    T* p          = nullptr;
    std::size_t n = 0;

    explicit Device(std::size_t count) : n(count) {
        check(cudaMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(T)), "malloc");
    }

    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }

    ~Device() { cudaFree(p); }

    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] std::vector<T> host() const {
        check(cudaDeviceSynchronize(), "kernel");
        std::vector<T> out(n);
        check(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }
};

std::vector<float> normal(std::size_t n, float sigma, std::mt19937& rng, float mean = 0.0f) {
    std::normal_distribution<float> dist(mean, sigma);
    std::vector<float> v(n);
    for (auto& x : v) { x = dist(rng); }
    return v;
}

std::vector<bf16> to_bf16(const std::vector<float>& v) {
    std::vector<bf16> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) { out[i] = __float2bfloat16_rn(v[i]); }
    return out;
}

double value(bf16 x) { return __bfloat162float(x); }

std::uint16_t bits(bf16 x) {
    std::uint16_t b = 0;
    std::memcpy(&b, &x, 2);
    return b;
}

// BF16 outputs against the oracle's rounding of the exact values: how many differ, and the largest
// difference in steps of BF16 at the oracle's value. `slack` is an absolute error the FP32
// arithmetic before the rounding may carry: an output within half a step plus it of the exact value
// counts as equal.
struct Tally {
    std::size_t values = 0, off = 0;
    double worst = 0.0;

    void add(bf16 got, double exact, double slack = 0.0) {
        ++values;
        const double want = value(__float2bfloat16_rn(float(exact)));
        if (value(got) == want) { return; }
        const double step =
            std::ldexp(1.0, std::max(std::ilogb(std::max(std::fabs(want), 1e-37)), -126) - 7);
        if (slack > 0.0 && std::fabs(value(got) - exact) <= 0.5 * step + slack) { return; }
        ++off;
        const double steps =
            std::isfinite(value(got)) ? std::fabs(value(got) - want) / step : INFINITY;
        if (!(steps <= worst)) { worst = steps; }
    }

    [[nodiscard]] bool good() const { return double(off) <= 0.01 * double(values) && worst <= 1.0; }

    [[nodiscard]] std::string str() const {
        return std::to_string(off) + "/" + std::to_string(values) + " off by " + num(worst) +
               " steps";
    }
};

// The release resamples the grid with torch's bilinear interpolate at scale (side + 0.1) / grid.
struct Axis {
    int first, second;
    double weight;
};

Axis axis(int i, int side) {
    const double at = (i + 0.5) / ((side + 0.1) / kGrid) - 0.5;
    const double lo = std::floor(at);
    const auto edge = [](double v) { return int(std::clamp(v, 0.0, double(kGrid - 1))); };
    return {edge(lo), edge(lo + 1), std::clamp(at - edge(lo), 0.0, 1.0)};
}

void embed(int grid_w, int grid_h, const std::vector<float>& table, const Device<float>& positions,
           std::mt19937& rng) {
    const int patches = grid_w * grid_h;
    const auto x      = normal(std::size_t(patches) * kHidden, 1.0f, rng);
    const auto bias   = normal(kHidden, 0.5f, rng);
    Device<float> dx(x), db(bias), dh(x.size());
    vk::embed(dx.p, db.p, positions.p, kGrid, grid_w, grid_h, kHidden, dh.p, nullptr);
    const auto got = dh.host();
    double worst   = 0.0;
    for (int p = 0; p < patches; ++p) {
        const Axis r = axis(p / grid_w, grid_h), c = axis(p % grid_w, grid_w);
        const auto at = [&](int row, int column, int i) {
            return double(table[(std::size_t(row) * kGrid + column) * kHidden + i]);
        };
        for (int i = 0; i < kHidden; ++i) {
            const double top =
                at(r.first, c.first, i) * (1 - c.weight) + at(r.first, c.second, i) * c.weight;
            const double low =
                at(r.second, c.first, i) * (1 - c.weight) + at(r.second, c.second, i) * c.weight;
            const std::size_t k = std::size_t(p) * kHidden + i;
            ninfer::test::keep_largest(worst,
                                       std::fabs(got[k] - (top * (1 - r.weight) + low * r.weight +
                                                           double(x[k]) + bias[std::size_t(i)])));
        }
    }
    // A sampling point is below 128, an FP32 unit there 2^-17, each weight a few of them off; the
    // table's values are below 5.
    report(worst <= 3e-4, "embed " + std::to_string(grid_w) + " x " + std::to_string(grid_h) +
                              ": largest error " + num(worst));
}

void norms(int patches, float offset, std::mt19937& rng) {
    const float eps = 1e-5f;
    const auto h    = normal(std::size_t(patches) * kHidden, 1.5f, rng, offset);
    const auto norm = normal(kHidden, 0.3f, rng, 1.0f), bias = normal(kHidden, 0.3f, rng);
    Device<float> dh(h), dn(norm), db(bias);
    Device<bf16> layer(h.size()), rms(h.size());
    vk::layer_norm(dh.p, patches, kHidden, dn.p, db.p, eps, layer.p, nullptr);
    vk::rms_norm(dh.p, patches, kHidden, dn.p, eps, rms.p, nullptr);
    const auto got_layer = layer.host(), got_rms = rms.host();
    Tally a, b;
    for (int p = 0; p < patches; ++p) {
        const float* row = h.data() + std::size_t(p) * kHidden;
        double sum = 0.0, squares = 0.0, spread = 0.0;
        for (int i = 0; i < kHidden; ++i) {
            sum += row[i];
            squares += double(row[i]) * row[i];
        }
        const double mean = sum / kHidden;
        for (int i = 0; i < kHidden; ++i) { spread += (row[i] - mean) * (row[i] - mean); }
        const double by_spread = 1.0 / std::sqrt(spread / kHidden + eps);
        const double by_square = 1.0 / std::sqrt(squares / kHidden + eps);
        for (int i = 0; i < kHidden; ++i) {
            const std::size_t k = std::size_t(p) * kHidden + i;
            const double n = norm[std::size_t(i)], v = (row[i] - mean) * by_spread * n;
            // The FP32 mean and the subtraction err by a few units of the mean's last place, the
            // sum with the bias by one of its terms'.
            const double slack = std::ldexp(std::fabs(mean) * by_spread * std::fabs(n) * 4 +
                                                std::fabs(v) + std::fabs(bias[std::size_t(i)]),
                                            -23) *
                                 2;
            a.add(got_layer[k], v + bias[std::size_t(i)], slack);
            b.add(got_rms[k], row[i] * by_square * n);
        }
    }
    report(a.good(), "layer_norm, mean " + num(offset) + ": " + a.str());
    report(b.good(), "rms_norm, mean " + num(offset) + ": " + b.str());
}

void biases(int rows, int width, std::mt19937& rng) {
    const auto x    = normal(std::size_t(rows) * width, 2.0f, rng);
    const auto h0   = normal(x.size(), 2.0f, rng);
    const auto bias = normal(std::size_t(width), 0.5f, rng);
    Device<float> dx(x), db(bias), dh(h0);
    Device<bf16> sum(x.size()), smooth(x.size()), exact(x.size());
    vk::add_bias(dx.p, db.p, rows, width, sum.p, nullptr);
    vk::gelu_tanh(dx.p, db.p, rows, width, smooth.p, nullptr);
    vk::gelu_erf(dx.p, db.p, rows, width, exact.p, nullptr);
    vk::accumulate(dh.p, dx.p, db.p, rows, width, nullptr);
    const auto got_sum = sum.host(), got_smooth = smooth.host(), got_exact = exact.host();
    const auto got_h = dh.host();
    Tally s, t, e;
    double worst = 0.0;
    for (std::size_t k = 0; k < x.size(); ++k) {
        const double b = bias[k % std::size_t(width)], v = double(x[k]) + b;
        // One FP32 addition: half a unit of its result's last place.
        const double slack = std::ldexp(std::fabs(v), -23);
        s.add(got_sum[k], v, slack);
        // tanh near -1 leaves the FP32 factor 1 + tanh a few units of 1 off.
        t.add(got_smooth[k],
              0.5 * v * (1.0 + std::tanh(std::sqrt(2.0 / std::numbers::pi) *
                                         (v + 0.044715 * v * v * v))),
              std::ldexp(std::fabs(v) * 2 + 1, -22));
        e.add(got_exact[k], 0.5 * v * std::erfc(-v / std::sqrt(2.0)), slack * 2);
        const double bound =
            std::ldexp(std::fabs(double(x[k])) + std::fabs(b) + std::fabs(h0[k]), -23);
        ninfer::test::keep_largest(worst, std::fabs(got_h[k] - (v + h0[k])) / bound);
    }
    const std::string size = std::to_string(rows) + " x " + std::to_string(width) + ": ";
    report(s.good(), "add_bias " + size + s.str());
    report(t.good(), "gelu_tanh " + size + t.str());
    report(e.good(), "gelu_erf " + size + e.str());
    report(worst <= 1.0, "accumulate " + size + num(worst) + " of its FP32 bound");
}

void merge(int grid_w, int grid_h, int hidden, std::mt19937& rng) {
    const auto x       = to_bf16(normal(std::size_t(grid_w) * grid_h * hidden, 1.0f, rng));
    const int features = hidden * kMerge * kMerge, columns = grid_w / kMerge;
    Device<bf16> dx(x), cells(x.size());
    vk::merge(dx.p, grid_w, grid_h, hidden, kMerge, cells.p, nullptr);
    const auto got    = cells.host();
    std::size_t wrong = 0;
    for (int y = 0; y < grid_h; ++y) {
        for (int column = 0; column < grid_w; ++column) {
            const std::size_t cell = std::size_t(y / kMerge) * columns + column / kMerge;
            for (int c = 0; c < hidden; ++c) {
                const std::size_t at = cell * features + std::size_t(c) * kMerge * kMerge +
                                       (y % kMerge) * kMerge + column % kMerge;
                wrong += bits(got[at]) != bits(x[(std::size_t(y) * grid_w + column) * hidden + c]);
            }
        }
    }
    report(wrong == 0, "merge " + std::to_string(grid_w) + " x " + std::to_string(grid_h) + ": " +
                           std::to_string(wrong) + " values differ");
}

void span(int rows, int columns, std::mt19937& rng) {
    const auto x       = normal(std::size_t(rows) * columns * kText, 1.0f, rng);
    const auto bias    = normal(kText, 0.5f, rng);
    const auto newline = normal(kText, 1.0f, rng);
    Device<float> dx(x), db(bias), dn(newline);
    Device<bf16> out(std::size_t(rows) * (columns + 1) * kText);
    vk::span(dx.p, db.p, dn.p, rows, columns, kText, out.p, nullptr);
    const auto got      = out.host();
    std::size_t learned = 0;
    Tally tally;
    for (int y = 0; y < rows; ++y) {
        for (int c = 0; c <= columns; ++c) {
            const bf16* row = got.data() + (std::size_t(y) * (columns + 1) + c) * kText;
            for (int i = 0; i < kText; ++i) {
                if (c == columns) {
                    learned += bits(row[i]) != bits(__float2bfloat16_rn(newline[std::size_t(i)]));
                } else {
                    tally.add(row[i], double(x[(std::size_t(y) * columns + c) * kText + i]) +
                                          bias[std::size_t(i)]);
                }
            }
        }
    }
    report(learned == 0 && tally.good(),
           "span " + std::to_string(rows) + " x " + std::to_string(columns) + ": " +
               std::to_string(learned) + " newline values differ, cells " + tally.str());
}

void place_rows(std::mt19937& rng) {
    constexpr int kCount = 5, kStreams = 4;
    const auto rows   = to_bf16(normal(std::size_t(kCount) * kText, 1.0f, rng));
    const auto before = normal(std::size_t(kCount) * kStreams * kText, 1.0f, rng);
    Device<bf16> dr(rows);
    Device<float> dh(before);
    ninfer::models::hy4_flash::kernels::place_rows(dr.p, kCount, kText, dh.p,
                                                   std::int64_t(kStreams) * kText, nullptr);
    const auto got    = dh.host();
    std::size_t wrong = 0;
    for (std::size_t k = 0; k < got.size(); ++k) {
        const std::size_t row = k / (std::size_t(kStreams) * kText);
        const std::size_t in  = k % (std::size_t(kStreams) * kText);
        const float want      = in < kText ? float(value(rows[row * kText + in])) : before[k];
        wrong += got[k] != want;
    }
    report(wrong == 0, "place_rows: " + std::to_string(wrong) + " values differ");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 rng(4128);
        {
            const auto table = normal(std::size_t(kGrid) * kGrid * kHidden, 1.0f, rng);
            const Device<float> positions(table);
            embed(6, 4, table, positions, rng);
            embed(2, 200, table, positions, rng);
            embed(128, 2, table, positions, rng);
            embed(1, 1, table, positions, rng);
        }
        norms(5, 0.0f, rng);
        norms(3, 40.0f, rng);
        biases(3, kWidth, rng);
        biases(2, kHidden * kMerge * kMerge, rng);
        merge(6, 4, kHidden, rng);
        merge(2, 8, 128, rng);
        span(2, 3, rng);
        span(3, 1, rng);
        place_rows(rng);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Hy4-Flash vision kernels\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Hy4-Flash vision kernels: " << error.what() << '\n';
        return 1;
    }
}
