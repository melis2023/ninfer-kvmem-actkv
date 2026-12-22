// Dexter-1's device kernels against FP64 oracles, at the model's widths:
//  - pixels: the JPEGs and resizes of vectors.h (CRC-32 of the release's bytes), a crop that leaves
//    the image, patches of two frames in merge order;
//  - products of both towers, BF16 and INT8: the operands are decoded with their stored scales, the
//    sum runs in FP64, then the activation, the rotation or the norm the kernel fuses. Token counts
//    end within a tile and reach the engine's largest pass; some rows carry fine codes;
//  - INT8 outputs: each group's scale is its largest magnitude over 127, each value within half a
//    step of the exact one, or within half a fine step where a row has fine codes;
//  - attention, both towers, with the queries' first token past zero: softmax in FP64. The products
//    with the values take weights in BF16, or each 64 keys' weights in 255 steps; the test allows
//    the error that rounding adds, at most and in the root mean square;
//  - the rotation and encoding of heads, the recurrent layer's convolution, gates and output, the
//    embeddings, the norms and the heads.
// Without a GPU the test is skipped.

#include "models/dexter/jpeg.h"
#include "models/dexter/kernels.h"
#include "models/dexter/pixels.h"
#include "models/dexter/pictures.h"
#include "models/dexter/vectors.h"
#include "ops/common/device_route.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace dx = ninfer::models::dexter;
namespace g  = dx::geometry;
namespace k  = dx::kernels;
using Half   = __nv_bfloat16;

constexpr double kInfinity = std::numeric_limits<double>::infinity();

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
        check(cudaMemset(p, 0, n * sizeof(T)), "clear");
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

std::mt19937 rng(20261215);

std::vector<float> normal(std::size_t n, float sigma, float mean = 0.0F) {
    std::normal_distribution<float> dist(mean, sigma);
    std::vector<float> v(n);
    for (auto& x : v) { x = dist(rng); }
    return v;
}

std::vector<float> uniform(std::size_t n, float low, float high) {
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<float> v(n);
    for (auto& x : v) { x = dist(rng); }
    return v;
}

std::vector<Half> halves(const std::vector<float>& x) {
    std::vector<Half> out;
    out.reserve(x.size());
    for (const float value : x) { out.push_back(__float2bfloat16_rn(value)); }
    return out;
}

std::vector<Half> normal_halves(std::size_t n, float sigma) { return halves(normal(n, sigma)); }

double value(Half x) { return __bfloat162float(x); }

double value(float x) { return x; }

double silu(double x) { return x / (1 + std::exp(-x)); }

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

double gelu_tanh(double x) {
    return 0.5 * x * (1 + std::tanh(std::sqrt(2 / std::numbers::pi) * (x + 0.044715 * x * x * x)));
}

double gelu_erf(double x) { return 0.5 * x * std::erfc(-x / std::sqrt(2.0)); }

// The tokens whose values are compared: the first and last, and those around the tiles' edges.
std::vector<int> sample(int count) {
    std::set<int> out;
    for (const int at : {0, 1, 31, 32, 63, 64, 100, 127, 128, count / 2, count - 2, count - 1}) {
        if (at >= 0 && at < count) { out.insert(at); }
    }
    return {out.begin(), out.end()};
}

// ---- operands and results
// ------------------------------------------------------------------------

// A matrix of either kind, and its values.
struct TestMatrix {
    int outputs, inputs;
    std::vector<float> value;
    std::optional<Device<Half>> bf16;
    std::optional<Device<std::int8_t>> code;
    std::optional<Device<__half>> scale;

    TestMatrix(int outputs, int inputs, bool int8, float sigma) : outputs(outputs), inputs(inputs) {
        const std::size_t count = std::size_t(outputs) * inputs;
        if (!int8) {
            const auto values = normal_halves(count, sigma);
            for (const Half x : values) { value.push_back(__bfloat162float(x)); }
            bf16.emplace(values);
            return;
        }
        std::uniform_int_distribution<int> codes(-127, 127);
        std::vector<std::int8_t> code_host(count);
        std::vector<__half> scale_host(count / k::kGroup);
        for (auto& x : scale_host) {
            x = __float2half(sigma / 64 * std::uniform_real_distribution<float>(0.5F, 2.0F)(rng));
        }
        value.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            code_host[i] = std::int8_t(codes(rng));
            value[i]     = float(code_host[i]) * __half2float(scale_host[i / k::kGroup]);
        }
        code.emplace(code_host);
        scale.emplace(scale_host);
    }

    [[nodiscard]] k::Matrix get() const {
        if (bf16) { return {bf16->p, {}}; }
        return {nullptr, {code->p, scale->p}};
    }
};

// Rows of either kind: as a kernel's input, random with their values; as its output, empty.
struct TestRows {
    int rows, width, fine_from = INT_MAX, fine_first = INT_MAX;
    std::vector<double> value; // of an input
    std::optional<Device<Half>> bf16;
    std::optional<Device<std::int8_t>> code, fine;
    std::optional<Device<float>> scale;

    // Rows from `fine_first` on have fine codes when it is not negative.
    TestRows(int count, int width, bool int8, int fine_at = -1)
        : rows(k::tiled(count)), width(width) {
        const std::size_t values = std::size_t(rows) * width;
        if (!int8) {
            bf16.emplace(values);
            return;
        }
        code.emplace(values);
        scale.emplace(values / k::kGroup);
        if (fine_at >= 0) {
            fine_first = fine_at;
            fine_from  = fine_at / k::kTile * k::kTile;
            fine.emplace(std::size_t(rows - fine_from) * width);
        }
    }

    TestRows& fill(float sigma) {
        const std::size_t count = std::size_t(rows) * width;
        value.resize(count);
        if (bf16) {
            const auto values = normal_halves(count, sigma);
            for (std::size_t i = 0; i < count; ++i) { value[i] = __bfloat162float(values[i]); }
            bf16.emplace(values);
            return *this;
        }
        std::uniform_int_distribution<int> codes(-127, 127);
        std::vector<std::int8_t> code_host(count), fine_host(fine ? fine->n : 0);
        const auto scales = uniform(count / k::kGroup, 0.5F * sigma / 64, 2 * sigma / 64);
        for (int row = 0; row < rows; ++row) {
            for (int i = 0; i < width; ++i) {
                const std::size_t at = std::size_t(row) * width + i;
                double steps = code_host[at] = std::int8_t(codes(rng));
                if (row >= fine_first) {
                    auto& rest = fine_host[std::size_t(row - fine_from) * width + i];
                    rest       = std::int8_t(codes(rng));
                    steps += double(rest) / k::kFineSteps;
                }
                value[at] = steps * scales[std::size_t(i / k::kGroup) * rows + row];
            }
        }
        code.emplace(code_host);
        scale.emplace(scales);
        if (fine) { fine.emplace(fine_host); }
        return *this;
    }

    [[nodiscard]] k::Rows get() const {
        if (bf16) { return {bf16->p, {}}; }
        return {nullptr, {code->p, scale->p, fine ? fine->p : nullptr, fine_from, fine_first}};
    }

    [[nodiscard]] const double* row(int token) const {
        return value.data() + std::size_t(token) * width;
    }
};

// x * matrix for one token, and the sum of the terms' magnitudes.
struct Product {
    std::vector<double> value, size;

    Product(const TestRows& x, const TestMatrix& m, int token)
        : value(std::size_t(m.outputs)), size(std::size_t(m.outputs)) {
        const double* const in = x.row(token);
        for (int row = 0; row < m.outputs; ++row) {
            const float* const w = m.value.data() + std::size_t(row) * m.inputs;
            double sum = 0, total = 0;
            for (int i = 0; i < m.inputs; ++i) {
                const double term = in[i] * w[i];
                sum += term;
                total += std::fabs(term);
            }
            value[std::size_t(row)] = sum;
            size[std::size_t(row)]  = total;
        }
    }
};

// Differences in units of what each value may be off by.
struct Judge {
    double worst = 0;

    void add(double got, double want, double allowed) {
        const double off = std::fabs(got - want) / allowed;
        if (!(off <= worst)) { worst = std::isnan(off) ? kInfinity : off; }
    }

    [[nodiscard]] bool good() const { return worst <= 1; }

    [[nodiscard]] std::string text() const { return ": " + num(worst) + " of the error allowed"; }
};

// Half a step of BF16 at `x`.
double half_step(double x) {
    return std::ldexp(0.5, std::max(std::ilogb(std::max(std::fabs(x), 1e-37)), -126) - 7);
}

// One token's row of an output against exact values that the arithmetic before the rounding may
// miss by `slack`.
class Result {
public:
    explicit Result(const TestRows& out) : out_(out) {
        if (out.bf16) {
            bf16_ = out.bf16->host();
        } else {
            code_  = out.code->host();
            scale_ = out.scale->host();
            if (out.fine) { fine_ = out.fine->host(); }
        }
    }

    void judge(Judge& to, int token, const std::vector<double>& want,
               const std::vector<double>& slack) const {
        const std::size_t width = std::size_t(out_.width), at = std::size_t(token) * width;
        if (out_.bf16) {
            for (std::size_t i = 0; i < width; ++i) {
                to.add(value(bf16_[at + i]), want[i], 1.01 * half_step(want[i]) + slack[i]);
            }
            return;
        }
        for (std::size_t first = 0; first < width; first += k::kGroup) {
            const double scale = scale_[first / k::kGroup * std::size_t(out_.rows) + token];
            double peak = 0, off = 0;
            for (std::size_t i = first; i < first + k::kGroup; ++i) {
                peak = std::max(peak, std::fabs(want[i]));
                off  = std::max(off, slack[i]);
            }
            to.add(scale * 127, peak, off + 1e-6 * peak);
            const bool fine = token >= out_.fine_first;
            for (std::size_t i = first; i < first + k::kGroup; ++i) {
                double steps = code_[at + i];
                if (token >= out_.fine_from) {
                    const int rest = fine_[std::size_t(token - out_.fine_from) * width + i];
                    if (!fine && rest != 0) { to.add(rest, 0, 0.5); }
                    steps += double(rest) / k::kFineSteps;
                }
                const double step = fine ? scale / k::kFineSteps : scale;
                to.add(steps * scale, want[i], 0.501 * step + slack[i] + 1e-6 * peak);
            }
        }
    }

private:
    const TestRows& out_;
    std::vector<Half> bf16_;
    std::vector<std::int8_t> code_, fine_;
    std::vector<float> scale_;
};

constexpr double kSum =
    3e-6; // of a sum's terms: what FP32 accumulation and the scales' products miss
constexpr cudaStream_t on = nullptr;

std::string kind(bool int8) { return int8 ? "INT8 " : "BF16 "; }

// ---- pixels
// --------------------------------------------------------------------------------------

std::vector<std::uint8_t> packed(const std::vector<uchar4>& pixels) {
    std::vector<std::uint8_t> out;
    out.reserve(pixels.size() * 3);
    for (const uchar4& p : pixels) { out.insert(out.end(), {p.x, p.y, p.z}); }
    return out;
}

void test_jpeg() {
    for (const auto& jpeg : dexter_vectors::kJpegs) {
        const auto bytes  = dexter_pictures::base64(jpeg.base64);
        const auto header = dx::read_jpeg_header(bytes);
        std::vector<std::uint32_t> blocks(header.blocks), values(std::size_t(header.blocks) * 64);
        (void)dx::decode_jpeg_coefficients(bytes, header, blocks, values);
        k::JpegImage image;
        image.width = header.width, image.height = header.height;
        image.components = header.components, image.rgb = header.rgb;
        image.h_max = header.h_max, image.v_max = header.v_max;
        for (int c = 0; c < header.components; ++c) {
            const auto& from = header.component[std::size_t(c)];
            auto& to         = image.plane[c];
            to.first_block = from.first_block, to.blocks_w = from.blocks_w;
            to.blocks_h = from.blocks_h, to.width = from.width, to.height = from.height;
            to.h = from.h, to.v = from.v;
            std::ranges::copy(from.quant, to.quant);
        }
        const Device<std::uint32_t> on_blocks(blocks), on_values(values);
        Device<std::uint8_t> samples(std::size_t(header.blocks) * 64);
        Device<uchar4> pixels(std::size_t(header.width) * header.height);
        k::inverse_dct(image, on_blocks.p, on_values.p, int(header.blocks), samples.p, on);
        k::samples_to_rgb(image, samples.p, pixels.p, on);
        report(dexter_pictures::crc32(packed(pixels.host())) == jpeg.rgb,
               std::string("jpeg ") + jpeg.name);
    }
}

std::vector<uchar4> picture(int width, int height) {
    const auto bytes = dexter_pictures::picture(width, height);
    std::vector<uchar4> out(std::size_t(width) * height);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = {bytes[i * 3], bytes[i * 3 + 1], bytes[i * 3 + 2], 255};
    }
    return out;
}

struct Axis {
    dx::ResizeAxis host;
    Device<int> first;
    Device<std::int16_t> weights;

    Axis(int inputs, int outputs)
        : host(dx::resize_axis(inputs, outputs)), first(host.first), weights(host.weights) {}

    [[nodiscard]] k::ResizeTable get() const {
        return {first.p, weights.p, host.inputs, host.outputs, host.taps, host.precision};
    }
};

void test_resize() {
    for (const auto& to : dexter_vectors::kResizes) {
        const Device<uchar4> in(picture(to.width, to.height));
        const Axis across(to.width, to.to_width), down(to.height, to.to_height);
        Device<uchar4> scratch(std::size_t(to.to_width) * to.height);
        Device<uchar4> out(std::size_t(to.to_width) * to.to_height);
        k::resize(in.p, to.width, to.height, 0, 0, across.get(), down.get(), scratch.p, out.p, on);
        report(dexter_pictures::crc32(packed(out.host())) == to.rgb,
               "resize " + std::to_string(to.width) + "x" + std::to_string(to.height) + " to " +
                   std::to_string(to.to_width) + "x" + std::to_string(to.to_height));
    }
    // A crop past the image's corner is the crop of the image on black.
    constexpr int width = 97, height = 61, side = 48, to = 96;
    const Axis axis(side, to);
    for (const auto& [x0, y0] : {std::pair{-12, -7}, {70, 40}, {20, 5}}) {
        const auto whole = picture(width, height);
        std::vector<uchar4> cut(std::size_t(side) * side);
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                const bool inside = x0 + x >= 0 && x0 + x < width && y0 + y >= 0 && y0 + y < height;
                cut[std::size_t(y) * side + x] =
                    inside ? whole[std::size_t(y0 + y) * width + x0 + x] : uchar4{0, 0, 0, 255};
            }
        }
        const Device<uchar4> in(whole), apart(cut);
        Device<uchar4> scratch(std::size_t(to) * side), a(std::size_t(to) * to), b(a.n);
        k::resize(in.p, width, height, x0, y0, axis.get(), axis.get(), scratch.p, a.p, on);
        k::resize(apart.p, side, side, 0, 0, axis.get(), axis.get(), scratch.p, b.p, on);
        report(packed(a.host()) == packed(b.host()),
               "a crop at " + std::to_string(x0) + ", " + std::to_string(y0));
    }
}

void test_patches() {
    constexpr int rows = 3, cols = 5, width = cols * 32, height = rows * 32;
    std::vector<uchar4> earlier = picture(width, height);
    std::vector<uchar4> newest  = earlier;
    std::ranges::reverse(newest);
    const auto levels = normal_halves(3 * 256, 1.0F);
    const Device<uchar4> first(earlier), second(newest);
    const Device<Half> values(levels);
    Device<Half> out(std::size_t(rows) * cols * 4 * g::kPatchValues);
    k::patchify(first.p, second.p, rows, cols, values.p, out.p, on);
    const auto got   = out.host();
    std::size_t same = 0, at = 0;
    for (int token = 0; token < rows * cols; ++token) {
        for (int sub = 0; sub < 4; ++sub) {
            const int y0 = (token / cols * 2 + sub / 2) * 16,
                      x0 = (token % cols * 2 + sub % 2) * 16;
            for (int channel = 0; channel < 3; ++channel) {
                for (const std::vector<uchar4>* frame : {&earlier, &newest}) {
                    for (int i = 0; i < 256; ++i) {
                        const uchar4 p  = (*frame)[std::size_t(y0 + i / 16) * width + x0 + i % 16];
                        const int level = channel == 0 ? p.x : channel == 1 ? p.y : p.z;
                        same +=
                            value(got[at++]) == value(levels[std::size_t(channel * 256 + level)]);
                    }
                }
            }
        }
    }
    report(same == got.size() && at == got.size(), "patches of two frames");
}

// ---- products
// ------------------------------------------------------------------------------------

// A product of `matrix` with the activation `exact`: launch(x, out) runs the kernel, exact(token,
// product) returns a row of values and their slack.
using Exact =
    std::function<std::pair<std::vector<double>, std::vector<double>>(int, const Product&)>;

void test_product(
    const std::string& name, bool int8, int inputs, int outputs, int width,
    const std::vector<int>& counts, bool fine_in, bool fine_out,
    const std::function<void(const TestRows&, const TestMatrix&, const TestRows&, int)>& launch,
    const Exact& exact) {
    const TestMatrix matrix(outputs, inputs, int8, 0.03F);
    for (const int count : counts) {
        TestRows x(count, inputs, int8, int8 && fine_in ? count - 41 : -1);
        const TestRows out(count, width, int8, int8 && fine_out ? count - 41 : -1);
        launch(x.fill(1.0F), matrix, out, count);
        Judge judge;
        const Result got(out);
        for (const int token : sample(count)) {
            const auto [want, slack] = exact(token, Product(x, matrix, token));
            got.judge(judge, token, want, slack);
        }
        report(judge.good(),
               kind(int8) + name + ", " + std::to_string(count) + " rows" + judge.text());
    }
}

void test_vision_products(bool banded) {
    const std::vector<int> counts = {130, 3668};
    for (const bool int8 : {false, true}) {
        if (banded && !int8) { continue; }
        // The rotation of q and k: rows d and d + 32 of a head of 64 turn by angle d.
        const auto biases = normal(3 * g::kVisionDim, 0.5F);
        const auto angles = uniform(std::size_t(k::tiled(counts.back())) * 32, -3.0F, 3.0F);
        std::vector<float2> turns;
        for (const float a : angles) { turns.push_back({std::cos(a), std::sin(a)}); }
        const Device<float> bias(biases);
        const Device<float2> rotation(turns);
        test_product(
            "vision q, k and v", int8, g::kVisionDim, 3 * g::kVisionDim, 3 * g::kVisionDim, counts,
            false, false,
            [&](const TestRows& x, const TestMatrix& m, const TestRows& out, int count) {
                k::vision_qkv(x.get(), m.get(), bias.p, rotation.p, out.get(), count, on);
            },
            [&](int token, const Product& y) {
                std::vector<double> want(y.value), slack(want.size());
                for (std::size_t i = 0; i < want.size(); ++i) { want[i] += biases[i]; }
                for (std::size_t i = 0; i < want.size(); ++i) {
                    slack[i] = kSum * (y.size[i] + y.size[i ^ 32] + 1);
                    if (i >= 2 * g::kVisionDim || (i & 32) != 0) { continue; }
                    const float2 r = turns[std::size_t(token) * 32 + i % 32];
                    const double a = want[i], b = want[i + 32];
                    want[i]      = a * r.x - b * r.y;
                    want[i + 32] = b * r.x + a * r.y;
                }
                return std::pair(want, slack);
            });

        const auto widths = normal(g::kVisionWidth, 0.5F);
        auto balances     = uniform(g::kVisionWidth, 0.5F, 2.0F);
        if (!int8) { std::ranges::fill(balances, 1.0F); }
        const Device<float> up_bias(widths), balance(balances);
        test_product(
            "vision MLP input", int8, g::kVisionDim, g::kVisionWidth, g::kVisionWidth, counts,
            false, false,
            [&](const TestRows& x, const TestMatrix& m, const TestRows& out, int count) {
                k::vision_mlp_up(x.get(), m.get(), up_bias.p, int8 ? balance.p : nullptr, out.get(),
                                 count, on);
            },
            [&](int, const Product& y) {
                std::vector<double> want(y.value.size()), slack(want.size());
                for (std::size_t i = 0; i < want.size(); ++i) {
                    want[i]  = gelu_tanh(y.value[i] + widths[i]) * balances[i];
                    slack[i] = kSum * (y.size[i] + 1) * balances[i];
                }
                return std::pair(want, slack);
            });
    }

    if (banded) { return; }
    // The merger and the patch embedding have BF16 matrices in both artifacts.
    const auto biases = normal(g::kMerged, 0.5F);
    const Device<float> bias(biases);
    test_product(
        "merger input", false, g::kMerged, g::kMerged, g::kMerged, {65, 917}, false, false,
        [&](const TestRows& x, const TestMatrix& m, const TestRows& out, int count) {
            k::merger_up(x.bf16->p, m.bf16->p, bias.p, out.bf16->p, count, on);
        },
        [&](int, const Product& y) {
            std::vector<double> want(y.value.size()), slack(want.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                want[i]  = gelu_erf(y.value[i] + biases[i]);
                slack[i] = kSum * (y.size[i] + 1);
            }
            return std::pair(want, slack);
        });
}

// Products that add to an FP32 stream, with the fused norm of the INT8 ones.
void test_residual_products(bool banded) {
    struct Case {
        const char* name;
        int outputs, inputs;
        bool biased, int8, norm;
        std::vector<int> counts;
    };

    std::vector<Case> cases;
    for (const bool int8 : {false, true}) {
        cases.push_back(
            {"mixer output", g::kHidden, g::kGdnInner, false, int8, false, {130, 1114}});
        cases.push_back({"MLP output", g::kHidden, g::kWidth, false, int8, false, {130, 1114}});
        cases.push_back(
            {"vision output", g::kVisionDim, g::kVisionDim, true, int8, false, {130, 3668}});
        cases.push_back(
            {"vision MLP output", g::kVisionDim, g::kVisionWidth, true, int8, false, {130, 3668}});
    }
    cases.push_back(
        {"mixer output and norm", g::kHidden, g::kGdnInner, false, true, true, {130, 640, 1114}});
    cases.push_back(
        {"MLP output and norm", g::kHidden, g::kWidth, false, true, true, {130, 640, 1114}});
    cases.push_back(
        {"patch embedding", g::kVisionDim, g::kPatchValues, true, false, false, {130, 3668}});
    cases.push_back({"merger output", g::kHidden, g::kMerged, true, false, false, {65, 917}});
    for (const auto& c : cases) {
        if (banded && !c.int8) { continue; }
        const TestMatrix matrix(c.outputs, c.inputs, c.int8, 0.03F);
        const auto biases = normal(std::size_t(c.outputs), 0.5F), norms = uniform(1024, 0.5F, 2.0F);
        const Device<float> bias(biases), norm(norms);
        Device<unsigned> made(1024);
        for (const int count : c.counts) {
            const bool fine = c.int8 && c.inputs == g::kGdnInner;
            TestRows x(count, c.inputs, c.int8, fine ? count - 41 : -1);
            x.fill(1.0F);
            const std::size_t values = std::size_t(k::tiled(count)) * c.outputs;
            const auto before        = normal(values, 1.0F);
            Device<float> residual(before);
            const TestRows out(count, g::kHidden, true, c.norm ? count - 41 : -1);
            const float eps    = 1e-6F;
            const bool patches = c.inputs == g::kPatchValues;
            const bool merger  = c.outputs == g::kHidden && c.inputs == g::kMerged;
            if (c.norm) {
                Device<float> squares(std::size_t(k::tiled(count)) * 16);
                k::add_product_norm(x.get(), matrix.get(), residual.p, c.inputs, norm.p, eps,
                                    squares.p, made.p, out.get(), count, on);
            } else if (patches) {
                const Device<float> positions(before);
                k::embed_patches(x.bf16->p, matrix.bf16->p, bias.p, positions.p, residual.p, count,
                                 on);
            } else if (merger) {
                k::merger_down(x.bf16->p, matrix.bf16->p, bias.p, residual.p, count, on);
            } else {
                k::add_product(x.get(), matrix.get(), c.biased ? bias.p : nullptr, residual.p,
                               c.outputs, c.inputs, count, on);
            }
            const auto got = residual.host();
            Judge judge, codes;
            const Result coded(out);
            for (const int token : sample(count)) {
                const Product y(x, matrix, token);
                std::vector<double> sum(y.value), slack(sum.size());
                double squares = 0, off = 0;
                for (int i = 0; i < c.outputs; ++i) {
                    const std::size_t at = std::size_t(token) * c.outputs + i, j = std::size_t(i);
                    sum[j] += (merger ? 0 : before[at]) + (c.biased ? biases[j] : 0);
                    slack[j] = kSum * (y.size[j] + 1);
                    judge.add(got[at], sum[j], slack[j]);
                    squares += sum[j] * sum[j];
                    off = std::max(off, slack[j]);
                }
                if (!c.norm) { continue; }
                const double factor = 1 / std::sqrt(squares / g::kHidden + eps);
                for (std::size_t i = 0; i < sum.size(); ++i) {
                    sum[i] *= factor * norms[i];
                    slack[i] = 2 * off * factor * norms[i];
                }
                coded.judge(codes, token, sum, slack);
            }
            const auto label = kind(c.int8) + c.name + ", " + std::to_string(count) + " rows";
            report(judge.good(), label + judge.text());
            if (c.norm) {
                report(codes.good(), label + ", the norm's codes" + codes.text());
                report(std::ranges::all_of(made.host(), [](unsigned word) { return word == 0; }),
                       label + " leaves its counters at zero");
            }
        }
    }
}

void test_text_products(bool banded) {
    for (const bool int8 : {false, true}) {
        if (banded && !int8) { continue; }
        test_product(
            "MLP input", int8, g::kHidden, 2 * g::kWidth, g::kWidth, {130, 1114}, false, false,
            [&](const TestRows& x, const TestMatrix& m, const TestRows& out, int count) {
                k::swiglu_up(x.get(), m.get(), out.get(), count, on);
            },
            [&](int, const Product& y) {
                std::vector<double> want(g::kWidth), slack(want.size());
                for (std::size_t i = 0; i < want.size(); ++i) {
                    // Eight rows of the gate, then the same eight of the up projection.
                    const std::size_t a = i / 8 * 16 + i % 8, b = a + 8;
                    want[i]  = silu(y.value[a]) * y.value[b];
                    slack[i] = kSum * ((y.size[a] + 1) * (std::fabs(y.value[b]) + 1) +
                                       (y.size[b] + 1) * (std::fabs(y.value[a]) + 1));
                }
                return std::pair(want, slack);
            });

        // The recurrent layer's projections and gates.
        const TestMatrix matrix(k::kGdnWidth, g::kHidden, int8, 0.03F);
        const auto a_log = uniform(g::kGdnHeads, -1.0F, 2.0F), dt = normal(g::kGdnHeads, 1.0F);
        const Device<float> on_log(a_log), on_dt(dt);
        // Cross the short-pass cutoff and leave one tile in the final 16-tile band.
        const std::vector<int> counts = banded ? std::vector<int>{256, 257, 1025, 1114}
                                               : std::vector<int>{130, 1114};
        for (const int count : counts) {
            TestRows x(count, g::kHidden, int8, int8 ? count - 41 : -1);
            const TestRows mixed(count, k::kGdnWidth, false);
            const std::size_t heads = std::size_t(k::tiled(count)) * g::kGdnHeads;
            Device<float> decay(heads), beta(heads);
            if (int8) {
                k::gdn_input(x.fill(1.0F).get(), matrix.get(), on_log.p, on_dt.p, mixed.bf16->p,
                             decay.p, beta.p, count, on);
            } else {
                k::gdn_input(x.fill(1.0F).get(), matrix.get(), mixed.bf16->p, count, on);
                k::gdn_gates(mixed.bf16->p, on_log.p, on_dt.p, decay.p, beta.p, count, on);
            }
            const auto got       = mixed.bf16->host();
            const auto got_decay = decay.host(), got_beta = beta.host();
            Judge rows, gates;
            for (const int token : sample(count)) {
                const Product y(x, matrix, token);
                for (int i = 0; i < (int8 ? 4 * g::kGdnInner : k::kGdnWidth); ++i) {
                    const double want = y.value[std::size_t(i)];
                    rows.add(value(got[std::size_t(token) * k::kGdnWidth + i]), want,
                             1.01 * half_step(want) + kSum * (y.size[std::size_t(i)] + 1));
                }
                for (int head = 0; head < g::kGdnHeads; ++head) {
                    // BF16 gates pass through the BF16 rows; INT8 ones stay FP32.
                    const auto read = [&](int row) {
                        const double exact = y.value[std::size_t(row)];
                        return int8 ? exact : value(__float2bfloat16_rn(float(exact)));
                    };
                    const double a    = read(4 * g::kGdnInner + head),
                                 b    = read(4 * g::kGdnInner + 16 + head);
                    const double want = -std::exp(a_log[std::size_t(head)]) *
                                        std::log1p(std::exp(a + dt[std::size_t(head)]));
                    const std::size_t at  = std::size_t(token) * g::kGdnHeads + head;
                    const double rounding = int8 ? 0 : 1e-2;
                    gates.add(got_decay[at], want, (1e-5 + rounding) * (std::fabs(want) + 1) * 2);
                    gates.add(got_beta[at], sigmoid(b), 1e-5 + rounding);
                }
            }
            report(rows.good(), kind(int8) + "recurrent input, " + std::to_string(count) + " rows" +
                                    rows.text());
            report(gates.good(), kind(int8) + "recurrent gates, " + std::to_string(count) +
                                     " rows" + gates.text());
        }

        // Query, gate, key and value.
        constexpr int wide = g::kHeads * g::kHeadDim, narrow = g::kKvHeads * g::kHeadDim;
        const TestMatrix input(2 * (wide + narrow), g::kHidden, int8, 0.03F);
        for (const int count : {130, 1114}) {
            TestRows x(count, g::kHidden, int8, int8 ? count - 41 : -1);
            const TestRows query(count, wide, false), gate(count, wide, false),
                key(count, narrow, false), values(count, narrow, false);
            k::attention_input(x.fill(1.0F).get(), input.get(), query.bf16->p, gate.bf16->p,
                               key.bf16->p, values.bf16->p, count, on);
            Judge judge;
            const Result results[] = {Result(query), Result(gate), Result(key), Result(values)};
            for (const int token : sample(count)) {
                const Product y(x, input, token);
                std::size_t from = 0;
                for (int part = 0; part < 4; ++part) {
                    const std::size_t width = part < 2 ? wide : narrow;
                    std::vector<double> want(width), slack(width);
                    for (std::size_t i = 0; i < width; ++i) {
                        want[i]  = part == 1 ? sigmoid(y.value[from + i]) : y.value[from + i];
                        slack[i] = kSum * (y.size[from + i] + 1);
                    }
                    results[part].judge(judge, token, want, slack);
                    from += width;
                }
            }
            report(judge.good(), kind(int8) + "attention input, " + std::to_string(count) +
                                     " rows" + judge.text());
        }
    }
}

// ---- attention
// -----------------------------------------------------------------------------------

// Heads of either kind with their values: BF16 rows, or INT8 codes with a scale per token and head.
// Token `zero` has zeros only, as the rows past a prefix do.
struct TestHeads {
    int tokens, heads, dim;
    std::vector<double> value;
    std::vector<double> scale; // of the INT8 ones, [tokens][heads]
    std::vector<Half> bf16;
    std::vector<std::int8_t> code;

    TestHeads(int tokens, int heads, int dim, bool int8, float sigma, int zero = -1)
        : tokens(tokens), heads(heads), dim(dim) {
        const std::size_t count = std::size_t(tokens) * heads * dim, width = count / tokens;
        auto in = normal(count, sigma);
        if (zero >= 0) { std::fill_n(in.begin() + std::ptrdiff_t(width) * zero, width, 0.0F); }
        if (!int8) {
            bf16 = halves(in);
            for (const Half x : bf16) { value.push_back(__bfloat162float(x)); }
            return;
        }
        for (std::size_t first = 0; first < count; first += std::size_t(dim)) {
            float peak = 0;
            for (int i = 0; i < dim; ++i) { peak = std::max(peak, std::fabs(in[first + i])); }
            const float step = peak / 127;
            scale.push_back(step);
            for (int i = 0; i < dim; ++i) {
                code.push_back(step > 0 ? std::int8_t(std::lround(in[first + i] / step)) : 0);
                value.push_back(double(code.back()) * step);
            }
        }
    }

    [[nodiscard]] const double* at(int token, int head) const {
        return value.data() + (std::size_t(token) * heads + head) * dim;
    }
};

// One query's attention to keys [begin, end): the exact values, and the error that rounding the
// weights adds if every key is off by half a step (`most`), and its root mean square (`usual`). A
// step is a BF16 one, which a weight may take before the softmax divides it by their sum, or 1/255
// of the largest weight times value scale of 64 keys.
struct Attended {
    std::vector<double> value, most, usual;

    Attended(const TestHeads& q, const TestHeads& key, const TestHeads& v, int token, int head,
             int begin, int end)
        : value(std::size_t(q.dim)), most(value.size()), usual(value.size()) {
        const int kv = head / (q.heads / key.heads), n = end - begin;
        std::vector<double> p(static_cast<std::size_t>(n));
        double top = -kInfinity;
        for (int i = 0; i < n; ++i) {
            double score          = 0;
            const double *const a = q.at(token, head), *const b = key.at(begin + i, kv);
            for (int d = 0; d < q.dim; ++d) { score += a[d] * b[d]; }
            p[std::size_t(i)] = score / std::sqrt(double(q.dim));
            top               = std::max(top, p[std::size_t(i)]);
        }
        double sum = 0;
        for (double& x : p) { sum += x = std::exp(x - top); }
        for (double& x : p) { x /= sum; }
        const bool int8 = !v.scale.empty();
        for (int first = 0; first < n; first += k::kGroup) {
            const int last = std::min(n, first + k::kGroup);
            double step    = 0;
            for (int i = first; int8 && i < last; ++i) {
                step = std::max(step, p[std::size_t(i)] *
                                          v.scale[std::size_t(begin + i) * v.heads + kv] / 255);
            }
            for (int i = first; i < last; ++i) {
                const double* const x = v.at(begin + i, kv);
                const double half =
                    int8 ? 0.5 * step / v.scale[std::size_t(begin + i) * v.heads + kv]
                         : half_step(p[std::size_t(i)]);
                const double widest = int8 ? half : p[std::size_t(i)] / 256;
                for (int d = 0; d < q.dim; ++d) {
                    const std::size_t at = std::size_t(d);
                    const double off     = half * std::fabs(x[d]);
                    value[at] += p[std::size_t(i)] * x[d];
                    most[at] += widest * std::fabs(x[d]);
                    usual[at] += off * off / 3;
                }
            }
        }
        for (double& x : usual) { x = std::sqrt(x); }
    }
};

// Compares the outputs of sampled queries; `scale` is what multiplies output i of token t.
void judge_attention(const std::string& name, bool int8, const TestRows& out, const TestHeads& q,
                     const TestHeads& key, const TestHeads& v, const std::vector<int>& tokens,
                     int row_of_first, const std::function<std::pair<int, int>(int)>& span,
                     const std::function<double(int, int)>& factor) {
    const Result got(out);
    Judge judge;
    double squares = 0, expected = 0;
    const auto codes  = out.code ? out.code->host() : std::vector<std::int8_t>();
    const auto scales = out.scale ? out.scale->host() : std::vector<float>();
    const auto bf16   = out.bf16 ? out.bf16->host() : std::vector<Half>();
    for (const int token : tokens) {
        std::vector<double> want, slack;
        const auto [begin, end] = span(token);
        const int row           = token - row_of_first;
        for (int head = 0; head < q.heads; ++head) {
            const Attended y(q, key, v, int8 || q.tokens == key.tokens ? token : row, head, begin,
                             end);
            for (int d = 0; d < q.dim; ++d) {
                const std::size_t i = want.size();
                const double by     = std::fabs(factor(row, int(i)));
                want.push_back(y.value[std::size_t(d)] * factor(row, int(i)));
                slack.push_back(by * (y.most[std::size_t(d)] + 1e-4));
                const std::size_t at = std::size_t(row) * out.width + i;
                const double step    = int8 ? scales[i / k::kGroup * std::size_t(out.rows) + row]
                                            : 2 * half_step(want.back());
                const double off     = (int8 ? codes[at] * step : value(bf16[at])) - want.back();
                squares += off * off;
                expected += std::pow(by * y.usual[std::size_t(d)], 2) + step * step / 12;
            }
        }
        got.judge(judge, row, want, slack);
    }
    const double ratio = std::sqrt(squares / expected);
    report(judge.good() && ratio < 1.1,
           kind(int8) + name + judge.text() + ", " + num(ratio) + " of the rounding's usual error");
}

void test_vision_attention() {
    constexpr int dim = g::kVisionDim;
    for (const bool int8 : {false, true}) {
        // Two images: their patches see their own only.
        constexpr int first = 1904, second = 1764, count = 1920 + second;
        const TestHeads q(count, g::kVisionHeads, g::kVisionHeadDim, int8, 1.3F),
            key(count, g::kVisionHeads, g::kVisionHeadDim, int8, 1.3F),
            v(count, g::kVisionHeads, g::kVisionHeadDim, int8, 1.0F);
        TestRows qkv(count, 3 * dim, int8);
        const int rows = k::tiled(count);
        std::vector<Half> bf16(int8 ? 0 : std::size_t(rows) * 3 * dim);
        std::vector<std::int8_t> code(int8 ? std::size_t(rows) * 3 * dim : 0);
        std::vector<float> scale(int8 ? std::size_t(rows) * 36 : 0);
        const TestHeads* const parts[] = {&q, &key, &v};
        for (int part = 0; part < 3; ++part) {
            for (int token = 0; token < count; ++token) {
                const std::size_t from = std::size_t(token) * dim,
                                  to   = (std::size_t(token) * 3 + part) * dim;
                for (int i = 0; i < dim; ++i) {
                    if (int8) {
                        code[to + i] = parts[part]->code[from + i];
                    } else {
                        bf16[to + i] = parts[part]->bf16[from + i];
                    }
                }
                for (int head = 0; int8 && head < g::kVisionHeads; ++head) {
                    scale[std::size_t(part * g::kVisionHeads + head) * rows + token] =
                        float(parts[part]->scale[std::size_t(token) * g::kVisionHeads + head]);
                }
            }
        }
        if (int8) {
            qkv.code.emplace(code);
            qkv.scale.emplace(scale);
        } else {
            qkv.bf16.emplace(bf16);
        }
        const TestRows out(count, dim, int8);
        k::vision_attention(qkv.get(), first, count - second, second, out.get(), count, on);
        judge_attention(
            "vision attention", int8, out, q, key, v, {0, 63, 64, 1903, 1920, 2000, count - 1}, 0,
            [&](int token) {
                return token < first ? std::pair(0, first) : std::pair(count - second, count);
            },
            [](int, int) { return 1.0; });
    }
}

void test_causal_attention() {
    constexpr int wide = g::kHeads * g::kHeadDim;
    for (const bool int8 : {false, true}) {
        for (const auto& [first, count] : {std::pair{0, 130}, {944, 170}, {0, 1114}}) {
            const int tokens = first + count;
            const TestHeads q(tokens, g::kHeads, g::kHeadDim, int8, 0.8F, first + 70),
                key(tokens, g::kKvHeads, g::kHeadDim, int8, 0.8F),
                v(tokens, g::kKvHeads, g::kHeadDim, int8, 1.0F);
            const auto gates = halves(uniform(std::size_t(count) * wide, 0.0F, 1.0F));
            const auto taken = uniform(wide, 0.5F, 2.0F);
            Device<Half> gate(std::size_t(k::tiled(count)) * wide);
            check(cudaMemcpy(gate.p, gates.data(), gates.size() * sizeof(Half),
                             cudaMemcpyHostToDevice),
                  "gates");
            const Device<float> balance(taken);
            // Buffers of whole key tiles, zeros past the last token.
            const int rows    = (tokens + 2 * k::kKeyTile - 1) / k::kKeyTile * k::kKeyTile;
            const auto padded = [&](auto values, int heads) {
                values.resize(std::size_t(rows) * heads * g::kHeadDim);
                return values;
            };
            const TestRows out(count, wide, int8, int8 ? count - 41 : -1);
            if (int8) {
                const auto by_head = [&](const TestHeads& x) {
                    std::vector<float> scale(std::size_t(rows) * x.heads);
                    for (int token = 0; token < tokens; ++token) {
                        for (int head = 0; head < x.heads; ++head) {
                            scale[std::size_t(head) * rows + token] =
                                float(x.scale[std::size_t(token) * x.heads + head]);
                        }
                    }
                    return scale;
                };
                Device<std::int8_t> qc(padded(q.code, q.heads)), kc(padded(key.code, key.heads)),
                    vc(padded(v.code, v.heads));
                Device<float> qs(by_head(q)), ks(by_head(key)), vs(by_head(v));
                const Device<float> parts(k::attention_part_floats(tokens, count));
                k::causal_attention(
                    k::CodedHeads{qc.p + std::size_t(first) * wide, qs.p + first, rows},
                    k::CodedHeads{kc.p, ks.p, rows}, k::CodedHeads{vc.p, vs.p, rows}, gate.p,
                    balance.p, out.get().int8, first, count, parts.p, on);
                check(cudaDeviceSynchronize(), "causal attention");
            } else {
                const Device<Half> qb(padded(q.bf16, q.heads)), kb(padded(key.bf16, key.heads)),
                    vb(padded(v.bf16, v.heads));
                k::causal_attention(qb.p + std::size_t(first) * wide, kb.p, vb.p, gate.p,
                                    out.bf16->p, first, count, on);
                check(cudaDeviceSynchronize(), "causal attention");
            }
            std::vector<int> picked{first + 70};
            for (const int row : sample(count)) { picked.push_back(first + row); }
            judge_attention(
                "causal attention, " + std::to_string(count) + " queries from " +
                    std::to_string(first),
                int8, out, q, key, v, picked, first,
                [](int token) { return std::pair(0, token + 1); },
                [&](int row, int i) {
                    return value(gates[std::size_t(row) * wide + i]) *
                           (int8 ? taken[std::size_t(i)] : 1.0F);
                });
        }
    }
}

void test_heads_of_attention() {
    constexpr int count = 130, wide = g::kHeads, narrow = g::kKvHeads, dim = g::kHeadDim;
    const auto query  = normal_halves(std::size_t(count) * wide * dim, 2.0F),
               key    = normal_halves(std::size_t(count) * narrow * dim, 0.7F),
               v      = normal_halves(std::size_t(count) * narrow * dim, 1.0F);
    const auto q_norm = uniform(dim, 0.5F, 2.0F), k_norm = uniform(dim, 0.5F, 2.0F),
               angle = uniform(std::size_t(count) * 32, -3.0F, 3.0F);
    std::vector<float2> turns;
    for (const float a : angle) { turns.push_back({std::cos(a), std::sin(a)}); }
    const Device<float> qn(q_norm), kn(k_norm);
    const Device<float2> rotation(turns);
    const float eps   = 1e-6F;
    const auto turned = [&](const std::vector<Half>& in, const std::vector<float>& norm, int heads,
                            int token, int head) {
        std::vector<double> x(static_cast<std::size_t>(dim));
        double squares = 0;
        for (int i = 0; i < dim; ++i) {
            x[std::size_t(i)] = value(in[(std::size_t(token) * heads + head) * dim + i]);
            squares += x[std::size_t(i)] * x[std::size_t(i)];
        }
        for (int i = 0; i < dim; ++i) {
            x[std::size_t(i)] *= norm[std::size_t(i)] / std::sqrt(squares / dim + eps);
        }
        for (int i = 0; i < 32; ++i) {
            const float2 r = turns[std::size_t(token) * 32 + i];
            const double a = x[std::size_t(i)], b = x[std::size_t(i + 32)];
            x[std::size_t(i)]      = a * r.x - b * r.y;
            x[std::size_t(i + 32)] = b * r.x + a * r.y;
        }
        return x;
    };
    {
        Device<Half> q(query), kk(key);
        k::attention_rotate(q.p, kk.p, qn.p, kn.p, eps, rotation.p, count, on);
        const auto got_q = q.host(), got_k = kk.host();
        Judge judge;
        for (const int token : sample(count)) {
            for (int head = 0; head < wide + narrow; ++head) {
                const bool is_query = head < wide;
                const auto want     = is_query ? turned(query, q_norm, wide, token, head)
                                               : turned(key, k_norm, narrow, token, head - wide);
                for (int i = 0; i < dim; ++i) {
                    const Half got =
                        is_query ? got_q[(std::size_t(token) * wide + head) * dim + i]
                                 : got_k[(std::size_t(token) * narrow + head - wide) * dim + i];
                    judge.add(value(got), want[std::size_t(i)],
                              1.01 * half_step(want[std::size_t(i)]) + 3e-6);
                }
            }
        }
        report(judge.good(), "BF16 rotation of the heads" + judge.text());
    }
    const Device<Half> q(query), kk(key), vv(v);
    Device<std::int8_t> qc(query.size()), kc(key.size()), vc(v.size());
    constexpr int rows = count + 7;
    Device<float> qs(std::size_t(rows) * wide), ks(std::size_t(rows) * narrow),
        vs(std::size_t(rows) * narrow);
    k::attention_encode(q.p, kk.p, vv.p, qn.p, kn.p, eps, rotation.p, {qc.p, qs.p, rows},
                        {kc.p, ks.p, rows}, {vc.p, vs.p, rows}, count, on);
    Judge judge;
    const auto judge_part = [&](const std::vector<std::int8_t>& code,
                                const std::vector<float>& scale, int heads,
                                const std::function<std::vector<double>(int, int)>& exact) {
        for (const int token : sample(count)) {
            for (int head = 0; head < heads; ++head) {
                const auto want   = exact(token, head);
                const double step = scale[std::size_t(head) * rows + token];
                double peak       = 0;
                for (const double x : want) { peak = std::max(peak, std::fabs(x)); }
                judge.add(step * 127, peak, 3e-6 * peak);
                for (int i = 0; i < dim; ++i) {
                    judge.add(code[(std::size_t(token) * heads + head) * dim + i] * step,
                              want[std::size_t(i)], 0.501 * step);
                }
            }
        }
    };
    judge_part(qc.host(), qs.host(), wide,
               [&](int token, int head) { return turned(query, q_norm, wide, token, head); });
    judge_part(kc.host(), ks.host(), narrow,
               [&](int token, int head) { return turned(key, k_norm, narrow, token, head); });
    judge_part(vc.host(), vs.host(), narrow, [&](int token, int head) {
        std::vector<double> x;
        for (int i = 0; i < dim; ++i) {
            x.push_back(value(v[(std::size_t(token) * narrow + head) * dim + i]));
        }
        return x;
    });
    report(judge.good(), "INT8 codes of the heads" + judge.text());
}

// ---- the recurrent layer's other kernels
// ----------------------------------------------------------

void test_recurrent_layer() {
    constexpr int count = 130, width = 3 * g::kGdnInner;
    const auto mixed  = normal_halves(std::size_t(k::tiled(count)) * k::kGdnWidth, 1.0F);
    const auto before = normal_halves(3 * std::size_t(k::kGdnWidth), 1.0F);
    const auto taps   = normal_halves(std::size_t(g::kConvTaps) * width, 0.5F);
    const Device<Half> on_mixed(mixed), on_before(before), on_taps(taps);
    for (const bool start : {true, false}) {
        const std::size_t rows = std::size_t(k::tiled(count)) * g::kGdnInner;
        Device<Half> q(rows), key(rows), v(rows);
        k::gdn_convolution(on_mixed.p, start ? nullptr : on_before.p, on_taps.p, q.p, key.p, v.p,
                           count, on);
        const std::vector<Half> got[] = {q.host(), key.host(), v.host()};
        Judge judge;
        for (const int token : sample(count)) {
            for (int channel = 0; channel < width; ++channel) {
                double sum = 0, size = 0;
                for (int tap = 0; tap < g::kConvTaps; ++tap) {
                    const int at = token - 3 + tap;
                    if (at < 0 && start) { continue; }
                    const double x =
                        value(at < 0 ? before[std::size_t(at + 3) * k::kGdnWidth + channel]
                                     : mixed[std::size_t(at) * k::kGdnWidth + channel]);
                    const double term = x * value(taps[std::size_t(tap) * width + channel]);
                    sum += term;
                    size += std::fabs(term);
                }
                judge.add(value(got[channel / g::kGdnInner]
                                   [std::size_t(token) * g::kGdnInner + channel % g::kGdnInner]),
                          silu(sum), 1.01 * half_step(silu(sum)) + kSum * (size + 0.1));
            }
        }
        report(judge.good(), std::string("convolution ") +
                                 (start ? "at the start" : "behind earlier tokens") + judge.text());
    }

    const auto x     = normal_halves(std::size_t(k::tiled(count)) * g::kGdnInner, 0.1F);
    const auto norm  = uniform(g::kGdnDim, 0.5F, 2.0F);
    const auto taken = uniform(g::kGdnInner, 0.5F, 2.0F);
    const Device<Half> on_x(x);
    const Device<float> on_norm(norm), balance(taken);
    for (const bool int8 : {false, true}) {
        const TestRows out(count, g::kGdnInner, int8, int8 ? count - 41 : -1);
        k::gdn_output(on_x.p, on_mixed.p, on_norm.p, 1e-6F, int8 ? balance.p : nullptr, out.get(),
                      count, on);
        const Result got(out);
        Judge judge;
        for (const int token : sample(count)) {
            std::vector<double> want;
            for (int head = 0; head < g::kGdnHeads; ++head) {
                double squares = 0;
                const auto at  = [&](int i) {
                    return value(x[std::size_t(token) * g::kGdnInner + head * g::kGdnDim + i]);
                };
                for (int i = 0; i < g::kGdnDim; ++i) { squares += at(i) * at(i); }
                for (int i = 0; i < g::kGdnDim; ++i) {
                    const int column = head * g::kGdnDim + i;
                    const double z =
                        value(mixed[std::size_t(token) * k::kGdnWidth + width + column]);
                    want.push_back(at(i) / std::sqrt(squares / g::kGdnDim + 1e-6) *
                                   norm[std::size_t(i)] * silu(z) *
                                   (int8 ? taken[std::size_t(column)] : 1.0F));
                }
            }
            got.judge(judge, token, want, std::vector<double>(want.size(), 1e-5));
        }
        report(judge.good(), kind(int8) + "recurrent output" + judge.text());
    }
}

// ---- embeddings, norms and heads
// ------------------------------------------------------------------

void test_embeddings() {
    constexpr int dim = g::kHidden;
    const auto text   = normal_halves(std::size_t(5) * dim, 1.0F);
    const auto screen = normal(std::size_t(5) * dim, 1.0F), fovea = normal(screen.size(), 1.0F),
               head   = normal(std::size_t(g::kHeadTokens) * dim, 1.0F),
               states = normal(std::size_t(5) * g::kStateDim, 1.0F),
               weight = normal(std::size_t(dim) * g::kStateDim, 1.0F), bias = normal(dim, 1.0F);
    const Device<Half> on_text(text);
    const Device<float> on_screen(screen), on_fovea(fovea), on_head(head), on_states(states),
        on_weight(weight), on_bias(bias);
    using enum k::EmbedSource;
    const std::vector<std::pair<k::EmbedSource, int>> order = {{Text, 4},  {Screen, 0}, {Screen, 3},
                                                               {Fovea, 2}, {State, 4},  {State, 1},
                                                               {Head, 3},  {Zero, 0}};
    std::vector<std::uint32_t> plan;
    for (const auto& [source, row] : order) { plan.push_back(k::embed_plan(source, row)); }
    const Device<std::uint32_t> on_plan(plan);
    Device<float> out(std::size_t(order.size()) * dim);
    k::embed_tokens(
        on_plan.p,
        {on_text.p, on_screen.p, on_fovea.p, on_states.p, on_weight.p, on_bias.p, on_head.p}, out.p,
        int(order.size()), on);
    const auto got = out.host();
    Judge judge;
    for (std::size_t token = 0; token < order.size(); ++token) {
        const auto [source, row] = order[token];
        for (int i = 0; i < dim; ++i) {
            const std::size_t at = std::size_t(row) * dim + i;
            double want          = 0;
            if (source == Text) { want = value(text[at]); }
            if (source == Screen) { want = screen[at]; }
            if (source == Fovea) { want = fovea[at]; }
            if (source == Head) { want = head[at]; }
            if (source == State) {
                want = bias[std::size_t(i)];
                for (int j = 0; j < g::kStateDim; ++j) {
                    want += double(weight[std::size_t(i) * g::kStateDim + j]) *
                            states[std::size_t(row) * g::kStateDim + j];
                }
            }
            judge.add(got[token * dim + i], want, source == State ? 1e-5 : 1e-30);
        }
    }
    report(judge.good(), "token embeddings" + judge.text());

    constexpr int patches = 130;
    const auto table      = normal(std::size_t(9) * g::kVisionDim, 1.0F);
    std::vector<k::PositionMix> mixes;
    for (int i = 0; i < patches; ++i) {
        const auto w = uniform(4, 0.0F, 1.0F);
        mixes.push_back({{i % 9, (i + 1) % 9, (i * 5) % 9, 8}, {w[0], w[1], w[2], w[3]}});
    }
    const Device<float> on_table(table);
    const Device<k::PositionMix> on_mixes(mixes);
    Device<float> rows(std::size_t(patches) * g::kVisionDim);
    k::mix_positions(on_table.p, on_mixes.p, patches, rows.p, on);
    const auto mixed = rows.host();
    Judge positions;
    for (int patch = 0; patch < patches; ++patch) {
        for (int i = 0; i < g::kVisionDim; ++i) {
            double want = 0;
            for (int j = 0; j < 4; ++j) {
                want += double(mixes[std::size_t(patch)].weight[j]) *
                        table[std::size_t(mixes[std::size_t(patch)].row[j]) * g::kVisionDim + i];
            }
            positions.add(mixed[std::size_t(patch) * g::kVisionDim + i], want, 2e-6);
        }
    }
    report(positions.good(), "position rows" + positions.text());

    k::RotaryAxes axes;
    std::vector<int3> places;
    for (int i = 0; i < 32; ++i) {
        axes.frequency[i] = float(std::pow(10000.0, -i / 32.0));
        axes.axis[i]      = i % 3;
    }
    for (int i = 0; i < patches; ++i) { places.push_back({i, i * 7 % 50, 1100 - i}); }
    const Device<int3> on_places(places);
    Device<float2> rotation(std::size_t(patches) * 32);
    k::rotary_table(on_places.p, axes, rotation.p, patches, on);
    const auto turns = rotation.host();
    Judge angles;
    for (int token = 0; token < patches; ++token) {
        for (int i = 0; i < 32; ++i) {
            const int3 p   = places[std::size_t(token)];
            const double a = double(i % 3 == 0 ? p.x : i % 3 == 1 ? p.y : p.z) * axes.frequency[i];
            const float2 got_turn = turns[std::size_t(token) * 32 + i];
            // An FP32 angle is off by half a unit in its last place.
            angles.add(got_turn.x, std::cos(a), 1e-6 + 1.2e-7 * a);
            angles.add(got_turn.y, std::sin(a), 1e-6 + 1.2e-7 * a);
        }
    }
    report(angles.good(), "rotary table" + angles.text());
}

// A layer norm (mean taken off) or an rms-norm of `x`, times weight plus bias.
std::vector<double> normed(const float* x, int width, bool centred, double eps,
                           const std::vector<float>& weight, const std::vector<float>& bias) {
    double mean = 0, squares = 0;
    for (int i = 0; centred && i < width; ++i) { mean += double(x[i]) / width; }
    for (int i = 0; i < width; ++i) { squares += std::pow(x[i] - mean, 2); }
    std::vector<double> out;
    for (int i = 0; i < width; ++i) {
        out.push_back((x[i] - mean) / std::sqrt(squares / width + eps) *
                          (weight.empty() ? 1.0F : weight[std::size_t(i)]) +
                      (bias.empty() ? 0.0F : bias[std::size_t(i)]));
    }
    return out;
}

void test_norms() {
    constexpr int count = 130;
    const auto weight = uniform(2048, 0.5F, 2.0F), bias = normal(2048, 0.3F);
    const Device<float> on_weight(weight), on_bias(bias);
    for (const bool int8 : {false, true}) {
        const auto patches = normal(std::size_t(k::tiled(count)) * g::kVisionDim, 1.5F, 0.7F);
        const Device<float> on_patches(patches);
        const TestRows out(count, g::kVisionDim, int8);
        k::vision_norm(on_patches.p, on_weight.p, on_bias.p, out.get(), count, on);
        Judge vision, text;
        const Result got(out);
        for (const int token : sample(count)) {
            const auto want = normed(patches.data() + std::size_t(token) * g::kVisionDim,
                                     g::kVisionDim, true, 1e-6, weight, bias);
            got.judge(vision, token, want, std::vector<double>(want.size(), 3e-6));
        }
        report(vision.good(), kind(int8) + "vision norm" + vision.text());

        const auto tokens = normal(std::size_t(k::tiled(count)) * g::kHidden, 1.5F, 0.7F);
        const Device<float> on_tokens(tokens);
        const TestRows rows(count, g::kHidden, int8, int8 ? count - 41 : -1);
        k::text_norm(on_tokens.p, on_weight.p, 1e-6F, rows.get(), count, on);
        const Result got_rows(rows);
        for (const int token : sample(count)) {
            const auto want = normed(tokens.data() + std::size_t(token) * g::kHidden, g::kHidden,
                                     false, 1e-6, weight, {});
            got_rows.judge(text, token, want, std::vector<double>(want.size(), 3e-6));
        }
        report(text.good(), kind(int8) + "text norm" + text.text());
    }

    const auto tokens             = normal(std::size_t(count) * 2048, 1.5F, 0.7F);
    const std::vector<int> picked = {5, 0, 129, 64};
    const Device<float> on_tokens(tokens);
    const Device<int> on_picked(picked);
    Judge judge;
    const auto compare = [&](const Device<float>& out, int width, bool centred, double eps,
                             const std::vector<float>& by, bool chosen) {
        const auto got = out.host();
        for (std::size_t row = 0; row * width < got.size(); ++row) {
            const std::size_t from = chosen ? std::size_t(picked[row]) : row;
            const auto want = normed(tokens.data() + from * width, width, centred, eps, by, {});
            for (int i = 0; i < width; ++i) {
                judge.add(got[row * width + i], want[std::size_t(i)], 3e-6);
            }
        }
    };
    Device<float> last(std::size_t(count) * g::kHidden), narrow(picked.size() * g::kHidden),
        wide(picked.size() * 2048), whole(std::size_t(count) * g::kHidden);
    k::final_norm(on_tokens.p, on_weight.p, 1e-6F, last.p, count, on);
    compare(last, g::kHidden, false, 1e-6, weight, false);
    k::plain_norm(on_tokens.p, on_picked.p, g::kHidden, narrow.p, int(picked.size()), on);
    compare(narrow, g::kHidden, true, 1e-5, {}, true);
    k::plain_norm(on_tokens.p, on_picked.p, 2048, wide.p, int(picked.size()), on);
    compare(wide, 2048, true, 1e-5, {}, true);
    k::plain_norm(on_tokens.p, nullptr, g::kHidden, whole.p, count, on);
    compare(whole, g::kHidden, true, 1e-5, {}, false);
    report(judge.good(), "FP32 norms" + judge.text());
}

void test_policy_heads() {
    constexpr int count = 917, dim = g::kPointerDim, prompts = 23;
    const auto x      = normal(std::size_t(count) * g::kHidden, 1.0F),
               weight = normal(std::size_t(dim) * g::kHidden, 0.05F),
               place = normal(std::size_t(dim) * 2, 1.0F), bias = normal(dim, 1.0F);
    std::vector<float2> positions;
    for (const float at : uniform(count, 0.0F, 1.0F)) { positions.push_back({at, 1 - at * at}); }
    const Device<float> on_x(x), on_weight(weight), on_place(place), on_bias(bias);
    const Device<float2> on_positions(positions);
    Device<float> keys(std::size_t(count) * dim), split(k::pointer_split_floats());
    k::pointer_product(on_x.p, on_weight.p, keys.p, count, split.p, on);
    const auto product = keys.host();
    k::finish_keys(keys.p, on_positions.p, on_place.p, on_bias.p, count, on);
    const auto got = keys.host();
    Device<float> biased(product);
    k::add_bias(biased.p, on_bias.p, count, on);
    const auto got_biased = biased.host();
    Judge judge;
    for (const int token : sample(count)) {
        for (int i = 0; i < dim; ++i) {
            double sum = 0;
            for (int j = 0; j < g::kHidden; ++j) {
                sum += double(x[std::size_t(token) * g::kHidden + j]) *
                       weight[std::size_t(i) * g::kHidden + j];
            }
            const std::size_t at = std::size_t(token) * dim + i;
            judge.add(product[at], sum, 2e-5);
            judge.add(got_biased[at], sum + bias[std::size_t(i)], 2e-5);
            judge.add(got[at],
                      sum + double(place[std::size_t(i) * 2]) * positions[std::size_t(token)].x +
                          double(place[std::size_t(i) * 2 + 1]) * positions[std::size_t(token)].y +
                          bias[std::size_t(i)],
                      2e-5);
        }
    }
    report(judge.good(), "pointer keys" + judge.text());

    const auto query = normal(dim, 1.0F), prompt = normal(std::size_t(prompts) * dim, 1.0F);
    const Device<float> on_query(query), on_prompt(prompt);
    Device<float> scores(count);
    k::pointer_scores(on_query.p, on_prompt.p, prompts, keys.p, scores.p, count, on);
    const auto got_scores = scores.host();
    Judge scored;
    for (int token = 0; token < count; ++token) {
        std::vector<double> each;
        for (int i = -1; i < prompts; ++i) {
            const float* const with = i < 0 ? query.data() : prompt.data() + std::size_t(i) * dim;
            double sum              = 0;
            for (int j = 0; j < dim; ++j) {
                sum += double(with[j]) * got[std::size_t(token) * dim + j];
            }
            each.push_back(sum / 16);
        }
        const double top = *std::ranges::max_element(each);
        double total     = 0;
        for (const double score : each) { total += std::exp(score - top); }
        scored.add(got_scores[std::size_t(token)], top + std::log(total), 2e-5);
    }
    report(scored.good(), "pointer scores" + scored.text());

    const auto rows = normal(7 * 2048, 0.1F), vector = normal(2048, 1.0F);
    const Device<float> on_rows(rows), on_vector(vector);
    Device<float> out(7);
    k::project_vector(on_vector.p, on_rows.p, on_bias.p, out.p, 7, 2048, on);
    const auto got_out = out.host();
    Judge projected;
    for (int i = 0; i < 7; ++i) {
        double sum = bias[std::size_t(i)];
        for (int j = 0; j < 2048; ++j) {
            sum += double(rows[std::size_t(i) * 2048 + j]) * vector[std::size_t(j)];
        }
        projected.add(got_out[std::size_t(i)], sum, 3e-5);
    }
    report(projected.good(), "head projection" + projected.text());
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    try {
        test_jpeg();
        test_resize();
        test_patches();
        for (const bool banded : {false, true}) {
            const ninfer::ops::DeviceRouteForce route("dexter_int8_product", banded ? "banded" : "");
            test_vision_products(banded);
            test_residual_products(banded);
            test_text_products(banded);
        }
        test_vision_attention();
        test_causal_attention();
        test_heads_of_attention();
        test_recurrent_layer();
        test_embeddings();
        test_norms();
        test_policy_heads();
    } catch (const std::exception& error) {
        std::cout << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Dexter kernels\n";
    return failures == 0 ? 0 : 1;
}
