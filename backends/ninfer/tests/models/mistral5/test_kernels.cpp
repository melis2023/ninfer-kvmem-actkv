// FP64 references over the actual BF16 inputs, at both releases' head and expert sizes (G).
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"
#include "core/cpu_spin_pool.h"
#include "core/device_buffer.h"
#include "cuda_availability.h"
#include "ops/coded_bf16.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "../../ops/kv_cache_e8_root_host.h"
#include "../../ops/kv_cache_lloyd4_oracle.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace k = kernels;
using k::B;

std::mt19937 rng(31);

template <class T>
struct Array {
    std::vector<T> host;
    DeviceBuffer device;

    explicit Array(std::size_t n) : host(n), device(sizeof(T) * n) {}

    T* p() { return static_cast<T*>(device.p); }

    T& operator[](int i) { return host.at(i); }

    void upload() { device.copy_from_host(host.data(), device.bytes); }

    void load() { device.copy_to_host(host.data(), device.bytes); }

    void random(float scale = 1.f, std::mt19937& from = rng) {
        for (auto& x : host) { x = T(std::uniform_real_distribution<float>(-scale, scale)(from)); }
        upload();
    }
};

double rounded(double x) { return float(B(float(x))); }

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

void expect(bool ok, const std::string& msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

void close(double actual, double expected, double abs, const char* item, double rel = 0) {
    if (!(std::abs(actual - expected) <= abs + rel * std::abs(expected))) {
        throw std::runtime_error(std::string(item) + " got " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected));
    }
}

// A layer's write of n tokens' wide residual and two reads after it: in one connect() pass
// (fused) or a write and then the reads. Its inputs come from a generator of its own.
template <class G>
void wide(int n, bool fused) {
    constexpr int hidden = G::hidden;
    std::mt19937 own(n);
    Array<B> logit(3), logit2(3), write(3), keep(3), norm(hidden), norm2(hidden), x(n * hidden),
        y(n * hidden), out(n * hidden), out2(n * hidden);
    Array<float> streams(n * 3 * hidden);
    for (Array<B>* a : {&logit, &logit2, &write, &keep, &norm, &norm2, &x, &y}) {
        a->random(1.f, own);
    }
    streams.random(1.f, own);
    const std::vector<float> before = streams.host;
    Connection c{logit.p(), write.p(), keep.p(), norm.p()};
    const k::Write w{&c, x.p(), y.p()};
    const k::Read first{logit.p(), norm.p(), out.p()}, second{logit2.p(), norm2.p(), out2.p()};
    if (fused) {
        k::connect<G>(streams.p(), w, {first, second}, n, nullptr);
    } else {
        k::connect<G>(streams.p(), w, {}, n, nullptr);
        k::connect<G>(streams.p(), {}, {first, second}, n, nullptr);
    }
    out.load();
    out2.load();
    streams.load();
    for (int t = 0; t < n; ++t) {
        std::vector<double> v(3 * hidden);
        for (int s = 0; s < 3; ++s) {
            for (int i = 0; i < hidden; ++i) {
                const int at        = t * 3 * hidden + s * hidden + i;
                const double update = double(x[t * hidden + i]) + double(y[t * hidden + i]);
                v[s * hidden + i]   = before[at] * (1 - .1 * sigmoid(-float(keep[s]))) +
                                    2 * sigmoid(write[s]) * update;
                close(streams.host[at], v[s * hidden + i], 1e-5, "wide write", 1e-6);
            }
        }
        for (auto [l, g, o] : {std::tuple{&logit, &norm, &out}, std::tuple{&logit2, &norm2, &out2}}) {
            std::vector<double> sum(hidden);
            for (int s = 0; s < 3; ++s) {
                for (int i = 0; i < hidden; ++i) { sum[i] += sigmoid((*l)[s]) * v[s * hidden + i]; }
            }
            const double rms = std::sqrt(
                std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / hidden + 1e-5);
            for (int i = 0; i < hidden; ++i) {
                close((*o)[t * hidden + i], sum[i] / rms * float((*g)[i]), 1e-5, "wide read", .004);
            }
        }
    }
}

// The first head decays far past Flash's floor (weights.h decay_floor) from a large state: under
// the floor the state of the first token keeps e^-20 of it, which its output shows.
template <class G>
void recurrent(const std::vector<int>& chunks) {
    constexpr int heads = G::heads;
    constexpr int Q = heads * key, K = 3 * Q, V = 3 * heads * value;
    const int n      = std::accumulate(chunks.begin(), chunks.end(), 0);
    const int widest = *std::max_element(chunks.begin(), chunks.end());
    DeviceBuffer workspace(k::span_workspace_bytes<G>(widest));
    constexpr std::size_t kStride = k::state_values<G> * sizeof(float) + k::history<G> * sizeof(B);
    Array<std::byte> kept(1);
    Array<B> q(n * Q), keys(n * K), v(n * V), b(n * heads * 3), decay(n * heads),
        gate(n * heads * value), out(n * heads * value), a(heads), dt(heads), norm(heads * value),
        hist(k::history<G>), qc(4 * Q), kc(4 * K), vc(4 * V);
    Array<float> s(k::state_values<G>);
    q.random();
    keys.random();
    v.random();
    b.random();
    decay.random();
    gate.random();
    a.random();
    a[0] = B(3.5f);
    a.upload();
    dt.random();
    dt[0] = B(3.f);
    dt.upload();
    norm.random();
    hist.random();
    qc.random();
    kc.random();
    vc.random();
    // An input whose convolution lies near a BF16 rounding midpoint, where FP32's sum may round to
    // either neighbour, is drawn again: the oracle's rounded values are then the kernel's. The
    // weight of the token's own input is drawn again too when it is too small to move the sum.
    const auto settle = [&](Array<B>& x, Array<B>& w, int dim, int offset) {
        for (bool again = true; again;) {
            again = false;
            for (int t = 0; t < n; ++t) {
                for (int c = 0; c < dim; ++c) {
                    double z = 0, size = 0;
                    for (int j = 0; j < 4; ++j) {
                        const int at      = t - 3 + j;
                        const double term = double(w[4 * c + j]) *
                                            double(at < 0 ? hist[offset + (at + 3) * dim + c]
                                                          : x[at * dim + c]);
                        z += term;
                        size += std::abs(term);
                    }
                    const double y = z * sigmoid(z), slack = 2e-6 * (size + std::abs(y));
                    if (rounded(y - slack) != rounded(y + slack)) {
                        x[t * dim + c] = B(std::uniform_real_distribution<float>(-1.f, 1.f)(rng));
                        if (std::abs(float(w[4 * c + 3])) < .05f) {
                            w[4 * c + 3] = B(std::uniform_real_distribution<float>(.05f, 1.f)(rng));
                        }
                        again = true;
                    }
                }
            }
        }
        x.upload();
        w.upload();
    };
    settle(q, qc, Q, 0);
    settle(keys, kc, K, 3 * Q);
    settle(v, vc, V, 3 * (Q + K));
    s.random(.01f);
    for (int i = 0; i < key * value; ++i) { s[i] *= 1e11f; }
    s.upload();
    Layer l{};
    l.q_conv  = qc.p();
    l.k_conv  = kc.p();
    l.v_conv  = vc.p();
    l.dt      = dt.p();
    l.a_log   = a.p();
    l.o_norm  = norm.p();
    int start = 0;
    for (int m : chunks) {
        k::Delta d{q.p() + start * Q,
                   keys.p() + start * K,
                   v.p() + start * V,
                   b.p() + start * heads * 3,
                   decay.p() + start * heads,
                   gate.p() + start * heads * value,
                   out.p() + start * heads * value};
        // The last narrow chunk also keeps the state after each of its tokens but the last.
        const bool keeps = m > 1 && m < k::span_tokens && start + m == n;
        if (keeps) { kept = Array<std::byte>(std::size_t(m - 1) * kStride); }
        k::delta<G>(l, d, hist.p(), s.p(), workspace.p, m,
                 keeps ? k::Trail{kept.p(), kStride} : k::Trail{}, nullptr);
        start += m;
    }
    out.load();
    kept.load();
    const int kept_from = n - int(kept.host.size() / kStride) - 1; // token of the first kept state
    auto conv           = [&](Array<B>& x, Array<B>& w, int dim, int offset, int t, int c) {
        double z = 0;
        for (int j = 0; j < 4; ++j) {
            int at = t - 3 + j;
            z += double(w[4 * c + j]) *
                 double(at < 0 ? hist[offset + (at + 3) * dim + c] : x[at * dim + c]);
        }
        return rounded(z * sigmoid(z));
    };
    auto unit = [](double* x) {
        double l2 = std::sqrt(std::inner_product(x, x + key, x, 0.) + 1e-6);
        for (int i = 0; i < key; ++i) { x[i] /= l2; }
    };
    std::vector<double> state(s.host.begin(), s.host.end());
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < heads; ++h) {
            int th        = t * heads + h;
            double x = -std::exp(double(a[h])) *
                       std::log1p(std::exp(double(decay[th]) + double(dt[h])));
            if (G::decay_floor != 0.f) { x = std::max(x, double(G::decay_floor)); }
            double f      = std::exp(x);
            double* block = state.data() + h * key * value;
            for (int j = 0; j < key * value; ++j) { block[j] *= f; }
            for (int r = 0; r < 3; ++r) {
                double kvec[key];
                int sub = h * 3 + r;
                for (int i = 0; i < key; ++i) {
                    kvec[i] = conv(keys, kc, K, 3 * Q, t, sub * key + i);
                }
                unit(kvec);
                for (int j = 0; j < value; ++j) {
                    double* row  = block + j * key;
                    double error = conv(v, vc, V, 3 * (Q + K), t, sub * value + j) -
                                   std::inner_product(row, row + key, kvec, 0.);
                    double update = error * sigmoid(b[3 * th + r]);
                    for (int i = 0; i < key; ++i) { row[i] += update * kvec[i]; }
                }
            }
            double qvec[key], z[value];
            for (int i = 0; i < key; ++i) { qvec[i] = conv(q, qc, Q, 0, t, h * key + i); }
            unit(qvec);
            for (int j = 0; j < value; ++j) {
                double dot = std::inner_product(qvec, qvec + key, block + j * key, 0.);
                double g   = gate[th * value + j];
                z[j]       = rounded(dot / std::sqrt(double(key))) * g * sigmoid(g);
            }
            double rms = std::sqrt(std::inner_product(z, z + value, z, 0.) / value + 1e-5);
            // The kernel rounds dot / sqrt(key) to BF16 from FP32 sums, which near a rounding
            // boundary may take the neighbor of the oracle's rounding (2^-7 relative at most), and
            // rounds its output to BF16 (2^-8 more).
            for (int j = 0; j < value; ++j) {
                close(out[th * value + j], z[j] / rms * float(norm[h * value + j]), .002,
                      "GDP gate", 0x1p-7 + 0x1p-8);
            }
        }
        if (kept.host.size() < kStride || t < kept_from || t + 1 == n) { continue; }
        const auto* at    = kept.host.data() + (t - kept_from) * kStride;
        const auto* after = reinterpret_cast<const float*>(at);
        for (int i = 0; i < k::state_values<G>; ++i) { close(after[i], state[i], 2e-5, "GDP trail"); }
        const auto* rows = reinterpret_cast<const B*>(after + k::state_values<G>);
        for (auto [x, dim] : {std::pair{&q, Q}, {&keys, K}, {&v, V}}) {
            const int offset = x == &q ? 0 : x == &keys ? 3 * Q : 3 * (Q + K);
            for (int i = 0; i < 3 * dim; ++i) {
                const int row = t - 2 + i / dim;
                expect(rows[offset + i] == (row < 0 ? hist[offset + (row + 3) * dim + i % dim]
                                                    : (*x)[row * dim + i % dim]),
                       "GDP trail history");
            }
        }
    }
    s.load();
    for (int i = 0; i < k::state_values<G>; ++i) {
        if (!(std::abs(s[i] - state[i]) <= 2e-5)) {
            throw std::runtime_error(std::string(G::name) + " GDP state " + std::to_string(i) +
                                     " of head " + std::to_string(i / (key * value)) + " got " +
                                     std::to_string(s[i]) + ", expected " +
                                     std::to_string(state[i]));
        }
    }
}

// A matrix's 12-bit form on the device. A few small values of each block lie below its base's range.
struct Coded {
    std::vector<std::uint16_t> words;
    std::unique_ptr<DeviceBuffer> device;

    explicit Coded(Array<B>& m) : words(m.host.size()) {
        for (std::size_t i = 0; i < m.host.size(); i += 256) {
            for (int j = 0, count = int(rng() % 5); j < count; ++j) {
                m.host[i + rng() % 256] = B(j % 3 ? (j % 2 ? 1e-9f : -3e-12f) : 0.f);
            }
        }
        m.upload();
        std::memcpy(words.data(), m.host.data(), words.size() * 2);
        const auto bytes = ninfer::test::encode_coded_bf16(words, 256);
        device           = std::make_unique<DeviceBuffer>(bytes.size());
        device->copy_from_host(bytes.data(), bytes.size());
    }
};

// A matrix as MXFP8 rows on the device: codes over all of E4M3 but NaN (zeros, subnormals and
// +-448 included) and exponents in [low, low + span); `m` takes their values, each exact in BF16.
struct Mxfp8 {
    std::unique_ptr<DeviceBuffer> device;
    std::size_t values = 0;

    Mxfp8(Array<B>& m, int low, int span) : values(m.host.size()) {
        std::vector<unsigned char> bytes(values + values / 32);
        for (std::size_t g = 0; g < values / 32; ++g) {
            const int e           = low + int(rng() % unsigned(span));
            bytes[values + g]     = static_cast<unsigned char>(e);
            for (std::size_t j = g * 32; j < g * 32 + 32; ++j) {
                auto c = static_cast<unsigned char>(rng() % 256);
                if ((c & 0x7f) == 0x7f) { c ^= 1; }
                bytes[j]       = c;
                const int E    = c >> 3 & 15, M = c & 7;
                const double v = (E ? (8 + M) * std::ldexp(1.0, E - 10) : M * std::ldexp(1.0, -9)) *
                                 (c & 0x80 ? -1 : 1);
                const auto f   = float(std::ldexp(v, e - 127));
                m.host[j]      = B(f);
                expect(float(m.host[j]) == f, "MXFP8 test value outside BF16");
            }
        }
        m.upload();
        device = std::make_unique<DeviceBuffer>(bytes.size());
        device->copy_from_host(bytes.data(), bytes.size());
    }

    Matrix matrix() const {
        const auto* p = static_cast<const unsigned char*>(device->p);
        return {p, false, std::int64_t(values), p + values};
    }
};

// MXFP8 rows as BF16 words, in two calls.
void decoded8(int rows, int cols) {
    Array<B> m(std::size_t(rows) * cols), out(std::size_t(rows) * cols);
    const Mxfp8 rows8(m, 96, 60);
    const int first = rows / 3;
    k::decode(rows8.matrix(), 0, first, cols, out.p(), nullptr);
    k::decode(rows8.matrix(), first, rows - first, cols, out.p() + std::size_t(first) * cols,
              nullptr);
    out.load();
    expect(std::memcmp(out.host.data(), m.host.data(), m.device.bytes) == 0,
           "decoded MXFP8 rows differ from their BF16 values");
}

// Rows of a coded matrix as the words a wide call's products read.
void decoded(int rows, int cols) {
    Array<B> m(std::size_t(rows) * cols), out(std::size_t(rows) * cols);
    m.random(.1f);
    const Coded coded(m);
    const int first = rows / 3;
    k::decode({coded.device->p, true}, 0, first, cols, out.p(), nullptr);
    k::decode({coded.device->p, true}, first, rows - first, cols,
              out.p() + std::size_t(first) * cols, nullptr);
    out.load();
    expect(std::memcmp(out.host.data(), m.host.data(), m.device.bytes) == 0,
           "decoded 12-bit rows differ from the BF16 words");
}

// BF16 rows as ggml Q8_0 blocks for --fast-prefill, byte for byte as ggml's reference rounds them
// (a zero block's scale is zero), against the codes the bridge's dequantizer reads back.
void q8_rows(int values) {
    Array<B> x(values);
    x.random(3.f);
    for (int i = 64; i < 96; ++i) { x[i] = B(0.f); }
    x[100] = B(-1e-30f);
    x.upload();
    Array<unsigned char> out(std::size_t(values) / 32 * 34);
    k::round_q8_0(x.p(), values, out.p(), nullptr);
    out.load();
    for (int b = 0; b < values / 32; ++b) {
        float most = 0;
        for (int j = 0; j < 32; ++j) { most = std::max(most, std::abs(float(x[b * 32 + j]))); }
        const float d = most / 127.F, inv = d != 0.F ? 1.F / d : 0.F;
        unsigned char want[34];
        const __half scale = __float2half_rn(d);
        std::memcpy(want, &scale, 2);
        for (int j = 0; j < 32; ++j) {
            want[2 + j] = static_cast<unsigned char>(
                static_cast<signed char>(std::round(float(x[b * 32 + j]) * inv)));
        }
        expect(std::memcmp(want, out.host.data() + std::size_t(b) * 34, 34) == 0,
               "Q8_0 block " + std::to_string(b) + " differs from ggml's rounding");
    }
}

// A few tokens' projections: matrices of several heights in one launch, every second one encoded
// (`form` 1: in 12 bits, 2: as MXFP8 rows), whose sums are those of their BF16 words bit for bit.
void projections(int n, int cols, int form) {
    const int rows[] = {40, 4, 512, 33};
    Array<B> x(std::size_t(n) * cols);
    x.random();
    std::vector<std::unique_ptr<Array<B>>> weights, outs, plain;
    std::vector<Coded> coded;
    std::vector<Mxfp8> rows8;
    Array<float> wide(std::size_t(n) * rows[2]), wide_plain(std::size_t(n) * rows[2]);
    std::vector<k::Projection> list, words;
    for (int r : rows) {
        weights.push_back(std::make_unique<Array<B>>(std::size_t(r) * cols));
        outs.push_back(std::make_unique<Array<B>>(std::size_t(n) * r));
        plain.push_back(std::make_unique<Array<B>>(std::size_t(n) * r));
        weights.back()->random(.1f);
        const bool fp32 = list.size() == 2;
        Matrix matrix{weights.back()->p()};
        if (form == 1 && list.size() % 2 == 0) {
            coded.emplace_back(*weights.back());
            matrix = {coded.back().device->p, true};
        } else if (form == 2 && list.size() % 2 == 0) {
            rows8.emplace_back(*weights.back(), 112, 5);
            matrix = rows8.back().matrix();
        }
        list.push_back({matrix, fp32 ? static_cast<void*>(wide.p()) : outs.back()->p(), r, fp32});
        words.push_back({Matrix{weights.back()->p()},
                         fp32 ? static_cast<void*>(wide_plain.p()) : plain.back()->p(), r, fp32});
    }
    k::project(list.data(), int(list.size()), x.p(), cols, n, nullptr);
    k::project(words.data(), int(words.size()), x.p(), cols, n, nullptr);
    wide.load();
    wide_plain.load();
    expect(std::memcmp(wide.host.data(), wide_plain.host.data(), wide.device.bytes) == 0,
           "encoded FP32 projections differ from their words'");
    for (std::size_t i = 0; i < list.size(); ++i) {
        outs[i]->load();
        plain[i]->load();
        expect(std::memcmp(outs[i]->host.data(), plain[i]->host.data(), outs[i]->device.bytes) == 0,
               "encoded projections differ from their words'");
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < rows[i]; ++r) {
                double z = 0;
                for (int c = 0; c < cols; ++c) {
                    z += double((*weights[i])[r * cols + c]) * double(x[t * cols + c]);
                }
                const int at = t * rows[i] + r;
                close(list[i].fp32 ? double(wide[at]) : double((*outs[i])[at]), z, 1e-5,
                      "projection", list[i].fp32 ? 1e-5 : .005);
            }
        }
    }
}

// Nano ranks by sigmoid(logit) + bias, Flash by logit + bias; `routes` experts a token.
template <class G>
void routing(int routes) {
    Array<float> logits(2 * experts), bias(experts), w(2 * routes);
    Array<int> ids(2 * routes);
    for (int i = 0; i < experts; ++i) {
        logits[i] = float(i % 23 - 11) / 8;
        bias[i]   = i % 51 == 0 ? 1.f : 0.f;
    }
    logits.upload();
    bias.upload();
    k::route<G>(logits.p(), bias.p(), ids.p(), w.p(), 2, routes, nullptr);
    ids.load();
    w.load();
    for (int t = 0; t < 2; ++t) {
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        auto p = [&](int i) { return sigmoid(logits[t * experts + i]); };
        auto rank = [&](int i) {
            return (G::logit_bias ? double(logits[t * experts + i]) : p(i)) + bias[i];
        };
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return rank(a) > rank(b); });
        double sum = 0;
        for (int j = 0; j < routes; ++j) { sum += p(order[j]); }
        for (int j = 0; j < routes; ++j) {
            expect(ids[t * routes + j] == order[j], "router index");
            close(w[t * routes + j], 3.16 * p(order[j]) / sum, 2e-6, "router weight");
        }
    }
}

// A hidden state that overflowed gives NaN scores. Its row still names distinct experts of the bank:
// the finite scores in their order, then the lowest ids. The other rows route as without it.
template <class G>
void routing_nan(int routes) {
    constexpr int rows = 4;
    Array<float> logits(rows * experts), bias(experts), w(rows * routes);
    Array<int> ids(rows * routes);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < experts; ++i) {
        const bool finite = i == 7 || i == 100 || i == 500;
        logits[i] = logits[3 * experts + i] = float(i % 23 - 11) / 8;
        logits[experts + i]                 = nan;
        logits[2 * experts + i]             = finite ? float(i) / 500 : nan;
    }
    logits.upload();
    bias.upload();
    k::route<G>(logits.p(), bias.p(), ids.p(), w.p(), rows, routes, nullptr);
    ids.load();
    std::vector<int> partly{500, 100, 7};
    for (int i = 0; int(partly.size()) < routes; ++i) {
        if (i != 7) { partly.push_back(i); }
    }
    for (int j = 0; j < routes; ++j) {
        expect(ids[routes + j] == j, "router index of a NaN row");
        expect(ids[2 * routes + j] == partly[j], "router index of a partly NaN row");
        expect(ids[3 * routes + j] == ids[j], "a NaN row changed another row's experts");
    }
}

// One expert's [latent][width] rows of 17-byte blocks in column tiles, code by code from the
// layout's description (docs/maintainer/storage-layouts.md): a tile's block has 64 scales, then a
// column after the other, 32 bytes of which byte 4 g + i holds row 8 g + i in its low nibble and
// row 8 g + 4 + i in its high one.
void tile_columns(const unsigned char* rows, unsigned char* tiles, int latent, int width) {
    const std::int64_t stride = std::int64_t(width / 32) * 17;
    std::fill_n(tiles, latent * stride, static_cast<unsigned char>(0));
    for (int r = 0; r < latent; ++r) {
        for (int k = 0; k < width; ++k) {
            const auto* from   = rows + r * stride + k / 32 * 17;
            auto* to           = tiles + r / 64 * 64 * stride + k / 32 * 64 * 17;
            const int row      = r % 64, column = k % 32;
            const unsigned two = from[1 + column % 16];
            const unsigned code = column < 16 ? two & 15 : two >> 4;
            to[row]             = from[0];
            to[64 + column * 32 + row / 8 * 4 + row % 4] |=
                static_cast<unsigned char>(row % 8 < 4 ? code : code << 4);
        }
    }
}

// One token runs the pair-at-a-time products, many tokens the ones grouped by expert.
// The CPU's products of every pair, of every backend this machine has, are the GPU's bit for bit.
template <class G>
void cpu_rows(Array<unsigned char>& up, Array<unsigned char>& down, Array<int>& ids, Array<B>& x,
              const Array<B>& rows, int routes, bool tiled = false) {
    constexpr int bytes = G::latent * G::width / 32 * 17;
    std::vector<int> used(ids.host);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    std::vector<std::vector<const std::byte*>> blobs;
    for (int e : used) {
        blobs.push_back({reinterpret_cast<const std::byte*>(&up.host[std::size_t(e) * bytes]),
                         reinterpret_cast<const std::byte*>(&down.host[std::size_t(e) * bytes])});
    }
    using Backend = ops::GgufCpuBackend;
    for (auto backend : {Backend::Scalar, Backend::Avx2, Backend::Avx512Vnni}) {
        if (!ops::gguf_cpu_backend_available(backend)) { continue; }
        for (unsigned threads : {1U, 5U, 12U, 16U}) {
            if (threads > 5 && ids.host.size() != std::size_t(routes)) { continue; }
            CpuSpinPool pool(threads, false);
            CpuExperts cpu(G::latent, G::width, routes, tiled, {}, backend);
            std::vector<B> out(rows.host.size());
            const auto done = cpu.compute({0, used, blobs, ids.host,
                                           reinterpret_cast<const std::byte*>(x.host.data()),
                                           reinterpret_cast<std::byte*>(out.data()), &pool});
            expect(done.bytes == out.size() * sizeof(B), "CPU expert product bytes");
            expect(std::memcmp(out.data(), rows.host.data(), done.bytes) == 0,
                   std::string("CPU expert rows differ from the GPU's, ") +
                       ops::gguf_cpu_backend_name(backend));
        }
    }
}

// The up product is one in lanes 0 and 31. The clamped tanh rounds to one in BF16.
// Read one of those lanes per down row, with scales outside the finite nonzero half range and at
// both ends of the scales whose products are normal halves (114 and 140) and just past them.
void single_expert_scales() {
    using Backend = ops::GgufCpuBackend;
    if (!ops::gguf_cpu_backend_available(Backend::Avx2)) { return; }
    constexpr float magnitudes[] = {0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
    constexpr int scales[][2]    = {{97, 157}, {113, 141}, {114, 140}, {127, 118}};
    const std::int32_t ids[] = {0};
    std::vector<B> x(32, B(0.0F)), y(32);
    x[0] = B(0x1p-30F);
    CpuExperts cpu(32, 32, 1, false, {}, Backend::Avx2);
    for (const auto& scale : scales) {
        std::vector<std::byte> up(32 * 17), down(32 * 17);
        for (int r = 0; r < 32; ++r) {
            up[17 * r] = std::byte{157};
            if (r == 0 || r == 31) { up[17 * r + 1] = std::byte{2}; }
            down[17 * r]                     = std::byte(scale[r / 16]);
            down[17 * r + (r < 16 ? 1 : 16)] = std::byte((r % 16) << (r < 16 ? 0 : 4));
        }
        const std::vector<std::vector<const std::byte*>> blobs{{up.data(), down.data()}};
        cpu.compute({0, ids, blobs, ids, reinterpret_cast<const std::byte*>(x.data()),
                     reinterpret_cast<std::byte*>(y.data()), nullptr});
        for (int r = 0; r < 32; ++r) {
            const float value = std::ldexp(magnitudes[r % 8], scale[r / 16] - 127);
            expect(float(y[r]) == ((r & 8) ? -value : value), "MXFP4 single-input scale or sign");
        }
    }
}

// The wide product without BF16 tensor cores, past a tile of the weights or of the inputs: in
// FP32, or on FP16 tensor cores (`half`) with inputs beyond FP16's range, there also from weights
// converted to FP16 once beforehand (a span's decoded matrices), with the same bits.
void wide_products(int rows, int cols, int n, bool fp32, bool half = false) {
    Array<B> w(std::size_t(rows) * cols), x(std::size_t(n) * cols), y(std::size_t(n) * rows);
    Array<float> z(std::size_t(n) * rows);
    w.random();
    x.random();
    if (half) {
        for (int i = 0; i < 6; ++i) {
            x.host[rng() % x.host.size()] = B((i % 2 ? -1.f : 1.f) * float(1 << 18));
        }
        x.host[std::size_t(n - 1) * cols] = B(float(1 << 20));
        x.upload();
    }
    DeviceBuffer space(k::product_space * sizeof(float));
    cublasHandle_t blas = nullptr;
    expect(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "no cuBLAS handle");
    // Two bands of rows, as the products of a matrix decoded a band at a time.
    const int band = rows / 3;
    const auto run = [&](B* weights, bool half_weights, Array<B>& to, Array<float>& to32) {
        for (int first : {0, band}) {
            const int count = first ? rows - band : band;
            void* out       = fp32 ? static_cast<void*>(to32.p() + first)
                                   : static_cast<void*>(to.p() + first);
            if (half) {
                k::linear_fp16(weights + std::size_t(first) * cols, half_weights, x.p(), out, rows,
                               count, cols, n, fp32, space.p, nullptr);
            } else {
                k::linear_fp32(weights + std::size_t(first) * cols, x.p(), out, rows, count, cols,
                               n, fp32, static_cast<float*>(space.p), blas, nullptr);
            }
        }
        to.load();
        to32.load();
    };
    run(w.p(), false, y, z);
    if (half) {
        Array<B> w16(w.host.size()), y16(y.host.size());
        Array<float> z16(z.host.size());
        expect(cudaMemcpy(w16.p(), w.p(), w.device.bytes, cudaMemcpyDeviceToDevice) ==
                   cudaSuccess,
               "weight copy");
        k::to_half(w16.p(), std::int64_t(rows) * cols, nullptr);
        run(w16.p(), true, y16, z16);
        expect(fp32 ? std::memcmp(z.host.data(), z16.host.data(), z.device.bytes) == 0
                    : std::memcmp(y.host.data(), y16.host.data(), y.device.bytes) == 0,
               "FP16 wide product from FP16 words differs from the one from BF16 words");
    }
    cublasDestroy(blas);
    const auto check = [&](int t, int r) {
        double sum = 0, size = 0, held = 0;
        for (int i = 0; i < cols; ++i) {
            const double wi = double(float(w[r * cols + i])), xi = double(float(x[t * cols + i]));
            sum += wi * xi;
            size += std::abs(wi * xi);
            if (half && std::abs(xi) > 65504) { held += 65504 * std::abs(wi); }
        }
        const int at = t * rows + r;
        // FP16 keeps values below its normal range to 2^-25. Tensor cores add products to the FP32
        // sum by truncation (Fasi et al., "Numerical behavior of NVIDIA tensor cores", 2021), so a
        // saturated column's 65504 |w| carried in the sum loses up to a unit in its last place a
        // block; the check allows one for every four columns. On a Quadro RTX 6000 at 5632 columns
        // one such product first in the sum moved it by up to 0.998 (128 units), last by 0.008.
        const double tiny = half ? 6e-8 * cols + std::ldexp(held, -23) * ((cols + 3) / 4) : 0;
        close(fp32 ? z[at] : float(y[at]), fp32 ? sum : rounded(sum), 1e-6 * size + tiny,
              half ? "FP16 wide product" : "wide product", fp32 ? 0 : .008);
    };
    for (int i = 0; i < 400; ++i) { check(int(rng() % n), int(rng() % rows)); }
    for (int t : {0, n - 1}) {
        for (int r : {0, rows - 1}) { check(t, r); }
    }
}

double e4m3_value(unsigned char code);

// The code of the E4M3 value nearest z, ties to even, at most 448 in magnitude (the vendor's
// saturating conversion).
unsigned char e4m3_rounded(double z) {
    const unsigned char sign = std::signbit(z) ? 0x80 : 0;
    const double a           = std::min(448., std::abs(z));
    int e;
    std::frexp(a, &e); // a in [2^(e - 1), 2^e)
    const double step = std::exp2(std::max(-9, e - 4));
    const double v    = std::nearbyint(a / step) * step;
    if (v < 0x1p-6) { return sign | static_cast<unsigned char>(v * 512); }
    const int x = int(std::floor(std::log2(v)));
    return sign | static_cast<unsigned char>((x + 7) << 3 | int((v / std::exp2(x) - 1) * 8));
}

// --fast-prefill's grouped call on the other cards of the Ampere tier: each weight block's E2M1
// magnitudes doubled, times 2^(its exponent - its group's largest + 3), rounded half up below and
// signed (a group: an up row, 128 columns of a down row); each token's inputs as int8 codes of
// its largest magnitude over 127; the int32 sums of a group times its factor 2^(largest - 131) and
// its input's scale, in FP32 as the kernels sum them; the up sums' activated BF16 values as u8
// codes of one scale a pair and 128 rows, their largest over 255. The up products' tanh within
// 1e-6 bounds their codes; the down rows are exact from the middle the call stored.
template <class G>
void int8_products(const Layer& layer, const void* const* table, Array<unsigned char>& up,
                   Array<unsigned char>& down, Array<int>& ids, Array<float>& w, Array<B>& x,
                   DeviceBuffer& workspace, int n, int routes) {
    constexpr int latent = G::latent, width = G::width;
    constexpr int bytes  = latent * width / 32 * 17;
    const int pairs      = n * routes;
    Array<B> mid(pairs * width), y(pairs * latent), out(n * latent);
    k::moe<G>(layer, table, ids.p(), w.p(), x.p(), mid.p(), y.p(), out.p(), workspace.p, n, routes,
              nullptr, true);
    mid.load();
    y.load();
    const auto* middle = reinterpret_cast<const unsigned char*>(mid.host.data());
    const auto* codes  = reinterpret_cast<const signed char*>(middle + std::size_t(pairs) * width);
    std::vector<float> scales(std::size_t(n) + std::size_t(pairs) * (width / 128));
    std::memcpy(scales.data(), codes + std::size_t(n) * latent, scales.size() * sizeof(float));
    const float* middle_scales = scales.data() + n;
    // The tokens' codes and scales, exactly.
    for (int t = 0; t < n; ++t) {
        float most = 0;
        for (int i = 0; i < latent; ++i) { most = std::max(most, std::abs(float(x[t * latent + i]))); }
        const float scale = most > 0 ? most / 127.f : 1.f, inverse = 1.f / scale;
        expect(scales[t] == scale, "int8 expert input scale");
        for (int i = 0; i < latent; ++i) {
            const float want = std::nearbyint(float(x[t * latent + i]) * inverse);
            if (codes[std::size_t(t) * latent + i] != int(want)) {
                close(codes[std::size_t(t) * latent + i], want, 0, "int8 expert input code");
            }
        }
    }
    // Row `row` of expert e's matrix as int8 values and each group's factor.
    auto decode = [&](Array<unsigned char>& a, int e, int row, int cols, int group,
                      std::vector<int>& q, std::vector<float>& factor) {
        static constexpr int doubled[] = {0, 1, 2, 3, 4, 6, 8, 12};
        const auto* r = a.host.data() + std::size_t(e) * bytes + std::size_t(row) * cols / 32 * 17;
        q.assign(cols, 0);
        factor.assign(cols / group, 0.f);
        for (int g = 0; g < cols / group; ++g) {
            int ref = 0;
            for (int b = g * group / 32; b < (g + 1) * group / 32; ++b) { ref = std::max(ref, int(r[17 * b])); }
            factor[g] = std::ldexp(1.f, ref - 131);
            for (int c = g * group; c < (g + 1) * group; ++c) {
                const auto* block = r + 17 * (c / 32);
                const int code    = (block[1 + c % 16] >> (c % 32 >= 16 ? 4 : 0)) & 15;
                const int s = int(block[0]) - ref + 3, m = doubled[code & 7];
                const int v = s >= 0 ? m << s : s >= -4 ? (m + (1 << (-s - 1))) >> -s : 0;
                q[c]        = code & 8 ? -v : v;
            }
        }
    };
    std::vector<int> q;
    std::vector<float> factor;
    // Pair p's up sum of row i as the kernel's FP32 value.
    auto up_sum = [&](int p, int i) {
        decode(up, ids[p], i, latent, latent, q, factor);
        const int t     = p / routes;
        long long whole = 0;
        for (int c = 0; c < latent; ++c) { whole += (long long)q[c] * codes[std::size_t(t) * latent + c]; }
        return std::fma(float(whole), factor[0] * scales[t], 0.f);
    };
    // Its activated BF16 value, the tanh 1e-6 to the `side`.
    auto act = [](float s, double side) {
        const double v = 16 * std::tanh(std::max(0., rounded(s)) / 16);
        const double c = rounded(v * (1 + side * 1e-6));
        return float(rounded(c * c));
    };
    auto code_of = [](float v, float scale) { return int(std::nearbyint(v * (1.f / scale))); };
    const int stride = 61;
    for (int p = 0; p < pairs; ++p) {
        // The first and last pairs' whole middle: every scale, every code.
        const bool whole = p == 0 || p == pairs - 1;
        for (int part = 0; whole && part < width / 128; ++part) {
            float most = 0;
            std::vector<float> low(128), high(128);
            for (int i = 0; i < 128; ++i) {
                const float sum = up_sum(p, 128 * part + i);
                low[i]          = act(sum, -1);
                high[i]         = act(sum, 1);
                most            = std::max(most, high[i]);
            }
            const float scale = middle_scales[std::size_t(p) * (width / 128) + part];
            const float least = *std::max_element(low.begin(), low.end());
            expect(scale >= (least > 0 ? least / 255.f : 1.f) && scale <= (most > 0 ? most / 255.f : 1.f),
                   "int8 expert middle scale");
            for (int i = 0; i < 128; ++i) {
                const int got = middle[std::size_t(p) * width + 128 * part + i];
                if (!(got >= code_of(low[i], scale) && got <= code_of(high[i], scale))) {
                    close(got, code_of(low[i], scale), 0, "int8 expert up");
                }
            }
        }
        for (int i = p % stride; !whole && i < width; i += stride) {
            const float scale = middle_scales[std::size_t(p) * (width / 128) + i / 128];
            const int got     = middle[std::size_t(p) * width + i];
            const float sum   = up_sum(p, i);
            if (!(got >= code_of(act(sum, -1), scale) && got <= code_of(act(sum, 1), scale))) {
                close(got, code_of(act(sum, 0), scale), 0, "int8 expert up");
            }
        }
        for (int i = p % stride; i < latent; i += stride) {
            decode(down, ids[p], i, width, 128, q, factor);
            float s = 0;
            for (int g = 0; g < width / 128; ++g) {
                long long part = 0;
                for (int c = 128 * g; c < 128 * (g + 1); ++c) {
                    part += (long long)q[c] * middle[std::size_t(p) * width + c];
                }
                s = std::fma(float(part), factor[g] * middle_scales[std::size_t(p) * (width / 128) + g], s);
            }
            const B want(s);
            if (std::memcmp(&want, &y.host[std::size_t(p) * latent + i], sizeof(B)) != 0) {
                close(y[p * latent + i], float(want), 0, "int8 expert down");
            }
        }
    }
}

// The down weights in column tiles give the rows' products bit for bit, on the GPU and the CPU, and
// so do --fast-prefill's. Once as the bank stands, where about half of the up products are zero,
// and once with seven rows in eight of w1 and the first token zero, so that a lane's columns lie
// far apart and some pairs have none; there one block in eight of w2 also lies up to fourteen
// binades below the others, where the lossy products round.
template <class G>
void column_tiles(Layer layer, const Array<unsigned char>& up, const Array<unsigned char>& stored,
                  Array<int>& ids, const Array<B>& input, Array<float>& weights,
                  void* workspace, int n, int used, bool tabled, int routes) {
    constexpr int latent = G::latent, width = G::width;
    constexpr std::size_t bytes = std::size_t(latent) * width / 32 * 17;
    constexpr int row_bytes     = latent / 32 * 17;
    const int pairs             = n * routes;
    Array<unsigned char> down(stored.host.size()), tiles(stored.host.size()),
        sparse(up.host.size());
    down.host        = stored.host;
    Array<B> x(n * latent);
    x.host      = input.host;
    sparse.host = up.host;
    std::mt19937 pick(5);
    for (const bool zeros : {false, true}) {
        if (zeros) {
            for (std::int64_t r = 0; r < std::int64_t(used) * width; ++r) {
                if (pick() % 8 == 0) { continue; }
                for (int i = 0; i < row_bytes; ++i) {
                    if (i % 17) { sparse.host[std::size_t(r * row_bytes + i)] = 0; }
                }
            }
            std::fill_n(x.host.begin(), latent, B{});
        }
        for (std::size_t i = 0; zeros && i < std::size_t(used) * bytes; i += 17) {
            if (pick() % 8 == 0) {
                down.host[i] = static_cast<unsigned char>(down.host[i] - pick() % 15);
            }
        }
        for (int e = 0; e < used; ++e) {
            tile_columns(down.host.data() + e * bytes, tiles.host.data() + e * bytes, latent,
                         width);
        }
        down.upload();
        tiles.upload();
        sparse.upload();
        x.upload();
        Array<B> middle(pairs * width), rows(pairs * latent), sums(n * latent);
        const auto run = [&](Array<unsigned char>& bank, bool tiled, bool fast, Array<B>& out) {
            Layer l = layer;
            l.w1    = sparse.p();
            l.w2    = bank.p();
            l.tiled = tiled;
            Array<const void*> own(4 * experts);
            for (int e = 0; tabled && e < used; ++e) {
                own[e]               = sparse.p() + e * bytes;
                own[3 * experts + e] = bank.p() + e * bytes;
            }
            own.upload();
            k::moe<G>(l, tabled ? own.p() : nullptr, ids.p(), weights.p(), x.p(), middle.p(),
                      out.p(), sums.p(), workspace, n, routes, nullptr, fast);
            out.load();
        };
        for (const bool fast : {true, false}) { // the default rows last, for the CPU's below
            run(down, false, fast, rows);
            Array<B> out(pairs * latent);
            run(tiles, true, fast, out);
            const auto size = rows.host.size() * sizeof(B);
            expect(std::memcmp(out.host.data(), rows.host.data(), size) == 0,
                   "down weights in column tiles give other rows");
        }
        if (pairs < k::grouped_pairs) { cpu_rows<G>(sparse, tiles, ids, x, rows, routes, true); }
    }
}

// The routed experts of n tokens over the first `used` experts, `routes` of them a token (the
// trained ten, or --experts-per-token's), from one bank or (`tabled`) through a table of expert
// pointers, as host and disk placements reach them (on Volta, the GGUF matrix kernel's FP16
// products).
template <class G>
void products(int n, int used, bool tabled = false, int routes = selected, int spread = 3) {
    constexpr int latent = G::latent, width = G::width;
    constexpr int bytes  = latent * width / 32 * 17;
    const int pairs      = n * routes;
    // A tail past the last expert, as the banks keep: the GGUF decoder reads up to three bytes past
    // a row's last block.
    Array<unsigned char> up(std::size_t(used) * bytes + 64), down(std::size_t(used) * bytes + 64);
    Array<int> ids(pairs);
    Array<float> w(pairs);
    Array<B> x(n * latent), norm(latent), mid(pairs * width), y(pairs * latent), out(n * latent);
    for (auto* u : {&up, &down}) {
        for (std::size_t i = 0; i < u->host.size(); ++i) {
            u->host[i] = static_cast<unsigned char>(i % 17 ? rng() % 256 : 119 + rng() % spread);
        }
        u->upload();
    }
    for (int t = 0; t < n; ++t) { // the first experts take more pairs than the last
        for (int j = 0, e = 0; j < routes; ++j, ++e) {
            const int spare = used - routes - (e - j);
            if (spare > 0 && rng() % 4 == 0) { ++e; }
            ids[t * routes + j] = e;
        }
    }
    x.random();
    norm.random();
    ids.upload();
    w.random();
    Layer layer{};
    layer.w1          = up.p();
    layer.w2          = down.p();
    layer.latent_norm = norm.p();
    DeviceBuffer workspace(k::expert_workspace_bytes<G>(n, routes));
    Array<const void*> table(4 * experts);
    if (tabled) {
        for (int e = 0; e < used; ++e) {
            table[e]               = up.p() + std::size_t(e) * bytes;
            table[3 * experts + e] = down.p() + std::size_t(e) * bytes;
        }
        table.upload();
    }
    k::moe<G>(layer, tabled ? table.p() : nullptr, ids.p(), w.p(), x.p(), mid.p(), y.p(), out.p(),
              workspace.p, n, routes, nullptr);
    mid.load();
    y.load();
    out.load();
    if (tabled) {
        // Expert parallelism: two devices' shares of the experts, each through a table of its own
        // experts that its local IDs number, give the rows of the whole table bit for bit.
        const int half = used / 2;
        Array<int> local(pairs);
        Array<B> held(pairs * latent), other(pairs * latent);
        for (const auto [first, last] : {std::pair{0, half}, std::pair{half, used}}) {
            Array<const void*> share(4 * (last - first));
            for (int e = first; e < last; ++e) {
                share[e - first]                     = table[e];
                share[3 * (last - first) + e - first] = table[3 * experts + e];
            }
            share.upload();
            ops::gguf::moe_local_experts(ids.p(), pairs, first, last, local.p(), nullptr);
            k::expert_products<G>(layer, share.p(), last - first, local.p(), x.p(), mid.p(),
                                  first ? other.p() : held.p(), workspace.p, n, routes, nullptr);
        }
        k::gather_rows<G>(other.p(), held.p(), ids.p(), half, used, n, routes, nullptr);
        held.load();
        expect(std::memcmp(held.host.data(), y.host.data(), held.host.size() * sizeof(B)) == 0,
               "expert-parallel rows differ from one table's");
    }
    const double mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    auto dot = [&](Array<unsigned char>& a, int expert, int row, int cols, const B* input,
                   double* size = nullptr) {
        double z = 0;
        for (int i = 0; i < cols; ++i) {
            auto* p  = a.host.data() + std::size_t(expert) * bytes + 17 * ((row * cols + i) / 32);
            int code = (p[1 + i % 16] >> (i % 32 >= 16 ? 4 : 0)) & 15;
            const double term = std::ldexp(mag[code % 8], int(p[0]) - 127) * double(input[i]);
            z += code >= 8 ? -term : term;
            if (size) { *size += std::abs(term); }
        }
        return z;
    };
    // The release's activation of an up product s (vLLM's clamped_relu2): s rounded to BF16, the
    // clamp 16 tanh(s / 16) rounded to BF16, its square rounded. FP32 sums within `slack` of s, and
    // FP32's tanh within 1e-6 of the exact one, bound the value: an exact one away from rounding
    // midpoints.
    auto activated = [](double s, double slack, double side) {
        const double t = 16 * std::tanh(std::max(0., rounded(s + side * slack)) / 16);
        const double c = rounded(t * (1 + side * 1e-6));
        return rounded(c * c);
    };
    if (n * routes < k::grouped_pairs) { cpu_rows<G>(up, down, ids, x, y, routes); }
    if constexpr (G::down_tiles) {
        column_tiles<G>(layer, up, down, ids, x, w, workspace.p, n, used, tabled, routes);
    }
    // Many pairs: a few rows of each, the down products from the stored up products.
    const int stride = n == 1 ? 1 : 61;
    for (int p = 0; p < pairs; ++p) {
        for (int i = p % stride; i < width; i += stride) {
            double size    = 0;
            const double s = dot(up, ids[p], i, latent, &x[p / routes * latent], &size);
            const double v = float(mid[p * width + i]);
            if (!(v >= activated(s, 1e-5 * size, -1) && v <= activated(s, 1e-5 * size, 1))) {
                close(v, activated(s, 0, 0), 0, "expert up");
            }
        }
        for (int i = p % stride; i < latent; i += stride) {
            double size    = 0;
            const double s = dot(down, ids[p], i, width, &mid[p * width], &size);
            close(y[p * latent + i], rounded(s), 1e-4 + 1e-5 * size, "expert down", .008);
        }
    }
    for (int t = 0; t < n; ++t) {
        std::vector<double> sum(latent);
        for (int j = 0; j < routes; ++j) {
            for (int i = 0; i < latent; ++i) {
                sum[i] += double(y[(t * routes + j) * latent + i]) * w[t * routes + j];
            }
        }
        double rms =
            std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / latent + 1e-5);
        for (int i = 0; i < latent; ++i) {
            close(out[t * latent + i], sum[i] / rms * float(norm[i]), .002, "latent RMS", .01);
        }
    }
    if (pairs < k::grouped_pairs) { return; }
    if (!ops::current_device_fp8_mma()) {
        if (ops::current_device_tier() == ops::DeviceTier::Ampere) {
            int8_products<G>(layer, tabled ? table.p() : nullptr, up, down, ids, w, x, workspace,
                             n, routes);
        }
        return;
    }
    // --fast-prefill's grouped call on a card with E4M3 tensor cores: each token's inputs as the
    // nearest E4M3 values times its largest magnitude over 448, the up sums' activated BF16 values
    // as the nearest E4M3 ones, and the down sums of those, from the same banks. The tensor cores'
    // sums of E4M3 products may keep fewer bits than FP32: within 1e-3 of the magnitudes' sum.
    Array<B> fast_mid(pairs * width), fast_y(pairs * latent), fast_out(n * latent);
    k::moe<G>(layer, tabled ? table.p() : nullptr, ids.p(), w.p(), x.p(), fast_mid.p(), fast_y.p(),
              fast_out.p(), workspace.p, n, routes, nullptr, true);
    fast_mid.load();
    fast_y.load();
    const auto* middle = reinterpret_cast<const unsigned char*>(fast_mid.host.data());
    std::vector<double> inputs(std::size_t(n) * latent);
    for (int t = 0; t < n; ++t) {
        float most = 0;
        for (int i = 0; i < latent; ++i) { most = std::max(most, std::abs(float(x[t * latent + i]))); }
        const float scale = most > 0 ? most / 448.f : 1.f, inverse = 1.f / scale;
        for (int i = 0; i < latent; ++i) {
            inputs[t * latent + i] =
                e4m3_value(e4m3_rounded(float(x[t * latent + i]) * inverse)) * scale;
        }
    }
    auto sum = [&](Array<unsigned char>& a, int expert, int row, int cols, auto value,
                   double* size) {
        double z = 0;
        for (int i = 0; i < cols; ++i) {
            auto* q  = a.host.data() + std::size_t(expert) * bytes + 17 * ((row * cols + i) / 32);
            int code = (q[1 + i % 16] >> (i % 32 >= 16 ? 4 : 0)) & 15;
            const double term = std::ldexp(mag[code % 8], int(q[0]) - 127) * value(i);
            z += code >= 8 ? -term : term;
            *size += std::abs(term);
        }
        return z;
    };
    for (int p = 0; p < pairs; ++p) {
        const double* in = &inputs[std::size_t(p / routes) * latent];
        for (int i = p % stride; i < width; i += stride) {
            double size    = 0;
            const double s = sum(up, ids[p], i, latent, [&](int c) { return in[c]; }, &size);
            const int got  = middle[std::size_t(p) * width + i];
            const int low  = e4m3_rounded(activated(s, 1e-3 * size, -1));
            const int high = e4m3_rounded(activated(s, 1e-3 * size, 1));
            if (!(got >= low && got <= high)) {
                close(e4m3_value(got), e4m3_value(e4m3_rounded(activated(s, 0, 0))), 0,
                      "E4M3 expert up");
            }
        }
        for (int i = p % stride; i < latent; i += stride) {
            double size    = 0;
            const double s = sum(down, ids[p], i, width, [&](int c) {
                return e4m3_value(middle[std::size_t(p) * width + c]);
            }, &size);
            close(fast_y[p * latent + i], rounded(s), 1e-3 * size, "E4M3 expert down", .008);
        }
    }
}

// The power of two at or above a 128's largest magnitude over 448, in FP32; 0 for zeros.
float fp8_power(const float* x) {
    float most = 0;
    for (int i = 0; i < 128; ++i) { most = std::max(most, std::abs(x[i])); }
    const float q = most / 448.f;
    std::uint32_t bits;
    std::memcpy(&bits, &q, 4);
    bits = (bits + 0x7fffffU) & 0x7f800000U;
    float s;
    std::memcpy(&s, &bits, 4);
    return s;
}

// Each 128 rounded to E4M3 times its power of two, as BF16 values.
void round_fp8(float* x, int count) {
    for (int j = 0; j < count; j += 128) {
        const double s = fp8_power(x + j);
        for (int i = 0; i < 128; ++i) {
            if (!s) {
                x[j + i] = 0.f;
                continue;
            }
            const double z    = std::min(448., std::abs(double(x[j + i])) / s);
            int e;
            std::frexp(z, &e); // z in [2^(e - 1), 2^e)
            const double step = std::exp2(std::max(-9, e - 4));
            x[j + i] = float(B(float(std::copysign(std::nearbyint(z / step) * step * s, x[j + i]))));
        }
    }
}

// The E4M3 code of z, which E4M3 represents exactly.
unsigned char e4m3(double z) {
    const unsigned char sign = std::signbit(z) ? 0x80 : 0;
    z                        = std::abs(z);
    if (z < 0x1p-6) { return sign | static_cast<unsigned char>(z * 512); }
    const int e = int(std::floor(std::log2(z)));
    return sign | static_cast<unsigned char>((e + 7) << 3 | int((z / std::exp2(e) - 1) * 8));
}

// A target layer's cache row (kernels.h fp8_row) of 640 values rounded (x) from `raw`, whose 128s
// set the powers of two.
void fp8_row(const float* raw, const float* x, unsigned char* row) {
    std::fill_n(row, k::fp8_row, 0);
    for (int part = 0; part < 5; ++part) {
        const float s = fp8_power(raw + 128 * part);
        std::uint32_t bits;
        std::memcpy(&bits, &s, 4);
        row[640 + part] = static_cast<unsigned char>(bits >> 23);
        for (int i = 0; s && i < 128; ++i) { row[128 * part + i] = e4m3(x[128 * part + i] / s); }
    }
}

// The DSA selection of each token's 2048 positions and the MQA over them in FP64, from the values
// the cache holds (`cached`, cache_width a position) and the rounded index queries.
template <class G>
void check_attention(const std::vector<float>& cached, const std::vector<float>& query,
                     const std::vector<double>& q, Array<B>& iw, Array<int>& top, Array<B>& y,
                     int base, int n, double abs, double rel) {
    constexpr int C = k::cache_width, H = G::index_heads, QH = G::query_heads;
    for (int t = 0; t < n; ++t) {
        int p = base + t;
        std::vector<int> order(p + 1);
        std::iota(order.begin(), order.end(), 0);
        if (p >= index_top) {
            std::vector<double> score(p + 1);
            for (int i = 0; i <= p; ++i) {
                for (int h = 0; h < H; ++h) {
                    double dot = 0;
                    for (int j = 0; j < 128; ++j) {
                        dot += double(query[(t * H + h) * 128 + j]) *
                               double(cached[std::size_t(i) * C + 512 + j]);
                    }
                    score[i] += std::max(0., dot) * float(iw[t * H + h]);
                }
            }
            std::stable_sort(order.begin(), order.end(),
                             [&](int i, int j) { return score[i] > score[j]; });
            // Scores that FP32 cannot tell apart may trade places at the bound.
            const double bound = score[order[index_top - 1]];
            std::vector<int> actual(&top[t * index_top], &top[t * index_top] + index_top);
            expect(std::adjacent_find(actual.begin(), actual.end(), std::greater_equal<>()) ==
                           actual.end() &&
                       actual.front() >= 0 && actual.back() <= p,
                   "DSA order at row " + std::to_string(t));
            order.resize(index_top);
            std::sort(order.begin(), order.end());
            std::vector<int> differ;
            std::set_symmetric_difference(order.begin(), order.end(), actual.begin(), actual.end(),
                                          std::back_inserter(differ));
            for (int i : differ) {
                close(score[i], bound, 2e-5, ("DSA top 2048 at row " + std::to_string(t)).c_str());
            }
            expect(t != 1 || differ.empty(), "DSA ties keep the earliest positions");
            order = actual;
        }
        for (int h = 0; h < QH; ++h) {
            double z[256] = {}, sum = 0;
            for (int i : order) {
                double dot = 0;
                for (int j = 0; j < 256; ++j) {
                    dot += double(q[(QH * t + h) * 256 + j]) *
                           double(cached[std::size_t(i) * C + j]);
                }
                double weight = std::exp(dot / 16);
                sum += weight;
                for (int j = 0; j < 256; ++j) {
                    z[j] += weight * double(cached[std::size_t(i) * C + 256 + j]);
                }
            }
            for (int j = 0; j < 256; ++j) {
                close(y[(QH * t + h) * 256 + j], z[j] / sum, abs, "MQA", rel);
            }
        }
    }
}

// `fp8`: a target layer's E4M3 rows, else BF16 rows: a target layer's under --kv-dtype bf16
// (`round_kv`), whose keys and values are rounded to E4M3, or the MTP layer's, whose are not.
template <class G>
void attention(int base, int n, bool fp8, bool round_kv) {
    constexpr int C = k::cache_width, H = G::index_heads, QW = G::query_heads * 256;
    const int end = base + n, rows = n < 16 ? n : 32, row = fp8 ? k::fp8_row : k::bf16_row;
    Array<int> pos(1), top(n * index_top);
    Array<unsigned> scores(std::size_t(rows) * k::index_stride(end));
    Array<float> parts(std::size_t(n) * k::attention_parts<G>);
    Array<unsigned char> cache(std::size_t(end) * row);
    Array<B> q(n * QW), keys(n * 256), v(n * 256), iq(n * H * 128), ik(n * 128), iw(n * H),
        y(n * QW);
    pos[0] = base;
    pos.upload();
    q.random(.25f);
    keys.random();
    v.random();
    iq.random();
    ik.random();
    iw.random();
    // A zero 128, magnitudes below E4M3's normal range, and one that rounds to zero.
    for (int i = 128; i < 256; ++i) { keys[i] = B(0.f); }
    v[3] = B(3e-5f), v[4] = B(-1e-5f), v[5] = B(-1e-7f);
    keys.upload();
    v.upload();
    for (int i = 0; n > 1 && i < H; ++i) { iw[H + i] = B(0.f); }
    iw.upload();
    // The values each position holds: earlier positions random, rounded as their layer stores them.
    std::vector<float> cached(std::size_t(end) * C);
    for (int p = 0; p < base; ++p) {
        float* x = &cached[std::size_t(p) * C];
        for (int i = 0; i < C; ++i) {
            x[i] = float(B(std::uniform_real_distribution<float>(-1.f, 1.f)(rng)));
        }
        if (p % 97 == 5) { std::fill_n(x + 512, 128, 0.f); }
        const std::vector<float> raw(x, x + C);
        round_fp8(round_kv ? x : x + 512, round_kv ? C : 128);
        if (fp8) {
            fp8_row(raw.data(), x, &cache[std::size_t(p) * row]);
        } else {
            for (int i = 0; i < C; ++i) {
                const B b(x[i]);
                std::memcpy(&cache[std::size_t(p) * row + 2 * i], &b, 2);
            }
        }
    }
    cache.upload();
    k::Attention a{q.p(), keys.p(), v.p(), iq.p(), ik.p(), iw.p(), y.p(), scores.p(), top.p()};
    a.form     = fp8 ? KvForm::Exact : KvForm::Bf16;
    a.round_kv = round_kv;
    k::attend<G>(a, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
    top.load();
    y.load();
    cache.load();
    std::vector<float> query(iq.host.begin(), iq.host.end());
    round_fp8(query.data(), int(query.size()));
    for (int t = 0; t < n; ++t) {
        float* x = &cached[std::size_t(base + t) * C];
        for (int i = 0; i < 256; ++i) { x[i] = float(keys[t * 256 + i]); }
        for (int i = 0; i < 256; ++i) { x[256 + i] = float(v[t * 256 + i]); }
        for (int i = 0; i < 128; ++i) { x[512 + i] = float(ik[t * 128 + i]); }
        const std::vector<float> raw(x, x + C);
        round_fp8(round_kv ? x : x + 512, round_kv ? C : 128);
        std::vector<unsigned char> expected(row);
        if (fp8) {
            fp8_row(raw.data(), x, expected.data());
        } else {
            for (int i = 0; i < C; ++i) {
                const B b(x[i]);
                std::memcpy(&expected[2 * i], &b, 2);
            }
        }
        expect(std::equal(expected.begin(), expected.end(),
                          &cache[std::size_t(base + t) * row]),
               std::string(fp8 ? "E4M3" : round_kv ? "rounded BF16" : "BF16") + " cache row of token " +
                   std::to_string(t));
    }
    check_attention<G>(cached, query, std::vector<double>(q.host.begin(), q.host.end()), iw, top, y,
                    base, n, 2e-6, .004);
}

double half_at(const unsigned char* scales, int group) {
    std::uint16_t bits;
    std::memcpy(&bits, scales + 2 * group, 2);
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

// An E4M3 code's value.
double e4m3_value(unsigned char code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const double magnitude =
        e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return code & 0x80 ? -magnitude : magnitude;
}

// Value d of 256 values of coding c (kv_rows.h) from their codes and scales, decoded as each
// coding specifies.
double coded_value(Coding c, const unsigned char* codes, const unsigned char* scales, int d) {
    const int nibble = d % 2 ? codes[d / 2] >> 4 : codes[d / 2] & 15;
    switch (c) {
    case Coding::Exact: return e4m3_value(codes[d]) * std::ldexp(1.0, int(scales[d / 128]) - 127);
    case Coding::Int8G64: return double(std::int8_t(codes[d])) * half_at(scales, d / 64);
    case Coding::Int4G32: return double((nibble ^ 8) - 8) * half_at(scales, d / 32);
    case Coding::Int4E8: return double((nibble ^ 8) - 8) * half_at(scales, d / 64);
    case Coding::Lloyd4:
        return double(test::lloyd4_code(std::uint8_t(nibble))) * half_at(scales, d / 64);
    case Coding::Nvfp4G16: {
        static constexpr double e2m1[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        return (nibble & 8 ? -1 : 1) * e2m1[nibble & 7] * e4m3_value(scales[d / 16]);
    }
    case Coding::RootE8: {
        const test::e8_root::Code code{codes[2 * (d / 8)], codes[2 * (d / 8) + 1]};
        return double(test::e8_root::decode(code)[d % 8]) * half_at(scales, d / 64);
    }
    }
    return 0;
}

// x = H x / 16 for each 128: the keys of an rk row, which stores H k / 8.
void unrotate(std::vector<double>& x) {
    for (int b = 0; b < int(x.size()); b += 128) {
        for (int span = 1; span < 128; span *= 2) {
            for (int i = b; i < b + 128; i += 2 * span) {
                for (int j = i; j < i + span; ++j) {
                    const double u = x[j], w = x[j + span];
                    x[j] = u + w, x[j + span] = u - w;
                }
            }
        }
        for (int i = b; i < b + 128; ++i) { x[i] /= 16; }
    }
}

// The RMS of the errors over the RMS of the reference.
struct RowError {
    double num = 0, den = 0;
    void add(double got, double want) {
        num += (got - want) * (got - want);
        den += want * want;
    }
    [[nodiscard]] double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

// A target layer's coded rows (kv_rows.h): the earlier positions' rows stored by draft_cache, the
// call's by attend. Decoded on the host, each row's keys and values stay within the coding's
// bounds of the E4M3-rounded originals, its index keys are their exact E4M3 codes, and the
// attention over the decoded values matches the FP64 oracle.
template <class G>
void coded_attention(KvForm form, const char* name, int base, int n, double key_bound,
                     double value_bound) {
    constexpr int C = k::cache_width, H = G::index_heads, QW = G::query_heads * 256;
    const RowLayout layout = row_layout(form);
    const int end = base + n, rows = n < 16 ? n : 32;
    Array<int> pos(1), first(1), top(n * index_top);
    Array<unsigned> scores(std::size_t(rows) * k::index_stride(end));
    Array<float> parts(std::size_t(n) * k::attention_parts<G>);
    Array<unsigned char> cache(std::size_t(end) * layout.bytes);
    Array<B> q(n * QW), iq(n * H * 128), iw(n * H), y(n * QW), keys(std::size_t(end) * 256),
        v(std::size_t(end) * 256), ik(std::size_t(end) * 128);
    q.random(.25f);
    iq.random();
    iw.random();
    keys.random();
    v.random();
    ik.random();
    // A zero 128, magnitudes below E4M3's normal range, a zero index 128.
    for (int i = 128; n > 1 && i < 256; ++i) { keys[(base + 1) * 256 + i] = B(0.f); }
    v[3] = B(3e-5f), v[4] = B(-1e-5f), v[5] = B(-1e-7f);
    for (int i = 0; i < 128; ++i) { ik[5 * 128 + i] = B(0.f); }
    keys.upload();
    v.upload();
    ik.upload();
    first[0] = 1;
    first.upload();
    k::Attention early{};
    early.k = keys.p(), early.v = v.p(), early.idx_k = ik.p(), early.form = form;
    k::draft_cache<G>(early, k::Sequences{{cache.p()}, {first.p()}}, base, nullptr);
    pos[0] = base;
    pos.upload();
    k::Attention a{q.p(),
                   keys.p() + std::size_t(base) * 256,
                   v.p() + std::size_t(base) * 256,
                   iq.p(),
                   ik.p() + std::size_t(base) * 128,
                   iw.p(),
                   y.p(),
                   scores.p(),
                   top.p()};
    a.form = form;
    k::attend<G>(a, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
    top.load();
    y.load();
    cache.load();
    // The tensor-core kernel rounds the values it decodes, turned keys and turned query to BF16.
    const auto tier  = ninfer::ops::current_device_tier();
    const bool tiles =
        tier == ninfer::ops::DeviceTier::Ampere || tier == ninfer::ops::DeviceTier::Blackwell;
    const auto read  = [&](std::vector<double>& x) {
        if (tiles) {
            for (double& z : x) { z = double(float(B(float(z)))); }
        }
    };
    std::vector<float> cached(std::size_t(end) * C);
    RowError ek, ev;
    for (int p = 0; p < end; ++p) {
        std::vector<float> x(C);
        for (int i = 0; i < 256; ++i) { x[i] = float(keys[p * 256 + i]); }
        for (int i = 0; i < 256; ++i) { x[256 + i] = float(v[p * 256 + i]); }
        for (int i = 0; i < 128; ++i) { x[512 + i] = float(ik[p * 128 + i]); }
        const float s = fp8_power(&x[512]); // of the values before rounding, as the release's rule
        round_fp8(x.data(), C);
        unsigned char* row = &cache[std::size_t(p) * layout.bytes];
        std::vector<double> kd(256), vd(256);
        for (int d = 0; d < 256; ++d) {
            kd[d] = coded_value(key_coding(form), row, row + layout.key_scales, d);
            vd[d] = coded_value(value_coding(form), row + layout.values,
                                row + layout.value_scales, d);
        }
        std::vector<double> kr = kd, vr = vd; // as the attention reads them
        read(kr);
        read(vr);
        if (rotated(form)) { unrotate(kd), unrotate(kr); }
        float* to = &cached[std::size_t(p) * C];
        for (int d = 0; d < 256; ++d) {
            ek.add(kd[d], x[d]);
            ev.add(vd[d], x[256 + d]);
            to[d] = float(kr[d]), to[256 + d] = float(vr[d]);
        }
        std::uint32_t bits;
        std::memcpy(&bits, &s, 4);
        std::string why;
        if (row[layout.index_scale] != static_cast<unsigned char>(bits >> 23)) {
            why = "exponent " + std::to_string(row[layout.index_scale]) + " against " +
                  std::to_string(bits >> 23);
        }
        for (int i = 0; i < 128; ++i) {
            const unsigned char want = s ? e4m3(x[512 + i] / s) : 0;
            if (why.empty() && row[layout.index + i] != want) {
                why = "code " + std::to_string(i) + " " + std::to_string(row[layout.index + i]) +
                      " against " + std::to_string(want) + " for " +
                      std::to_string(float(ik[p * 128 + i]));
            }
            to[512 + i] = x[512 + i];
        }
        for (int i = layout.index_scale + 1; i < layout.bytes; ++i) {
            if (why.empty() && row[i]) { why = "pad byte " + std::to_string(i); }
        }
        expect(why.empty(), std::string(name) + " index keys of position " + std::to_string(p) +
                                ": " + why);
    }
    std::cout << name << " rows: keys " << ek.rel() << ", values " << ev.rel() << " RMS error\n";
    expect(ek.rel() < key_bound && ev.rel() < value_bound,
           std::string(name) + " rows: keys " + std::to_string(ek.rel()) + ", values " +
               std::to_string(ev.rel()));
    std::vector<float> query(iq.host.begin(), iq.host.end());
    round_fp8(query.data(), int(query.size()));
    // Each 128 of the query turns by H / 16 (unrotate) for the rk rows, which store H k / 8: it
    // attends as H / 8 of that, the query itself unless the kernel rounded it.
    std::vector<double> turned(q.host.begin(), q.host.end());
    if (rotated(form) && tiles) {
        unrotate(turned);
        read(turned);
        unrotate(turned);
        for (double& z : turned) { z *= 2; }
    }
    check_attention<G>(cached, query, turned, iw, top, y, base, n, 1e-4, .01);
}

// A token's result is the same alone, as in a decode step, and in the check of any drafts: every
// width up to piece_tokens gives the bits of the widest call, whose rows wait in the cache.
template <class G>
void same_widths(KvForm form, int base) {
    constexpr int H = G::index_heads, QW = G::query_heads * 256, most = k::piece_tokens;
    const int end = base + most;
    Array<int> pos(1), first(1), top(most * index_top);
    Array<unsigned> scores(std::size_t(most) * k::index_stride(end));
    Array<float> parts(std::size_t(most) * k::attention_parts<G>);
    Array<unsigned char> cache(std::size_t(end) * row_layout(form).bytes);
    Array<B> q(most * QW), iq(most * H * 128), iw(most * H), y(most * QW),
        keys(std::size_t(end) * 256), v(std::size_t(end) * 256), ik(std::size_t(end) * 128);
    q.random(.25f);
    iq.random();
    iw.random();
    keys.random();
    v.random();
    ik.random();
    first[0] = 1;
    first.upload();
    k::Attention early{};
    early.k = keys.p(), early.v = v.p(), early.idx_k = ik.p(), early.form = form;
    k::draft_cache<G>(early, k::Sequences{{cache.p()}, {first.p()}}, base, nullptr);
    const auto run = [&](int from, int n) {
        const std::size_t row = std::size_t(base + from);
        pos[0]                = base + from;
        pos.upload();
        k::Attention a{q.p() + std::size_t(from) * QW,
                       keys.p() + row * 256,
                       v.p() + row * 256,
                       iq.p() + std::size_t(from) * H * 128,
                       ik.p() + row * 128,
                       iw.p() + std::size_t(from) * H,
                       y.p() + std::size_t(from) * QW,
                       scores.p(),
                       top.p()};
        a.form = form;
        k::attend<G>(a, cache.p(), pos.p(), base + from + n, n, parts.p(), n, nullptr);
    };
    run(0, most);
    y.load();
    const std::vector<B> want = y.host;
    for (int width = 1; width < most; ++width) {
        for (int from = 0; from < most; from += width) { run(from, std::min(width, most - from)); }
        y.load();
        for (std::size_t i = 0; i < want.size(); ++i) {
            expect(std::memcmp(&y.host[i], &want[i], sizeof(B)) == 0,
                   std::string(G::name) + " attention: token " + std::to_string(i / QW) +
                       " of a call of " + std::to_string(width) + " differs from the call of " +
                       std::to_string(most));
        }
    }
}

// The MTP block's inputs and caches for the rows of three sequences in one call. The first pair of
// each uses the preceding target's final row, which its last row then replaces.
template <class G>
void draft() {
    constexpr int n = 6, hidden = G::hidden, count = 3, room = 8;
    const int first[count] = {0, 1, 4}, base[count] = {0, 5, 3}; // position 0 has no cell before it
    Array<B> table(n * hidden), h(n * hidden), prior(count * hidden), we(hidden), wh(hidden),
        paired(2 * n * hidden), sum(n * hidden), out(n * hidden), keys(n * 256), values(n * 256),
        index(n * 128), cache(count * room * k::cache_width);
    Array<int> ids(n), at(count);
    for (auto* x : {&table, &h, &prior, &we, &wh, &keys, &values, &index}) { x->random(); }
    ids.host = {2, 0, 1, 5, 4, 3};
    ids.upload();
    for (int s = 0; s < count; ++s) { at[s] = base[s]; }
    at.upload();
    std::fill(cache.host.begin(), cache.host.end(), B(-7.f));
    cache.upload();
    k::Sequences rows;
    rows.count = count;
    for (int s = 0; s < count; ++s) {
        rows.cache[s]    = cache.p() + s * room * k::cache_width;
        rows.position[s] = at.p() + s;
        rows.prior[s]    = prior.p() + s * hidden;
        rows.first[s]    = first[s];
    }
    k::draft_input<G>(ids.p(), table.p(), rows, h.p(), we.p(), wh.p(), paired.p(), n, nullptr);
    k::residual_norm<G>(h.p(), table.p(), table.p(), wh.p(), sum.p(), out.p(), n, nullptr);
    k::draft_prior<G>(rows, h.p(), n, nullptr);
    k::Attention a{};
    a.k = keys.p(), a.v = values.p(), a.idx_k = index.p();
    a.form     = KvForm::Bf16;
    a.round_kv = false;
    k::draft_cache<G>(a, rows, n, nullptr);
    out.load();
    sum.load();
    paired.load();
    cache.load();
    const std::vector<B> before = prior.host;
    prior.load();
    for (int t = 0; t < n; ++t) {
        const int s = rows.of(t);
        expect(s == (t < 1 ? 0 : t < 4 ? 1 : 2), "a row's sequence");
        for (int part = 0; part < 3; ++part) {
            double sq = 0;
            std::vector<double> x(hidden);
            for (int i = 0; i < hidden; ++i) {
                int j = t * hidden + i;
                x[i]  = part == 0   ? double(table[ids[t] * hidden + i])
                        : part == 1 ? double(t > first[s] ? h[j - hidden] : before[s * hidden + i])
                                    : double(h[j]) + 2 * double(table[j]);
                sq += x[i] * x[i];
                if (part == 2) { close(sum[j], rounded(x[i]), 0, "MTP residual"); }
            }
            double inv = 1 / std::sqrt(sq / hidden + 1e-5);
            for (int i = 0; i < hidden; ++i) {
                double actual = part == 2 ? double(out[t * hidden + i])
                                          : double(paired[(2 * t + part) * hidden + i]);
                close(actual, x[i] * inv * float(part == 0 ? we[i] : wh[i]), 1e-6, "MTP pair",
                      .004);
            }
        }
    }
    for (int s = 0; s < count; ++s) {
        const int end = s + 1 < count ? first[s + 1] : n;
        for (int i = 0; i < hidden; ++i) {
            close(prior[s * hidden + i], h[(end - 1) * hidden + i], 0, "MTP hidden state");
        }
        for (int p = 0; p < room; ++p) { // the cell of position p holds the pair of p and p + 1
            const int t       = p + 1 - base[s] + first[s];
            const bool stored = p + 1 >= base[s] && t < end;
            std::vector<float> want(k::cache_width, -7.f);
            if (stored) {
                for (int i = 0; i < 256; ++i) {
                    want[i]       = float(keys[t * 256 + i]);
                    want[256 + i] = float(values[t * 256 + i]);
                }
                for (int i = 0; i < 128; ++i) { want[512 + i] = float(index[t * 128 + i]); }
                round_fp8(&want[512], 128);
            }
            for (int i = 0; i < k::cache_width; ++i) {
                close(cache[(s * room + p) * k::cache_width + i], want[i], 0, "MTP cache");
            }
        }
    }
}

void pixtral() {
    constexpr int w = 6, n = 4 * w, h = 2048;
    Array<B> x(n * h), update(n * h), norm(h), normalized(n * h), merged(n * h);
    Array<B> q(n * h), kvec(n * h), gate(n * h), up(n * h);
    x.random();
    update.random();
    norm.random();
    q.random();
    kvec.random();
    gate.random();
    up.random();
    k::vision_norm(x.p(), update.p(), norm.p(), normalized.p(), n, nullptr);
    k::vision_merge(normalized.p(), merged.p(), n, w, nullptr);
    k::vision_rope(q.p(), kvec.p(), n, w, nullptr);
    k::vision_activation(gate.p(), up.p(), n * h, nullptr);
    k::vision_activation(up.p(), nullptr, n * h, nullptr);
    auto q0 = q.host, k0 = kvec.host, gate0 = gate.host, up0 = up.host;
    q.load();
    kvec.load();
    merged.load();
    gate.load();
    up.load();
    for (int t = 0; t < n; ++t) {
        double sq = 0;
        for (int c = 0; c < h; ++c) {
            int j    = t * h + c;
            double z = rounded(double(x[j]) + double(update[j]));
            sq += z * z;
        }
        for (int c = 0; c < h; ++c) {
            int j     = t * h + c;
            double z  = rounded(double(x[j]) + double(update[j]));
            int cell  = (t / w / 2) * (w / 2) + (t % w) / 2;
            int pixel = (t / w % 2) * 2 + t % 2;
            close(merged[(cell * h + c) * 4 + pixel], z * float(norm[c]) / std::sqrt(sq / h + 1e-5),
                  1e-6, "patch merge", .004);
            double f = gate0[j], g = up0[j];
            close(gate[j], f * sigmoid(f) * g, 1e-6, "SwiGLU", .004);
            close(up[j],
                  .5 * g *
                      (1 + std::tanh(std::sqrt(2 / std::acos(-1.)) * (g + .044715 * g * g * g))),
                  1e-6, "GELU", .004);
            if (c % 2) { continue; }
            int pair     = (c % 128) / 2;
            int freq     = (pair % 32) * 2 + int(pair >= 32);
            double angle = double(pair < 32 ? t / w : t % w) / std::pow(10000., freq / 64.);
            auto rotate  = [&](auto& original, auto& actual) {
                double a = original[j], b = original[j + 1];
                close(actual[j], a * std::cos(angle) - b * std::sin(angle), 1e-6, "vision cosine",
                       .004);
                close(actual[j + 1], b * std::cos(angle) + a * std::sin(angle), 1e-6, "vision sine",
                       .004);
            };
            rotate(q0, q);
            rotate(k0, kvec);
        }
    }
}

// The kernels each geometry compiles; `wide`: Nano's widest expert call too.
// A write that removes LoRA directions (kernels::Directions): the rows of a sequence with a
// nonzero scale write u' + extra for u' = u - sum_e scale(owner_e) f_e (d_e . u) d_e, u the
// update and extra the routed experts' sum, which keeps its directions; the rows of a sequence
// whose scales are all zero write what the plain write writes, bit for bit, and a read in the same
// pass reads the written streams. `owners` gives each direction's adapter.
template <class G>
void steered_write(const std::vector<int>& owners, int adapters, int n, int row_width,
                   unsigned routed = 0) {
    constexpr int hidden = G::hidden;
    const int count      = int(owners.size());
    // A generator of its own, so that the tests after this one draw what they drew without it.
    std::mt19937 own(std::uint32_t(count * 1000 + n));
    Array<B> logit(3), write(3), keep(3), norm(hidden), x(n * hidden), y(n * hidden),
        plain_out(n * hidden), steered_out(n * hidden);
    Array<float> streams(3 * hidden * n), unit(count * hidden), factor(count), scales(3 * adapters);
    Array<int> owner(count), rows((n + row_width - 1) / row_width);
    for (Array<B>* a : {&logit, &write, &keep, &norm, &x, &y}) { a->random(1.f, own); }
    streams.random(1.f, own);
    unit.random(.03f, own);
    factor.random(1.5f, own);
    for (int e = 0; e < count; ++e) { owner[e] = owners[std::size_t(e)]; }
    owner.upload();
    // Sequence 0 runs adapter 0 at 1 and the others at -0.5, sequence 1 nothing, sequence 2
    // adapter 0 at 0.5 and the others at 1.25.
    for (int a = 0; a < adapters; ++a) {
        scales[a]                = a == 0 ? 1.f : -.5f;
        scales[adapters + a]     = 0.f;
        scales[2 * adapters + a] = a == 0 ? .5f : 1.25f;
    }
    scales.upload();
    for (std::size_t r = 0; r < rows.host.size(); ++r) { rows[int(r)] = int(r % 3); }
    rows.upload();
    Array<float> plain(streams.host.size()), steered(streams.host.size());
    plain.host = steered.host = streams.host;
    plain.upload();
    steered.upload();
    Connection c{logit.p(), write.p(), keep.p(), norm.p()};
    const k::Directions d{unit.p(), factor.p(), owner.p(), count, scales.p(),
                          adapters, rows.p(),   row_width, routed};
    k::connect<G>(plain.p(), {&c, x.p(), y.p()}, {{logit.p(), norm.p(), plain_out.p()}}, n,
                  nullptr);
    k::connect<G>(steered.p(), {&c, x.p(), y.p(), &d}, {{logit.p(), norm.p(), steered_out.p()}},
                  n, nullptr);
    plain.load();
    steered.load();
    plain_out.load();
    steered_out.load();
    for (int t = 0; t < n; ++t) {
        const std::size_t row = std::size_t(t) * 3 * hidden;
        const int sequence    = rows[t / row_width];
        if (sequence == 1) {
            expect(std::memcmp(&plain.host[row], &steered.host[row], 3 * hidden * sizeof(float)) ==
                           0 &&
                       std::memcmp(&plain_out.host[std::size_t(t) * hidden],
                                   &steered_out.host[std::size_t(t) * hidden],
                                   hidden * sizeof(B)) == 0,
                   "a row whose scales are zero writes and reads what the plain write does");
            continue;
        }
        std::vector<double> coefficient(std::size_t(count), 0.0);
        for (int e = 0; e < count; ++e) {
            double dot = 0.0;
            for (int i = 0; i < hidden; ++i) {
                dot += double(unit[e * hidden + i]) *
                       (double(x[t * hidden + i]) +
                        ((routed & (1U << e)) ? double(y[t * hidden + i]) : 0.0));
            }
            coefficient[std::size_t(e)] =
                double(scales[sequence * adapters + owner[e]]) * double(factor[e]) * dot;
        }
        for (int i = 0; i < hidden; ++i) {
            double v = double(x[t * hidden + i]);
            for (int e = 0; e < count; ++e) {
                v -= coefficient[std::size_t(e)] * double(unit[e * hidden + i]);
            }
            v += double(y[t * hidden + i]);
            for (int s = 0; s < 3; ++s) {
                const double expected = streams[int(row) + s * hidden + i] *
                                            (1 - .1 * sigmoid(-float(keep[s]))) +
                                        2 * sigmoid(float(write[s])) * v;
                close(steered[int(row) + s * hidden + i], expected, 2e-5, "steered write", 2e-5);
            }
        }
    }
}

template <class G>
void geometry(bool wide_calls) {
    wide<G>(1, true);
    wide<G>(5, true);
    wide<G>(3, false);
    steered_write<G>({0, 0, 0, 1}, 2, 6, 1, 7U);      // full Nano edit plus a shared-only direction
    steered_write<G>({0, 0, 0}, 1, 5, 1);             // the rank-3 edit of one adapter
    steered_write<G>({0, 0, 0, 1, 1, 1, 1}, 2, 7, 2); // two adapters at one site
    steered_write<G>({0}, 1, 4, 4);                   // one prompt chunk's rows of one sequence
    recurrent<G>({3, 2});
    recurrent<G>({130, 5, 97});
    for (int routes : {1, 4, selected, most_selected}) {
        routing<G>(routes);
        routing_nan<G>(routes);
    }
    products<G>(1, selected);
    products<G>(6, 14);
    products<G>(190, 14);
    products<G>(6, 14, true);
    products<G>(190, 14, true);
    // Blocks four to seven binades below their group's largest, which the int8 route rounds, and
    // lower ones, which it drops.
    products<G>(190, 14, true, selected, 12);
    products<G>(wide_calls ? 2048 : 400, 40, true);
    // --experts-per-token: fewer and more experts a token than the trained ten.
    products<G>(1, 6, false, 4);
    products<G>(1, most_selected + 3, false, most_selected);
    products<G>(9, most_selected + 3, true, most_selected);
    products<G>(12, most_selected + 3, true, most_selected);
    products<G>(190, 14, true, 4);
    const std::pair<bool, bool> rows[] = {{true, true}, {false, true}, {false, false}};
    for (const auto [fp8, round_kv] : rows) {
        attention<G>(100, 2, fp8, round_kv); // pieces past the positions stay empty
        attention<G>(index_top + 500, 1, fp8, round_kv);
        attention<G>(30000, 3, fp8, round_kv);
        attention<G>(index_top - 1, 5, fp8, round_kv);
        attention<G>(index_top - 20, 41, fp8, round_kv);
        attention<G>(6000, 17, fp8, round_kv);
        attention<G>(21003, 34, fp8, round_kv);
    }
    for (const auto& [form, name, key_bound, value_bound] :
         {std::tuple{KvForm::K8v4, "k8v4", 1e-9, .12},
          std::tuple{KvForm::Nvfp4, "nvfp4", .12, .12},
          std::tuple{KvForm::Rk8v4, "rk8v4", 8e-3, .12},
          std::tuple{KvForm::Rk4v4, "rk4v4", .13, .12},
          std::tuple{KvForm::Rk4v4E8, "rk4v4-e8", .2, .12},
          std::tuple{KvForm::Rk2v4E8, "rk2v4-e8", .57, .12}}) {
        coded_attention<G>(form, name, 100, 2, key_bound, value_bound);
        coded_attention<G>(form, name, index_top + 500, 1, key_bound, value_bound);
        coded_attention<G>(form, name, index_top - 1, 5, key_bound, value_bound);
        coded_attention<G>(form, name, 6000, 17, key_bound, value_bound);
    }
    for (const KvForm form : {KvForm::Exact, KvForm::Bf16, KvForm::K8v4, KvForm::Rk4v4}) {
        same_widths<G>(form, 300);
        same_widths<G>(form, index_top + 700);
    }
    draft<G>();
    std::cout << G::name << " kernels passed\n";
}

} // namespace

std::string fp8_rows_mismatch(); // test_fp8_rows.cu

int main() {
    int devices = 0;
    auto err    = cudaGetDeviceCount(&devices);
    if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        // Input rows in registers (up to six tokens), staged whole (up to 48 KiB) and in a ring,
        // with odd and even counts of 256 columns.
        for (const auto [n, cols] :
             {std::pair{1, 3072}, std::pair{2, 12544}, std::pair{3, 768}, std::pair{6, 7168},
              std::pair{7, 3072}, std::pair{8, 256}, std::pair{8, 2816}, std::pair{7, 5632},
              std::pair{9, 3072}, std::pair{12, 3328}, std::pair{16, 1536}, std::pair{16, 7168}}) {
            for (int form : {0, 1, 2}) { projections(n, cols, form); }
        }
        decoded(1001, 3072);
        decoded(64, 12288);
        decoded8(1001, 3072);
        decoded8(64, 12288);
        q8_rows(4096 * 33);
        wide_products(1400, 3072, 9, true);
        wide_products(3001, 3072, 70, false);
        wide_products(350, 12288, 700, false);
        wide_products(1152, 588, 130, false);
        wide_products(1400, 5632, 9, true);
        if (k::fp16_products()) {
            wide_products(1400, 5632, 9, true, true);
            wide_products(1400, 3072, 9, true, true);
            wide_products(3001, 3072, 70, false, true);
            wide_products(350, 12288, 700, false, true);
            wide_products(1152, 588, 130, false, true);
            wide_products(5500, 3072, 2048, false, true);
            wide_products(700, 12288, 1500, true, true);
        }
        if (const std::string why = fp8_rows_mismatch(); !why.empty()) {
            throw std::runtime_error(why);
        }
        single_expert_scales();
        geometry<Nano>(true);
        geometry<Flash>(false);
        pixtral();
        std::cout << "Mistral 5 wide residual, GDP, MoE, DSA, MTP and Pixtral passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
