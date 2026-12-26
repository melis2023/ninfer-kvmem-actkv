// Products over the TCQ and NF rows of Neutrino-2 and the rotation of their inputs, against FP64
// (or exact integer) oracles that decode the stored bytes on their own:
// ops/rotation/hadamard_mix.h, ops/moe_experts/tcq_rows.h, ops/linear/nf/nf_rows.h and
// ops/linear/nf/rotated_table.h at the model's shapes. A TCQ value has the oracle's bits on every
// route, for a call and for its first columns alone.
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/nf/nf_rows.h"
#include "ops/linear/nf/rotated_table.h"
#include "ops/moe_experts/tcq_rows.h"
#include "ops/op_tester.h"
#include "ops/rotation/hadamard_mix.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr float kSentinel = 12345.0F;

// ---- the stored rows ---------------------------------------------------------------------------

struct Rows {
    QType format;
    int rows = 0, k = 0;
    std::vector<std::uint8_t> codes;
    std::vector<float> scales; // binary16 values
};

Rows random_rows(std::mt19937& rng, QType format, int rows, int k) {
    Rows out{format, rows, k, {}, {}};
    out.codes.resize(std::size_t(rows) * std::size_t(code_row_bytes(format, k)));
    for (auto& byte : out.codes) { byte = std::uint8_t(rng()); }
    out.scales.resize(std::size_t(rows) * std::size_t(code_row_scales(format, k)));
    for (auto& scale : out.scales) {
        scale = std::ldexp(float(1024 + rng() % 1024), -int(12 + rng() % 5));
    }
    return out;
}

// The place of value i in a row of ops::hadamard_mix_rows.
std::size_t rotated_place(int i, int k) {
    const int chunk = i / 32 % 8, four = i / 4 % 8, first = i / 256 * 256;
    return std::size_t(first + 256 <= k ? first + 4 * (8 * four + chunk) + i % 4 : i);
}

// The byte of value i's low part in a row of ops::SplitRows::planes; its high part is four on.
std::size_t split_byte(int i, int k, bool by_lanes) {
    const int four = i / 4, span = four / 288, own = four % 288;
    const bool moves = by_lanes && (span + 1) * 288 <= k / 4;
    const int place  = moves ? span * 288 + own % 9 * 32 + own / 9 : four;
    return std::size_t(place) * 8 + std::size_t(i % 4);
}

std::vector<std::uint16_t> half_words(const std::vector<float>& values) {
    std::vector<std::uint16_t> out;
    for (const float v : values) {
        const auto bits =
            std::bit_cast<std::uint32_t>(v); // positive, normal, eleven significant bits
        out.push_back(std::uint16_t((((bits >> 23) - 112) << 10) | ((bits >> 13) & 0x3FF)));
    }
    return out;
}

std::vector<std::int8_t> random_table(std::mt19937& rng) {
    std::vector<std::int8_t> out(4096);
    for (auto& code : out) { code = std::int8_t(int(rng() % 200U) - 100); }
    out[0] = 127, out[1] = -127;
    return out;
}

// The signed codes of row `row`, bit by bit.
std::vector<int> tcq_row(const Rows& m, int row, const std::vector<std::int8_t>& table) {
    const int rate = tcq_rate(m.format), size = 144 * rate;
    const auto* bytes = m.codes.data() + std::int64_t(row) * code_row_bytes(m.format, m.k);
    std::vector<int> out;
    for (int tile = 0; tile < m.k / 576; ++tile) {
        const auto bit = [&](int i) {
            const int at = tile * size + (i % size + size) % size;
            return unsigned(bytes[at / 8] >> (7 - at % 8)) & 1U;
        };
        for (int t = 0; t < 144; ++t) {
            unsigned x = 0;
            for (int i = 16; i > 0; --i) { x = 2 * x + bit((t + 1) * rate - i); }
            x ^= x >> 8;
            x = x * 34997U % 65536U;
            x ^= x >> 7;
            x = x * 56109U % 65536U;
            x ^= x >> 9;
            for (unsigned j = 0; j < 4; ++j) {
                const int code = table[x % 1024 * 4 + (j + x / 16384) % 4];
                out.push_back((x >> (10 + j)) % 2 != 0 ? -code : code);
            }
        }
    }
    return out;
}

std::vector<double> nf_row(const Rows& m, int row) {
    static const std::vector<float> kPositive[3] = {
        {0.2450942F, 0.7560053F, 1.3439093F, 2.1519456F},
        {0.128395F, 0.3880483F, 0.6567591F, 0.9423405F, 1.2562312F, 1.6180464F, 2.0690172F,
         2.7325895F},
        {0.0659805F, 0.1983227F, 0.3318240F, 0.4673115F, 0.6057003F, 0.7480425F, 0.8955948F,
         1.0499164F, 1.2130193F, 1.3876137F, 1.5775354F, 1.7885486F, 2.0300245F, 2.3189867F,
         2.6922829F, 3.2617583F}};
    const int bits = nf_bits(m.format), half = 1 << (bits - 1);
    const auto& positive = kPositive[bits - 3];
    const auto* bytes    = m.codes.data() + std::int64_t(row) * code_row_bytes(m.format, m.k);
    std::vector<double> out;
    for (int j = 0; j < m.k; ++j) {
        int code = 0;
        for (int b = 0; b < bits; ++b) {
            const int at = j * bits + b;
            code |= int((bytes[at / 8] >> (at % 8)) & 1U) << b;
        }
        const double value = code >= half ? double(positive[std::size_t(code - half)])
                                          : -double(positive[std::size_t(half - 1 - code)]);
        out.push_back(value *
                      double(m.scales[std::size_t(row) * std::size_t(m.k / nf_group(m.format)) +
                                      std::size_t(j / nf_group(m.format))]));
    }
    return out;
}

struct DeviceRows {
    DeviceBuffer codes, scales;

    explicit DeviceRows(const Rows& m)
        : codes(to_device(m.codes)), scales(to_device(half_words(m.scales))) {}
};

// ---- the rotation ------------------------------------------------------------------------------

struct Basis {
    ops::HadamardMix device;
    std::vector<float> signs;
    DeviceBuffer d_signs;

    // x' = R x, or R^T x, from the definitions.
    [[nodiscard]] std::vector<double> rotate(const std::vector<double>& x, bool back) const {
        const int n = device.blocks, b = device.k / n;
        std::vector<double> in = x, h(x.size()), out(x.size());
        const auto mix         = [&](const std::vector<double>& from, std::vector<double>& to) {
            for (int i = 0; i < n; ++i) {
                for (int c = 0; c < b; ++c) {
                    double sum = 0;
                    for (int j = 0; j < n; ++j) {
                        sum += double(device.mix[std::size_t(back ? j * n + i : i * n + j)]) *
                               from[std::size_t(j * b + c)];
                    }
                    to[std::size_t(i * b + c)] = sum;
                }
            }
        };
        const auto hadamard = [&](const std::vector<double>& from, std::vector<double>& to) {
            for (int j = 0; j < n; ++j) {
                for (int r = 0; r < b; ++r) {
                    double sum = 0;
                    for (int c = 0; c < b; ++c) {
                        const double v = from[std::size_t(j * b + c)];
                        sum += std::popcount(unsigned(r & c)) % 2 != 0 ? -v : v;
                    }
                    to[std::size_t(j * b + r)] = sum / std::sqrt(double(b));
                }
            }
        };
        if (back) {
            mix(in, h);
            hadamard(h, out);
            for (std::size_t i = 0; i < out.size(); ++i) { out[i] *= signs[i]; }
        } else {
            for (std::size_t i = 0; i < in.size(); ++i) { in[i] *= signs[i]; }
            hadamard(in, h);
            mix(h, out);
        }
        return out;
    }
};

Basis make_basis(std::mt19937& rng, int k, int blocks) {
    Basis out;
    out.device.k      = k;
    out.device.blocks = blocks;
    for (int i = 0; i < k; ++i) { out.signs.push_back(rng() % 2 != 0 ? 1.0F : -1.0F); }
    out.d_signs      = to_device(out.signs);
    out.device.signs = static_cast<const float*>(out.d_signs.p);
    // Gram-Schmidt over random rows.
    std::normal_distribution<double> normal;
    std::vector<std::vector<double>> q;
    while (int(q.size()) < blocks) {
        std::vector<double> row(static_cast<std::size_t>(blocks));
        for (auto& v : row) { v = normal(rng); }
        for (const auto& other : q) {
            const double dot = std::inner_product(row.begin(), row.end(), other.begin(), 0.0);
            for (std::size_t i = 0; i < row.size(); ++i) { row[i] -= dot * other[i]; }
        }
        const double size = std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.0));
        for (auto& v : row) { v /= size; }
        q.push_back(row);
    }
    for (int i = 0; i < blocks * blocks; ++i) {
        out.device.mix[std::size_t(i)] = float(q[std::size_t(i / blocks)][std::size_t(i % blocks)]);
    }
    return out;
}

std::vector<float> random_inputs(std::mt19937& rng, int columns, int k) {
    std::normal_distribution<float> normal;
    std::vector<float> x;
    for (int t = 0; t < columns; ++t) {
        const float size = std::exp2(float(int(rng() % 9U)) - 4.0F);
        for (int i = 0; i < k; ++i) { x.push_back(normal(rng) * size); }
        x[x.size() - 1 - rng() % std::size_t(k)] *= 20.0F;
    }
    return x;
}

struct Error {
    double error = 0, size = 0;

    void add(double got, double want) {
        error += (got - want) * (got - want);
        size += want * want;
    }

    [[nodiscard]] double relative() const { return std::sqrt(error / size); }
};

int expect(const std::string& name, const Error& e, double most) {
    std::cout << name << ": relative error " << e.relative() << '\n';
    if (e.relative() <= most) { return 0; }
    std::cerr << name << ": relative error " << e.relative() << " above " << most << '\n';
    return 1;
}

std::vector<double> column(const std::vector<float>& x, int t, int k) {
    return {x.begin() + std::ptrdiff_t(t) * k, x.begin() + std::ptrdiff_t(t + 1) * k};
}

int rotation_case(std::mt19937& rng, int k, int blocks, bool by_lanes) {
    const std::string name = "rotation of " + std::to_string(blocks) + " x " +
                             std::to_string(k / blocks) + (by_lanes ? ", by lanes" : "");
    const Basis basis      = make_basis(rng, k, blocks);
    constexpr int kInputs  = 5;
    const auto x           = random_inputs(rng, kInputs, k);
    const DeviceBuffer d_x = to_device(x), out(x.size() * sizeof(float));
    ops::hadamard_mix_rows(static_cast<const float*>(d_x.p), kInputs, basis.device,
                           static_cast<float*>(out.p), nullptr);
    GuardedDeviceBuffer area(ops::split_rows_bytes(kInputs, k));
    const ops::SplitRows split = ops::split_rows_at(area.data(), kInputs, k, by_lanes);
    ops::hadamard_mix_split(static_cast<const float*>(d_x.p), kInputs, basis.device, split,
                            nullptr);
    cuda_synchronize();
    int failures      = area.verify_guards(name);
    const auto got    = from_device<float>(out.p, x.size());
    const auto planes = from_device<std::int8_t>(split.planes, 2 * x.size());
    const auto scales = from_device<float>(split.scales, kInputs);
    Error rotated;
    double worst = 0;
    int largest  = 0;
    for (int t = 0; t < kInputs; ++t) {
        const auto want = basis.rotate(column(x, t, k), false);
        for (int i = 0; i < k; ++i) {
            const std::size_t at = std::size_t(t) * std::size_t(k) + rotated_place(i, k);
            rotated.add(got[at], want[std::size_t(i)]);
            const std::size_t low =
                std::size_t(t) * std::size_t(k) * 2 + split_byte(i, k, by_lanes);
            const int q = 128 * planes[low + 4] + planes[low];
            largest     = std::max(largest, std::abs(q));
            worst = std::max(worst,
                             std::fabs(q - want[std::size_t(i)] / double(scales[std::size_t(t)])));
        }
    }
    failures += expect(name, rotated, 4e-7);
    if (!(worst < 0.52) || largest != 16256) {
        std::cerr << name << ": a split value is " << worst << " steps off, the largest " << largest
                  << '\n';
        ++failures;
    }
    // BF16 rows give what the same values give in FP32.
    std::vector<std::uint16_t> words;
    std::vector<float> values;
    for (const float v : x) {
        words.push_back(std::uint16_t(std::bit_cast<std::uint32_t>(v) >> 16));
        values.push_back(std::bit_cast<float>(std::uint32_t(words.back()) << 16));
    }
    const DeviceBuffer d_words = to_device(words), d_values = to_device(values), other(out.bytes),
                       other_area(ops::split_rows_bytes(kInputs, k));
    const ops::SplitRows other_split = ops::split_rows_at(other_area.p, kInputs, k, by_lanes);
    const auto* bf16                 = static_cast<const __nv_bfloat16*>(d_words.p);
    const auto* plain                = static_cast<const float*>(d_values.p);
    ops::hadamard_mix_rows(bf16, kInputs, basis.device, static_cast<float*>(out.p), nullptr);
    ops::hadamard_mix_rows(plain, kInputs, basis.device, static_cast<float*>(other.p), nullptr);
    ops::hadamard_mix_split(bf16, kInputs, basis.device, split, nullptr);
    ops::hadamard_mix_split(plain, kInputs, basis.device, other_split, nullptr);
    cuda_synchronize();
    if (from_device<float>(out.p, x.size()) != from_device<float>(other.p, x.size()) ||
        from_device<std::int8_t>(split.planes, 2 * x.size()) !=
            from_device<std::int8_t>(other_split.planes, 2 * x.size()) ||
        from_device<float>(split.scales, kInputs) !=
            from_device<float>(other_split.scales, kInputs)) {
        std::cerr << name << ": BF16 rows differ from the same FP32 rows\n";
        ++failures;
    }
    return failures;
}

// ---- the products ------------------------------------------------------------------------------

struct ExpertCase {
    std::string name;
    std::vector<int> rates; // expert e has rates[e mod n] bits a step
    int rows = 0, k = 0, blocks = 0, experts = 0, tokens = 0, top_k = 8, x_div = 1;
};

QType tcq_format(int rate) { return QType(int(QType::TCQ1_ROW_FP16) + rate - 4); }

int expert_case(std::mt19937& rng, const ExpertCase& c) {
    const int pairs = c.tokens * c.top_k, inputs = c.x_div == 1 ? pairs : c.tokens;
    const Basis basis = make_basis(rng, c.k, c.blocks);
    std::vector<std::int32_t> ids;
    std::vector<int> order(static_cast<std::size_t>(c.experts));
    for (int t = 0; t < c.tokens; ++t) {
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        ids.insert(ids.end(), order.begin(), order.begin() + c.top_k);
    }
    for (std::size_t p = 5; p < ids.size(); p += 11) { ids[p] = -1; } // another device's pairs
    const auto table = random_table(rng);
    std::vector<Rows> experts;
    std::vector<DeviceRows> stored;
    std::vector<const void*> codes, scales;
    std::vector<QType> formats;
    for (int e = 0; e < c.experts; ++e) {
        formats.push_back(tcq_format(c.rates[std::size_t(e) % c.rates.size()]));
        experts.push_back(random_rows(rng, formats.back(), c.rows, c.k));
        stored.emplace_back(experts.back());
        codes.push_back(stored.back().codes.p);
        scales.push_back(stored.back().scales.p);
    }
    const auto x           = random_inputs(rng, inputs, c.k);
    const DeviceBuffer d_x = to_device(x), d_ids = to_device(ids), d_table = to_device(table);
    const DeviceBuffer d_codes = to_device(codes), d_scales = to_device(scales);
    const ops::TcqExpertRates rates(formats);
    const ops::TcqExpertBank bank{static_cast<const void* const*>(d_codes.p),
                                  static_cast<const void* const*>(d_scales.p), &rates, d_table.p};
    std::vector<std::int8_t> planes;
    std::vector<float> x_scales;
    const auto product = [&](int tokens, const std::string& schedule, bool by_lanes) {
        const int n = tokens * c.top_k, columns = c.x_div == 1 ? n : tokens;
        DeviceBuffer area(ops::split_rows_bytes(columns, c.k));
        const ops::SplitRows split = ops::split_rows_at(area.p, columns, c.k, by_lanes);
        ops::hadamard_mix_split(static_cast<const float*>(d_x.p), columns, basis.device, split,
                                nullptr);
        const ops::DeviceRouteForce force("moe_tcq_rows", schedule);
        DeviceBuffer space(ops::gguf::moe_routing_bytes(c.experts, n));
        const auto routing = ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(d_ids.p),
                                                        n, c.experts, space.p, nullptr);
        const DeviceBuffer out =
            to_device(std::vector<float>(std::size_t(n) * std::size_t(c.rows), kSentinel));
        ops::tcq_expert_rows(bank, c.rows, c.k, routing, std::min(n, c.experts), n, split, c.x_div,
                             static_cast<float*>(out.p), nullptr);
        cuda_synchronize();
        planes =
            from_device<std::int8_t>(split.planes, std::size_t(columns) * std::size_t(c.k) * 2);
        x_scales = from_device<float>(split.scales, std::size_t(columns));
        return from_device<float>(out.p, std::size_t(n) * std::size_t(c.rows));
    };
    int failures   = 0;
    const auto got = product(c.tokens, "simt", true);
    for (int p = 0; p < pairs; p += 1 + pairs / 24) {
        const std::int32_t e = ids[std::size_t(p)];
        const float* row     = got.data() + std::size_t(p) * std::size_t(c.rows);
        for (int r = 0; r < c.rows; r += e < 0 ? 1 : 1 + int(rng() % 200U)) {
            float want = kSentinel;
            if (e >= 0) {
                const Rows& m    = experts[std::size_t(e)];
                const auto w     = tcq_row(m, r, table);
                const auto* from = planes.data() + std::size_t(p / c.x_div) * std::size_t(c.k) * 2;
                std::int64_t sum = 0;
                for (int j = 0; j < c.k; ++j) {
                    const auto at = split_byte(j, c.k, true);
                    sum += std::int64_t(w[std::size_t(j)]) * (128 * from[at + 4] + from[at]);
                }
                want = float(sum) * (x_scales[std::size_t(p / c.x_div)] * (1.0F / 36.0F)) *
                       m.scales[std::size_t(r)];
            }
            if (row[r] != want) {
                std::cerr << c.name << ": pair " << p << " row " << r << " is " << row[r]
                          << ", not " << want << '\n';
                if (++failures > 8) { return failures; }
            }
        }
    }
    const auto same = [&](const std::vector<float>& other, const std::string& what) {
        if (std::memcmp(other.data(), got.data(), other.size() * sizeof(float)) == 0) { return; }
        const auto at = std::ranges::mismatch(other, got);
        const auto i  = std::size_t(at.in1 - other.begin());
        std::cerr << c.name << ": " << what << " differs, first in pair " << i / std::size_t(c.rows)
                  << " row " << i % std::size_t(c.rows) << ": " << *at.in1 << ", not " << *at.in2
                  << '\n';
        ++failures;
    };
    const int part = std::max(1, c.tokens / 3);
    same(product(part, "simt", true), "a call of the first tokens");
    same(product(c.tokens, "simt", false), "a call over inputs in order");
    bool cores = false;
    {
        const ops::DeviceRouteForce force("moe_tcq_rows", "mma");
        cores = ops::tcq_rows_route(1) == ops::TcqRowsRoute::Mma;
    }
    if (cores) {
        same(product(c.tokens, "mma", false), "the route mma");
        same(product(part, "mma", false), "the route mma of the first tokens");
    }
    std::cout << c.name << ": " << (cores ? "two routes" : "one route") << ", " << failures
              << " failures\n";
    return failures;
}

int matrix_case(std::mt19937& rng, QType format, int columns) {
    constexpr int kRows = 300, kK = 2304;
    const std::string name = "one matrix over " + std::to_string(columns) + " columns";
    const Basis basis      = make_basis(rng, kK, 9);
    const Rows m           = random_rows(rng, format, kRows, kK);
    const DeviceRows stored(m);
    const auto table = random_table(rng);
    const auto x     = random_inputs(rng, columns, kK);
    std::vector<std::int32_t> places(kRows);
    std::iota(places.begin(), places.end(), 7);
    std::shuffle(places.begin(), places.end(), rng);
    const DeviceBuffer d_x = to_device(x), d_table = to_device(table), d_places = to_device(places);
    DeviceBuffer area(ops::split_rows_bytes(columns, kK));
    constexpr int kStride = kRows + 20;
    int failures          = 0;
    std::vector<float> first;
    for (const std::string route : {"simt", "mma"}) {
        const ops::DeviceRouteForce force("moe_tcq_rows", route);
        const ops::SplitRows split = ops::tcq_input_at(area.p, columns, kK, columns);
        ops::hadamard_mix_split(static_cast<const float*>(d_x.p), columns, basis.device, split,
                                nullptr);
        const DeviceBuffer out =
            to_device(std::vector<float>(std::size_t(columns) * kStride, kSentinel));
        ops::tcq_rows({stored.codes.p, stored.scales.p, d_table.p, format, kRows, kK}, split,
                      columns, static_cast<float*>(out.p), kStride,
                      static_cast<const std::int32_t*>(d_places.p), nullptr);
        cuda_synchronize();
        const auto got = from_device<float>(out.p, std::size_t(columns) * kStride);
        if (first.empty()) {
            first = got;
            Error error;
            for (int t = 0; t < columns; t += 1 + columns / 6) {
                const auto in = basis.rotate(column(x, t, kK), false);
                for (int r = 0; r < kRows; r += 7) {
                    const auto w     = tcq_row(m, r, table);
                    const double sum = std::inner_product(w.begin(), w.end(), in.begin(), 0.0);
                    error.add(got[std::size_t(t) * kStride + std::size_t(places[std::size_t(r)])],
                              sum / 36.0 * double(m.scales[std::size_t(r)]));
                }
                for (int i = 0; i < 7; ++i) {
                    failures += got[std::size_t(t) * kStride + std::size_t(i)] != kSentinel;
                }
            }
            failures += expect(name, error, 5e-4);
        } else if (std::memcmp(got.data(), first.data(), got.size() * sizeof(float)) != 0) {
            std::cerr << name << ": the route " << route << " differs\n";
            ++failures;
        }
    }
    return failures;
}

int nf_case(std::mt19937& rng, int k, int blocks, int columns) {
    const std::string name =
        "NF rows of " + std::to_string(k) + " values, " + std::to_string(columns) + " columns";
    const Basis basis      = make_basis(rng, k, blocks);
    constexpr int kRank    = 32;
    const auto x           = random_inputs(rng, columns, k);
    const DeviceBuffer d_x = to_device(x), rotated(x.size() * sizeof(float));
    ops::hadamard_mix_rows(static_cast<const float*>(d_x.p), columns, basis.device,
                           static_cast<float*>(rotated.p), nullptr);
    std::normal_distribution<float> normal;
    std::vector<Rows> matrices;
    std::vector<std::vector<float>> lefts;
    std::vector<DeviceRows> stored;
    std::vector<DeviceBuffer> outs, d_lefts;
    std::vector<ops::NfProduct> products;
    std::vector<float> y(std::size_t(columns) * kRank);
    for (auto& v : y) { v = normal(rng); }
    const DeviceBuffer d_y               = to_device(y);
    const std::pair<QType, int> shapes[] = {{QType::NF4_G128_FP16, 200},
                                            {QType::NF5_G64_FP16, 129},
                                            {QType::NF3_G128_FP16, 70},
                                            {QType::NF4_G128_FP16, 33},
                                            {QType::NF5_G64_FP16, 64}};
    for (const auto& [format, rows] : shapes) {
        matrices.push_back(random_rows(rng, format, rows, k));
        stored.emplace_back(matrices.back());
        outs.push_back(
            to_device(std::vector<float>(std::size_t(columns) * std::size_t(rows + 3), kSentinel)));
        ops::NfProduct p;
        p.matrix     = {stored.back().codes.p, stored.back().scales.p, format, rows, k};
        p.x          = static_cast<const float*>(rotated.p);
        p.out        = static_cast<float*>(outs.back().p);
        p.out_stride = rows + 3;
        lefts.emplace_back();
        if (rows == 200 || rows == 64) {
            for (int i = 0; i < rows * kRank; ++i) { lefts.back().push_back(normal(rng) * 4.0F); }
            d_lefts.push_back(to_device(lefts.back()));
            p.left = static_cast<const float*>(d_lefts.back().p);
            p.y    = static_cast<const float*>(d_y.p);
            p.rank = kRank;
        }
        products.push_back(p);
    }
    ops::nf_rows(products, columns, nullptr);
    cuda_synchronize();
    int failures = 0;
    for (std::size_t i = 0; i < matrices.size(); ++i) {
        const Rows& m = matrices[i];
        const auto got =
            from_device<float>(outs[i].p, std::size_t(columns) * std::size_t(m.rows + 3));
        Error product, plain;
        DeviceBuffer expanded(std::size_t(m.rows) * std::size_t(k) * 2);
        ops::nf_expand(products[i].matrix, basis.device, static_cast<__nv_bfloat16*>(expanded.p),
                       nullptr);
        cuda_synchronize();
        const auto words =
            from_device<std::uint16_t>(expanded.p, std::size_t(m.rows) * std::size_t(k));
        for (int r = 0; r < m.rows; r += r + 5 < m.rows ? 5 : 1) {
            const auto w = nf_row(m, r);
            for (int t = 0; t < columns; ++t) {
                const auto in = basis.rotate(column(x, t, k), false);
                double sum    = std::inner_product(w.begin(), w.end(), in.begin(), 0.0);
                for (int j = 0; j < products[i].rank; ++j) {
                    sum += double(lefts[i][std::size_t(r * kRank + j)]) *
                           double(y[std::size_t(t * kRank + j)]);
                }
                product.add(got[std::size_t(t) * std::size_t(m.rows + 3) + std::size_t(r)], sum);
                if (r > 40) { break; } // a column is enough for the later rows
            }
            const auto want = basis.rotate(w, true);
            for (int j = 0; j < k; ++j) {
                plain.add(std::bit_cast<float>(
                              std::uint32_t(words[std::size_t(r) * std::size_t(k) + std::size_t(j)])
                              << 16),
                          want[std::size_t(j)]);
            }
        }
        for (int t = 0; t < columns; ++t) {
            for (int j = 0; j < 3; ++j) {
                failures +=
                    got[std::size_t(t) * std::size_t(m.rows + 3) + std::size_t(m.rows + j)] !=
                    kSentinel;
            }
        }
        const std::string which = name + ", " + std::to_string(nf_bits(m.format)) + " bits";
        failures += expect(which, product, 2e-6);
        failures += expect(which + ", expanded", plain, 2.5e-3);
    }
    return failures;
}

// A token table of four parts in a random order of tokens.
int table_case(std::mt19937& rng) {
    constexpr int kK = 2304, kPlain = 5, kGap = 11;
    const Basis basis  = make_basis(rng, kK, 9);
    const auto table   = random_table(rng);
    const Rows parts[] = {random_rows(rng, QType::NF4_G128_FP16, 40, kK),
                          random_rows(rng, QType::NF3_G128_FP16, 30, kK),
                          random_rows(rng, QType::TCQ1_75_ROW_FP16, 60, kK)};
    std::vector<std::uint16_t> plain(std::size_t(kPlain) * kK);
    for (auto& word : plain) {
        word = std::uint16_t(0x3E00U + rng() % 0x200U + (rng() % 2U << 15));
    }
    std::vector<DeviceRows> stored;
    for (const Rows& part : parts) { stored.emplace_back(part); }
    std::vector<std::int32_t> rows(40 + 30 + 60 + kPlain);
    std::iota(rows.begin(), rows.end(), 0);
    std::shuffle(rows.begin(), rows.end(), rng);
    std::vector<std::int32_t> ids(rows.size() + 9);
    for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = std::int32_t(i * 7 % rows.size()); }
    const DeviceBuffer d_table = to_device(table), d_plain = to_device(plain),
                       d_rows = to_device(rows), d_ids = to_device(ids);
    ops::RotatedTable t;
    t.basis         = basis.device;
    t.trellis_codes = d_table.p;
    t.rows          = static_cast<const std::int32_t*>(d_rows.p);
    for (std::size_t i = 0; i < 3; ++i) {
        t.parts[t.count++] = {stored[i].codes.p, stored[i].scales.p, parts[i].format,
                              parts[i].rows};
    }
    t.parts[t.count++]     = {d_plain.p, nullptr, QType::BF16, kPlain};
    const DeviceBuffer out = to_device(std::vector<float>(ids.size() * (kK + kGap), kSentinel));
    ops::rotated_table_rows(t, static_cast<const std::int32_t*>(d_ids.p), int(ids.size()),
                            static_cast<float*>(out.p), kK + kGap, nullptr);
    cuda_synchronize();
    const auto got = from_device<float>(out.p, ids.size() * (kK + kGap));
    int failures   = 0;
    Error error;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        int row = rows[std::size_t(ids[i])];
        std::vector<double> want;
        for (const Rows& part : parts) {
            if (!want.empty() || row >= part.rows) {
                row -= want.empty() ? part.rows : 0;
                continue;
            }
            if (is_nf(part.format)) {
                want = nf_row(part, row);
            } else {
                for (const int code : tcq_row(part, row, table)) {
                    want.push_back(code / 36.0 * double(part.scales[std::size_t(row)]));
                }
            }
            want = basis.rotate(want, true);
        }
        const float* line = got.data() + i * (kK + kGap);
        for (int j = 0; j < kK; ++j) {
            if (want.empty()) {
                failures += line[j] !=
                            std::bit_cast<float>(
                                std::uint32_t(plain[std::size_t(row) * kK + std::size_t(j)]) << 16);
            } else {
                error.add(line[j], want[std::size_t(j)]);
            }
        }
        for (int j = kK; j < kK + kGap; ++j) { failures += line[j] != kSentinel; }
    }
    if (failures != 0) { std::cerr << "token table: " << failures << " values differ\n"; }
    return failures + expect("token table", error, 1e-6);
}

int low_rank_case(std::mt19937& rng, int rows, int rank, int columns) {
    std::normal_distribution<float> normal;
    std::vector<float> left(std::size_t(rows) * std::size_t(rank)),
        y(std::size_t(columns) * std::size_t(rank)),
        base(std::size_t(columns) * std::size_t(rows + 1));
    for (auto* values : {&left, &y, &base}) {
        for (auto& v : *values) { v = normal(rng); }
    }
    const DeviceBuffer d_left = to_device(left), d_y = to_device(y), out = to_device(base);
    ops::add_low_rank(static_cast<const float*>(d_left.p), static_cast<const float*>(d_y.p), rows,
                      rank, columns, static_cast<float*>(out.p), rows + 1, nullptr);
    cuda_synchronize();
    const auto got = from_device<float>(out.p, base.size());
    Error error;
    int failures = 0;
    for (int t = 0; t < columns; ++t) {
        for (int r = 0; r <= rows; ++r) {
            const std::size_t at = std::size_t(t) * std::size_t(rows + 1) + std::size_t(r);
            double want          = base[at];
            if (r == rows) {
                failures += got[at] != base[at];
                continue;
            }
            for (int i = 0; i < rank; ++i) {
                want +=
                    double(left[std::size_t(r * rank + i)]) * double(y[std::size_t(t * rank + i)]);
            }
            error.add(got[at], want);
        }
    }
    return failures + expect("low-rank term of " + std::to_string(rows) + " rows", error, 1e-6);
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        std::mt19937 rng(20261226);
        int failures = 0;
        for (const auto& [k, blocks] : {std::pair{2304, 9}, {1152, 9}, {3072, 3}}) {
            failures += rotation_case(rng, k, blocks, false) + rotation_case(rng, k, blocks, true);
        }
        const std::vector<int> mixed = {4, 5, 6, 7, 8};
        const ExpertCase cases[]     = {
            {"gate_up of mixed widths, 1 token", mixed, 2304, 2304, 9, 16, 1, 8, 8},
            {"down of mixed widths, 1 token", mixed, 2304, 1152, 9, 16, 1, 8, 1},
            {"gate_up of 1 bit, 5 tokens", {4}, 300, 2304, 9, 12, 5, 8, 8},
            {"down of 1.25 bits, 5 tokens", {5}, 300, 1152, 9, 12, 5, 8, 1},
            {"gate_up of 1.5 bits, 19 tokens", {6}, 300, 2304, 9, 12, 19, 8, 8},
            {"down of 1.75 bits, 19 tokens", {7}, 300, 1152, 9, 12, 19, 8, 1},
            {"gate_up of mixed widths, 150 tokens", mixed, 384, 2304, 9, 12, 150, 8, 8},
            {"down of mixed widths, 150 tokens", mixed, 384, 1152, 9, 12, 150, 8, 1},
        };
        for (const auto& c : cases) { failures += expert_case(rng, c); }
        failures += matrix_case(rng, QType::TCQ2_ROW_FP16, 1);
        failures += matrix_case(rng, QType::TCQ1_75_ROW_FP16, 70);
        for (const int columns : {1, 2, 7, 16}) { failures += nf_case(rng, 2304, 9, columns); }
        failures += nf_case(rng, 3072, 3, 3);
        failures += table_case(rng);
        failures += low_rank_case(rng, 3072, 32, 70);
        failures += low_rank_case(rng, 100, 64, 3);
        if (failures) { std::cerr << failures << " code row check(s) failed\n"; }
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
