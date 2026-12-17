#pragma once

// Host decoder of the sealed KV formats (--kv-dtype sk4v4, sk4v2, sk2v2), written from
// docs/maintainer/sealed-kv.md rather than from the device code: a test's independent oracle. Rows
// come out as the cache stores them, rotated by the normalized Sylvester transform. `runs` marks
// the value pages of sparse attention, whose runs of four rows lie together.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ninfer::test::sealed {

inline constexpr int kRows = 64;

inline double bf16(const std::uint8_t* bytes, int index) {
    std::uint16_t half;
    std::memcpy(&half, bytes + 2 * index, 2);
    const std::uint32_t word = static_cast<std::uint32_t>(half) << 16;
    float value;
    std::memcpy(&value, &word, 4);
    return value;
}

// The normalized Sylvester transform, its own inverse.
inline void rotate(double* row, int dim) {
    for (int span = 1; span < dim; span *= 2) {
        for (int i = 0; i < dim; ++i) {
            if ((i & span) != 0) { continue; }
            const double a = row[i], b = row[i + span];
            row[i]        = a + b;
            row[i + span] = a - b;
        }
    }
    const double norm = 1.0 / std::sqrt(static_cast<double>(dim));
    for (int i = 0; i < dim; ++i) { row[i] *= norm; }
}

// The place of row t among the 64 scales of a page.
inline int scale_index(int t) {
    const int block = t / 16, quad = t / 4 % 4, pair = t / 2 % 2;
    return 16 * quad + 4 * block + 2 * pair + t % 2;
}

// ---- Edge pages: 64 rows of biased INT8 and a BF16 scale a row ---------------------------------

inline int edge_byte(bool values, int dim, int t, int d, bool runs = false) {
    const int block = t / 16, quad = t / 4 % 4, low = t % 4;
    if (values && runs) {
        return 4 * dim * (t / 4) + 128 * (d / 32) + 16 * (d % 8) + 4 * (d / 8 % 4) + low;
    }
    if (values) { return 512 * (d / 8) + 16 * (4 * (d % 8) + quad) + 4 * block + low; }
    const int tile = 2 * block + low / 2, column = 2 * quad + low % 2, step = d / 32;
    return 8 * dim * tile + 512 * (step / 2) + 16 * (4 * column + d / 4 % 4) + 8 * (step % 2) +
           4 * (d / 16 % 2) + d % 4;
}

inline double edge_scale(const std::uint8_t* page, int dim, int t) {
    return bf16(page + kRows * dim, scale_index(t));
}

inline int edge_code(const std::uint8_t* page, bool values, int dim, int t, int d,
                     bool runs = false) {
    return static_cast<int>(page[edge_byte(values, dim, t, d, runs)]) - 128;
}

// [64][dim]
inline std::vector<double> decode_edge_page(const std::uint8_t* page, bool values, int dim,
                                            bool runs = false) {
    std::vector<double> rows(static_cast<std::size_t>(kRows) * dim);
    for (int t = 0; t < kRows; ++t) {
        for (int d = 0; d < dim; ++d) {
            rows[static_cast<std::size_t>(t) * dim + d] =
                edge_code(page, values, dim, t, d, runs) * edge_scale(page, dim, t);
        }
    }
    return rows;
}

// ---- Sealed pages ------------------------------------------------------------------------------

inline constexpr double kStep4 = 0.04978549, kStep2 = 0.03357681;

// What symbol x stands for after symbol p, in units of the row's scale: one value of a four-bit
// code, value e of two of a two-bit code.
inline int symbol_value(int bits, int x, int p, int e) {
    static constexpr int a[2][8] = {{-38, 16, 8, -1, 3, 39, -15, -6},
                                    {-9, 4, 17, -23, -3, 24, 10, -16}};
    static constexpr int b[4][8] = {{30, -7, -3, -8, -20, 34, -6, -19},
                                    {-35, -2, -13, 30, 14, -19, 1, -41},
                                    {4, -29, 49, 16, -1, 26, 41, -17},
                                    {-13, -32, -7, 15, -32, 19, 13, -24}};
    const auto bit               = [](int word, int i) { return (word >> i) & 1; };
    if (bits == 4) {
        const int first  = 4 * bit(x, 3) + 2 * (bit(x, 2) ^ bit(p, 3)) + (bit(x, 1) ^ bit(p, 2));
        const int second = 4 * bit(x, 1) + 2 * (bit(x, 0) ^ bit(p, 1)) + bit(p, 0);
        // The second table's index is (2x mod 8 with bit 0 clear) xor (p mod 4).
        return a[0][first] + a[1][second];
    }
    if (e == 0) {
        const int first  = 4 * bit(x, 3) + (bit(x, 1) ^ bit(p, 1));
        const int second = 4 * bit(p, 2) + 2 * bit(x, 3) + (bit(x, 2) ^ bit(p, 0));
        return b[0][first] + b[1][second];
    }
    const int first  = 2 * (bit(x, 1) ^ bit(p, 3)) + (bit(x, 0) ^ bit(p, 2));
    const int second = 4 * (bit(x, 3) ^ bit(p, 1)) + 2 * bit(p, 0);
    return b[2][first] + b[3][second];
}

struct Layout {
    int dim, bits;
    bool runs = false;

    [[nodiscard]] int codes() const { return kRows * dim * bits / 8; }

    [[nodiscard]] int means_at() const { return codes(); }

    [[nodiscard]] int row_scales_at() const { return codes() + 2 * dim; }

    [[nodiscard]] int mean_scales_at() const { return row_scales_at() + 128; }

    [[nodiscard]] int bytes() const { return (mean_scales_at() + 8 + 63) / 64 * 64; }
};

inline int mean_nibble(const std::uint8_t* page, bool values, Layout layout, int block, int d) {
    if (values && layout.runs) {
        const int byte = layout.dim / 2 * block + layout.dim / 16 * (d % 8) + d / 16;
        return (page[layout.means_at() + byte] >> (4 * (d / 8 % 2))) & 15;
    }
    const int word = values ? d % 8 * (layout.dim / 16) + d / 16
                            : (4 * block + d / 4 % 4) * (layout.dim / 32) + d / 32;
    const int at   = values ? 2 * block + d / 8 % 2 : 2 * (d % 4) + d / 16 % 2;
    return (page[layout.means_at() + 4 * word + at / 2] >> (4 * (at % 2))) & 15;
}

inline double mean_of(const std::uint8_t* page, bool values, Layout layout, int block, int d) {
    return (mean_nibble(page, values, layout, block, d) - 8) *
           bf16(page + layout.mean_scales_at(), block);
}

// A chain in its order: the symbols, and the row and dimension of each of its 64 values.
struct Chain {
    std::vector<int> symbols;
    int row[64];
    int dimension[64];
};

// Every chain of a page; `visit(const Chain&)`.
template <class Visit>
void for_each_chain(const std::uint8_t* page, bool values, Layout layout, Visit&& visit) {
    const int words = layout.bits == 4 ? 8 : 4, pair = layout.bits == 4 ? 1 : 2;
    const int blocks = values ? 4 : 1, groups = values ? layout.dim / 128 : layout.dim / 32;
    for (int group = 0; group < groups; ++group) {
        for (int lane = 0; lane < 32; ++lane) {
            for (int block = 0; block < blocks; ++block) {
                Chain chain;
                for (int nibble = 0; nibble < 8; ++nibble) {
                    for (int step = 0; step < words; ++step) {
                        const int w = group * words + step;
                        int at      = values ? 512 * w + 16 * lane + 4 * block
                                             : 512 * (w / 4) + 16 * lane + 4 * (w % 4);
                        if (values && layout.runs) {
                            // A run's words, a chain's last one first.
                            const int place = group * words + (step + 1) % words;
                            at = layout.codes() / 16 * (4 * block + lane % 4) + 128 * (place / 4) +
                                 16 * (lane / 4) + 4 * (place % 4);
                        }
                        std::uint32_t word;
                        std::memcpy(&word, page + at, 4);
                        chain.symbols.push_back(static_cast<int>(word >> (4 * nibble)) & 15);
                        for (int e = 0; e < pair; ++e) {
                            const int i = static_cast<int>(chain.symbols.size() - 1) * pair + e;
                            // The fragment word this value's byte lies in, and the byte.
                            const int part = layout.bits == 4 ? 2 * w + nibble / 4
                                                              : 4 * w + 2 * (nibble / 4) + e;
                            const int byte = nibble % 4;
                            if (values) {
                                chain.row[i]       = 16 * block + 4 * (lane % 4) + byte;
                                chain.dimension[i] = 8 * part + lane / 4;
                            } else {
                                const int steps = layout.dim / 32, k = part / 2;
                                const int tile = k / steps, column = lane / 4;
                                chain.row[i] = 16 * (tile / 2) + 4 * (column / 2) + 2 * (tile % 2) +
                                               column % 2;
                                chain.dimension[i] =
                                    32 * (k % steps) + 16 * (part % 2) + 4 * (lane % 4) + byte;
                            }
                        }
                    }
                }
                visit(chain);
            }
        }
    }
}

// [64][dim]
inline std::vector<double> decode_sealed_page(const std::uint8_t* page, bool values,
                                              Layout layout) {
    const int pair = layout.bits == 4 ? 1 : 2;
    std::vector<double> rows(static_cast<std::size_t>(kRows) * layout.dim, NAN);
    for_each_chain(page, values, layout, [&](const Chain& chain) {
        const std::size_t count = chain.symbols.size();
        for (std::size_t s = 0; s < count; ++s) {
            const int before = chain.symbols[(s + count - 1) % count];
            for (int e = 0; e < pair; ++e) {
                const int i = static_cast<int>(s) * pair + e, t = chain.row[i],
                          d = chain.dimension[i];
                rows[static_cast<std::size_t>(t) * layout.dim + d] =
                    symbol_value(layout.bits, chain.symbols[s], before, e) *
                        bf16(page + layout.row_scales_at(), scale_index(t)) +
                    mean_of(page, values, layout, t / 16, d);
            }
        }
    });
    return rows;
}

} // namespace ninfer::test::sealed
