#pragma once

// The definition of TernaryNet's T3_2 and P5_1 blocks for the tests' oracles, a digit at a time in
// whole numbers: a byte b stands for the fraction b / 256, whose base-3 (or base-5) digits its
// values are.

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::test {

inline double exact_binary16(const std::uint8_t* p) {
    const unsigned bits = p[0] | unsigned(p[1]) << 8;
    const int exponent = int(bits >> 10 & 31), fraction = int(bits & 1023);
    if (exponent == 31) { throw std::runtime_error("nonfinite scale in a fixture"); }
    const double v = exponent != 0 ? std::ldexp(1024.0 + fraction, exponent - 25)
                                   : std::ldexp(double(fraction), -24);
    return (bits & 0x8000) != 0 ? -v : v;
}

// Digit `place` (0 the most significant) of the fraction b / 256 in `base`.
inline int fraction_digit(unsigned b, int base, int place) {
    unsigned f = b;
    for (int n = 0; n < place; ++n) { f = f * unsigned(base) % 256; }
    return int(f * unsigned(base) / 256);
}

// A T3_2 block of 108 bytes: four groups of 128 values, group s's scale grid[block[s]], its last
// trits in bytes 4 + 2 s and 5 + 2 s, the others in the 24 bytes from 12 + 24 s.
inline void t3_2_values(const std::uint8_t* block, const float* grid, double* y) {
    for (int s = 0; s < 4; ++s) {
        const double d         = grid[block[s]];
        const std::uint8_t* qs = block + 12 + 24 * s;
        for (int c = 0; c < 4; ++c) {
            double* q           = y + 128 * s + 32 * c;
            const unsigned x[2] = {qs[16 + 2 * c], qs[17 + 2 * c]}, h = block[4 + 2 * s + c / 2];
            for (int i = 0; i < 20; ++i) {
                q[i] = d * (fraction_digit(qs[4 * c + i % 4], 3, i / 4) - 1);
            }
            for (int i = 0; i < 8; ++i) {
                q[20 + i] = d * (fraction_digit(x[i / 4], 3, i % 4) - 1);
            }
            for (int i = 0; i < 2; ++i) {
                q[28 + i] = d * (fraction_digit(x[i], 3, 4) - 1);
                q[30 + i] = d * (fraction_digit(h, 3, 2 * (c % 2) + i) - 1);
            }
        }
    }
}

// Random scales of a T3_2 block, of the sizes a quantizer writes: [least, 10 least].
template <class Rng>
void random_t3_2_scales(std::uint8_t* block, const float* grid, float least, Rng& rng) {
    for (int s = 0; s < 4; ++s) {
        do {
            block[s] = std::uint8_t(rng());
        } while (grid[block[s]] < least || grid[block[s]] > 10 * least);
    }
}

// A P5_1 block of 40 bytes: 38 of codes, then a binary16 scale. Eight values of a slice share three
// fractions: two of seven bits (three digits each) and one of five (two digits).
inline void p5_1_values(const std::uint8_t* block, double* y) {
    const double d = exact_binary16(block + 38);
    const auto bit = [&](int at) { return unsigned(block[32 + at / 8] >> (at % 8) & 1); };
    for (int c = 0; c < 4; ++c) {
        for (int j = 0; j < 4; ++j) {
            const unsigned a = block[8 * c + j], b = block[8 * c + 4 + j];
            const int at = 12 * c + 3 * j;
            const unsigned last =
                (a & 1) + 2 * (b & 1) + 4 * bit(at) + 8 * bit(at + 1) + 16 * bit(at + 2);
            for (int n = 0; n < 3; ++n) {
                y[32 * c + 4 * n + j]      = d * (fraction_digit(a - a % 2, 5, n) - 2);
                y[32 * c + 12 + 4 * n + j] = d * (fraction_digit(b - b % 2, 5, n) - 2);
            }
            for (int n = 0; n < 2; ++n) {
                y[32 * c + 24 + 4 * n + j] = d * (fraction_digit(8 * last, 5, n) - 2);
            }
        }
    }
}

} // namespace ninfer::test
