// STQ (Sushi Trellis Quant) weight tiles: constants and the window decoder, usable from host and
// CUDA code. The codebooks, the bit order and the slot order are those of
// https://github.com/beamivalice/sushi.
//
// The width of a weight is a multiple of 1/8 bit from 1 to 8 bits. Its name is the number of bits,
// 1 to 8, or the number of bits per 16 weights, an even number from 16 to 128: 40 is 2.5 bits, and
// both 3 and 48 are 3 bits.
//
// A 16x16 tile is a circular stream of 16 * rate bits, stored as little-endian 32-bit words that
// are read from their most significant bit. Step t of the stream reads the 16-bit window that ends
// after bit end(t). PAIR1 (from 1.5 to less than 3 bits) decodes a window to two weights, SPEC1
// (the other widths) to one.
#pragma once

#if defined(__CUDACC_RTC__)  // NVRTC has no standard headers
namespace std {
using uint8_t = unsigned char;
using uint32_t = unsigned int;
using int64_t = long long;
using uint64_t = unsigned long long;
using size_t = decltype(sizeof(0));
}  // namespace std
#else
#include <cstdint>
#endif

#if defined(__CUDACC__)
#define ORBITQUANT_STQ_HD __host__ __device__
#else
#define ORBITQUANT_STQ_HD
#endif

namespace orbitquant::stq {

inline constexpr int kTile = 16;
inline constexpr int kTileValues = kTile * kTile;

struct Format {
  int bits;               // the width: its shorter name
  int window_bits;        // trellis states are 2^window_bits windows
  int values_per_window;  // weights one window decodes to

  // Bits per 16 weights.
  ORBITQUANT_STQ_HD constexpr int rate() const { return bits <= 8 ? 16 * bits : bits; }
  ORBITQUANT_STQ_HD constexpr int steps() const { return kTileValues / values_per_window; }
  ORBITQUANT_STQ_HD constexpr int end(int step) const {
    return (step + 1) * rate() * values_per_window / 16;
  }
  // Bits that a step adds to the stream. They differ by one between steps if the bits per window
  // are no whole number: at 1.75 bits even steps add 3 and odd ones 4.
  ORBITQUANT_STQ_HD constexpr int fresh_bits(int step = 0) const {
    return end(step) - end(step - 1);
  }
  ORBITQUANT_STQ_HD constexpr int tile_words() const { return rate() / 2; }
  ORBITQUANT_STQ_HD constexpr int tile_bytes() const { return rate() * 2; }
};

ORBITQUANT_STQ_HD constexpr bool supported(int bits) {
  return (bits >= 1 && bits <= 8) || (bits >= 16 && bits <= 128 && bits % 2 == 0);
}

// The shorter name of the width with `rate` bits per 16 weights: 48 is 3.
ORBITQUANT_STQ_HD constexpr int width_of_rate(int rate) {
  return rate % 16 == 0 ? rate / 16 : rate;
}

ORBITQUANT_STQ_HD constexpr Format format(int bits) {
  const int rate = bits <= 8 ? 16 * bits : bits;
  return rate >= 24 && rate < 48 ? Format{width_of_rate(rate), 16, 2}
                                 : Format{width_of_rate(rate), 15, 1};
}

// The widths with code of their own: 2 to 5 bits, and 1.5, 1.75 and 2.5 bits.
ORBITQUANT_STQ_HD constexpr bool has_own_code(int bits) {
  const int width = format(bits).bits;
  return (width >= 2 && width <= 5) || width == 24 || width == 28 || width == 40;
}

// Order of the tiles of a matrix. Output-major [out / 16][in / 16] is what OrbitQuant packages
// hold; input-major [in / 16][out / 16] is what sushi and NInfer read.
enum class TileOrder { kOutputMajor, kInputMajor };

// Floating point types of the tensors that the CUDA kernels read and write.
enum class ValueType : int { kFloat32, kBfloat16, kFloat16 };

ORBITQUANT_STQ_HD constexpr int value_bytes(ValueType type) {
  return type == ValueType::kFloat32 ? 4 : 2;
}

// Column (output) and row (input) inside a tile of a stream slot.
ORBITQUANT_STQ_HD constexpr int slot_output(int slot) {
  return slot / 32 + 8 * ((slot % 8) / 4);
}
ORBITQUANT_STQ_HD constexpr int slot_input(int slot) {
  return 2 * ((slot / 8) % 4) + (slot & 1) + 8 * ((slot >> 1) & 1);
}

// The stream slot of a weight: the inverse of slot_output and slot_input.
ORBITQUANT_STQ_HD constexpr int weight_slot(int output, int input) {
  return 32 * (output % 8) + 8 * ((input % 8) / 2) + 4 * (output / 8) + 2 * (input / 8) +
         (input & 1);
}

// The window of step `step` of a tile stored at `words`.
ORBITQUANT_STQ_HD inline std::uint32_t read_window(const std::uint32_t* words, Format f, int step) {
  const int total = 32 * f.tile_words();
  const int start = (f.end(step) - 16 + total) % total;
  const int first = start >> 5, offset = start & 31;
  const int second = first + 1 == f.tile_words() ? 0 : first + 1;
  const std::uint64_t pair = (std::uint64_t(words[first]) << 32) | words[second];
  return std::uint32_t(pair >> (48 - offset)) & ((1u << f.window_bits) - 1u);
}

// The codebook of a format: which bits of the hash `window * multiplier` hold the two binary16
// numbers whose sum is the weight. The second value of a PAIR1 window takes them from the hash
// rotated left by `turn` bits; SPEC1 has the same mask twice and no turn. The rows are those of
// sushi's tables pair1-w16-v1 (from 1.5 to less than 3 bits) and spec1-w15 (the other widths).
struct Codebook {
  std::uint32_t multiplier;
  std::uint32_t masks[2];
  int turn;
};

// A row of the table of widths. The scales are described in stq.h.
struct Width {
  Codebook codebook;
  double unit_scale;
  float int8_factor;
};

ORBITQUANT_STQ_HD constexpr Width width_constants(int bits) {
  // One row for each even number of bits per 16 weights.
  constexpr Width kWidths[] = {
      {{0x84D1CF89u, {0x8FE08947u, 0x8FE08947u}, 0}, 0.895, 48.53125f},  // 1 bits
      {{0x84C1CF49u, {0x8FE48A47u, 0x8FE48A47u}, 0}, 0.905, 46.21875f},
      {{0x84D1CFE9u, {0x8FE08A47u, 0x8FE08A47u}, 0}, 0.93, 46.28125f},
      {{0x84D1CFC9u, {0x8FF08B67u, 0x8FF08B67u}, 0}, 0.93, 43.78125f},
      {{0x58F41BF3u, {0x8ED78C13u, 0x8EEE8C03u}, 3}, 0.985, 46.545f},
      {{0x58F41BF3u, {0x8ED78C13u, 0x8EEE8C03u}, 3}, 0.985, 46.59375f},
      {{0x7AA2BE15u, {0x8ED78C13u, 0x8ECE8C03u}, 3}, 1.0, 46.545f},
      {{0x7B229E11u, {0x8ED78C13u, 0x8ECE8C03u}, 3}, 1.01, 46.71875f},
      {{0x3B22BE15u, {0x8ED78C13u, 0x8ECE8C03u}, 3}, 1.0325839, 46.545f},  // 2 bits
      {{0x46C63E17u, {0x8F9A8E6Eu, 0x8E258FFEu}, 19}, 0.895, 36.0625f},
      {{0x46C63E17u, {0x8F9A8E6Eu, 0x8E258FFEu}, 19}, 0.89, 36.0625f},
      {{0x46C63E17u, {0x8E6E8F9Au, 0x8E258FFEu}, 19}, 0.89, 36.0625f},
      {{0x46C63E17u, {0x8F9A8E6Eu, 0x8E258FFEu}, 19}, 0.925, 32.0f},
      {{0xF75D60FFu, {0x8E6E8F9Au, 0x8E258FFEu}, 19}, 0.91, 36.0625f},
      {{0xF75D60FFu, {0x8E6E8F9Au, 0x8E258FFEu}, 19}, 0.915, 36.0625f},
      {{0xF75D60FFu, {0x8E6E8F9Au, 0x8E258FFEu}, 19}, 0.925, 36.0625f},
      {{0x84181FB5u, {0x8FE08F80u, 0x8FE08F80u}, 0}, 0.867, 32.0f},  // 3 bits
      {{0x84081F75u, {0x8FFA8F72u, 0x8FFA8F72u}, 0}, 0.875, 33.0625f},
      {{0x84081F75u, {0x8FD68FD0u, 0x8FD68FD0u}, 0}, 0.865, 32.5625f},
      {{0x84241F27u, {0x8FFC8FC0u, 0x8FFC8FC0u}, 0}, 0.87, 32.40625f},
      {{0x84081F73u, {0x8FE08F80u, 0x8FE08F80u}, 0}, 0.885, 33.15625f},
      {{0x84081F75u, {0x8FBE8FF0u, 0x8FBE8FF0u}, 0}, 0.89, 32.5f},
      {{0x3FED4CEFu, {0x8FE08FE0u, 0x8FE08FE0u}, 0}, 0.89, 32.375f},
      {{0x3FED4CEFu, {0x8FC18FF2u, 0x8FC18FF2u}, 0}, 0.885, 32.5f},
      {{0x3FED4CEFu, {0x8FF08FF0u, 0x8FF08FF0u}, 0}, 0.8897471, 32.0f},  // 4 bits
      {{0x3FED4CEFu, {0x8FE28FF0u, 0x8FE28FF0u}, 0}, 0.895, 32.25f},
      {{0x3FED4CEFu, {0x8FE08FE0u, 0x8FE08FE0u}, 0}, 0.915, 32.375f},
      {{0x80081B7Bu, {0x8FF08FC8u, 0x8FF08FC8u}, 0}, 0.91, 32.4375f},
      {{0x80081B7Bu, {0x8FF48FC0u, 0x8FF48FC0u}, 0}, 0.935, 32.46875f},
      {{0x400036CBu, {0x8F448FFFu, 0x8F448FFFu}, 0}, 0.995, 33.46875f},
      {{0x400036CBu, {0x8FE48FFFu, 0x8FE48FFFu}, 0}, 1.0, 32.28125f},
      {{0x400036CBu, {0x8F448FF9u, 0x8F448FF9u}, 0}, 1.025, 33.46875f},
      {{0x8000387Bu, {0x8FE08FF7u, 0x8FE08FF7u}, 0}, 1.02, 32.0f},  // 5 bits
      {{0x8000387Bu, {0x8FC08FEEu, 0x8FC08FEEu}, 0}, 0.98, 32.5f},
      {{0x80003779u, {0x8FE88FFEu, 0x8FE88FFEu}, 0}, 0.985, 32.09375f},
      {{0x80003779u, {0x8FC88FFCu, 0x8FC88FFCu}, 0}, 0.995, 32.375f},
      {{0x80003779u, {0x8FCA8FFCu, 0x8FCA8FFCu}, 0}, 1.03, 32.375f},
      {{0x80003779u, {0x8FCC8FFEu, 0x8FCC8FFEu}, 0}, 1.0, 32.375f},
      {{0x80003879u, {0x8FFC8FEFu, 0x8FFC8FEFu}, 0}, 1.005, 32.28125f},
      {{0x50003851u, {0x8FF98FFFu, 0x8FF98FFFu}, 0}, 1.005, 32.125f},
      {{0xD0003751u, {0x8FF98FFFu, 0x8FF98FFFu}, 0}, 1.005, 32.0f},  // 6 bits
      {{0x50003851u, {0x8FF98FF6u, 0x8FF98FF6u}, 0}, 1.045, 32.125f},
      {{0xD0003931u, {0x8FF98FFFu, 0x8FF98FFFu}, 0}, 1.025, 32.25f},
      {{0xD0003931u, {0x8FF98FFAu, 0x8FF98FFAu}, 0}, 1.045, 32.28125f},
      {{0xD0003931u, {0x8FF48FFAu, 0x8FF48FFAu}, 0}, 1.025, 32.34375f},
      {{0x300031B1u, {0x8FFB8FFCu, 0x8FFB8FFCu}, 0}, 1.045, 32.0625f},
      {{0x300031B1u, {0x8FFA8FFEu, 0x8FFA8FFEu}, 0}, 1.045, 32.09375f},
      {{0x300031B1u, {0x8FFB8FFCu, 0x8FFB8FFCu}, 0}, 1.105, 32.0625f},
      {{0xC00031F1u, {0x8FFE8FFAu, 0x8FFE8FFAu}, 0}, 1.045, 31.96875f},  // 7 bits
      {{0x400031F1u, {0x8FFE8FFEu, 0x8FFE8FFEu}, 0}, 1.045, 31.9375f},
      {{0x400031F1u, {0x8FFE8FFEu, 0x8FFE8FFEu}, 0}, 1.065, 31.9375f},
      {{0x40003931u, {0x8FFC8FFCu, 0x8FFC8FFCu}, 0}, 1.085, 32.28125f},
      {{0x40003931u, {0x8FFC8FFCu, 0x8FFC8FFCu}, 0}, 1.045, 32.28125f},
      {{0x40003931u, {0x8FF88FFEu, 0x8FF88FFEu}, 0}, 1.085, 32.25f},
      {{0x40003931u, {0x8FF88FFCu, 0x8FF88FFCu}, 0}, 1.065, 32.28125f},
      {{0x80003811u, {0x8FFC8FFCu, 0x8FFC8FFCu}, 0}, 1.105, 32.1875f},
      {{0x80003811u, {0x8FFC8FFCu, 0x8FFC8FFCu}, 0}, 1.085, 32.1875f},  // 8 bits
  };
  return kWidths[format(bits).rate() / 2 - 8];
}

ORBITQUANT_STQ_HD constexpr Codebook codebook_constants(int bits) {
  return width_constants(bits).codebook;
}

// Whether binary16 holds the sum of every window of a width. A decoder of the other widths has to
// round the sum before it scales it.
ORBITQUANT_STQ_HD constexpr bool exact_sums(int bits) {
  const int width = format(bits).bits;
  return width == 3 || width == 4;
}

// A binary16 number below 2^-11, the range the codebook masks leave, in units of 2^-24.
ORBITQUANT_STQ_HD constexpr int half_units(std::uint32_t half) {
  const int exponent = int((half >> 10) & 31u), mantissa = int(half & 1023u);
  const int magnitude = exponent == 0 ? mantissa : (mantissa | 1024) << (exponent - 1);
  return (half & 0x8000u) != 0 ? -magnitude : magnitude;
}

// The binary16 sum of the two halves of `product` (nearest, ties to even), times 4096.
ORBITQUANT_STQ_HD inline float half_sum(std::uint32_t product) {
#if defined(__CUDA_ARCH__)
  // The binary32 sum is exact; the conversion to binary16 rounds it.
  float low, high;
  unsigned short sum;
  asm("cvt.f32.f16 %0, %1;" : "=f"(low) : "h"(static_cast<unsigned short>(product & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(high) : "h"(static_cast<unsigned short>(product >> 16)));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sum) : "f"(low + high));
  asm("cvt.f32.f16 %0, %1;" : "=f"(low) : "h"(sum));
  return low * 4096.0f;
#else
  const int sum = half_units(product & 0xFFFFu) + half_units(product >> 16);
  int magnitude = sum < 0 ? -sum : sum;
  int shift = 0;
  while ((magnitude >> shift) >= 2048) ++shift;  // binary16 keeps 11 significant bits
  if (shift > 0) {
    const int rest = magnitude & ((1 << shift) - 1), half = 1 << (shift - 1);
    int kept = magnitude >> shift;
    if (rest > half || (rest == half && (kept & 1) != 0)) ++kept;
    magnitude = kept << shift;
  }
  return float(sum < 0 ? -magnitude : magnitude) * (1.0f / 4096.0f);
#endif
}

// The weights of a window, in codebook units: value `index` (0, or 0 and 1 for PAIR1).
ORBITQUANT_STQ_HD inline float decode_window(const Codebook& c, std::uint32_t window, int index) {
  const std::uint32_t hash = window * c.multiplier;
  return index == 0 ? half_sum(hash & c.masks[0])
                    : half_sum(((hash << c.turn) | (hash >> (32 - c.turn))) & c.masks[1]);
}
ORBITQUANT_STQ_HD inline float decode_window(Format f, std::uint32_t window, int index) {
  return decode_window(codebook_constants(f.bits), window, index);
}

}  // namespace orbitquant::stq
