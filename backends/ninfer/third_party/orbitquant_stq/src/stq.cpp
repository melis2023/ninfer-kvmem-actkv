#include "orbitquant/stq.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "parallel.h"

#if defined(__x86_64__) || defined(_M_X64)
#define ORBITQUANT_STQ_X86
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#if defined(_MSC_VER)
#define ORBITQUANT_STQ_RESTRICT __restrict
#else
#define ORBITQUANT_STQ_RESTRICT __restrict__
#endif

namespace orbitquant::stq {
namespace {

// Weights on each side of the closing point that pick the window a tile starts and ends with.
constexpr int kClosingValues = 64;

void check(std::int64_t outputs, std::int64_t inputs, int bits) {
  if (!supported(bits)) {
    throw std::invalid_argument(
        "STQ widths are 1 to 8 bits, or an even number of bits per 16 weights from 16 to 128");
  }
  if (outputs <= 0 || inputs <= 0 || outputs % kTile != 0 || inputs % kTile != 0) {
    throw std::invalid_argument("STQ dimensions must be positive multiples of 16");
  }
}

constexpr int kMostWords = format(8).tile_words();
constexpr int kWidths = kMostWords - format(1).tile_words() + 1;

// Tables of the widths, one after the other from 16 to 128 bits per 16 weights. A table is built at
// the first use. Threads that meet there build it twice and one keeps its own: a lock would hang
// the child of a fork().
template <class Table>
class Tables {
 public:
  template <class Build>
  const Table& get(int bits, const Build& build) {
    std::atomic<const Table*>& own = tables_[format(bits).tile_words() - format(1).tile_words()];
    const Table* table = own.load(std::memory_order_acquire);
    if (table == nullptr) {
      auto built = std::make_unique<const Table>(build(format(bits)));
      if (own.compare_exchange_strong(table, built.get(), std::memory_order_acq_rel)) {
        table = built.release();
      }
    }
    return *table;
  }

 private:
  std::atomic<const Table*> tables_[kWidths] = {};
};

// The widths with code of their own.
constexpr int kOwn[] = {2, 3, 4, 5, 24, 28, 40};

std::size_t row_of(int bits) {
  std::size_t row = 0;
  while (kOwn[row] != bits) ++row;
  return row;
}

std::int64_t tile_index(std::int64_t output, std::int64_t input, std::int64_t outputs,
                        std::int64_t inputs, TileOrder order) {
  return order == TileOrder::kOutputMajor ? output * (inputs / kTile) + input
                                          : input * (outputs / kTile) + output;
}

#if defined(ORBITQUANT_STQ_X86)
bool has_avx2() {
  static const bool available = [] {
#if defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuid(registers, 1);
    // The processor has AVX and the system keeps its registers.
    constexpr int kAvx = 1 << 27 | 1 << 28;
    if ((registers[2] & kAvx) != kAvx || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") != 0;
#endif
  }();
  return available;
}
#endif

// Prefixes that the search handles together.
constexpr int kRun = 16;

// The codebook in unit variance, in the order in which the search reads it at an even or an odd
// step: for each run of prefixes and each branch, kRun numbers per value of a window. Read in the
// order of the windows, the table would miss the first-level cache all the time.
const std::vector<float>& search_values(int bits, int odd) {
  static const auto build = [](int width, int parity) {
    const Format f = format(width);
    const int next = f.fresh_bits(parity + 1);
    const int branches = 1 << next, prefixes = 1 << (f.window_bits - next);
    const auto& values = codebook(width);
    const float scale = float(unit_scale(width));
    std::vector<float> ordered;
    ordered.reserve(values.size());
    for (int first = 0; first < prefixes; first += kRun) {
      for (int branch = 0; branch < branches; ++branch) {
        for (int v = 0; v < f.values_per_window; ++v) {
          for (int prefix = first; prefix < first + kRun; ++prefix) {
            const int window = branch * prefixes + prefix;
            ordered.push_back(values[std::size_t(window * f.values_per_window + v)] * scale);
          }
        }
      }
    }
    return ordered;
  };
  static const std::vector<std::vector<float>> tables = [] {
    std::vector<std::vector<float>> all;
    for (const int width : kOwn) all.push_back(build(width, 0));
    all.push_back(build(28, 1));  // the only width whose steps differ
    return all;
  }();
  return bits == 28 && odd != 0 ? tables.back() : tables[row_of(bits)];
}

// Costs that a step can hand on: one per prefix, the bits of a window without those it adds.
constexpr int max_prefixes(Format f) { return 1 << (f.window_bits - f.fresh_bits(0)); }

// The codebook in unit variance, in the order of the windows: the values of a window, each in a
// table of its own, and the sum of their squares.
struct AnyValues {
  std::vector<float> values[2], squares;
};

const AnyValues& any_values(int bits) {
  static Tables<AnyValues> tables;
  return tables.get(bits, [](Format f) {
    AnyValues table;
    const auto& values = codebook(f.bits);
    const float scale = float(unit_scale(f.bits));
    table.squares.resize(std::size_t(1) << f.window_bits);
    for (int v = 0; v < f.values_per_window; ++v) {
      table.values[v].resize(table.squares.size());
      for (std::size_t w = 0; w < table.squares.size(); ++w) {
        const float value = values[w * std::size_t(f.values_per_window) + std::size_t(v)] * scale;
        table.values[v][w] = value;
        table.squares[w] += value * value;
      }
    }
    return table;
  });
}

struct Workspace {
  std::vector<float> cost, next;
  std::vector<std::uint8_t> choices;
};

namespace baseline {
#define ORBITQUANT_STQ_TARGET
#include "stq_simd.h"
#undef ORBITQUANT_STQ_TARGET
}  // namespace baseline

#if defined(ORBITQUANT_STQ_X86)
namespace avx2 {
#define ORBITQUANT_STQ_AVX2
#if defined(_MSC_VER) && !defined(__clang__)
#define ORBITQUANT_STQ_TARGET  // MSVC takes the intrinsics in any function.
#else
#define ORBITQUANT_STQ_TARGET __attribute__((target("avx2")))
#endif
#include "stq_simd.h"
#undef ORBITQUANT_STQ_TARGET
#undef ORBITQUANT_STQ_AVX2
}  // namespace avx2
#endif

}  // namespace

std::size_t packed_bytes(std::int64_t outputs, std::int64_t inputs, int bits) {
  check(outputs, inputs, bits);
  return std::size_t(outputs / kTile) * std::size_t(inputs / kTile) * format(bits).tile_bytes();
}

double unit_scale(int bits) {
  check(kTile, kTile, bits);
  return width_constants(bits).unit_scale;
}

float int8_factor(int bits) {
  check(kTile, kTile, bits);
  return width_constants(bits).int8_factor;
}

double int8_scale(int bits) { return unit_scale(bits) / double(int8_factor(bits)); }

const std::vector<float>& codebook(int bits) {
  check(kTile, kTile, bits);
  static Tables<std::vector<float>> books;
  return books.get(bits, [](Format f) {
    const Codebook c = codebook_constants(f.bits);
    std::vector<float> values((std::size_t(1) << f.window_bits) * f.values_per_window);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = decode_window(c, std::uint32_t(i / f.values_per_window),
                                int(i % f.values_per_window));
    }
    return values;
  });
}

// Everything that is computed once is ready when the library is loaded: a fork() during a first use
// would leave the child waiting for ever.
[[maybe_unused]] static const bool loaded = [] {
  search_values(2, 0);
#if defined(ORBITQUANT_STQ_X86)
  has_avx2();
#endif
  return true;
}();

void encode(const float* weight, std::int64_t stride, std::int64_t outputs, std::int64_t inputs,
            int bits, TileOrder order, std::uint8_t* packed, const ParallelFor& parallel) {
  check(outputs, inputs, bits);
  bits = format(bits).bits;
  const std::int64_t columns = inputs / kTile;
  run(parallel, outputs / kTile * columns, [&](std::int64_t tile) {
    const std::int64_t output = tile / columns, input = tile % columns;
    float targets[kTileValues];
    for (int slot = 0; slot < kTileValues; ++slot) {
      targets[slot] = weight[(output * kTile + slot_output(slot)) * stride + input * kTile +
                             slot_input(slot)];
    }
    std::uint8_t* target = packed + tile_index(output, input, outputs, inputs, order) *
                                        format(bits).tile_bytes();
#if defined(ORBITQUANT_STQ_X86)
    if (has_avx2()) return avx2::encode(targets, bits, target);
#endif
    baseline::encode(targets, bits, target);
  });
}

void decode_tile(const std::uint8_t* tile, int bits, std::int16_t* values, std::int64_t stride) {
  check(kTile, kTile, bits);
  bits = format(bits).bits;
#if defined(ORBITQUANT_STQ_X86)
  if (has_avx2()) return avx2::decode(tile, bits, values, stride);
#endif
  baseline::decode(tile, bits, values, stride);
}

void decode(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
            TileOrder order, float* weight, std::int64_t stride, const ParallelFor& parallel) {
  check(outputs, inputs, bits);
  const float scale = float(unit_scale(bits));
  const std::int64_t tile_bytes = format(bits).tile_bytes();
  run(parallel, outputs / kTile, [&](std::int64_t output) {
    // A block of columns goes through a local buffer: with 4096 columns the 16 rows of a tile
    // compete for the same cache lines.
    constexpr int kBlock = 256;
    alignas(64) std::int16_t values[kTile * kBlock];
    for (std::int64_t first = 0; first < inputs; first += kBlock) {
      const std::int64_t width = std::min<std::int64_t>(kBlock, inputs - first);
      for (std::int64_t i = 0; i < width; i += kTile) {
        decode_tile(packed + tile_index(output, (first + i) / kTile, outputs, inputs, order) *
                                 tile_bytes,
                    bits, values + i, kBlock);
      }
      for (int row = 0; row < kTile; ++row) {
        const std::int16_t* ORBITQUANT_STQ_RESTRICT from = values + row * kBlock;
        float* ORBITQUANT_STQ_RESTRICT to = weight + (output * kTile + row) * stride + first;
        for (std::int64_t i = 0; i < width; ++i) to[i] = float(from[i]) * (1.0f / 4096.0f) * scale;
      }
    }
  });
}

void reorder(const std::uint8_t* source, std::int64_t outputs, std::int64_t inputs, int bits,
             TileOrder source_order, std::uint8_t* target) {
  check(outputs, inputs, bits);
  const TileOrder target_order = source_order == TileOrder::kOutputMajor
                                     ? TileOrder::kInputMajor
                                     : TileOrder::kOutputMajor;
  const std::size_t bytes = std::size_t(format(bits).tile_bytes());
  for (std::int64_t output = 0; output < outputs / kTile; ++output) {
    for (std::int64_t input = 0; input < inputs / kTile; ++input) {
      std::memcpy(target + tile_index(output, input, outputs, inputs, target_order) * bytes,
                  source + tile_index(output, input, outputs, inputs, source_order) * bytes, bytes);
    }
  }
}

}  // namespace orbitquant::stq
