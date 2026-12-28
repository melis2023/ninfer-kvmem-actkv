// Device functions that decode an STQ tile in registers and multiply it by INT8 activations. A
// tile holds its weights in the order in which a tensor core reads a 16x16 operand, so a kernel
// stores no dense weight. The file defines no kernel: any number of .cu files of a program can
// include it, and NVRTC compiles it too.
#pragma once

#include "orbitquant/stq_format.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
#error "STQ tiles need compute capability 6.0: set CMAKE_CUDA_ARCHITECTURES to 60 or newer"
#endif

namespace orbitquant::stq::cuda {

// 1024 * int8_factor as binary16, for factors from 16 to less than 64: 47648 for 46.545, 32768 for
// 32.
__host__ __device__ constexpr unsigned short code_factor(int bits) {
  const float value = 1024.0f * width_constants(bits).int8_factor;
  return value < 32768.0f
             ? static_cast<unsigned short>(0x7400 + int((value - 16384.0f) / 16.0f + 0.5f))
             : static_cast<unsigned short>(0x7800 + int((value - 32768.0f) / 32.0f + 0.5f));
}

// round(4096 * int8_factor * (binary16 sum of the halves of a hash)) as the low byte of the result:
// 384 + n / 4 has the integer n in the low bits of its mantissa. With these binary16 factors the
// codes are those of decode_window for every window. The FP16 units pick the halves of a register
// themselves, so this is faster than the packed instructions, which need the halves of two hashes
// rearranged first.
__device__ __forceinline__ unsigned short code_of(std::uint32_t hash, unsigned short factor) {
  constexpr unsigned short kRound = 0x5E00;  // 384
  unsigned short low, high, value;
  asm("mov.b32 {%0, %1}, %2;" : "=h"(low), "=h"(high) : "r"(hash));
  asm("add.rn.f16 %0, %1, %2;" : "=h"(value) : "h"(low), "h"(high));
  asm("fma.rn.f16 %0, %1, %2, %3;" : "=h"(value) : "h"(value), "h"(factor), "h"(kRound));
  return value;
}
template <int kBits>
__device__ __forceinline__ unsigned short code_of(std::uint32_t hash) {
  constexpr unsigned short kFactor = code_factor(kBits);
  return code_of(hash, kFactor);
}

// The codes of two hashes, as the low bytes of the halves of the result.
template <int kBits>
__device__ __forceinline__ std::uint32_t two_codes(std::uint32_t first, std::uint32_t second) {
  std::uint32_t value;
  asm("mov.b32 %0, {%1, %2};"
      : "=r"(value)
      : "h"(code_of<kBits>(first)), "h"(code_of<kBits>(second)));
  return value;
}

// GPUs of compute capability 6.1 run FP16 instructions at 1/64 of the rate of FP32. Those of 6.0
// run them at twice the rate of FP32 and take the same way as newer GPUs.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
inline constexpr bool kPascalCode = true;
#else
inline constexpr bool kPascalCode = false;
#endif

// code_of(hash & mask) as the low byte of the result, without FP16 instructions. The bits of a
// binary16 number below 2, moved to their places in a binary32 number, make that number times
// 2^-112.
template <bool kRoundSum>
__device__ __forceinline__ std::uint32_t code_of_fp32(std::uint32_t hash, std::uint32_t low_bits,
                                                      std::uint32_t high_bits, float factor) {
  // The shifts repeat the sign in the three highest bits of the exponent.
  const float low = __uint_as_float(std::uint32_t(std::int32_t(hash << 16) >> 3) & low_bits);
  const float high = __uint_as_float(std::uint32_t(std::int32_t(hash) >> 3) & high_bits);
  float sum = __fadd_rn(low, high);
  if constexpr (kRoundSum) {
    // Rounds the sum to the 11 bits of a binary16 number.
    const float wide = __fmul_rn(sum, 8193.0f);
    sum = __fsub_rn(wide, __fsub_rn(wide, sum));
  }
  return __float_as_uint(__fmaf_rn(sum, factor, 0x1.8p21f));
}
template <int kBits>
__device__ __forceinline__ std::uint32_t code_of_fp32(std::uint32_t hash, std::uint32_t mask) {
  constexpr float kFactor = (code_factor(kBits) == 0x7800 ? 32768.0f : 47648.0f) * 0x1p112f;
  return code_of_fp32<!exact_sums(kBits)>(hash, 0x80000000u | (mask & 0x7FFFu) << 13,
                                          0x80000000u | (mask >> 16 & 0x7FFFu) << 13, kFactor);
}

__device__ __forceinline__ std::uint32_t insert_byte(std::uint32_t into, std::uint32_t byte,
                                                     int shift) {
  asm("bfi.b32 %0, %1, %0, %2, 8;" : "+r"(into) : "r"(byte), "r"(shift));
  return into;
}

// The codes of slot_hashes(bits, late), one byte each, for Pascal. It multiplies 16 by 16 bits in
// one instruction and 32 by 32 bits in three.
template <int kBits>
__device__ __forceinline__ std::uint32_t pascal_slot_codes(std::uint32_t bits, int late) {
  constexpr Format f = format(kBits);
  constexpr Codebook c = codebook_constants(kBits);
  std::uint32_t codes = 0;
#pragma unroll
  for (int i = 0; i < 4; i += f.values_per_window) {
    const int shift = (3 - i) / f.values_per_window * f.fresh_bits(1) + late;
    const auto window = static_cast<unsigned short>(bits >> shift & ((1u << f.window_bits) - 1));
    std::uint32_t hash, upper;
    asm("mul.wide.u16 %0, %1, %2;"
        : "=r"(hash) : "h"(window), "h"(static_cast<unsigned short>(c.multiplier & 0xFFFFu)));
    asm("mul.wide.u16 %0, %1, %2;"
        : "=r"(upper) : "h"(window), "h"(static_cast<unsigned short>(c.multiplier >> 16)));
    hash += upper << 16;
    codes = insert_byte(codes, code_of_fp32<kBits>(hash, c.masks[0]), 8 * i);
    if constexpr (f.values_per_window == 2) {
      hash = __funnelshift_l(hash, hash, c.turn);
      codes = insert_byte(codes, code_of_fp32<kBits>(hash, c.masks[1]), 8 * i + 8);
    }
  }
  return codes;
}

// 2^i, in memory: the compiler would turn a multiplication by a constant into a shift.
static __constant__ const std::uint32_t kPowersOfTwo[18] = {
    0x1,   0x2,   0x4,   0x8,    0x10,   0x20,   0x40,   0x80,   0x100,
    0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000, 0x8000, 0x10000, 0x20000};

// The window that ends `shift` bits before the end of `bits`. GPUs multiply integers at a higher
// rate than they shift and mask them.
template <int kBits>
__device__ __forceinline__ std::uint32_t window_at(std::uint32_t bits, int shift) {
  constexpr int kUnused = 32 - format(kBits).window_bits;
  if (shift == 0) return bits & (0xffffffffu >> kUnused);
  return bits * kPowersOfTwo[kUnused - shift] >> kUnused;
}

// The masked hashes of four consecutive slots. Their last window ends `late` bits before `bits`
// does.
template <int kBits>
__device__ __forceinline__ void slot_hashes(std::uint32_t bits, int late,
                                            std::uint32_t (&hashes)[4]) {
  constexpr Format f = format(kBits);
  constexpr Codebook c = codebook_constants(kBits);
#pragma unroll
  for (int i = 0; i < 4; i += f.values_per_window) {
    // From an even window to the odd one after it: 4 bits at 1.75 bits too.
    const int shift = (3 - i) / f.values_per_window * f.fresh_bits(1) + late;
    const std::uint32_t hash = window_at<kBits>(bits, shift) * c.multiplier;
    hashes[i] = hash & c.masks[0];
    if constexpr (f.values_per_window == 2) {
      hashes[i + 1] = __funnelshift_l(hash, hash, c.turn) & c.masks[1];
    }
  }
}

// The two words of a tile, or three at 5 bits, that hold the lane's eight slots. They are the
// weights of the outputs lane / 4 and lane / 4 + 8 for the inputs i, i + 1, i + 8 and i + 9 with
// i = 2 * (lane % 4).
template <int kBits>
struct LaneWindow {
  static_assert(has_own_code(kBits), "AnyWindow decodes this width");
  int first, second, offset;
  int third, half;  // only at 5 bits

  __device__ __forceinline__ explicit LaneWindow(int lane) {
    constexpr int kWords = format(kBits).tile_words(), kTotal = 32 * kWords;
    constexpr int kLaneBits = format(kBits).rate() / 2;
    // 32 bits hold the windows of four slots, up to 2.5 bits those of all eight.
    constexpr int kSpan = kBits == 3 ? 39 : kBits == 4 ? 48 : kBits == 5 ? 50 : 32;
    const int start = (lane * kLaneBits + kLaneBits - kSpan + kTotal) % kTotal;
    first = start / 32;
    second = first + 1 == kWords ? 0 : first + 1;
    offset = start % 32;
    if constexpr (kBits == 5) {
      // The windows of half of the lanes end in a third word. Those of all lanes fit into 64 bits
      // from the start or from the middle of the first word.
      third = second + 1 == kWords ? 0 : second + 1;
      half = offset / 16 * 16;
      offset %= 16;
    }
  }

  __device__ __forceinline__ uint2 words(const std::uint32_t* tile) const {
    const uint2 pair = make_uint2(tile[first], tile[second]);
    if constexpr (kBits == 5) {
      return make_uint2(__funnelshift_l(pair.y, pair.x, half),
                        __funnelshift_l(tile[third], pair.y, half));
    }
    return pair;
  }

  // The masked hashes of the slots of outputs lane / 4 and lane / 4 + 8.
  __device__ __forceinline__ void hashes(uint2 words, std::uint32_t (&low)[4],
                                         std::uint32_t (&high)[4]) const {
    if constexpr (kBits == 4) {  // the offset is 16
      slot_hashes<4>(__funnelshift_l(words.y, words.x, 16), 0, low);
      slot_hashes<4>(words.y, 0, high);
    } else {
      const std::uint32_t bits = __funnelshift_l(words.y, words.x, offset);
      slot_hashes<kBits>(bits, kLate, low);
      if constexpr (kBits == 3 || kBits == 5) {
        slot_hashes<kBits>(__funnelshift_lc(words.y, words.x, offset + kUpper), 0, high);
      } else {
        slot_hashes<kBits>(bits, 0, high);
      }
    }
  }

  // The codes of outputs lane / 4 (x) and lane / 4 + 8 (y), one byte for each of the four inputs.
  __device__ __forceinline__ uint2 codes(uint2 words) const {
    if constexpr (kPascalCode) {
      const std::uint32_t bits = __funnelshift_l(words.y, words.x, kBits == 4 ? 16 : offset);
      const std::uint32_t last = kBits == 4 ? words.y
                                 : kBits == 3 || kBits == 5
                                     ? __funnelshift_lc(words.y, words.x, offset + kUpper)
                                     : bits;
      return make_uint2(pascal_slot_codes<kBits>(bits, kLate), pascal_slot_codes<kBits>(last, 0));
    }
    std::uint32_t low[4], high[4];
    hashes(words, low, high);
    return make_uint2(__byte_perm(two_codes<kBits>(low[0], low[1]),
                                  two_codes<kBits>(low[2], low[3]), 0x6420),
                      __byte_perm(two_codes<kBits>(high[0], high[1]),
                                  two_codes<kBits>(high[2], high[3]), 0x6420));
  }
  __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
    return codes(words(tile));
  }

 private:
  // The windows of the first four slots end so many bits before the 32 bits from `offset` on do, and
  // those of the last four slots end with the 32 bits from offset + kUpper on.
  static constexpr int kLate = kBits == 3   ? 5
                               : kBits == 4 ? 0
                               : kBits == 5 ? 2
                                            : format(kBits).rate() / 4;
  static constexpr int kUpper = kBits == 5 ? 18 : 7;
};

// The same codes in less time: tensor cores add the halves of the hashes, as binary16. All 32 lanes
// of a warp have to call `codes` for the same tile at the same time. Code for GPUs before compute
// capability 7.5 decodes as LaneWindow does.
template <int kBits>
struct WarpWindow : LaneWindow<kBits> {
  // Tensor cores do not round the sum of the halves before they scale it. Where that would change
  // codes they scale in a second step.
  static constexpr bool kScaleLater = !exact_sums(kBits);
  std::uint32_t even, odd;  // the lane's part of the second operand

  // The first operand holds the four hashes of a result in its columns 2 * p, 2 * p + 1, 2 * p + 8
  // and 2 * p + 9, with p = lane % 4. Column 2 * p of the product adds up the first two of these
  // columns, column 2 * p + 1 the last two.
  __device__ __forceinline__ explicit WarpWindow(int lane) : LaneWindow<kBits>(lane) {
    constexpr std::uint32_t kFactors = kScaleLater ? 0x3C003C00 : 0x10001u * code_factor(kBits);
    const int column = lane / 4, first = lane % 4 * 2;
    even = column == first ? kFactors : 0;
    odd = column == first + 1 ? kFactors : 0;
  }

  __device__ __forceinline__ uint2 codes(uint2 words) const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    return LaneWindow<kBits>::codes(words);
#else
    std::uint32_t low[4], high[4];
    this->hashes(words, low, high);
    return make_uint2(four_codes(low), four_codes(high));
#endif
  }
  __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
    return codes(this->words(tile));
  }

 private:
  __device__ __forceinline__ std::uint32_t four_codes(const std::uint32_t (&hashes)[4]) const {
    constexpr std::uint32_t kRound = kScaleLater ? 0 : 0x5E005E00;  // 384 as in code_of
    std::uint32_t first, second;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, "
        "{%8, %8};"
        : "=r"(first), "=r"(second)
        : "r"(hashes[0]), "r"(hashes[2]), "r"(hashes[1]), "r"(hashes[3]), "r"(even), "r"(odd),
          "r"(kRound));
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%5, %5};"
        : "=r"(first), "=r"(second)
        : "r"(hashes[0]), "r"(hashes[2]), "r"(even), "r"(kRound));
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};"
        : "+r"(first), "+r"(second)
        : "r"(hashes[1]), "r"(hashes[3]), "r"(odd));
#endif
    if constexpr (kScaleLater) {
      first = scale_two(first);
      second = scale_two(second);
    }
    return __byte_perm(first, second, 0x6420);
  }

  // The last step of code_of for the two halves of `sums`.
  __device__ __forceinline__ static std::uint32_t scale_two(std::uint32_t sums) {
    asm("fma.rn.f16x2 %0, %0, %1, %2;"
        : "+r"(sums)
        : "r"(0x10001u * code_factor(kBits)), "r"(0x5E005E00));
    return sums;
  }
};

// What AnyWindow needs to know about a width. Make it on the host and pass it to the kernel.
struct AnyWidth {
  std::uint32_t multiplier, first_mask, second_mask, window_mask;
  int turn, tile_words, lane_bits;
  // The windows of the slots 2 * i and 2 * i + 1 of a lane lie in the 32 bits that end after its
  // bit ends[i]. The first of them ends `early[i]` bits before the second one.
  int ends[4], early[4];
  unsigned short factor;
  // For code of compute capability 6.1: the two halves of the masks and the factor for binary32.
  std::uint32_t first_low, first_high, second_low, second_high;
  float wide_factor;

  __host__ __device__ constexpr explicit AnyWidth(int bits)
      : multiplier(codebook_constants(bits).multiplier),
        first_mask(codebook_constants(bits).masks[0]),
        second_mask(codebook_constants(bits).masks[1]),
        window_mask((1u << format(bits).window_bits) - 1u),
        turn(codebook_constants(bits).turn),
        tile_words(format(bits).tile_words()),
        lane_bits(format(bits).rate() / 2),
        ends{},
        early{},
        factor(code_factor(bits)),
        first_low(wide_mask(first_mask)),
        first_high(wide_mask(first_mask >> 16)),
        second_low(wide_mask(second_mask)),
        second_high(wide_mask(second_mask >> 16)),
        wide_factor(half_value(factor) * 0x1p112f) {
    const int rate = format(bits).rate();
    for (int i = 0; i < 4; ++i) {
      ends[i] = (2 * i + 2) * rate / 16;
      early[i] = format(bits).values_per_window == 2 ? 0 : ends[i] - (2 * i + 1) * rate / 16;
    }
  }

 private:
  // The mask of half a hash after code_of_fp32 has moved it.
  __host__ __device__ static constexpr std::uint32_t wide_mask(std::uint32_t half) {
    return 0x80000000u | (half & 0x7FFFu) << 13;
  }
  __host__ __device__ static constexpr float half_value(unsigned short factor) {
    return factor < 0x7800 ? 16384.0f + 16.0f * float(factor - 0x7400)
                           : 32768.0f + 32.0f * float(factor - 0x7800);
  }
};

// LaneWindow for a width that the kernel gets at its launch. It decodes every width, with more
// instructions than the code for one.
struct AnyWindow {
  AnyWidth width;
  int at[4], offset;  // the words from the first bit on that the lane needs

  __device__ __forceinline__ AnyWindow(int lane, const AnyWidth& width) : width(width) {
    const int total = 32 * width.tile_words;
    const int start = (lane * width.lane_bits + width.ends[0] - 32 + total) % total;
    offset = start % 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int word = start / 32 + i;
      at[i] = word < width.tile_words ? word : word - width.tile_words;
    }
  }

  __device__ __forceinline__ uint4 words(const std::uint32_t* tile) const {
    return make_uint4(tile[at[0]], tile[at[1]], tile[at[2]], tile[at[3]]);
  }

  __device__ __forceinline__ uint2 codes(uint4 words) const {
    // 96 bits, of which the first 32 end after bit ends[0] of the lane.
    const std::uint32_t a = __funnelshift_l(words.y, words.x, offset);
    const std::uint32_t b = __funnelshift_l(words.z, words.y, offset);
    const std::uint32_t c = __funnelshift_l(words.w, words.z, offset);
    const int second = width.ends[1] - width.ends[0], third = width.ends[2] - width.ends[0];
    const int last = width.ends[3] - width.ends[0];  // up to 48
    const bool far = last >= 32;
    return make_uint2(
        __byte_perm(pair_codes(a, 0), pair_codes(__funnelshift_l(b, a, second), 1), 0x6420),
        __byte_perm(pair_codes(__funnelshift_lc(b, a, third), 2),
                    pair_codes(__funnelshift_l(far ? c : b, far ? b : a, last), 3), 0x6420));
  }
  __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
    return codes(words(tile));
  }

 private:
  // The codes of the slots 2 * i and 2 * i + 1, as the low bytes of the halves of the result.
  __device__ __forceinline__ std::uint32_t pair_codes(std::uint32_t bits, int i) const {
    const std::uint32_t first = (bits >> width.early[i] & width.window_mask) * width.multiplier;
    std::uint32_t second = (bits & width.window_mask) * width.multiplier;
    second = __funnelshift_l(second, second, width.turn);
    if constexpr (kPascalCode) {
      return insert_byte(
          code_of_fp32<true>(first, width.first_low, width.first_high, width.wide_factor),
          code_of_fp32<true>(second, width.second_low, width.second_high, width.wide_factor), 16);
    }
    std::uint32_t value;
    asm("mov.b32 %0, {%1, %2};"
        : "=r"(value)
        : "h"(code_of(first & width.first_mask, width.factor)),
          "h"(code_of(second & width.second_mask, width.factor)));
    return value;
  }
};

// Adds the products of two tiles, 32 inputs, with 8 rows to the sums of a lane. `first` and
// `second` are the codes of a LaneWindow, each of the last two arguments is the lane's word of a
// tensor core operand of 8 rows and 16 inputs. One instruction takes both tiles: Blackwell needs as
// long for one of 16 inputs. Turing multiplies half a tile at a time; code for older GPUs does
// nothing.
__device__ __forceinline__ void multiply_tiles(int (&sums)[4], uint2 first, uint2 second,
                                               std::uint32_t first_inputs,
                                               std::uint32_t second_inputs) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};"
      : "+r"(sums[0]), "+r"(sums[1]), "+r"(sums[2]), "+r"(sums[3])
      : "r"(first.x), "r"(first.y), "r"(second.x), "r"(second.y), "r"(first_inputs),
        "r"(second_inputs));
#elif __CUDA_ARCH__ >= 750
  const std::uint32_t codes[2][2] = {{first.x, second.x}, {first.y, second.y}};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(sums[i / 2 * 2]), "+r"(sums[i / 2 * 2 + 1])
                 : "r"(codes[i / 2][i % 2]), "r"(i % 2 == 0 ? first_inputs : second_inputs));
  }
#endif
}

// The same for one tile. Code for GPUs before compute capability 8.0 does nothing.
__device__ __forceinline__ void multiply_tile(int (&sums)[4], uint2 codes, std::uint32_t inputs) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
      "{%0, %1, %2, %3};"
      : "+r"(sums[0]), "+r"(sums[1]), "+r"(sums[2]), "+r"(sums[3])
      : "r"(codes.x), "r"(codes.y), "r"(inputs));
#endif
}

// sum + a . b of four INT8 pairs. GPUs before compute capability 6.1 have no instruction for it.
__device__ __forceinline__ int dot4(int a, int b, int sum) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
  return __dp4a(a, b, sum);
#else
  for (int shift = 0; shift < 32; shift += 8) {
    sum += int(static_cast<signed char>(a >> shift)) * int(static_cast<signed char>(b >> shift));
  }
  return sum;
#endif
}

}  // namespace orbitquant::stq::cuda
