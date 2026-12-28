// The integer sums of stq_expert_cpu.h with AVX2, FMA's level without its use, and F16C.
//
// A tile's stream is a circle of bits read from the most significant bit of 32-bit words. Sixteen
// steps at a time, a step's window is the 16 bits that end with its fresh ones (the low 15 of them
// where a window makes one weight), its hash window * multiplier mod 2^32 holds two binary16
// numbers under the codebook's masks, two more after a rotation where a window makes two weights
// (from 1.5 to less than 3 bits), and the INT8 code is their binary16 sum times 4096 * int8_factor,
// rounded to nearest even (orbitquant/stq_format.h).
#include "ops/moe_experts/stq_expert_cpu.h"

#include <orbitquant/stq.h>
#include <orbitquant/stq_format.h>

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace ninfer::ops::stq_cpu_detail {
namespace {

namespace orbit = orbitquant::stq;

// GCC otherwise leaves some of the decoders' shared parts as calls that take a width's constants at
// run time: 1.5 to 2.5 bits took 25 % more time (Ryzen 9 5950X).
#if defined(_MSC_VER)
#    define NINFER_STQ_INLINE __forceinline
#else
#    define NINFER_STQ_INLINE [[gnu::always_inline]] inline
#endif

constexpr int kSteps   = 16; // of a group: one 256-bit register of 16-bit windows
constexpr int kOutputs = 8;  // pairs of outputs o, o + 8 of a tile, 32 slots each
constexpr int kColumns = 4;  // multiplied with one decoding

// How the bytes of a 16-byte load make a group's windows: (high two bytes << shift) | (third byte
// >> (8 - shift)), whose bytes `pair` and `third` move into every 16-bit lane.
struct Windows {
    alignas(32) std::uint8_t pair[32]{};
    alignas(32) std::uint8_t third[32]{};
    alignas(32) std::uint16_t shift[16]{};
};

// The group's stream starts 16 bits after byte `first` of the load. The ends of its steps repeat
// from group to group.
constexpr Windows windows(const orbit::Format& format, int first) {
    Windows out;
    const auto byte = [&](int at) { return static_cast<std::uint8_t>((first + at) ^ 3); };
    for (int step = 0; step < kSteps; ++step) {
        const int start = format.end(step), at = start / 8, shift = start % 8;
        out.pair[2 * step]      = byte(at + 1);
        out.pair[2 * step + 1]  = byte(at);
        out.third[2 * step]     = 0x80;
        out.third[2 * step + 1] = shift == 0 ? std::uint8_t(0x80) : byte(at + 2);
        out.shift[step]         = static_cast<std::uint16_t>(1 << shift);
    }
    return out;
}

// The codes of eight steps from the two binary16 numbers of each. The binary32 sum is exact;
// x * 8193 - (x * 8193 - x) rounds it to the 11 bits of binary16, to nearest even for every window.
// Where every sum is exact in binary16 no code depends on that rounding.
template <bool kExact>
NINFER_STQ_INLINE __m256i window_codes(__m128i low, __m128i high, __m256 factor) {
    __m256 x = _mm256_add_ps(_mm256_cvtph_ps(low), _mm256_cvtph_ps(high));
    if constexpr (!kExact) {
        const __m256 wide = _mm256_mul_ps(x, _mm256_set1_ps(8193.0F));
        x                 = _mm256_sub_ps(wide, _mm256_sub_ps(wide, x));
    }
    return _mm256_cvtps_epi32(_mm256_mul_ps(x, factor));
}

// Codes or hashes of sixteen steps: of eight steps each, or the low and the high halves of all.
struct Codes {
    __m256i first, second;
};

struct Hashes {
    __m256i low, high;
};

NINFER_STQ_INLINE __m256i windows_of(__m256i bytes, const Windows& at) {
    const __m256i shift = _mm256_load_si256(reinterpret_cast<const __m256i*>(at.shift));
    const __m256i pair =
        _mm256_shuffle_epi8(bytes, _mm256_load_si256(reinterpret_cast<const __m256i*>(at.pair)));
    const __m256i third =
        _mm256_shuffle_epi8(bytes, _mm256_load_si256(reinterpret_cast<const __m256i*>(at.third)));
    return _mm256_or_si256(_mm256_mullo_epi16(pair, shift), _mm256_mulhi_epu16(third, shift));
}

NINFER_STQ_INLINE __m256i low_half(std::uint32_t word) {
    return _mm256_set1_epi16(static_cast<short>(word & 0xFFFFU));
}

NINFER_STQ_INLINE __m256i high_half(std::uint32_t word) {
    return _mm256_set1_epi16(static_cast<short>(word >> 16));
}

NINFER_STQ_INLINE Hashes hashes(__m256i window, std::uint32_t multiplier) {
    const __m256i m0 = low_half(multiplier), m1 = high_half(multiplier);
    return {_mm256_mullo_epi16(window, m0),
            _mm256_add_epi16(_mm256_mulhi_epu16(window, m0), _mm256_mullo_epi16(window, m1))};
}

template <bool kExact>
NINFER_STQ_INLINE Codes codes(const Hashes& hash, std::uint32_t mask, __m256 factor) {
    const __m256i low  = _mm256_and_si256(hash.low, low_half(mask));
    const __m256i high = _mm256_and_si256(hash.high, high_half(mask));
    return {window_codes<kExact>(_mm256_castsi256_si128(low), _mm256_castsi256_si128(high), factor),
            window_codes<kExact>(_mm256_extracti128_si256(low, 1),
                                 _mm256_extracti128_si256(high, 1), factor)};
}

// The hashes rotated left by 3 or by 19 bits: the two differ by their halves' places.
NINFER_STQ_INLINE Hashes turned(const Hashes& hash, int turn) {
    const auto half = [](__m256i top, __m256i bottom) {
        return _mm256_or_si256(_mm256_slli_epi16(top, 3), _mm256_srli_epi16(bottom, 13));
    };
    const __m256i low = half(hash.low, hash.high), high = half(hash.high, hash.low);
    return turn == 3 ? Hashes{low, high} : Hashes{high, low};
}

// The 32 slots of a pair of outputs as 16-bit codes, from the windows of the tile's groups.
template <bool kTwo, bool kExact, class GroupWindows>
NINFER_STQ_INLINE Codes output_slots(const orbit::Codebook& codebook, int o, __m256 factor,
                                     GroupWindows&& windows) {
    if constexpr (kTwo) {
        const Hashes hash = hashes(windows(o), codebook.multiplier);
        const Codes even  = codes<kExact>(hash, codebook.masks[0], factor);
        const Codes odd   = codes<kExact>(turned(hash, codebook.turn), codebook.masks[1], factor);
        const auto join   = [](__m256i a, __m256i b) {
            return _mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xAA);
        };
        return {join(even.first, odd.first), join(even.second, odd.second)};
    } else {
        const auto half = [&](int group) {
            const Codes c = codes<kExact>(hashes(windows(group), codebook.multiplier),
                                          codebook.masks[0], factor);
            return _mm256_permute4x64_epi64(_mm256_packs_epi32(c.first, c.second), 0xD8);
        };
        const __m256i first = half(2 * o);
        return {first, half(2 * o + 1)};
    }
}

// The first 16 bytes of a tile after its last word, where the first windows of its stream begin.
NINFER_STQ_INLINE __m128i first_bytes(const std::uint8_t* tile, int tile_bytes) {
    return _mm_alignr_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + tile_bytes - 16)), 12);
}

// The sums of `kTokens` columns from token `t` on. A decoder gives a tile's codes output by output.
template <int kTokens, class Decoder>
void sums(const Decoder& decoder, const std::uint8_t* tiles, const StqCpuActivation& x, int t,
          std::int32_t* out) {
    const int count     = x.k() / orbit::kTile;
    const __m256 factor = _mm256_set1_ps(decoder.factor());
    const std::int16_t* inputs[kTokens];
    for (int i = 0; i < kTokens; ++i) { inputs[i] = x.codes(t + i); }
    for (int o = 0; o < kOutputs; ++o) {
        __m256i sum[kTokens];
        for (__m256i& s : sum) { s = _mm256_setzero_si256(); }
        const std::uint8_t* tile = tiles;
        for (int at = 0; at < count; ++at, tile += decoder.tile_bytes()) {
            const Codes c = decoder.slots(tile, o, factor);
            for (int i = 0; i < kTokens; ++i) {
                const auto* in = reinterpret_cast<const __m256i*>(inputs[i] + 32 * at);
                sum[i]         = _mm256_add_epi32(
                    sum[i],
                    _mm256_add_epi32(_mm256_madd_epi16(c.first, _mm256_loadu_si256(in)),
                                     _mm256_madd_epi16(c.second, _mm256_loadu_si256(in + 1))));
            }
        }
        for (int i = 0; i < kTokens; ++i) {
            // Of every four sums two are output o's and two are o + 8's.
            const __m128i four =
                _mm_add_epi32(_mm256_castsi256_si128(sum[i]), _mm256_extracti128_si256(sum[i], 1));
            const __m128i two                   = _mm_hadd_epi32(four, four);
            out[(t + i) * orbit::kTile + o]     = _mm_cvtsi128_si32(two);
            out[(t + i) * orbit::kTile + o + 8] = _mm_extract_epi32(two, 1);
        }
    }
}

template <class Decoder>
void run(const Decoder& decoder, const std::uint8_t* tiles, const StqCpuActivation& x,
         std::int32_t* out) {
    int t = 0;
    for (; t + kColumns <= x.tokens(); t += kColumns) { sums<kColumns>(decoder, tiles, x, t, out); }
    for (; t + 2 <= x.tokens(); t += 2) { sums<2>(decoder, tiles, x, t, out); }
    if (t < x.tokens()) { sums<1>(decoder, tiles, x, t, out); }
}

// The 16 bytes of whole words, from byte `from` of the tile on, that hold a group's windows.
struct Load {
    int from = 0;
    Windows windows{};
};

template <int kBits>
struct Tile {
    static constexpr orbit::Format kFormat     = orbit::format(kBits);
    static constexpr orbit::Codebook kCodebook = orbit::codebook_constants(kBits);
    static constexpr bool kTwo                 = kFormat.values_per_window == 2;
    static constexpr int kGroupBytes           = kFormat.end(kSteps - 1) / 8;
    static constexpr int kGroups               = kFormat.steps() / kSteps;

    // The load of each group. The first group's windows begin two bytes before the tile does, in the
    // tile's last word.
    static constexpr std::array<Load, kGroups> kLoads = [] {
        std::array<Load, kGroups> out{};
        for (int group = 0; group < kGroups; ++group) {
            const int begin = group * kGroupBytes - 2;
            const int from  = std::min(begin / 4 * 4, kFormat.tile_bytes() - 16);
            out[std::size_t(group)] = group == 0 ? Load{0, windows(kFormat, 2)}
                                                 : Load{from, windows(kFormat, begin - from)};
        }
        return out;
    }();

    // The sixteen windows of a group, whose first one starts two bytes before the group.
    static __m256i group_windows(const std::uint8_t* tile, int group) {
        const Load& load = kLoads[std::size_t(group)];
        const __m128i bytes =
            group == 0 ? first_bytes(tile, kFormat.tile_bytes())
                       : _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + load.from));
        const __m256i window = windows_of(_mm256_broadcastsi128_si256(bytes), load.windows);
        return kFormat.window_bits == 16 ? window
                                         : _mm256_and_si256(window, _mm256_set1_epi16(0x7FFF));
    }

    static constexpr int tile_bytes() { return kFormat.tile_bytes(); }

    static constexpr float factor() { return 4096.0F * orbit::int8_factor(kBits); }

    static Codes slots(const std::uint8_t* tile, int o, __m256 factor) {
        return output_slots<kTwo, orbit::exact_sums(kBits)>(
            kCodebook, o, factor, [&](int group) { return group_windows(tile, group); });
    }
};

// The other widths. A group of sixteen steps may begin at any bit, so each half of it, eight
// windows within 11 bytes, has a load of its own, and the places come from tables made once a
// width.
struct AnyLoads {
    struct Group {
        int from[2]{}; // -4: first_bytes
        Windows windows{};
    };

    orbit::Format format;
    orbit::Codebook codebook;
    float factor;
    std::array<Group, 256 / kSteps> groups{};

    explicit AnyLoads(int width)
        : format(orbit::format(width)), codebook(orbit::codebook_constants(width)),
          factor(4096.0F * orbit::int8_factor(width)) {
        for (int step = 0; step < format.steps(); ++step) {
            Group& group   = groups[std::size_t(step / kSteps)];
            const int half = step % kSteps / 8, lane = step % kSteps;
            if (lane % 8 == 0) {
                const int begin = format.end(step) - 16;
                group.from[half] =
                    begin < 0 ? -4 : std::min(begin / 32 * 4, format.tile_bytes() - 16);
            }
            const int start = format.end(step) - 16 - 8 * group.from[half];
            const int at = start / 8, shift = start % 8;
            const auto byte = [](int place) { return static_cast<std::uint8_t>(place ^ 3); };
            group.windows.pair[2 * lane]      = byte(at + 1);
            group.windows.pair[2 * lane + 1]  = byte(at);
            group.windows.third[2 * lane]     = 0x80;
            group.windows.third[2 * lane + 1] = shift == 0 ? std::uint8_t(0x80) : byte(at + 2);
            group.windows.shift[lane]         = static_cast<std::uint16_t>(1 << shift);
        }
    }

    static const AnyLoads& of(int width) {
        static const auto widths = [] {
            std::vector<AnyLoads> all;
            for (int rate = kStqMinRate; rate <= kStqMaxRate; rate += 2) { all.emplace_back(rate); }
            return all;
        }();
        return widths[std::size_t(orbit::format(width).rate() - kStqMinRate) / 2];
    }
};

template <bool kTwo>
struct AnyTile {
    const AnyLoads& loads;

    int tile_bytes() const { return loads.format.tile_bytes(); }

    float factor() const { return loads.factor; }

    Codes slots(const std::uint8_t* tile, int o, __m256 factor) const {
        return output_slots<kTwo, false>(loads.codebook, o, factor, [&](int group) {
            const AnyLoads::Group& at = loads.groups[std::size_t(group)];
            const auto load           = [&](int from) {
                return from < 0 ? first_bytes(tile, tile_bytes())
                                : _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + from));
            };
            const __m256i window =
                windows_of(_mm256_set_m128i(load(at.from[1]), load(at.from[0])), at.windows);
            return kTwo ? window : _mm256_and_si256(window, _mm256_set1_epi16(0x7FFF));
        });
    }
};

template <int kBits>
void own_width(int, const std::uint8_t* tiles, const StqCpuActivation& x, std::int32_t* out) {
    run(Tile<kBits>{}, tiles, x, out);
}

void any_width(int width, const std::uint8_t* tiles, const StqCpuActivation& x, std::int32_t* out) {
    const AnyLoads& loads = AnyLoads::of(width);
    if (loads.format.values_per_window == 2) {
        run(AnyTile<true>{loads}, tiles, x, out);
    } else {
        run(AnyTile<false>{loads}, tiles, x, out);
    }
}

} // namespace

Sums sums_avx2(int width) {
    switch (width) {
    case 24:
        return own_width<24>;
    case 28:
        return own_width<28>;
    case 2:
        return own_width<2>;
    case 40:
        return own_width<40>;
    case 3:
        return own_width<3>;
    case 4:
        return own_width<4>;
    case 5:
        return own_width<5>;
    default:
        return any_width;
    }
}

} // namespace ninfer::ops::stq_cpu_detail
