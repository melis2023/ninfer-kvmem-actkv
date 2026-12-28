// The part of the codec that depends on the instruction set. stq.cpp includes this file once for each
// set, in a namespace of its own. ORBITQUANT_STQ_TARGET is the attribute that the functions need.

// Vectors of floats and of as many integers.
#if defined(ORBITQUANT_STQ_AVX2)
using Floats = __m256;
using Ints = __m256i;

ORBITQUANT_STQ_TARGET inline void fill(Floats& to, float x) { to = _mm256_set1_ps(x); }
ORBITQUANT_STQ_TARGET inline void fill(Ints& to, std::int32_t x) { to = _mm256_set1_epi32(x); }
ORBITQUANT_STQ_TARGET inline Floats add(Floats a, Floats b) { return _mm256_add_ps(a, b); }
ORBITQUANT_STQ_TARGET inline Floats multiply(Floats a, Floats b) { return _mm256_mul_ps(a, b); }

// Where `cost` is lower than `best`, takes `cost` and `mark`.
ORBITQUANT_STQ_TARGET inline void keep_lower(Floats& best, Ints& marks, Floats cost, Ints mark) {
  const __m256 lower = _mm256_cmp_ps(cost, best, _CMP_LT_OQ);
  best = _mm256_blendv_ps(best, cost, lower);
  marks = _mm256_blendv_epi8(marks, mark, _mm256_castps_si256(lower));
}
#elif defined(ORBITQUANT_STQ_X86)
using Floats = __m128;
using Ints = __m128i;

inline void fill(Floats& to, float x) { to = _mm_set1_ps(x); }
inline void fill(Ints& to, std::int32_t x) { to = _mm_set1_epi32(x); }
inline Floats add(Floats a, Floats b) { return _mm_add_ps(a, b); }
inline Floats multiply(Floats a, Floats b) { return _mm_mul_ps(a, b); }

inline void keep_lower(Floats& best, Ints& marks, Floats cost, Ints mark) {
  const __m128 lower = _mm_cmplt_ps(cost, best);
  const __m128i chosen = _mm_castps_si128(lower);
  best = _mm_or_ps(_mm_and_ps(lower, cost), _mm_andnot_ps(lower, best));
  marks = _mm_or_si128(_mm_and_si128(chosen, mark), _mm_andnot_si128(chosen, marks));
}
#else
#if defined(__GNUC__)
using Floats = float __attribute__((vector_size(16)));
using Ints = std::int32_t __attribute__((vector_size(16)));
#else
using Floats = float;
using Ints = std::int32_t;
#endif

inline void fill(Floats& to, float x) { to = x - Floats{}; }
inline void fill(Ints& to, std::int32_t x) { to = x - Ints{}; }
inline Floats add(Floats a, Floats b) { return a + b; }
inline Floats multiply(Floats a, Floats b) { return a * b; }

inline void keep_lower(Floats& best, Ints& marks, Floats cost, Ints mark) {
  const Ints lower = cost < best;
  best = lower ? cost : best;
  marks = lower ? mark : marks;
}
#endif

inline void load(Floats& to, const float* from) { std::memcpy(&to, from, sizeof(to)); }

// Writes the bits that the steps of a path add to the stream.
inline void store_path(Format f, const std::uint32_t* path, std::uint8_t* packed) {
  std::uint32_t words[kMostWords] = {};
  for (int t = 0; t < f.steps(); ++t) {
    for (int at = f.end(t - 1); at < f.end(t); ++at) {
      const std::uint32_t bit = (path[t] >> (f.end(t) - 1 - at)) & 1u;
      words[at / 32] |= bit << (31 - at % 32);
    }
  }
  for (int i = 0; i < f.tile_words(); ++i) {
    for (int b = 0; b < 4; ++b) packed[4 * i + b] = std::uint8_t(words[i] >> (8 * b));
  }
}

// One step of the search: keeps for each prefix the cheapest window that runs into it. A window
// costs as much as the prefix it continues plus its distance from the target. The step adds kFresh
// bits to the stream and the next one kNext. Returns the lowest cost.
template <int kValues, int kFresh, int kNext, int kPrefixes>
ORBITQUANT_STQ_TARGET inline float search_step(const float* ORBITQUANT_STQ_RESTRICT cost,
                                               const float* ORBITQUANT_STQ_RESTRICT values,
                                               const float* ORBITQUANT_STQ_RESTRICT target,
                                               float* ORBITQUANT_STQ_RESTRICT next,
                                               std::uint8_t* ORBITQUANT_STQ_RESTRICT choices) {
  constexpr int kLanes = sizeof(Floats) / sizeof(float), kVectors = kRun / kLanes;
  constexpr int kBranches = 1 << kNext;
  static_assert((1 << kFresh) % kLanes == 0, "the windows in a vector continue the same prefix");
  // The square of the target is the same for all windows and left out of the distance.
  Floats x[kValues];
  for (int v = 0; v < kValues; ++v) fill(x[v], -2.0f * target[v]);
  Floats lowest;
  Ints unused;
  fill(lowest, std::numeric_limits<float>::max());
  fill(unused, 0);
  for (int first = 0; first < kPrefixes; first += kRun) {
    Floats best[kVectors];
    Ints branches[kVectors];
    for (int b = 0; b < kBranches; ++b, values += kValues * kRun) {
      Ints branch;
      fill(branch, b);
      for (int i = 0; i < kVectors; ++i) {
        Floats total, value;
        fill(total, cost[(b * kPrefixes + first + i * kLanes) >> kFresh]);
        load(value, values + i * kLanes);
        Floats squares = multiply(value, value), products = multiply(x[0], value);
        if constexpr (kValues == 2) {
          load(value, values + kRun + i * kLanes);
          squares = add(squares, multiply(value, value));
          products = add(products, multiply(x[1], value));
        }
        total = add(add(total, squares), products);
        if (b == 0) {
          best[i] = total;
          branches[i] = branch;
        } else {
          keep_lower(best[i], branches[i], total, branch);
        }
      }
    }
    for (const Floats& costs : best) keep_lower(lowest, unused, costs, unused);
    std::int32_t kept[kRun];
    std::memcpy(next + first, best, sizeof(best));
    std::memcpy(kept, branches, sizeof(branches));
    for (int i = 0; i < kRun; ++i) choices[first + i] = std::uint8_t(kept[i]);
  }
  float lanes[kLanes];
  std::memcpy(lanes, &lowest, sizeof(lanes));
  return *std::min_element(lanes, lanes + kLanes);
}

// Viterbi search over `count` windows. `closing` >= 0 pins the window right before the first step
// and at the last one. Windows that share all but their oldest bits, as many as the next step adds,
// run into the same prefix, so each step keeps one cost per prefix. The first step is an even one.
template <int kBits>
ORBITQUANT_STQ_TARGET void viterbi(const float* targets, const int* order, int count,
                                   std::int64_t closing, Workspace& ws, std::uint32_t* path) {
  constexpr Format f = format(kBits);
  constexpr int kValues = f.values_per_window, kEven = f.fresh_bits(0), kOdd = f.fresh_bits(1);
  constexpr int kMostPrefixes = max_prefixes(f);
  const float* values[] = {search_values(kBits, 0).data(), search_values(kBits, 1).data()};
  float* cost = ws.cost.data();
  float* next = ws.next.data();
  constexpr int kFirstPrefixes = 1 << (f.window_bits - kEven);
  if (closing < 0) {
    std::fill_n(cost, kFirstPrefixes, 0.0f);
  } else {
    std::fill_n(cost, kFirstPrefixes, 1e9f);
    cost[closing & (kFirstPrefixes - 1)] = 0.0f;
  }
  std::uint32_t window = closing < 0 ? 0u : std::uint32_t(closing);
  for (int k = 0; k < count - (closing < 0 ? 0 : 1); ++k) {
    std::uint8_t* choices = ws.choices.data() + std::size_t(k) * kMostPrefixes;
    const float* target = targets + order[k] * kValues;
    const bool odd = order[k] % 2 != 0;
    const int prefixes = 1 << (f.window_bits - (odd ? kEven : kOdd));
    const float lowest =
        odd ? search_step<kValues, kOdd, kEven, 1 << (f.window_bits - kEven)>(
                  cost, values[1], target, next, choices)
            : search_step<kValues, kEven, kOdd, 1 << (f.window_bits - kOdd)>(
                  cost, values[0], target, next, choices);
    if (k + 1 == count) {
      // The open end takes the first of the cheapest windows, and window 0 if all costs are NaN.
      std::uint32_t found = ~0u;
      for (int i = 0; i < prefixes; ++i) {
        if (next[i] == lowest) found = std::min(found, std::uint32_t(choices[i] * prefixes + i));
      }
      if (found != ~0u) window = found;
    }
    for (int i = 0; i < prefixes; ++i) next[i] -= lowest;
    std::swap(cost, next);
  }
  path[count - 1] = window;
  for (int k = count - 2; k >= 0; --k) {
    const int fresh = f.fresh_bits(order[k + 1]);
    const std::uint32_t prefix = window >> fresh;
    const std::uint32_t oldest = ws.choices[std::size_t(k) * kMostPrefixes + prefix];
    window = (oldest << (f.window_bits - fresh)) | prefix;
    path[k] = window;
  }
}

template <int kBits>
ORBITQUANT_STQ_TARGET void encode_tile(const float* targets, std::uint8_t* packed) {
  constexpr Format f = format(kBits);
  constexpr int kSteps = f.steps(), kMargin = kClosingValues / f.values_per_window;
  static_assert(kSteps % 2 == 0 && kMargin % 2 == 0, "both passes start with an even step");
  thread_local Workspace ws;
  ws.cost.resize(max_prefixes(f));
  ws.next.resize(max_prefixes(f));
  ws.choices.resize(std::size_t(kSteps) * max_prefixes(f));
  int order[kSteps];
  std::uint32_t path[kSteps];
  for (int i = 0; i < 2 * kMargin; ++i) order[i] = (kSteps - kMargin + i) % kSteps;
  viterbi<kBits>(targets, order, 2 * kMargin, -1, ws, path);
  const std::int64_t closing = path[kMargin - 1];
  for (int i = 0; i < kSteps; ++i) order[i] = i;
  viterbi<kBits>(targets, order, kSteps, closing, ws, path);
  store_path(f, path, packed);
}

// The same search for any width, with a loop over the windows in their own order.
ORBITQUANT_STQ_TARGET void viterbi_any(Format f, const AnyValues& table, const float* targets,
                                       int first, int count, std::int64_t closing, Workspace& ws,
                                       std::uint32_t* path) {
  constexpr int kLanes = sizeof(Floats) / sizeof(float);
  const int windows = 1 << f.window_bits, values = f.values_per_window, most = max_prefixes(f);
  float* cost = ws.cost.data();
  // What each window continues, spread over the windows: a vector then loads its costs at once.
  float* before = ws.next.data();
  const auto spread = [&](int step) {
    const int fresh = f.fresh_bits(step);
    for (int i = 0; i < windows >> fresh; ++i) {
      std::fill_n(before + (std::size_t(i) << fresh), 1 << fresh, cost[i]);
    }
  };
  const int own = windows >> f.fresh_bits(first);
  std::fill_n(cost, own, closing < 0 ? 0.0f : 1e9f);
  if (closing >= 0) cost[closing & (own - 1)] = 0.0f;
  std::uint32_t window = closing < 0 ? 0u : std::uint32_t(closing);
  for (int k = 0; k < count - (closing < 0 ? 0 : 1); ++k) {
    const float* target = targets + (first + k) % f.steps() * values;
    const int prefixes = windows >> f.fresh_bits(first + k + 1), branches = windows / prefixes;
    std::uint8_t* choices = ws.choices.data() + std::size_t(k) * most;
    spread(first + k);
    Floats x0, x1, lowest;
    Ints unused;
    fill(x0, -2.0f * target[0]);
    fill(x1, -2.0f * target[values - 1]);
    fill(lowest, std::numeric_limits<float>::max());
    fill(unused, 0);
    for (int at = 0; at < prefixes; at += kLanes) {
      Floats best;
      Ints marks;
      fill(best, 0.0f);  // branch 0 sets both; some compilers do not see it
      fill(marks, 0);
      for (int b = 0; b < branches; ++b) {
        const std::size_t i = std::size_t(b) * prefixes + at;
        Floats total, value;
        load(total, before + i);
        load(value, table.squares.data() + i);
        total = add(total, value);
        load(value, table.values[0].data() + i);
        total = add(total, multiply(x0, value));
        if (values == 2) {
          load(value, table.values[1].data() + i);
          total = add(total, multiply(x1, value));
        }
        Ints branch;
        fill(branch, b);
        if (b == 0) {
          best = total;
          marks = branch;
        } else {
          keep_lower(best, marks, total, branch);
        }
      }
      keep_lower(lowest, unused, best, unused);
      std::int32_t kept[kLanes];
      std::memcpy(cost + at, &best, sizeof(best));
      std::memcpy(kept, &marks, sizeof(marks));
      for (int i = 0; i < kLanes; ++i) choices[at + i] = std::uint8_t(kept[i]);
    }
    float lanes[kLanes];
    std::memcpy(lanes, &lowest, sizeof(lanes));
    const float least = *std::min_element(lanes, lanes + kLanes);
    if (k + 1 == count) {
      std::uint32_t found = ~0u;
      for (int i = 0; i < prefixes; ++i) {
        if (cost[i] == least) found = std::min(found, std::uint32_t(choices[i] * prefixes + i));
      }
      if (found != ~0u) window = found;
    }
    for (int i = 0; i < prefixes; ++i) cost[i] -= least;
  }
  path[count - 1] = window;
  for (int k = count - 2; k >= 0; --k) {
    const int fresh = f.fresh_bits(first + k + 1);
    const std::uint32_t prefix = window >> fresh;
    window = std::uint32_t(ws.choices[std::size_t(k) * most + prefix]) << (f.window_bits - fresh) |
             prefix;
    path[k] = window;
  }
}

ORBITQUANT_STQ_TARGET void encode_any_tile(Format f, const float* targets, std::uint8_t* packed) {
  const int steps = f.steps(), margin = kClosingValues / f.values_per_window;
  thread_local Workspace ws;
  ws.cost.resize(std::size_t(max_prefixes(f)));
  ws.next.resize(std::size_t(1) << f.window_bits);
  ws.choices.resize(std::size_t(steps) * max_prefixes(f));
  std::uint32_t path[kTileValues];
  const AnyValues& table = any_values(f.bits);
  viterbi_any(f, table, targets, steps - margin, 2 * margin, -1, ws, path);
  viterbi_any(f, table, targets, 0, steps, path[margin - 1], ws, path);
  store_path(f, path, packed);
}

// decode_window() of a whole tile in 16-bit integers, which compilers turn into vector code.

// half_units() for the exponents the codebook masks leave, 0 to 3.
ORBITQUANT_STQ_TARGET inline std::int16_t half_units16(std::uint16_t half) {
  const std::int16_t units = std::int16_t(half & 0x0FFF);
  const std::int16_t twice = units > 2048 ? std::int16_t(units - 2048) : std::int16_t(0);
  const std::int16_t fourfold = units > 3072 ? std::int16_t(units - 3072) : std::int16_t(0);
  const std::int16_t magnitude = std::int16_t(units + twice + fourfold + fourfold);
  return (half & 0x8000) != 0 ? std::int16_t(-magnitude) : magnitude;
}

// Rounds a sum of two half_units16() to the 11 significant bits of binary16, ties to even.
ORBITQUANT_STQ_TARGET inline std::int16_t round_units16(std::int16_t sum) {
  const std::int16_t m = sum < 0 ? std::int16_t(-sum) : sum;
  const std::int16_t by2 = std::int16_t((m + ((m >> 1) & 1)) & ~1);
  const std::int16_t by4 = std::int16_t((m + 1 + ((m >> 2) & 1)) & ~3);
  const std::int16_t by8 = std::int16_t((m + 3 + ((m >> 3) & 1)) & ~7);
  const std::int16_t small = m < 2048 ? m : by2, large = m < 8192 ? by4 : by8;
  const std::int16_t rounded = m < 4096 ? small : large;
  return sum < 0 ? std::int16_t(-rounded) : rounded;
}

// The weights of windows that are in the order of these weights.
template <int kValues, bool kExactSums>
ORBITQUANT_STQ_TARGET inline void decode_units(const std::uint16_t* windows, const Codebook c,
                                               std::int16_t* out, std::int64_t stride) {
  alignas(64) std::int16_t units[kTileValues];
  const std::uint16_t multiplier_low = std::uint16_t(c.multiplier & 0xFFFF);
  const std::uint16_t multiplier_high = std::uint16_t(c.multiplier >> 16);
  for (int i = 0; i < kTileValues / kValues; ++i) {
    const std::uint32_t product = std::uint32_t(windows[i]) * multiplier_low;
    const std::uint16_t low = std::uint16_t(product);
    const std::uint16_t high =
        std::uint16_t((product >> 16) + std::uint32_t(windows[i]) * multiplier_high);
    const std::int16_t first =
        std::int16_t(half_units16(low & std::uint16_t(c.masks[0])) +
                     half_units16(high & std::uint16_t(c.masks[0] >> 16)));
    if constexpr (kValues == 1) {
      units[i] = kExactSums ? first : round_units16(first);
    } else {
      // A turn by 16 more bits swaps the halves.
      const int turn = c.turn % 16;
      const std::uint16_t a = c.turn < 16 ? low : high, b = c.turn < 16 ? high : low;
      const std::uint16_t rotated_low = std::uint16_t(a << turn | b >> (16 - turn));
      const std::uint16_t rotated_high = std::uint16_t(b << turn | a >> (16 - turn));
      units[2 * i] = round_units16(first);
      units[2 * i + 1] = round_units16(
          std::int16_t(half_units16(rotated_low & std::uint16_t(c.masks[1])) +
                       half_units16(rotated_high & std::uint16_t(c.masks[1] >> 16))));
    }
  }
  for (int row = 0; row < kTile; ++row) {
    std::memcpy(out + row * stride, units + row * kTile, kTile * sizeof(std::int16_t));
  }
}

// Where window `i` of a lane goes in the order of the weights.
inline int window_place(int lane, int i, int values) {
  const int slot = i * values;
  return (lane / 4) * (kTile / values) + (lane % 4) * 2 / values +
         (slot / 4) * 8 * (kTile / values) + ((slot >> 1) & 1) * 8 / values + (slot & 1);
}

ORBITQUANT_STQ_TARGET void decode_any_tile(Format f, const std::uint8_t* packed, std::int16_t* out,
                                           std::int64_t stride) {
  std::uint32_t words[kMostWords];
  for (int i = 0; i < f.tile_words(); ++i) {
    words[i] = std::uint32_t(packed[4 * i]) | std::uint32_t(packed[4 * i + 1]) << 8 |
               std::uint32_t(packed[4 * i + 2]) << 16 | std::uint32_t(packed[4 * i + 3]) << 24;
  }
  alignas(64) std::uint16_t windows[kTileValues];
  const int lane_windows = 8 / f.values_per_window;
  for (int step = 0; step < f.steps(); ++step) {
    windows[window_place(step / lane_windows, step % lane_windows, f.values_per_window)] =
        std::uint16_t(read_window(words, f, step));
  }
  const Codebook c = codebook_constants(f.bits);
  if (f.values_per_window == 2) return decode_units<2, false>(windows, c, out, stride);
  decode_units<1, false>(windows, c, out, stride);
}

template <int kBits>
ORBITQUANT_STQ_TARGET void decode_tile_units(const std::uint8_t* packed, std::int16_t* out,
                                             std::int64_t stride) {
  constexpr Format f = format(kBits);
  constexpr int kValues = f.values_per_window, kLaneBits = f.rate() / 2;
  constexpr int kLane = 8 / kValues;  // windows in eight slots of the stream
  std::uint32_t words[f.tile_words() + 1];
  for (int i = 0; i < f.tile_words(); ++i) {
    words[i + 1] = std::uint32_t(packed[4 * i]) | std::uint32_t(packed[4 * i + 1]) << 8 |
                   std::uint32_t(packed[4 * i + 2]) << 16 |
                   std::uint32_t(packed[4 * i + 3]) << 24;
  }
  words[0] = words[f.tile_words()];  // the stream is circular

  // Windows in the order of the weights they decode to.
  alignas(64) std::uint16_t windows[f.steps()];
  for (int lane = 0; lane < kTileValues / 8; ++lane) {
    // The last bit of the lane is bit `end` of word `last`, counted from the most significant one.
    const int last = ((lane + 1) * kLaneBits - 1) / 32, end = ((lane + 1) * kLaneBits - 1) % 32;
    std::uint64_t bits = ((std::uint64_t(words[last]) << 32) | words[last + 1]) >> (31 - end);
    if constexpr (kBits == 5) {  // the windows take 50 bits, which can begin in the word before
      if (end < 31) bits |= std::uint64_t(words[last - 1]) << (33 + end);
    }
    for (int i = 0; i < kLane; ++i) {
      windows[window_place(lane, i, kValues)] =
          std::uint16_t((bits >> (kLaneBits - f.end(i))) & ((1u << f.window_bits) - 1u));
    }
  }

  decode_units<kValues, exact_sums(kBits)>(windows, codebook_constants(kBits), out, stride);
}

ORBITQUANT_STQ_TARGET void encode(const float* targets, int bits, std::uint8_t* packed) {
  if (bits == 2) encode_tile<2>(targets, packed);
  if (bits == 3) encode_tile<3>(targets, packed);
  if (bits == 4) encode_tile<4>(targets, packed);
  if (bits == 5) encode_tile<5>(targets, packed);
  if (bits == 24) encode_tile<24>(targets, packed);
  if (bits == 28) encode_tile<28>(targets, packed);
  if (bits == 40) encode_tile<40>(targets, packed);
  if (!has_own_code(bits)) encode_any_tile(format(bits), targets, packed);
}

ORBITQUANT_STQ_TARGET void decode(const std::uint8_t* tile, int bits, std::int16_t* values,
                                  std::int64_t stride) {
  if (bits == 2) decode_tile_units<2>(tile, values, stride);
  if (bits == 3) decode_tile_units<3>(tile, values, stride);
  if (bits == 4) decode_tile_units<4>(tile, values, stride);
  if (bits == 5) decode_tile_units<5>(tile, values, stride);
  if (bits == 24) decode_tile_units<24>(tile, values, stride);
  if (bits == 28) decode_tile_units<28>(tile, values, stride);
  if (bits == 40) decode_tile_units<40>(tile, values, stride);
  if (!has_own_code(bits)) decode_any_tile(format(bits), tile, values, stride);
}
