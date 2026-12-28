// CUDA kernels of the product of INT8 activations and STQ weight tiles, which they decode in
// registers (see stq_tile.cuh). The kernels with tensor cores for INT8 need compute capability 7.5
// (Turing), staged_product_kernel needs 8.0 (Ampere), volta_product_kernel 7.0.
// Like every kernel header of this library the file includes no system header, so that NVRTC
// compiles it too.
//
// One row, and up to 8 rows on tensor cores, are read as they are. The other kernels take
// activations in blocks of 8 rows and 64 inputs: interleave_kernel writes the 512 bytes of a block
// in the order in which the 32 lanes of a warp read them.
#pragma once

#include "orbitquant/kernel_values.cuh"
#include "orbitquant/stq_format.h"
#include "orbitquant/stq_tile.cuh"

namespace orbitquant::stq::cuda {

inline constexpr int kOctet = 8;       // rows of one tensor core operand
inline constexpr int kGroupTiles = 4;  // tiles along the inputs of one activation block

__device__ __forceinline__ std::uint32_t part_of(uint4 values, int i) {
  return i == 0 ? values.x : i == 1 ? values.y : i == 2 ? values.z : values.w;
}

// Each block writes one activation block. Rows and inputs past the end are zero.
__global__ void interleave_kernel(const std::uint8_t* __restrict__ x,
                                  std::uint32_t* __restrict__ out, int rows, int inputs,
                                  int groups) {
  const int lane = threadIdx.x % 32, word = threadIdx.x / 32;
  const int block = blockIdx.x, octet = block / groups, group = block % groups;
  const int row = octet * kOctet + lane / 4;
  const int input = (group * kGroupTiles + word) * kTile + lane % 4 * 2;
  std::uint32_t value = 0;
  if (row < rows && input < inputs) {
    const auto* at = reinterpret_cast<const unsigned short*>(x + std::size_t(row) * inputs + input);
    value = std::uint32_t(at[0]) | std::uint32_t(at[4]) << 16;
  }
  out[std::size_t(block) * 32 * kGroupTiles + lane * kGroupTiles + word] = value;
}

// How a product scales its sums: out = sum * x_scales[row] * output_scales[output] * scale + bias.
struct Epilogue {
  void* out;  // [rows, outputs]
  const float* x_scales;  // [rows]
  const void* output_scales;  // [outputs]
  const void* bias;  // [outputs] of the type of `out`, or null
  ValueType type, output_scales_type;
  float scale;
  int rows, outputs;

  __device__ __forceinline__ void operator()(int row, int output, int sum) const {
    if (row >= rows) return;
    const float output_scale = load(output_scales, output_scales_type, output);
    const float scaled = __fmul_rn(__fmul_rn(float(sum), x_scales[row]), output_scale);
    const float value =
        bias ? __fmaf_rn(scaled, scale, load(bias, type, output)) : __fmul_rn(scaled, scale);
    store(out, type, std::size_t(row) * outputs + output, value);
  }
};

// Where the tile of an output band and an input column starts, in 32-bit words.
struct Tiles {
  const std::uint32_t* packed;
  std::int64_t band_words, column_words;
  int bands, columns;

  __device__ __forceinline__ const std::uint32_t* at(int band, int column) const {
    return packed + band * band_words + column * column_words;
  }
};

// The sums of a tile and an octet that a lane holds: value i is output lane / 4 + 8 * (i / 2) for
// row lane % 4 * 2 + i % 2.
__device__ __forceinline__ void finish_sum(const Epilogue& epilogue, int first_row, int band,
                                           int lane, int i, int sum) {
  epilogue(first_row + lane % 4 * 2 + i % 2, band * kTile + lane / 4 + i / 2 * 8, sum);
}

__device__ __forceinline__ void swap_if(bool condition, std::uint32_t& a, std::uint32_t& b) {
  const std::uint32_t first = condition ? b : a;
  b = condition ? a : b;
  a = first;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
inline constexpr bool kBlackwellCode = true;
#else
inline constexpr bool kBlackwellCode = false;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
inline constexpr bool kTuringCode = true;
#else
inline constexpr bool kTuringCode = false;
#endif

// The activations of tiles_kernel. `load` reads a group of 64 inputs. `multiply` adds its products
// with the codes of four tiles to the kSums sums of a lane. kLanes groups of lanes hold different
// sums; the kernel adds up those of a group. threads(kBands) and kBlocks are launch bounds.
// warp_window(kBits): whether tensor cores take part in decoding, as measured. The products of many
// rows need the tensor cores themselves.
//
// One row, for any GPU, from the codes [inputs] themselves. A lane takes the halves of two words of
// each tile. Transposing whole tiles as FewRows does needs more registers than the kernel has.
struct OneRow {
  static constexpr int kRows = 1, kSums = 2, kLanes = 8, kBlocks = 1;
  __host__ __device__ static constexpr int threads(int bands) { return bands == 4 ? 512 : 1024; }
  __host__ __device__ static constexpr bool warp_window(int) { return !kBlackwellCode; }
  const std::uint32_t* words;
  std::uint32_t halves;
  int last;
  uint2 values[kGroupTiles];

  __device__ __forceinline__ OneRow(const void* x, const Tiles& tiles, int, int, int lane)
      : words(static_cast<const std::uint32_t*>(x) + lane % 4 / 2),
        halves(lane % 2 ? 0x7632u : 0x5410u),
        last(tiles.columns - 1) {}
  __device__ __forceinline__ void load(int group) {
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      const int tile = group * kGroupTiles + i;
      const std::uint32_t* at = words + (tile < last ? tile : last) * 4;
      values[i] = tile > last ? uint2{} : make_uint2(at[0], at[2]);
    }
  }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      const int inputs = int(__byte_perm(values[i].x, values[i].y, halves));
      sums[0] = dot4(inputs, int(codes[i].x), sums[0]);
      sums[1] = dot4(inputs, int(codes[i].y), sums[1]);
    }
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int, int band, int i,
                                                int lane, int sum) {
    epilogue(0, band * kTile + i * 8 + lane, sum);
  }
};

// Up to 8 rows, on tensor cores, from the codes [rows][inputs] themselves: each lane of a quad
// loads the 16 inputs of one tile, and the quad transposes them.
struct FewRows {
  static constexpr int kRows = kOctet, kSums = 4, kLanes = 32, kBlocks = 1;
  __host__ __device__ static constexpr int threads(int bands) { return bands == 4 ? 512 : 1024; }
  __host__ __device__ static constexpr bool warp_window(int) { return true; }
  const std::uint32_t* words;
  int last, quad;
  bool aligned;
  uint4 values;

  __device__ __forceinline__ FewRows(const void* x, const Tiles& tiles, int, int rows, int lane)
      : words(static_cast<const std::uint32_t*>(x) +
              std::size_t(lane / 4 < rows ? lane / 4 : 0) * tiles.columns * 4),
        last(tiles.columns - 1),
        quad(lane % 4),
        aligned(reinterpret_cast<std::size_t>(x) % 16 == 0) {}
  __device__ __forceinline__ void load(int group) {
    const int tile = group * kGroupTiles + quad;
    const std::uint32_t* at = words + (tile < last ? tile : last) * 4;
    uint4 v = aligned ? *reinterpret_cast<const uint4*>(at)
                      : make_uint4(at[0], at[1], at[2], at[3]);
    if (tile > last) v = uint4{};
    std::uint32_t w[4] = {__byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                          __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632)};
    swap_words(w[0], w[2], w[1], w[3], 2);
    swap_words(w[0], w[1], w[2], w[3], 1);
    values = make_uint4(w[0], w[1], w[2], w[3]);
  }
  // Swaps b of the lanes without `bit` with a of the lanes with it, and d with c.
  __device__ __forceinline__ void swap_words(std::uint32_t& a, std::uint32_t& b, std::uint32_t& c,
                                             std::uint32_t& d, int bit) const {
    swap_if(quad & bit, a, b);
    swap_if(quad & bit, c, d);
    b = __shfl_xor_sync(0xffffffffu, b, bit);
    d = __shfl_xor_sync(0xffffffffu, d, bit);
    swap_if(quad & bit, a, b);
    swap_if(quad & bit, c, d);
  }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
#pragma unroll
    for (int i = 0; i < kGroupTiles; i += 2) {
      multiply_tiles(sums, codes[i], codes[i + 1], part_of(values, i), part_of(values, i + 1));
    }
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int, int band, int i,
                                                int lane, int sum) {
    finish_sum(epilogue, 0, band, lane, i, sum);
  }
};

// kOctets * 8 rows of the blocks of interleave_kernel, on tensor cores.
template <int kOctets>
struct Octets {
  static constexpr int kRows = kOctets * kOctet, kSums = kOctets * 4, kLanes = 32;
  static constexpr int kBlocks = kOctets <= 4 ? 2 : 1;
  __host__ __device__ static constexpr int threads(int) { return kOctets == 16 ? 256 : 512; }
  __host__ __device__ static constexpr bool warp_window(int bits) {
    if (kOctets == 2) return bits != 4 || kBlackwellCode || kTuringCode;
    return kOctets == 4 && (kBlackwellCode ? bits == 4 : bits == 3);
  }
  const uint4* blocks;
  int groups, octets;
  uint4 values[kOctets];

  __device__ __forceinline__ Octets(const void* x, const Tiles& tiles, int first_row, int rows,
                                    int lane)
      : groups((tiles.columns + kGroupTiles - 1) / kGroupTiles),
        octets((rows - first_row + kOctet - 1) / kOctet) {
    blocks = static_cast<const uint4*>(x) + std::size_t(first_row / kOctet) * groups * 32 + lane;
  }
  __device__ __forceinline__ void load(int group) {
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
      values[o] = blocks[(std::size_t(o < octets ? o : 0) * groups + group) * 32];
    }
  }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
#pragma unroll
    for (int i = 0; i < kGroupTiles; i += 2) {
#pragma unroll
      for (int o = 0; o < kOctets; ++o) {
        multiply_tiles(*reinterpret_cast<int(*)[4]>(&sums[o * 4]), codes[i], codes[i + 1],
                       part_of(values[o], i), part_of(values[o], i + 1));
      }
    }
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int first_row, int band,
                                                int i, int lane, int sum) {
    finish_sum(epilogue, first_row + i / 4 * kOctet, band, lane, i % 4, sum);
  }
};

// kOctets * 8 rows of the blocks of interleave_kernel, for GPUs without tensor cores for INT8. The
// rows of an octet from kOctetRows on are absent.
template <int kOctets, int kOctetRows = kOctet>
struct DotOctets {
  static constexpr int kRows = kOctets * kOctet, kSums = kRows * 2, kLanes = 8;
  static constexpr int kBlocks = 2;
  __host__ __device__ static constexpr int threads(int) { return 256; }
  __host__ __device__ static constexpr bool warp_window(int) { return false; }
  const uint4 *blocks, *at;
  int groups, octets;

  __device__ __forceinline__ DotOctets(const void* x, const Tiles& tiles, int first_row, int rows,
                                       int lane)
      : groups((tiles.columns + kGroupTiles - 1) / kGroupTiles),
        octets((rows - first_row + kOctet - 1) / kOctet) {
    blocks = static_cast<const uint4*>(x) + std::size_t(first_row / kOctet) * groups * 32;
    blocks += lane % 4;
  }
  __device__ __forceinline__ void load(int group) { at = blocks + std::size_t(group) * 32; }
  template <int kBands>
  __device__ __forceinline__ void multiply_bands(int (&sums)[kBands][kSums],
                                                 const uint2 (&codes)[kBands][kGroupTiles]) const {
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
      if (o >= octets) break;
#pragma unroll
      for (int r = 0; r < kOctetRows; ++r) {
        const uint4 values = at[std::size_t(o) * groups * 32 + r * 4];
#pragma unroll
        for (int b = 0; b < kBands; ++b) {
          int* sum = &sums[b][(o * kOctet + r) * 2];
#pragma unroll
          for (int i = 0; i < kGroupTiles; ++i) {
            sum[0] = dot4(int(part_of(values, i)), int(codes[b][i].x), sum[0]);
            sum[1] = dot4(int(part_of(values, i)), int(codes[b][i].y), sum[1]);
          }
        }
      }
    }
  }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
    multiply_bands<1>(reinterpret_cast<int(&)[1][kSums]>(sums),
                      reinterpret_cast<const uint2(&)[1][kGroupTiles]>(codes));
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int first_row, int band,
                                                int i, int lane, int sum) {
    epilogue(first_row + i / 2, band * kTile + i % 2 * 8 + lane, sum);
  }
};

// Kernels that no GPU from Volta on runs have an empty body in the code for these GPUs.
template <class Inputs>
inline constexpr bool kOnlyPascal = false;
template <>
inline constexpr bool kOnlyPascal<DotOctets<2>> = true;
template <>
inline constexpr bool kOnlyPascal<DotOctets<1, kOctet / 2>> = true;

// In place of a width: the kernel gets it at its launch.
inline constexpr int kAnyWidth = 0;

struct AnyTiles : Tiles {
  AnyWidth width;
};

// How a kernel gets the tiles, what a lane loads of one, and its window.
template <int kBits, bool kWarpWindow>
struct Decoder {
  using Tiles = cuda::Tiles;
  using Words = uint2;
  using Window = LaneWindow<kBits>;
  __device__ __forceinline__ static Window window(int lane, const Tiles&) { return Window(lane); }
};
template <int kBits>
struct Decoder<kBits, true> : Decoder<kBits, false> {
  using Window = WarpWindow<kBits>;
  __device__ __forceinline__ static Window window(int lane, const Tiles&) { return Window(lane); }
};
template <>
struct Decoder<kAnyWidth, false> {
  using Tiles = AnyTiles;
  using Words = uint4;
  using Window = AnyWindow;
  __device__ __forceinline__ static Window window(int lane, const Tiles& tiles) {
    return Window(lane, tiles.width);
  }
};
template <>
struct Decoder<kAnyWidth, true> : Decoder<kAnyWidth, false> {};

// The product for Inputs::kRows rows and band_warps * kBands bands of 16 outputs a block. The warps
// split the inputs into blockDim.x / 32 / band_warps parts, so a block is as short as it has parts,
// and their sums meet in shared memory. A tile is decoded once for all rows of a block. The grid is
// [bands, rows].
template <int kBits, int kBands, class Inputs>
__global__ void __launch_bounds__(Inputs::threads(kBands), Inputs::kBlocks)
    tiles_kernel(const void* __restrict__ x, typename Decoder<kBits, false>::Tiles tiles,
                 int first_row, int band_warps, Epilogue epilogue) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if constexpr (kOnlyPascal<Inputs>) return;
#endif
  constexpr int kSums = Inputs::kSums, kLanes = Inputs::kLanes, kMaxBandWarps = 4 / kBands;
  __shared__ int total[kMaxBandWarps * kBands * kSums][kLanes];
  const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  const int parts = int(blockDim.x) / 32 / band_warps, part = warp / band_warps;
  const int own = warp % band_warps * kBands, block_band = blockIdx.x * band_warps * kBands;
  const int count = band_warps * kBands * kSums * kLanes;
  first_row += blockIdx.y * Inputs::kRows;
  for (int i = thread; i < count; i += blockDim.x) total[i / kLanes][i % kLanes] = 0;
  __syncthreads();

  using Own = Decoder<kBits, Inputs::warp_window(kBits)>;
  const typename Own::Window window = Own::window(lane, tiles);
  const int groups = (tiles.columns + kGroupTiles - 1) / kGroupTiles, last = tiles.columns - 1;
  Inputs inputs(x, tiles, first_row, epilogue.rows, lane);
  const std::uint32_t* bands[kBands];
#pragma unroll
  for (int b = 0; b < kBands; ++b) {
    const int band = block_band + own + b;
    bands[b] = tiles.at(band < tiles.bands ? band : 0, 0);
  }
  int sums[kBands][kSums] = {};
  for (int g = part; g < groups; g += parts) {
    // The words of the tiles, and then in their place the codes.
    typename Own::Words codes[kBands][kGroupTiles];
    std::int64_t at = 0;
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      // The inputs past the last tile are zero.
      const int column = g * kGroupTiles + i;
      if (kPascalCode && i > 0) {  // 64-bit products take many instructions there
        if (column <= last) at += tiles.column_words;
      } else {
        at = (column < last ? column : last) * tiles.column_words;
      }
#pragma unroll
      for (int b = 0; b < kBands; ++b) codes[b][i] = window.words(bands[b] + at);
    }
    inputs.load(g);
#pragma unroll
    for (int b = 0; b < kBands; ++b) {
      if constexpr (kBits == kAnyWidth) {
        uint2 band_codes[kGroupTiles];
#pragma unroll
        for (int i = 0; i < kGroupTiles; ++i) band_codes[i] = window.codes(codes[b][i]);
        inputs.multiply(sums[b], band_codes);
      } else {
#pragma unroll
        for (int i = 0; i < kGroupTiles; ++i) codes[b][i] = window.codes(codes[b][i]);
        inputs.multiply(sums[b], codes[b]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < kBands * kSums; ++i) {
    int sum = sums[i / kSums][i % kSums];
#pragma unroll
    for (int step = 1; step < 32 / kLanes; step *= 2) {
      sum += __shfl_xor_sync(0xffffffffu, sum, step);
    }
    if (lane % (32 / kLanes) == 0) atomicAdd(&total[own * kSums + i][lane * kLanes / 32], sum);
  }
  __syncthreads();
  for (int i = thread; i < count; i += blockDim.x) {
    const int at = i / kLanes, band = block_band + at / kSums;
    if (band < tiles.bands) {
      Inputs::finish(epilogue, first_row, band, at % kSums, i % kLanes, total[at][i % kLanes]);
    }
  }
}

// The product for many rows of the blocks of interleave_kernel on GPUs of compute
// capability 6.1, where decoding a tile and reading the activations take more time than the
// products. A warp multiplies 8 rows by 64 outputs,
// so that it reads the activations once for four bands. While a block multiplies one chunk of 64
// inputs it decodes the tiles of the next one into shared memory, once for its kWarps * 8 rows. The
// grid is [bands, rows].
template <int kBits, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 16 / kWarps)
    pascal_product_kernel(const void* __restrict__ x, Tiles tiles, Epilogue epilogue) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 610
  using Inputs = DotOctets<1>;
  constexpr int kBands = 4, kSums = Inputs::kSums, kLanes = Inputs::kLanes;
  constexpr int kTiles = kBands * kGroupTiles, kOwnTiles = kTiles / kWarps;
  __shared__ uint2 codes[2][kTiles][32];
  __shared__ int total[kWarps][kBands * kSums][kLanes];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, first_band = blockIdx.x * kBands;
  const int first_row = (blockIdx.y * kWarps + warp) * Inputs::kRows;
  const int chunks = (tiles.columns + kGroupTiles - 1) / kGroupTiles;
  const LaneWindow<kBits> window(lane);
  Inputs inputs(x, tiles, first_row, epilogue.rows, lane);

  uint2 words[kOwnTiles];
  const auto fetch = [&](int chunk) {
#pragma unroll
    for (int j = 0; j < kOwnTiles; ++j) {
      const int at = warp + j * kWarps, band = first_band + at / kGroupTiles;
      const int column = chunk * kGroupTiles + at % kGroupTiles;
      // The inputs past the last tile are zero, whatever the codes for them.
      if (band < tiles.bands && column < tiles.columns) {
        words[j] = window.words(tiles.at(band, column));
      }
    }
  };
  const auto decode = [&](int chunk) {
#pragma unroll
    for (int j = 0; j < kOwnTiles; ++j) {
      codes[chunk % 2][warp + j * kWarps][lane] = window.codes(words[j]);
    }
  };
  int sums[kBands][kSums] = {};
  fetch(0);
  decode(0);
  fetch(1);
  for (int chunk = 0; chunk < chunks; ++chunk) {
    __syncthreads();
    decode(chunk + 1);
    fetch(chunk + 2);
    uint2 tile_codes[kBands][kGroupTiles];
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      tile_codes[i / kGroupTiles][i % kGroupTiles] = codes[chunk % 2][i][lane];
    }
    inputs.load(chunk);
    inputs.multiply_bands(sums, tile_codes);
  }
#pragma unroll
  for (int i = 0; i < kBands * kSums; ++i) {
    int sum = sums[i / kSums][i % kSums];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    if (lane % 4 == 0) total[warp][i][lane / 4] = sum;
  }
  __syncthreads();
#pragma unroll 1
  for (int i = lane; i < kBands * kSums * kLanes; i += 32) {
    const int at = i / kLanes, band = first_band + at / kSums;
    if (band >= tiles.bands) break;
    Inputs::finish(epilogue, first_row, band, at % kSums, i % kLanes, total[warp][at][i % kLanes]);
  }
#endif
}

__device__ __forceinline__ void copy_async(uint4* to, const uint4* from) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :
               : "r"(std::uint32_t(__cvta_generic_to_shared(to))), "l"(from));
#endif
}
__device__ __forceinline__ void commit_copies() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
#endif
}
__device__ __forceinline__ void wait_for_copies() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;");
#endif
}

// The product for many rows. A block computes kRowWarps * 64 rows of 64 outputs. While it
// multiplies one chunk of 64 inputs it decodes the tiles of the next one, once for all of its rows,
// and copies the packed tiles of the one after into shared memory. The grid is [rows, bands].
// The launch bounds keep a thread within 128 registers, so that a multiprocessor holds 16 warps.
// With kTileByTile a block takes less time if it has a multiprocessor for itself, and more if two
// share one.
template <int kBits, int kRowWarps, bool kTileByTile>
__global__ void __launch_bounds__(kRowWarps * 64, 8 / kRowWarps) staged_product_kernel(
    const uint4* __restrict__ x, Tiles tiles, int first_row, Epilogue epilogue) {
  constexpr int kBandWarps = 2, kWarps = kRowWarps * kBandWarps, kOctets = 8, kWarpBands = 2;
  constexpr int kBands = kBandWarps * kWarpBands, kUnits = format(kBits).tile_words() / 4;
  static_assert(format(kBits).tile_words() % 4 == 0, "tiles of 1.75 bits are no whole uint4");
  constexpr int kRowOctets = kRowWarps * kOctets;
  __shared__ uint4 raw[2][kBands][kGroupTiles][kUnits];
  __shared__ uint4 inputs[2][kRowOctets][32];
  __shared__ uint2 codes[2][kBands][kGroupTiles][32];
  const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  const int row_warp = warp % kRowWarps, band_warp = warp / kRowWarps;
  const int row = first_row + blockIdx.x * kRowOctets * kOctet, band = blockIdx.y * kBands;
  const int chunks = (tiles.columns + kGroupTiles - 1) / kGroupTiles;
  const int octets = (epilogue.rows + kOctet - 1) / kOctet;
  const LaneWindow<kBits> window(lane);
  const auto fetch_tiles = [&](int chunk) {
    for (int at = thread; at < kBands * kGroupTiles * kUnits; at += kWarps * 32) {
      const int b = at / kUnits / kGroupTiles, i = at / kUnits % kGroupTiles, unit = at % kUnits;
      const int column = chunk * kGroupTiles + i;
      if (band + b < tiles.bands && column < tiles.columns) {
        copy_async(&raw[chunk % 2][b][i][unit],
                   reinterpret_cast<const uint4*>(tiles.at(band + b, column)) + unit);
      }
    }
  };
  const auto fetch_inputs = [&](int chunk) {
    if (chunk >= chunks) return;
    for (int at = thread; at < kRowOctets * 32; at += kWarps * 32) {
      const int octet = row / kOctet + at / 32;
      if (octet < octets) {
        copy_async(&inputs[chunk % 2][at / 32][lane],
                   x + (std::size_t(octet) * chunks + chunk) * 32 + lane);
      }
    }
  };
  const auto decode = [&](int chunk) {
#pragma unroll
    for (int at = warp; at < kBands * kGroupTiles; at += kWarps) {
      const int b = at / kGroupTiles, i = at % kGroupTiles;
      codes[chunk % 2][b][i][lane] =
          window.codes(reinterpret_cast<const std::uint32_t*>(raw[chunk % 2][b][i]));
    }
  };
  fetch_tiles(0);
  commit_copies();
  wait_for_copies();
  __syncthreads();
  decode(0);
  fetch_tiles(1);
  fetch_inputs(0);
  commit_copies();
  int sums[kWarpBands][kOctets][4] = {};
  for (int chunk = 0; chunk < chunks; ++chunk) {
    wait_for_copies();
    __syncthreads();
    fetch_tiles(chunk + 2);
    fetch_inputs(chunk + 1);
    commit_copies();
    decode(chunk + 1);
#pragma unroll
    for (int i = 0; i < kGroupTiles; i += 2) {
      const auto inputs_of = [&](int o) {
        return reinterpret_cast<const uint2*>(
            &inputs[chunk % 2][row_warp * kOctets + o][lane])[i / 2];
      };
      if constexpr (kTileByTile) {
        uint2 values[kOctets];
#pragma unroll
        for (int o = 0; o < kOctets; ++o) values[o] = inputs_of(o);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          if (chunk * kGroupTiles + i + half >= tiles.columns) break;
#pragma unroll
          for (int b = 0; b < kWarpBands; ++b) {
            const uint2 tile = codes[chunk % 2][band_warp * kWarpBands + b][i + half][lane];
#pragma unroll
            for (int o = 0; o < kOctets; ++o) {
              multiply_tile(sums[b][o], tile, half == 0 ? values[o].x : values[o].y);
            }
          }
        }
        continue;
      }
      // The inputs past the last tile are zero, whatever the codes for them.
      // The codes of all bands first: the inputs of all octets would take more registers.
      uint2 tile_codes[kWarpBands][2];
#pragma unroll
      for (int b = 0; b < kWarpBands; ++b) {
        const auto& tile = codes[chunk % 2][band_warp * kWarpBands + b];
        tile_codes[b][0] = tile[i][lane];
        tile_codes[b][1] = tile[i + 1][lane];
      }
#pragma unroll
      for (int o = 0; o < kOctets; ++o) {
        const uint2 values = inputs_of(o);
#pragma unroll
        for (int b = 0; b < kWarpBands; ++b) {
          multiply_tiles(sums[b][o], tile_codes[b][0], tile_codes[b][1], values.x, values.y);
        }
      }
    }
  }
  // The sums pass through shared memory: stores straight from the registers would be unrolled, and
  // need more registers than the products.
  __syncthreads();
  int(*own)[32] = reinterpret_cast<int(*)[32]>(&inputs[0][0][0]) + warp * kOctets * 4;
  static_assert(sizeof(inputs) >= sizeof(int) * 32 * kOctets * 4 * kWarps);
#pragma unroll
  for (int b = 0; b < kWarpBands; ++b) {
    const int at = band + band_warp * kWarpBands + b;
#pragma unroll
    for (int i = 0; i < kOctets * 4; ++i) own[i][lane] = sums[b][i / 4][i % 4];
#pragma unroll 1
    for (int i = 0; i < kOctets * 4 && at < tiles.bands; ++i) {
      finish_sum(epilogue, row + (row_warp * kOctets + i / 4) * kOctet, at, lane, i % 4,
                 own[i][lane]);
    }
  }
}

// The tensor cores of Volta (7.0) multiply only binary16 matrices, eight lines of four values by
// four columns of eight, and add up the products in binary32. INT8 activations and a quarter of an
// INT8 code are exact in binary16. An instruction multiplies four pairs of operands for a warp. A
// line is an output of the tiles or a row of the activations, and a lane holds a quarter of the 16
// inputs of a line.
__device__ __forceinline__ int volta_line(int lane) { return lane % 4 + lane / 16 * 4; }
__device__ __forceinline__ int volta_quarter(int lane) { return lane / 4 % 4; }

// interleave_kernel for this order of the lanes.
__global__ void volta_interleave_kernel(const std::uint8_t* __restrict__ x,
                                        std::uint32_t* __restrict__ out, int rows, int inputs,
                                        int groups) {
  const int lane = threadIdx.x % 32, word = threadIdx.x / 32;
  const int block = blockIdx.x, octet = block / groups, group = block % groups;
  const int row = octet * kOctet + volta_line(lane);
  const int input = (group * kGroupTiles + word) * kTile + volta_quarter(lane) * 4;
  std::uint32_t value = 0;
  if (row < rows && input < inputs) {
    value = *reinterpret_cast<const std::uint32_t*>(x + std::size_t(row) * inputs + input);
  }
  out[std::size_t(block) * 32 * kGroupTiles + lane * kGroupTiles + word] = value;
}

// Adds the products of an 8x4 operand and a 4x8 operand to the sums of a lane.
__device__ __forceinline__ void volta_multiply(float (&sums)[8], uint2 a, uint2 b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(sums[0]), "+f"(sums[1]), "+f"(sums[2]), "+f"(sums[3]), "+f"(sums[4]), "+f"(sums[5]),
        "+f"(sums[6]), "+f"(sums[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#endif
}

__device__ __forceinline__ std::uint32_t add_halves(std::uint32_t a, std::uint32_t b) {
  std::uint32_t sum;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(sum) : "r"(a), "r"(b));
  return sum;
}

// Four INT8 values as binary16. 1536 + 128 + n has n + 128 in the low byte of its mantissa.
__device__ __forceinline__ uint2 bytes_to_halves(std::uint32_t bytes) {
  constexpr std::uint32_t kExponents = 0x66666666, kMinus1664 = 0xE680E680;
  bytes ^= 0x80808080;
  return make_uint2(add_halves(__byte_perm(bytes, kExponents, 0x4140), kMinus1664),
                    add_halves(__byte_perm(bytes, kExponents, 0x4342), kMinus1664));
}

// A quarter of the codes of four slots as binary16: code_of returns 384 + n / 4.
template <int kBits>
__device__ __forceinline__ uint2 code_halves(const std::uint32_t (&hashes)[4]) {
  constexpr std::uint32_t kMinus384 = 0xDE00DE00;
  return make_uint2(add_halves(two_codes<kBits>(hashes[0], hashes[1]), kMinus384),
                    add_halves(two_codes<kBits>(hashes[2], hashes[3]), kMinus384));
}

inline constexpr int kVoltaBands = 4;  // of 16 outputs, in a block of volta_product_kernel

// Shared memory of volta_product_kernel: codes and activations of two chunks, sums of all warps.
template <int kRowWarps>
struct VoltaShared {
  static constexpr int kOctets = 4;              // that a warp multiplies
  static constexpr int kSums = 2 * kOctets * 8;  // of a lane
  std::uint32_t codes[2][kVoltaBands][kGroupTiles][kTile][kTile / 2];
  uint2 inputs[2][kRowWarps * kOctets][kGroupTiles][32];
  int total[kRowWarps * kVoltaBands][kSums][8];
};

// The product for many rows on Volta. A block computes kRowWarps * 32 rows. While it multiplies one
// chunk of 64 inputs it brings the next one into shared memory as binary16. The activations are
// blocks of volta_interleave_kernel. The grid is [rows, bands].
template <int kBits, int kRowWarps>
__global__ void __launch_bounds__(kRowWarps * kVoltaBands * 32, 4 / kRowWarps)
    volta_product_kernel(const uint4* __restrict__ x, Tiles tiles, Epilogue epilogue) {
  using Shared = VoltaShared<kRowWarps>;
  constexpr int kOctets = Shared::kOctets, kSums = Shared::kSums;
  constexpr int kWarps = kRowWarps * kVoltaBands, kRowOctets = kRowWarps * kOctets;
  // The tiles and the blocks of activations of a chunk that a warp brings.
  constexpr int kOwnTiles = (kVoltaBands * kGroupTiles + kWarps - 1) / kWarps;
  constexpr int kOwnInputs = (kRowOctets + kWarps - 1) / kWarps;
  // A sum of binary32 numbers is exact up to 2^24 quarters: 1040 products of 127 * 127.
  constexpr int kExactChunks = 64;
  extern __shared__ __align__(16) char memory[];
  auto& shared = *reinterpret_cast<Shared*>(memory);
  const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  const int line = volta_line(lane), quarter = volta_quarter(lane);
  const int row_warp = warp % kRowWarps, band_warp = warp / kRowWarps;
  const int octet = blockIdx.x * kRowOctets, band = blockIdx.y * kVoltaBands;
  const int chunks = (tiles.columns + kGroupTiles - 1) / kGroupTiles;
  const int octets = (epilogue.rows + kOctet - 1) / kOctet;
  const LaneWindow<kBits> window(lane);
  for (int i = thread; i < kWarps * kSums * 8; i += kWarps * 32) (&shared.total[0][0][0])[i] = 0;

  uint2 words[kOwnTiles];
  uint4 values[kOwnInputs];
  const auto fetch = [&](int chunk) {
#pragma unroll
    for (int j = 0; j < kOwnTiles; ++j) {
      const int at = warp + j * kWarps, b = band + at / kGroupTiles;
      const int column = chunk * kGroupTiles + at % kGroupTiles;
      if (at < kVoltaBands * kGroupTiles && b < tiles.bands && column < tiles.columns) {
        words[j] = window.words(tiles.at(b, column));
      }
    }
#pragma unroll
    for (int j = 0; j < kOwnInputs; ++j) {
      const int o = octet + warp + j * kWarps;
      values[j] = uint4{};
      if (warp + j * kWarps < kRowOctets && o < octets && chunk < chunks) {
        values[j] = x[(std::size_t(o) * chunks + chunk) * 32 + lane];
      }
    }
  };
  const auto put = [&](int chunk) {
#pragma unroll
    for (int j = 0; j < kOwnTiles; ++j) {
      const int at = warp + j * kWarps;
      if (at >= kVoltaBands * kGroupTiles) continue;
      std::uint32_t low[4], high[4];
      window.hashes(words[j], low, high);
      uint2 halves[2] = {code_halves<kBits>(low), code_halves<kBits>(high)};
      if (chunk * kGroupTiles + at % kGroupTiles >= tiles.columns) halves[0] = halves[1] = uint2{};
      auto& tile = shared.codes[chunk % 2][at / kGroupTiles][at % kGroupTiles];
      // Half of the lanes store their two words in the other order: no two lanes meet in a bank.
      const int turn = lane / 16 * 4, column = lane % 4 ^ turn;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        tile[lane / 4 + i * 8][column] = turn ? halves[i].y : halves[i].x;
        tile[lane / 4 + i * 8][column ^ 4] = turn ? halves[i].x : halves[i].y;
      }
    }
#pragma unroll
    for (int j = 0; j < kOwnInputs; ++j) {
      if (warp + j * kWarps >= kRowOctets) continue;
      auto& own = shared.inputs[chunk % 2][warp + j * kWarps];
#pragma unroll
      for (int i = 0; i < kGroupTiles; ++i) own[i][lane] = bytes_to_halves(part_of(values[j], i));
    }
  };

  float sums[2][kOctets][8] = {};
  const auto flush = [&] {
#pragma unroll
    for (int i = 0; i < kSums; ++i) {
      float& exact = sums[i / (kOctets * 8)][i / 8 % kOctets][i % 8];
      int sum = __float2int_rn(exact * 4.0f);
      sum += __shfl_xor_sync(0xffffffffu, sum, 4);
      sum += __shfl_xor_sync(0xffffffffu, sum, 8);
      if (quarter == 0) shared.total[warp][i][line] += sum;
      exact = 0.0f;
    }
  };
  fetch(0);
  put(0);
  fetch(1);
  for (int chunk = 0; chunk < chunks; ++chunk) {
    __syncthreads();
    put(chunk + 1);
    fetch(chunk + 2);
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      const auto& tile = shared.codes[chunk % 2][band_warp][i];
      const uint2 codes[2] = {*reinterpret_cast<const uint2*>(&tile[line][quarter * 2]),
                              *reinterpret_cast<const uint2*>(&tile[line + 8][quarter * 2])};
#pragma unroll
      for (int o = 0; o < kOctets; ++o) {
        const uint2 inputs = shared.inputs[chunk % 2][row_warp * kOctets + o][i][lane];
        volta_multiply(sums[0][o], codes[0], inputs);
        volta_multiply(sums[1][o], codes[1], inputs);
      }
    }
    if (chunk % kExactChunks == kExactChunks - 1) flush();
  }
  flush();
  __syncthreads();
  // Sum i of a pair of operands is output (i & 2) + lane % 2, row (i & 1) + lane % 4 / 2 * 2, each
  // plus 4 for the upper lanes and sums.
  const int own = band + band_warp, pair = lane % 8;
#pragma unroll 1
  for (int j = 0; j < kSums / 4 && own < tiles.bands; ++j) {
    const int at = j * 4 + lane / 8, i = at % 8, o = octet + row_warp * kOctets + at / 8 % kOctets;
    epilogue(o * kOctet + (i & 4) + (pair & 2) + (i & 1),
             own * kTile + at / (kOctets * 8) * 8 + (pair & 1) + (i & 2) + (pair & 4),
             shared.total[warp][at][pair]);
  }
}

}  // namespace orbitquant::stq::cuda
