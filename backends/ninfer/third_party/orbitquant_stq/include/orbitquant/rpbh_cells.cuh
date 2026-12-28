// Device functions that run the stages of a Hadamard transform on values in registers. The header
// defines no kernel, so that several .cu files of a program can use it.
//
// A CUDA block holds a whole row. A thread has 2^kCellBits cells of kCell (1, 2 or 4)
// consecutive values. A stage of the transform combines values that differ in one bit of the index,
// and that bit must be in the registers: every kCellBits stages the cells move through shared
// memory. Wide cells take fewer accesses. Narrow ones spread a row over more threads, which is
// faster for short rows.
#pragma once

#include "orbitquant/stq_format.h"

namespace orbitquant::stq::cuda {

inline constexpr int kCellBits = 3;
inline constexpr int kRegisterStages = 14;  // of the largest Hadamard block

ORBITQUANT_STQ_HD constexpr int cell_stages(int cell) { return cell / 2; }

// The most threads for a row that the launch bounds of every kernel allow.
ORBITQUANT_STQ_HD constexpr int max_register_threads(int cell) {
  return cell == 4 ? 1024 : cell == 2 ? 768 : 512;
}

// Threads for a row: whole warps, so that some values may lie past its end. They are zeros.
ORBITQUANT_STQ_HD constexpr std::int64_t register_threads(std::int64_t dim, int cell) {
  const std::int64_t warp_values = std::int64_t(32 * cell) << kCellBits;
  return (dim + warp_values - 1) / warp_values * 32;
}

template <int kCell>
struct CellType;
template <>
struct CellType<1> {
  using type = float;
};
template <>
struct CellType<2> {
  using type = float2;
};
template <>
struct CellType<4> {
  using type = float4;
};

template <int kCell>
__device__ __forceinline__ void store_cell(float* shared, int byte, const float* v) {
  auto* cell = reinterpret_cast<typename CellType<kCell>::type*>(
      reinterpret_cast<char*>(shared) + byte);
  if constexpr (kCell == 1) *cell = v[0];
  if constexpr (kCell == 2) *cell = float2{v[0], v[1]};
  if constexpr (kCell == 4) *cell = float4{v[0], v[1], v[2], v[3]};
}

template <int kCell>
__device__ __forceinline__ void load_cell(const float* shared, int byte, float* v) {
  const auto cell = *reinterpret_cast<const typename CellType<kCell>::type*>(
      reinterpret_cast<const char*>(shared) + byte);
  if constexpr (kCell == 1) {
    v[0] = cell;
  } else {
    v[0] = cell.x;
    v[1] = cell.y;
  }
  if constexpr (kCell == 4) {
    v[2] = cell.z;
    v[3] = cell.w;
  }
}

// The index of cell r of this thread while its registers hold the index bits from `shift` on.
__device__ __forceinline__ int cell_index(int r, int shift) {
  const int thread = threadIdx.x;
  return ((thread >> shift) << (shift + kCellBits)) + (r << shift) + (thread & ((1 << shift) - 1));
}

// The place of a cell in shared memory after a pass from bit kFrom. The lanes of a warp write to
// different banks, and so they read. cell_place(a ^ b) = cell_place(a) ^ cell_place(b).
template <int kFrom>
__device__ __forceinline__ int cell_place(int index) {
  return index ^ ((index >> kCellBits) & 31 & -(1 << kFrom));
}

// The first index bit in the registers after the pass to bit `to`, for a transform of `stages`
// stages on the cells. The last pass between warps goes no further than it must: a row is a
// multiple of the Hadamard block, but perhaps not of a longer unit.
__device__ __forceinline__ int cell_shift(int to, int stages) {
  return to <= 5 || stages - kCellBits > to ? to : stages - kCellBits;
}

// The same after the last pass. There is always one: it brings neighbors into the lanes of a warp.
__device__ __forceinline__ int last_cell_shift(int stages) {
  int to = kCellBits;
  while (to + kCellBits < stages) to += kCellBits;
  return cell_shift(to, stages);
}

// Stages `first` to `stages` - 1 of the transform on the index bits of v, from narrow to wide.
template <int kValues>
__device__ __forceinline__ void register_stages(float (&v)[kValues], int first, int stages) {
#pragma unroll
  for (int stage = 0; 1 << stage < kValues; ++stage) {
    if (stage < first || stage >= stages) continue;
    const int width = 1 << stage;
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      if (i & width) continue;
      const float left = v[i], right = v[i + width];
      v[i] = left + right;
      v[i + width] = left - right;
    }
  }
}

// Moves the cells so that the registers hold the index bits after bit kFrom + 2, runs their stages,
// and goes on with the next bits. `stages` counts the stages on cells.
template <int kCell, int kFrom>
__device__ __forceinline__ void register_passes(float (&v)[kCell << kCellBits], float* shared,
                                                int stages) {
  constexpr int kTo = kFrom + kCellBits, kBytes = kCell * 4, kInCell = cell_stages(kCell);
  if constexpr (kTo < kRegisterStages - kInCell) {
    if (kFrom > 0 && stages <= kTo) return;
    const int shift = cell_shift(kTo, stages);
    const int to = cell_place<kFrom>(cell_index(0, kFrom)) * kBytes;
    const int from = cell_place<kFrom>(cell_index(0, shift)) * kBytes;
#pragma unroll
    for (int r = 0; r < 1 << kCellBits; ++r) {
      store_cell<kCell>(shared, to ^ cell_place<kFrom>(r << kFrom) * kBytes, v + r * kCell);
    }
    // Up to bit 5 the cells stay in their warp.
    if (kTo <= 5) {
      __syncwarp();
    } else {
      __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 1 << kCellBits; ++r) {
      load_cell<kCell>(shared, from ^ cell_place<kFrom>(r << shift) * kBytes, v + r * kCell);
    }
    // The next pass overwrites cells that other threads may still have to read.
    if (kTo <= 5) {
      __syncwarp();
    } else if (stages > kTo + kCellBits) {
      __syncthreads();
    }
    register_stages(v, kTo - shift + kInCell, stages - shift + kInCell);
    register_passes<kCell, kTo>(v, shared, stages);
  }
}

template <int kCell>
__device__ __forceinline__ void register_transform(float (&v)[kCell << kCellBits], float* shared,
                                                   int stages) {
  register_stages(v, 0, stages);
  register_passes<kCell, 0>(v, shared, stages - cell_stages(kCell));
}

// The codes of the values that the registers hold after the last pass: the low 8 bits of each count.
// Calls store(index, word) with words of four codes and the index of the first of them.
template <int kCell, typename Store>
__device__ __forceinline__ void store_codes(const int (&code)[kCell << kCellBits], int shift,
                                            Store store) {
  // Neighboring lanes hold neighboring cells. 4 / kCell of them exchange codes until each lane has
  // words of four consecutive ones.
  const int lane = threadIdx.x % 32, own = lane % (4 / kCell);
  const std::uint32_t halves = lane & (2 / kCell) ? 0x3276u : 0x5410u;
  const std::uint32_t bytes = lane & 1 ? 0x3715u : 0x6240u;
#pragma unroll
  for (int i = 0; i < (kCell << kCellBits) / 4; ++i) {
    const int* c = code + i * 4;
    std::uint32_t word =
        __byte_perm(__byte_perm(c[0], c[1], 0x40), __byte_perm(c[2], c[3], 0x40), 0x5410);
    if (kCell < 4) {
      word = __byte_perm(word, __shfl_xor_sync(0xffffffffu, word, 2 / kCell), halves);
    }
    if (kCell < 2) word = __byte_perm(word, __shfl_xor_sync(0xffffffffu, word, 1), bytes);
    store((cell_index(i * (4 / kCell) + own, shift) - own) * kCell, word);
  }
}

}  // namespace orbitquant::stq::cuda
