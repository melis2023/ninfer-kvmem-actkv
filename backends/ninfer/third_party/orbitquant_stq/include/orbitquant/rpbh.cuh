// CUDA kernels of the RPBH rotation (random permutation, random signs, block Hadamard transform)
// and of the activations that OrbitQuant quantizes in the rotated basis.
//
// Two sets of kernels write the same bits. register_rotate_kernel and register_quantize_kernel hold
// a whole row in the registers of one CUDA block. The others take what these cannot: wider rows,
// and memory without their alignment. There a CUDA block rotates `part` columns of one row in
// shared memory, rotation_shared_bytes(part) of it: the whole row where it fits.
#pragma once

#include "orbitquant/kernel_values.cuh"
#include "orbitquant/rpbh_cells.cuh"

namespace orbitquant::stq::cuda {

inline constexpr int kRotationThreads = 256;
inline constexpr int kMaxLevels = 64;

// One RPBH rotation: column i of the output of a block starts from signs[i] * x[permutation[i]].
struct Rotation {
  const int* permutation;       // [dim]
  const signed char* signs;     // [dim], 1 or -1
  int dim;                      // a multiple of the block and of 8
  int part;                     // dim, or fewer columns: a multiple of the block and of 8
  int stages;                   // log2 of the block
  float normalization;          // 1 / sqrt(block)
};

// The columns from `first` on that one CUDA block makes.
__device__ __forceinline__ Rotation part_from(const Rotation& r, int first) {
  const int left = r.dim - first, columns = left < r.part ? left : r.part;
  return Rotation{r.permutation + first, r.signs + first, columns, columns, r.stages,
                  r.normalization};
}

// Lloyd-Max codebook of the activations as INT8 codes; no codebook means one absmax scale per row.
struct ActivationCodebook {
  const float* boundaries;     // [levels - 1], ascending
  const signed char* codes;    // [levels]
  int levels;                  // a power of two up to kMaxLevels, or 0
  float eps;
};

ORBITQUANT_STQ_HD constexpr std::size_t rotation_shared_bytes(std::int64_t dim) {
  return std::size_t(dim) * 4 + kRotationThreads * 4;
}

// log2(kRadix) stages of the transform for values in registers. The stages run from narrow to wide,
// so the result has the bits of a transform that runs them one by one.
template <int kRadix>
__device__ __forceinline__ void butterflies(float (&v)[kRadix]) {
#pragma unroll
  for (int width = 1; width < kRadix; width *= 2) {
#pragma unroll
    for (int i = 0; i < kRadix; ++i) {
      if (i & width) continue;
      const float left = v[i], right = v[i + width];
      v[i] = left + right;
      v[i + width] = left - right;
    }
  }
}

template <int kRadix>
__device__ __forceinline__ void transform_pass(float* values, int dim, int stage) {
  const int distance = 1 << stage;
  for (int unit = threadIdx.x; unit < dim / kRadix; unit += kRotationThreads) {
    const int first = (unit >> stage) * (distance * kRadix) + (unit & (distance - 1));
    float v[kRadix];
#pragma unroll
    for (int i = 0; i < kRadix; ++i) v[i] = values[first + i * distance];
    butterflies(v);
#pragma unroll
    for (int i = 0; i < kRadix; ++i) values[first + i * distance] = v[i];
  }
  __syncthreads();
}

// Leaves the transform of a row, without its normalization, in `values`. Returns this thread's
// share of the squared norm of the row.
__device__ __forceinline__ float rotate_row(const Rotation& r, const void* x, ValueType type,
                                            std::size_t row_start, float* values) {
  float squares = 0.0f;
  // The first stages run on the way into shared memory.
  const int first_stages = r.stages < 3 ? 0 : 3;
  for (int unit = threadIdx.x; unit < r.dim / 8; unit += kRotationThreads) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int at = unit * 8 + i;
      v[i] = load(x, type, row_start + r.permutation[at]) * float(r.signs[at]);
      squares = __fmaf_rn(v[i], v[i], squares);
    }
    if (first_stages == 3) butterflies(v);
#pragma unroll
    for (int i = 0; i < 8; ++i) values[unit * 8 + i] = v[i];
  }
  __syncthreads();
  int stage = first_stages;
  for (; stage + 3 <= r.stages; stage += 3) transform_pass<8>(values, r.dim, stage);
  if (r.stages - stage == 2) transform_pass<4>(values, r.dim, stage);
  if (r.stages - stage == 1) transform_pass<2>(values, r.dim, stage);
  return squares;
}

// Combines one value of every thread; all threads get the result.
template <typename Combine>
__device__ __forceinline__ float reduce(float value, float* scratch, Combine combine) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2) {
    value = combine(value, __shfl_xor_sync(0xffffffffu, value, step));
  }
  if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = value;
  __syncthreads();
  value = scratch[0];
#pragma unroll
  for (int w = 1; w < kRotationThreads / 32; ++w) value = combine(value, scratch[w]);
  __syncthreads();
  return value;
}

// x [rows, dim] times the rotation, in the type of x. The grid is [rows, parts].
__global__ void rotate_kernel(const void* __restrict__ x, void* __restrict__ out, ValueType type,
                              Rotation whole) {
  extern __shared__ __align__(16) float shared[];
  const int first = blockIdx.y * whole.part;
  const Rotation rotation = part_from(whole, first);
  const std::size_t row = std::size_t(blockIdx.x) * whole.dim;
  rotate_row(rotation, x, type, row, shared);
  for (int at = threadIdx.x; at < rotation.dim; at += kRotationThreads) {
    store(out, type, row + first + at, shared[at] * rotation.normalization);
  }
}

// Largest value of a rotated row or part of a row; all threads get it.
__device__ __forceinline__ float find_peak(const Rotation& rotation, const float* values,
                                           float* scratch) {
  float peak = 0.0f;
  for (int at = threadIdx.x; at < rotation.dim; at += kRotationThreads) {
    peak = fmaxf(peak, fabsf(values[at] * rotation.normalization));
  }
  return reduce(peak, scratch, [](float a, float b) { return fmaxf(a, b); });
}

__device__ __forceinline__ float absmax_scale(float peak) {
  return __fdiv_rn(fmaxf(peak, 1e-12f), 127.0f);
}

// The scales of rows that do not fit into shared memory, with the bits that quantize_kernel finds
// for a whole row. norm_kernel: one CUDA block per row.
__global__ void norm_kernel(const void* __restrict__ x, ValueType type, Rotation rotation,
                            float* __restrict__ scales) {
  __shared__ float scratch[kRotationThreads / 32];
  const std::size_t row = std::size_t(blockIdx.x) * rotation.dim;
  float squares = 0.0f;
  for (int unit = threadIdx.x; unit < rotation.dim / 8; unit += kRotationThreads) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = load(x, type, row + rotation.permutation[unit * 8 + i]);
      squares = __fmaf_rn(value, value, squares);
    }
  }
  squares = reduce(squares, scratch, [](float a, float b) { return a + b; });
  if (threadIdx.x == 0) scales[blockIdx.x] = __fsqrt_rn(squares);
}

// The largest value of every row, in memory that starts as zeros. The grid is [rows, parts].
// Positive floats have the order of their bits.
__global__ void peak_kernel(const void* __restrict__ x, ValueType type, Rotation whole,
                            float* __restrict__ peaks) {
  extern __shared__ __align__(16) float shared[];
  const Rotation rotation = part_from(whole, blockIdx.y * whole.part);
  rotate_row(rotation, x, type, std::size_t(blockIdx.x) * whole.dim, shared);
  const float peak = find_peak(rotation, shared, shared + rotation.dim);
  if (threadIdx.x == 0) {
    atomicMax(reinterpret_cast<unsigned*>(peaks) + blockIdx.x, __float_as_uint(peak));
  }
}

__global__ void peak_scale_kernel(float* scales, int rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) scales[row] = absmax_scale(scales[row]);
}

// Rotates the rows of x and quantizes them to INT8. With a codebook `scales` gets the norm of every
// row and the codes are those of the normalized row; without one it gets max|row| / 127. The grid is
// [rows, parts]; with more than one part `scales` must hold these values already.
__global__ void quantize_kernel(const void* __restrict__ x, ValueType type, Rotation whole,
                                ActivationCodebook codebook, std::uint32_t* __restrict__ out,
                                float* __restrict__ scales) {
  extern __shared__ __align__(16) float shared[];
  __shared__ float boundaries[kMaxLevels];
  __shared__ signed char codes[kMaxLevels];
  const int first = blockIdx.y * whole.part;
  const Rotation rotation = part_from(whole, first);
  const std::size_t row_start = std::size_t(blockIdx.x) * whole.dim;
  float* scratch = shared + rotation.dim;
  const int thread = threadIdx.x, levels = codebook.levels;
  if (thread < levels) {
    codes[thread] = codebook.codes[thread];
    if (thread + 1 < levels) boundaries[thread] = codebook.boundaries[thread];
  }
  const float squares = rotate_row(rotation, x, type, row_start, shared);
  float scale;
  if (whole.part < whole.dim) {
    scale = scales[blockIdx.x];
  } else {
    scale = levels > 0
                ? __fsqrt_rn(reduce(squares, scratch, [](float a, float b) { return a + b; }))
                : absmax_scale(find_peak(rotation, shared, scratch));
    if (thread == 0) scales[blockIdx.x] = scale;
  }
  const float factor = levels > 0 ? rotation.normalization / (scale + codebook.eps) : 0.0f;
  std::uint32_t* row = out + (row_start + first) / 4;
  for (int word = thread; word < rotation.dim / 4; word += kRotationThreads) {
    std::uint32_t value = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int code;
      if (levels > 0) {
        const float at = shared[word * 4 + i] * factor;
        int index = 0;
        for (int step = levels / 2; step > 0; step /= 2) {
          if (at > boundaries[index + step - 1]) index += step;
        }
        code = codes[index];
      } else {
        const float at = rintf(__fdiv_rn(shared[word * 4 + i] * rotation.normalization, scale));
        code = int(fminf(fmaxf(at, -127.0f), 127.0f));
      }
      value |= std::uint32_t(code & 255) << (8 * i);
    }
    row[word] = value;
  }
}

ORBITQUANT_STQ_HD constexpr std::size_t register_shared_bytes(std::int64_t dim, int cell) {
  return (std::size_t(register_threads(dim, cell) * cell << kCellBits) + kRotationThreads / 32) * 4;
}

__device__ __forceinline__ int part_of(int4 values, int i) {
  return i == 0 ? values.x : i == 1 ? values.y : i == 2 ? values.z : values.w;
}

// The values of a row, permuted and with their signs. Thread t gets kValues from t * kValues on.
template <int kValues>
__device__ __forceinline__ void load_permuted(const Rotation& r, const void* x, ValueType type,
                                              std::size_t row_start, float* shared,
                                              float (&v)[kValues]) {
  const int thread = threadIdx.x, threads = blockDim.x, first = thread * kValues;
  int4 from[kValues / 4];
  uint2 signs[kValues / 8];
#pragma unroll
  for (int i = 0; i < kValues / 4; ++i) {
    const auto* at = reinterpret_cast<const int4*>(r.permutation + first) + i;
    from[i] = first + i * 4 < r.dim ? *at : int4{};
  }
#pragma unroll
  for (int i = 0; i < kValues / 8; ++i) {
    const auto* at = reinterpret_cast<const uint2*>(r.signs + first) + i;
    signs[i] = first + i * 8 < r.dim ? *at : uint2{};
  }
  // Shared memory serves the permuted reads faster.
  const int width = value_bytes(type), units = r.dim * width / 16;
  const auto* row = reinterpret_cast<const uint4*>(static_cast<const char*>(x) + row_start * width);
  auto* copy = reinterpret_cast<uint4*>(shared);
  uint4 unit[kValues / 4];
#pragma unroll
  for (int i = 0; i < kValues / 4; ++i) {
    if (thread + i * threads < units) unit[i] = row[thread + i * threads];
  }
#pragma unroll
  for (int i = 0; i < kValues / 4; ++i) {
    if (thread + i * threads < units) copy[thread + i * threads] = unit[i];
  }
  __syncthreads();
  if (type == ValueType::kFloat32) {
#pragma unroll
    for (int i = 0; i < kValues; ++i) v[i] = shared[part_of(from[i / 4], i % 4)];
  } else if (type == ValueType::kBfloat16) {
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      v[i] = load(shared, ValueType::kBfloat16, part_of(from[i / 4], i % 4));
    }
  } else {
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      v[i] = load(shared, ValueType::kFloat16, part_of(from[i / 4], i % 4));
    }
  }
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    const std::uint32_t four = i % 8 < 4 ? signs[i / 8].x : signs[i / 8].y;
    const std::uint32_t sign = (four << (24 - i % 4 * 8)) & 0x80000000u;
    v[i] = first + i / 8 * 8 < r.dim ? __uint_as_float(__float_as_uint(v[i]) ^ sign) : 0.0f;
  }
  __syncthreads();
}

// The squared norm of the row, in all threads. It adds in the order of rotate_row and `reduce`:
// 256 sums, each over 8 values out of 2048, and then their sum. `sums` is room for 256 values.
template <int kValues>
__device__ __forceinline__ float squared_norm(const float (&v)[kValues], float* sums,
                                              float* scratch) {
  constexpr int kSums = kRotationThreads, kTurnThreads = kSums * 8 / kValues;
  const int thread = threadIdx.x, threads = blockDim.x, lane = thread % 32;
  for (int turn = 0; turn * kTurnThreads < threads; ++turn) {
    if (thread / kTurnThreads == turn) {
#pragma unroll
      for (int i = 0; i < kValues / 8; ++i) {
        float* sum = &sums[thread % kTurnThreads * (kValues / 8) + i];
        float squares = turn == 0 ? 0.0f : *sum;
#pragma unroll
        for (int j = 0; j < 8; ++j) squares = __fmaf_rn(v[i * 8 + j], v[i * 8 + j], squares);
        *sum = squares;
      }
    }
    __syncthreads();
  }
  for (int w = thread / 32; w < kSums / 32; w += threads / 32) {
    float sum = w * 32 + lane < threads * kValues / 8 ? sums[w * 32 + lane] : 0.0f;
#pragma unroll
    for (int step = 16; step > 0; step /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, step);
    if (lane == 0) scratch[w] = sum;
  }
  __syncthreads();
  float sum = scratch[0];
#pragma unroll
  for (int w = 1; w < kSums / 32; ++w) sum += scratch[w];
  return sum;
}

// Writes the values that the registers hold after the last pass, a cell with one instruction. With
// one for each value a warp would write 2 of every 2 * kCell bytes, which the L2 cache of Volta
// takes at a lower rate.
template <int kCell, ValueType kType>
__device__ __forceinline__ void store_row(void* out, const Rotation& r,
                                          const float (&v)[kCell << kCellBits]) {
  const int shift = last_cell_shift(r.stages - cell_stages(kCell));
#pragma unroll
  for (int i = 0; i < 1 << kCellBits; ++i) {
    const int at = cell_index(i, shift) * kCell;
    if (at >= r.dim) continue;
    float cell[kCell];
#pragma unroll
    for (int j = 0; j < kCell; ++j) cell[j] = v[i * kCell + j] * r.normalization;
    if constexpr (kType == ValueType::kFloat32) {
      store_cell<kCell>(static_cast<float*>(out) + at, 0, cell);
    } else {
      auto* to = static_cast<unsigned short*>(out) + at;
      const auto pair = [&](int j) {
        return half_bits(kType, cell[j]) | std::uint32_t(half_bits(kType, cell[j + 1])) << 16;
      };
      if constexpr (kCell == 1) *to = half_bits(kType, cell[0]);
      if constexpr (kCell == 2) *reinterpret_cast<std::uint32_t*>(to) = pair(0);
      if constexpr (kCell == 4) *reinterpret_cast<uint2*>(to) = uint2{pair(0), pair(2)};
    }
  }
}

// Writes the values of a row one by one instead of in cells.
template <int kCell>
__device__ __forceinline__ void store_values(void* out, ValueType type, std::size_t row,
                                             const Rotation& r,
                                             const float (&v)[kCell << kCellBits]) {
  const int shift = last_cell_shift(r.stages - cell_stages(kCell));
#pragma unroll
  for (int i = 0; i < 1 << kCellBits; ++i) {
    const int at = cell_index(i, shift) * kCell;
    if (at >= r.dim) continue;
#pragma unroll
    for (int j = 0; j < kCell; ++j) {
      store(out, type, row + at + j, v[i * kCell + j] * r.normalization);
    }
  }
}

// rotate_kernel for whole rows. The grid is [rows], with register_threads threads. kCells: whether
// a store takes a cell or a single value.
template <int kCell, bool kCells>
__global__ void __launch_bounds__(1024, 1) register_rotate_kernel(
    const void* __restrict__ x, void* __restrict__ out, ValueType type, Rotation r) {
  extern __shared__ __align__(16) float shared[];
  float v[kCell << kCellBits];
  const std::size_t row = std::size_t(blockIdx.x) * r.dim;
  load_permuted(r, x, type, row, shared, v);
  register_transform<kCell>(v, shared, r.stages);
  if constexpr (!kCells) {
    store_values<kCell>(out, type, row, r, v);
  } else {
    out = static_cast<char*>(out) + row * value_bytes(type);
    if (type == ValueType::kBfloat16) {
      store_row<kCell, ValueType::kBfloat16>(out, r, v);
    } else if (type == ValueType::kFloat16) {
      store_row<kCell, ValueType::kFloat16>(out, r, v);
    } else {
      store_row<kCell, ValueType::kFloat32>(out, r, v);
    }
  }
}

// a / b with the bits of __fdiv_rn: two corrections of a quotient round it like the exact one if
// `inverse` is 1 / b, rounded (Markstein). For an infinite b, whose inverse is 0, the result is 0,
// or NaN if a is not finite.
__device__ __forceinline__ float divide(float a, float b, float inverse) {
  float quotient = a * inverse;
  if (inverse > 0.0f) {
    quotient = __fmaf_rn(__fmaf_rn(-quotient, b, a), inverse, quotient);
    quotient = __fmaf_rn(__fmaf_rn(-quotient, b, a), inverse, quotient);
  }
  return quotient;
}

// The launch bounds of the kernel below for cells of one or two values: 40 registers a thread, so
// that a multiprocessor holds more rows. Turing (7.5) has registers for all threads that it runs.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
inline constexpr int kQuantizeThreads = 1024, kQuantizeBlocks = 1;
#else
inline constexpr int kQuantizeThreads = 768, kQuantizeBlocks = 2;
#endif

// quantize_kernel for whole rows. The grid is [rows], with register_threads threads. kWide: whether
// these may be more than max_register_threads, up to 1024. It is for cells of two values.
template <int kCell, bool kCodebook, bool kWide = false>
__global__ void __launch_bounds__(kCell == 4 || kWide ? 1024 : kQuantizeThreads,
                                  kCell == 4 || kWide ? 1 : kQuantizeBlocks)
    register_quantize_kernel(const void* __restrict__ x, ValueType type, Rotation r,
                             ActivationCodebook codebook, std::uint32_t* __restrict__ out,
                             float* __restrict__ scales) {
  constexpr int kValues = kCell << kCellBits;
  extern __shared__ __align__(16) float shared[];
  __shared__ float boundaries[kMaxLevels];
  __shared__ signed char codes[kMaxLevels];
  float* scratch = shared + blockDim.x * kValues;
  const int thread = threadIdx.x, lane = thread % 32, levels = codebook.levels;
  const std::size_t row = std::size_t(blockIdx.x) * r.dim;
  if (kCodebook) {
    for (int i = thread; i < levels; i += blockDim.x) {
      codes[i] = codebook.codes[i];
      if (i + 1 < levels) boundaries[i] = codebook.boundaries[i];
    }
  } else if (thread == 0) {
    scratch[0] = 0.0f;
  }
  float v[kValues];
  int code[kValues];  // the low 8 bits count
  load_permuted(r, x, type, row, shared, v);
  if (kCodebook) {
    const float scale = __fsqrt_rn(squared_norm(v, shared, scratch));
    register_transform<kCell>(v, shared, r.stages);
    if (thread == 0) scales[blockIdx.x] = scale;
    const float factor = r.normalization / (scale + codebook.eps);
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      v[i] *= factor;
      code[i] = 0;
    }
    for (int step = levels / 2; step > 0; step /= 2) {
#pragma unroll
      for (int i = 0; i < kValues; ++i) {
        if (v[i] > boundaries[code[i] + step - 1]) code[i] += step;
      }
    }
#pragma unroll
    for (int i = 0; i < kValues; ++i) code[i] = codes[code[i]];
  } else {
    register_transform<kCell>(v, shared, r.stages);
    float peak = 0.0f;
#pragma unroll
    for (int i = 0; i < kValues; ++i) peak = fmaxf(peak, fabsf(v[i]));
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    }
    // Positive floats have the order of their bits.
    if (lane == 0) atomicMax(reinterpret_cast<unsigned*>(scratch), __float_as_uint(peak));
    __syncthreads();
    // The bits of absmax_scale.
    peak = fmaxf(scratch[0] * r.normalization, 1e-12f);
    const bool finite = peak < __uint_as_float(0x7F800000u);
    const float scale = finite ? divide(peak, 127.0f, 1.0f / 127.0f) : peak;
    if (thread == 0) scales[blockIdx.x] = scale;
    const float inverse = __frcp_rn(scale);
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      // The sum rounds to an integer, ties to even, in the low bits of the float. NaN gives -127.
      const float at = fmaxf(divide(v[i] * r.normalization, scale, inverse), -127.0f);
      code[i] = __float_as_int(at + 12582912.0f);
    }
  }
  const int shift = last_cell_shift(r.stages - cell_stages(kCell));
  store_codes<kCell>(code, shift, [&](int at, std::uint32_t word) {
    if (at < r.dim) out[(row + at) / 4] = word;
  });
}

}  // namespace orbitquant::stq::cuda
