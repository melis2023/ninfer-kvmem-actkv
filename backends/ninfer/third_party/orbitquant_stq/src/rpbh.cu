#include "orbitquant/rpbh_cuda.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "gpu.h"
#include "orbitquant/rpbh.cuh"

namespace orbitquant::stq::cuda {
namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("RPBH rotation: ") + cudaGetErrorString(status));
  }
}

// Shared memory that the quantize kernels declare themselves.
constexpr std::size_t kStaticBytes = kMaxLevels * 5;

std::size_t shared_limit() { return std::size_t(current_gpu(check).shared) - kStaticBytes; }

// Every device has 48 KiB of shared memory for a CUDA block. A kernel has to ask for more.
constexpr std::size_t kCommonShared = 48 * 1024 - kStaticBytes;

bool fits(std::size_t bytes) { return bytes <= kCommonShared || bytes <= shared_limit(); }

// Columns of a row that a CUDA block rotates: all of them, or as many whole Hadamard blocks as fit
// into the shared memory. 0 if there is no room for one.
std::int64_t part_columns(std::int64_t dim, std::int64_t block) {
  const std::int64_t unit = std::max<std::int64_t>(block, 8);
  std::int64_t part = dim;
  if (!fits(rotation_shared_bytes(part))) {
    const std::size_t overhead = rotation_shared_bytes(0);
    part = std::int64_t((shared_limit() - overhead) / sizeof(float)) / unit * unit;
  }
  return part;
}

bool valid_block(std::int64_t dim, std::int64_t block) {
  return dim > 0 && dim % 8 == 0 && block > 0 && (block & (block - 1)) == 0 && dim % block == 0;
}

Rotation view(const RotationTables& r) {
  if (!valid_block(r.dim, r.block)) {
    throw std::invalid_argument("an RPBH block is a power of two that divides the dimension");
  }
  int stages = 0;
  while ((std::int64_t(1) << stages) < r.block) ++stages;
  const std::int64_t part = part_columns(r.dim, r.block);
  if (part == 0) {
    throw std::runtime_error("RPBH rotation: a Hadamard block does not fit into shared memory");
  }
  return Rotation{r.permutation, reinterpret_cast<const signed char*>(r.signs), int(r.dim),
                  int(part),     stages, float(1.0 / std::sqrt(double(r.block)))};
}

// A kernel has to ask for more than 48 KiB of shared memory. The request is always the same, because
// another thread may be between its own request and its launch.
template <typename Kernel>
void reserve(Kernel* kernel, std::size_t bytes) {
  if (bytes > kCommonShared) {
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               int(shared_limit())));
  }
}

dim3 row_parts(std::int64_t rows, const Rotation& r) {
  return dim3(unsigned(rows), unsigned((r.dim + r.part - 1) / r.part));
}

bool is_aligned(const void* data, std::uintptr_t bytes) {
  return reinterpret_cast<std::uintptr_t>(data) % bytes == 0;
}

enum class Call { kRotate, kAbsmax, kCodebook };

// Whether cells of one value are faster than cells of two. They give a short row more threads. When
// a multiprocessor has several rows at a time it is busy anyway, and wider cells take fewer
// accesses. Turing keeps the narrow ones, and so do short rows with a codebook.
bool narrow_cells(Call call, std::int64_t dim, std::int64_t rows) {
  if (dim >= 4096) return false;
  if (rows <= 64 || dim < 1024) return true;
  const Gpu& gpu = current_gpu(check);
  if (gpu.generation == 75 || (dim < 2048 && call == Call::kCodebook)) return true;
  // Rows this long gain only with a codebook, or as absmax on RTX 4090 and 5090.
  if (dim >= 2048 && (call == Call::kRotate || (call == Call::kAbsmax && gpu.processors < 100))) {
    return false;
  }
  return rows <= (dim < 2048 ? 3 : 2) * gpu.processors;
}

// Whether a row of more than max_register_threads(2) threads still takes cells of two values. That
// is faster with a codebook, and else on GPUs with many multiprocessors (RTX 4090, 5090).
bool wide_pairs(Call call, std::int64_t rows) {
  return call == Call::kCodebook || (rows >= 64 && current_gpu(check).processors >= 100);
}

// Values per cell for the kernels that hold a row in registers, or 0 if they cannot take it.
int register_cell(const void* x, const Rotation& r, std::int64_t rows, Call call) {
  if (r.stages > kRegisterStages || !is_aligned(x, 16) || !is_aligned(r.permutation, 16) ||
      !is_aligned(r.signs, 8)) {
    return 0;
  }
  for (int cell = narrow_cells(call, r.dim, rows) ? 1 : 2; cell <= 4; cell *= 2) {
    const std::int64_t threads = register_threads(r.dim, cell);
    const bool wide = cell == 2 && threads <= 1024 && wide_pairs(call, rows);
    if ((threads <= max_register_threads(cell) || wide) &&
        fits(register_shared_bytes(r.dim, cell))) {
      return cell;
    }
  }
  return 0;
}

// Whether a rotation is faster if it writes single values instead of cells: for a few rows in cells
// of one value, except on Blackwell, and for rows wider than the shared memory of GPUs before
// Ampere holds when the output is large for the L2 cache (RTX 3090, 4060 Ti).
bool values_store_faster(int cell, ValueType type, std::int64_t rows, const Rotation& r) {
  constexpr int kWideRow = 20480;
  if (cell == 1) return rows <= 64 && current_gpu(check).generation < 100;
  if (cell == 2 || r.dim < kWideRow || rows <= 128) return false;
  return 3 * rows * r.dim * value_bytes(type) > current_gpu(check).cache;
}

// Calls `function` with the values per cell as a constant.
template <typename Function>
void dispatch_cell(int cell, Function&& function) {
  if (cell == 1) {
    function(std::integral_constant<int, 1>{});
  } else if (cell == 2) {
    function(std::integral_constant<int, 2>{});
  } else {
    function(std::integral_constant<int, 4>{});
  }
}

}  // namespace

bool rotation_supported(std::int64_t dim, std::int64_t block) {
  if (block == 0) block = dim & -dim;
  return valid_block(dim, block) && part_columns(dim, block) > 0;
}

void rotate(const void* x, ValueType type, std::int64_t rows, const RotationTables& rotation,
            void* out, cudaStream_t stream) {
  if (rows <= 0) return;
  const Rotation r = view(rotation);
  if (const int cell = is_aligned(out, 16) ? register_cell(x, r, rows, Call::kRotate) : 0) {
    dispatch_cell(cell, [&](auto constant) {
      constexpr int kCell = decltype(constant)::value;
      const auto threads = unsigned(register_threads(r.dim, kCell));
      const std::size_t bytes = register_shared_bytes(r.dim, kCell);
      const auto launch = [&](auto* kernel) {
        reserve(kernel, bytes);
        kernel<<<unsigned(rows), threads, bytes, stream>>>(x, out, type, r);
      };
      if constexpr (kCell != 2) {
        if (values_store_faster(kCell, type, rows, r)) {
          return launch(register_rotate_kernel<kCell, false>);
        }
      }
      launch(register_rotate_kernel<kCell, true>);
    });
  } else {
    const std::size_t bytes = rotation_shared_bytes(r.part);
    reserve(rotate_kernel, bytes);
    rotate_kernel<<<row_parts(rows, r), kRotationThreads, bytes, stream>>>(x, out, type, r);
  }
  check(cudaGetLastError());
}

void quantize_activations(const void* x, ValueType type, std::int64_t rows,
                          const RotationTables& rotation, const ActivationTables* codebook,
                          std::int8_t* codes, float* scales, cudaStream_t stream) {
  if (rows <= 0) return;
  const Rotation r = view(rotation);
  ActivationCodebook table{nullptr, nullptr, 0, 0.0f};
  if (codebook != nullptr) {
    const int levels = codebook->levels;
    if (levels < 2 || levels > kMaxLevels || (levels & (levels - 1)) != 0) {
      throw std::invalid_argument("an activation codebook has 2 to 64 levels, a power of two");
    }
    table = ActivationCodebook{codebook->boundaries,
                               reinterpret_cast<const signed char*>(codebook->codes), levels,
                               codebook->eps};
  }
  auto* words = reinterpret_cast<std::uint32_t*>(codes);
  const Call call = codebook != nullptr ? Call::kCodebook : Call::kAbsmax;
  if (const int cell = register_cell(x, r, rows, call)) {
    dispatch_cell(cell, [&](auto constant) {
      constexpr int kCell = decltype(constant)::value;
      const auto threads = unsigned(register_threads(r.dim, kCell));
      const std::size_t bytes = register_shared_bytes(r.dim, kCell);
      const auto launch = [&](auto* kernel) {
        reserve(kernel, bytes);
        kernel<<<unsigned(rows), threads, bytes, stream>>>(x, type, r, table, words, scales);
      };
      if constexpr (kCell == 2) {
        if (int(threads) > max_register_threads(kCell)) {
          return codebook != nullptr ? launch(register_quantize_kernel<kCell, true, true>)
                                     : launch(register_quantize_kernel<kCell, false, true>);
        }
      }
      if (codebook != nullptr) {
        launch(register_quantize_kernel<kCell, true>);
      } else {
        launch(register_quantize_kernel<kCell, false>);
      }
    });
    check(cudaGetLastError());
    return;
  }
  const std::size_t bytes = rotation_shared_bytes(r.part);
  if (r.part < r.dim) {
    // The parts of a row need its scale before they can write their codes.
    if (codebook != nullptr) {
      norm_kernel<<<unsigned(rows), kRotationThreads, 0, stream>>>(x, type, r, scales);
    } else {
      check(cudaMemsetAsync(scales, 0, std::size_t(rows) * sizeof(float), stream));
      reserve(peak_kernel, bytes);
      peak_kernel<<<row_parts(rows, r), kRotationThreads, bytes, stream>>>(x, type, r, scales);
      peak_scale_kernel<<<unsigned((rows + 255) / 256), 256, 0, stream>>>(scales, int(rows));
    }
  }
  reserve(quantize_kernel, bytes);
  quantize_kernel<<<row_parts(rows, r), kRotationThreads, bytes, stream>>>(x, type, r, table, words,
                                                                           scales);
  check(cudaGetLastError());
}

}  // namespace orbitquant::stq::cuda
