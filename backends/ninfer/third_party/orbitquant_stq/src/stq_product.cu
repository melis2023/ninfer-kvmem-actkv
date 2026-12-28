#include "orbitquant/stq_product.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "gpu.h"
#include "orbitquant/stq.h"
#include "orbitquant/stq_product.cuh"

// The widest weights with kernels of their own, 4 or 5 bits. Without those for 5 bits the library
// is smaller, and 5 bits take the kernels for any width.
#ifndef ORBITQUANT_STQ_PRODUCT_BITS
#define ORBITQUANT_STQ_PRODUCT_BITS 5
#endif

namespace orbitquant::stq::cuda {
namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("STQ CUDA product: ") + cudaGetErrorString(status));
  }
}

unsigned blocks(std::int64_t items, std::int64_t per_block) {
  return unsigned((items + per_block - 1) / per_block);
}

// The compute capability of the code that runs on the current device, times 10. A newer GPU also
// runs code for an older one, which has empty bodies in place of newer instructions.
int code_version() {
  cudaFuncAttributes attributes;
  check(cudaFuncGetAttributes(&attributes, tiles_kernel<4, 1, FewRows>));
  return attributes.ptxVersion;
}

// The shape of a block for many rows: rows / 8 and bands of 16 outputs, of tiles_kernel or of
// staged_product_kernel, with either of its loops.
struct Shape {
  int octets, bands;
  enum { kTiles, kStaged, kTileByTile } kind = kTiles;
};

// How long a multiprocessor works on blocks of staged_product_kernel. It holds up to three blocks
// of 128 rows or two of 256: `first` is the time of 1, 2 and 3 blocks, `more` what each further
// group adds.
struct Rounds {
  int first[3], more;
};

// What a block takes time for. tiles_kernel decodes the tiles of each band, multiplies them by each
// octet and loads each octet.
struct Costs {
  int decode, multiply, load;
  Rounds staged_128, staged_256;
};
// Fitted to the times of RTX 3090, 4060 Ti and 4090, and to those of RTX 5090.
constexpr Costs kCosts = {10, 3, 4, {{432, 550, 710}, 635}, {{500, 700}, 690}};
constexpr Costs kBlackwellCosts = {12, 2, 12, {{436, 660, 905}, 850}, {{632, 1111}, 950}};
// The other loop: the blocks that are left after full groups take less time, the groups more.
constexpr Rounds kTileByTile128 = {{365, 458, 745}, 660}, kTileByTile256 = {{310, 740}, 735};

// How long the busiest multiprocessor works.
std::int64_t cost(Shape shape, std::int64_t blocks, std::int64_t processors, const Costs& c) {
  const std::int64_t rounds = (blocks + processors - 1) / processors;
  if (shape.kind == Shape::kTiles) {
    return rounds * (shape.bands * (c.decode + c.multiply * shape.octets) + c.load * shape.octets);
  }
  const bool many = shape.octets == 32, other = shape.kind == Shape::kTileByTile;
  const Rounds& r = other ? (many ? kTileByTile256 : kTileByTile128)
                          : (many ? c.staged_256 : c.staged_128);
  const std::int64_t group = many ? 2 : 3, groups = (rounds - 1) / group;
  // Measured only for blocks that come after a full group.
  if (other && groups == 0) return INT64_MAX;
  return groups * r.more + r.first[(rounds - 1) % group];
}

template <int kBits>
struct Launcher {
  // The kernels for any width decode slower. They have fewer shapes: none that would need another
  // kernel.
  static constexpr bool kAny = kBits == kAnyWidth;
  const void* x;
  typename Decoder<kBits, false>::Tiles tiles;
  Epilogue epilogue;
  cudaStream_t stream;
  int version = code_version();
  const Gpu& gpu = current_gpu(check);
  std::int64_t processors = gpu.processors;
  // The GPU itself: it may run code for an older one.
  bool blackwell = gpu.generation >= 100, ada = gpu.generation == 89;
  bool turing = version >= 75 && version < 80;

  std::int64_t grid(Shape shape, std::int64_t rows) const {
    return std::int64_t(blocks(rows, shape.octets * kOctet)) * blocks(tiles.bands, shape.bands);
  }

  Shape cheapest(const Shape* shapes, int count, std::int64_t rows) const {
    const Costs& costs = blackwell ? kBlackwellCosts : kCosts;
    return *std::min_element(shapes, shapes + count, [&](Shape a, Shape b) {
      return cost(a, grid(a, rows), processors, costs) < cost(b, grid(b, rows), processors, costs);
    });
  }

  template <class Inputs, int kBands = 1>
  void run(std::int64_t first, std::int64_t rows, int band_warps, int warps) const {
    constexpr std::int64_t kMostRows = 65535 * Inputs::kRows;  // the limit of a grid in y
    for (const std::int64_t end = first + rows; first < end; first += kMostRows) {
      const dim3 blocks_of(blocks(tiles.bands, band_warps * kBands),
                           blocks(std::min(end - first, kMostRows), Inputs::kRows));
      tiles_kernel<kBits, kBands, Inputs><<<blocks_of, unsigned(warps * 32), 0, stream>>>(
          x, tiles, int(first), band_warps, epilogue);
    }
  }

  // The widest block of up to `most` bands with which the last round of blocks leaves few
  // multiprocessors idle. A wide block decodes more tiles at a time.
  int full_bands(int most, int percent) const {
    for (; most > 1; most /= 2) {
      const std::int64_t count = blocks(tiles.bands, most);
      if (count * 100 >= blocks(count, processors) * processors * percent) break;
    }
    return most;
  }
  // Whether a multiprocessor has at most `count` blocks of these bands.
  bool at_most(std::int64_t count, int bands) const {
    return blocks(tiles.bands, bands) <= count * processors;
  }

  // The shapes for up to 32 rows are the fastest or close to it for weights outside the cache, by
  // the times of all shapes for five matrices on RTX 5090, 4090, 4060 Ti, 3090, 2080 Ti and V100.
  // Up to 8 rows are read straight from the codes: one row, or on tensor cores.
  template <class Inputs>
  void run_few(std::int64_t rows) const {
    int bands = full_bands(4, 86), warps;
    if (blackwell) {
      const bool small = at_most(4, 1);
      bands = rows > 1 && small ? 1 : 2;
      warps = rows > 1 ? (small ? 16 : 8) : at_most(1, 2) ? 32 : at_most(2, 2) ? 16 : 8;
    } else if (ada && kBits == 4) {
      // Ada decodes 4-bit tiles faster than it reads them.
      if (bands < 4) bands = !at_most(4, 1) && at_most(12, 1) ? 2 : 1;
      warps = at_most(bands == 4 ? 12 : 4, 1) ? 8 : 4;
    } else if (bands == 4) {
      warps = version < 75 || at_most(1, 4) ? 16 : 8;
    } else if (bands == 2) {
      warps = at_most(5, 2) || (ada && kBits == 3) ? 16 : 8;
    } else {
      warps = ada && kBits > 2 ? 8 : 16;
    }
    if (bands == 4) {
      run<Inputs, 4>(0, rows, 1, warps);
    } else if (bands == 2) {
      run<Inputs, 2>(0, rows, 1, warps);
    } else {
      run<Inputs, 1>(0, rows, 1, warps);
    }
  }

  // 9 to 16 rows of the blocks of interleave_kernel, on tensor cores.
  void run_two_octets(int first, std::int64_t rows) const {
    const int bands = blackwell && at_most(4, 1) ? 1 : full_bands(2, 86);
    if constexpr (kBits == 2) {
      if (bands == 2 && !turing) {
        return run<Octets<2>, 2>(first, rows, 1, at_most(5, 2) ? 16 : 8);
      }
    }
    if (bands == 2 && (blackwell || at_most(2, 2))) {
      return run<Octets<2>>(first, rows, 2, blackwell ? 8 : 16);
    }
    const bool eight = at_most(10, 1) || (kBits == 3 && !turing);
    const bool sixteen = at_most(2, 1) || (blackwell && at_most(4, 1));
    run<Octets<2>>(first, rows, 1, sixteen ? 16 : eight ? 8 : 4);
  }

  // 17 to 32 rows.
  void run_four_octets(int first, std::int64_t rows) const {
    const bool small = blackwell && at_most(4, 1);
    const int bands = small ? 1 : full_bands(4, blackwell ? 78 : 86);
    const int warps = bands == 4 ? 16
                      : bands == 2 ? (blackwell ? 8 : 16)
                                   : (small || at_most(2, 1) ? 16 : at_most(3, 1) ? 8 : 4);
    run<Octets<4>>(first, rows, bands, warps);
  }

  template <int kRowWarps, bool kTileByTile>
  void run_staged(int first, std::int64_t rows) const {
    if constexpr (!kAny) {
      const dim3 blocks_of(blocks(rows, kRowWarps * 64), blocks(tiles.bands, 4));
      staged_product_kernel<kBits, kRowWarps, kTileByTile>
          <<<blocks_of, kRowWarps * 64u, 0, stream>>>(static_cast<const uint4*>(x), tiles, first,
                                                      epilogue);
    }
  }

  // More rows.
  void run_octets(int first, std::int64_t rows) const {
    if (rows <= 2 * kOctet) return run_two_octets(first, rows);
    if (rows <= 4 * kOctet) return run_four_octets(first, rows);
    static constexpr Shape kShapes[] = {{4, 1}, {4, 2}, {8, 2}, {8, 4}, {16, 4},
                                        // These need compute capability 8.0.
                                        {16, 4, Shape::kStaged},
                                        {32, 4, Shape::kStaged},
                                        // Slower on Blackwell, and no faster on RTX 4060 Ti.
                                        {16, 4, Shape::kTileByTile},
                                        {32, 4, Shape::kTileByTile}};
    const int count = version < 80 || kAny ? 5 : blackwell || processors < 64 ? 7 : 9;
    const Shape shape = cheapest(kShapes, count, rows);
    if (shape.kind == Shape::kStaged) {
      return shape.octets == 16 ? run_staged<2, false>(first, rows)
                                : run_staged<4, false>(first, rows);
    }
    if (shape.kind == Shape::kTileByTile) {
      return shape.octets == 16 ? run_staged<2, true>(first, rows)
                                : run_staged<4, true>(first, rows);
    }
    if (shape.octets == 4) {
      run<Octets<4>>(first, rows, shape.bands,
                     shape.bands == 1 && grid(shape, rows) > processors ? 8 : 16);
    } else if (shape.octets == 8) {
      run<Octets<8>>(first, rows, shape.bands, 16);
    } else {
      run<Octets<16>>(first, rows, shape.bands, 8);
    }
  }

  // Rows of the blocks of volta_interleave_kernel.
  template <int kRowWarps>
  void run_volta(std::int64_t rows) const {
    if constexpr (!kAny) {
      const auto kernel = volta_product_kernel<kBits, kRowWarps>;
      constexpr std::size_t kShared = sizeof(VoltaShared<kRowWarps>);
      check(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kShared)));
      const dim3 blocks_of(blocks(rows, kRowWarps * 32), blocks(tiles.bands, kVoltaBands));
      kernel<<<blocks_of, kRowWarps * kVoltaBands * 32u, kShared, stream>>>(
          static_cast<const uint4*>(x), tiles, epilogue);
    }
  }

  // How many warps for rows a block of volta_product_kernel should have, 2 or 4, or 0 if integer
  // dot products are faster than the FP16 tensor cores of Volta. The numbers are times on V100: of
  // one block of 64 rows and of two at a time in a multiprocessor, of one of 128 rows, and of a
  // block of run_dots.
  int volta_row_warps(std::int64_t rows) const {
    if (version < 70 || version >= 75 || rows <= 32 || kAny) return 0;
    const auto rounds = [&](int octets, int bands) {
      return (grid(Shape{octets, bands}, rows) + processors - 1) / processors;
    };
    const std::int64_t small = rounds(8, 4), two = small / 2 * 207 + small % 2 * 133;
    const std::int64_t dots = rounds(4, 1) * 28;
    // Turing runs code for Volta, but has less shared memory for a block.
    const bool fits = sizeof(VoltaShared<4>) <= std::size_t(gpu.shared);
    const std::int64_t four = fits ? rounds(16, 4) * 185 : INT64_MAX;
    if (dots < std::min(two, four)) return 0;
    return two < four ? 2 : 4;
  }

  // The same without tensor cores. The shapes for compute capability 6.1 are the fastest or close
  // to it by the times of all shapes for six matrices on GTX 1080 Ti.
  template <int kOctets, int kOctetRows = kOctet>
  void run_dot_octets(std::int64_t rows) const {
    const int warps = grid(Shape{kOctets, 1}, rows) <= 2 * processors ? 8 : 4;
    run<DotOctets<kOctets, kOctetRows>>(0, rows, 1, warps);
  }
  void run_dots(std::int64_t rows) const {
    if (rows <= kOctet / 2 && version < 70) return run_dot_octets<1, kOctet / 2>(rows);
    if (rows <= kOctet) return run_dot_octets<1>(rows);
    if constexpr (!kAny) {
      if (version == 61) {
        if (rows <= 2 * kOctet) return run_dot_octets<2>(rows);
        if (rows > 8 * kOctet) return run_pascal<16>(rows);
        if (rows > 4 * kOctet) return run_pascal<8>(rows);
      }
    }
    run_dot_octets<4>(rows);
  }

  template <int kWarps>
  void run_pascal(std::int64_t rows) const {
    if constexpr (!kAny) {
      const dim3 blocks_of(blocks(tiles.bands, 4), blocks(rows, kWarps * kOctet));
      pascal_product_kernel<kBits, kWarps><<<blocks_of, unsigned(kWarps * 32), 0, stream>>>(
          x, tiles, epilogue);
    }
  }
};

template <int kBits>
void launch(const Product& p, void* workspace, cudaStream_t stream) {
  const std::int64_t words = format(p.bits).tile_words();
  const std::int64_t bands = p.outputs / kTile, columns = p.inputs / kTile;
  const bool major = p.order == TileOrder::kOutputMajor;
  const Tiles tiles{reinterpret_cast<const std::uint32_t*>(p.packed),
                    major ? columns * words : words, major ? words : bands * words, int(bands),
                    int(columns)};
  const Epilogue epilogue{p.out,   p.x_scales,  p.output_scales, p.bias, p.type, p.output_scales_type,
                          p.scale, int(p.rows), int(p.outputs)};
  Launcher<kBits> launcher = [&] {
    if constexpr (kBits == kAnyWidth) {
      return Launcher<kBits>{p.x, AnyTiles{tiles, AnyWidth(p.bits)}, epilogue, stream};
    } else {
      return Launcher<kBits>{p.x, tiles, epilogue, stream};
    }
  }();
  if (p.rows == 1) return launcher.template run_few<OneRow>(1);
  if (launcher.version >= 75 && p.rows <= kOctet) {
    return launcher.template run_few<FewRows>(p.rows);
  }

  const int volta = launcher.volta_row_warps(p.rows);
  const int groups = int(blocks(columns, kGroupTiles));
  const auto interleave = volta > 0 ? volta_interleave_kernel : interleave_kernel;
  interleave<<<blocks(p.rows, kOctet) * unsigned(groups), 128, 0, stream>>>(
      reinterpret_cast<const std::uint8_t*>(p.x), static_cast<std::uint32_t*>(workspace),
      int(p.rows), int(p.inputs), groups);
  launcher.x = workspace;
  if (volta == 2) return launcher.template run_volta<2>(p.rows);
  if (volta == 4) return launcher.template run_volta<4>(p.rows);
  if (launcher.version < 75) return launcher.run_dots(p.rows);
  // Whole blocks of the largest shape first, then the rest.
  const std::int64_t whole = p.rows / 256 * 256;
  if (whole > 0) launcher.run_octets(0, whole);
  if (whole < p.rows) launcher.run_octets(int(whole), p.rows - whole);
}

}  // namespace

std::size_t product_workspace_bytes(std::int64_t rows, std::int64_t inputs) {
  if (rows <= kRowsWithoutWorkspace) return 0;
  return std::size_t(blocks(rows, kOctet)) * blocks(inputs, kGroupTiles * kTile) *
         (kOctet * kGroupTiles * kTile);
}

void multiply(const Product& p, void* workspace, cudaStream_t stream) {
  packed_bytes(p.outputs, p.inputs, p.bits);  // validates
  if (p.rows <= 0) return;
  // Not every GPU uses it for a few rows: a missing one must not depend on the GPU.
  if (p.rows > kRowsWithoutWorkspace && workspace == nullptr) {
    throw std::invalid_argument("more than one row needs a workspace");
  }
  switch (format(p.bits).bits) {
    case 2: launch<2>(p, workspace, stream); break;
    case 3: launch<3>(p, workspace, stream); break;
    case 4: launch<4>(p, workspace, stream); break;
#if ORBITQUANT_STQ_PRODUCT_BITS >= 5
    case 5: launch<5>(p, workspace, stream); break;
#endif
    default: launch<kAnyWidth>(p, workspace, stream);
  }
  check(cudaGetLastError());
}

}  // namespace orbitquant::stq::cuda
