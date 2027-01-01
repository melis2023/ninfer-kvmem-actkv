#pragma once

// Host side of ggml's integer tensor-core matrix kernel (mmq.cuh launch_mul_mat_q), without ggml's
// backend context: the caller owns the activation, the FP32 output and the stream-k fixup plane.

#include "ggml_bridge_mmq_launch.cuh"
#include "mmq_limits.h"
#include "../../../core/device_shared_memory.h"
#include "../../common/device_route_lookup.h"
#include "../../common/ptxas_schedule.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

namespace ninfer::ops::gguf::detail {

struct MatrixLaunch {
    int J                   = 0;
    int I                   = 0;
    int threads             = 0;
    std::size_t shared      = 0;
    int row_tiles           = 0;
    int column_tiles        = 0;
    int k_step              = 0;
    bool stream_k           = false;
    int blocks              = 0;
    bool fixup              = false;
    int async               = 0; // the staging copy's width in bytes; 0 for the compiled loop
};

// The device-route keys of the asynchronous tile loop (mmq.cuh ggml_cuda_mmq_async_row_bytes): a
// format's dense and MoE products take it where the profile's band says `async`.
template <ggml_type type>
constexpr const char* async_matrix_key() {
    switch (type) {
    case GGML_TYPE_Q2_0: return "gguf_matrix/q2_0";
    case GGML_TYPE_Q4_0: return "gguf_matrix/q4_0";
    case GGML_TYPE_Q5_0: return "gguf_matrix/q5_0";
    case GGML_TYPE_Q4_1: return "gguf_matrix/q4_1";
    case GGML_TYPE_Q5_1: return "gguf_matrix/q5_1";
    case GGML_TYPE_Q8_0: return "gguf_matrix/q8_0";
    case GGML_TYPE_IQ1_M: return "gguf_matrix/iq1_m";
    case GGML_TYPE_IQ4_XS: return "gguf_matrix/iq4_xs";
    case GGML_TYPE_IQ4_NL: return "gguf_matrix/iq4_nl";
    case GGML_TYPE_Q4_K: return "gguf_matrix/q4_k";
    case GGML_TYPE_Q5_K: return "gguf_matrix/q5_k";
    case GGML_TYPE_NVFP4: return "gguf_matrix/nvfp4";
    case GGML_TYPE_PTQ1_0: return "gguf_matrix/ptq1_0";
    default: return nullptr;
    }
}

template <ggml_type type>
constexpr const char* async_moe_matrix_key() {
    switch (type) {
    case GGML_TYPE_Q2_0: return "gguf_moe_matrix/q2_0";
    case GGML_TYPE_Q4_0: return "gguf_moe_matrix/q4_0";
    case GGML_TYPE_Q5_0: return "gguf_moe_matrix/q5_0";
    case GGML_TYPE_Q4_1: return "gguf_moe_matrix/q4_1";
    case GGML_TYPE_Q5_1: return "gguf_moe_matrix/q5_1";
    case GGML_TYPE_Q8_0: return "gguf_moe_matrix/q8_0";
    case GGML_TYPE_IQ1_M: return "gguf_moe_matrix/iq1_m";
    case GGML_TYPE_IQ4_XS: return "gguf_moe_matrix/iq4_xs";
    case GGML_TYPE_IQ4_NL: return "gguf_moe_matrix/iq4_nl";
    case GGML_TYPE_Q4_K: return "gguf_moe_matrix/q4_k";
    case GGML_TYPE_Q5_K: return "gguf_moe_matrix/q5_k";
    case GGML_TYPE_NVFP4: return "gguf_moe_matrix/nvfp4";
    default: return nullptr;
    }
}

template <ggml_type type>
constexpr bool async_matrix_built() {
    return async_matrix_key<type>() != nullptr && ggml_cuda_mmq_async_tiles_supported(type, 128, false);
}

// The widest staging copy rows of `row_bytes` from `base` allow: the format's word (8 or 16 bytes),
// else 4 bytes (rows whose value count is not a whole number of 256-value steps); 0 for none.
template <ggml_type type>
constexpr int async_copy_width(std::int64_t row_bytes, std::uintptr_t base) {
    constexpr int word = ggml_cuda_mmq_async_word(type);
    if (row_bytes % word == 0 && base % word == 0) { return word; }
    return row_bytes % 4 == 0 && base % 4 == 0 ? 4 : 0;
}

// A tile override belongs to the current device and to the actual product geometry.
template <ggml_type type>
int profile_column_tile(int rows, int k, int columns, int active_experts = 0, bool fp4 = false) {
    char key[96];
    if (active_experts == 0) {
        std::snprintf(key, sizeof(key), "gguf_matrix_tile/%d/%dx%d", int(type), rows, k);
    } else {
        std::snprintf(key, sizeof(key), "%s/%d/%dx%d/%d",
                      fp4 ? "gguf_moe_tile_fp4" : "gguf_moe_tile", int(type), rows, k,
                      active_experts);
    }
    const auto schedule = device_route_schedule(key, columns);
    if (schedule == "16") { return 16; }
    if (schedule == "32") { return 32; }
    if (schedule == "64") { return 64; }
    if (schedule == "128") { return 128; }
    return 0;
}

template <ggml_type type>
MatrixLaunch select_matrix_launch(int rows, int columns,
                                  int copy = ggml_cuda_mmq_async_word(type), int k = 0) {
    if (rows <= 0 || columns <= 0) {
        throw std::invalid_argument("gguf matrix product: nonpositive geometry");
    }
    const DeviceFacts& device = device_facts();
    MatrixLaunch best;
    int best_tiles = INT_MAX;
    int forced_tile = k > 0 ? profile_column_tile<type>(rows, k, columns) : 0;
    if (forced_tile != 0) {
        const auto config = ggml_cuda_mmq_get_config(type, forced_tile, false, device.cc);
        if (config.type == GGML_TYPE_COUNT ||
            mmq_get_nbytes_shared(config, device.cc) > device.shared_per_block_optin) {
            forced_tile = 0;
        }
    }
    for (const int J : kMatrixColumnTiles) {
        if (forced_tile && J != forced_tile) continue;
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, false, device.cc);
        if (config.type == GGML_TYPE_COUNT) { continue; }
        const std::size_t shared = mmq_get_nbytes_shared(config, device.cc);
        if (shared > device.shared_per_block_optin) { continue; }
        const int tiles = 1 + (columns - 1) / J;
        if (tiles < best_tiles) {
            best_tiles        = tiles;
            best.J            = J;
            best.I            = config.I;
            best.threads      = config.nthreads;
            best.shared       = shared;
            best.stream_k     = config.stream_k;
            best.k_step       = config.K_vram / ggml_cuda_type_traits<type>::qk;
        }
        if (tiles == 1) { break; }
    }
    if (best.J == 0) { throw std::invalid_argument("gguf matrix product: no tile fits this device"); }
    if constexpr (async_matrix_built<type>()) {
        if (ggml_cuda_mmq_async_tiles_supported(type, best.J, false) && copy != 0 &&
            rows % best.I == 0 &&
            ggml_cuda_mmq_async_tiles_available(device.cc) &&
            device_route_schedule(async_matrix_key<type>(), columns) == "async") {
            const std::size_t async_shared = mmq_get_nbytes_shared(
                ggml_cuda_mmq_get_config(type, best.J, false, device.cc), device.cc, true);
            if (async_shared <= device.shared_per_block_optin) {
                best.async  = copy;
                best.shared = async_shared;
            }
        }
    }
    best.row_tiles    = 1 + (rows - 1) / best.I;
    best.column_tiles = 1 + (columns - 1) / best.J;
    const int tiles   = matrix_work_blocks(best.row_tiles, best.column_tiles, 1);
    if (best.stream_k) {
        const int waves      = 1 + (tiles - 1) / device.sm_count;
        const int efficiency = int(100LL * tiles / (std::int64_t(device.sm_count) * waves));
        best.blocks          = efficiency >= 90 ? tiles : device.sm_count;
        best.fixup           = tiles % best.blocks != 0;
    } else {
        best.blocks = tiles;
    }
    return best;
}

// The columns a dense product computes in whole 128-column tiles before a second launch computes the
// rest in a narrower tile, 0 for one launch. A tile costs its full width however few columns it
// holds. On an RTX 3090 products of 129 to 192 columns took 0.68 to 0.92 of one launch's time at 81M
// weights and more, up to 160 columns 0.88 to 1.02 at 27M; on an RTX 4090 a second launch gains in
// few formats and loses up to 34 % in Q8_0.
inline int matrix_split_columns(int rows, int k, int columns) {
    constexpr int kTile = 128;
    const int rest      = columns % kTile;
    if (device_facts().cc != GGML_CUDA_CC_AMPERE + 60 || columns < kTile || rest == 0 || rest > 64) {
        return 0;
    }
    const std::int64_t weights = std::int64_t(rows) * k;
    return weights >= (rest <= 32 ? 24'000'000 : 80'000'000) ? columns - rest : 0;
}

template <ggml_type type>
std::size_t matrix_fixup_bytes_impl(int rows, int columns, int k) {
    const auto bytes = [&](int part) {
        const MatrixLaunch launch =
            select_matrix_launch<type>(rows, part, ggml_cuda_mmq_async_word(type), k);
        return launch.fixup ? std::size_t(launch.blocks) * launch.J * launch.I * sizeof(float) : 0;
    };
    const int split = matrix_split_columns(rows, k, columns);
    return split ? std::max(bytes(split), bytes(columns - split)) : bytes(columns);
}

// Whether products in column tiles of J have kernels for activations that hold one scale per 128
// values (matrix_shares_scales); the other kernels read them as any activation.
template <ggml_type type, int J>
inline constexpr bool kSharedScaleTiles = J == 128 && ggml_cuda_mmq_shares_scales(type);

template <ggml_type type, int J, typename Dst, bool accumulate, int async = 0, bool shared = false,
          class Schedule = void>
void launch_matrix(const MatrixLaunch& launch, const char* weight, int stride_row_blocks, int rows,
                   int k, const int* activation, int activation_columns, int columns, Dst* out,
                   std::int64_t out_column_stride, float* fixup, cudaStream_t stream, float* partial,
                   const float* y_scale) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const std::int64_t work = matrix_work_blocks(launch.row_tiles, launch.column_tiles, k / qk);
    if (launch.shared > 48 * 1024) {
        raise_dynamic_shared_memory(mul_mat_q<type, J, false, GGML_PREC_Q8, Dst, accumulate, async, shared, Schedule>,
                                    static_cast<int>(launch.shared));
        if constexpr (!std::is_same_v<Dst, float>) {
            raise_dynamic_shared_memory(mul_mat_q<type, J, false, GGML_PREC_Q8, float, false, async, shared, Schedule>,
                                        static_cast<int>(launch.shared));
        }
    }
    const uint3 blocks_fd   = init_fastdiv_values(k / qk);
    const uint3 one_fd      = init_fastdiv_values(1);
    const uint3 ntx_fd      = init_fastdiv_values(launch.column_tiles);
    const dim3 block_dims(WARP_SIZE, launch.threads / WARP_SIZE, 1);
    const int stride        = static_cast<int>(out_column_stride);
    if (!launch.stream_k) {
        mul_mat_q<type, J, false, GGML_PREC_Q8, Dst, accumulate, async, shared, Schedule>
            <<<dim3(launch.row_tiles, launch.column_tiles, 1), block_dims, launch.shared, stream>>>(
                weight, activation, nullptr, nullptr, out, nullptr, y_scale, blocks_fd, rows,
                columns, stride_row_blocks, activation_columns, stride, one_fd, one_fd, 0, 0, 0,
                one_fd, one_fd, 0, 0, 0, ntx_fd, partial, rows);
        check(cudaGetLastError(), "matrix product launch");
        return;
    }
    if (launch.fixup && (fixup == nullptr ||
                         (!std::is_same_v<Dst, float> && partial == nullptr))) {
        throw std::invalid_argument("gguf matrix product: missing FP32 stream-k storage");
    }
    bool partials_only = false;
    if constexpr (!std::is_same_v<Dst, float>) {
        const std::int64_t segment = (work + launch.blocks - 1) / launch.blocks + launch.k_step - 1;
        partials_only = launch.fixup && segment < k / qk;
    }
    if (partials_only) {
        mul_mat_q<type, J, false, GGML_PREC_Q8, float, false, async, shared, Schedule>
            <<<dim3(launch.blocks, 1, 1), block_dims, launch.shared, stream>>>(
            weight, activation, nullptr, nullptr, partial, fixup, y_scale,
            blocks_fd, rows, columns, stride_row_blocks, activation_columns, rows, one_fd, one_fd,
            0, 0, 0, one_fd, one_fd, 0, 0, 0, ntx_fd);
    } else {
        mul_mat_q<type, J, false, GGML_PREC_Q8, Dst, accumulate, async, shared, Schedule>
            <<<dim3(launch.blocks, 1, 1), block_dims, launch.shared, stream>>>(
            weight, activation, nullptr, nullptr, out, launch.fixup ? fixup : nullptr, y_scale,
            blocks_fd, rows, columns, stride_row_blocks, activation_columns, stride, one_fd, one_fd,
            0, 0, 0, one_fd, one_fd, 0, 0, 0, ntx_fd, partial, rows);
    }
    check(cudaGetLastError(), "matrix product launch");
    if (!launch.fixup) { return; }
    const dim3 fixup_blocks(launch.blocks, launch.I / WARP_SIZE, 1);
    const dim3 fixup_dims(block_dims.x, block_dims.y / 2, 1);
    mul_mat_q_stream_k_fixup<type, J, false, GGML_PREC_Q8, Dst, accumulate>
        <<<fixup_blocks, fixup_dims, 0, stream>>>(
        nullptr, nullptr, out, fixup, blocks_fd, rows, columns, stride, one_fd, 0, one_fd, 0,
        ntx_fd, partial, rows);
    check(cudaGetLastError(), "matrix fixup launch");
}

template <ggml_type type, typename Dst, bool accumulate>
void matrix_product_impl(const void* weight, std::int64_t row_bytes, int rows, int k,
                         const void* activation, int columns, Dst* out,
                         std::int64_t out_column_stride, void* fixup, cudaStream_t stream,
                         bool tail, float* partial, const float* column_scales) {
    constexpr int kBlockWords = sizeof(block_q8_1_mmq) / sizeof(int);
    constexpr int qk          = ggml_cuda_type_traits<type>::qk;
    constexpr int block_bytes = ggml_cuda_type_traits<type>::bs;
    // A row that is not a whole number of 256-value steps is read past its end (into the next row,
    // and past the last one into the caller's zeros); its activation is zero there.
    const bool steps = k % 256 == 0 || (tail && k % qk == 0 && k % 32 == 0);
    if (k <= 0 || !steps || rows % 128 != 0 || row_bytes % block_bytes != 0 ||
        row_bytes < std::int64_t(k / qk) * block_bytes) {
        throw std::invalid_argument("gguf matrix product: unsupported geometry");
    }
    // The asynchronous loop copies whole words (4, 8 or 16 bytes) of each row's 256-value steps.
    const int copy = async_copy_width<type>(row_bytes, reinterpret_cast<std::uintptr_t>(weight));
    const auto* x             = static_cast<const char*>(weight);
    auto* f                   = static_cast<float*>(fixup);
    const int stride_row      = static_cast<int>(row_bytes / block_bytes);
    const bool shared_scales  = matrix_shares_scales(static_cast<GgmlType>(type), columns);
    const auto run = [&](auto tile, const MatrixLaunch& launch, int first, int count) {
        constexpr int J  = decltype(tile)::value;
        const int* y     = static_cast<const int*>(activation) + std::int64_t(first) * kBlockWords;
        Dst* part        = out + first * out_column_stride;
        float* part_fp32 = partial != nullptr ? partial + std::int64_t(first) * rows : nullptr;
        const auto start = [&](auto copy, auto shared) {
            const auto go = [&](auto schedule) {
                launch_matrix<type, J, Dst, accumulate, decltype(copy)::value,
                              decltype(shared)::value, typename decltype(schedule)::type>(
                    launch, x, stride_row, rows, k, y, columns, count, part, out_column_stride, f,
                    stream, part_fp32, column_scales != nullptr ? column_scales + first : nullptr);
            };
            if constexpr (ggml_cuda_mmq_two_schedules(type, J)) {
                if (device_facts().cc >= GGML_CUDA_CC_AMPERE) {
                    return go(std::type_identity<cutlass_schedule>{});
                }
            }
            go(std::type_identity<void>{});
        };
        // The rows that copy 4 bytes at a time have no shared-scale form of the asynchronous loop.
        const auto choose = [&](auto shared) {
            if constexpr (async_matrix_built<type>()) {
                constexpr int word = ggml_cuda_mmq_async_word(type);
                if (launch.async == word) {
                    return start(std::integral_constant<int, word>{}, shared);
                }
                if constexpr (!decltype(shared)::value) {
                    if (launch.async == 4) { return start(std::integral_constant<int, 4>{}, shared); }
                }
            }
            start(std::integral_constant<int, 0>{}, shared);
        };
        if constexpr (kSharedScaleTiles<type, J>) {
            if (shared_scales) { return choose(std::true_type{}); }
        }
        choose(std::false_type{});
    };
    const auto product = [&](int first, int count) {
        const MatrixLaunch launch = select_matrix_launch<type>(rows, count, copy, k);
        switch (launch.J) {
        case 16: return run(std::integral_constant<int, 16>{}, launch, first, count);
        case 32: return run(std::integral_constant<int, 32>{}, launch, first, count);
        case 64: return run(std::integral_constant<int, 64>{}, launch, first, count);
        case 128: return run(std::integral_constant<int, 128>{}, launch, first, count);
        default:
            break;
        }
        throw std::invalid_argument("gguf matrix product: unexpected column tile");
    };
    const int split = matrix_split_columns(rows, k, columns);
    if (split != 0) { product(0, split); }
    product(split, columns - split);
}

// Whether a tile's products stop at its last column. With 16 columns the test costs these types as
// much as it saves or more (up to 15 % slower on an RTX 4090, Q6_K up to 21 % on a GTX 1070 Ti);
// wider tiles gain in every type on average.
template <ggml_type type, int J>
inline constexpr bool kMoePartialTiles =
    J > 16 || (type != GGML_TYPE_IQ1_M && type != GGML_TYPE_IQ3_S && type != GGML_TYPE_IQ3_XXS &&
               type != GGML_TYPE_Q6_K);

// ggml's tile loop over the experts a router selected: one CTA per row tile and listed (expert,
// column tile), the expert's rows reached through a table of base pointers (a bank, a cache slot
// or mapped host memory) instead of a fixed stride. Column c of the activation is the routing's
// c-th pair, and pair p's result row lands at out[p * rows]. The grid's column dimension bounds
// the list; the CTAs past its length leave at once. With prec GGML_PREC_Q4 (NVFP4 weights on the
// 120a code alone) the activation is NVFP4 and `y_scale` holds its columns' factors.
template <ggml_type type, int J, int async = 0, ggml_prec prec = GGML_PREC_Q8>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false, prec),
                  ggml_cuda_mmq_get_occupancy(type, J, false, prec)) static __global__
    void moe_mul_mat_q(const void* const* __restrict__ experts, const int* __restrict__ y,
                       const float* __restrict__ y_scale, const std::int32_t* __restrict__ sorted,
                       const std::int32_t* __restrict__ bounds,
                       const std::int32_t* __restrict__ tiles,
                       const std::int32_t* __restrict__ tile_count, float* __restrict__ dst,
                       const uint3 blocks_per_row, int rows, int stride_row_x, int ncols_y) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr bool built = true;
#else
    constexpr bool built = prec != GGML_PREC_Q4;
#endif
    if constexpr (!built) {
        NO_DEVICE_CODE;
    } else {
        if (ggml_cuda_mmq_get_config(type, J, false, prec).type == GGML_TYPE_COUNT) {
            NO_DEVICE_CODE;
            return;
        }
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, false, prec) / warp_size;
        constexpr int I         = ggml_cuda_mmq_get_I(type, J, false, prec);
        if (int(blockIdx.y) >= *tile_count) { return; }
        const int tile     = tiles[blockIdx.y];
        const int expert   = tile & 0xFFFF;
        const int jt       = tile >> 16;
        const int col_low  = bounds[expert];
        const int col_diff = bounds[expert + 1] - col_low;
        const int it       = blockIdx.x;
        // The tile's destination pairs head the dynamic shared memory, where the tile loop reads
        // them.
        extern __shared__ int ids_dst_shared[];
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
            const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
            if (j0 + nwarps * warp_size > J && j >= J) { break; }
            ids_dst_shared[j] = jt * J + j < col_diff ? sorted[col_low + jt * J + j] : 0;
        }
        ggml_cuda_mmq_fill_grid<type, J, false, true>(
            ids_dst_shared + J + GGML_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size));
        __syncthreads();
        const int offset_y     = (col_low + jt * J) * int(sizeof(block_q8_1_mmq) / sizeof(int));
        const int tile_x_max_i = rows - it * I - 1;
        const int tile_y_max_j = col_diff - jt * J - 1;
        mul_mat_q_process_tile<type, J, false, false, prec, float, false, async,
                               kMoePartialTiles<type, J>, true>(
            static_cast<const char*>(experts[expert]), it * I * stride_row_x, y + offset_y,
            ids_dst_shared, dst + it * I, nullptr,
            prec == GGML_PREC_Q4 ? y_scale + col_low + jt * J : nullptr, stride_row_x, ncols_y,
            rows, tile_x_max_i, tile_y_max_j, 0, blocks_per_row.z);
    }
}

// The column tile for products whose experts take `columns` pairs on average, or zero when no tile
// of this type fits the geometry (the rows a whole number of row tiles; k a whole number of the
// kernel's K steps, or of blocks over a 256-value step when zeros follow the bank, or over the FP4
// kernel's 512-value step, which reads up to 252 bytes past a row) or the device. The products skip
// a tile's empty columns, so the call takes the narrowest tile that holds one and a half times the
// average: more experts then need one tile. The exceptions are the FP4 kernel and, on Ampere and Ada
// cards, the synchronous loop of every type but Q2_K: 64 columns run no faster than two tiles of 32
// there, so they take 32 columns up to an average of 64 and 128 above it (measured on a GTX 1070 Ti,
// an RTX 2080 Ti, an RTX 3090, an RTX 4090 and an RTX 5090). A tile whose staging buffers do not fit
// the device's shared memory (Q8_0's of 128) leaves the asynchronous loop its widest tile that does,
// which the profile's band for that width chose.
template <ggml_type type, ggml_prec prec = GGML_PREC_Q8>
MatrixLaunch select_moe_launch(int rows, int k, int columns, bool tail, int copy = 0,
                               int active_experts = 0) {
    const DeviceFacts& device = device_facts();
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const auto fits = [&](const ggml_cuda_mmq_config& config) {
        if (config.type == GGML_TYPE_COUNT || config.I == 0 || config.K_vram == 0) {
            return false;
        }
        const bool tail_step = config.K_vram == MMQ_ITER_K || prec == GGML_PREC_Q4;
        const bool steps =
            k % config.K_vram == 0 || (tail && tail_step && k % qk == 0 && k % 32 == 0);
        return rows % config.I == 0 && steps &&
               mmq_get_nbytes_shared(config, device.cc, false, true) <= device.shared_per_block_optin;
    };
    MatrixLaunch best;
    const auto async_bytes = [&](int J) -> std::size_t {
        const auto config = ggml_cuda_mmq_get_config(type, J, false, device.cc, prec);
        return ggml_cuda_mmq_async_tiles_supported(type, J, false) && fits(config)
                   ? mmq_get_nbytes_shared(config, device.cc, true, true)
                   : std::numeric_limits<std::size_t>::max();
    };
    bool async = false;
    if constexpr (async_matrix_built<type>() && prec == GGML_PREC_Q8) {
        int widest = 0;
        for (const int J : kMatrixColumnTiles) {
            if (async_bytes(J) <= device.shared_per_block_optin) { widest = J; }
        }
        async = copy != 0 && widest != 0 && ggml_cuda_mmq_async_tiles_available(device.cc) &&
                device_route_schedule(async_moe_matrix_key<type>(),
                                      widest < kMatrixColumnTiles[3] ? std::min(columns, widest)
                                                                     : columns) == "async";
    }
    const bool even = async || type == GGML_TYPE_Q2_K ||
                      (device.cc / 100 != 8 && prec != GGML_PREC_Q4);
    const int held  = even ? columns + columns / 2 : columns > 16 && columns <= 64 ? 32 : columns;
    int forced_tile = 0;
    if (active_experts > 0) {
        forced_tile = profile_column_tile<type>(rows, k, columns, active_experts, prec == GGML_PREC_Q4);
        if (forced_tile != 0 &&
            !fits(ggml_cuda_mmq_get_config(type, forced_tile, false, device.cc, prec))) {
            forced_tile = 0;
        }
    }
    for (const int J : kMatrixColumnTiles) {
        if (forced_tile && J != forced_tile) continue;
        const ggml_cuda_mmq_config config =
            ggml_cuda_mmq_get_config(type, J, false, device.cc, prec);
        if (!fits(config)) { continue; }
        const std::size_t shared = mmq_get_nbytes_shared(config, device.cc, false, true);
        if (async && !forced_tile && async_bytes(J) > device.shared_per_block_optin) { continue; }
        if (!even && !forced_tile && J == 64 &&
            fits(ggml_cuda_mmq_get_config(type, 128, false, device.cc, prec))) {
            continue;
        }
        best.J       = J;
        best.I       = config.I;
        best.threads = config.nthreads;
        best.shared  = shared;
        if (J >= held) { break; }
    }
    if constexpr (async_matrix_built<type>() && prec == GGML_PREC_Q8) {
        if (async && best.J != 0 && async_bytes(best.J) <= device.shared_per_block_optin) {
            best.async  = copy;
            best.shared = async_bytes(best.J);
        }
    }
    return best;
}

template <ggml_type type, ggml_prec prec>
bool moe_matrix_fits_impl(int rows, int k, bool tail) {
    return select_moe_launch<type, prec>(rows, k, 1, tail).J != 0;
}

template <ggml_type type, int J, int async = 0, ggml_prec prec = GGML_PREC_Q8>
void launch_moe_matrix(const MatrixLaunch& launch, const void* const* experts, int stride_row,
                       int rows, int k, const MoeRouting& routing, int max_active, int pairs,
                       const int* activation, const float* y_scale, float* out,
                       cudaStream_t stream) {
    if (launch.shared > 48 * 1024) {
        raise_dynamic_shared_memory(moe_mul_mat_q<type, J, async, prec>,
                                    static_cast<int>(launch.shared));
    }
    constexpr int qk    = ggml_cuda_type_traits<type>::qk;
    constexpr int width = J == 16 ? 0 : J == 32 ? 1 : J == 64 ? 2 : 3;
    static_assert(kMatrixColumnTiles[width] == J, "MoeRouting lists tiles of width 16 << w");
    // Each active expert's tiles hold its pairs, the last one partly: no more than pairs / J
    // whole tiles and one partial tile per active expert.
    const int listed = (pairs + J - 1) / J + max_active;
    if (listed > routing.tile_capacity || listed > 65535) {
        throw std::invalid_argument("gguf moe matrix product: the routing lists fewer tiles");
    }
    const dim3 grid(rows / launch.I, listed, 1);
    const dim3 block(WARP_SIZE, launch.threads / WARP_SIZE, 1);
    moe_mul_mat_q<type, J, async, prec><<<grid, block, launch.shared, stream>>>(
        experts, activation, y_scale, routing.sorted, routing.bounds,
        routing.tiles + std::int64_t(width) * routing.tile_capacity, routing.tile_count + width,
        out, init_fastdiv_values(k / qk), rows, stride_row, pairs);
    check(cudaGetLastError(), "moe matrix product launch");
}

// The FP4 activation's K step and the offset of its column factors (matrix_activation.cuh).
constexpr int kFp4ActivationStep = 512;

template <ggml_type type, ggml_prec prec>
void moe_matrix_product_impl(const void* const* experts, std::int64_t row_bytes, int rows, int k,
                             const MoeRouting& routing, int max_active, int pairs, bool tail,
                             bool aligned, const void* activation, float* out,
                             cudaStream_t stream) {
    constexpr int block_bytes = ggml_cuda_type_traits<type>::bs;
    constexpr int qk          = ggml_cuda_type_traits<type>::qk;
    if (max_active <= 0 || pairs <= 0 || row_bytes % block_bytes != 0 ||
        row_bytes < std::int64_t(k / qk) * block_bytes) {
        throw std::invalid_argument("gguf moe matrix product: invalid geometry");
    }
    // `aligned`: every expert's base pointer is 16-byte aligned; the row stride sets the copy.
    const MatrixLaunch launch =
        select_moe_launch<type, prec>(rows, k, (pairs + max_active - 1) / max_active, tail,
                                      aligned ? async_copy_width<type>(row_bytes, 0) : 0,
                                      max_active);
    if (launch.J == 0) {
        throw std::invalid_argument("gguf moe matrix product: no tile fits this geometry");
    }
    const auto* y        = static_cast<const int*>(activation);
    const float* y_scale = nullptr;
    if constexpr (prec == GGML_PREC_Q4) {
        const int k_padded = (k + kFp4ActivationStep - 1) / kFp4ActivationStep * kFp4ActivationStep;
        y_scale            = reinterpret_cast<const float*>(
            static_cast<const char*>(activation) +
            std::size_t(pairs) * std::size_t(k_padded / QK_FP4_MMQ) * sizeof(block_fp4_mmq));
    }
    const int stride_row = static_cast<int>(row_bytes / block_bytes);
    const auto run = [&](auto tile) {
        constexpr int J = decltype(tile)::value;
        if constexpr (async_matrix_built<type>() && prec == GGML_PREC_Q8) {
            constexpr int word = ggml_cuda_mmq_async_word(type);
            if (launch.async == word) {
                return launch_moe_matrix<type, J, word>(launch, experts, stride_row, rows, k,
                                                        routing, max_active, pairs, y, y_scale,
                                                        out, stream);
            }
            if (launch.async == 4) {
                return launch_moe_matrix<type, J, 4>(launch, experts, stride_row, rows, k,
                                                     routing, max_active, pairs, y, y_scale, out,
                                                     stream);
            }
        }
        launch_moe_matrix<type, J, 0, prec>(launch, experts, stride_row, rows, k, routing,
                                            max_active, pairs, y, y_scale, out, stream);
    };
    switch (launch.J) {
    case 16: return run(std::integral_constant<int, 16>{});
    case 32: return run(std::integral_constant<int, 32>{});
    case 64: return run(std::integral_constant<int, 64>{});
    case 128: return run(std::integral_constant<int, 128>{});
    default:
        break;
    }
    throw std::invalid_argument("gguf moe matrix product: unexpected column tile");
}

} // namespace ninfer::ops::gguf::detail

// The routed experts' matrix product alone, for a type whose dense products take a BF16 GEMM.
#define NINFER_GGUF_MOE_MATRIX_PREC_INSTANCE(TYPE, PREC)                                           \
    template bool ninfer::ops::gguf::detail::moe_matrix_fits_impl<TYPE, PREC>(int, int, bool);     \
    template void ninfer::ops::gguf::detail::moe_matrix_product_impl<TYPE, PREC>(                  \
        const void* const*, std::int64_t, int, int, const ninfer::ops::gguf::MoeRouting&, int,     \
        int, bool, bool, const void*, float*, cudaStream_t)

#define NINFER_GGUF_MOE_MATRIX_INSTANCE(TYPE)                                                      \
    NINFER_GGUF_MOE_MATRIX_PREC_INSTANCE(TYPE, GGML_PREC_Q8)

// The dense products alone (a type without routed experts: PTQ1_0).
#define NINFER_GGUF_DENSE_MATRIX_INSTANCE(TYPE)                                                    \
    template std::size_t ninfer::ops::gguf::detail::matrix_fixup_bytes_impl<TYPE>(int, int, int);       \
    template void ninfer::ops::gguf::detail::matrix_product_impl<TYPE>(                            \
        const void*, std::int64_t, int, int, const void*, int, float*, std::int64_t, void*,        \
        cudaStream_t, bool, float*, const float*);                                                \
    template void ninfer::ops::gguf::detail::matrix_product_impl<TYPE, __nv_bfloat16, false>(    \
        const void*, std::int64_t, int, int, const void*, int, __nv_bfloat16*, std::int64_t, void*, \
        cudaStream_t, bool, float*, const float*);                                                \
    template void ninfer::ops::gguf::detail::matrix_product_impl<TYPE, __nv_bfloat16, true>(     \
        const void*, std::int64_t, int, int, const void*, int, __nv_bfloat16*, std::int64_t, void*, \
        cudaStream_t, bool, float*, const float*)

#define NINFER_GGUF_MATRIX_INSTANCE(TYPE)                                                          \
    NINFER_GGUF_DENSE_MATRIX_INSTANCE(TYPE);                                                       \
    NINFER_GGUF_MOE_MATRIX_INSTANCE(TYPE)
