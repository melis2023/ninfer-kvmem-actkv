// Entry points into the vendored ggml CUDA kernels and the vector kernel (ggml_bridge_vec.cuh). The
// activation quantizers follow ggml's q8_1, reading BF16 and optionally gathering the input columns.

#include "ggml_bridge.h"
#include "../../../core/work_observer.h"
#include "ggml_bridge_mmq_launch.cuh"
#include "ggml_bridge_tq1_g.cuh"
#include "ggml_bridge_vec_launch.cuh"
#include "matrix_activation.cuh"
#include "q8_1_value.cuh"

#include "../../common/device_tier.h"
#include "../../common/fixed_point.cuh"
#include "../../common/bf16_lt.h"
#include "../../common/cublas_call.h"

#include "ggml-cuda/dequantize.cuh"

#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <type_traits>

// ggml's GGML_ABORT/GGML_ASSERT land here; only the vendored headers' own invariants reach it.
extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "ggml abort at %s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::abort();
}

namespace ninfer::ops::gguf {
namespace detail {

[[nodiscard]] inline ggml_type to_ggml(GgmlType type) { return static_cast<ggml_type>(type); }

// The matrix kernel's activation carries one block_q8_1_mmq per 128 values per column; ggml
// over-reads up to one widest column tile past the end, so the plane keeps that much slack.
inline constexpr std::size_t kMatrixActivationSlack = 128 * sizeof(block_q8_1_mmq);
// MoeRouting lists the matrix kernel's work for each of the column tiles (kMatrixColumnTiles).
inline constexpr int kMoeTileWidths = 4;

const DeviceFacts& device_facts() {
    static std::array<DeviceFacts, kMaxBridgeDevices> facts{};
    static std::array<std::once_flag, kMaxBridgeDevices> once;
    int device = 0;
    check(cudaGetDevice(&device), "device");
    if (device < 0 || device >= int(facts.size())) {
        throw std::invalid_argument("gguf: device ordinal out of range");
    }
    std::call_once(once[device], [&] {
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, device), "device properties");
        facts[device].ordinal  = device;
        facts[device].cc       = 100 * properties.major + 10 * properties.minor;
        facts[device].sm_count = properties.multiProcessorCount;
        // On Pascal (sm_60, sm_61), sharedMemPerBlockOptin is 0; the usable limit is
        // sharedMemPerBlock (48 KiB).
        facts[device].shared_per_block_optin =
            std::max(properties.sharedMemPerBlock, properties.sharedMemPerBlockOptin);
    });
    return facts[device];
}

namespace {

// x BF16 [columns][k] -> the vector kernel's planar q8 activation: ggml's q8_1 numbers, one warp
// per 32 values, element i of column c read from x[c][input_columns[i]] when a gather is given.
// Grid row y takes columns y, y + gridDim.y, ... (a grid has at most 65535 rows).
constexpr int kQuantizeThreads = 256;
constexpr int kQuantizeRows    = 65535;

__launch_bounds__(kQuantizeThreads) __global__
    void quantize_vector_kernel(const __nv_bfloat16* __restrict__ x,
                                const std::int32_t* __restrict__ input_columns,
                                std::int8_t* __restrict__ qs, half2* __restrict__ ds, int k,
                                int columns, bool transposed) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) { return; }
    const int source = input_columns != nullptr ? input_columns[i] : i;
    for (int column = blockIdx.y; column < columns; column += gridDim.y) {
        quantize_q8_1_value(__bfloat162float(x[std::int64_t(column) * k + source]), i, column, qs,
                            ds, k, transposed);
    }
}

// FP32 columns: output column c reads x column source[c] (zeros for a negative entry), each value
// multiplied by scale[i] first when given.
__launch_bounds__(kQuantizeThreads) __global__
    void quantize_vector_f32_kernel(const float* __restrict__ x,
                                    const std::int32_t* __restrict__ source,
                                    const float* __restrict__ scale, std::int8_t* __restrict__ qs,
                                    half2* __restrict__ ds, int k, int columns,
                                    bool transposed) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) { return; }
    for (int column = blockIdx.y; column < columns; column += gridDim.y) {
        const int from = source != nullptr ? source[column] : column;
        float xi       = 0.0f;
        if (from >= 0) {
            xi = x[std::int64_t(from) * k + i];
            if (scale != nullptr) { xi = __fmul_rn(xi, scale[i]); }
        }
        quantize_q8_1_value<false>(xi, i, column, qs, ds, k, transposed);
    }
}

using VectorLaunch = void (*)(const VecJobs&, int, bool, cudaStream_t);
using MoeLaunch    = void (*)(const MoeVecArgs&, int, int, bool, cudaStream_t);

MoeLaunch moe_launcher(GgmlType type) {
    switch (type) {
    case GgmlType::Q8_0:
        return moe_launch<GGML_TYPE_Q8_0>;
    case GgmlType::Q4_0:
        return moe_launch<GGML_TYPE_Q4_0>;
    case GgmlType::Q5_0:
        return moe_launch<GGML_TYPE_Q5_0>;
    case GgmlType::Q1_0:
        return moe_launch<GGML_TYPE_Q1_0>;
    case GgmlType::Q4_1:
        return moe_launch<GGML_TYPE_Q4_1>;
    case GgmlType::Q5_1:
        return moe_launch<GGML_TYPE_Q5_1>;
    case GgmlType::Q2_0:
        return moe_launch<GGML_TYPE_Q2_0>;
    case GgmlType::Q2_K:
        return moe_launch<GGML_TYPE_Q2_K>;
    case GgmlType::Q3_K:
        return moe_launch<GGML_TYPE_Q3_K>;
    case GgmlType::Q4_K:
        return moe_launch<GGML_TYPE_Q4_K>;
    case GgmlType::Q5_K:
        return moe_launch<GGML_TYPE_Q5_K>;
    case GgmlType::Q6_K:
        return moe_launch<GGML_TYPE_Q6_K>;
    case GgmlType::IQ2_XXS:
        return moe_launch<GGML_TYPE_IQ2_XXS>;
    case GgmlType::IQ2_XS:
        return moe_launch<GGML_TYPE_IQ2_XS>;
    case GgmlType::IQ2_S:
        return moe_launch<GGML_TYPE_IQ2_S>;
    case GgmlType::IQ3_XXS:
        return moe_launch<GGML_TYPE_IQ3_XXS>;
    case GgmlType::IQ3_S:
        return moe_launch<GGML_TYPE_IQ3_S>;
    case GgmlType::IQ1_S:
        return moe_launch<GGML_TYPE_IQ1_S>;
    case GgmlType::IQ1_M:
        return moe_launch<GGML_TYPE_IQ1_M>;
    case GgmlType::IQ4_NL:
        return moe_launch<GGML_TYPE_IQ4_NL>;
    case GgmlType::IQ4_XS:
        return moe_launch<GGML_TYPE_IQ4_XS>;
    case GgmlType::MXFP4:
        return moe_launch<GGML_TYPE_MXFP4>;
    case GgmlType::NVFP4:
        return moe_launch<GGML_TYPE_NVFP4>;
    case GgmlType::TQ2_T: return moe_launch<GGML_TYPE_TQ2_T>;
    case GgmlType::TQK6: return moe_launch<GGML_TYPE_TQK6>;
    case GgmlType::TQK7: return moe_launch<GGML_TYPE_TQK7>;
    case GgmlType::TQP5: return moe_launch<GGML_TYPE_TQP5>;
    case GgmlType::TQP6: return moe_launch<GGML_TYPE_TQP6>;
    case GgmlType::TQP7: return moe_launch<GGML_TYPE_TQP7>;
    case GgmlType::T3_2:
        return moe_launch<GGML_TYPE_T3_2>;
    case GgmlType::PTQ1_0:
    case GgmlType::TQ1_G: break; // dense products only
    }
    throw std::invalid_argument("gguf moe product: unsupported block type");
}

template <class Args>
using DecodeLaunch = void (*)(const Args&, int, cudaStream_t);

template <class Fn, template <ggml_type> class Pick>
Fn decode_launcher(GgmlType type) {
    switch (type) {
    case GgmlType::Q8_0: return Pick<GGML_TYPE_Q8_0>::launch;
    case GgmlType::Q4_0: return Pick<GGML_TYPE_Q4_0>::launch;
    case GgmlType::Q5_0: return Pick<GGML_TYPE_Q5_0>::launch;
    case GgmlType::Q1_0: return Pick<GGML_TYPE_Q1_0>::launch;
    case GgmlType::Q4_1: return Pick<GGML_TYPE_Q4_1>::launch;
    case GgmlType::Q5_1: return Pick<GGML_TYPE_Q5_1>::launch;
    case GgmlType::Q2_0: return Pick<GGML_TYPE_Q2_0>::launch;
    case GgmlType::Q2_K: return Pick<GGML_TYPE_Q2_K>::launch;
    case GgmlType::Q3_K: return Pick<GGML_TYPE_Q3_K>::launch;
    case GgmlType::Q4_K: return Pick<GGML_TYPE_Q4_K>::launch;
    case GgmlType::Q5_K: return Pick<GGML_TYPE_Q5_K>::launch;
    case GgmlType::Q6_K: return Pick<GGML_TYPE_Q6_K>::launch;
    case GgmlType::IQ2_XXS: return Pick<GGML_TYPE_IQ2_XXS>::launch;
    case GgmlType::IQ2_XS: return Pick<GGML_TYPE_IQ2_XS>::launch;
    case GgmlType::IQ2_S: return Pick<GGML_TYPE_IQ2_S>::launch;
    case GgmlType::IQ3_XXS: return Pick<GGML_TYPE_IQ3_XXS>::launch;
    case GgmlType::IQ3_S: return Pick<GGML_TYPE_IQ3_S>::launch;
    case GgmlType::IQ1_S: return Pick<GGML_TYPE_IQ1_S>::launch;
    case GgmlType::IQ1_M: return Pick<GGML_TYPE_IQ1_M>::launch;
    case GgmlType::IQ4_NL: return Pick<GGML_TYPE_IQ4_NL>::launch;
    case GgmlType::IQ4_XS: return Pick<GGML_TYPE_IQ4_XS>::launch;
    case GgmlType::MXFP4: return Pick<GGML_TYPE_MXFP4>::launch;
    case GgmlType::NVFP4: return Pick<GGML_TYPE_NVFP4>::launch;
    case GgmlType::TQ2_T: return Pick<GGML_TYPE_TQ2_T>::launch;
    case GgmlType::TQK6: return Pick<GGML_TYPE_TQK6>::launch;
    case GgmlType::TQK7: return Pick<GGML_TYPE_TQK7>::launch;
    case GgmlType::TQP5: return Pick<GGML_TYPE_TQP5>::launch;
    case GgmlType::TQP6: return Pick<GGML_TYPE_TQP6>::launch;
    case GgmlType::TQP7: return Pick<GGML_TYPE_TQP7>::launch;
    case GgmlType::T3_2:
        return Pick<GGML_TYPE_T3_2>::launch;
    case GgmlType::PTQ1_0:
    case GgmlType::TQ1_G: break; // dense products only
    }
    throw std::invalid_argument("gguf moe decode: unsupported block type");
}

template <ggml_type type>
struct PickUp {
    static constexpr auto launch = &moe_decode_up_launch<type>;
};
template <ggml_type type>
struct PickDown {
    static constexpr auto launch = &moe_decode_down_launch<type>;
};
template <ggml_type type>
struct PickPrep {
    static constexpr auto launch = &moe_decode_prep_launch<type>;
};

template <ggml_type type>
struct PickWide {
    static constexpr auto launch = &moe_decode_wide_fits<type>;
};

// One block: the pairs of each expert counted, scanned into bounds, then placed. The experts with
// pairs are listed in ascending order, and so are the column tiles of each tile width that hold
// any pair (MoeRouting::tiles). With `small_active` (moe_sort_routes_split), the experts with 1 to
// `vector_pairs` pairs are listed there as well, and the column tiles of the others in
// `large_tiles`.
constexpr int kSortThreads = 1024;
static_assert(sizeof(kMatrixColumnTiles) / sizeof(int) == kMoeTileWidths &&
                  kMatrixColumnTiles[0] == 16 && kMatrixColumnTiles[1] == 32 &&
                  kMatrixColumnTiles[2] == 64 && kMatrixColumnTiles[3] == 128,
              "MoeRouting lists tiles of width 16 << w");

int moe_tile_capacity(int experts, int pairs) {
    return (pairs + kMatrixColumnTiles[0] - 1) / kMatrixColumnTiles[0] + std::min(experts, pairs);
}

__launch_bounds__(kSortThreads) __global__
    void moe_sort_kernel(const std::int32_t* __restrict__ ids, int pairs, int experts,
                         std::int32_t* __restrict__ bounds, std::int32_t* __restrict__ sorted,
                         std::int32_t* __restrict__ active,
                         std::int32_t* __restrict__ active_count,
                         std::int32_t* __restrict__ tile_count, std::int32_t* __restrict__ tiles,
                         int tile_capacity, int vector_pairs, std::int32_t* __restrict__ small_active,
                         std::int32_t* __restrict__ small_count,
                         std::int32_t* __restrict__ large_tile_count,
                         std::int32_t* __restrict__ large_tiles) {
    extern __shared__ int shared[];
    const bool split = small_active != nullptr; // uniform over the block
    int* count  = shared;
    int* cursor = shared + experts;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) { count[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p];
        if (e >= 0 && e < experts) { atomicAdd(count + e, 1); }
    }
    __syncthreads();
    // Each thread owns a run of consecutive experts; two block scans give every run its first
    // pair and its first active slot.
    using Scan = cub::BlockScan<int, kSortThreads>;
    __shared__ typename Scan::TempStorage scan;
    const int per   = (experts + kSortThreads - 1) / kSortThreads;
    const int first = threadIdx.x * per;
    const auto small = [&](int e) { return count[e] != 0 && count[e] <= vector_pairs; };
    int owned = 0, used = 0, few = 0;
    for (int e = first; e < min(first + per, experts); ++e) {
        owned += count[e];
        used += count[e] != 0;
        few += split && small(e);
    }
    int run = 0, listed = 0, listed_total = 0, small_at = 0, small_total = 0;
    Scan(scan).ExclusiveSum(owned, run);
    __syncthreads();
    Scan(scan).ExclusiveSum(used, listed, listed_total);
    if (split) {
        __syncthreads();
        Scan(scan).ExclusiveSum(few, small_at, small_total);
    }
    for (int e = first; e < min(first + per, experts); ++e) {
        bounds[e] = run;
        cursor[e] = run;
        run += count[e];
        if (count[e] != 0) { active[listed++] = e; }
        if (split && small(e)) { small_active[small_at++] = e; }
    }
    if (threadIdx.x == kSortThreads - 1) {
        bounds[experts] = run;
        *active_count   = listed_total;
        if (split) { *small_count = small_total; }
    }
    // Each width's tiles: a scan over the runs of how many tiles their experts' pairs fill.
#pragma unroll 1
    for (int w = 0; w < kMoeTileWidths; ++w) {
        const int width = 16 << w;
        int filled = 0, large = 0;
        for (int e = first; e < min(first + per, experts); ++e) {
            const int n = (count[e] + width - 1) / width;
            filled += n;
            large += split && count[e] > vector_pairs ? n : 0;
        }
        int at = 0, total = 0;
        __syncthreads();
        Scan(scan).ExclusiveSum(filled, at, total);
        std::int32_t* list = tiles + std::int64_t(w) * tile_capacity;
        for (int e = first; e < min(first + per, experts); ++e) {
            for (int tile = 0; tile * width < count[e]; ++tile) { list[at++] = e | tile << 16; }
        }
        if (threadIdx.x == kSortThreads - 1) { tile_count[w] = total; }
        if (split) {
            int large_at = 0, large_total = 0;
            __syncthreads();
            Scan(scan).ExclusiveSum(large, large_at, large_total);
            std::int32_t* large_list = large_tiles + std::int64_t(w) * tile_capacity;
            for (int e = first; e < min(first + per, experts); ++e) {
                if (count[e] <= vector_pairs) { continue; }
                for (int tile = 0; tile * width < count[e]; ++tile) {
                    large_list[large_at++] = e | tile << 16;
                }
            }
            if (threadIdx.x == kSortThreads - 1) { large_tile_count[w] = large_total; }
        }
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p];
        if (e >= 0 && e < experts) { sorted[atomicAdd(cursor + e, 1)] = p; }
    }
    // Positions past the kept pairs name pair 0, so a consumer that reads every position (the
    // matrix activation's gather) reads a real column.
    for (int p = bounds[experts] + threadIdx.x; p < pairs; p += blockDim.x) { sorted[p] = 0; }
}

constexpr int kFastSortThreads = 128;

__launch_bounds__(kFastSortThreads) __global__
    void moe_local_sort_vector_kernel(const std::int32_t* __restrict__ ids, int pairs, int begin,
                                      int experts, std::int32_t* __restrict__ local,
                                      std::int32_t* __restrict__ bounds,
                                      std::int32_t* __restrict__ sorted,
                                      std::int32_t* __restrict__ active,
                                      std::int32_t* __restrict__ active_count) {
    __shared__ int count[512];
    __shared__ int cursor[512];
    __shared__ int warp_own[4];
    __shared__ int warp_act[4];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int e = tid; e < experts; e += kFastSortThreads) { count[e] = 0; }
    __syncthreads();
    int expert = -1;
    if (tid < pairs) {
        const int id = ids[tid];
        if (id >= begin && id < begin + experts) {
            expert = id - begin;
            atomicAdd(count + expert, 1);
        }
        local[tid] = expert;
    }
    __syncthreads();
    const int per   = (experts + kFastSortThreads - 1) / kFastSortThreads;
    const int first = tid * per;
    const int last  = min(first + per, experts);
    int owned = 0, used = 0;
    for (int e = first; e < last; ++e) {
        owned += count[e];
        used += count[e] != 0 ? 1 : 0;
    }
    int o_scan = owned, u_scan = used;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int po = __shfl_up_sync(0xFFFFFFFFu, o_scan, d);
        const int pu = __shfl_up_sync(0xFFFFFFFFu, u_scan, d);
        if (lane >= d) {
            o_scan += po;
            u_scan += pu;
        }
    }
    if (lane == 31) {
        warp_own[warp] = o_scan;
        warp_act[warp] = u_scan;
    }
    __syncthreads();
    int o_base = o_scan - owned;
    int u_base = u_scan - used;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < warp) {
            o_base += warp_own[w];
            u_base += warp_act[w];
        }
    }
    int run = o_base, listed = u_base;
    for (int e = first; e < last; ++e) {
        bounds[e] = run;
        cursor[e] = run;
        run += count[e];
        if (count[e] != 0) { active[listed++] = e; }
    }
    if (tid == kFastSortThreads - 1) {
        bounds[experts] = run;
        *active_count   = listed;
    }
    __syncthreads();
    if (expert >= 0) { sorted[atomicAdd(cursor + expert, 1)] = tid; }
    __syncthreads();
    for (int p = bounds[experts] + tid; p < pairs; p += kFastSortThreads) { sorted[p] = 0; }
}

VectorLaunch vector_launch(GgmlType type) {
    switch (type) {
    case GgmlType::Q8_0: return vec_launch<GGML_TYPE_Q8_0>;
    case GgmlType::Q4_0:
        return vec_launch<GGML_TYPE_Q4_0>;
    case GgmlType::Q5_0:
        return vec_launch<GGML_TYPE_Q5_0>;
    case GgmlType::Q1_0:
        return vec_launch<GGML_TYPE_Q1_0>;
    case GgmlType::Q4_1:
        return vec_launch<GGML_TYPE_Q4_1>;
    case GgmlType::Q5_1:
        return vec_launch<GGML_TYPE_Q5_1>;
    case GgmlType::Q2_0:
        return vec_launch<GGML_TYPE_Q2_0>;
    case GgmlType::Q2_K: return vec_launch<GGML_TYPE_Q2_K>;
    case GgmlType::Q3_K: return vec_launch<GGML_TYPE_Q3_K>;
    case GgmlType::Q4_K: return vec_launch<GGML_TYPE_Q4_K>;
    case GgmlType::Q5_K: return vec_launch<GGML_TYPE_Q5_K>;
    case GgmlType::Q6_K: return vec_launch<GGML_TYPE_Q6_K>;
    case GgmlType::IQ2_XXS: return vec_launch<GGML_TYPE_IQ2_XXS>;
    case GgmlType::IQ2_XS: return vec_launch<GGML_TYPE_IQ2_XS>;
    case GgmlType::IQ2_S: return vec_launch<GGML_TYPE_IQ2_S>;
    case GgmlType::IQ3_XXS: return vec_launch<GGML_TYPE_IQ3_XXS>;
    case GgmlType::IQ3_S: return vec_launch<GGML_TYPE_IQ3_S>;
    case GgmlType::IQ1_S: return vec_launch<GGML_TYPE_IQ1_S>;
    case GgmlType::IQ1_M: return vec_launch<GGML_TYPE_IQ1_M>;
    case GgmlType::IQ4_NL: return vec_launch<GGML_TYPE_IQ4_NL>;
    case GgmlType::IQ4_XS: return vec_launch<GGML_TYPE_IQ4_XS>;
    case GgmlType::MXFP4: return vec_launch<GGML_TYPE_MXFP4>;
    case GgmlType::NVFP4: return vec_launch<GGML_TYPE_NVFP4>;
    case GgmlType::PTQ1_0: return vec_launch<GGML_TYPE_PTQ1_0>;
    case GgmlType::TQ1_G: return vec_launch<GGML_TYPE_TQ1_G>;
    case GgmlType::TQ2_T:
    case GgmlType::TQK6:
    case GgmlType::TQK7:
    case GgmlType::TQP5:
    case GgmlType::TQP6:
    case GgmlType::TQP7:
    case GgmlType::T3_2:
        break; // routed experts only
    }
    throw std::invalid_argument("gguf vector product: unsupported block type");
}

VecArgs vector_args(const void* weight, std::int64_t row_bytes, int rows, int k,
                    const void* activation, int columns, const VecStore& out) {
    const auto* base = static_cast<const std::uint8_t*>(activation);
    return VecArgs{static_cast<const std::uint8_t*>(weight),
                   row_bytes,
                   rows,
                   k,
                   reinterpret_cast<const std::int8_t*>(base),
                   reinterpret_cast<const half2*>(base + vec_scales_offset(k, columns)),
                   out};
}

constexpr int kMatrixQuantizeThreads = 128;

static_assert(sizeof(block_q8_1_mmq) == sizeof(matrix_detail::Block));
static_assert(int(MMQ_Q8_1_DS_LAYOUT_D4) == matrix_detail::kD4 &&
              int(MMQ_Q8_1_DS_LAYOUT_DS4) == matrix_detail::kDS4 &&
              int(MMQ_Q8_1_DS_LAYOUT_D2S6) == matrix_detail::kD2S6);

// Values i0 .. i0 + 3 of column `column` into the matrix kernel's activation; every lane of the
// warp takes part.
template <mmq_q8_1_ds_layout ds_layout>
__device__ __forceinline__ void quantize_matrix_values(float4 xi, std::int64_t i0, int column,
                                                       block_q8_1_mmq* __restrict__ y,
                                                       int columns, bool shared = false) {
    matrix_detail::quantize_values<int(ds_layout)>(
        xi, i0, column, reinterpret_cast<matrix_detail::Block*>(y), columns, shared);
}

// Output column c reads x column column_map[c] / column_group (c without a map), its values
// gathered through input_columns when given; values from k up to k_padded are zero.
template <mmq_q8_1_ds_layout ds_layout>
__global__ void quantize_matrix_kernel(const __nv_bfloat16* __restrict__ x,
                                       const std::int32_t* __restrict__ input_columns,
                                       const std::int32_t* __restrict__ column_map,
                                       int column_group, block_q8_1_mmq* __restrict__ y, int k,
                                       int k_padded, int columns, bool shared) {
    const std::int64_t i0 = (std::int64_t(blockDim.x) * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= k_padded) { return; }
    const int column             = blockIdx.x;
    const int source_column = column_map != nullptr ? column_map[column] / column_group : column;
    const __nv_bfloat16* source = x + std::int64_t(source_column) * k;
    float4 xi;
    if (i0 >= k) {
        xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (input_columns != nullptr) {
        xi = make_float4(__bfloat162float(source[input_columns[i0 + 0]]),
                         __bfloat162float(source[input_columns[i0 + 1]]),
                         __bfloat162float(source[input_columns[i0 + 2]]),
                         __bfloat162float(source[input_columns[i0 + 3]]));
    } else {
        const uint2 words = *reinterpret_cast<const uint2*>(source + i0);
        const float2 lo   = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words.x));
        const float2 hi   = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words.y));
        xi                = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    quantize_matrix_values<ds_layout>(xi, i0, column, y, columns, shared);
}

// FP32 columns of a MoE product in routing order: output column c reads x column
// source[column_map[c]] (zeros for a negative entry), each value multiplied by scale[i] first when
// given; values from k up to k_padded are zero. k is a multiple of 4.
template <mmq_q8_1_ds_layout ds_layout>
__global__ void quantize_matrix_f32_kernel(const float* __restrict__ x,
                                           const std::int32_t* __restrict__ source,
                                           const std::int32_t* __restrict__ column_map,
                                           const float* __restrict__ scale,
                                           block_q8_1_mmq* __restrict__ y, int k, int k_padded,
                                           int columns) {
    const std::int64_t i0 = (std::int64_t(blockDim.x) * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= k_padded) { return; }
    const int column = blockIdx.x;
    const int pair   = column_map[column];
    const int from   = source != nullptr ? source[pair] : pair;
    float4 xi        = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < k && from >= 0) {
        xi = *reinterpret_cast<const float4*>(x + std::int64_t(from) * k + i0);
        if (scale != nullptr) {
            xi = make_float4(__fmul_rn(xi.x, scale[i0 + 0]), __fmul_rn(xi.y, scale[i0 + 1]),
                             __fmul_rn(xi.z, scale[i0 + 2]), __fmul_rn(xi.w, scale[i0 + 3]));
        }
    }
    quantize_matrix_values<ds_layout>(xi, i0, column, y, columns);
}

__global__ void store_plane_kernel(const float* __restrict__ in, std::int64_t in_column_stride,
                                   int rows, VecStore out) {
    const int row    = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = blockIdx.y;
    if (row >= rows) { return; }
    vec_store(out, row, column, in[column * in_column_stride + row] * out.scale);
}

__global__ void fill_scales_kernel(float value, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = value; }
}

// Block (row, part): the row's values [256 part, 256 part + 256). Without `ids` the rows are the
// table's own, in order.
template <typename T>
__global__ void bf16_rows_kernel(const __nv_bfloat16* __restrict__ table, int k,
                                 const std::int32_t* __restrict__ ids, T* __restrict__ out,
                                 std::int64_t out_stride) {
    const int i = int(blockIdx.y) * blockDim.x + int(threadIdx.x);
    if (i >= k) { return; }
    const std::int64_t r = blockIdx.x;
    const __nv_bfloat16 v = table[(ids != nullptr ? std::int64_t(ids[r]) : r) * k + i];
    if constexpr (std::is_same_v<T, float>) {
        out[r * out_stride + i] = __bfloat162float(v);
    } else {
        out[r * out_stride + i] = v;
    }
}

__global__ void gather_columns_kernel(const __nv_bfloat16* __restrict__ x, int k,
                                      const std::int32_t* __restrict__ input_columns,
                                      __nv_bfloat16* __restrict__ out) {
    const int i      = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = blockIdx.y;
    if (i >= k) { return; }
    out[std::int64_t(column) * k + i] = x[std::int64_t(column) * k + input_columns[i]];
}

// Types whose blocks are narrower than the 256-value super-block one kernel block decodes: their
// rows need only be whole blocks, so the last super-block of a row may be partial.
template <ggml_type type>
inline constexpr bool kSmallBlocks =
    type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q5_0 ||
    type == GGML_TYPE_Q2_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4 ||
    type == GGML_TYPE_NVFP4 || type == GGML_TYPE_PTQ1_0 || type == GGML_TYPE_Q1_0 ||
    type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_TQ1_G;

template <ggml_type type, int threads, typename dst_t>
__global__ void dequantize_rows_kernel(const char* __restrict__ weight, std::int64_t row_bytes,
                                       const std::int32_t* __restrict__ row_ids,
                                       dst_t* __restrict__ out, std::int64_t out_row_stride,
                                       int k) {
    const int row          = blockIdx.y;
    const std::int64_t src = row_ids != nullptr ? row_ids[row] : row;
    const void* x          = weight + src * row_bytes;
    dst_t* y               = out + std::int64_t(row) * out_row_stride + std::int64_t(blockIdx.x) * QK_K;
    const int count        = min(QK_K, k - int(blockIdx.x) * QK_K);
    if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0* blocks = static_cast<const block_q8_0*>(x) + blockIdx.x * (QK_K / QK8_0);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_q8_0& b = blocks[i / QK8_0];
            y[i] = ggml_cuda_cast<dst_t>(__half2float(b.d) * b.qs[i % QK8_0]);
        }
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        const block_q4_0* blocks = static_cast<const block_q4_0*>(x) + blockIdx.x * (QK_K / QK4_0);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_q4_0& b = blocks[i / QK4_0];
            const int j         = i % QK4_0;
            const int code      = j < QK4_0 / 2 ? (b.qs[j] & 0xF) : (b.qs[j - QK4_0 / 2] >> 4);
            y[i]                = ggml_cuda_cast<dst_t>(__half2float(b.d) * float(code - 8));
        }
    } else if constexpr (type == GGML_TYPE_Q5_0) {
        const block_q5_0* blocks = static_cast<const block_q5_0*>(x) + blockIdx.x * (QK_K / QK5_0);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_q5_0& b = blocks[i / QK5_0];
            const int j         = i % QK5_0;
            std::uint32_t qh;
            memcpy(&qh, b.qh, sizeof(qh));
            const int low  = j < QK5_0 / 2 ? (b.qs[j] & 0xF) : (b.qs[j - QK5_0 / 2] >> 4);
            const int code = low | int(((qh >> j) & 1u) << 4);
            y[i]           = ggml_cuda_cast<dst_t>(__half2float(b.d) * float(code - 16));
        }
    } else if constexpr (type == GGML_TYPE_Q1_0) {
        const block_q1_0* blocks = static_cast<const block_q1_0*>(x) + blockIdx.x * (QK_K / QK1_0);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_q1_0& b = blocks[i / QK1_0];
            const int j         = i % QK1_0;
            const float d       = __half2float(b.d);
            y[i]                = ggml_cuda_cast<dst_t>((b.qs[j / 8] >> (j % 8)) & 1 ? d : -d);
        }
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        const block_q4_1* blocks = static_cast<const block_q4_1*>(x) + blockIdx.x * (QK_K / QK4_1);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_q4_1& b = blocks[i / QK4_1];
            const int j         = i % QK4_1;
            const int code      = j < QK4_1 / 2 ? (b.qs[j] & 0xF) : (b.qs[j - QK4_1 / 2] >> 4);
            y[i] = ggml_cuda_cast<dst_t>(__half2float(b.dm.x) * float(code) + __half2float(b.dm.y));
        }
    } else if constexpr (type == GGML_TYPE_Q5_1) {
        const block_q5_1* blocks = static_cast<const block_q5_1*>(x) + blockIdx.x * (QK_K / QK5_1);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_q5_1& b = blocks[i / QK5_1];
            const int j         = i % QK5_1;
            std::uint32_t qh;
            memcpy(&qh, b.qh, sizeof(qh));
            const int low  = j < QK5_1 / 2 ? (b.qs[j] & 0xF) : (b.qs[j - QK5_1 / 2] >> 4);
            const int code = low | int(((qh >> j) & 1u) << 4);
            y[i] = ggml_cuda_cast<dst_t>(__half2float(b.dm.x) * float(code) + __half2float(b.dm.y));
        }
    } else if constexpr (type == GGML_TYPE_Q2_0) {
        const block_q2_0* blocks = static_cast<const block_q2_0*>(x) + blockIdx.x * (QK_K / QK2_0);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_q2_0& b = blocks[i / QK2_0];
            const int j         = i % QK2_0;
            const int code      = (b.qs[j / 4] >> (2 * (j % 4))) & 3;
            y[i]                = ggml_cuda_cast<dst_t>(__half2float(b.d) * float(code - 1));
        }
    } else if constexpr (type == GGML_TYPE_PTQ1_0) {
        const block_ptq1_0* blocks =
            static_cast<const block_ptq1_0*>(x) + blockIdx.x * (QK_K / QK_PTQ1_0);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_ptq1_0& b = blocks[i / QK_PTQ1_0];
            const int e           = i % QK_PTQ1_0;
            // ggml-common.h block_ptq1_0: the byte holding value e and its base-3 digit t.
            int byte, t;
            if (e < 80) {
                byte = b.qs[e % 16];
                t    = e / 16;
            } else if (e < 120) {
                byte = b.qs[16 + (e - 80) % 8];
                t    = (e - 80) / 8;
            } else {
                byte = b.qh[(e - 120) % 2];
                t    = (e - 120) / 2;
            }
            constexpr int kPow3[5] = {1, 3, 9, 27, 81};
            const int digit        = (((byte * kPow3[t]) & 0xFF) * 3) >> 8;
            y[i] = ggml_cuda_cast<dst_t>(__half2float(b.d) * float(digit - 1));
        }
    } else if constexpr (type == GGML_TYPE_TQ1_G) {
        // 256 values per block, only 2-byte aligned (58-byte stride): byte reads via tq1g::value.
        const auto* block = static_cast<const std::uint8_t*>(x) + std::int64_t(blockIdx.x) * 58;
        for (int i = threadIdx.x; i < count; i += threads) {
            y[i] = ggml_cuda_cast<dst_t>(tq1g::value(block, i));
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        dequantize_q2_K(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        dequantize_q3_K(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        dequantize_q4_K(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        dequantize_q5_K(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        dequantize_q6_K(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        dequantize_iq2_xxs(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        dequantize_iq2_xs(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        dequantize_iq2_s(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        dequantize_iq3_xxs(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        dequantize_iq3_s(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        dequantize_iq1_s(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        dequantize_iq1_m(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl* blocks =
            static_cast<const block_iq4_nl*>(x) + blockIdx.x * (QK_K / QK4_NL);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_iq4_nl& b = blocks[i / QK4_NL];
            const int j           = i % QK4_NL;
            const int code        = j < QK4_NL / 2 ? (b.qs[j] & 0xF) : (b.qs[j - QK4_NL / 2] >> 4);
            y[i] = ggml_cuda_cast<dst_t>(__half2float(b.d) * float(kvalues_iq4nl[code]));
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        dequantize_iq4_xs(x, blockIdx.x, y, threadIdx.x);
    } else if constexpr (type == GGML_TYPE_MXFP4) {
        const block_mxfp4* blocks = static_cast<const block_mxfp4*>(x) + blockIdx.x * (QK_K / QK_MXFP4);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_mxfp4& b = blocks[i / QK_MXFP4];
            const int j          = i % QK_MXFP4;
            const int code       = j < QK_MXFP4 / 2 ? (b.qs[j] & 0xF) : (b.qs[j - QK_MXFP4 / 2] >> 4);
            y[i] = ggml_cuda_cast<dst_t>(ggml_cuda_e8m0_to_fp32(b.e) * 0.5f * float(kvalues_mxfp4[code]));
        }
    } else if constexpr (type == GGML_TYPE_NVFP4) {
        const block_nvfp4* blocks = static_cast<const block_nvfp4*>(x) + blockIdx.x * (QK_K / QK_NVFP4);
        for (int i = threadIdx.x; i < count; i += threads) {
            const block_nvfp4& b = blocks[i / QK_NVFP4];
            const int sub        = (i % QK_NVFP4) / QK_NVFP4_SUB;
            const int j          = i % QK_NVFP4_SUB;
            const int byte       = b.qs[8 * sub + j % 8];
            const int code       = j < 8 ? (byte & 0xF) : (byte >> 4);
            y[i] = ggml_cuda_cast<dst_t>(ue4m3_half(b.d[sub]) * float(kvalues_mxfp4[code]));
        }
    }
}

template <ggml_type type, int threads, typename dst_t>
void launch_dequantize(const void* weight, std::int64_t row_bytes, int k,
                       const std::int32_t* row_ids, int rows, dst_t* out,
                       std::int64_t out_row_stride, cudaStream_t stream) {
    if (k <= 0 || k % (kSmallBlocks<type> ? ggml_cuda_type_traits<type>::qk : QK_K) != 0 ||
        rows <= 0) {
        throw std::invalid_argument("gguf dequantize: K must be whole blocks of the type");
    }
    // The slice decoders write whole 16-byte groups; this kernel stays for the rest.
    if constexpr (kSliceDequantize<type>) {
        if (out_row_stride % 8 == 0 && reinterpret_cast<std::uintptr_t>(out) % 16 == 0) {
            slice_dequantize<type>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
            return;
        }
    }
    dequantize_rows_kernel<type, threads, dst_t>
        <<<dim3((k + QK_K - 1) / QK_K, rows, 1), threads, 0, stream>>>(
            static_cast<const char*>(weight), row_bytes, row_ids, out, out_row_stride, k);
    check(cudaGetLastError(), "dequantize launch");
}

template <typename dst_t>
void dispatch_dequantize(GgmlType type, const void* weight, std::int64_t row_bytes, int k,
                         const std::int32_t* row_ids, int rows, dst_t* out,
                         std::int64_t out_row_stride, cudaStream_t stream) {
    switch (type) {
    case GgmlType::Q8_0: return launch_dequantize<GGML_TYPE_Q8_0, 64>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::Q4_0:
        return launch_dequantize<GGML_TYPE_Q4_0, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                     out_row_stride, stream);
    case GgmlType::Q5_0:
        return launch_dequantize<GGML_TYPE_Q5_0, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                     out_row_stride, stream);
    case GgmlType::Q1_0:
        return launch_dequantize<GGML_TYPE_Q1_0, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                     out_row_stride, stream);
    case GgmlType::Q4_1:
        return launch_dequantize<GGML_TYPE_Q4_1, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                     out_row_stride, stream);
    case GgmlType::Q5_1:
        return launch_dequantize<GGML_TYPE_Q5_1, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                     out_row_stride, stream);
    case GgmlType::Q2_0:
        return launch_dequantize<GGML_TYPE_Q2_0, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                     out_row_stride, stream);
    case GgmlType::Q2_K: return launch_dequantize<GGML_TYPE_Q2_K, 64>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::Q3_K: return launch_dequantize<GGML_TYPE_Q3_K, 64>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::Q4_K: return launch_dequantize<GGML_TYPE_Q4_K, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::Q5_K: return launch_dequantize<GGML_TYPE_Q5_K, 64>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::Q6_K: return launch_dequantize<GGML_TYPE_Q6_K, 64>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ2_XXS: return launch_dequantize<GGML_TYPE_IQ2_XXS, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ2_XS: return launch_dequantize<GGML_TYPE_IQ2_XS, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ2_S: return launch_dequantize<GGML_TYPE_IQ2_S, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ3_XXS: return launch_dequantize<GGML_TYPE_IQ3_XXS, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ3_S: return launch_dequantize<GGML_TYPE_IQ3_S, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ1_S: return launch_dequantize<GGML_TYPE_IQ1_S, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ1_M: return launch_dequantize<GGML_TYPE_IQ1_M, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ4_NL: return launch_dequantize<GGML_TYPE_IQ4_NL, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::IQ4_XS: return launch_dequantize<GGML_TYPE_IQ4_XS, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::MXFP4: return launch_dequantize<GGML_TYPE_MXFP4, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::NVFP4: return launch_dequantize<GGML_TYPE_NVFP4, 32>(weight, row_bytes, k, row_ids, rows, out, out_row_stride, stream);
    case GgmlType::PTQ1_0:
        return launch_dequantize<GGML_TYPE_PTQ1_0, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                       out_row_stride, stream);
    case GgmlType::TQ1_G:
        return launch_dequantize<GGML_TYPE_TQ1_G, 64>(weight, row_bytes, k, row_ids, rows, out,
                                                      out_row_stride, stream);
    case GgmlType::TQ2_T:
    case GgmlType::TQK6:
    case GgmlType::TQK7:
    case GgmlType::TQP5:
    case GgmlType::TQP6:
    case GgmlType::TQP7:
    case GgmlType::T3_2:
        break; // routed experts only
    }
    throw std::invalid_argument("gguf dequantize: unsupported block type");
}

} // namespace
} // namespace detail

BlockShape block_shape(GgmlType type) {
    switch (type) {
    case GgmlType::Q8_0: return {32, 34};
    case GgmlType::Q4_0:
        return {32, 18};
    case GgmlType::Q5_0:
        return {32, 22};
    case GgmlType::Q2_0:
        return {64, 18};
    case GgmlType::Q2_K: return {256, 84};
    case GgmlType::Q3_K: return {256, 110};
    case GgmlType::Q4_K: return {256, 144};
    case GgmlType::Q5_K: return {256, 176};
    case GgmlType::Q6_K: return {256, 210};
    case GgmlType::IQ2_XXS: return {256, 66};
    case GgmlType::IQ2_XS: return {256, 74};
    case GgmlType::IQ3_XXS: return {256, 98};
    case GgmlType::IQ1_S: return {256, 50};
    case GgmlType::IQ4_NL: return {32, 18};
    case GgmlType::IQ3_S: return {256, 110};
    case GgmlType::IQ2_S: return {256, 82};
    case GgmlType::IQ4_XS: return {256, 136};
    case GgmlType::IQ1_M: return {256, 56};
    case GgmlType::MXFP4: return {32, 17};
    case GgmlType::NVFP4: return {64, 36};
    case GgmlType::PTQ1_0: return {128, 28};
    case GgmlType::TQ1_G: return {256, 58};
    case GgmlType::Q1_0: return {128, 18};
    case GgmlType::Q4_1: return {32, 20};
    case GgmlType::Q5_1: return {32, 24};
    case GgmlType::TQ2_T: return {128, 34};
    case GgmlType::TQK6: return {128, 26};
    case GgmlType::TQK7: return {128, 30};
    case GgmlType::TQP5: return {128, 42};
    case GgmlType::TQP6: return {128, 50};
    case GgmlType::TQP7: return {128, 58};
    case GgmlType::T3_2:
        return {512, 108};
    }
    throw std::invalid_argument("gguf: unsupported block type");
}

bool has_matrix_kernel(GgmlType type) {
    return type != GgmlType::IQ1_M && type != GgmlType::MXFP4 && !is_expert_only(type);
}

int multiprocessor_count() { return detail::device_facts().sm_count; }

int vector_columns(GgmlType type) {
    return type == GgmlType::PTQ1_0 ? detail::ptq1_vector_columns() : kMaxVectorColumns;
}

std::size_t vector_activation_scales_offset(int k, int columns) {
    return detail::vec_scales_offset(k, columns);
}

std::size_t vector_activation_bytes(int k, int columns) {
    return detail::vec_scales_offset(k, columns) + std::size_t(columns) * (k / QK8_1) * sizeof(half2);
}

bool vector_activation_transposed(GgmlType type, int columns) {
    return type == GgmlType::PTQ1_0 && detail::ptq1_lane_takes(columns);
}

void quantize_vector_activation(const __nv_bfloat16* x, int k, int columns,
                                const std::int32_t* input_columns, void* out,
                                cudaStream_t stream, bool transposed) {
    // Whole warps of 32 values: a warp past K leaves as one, before its reductions.
    if (k <= 0 || k % QK8_1 != 0 || columns <= 0 || (transposed && k % 128 != 0)) {
        throw std::invalid_argument("gguf vector activation: K must be whole 32-value blocks "
                                    "(128-value blocks for the transposed layout)");
    }
    auto* base = static_cast<std::uint8_t*>(out);
    const dim3 blocks((k + detail::kQuantizeThreads - 1) / detail::kQuantizeThreads,
                      std::min(columns, detail::kQuantizeRows), 1);
    detail::quantize_vector_kernel<<<blocks, detail::kQuantizeThreads, 0, stream>>>(
        x, input_columns, reinterpret_cast<std::int8_t*>(base),
        reinterpret_cast<half2*>(base + detail::vec_scales_offset(k, columns)), k, columns,
        transposed);
    detail::check(cudaGetLastError(), "vector activation launch");
}

void quantize_vector_activation_f32(const float* x, int k, int columns, const std::int32_t* source,
                                    const float* scale, void* out, cudaStream_t stream,
                                    bool transposed) {
    if (k <= 0 || k % QK8_1 != 0 || columns <= 0 || (transposed && k % 128 != 0)) {
        throw std::invalid_argument("gguf vector activation: K must be whole 32-value blocks "
                                    "(128-value blocks for the transposed layout)");
    }
    auto* base = static_cast<std::uint8_t*>(out);
    const dim3 blocks((k + detail::kQuantizeThreads - 1) / detail::kQuantizeThreads,
                      std::min(columns, detail::kQuantizeRows), 1);
    detail::quantize_vector_f32_kernel<<<blocks, detail::kQuantizeThreads, 0, stream>>>(
        x, source, scale, reinterpret_cast<std::int8_t*>(base),
        reinterpret_cast<half2*>(base + detail::vec_scales_offset(k, columns)), k, columns,
        transposed);
    detail::check(cudaGetLastError(), "vector activation launch");
}

namespace {

void require_multiplied(GgmlType type, bool scaled) {
    if (scaled && type != GgmlType::NVFP4) {
        throw std::invalid_argument("gguf product: only NVFP4 matrices take multipliers");
    }
}

detail::VecStore vector_store(GgmlType type, const VectorOutput& out) {
    require_multiplied(type, out.scale != 1.0f);
    if ((out.bf16 == nullptr) == (out.f32 == nullptr) ||
        (out.epilogue == Epilogue::GateProduct && out.gate == nullptr)) {
        throw std::invalid_argument("gguf vector product: invalid output");
    }
    return detail::VecStore{out.bf16,     out.f32,  out.column_stride,
                            out.epilogue, out.gate, out.gate_column_stride,
                            static_cast<int>(out.activation), out.scale};
}

// All single dense calls pass here, including a one-job batch. Row
// gathers and epilogues with external operands need different trials.
void launch_product(GgmlType type, detail::VecJobs& jobs, int columns, bool fused,
                    cudaStream_t stream) {
    auto& a = jobs.job[0];
    if (WorkObserver::current && jobs.count == 1 && !a.row_map &&
        columns >= 1 && columns <= kMaxVectorColumns &&
        a.out.epilogue == Epilogue::Store && a.out.column_stride >= a.rows &&
        a.out.column_stride <= INT32_MAX &&
        (!fused || a.out.activation == static_cast<int>(GateActivation::Silu)) &&
        (type != GgmlType::PTQ1_0 || (!current_device_pre_turing() && !turing_shapes_here()))) {
        const auto block = block_shape(type);
        if (block.elements > 0 && a.k % block.elements == 0 &&
            a.row_bytes == std::int64_t(a.k / block.elements) * block.bytes) {
            a.schedule = static_cast<std::int8_t>(WorkObserver::choose(
                {int(type), a.rows, a.k, columns, fused, a.out.f32 != nullptr,
                 int(a.out.column_stride)}));
        }
    }
    detail::vector_launch(type)(jobs, columns, fused, stream);
}

} // namespace

void vector_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                    const void* activation, int columns, const VectorOutput& out,
                    cudaStream_t stream) {
    detail::VecJobs jobs{};
    jobs.job[0] =
        detail::vector_args(weight, row_bytes, rows, k, activation, columns,
                            vector_store(type, out));
    jobs.count = 1;
    launch_product(type, jobs, columns, false, stream);
}

void vector_products(GgmlType type, std::int64_t row_bytes, int k,
                     std::span<const VectorJob> products, int columns, cudaStream_t stream) {
    if (products.empty() || products.size() > std::size_t(kMaxVectorJobs)) {
        throw std::invalid_argument("gguf vector products: 1..4 products");
    }
    detail::VecJobs jobs{};
    for (const VectorJob& p : products) {
        jobs.job[jobs.count] = detail::vector_args(p.weight, row_bytes, p.rows, k, p.activation,
                                                   columns, vector_store(type, p.out));
        jobs.job[jobs.count++].row_map = p.row_map;
    }
    launch_product(type, jobs, columns, false, stream);
}

void vector_swiglu(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                   const void* activation, int columns, __nv_bfloat16* out,
                   std::int64_t out_column_stride, cudaStream_t stream,
                   GateActivation gate_activation, float scale) {
    require_multiplied(type, scale != 1.0f);
    const detail::VecStore store{out,     nullptr, out_column_stride,
                                 Epilogue::Store, nullptr, 0,
                                 static_cast<int>(gate_activation), scale};
    detail::VecJobs jobs{};
    jobs.job[0] = detail::vector_args(weight, row_bytes, rows, k, activation, columns, store);
    jobs.count  = 1;
    launch_product(type, jobs, columns, true, stream);
}

std::size_t moe_routing_bytes(int experts, int pairs) {
    return (std::size_t(experts) + 1 + std::size_t(pairs) + std::size_t(experts) + 1 +
            detail::kMoeTileWidths +
            std::size_t(detail::kMoeTileWidths) * detail::moe_tile_capacity(experts, pairs)) *
               sizeof(std::int32_t) +
           256;
}

namespace {

// moe_sort_routes, and with `vector_pairs` >= 0 the split's lists after its arrays.
MoeSplitRouting sort_routes(const std::int32_t* ids, int pairs, int experts, int vector_pairs,
                            void* workspace, cudaStream_t stream) {
    if (pairs <= 0 || experts <= 0 || experts > 8192 || workspace == nullptr) {
        throw std::invalid_argument("gguf moe routing: invalid pairs or experts");
    }
    auto* base                 = static_cast<std::int32_t*>(workspace);
    std::int32_t* bounds       = base;
    std::int32_t* sorted       = bounds + experts + 1;
    std::int32_t* active       = sorted + pairs;
    std::int32_t* active_count = active + experts;
    std::int32_t* tile_count   = active_count + 1;
    std::int32_t* tiles        = tile_count + detail::kMoeTileWidths;
    const int capacity         = detail::moe_tile_capacity(experts, pairs);
    const bool split           = vector_pairs >= 0;
    std::int32_t* small_active = split ? tiles + std::int64_t(detail::kMoeTileWidths) * capacity
                                       : nullptr;
    std::int32_t* small_count  = split ? small_active + experts : nullptr;
    std::int32_t* large_count  = split ? small_count + 1 : nullptr;
    std::int32_t* large_tiles  = split ? large_count + detail::kMoeTileWidths : nullptr;
    detail::moe_sort_kernel<<<1, detail::kSortThreads, 2 * experts * sizeof(int), stream>>>(
        ids, pairs, experts, bounds, sorted, active, active_count, tile_count, tiles, capacity,
        vector_pairs, small_active, small_count, large_count, large_tiles);
    detail::check(cudaGetLastError(), "moe routing launch");
    MoeSplitRouting out;
    out.all    = MoeRouting{bounds, sorted, active, active_count, tile_count, tiles, capacity};
    out.vector = out.all;
    out.matrix = out.all;
    if (split) {
        out.vector.active       = small_active;
        out.vector.active_count = small_count;
        out.matrix.tile_count   = large_count;
        out.matrix.tiles        = large_tiles;
    }
    return out;
}

} // namespace

MoeRouting moe_sort_routes(const std::int32_t* ids, int pairs, int experts, void* workspace,
                           cudaStream_t stream) {
    return sort_routes(ids, pairs, experts, -1, workspace, stream).all;
}

MoeRouting moe_sorted_routes(void* workspace, int pairs, int experts) {
    if (pairs <= 0 || experts <= 0 || experts > 8192 || workspace == nullptr) {
        throw std::invalid_argument("gguf moe routing: invalid pairs or experts");
    }
    auto* bounds       = static_cast<std::int32_t*>(workspace);
    auto* sorted       = bounds + experts + 1;
    auto* active       = sorted + pairs;
    auto* active_count = active + experts;
    auto* tile_count   = active_count + 1;
    auto* tiles        = tile_count + detail::kMoeTileWidths;
    return MoeRouting{bounds, sorted, active, active_count, tile_count, tiles,
                      detail::moe_tile_capacity(experts, pairs)};
}

std::size_t moe_split_routing_bytes(int experts, int pairs) {
    return moe_routing_bytes(experts, pairs) +
           (std::size_t(experts) + 1 + detail::kMoeTileWidths +
            std::size_t(detail::kMoeTileWidths) * detail::moe_tile_capacity(experts, pairs)) *
               sizeof(std::int32_t);
}

MoeSplitRouting moe_sort_routes_split(const std::int32_t* ids, int pairs, int experts,
                                      int vector_pairs, void* workspace, cudaStream_t stream) {
    if (vector_pairs < 0) { throw std::invalid_argument("gguf moe routing: negative split"); }
    return sort_routes(ids, pairs, experts, vector_pairs, workspace, stream);
}

namespace {

constexpr int kMaxFixedParts = 8;

struct FixedParts {
    const unsigned long long* part[kMaxFixedParts];
    int count;
};

__global__ void keep_experts_kernel(const std::int32_t* __restrict__ ids, int pairs, int begin,
                                    int end, int shift, std::int32_t* __restrict__ out) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) { return; }
    const int e = ids[p];
    out[p]      = e >= begin && e < end ? e - shift : -1;
}

__global__ void keep_held_kernel(const std::int32_t* __restrict__ ids, int pairs,
                                 const std::int32_t* __restrict__ held,
                                 std::int32_t* __restrict__ out) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) { return; }
    const int e = ids[p];
    out[p]      = held[e] != 0 ? e : -1;
}

// Block (x, y) takes blockDim.x values of token y, a thread one of them over every pair of the
// token.
__global__ void weighted_rows_kernel(const float* __restrict__ rows,
                                     const std::int32_t* __restrict__ ids,
                                     const float* __restrict__ weights, int per_token,
                                     int row_values, unsigned long long* __restrict__ fixed) {
    const std::int64_t first = std::int64_t(blockIdx.y) * per_token;
    const int r              = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= row_values) { return; }
    unsigned long long sum = 0;
    for (int k = 0; k < per_token; ++k) {
        const std::int64_t p = first + k;
        if (ids[p] < 0) { continue; }
        sum += static_cast<unsigned long long>(fixed_product(rows[p * row_values + r], weights[p]));
    }
    fixed[std::int64_t(blockIdx.y) * row_values + r] = sum;
}

__global__ void add_fixed_parts_kernel(unsigned long long* __restrict__ sums, FixedParts parts,
                                       std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    unsigned long long sum = sums[i];
    for (int j = 0; j < parts.count; ++j) { sum += parts.part[j][i]; }
    sums[i] = sum;
}

} // namespace

void moe_keep_experts(const std::int32_t* ids, int pairs, const std::int32_t* held,
                      std::int32_t* out, cudaStream_t stream) {
    if (pairs <= 0 || held == nullptr) {
        throw std::invalid_argument("gguf moe_keep_experts: invalid pairs or flags");
    }
    keep_held_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(ids, pairs, held, out);
    detail::check(cudaGetLastError(), "moe_keep_experts launch");
}

void moe_local_experts(const std::int32_t* ids, int pairs, int begin, int end, std::int32_t* out,
                       cudaStream_t stream) {
    if (pairs <= 0 || begin < 0 || end < begin) {
        throw std::invalid_argument("gguf moe_local_experts: invalid pairs or range");
    }
    keep_experts_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(ids, pairs, begin, end, begin,
                                                                 out);
    detail::check(cudaGetLastError(), "moe_local_experts launch");
}

MoeRouting moe_local_sort_vector(const std::int32_t* ids, int pairs, int begin, int end,
                                 std::int32_t* local, void* workspace, cudaStream_t stream) {
    const int experts = end - begin;
    if (pairs <= 0 || pairs > 64 || begin < 0 || experts <= 0 || experts > 512 || ids == nullptr ||
        local == nullptr || workspace == nullptr) {
        throw std::invalid_argument("gguf moe_local_sort_vector: invalid arguments");
    }
    auto* base                 = static_cast<std::int32_t*>(workspace);
    std::int32_t* bounds       = base;
    std::int32_t* sorted       = bounds + experts + 1;
    std::int32_t* active       = sorted + pairs;
    std::int32_t* active_count = active + experts;
    detail::moe_local_sort_vector_kernel<<<1, detail::kFastSortThreads, 0, stream>>>(
        ids, pairs, begin, experts, local, bounds, sorted, active, active_count);
    detail::check(cudaGetLastError(), "moe_local_sort_vector launch");
    return MoeRouting{bounds, sorted, active, active_count, nullptr, nullptr, 0};
}

void moe_weighted_rows(const float* rows, const std::int32_t* ids, const float* weights, int tokens,
                       int per_token, int row_values, unsigned long long* fixed,
                       cudaStream_t stream) {
    if (tokens <= 0 || tokens > 65535 || per_token <= 0 || row_values <= 0) {
        throw std::invalid_argument("gguf moe_weighted_rows: invalid shape");
    }
    weighted_rows_kernel<<<dim3(unsigned(row_values + 255) / 256, unsigned(tokens)), 256, 0,
                           stream>>>(rows, ids, weights, per_token, row_values, fixed);
    detail::check(cudaGetLastError(), "moe_weighted_rows launch");
}

void add_fixed_parts(unsigned long long* sums, const unsigned long long* const* parts, int count,
                     std::int64_t n, cudaStream_t stream) {
    if (count < 0 || count > kMaxFixedParts || n < 0) {
        throw std::invalid_argument("gguf add_fixed_parts: 0..8 parts");
    }
    if (count == 0 || n == 0) { return; }
    FixedParts packed{};
    packed.count = count;
    for (int j = 0; j < count; ++j) { packed.part[j] = parts[j]; }
    add_fixed_parts_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(sums, packed, n);
    detail::check(cudaGetLastError(), "add_fixed_parts launch");
}

namespace {

detail::MoeVecArgs moe_args(const MoeTable& first, const MoeTable* second,
                            const MoeRouting& routing, int column_group, int per_token,
                            const void* activation, int columns) {
    if (first.experts == nullptr || first.rows <= 0 || first.k <= 0 || column_group <= 0 ||
        per_token <= 0 || columns <= 0 || activation == nullptr || routing.bounds == nullptr ||
        (second != nullptr && (second->experts == nullptr || second->rows != first.rows ||
                               second->k != first.k || second->row_bytes != first.row_bytes))) {
        throw std::invalid_argument("gguf moe product: invalid tables or routing");
    }
    const auto* base = static_cast<const std::uint8_t*>(activation);
    detail::MoeVecArgs args{};
    args.first = reinterpret_cast<const std::uint8_t* const*>(first.experts);
    args.second =
        second != nullptr ? reinterpret_cast<const std::uint8_t* const*>(second->experts) : nullptr;
    args.row_bytes    = first.row_bytes;
    args.rows         = first.rows;
    args.k            = first.k;
    args.bounds       = routing.bounds;
    args.sorted       = routing.sorted;
    args.active       = routing.active;
    args.active_count = routing.active_count;
    args.column_group = column_group;
    args.per_token    = per_token;
    args.pairs        = columns * column_group;
    args.qs           = reinterpret_cast<const std::int8_t*>(base);
    args.ds = reinterpret_cast<const half2*>(base + detail::vec_scales_offset(first.k, columns));
    return args;
}

} // namespace

void moe_vector_product(GgmlType type, const MoeTable& table, const MoeRouting& routing,
                        int max_active, int column_group, int per_token, const void* activation,
                        int columns, const MoeOutput& out, int chunk, cudaStream_t stream) {
    const int targets =
        int(out.bf16 != nullptr) + int(out.f32 != nullptr) + int(out.weighted != nullptr);
    if (targets != 1 || (out.weighted != nullptr && out.weights == nullptr)) {
        throw std::invalid_argument("gguf moe product: invalid output");
    }
    auto args     = moe_args(table, nullptr, routing, column_group, per_token, activation, columns);
    args.out_bf16 = out.bf16;
    args.out_f32  = out.f32;
    args.weighted = out.weighted;
    args.weights    = out.weights;
    args.gate       = out.gate;
    args.activation = static_cast<int>(out.activation);
    detail::moe_launcher(type)(args, max_active, chunk, false, stream);
}

void moe_vector_swiglu(GgmlType type, const MoeTable& gate, const MoeTable& up,
                       const MoeRouting& routing, int max_active, int column_group, int per_token,
                       const void* activation, int columns, __nv_bfloat16* out, int chunk,
                       cudaStream_t stream, GateActivation gate_activation, const float* scales) {
    if (out == nullptr) { throw std::invalid_argument("gguf moe swiglu: invalid output"); }
    require_multiplied(type, scales != nullptr);
    auto args = moe_args(gate, &up, routing, column_group, per_token, activation, columns);
    args.out_bf16   = out;
    args.activation = static_cast<int>(gate_activation);
    args.scales     = scales;
    detail::moe_launcher(type)(args, max_active, chunk, true, stream);
}

void moe_decode_up(GgmlType type, const MoeDecodeUpArgs& args, int chunk, cudaStream_t stream) {
    if ((args.m == nullptr && args.qs == nullptr) || args.gate == nullptr || args.up == nullptr ||
        args.middle == nullptr) {
        throw std::invalid_argument("gguf moe decode: invalid up arguments");
    }
    detail::decode_launcher<detail::DecodeLaunch<MoeDecodeUpArgs>, detail::PickUp>(type)(args, chunk,
                                                                                      stream);
}

void moe_decode_down(GgmlType type, const MoeDecodeDownArgs& args, int chunk, cudaStream_t stream) {
    if (args.table_a == nullptr || args.middle == nullptr || args.weights == nullptr ||
        args.fixed == nullptr || (args.y != nullptr && args.counter == nullptr) ||
        (args.ids_b != nullptr && args.table_b == nullptr)) {
        throw std::invalid_argument("gguf moe decode: invalid down arguments");
    }
    detail::decode_launcher<detail::DecodeLaunch<MoeDecodeDownArgs>, detail::PickDown>(type)(
        args, chunk, stream);
}

void moe_decode_prep(GgmlType type, const MoeDecodePrepArgs& args, cudaStream_t stream) {
    if (args.m == nullptr || (args.slots > 0 && args.ids == nullptr) || args.ds == nullptr ||
        args.qsum == nullptr) {
        throw std::invalid_argument("gguf moe decode: invalid preparation arguments");
    }
    detail::decode_launcher<void (*)(const MoeDecodePrepArgs&, cudaStream_t), detail::PickPrep>(
        type)(args, stream);
}

bool moe_decode_wide(GgmlType down_type, int width) {
    return detail::decode_launcher<bool (*)(int), detail::PickWide>(down_type)(width);
}

void moe_vector_swiglu_pair(GgmlType gate_type, GgmlType up_type, const MoeTable& gate,
                            const MoeTable& up, const MoeRouting& routing, int max_active,
                            int column_group, int per_token, const void* activation, int columns,
                            float* gate_rows, __nv_bfloat16* out, int chunk, cudaStream_t stream) {
    MoeOutput gates;
    gates.f32 = gate_rows;
    moe_vector_product(gate_type, gate, routing, max_active, column_group, per_token, activation,
                       columns, gates, chunk, stream);
    MoeOutput middles;
    middles.bf16 = out;
    middles.gate = gate_rows;
    moe_vector_product(up_type, up, routing, max_active, column_group, per_token, activation,
                       columns, middles, chunk, stream);
}

bool moe_decode_transposed(GgmlType type) {
    // Decoder<type>::kTransposed of ggml_bridge_vec.cuh.
    return type == GgmlType::Q2_0;
}

namespace {

int grouped_chunk(int tokens) { return tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8; }

// A call's records, then the up kernel's counts.
MoeDecodeRecord* grouped_records(const MoeGroupedCall& call) {
    return static_cast<MoeDecodeRecord*>(call.state);
}

} // namespace

bool moe_grouped_supported(GgmlType gate_up_type, GgmlType down_type, int k, int width,
                           int tokens, int per_token, GateActivation gate_activation) {
    if (tokens < 2 || tokens > kMaxVectorColumns) { return false; }
    // The down kernel holds up to 10 pairs a token.
    if (per_token > 10 || moe_decode_transposed(gate_up_type) || moe_decode_transposed(down_type)) {
        return false;
    }
    // kDecodeHidden, kDecodeWidth and kDecodeActivation of ggml_bridge_vec.cuh.
    if (k == 2048 && width == 512) { return gate_activation == GateActivation::Silu; }
    return k == 2816 && width == 704 && gate_activation == GateActivation::GeluTanh &&
           gate_up_type == GgmlType::Q4_0 && down_type == GgmlType::Q4_0;
}

std::size_t moe_grouped_state_bytes(int per_token, int width) {
    return std::size_t(kMaxVectorColumns) * per_token *
           (sizeof(MoeDecodeRecord) + std::size_t(width / QK8_1) * sizeof(unsigned int));
}

void moe_grouped_up(const MoeGroupedCall& call, bool quantize, cudaStream_t stream) {
    require_multiplied(call.gate_up_type, call.scales != nullptr);
    const int pairs = call.tokens * call.per_token, k = call.gate.k, width = call.gate.rows;
    MoeDecodeUpArgs up;
    up.k         = k;
    up.rows      = width;
    up.slots     = pairs;
    up.per_token = call.per_token;
    up.gate      = reinterpret_cast<const std::uint8_t* const*>(call.gate.experts);
    up.up        = reinterpret_cast<const std::uint8_t* const*>(call.up.experts);
    up.row_bytes = call.gate.row_bytes;
    up.middle    = call.middle;
    up.qs        = static_cast<const std::int8_t*>(call.activation);
    up.ds        = reinterpret_cast<const half2*>(up.qs + vector_activation_scales_offset(k, call.tokens));
    up.routed    = call.routing;
    up.scales    = call.scales;
    if (quantize) {
        up.middle_qs  = static_cast<std::int8_t*>(call.middle_activation);
        up.middle_ds  = reinterpret_cast<half2*>(up.middle_qs + vector_activation_scales_offset(width, pairs));
        up.group_done = reinterpret_cast<unsigned int*>(grouped_records(call) +
                                                        kMaxVectorColumns * call.per_token);
    }
    up.write_records = grouped_records(call);
    up.record_source = 0;
    moe_decode_up(call.gate_up_type, up, grouped_chunk(call.tokens), stream);
}

void moe_grouped_down(const MoeGroupedCall& call, cudaStream_t stream) {
    const int pairs = call.tokens * call.per_token, width = call.down.k;
    MoeDecodeDownArgs down;
    down.rows      = call.down.rows;
    down.k         = width;
    down.slots     = pairs;
    down.per_token = call.per_token;
    down.table_a   = reinterpret_cast<const std::uint8_t* const*>(call.down.experts);
    down.row_bytes = call.down.row_bytes;
    down.middle    = call.middle;
    down.weights   = call.weights;
    down.fixed     = call.fixed;
    down.tokens    = call.tokens;
    down.records   = grouped_records(call);
    down.qs        = static_cast<const std::int8_t*>(call.middle_activation);
    down.ds        = reinterpret_cast<const half2*>(down.qs + vector_activation_scales_offset(width, pairs));
    moe_decode_down(call.down_type, down, grouped_chunk(call.tokens), stream);
}


namespace {

std::atomic<bool> shared_scales{false};

} // namespace

void set_matrix_shared_scales(bool on) { shared_scales = on; }

bool matrix_shares_scales(GgmlType type, int columns) {
    return shared_scales && columns > 64 && ggml_cuda_mmq_shares_scales(detail::to_ggml(type)) &&
           !current_device_pre_turing();
}

int matrix_activation_layout(GgmlType type) {
    return static_cast<int>(mmq_get_q8_1_ds_layout(detail::to_ggml(type)));
}

bool matrix_activation_f16_sums(GgmlType type) {
    return mmq_get_q8_1_ds_layout(detail::to_ggml(type)) == MMQ_Q8_1_DS_LAYOUT_DS4;
}

bool vector_activation_f16_sums(GgmlType type) {
    return type == GgmlType::Q4_K || type == GgmlType::Q5_K || type == GgmlType::IQ1_S ||
           type == GgmlType::Q4_1 || type == GgmlType::Q5_1;
}

std::size_t matrix_activation_bytes(int k, int columns) {
    return std::size_t(columns) * (k / QK8_1_MMQ) * sizeof(block_q8_1_mmq) +
           detail::kMatrixActivationSlack;
}

namespace {

// k_padded is a whole number of 128-value blocks, so every warp of the grid is wholly in or out.
void quantize_matrix(int layout, bool shared, const __nv_bfloat16* x, int k, int k_padded, int columns,
                     const std::int32_t* input_columns, const std::int32_t* column_map,
                     int column_group, void* out, cudaStream_t stream) {
    const dim3 blocks(columns,
                      (k_padded + 4 * detail::kMatrixQuantizeThreads - 1) /
                          (4 * detail::kMatrixQuantizeThreads),
                      1);
    auto* y = static_cast<block_q8_1_mmq*>(out);
    switch (static_cast<mmq_q8_1_ds_layout>(layout)) {
    case MMQ_Q8_1_DS_LAYOUT_D4:
        detail::quantize_matrix_kernel<MMQ_Q8_1_DS_LAYOUT_D4>
            <<<blocks, detail::kMatrixQuantizeThreads, 0, stream>>>(
                x, input_columns, column_map, column_group, y, k, k_padded, columns, shared);
        break;
    case MMQ_Q8_1_DS_LAYOUT_DS4:
        detail::quantize_matrix_kernel<MMQ_Q8_1_DS_LAYOUT_DS4>
            <<<blocks, detail::kMatrixQuantizeThreads, 0, stream>>>(
                x, input_columns, column_map, column_group, y, k, k_padded, columns, shared);
        break;
    case MMQ_Q8_1_DS_LAYOUT_D2S6:
        detail::quantize_matrix_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6>
            <<<blocks, detail::kMatrixQuantizeThreads, 0, stream>>>(
                x, input_columns, column_map, column_group, y, k, k_padded, columns, shared);
        break;
    }
    detail::check(cudaGetLastError(), "matrix activation launch");
}

} // namespace

void quantize_matrix_activation(GgmlType type, const __nv_bfloat16* x, int k, int columns,
                                const std::int32_t* input_columns, void* out, cudaStream_t stream) {
    if (k <= 0 || k % (4 * detail::kMatrixQuantizeThreads) != 0 || columns <= 0) {
        throw std::invalid_argument("gguf matrix activation: K must be whole 512-value groups");
    }
    quantize_matrix(matrix_activation_layout(type), matrix_shares_scales(type, columns), x, k, k, columns,
                    input_columns, nullptr, 1, out, stream);
}

namespace {

// The matrix kernel's K step: an activation covers whole steps.
constexpr int kMatrixStep = 256;

int moe_padded_k(int k) { return (k + kMatrixStep - 1) / kMatrixStep * kMatrixStep; }

// Whether the MoE matrix product takes Volta's FP16 route (ggml_bridge_sm70.cuh) on the current
// device: wherever the device runs sm_70 code.
bool moe_matrix_sm70() { return current_device_volta(); }

// Volta's activation: an FP16 plane [pairs][k_padded], zero past k, then one FP32 factor per
// column. Column c holds x column sorted[c] / column_group times 2^-e and factor 2^e, e the least
// non-negative exponent that keeps the column's largest finite magnitude below 2^15 (zero for a
// column with an infinity or NaN, which then propagates as it would in BF16).
std::size_t moe_sm70_activation_bytes(int k_padded, int pairs) {
    return std::size_t(pairs) * k_padded * sizeof(__half) + std::size_t(pairs) * sizeof(float);
}

constexpr int kSm70ActivationThreads = 256;

// One column c of the plane from `load(i)`, values 2 i and 2 i + 1 of the column (i < k / 2).
template <typename Load>
__device__ __forceinline__ void moe_sm70_activation_column(Load load, int c, int k, int k_padded,
                                                           __half* __restrict__ plane,
                                                           float* __restrict__ factors) {
    __shared__ float warp_max[kSm70ActivationThreads / 32];
    float largest = 0.0f;
    for (int i = int(threadIdx.x); i < k / 2; i += kSm70ActivationThreads) {
        const float2 v = load(i);
        largest        = fmaxf(largest, fmaxf(fabsf(v.x), fabsf(v.y)));
        if (!isfinite(v.x) || !isfinite(v.y)) { largest = INFINITY; }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
    }
    if ((threadIdx.x & 31) == 0) { warp_max[threadIdx.x / 32] = largest; }
    __syncthreads();
    largest = warp_max[0];
#pragma unroll
    for (int w = 1; w < kSm70ActivationThreads / 32; ++w) { largest = fmaxf(largest, warp_max[w]); }
    // largest < 2^(ilogb + 1), so largest * 2^-(ilogb - 14) < 2^15.
    const int e      = isfinite(largest) && largest >= 32768.0f ? ilogbf(largest) - 14 : 0;
    const float down = ldexpf(1.0f, -e);
    __half2* out     = reinterpret_cast<__half2*>(plane + std::int64_t(c) * k_padded);
    for (int i = int(threadIdx.x); i < k_padded / 2; i += kSm70ActivationThreads) {
        float2 v = make_float2(0.0f, 0.0f);
        if (2 * i < k) {
            v = load(i);
        }
        out[i] = __floats2half2_rn(v.x * down, v.y * down);
    }
    if (threadIdx.x == 0) { factors[c] = ldexpf(1.0f, e); }
}

__global__ void __launch_bounds__(kSm70ActivationThreads)
    moe_sm70_activation_kernel(const __nv_bfloat16* __restrict__ x, int k, int k_padded,
                               const std::int32_t* __restrict__ sorted, int column_group,
                               __half* __restrict__ plane, float* __restrict__ factors) {
    const int c                  = int(blockIdx.x);
    const __nv_bfloat162* column = reinterpret_cast<const __nv_bfloat162*>(
        x + std::int64_t(sorted[c] / column_group) * k);
    moe_sm70_activation_column([column](int i) { return __bfloat1622float2(column[i]); }, c, k,
                               k_padded, plane, factors);
}

// The FP32 form: column c reads x column source[sorted[c]] (zeros for a negative entry), each value
// multiplied by scale[i] first when given.
__global__ void __launch_bounds__(kSm70ActivationThreads)
    moe_sm70_activation_f32_kernel(const float* __restrict__ x, int k, int k_padded,
                                   const std::int32_t* __restrict__ sorted,
                                   const std::int32_t* __restrict__ source,
                                   const float* __restrict__ scale, __half* __restrict__ plane,
                                   float* __restrict__ factors) {
    const int c      = int(blockIdx.x);
    const int pair   = sorted[c];
    const int from   = source != nullptr ? source[pair] : pair;
    const float2* column =
        from >= 0 ? reinterpret_cast<const float2*>(x + std::int64_t(from) * k) : nullptr;
    moe_sm70_activation_column(
        [column, scale](int i) {
            if (column == nullptr) { return make_float2(0.0f, 0.0f); }
            float2 v = column[i];
            if (scale != nullptr) {
                v = make_float2(__fmul_rn(v.x, scale[2 * i]), __fmul_rn(v.y, scale[2 * i + 1]));
            }
            return v;
        },
        c, k, k_padded, plane, factors);
}

} // namespace

namespace {

// The FP4 form's K: whole steps of the FP4 tile loop.
int fp4_padded_k(int k) {
    constexpr int step = matrix_detail::kFp4Step;
    return (k + step - 1) / step * step;
}

} // namespace

bool moe_matrix_fp4(GgmlType type, bool a4) {
    return a4 && type == GgmlType::NVFP4 && current_device_blackwell();
}

MoeMatrixActivation moe_matrix_activation(GgmlType type, int k, bool a4) {
    if (k <= 0 || k % 32 != 0) {
        throw std::invalid_argument("gguf moe matrix activation: K must be whole 32-value blocks");
    }
    const bool sm70 = moe_matrix_sm70();
    const bool fp4  = !sm70 && moe_matrix_fp4(type, a4);
    return MoeMatrixActivation{.layout   = matrix_activation_layout(type),
                               .k        = k,
                               .k_padded = fp4 ? fp4_padded_k(k) : moe_padded_k(k),
                               .sm70     = sm70,
                               .fp4      = fp4};
}

std::size_t moe_matrix_activation_bytes(int k, int pairs) {
    if (moe_matrix_sm70()) { return moe_sm70_activation_bytes(moe_padded_k(k), pairs); }
    // Whichever form the call takes: q8_1, or NVFP4 with a factor per column.
    return std::max(matrix_activation_bytes(moe_padded_k(k), pairs),
                    matrix_detail::fp4_blocks_bytes(fp4_padded_k(k), pairs) +
                        std::size_t(pairs) * sizeof(float) + detail::kMatrixActivationSlack);
}

int matrix_padded_k(int k) { return moe_padded_k(k); }

void quantize_matrix_activation_padded(GgmlType type, const __nv_bfloat16* x, int k, int columns,
                                       const std::int32_t* input_columns, void* out,
                                       cudaStream_t stream) {
    if (k <= 0 || k % 32 != 0 || columns <= 0) {
        throw std::invalid_argument("gguf padded matrix activation: K must be whole 32-value blocks");
    }
    quantize_matrix(matrix_activation_layout(type), matrix_shares_scales(type, columns), x, k,
                    moe_padded_k(k), columns, input_columns, nullptr, 1, out, stream);
}

namespace {

// The FP4 form's columns (matrix_activation.cuh): column c of a BF16 x, x column
// sorted[c] / column_group.
struct Bf16ColumnLoad {
    const __nv_bfloat16* x;
    const std::int32_t* sorted;
    int column_group, k;

    __device__ __forceinline__ float4 operator()(int c, int i0) const {
        const uint2 words =
            *reinterpret_cast<const uint2*>(x + std::int64_t(sorted[c] / column_group) * k + i0);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words.y));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    }
};

// Column c of FP32 columns: x column source[sorted[c]] (zeros for a negative entry), each value
// multiplied by scale[i] first when given.
struct F32ColumnLoad {
    const float* x;
    const std::int32_t* sorted;
    const std::int32_t* source;
    const float* scale;
    int k;

    __device__ __forceinline__ float4 operator()(int c, int i0) const {
        const int pair = sorted[c];
        const int from = source != nullptr ? source[pair] : pair;
        if (from < 0) { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
        float4 v = *reinterpret_cast<const float4*>(x + std::int64_t(from) * k + i0);
        if (scale != nullptr) {
            v = make_float4(__fmul_rn(v.x, scale[i0 + 0]), __fmul_rn(v.y, scale[i0 + 1]),
                            __fmul_rn(v.z, scale[i0 + 2]), __fmul_rn(v.w, scale[i0 + 3]));
        }
        return v;
    }
};

void require_plan(const MoeMatrixActivation& plan, const MoeRouting& routing, int pairs) {
    const bool sm70 = moe_matrix_sm70();
    if (routing.sorted == nullptr || pairs <= 0 || plan.k <= 0 || plan.k % 32 != 0 ||
        plan.sm70 != sm70 || (plan.fp4 && sm70) ||
        plan.k_padded != (plan.fp4 ? fp4_padded_k(plan.k) : moe_padded_k(plan.k))) {
        throw std::invalid_argument("gguf moe matrix activation: invalid routing or plan");
    }
}

} // namespace

void quantize_moe_matrix_activation(const MoeMatrixActivation& plan, const __nv_bfloat16* x,
                                    const MoeRouting& routing, int pairs, int column_group,
                                    void* out, cudaStream_t stream) {
    require_plan(plan, routing, pairs);
    if (column_group <= 0) {
        throw std::invalid_argument("gguf moe matrix activation: invalid column group");
    }
    const int k = plan.k, k_padded = plan.k_padded;
    if (plan.sm70) {
        auto* plane = static_cast<__half*>(out);
        moe_sm70_activation_kernel<<<pairs, kSm70ActivationThreads, 0, stream>>>(
            x, k, k_padded, routing.sorted, column_group, plane,
            reinterpret_cast<float*>(plane + std::size_t(pairs) * k_padded));
        detail::check(cudaGetLastError(), "moe matrix activation (sm_70) launch");
        return;
    }
    if (plan.fp4) {
        matrix_detail::launch_fp4(Bf16ColumnLoad{x, routing.sorted, column_group, k}, k, k_padded,
                                  pairs, out, stream);
        detail::check(cudaGetLastError(), "moe matrix activation (fp4) launch");
        return;
    }
    quantize_matrix(plan.layout, false, x, k, k_padded, pairs, nullptr, routing.sorted,
                    column_group, out, stream);
}

void quantize_moe_matrix_activation_f32(const MoeMatrixActivation& plan, const float* x,
                                        const MoeRouting& routing, int pairs,
                                        const std::int32_t* source, const float* scale, void* out,
                                        cudaStream_t stream) {
    require_plan(plan, routing, pairs);
    const int k = plan.k, k_padded = plan.k_padded;
    if (plan.sm70) {
        auto* plane = static_cast<__half*>(out);
        moe_sm70_activation_f32_kernel<<<pairs, kSm70ActivationThreads, 0, stream>>>(
            x, k, k_padded, routing.sorted, source, scale, plane,
            reinterpret_cast<float*>(plane + std::size_t(pairs) * k_padded));
        detail::check(cudaGetLastError(), "moe matrix activation (sm_70) launch");
        return;
    }
    if (plan.fp4) {
        matrix_detail::launch_fp4(F32ColumnLoad{x, routing.sorted, source, scale, k}, k, k_padded,
                                  pairs, out, stream);
        detail::check(cudaGetLastError(), "moe matrix activation (fp4) launch");
        return;
    }
    const dim3 blocks(pairs,
                      (k_padded + 4 * detail::kMatrixQuantizeThreads - 1) /
                          (4 * detail::kMatrixQuantizeThreads),
                      1);
    auto* y = static_cast<block_q8_1_mmq*>(out);
    switch (static_cast<mmq_q8_1_ds_layout>(plan.layout)) {
    case MMQ_Q8_1_DS_LAYOUT_D4:
        detail::quantize_matrix_f32_kernel<MMQ_Q8_1_DS_LAYOUT_D4>
            <<<blocks, detail::kMatrixQuantizeThreads, 0, stream>>>(
                x, source, routing.sorted, scale, y, k, k_padded, pairs);
        break;
    case MMQ_Q8_1_DS_LAYOUT_DS4:
        detail::quantize_matrix_f32_kernel<MMQ_Q8_1_DS_LAYOUT_DS4>
            <<<blocks, detail::kMatrixQuantizeThreads, 0, stream>>>(
                x, source, routing.sorted, scale, y, k, k_padded, pairs);
        break;
    case MMQ_Q8_1_DS_LAYOUT_D2S6:
        detail::quantize_matrix_f32_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6>
            <<<blocks, detail::kMatrixQuantizeThreads, 0, stream>>>(
                x, source, routing.sorted, scale, y, k, k_padded, pairs);
        break;
    }
    detail::check(cudaGetLastError(), "moe matrix activation launch");
}

std::size_t matrix_fixup_capacity_bytes() {
    // When the grid needs a fixup each SM owns at most one 128 x 128 FP32 tile.
    return std::size_t(multiprocessor_count()) * 128 * 128 * sizeof(float);
}

std::size_t matrix_fixup_bytes(GgmlType type, int rows, int columns, int k) {
    switch (type) {
    case GgmlType::Q8_0: return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q8_0>(rows, columns, k);
    case GgmlType::Q4_0:
        return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q4_0>(rows, columns, k);
    case GgmlType::Q5_0:
        return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q5_0>(rows, columns, k);
    case GgmlType::Q1_0:
        return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q1_0>(rows, columns, k);
    case GgmlType::Q4_1:
        return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q4_1>(rows, columns, k);
    case GgmlType::Q5_1:
        return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q5_1>(rows, columns, k);
    case GgmlType::Q2_0:
        return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q2_0>(rows, columns, k);
    case GgmlType::Q2_K: return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q2_K>(rows, columns, k);
    case GgmlType::Q3_K: return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q3_K>(rows, columns, k);
    case GgmlType::Q4_K: return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q4_K>(rows, columns, k);
    case GgmlType::Q5_K: return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q5_K>(rows, columns, k);
    case GgmlType::Q6_K: return detail::matrix_fixup_bytes_impl<GGML_TYPE_Q6_K>(rows, columns, k);
    case GgmlType::IQ2_XXS: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ2_XXS>(rows, columns, k);
    case GgmlType::IQ2_XS: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ2_XS>(rows, columns, k);
    case GgmlType::IQ2_S: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ2_S>(rows, columns, k);
    case GgmlType::IQ3_XXS: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ3_XXS>(rows, columns, k);
    case GgmlType::IQ3_S: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ3_S>(rows, columns, k);
    case GgmlType::IQ1_S: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ1_S>(rows, columns, k);
    case GgmlType::IQ4_NL: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ4_NL>(rows, columns, k);
    case GgmlType::IQ4_XS: return detail::matrix_fixup_bytes_impl<GGML_TYPE_IQ4_XS>(rows, columns, k);
    case GgmlType::NVFP4: return detail::matrix_fixup_bytes_impl<GGML_TYPE_NVFP4>(rows, columns, k);
    case GgmlType::PTQ1_0: return detail::matrix_fixup_bytes_impl<GGML_TYPE_PTQ1_0>(rows, columns, k);
    case GgmlType::TQ1_G: return detail::matrix_fixup_bytes_impl<GGML_TYPE_TQ1_G>(rows, columns, k);
    case GgmlType::IQ1_M:
    case GgmlType::TQ2_T:
    case GgmlType::TQK6:
    case GgmlType::TQK7:
    case GgmlType::TQP5:
    case GgmlType::TQP6:
    case GgmlType::TQP7:
    case GgmlType::T3_2:
    case GgmlType::MXFP4: break;
    }
    throw std::invalid_argument("gguf matrix product: no integer kernel for this block type");
}

void matrix_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                    const void* activation, int columns, float* out,
                    std::int64_t out_column_stride, void* fixup, cudaStream_t stream, bool tail,
                    const float* column_scales) {
    require_multiplied(type, column_scales != nullptr);
#define NINFER_GGUF_MATRIX_CASE(NAME)                                                              \
    case GgmlType::NAME:                                                                           \
        detail::matrix_product_impl<GGML_TYPE_##NAME>(weight, row_bytes, rows, k, activation,      \
                                                      columns, out, out_column_stride, fixup,      \
                                                      stream, tail, nullptr, column_scales);       \
        return
    switch (type) {
        NINFER_GGUF_MATRIX_CASE(Q8_0);
        NINFER_GGUF_MATRIX_CASE(Q4_0);
        NINFER_GGUF_MATRIX_CASE(Q5_0);
        NINFER_GGUF_MATRIX_CASE(Q1_0);
        NINFER_GGUF_MATRIX_CASE(Q4_1);
        NINFER_GGUF_MATRIX_CASE(Q5_1);
        NINFER_GGUF_MATRIX_CASE(Q2_0);
        NINFER_GGUF_MATRIX_CASE(Q2_K);
        NINFER_GGUF_MATRIX_CASE(Q3_K);
        NINFER_GGUF_MATRIX_CASE(Q4_K);
        NINFER_GGUF_MATRIX_CASE(Q5_K);
        NINFER_GGUF_MATRIX_CASE(Q6_K);
        NINFER_GGUF_MATRIX_CASE(IQ2_XXS);
        NINFER_GGUF_MATRIX_CASE(IQ2_XS);
        NINFER_GGUF_MATRIX_CASE(IQ2_S);
        NINFER_GGUF_MATRIX_CASE(IQ3_XXS);
        NINFER_GGUF_MATRIX_CASE(IQ3_S);
        NINFER_GGUF_MATRIX_CASE(IQ1_S);
        NINFER_GGUF_MATRIX_CASE(IQ4_NL);
        NINFER_GGUF_MATRIX_CASE(IQ4_XS);
        NINFER_GGUF_MATRIX_CASE(NVFP4);
        NINFER_GGUF_MATRIX_CASE(PTQ1_0);
        NINFER_GGUF_MATRIX_CASE(TQ1_G);
    case GgmlType::IQ1_M:
    case GgmlType::MXFP4:
        break;
    }
#undef NINFER_GGUF_MATRIX_CASE
    throw std::invalid_argument("gguf matrix product: no integer kernel for this block type");
}

void matrix_product_bf16(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                         const void* activation, int columns, __nv_bfloat16* out,
                         std::int64_t out_column_stride, float* partial, void* fixup,
                         cudaStream_t stream, bool accumulate, bool tail,
                         const float* column_scales) {
    require_multiplied(type, column_scales != nullptr);
#define NINFER_GGUF_MATRIX_CASE(NAME)                                                              \
    case GgmlType::NAME:                                                                           \
        if (accumulate) {                                                                         \
            detail::matrix_product_impl<GGML_TYPE_##NAME, __nv_bfloat16, true>(                     \
                weight, row_bytes, rows, k, activation, columns, out, out_column_stride,           \
                fixup, stream, tail, partial, column_scales);                                      \
        } else {                                                                                  \
            detail::matrix_product_impl<GGML_TYPE_##NAME, __nv_bfloat16, false>(                    \
                weight, row_bytes, rows, k, activation, columns, out, out_column_stride,           \
                fixup, stream, tail, partial, column_scales);                                      \
        }                                                                                         \
        return
    switch (type) {
        NINFER_GGUF_MATRIX_CASE(Q8_0);
        NINFER_GGUF_MATRIX_CASE(Q4_0);
        NINFER_GGUF_MATRIX_CASE(Q5_0);
        NINFER_GGUF_MATRIX_CASE(Q1_0);
        NINFER_GGUF_MATRIX_CASE(Q4_1);
        NINFER_GGUF_MATRIX_CASE(Q5_1);
        NINFER_GGUF_MATRIX_CASE(Q2_0);
        NINFER_GGUF_MATRIX_CASE(Q2_K);
        NINFER_GGUF_MATRIX_CASE(Q3_K);
        NINFER_GGUF_MATRIX_CASE(Q4_K);
        NINFER_GGUF_MATRIX_CASE(Q5_K);
        NINFER_GGUF_MATRIX_CASE(Q6_K);
        NINFER_GGUF_MATRIX_CASE(IQ2_XXS);
        NINFER_GGUF_MATRIX_CASE(IQ2_XS);
        NINFER_GGUF_MATRIX_CASE(IQ2_S);
        NINFER_GGUF_MATRIX_CASE(IQ3_XXS);
        NINFER_GGUF_MATRIX_CASE(IQ3_S);
        NINFER_GGUF_MATRIX_CASE(IQ1_S);
        NINFER_GGUF_MATRIX_CASE(IQ4_NL);
        NINFER_GGUF_MATRIX_CASE(IQ4_XS);
        NINFER_GGUF_MATRIX_CASE(NVFP4);
        NINFER_GGUF_MATRIX_CASE(PTQ1_0);
        NINFER_GGUF_MATRIX_CASE(TQ1_G);
    case GgmlType::IQ1_M:
    case GgmlType::MXFP4:
        break;
    }
#undef NINFER_GGUF_MATRIX_CASE
    throw std::invalid_argument("gguf matrix product: no integer kernel for this block type");
}

bool moe_matrix_supported(GgmlType type, int rows, int k, bool tail, bool a4) {
    if (type == GgmlType::PTQ1_0 || type == GgmlType::TQ1_G) { return false; } // dense products only
    if (!moe_matrix_sm70() && moe_matrix_fp4(type, a4)) {
        return detail::moe_matrix_fits_impl<GGML_TYPE_NVFP4, GGML_PREC_Q4>(rows, k, tail);
    }
    if (moe_matrix_sm70()) {
        return (has_matrix_kernel(type) || type == GgmlType::MXFP4 || is_expert_only(type)) &&
               rows > 0 && rows % 32 == 0 && k > 0 && k % block_shape(type).elements == 0;
    }
#define NINFER_GGUF_MOE_FITS_CASE(NAME)                                                            \
    case GgmlType::NAME:                                                                           \
        return detail::moe_matrix_fits_impl<GGML_TYPE_##NAME>(rows, k, tail)
    switch (type) {
        NINFER_GGUF_MOE_FITS_CASE(Q8_0);
        NINFER_GGUF_MOE_FITS_CASE(Q4_0);
        NINFER_GGUF_MOE_FITS_CASE(Q5_0);
        NINFER_GGUF_MOE_FITS_CASE(Q1_0);
        NINFER_GGUF_MOE_FITS_CASE(Q4_1);
        NINFER_GGUF_MOE_FITS_CASE(Q5_1);
        NINFER_GGUF_MOE_FITS_CASE(Q2_0);
        NINFER_GGUF_MOE_FITS_CASE(Q2_K);
        NINFER_GGUF_MOE_FITS_CASE(Q3_K);
        NINFER_GGUF_MOE_FITS_CASE(Q4_K);
        NINFER_GGUF_MOE_FITS_CASE(Q5_K);
        NINFER_GGUF_MOE_FITS_CASE(Q6_K);
        NINFER_GGUF_MOE_FITS_CASE(IQ2_XXS);
        NINFER_GGUF_MOE_FITS_CASE(IQ2_XS);
        NINFER_GGUF_MOE_FITS_CASE(IQ2_S);
        NINFER_GGUF_MOE_FITS_CASE(IQ3_XXS);
        NINFER_GGUF_MOE_FITS_CASE(IQ3_S);
        NINFER_GGUF_MOE_FITS_CASE(IQ1_S);
        NINFER_GGUF_MOE_FITS_CASE(IQ1_M);
        NINFER_GGUF_MOE_FITS_CASE(TQ2_T);
        NINFER_GGUF_MOE_FITS_CASE(TQK6);
        NINFER_GGUF_MOE_FITS_CASE(TQK7);
        NINFER_GGUF_MOE_FITS_CASE(TQP5);
        NINFER_GGUF_MOE_FITS_CASE(TQP6);
        NINFER_GGUF_MOE_FITS_CASE(TQP7);
        NINFER_GGUF_MOE_FITS_CASE(T3_2);
        NINFER_GGUF_MOE_FITS_CASE(IQ4_NL);
        NINFER_GGUF_MOE_FITS_CASE(IQ4_XS);
        NINFER_GGUF_MOE_FITS_CASE(NVFP4);
    case GgmlType::MXFP4:
    case GgmlType::PTQ1_0:
    case GgmlType::TQ1_G:
        return false;
    }
#undef NINFER_GGUF_MOE_FITS_CASE
    return false;
}

namespace {

// The vector kernel's time over the matrix kernel's for one product of routed experts: a line in
// the call's routed rows per expert of the layer, fitted for the 9 to 64 tokens of decode calls by
// tools/bench/gguf_moe_route_table.py over ninfer_gguf_moe_matrix_bench on an RTX 3090 (350 W, PCIe
// 4.0 x16), November 27, 2026 (Q1_0, Q4_1 and Q5_1: 420 W, December 23, 2026), at the expert shapes
// of Flint (k 2048 and 512), Gemma 4 26B (2816 and 704, 768 for the 256-value blocks), Inkling 2
// (3072 and 1152, 1280 for the 256-value blocks) and DeepSeek-V4.1 (5120 and 2304). Rows sorted by
// type and k.
struct MoeRouteFit {
    GgmlType type;
    int k;
    float intercept;
    float slope;
};

constexpr MoeRouteFit kMoeRouteFits[] = {
    {GgmlType::IQ1_M, 512, 1.321F, 0.320F},
    {GgmlType::IQ1_M, 768, 1.065F, 0.267F},
    {GgmlType::IQ1_M, 1280, 0.696F, 0.196F},
    {GgmlType::IQ1_M, 2048, 0.807F, 0.198F},
    {GgmlType::IQ1_M, 2304, 0.600F, 0.132F},
    {GgmlType::IQ1_M, 2816, 0.568F, 0.134F},
    {GgmlType::IQ1_M, 3072, 0.753F, 0.126F},
    {GgmlType::IQ1_M, 5120, 0.677F, 0.109F},
    {GgmlType::IQ1_S, 512, 1.422F, 0.430F},
    {GgmlType::IQ1_S, 768, 1.046F, 0.307F},
    {GgmlType::IQ1_S, 1280, 0.656F, 0.205F},
    {GgmlType::IQ1_S, 2048, 0.841F, 0.226F},
    {GgmlType::IQ1_S, 2304, 0.556F, 0.125F},
    {GgmlType::IQ1_S, 2816, 0.493F, 0.152F},
    {GgmlType::IQ1_S, 3072, 0.658F, 0.126F},
    {GgmlType::IQ1_S, 5120, 0.579F, 0.112F},
    {GgmlType::IQ2_S, 512, 1.252F, 0.267F},
    {GgmlType::IQ2_S, 768, 0.945F, 0.263F},
    {GgmlType::IQ2_S, 1280, 0.647F, 0.179F},
    {GgmlType::IQ2_S, 2048, 0.756F, 0.164F},
    {GgmlType::IQ2_S, 2304, 0.582F, 0.100F},
    {GgmlType::IQ2_S, 2816, 0.512F, 0.136F},
    {GgmlType::IQ2_S, 3072, 0.655F, 0.109F},
    {GgmlType::IQ2_S, 5120, 0.600F, 0.088F},
    {GgmlType::IQ2_XS, 512, 2.131F, 0.436F},
    {GgmlType::IQ2_XS, 768, 1.416F, 0.252F},
    {GgmlType::IQ2_XS, 1280, 1.144F, 0.217F},
    {GgmlType::IQ2_XS, 2048, 0.775F, 0.176F},
    {GgmlType::IQ2_XS, 2816, 0.692F, 0.140F},
    {GgmlType::IQ2_XS, 3072, 0.650F, 0.117F},
    {GgmlType::IQ2_XXS, 512, 1.437F, 0.390F},
    {GgmlType::IQ2_XXS, 768, 1.166F, 0.331F},
    {GgmlType::IQ2_XXS, 1280, 0.771F, 0.221F},
    {GgmlType::IQ2_XXS, 2048, 0.841F, 0.223F},
    {GgmlType::IQ2_XXS, 2304, 0.690F, 0.115F},
    {GgmlType::IQ2_XXS, 2816, 0.641F, 0.164F},
    {GgmlType::IQ2_XXS, 3072, 0.764F, 0.133F},
    {GgmlType::IQ2_XXS, 5120, 0.700F, 0.103F},
    {GgmlType::IQ3_S, 512, 1.253F, 0.281F},
    {GgmlType::IQ3_S, 768, 0.967F, 0.273F},
    {GgmlType::IQ3_S, 1280, 0.748F, 0.176F},
    {GgmlType::IQ3_S, 2048, 0.797F, 0.144F},
    {GgmlType::IQ3_S, 2816, 0.592F, 0.145F},
    {GgmlType::IQ3_S, 3072, 0.685F, 0.111F},
    {GgmlType::IQ3_XXS, 512, 1.358F, 0.331F},
    {GgmlType::IQ3_XXS, 768, 1.097F, 0.288F},
    {GgmlType::IQ3_XXS, 1280, 0.787F, 0.195F},
    {GgmlType::IQ3_XXS, 2048, 0.846F, 0.186F},
    {GgmlType::IQ3_XXS, 2816, 0.646F, 0.147F},
    {GgmlType::IQ3_XXS, 3072, 0.767F, 0.123F},
    {GgmlType::IQ4_NL, 512, 0.884F, 0.259F},
    {GgmlType::IQ4_NL, 704, 0.726F, 0.198F},
    {GgmlType::IQ4_NL, 1152, 0.516F, 0.123F},
    {GgmlType::IQ4_NL, 2048, 0.563F, 0.151F},
    {GgmlType::IQ4_NL, 2816, 0.460F, 0.094F},
    {GgmlType::IQ4_NL, 3072, 0.503F, 0.093F},
    {GgmlType::IQ4_XS, 512, 0.944F, 0.221F},
    {GgmlType::IQ4_XS, 768, 0.702F, 0.209F},
    {GgmlType::IQ4_XS, 1280, 0.533F, 0.130F},
    {GgmlType::IQ4_XS, 2048, 0.563F, 0.146F},
    {GgmlType::IQ4_XS, 2816, 0.457F, 0.096F},
    {GgmlType::IQ4_XS, 3072, 0.513F, 0.089F},
    {GgmlType::NVFP4, 512, 1.050F, 0.288F},
    {GgmlType::NVFP4, 704, 0.792F, 0.192F},
    {GgmlType::NVFP4, 1152, 0.638F, 0.140F},
    {GgmlType::NVFP4, 2048, 0.655F, 0.133F},
    {GgmlType::NVFP4, 2816, 0.621F, 0.105F},
    {GgmlType::NVFP4, 3072, 0.587F, 0.089F},
    {GgmlType::Q1_0, 512, 1.341F, 0.420F},
    {GgmlType::Q1_0, 768, 0.997F, 0.328F},
    {GgmlType::Q1_0, 1152, 0.519F, 0.184F},
    {GgmlType::Q1_0, 1280, 0.608F, 0.212F},
    {GgmlType::Q1_0, 2048, 0.681F, 0.254F},
    {GgmlType::Q1_0, 2304, 0.548F, 0.111F},
    {GgmlType::Q1_0, 2816, 0.479F, 0.148F},
    {GgmlType::Q1_0, 3072, 0.631F, 0.146F},
    {GgmlType::Q1_0, 5120, 0.565F, 0.121F},
    {GgmlType::Q2_0, 512, 1.264F, 0.359F},
    {GgmlType::Q2_0, 704, 0.902F, 0.245F},
    {GgmlType::Q2_0, 1152, 0.654F, 0.151F},
    {GgmlType::Q2_0, 2048, 0.762F, 0.184F},
    {GgmlType::Q2_0, 2816, 0.634F, 0.126F},
    {GgmlType::Q2_0, 3072, 0.700F, 0.116F},
    {GgmlType::Q2_K, 512, 1.101F, 0.231F},
    {GgmlType::Q2_K, 768, 0.676F, 0.129F},
    {GgmlType::Q2_K, 1280, 0.609F, 0.100F},
    {GgmlType::Q2_K, 2048, 0.491F, 0.102F},
    {GgmlType::Q2_K, 2816, 0.353F, 0.068F},
    {GgmlType::Q2_K, 3072, 0.417F, 0.072F},
    {GgmlType::Q3_K, 512, 1.849F, 0.534F},
    {GgmlType::Q3_K, 768, 1.512F, 0.425F},
    {GgmlType::Q3_K, 1280, 1.058F, 0.304F},
    {GgmlType::Q3_K, 2048, 1.018F, 0.275F},
    {GgmlType::Q3_K, 2816, 0.848F, 0.221F},
    {GgmlType::Q3_K, 3072, 1.001F, 0.143F},
    {GgmlType::Q4_0, 512, 0.912F, 0.219F},
    {GgmlType::Q4_0, 704, 0.726F, 0.194F},
    {GgmlType::Q4_0, 1152, 0.516F, 0.117F},
    {GgmlType::Q4_0, 2048, 0.582F, 0.130F},
    {GgmlType::Q4_0, 2816, 0.460F, 0.088F},
    {GgmlType::Q4_0, 3072, 0.509F, 0.091F},
    {GgmlType::Q4_1, 512, 0.803F, 0.198F},
    {GgmlType::Q4_1, 704, 0.611F, 0.190F},
    {GgmlType::Q4_1, 1152, 0.498F, 0.103F},
    {GgmlType::Q4_1, 2048, 0.581F, 0.125F},
    {GgmlType::Q4_1, 2304, 0.497F, 0.034F},
    {GgmlType::Q4_1, 2816, 0.465F, 0.066F},
    {GgmlType::Q4_1, 3072, 0.504F, 0.094F},
    {GgmlType::Q4_1, 5120, 0.492F, 0.075F},
    {GgmlType::Q4_K, 512, 0.919F, 0.233F},
    {GgmlType::Q4_K, 768, 0.785F, 0.186F},
    {GgmlType::Q4_K, 1280, 0.587F, 0.127F},
    {GgmlType::Q4_K, 2048, 0.633F, 0.152F},
    {GgmlType::Q4_K, 2816, 0.530F, 0.087F},
    {GgmlType::Q4_K, 3072, 0.590F, 0.088F},
    {GgmlType::Q5_0, 512, 0.860F, 0.181F},
    {GgmlType::Q5_0, 704, 0.722F, 0.155F},
    {GgmlType::Q5_0, 1152, 0.522F, 0.106F},
    {GgmlType::Q5_0, 2048, 0.552F, 0.142F},
    {GgmlType::Q5_0, 2816, 0.481F, 0.077F},
    {GgmlType::Q5_0, 3072, 0.516F, 0.082F},
    {GgmlType::Q5_1, 512, 0.867F, 0.197F},
    {GgmlType::Q5_1, 704, 0.682F, 0.167F},
    {GgmlType::Q5_1, 1152, 0.540F, 0.098F},
    {GgmlType::Q5_1, 2048, 0.628F, 0.123F},
    {GgmlType::Q5_1, 2304, 0.560F, 0.042F},
    {GgmlType::Q5_1, 2816, 0.529F, 0.066F},
    {GgmlType::Q5_1, 3072, 0.559F, 0.088F},
    {GgmlType::Q5_1, 5120, 0.560F, 0.063F},
    {GgmlType::Q5_K, 512, 0.972F, 0.234F},
    {GgmlType::Q5_K, 768, 0.840F, 0.194F},
    {GgmlType::Q5_K, 1280, 0.629F, 0.139F},
    {GgmlType::Q5_K, 2048, 0.654F, 0.113F},
    {GgmlType::Q5_K, 2816, 0.590F, 0.086F},
    {GgmlType::Q5_K, 3072, 0.559F, 0.091F},
    {GgmlType::Q6_K, 512, 0.977F, 0.204F},
    {GgmlType::Q6_K, 768, 0.856F, 0.173F},
    {GgmlType::Q6_K, 1280, 0.687F, 0.118F},
    {GgmlType::Q6_K, 2048, 0.645F, 0.151F},
    {GgmlType::Q6_K, 2816, 0.633F, 0.091F},
    {GgmlType::Q6_K, 3072, 0.614F, 0.074F},
    {GgmlType::Q8_0, 512, 0.596F, 0.119F},
    {GgmlType::Q8_0, 704, 0.485F, 0.101F},
    {GgmlType::Q8_0, 1152, 0.392F, 0.060F},
    {GgmlType::Q8_0, 2048, 0.441F, 0.072F},
    {GgmlType::Q8_0, 2816, 0.422F, 0.030F},
    {GgmlType::Q8_0, 3072, 0.416F, 0.051F},
};

} // namespace

double moe_vector_matrix_ratio(GgmlType type, int k, std::int64_t pairs, std::int64_t experts) {
    if (!has_matrix_kernel(type) && type != GgmlType::IQ1_M && !is_expert_only(type)) {
        return 0.0;
    }
    const MoeRouteFit* below = nullptr;
    const MoeRouteFit* above = nullptr;
    for (const MoeRouteFit& fit : kMoeRouteFits) {
        if (fit.type != type) { continue; }
        if (fit.k <= k) {
            below = &fit;
        } else if (above == nullptr) {
            above = &fit;
        }
    }
    if (below == nullptr && above == nullptr) { return std::numeric_limits<double>::infinity(); }
    const double rows = static_cast<double>(pairs) / static_cast<double>(std::max<std::int64_t>(experts, 1));
    const auto at     = [&](const MoeRouteFit& fit) {
        return static_cast<double>(fit.intercept) + static_cast<double>(fit.slope) * rows;
    };
    if (below == nullptr) { return at(*above); }
    if (above == nullptr) { return at(*below); }
    const double w = static_cast<double>(k - below->k) / static_cast<double>(above->k - below->k);
    return (1.0 - w) * at(*below) + w * at(*above);
}

bool moe_vector_call_pays(GgmlType gate, GgmlType up, GgmlType down, int hidden, int width,
                          std::int64_t pairs, std::int64_t experts) {
    // The matrix kernel's time follows the products' weights: gate and up have width rows over
    // hidden, down hidden rows over width.
    double vector = 0, matrix = 0;
    const auto add = [&](GgmlType type, int k) {
        const BlockShape block = block_shape(type);
        const double bytes     = static_cast<double>(hidden) * width *
                             static_cast<double>(block.bytes) / static_cast<double>(block.elements);
        vector += bytes * moe_vector_matrix_ratio(type, k, pairs, experts);
        matrix += bytes;
    };
    add(gate, hidden);
    add(up, hidden);
    add(down, width);
    return vector <= matrix;
}


void moe_matrix_product(GgmlType type, const MoeTable& table, const MoeRouting& routing,
                        int max_active, int pairs, bool tail, const void* activation, float* out,
                        cudaStream_t stream) {
    if (table.experts == nullptr || routing.bounds == nullptr || routing.tiles == nullptr ||
        activation == nullptr || out == nullptr) {
        throw std::invalid_argument("gguf moe matrix product: invalid tables or routing");
    }
    if (moe_matrix_sm70()) {
#define NINFER_GGUF_MOE_SM70_CASE(NAME)                                                            \
    case GgmlType::NAME:                                                                           \
        detail::moe_matrix_sm70_launch<GGML_TYPE_##NAME>(table.experts, table.row_bytes,           \
                                                         table.rows, table.k,                      \
                                                         moe_padded_k(table.k), routing,           \
                                                         max_active, pairs, activation, out,       \
                                                         stream);                                  \
        return
        switch (type) {
            NINFER_GGUF_MOE_SM70_CASE(Q8_0);
            NINFER_GGUF_MOE_SM70_CASE(Q4_0);
            NINFER_GGUF_MOE_SM70_CASE(Q5_0);
            NINFER_GGUF_MOE_SM70_CASE(Q1_0);
            NINFER_GGUF_MOE_SM70_CASE(Q4_1);
            NINFER_GGUF_MOE_SM70_CASE(Q5_1);
            NINFER_GGUF_MOE_SM70_CASE(Q2_0);
            NINFER_GGUF_MOE_SM70_CASE(Q2_K);
            NINFER_GGUF_MOE_SM70_CASE(Q3_K);
            NINFER_GGUF_MOE_SM70_CASE(Q4_K);
            NINFER_GGUF_MOE_SM70_CASE(Q5_K);
            NINFER_GGUF_MOE_SM70_CASE(Q6_K);
            NINFER_GGUF_MOE_SM70_CASE(IQ2_XXS);
            NINFER_GGUF_MOE_SM70_CASE(IQ2_XS);
            NINFER_GGUF_MOE_SM70_CASE(IQ2_S);
            NINFER_GGUF_MOE_SM70_CASE(IQ3_XXS);
            NINFER_GGUF_MOE_SM70_CASE(IQ3_S);
            NINFER_GGUF_MOE_SM70_CASE(IQ1_S);
            NINFER_GGUF_MOE_SM70_CASE(IQ4_NL);
            NINFER_GGUF_MOE_SM70_CASE(IQ4_XS);
            NINFER_GGUF_MOE_SM70_CASE(NVFP4);
            NINFER_GGUF_MOE_SM70_CASE(MXFP4);
            NINFER_GGUF_MOE_SM70_CASE(TQ2_T);
            NINFER_GGUF_MOE_SM70_CASE(TQK6);
            NINFER_GGUF_MOE_SM70_CASE(TQK7);
            NINFER_GGUF_MOE_SM70_CASE(TQP5);
            NINFER_GGUF_MOE_SM70_CASE(TQP6);
            NINFER_GGUF_MOE_SM70_CASE(TQP7);
            NINFER_GGUF_MOE_SM70_CASE(T3_2);
        case GgmlType::IQ1_M:
        case GgmlType::PTQ1_0:
        case GgmlType::TQ1_G:
            break;
        }
#undef NINFER_GGUF_MOE_SM70_CASE
        throw std::invalid_argument("gguf moe matrix product: no matrix kernel for this block type");
    }
    if (moe_matrix_fp4(type, table.a4)) {
        detail::moe_matrix_product_impl<GGML_TYPE_NVFP4, GGML_PREC_Q4>(
            table.experts, table.row_bytes, table.rows, table.k, routing, max_active, pairs, tail,
            table.aligned16, activation, out, stream);
        return;
    }
#define NINFER_GGUF_MOE_MATRIX_CASE(NAME)                                                          \
    case GgmlType::NAME:                                                                           \
        detail::moe_matrix_product_impl<GGML_TYPE_##NAME>(table.experts, table.row_bytes,          \
                                                          table.rows, table.k, routing,            \
                                                          max_active, pairs, tail,                 \
                                                          table.aligned16, activation,             \
                                                          out, stream);                            \
        return
    switch (type) {
        NINFER_GGUF_MOE_MATRIX_CASE(Q8_0);
        NINFER_GGUF_MOE_MATRIX_CASE(Q4_0);
        NINFER_GGUF_MOE_MATRIX_CASE(Q5_0);
        NINFER_GGUF_MOE_MATRIX_CASE(Q1_0);
        NINFER_GGUF_MOE_MATRIX_CASE(Q4_1);
        NINFER_GGUF_MOE_MATRIX_CASE(Q5_1);
        NINFER_GGUF_MOE_MATRIX_CASE(Q2_0);
        NINFER_GGUF_MOE_MATRIX_CASE(Q2_K);
        NINFER_GGUF_MOE_MATRIX_CASE(Q3_K);
        NINFER_GGUF_MOE_MATRIX_CASE(Q4_K);
        NINFER_GGUF_MOE_MATRIX_CASE(Q5_K);
        NINFER_GGUF_MOE_MATRIX_CASE(Q6_K);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ2_XXS);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ2_XS);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ2_S);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ3_XXS);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ3_S);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ1_S);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ1_M);
        NINFER_GGUF_MOE_MATRIX_CASE(TQ2_T);
        NINFER_GGUF_MOE_MATRIX_CASE(TQK6);
        NINFER_GGUF_MOE_MATRIX_CASE(TQK7);
        NINFER_GGUF_MOE_MATRIX_CASE(TQP5);
        NINFER_GGUF_MOE_MATRIX_CASE(TQP6);
        NINFER_GGUF_MOE_MATRIX_CASE(TQP7);
        NINFER_GGUF_MOE_MATRIX_CASE(T3_2);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ4_NL);
        NINFER_GGUF_MOE_MATRIX_CASE(IQ4_XS);
        NINFER_GGUF_MOE_MATRIX_CASE(NVFP4);
    case GgmlType::MXFP4:
    case GgmlType::PTQ1_0:
    case GgmlType::TQ1_G:
        break;
    }
#undef NINFER_GGUF_MOE_MATRIX_CASE
    throw std::invalid_argument("gguf moe matrix product: no integer kernel for this block type");
}

void store_plane(const float* in, std::int64_t in_column_stride, int rows, int columns,
                 const VectorOutput& out, cudaStream_t stream) {
    if ((out.bf16 == nullptr) == (out.f32 == nullptr) ||
        (out.epilogue == Epilogue::GateProduct && out.gate == nullptr) || rows <= 0 ||
        columns <= 0) {
        throw std::invalid_argument("gguf store plane: invalid output");
    }
    const detail::VecStore store{out.bf16,     out.f32,  out.column_stride,
                                 out.epilogue, out.gate, out.gate_column_stride,
                                 static_cast<int>(out.activation), out.scale};
    detail::store_plane_kernel<<<dim3((rows + 255) / 256, columns, 1), 256, 0, stream>>>(
        in, in_column_stride, rows, store);
    detail::check(cudaGetLastError(), "store plane launch");
}

void fill_scales(float value, int n, float* out, cudaStream_t stream) {
    if (n <= 0) { return; }
    detail::fill_scales_kernel<<<(n + 127) / 128, 128, 0, stream>>>(value, n, out);
    detail::check(cudaGetLastError(), "scales launch");
}

namespace {
template <typename T>
void launch_bf16_rows(const __nv_bfloat16* table, int k, const std::int32_t* row_ids, int rows,
                      T* out, std::int64_t out_row_stride, cudaStream_t stream) {
    if (rows <= 0) { return; }
    detail::bf16_rows_kernel<T><<<dim3(rows, (k + 255) / 256, 1), 256, 0, stream>>>(
        table, k, row_ids, out, out_row_stride);
    detail::check(cudaGetLastError(), "bf16 rows launch");
}
} // namespace

void bf16_rows(const __nv_bfloat16* table, int k, const std::int32_t* row_ids, int rows, float* out,
               std::int64_t out_row_stride, cudaStream_t stream) {
    launch_bf16_rows(table, k, row_ids, rows, out, out_row_stride, stream);
}

void bf16_rows(const __nv_bfloat16* table, int k, const std::int32_t* row_ids, int rows,
               __nv_bfloat16* out, std::int64_t out_row_stride, cudaStream_t stream) {
    launch_bf16_rows(table, k, row_ids, rows, out, out_row_stride, stream);
}

void gather_columns(const __nv_bfloat16* x, int k, int columns, const std::int32_t* input_columns,
                    __nv_bfloat16* out, cudaStream_t stream) {
    detail::gather_columns_kernel<<<dim3((k + 255) / 256, columns, 1), 256, 0, stream>>>(
        x, k, input_columns, out);
    detail::check(cudaGetLastError(), "gather columns launch");
}

int dequantized_rows_per_pass(int k, std::size_t scratch_bytes) {
    const std::size_t row = std::size_t(k) * sizeof(__nv_bfloat16);
    return static_cast<int>(std::min<std::size_t>(scratch_bytes / row, 1U << 20) / 128 * 128);
}

void dequantized_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                         const __nv_bfloat16* x, int columns, float* out,
                         std::int64_t out_column_stride, void* scratch, std::size_t scratch_bytes,
                         cudaStream_t stream) {
    const int pass = dequantized_rows_per_pass(k, scratch_bytes);
    if (pass <= 0) { throw std::invalid_argument("gguf dequantized product: scratch too small"); }
    auto* rows_bf16    = static_cast<__nv_bfloat16*>(scratch);
    const float alpha  = 1.0f;
    const float beta   = 0.0f;
    for (int first = 0; first < rows; first += pass) {
        const int count = std::min(pass, rows - first);
        dequantize_rows(type, static_cast<const char*>(weight) + first * row_bytes, row_bytes, k,
                        nullptr, count, rows_bf16, k, stream);
        if (ninfer::ops::detail::bf16_lt::try_projection(
                x, rows_bf16, out + first, columns, count, k,
                static_cast<int>(out_column_stride), CUDA_R_32F, stream)) { continue; }
        const ninfer::ops::detail::CublasCall blas(stream);
        const cublasStatus_t status = cublasGemmEx(
            blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, count, columns, k, &alpha, rows_bf16,
            CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out + first, CUDA_R_32F,
            static_cast<int>(out_column_stride), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("gguf dequantized product: cublasGemmEx failed");
        }
    }
}

void dequantize_rows(GgmlType type, const void* weight, std::int64_t row_bytes, int k,
                     const std::int32_t* row_ids, int rows, __nv_bfloat16* out,
                     std::int64_t out_row_stride, cudaStream_t stream) {
    detail::dispatch_dequantize(type, weight, row_bytes, k, row_ids, rows, out, out_row_stride,
                                stream);
}

void dequantize_rows(GgmlType type, const void* weight, std::int64_t row_bytes, int k,
                     const std::int32_t* row_ids, int rows, float* out,
                     std::int64_t out_row_stride, cudaStream_t stream) {
    detail::dispatch_dequantize(type, weight, row_bytes, k, row_ids, rows, out, out_row_stride,
                                stream);
}

void dequantize_rows(GgmlType type, const void* weight, std::int64_t row_bytes, int k,
                     const std::int32_t* row_ids, int rows, __half* out,
                     std::int64_t out_row_stride, cudaStream_t stream) {
    detail::dispatch_dequantize(type, weight, row_bytes, k, row_ids, rows, out, out_row_stride,
                                stream);
}

} // namespace ninfer::ops::gguf
