#include "ninfer/ops/nvfp4_decode.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/linear/nvfp4/nvfp4_general_routes.h"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_launch_unified.cuh"
#include "ops/linear/sm60/sm60_small.h"
#include "ops/linear/sm70/sm70_small.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {
using namespace unified;

// The [5120,17408] table's A16 schedules without its compile-time K: a geometry no table names (a
// tensor-parallel rank's share of a projection, a model's own shapes), whose rows and K come from
// the operands. Its GEMV and SIMT routes need a static K, so T = 1..8 take the first sliced-K
// schedule unless StaticK below knows the K.
using Sliced8  = Nvfp4SlicedInstance<8, 4, 2>;
using Sliced16 = Nvfp4SlicedInstance<16, 4, 2>;
using Sliced32 = Nvfp4SlicedInstance<32, 4, 1>;
using Sliced64 = Nvfp4SlicedInstance<64, 2, 2>;
using Mma128   = Nvfp4A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>;
using MmaWide  = Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;

// Keep the wide tile and its FP32 reduction order. One activation stage leaves room for
// three blocks per SM, and the same packed BF16 pairs as in sliced K widen the weights.
struct MmaPacked : Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 1, 3> {
    static constexpr bool kPackedPairs = true;
};

static_assert(kNvfp4ShareUnits.rows % Sliced8::kBlockRows == 0 &&
              kNvfp4ShareUnits.rows % Mma128::kBlockRows == 0 &&
              kNvfp4ShareUnits.rows % MmaWide::kBlockRows == 0);
static_assert(kNvfp4ShareUnits.columns % Sliced8::kBlockK == 0 &&
              kNvfp4ShareUnits.columns % Sliced64::kBlockK == 0 &&
              kNvfp4ShareUnits.columns % Mma128::kBlockK == 0 &&
              kNvfp4ShareUnits.columns % MmaWide::kBlockK == 0);

// Decode widths at a K the schedules know at compile time: Muse Glimmer's 6,656 (its q, k, v and
// gate rows, gate and up, the head), 4,096 (attention output) and 19,968 (down), whose projections
// all run here (their geometries have no table row, and they write FP32). T = 1 takes a GEMV and
// T = 2 the two-token SIMT kernel, each reading a code once for every token instead of padding
// the sliced-K MMA's 8-token tile; T = 3..8 the sliced-K MMA with K known, and T = 9..16 its
// 16-token tile with K known (2 to 15% faster than with K read at run time on an RTX 3090, 0 to
// 7% on an RTX 4090 and RTX 5090; eight K-warps or one CTA an SM were slower on all three). Both
// sliced-K routes stage two 16-row tiles a CTA, at two CTAs an SM, and reuse each k-step's
// activation fragments for both: the per-row sums keep their order, and DFlash2 decoding with 4, 8
// and 15 drafts gained 11 to 20% on an RTX 3090, 2 to 6% on an RTX 5090 and -1 to 5% on an RTX
// 4090. Three stages were slower in eight of nine runs, four row tiles slower on the RTX 3090 and
// RTX 4090 (up to 9% faster on the RTX 5090 at T = 16), other K-warp counts changed the sums'
// order. Each K's GEMV is the fastest of ten schedules in a microbenchmark on an RTX 3090: a
// 128-row tile split over fewer rows a CTA where K is long and the rows few.
template <int K, class Gemv>
struct StaticK {
    static constexpr int kK = K;
    using GemvRoute         = Nvfp4ScheduleInstance<Gemv, K>;
    using Simt2Route        = Nvfp4ScheduleInstance<
               Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                                    Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Streaming, 1,
                                    Nvfp4SimtBlockOrder::RowsContiguous, 1>,
               K, 2, true>;
    using SlicedRoute   = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<8, 8, 2, 2, 2>, K>;
    using Sliced16Route = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<16, 4, 2, 2, 2>, K>;
};
using K4096  = StaticK<4096, Nvfp4A16GemvSchedule<4, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw,
                                                  Nvfp4CodeCache::Streaming, 4>>;
using K6656  = StaticK<6656, Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw,
                                                  Nvfp4CodeCache::Streaming, 4>>;
using K19968 = StaticK<19968, Nvfp4A16GemvSchedule<4, 1, 16, 4, Nvfp4ScaleAccess::StagedRaw,
                                                   Nvfp4CodeCache::Streaming, 8>>;

template <class Routes, class Output>
bool launch_static_k(const Nvfp4A16Operands& p, Output output, cudaStream_t stream) {
    if (p.k != Routes::kK || p.tokens > 16) return false;
    const LinearIdentityEpilogue epilogue{};
    if (p.tokens == 1) {
        launch_nvfp4_a16_gemv<typename Routes::GemvRoute>(p, output, epilogue, stream);
    } else if (p.tokens == 2) {
        launch_nvfp4_a16_simt<typename Routes::Simt2Route>(p, output, epilogue, stream);
    } else if (p.tokens <= 8) {
        launch_nvfp4_a16_sliced_k_mma<typename Routes::SlicedRoute>(p, output, epilogue, stream);
    } else {
        launch_nvfp4_a16_sliced_k_mma<typename Routes::Sliced16Route>(p, output, epilogue, stream);
    }
    return true;
}

// Two 16-row tiles share the activation loads. Four K warps through 32 columns and two past them,
// exactly as Sliced32 and Sliced64 reduce each row; the capacities between them reduce the padding.
template <int Columns, int K>
struct MidTile : Nvfp4SlicedInstance<Columns, Columns <= 32 ? 4 : 2, 2, 2, 2> {
    static constexpr int kStaticK = K;
};

template <int K, class Output>
bool launch_mid(int columns, const Nvfp4A16Operands& p, Output output, cudaStream_t stream) {
    const auto run = [&]<int Columns>() {
        launch_nvfp4_a16_sliced_k_mma<MidTile<Columns, K>>(p, output, LinearIdentityEpilogue{},
                                                           stream);
        return true;
    };
    switch (columns) {
    case 24: return run.template operator()<24>();
    case 32: return run.template operator()<32>();
    case 40: return run.template operator()<40>();
    case 48: return run.template operator()<48>();
    case 56: return run.template operator()<56>();
    case 64: return run.template operator()<64>();
    default: return false;
    }
}

// The columns a tile of the profile's mid route takes; 0 for the compiled route.
int mid_columns(const Nvfp4A16Operands& p) {
    const std::string_view name =
        device_route_schedule(nvfp4_general_shape(p.rows, p.k, false).mid, p.tokens);
    if (name.size() != 3 || name.front() != 'c') { return 0; }
    const int columns = (name[1] - '0') * 10 + (name[2] - '0');
    return nvfp4_general_mid_fits(columns, p.tokens) ? columns : 0;
}

bool packed_prefill(const Nvfp4A16Operands& p) {
    return device_route_schedule(nvfp4_general_shape(p.rows, p.k, true).prefill, p.tokens) ==
           "packed";
}

template <class Output>
void launch(const Tensor& x, const Weight& w, Output output, cudaStream_t stream) {
    const auto p     = nvfp4_a16_operands(x, w);
    const int tokens = x.ne[1];
    const LinearIdentityEpilogue epilogue{};
    if (launch_static_k<K6656>(p, output, stream) || launch_static_k<K4096>(p, output, stream) ||
        launch_static_k<K19968>(p, output, stream)) {
        return;
    }
    if (tokens <= 8) return launch_nvfp4_a16_sliced_k_mma<Sliced8>(p, output, epilogue, stream);
    if (tokens <= 16) return launch_nvfp4_a16_sliced_k_mma<Sliced16>(p, output, epilogue, stream);
    if (tokens <= 64) {
        if (const int columns = mid_columns(p); columns != 0) {
            // The static-K tiles write FP32, as the products of these models do.
            if constexpr (std::is_same_v<Output, LinearFp32Output>) {
                if (p.k == 6656 && launch_mid<6656>(columns, p, output, stream)) return;
                if (p.k == 4096 && launch_mid<4096>(columns, p, output, stream)) return;
                if (p.k == 19968 && launch_mid<19968>(columns, p, output, stream)) return;
            }
            if (launch_mid<0>(columns, p, output, stream)) return;
        }
    }
    if (tokens <= 32) return launch_nvfp4_a16_sliced_k_mma<Sliced32>(p, output, epilogue, stream);
    if (tokens <= 64) return launch_nvfp4_a16_sliced_k_mma<Sliced64>(p, output, epilogue, stream);
    if (tokens <= 128) return launch_nvfp4_a16_mma<Mma128>(p, output, epilogue, stream);
    if (packed_prefill(p)) return launch_nvfp4_a16_mma<MmaPacked>(p, output, epilogue, stream);
    launch_nvfp4_a16_mma<MmaWide>(p, output, epilogue, stream);
}

} // namespace

void nvfp4_general_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.n % kNvfp4ShareUnits.rows != 0 || w.k % kNvfp4ShareUnits.columns != 0) {
        throw std::invalid_argument("nvfp4 linear: a runtime shape needs N a multiple of 128 and "
                                    "K of 256");
    }
    if (out.dtype == DType::FP32) {
        launch(x, w, LinearFp32Output{static_cast<float*>(out.data), w.n}, stream);
    } else {
        launch(x, w, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n}, stream);
    }
}

} // namespace ninfer::ops::detail

namespace ninfer::ops {

using detail::sm70::Product;
namespace {
using namespace detail;
using namespace detail::unified;

// Match the static-K GEMV above. Each lane multiplies the same 16 consecutive
// weights, with the scale applied before each FMA. It keeps four sums per
// token and adds them in the same order before the warp reduction.
template <int K, int Width>
void decode_tile(const Nvfp4A16Operands& p, LinearFp32Output out, cudaStream_t stream) {
    constexpr bool down   = K == 19968;
    constexpr bool direct = down || Width == 16;
    using Tile = Nvfp4A16SimtSchedule<
        down ? 8 : 4, 1, 2, 16, down && Width == 8 ? 4 : 8, 4,
        Nvfp4SimtActivationAccess::TokenPacked,
        direct ? Nvfp4ScaleAccess::Direct : Nvfp4ScaleAccess::StagedRaw,
        Nvfp4CodeCache::Streaming, 1,
        direct ? Nvfp4SimtBlockOrder::TokenTilesContiguous : Nvfp4SimtBlockOrder::RowsContiguous, 1>;
    launch_nvfp4_a16_simt<Nvfp4ScheduleInstance<Tile, K, Width, true>>(
        p, out, LinearIdentityEpilogue{}, stream);
}

template <int K, int Capacity, int Tile>
void decode_tail(const Nvfp4A16Operands& p, LinearFp32Output out, cudaStream_t stream) {
    using Tail = Nvfp4A16SimtSchedule<
        4, 1, 2, 16, Tile, 4, Nvfp4SimtActivationAccess::TokenPacked, Nvfp4ScaleAccess::Direct,
        Nvfp4CodeCache::Streaming, 1, Nvfp4SimtBlockOrder::TokenTilesContiguous, 1>;
    launch_nvfp4_a16_simt<Nvfp4ScheduleInstance<Tail, K, Capacity>>(
        p, out, LinearIdentityEpilogue{}, stream);
}

template <int K>
void decode_columns(Nvfp4A16Operands p, LinearFp32Output out, cudaStream_t stream) {
    // A long copy can use several full tiles and one masked tail.
    int remaining = p.tokens;
    while (remaining >= 16) {
        p.tokens = 16;
        decode_tile<K, 16>(p, out, stream);
        remaining -= 16;
        p.x += 16 * K;
        out.data += std::size_t(16) * out.rows;
    }
    if (!remaining) { return; }
    p.tokens = remaining;
    if (remaining == 8) { return decode_tile<K, 8>(p, out, stream); }
    // Each token tile streams the weights again. Bound the grid to the live
    // tiles and reuse the weights across up to eight tokens per block.
    if (remaining <= 2) { return decode_tail<K, 2, 2>(p, out, stream); }
    if (remaining <= 4) { return decode_tail<K, 4, 4>(p, out, stream); }
    if (remaining < 8) { return decode_tail<K, 8, 8>(p, out, stream); }
    if (remaining <= 12) { return decode_tail<K, 12, 4>(p, out, stream); }
    decode_tail<K, 16, 8>(p, out, stream);
}
} // namespace

void nvfp4_decode_rows(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    detail::validate_nvfp4_weight(w, "NVFP4 decode");
    if (x.dtype != DType::BF16 || out.dtype != DType::FP32 ||
        !x.is_contiguous() || !out.is_contiguous() || x.ne[0] != w.k || out.ne[0] != w.n ||
        x.ne[1] <= 0 || out.ne[1] != x.ne[1] || x.ne[2] != 1 || x.ne[3] != 1 ||
        out.ne[2] != 1 || out.ne[3] != 1 || out.data == nullptr) {
        throw std::invalid_argument("NVFP4 decode requires BF16 [K,T] and FP32 [N,T]");
    }
    if (w.k != 4096 && w.k != 6656 && w.k != 19968) {
        throw std::invalid_argument("NVFP4 decode requires K of 4096, 6656 or 19968");
    }
    // Pascal, Volta and Turing use the small-column products even for a single token.
    // Keep Volta's one-tile warp count and direct BF16 input path. On Pascal
    // this also avoids the large accumulator array of the 16-column kernel.
    if (detail::sm70::covers(w, x.ne[1], Product::Linear)) {
        detail::sm70::Destination dst{nullptr, w.n, 0, 0, w.n, false, static_cast<float*>(out.data)};
        const auto project = current_device_pascal() ? detail::sm60::small_project
                                                     : detail::sm70::small_project;
        for (int first = 0; first < x.ne[1]; first += detail::sm70::kSmallDirectTokens) {
            const int count = std::min(detail::sm70::kSmallDirectTokens, x.ne[1] - first);
            Tensor tile(static_cast<__nv_bfloat16*>(x.data) + std::size_t(first) * w.k,
                        DType::BF16, {w.k, count});
            project(detail::sm70::small_direct(tile), w, {&dst, 1}, stream);
            dst.fp32 += std::size_t(count) * w.n;
        }
        return;
    }
    const auto p = detail::unified::nvfp4_a16_operands(x, w);
    const detail::LinearFp32Output dst{static_cast<float*>(out.data), w.n};
    switch (w.k) {
    case 4096: return decode_columns<4096>(p, dst, stream);
    case 6656: return decode_columns<6656>(p, dst, stream);
    case 19968: return decode_columns<19968>(p, dst, stream);
    }
}
} // namespace ninfer::ops
