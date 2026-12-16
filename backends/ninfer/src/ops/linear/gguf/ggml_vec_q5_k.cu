// The vector products (and Volta's matrix product) for one block type, in their own unit so they
// build in parallel with the others.
#include <climits>
#include "grouped_q5.h"
#include "ggml_bridge_vec.cuh"

NINFER_GGUF_VECTOR_INSTANCE(GGML_TYPE_Q5_K);
NINFER_GGUF_SM70_MATRIX_INSTANCE(GGML_TYPE_Q5_K);

namespace ninfer::ops::gguf::detail::vec {
// Each warp reuses the same decoded slice across the token columns of one group.
// The activation columns are token-major. Duplicate the final column only in registers
// so the full warp can run the same butterfly at partial widths.
template <int T, int Warps>
__global__ void grouped_q5(MoeVecArgs p, int tokens) {
    ninfer::pdl::arch_enter();
    constexpr int R         = kMoeRows;
    using D                 = Decoder<GGML_TYPE_Q5_K>;
    constexpr int per_block = D::kBlockElems / 32;
    const int lane          = threadIdx.x % 32;
    const int groups        = gridDim.y;
    const int g             = blockIdx.y;
    const int start         = blockIdx.z * T;
    const int row           = (blockIdx.x * Warps + threadIdx.x / 32) * R;
    const int slices        = p.k / 32;
    const int stride        = int(p.row_bytes);
    const auto* w           = p.first[g] + row * stride;
    float acc[R][T]{};
#pragma unroll 1
    for (int i = lane; i < slices; i += 32) {
        int a[T][8];
        float2 f[T];
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const int s   = (min(start + j, tokens - 1) * groups + g) * slices + i;
            const auto* q = reinterpret_cast<const int4*>(p.qs + s * 32);
            const int4 l = q[0], h = q[1];
            a[j][0] = l.x;
            a[j][1] = l.y;
            a[j][2] = l.z;
            a[j][3] = l.w;
            a[j][4] = h.x;
            a[j][5] = h.y;
            a[j][6] = h.z;
            a[j][7] = h.w;
            f[j]    = __half22float2(p.ds[s]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            Slice sl;
            D::decode(w + r * stride + (i / per_block) * D::kBlockBytes, lane % per_block, nullptr,
                      sl);
#pragma unroll
            for (int j = 0; j < T; ++j) { acc[r][j] += D::dot(sl, a[j], f[j].x, f[j].y); }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = butterfly<32, T>(acc[r], lane);
        const int j   = start + lane / (32 / T);
        if (lane % (32 / T) == 0 && j < tokens) {
            p.out_f32[(j * groups + g) * p.rows + row + r] = v;
        }
    }
}
} // namespace ninfer::ops::gguf::detail::vec

namespace ninfer::ops::gguf {

bool try_grouped_q5(const MoeTable& table, int groups, int tokens, const void* activation,
                    float* output, cudaStream_t stream) {
    using D = detail::vec::Decoder<GGML_TYPE_Q5_K>;
    if (tokens < 2 || tokens > 8 || groups <= 0 || groups > 65535 || table.k <= 0 ||
        table.k % D::kBlockElems != 0 || table.rows <= 0 || table.experts == nullptr ||
        activation == nullptr || output == nullptr ||
        reinterpret_cast<std::uintptr_t>(activation) % 16 != 0) {
        return false;
    }
    const auto schedule = device_route_schedule(kGroupedQ5Key, tokens);
    if (schedule != "four" && schedule != "eight") { return false; }
    // Use the smaller block at four columns to distribute its row tiles more finely.
    const int warps = schedule == "four" ? 1 : detail::kVecWarps;
    // Only complete row tiles and packed rows. Bound the kernel's signed 32-bit offsets.
    const int pairs  = groups * tokens;
    const int stride = table.k / D::kBlockElems * D::kBlockBytes;
    if (table.row_bytes != stride || table.rows % (warps * detail::vec::kMoeRows) != 0 ||
        std::int64_t(table.rows) * stride > INT_MAX || std::int64_t(pairs) * table.k > INT_MAX ||
        std::int64_t(pairs) * table.rows > INT_MAX) {
        return false;
    }
    detail::MoeVecArgs p{};
    p.first     = reinterpret_cast<const std::uint8_t* const*>(table.experts);
    p.k         = table.k;
    p.rows      = table.rows;
    p.row_bytes = stride;
    p.qs        = static_cast<const std::int8_t*>(activation);
    p.ds        = reinterpret_cast<const half2*>(p.qs + detail::vec_scales_offset(table.k, pairs));
    p.out_f32   = output;
    const auto launch = [&]<int T, int W>() {
        const dim3 grid(table.rows / (detail::vec::kMoeRows * W), groups, (tokens + T - 1) / T);
        pdl::launch_arch(grid, W * 32, 0, stream, detail::vec::grouped_q5<T, W>, p, tokens);
    };
    if (schedule == "four") {
        launch.template operator()<4, 1>();
    } else {
        launch.template operator()<8, detail::kVecWarps>();
    }
    detail::check(cudaGetLastError(), "grouped Q5_K vector product");
    return true;
}

} // namespace ninfer::ops::gguf
