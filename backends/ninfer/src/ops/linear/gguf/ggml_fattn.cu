// llama.cpp's flash_attn_ext_f16 (fattn-mma-f16.cuh) launched without ggml's backend context: the
// host side of launch_fattn and ggml_cuda_flash_attn_ext_mma_f16_case, for Gemma 4's two shapes and
// Flint's.

#include "ggml_fattn.h"
#include "ggml_bridge_internal.cuh"
#include "ggml-cuda/fattn-mma-f16.cuh"
#include "ggml_fattn_pascal.cuh"
// This archive's include path holds only the bridge and ggml (sources.cmake); the tier header
// includes nothing of NInfer's.
#include "../../common/device_tier.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace ninfer::ops::gguf {
namespace {

using detail::check;
using detail::device_facts;

// Shared memory of one flash_attn_ext_f16 tile under configuration `config`, as
// ggml_cuda_flash_attn_ext_mma_f16_case sizes it: `turing_mma` selects ldmatrix swizzling and 16
// columns per warp (Volta takes 32), `cp_async` the configuration's multi-stage K/V ring.
constexpr std::size_t tile_shared_bytes(const fattn_mma_config& config, int D, int ncols1,
                                        int ncols2, bool turing_mma, bool cp_async) {
    const int ncols         = ncols1 * ncols2;
    const int nstages       = cp_async && ncols2 >= 2 ? config.nstages_target : 0;
    const int cols_per_warp = std::min(ncols, turing_mma ? 16 : 32);
    const int nwarps        = config.nthreads / WARP_SIZE;

    const bool swizzled = turing_mma && ggml_cuda_fattn_mma_bank_aligned(config.nbatch_K2) &&
                          ggml_cuda_fattn_mma_bank_aligned(config.nbatch_V2);

    const std::size_t stride_k = ggml_cuda_fattn_mma_get_stride_tile(config.nbatch_K2, swizzled);
    const std::size_t stride_v = ggml_cuda_fattn_mma_get_stride_tile(config.nbatch_V2, swizzled);
    const std::size_t kv_1     = std::size_t(config.nbatch_fa) * std::max(stride_k, stride_v) * 4;
    const std::size_t kv_2     = std::size_t(config.nbatch_fa) * (stride_k + stride_v) * 4;
    const std::size_t q_bytes  = std::size_t(ncols) * (D / 2 + 4) * 4;
    const std::size_t mask     = std::size_t(ncols1) * (config.nbatch_fa / 2 + 4) * 4;
    const std::size_t combine =
        std::size_t(nwarps) * cols_per_warp * (config.nbatch_combine + 4) * 4;
    const std::size_t kv = nstages <= 1 ? kv_1 : kv_2;
    return std::max(combine, config.Q_in_reg ? std::max(q_bytes, kv + mask) : q_bytes + kv + mask);
}

// The configuration table a tier's device code compiles (ggml_cuda_fattn_mma_get_config's device
// form, which selects it by __CUDA_ARCH__) and the instructions it has.
template <DeviceTier Tier>
constexpr fattn_mma_config tier_config(int D, int ncols) {
    if constexpr (Tier == DeviceTier::Volta) {
        return ggml_cuda_fattn_mma_get_config_volta(D, D, ncols);
    } else if constexpr (Tier == DeviceTier::Turing) {
        return ggml_cuda_fattn_mma_get_config_turing(D, D, ncols);
    } else {
        return ggml_cuda_fattn_mma_get_config_ampere(D, D, ncols);
    }
}

template <DeviceTier Tier>
inline constexpr bool kTuringMma = Tier != DeviceTier::Volta;
template <DeviceTier Tier>
inline constexpr bool kCpAsync = Tier == DeviceTier::Ampere || Tier == DeviceTier::Blackwell;
// The tile widths (query rows times query heads per key/value head) flash_attn_ext_f16 has device
// code for on a tier: at least 32 on Volta, at most 32 on Turing.
template <DeviceTier Tier>
inline constexpr int kMinTileColumns = Tier == DeviceTier::Volta ? 32 : 1;
template <DeviceTier Tier>
inline constexpr int kMaxTileColumns = Tier == DeviceTier::Turing ? 32 : 1 << 20;

// The most query rows per tile, up to `widest`, whose tile the tier's device code has and whose
// shared memory fits a block of its shape set: ggml's prompt choices (8 rows at width 128 with
// eight heads a tile, 32 at width 256, 8 at width 512) where they do, and on Turing 4 rows at
// widths 128 and 512 and 16 at width 256 (its kernel has no tile wider than 32 columns). The
// vendored combine barrier (third_party/ggml-quants/README.ninfer.md) keeps the tiles that hold Q
// in shared memory free of the race the upstream kernel had at width 512.
template <int D, int ncols2, DeviceTier Tier>
constexpr int fitting_ncols1(int widest) {
    for (int ncols1 = widest; ncols1 >= 1; ncols1 /= 2) {
        const int ncols = ncols1 * ncols2;
        if (ncols < kMinTileColumns<Tier>) { break; }
        const fattn_mma_config config = tier_config<Tier>(D, ncols);
        if (ncols <= kMaxTileColumns<Tier> && config.nbatch_fa > 0 &&
            tile_shared_bytes(config, D, ncols1, ncols2, kTuringMma<Tier>, kCpAsync<Tier>) <=
                std::size_t(shape_max_shared_bytes_per_block(turing_shapes(Tier)))) {
            return ncols1;
        }
    }
    return 0;
}

// The configurations instantiated per tier: width 128 with eight query heads per key/value head
// (Flint), width 256 with two and width 512 with eight (Gemma 4), each with the most query rows per
// tile that fit (fitting_ncols1).
template <int D, DeviceTier Tier>
struct Shape;

template <DeviceTier Tier>
struct Shape<128, Tier> {
    static constexpr int ncols2 = 8;
    static constexpr int ncols1 = Tier == DeviceTier::Pascal
                                      ? pascal::TileShape<128>::kTileRows
                                      : fitting_ncols1<128, ncols2, Tier>(8);
    static_assert(ncols1 > 0, "no flash-attention tile of this tier fits Flint's width 128");
};

template <DeviceTier Tier>
struct Shape<256, Tier> {
    static constexpr int ncols2 = 2;
    static constexpr int ncols1 = Tier == DeviceTier::Pascal
                                      ? pascal::TileShape<256>::kTileRows
                                      : fitting_ncols1<256, ncols2, Tier>(32);
    static_assert(ncols1 > 0, "no flash-attention tile of this tier fits Gemma 4's width 256");
};

template <DeviceTier Tier>
struct Shape<512, Tier> {
    static constexpr int ncols2 = 8;
    static constexpr int ncols1 = Tier == DeviceTier::Pascal
                                      ? pascal::TileShape<512>::kTileRows
                                      : fitting_ncols1<512, ncols2, Tier>(8);
    static_assert(ncols1 > 0, "no flash-attention tile of this tier fits Gemma 4's width 512");
};

static_assert(Shape<128, DeviceTier::Turing>::ncols1 == 4 &&
              Shape<256, DeviceTier::Turing>::ncols1 == 16 &&
              Shape<512, DeviceTier::Turing>::ncols1 == 4);
static_assert(Shape<128, DeviceTier::Ampere>::ncols1 == 8 &&
              Shape<256, DeviceTier::Ampere>::ncols1 == 32 &&
              Shape<512, DeviceTier::Ampere>::ncols1 == 8);
static_assert(Shape<128, DeviceTier::Blackwell>::ncols1 == 8 &&
              Shape<256, DeviceTier::Blackwell>::ncols1 == 32 &&
              Shape<512, DeviceTier::Blackwell>::ncols1 == 8);

struct Launch {
    fattn_kernel_t kernel = nullptr;
    int threads           = 0;
    std::size_t shared    = 0;
    int nbatch_fa         = 0;
    int blocks_per_sm     = 0;
};

template <int D, DeviceTier Tier>
const Launch& launch_for() {
    constexpr int ncols1 = Shape<D, Tier>::ncols1;
    constexpr int ncols2 = Shape<D, Tier>::ncols2;
    constexpr int ncols  = ncols1 * ncols2;
    static Launch launches[16];
    static std::once_flag once[16];
    int device = 0;
    check(cudaGetDevice(&device), "device");
    std::call_once(once[device & 15], [&] {
        const int cc                  = device_facts().cc;
        const fattn_mma_config config = ggml_cuda_fattn_mma_get_config(D, D, ncols, cc);
        const std::size_t shared      = tile_shared_bytes(
            config, D, ncols1, ncols2, turing_mma_available(cc), cp_async_available(cc));
        const int nthreads  = config.nthreads;
        const int nbatch_fa = config.nbatch_fa;
        Launch& out = launches[device & 15];
        out.kernel  = flash_attn_ext_f16<D, D, ncols1, ncols2, false, false, false>;
        out.threads = nthreads;
        out.shared  = shared;
        out.nbatch_fa = nbatch_fa;
        check(cudaFuncSetAttribute(reinterpret_cast<const void*>(out.kernel),
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(shared)),
              "flash attention shared memory");
        int blocks = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, out.kernel, nthreads, shared),
              "flash attention occupancy");
        out.blocks_per_sm = std::max(blocks, 1);
    });
    return launches[device & 15];
}

struct Grid {
    int blocks     = 0;
    int ntiles_dst = 0;
    int ntiles_x   = 0;
    int ntiles_kv  = 0;
    bool fixup     = false;
};

template <int D, DeviceTier Tier>
Grid grid_for(const Launch& launch, int tokens, int kv_heads, int z_gqa, int slots) {
    constexpr int ncols1 = Shape<D, Tier>::ncols1;
    const auto& facts = device_facts();
    Grid g;
    g.ntiles_x   = (tokens + ncols1 - 1) / ncols1;
    g.ntiles_dst         = g.ntiles_x * z_gqa * kv_heads;
    g.ntiles_kv  = (slots + launch.nbatch_fa - 1) / launch.nbatch_fa;
    const int max_blocks = launch.blocks_per_sm * facts.sm_count;
    const int waves      = (g.ntiles_dst + max_blocks - 1) / max_blocks;
    const int efficiency = 100 * g.ntiles_dst / (max_blocks * waves);
    const bool stream_k  = facts.cc >= GGML_CUDA_CC_ADA_LOVELACE || efficiency < 75;
    g.blocks = g.ntiles_dst;
    if (stream_k) {
        const int raw     = std::min(max_blocks, g.ntiles_kv * g.ntiles_dst);
        const int rounded = (raw / g.ntiles_dst) * g.ntiles_dst;
        const int loss    = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
        g.blocks          = loss <= 5 ? rounded : raw;
    }
    g.fixup = g.ntiles_dst % g.blocks != 0;
    return g;
}

template <int D, DeviceTier Tier>
std::size_t workspace_for(int query_heads, int kv_heads, int max_tokens) {
    (void)query_heads;
    (void)kv_heads;
    (void)max_tokens;
    if constexpr (Tier == DeviceTier::Pascal) {
        return 0;
    } else {
        constexpr int ncols = Shape<D, Tier>::ncols1 * Shape<D, Tier>::ncols2;
        // Stream-k never launches more than a wave of blocks; each keeps its partial rows and their
        // (max, sum) pairs.
        const Launch& launch     = launch_for<D, Tier>();
        const std::size_t blocks = std::size_t(launch.blocks_per_sm) * device_facts().sm_count;
        return blocks * ncols * (2 + D / 2) * sizeof(float2) + 256;
    }
}

template <int D, DeviceTier Tier>
void run(const FlashAttentionArgs& a, void* workspace, std::size_t workspace_bytes,
         cudaStream_t stream) {
    const int history = a.window ? std::min(a.first_position, a.window - 1) : a.first_position;
    if (history > a.slots - a.tokens) {
        throw std::invalid_argument("gguf flash attention: KV span exceeds the cache");
    }
    const unsigned first = (a.first_position - history) % a.slots;
    const unsigned count = history + a.tokens;
    const ggml_cuda_fattn_kv_span span{first, count, first + count > unsigned(a.slots)
                                                        ? first + count - a.slots : 0U};
    if constexpr (Tier == DeviceTier::Pascal) {
        (void)workspace;
        (void)workspace_bytes;
        pascal::launch_flash_attention<D>(a, span, stream);
        return;
    } else {
    constexpr int ncols1 = Shape<D, Tier>::ncols1;
    constexpr int ncols2 = Shape<D, Tier>::ncols2;
    constexpr int ncols  = ncols1 * ncols2;
    if (a.query_heads % (a.kv_heads * ncols2) != 0) {
        throw std::invalid_argument("gguf flash attention: unsupported grouping for this width");
    }
    // Query heads per key/value head come in groups of ncols2, one tile column each.
    const int z_gqa      = a.query_heads / (a.kv_heads * ncols2);
    const Launch& launch = launch_for<D, Tier>();
    const Grid g         = grid_for<D, Tier>(launch, a.tokens, a.kv_heads, z_gqa, a.slots);
    float2* meta         = nullptr;
    if (g.fixup) {
        const std::size_t need = std::size_t(g.blocks) * ncols * (2 + D / 2) * sizeof(float2);
        if (workspace == nullptr || workspace_bytes < need) {
            throw std::invalid_argument("gguf flash attention: workspace too small");
        }
        meta = static_cast<float2*>(workspace);
    }
    const uint3 ne01 = init_fastdiv_values(a.tokens);
    const std::int32_t nb01 = static_cast<std::int32_t>(a.q_token_stride * sizeof(float));
    const std::int32_t nb02 = static_cast<std::int32_t>(D * sizeof(float));
    const std::int32_t nb03 = static_cast<std::int32_t>(nb01) * a.tokens;
    const std::int32_t nb31 = static_cast<std::int32_t>(a.mask_row_halves * sizeof(half));
    const dim3 block(WARP_SIZE, launch.threads / WARP_SIZE, 1);
    launch.kernel<<<dim3(g.blocks, 1, 1), block, launch.shared, stream>>>(
        reinterpret_cast<const char*>(a.q), static_cast<const char*>(a.k),
        static_cast<const char*>(a.v), static_cast<const char*>(a.mask),
        reinterpret_cast<const char*>(a.sinks), a.windows, a.out,
        meta, a.scale, 0.0f, 1.0f, 1.0f, 1u, 0.0f, D, ne01, a.query_heads, 1, nb01, nb02, nb03, D,
        a.slots, a.kv_heads, 1, static_cast<std::int32_t>(a.row_bytes),
        static_cast<std::int32_t>(a.head_bytes), a.head_bytes * a.kv_heads,
        static_cast<std::int32_t>(a.row_bytes), static_cast<std::int32_t>(a.head_bytes),
        a.head_bytes * a.kv_heads, a.tokens, 1, 1, nb31, nb31 * a.tokens,
        std::int64_t(nb31) * a.tokens, span);
    check(cudaGetLastError(), "flash attention launch");
    if (!g.fixup) { return; }
    const int gqa = a.query_heads / a.kv_heads;
    if (g.blocks % g.ntiles_dst == 0 && g.blocks > g.ntiles_dst) {
        const int per_tile = g.blocks / g.ntiles_dst;
        const uint3 fd0    = init_fastdiv_values(g.ntiles_x * z_gqa * a.kv_heads);
        const uint3 fd1    = init_fastdiv_values(g.ntiles_x * z_gqa);
        const uint3 fd2    = init_fastdiv_values(g.ntiles_x);
        flash_attn_stream_k_fixup_uniform<D, ncols1, ncols2>
            <<<dim3(g.ntiles_dst, ncols1, ncols2), dim3(D, 1, 1), 0, stream>>>(
                a.out, meta, a.tokens, a.query_heads, a.kv_heads, g.blocks, gqa, per_tile, fd0, fd1,
                fd2);
    } else {
        const int total = g.ntiles_kv * g.ntiles_dst;
        const uint3 fd0 = init_fastdiv_values(g.ntiles_kv * g.ntiles_x * z_gqa * a.kv_heads);
        const uint3 fd1 = init_fastdiv_values(g.ntiles_kv * g.ntiles_x * z_gqa);
        const uint3 fd2 = init_fastdiv_values(g.ntiles_kv * g.ntiles_x);
        const uint3 fd3 = init_fastdiv_values(g.ntiles_kv);
        flash_attn_stream_k_fixup_general<D, ncols1, ncols2>
            <<<dim3(g.blocks, ncols1, ncols2), dim3(D, 1, 1), 0, stream>>>(
                a.out, meta, a.tokens, a.query_heads, gqa, total, fd0, fd1, fd2, fd3);
    }
    check(cudaGetLastError(), "flash attention fixup launch");
    }
}


// Block x is tile x of `rows` query rows: warp w marks key block b (b = w, w + warps, ...) live
// when a row of the tile has a slot of it other than -inf, then thread 0 takes the longest
// ring-ordered run of dead blocks and leaves the window that skips it.
__global__ void mask_windows_kernel(const half* __restrict__ mask, std::int64_t row_halves,
                                    int tokens, int rows, int batch, int blocks,
                                    int2* __restrict__ windows) {
    extern __shared__ unsigned char live[];
    const int r0 = int(blockIdx.x) * rows, r1 = min(r0 + rows, tokens);
    const int lane = int(threadIdx.x) % 32, warps = int(blockDim.x) / 32;
    for (int b = int(threadIdx.x) / 32; b < blocks; b += warps) {
        bool seen = false;
        for (int r = r0; r < r1 && !seen; ++r) {
            const half* row = mask + r * row_halves + std::int64_t(b) * batch;
            bool mine = false;
            for (int s = 8 * lane; s < batch; s += 8 * 32) {
                // Eight halves, all -inf (0xFC00) or not.
                const uint4 v = *reinterpret_cast<const uint4*>(row + s);
                mine = mine || (v.x & v.y & v.z & v.w) != 0xFC00FC00u ||
                       (v.x | v.y | v.z | v.w) != 0xFC00FC00u;
            }
            seen = __any_sync(0xFFFFFFFFu, mine);
        }
        if (lane == 0) { live[b] = seen; }
    }
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    int best = 0, best_end = 0, run = 0;
    for (int i = 0; i < 2 * blocks; ++i) {
        run = live[i < blocks ? i : i - blocks] ? 0 : run + 1;
        if (run > best && run <= blocks) {
            best     = run;
            best_end = i + 1;
        }
    }
    // Every block dead (a tile without a visible slot) keeps them all, as without windows.
    windows[blockIdx.x] = best >= blocks ? make_int2(0, blocks)
                                         : make_int2(best_end % blocks, blocks - best);
}

template <int D, DeviceTier Tier>
int key_block_for() {
    if constexpr (Tier == DeviceTier::Pascal) {
        return pascal::kKeyBlock;
    } else {
        return launch_for<D, Tier>().nbatch_fa;
    }
}

template <int D, DeviceTier Tier>
void windows_for(const void* mask, std::int64_t row_halves, int tokens, int slots, int* windows,
                 cudaStream_t stream) {
    const int batch  = key_block_for<D, Tier>();
    const int rows   = Shape<D, Tier>::ncols1;
    const int blocks = slots / batch;
    if (slots % batch != 0 || batch % 8 != 0 || blocks > 48 * 1024) {
        throw std::invalid_argument("gguf flash attention windows: unsupported slot count");
    }
    mask_windows_kernel<<<(tokens + rows - 1) / rows, 256, std::size_t(blocks), stream>>>(
        static_cast<const half*>(mask), row_halves, tokens, rows, batch, blocks,
        reinterpret_cast<int2*>(windows));
    check(cudaGetLastError(), "flash attention windows launch");
}
} // namespace

std::size_t flash_attention_workspace_bytes(int head_dim, int query_heads, int kv_heads,
                                            int max_tokens) {
    switch (head_dim) {
    case 128:
        return with_current_tier([&]<DeviceTier Tier>() {
            return workspace_for<128, Tier>(query_heads, kv_heads, max_tokens);
        });
    case 256:
        return with_current_tier([&]<DeviceTier Tier>() {
            return workspace_for<256, Tier>(query_heads, kv_heads, max_tokens);
        });
    case 512:
        return with_current_tier([&]<DeviceTier Tier>() {
            return workspace_for<512, Tier>(query_heads, kv_heads, max_tokens);
        });
    default: break;
    }
    throw std::invalid_argument("gguf flash attention: head width must be 128, 256 or 512");
}

int flash_attention_tile_rows(int head_dim) {
    switch (head_dim) {
    case 128:
        return with_current_tier([]<DeviceTier Tier>() { return Shape<128, Tier>::ncols1; });
    case 256:
        return with_current_tier([]<DeviceTier Tier>() { return Shape<256, Tier>::ncols1; });
    case 512:
        return with_current_tier([]<DeviceTier Tier>() { return Shape<512, Tier>::ncols1; });
    default:
        break;
    }
    throw std::invalid_argument("gguf flash attention: head width must be 128, 256 or 512");
}

int flash_attention_key_block(int head_dim) {
    switch (head_dim) {
    case 128:
        return with_current_tier([]<DeviceTier Tier>() { return key_block_for<128, Tier>(); });
    case 256:
        return with_current_tier([]<DeviceTier Tier>() { return key_block_for<256, Tier>(); });
    case 512:
        return with_current_tier([]<DeviceTier Tier>() { return key_block_for<512, Tier>(); });
    default:
        break;
    }
    throw std::invalid_argument("gguf flash attention: head width must be 128, 256 or 512");
}

std::size_t flash_attention_window_ints(int head_dim, int tokens) {
    const int rows = flash_attention_tile_rows(head_dim);
    return 2 * std::size_t((tokens + rows - 1) / rows);
}

void flash_attention_windows(int head_dim, const void* mask, std::int64_t mask_row_halves,
                             int tokens, int slots, int* windows, cudaStream_t stream) {
    if (mask == nullptr || windows == nullptr || tokens <= 0 || slots <= 0 ||
        mask_row_halves < slots || mask_row_halves % 8 != 0) {
        throw std::invalid_argument("gguf flash attention windows: invalid arguments");
    }
    switch (head_dim) {
    case 128:
        return with_current_tier([&]<DeviceTier Tier>() {
            windows_for<128, Tier>(mask, mask_row_halves, tokens, slots, windows, stream);
        });
    case 256:
        return with_current_tier([&]<DeviceTier Tier>() {
            windows_for<256, Tier>(mask, mask_row_halves, tokens, slots, windows, stream);
        });
    case 512:
        return with_current_tier([&]<DeviceTier Tier>() {
            windows_for<512, Tier>(mask, mask_row_halves, tokens, slots, windows, stream);
        });
    default: break;
    }
    throw std::invalid_argument("gguf flash attention: head width must be 128, 256 or 512");
}

void flash_attention(const FlashAttentionArgs& args, void* workspace, std::size_t workspace_bytes,
                     cudaStream_t stream) {
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.mask == nullptr ||
        args.out == nullptr || args.tokens <= 0 || args.kv_heads <= 0 || args.slots <= 0 ||
        args.first_position < 0 || args.window < 0 ||
        args.slots % FATTN_KQ_STRIDE != 0 || args.mask_row_halves < args.slots ||
        args.row_bytes % 16 != 0 || args.head_bytes % 16 != 0 ||
        (args.q_token_stride * sizeof(float)) % 16 != 0 || args.mask_row_halves % 8 != 0) {
        throw std::invalid_argument("gguf flash attention: invalid arguments");
    }
    switch (args.head_dim) {
    case 128:
        return with_current_tier(
            [&]<DeviceTier Tier>() { run<128, Tier>(args, workspace, workspace_bytes, stream); });
    case 256:
        return with_current_tier(
            [&]<DeviceTier Tier>() { run<256, Tier>(args, workspace, workspace_bytes, stream); });
    case 512:
        return with_current_tier(
            [&]<DeviceTier Tier>() { run<512, Tier>(args, workspace, workspace_bytes, stream); });
    default: break;
    }
    throw std::invalid_argument("gguf flash attention: head width must be 128, 256 or 512");
}

} // namespace ninfer::ops::gguf
