// ninfer::ops - the residency map of a streamed sparse-attention layer (contract in
// include/ninfer/ops/kv_stream.h). One CTA of 1,024 threads resolves a call: it looks up every
// block the queries read, claims the missing ones, picks their slots with a clock sweep and
// re-points the table; a second launch of a fixed grid copies the claimed and rewritten blocks
// from the host copy into their slots. Both read the call's position from a device word and the
// number of copies from the map, so a captured graph replays them at any position.
#include "ninfer/ops/kv_stream.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/paged_kv_storage.h"
#include "ops/common/device_route.h"
#include "ops/kv_cache/seal_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kResolveThreads = 1024;
constexpr int kTopBlocks      = 512;
constexpr int kHostPage       = kPagedKVPageSize;
constexpr int kBlocksPerPage  = kHostPage / kKvStreamPageTokens; // 16
// Blocks one call writes: positions first .. first + 15 span at most five blocks.
constexpr int kWrittenBlocks = kKvStreamMaxTokens / kKvStreamPageTokens + 1;
constexpr int kCopyThreads   = 256;
constexpr int kCopyBlocks    = 64;

// control words: [0] epoch, [1] hand, [2] copies of the last call, [3] overflow, then u64 calls,
// lookups and copies.
constexpr int kControlWords = 16;

static_assert(kHostPage % kKvStreamPageTokens == 0);

// One plane of the storage: its row bytes (one position, one head) and its host and pool bases.
struct Plane {
    const unsigned char* host = nullptr;
    unsigned char* pool       = nullptr;
    int words                 = 0; // 8-byte words of one block's rows of one head
    int row_bytes             = 0;
};

struct Planes {
    Plane plane[4];
    int count = 0;
    int heads = 0;
    // Seal host blocks are self-contained 16-token records while the pool holds ordinary BF16
    // rows: the copy decodes a block and undoes the D256 rotation on the way in, so the
    // sparse-attention kernel reads the pool through its normal BF16 path.
    int seal_bits = 0;
};

// Block-wide exclusive prefix sum of one int per thread; `total` is the sum over the block.
__device__ int block_scan(int value, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = value;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, offset);
        if (lane >= offset) x += y;
    }
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int t = warp_sums[lane];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, offset);
            if (lane >= offset) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total            = warp_sums[31];
    const int before = x - value + (warp > 0 ? warp_sums[warp - 1] : 0);
    __syncthreads();
    return before;
}

__device__ __forceinline__ unsigned long long* counters(const KvStreamMap& m) {
    return reinterpret_cast<unsigned long long*>(m.control + 4);
}

__global__ void __launch_bounds__(kResolveThreads)
    resolve_kernel(KvStreamMap m, const int* __restrict__ first_word,
                   const int* __restrict__ selected, const int* __restrict__ counts, int tokens) {
    __shared__ int s_misses, s_lookups, s_refreshes, s_cut;
    __shared__ int warp_sums[32];
    __shared__ int read_written[kWrittenBlocks];
    __shared__ int refresh_block[kWrittenBlocks], refresh_slot[kWrittenBlocks];
    const int first = *first_word;
    const int low   = first / kKvStreamPageTokens;
    const int high  = (first + tokens - 1) / kKvStreamPageTokens; // inclusive
    const int epoch = m.control[0] + 1;
    if (threadIdx.x == 0) {
        s_misses    = 0;
        s_lookups   = 0;
        s_refreshes = 0;
    }
    if (threadIdx.x < kWrittenBlocks) read_written[threadIdx.x] = 0;
    __syncthreads();

    // 1. Every block a query reads: a resident one takes this call's stamp and its reference
    //    bit, a missing one is claimed exactly once (-1 -> -2). The blocks this call wrote wait
    //    for step 2. A query's own incomplete block is always among them.
    int lookups = 0;
    for (int q = 0; q < tokens; ++q) {
        const int p      = first + q;
        const int count  = counts[q];
        const bool tail  = (p + 1) % kKvStreamPageTokens != 0;
        const int* list  = selected + static_cast<long long>(q) * kTopBlocks;
        const int blocks = count + (tail ? 1 : 0);
        for (int i = threadIdx.x; i < blocks; i += kResolveThreads) {
            const int b = i < count ? list[i] : p / kKvStreamPageTokens;
            if (b >= low && b <= high) {
                read_written[b - low] = 1;
                continue;
            }
            ++lookups;
            const int slot = m.table[b];
            if (slot >= 0) {
                m.slot_stamp[slot] = epoch;
                m.slot_ref[slot]   = 1;
            } else if (slot == -1 && atomicCAS(&m.table[b], -1, -2) == -1) {
                m.copy_block[atomicAdd(&s_misses, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // 2. The blocks this call wrote: one the call reads is copied again (into its slot when it
    //    has one), one it does not read leaves the pool, so no slot keeps bytes the host copy
    //    has replaced.
    if (threadIdx.x <= high - low) {
        const int b    = low + threadIdx.x;
        const int slot = m.table[b];
        if (read_written[threadIdx.x] != 0) {
            atomicAdd(&s_lookups, 1);
            if (slot >= 0) {
                m.slot_stamp[slot] = epoch;
                m.slot_ref[slot]   = 1;
                const int r        = atomicAdd(&s_refreshes, 1);
                refresh_block[r]   = b;
                refresh_slot[r]    = slot;
            } else {
                m.table[b]                            = -2;
                m.copy_block[atomicAdd(&s_misses, 1)] = b;
            }
        } else if (slot >= 0) {
            m.table[b]         = -1;
            m.slot_block[slot] = -1;
        }
    }
    __syncthreads();

    // 3. One slot per missing block: a clock sweep from the hand, a window of at most one slot
    //    per thread (a pool smaller than the CTA must not show a slot to two threads). A slot this
    //    call uses (stamped with this epoch) is never taken; a referenced one loses its bit as the
    //    hand passes and is taken on the next pass.
    const int need = s_misses, n = m.slots;
    const int window = n < kResolveThreads ? n : kResolveThreads;
    const bool sweeps = static_cast<int>(threadIdx.x) < window;
    int hand = m.control[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += window) {
        const int j      = static_cast<int>((static_cast<long long>(hand) + threadIdx.x) % n);
        const bool mine  = sweeps && m.slot_stamp[j] == epoch;
        const bool taken = sweeps && !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total        = 0;
        const int rank   = block_scan(taken ? 1 : 0, warp_sums, total);
        const int want   = need - got;
        if (threadIdx.x == 0) s_cut = window;
        __syncthreads();
        // The hand stops just past the last slot taken.
        if (taken && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (taken && rank < want) {
            m.copy_slot[got + rank] = j;
            m.slot_stamp[j]         = epoch; // a sweep that wraps around must not take it twice
        } else if (sweeps && static_cast<int>(threadIdx.x) < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = static_cast<int>((static_cast<long long>(hand) + cut) % n);
        __syncthreads();
    }

    // 4. Re-point the table; the rewritten blocks join the copies in their own slots.
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += kResolveThreads) {
        const int b = m.copy_block[k];
        if (k >= placed) {
            m.table[b] = -1; // overflow: a pool below kv_stream_minimum_slots
            continue;
        }
        const int slot = m.copy_slot[k];
        const int old  = m.slot_block[slot];
        if (old >= 0) m.table[old] = -1;
        m.slot_block[slot] = b;
        m.slot_ref[slot]   = 1;
        m.table[b]         = slot;
    }
    if (threadIdx.x < s_refreshes) {
        m.copy_block[placed + threadIdx.x] = refresh_block[threadIdx.x];
        m.copy_slot[placed + threadIdx.x]  = refresh_slot[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const int copies = placed + s_refreshes;
        m.control[0]     = epoch;
        m.control[1]     = hand;
        m.control[2]     = copies;
        if (placed < need) m.control[3] = 1;
        unsigned long long* c = counters(m);
        c[0] += 1ull;
        c[1] += static_cast<unsigned long long>(s_lookups);
        c[2] += static_cast<unsigned long long>(copies);
    }
}

// Copy k of the last resolve: block b's rows of every head and plane, from its host page into
// its slot, in 8-byte words.
__global__ void __launch_bounds__(kCopyThreads) copy_kernel(KvStreamMap m, Planes planes) {
    const int copies = m.control[2];
    int per_block    = 0;
    for (int a = 0; a < planes.count; ++a) per_block += planes.plane[a].words * planes.heads;
    for (int k = blockIdx.x; k < copies; k += gridDim.x) {
        const long long b    = m.copy_block[k];
        const long long slot = m.copy_slot[k];
        const long long page = b / kBlocksPerPage;
        const int within     = static_cast<int>(b % kBlocksPerPage) * kKvStreamPageTokens;
        for (int i = threadIdx.x; i < per_block; i += blockDim.x) {
            int rest = i, a = 0;
            while (rest >= planes.plane[a].words * planes.heads) {
                rest -= planes.plane[a].words * planes.heads;
                ++a;
            }
            const Plane& plane = planes.plane[a];
            const int head     = rest / plane.words;
            const int word     = rest % plane.words;
            const long long source =
                ((page * planes.heads + head) * kHostPage + within) * plane.row_bytes;
            const long long target =
                ((slot * planes.heads + head) * kKvStreamPageTokens) * plane.row_bytes;
            reinterpret_cast<uint2*>(plane.pool + target)[word] =
                reinterpret_cast<const uint2*>(plane.host + source)[word];
        }
    }
}

// SealKV: the host copy holds self-contained 16-token sealed records, but the pool is a plain
// BF16 4-token layout. One warp decodes one of this block's four rows, undoes the D256 rotation
// and writes the four BF16 positions into the slot, so attention reads the same pool as BF16.
template <int Bits>
__global__ void __launch_bounds__(kCopyThreads) seal_copy_kernel(KvStreamMap m, Planes planes) {
    using L = SealBlockLayout<Bits>;
    __shared__ std::uint16_t cb[1024];
    __shared__ __half rows[kCopyThreads / 32][kSealDim];
    __shared__ std::uint8_t code_scratch[kCopyThreads / 32]
                                        [seal_detail::kSealDecodeScratchBytes];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    constexpr int kWarps = kCopyThreads / 32;
    // A decode step copies far fewer blocks than this grid has CTAs; every idle CTA used to fill
    // the 1024-entry codebook before finding no copy to do. Leave before the fill instead.
    const int copies = m.control[2];
    if (static_cast<int>(blockIdx.x) >= copies) { return; }
    seal_detail::fill_codebook_half(cb, static_cast<int>(threadIdx.x), kCopyThreads);
    __syncthreads();
    const int heads  = planes.heads;
    const int tasks  = heads * 2 * kKvStreamPageTokens;
    for (int k = static_cast<int>(blockIdx.x); k < copies; k += gridDim.x) {
        const long long b    = m.copy_block[k];
        const long long slot = m.copy_slot[k];
        const int seal_block = static_cast<int>(b >> 2); // four 4-token blocks per sealed block
        const int row_base   = static_cast<int>(b & 3) * kKvStreamPageTokens;
        for (int task = warp; task < tasks; task += kWarps) {
            const int row   = task % kKvStreamPageTokens;
            const int head  = (task / kKvStreamPageTokens) % heads;
            const int plane = task / (kKvStreamPageTokens * heads);
            const Plane& p  = planes.plane[plane];
            const auto* blk =
                p.host + static_cast<std::size_t>(seal_block * heads + head) * L::kBlockBytes;
            seal_detail::decode_block_row_into_half_smem<Bits>(blk, row_base + row, cb,
                                                               code_scratch[warp], rows[warp],
                                                               lane);
            __syncwarp();
            float values[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                values[j] = __half2float(rows[warp][lane + 32 * j]);
            }
            normalized_hadamard_d256_inplace(values, lane);
            // The pool of a seal layer is Float16 (executor.cpp): the decoded halves are written
            // as they are, the element type attention reads.
            auto* dst = reinterpret_cast<__half*>(
                p.pool + static_cast<std::size_t>(
                             ((slot * heads + head) * kKvStreamPageTokens + row) * kSealDim * 2));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[lane + 32 * j] = __float2half_rn(values[j]);
            }
            __syncwarp();
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    const long long start  = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (long long i = start; i < m.blocks; i += stride) m.table[i] = -1;
    for (long long i = start; i < m.slots; i += stride) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i]   = 0;
    }
    if (start < kControlWords) m.control[start] = 0;
}

__global__ void evict_kernel(KvStreamMap m, int first_block, int end_block) {
    for (int b = first_block + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         b < end_block; b += static_cast<int>(gridDim.x * blockDim.x)) {
        const int slot = m.table[b];
        if (slot >= 0) {
            m.table[b]         = -1;
            m.slot_block[slot] = -1;
        }
    }
}

// Selective staging: the pages one call reads, and their copy from the host copy into a fully
// resident view of the same page geometry (identity block table).
struct StagePlanes {
    const unsigned char* host[4] = {};
    unsigned char* staged[4]    = {};
    int row_bytes[4]            = {};
    int count                   = 0;
    int heads                   = 0;
};

// Marks the page of every block a query reads: its selection, and the positions of its own
// incomplete page. One block per query, so a prompt chunk of thousands of queries keeps a grid
// that depends only on the call's token count.
__global__ void __launch_bounds__(kResolveThreads)
    mark_pages_kernel(const int* __restrict__ first_word, const int* __restrict__ selected,
                      const int* __restrict__ counts, int pages,
                      int* __restrict__ visited) {
    const int q        = static_cast<int>(blockIdx.x);
    const int position = *first_word + q;
    const int count    = counts[q];
    const int tail_begin = (position + 1) / kKvStreamPageTokens * kKvStreamPageTokens;
    const int* list      = selected + static_cast<long long>(q) * kTopBlocks;
    // The selection contains four-position block indices, not absolute positions.
    for (int i = threadIdx.x; i < count; i += kResolveThreads) {
        const int block = list[i];
        if (block < 0) { continue; }
        const int page = block / kBlocksPerPage;
        if (page >= 0 && page < pages) { atomicExch(&visited[page], 1); }
    }
    for (int p = tail_begin + static_cast<int>(threadIdx.x); p <= position; p += kResolveThreads) {
        const int page = p / kHostPage;
        if (page >= 0 && page < pages) { atomicExch(&visited[page], 1); }
    }
}

__global__ void __launch_bounds__(kCopyThreads)
    copy_pages_kernel(StagePlanes planes, int pages, const int* __restrict__ visited) {
    const int page = static_cast<int>(blockIdx.x);
    if (page >= pages || visited[page] == 0) { return; }
    for (int a = 0; a < planes.count; ++a) {
        const std::size_t page_bytes =
            static_cast<std::size_t>(kHostPage) * planes.heads * planes.row_bytes[a];
        const std::size_t base = static_cast<std::size_t>(page) * page_bytes;
        const auto* source     = planes.host[a] + base;
        auto* target           = planes.staged[a] + base;
        for (std::size_t i = static_cast<std::size_t>(threadIdx.x) * 16; i < page_bytes;
             i += static_cast<std::size_t>(blockDim.x) * 16) {
            *reinterpret_cast<uint4*>(target + i) =
                *reinterpret_cast<const uint4*>(source + i);
        }
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("kv_stream: ") + message); }
}

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The planes of a storage that a block's copy moves, checked against the host copy's and the
// pool's tensors. Seal is the mixed case: self-contained host block records are decoded into a
// Float16 pool by seal_copy_kernel, everything else is copied byte for byte.
Planes planes_of(const KvStreamMap& map, const PagedKVLayerView& host,
                 const PagedKVLayerView& pool) {
    const bool seal = host.storage == KvCacheStorage::Seal2 ||
                      host.storage == KvCacheStorage::Seal3 ||
                      host.storage == KvCacheStorage::Seal4;
    require((!seal || pool.storage == KvCacheStorage::Float16) &&
                (seal || host.storage == pool.storage) && host.head_dim == pool.head_dim &&
                host.head_dim == kD256KVCacheHeadDim &&
                host.num_kv_heads == pool.num_kv_heads && host.num_kv_heads > 0,
            "the host copy and the pool must share one geometry");
    const KvCacheStorage pool_storage = seal ? KvCacheStorage::Float16 : pool.storage;
    const PagedKVStorageLayout layout = paged_kv_storage_layout(pool_storage, host.head_dim);
    const std::int32_t pages          = host.k_pages.ne[3];
    require(pages > 0 && static_cast<std::int64_t>(pages) * kBlocksPerPage >= map.blocks,
            "the host copy must hold every block of the map");
    Planes out;
    out.heads     = host.num_kv_heads;
    out.seal_bits = seal ? (host.storage == KvCacheStorage::Seal2   ? 2
                            : host.storage == KvCacheStorage::Seal3 ? 3
                                                                    : 4)
                         : 0;
    if (seal) {
        const PagedKVStorageLayout coded = paged_kv_storage_layout(host.storage, host.head_dim);
        const int block_bytes = out.seal_bits == 2   ? SealBlockLayout<2>::kBlockBytes
                                : out.seal_bits == 3 ? SealBlockLayout<3>::kBlockBytes
                                                     : SealBlockLayout<4>::kBlockBytes;
        require(coded.key.data_leading_extent * kSealBlockTokens >= block_bytes &&
                    coded.value.data_leading_extent * kSealBlockTokens >= block_bytes,
                "the host copy must hold whole sealed blocks");
    }
    const auto plane = [&](const Tensor& h, const Tensor& p, std::int32_t host_leading,
                           DType host_dtype, std::int32_t pool_leading, DType pool_dtype) {
        require(h.data != nullptr && p.data != nullptr && h.dtype == host_dtype &&
                    p.dtype == pool_dtype && h.is_contiguous() && p.is_contiguous() &&
                    h.ne[0] == host_leading && p.ne[0] == pool_leading &&
                    h.ne[1] == kHostPage && p.ne[1] == kKvStreamPageTokens &&
                    h.ne[2] == out.heads && p.ne[2] == out.heads && h.ne[3] == pages &&
                    p.ne[3] == map.slots,
                "a plane does not match the storage, the host copy or the pool");
        const auto row_bytes =
            static_cast<int>(pool_leading * static_cast<std::int32_t>(dtype_size(pool_dtype)));
        require(row_bytes * kKvStreamPageTokens % 8 == 0, "a block's rows must be whole words");
        out.plane[out.count++] = Plane{static_cast<const unsigned char*>(h.data),
                                       static_cast<unsigned char*>(p.data),
                                       row_bytes * kKvStreamPageTokens / 8, row_bytes};
    };
    if (seal) {
        const PagedKVStorageLayout coded = paged_kv_storage_layout(host.storage, host.head_dim);
        plane(host.k_pages, pool.k_pages, coded.key.data_leading_extent, coded.key.data_dtype,
              layout.key.data_leading_extent, layout.key.data_dtype);
        plane(host.v_pages, pool.v_pages, coded.value.data_leading_extent, coded.value.data_dtype,
              layout.value.data_leading_extent, layout.value.data_dtype);
    } else {
        plane(host.k_pages, pool.k_pages, layout.key.data_leading_extent, layout.key.data_dtype,
              layout.key.data_leading_extent, layout.key.data_dtype);
        plane(host.v_pages, pool.v_pages, layout.value.data_leading_extent,
              layout.value.data_dtype, layout.value.data_leading_extent, layout.value.data_dtype);
        if (layout.key.has_scale()) {
            plane(host.k_scale_pages, pool.k_scale_pages, layout.key.scale_leading_extent,
                  layout.key.scale_dtype, layout.key.scale_leading_extent, layout.key.scale_dtype);
        }
        if (layout.value.has_scale()) {
            plane(host.v_scale_pages, pool.v_scale_pages, layout.value.scale_leading_extent,
                  layout.value.scale_dtype, layout.value.scale_leading_extent,
                  layout.value.scale_dtype);
        }
    }
    require(pool.block_table.data == map.table && pool.block_table.dtype == DType::I32 &&
                pool.block_table.ne[0] == map.blocks,
            "the pool's block table must be the map's table");
    return out;
}

} // namespace

std::size_t kv_stream_map_bytes(std::int32_t blocks, std::int32_t slots) {
    require(blocks > 0 && slots > 0, "a map needs blocks and slots");
    const auto words = [](std::int64_t n) { return aligned(std::size_t(n) * 4); };
    return words(blocks) + 3 * words(slots) + 2 * words(std::int64_t(slots) + kWrittenBlocks) +
           words(kControlWords);
}

KvStreamMap kv_stream_map(void* memory, std::int32_t blocks, std::int32_t slots) {
    require(memory != nullptr, "the map needs memory");
    auto* at       = static_cast<unsigned char*>(memory);
    const auto take = [&](std::int64_t n) {
        auto* p = reinterpret_cast<std::int32_t*>(at);
        at += aligned(std::size_t(n) * 4);
        return p;
    };
    KvStreamMap map;
    map.blocks     = blocks;
    map.slots      = slots;
    map.table      = take(blocks);
    map.slot_block = take(slots);
    map.slot_stamp = take(slots);
    map.slot_ref   = take(slots);
    map.copy_block = take(std::int64_t(slots) + kWrittenBlocks);
    map.copy_slot  = take(std::int64_t(slots) + kWrittenBlocks);
    map.control    = take(kControlWords);
    (void)kv_stream_map_bytes(blocks, slots);
    return map;
}

void kv_stream_reset(const KvStreamMap& map, cudaStream_t stream) {
    require(map.table != nullptr && map.blocks > 0 && map.slots > 0, "an empty map");
    const int grid = static_cast<int>(
        std::clamp<std::int64_t>((std::max(map.blocks, map.slots) + 255) / 256, 1, 1024));
    reset_kernel<<<grid, 256, 0, stream>>>(map);
    CUDA_CHECK(cudaGetLastError());
}

void kv_stream_resolve(const KvStreamMap& map, const Tensor& first_position,
                       const Tensor& selected, const Tensor& counts, const PagedKVLayerView& host,
                       const PagedKVLayerView& pool, cudaStream_t stream) {
    require(map.table != nullptr, "an empty map");
    require(selected.dtype == DType::I32 && selected.is_contiguous() && selected.data != nullptr &&
                selected.ne[0] == kTopBlocks && selected.ne[1] > 0,
            "selected must be contiguous I32 [512, tokens]");
    const std::int32_t tokens = selected.ne[1];
    require(tokens <= kKvStreamMaxTokens, "a resolved call has at most 16 queries");
    require(map.slots >= kv_stream_minimum_slots(tokens),
            "the pool cannot hold the blocks of one call");
    require(counts.dtype == DType::I32 && counts.is_contiguous() && counts.data != nullptr &&
                counts.ne[0] == tokens,
            "counts must be contiguous I32 [tokens]");
    require(first_position.dtype == DType::I32 && first_position.data != nullptr,
            "first_position must be a device I32 word");
    const Planes planes = planes_of(map, host, pool);
    resolve_kernel<<<1, kResolveThreads, 0, stream>>>(
        map, static_cast<const int*>(first_position.data), static_cast<const int*>(selected.data),
        static_cast<const int*>(counts.data), tokens);
    CUDA_CHECK(cudaGetLastError());
    // Seal decodes every copy (LUT + window + D256 rotation) instead of moving bytes, so one CTA
    // a copy is the natural shape; the kernel strides when a call has more copies than CTAs. A
    // decode step copies one block (measured with NINFER_KV_STREAM_DIAG), so a 512-CTA grid only
    // launched 511 empty CTAs a call on every layer.
    constexpr int kSealCopyBlocks = 64;
    if (planes.seal_bits == 2) {
        seal_copy_kernel<2><<<kSealCopyBlocks, kCopyThreads, 0, stream>>>(map, planes);
    } else if (planes.seal_bits == 3) {
        seal_copy_kernel<3><<<kSealCopyBlocks, kCopyThreads, 0, stream>>>(map, planes);
    } else if (planes.seal_bits == 4) {
        seal_copy_kernel<4><<<kSealCopyBlocks, kCopyThreads, 0, stream>>>(map, planes);
    } else {
        copy_kernel<<<kCopyBlocks, kCopyThreads, 0, stream>>>(map, planes);
    }
    CUDA_CHECK(cudaGetLastError());

    // Diagnostic only: NINFER_KV_STREAM_DIAG=1 prints the map's counters every 2,000 calls, so a
    // run can show how many blocks each decode step copies (seal decodes each one into BF16).
    static const bool diag = [] {
        const char* value = std::getenv("NINFER_KV_STREAM_DIAG");
        return value != nullptr && *value == '1';
    }();
    if (diag) {
        static int seen = 0;
        if (++seen == 1 || seen % 1000 == 0) {
            const KvStreamCounters c = kv_stream_counters(map, stream);
            std::fprintf(stderr,
                         "[kv_stream-diag] seal_bits=%d calls=%llu lookups=%llu copies=%llu "
                         "copies/call=%.2f overflow=%d\n",
                         planes.seal_bits, static_cast<unsigned long long>(c.calls),
                         static_cast<unsigned long long>(c.lookups),
                         static_cast<unsigned long long>(c.copies),
                         c.calls != 0 ? static_cast<double>(c.copies) / static_cast<double>(c.calls)
                                      : 0.0,
                         c.overflow ? 1 : 0);
        }
    }
}

void kv_stream_evict(const KvStreamMap& map, std::int32_t first_block, std::int32_t end_block,
                     cudaStream_t stream) {
    require(map.table != nullptr, "an empty map");
    first_block = std::max(first_block, 0);
    end_block   = std::min(end_block, map.blocks);
    if (first_block >= end_block) { return; }
    const int grid = std::clamp((end_block - first_block + 255) / 256, 1, 1024);
    evict_kernel<<<grid, 256, 0, stream>>>(map, first_block, end_block);
    CUDA_CHECK(cudaGetLastError());
}

KvStreamCounters kv_stream_counters(const KvStreamMap& map, cudaStream_t stream) {
    require(map.control != nullptr, "an empty map");
    std::array<std::int32_t, kControlWords> control{};
    CUDA_CHECK(cudaMemcpyAsync(control.data(), map.control, sizeof(control),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(ninfer::wait_for_stream(stream));
    const auto u64 = [&](int at) {
        return static_cast<std::uint64_t>(static_cast<std::uint32_t>(control[at])) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(control[at + 1])) << 32;
    };
    return {.calls = u64(4), .lookups = u64(6), .copies = u64(8), .overflow = control[3] != 0};
}

std::size_t kv_stream_visited_bytes(std::int32_t pages) {
    require(pages > 0, "the visited set needs at least one page");
    return aligned(static_cast<std::size_t>(pages) * sizeof(int));
}

bool kv_stream_selective_stage(KvCacheStorage storage, std::int32_t heads,
                               std::uint32_t history, std::int32_t queries) {
    if (queries < 64 || queries > 257) { return false; }
    // Diagnostic force for paired runs. Normal requests follow the device profile.
    static const int forced = [] {
        const char* value = std::getenv("NINFER_KV_SELECTIVE_STAGE");
        if (value && (*value == '0' || *value == '1') && !value[1]) { return *value - '0'; }
        return -1;
    }();
    if (forced >= 0) { return forced == 1; }
    return storage == KvCacheStorage::Int8Group64 && heads == 2 &&
           device_route_schedule("kv_stream/selected/int8/h2",
                                 static_cast<std::int32_t>(history)) == "on";
}

void kv_stream_stage_selected(const Tensor& first_position, const Tensor& selected,
                              const Tensor& counts, const PagedKVLayerView& host,
                              const PagedKVLayerView& staging, void* visited,
                              cudaStream_t stream) {
    require(first_position.dtype == DType::I32 && first_position.data != nullptr &&
                first_position.is_contiguous() && first_position.numel() >= 1,
            "first_position must be a device I32 word");
    require(selected.dtype == DType::I32 && selected.is_contiguous() && selected.data != nullptr &&
                selected.ne[0] == kTopBlocks && selected.ne[1] > 0 && selected.ne[1] <= 1024,
            "selected must be contiguous I32 [512, tokens], 1..1024 tokens");
    require(counts.dtype == DType::I32 && counts.is_contiguous() && counts.data != nullptr &&
                counts.ne[0] == selected.ne[1],
            "counts must be contiguous I32 [tokens]");
    require(visited != nullptr, "the visited set must be a device int array");
    require(host.storage == staging.storage && host.head_dim == staging.head_dim &&
                host.num_kv_heads == staging.num_kv_heads && host.num_kv_heads > 0,
            "the host copy and the staging copy must share one storage and geometry");
    const auto pages_of = [](const PagedKVLayerView& view) {
        return view.k_pages.ne[3];
    };
    const std::int32_t pages = pages_of(host);
    require(pages > 0 && pages_of(staging) == pages,
            "the staging copy must hold the host copy's pages");
    require(host.k_pages.ne[1] == kHostPage && staging.k_pages.ne[1] == kHostPage,
            "selective staging copies 64-position pages");
    const PagedKVStorageLayout layout = paged_kv_storage_layout(host.storage, host.head_dim);
    StagePlanes planes;
    planes.heads = host.num_kv_heads;
    const auto plane = [&](const Tensor& h, const Tensor& s, std::int32_t leading, DType dtype) {
        require(h.data != nullptr && s.data != nullptr && h.dtype == dtype && s.dtype == dtype &&
                    h.is_contiguous() && s.is_contiguous() && h.ne[0] == leading &&
                    s.ne[0] == leading && h.ne[1] == kHostPage && s.ne[1] == kHostPage &&
                    h.ne[2] == planes.heads && s.ne[2] == planes.heads &&
                    h.ne[3] == pages && s.ne[3] == pages,
                "a staging plane does not match the host copy");
        const int row = static_cast<int>(leading * static_cast<std::int32_t>(dtype_size(dtype)));
        require(reinterpret_cast<std::uintptr_t>(h.data) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(s.data) % 16 == 0 &&
                    (static_cast<std::size_t>(row) * kHostPage * planes.heads) % 16 == 0,
                "the staging planes must support aligned 16-byte copies");
        planes.host[planes.count]       = static_cast<const unsigned char*>(h.data);
        planes.staged[planes.count]     = static_cast<unsigned char*>(s.data);
        planes.row_bytes[planes.count]  = row;
        ++planes.count;
    };
    plane(host.k_pages, staging.k_pages, layout.key.data_leading_extent, layout.key.data_dtype);
    plane(host.v_pages, staging.v_pages, layout.value.data_leading_extent,
          layout.value.data_dtype);
    if (layout.key.has_scale()) {
        plane(host.k_scale_pages, staging.k_scale_pages, layout.key.scale_leading_extent,
              layout.key.scale_dtype);
    }
    if (layout.value.has_scale()) {
        plane(host.v_scale_pages, staging.v_scale_pages, layout.value.scale_leading_extent,
              layout.value.scale_dtype);
    }
    const int tokens = static_cast<int>(selected.ne[1]);
    auto* marks = static_cast<int*>(visited);
    CUDA_CHECK(cudaMemsetAsync(marks, 0, static_cast<std::size_t>(pages) * sizeof(int), stream));
    mark_pages_kernel<<<tokens, kResolveThreads, 0, stream>>>(
        static_cast<const int*>(first_position.data),
        static_cast<const int*>(selected.data), static_cast<const int*>(counts.data), pages,
        marks);
    CUDA_CHECK(cudaGetLastError());
    copy_pages_kernel<<<pages, kCopyThreads, 0, stream>>>(planes, pages, marks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
