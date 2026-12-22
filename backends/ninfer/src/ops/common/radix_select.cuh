#pragma once

// Block-wide exact top-k selection over 32-bit order keys (larger key, larger value): the k-th
// largest key by a radix select of up to four passes, eight bits at a time from the top, and an
// ordered compaction that keeps every key above it and the first keys equal to it by index. One
// CTA of Threads threads serves one row; every thread of the CTA calls both functions.
//
// Histogram counts are aggregated per warp (lanes of one digit add once), the digit search is one
// warp's scan of the 256 counts, the passes stop once every key under the prefix is selected, and
// the compaction runs each warp over a contiguous segment of the row: two passes and one barrier,
// where a block-wide scan per Threads keys took two scans and three barriers each. The selection
// and its order are those of the serial forms: the largest digit whose count from the top reaches
// the keys still to place, and ties kept at the lower index.

#include <cuda_runtime.h>

namespace ninfer::ops {

struct RadixSelectStorage {
    int histogram[256];
    int warp_counts[32][2]; // above and equal to the threshold, per warp of up to 1,024 threads
    unsigned prefix;
    int remaining;
    bool whole; // every key under the prefix is selected
};

// The k largest of the keys key_at(i, valid) over i in [0, n) whose `valid` is set, as every key
// above `threshold` and the first `keep_equal` keys equal to it by index (the k-th largest key and
// its ties, or a bound below a fully kept prefix). Requires more than k valid keys.
template <int Threads, typename KeyAt>
__device__ __forceinline__ void radix_select_threshold(KeyAt key_at, int n, int k,
                                                       RadixSelectStorage& s, unsigned& threshold,
                                                       int& keep_equal) {
    static_assert(Threads % 32 == 0 && Threads <= 1024, "whole warps, at most 1,024 threads");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned prefix = 0, mask = 0;
    int remaining   = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += Threads) s.histogram[i] = 0;
        __syncthreads();
        // Warp-uniform trip counts, so every lane takes part in the match.
#pragma unroll 4
        for (int base = warp * 32; base < n; base += Threads) {
            const int i    = base + lane;
            bool valid     = false;
            unsigned key   = 0;
            if (i < n) key = key_at(i, valid);
            valid                = valid && (key & mask) == prefix;
            const unsigned digit = valid ? (key >> shift) & 0xffu : 0x100u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const unsigned peers = __match_any_sync(0xffffffffu, digit);
#else
            unsigned peers = 0xffffffffu;
#pragma unroll
            for (int bit = 0; bit < 9; ++bit) {
                const bool one      = ((digit >> bit) & 1u) != 0;
                const unsigned mask = __ballot_sync(0xffffffffu, one);
                peers &= one ? mask : ~mask;
            }
#endif
            if (valid && lane == __ffs(static_cast<int>(peers)) - 1) {
                atomicAdd(&s.histogram[digit], __popc(peers));
            }
        }
        __syncthreads();
        if (warp == 0) {
            // Lane l holds the digits 255 - 8l down to 248 - 8l.
            int counts[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                counts[j] = s.histogram[255 - 8 * lane - j];
                sum += counts[j];
            }
            int inclusive = sum;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, inclusive, offset);
                if (lane >= offset) inclusive += up;
            }
            const unsigned reached = __ballot_sync(0xffffffffu, inclusive >= remaining);
            const int owner        = reached != 0 ? __ffs(static_cast<int>(reached)) - 1 : 31;
            if (lane == owner) {
                // The lane's last digit closes the search, as digit 0 closed the serial form's,
                // reached or not.
                int above = inclusive - sum, digit = 248 - 8 * lane, count = counts[7];
                bool found = false;
#pragma unroll
                for (int j = 0; j < 7; ++j) {
                    if (found) continue;
                    if (above + counts[j] >= remaining) {
                        found = true;
                        digit = 255 - 8 * lane - j;
                        count = counts[j];
                    } else {
                        above += counts[j];
                    }
                }
                s.prefix    = prefix | (static_cast<unsigned>(digit) << shift);
                s.remaining = remaining - above;
                s.whole     = count == remaining - above;
            }
        }
        __syncthreads();
        prefix    = s.prefix;
        remaining = s.remaining;
        mask |= 0xffu << shift;
        if (s.whole) {
            // Every key under the prefix is kept: the selection is the keys of at least the
            // prefix, which the threshold below it with no equal key kept describes exactly.
            threshold  = prefix == 0 ? 0u : prefix - 1u;
            keep_equal = prefix == 0 ? n : 0;
            return;
        }
    }
    threshold  = prefix;
    keep_equal = remaining;
}

// The selection of radix_select_threshold's result in increasing index order: emit(i, slot) for
// each selected i, slots 0, 1, ... in that order. Returns how many it selected. A threshold of 0
// with no valid key equal to it takes every valid key.
template <int Threads, typename KeyAt, typename Emit>
__device__ __forceinline__ int radix_select_compact(KeyAt key_at, int n, unsigned threshold,
                                                    int keep_equal, RadixSelectStorage& s,
                                                    Emit emit) {
    constexpr int kWarps = Threads / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned lower = (1u << lane) - 1u;
    const int segment    = ((n + kWarps - 1) / kWarps + 31) & ~31;
    const int lo         = min(warp * segment, n);
    const int hi         = min(lo + segment, n);
    __syncthreads(); // the storage's earlier readers are done
    int above = 0, equal = 0;
    for (int base = lo; base < hi; base += 32) {
        const int i  = base + lane;
        bool valid   = false;
        unsigned key = 0;
        if (i < hi) key = key_at(i, valid);
        above += __popc(__ballot_sync(0xffffffffu, valid && key > threshold));
        equal += __popc(__ballot_sync(0xffffffffu, valid && key == threshold));
    }
    if (lane == 0) {
        s.warp_counts[warp][0] = above;
        s.warp_counts[warp][1] = equal;
    }
    __syncthreads();
    // This warp's first slot and equal keys before its segment, and the row's total.
    int slot = 0, equal_seen = 0, equal_all = 0, total = 0;
    for (int w = 0; w < kWarps; ++w) {
        const int a = s.warp_counts[w][0], e = s.warp_counts[w][1];
        const int taken = a + min(max(keep_equal - equal_all, 0), e);
        if (w < warp) {
            slot += taken;
            equal_seen += e;
        }
        equal_all += e;
        total += taken;
    }
    for (int base = lo; base < hi; base += 32) {
        const int i  = base + lane;
        bool valid   = false;
        unsigned key = 0;
        if (i < hi) key = key_at(i, valid);
        const bool same       = valid && key == threshold;
        const unsigned equals = __ballot_sync(0xffffffffu, same);
        const bool kept       = same && equal_seen + __popc(equals & lower) < keep_equal;
        const bool take       = valid && (key > threshold || kept);
        const unsigned takes  = __ballot_sync(0xffffffffu, take);
        if (take) emit(i, slot + __popc(takes & lower));
        slot += __popc(takes);
        equal_seen += __popc(equals);
    }
    return total;
}

} // namespace ninfer::ops
