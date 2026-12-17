#pragma once

// The relative-position bias of a tile's scores (Call::bias): r . table[d] for a row's 16 features
// r and the row of the table at its distance d from a key (docs/maintainer/sealed-kv.md).

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/softmax_attention/dense/sealed/launch.h"

#include <cuda_fp16.h>

namespace ninfer::ops::sealed {

// A call without one.
struct NoBias {
    static constexpr bool Active = false;
};

// The 16 rows of a tile lie within 16 positions, so the distances from them to a page's keys number
// 79 at most: ten products of the tile's features with eight rows of the table each, which reach
// the lanes that hold the scores through `Cell`s of shared memory.
template <class Cell>
struct RelativeBias {
    static constexpr bool Active     = true;
    static constexpr int Features    = 16;
    static constexpr int Distances   = kPageRows + 16;
    static constexpr int SharedBytes = 16 * Distances * static_cast<int>(sizeof(Cell));

    unsigned features[4]; // the tile's rows as an A fragment, FP16, in a score's log2 unit
    const float* table;
    int extent;
    int nearest;  // the position of the tile's first row, dead or not
    Cell* shared; // SharedBytes

    // row(i) gives the 16 features of the tile's row i, or null for a dead row.
    template <class Row>
    __device__ __forceinline__ void load(const Call& call, int first_position, Cell* cells,
                                         int lane, Row&& row) {
        table   = call.bias.table;
        extent  = call.bias.extent;
        nearest = first_position;
        shared  = cells;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float* from = row((lane >> 2) + 8 * r);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 x =
                    from == nullptr
                        ? make_float2(0.0F, 0.0F)
                        : *reinterpret_cast<const float2*>(from + 2 * (lane & 3) + 8 * h);
                features[2 * h + r] = halves(x.x * kLog2e, x.y * kLog2e);
            }
        }
    }

    __device__ __forceinline__ static unsigned halves(float x, float y) {
        const __half2 pair = __floats2half2_rn(x, y);
        return *reinterpret_cast<const unsigned*>(&pair);
    }

    // Whether a row of the tile may lie within the table's reach of a key of the page: the same on
    // every lane.
    __device__ __forceinline__ bool reaches(int page) const {
        return nearest - (page * kPageRows + kPageRows - 1) < extent;
    }

    // Writes the products of the page's distances. at(position, key) then reads that of a live row
    // and a key of the page it sees.
    __device__ __forceinline__ void multiply(int page, int lane) const {
        const int gid = lane >> 2, tid = lane & 3;
        const int closest = nearest - (page * kPageRows + kPageRows - 1);
#pragma unroll
        for (int n = 0; n < Distances / 8; ++n) {
            const int d = closest + 8 * n + gid;
            float2 low = make_float2(0.0F, 0.0F), high = low;
            if (d >= 0 && d < extent) {
                const float* from = table + d * Features + 2 * tid;
                low               = *reinterpret_cast<const float2*>(from);
                high              = *reinterpret_cast<const float2*>(from + 8);
            }
            float c[4] = {};
            mma_f16(c[0], c[1], c[2], c[3], features[0], features[1], features[2], features[3],
                    halves(low.x, low.y), halves(high.x, high.y));
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                Cell* to = shared + (gid + 8 * r) * Distances + 8 * n + 2 * tid;
                to[0]    = static_cast<Cell>(c[2 * r]);
                to[1]    = static_cast<Cell>(c[2 * r + 1]);
            }
        }
        __syncwarp();
    }

    // The bias of the tile's row `row`, at `position`, for the key at row `key` of the page.
    __device__ __forceinline__ float at(int row, int position, int key) const {
        return static_cast<float>(
            shared[row * Distances + position - nearest + kPageRows - 1 - key]);
    }
};

} // namespace ninfer::ops::sealed
