#pragma once

// mma_s8 (ops/common/mma.cuh) with unsigned codes in A, a header of its own for its few callers.

#include "ops/common/mma.cuh"

namespace ninfer::ops {

// C += A * B for one m16n8k32 fragment, INT32 += UINT8 x INT8, exact.
__device__ __forceinline__ void mma_u8s8(int& c0, int& c1, int& c2, int& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#if defined(NINFER_SM70_DEVICE)
    // a = (a - 128) + 64 + 64, every term a signed byte.
    constexpr unsigned kTop = 0x80808080u, kHalf = 0x40404040u;
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    mma_s8(c0, c1, c2, c3, a0 ^ kTop, a1 ^ kTop, a2 ^ kTop, a3 ^ kTop, b0, b1);
    mma_s8(d0, d1, d2, d3, kHalf, kHalf, kHalf, kHalf, b0, b1);
    c0 += 2 * d0;
    c1 += 2 * d1;
    c2 += 2 * d2;
    c3 += 2 * d3;
#elif defined(NINFER_SM75_DEVICE)
    const auto k16 = [](int& x, int& y, unsigned a, unsigned b) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
                     : "+r"(x), "+r"(y)
                     : "r"(a), "r"(b));
    };
    k16(c0, c1, a0, b0);
    k16(c0, c1, a2, b1);
    k16(c2, c3, a1, b0);
    k16(c2, c3, a3, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

} // namespace ninfer::ops
