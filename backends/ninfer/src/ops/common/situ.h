#pragma once

// The activation of Inkling 2's experts, SiTU: a tanh(g / a) sigmoid(g) times b tanh(u / b) of a
// pair's gate and up values (a = mlp_gate_softcap, b = mlp_up_softcap), each first multiplied by
// the expert's scale of the [gate; up] product. The GPU's kernels and the CPU's expert products
// (models/inkling2/cpu_experts.cpp) compute it from correctly rounded operations only, as
// ops/common/silu.h does SiLU, so both give the same bits: e^y and tanh as silu.h's, sigmoid 1 / (1
// + e^-g). Host translation units that include this header build with floating-point contraction
// off.

#include "ops/common/silu.h"

#include <cmath>

#if defined(__CUDACC__)
#    define NINFER_SITU_HD __host__ __device__ __forceinline__
#else
#    define NINFER_SITU_HD inline
#endif

namespace ninfer::ops {

NINFER_SITU_HD float portable_sigmoid(float x) {
    return portable_div(1.0F, silu_detail::add(1.0F, silu_detail::exp(-x)));
}

// SiTU of the gate and up values g and u, after the expert's scale.
NINFER_SITU_HD float situ(float g, float u, float gate_cap, float up_cap) {
    namespace s = silu_detail;
    const float gate =
        s::mul(s::mul(gate_cap, portable_tanh(portable_div(g, gate_cap))), portable_sigmoid(g));
    return s::mul(gate, s::mul(up_cap, portable_tanh(portable_div(u, up_cap))));
}

} // namespace ninfer::ops

#undef NINFER_SITU_HD
