// ninfer::ops - Qwen3.8-Flash-Next MoE experts over GGUF block banks (contract in
// include/ninfer/ops/moe_experts.h). The router's pairs are grouped by expert on the device; the
// gate/up products then run once per active expert over all of its tokens, the down products add up
// weighted in fixed point, and the shared expert takes the same path as a one-expert bank that every
// token selects. Up to eight tokens run the vector kernel's MoE form (ops/linear/gguf). Wider calls,
// which need device-resident banks, run all three projections through the integer tensor-core matrix
// kernel where the block type has one, and add the routed and the shared expert's down planes in one
// pass; up to kGgufMoeSplitTokens tokens, an expert with at most kGgufMoeVectorPairs pairs keeps the
// vector kernel.
#include "ninfer/expert_limits.h"
#include "ninfer/ops/moe_experts.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/silu.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/gguf/matrix_activation.cuh"
#include "ops/moe_experts/expert_rotation.h"
#include "ops/moe_experts/expert_sum.h"
#include "core/pdl_arch.cuh"
#include "ops/moe_experts/moe_experts_nvfp4_tc.h"
#include "ops/moe_experts/stq_decode.h"
#include "ops/moe_experts/stq_rows.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// The implemented geometries: hidden 2560, experts 640 wide, ten a token (Qwen3.8-Flash-Next),
// or hidden 2048, 512 wide, eight a token (Qwen4-35B-A3B). GgufMoeWeights::hidden selects one.
struct Shape {
    int hidden, width, top;
};
constexpr Shape kFlashNext{2560, 640, 10};
constexpr Shape kMoeA3B{2048, 512, 8};
constexpr int kExperts = 512; // the most a routed bank holds
// The bound of a shared expert run on its own, which Flash-Next's latent layers call.
constexpr int kHidden = kFlashNext.hidden;
constexpr int kWidth  = kFlashNext.width;
// Wider calls take the matrix kernel (up to kGgufMoeSplitTokens, for their experts with more than
// kGgufMoeVectorPairs pairs).
constexpr int kVectorTokens = 8;
static_assert(kGgufMoeVectorPairs >= 0 && kGgufMoeVectorPairs <= kVectorTokens &&
                  kGgufMoeSplitTokens > kVectorTokens,
              "a wide call leaves the vector kernel at most eight pairs of an expert");

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("moe_experts_gguf: ") + message); }
}

bool known(std::int64_t hidden) { return hidden == kFlashNext.hidden || hidden == kMoeA3B.hidden; }

Shape shape_of(std::int64_t hidden, int top = 0) {
    require(known(hidden), "hidden must be 2560 or 2048");
    require(top >= 0 && top <= kMaxExpertsPerToken, "expected 1..16 routes per token");
    Shape g = hidden == kFlashNext.hidden ? kFlashNext : kMoeA3B;
    if (top) { g.top = top; }
    return g;
}

bool shaped(const Tensor& tensor, DType dtype, std::int32_t n0, std::int32_t n1) {
    return tensor.dtype == dtype && tensor.is_contiguous() && tensor.data != nullptr &&
           tensor.ne[0] == n0 && tensor.ne[1] == n1 && tensor.ne[2] == 1 && tensor.ne[3] == 1;
}

// How many of one expert's columns share a pass over its rows, from the average it gets.
int chunk_for(std::int64_t pairs, std::int64_t experts) {
    const std::int64_t average = (pairs + experts - 1) / experts;
    return average >= 6 ? 8 : average >= 3 ? 4 : average >= 2 ? 2 : 1;
}

gguf::MoeTable table(const GgufExpertTable& bank, int rows, int k) {
    require(bank.experts != nullptr && bank.row_bytes > 0, "an expert table is empty");
    return gguf::MoeTable{bank.experts, bank.row_bytes, rows, k, bank.aligned16, bank.a4};
}

bool fusable(const GgufExpertTable& gate, const GgufExpertTable& up) {
    return gate.format == up.format && gate.row_bytes == up.row_bytes;
}

// out = silu(gate) * up, rounded to BF16, over [pairs][rows] planes: the vector kernels' SiLU
// (ops/common/silu.h), so every path computes the same middle.
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              __nv_bfloat16* __restrict__ out, std::int64_t count,
                              const std::int32_t* ids, const float* scales, int rows) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    if (scales != nullptr) {
        const int e = ids[i / rows];
        out[i]      = e < 0 ? __float2bfloat16(0.0F)
                            : __float2bfloat16(portable_silu(gate[i] * scales[3 * e]) *
                                               (up[i] * scales[3 * e + 1]));
    } else {
        out[i] = __float2bfloat16(portable_silu(gate[i]) * up[i]);
    }
}

// swiglu_kernel's middles of pair p, values i0 .. i0 + 3, for quantize_moe_glu_activation.
struct SwigluMiddle {
    const float* __restrict__ gate;
    const float* __restrict__ up;
    const std::int32_t* __restrict__ ids;
    const float* __restrict__ scales;
    int rows;

    __device__ __forceinline__ float4 operator()(int p, int i0) const {
        const std::int64_t at = std::int64_t(p) * rows + i0;
        const float4 g        = *reinterpret_cast<const float4*>(gate + at);
        const float4 u        = *reinterpret_cast<const float4*>(up + at);
        const auto bf16       = [](float v) { return __bfloat162float(__float2bfloat16(v)); };
        if (scales != nullptr) {
            const int e = ids[p];
            if (e < 0) { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
            const float sg = scales[3 * e], su = scales[3 * e + 1];
            const auto one = [&](float a, float b) {
                return bf16(portable_silu(a * sg) * (b * su));
            };
            return make_float4(one(g.x, u.x), one(g.y, u.y), one(g.z, u.z), one(g.w, u.w));
        }
        const auto one = [&](float a, float b) { return bf16(portable_silu(a) * b); };
        return make_float4(one(g.x, u.x), one(g.y, u.y), one(g.z, u.z), one(g.w, u.w));
    }
};

// Where a bank's down products go. `fixed` alone: weighted into that sum. `plane`: they stay there,
// [tokens][rows] of a one-expert bank, without their weights. `out`: weighted, with those of a
// `shared` plane when given, they make the call's whole sum there.
struct BankSum {
    unsigned long long* fixed   = nullptr;
    float* plane                = nullptr;
    const float* shared         = nullptr;
    const float* shared_weights = nullptr;
    void* out                   = nullptr;
    detail::SumTo to            = detail::SumTo::Values;
};

// y[t][r] = the 2^-32 fixed-point sum plus the external products of token t's pairs (each rounded
// per pair as the kernels round theirs). One thread per (token, row).
__global__ void decode_store_kernel(const unsigned long long* __restrict__ fixed,
                                    const float* __restrict__ products,
                                    const std::int32_t* __restrict__ pairs,
                                    const std::int32_t* __restrict__ count,
                                    const float* __restrict__ weights, int tokens, int hidden,
                                    int top, float* __restrict__ y) {
    ninfer::pdl::arch_release_wait();
    fixed                = ninfer::pdl::arch_coherent(fixed);
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::int64_t(tokens) * hidden) { return; }
    unsigned long long sum = fixed[i];
    if (products != nullptr) {
        const int t = int(i / hidden), r = int(i % hidden);
        const int n = *count;
        for (int j = 0; j < n; ++j) {
            const int pair = pairs[j];
            if (pair / top != t) { continue; }
            sum += static_cast<unsigned long long>(
                fixed_product(products[std::int64_t(j) * hidden + r], weights[pair]));
        }
    }
    y[i] = static_cast<float>(static_cast<double>(static_cast<long long>(sum)) *
                              (1.0 / 4294967296.0));
}

__global__ void store_fixed_kernel(const unsigned long long* __restrict__ fixed,
                                   float* __restrict__ y, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    y[i] = static_cast<float>(static_cast<double>(static_cast<long long>(fixed[i])) *
                              (1.0 / 4294967296.0));
}

// out[p] = ids[p] when it lies in [begin, end), else -1: the pairs of one device's experts.
__global__ void keep_range_kernel(const std::int32_t* __restrict__ ids, std::int32_t count,
                                  std::int32_t begin, std::int32_t end,
                                  std::int32_t* __restrict__ out) {
    const std::int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const std::int32_t id = ids[i];
    out[i]                = id >= begin && id < end ? id : -1;
}

constexpr int kMaxParts = 8;

struct PartSet {
    const unsigned long long* part[kMaxParts];
    int count;
};

// y[i] = the parts' fixed-point sum, stored as store_fixed_kernel stores one sum.
__global__ void combine_fixed_kernel(PartSet parts, float* __restrict__ y, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    unsigned long long sum = 0;
    for (int p = 0; p < parts.count; ++p) { sum += parts.part[p][i]; }
    y[i] =
        static_cast<float>(static_cast<double>(static_cast<long long>(sum)) * (1.0 / 4294967296.0));
}

// fixed[pair's token][r] += weights[pair] * values[i][r] for the listed pairs, rounded per pair
// as the vector products round theirs. Block row y takes listed pairs y, y + gridDim.y, ...
__global__ void add_products_kernel(const float* __restrict__ values,
                                    const std::int32_t* __restrict__ pairs,
                                    const std::int32_t* __restrict__ count, int per_token,
                                    int hidden, const float* __restrict__ weights,
                                    unsigned long long* __restrict__ fixed) {
    const int n = *count;
    for (int i = blockIdx.y; i < n; i += gridDim.y) {
        const int pair = pairs[i];
        for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < hidden;
             r += gridDim.x * blockDim.x) {
            atomicAdd(fixed + std::int64_t(pair / per_token) * hidden + r,
                      static_cast<unsigned long long>(
                          fixed_product(values[std::int64_t(i) * hidden + r], weights[pair])));
        }
    }
}

struct Plan {
    std::int32_t tokens = 0;
    std::int32_t pairs  = 0;
};

// Whether a call of `tokens` routing `pairs` rows over `experts` runs a table's gate or up
// (`gate_up`) or down products on the matrix kernel (those of its experts with more than
// kGgufMoeVectorPairs pairs, up to kGgufMoeSplitTokens tokens): past the vector kernel's widths
// where the type has a matrix kernel, IQ1_M's only with `iq1m_matrix` and once the call routes
// enough rows to each expert (gguf::iq1m_moe_matrix_pays). Every input is the whole call's, the
// same in each of its stages.
bool matrix_capable(std::int32_t tokens, std::int32_t pairs, std::int32_t experts,
                    bool iq1m_matrix, bool gate_up, const GgufExpertTable& table, int rows,
                    int k) {
    const auto type = detail::gguf_type(table.format);
    return tokens > kVectorTokens &&
           (type != gguf::GgmlType::IQ1_M ||
            (iq1m_matrix && gguf::iq1m_moe_matrix_pays(gate_up, pairs, experts))) &&
           gguf::moe_matrix_supported(type, rows, k, true, table.a4);
}

// The vector kernel's gate and up products of `routing`'s active experts into `middle_p`.
void vector_gate_up(const gguf::MoeRouting& routing, int active, int per_token,
                    const void* activation, std::int32_t tokens, const GgufExpertTable& gate,
                    const GgufExpertTable& up, const gguf::MoeTable& gate_table,
                    const gguf::MoeTable& up_table, float* gate_p, __nv_bfloat16* middle_p,
                    int chunk, cudaStream_t stream) {
    if (fusable(gate, up)) {
        gguf::moe_vector_swiglu(detail::gguf_type(gate.format), gate_table, up_table, routing,
                                active, per_token, per_token, activation, tokens, middle_p, chunk,
                                stream);
        return;
    }
    gguf::moe_vector_swiglu_pair(detail::gguf_type(gate.format), detail::gguf_type(up.format),
                                 gate_table, up_table, routing, active, per_token, per_token,
                                 activation, tokens, gate_p, middle_p, chunk, stream);
}

// One bank's pass: the middle of every pair, then its weighted down product into `fixed`. The
// experts are `width` wide: the geometry's, or a device's run of the shared expert. A projection that is
// matrix_capable runs on the matrix kernel (`split.matrix`), in a call of up to
// kGgufMoeSplitTokens tokens only for experts with more than kGgufMoeVectorPairs pairs, the others
// then taking the vector products (`split.vector`); the middle is one plane by pair for both.
void run_bank(const Tensor& routing_ids, std::int32_t pairs, std::int32_t experts, int per_token,
              const float* pair_weights, const __nv_bfloat16* m, const void* activation,
              std::int32_t tokens, const GgufExpertTable& gate, const GgufExpertTable& up,
              const GgufExpertTable& down, int hidden, int width, bool device_resident,
              bool iq1m_matrix, WorkspaceArena& workspace, const BankSum& sum, cudaStream_t stream,
              const float* scales = nullptr, const float* middle_signs = nullptr,
              int rotation_block = 128) {
    require(tokens <= kVectorTokens || device_resident,
            "a call of more than eight tokens needs device-resident banks");
    auto scope = workspace.scope();
    const auto* ids_p = static_cast<const std::int32_t*>(routing_ids.data);
    const auto matrix = [&](const GgufExpertTable& t, bool gate_up, int rows, int k) {
        return matrix_capable(tokens, pairs, experts, iq1m_matrix, gate_up, t, rows, k);
    };
    const bool gate_up_matrix =
        matrix(gate, true, width, hidden) && matrix(up, true, width, hidden);
    const bool down_matrix = matrix(down, false, hidden, width);
    // A call whose matrix projections leave its few-pair experts to the vector products.
    const bool divided = (gate_up_matrix || down_matrix) && tokens <= kGgufMoeSplitTokens;
    gguf::MoeSplitRouting split;
    if (divided) {
        Tensor routing_bytes = workspace.alloc(
            DType::U8,
            {static_cast<std::int32_t>(gguf::moe_split_routing_bytes(experts, pairs))});
        split = gguf::moe_sort_routes_split(static_cast<const std::int32_t*>(routing_ids.data),
                                            pairs, experts, kGgufMoeVectorPairs,
                                            routing_bytes.data, stream);
    } else {
        Tensor routing_bytes = workspace.alloc(
            DType::U8, {static_cast<std::int32_t>(gguf::moe_routing_bytes(experts, pairs))});
        split.all    = gguf::moe_sort_routes(static_cast<const std::int32_t*>(routing_ids.data),
                                             pairs, experts, routing_bytes.data, stream);
        split.vector = split.all;
        split.matrix = split.all;
    }
    const int active                = std::min(pairs, experts);
    const int chunk                 = divided ? gguf::moe_columns(tokens) : chunk_for(pairs, active);
    const auto down_type            = detail::gguf_type(down.format);
    // An undivided call whose three projections all take the matrix kernel computes the middles
    // into the down product's activation as it quantizes them (gguf::quantize_moe_glu_activation),
    // in the room of the BF16 middle plane it never writes.
    // Rotated middles need the plane.
    const bool straight = gate_up_matrix && down_matrix && !divided && middle_signs == nullptr;
    Tensor middle, middle_x;
    __nv_bfloat16* middle_p = nullptr;
    if (straight) {
        middle_x = workspace.alloc(
            DType::U8,
            {static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(width, pairs))});
    } else {
        middle   = workspace.alloc(DType::BF16, {width, pairs});
        middle_p = static_cast<__nv_bfloat16*>(middle.data);
    }
    const gguf::MoeTable gate_table = table(gate, width, hidden);
    const gguf::MoeTable up_table   = table(up, width, hidden);
    {
        // Released before the down product's input, as moe_experts_gguf_workspace_bytes counts it.
        auto planes       = workspace.scope();
        Tensor gate_plane = workspace.alloc(DType::FP32, {width, pairs});
        auto* gate_p      = static_cast<float*>(gate_plane.data);
        if (gate_up_matrix) {
            // Each projection's pairs gathered in routing order and quantized for its schedule;
            // an expert receives at most one pair per token. In a divided call the matrix kernel
            // writes the rows of the experts with more than kGgufMoeVectorPairs pairs; SiLU runs
            // over every pair, and the vector products then overwrite the other experts' middles.
            const auto gate_type = detail::gguf_type(gate.format),
                       up_type   = detail::gguf_type(up.format);
            const auto activation_bytes =
                static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(hidden, pairs));
            Tensor gate_x = workspace.alloc(DType::U8, {activation_bytes});
            const auto gate_plan = gguf::moe_matrix_activation(gate_type, hidden, gate.a4),
                       up_plan   = gguf::moe_matrix_activation(up_type, hidden, up.a4);
            gguf::quantize_moe_matrix_activation(gate_plan, m, split.all, pairs, per_token,
                                                 gate_x.data, stream);
            Tensor up_x = gate_x;
            if (up_plan.layout != gate_plan.layout || up_plan.fp4 != gate_plan.fp4) {
                up_x = workspace.alloc(DType::U8, {activation_bytes});
                gguf::quantize_moe_matrix_activation(up_plan, m, split.all, pairs, per_token,
                                                     up_x.data, stream);
            }
            Tensor up_plane = workspace.alloc(DType::FP32, {width, pairs});
            gguf::moe_matrix_product(gate_type, gate_table, split.matrix, active, pairs, true,
                                     gate_x.data, gate_p, stream);
            gguf::moe_matrix_product(up_type, up_table, split.matrix, active, pairs, true,
                                     up_x.data, static_cast<float*>(up_plane.data), stream);
            if (divided && scales != nullptr) {
                gguf::moe_vector_product(gate_type, gate_table, split.vector, active, per_token,
                                         per_token, activation, tokens,
                                         gguf::MoeOutput{.f32 = gate_p}, chunk, stream);
                gguf::moe_vector_product(up_type, up_table, split.vector, active, per_token,
                                         per_token, activation, tokens,
                                         gguf::MoeOutput{.f32 = static_cast<float*>(up_plane.data)},
                                         chunk, stream);
            }
            if (straight) {
                gguf::quantize_moe_glu_activation(
                    gguf::moe_matrix_activation(down_type, width, down.a4), split.all, pairs,
                    SwigluMiddle{gate_p, static_cast<const float*>(up_plane.data), ids_p, scales,
                                 width},
                    middle_x.data, stream);
            } else {
                const std::int64_t count = std::int64_t(width) * pairs;
                swiglu_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
                    gate_p, static_cast<const float*>(up_plane.data), middle_p, count, ids_p,
                    scales, width);
                CUDA_CHECK(cudaGetLastError());
            }
            if (divided && scales == nullptr) {
                vector_gate_up(split.vector, active, per_token, activation, tokens, gate, up,
                               gate_table, up_table, gate_p, middle_p, chunk, stream);
            }
        } else if (scales != nullptr) {
            Tensor up_plane = workspace.alloc(DType::FP32, {width, pairs});
            gguf::moe_vector_product(detail::gguf_type(gate.format), gate_table, split.all, active,
                                     per_token, per_token, activation, tokens,
                                     gguf::MoeOutput{.f32 = gate_p}, chunk, stream);
            gguf::moe_vector_product(detail::gguf_type(up.format), up_table, split.all, active,
                                     per_token, per_token, activation, tokens,
                                     gguf::MoeOutput{.f32 = static_cast<float*>(up_plane.data)},
                                     chunk, stream);
            const std::int64_t count = std::int64_t(width) * pairs;
            swiglu_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
                gate_p, static_cast<const float*>(up_plane.data), middle_p, count, ids_p, scales,
                width);
            CUDA_CHECK(cudaGetLastError());
        } else {
            vector_gate_up(split.all, active, per_token, activation, tokens, gate, up, gate_table,
                           up_table, gate_p, middle_p, chunk, stream);
        }
    }
    if (middle_signs != nullptr) {
        detail::rotate_columns(middle_p, middle_signs, rotation_block, width, pairs, middle_p,
                               stream);
    }
    const gguf::MoeTable down_table = table(down, hidden, width);
    // The vector kernel's down products of `routing`'s experts into `out`.
    const auto down_vector = [&](const gguf::MoeRouting& routing, const gguf::MoeOutput& out) {
        Tensor middle_q = workspace.alloc(
            DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(width, pairs))});
        gguf::quantize_vector_activation(middle_p, width, pairs, nullptr, middle_q.data, stream);
        gguf::moe_vector_product(down_type, down_table, routing, active, 1, per_token,
                                 middle_q.data, pairs, out, chunk, stream);
    };
    if (!down_matrix && scales == nullptr && sum.fixed != nullptr) {
        down_vector(split.all, gguf::MoeOutput{.weighted = sum.fixed, .weights = pair_weights});
        return;
    }
    // The middle in routing order, its values padded to whole 256-value steps. In a divided call
    // the vector products write their experts' rows beside the matrix kernel's, and one pass adds
    // every pair's weighted row into the fixed-point sum, rounded as the vector products round it.
    if (down_matrix && !straight) {
        middle_x = workspace.alloc(
            DType::U8,
            {static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(width, pairs))});
        gguf::quantize_moe_matrix_activation(gguf::moe_matrix_activation(down_type, width, down.a4),
                                             middle_p, split.all, pairs, 1, middle_x.data, stream);
    }
    float* down_p = sum.plane;
    if (down_p == nullptr) {
        down_p = static_cast<float*>(workspace.alloc(DType::FP32, {hidden, pairs}).data);
    }
    if (down_matrix) {
        gguf::moe_matrix_product(down_type, down_table, split.matrix, active, pairs, true,
                                 middle_x.data, down_p, stream);
    }
    if (!down_matrix || divided) {
        down_vector(down_matrix ? split.vector : split.all, gguf::MoeOutput{.f32 = down_p});
    }
    if (sum.plane != nullptr) { return; }
    const bool whole = sum.out != nullptr;
    detail::launch_expert_sum({.products       = down_p,
                               .weights        = pair_weights,
                               .ids            = ids_p,
                               .scales         = scales,
                               .per_token      = per_token,
                               .rows           = hidden,
                               .tokens         = tokens,
                               .shared         = sum.shared,
                               .shared_weights = sum.shared_weights,
                               .out            = whole ? sum.out : sum.fixed,
                               .to = whole ? sum.to : detail::SumTo::AddFixed},
                              stream);
}

// The signs of the shared expert's middle: the routed experts' when the caller rotated m for all of
// them (GgufMoeWeights::middle_signs), else none.
const float* shared_middle_signs(const GgufMoeWeights& banks) {
    return banks.input_signs == nullptr ? banks.middle_signs : nullptr;
}

// The routing of a one-expert bank every token selects, laid out as moe_sort_routes lays it out
// (bounds [2], sorted [tokens], active [1], active count): no sort needed.
__global__ void shared_routing_kernel(std::int32_t* __restrict__ base, int tokens) {
    std::int32_t* bounds = base;
    std::int32_t* sorted = bounds + 2;
    std::int32_t* active = sorted + tokens;
    if (threadIdx.x == 0) {
        bounds[0] = 0;
        bounds[1] = tokens;
        active[0] = 0;
        active[1] = 1;
    }
    if (int(threadIdx.x) < tokens) { sorted[threadIdx.x] = int(threadIdx.x); }
}

// run_bank's vector path for the shared expert of up to eight tokens, weighted into `fixed`.
// Its allocations stay in the caller's scope: the work may still run on a side stream after the
// call returns.
void run_shared_vector(const float* shared_weights, const void* activation, std::int32_t tokens,
                       const GgufMoeWeights& banks, WorkspaceArena& workspace,
                       unsigned long long* fixed, cudaStream_t stream) {
    const int width      = banks.shared_width;
    Tensor routing_bytes = workspace.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::moe_routing_bytes(1, tokens))});
    auto* base = static_cast<std::int32_t*>(routing_bytes.data);
    shared_routing_kernel<<<1, 32, 0, stream>>>(base, tokens);
    CUDA_CHECK(cudaGetLastError());
    const gguf::MoeRouting routing{base, base + 2, base + 2 + tokens, base + 3 + tokens};
    const int chunk                 = chunk_for(tokens, 1);
    Tensor middle                   = workspace.alloc(DType::BF16, {width, tokens});
    auto* middle_p                  = static_cast<__nv_bfloat16*>(middle.data);
    const gguf::MoeTable gate_table = table(banks.shared_gate, width, banks.hidden);
    const gguf::MoeTable up_table   = table(banks.shared_up, width, banks.hidden);
    if (fusable(banks.shared_gate, banks.shared_up)) {
        gguf::moe_vector_swiglu(detail::gguf_type(banks.shared_gate.format), gate_table, up_table,
                                routing, 1, 1, 1, activation, tokens, middle_p, chunk, stream);
    } else {
        Tensor gate_plane = workspace.alloc(DType::FP32, {width, tokens});
        auto* gate_p      = static_cast<float*>(gate_plane.data);
        gguf::moe_vector_product(detail::gguf_type(banks.shared_gate.format), gate_table, routing,
                                 1, 1, 1, activation, tokens, gguf::MoeOutput{.f32 = gate_p}, chunk,
                                 stream);
        gguf::moe_vector_product(detail::gguf_type(banks.shared_up.format), up_table, routing, 1, 1,
                                 1, activation, tokens,
                                 gguf::MoeOutput{.bf16 = middle_p, .gate = gate_p}, chunk, stream);
    }
    if (const float* signs = shared_middle_signs(banks)) {
        detail::rotate_columns(middle_p, signs, banks.rotation_block, width, tokens, middle_p,
                               stream);
    }
    Tensor middle_q = workspace.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(width, tokens))});
    gguf::quantize_vector_activation(middle_p, width, tokens, nullptr, middle_q.data, stream);
    gguf::moe_vector_product(
        detail::gguf_type(banks.shared_down.format), table(banks.shared_down, banks.hidden, width),
        routing, 1, 1, 1, middle_q.data, tokens,
        gguf::MoeOutput{.weighted = fixed, .weights = shared_weights}, chunk, stream);
}

} // namespace

std::size_t moe_experts_gguf_workspace_bytes(std::int32_t hidden, std::int32_t experts,
                                             std::int32_t tokens, bool scaled, std::int32_t top,
                                             bool rotated) {
    require(tokens > 0 && experts > 0, "tokens and experts must be positive");
    const Shape g            = shape_of(hidden, top);
    const std::int32_t pairs = tokens * g.top;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.hidden, tokens))});
    if (rotated) {
        // The routed experts' rotated input and its activation, beside the shared expert's.
        (void)layout.alloc(DType::BF16, {g.hidden, tokens});
        (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                          gguf::vector_activation_bytes(g.hidden, tokens))});
    }
    (void)layout.alloc(DType::I64, {g.hidden, tokens});
    (void)layout.alloc(DType::I32, {tokens});
    // The larger of the two banks' passes, which run one after the other in the same scope: the
    // routing (with its split in a wide call) and the middle, then gate and up (the vector path's
    // gate plane, or the matrix path's activations and planes, released before the down product),
    // then the matrix path's down input and output plane, and the vector path's down input (both
    // in a divided call).
    const bool wide = tokens > kVectorTokens;
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                      wide && tokens <= kGgufMoeSplitTokens
                                          ? gguf::moe_split_routing_bytes(experts, pairs)
                                          : gguf::moe_routing_bytes(experts, pairs))});
    (void)layout.alloc(DType::BF16, {g.width, pairs});
    {
        auto planes = layout.scope();
        (void)layout.alloc(DType::FP32, {g.width, pairs});
        if (scaled && !wide) { (void)layout.alloc(DType::FP32, {g.width, pairs}); }
        if (wide) {
            const auto activation_bytes =
                static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(g.hidden, pairs));
            (void)layout.alloc(DType::U8, {activation_bytes});
            (void)layout.alloc(DType::U8, {activation_bytes});
            (void)layout.alloc(DType::FP32, {g.width, pairs});
        }
    }
    if (wide) {
        (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                          gguf::moe_matrix_activation_bytes(g.width, pairs))});
        (void)layout.alloc(DType::FP32, {g.hidden, pairs});
    } else if (scaled) {
        (void)layout.alloc(DType::FP32, {g.hidden, pairs});
    }
    if (!wide || tokens <= kGgufMoeSplitTokens) {
        (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                          gguf::vector_activation_bytes(g.width, pairs))});
    }
    // A pass of up to kGgufMoeSplitTokens tokens may run through the wide form.
    const std::size_t wide_form = tokens > kVectorTokens && top <= kFlashNext.top
                                      ? moe_experts_gguf_wide_workspace_bytes(
                                            hidden, std::min(tokens, kGgufMoeWideTokens), top)
                                      : 0;
    return std::max({layout.peak_bytes(1), wide_form,
                     moe_experts_gguf_decode_workspace_bytes(hidden, tokens, top, rotated)});
}

namespace {
void require_shared_width(const GgufMoeWeights& banks) {
    const Shape g = shape_of(banks.hidden, banks.top);
    require(banks.shared_width > 0 && banks.shared_width <= g.width && banks.shared_width % 32 == 0,
            "the shared expert's width must be a multiple of 32 up to the experts' width");
}

// The call's geometry (banks.hidden), with m, ids and weights in it.
Shape check_stage_inputs(const Tensor& m, const Tensor& ids, const Tensor& weights,
                         const GgufMoeWeights& banks) {
    const Shape g             = shape_of(banks.hidden, banks.top);
    const std::int32_t tokens = m.ne[1];
    require(tokens > 0 && shaped(m, DType::BF16, g.hidden, tokens),
            "m must be BF16 [hidden, tokens]");
    require(shaped(ids, DType::I32, g.top, tokens), "ids must be I32 [top-k, tokens]");
    require(shaped(weights, DType::FP32, g.top, tokens), "weights must be FP32 [top-k, tokens]");
    require((banks.input_signs == nullptr || banks.middle_signs != nullptr) &&
                (banks.middle_signs == nullptr || banks.expert_scales == nullptr),
            "rotated experts need their middle's signs and take no multipliers");
    return g;
}

// What the routed experts read: m, or its rotation in the caller's workspace scope.
const __nv_bfloat16* routed_input(const Tensor& m, const float* signs, std::int32_t block,
                                  WorkspaceArena& workspace, cudaStream_t stream) {
    const auto* in = static_cast<const __nv_bfloat16*>(m.data);
    if (signs == nullptr) { return in; }
    auto* const out =
        static_cast<__nv_bfloat16*>(workspace.alloc(DType::BF16, {m.ne[0], m.ne[1]}).data);
    detail::rotate_columns(in, signs, block, m.ne[0], m.ne[1], out, stream);
    return out;
}

void* vector_activation(const __nv_bfloat16* x, int hidden, std::int32_t tokens,
                        WorkspaceArena& workspace, cudaStream_t stream) {
    void* const out = workspace
                          .alloc(DType::U8, {static_cast<std::int32_t>(
                                                gguf::vector_activation_bytes(hidden, tokens))})
                          .data;
    gguf::quantize_vector_activation(x, hidden, tokens, nullptr, out, stream);
    return out;
}
} // namespace

namespace {
// run_bank of the shared expert, which every token selects.
void run_shared_bank(const Tensor& shared, const __nv_bfloat16* m, const void* activation,
                     std::int32_t tokens, const GgufMoeWeights& banks, WorkspaceArena& workspace,
                     const BankSum& sum, cudaStream_t stream) {
    require(shared.dtype == DType::FP32 && shared.is_contiguous() && shared.numel() == tokens,
            "shared must be FP32 [tokens]");
    require_shared_width(banks);
    auto scope = workspace.scope();
    Tensor ids = workspace.alloc(DType::I32, {tokens});
    CUDA_CHECK(cudaMemsetAsync(ids.data, 0, ids.bytes(), stream));
    run_bank(ids, tokens, 1, 1, static_cast<const float*>(shared.data), m, activation, tokens,
             banks.shared_gate, banks.shared_up, banks.shared_down, banks.hidden,
             banks.shared_width, banks.device_resident, banks.iq1m_matrix, workspace, sum, stream,
             nullptr, shared_middle_signs(banks), banks.rotation_block);
}

// STQ experts run in slices of this many tokens: from about 64 pairs an expert on, more of them
// save nothing.
constexpr std::int32_t kStqTokens = 2048;

// swiglu_kernel over one plane [pairs][2 rows], a pair's gate rows before its up rows. A pair that
// another add runs (`ids` below 0) has no products: its middle is zero.
__global__ void joined_swiglu_kernel(const float* __restrict__ plane,
                                     const std::int32_t* __restrict__ ids, int pairs, int rows,
                                     __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::int64_t(pairs) * rows) { return; }
    const int p = int(i / rows), r = int(i % rows);
    const float* at = plane + std::int64_t(p) * 2 * rows + r;
    out[i] =
        ids[p] < 0 ? __float2bfloat16(0.0F) : __float2bfloat16(portable_silu(at[0]) * at[rows]);
}

// `summed`: a stage that sums in fixed point over several adds; else the one add writes its
// output itself.
GgufMoeStage stq_begin(const Tensor& m, WorkspaceArena& workspace, cudaStream_t stream, int top,
                       const StqMoeWeights& stq, bool summed = true) {
    const std::int32_t tokens = m.ne[1];
    const Shape g             = shape_of(m.ne[0], top);
    require(tokens > 0 && shaped(m, DType::BF16, g.hidden, tokens),
            "m must be BF16 [hidden, tokens]");
    GgufMoeStage stage;
    stage.tokens = tokens;
    stage.hidden = g.hidden;
    stage.top    = g.top;
    stage.routed = m.data;
    void* const space =
        workspace.alloc_bytes(stq_expert_input_bytes(tokens, g.hidden, stq.input)).data;
    const StqExpertInput input = stq_expert_input(static_cast<const __nv_bfloat16*>(m.data), tokens,
                                                  g.hidden, stq.input, space, stream);
    stage.routed_activation    = const_cast<std::int8_t*>(input.codes);
    stage.scales               = input.scales;
    if (!summed) { return stage; }
    Tensor fixed               = workspace.alloc(DType::I64, {g.hidden, tokens});
    CUDA_CHECK(cudaMemsetAsync(fixed.data, 0, fixed.bytes(), stream));
    stage.fixed = static_cast<unsigned long long*>(fixed.data);
    return stage;
}

// The pairs' weighted sum into `out` [tokens][hidden] as `to` says.
void stq_add(const GgufMoeStage& stage, const Tensor& ids, const Tensor& weights,
             const GgufMoeWeights& banks, WorkspaceArena& workspace, void* out, detail::SumTo to,
             cudaStream_t stream) {
    const StqMoeWeights& stq = *banks.stq;
    const Shape g            = shape_of(banks.hidden, banks.top);
    require(stage.scales != nullptr && banks.gate.experts != nullptr &&
                banks.down.experts != nullptr && stq.gate_up != nullptr && stq.down != nullptr &&
                stq.gate_up_norms != nullptr && stq.down_norms != nullptr &&
                banks.expert_scales == nullptr && banks.middle_signs == nullptr,
            "STQ experts need the widths, norms and input of their own");
    const StqExpertBank gate_up{banks.gate.experts, stq.gate_up_norms, stq.gate_up, true},
        down{banks.down.experts, stq.down_norms, stq.down, true};
    for (std::int32_t first = 0; first < stage.tokens; first += kStqTokens) {
        auto scope                = workspace.scope();
        const std::int32_t tokens = std::min(kStqTokens, stage.tokens - first);
        const std::int32_t pairs = tokens * g.top, active = std::min(pairs, banks.experts);
        const auto* own = static_cast<const std::int32_t*>(ids.data) + std::int64_t(first) * g.top;
        const auto routing = gguf::moe_sort_routes(
            own, pairs, banks.experts,
            workspace.alloc_bytes(gguf::moe_routing_bytes(banks.experts, pairs)).data, stream);
        Tensor middle = workspace.alloc(DType::BF16, {g.width, pairs});
        {
            auto planes = workspace.scope();
            const StqExpertInput input{static_cast<const std::int8_t*>(stage.routed_activation) +
                                           std::int64_t(first) * g.hidden,
                                       stage.scales + first};
            auto* const plane =
                static_cast<float*>(workspace.alloc(DType::FP32, {2 * g.width, pairs}).data);
            stq_expert_rows(gate_up, 2 * g.width, g.hidden, stq.input, routing, active, pairs,
                            input, g.top, plane, StqRowsOut::Fp32, stream);
            joined_swiglu_kernel<<<static_cast<unsigned>((std::int64_t(pairs) * g.width + 255) /
                                                         256),
                                   256, 0, stream>>>(plane, own, pairs, g.width,
                                                     static_cast<__nv_bfloat16*>(middle.data));
            CUDA_CHECK(cudaGetLastError());
        }
        const StqExpertInput input = stq_expert_input(
            static_cast<const __nv_bfloat16*>(middle.data), pairs, g.width, stq.middle,
            workspace.alloc_bytes(stq_expert_input_bytes(pairs, g.width, stq.middle)).data, stream);
        auto* const rows =
            static_cast<float*>(workspace.alloc(DType::FP32, {g.hidden, pairs}).data);
        stq_expert_rows(down, g.hidden, g.width, stq.middle, routing, active, pairs, input, 1, rows,
                        StqRowsOut::Fp32, stream);
        const std::size_t value =
            to == detail::SumTo::Values ? sizeof(float) : sizeof(std::int64_t);
        detail::launch_expert_sum(
            {.products  = rows,
             .weights   = static_cast<const float*>(weights.data) + std::int64_t(first) * g.top,
             .ids       = own,
             .per_token = g.top,
             .rows      = g.hidden,
             .tokens    = tokens,
             .out =
                 static_cast<std::byte*>(out) + std::size_t(first) * std::size_t(g.hidden) * value,
             .to = to},
            stream);
    }
}

// A wide call whose routed down products take the matrix kernel, in one sum over the routed and the
// shared expert's down planes: `out` receives FP32 values or the fixed-point sum. The shared
// expert's plane is the smaller, so it runs first and waits. False, with nothing queued, for every
// other call.
bool run_joined(const Tensor& m, const Tensor& ids, const Tensor& weights, const Tensor* shared,
                const GgufMoeWeights& banks, WorkspaceArena& workspace, void* out, detail::SumTo to,
                cudaStream_t stream) {
    const Shape g = check_stage_inputs(m, ids, weights, banks);
    if (banks.stq != nullptr) {
        require(shared == nullptr, "the caller adds an STQ model's shared expert");
        const GgufMoeStage stage = stq_begin(m, workspace, stream, g.top, *banks.stq, false);
        stq_add(stage, ids, weights, banks, workspace, out, to, stream);
        return true;
    }
    const std::int32_t tokens = m.ne[1], pairs = tokens * g.top;
    const auto matrix = [&](const GgufExpertTable& t, std::int32_t n, std::int32_t experts,
                            bool gate_up, int rows, int k) {
        return matrix_capable(tokens, n, experts, banks.iq1m_matrix, gate_up, t, rows, k);
    };
    if (!matrix(banks.down, pairs, banks.experts, false, g.hidden, g.width)) { return false; }
    require(banks.experts >= g.top && banks.experts <= kExperts, "experts must be in [top-k, 512]");
    // Only the vector kernel reads the tokens' own activations.
    const int width          = banks.shared_width;
    const bool routed_vector = tokens <= kGgufMoeSplitTokens ||
                               !matrix(banks.gate, pairs, banks.experts, true, g.width, g.hidden) ||
                               !matrix(banks.up, pairs, banks.experts, true, g.width, g.hidden);
    const bool shared_vector =
        shared != nullptr && (tokens <= kGgufMoeSplitTokens ||
                              !matrix(banks.shared_gate, tokens, 1, true, width, g.hidden) ||
                              !matrix(banks.shared_up, tokens, 1, true, width, g.hidden));
    const auto* m_p = static_cast<const __nv_bfloat16*>(m.data);
    const auto* routed_p =
        routed_input(m, banks.input_signs, banks.rotation_block, workspace, stream);
    void* activation = nullptr; // of m
    if (shared_vector || (routed_vector && routed_p == m_p)) {
        activation = vector_activation(m_p, g.hidden, tokens, workspace, stream);
    }
    void* const routed_activation =
        routed_vector && routed_p != m_p
            ? vector_activation(routed_p, g.hidden, tokens, workspace, stream)
            : activation;
    BankSum sum{.out = out, .to = to};
    if (shared != nullptr) {
        auto* const plane =
            static_cast<float*>(workspace.alloc(DType::FP32, {g.hidden, tokens}).data);
        run_shared_bank(*shared, m_p, activation, tokens, banks, workspace, BankSum{.plane = plane},
                        stream);
        sum.shared         = plane;
        sum.shared_weights = static_cast<const float*>(shared->data);
    }
    run_bank(ids, pairs, banks.experts, g.top, static_cast<const float*>(weights.data), routed_p,
             routed_activation, tokens, banks.gate, banks.up, banks.down, g.hidden, g.width,
             banks.device_resident, banks.iq1m_matrix, workspace, sum, stream, banks.expert_scales,
             banks.middle_signs, banks.rotation_block);
    return true;
}
} // namespace


std::size_t moe_experts_stq_workspace_bytes(std::int32_t hidden, std::int32_t experts,
                                            std::int32_t tokens, std::int32_t top,
                                            const StqMoeWeights& stq) {
    require(tokens > 0 && experts > 0, "tokens and experts must be positive");
    const Shape g = shape_of(hidden, top);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(stq_expert_input_bytes(tokens, g.hidden, stq.input));
    (void)layout.alloc(DType::I64, {g.hidden, tokens});
    const std::int32_t pairs = std::min(tokens, kStqTokens) * g.top;
    (void)layout.alloc_bytes(gguf::moe_routing_bytes(experts, pairs));
    (void)layout.alloc(DType::BF16, {g.width, pairs});
    {
        auto planes = layout.scope();
        (void)layout.alloc(DType::FP32, {2 * g.width, pairs});
    }
    (void)layout.alloc_bytes(stq_expert_input_bytes(pairs, g.width, stq.middle));
    (void)layout.alloc(DType::FP32, {g.hidden, pairs});
    return std::max(
        layout.peak_bytes(1),
        detail::stq_decode_state_bytes(g.hidden, g.width, std::min(tokens, kVectorTokens), g.top));
}

GgufMoeStage moe_experts_gguf_begin(const Tensor& m, WorkspaceArena& workspace, cudaStream_t stream,
                                    std::int32_t top, const float* input_signs,
                                    const Tensor* rotated, std::int32_t rotation_block,
                                    const StqMoeWeights* stq) {
    if (stq != nullptr) {
        require(input_signs == nullptr && rotated == nullptr, "STQ experts take no signs");
        return stq_begin(m, workspace, stream, top, *stq);
    }
    const std::int32_t tokens = m.ne[1];
    const Shape g             = shape_of(m.ne[0], top);
    require(tokens > 0 && shaped(m, DType::BF16, g.hidden, tokens),
            "m must be BF16 [hidden, tokens]");
    require(rotated == nullptr ||
                (input_signs != nullptr && shaped(*rotated, DType::BF16, g.hidden, tokens)),
            "rotated must be the rotated experts' BF16 [hidden, tokens]");
    GgufMoeStage stage;
    stage.tokens      = tokens;
    stage.hidden      = g.hidden;
    stage.top         = g.top;
    const auto* m_p         = static_cast<const __nv_bfloat16*>(m.data);
    const auto* routed      = rotated != nullptr
                                  ? static_cast<const __nv_bfloat16*>(rotated->data)
                                  : routed_input(m, input_signs, rotation_block, workspace, stream);
    stage.activation        = vector_activation(m_p, g.hidden, tokens, workspace, stream);
    stage.routed            = routed;
    stage.routed_activation = routed == m_p ? stage.activation
                                            : vector_activation(routed, g.hidden, tokens, workspace, stream);
    Tensor fixed = workspace.alloc(DType::I64, {g.hidden, tokens});
    CUDA_CHECK(cudaMemsetAsync(fixed.data, 0, fixed.bytes(), stream));
    stage.fixed      = static_cast<unsigned long long*>(fixed.data);
    return stage;
}

void moe_experts_gguf_add(const GgufMoeStage& stage, const Tensor& m, const Tensor& ids,
                          const Tensor& weights, const Tensor* shared,
                          const GgufMoeWeights& banks, WorkspaceArena& workspace,
                          cudaStream_t stream) {
    const Shape g = check_stage_inputs(m, ids, weights, banks);
    require(m.ne[1] == stage.tokens && stage.fixed != nullptr && stage.hidden == g.hidden && stage.top == g.top,
            "the stage began with other tokens");
    require((stage.routed != m.data) == (banks.input_signs != nullptr),
            "the stage began with other experts");
    require(banks.experts >= g.top && banks.experts <= kExperts,
            "experts must be in [top-k, 512]");
    if (banks.stq != nullptr) {
        require(shared == nullptr, "the caller adds an STQ model's shared expert");
        return stq_add(stage, ids, weights, banks, workspace, stage.fixed, detail::SumTo::AddFixed,
                       stream);
    }
    const std::int32_t tokens = stage.tokens;
    const auto* m_p           = static_cast<const __nv_bfloat16*>(m.data);
    run_bank(ids, tokens * g.top, banks.experts, g.top, static_cast<const float*>(weights.data),
             static_cast<const __nv_bfloat16*>(stage.routed), stage.routed_activation, tokens,
             banks.gate, banks.up, banks.down, g.hidden, g.width, banks.device_resident,
             banks.iq1m_matrix, workspace, BankSum{.fixed = stage.fixed}, stream,
             banks.expert_scales, banks.middle_signs, banks.rotation_block);
    if (shared != nullptr) {
        run_shared_bank(*shared, m_p, stage.activation, tokens, banks, workspace,
                        BankSum{.fixed = stage.fixed}, stream);
    }
}

void moe_experts_gguf_add_products(const GgufMoeStage& stage, const float* values,
                                   const std::int32_t* pairs, const std::int32_t* count,
                                   std::int32_t max_count, const Tensor& weights,
                                   cudaStream_t stream) {
    require(stage.fixed != nullptr && max_count >= 0 && max_count <= stage.tokens * stage.top,
            "invalid product count");
    if (max_count == 0) { return; }
    add_products_kernel<<<dim3(static_cast<unsigned>((stage.hidden + 511) / 512),
                               static_cast<unsigned>(std::min(max_count, 65535))),
                          512, 0, stream>>>(values, pairs, count, stage.top, stage.hidden,
                                            static_cast<const float*>(weights.data), stage.fixed);
    CUDA_CHECK(cudaGetLastError());
}

void moe_experts_gguf_finish(const GgufMoeStage& stage, Tensor& y, cudaStream_t stream) {
    require(stage.fixed != nullptr && shaped(y, DType::FP32, stage.hidden, stage.tokens),
            "y must be FP32 [hidden, tokens]");
    const std::int64_t count = std::int64_t(stage.hidden) * stage.tokens;
    store_fixed_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        stage.fixed, static_cast<float*>(y.data), count);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
int decode_chunk(std::int32_t tokens) { return tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8; }

const std::uint8_t* const* table_of(const GgufExpertTable& table) {
    return reinterpret_cast<const std::uint8_t* const*>(table.experts);
}
} // namespace

namespace {
bool down_fits(const GgufExpertTable& table, int width) {
    return width % gguf_block_shape(table.format).elements == 0;
}

// The shared expert takes the fused decode kernels too when it is whole, its gate and up share a
// block type and its down rows split into whole blocks; otherwise the generic vector path.
bool shared_decodes(const GgufMoeWeights& banks) {
    if (!known(banks.hidden)) { return false; }
    const Shape g = shape_of(banks.hidden, banks.top);
    return banks.shared_width == g.width && fusable(banks.shared_gate, banks.shared_up) &&
           down_fits(banks.shared_down, g.width);
}

bool shared_q8_shape(const Shape& g, int tokens) {
    return g.hidden == kMoeA3B.hidden && tokens >= 2 && tokens <= kVectorTokens;
}

// The words of a decode call's sum, zeroed by its preparation: the fixed-point sum
// [tokens][hidden], a completion counter, then the up launches' counts of every pair's middle
// groups [pairs][width / 32] (32-bit, two to a word), then the shared expert's groups when prepared.
std::int32_t sum_words(std::int32_t hidden, std::int32_t width, std::int32_t pairs,
                       std::int32_t tokens, bool prepare_shared) {
    const int columns = pairs + (prepare_shared ? tokens : 0);
    return hidden * tokens + 1 + (columns * (width / 32) + 1) / 2;
}

unsigned int* group_counts(unsigned long long* fixed, std::int32_t hidden, std::int32_t tokens) {
    return reinterpret_cast<unsigned int*>(fixed + std::int64_t(hidden) * tokens + 1);
}

// The prepared inputs of a decode call: q8_1 values, (d, sum) and integer sums per 32 values.
std::int32_t prepared_bytes(std::int32_t k, std::int32_t columns) {
    return columns * (k + (k / 32) * std::int32_t(sizeof(half2) + sizeof(int)));
}

// Shared Q8_0 down rows use the codes and scales, with no integer sums.
std::int32_t shared_q8_bytes(int width, int tokens) {
    return tokens * (width + (width / 32) * std::int32_t(sizeof(half2)));
}

struct Prepared {
    std::int8_t* qs;
    half2* ds;
    int* qsum;
};

Prepared prepared_at(void* base, std::int32_t k, std::int32_t columns) {
    auto* qs  = static_cast<std::int8_t*>(base);
    auto* ds  = reinterpret_cast<half2*>(qs + std::size_t(columns) * k);
    auto* sum = reinterpret_cast<int*>(ds + std::size_t(columns) * (k / 32));
    return {qs, ds, sum};
}

// Whether a decode call's routed experts take the tensor-core form (moe_experts_nvfp4_tc.h): NVFP4
// device banks at 16-byte boundaries, the owner's permission and BF16 tensor cores. It reads m as it
// is, so rotated experts keep the integer form.
bool tensor_core(const GgufMoeWeights& banks) {
    const auto whole = [](const GgufExpertTable& table) {
        return table.format == QType::GGUF_NVFP4 && table.aligned16;
    };
    return banks.tensor_core && banks.middle_signs == nullptr && banks.device_resident &&
           whole(banks.gate) && whole(banks.up) && whole(banks.down) && detail::nvfp4_tc_device();
}
} // namespace

bool moe_experts_gguf_decode_supported(const GgufMoeWeights& banks, std::int32_t tokens) {
    if (banks.stq != nullptr) {
        return known(banks.hidden) && banks.expert_scales == nullptr &&
               banks.middle_signs == nullptr &&
               detail::stq_decode_supported(banks, shape_of(banks.hidden, banks.top).width, tokens);
    }
    // The fused kernels apply an expert's multipliers in their NVFP4 instances only; banks of
    // another format with multipliers take the bank pass.
    const bool scales = banks.expert_scales == nullptr || (banks.gate.format == QType::GGUF_NVFP4 &&
                                                           banks.up.format == QType::GGUF_NVFP4 &&
                                                           banks.down.format == QType::GGUF_NVFP4);
    // Rotated middles are quantized in value order.
    const bool order = banks.middle_signs == nullptr ||
                       !gguf::moe_decode_transposed(detail::gguf_type(banks.down.format));
    return known(banks.hidden) && scales && order && tokens > 0 && tokens <= kVectorTokens &&
           fusable(banks.gate, banks.up) && down_fits(banks.down, shape_of(banks.hidden, banks.top).width);
}

bool moe_experts_stq_shared_supported(const GgufMoeWeights& banks) {
    return moe_experts_gguf_decode_supported(banks, 1) && banks.stq != nullptr &&
           detail::stq_decode_shared_supported(banks, shape_of(banks.hidden, banks.top).width);
}

std::size_t moe_experts_gguf_decode_workspace_bytes(std::int32_t hidden, std::int32_t tokens,
                                                   std::int32_t top, bool rotated) {
    const Shape g = shape_of(hidden, top);
    WorkspaceLayoutBuilder layout;
    if (rotated) { (void)layout.alloc(DType::BF16, {g.hidden, tokens}); }
    (void)layout.alloc(DType::BF16, {g.width, tokens * g.top});
    (void)layout.alloc(DType::BF16, {g.width, tokens});
    (void)layout.alloc(DType::I64, {sum_words(g.hidden, g.width, tokens * g.top, tokens,
                                           shared_q8_shape(g, tokens))});
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(gguf::MoeDecodeRecord)) *
                                   tokens * g.top});
    (void)layout.alloc(DType::U8, {prepared_bytes(g.hidden, tokens)});
    (void)layout.alloc(DType::U8, {prepared_bytes(g.width, tokens * g.top)});
    if (shared_q8_shape(g, tokens)) {
        (void)layout.alloc(DType::U8, {shared_q8_bytes(g.width, tokens)});
    }
    // The tensor-core form's inputs take less than the two prepared planes it leaves out.
    // A shared expert on the generic path: its activation, ids and the bank pass's workspace.
    (void)layout.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.hidden, tokens))});
    (void)layout.alloc(DType::I32, {tokens});
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(gguf::moe_routing_bytes(1, tokens))});
    (void)layout.alloc(DType::BF16, {g.width, tokens});
    (void)layout.alloc(DType::FP32, {g.width, tokens});
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.width, tokens))});
    return layout.peak_bytes(1);
}

namespace {
// The shared expert's gate and up of a decode call through the fused decode kernels, its middles
// into the call's state. It reads the call's prepared inputs when its gate reads them in the
// routed gate's form, else quantizes them itself.
void run_shared_up(const Tensor& m, const GgufMoeWeights& banks, const GgufMoeDecode& out,
                   int chunk, cudaStream_t stream) {
    const std::int32_t tokens = out.tokens;
    const Shape g             = shape_of(banks.hidden, banks.top);
    gguf::MoeDecodeUpArgs shared_up;
    if (out.inputs != nullptr && banks.input_signs == nullptr &&
        gguf::moe_decode_transposed(detail::gguf_type(banks.shared_gate.format)) ==
            gguf::moe_decode_transposed(detail::gguf_type(banks.gate.format))) {
        const Prepared inputs = prepared_at(out.inputs, g.hidden, tokens);
        shared_up.qs          = inputs.qs;
        shared_up.ds          = inputs.ds;
        shared_up.qsum        = inputs.qsum;
    }
    shared_up.m         = static_cast<const __nv_bfloat16*>(m.data);
    shared_up.k         = g.hidden;
    shared_up.rows      = g.width;
    shared_up.slots     = tokens;
    shared_up.per_token = 1;
    shared_up.gate      = table_of(banks.shared_gate);
    shared_up.up        = table_of(banks.shared_up);
    shared_up.row_bytes = banks.shared_gate.row_bytes;
    shared_up.middle    = static_cast<__nv_bfloat16*>(out.shared_middle);
    if (out.shared_q8 != nullptr) {
        const Prepared saved = prepared_at(out.shared_q8, g.width, tokens);
        shared_up.middle_qs = saved.qs;
        shared_up.middle_ds = saved.ds;
        shared_up.group_done = group_counts(out.fixed, g.hidden, tokens) + tokens * g.top * (g.width / 32);
    }
    gguf::moe_decode_up(detail::gguf_type(banks.shared_gate.format), shared_up, chunk, stream);
}

// Between the two: the middles in the basis of the down rows, which then quantize them themselves.
void rotate_shared_middle(const GgufMoeWeights& banks, const GgufMoeDecode& out,
                          cudaStream_t stream) {
    if (const float* signs = shared_middle_signs(banks)) {
        auto* const middle = static_cast<__nv_bfloat16*>(out.shared_middle);
        detail::rotate_columns(middle, signs, banks.rotation_block, out.width, out.tokens, middle,
                               stream);
    }
}

// Its down rows reuse the prepared middles when available and weight the result into the sum.
void run_shared_down(const Tensor& shared, const GgufMoeWeights& banks, const GgufMoeDecode& out,
                     int chunk, cudaStream_t stream) {
    const std::int32_t tokens = out.tokens;
    const Shape g             = shape_of(banks.hidden, banks.top);
    gguf::MoeDecodeDownArgs down;
    down.rows      = g.hidden;
    down.k         = g.width;
    down.ids_a     = nullptr;
    down.slots     = tokens;
    down.per_token = 1;
    down.table_a   = table_of(banks.shared_down);
    down.row_bytes = banks.shared_down.row_bytes;
    down.middle    = static_cast<const __nv_bfloat16*>(out.shared_middle);
    down.weights   = static_cast<const float*>(shared.data);
    down.fixed     = out.fixed;
    down.tokens    = tokens;
    if (out.shared_q8 != nullptr) {
        const Prepared saved = prepared_at(out.shared_q8, g.width, tokens);
        down.qs = saved.qs;
        down.ds = saved.ds;
    }
    gguf::moe_decode_down(detail::gguf_type(banks.shared_down.format), down, chunk, stream);
}

// The shared expert of a decode call, weighted into its fixed-point sum: the fused decode kernels
// when its banks allow them, else the generic vector path.
void run_shared(const Tensor& m, const Tensor& shared, const GgufMoeWeights& banks,
                WorkspaceArena& workspace, const GgufMoeDecode& out, int chunk,
                cudaStream_t stream) {
    const std::int32_t tokens = out.tokens;
    if (!shared_decodes(banks)) {
        const int hidden  = banks.hidden;
        Tensor activation = workspace.alloc(
            DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(hidden, tokens))});
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(m.data), hidden, tokens,
                                         nullptr, activation.data, stream);
        run_shared_vector(static_cast<const float*>(shared.data), activation.data, tokens, banks,
                          workspace, out.fixed, stream);
        return;
    }
    run_shared_up(m, banks, out, chunk, stream);
    rotate_shared_middle(banks, out, stream);
    run_shared_down(shared, banks, out, chunk, stream);
}
} // namespace

namespace {

// A decode call's buffers, from the workspace scope the caller keeps open to finish.
GgufMoeDecode decode_buffers(std::int32_t tokens, const Shape& g, const GgufMoeWeights& banks,
                             WorkspaceArena& workspace) {
    GgufMoeDecode out;
    out.tokens = tokens;
    out.hidden = g.hidden;
    out.width  = g.width;
    out.top    = g.top;
    const std::int32_t pairs = tokens * g.top;
    if (banks.input_signs != nullptr) {
        out.routed = workspace.alloc(DType::BF16, {g.hidden, tokens}).data;
    }
    out.middle        = workspace.alloc(DType::BF16, {g.width, pairs}).data;
    out.shared_middle = workspace.alloc(DType::BF16, {g.width, tokens}).data;
    out.tensor_core = tensor_core(banks);
    const bool prepare_shared =
        shared_q8_shape(g, tokens) && !out.tensor_core && banks.shared_width == g.width &&
        shared_middle_signs(banks) == nullptr && banks.shared_gate.format == QType::GGUF_Q8_0 &&
        banks.shared_up.format == QType::GGUF_Q8_0 &&
        banks.shared_down.format == QType::GGUF_Q8_0 &&
        device_route_schedule("gguf_shared_middle/q8_0/2048", tokens) == "prepared";
    const std::int32_t words = sum_words(g.hidden, g.width, pairs, tokens, prepare_shared);
    out.fixed = static_cast<unsigned long long*>(workspace.alloc(DType::I64, {words}).data);
    out.records = workspace.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(gguf::MoeDecodeRecord)) *
                                              pairs}).data;
    if (out.tensor_core) {
        out.permuted = workspace.alloc(DType::BF16, {g.hidden, tokens}).data;
        return out;
    }
    out.inputs  = workspace.alloc(DType::U8, {prepared_bytes(g.hidden, tokens)}).data;
    out.middles = workspace.alloc(DType::U8, {prepared_bytes(g.width, pairs)}).data;
    if (prepare_shared) {
        out.shared_q8 = workspace.alloc(DType::U8, {shared_q8_bytes(g.width, tokens)}).data;
    }
    return out;
}

// The preparation of a call: the tokens' inputs quantized once for all blocks and the sum zeroed,
// with every slot's pairs listed when `ids` is given (else the up blocks scan the ids). The
// tensor-core form reorders the inputs instead, and its up blocks always list the pairs.
void prepare(const Tensor& m, const std::int32_t* ids, const GgufMoeWeights& banks,
             const GgufMoeDecode& out, cudaStream_t stream) {
    const Shape g            = shape_of(banks.hidden, banks.top);
    const std::int32_t pairs = out.tokens * g.top;
    if (out.tensor_core) {
        detail::Nvfp4TcPrepArgs prep;
        prep.m          = static_cast<const __nv_bfloat16*>(m.data);
        prep.k          = g.hidden;
        prep.tokens     = out.tokens;
        prep.permuted   = static_cast<std::uint32_t*>(out.permuted);
        prep.zero       = out.fixed;
        prep.zero_count = sum_words(g.hidden, g.width, pairs, out.tokens, false);
        detail::nvfp4_tc_prep(prep, stream);
        return;
    }
    const Prepared inputs    = prepared_at(out.inputs, g.hidden, out.tokens);
    const auto* routed       = static_cast<const __nv_bfloat16*>(m.data);
    if (out.routed != nullptr) {
        auto* const rotated = static_cast<__nv_bfloat16*>(out.routed);
        detail::rotate_columns(routed, banks.input_signs, banks.rotation_block, g.hidden,
                               out.tokens, rotated, stream);
        routed = rotated;
    }
    gguf::MoeDecodePrepArgs prep;
    prep.m          = routed;
    prep.k          = g.hidden;
    prep.tokens     = out.tokens;
    prep.ids        = ids;
    prep.slots      = ids != nullptr ? pairs : 0;
    prep.per_token  = g.top;
    prep.records    = static_cast<gguf::MoeDecodeRecord*>(out.records);
    prep.qs         = inputs.qs;
    prep.ds         = inputs.ds;
    prep.qsum       = inputs.qsum;
    prep.zero       = out.fixed;
    prep.zero_count = sum_words(g.hidden, g.width, pairs, out.tokens, out.shared_q8 != nullptr);
    gguf::moe_decode_prep(detail::gguf_type(banks.gate.format), prep, stream);
}

// The decode form's begin, with the shared expert when `shared` is given; `opened` is the call's
// state from moe_experts_gguf_decode_open (its buffers, prepared beside the routing).
GgufMoeDecode stq_decode_state(std::int32_t tokens, const Shape& g) {
    GgufMoeDecode out;
    out.tokens = tokens;
    out.hidden = g.hidden;
    out.width  = g.width;
    out.top    = g.top;
    return out;
}

// decode_begin of STQ experts, whose shared expert runs in the routed pairs' launches.
GgufMoeDecode stq_decode_begin(const Tensor& m, const Tensor& ids, const Tensor* shared,
                               const GgufMoeWeights& banks, WorkspaceArena& workspace,
                               cudaStream_t stream, const GgufMoeDecode* opened) {
    require(shared == nullptr || moe_experts_stq_shared_supported(banks),
            "decode form: the caller adds this shared expert");
    GgufMoeDecode out;
    if (opened != nullptr) {
        out = *opened;
        CUDA_CHECK(cudaStreamWaitEvent(stream, opened->prepared, 0));
        out.prepared = nullptr;
    } else {
        out = stq_decode_state(m.ne[1], shape_of(banks.hidden, banks.top));
        detail::stq_decode_open(out, m, banks, workspace, stream);
    }
    out.stq_shared = shared != nullptr ? static_cast<const float*>(shared->data) : nullptr;
    detail::stq_decode_up(out, static_cast<const std::int32_t*>(ids.data), banks, shared != nullptr,
                          false, stream);
    return out;
}

GgufMoeDecode decode_begin(const Tensor& m, const Tensor& ids, const Tensor* shared,
                           const GgufMoeWeights& banks, WorkspaceArena& workspace,
                           cudaStream_t stream, const GgufMoeSide* side,
                           const GgufMoeDecode* opened) {
    const std::int32_t tokens = m.ne[1];
    require(moe_experts_gguf_decode_supported(banks, tokens), "decode form: unsupported banks");
    const Shape g = shape_of(banks.hidden, banks.top);
    require(shaped(m, DType::BF16, g.hidden, tokens), "decode form: m must be BF16 [hidden, 1..8]");
    require(shaped(ids, DType::I32, g.top, tokens), "ids must be I32 [top, tokens]");
    require(shared == nullptr || (shared->dtype == DType::FP32 && shared->numel() == tokens),
            "shared must be FP32 [tokens]");
    require(opened == nullptr || (opened->tokens == tokens && opened->hidden == g.hidden &&
                                  opened->top == g.top && opened->prepared != nullptr),
            "decode form: the opened state must be the call's");
    if (banks.stq != nullptr) {
        return stq_decode_begin(m, ids, shared, banks, workspace, stream, opened);
    }
    if (shared != nullptr) { require_shared_width(banks); }
    require(opened == nullptr || !opened->shared_begun || (shared != nullptr && side != nullptr),
            "decode form: the opened state began the shared expert");
    GgufMoeDecode out =
        opened != nullptr ? *opened : decode_buffers(tokens, g, banks, workspace);
    require(out.tensor_core == tensor_core(banks), "decode form: the opened state's banks differ");
    if (opened == nullptr) { out.read_ahead = side != nullptr && side->read_ahead; }
    const std::int32_t pairs = tokens * g.top;
    const int chunk          = decode_chunk(tokens);
    if (opened != nullptr) {
        // The inputs and the zeroed sum come from the side stream; the up blocks list the pairs.
        CUDA_CHECK(cudaStreamWaitEvent(stream, opened->prepared, 0));
        out.prepared = nullptr;
    } else {
        prepare(m, static_cast<const std::int32_t*>(ids.data), banks, out, stream);
    }
    // The shared expert after the preparation has zeroed the sum, on the side stream when given:
    // it reads only the inputs and adds into the sum, whose integer additions commute.
    const auto run_shared_expert = [&] {
        if (shared == nullptr) { return; }
        cudaStream_t shared_stream = stream;
        if (side != nullptr) {
            CUDA_CHECK(cudaEventRecord(side->fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(side->stream, side->fork, 0));
            shared_stream = side->stream;
            out.join      = side->join;
        }
        if (out.shared_begun) {
            // Open ran its gate and up beside the routing; the down rows take the router's weight.
            run_shared_down(*shared, banks, out, chunk, shared_stream);
        } else {
            run_shared(m, *shared, banks, workspace, out, chunk, shared_stream);
        }
        if (side != nullptr) { CUDA_CHECK(cudaEventRecord(side->join, side->stream)); }
    };
    if (out.tensor_core) {
        run_shared_expert();
        detail::Nvfp4TcUpArgs up;
        up.permuted  = static_cast<const std::uint32_t*>(out.permuted);
        up.k         = g.hidden;
        up.rows      = g.width;
        up.ids       = static_cast<const std::int32_t*>(ids.data);
        up.slots     = pairs;
        up.per_token = g.top;
        up.gate      = table_of(banks.gate);
        up.up        = table_of(banks.up);
        up.row_bytes = banks.gate.row_bytes;
        up.scales    = banks.expert_scales;
        up.middle    = static_cast<__nv_bfloat16*>(out.middle);
        detail::nvfp4_tc_up(up, out.read_ahead, stream);
        return out;
    }
    const Prepared inputs  = prepared_at(out.inputs, g.hidden, tokens);
    const Prepared middles = prepared_at(out.middles, g.width, pairs);
    gguf::MoeDecodeUpArgs up;
    up.m          = static_cast<const __nv_bfloat16*>(out.routed != nullptr ? out.routed : m.data);
    up.k          = g.hidden;
    up.rows       = g.width;
    up.ids        = static_cast<const std::int32_t*>(ids.data);
    up.slots      = pairs;
    up.per_token  = g.top;
    up.gate       = table_of(banks.gate);
    up.up         = table_of(banks.up);
    up.row_bytes  = banks.gate.row_bytes;
    up.middle     = static_cast<__nv_bfloat16*>(out.middle);
    if (opened != nullptr) {
        up.write_records = static_cast<gguf::MoeDecodeRecord*>(out.records);
        up.record_source = 0;
    } else {
        up.records = static_cast<const gguf::MoeDecodeRecord*>(out.records);
    }
    up.qs         = inputs.qs;
    up.ds         = inputs.ds;
    up.qsum       = inputs.qsum;
    if (banks.middle_signs == nullptr) { // rotated middles are quantized after both stages
        up.middle_qs         = middles.qs;
        up.middle_ds         = middles.ds;
        up.middle_qsum       = middles.qsum;
        up.middle_transposed = gguf::moe_decode_transposed(detail::gguf_type(banks.down.format));
        up.group_done        = group_counts(out.fixed, g.hidden, tokens);
    }
    up.scales            = banks.expert_scales;
    run_shared_expert();
    gguf::moe_decode_up(detail::gguf_type(banks.gate.format), up, chunk, stream);
    return out;
}

} // namespace

GgufMoeDecode moe_experts_gguf_decode_open(const Tensor& m, const GgufMoeWeights& banks,
                                           WorkspaceArena& workspace, cudaStream_t stream,
                                           const GgufMoeSide& side, bool shared) {
    const std::int32_t tokens = m.ne[1];
    require(moe_experts_gguf_decode_supported(banks, tokens), "decode form: unsupported banks");
    const Shape g = shape_of(banks.hidden, banks.top);
    require(shaped(m, DType::BF16, g.hidden, tokens), "decode form: m must be BF16 [hidden, 1..8]");
    // The preparation reads only m: it runs on the side stream while the caller routes the call.
    CUDA_CHECK(cudaEventRecord(side.fork, stream));
    CUDA_CHECK(cudaStreamWaitEvent(side.stream, side.fork, 0));
    if (banks.stq != nullptr) {
        GgufMoeDecode out = stq_decode_state(tokens, g);
        detail::stq_decode_open(out, m, banks, workspace, side.stream);
        CUDA_CHECK(cudaEventRecord(side.join, side.stream));
        out.prepared = side.join;
        return out;
    }
    GgufMoeDecode out = decode_buffers(tokens, g, banks, workspace);
    out.read_ahead    = side.read_ahead;
    prepare(m, nullptr, banks, out, side.stream);
    CUDA_CHECK(cudaEventRecord(side.join, side.stream));
    out.prepared = side.join;
    if (shared && out.tensor_core && shared_decodes(banks)) {
        // The tensor-core form's routed products leave the shared expert the longer chain: its
        // gate and up read only m, so they start here, beside the routing.
        require_shared_width(banks);
        run_shared_up(m, banks, out, decode_chunk(tokens), side.stream);
        out.shared_begun = true;
    }
    return out;
}

GgufMoeDecode moe_experts_gguf_decode_begin(const Tensor& m, const Tensor& ids,
                                            const Tensor* shared, const GgufMoeWeights& banks,
                                            WorkspaceArena& workspace, cudaStream_t stream,
                                            const GgufMoeSide* side, const GgufMoeDecode* opened) {
    return decode_begin(m, ids, shared, banks, workspace, stream, side, opened);
}

cudaEvent_t moe_experts_gguf_shared(const Tensor& m, const Tensor& shared,
                                    const GgufMoeWeights& banks, WorkspaceArena& workspace,
                                    unsigned long long* fixed, cudaStream_t stream,
                                    const GgufMoeSide* side, float* plane) {
    const std::int32_t tokens = m.ne[1];
    const Shape g             = shape_of(banks.hidden, banks.top);
    require(tokens > 0 && shaped(m, DType::BF16, g.hidden, tokens),
            "m must be BF16 [hidden, tokens]");
    require(shared.dtype == DType::FP32 && shared.is_contiguous() && shared.numel() == tokens,
            "shared must be FP32 [tokens]");
    require((fixed != nullptr) != (plane != nullptr) && (plane == nullptr || tokens > kVectorTokens),
            "the shared expert needs a sum, or a wide call a plane");
    require_shared_width(banks);
    if (tokens > kVectorTokens) {
        // The bank pass keeps its scope to itself, so it stays on the call's stream.
        Tensor activation = workspace.alloc(
            DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.hidden, tokens))});
        const auto* m_p = static_cast<const __nv_bfloat16*>(m.data);
        gguf::quantize_vector_activation(m_p, g.hidden, tokens, nullptr, activation.data, stream);
        run_shared_bank(shared, m_p, activation.data, tokens, banks, workspace,
                        BankSum{.fixed = fixed, .plane = plane}, stream);
        return nullptr;
    }
    GgufMoeDecode out;
    out.tokens        = tokens;
    out.hidden        = g.hidden;
    out.width         = g.width;
    out.top           = g.top;
    out.fixed         = fixed;
    out.shared_middle = workspace.alloc(DType::BF16, {g.width, tokens}).data;
    cudaStream_t run  = stream;
    if (side != nullptr) {
        CUDA_CHECK(cudaEventRecord(side->fork, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side->stream, side->fork, 0));
        run = side->stream;
    }
    run_shared(m, shared, banks, workspace, out, decode_chunk(tokens), run);
    if (side == nullptr) { return nullptr; }
    CUDA_CHECK(cudaEventRecord(side->join, side->stream));
    return side->join;
}

std::size_t moe_experts_gguf_shared_workspace_bytes(std::int32_t tokens) {
    require(tokens > 0, "tokens must be positive");
    WorkspaceLayoutBuilder layout;
    if (tokens <= kVectorTokens) {
        // The decode kernels' middle, or the vector path's activation, routing, middle, gate plane
        // and down input.
        (void)layout.alloc(DType::BF16, {kWidth, tokens});
        (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                          gguf::vector_activation_bytes(kHidden, tokens))});
        (void)layout.alloc(DType::U8,
                           {static_cast<std::int32_t>(gguf::moe_routing_bytes(1, tokens))});
        (void)layout.alloc(DType::BF16, {kWidth, tokens});
        (void)layout.alloc(DType::FP32, {kWidth, tokens});
        (void)layout.alloc(DType::U8,
                           {static_cast<std::int32_t>(gguf::vector_activation_bytes(kWidth, tokens))});
        return layout.peak_bytes(1);
    }
    // The bank pass of one expert every token selects: its activation and ids, then run_bank's
    // routing, middle, gate and up planes with their activations, and the down input and plane.
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::vector_activation_bytes(kHidden, tokens))});
    (void)layout.alloc(DType::I32, {tokens});
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                      tokens <= kGgufMoeSplitTokens
                                          ? gguf::moe_split_routing_bytes(1, tokens)
                                          : gguf::moe_routing_bytes(1, tokens))});
    (void)layout.alloc(DType::BF16, {kWidth, tokens});
    {
        auto planes = layout.scope();
        const auto activation_bytes =
            static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(kHidden, tokens));
        (void)layout.alloc(DType::FP32, {kWidth, tokens});
        (void)layout.alloc(DType::U8, {activation_bytes});
        (void)layout.alloc(DType::U8, {activation_bytes});
        (void)layout.alloc(DType::FP32, {kWidth, tokens});
    }
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                      gguf::moe_matrix_activation_bytes(kWidth, tokens))});
    (void)layout.alloc(DType::FP32, {kHidden, tokens});
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::vector_activation_bytes(kWidth, tokens))});
    return layout.peak_bytes(1);
}


void moe_experts_gguf_decode_missing(const GgufMoeDecode& state, const Tensor& m,
                                     const Tensor& ids, const GgufMoeWeights& banks,
                                     cudaStream_t stream) {
    require((state.fixed != nullptr || state.stq != nullptr) && state.hidden == banks.hidden &&
                shaped(ids, DType::I32, state.top, state.tokens),
            "decode form: missing ids must be I32 [top, tokens] of the begun call");
    if (state.stq != nullptr) {
        detail::stq_decode_up(state, static_cast<const std::int32_t*>(ids.data), banks, false, true,
                              stream);
        return;
    }
    require(!state.tensor_core, "decode form: the tensor-core form has no second stage");
    const Prepared inputs = prepared_at(state.inputs, state.hidden, state.tokens);
    gguf::MoeDecodeUpArgs up;
    up.m         = static_cast<const __nv_bfloat16*>(state.routed != nullptr ? state.routed : m.data);
    up.k         = state.hidden;
    up.rows      = state.width;
    up.ids       = static_cast<const std::int32_t*>(ids.data);
    up.slots     = state.tokens * state.top;
    up.per_token = state.top;
    up.gate      = table_of(banks.gate);
    up.up        = table_of(banks.up);
    up.row_bytes = banks.gate.row_bytes;
    up.middle    = static_cast<__nv_bfloat16*>(state.middle);
    up.qs        = inputs.qs;
    up.ds        = inputs.ds;
    up.qsum      = inputs.qsum;
    // The second stage lists its slots and quantizes their middles.
    const Prepared middles = prepared_at(state.middles, state.width, state.tokens * state.top);
    if (banks.middle_signs == nullptr) {
        up.middle_qs         = middles.qs;
        up.middle_ds         = middles.ds;
        up.middle_qsum       = middles.qsum;
        up.middle_transposed = gguf::moe_decode_transposed(detail::gguf_type(banks.down.format));
        up.group_done        = group_counts(state.fixed, state.hidden, state.tokens);
    }
    up.write_records     = static_cast<gguf::MoeDecodeRecord*>(state.records);
    up.scales            = banks.expert_scales;
    gguf::moe_decode_up(detail::gguf_type(banks.gate.format), up, decode_chunk(state.tokens), stream);
}

namespace {

// Those of STQ experts, into y or a part's sum.
void stq_decode_down(const GgufMoeDecode& state, const Tensor& ids, const Tensor* missing_ids,
                     const Tensor& weights, const GgufMoeWeights& banks, detail::StqDecodeSum sum,
                     cudaStream_t stream) {
    require(shaped(weights, DType::FP32, state.top, state.tokens),
            "weights must be FP32 [top, tokens]");
    sum.ids     = static_cast<const std::int32_t*>(ids.data);
    sum.weights = static_cast<const float*>(weights.data);
    if (missing_ids != nullptr) {
        sum.missing_ids = static_cast<const std::int32_t*>(missing_ids->data);
    }
    detail::stq_decode_down(state, banks, sum, stream);
}

// The decode form's down rows into the fixed-point sum, joined with the shared expert's stream.
void decode_down(const GgufMoeDecode& state, const Tensor& ids, const Tensor* missing_ids,
                 const Tensor& weights, const GgufMoeWeights& banks,
                 const GgufMoeWeights* missing_banks, cudaStream_t stream) {
    require(state.fixed != nullptr, "the decode form has not begun");
    require(shaped(weights, DType::FP32, state.top, state.tokens), "weights must be FP32 [top, tokens]");
    require((missing_ids == nullptr) == (missing_banks == nullptr), "missing ids need their banks");
    if (state.tensor_core) {
        require(missing_ids == nullptr && tensor_core(banks),
                "decode form: the tensor-core form has no second stage");
        detail::Nvfp4TcDownArgs down;
        down.rows      = state.hidden;
        down.k         = state.width;
        down.ids       = static_cast<const std::int32_t*>(ids.data);
        down.slots     = state.tokens * state.top;
        down.per_token = state.top;
        down.tokens    = state.tokens;
        down.table     = table_of(banks.down);
        down.row_bytes = banks.down.row_bytes;
        down.scales    = banks.expert_scales;
        down.middle    = static_cast<const __nv_bfloat16*>(state.middle);
        down.weights   = static_cast<const float*>(weights.data);
        down.fixed     = state.fixed;
        detail::nvfp4_tc_down(down, state.read_ahead, stream);
        if (state.join != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, state.join, 0)); }
        return;
    }
    // The up launches listed every slot and quantized its pairs' middles, those of rotated experts
    // left to rotate and quantize here.
    const Prepared middles = prepared_at(state.middles, state.width, state.tokens * state.top);
    if (banks.middle_signs != nullptr) {
        const std::int32_t pairs = state.tokens * state.top;
        auto* const middle       = static_cast<__nv_bfloat16*>(state.middle);
        detail::rotate_quantize_columns(middle, banks.middle_signs, banks.rotation_block,
                                        state.width, pairs, middle,
                                        {middles.qs, middles.ds, middles.qsum}, stream);
    }
    gguf::MoeDecodeDownArgs down;
    down.rows      = state.hidden;
    down.k         = state.width;
    down.ids_a     = static_cast<const std::int32_t*>(ids.data);
    down.ids_b     = missing_ids ? static_cast<const std::int32_t*>(missing_ids->data) : nullptr;
    down.records   = static_cast<const gguf::MoeDecodeRecord*>(state.records);
    down.qs        = middles.qs;
    down.ds        = middles.ds;
    down.qsum      = middles.qsum;
    down.slots     = state.tokens * state.top;
    down.per_token = state.top;
    down.table_a   = table_of(banks.down);
    down.table_b   = missing_banks ? table_of(missing_banks->down) : nullptr;
    down.row_bytes = banks.down.row_bytes;
    down.middle    = static_cast<const __nv_bfloat16*>(state.middle);
    down.weights   = static_cast<const float*>(weights.data);
    down.fixed     = state.fixed;
    down.tokens    = state.tokens;
    down.scales    = banks.expert_scales;
    // The store runs as its own launch: one block finishing it serially was the call's tail.
    down.y         = nullptr;
    gguf::moe_decode_down(detail::gguf_type(banks.down.format), down, decode_chunk(state.tokens),
                          stream);
    if (state.join != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, state.join, 0)); }
}

} // namespace

void moe_experts_gguf_decode_finish(const GgufMoeDecode& state, const Tensor& ids,
                                    const Tensor* missing_ids, const Tensor& weights,
                                    const GgufMoeWeights& banks,
                                    const GgufMoeWeights* missing_banks, const float* products,
                                    const std::int32_t* product_pairs,
                                    const std::int32_t* product_count, Tensor& y,
                                    cudaStream_t stream) {
    require((state.fixed != nullptr || state.stq != nullptr) &&
                shaped(y, DType::FP32, state.hidden, state.tokens),
            "y must be FP32 [hidden, tokens]");
    if (state.stq != nullptr) {
        stq_decode_down(state, ids, missing_ids, weights, banks,
                        {.shared        = state.stq_shared,
                         .products      = products,
                         .product_pairs = product_pairs,
                         .product_count = product_count,
                         .y             = static_cast<float*>(y.data)},
                        stream);
        return;
    }
    require(!state.tensor_core || products == nullptr,
            "decode form: the tensor-core form takes no external products");
    decode_down(state, ids, missing_ids, weights, banks, missing_banks, stream);
    const std::int64_t count = std::int64_t(state.hidden) * state.tokens;
    ninfer::pdl::launch_arch(dim3(static_cast<unsigned>((count + 255) / 256)), dim3(256), 0, stream,
                             decode_store_kernel, state.fixed, products, product_pairs,
                             product_count, static_cast<const float*>(weights.data), state.tokens,
                             state.hidden, state.top, static_cast<float*>(y.data));
    CUDA_CHECK(cudaGetLastError());
}

bool moe_experts_gguf_wide_supported(const GgufMoeWeights& banks, std::int32_t tokens) {
    if (tokens <= kVectorTokens || tokens > kGgufMoeWideTokens || banks.experts > kExperts ||
        !banks.device_resident || banks.input_signs != nullptr || banks.middle_signs != nullptr ||
        banks.stq != nullptr || !moe_experts_gguf_decode_supported(banks, kVectorTokens) ||
        tensor_core(banks)) {
        return false;
    }
    const Shape g = shape_of(banks.hidden, banks.top);
    return g.top <= kFlashNext.top &&
           gguf::moe_decode_wide(detail::gguf_type(banks.down.format), g.width);
}

namespace {
// The pairs of a wide call's routed experts, or of its shared expert's tokens: their records and
// places, middles and quantized middles, one group count a record's 32 rows.
struct WidePairs {
    std::int32_t slots = 0, records = 0; // records: the most the pairs make
    gguf::MoeDecodeRecord* record = nullptr;
    gguf::MoeDecodePlace* place   = nullptr;
    __nv_bfloat16* middle         = nullptr;
    void* quantized               = nullptr;
    unsigned int* group_done      = nullptr;
};

template <class Bytes>
WidePairs wide_pairs(const Shape& g, std::int32_t slots, std::int32_t records, Bytes&& bytes) {
    WidePairs out;
    out.slots   = slots;
    out.records = records;
    out.record  = static_cast<gguf::MoeDecodeRecord*>(
        bytes(records * std::int32_t(sizeof(gguf::MoeDecodeRecord))));
    out.place = static_cast<gguf::MoeDecodePlace*>(
        bytes(slots * std::int32_t(sizeof(gguf::MoeDecodePlace))));
    out.middle    = static_cast<__nv_bfloat16*>(bytes(slots * g.width * 2));
    out.quantized = bytes(prepared_bytes(g.width, slots));
    return out;
}

// The up rows of the pairs, then their weighted down rows into `fixed`.
void run_wide(const Tensor& m, const Prepared& inputs, const WidePairs& pairs, const Shape& g,
              std::int32_t per_token, const GgufExpertTable& gate, const GgufExpertTable& up_bank,
              const GgufExpertTable& down_bank, const float* scales, const float* weights,
              unsigned long long* fixed, cudaStream_t stream) {
    const Prepared middles = prepared_at(pairs.quantized, g.width, pairs.slots);
    gguf::MoeDecodeUpArgs up;
    up.m                 = static_cast<const __nv_bfloat16*>(m.data);
    up.k                 = g.hidden;
    up.rows              = g.width;
    up.slots             = pairs.records;
    up.per_token         = per_token;
    up.gate              = table_of(gate);
    up.up                = table_of(up_bank);
    up.row_bytes         = gate.row_bytes;
    up.middle            = pairs.middle;
    up.records           = pairs.record;
    up.qs                = inputs.qs;
    up.ds                = inputs.ds;
    up.qsum              = inputs.qsum;
    up.middle_qs         = middles.qs;
    up.middle_ds         = middles.ds;
    up.middle_qsum       = middles.qsum;
    up.middle_transposed = gguf::moe_decode_transposed(detail::gguf_type(down_bank.format));
    up.middle_places     = true;
    up.group_done        = pairs.group_done;
    up.scales            = scales;
    gguf::moe_decode_up(detail::gguf_type(gate.format), up, kVectorTokens, stream);
    gguf::MoeDecodeDownArgs down;
    down.rows      = g.hidden;
    down.k         = g.width;
    down.slots     = pairs.slots;
    down.per_token = per_token;
    down.table_a   = table_of(down_bank);
    down.row_bytes = down_bank.row_bytes;
    down.middle    = pairs.middle;
    down.weights   = weights;
    down.fixed     = fixed;
    down.tokens    = m.ne[1];
    down.places    = pairs.place;
    down.qs        = middles.qs;
    down.ds        = middles.ds;
    down.qsum      = middles.qsum;
    down.scales    = scales;
    gguf::moe_decode_down(detail::gguf_type(down_bank.format), down, kVectorTokens, stream);
}

// Whether the shared expert of a wide call runs as one of its launches: on the decode kernels, over
// the routed experts' quantized inputs.
bool shared_wide(const GgufMoeWeights& banks) {
    return shared_decodes(banks) &&
           gguf::moe_decode_transposed(detail::gguf_type(banks.shared_gate.format)) ==
               gguf::moe_decode_transposed(detail::gguf_type(banks.gate.format)) &&
           gguf::moe_decode_wide(detail::gguf_type(banks.shared_down.format), banks.shared_width);
}

std::int32_t records_of(std::int32_t tokens) {
    return (tokens + kVectorTokens - 1) / kVectorTokens;
}
} // namespace

std::size_t moe_experts_gguf_wide_workspace_bytes(std::int32_t hidden, std::int32_t tokens,
                                                  std::int32_t top) {
    const Shape g            = shape_of(hidden, top);
    const std::int32_t pairs = tokens * g.top;
    WorkspaceLayoutBuilder layout;
    const auto bytes = [&](std::int32_t n) -> void* {
        (void)layout.alloc(DType::U8, {n});
        return nullptr;
    };
    (void)layout.alloc(DType::I64, {sum_words(g.hidden, g.width, pairs, tokens, true)});
    bytes(prepared_bytes(g.hidden, tokens));
    (void)wide_pairs(g, pairs, pairs, bytes);
    // The shared expert's pairs, or a call of eight tokens of an expert the decode kernels do not
    // take.
    (void)wide_pairs(g, tokens, records_of(tokens), bytes);
    bytes(static_cast<std::int32_t>(
        moe_experts_gguf_decode_workspace_bytes(hidden, kVectorTokens, top)));
    return layout.peak_bytes(1);
}

void moe_experts_gguf_wide(const Tensor& m, const Tensor& ids, const Tensor& weights,
                           const Tensor* shared, const GgufMoeWeights& banks,
                           WorkspaceArena& workspace, Tensor& y, cudaStream_t stream,
                           const GgufMoeSide* side) {
    const std::int32_t tokens = m.ne[1];
    require(moe_experts_gguf_wide_supported(banks, tokens),
            "wide form: unsupported banks or tokens");
    const Shape g            = check_stage_inputs(m, ids, weights, banks);
    const std::int32_t pairs = tokens * g.top;
    require(shaped(y, DType::FP32, g.hidden, tokens), "y must be FP32 [hidden, tokens]");
    require(shared == nullptr || (shared->dtype == DType::FP32 && shared->numel() == tokens),
            "shared must be FP32 [tokens]");
    if (shared != nullptr) { require_shared_width(banks); }
    auto scope       = workspace.scope();
    const auto bytes = [&](std::int32_t n) { return workspace.alloc(DType::U8, {n}).data; };
    // The sum, the group counts of the routed records, then of the shared expert's.
    const std::int32_t words = sum_words(g.hidden, g.width, pairs, tokens, true);
    auto* const fixed = static_cast<unsigned long long*>(workspace.alloc(DType::I64, {words}).data);
    const Prepared inputs = prepared_at(bytes(prepared_bytes(g.hidden, tokens)), g.hidden, tokens);
    WidePairs routed      = wide_pairs(g, pairs, pairs, bytes);
    routed.group_done     = group_counts(fixed, g.hidden, tokens);
    const bool joined     = shared != nullptr && shared_wide(banks);
    WidePairs beside;
    if (joined) {
        beside            = wide_pairs(g, tokens, records_of(tokens), bytes);
        beside.group_done = routed.group_done + std::int64_t(pairs) * (g.width / 32);
    }

    gguf::MoeDecodePrepArgs prep;
    prep.m              = static_cast<const __nv_bfloat16*>(m.data);
    prep.k              = g.hidden;
    prep.tokens         = tokens;
    prep.ids            = static_cast<const std::int32_t*>(ids.data);
    prep.slots          = pairs;
    prep.per_token      = g.top;
    prep.records        = routed.record;
    prep.places         = routed.place;
    prep.shared_records = beside.record;
    prep.shared_places  = beside.place;
    prep.qs             = inputs.qs;
    prep.ds             = inputs.ds;
    prep.qsum           = inputs.qsum;
    prep.zero           = fixed;
    prep.zero_count     = words;
    gguf::moe_decode_prep(detail::gguf_type(banks.gate.format), prep, stream);

    // The shared expert, on the side stream when given: it adds into the sum, whose integer
    // additions commute.
    if (shared != nullptr) {
        cudaStream_t run = stream;
        if (side != nullptr) {
            CUDA_CHECK(cudaEventRecord(side->fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(side->stream, side->fork, 0));
            run = side->stream;
        }
        if (joined) {
            run_wide(m, inputs, beside, g, 1, banks.shared_gate, banks.shared_up, banks.shared_down,
                     nullptr, static_cast<const float*>(shared->data), fixed, run);
        }
        for (std::int32_t first = 0; !joined && first < tokens; first += kVectorTokens) {
            auto call_scope = workspace.scope();
            GgufMoeDecode call;
            call.tokens        = std::min(kVectorTokens, tokens - first);
            call.hidden        = g.hidden;
            call.width         = g.width;
            call.top           = g.top;
            call.fixed         = fixed + std::int64_t(first) * g.hidden;
            call.shared_middle = bytes(call.tokens * g.width * 2);
            run_shared(
                m.slice(1, first, call.tokens),
                Tensor(static_cast<float*>(shared->data) + first, DType::FP32, {call.tokens}),
                banks, workspace, call, decode_chunk(call.tokens), run);
        }
        if (side != nullptr) { CUDA_CHECK(cudaEventRecord(side->join, side->stream)); }
    }
    run_wide(m, inputs, routed, g, g.top, banks.gate, banks.up, banks.down, banks.expert_scales,
             static_cast<const float*>(weights.data), fixed, stream);
    if (shared != nullptr && side != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, side->join, 0));
    }
    const std::int64_t count = std::int64_t(g.hidden) * tokens;
    ninfer::pdl::launch_arch(
        dim3(static_cast<unsigned>((count + 255) / 256)), dim3(256), 0, stream, decode_store_kernel,
        fixed, static_cast<const float*>(nullptr), static_cast<const std::int32_t*>(nullptr),
        static_cast<const std::int32_t*>(nullptr), static_cast<const float*>(weights.data), tokens,
        g.hidden, g.top, static_cast<float*>(y.data));
    CUDA_CHECK(cudaGetLastError());
}

void moe_experts_gguf(const Tensor& m, const Tensor& ids, const Tensor& weights,
                      const Tensor* shared, const GgufMoeWeights& banks, WorkspaceArena& workspace,
                      Tensor& y, cudaStream_t stream) {
    const Shape g = check_stage_inputs(m, ids, weights, banks);
    require(shaped(y, DType::FP32, g.hidden, m.ne[1]), "y must be FP32 [hidden, tokens]");
    auto scope = workspace.scope();
    if (moe_experts_gguf_decode_supported(banks, m.ne[1])) {
        const auto state = moe_experts_gguf_decode_begin(m, ids, shared, banks, workspace, stream);
        moe_experts_gguf_decode_finish(state, ids, nullptr, weights, banks, nullptr, nullptr,
                                       nullptr, nullptr, y, stream);
        return;
    }
    if (run_joined(m, ids, weights, shared, banks, workspace, y.data, detail::SumTo::Values,
                   stream)) {
        return;
    }
    const auto stage = moe_experts_gguf_begin(m, workspace, stream, g.top, banks.input_signs,
                                              nullptr, banks.rotation_block, banks.stq);
    moe_experts_gguf_add(stage, m, ids, weights, shared, banks, workspace, stream);
    moe_experts_gguf_finish(stage, y, stream);
}

void moe_experts_rotate(const Tensor& x, const float* signs, std::int32_t block, Tensor& out,
                        cudaStream_t stream) {
    require(shaped(x, DType::BF16, x.ne[0], x.ne[1]) && shaped(out, DType::BF16, x.ne[0], x.ne[1]),
            "a rotation takes BF16 [k, columns]");
    detail::rotate_columns(static_cast<const __nv_bfloat16*>(x.data), signs, block, x.ne[0],
                           x.ne[1], static_cast<__nv_bfloat16*>(out.data), stream);
}

namespace {
__global__ void add_scaled_kernel(const float* __restrict__ expert, const float* __restrict__ shared,
                                  std::int32_t rows, std::int64_t count, float* __restrict__ y) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    y[i] = fmaf(shared[i / rows], expert[i], y[i]);
}
} // namespace

void moe_experts_add_scaled(const Tensor& expert, const Tensor& shared, Tensor& y,
                            cudaStream_t stream) {
    const std::int32_t rows   = expert.ne[0];
    const std::int32_t tokens = expert.ne[1];
    require(expert.dtype == DType::FP32 && expert.is_contiguous() && expert.data != nullptr &&
                rows > 0 && tokens > 0 && expert.ne[2] == 1 && expert.ne[3] == 1,
            "expert must be a contiguous FP32 [N, tokens] tensor");
    require(y.dtype == DType::FP32 && y.is_contiguous() && y.data != nullptr && y.ne[0] == rows &&
                y.ne[1] == tokens && y.data != expert.data,
            "y must be a contiguous FP32 tensor of expert's shape apart from it");
    require(shared.dtype == DType::FP32 && shared.is_contiguous() && shared.data != nullptr &&
                shared.numel() == tokens,
            "shared must be FP32 [tokens]");
    const std::int64_t count = std::int64_t(rows) * tokens;
    add_scaled_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const float*>(expert.data), static_cast<const float*>(shared.data), rows, count,
        static_cast<float*>(y.data));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t moe_experts_gguf_part_workspace_bytes(std::int32_t hidden, std::int32_t experts,
                                                  std::int32_t tokens, bool scaled, std::int32_t top,
                                                  bool rotated) {
    require(tokens > 0, "tokens must be positive");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::I32, {shape_of(hidden, top).top, tokens});
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(moe_experts_gguf_workspace_bytes(
                                      hidden, experts, tokens, scaled, top, rotated))});
    return layout.peak_bytes(1);
}

void moe_experts_gguf_part(const Tensor& m, const Tensor& ids, const Tensor& weights,
                           const Tensor* shared, const GgufMoeWeights& banks,
                           std::int32_t expert_begin, std::int32_t expert_end,
                           WorkspaceArena& workspace, Tensor& fixed, cudaStream_t stream,
                           const GgufMoeSide* side) {
    const Shape g             = check_stage_inputs(m, ids, weights, banks);
    const std::int32_t tokens = m.ne[1];
    require(fixed.dtype == DType::I64 && fixed.is_contiguous() && fixed.data != nullptr &&
                fixed.numel() == std::int64_t(g.hidden) * tokens,
            "fixed must be I64 [hidden, tokens]");
    require(expert_begin >= 0 && expert_begin <= expert_end && expert_end <= banks.experts,
            "the expert range must lie in the bank");
    auto scope               = workspace.scope();
    Tensor kept              = workspace.alloc(DType::I32, {g.top, tokens});
    const std::int32_t pairs = g.top * tokens;
    keep_range_kernel<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), pairs, expert_begin, expert_end,
        static_cast<std::int32_t*>(kept.data));
    CUDA_CHECK(cudaGetLastError());
    const std::size_t bytes = std::size_t(g.hidden) * tokens * sizeof(unsigned long long);
    if (moe_experts_gguf_decode_supported(banks, tokens)) {
        const auto state = decode_begin(m, kept, shared, banks, workspace, stream, side, nullptr);
        if (state.stq != nullptr) {
            require(shared == nullptr, "a part of STQ experts has no shared expert");
            stq_decode_down(state, kept, nullptr, weights, banks,
                            {.fixed = static_cast<unsigned long long*>(fixed.data)}, stream);
            return;
        }
        decode_down(state, kept, nullptr, weights, banks, nullptr, stream);
        CUDA_CHECK(
            cudaMemcpyAsync(fixed.data, state.fixed, bytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (run_joined(m, kept, weights, shared, banks, workspace, fixed.data,
                   detail::SumTo::Fixed, stream)) {
        return;
    }
    const auto stage = moe_experts_gguf_begin(m, workspace, stream, g.top, banks.input_signs,
                                              nullptr, banks.rotation_block, banks.stq);
    moe_experts_gguf_add(stage, m, kept, weights, shared, banks, workspace, stream);
    CUDA_CHECK(cudaMemcpyAsync(fixed.data, stage.fixed, bytes, cudaMemcpyDeviceToDevice, stream));
}

void moe_experts_gguf_combine(std::span<const Tensor> parts, Tensor& y, cudaStream_t stream) {
    require(!parts.empty() && parts.size() <= std::size_t(kMaxParts), "one to eight parts");
    const std::int32_t tokens = y.ne[1];
    const Shape g             = shape_of(y.ne[0]);
    require(tokens > 0 && shaped(y, DType::FP32, g.hidden, tokens),
            "y must be FP32 [hidden, tokens]");
    PartSet set{};
    for (std::size_t p = 0; p < parts.size(); ++p) {
        require(parts[p].dtype == DType::I64 && parts[p].is_contiguous() &&
                    parts[p].data != nullptr &&
                    parts[p].numel() == std::int64_t(g.hidden) * tokens,
                "a part must be I64 [hidden, tokens]");
        set.part[p] = static_cast<const unsigned long long*>(parts[p].data);
    }
    set.count                = static_cast<int>(parts.size());
    const std::int64_t count = std::int64_t(g.hidden) * tokens;
    combine_fixed_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        set, static_cast<float*>(y.data), count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
