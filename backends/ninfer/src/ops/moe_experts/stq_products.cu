// ninfer::ops - a decode call's STQ experts (contract in stq_products.h).
#include "ops/moe_experts/stq_products.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/fixed_point.cuh"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/moe_experts/stq_middle.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using Kind = StqActivation::Kind;

// Thread i: value i of the sums [tokens][hidden] of the pairs with an id in either set.
__global__ void stq_products_sum_kernel(const float* __restrict__ rows, const std::int32_t* ids,
                                        const std::int32_t* missing_ids, const float* weights,
                                        int top, int hidden, std::int64_t count,
                                        unsigned long long* __restrict__ fixed) {
    pdl::arch_enter_glue();
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const std::int64_t first = i / hidden * top, row = i % hidden;
    unsigned long long sum = 0;
    for (int k = 0; k < top; ++k) {
        const std::int64_t p = first + k;
        if (ids[p] < 0 && (missing_ids == nullptr || missing_ids[p] < 0)) { continue; }
        sum += static_cast<unsigned long long>(fixed_product(rows[p * hidden + row], weights[p]));
    }
    fixed[i] = sum;
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("STQ products: ") + message); }
}

std::int32_t first_rows(const StqProductBanks& banks) {
    return (banks.activation.kind == Kind::ClampedRelu2 ? 1 : 2) * banks.width;
}

struct Space {
    float* plane;       // [pairs][the first product's rows]
    std::int8_t* codes; // [pairs][width], the middles
    float* scales;
    void* routes; // the pairs by expert
    float* rows;  // [pairs][hidden], of a sum
};

template <class Allocate>
Space layout(Allocate&& bytes, std::int32_t hidden, std::int32_t width, std::int32_t tokens,
             std::int32_t top, std::int32_t experts) {
    const std::size_t pairs = std::size_t(tokens) * std::size_t(top);
    Space s;
    s.plane  = static_cast<float*>(bytes(pairs * 2 * width * sizeof(float)));
    s.codes  = static_cast<std::int8_t*>(bytes(pairs * width));
    s.scales = static_cast<float*>(bytes(pairs * sizeof(float)));
    s.routes = bytes(gguf::moe_routing_bytes(experts, std::int32_t(pairs)));
    s.rows   = static_cast<float*>(bytes(pairs * hidden * sizeof(float)));
    return s;
}

void launch_middles(const detail::MiddleCall& call, unsigned pairs, cudaStream_t stream) {
    switch (call.activation.kind) {
    case Kind::Swiglu:
        return detail::launch_middles<Kind::Swiglu>(call, pairs, stream);
    case Kind::Geglu:
        return detail::launch_middles<Kind::Geglu>(call, pairs, stream);
    case Kind::ClampedSwiglu:
        return detail::launch_middles<Kind::ClampedSwiglu>(call, pairs, stream);
    case Kind::ClampedSwigluBf16:
        return detail::launch_middles<Kind::ClampedSwigluBf16>(call, pairs, stream);
    case Kind::Situ:
        return detail::launch_middles<Kind::Situ>(call, pairs, stream);
    case Kind::ClampedRelu2:
        return detail::launch_middles<Kind::ClampedRelu2>(call, pairs, stream);
    }
}

} // namespace

bool stq_products_supported(const StqProductBanks& banks, std::int32_t tokens) {
    return tokens > 0 && tokens <= kStqProductTokens && banks.top > 0 &&
           detail::middle_supported(banks.middle, banks.width);
}

std::size_t stq_products_bytes(std::int32_t hidden, std::int32_t width, std::int32_t tokens,
                               std::int32_t top, std::int32_t experts) {
    std::size_t used = 0;
    (void)layout(
        [&](std::size_t bytes) -> void* {
            used += (bytes + 255) / 256 * 256;
            return nullptr;
        },
        hidden, width, tokens, top, experts);
    return used;
}

void stq_products(const StqProductBanks& banks, std::int32_t tokens, const StqExpertInput& input,
                  const StqProductPairs& pairs, const StqProductOut& out, void* workspace,
                  cudaStream_t stream) {
    require(stq_products_supported(banks, tokens), "unsupported banks or call");
    require(pairs.ids != nullptr && banks.experts > 0 &&
                (out.rows != nullptr) + (out.bf16_rows != nullptr) + (out.fixed != nullptr) == 1 &&
                (out.fixed == nullptr || out.weights != nullptr),
            "a call needs its pairs, the experts of its tables and one output");
    require(reinterpret_cast<std::uintptr_t>(workspace) % 256 == 0 && workspace != nullptr,
            "the workspace must be 256-byte aligned");
    std::size_t used = 0;
    const Space s    = layout(
        [&](std::size_t bytes) -> void* {
            void* const at = static_cast<std::byte*>(workspace) + used;
            used += (bytes + 255) / 256 * 256;
            return at;
        },
        banks.hidden, banks.width, tokens, banks.top, banks.experts);
    const std::int32_t count  = tokens * banks.top,
                       active = tokens == 1 ? count : std::min(count, banks.experts);
    detail::MiddleCall middle;
    middle.plane          = s.plane;
    middle.codes          = reinterpret_cast<std::uint32_t*>(s.codes);
    middle.scales         = s.scales;
    middle.basis          = detail::middle_basis(banks.middle);
    middle.activation     = banks.activation;
    middle.width          = banks.width;
    middle.pairs          = count;
    float* const rows     = out.rows != nullptr ? out.rows : s.rows;
    const StqRowsOut form = out.bf16_rows != nullptr ? StqRowsOut::Bf16 : StqRowsOut::Fp32;
    const auto run        = [&](const std::int32_t* ids) {
        // No two pairs of one token have the same expert.
        const auto routing =
            tokens == 1 ? gguf::MoeRouting{.active = ids}
                               : gguf::moe_sort_routes(ids, count, banks.experts, s.routes, stream);
        stq_expert_rows(banks.first, first_rows(banks), banks.hidden, banks.input, routing, active,
                               count, input, banks.top, s.plane, StqRowsOut::Fp32, stream);
        middle.ids = ids;
        launch_middles(middle, unsigned(count), stream);
        stq_expert_rows(banks.down, banks.hidden, banks.width, banks.middle, routing, active, count,
                               {s.codes, s.scales}, 1,
                        out.bf16_rows != nullptr ? static_cast<void*>(out.bf16_rows) : rows, form,
                               stream);
    };
    run(pairs.ids);
    if (pairs.arrive) { pairs.arrive(); }
    if (pairs.missing_ids != nullptr) { run(pairs.missing_ids); }
    if (out.fixed == nullptr) { return; }
    const std::int64_t values = std::int64_t(tokens) * banks.hidden;
    pdl::launch_arch(dim3(unsigned((values + 255) / 256)), 256, 0, stream, stq_products_sum_kernel,
                     rows, pairs.ids, pairs.missing_ids, out.weights, banks.top, banks.hidden,
                     values, out.fixed);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
