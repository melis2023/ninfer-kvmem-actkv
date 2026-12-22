#include "ops/linear/common/route_table.h"
#include "ops/common/device_tier.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan_unified.h"
#include "core/weight.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"

#include "ops/linear/fp8/fp8_config.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

enum class Fp8GdnInputRoute : std::uint8_t {
    A16,
    A8,
};

Fp8GdnInputRoute resolve_route(LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0) { throw std::invalid_argument("fp8 gdn_input_proj: T must be positive"); }
    if (policy == LinearPolicy::A16Only) { return Fp8GdnInputRoute::A16; }
    if (!allows_a8(policy)) {
        throw std::invalid_argument("fp8 gdn_input_proj: unsupported policy");
    }
    // 4090-measured (fp8_linear_add_bench --rows 16384, forced-policy T-curve): A8 wins from
    // T=17 (the A16 route is pathologically slow exactly at T=17: 184 us vs A8 100 us), A16
    // wins by 3-6% at T=20-25, and A8 wins by >= 5% from T=32 (19% at T=48, growing).
    if (current_device_blackwell() && tokens >= 17) { return Fp8GdnInputRoute::A8; }
    return (tokens == 17 || tokens >= 32) ? Fp8GdnInputRoute::A8 : Fp8GdnInputRoute::A16;
}

} // namespace

static std::size_t fp8_gdn_input_workspace_capacity_bytes_own(LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("fp8 gdn_input_proj workspace: invalid token interval");
    }
    (void)resolve_route(policy, min_tokens);
    if (resolve_route(policy, max_tokens) == Fp8GdnInputRoute::A8) {
        return fp8_a8_workspace_capacity_bytes(max_tokens, Fp8N16384K5120::kInputRows);
    }
    // A request of 17 tokens uses A8 even when the interval ends in the 18..31 A16 band.
    if (min_tokens <= 17 && max_tokens > 17 && resolve_route(policy, 17) == Fp8GdnInputRoute::A8) {
        return fp8_a8_workspace_capacity_bytes(17, Fp8N16384K5120::kInputRows);
    }
    return 0;
}

std::size_t fp8_gdn_input_workspace_capacity_bytes(LinearPolicy policy, std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    return capacity_by_table(
        min_tokens, max_tokens,
        [policy](std::int32_t width) {
            return fused_route_table("unified/fp8_gdn_input", width, fp8_wide_route_table(policy),
                                     allows_a8(policy));
        },
        [&](LinearRouteTable table, std::int32_t first, std::int32_t last) {
            return table == LinearRouteTable::Unified
                       ? unified::fp8_gdn_input_workspace_capacity_bytes(policy, first, last)
                       : fp8_gdn_input_workspace_capacity_bytes_own(policy, first, last);
        });
}

void fp8_gdn_input_a16_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                cudaStream_t stream) {
    if (x.ne[1] == 1) {
        fp8_gdn_input_decode_launch(x, weight, qkv, z, stream);
    } else {
        fp8_gdn_input_matrix_launch(x, weight, qkv, z, stream);
    }
}

void fp8_gdn_input_a8_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                               WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope                   = workspace.scope();
    const Fp8A8Workspace scratch = allocate_fp8_a8_workspace(workspace, x.ne[1], weight.k);
    fp8_gdn_input_a8_launch(x, weight, qkv, z, scratch, stream);
}

void fp8_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                            LinearPolicy policy, WorkspaceArena* workspace, cudaStream_t stream) {
    if (fused_route_table("unified/fp8_gdn_input", x.ne[1], fp8_wide_route_table(policy),
                          allows_a8(policy)) == LinearRouteTable::Unified) {
        unified::fp8_gdn_input_dispatch(x, weight, qkv, z, policy, workspace, stream);
        return;
    }
    if (resolve_route(policy, x.ne[1]) == Fp8GdnInputRoute::A16) {
        fp8_gdn_input_a16_dispatch(x, weight, qkv, z, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("fp8 A8 gdn_input_proj requires caller workspace");
    }
    fp8_gdn_input_a8_dispatch(x, weight, qkv, z, *workspace, stream);
}

} // namespace ninfer::ops::detail
