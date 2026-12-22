// Keep the Op interface linkable in builds without an FP8 A8 image.
#include "ops/linear/fp8/fp8_fused_norm_quantize.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear_add/fp8/fp8_linear_add_plan.h"
#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_plan_unified.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan_unified.h"
#include "ops/linear_add/fp8/fp8_linear_add_plan_unified.h"
#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_plan_unified.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

[[noreturn]] void reject_fp8_a8() {
    throw std::runtime_error("FP8 A8 execution requires an sm_100a or sm_120a GPU");
}

} // namespace

// --- Linear / projection A8 routes -------------------------------------------------------------

void launch_fp8_fused_rmsnorm_quantize(const Tensor&, const Tensor&, float, std::int32_t,
                                        Fp8A8Workspace, cudaStream_t) { reject_fp8_a8(); }

void launch_fp8_fused_gated_rmsnorm_quantize(const Tensor&, const Tensor&, const Tensor&, float,
                                              std::int32_t, Fp8A8Workspace, cudaStream_t) {
    reject_fp8_a8();
}

void fp8_linear_add_fused_gated_launch(const Tensor&, const Tensor&, const Tensor&, float,
                                        const Weight&, Tensor&, WorkspaceArena&, cudaStream_t) {
    reject_fp8_a8();
}

void fp8_linear_swiglu_fused_norm_launch(const Tensor&, const Tensor&, float, const Weight&,
                                          Tensor&, WorkspaceArena&, cudaStream_t) {
    reject_fp8_a8();
}

void fp8_attn_input_fused_norm_launch(const Tensor&, const Tensor&, float, const Weight&,
                                       Tensor&, Tensor&, Tensor&, Tensor&, WorkspaceArena&,
                                       cudaStream_t) {
    reject_fp8_a8();
}

void launch_fp8_a8_quantize(const Tensor&, const Weight&, Fp8A8Workspace, cudaStream_t) {
    reject_fp8_a8();
}

void fp8_general_a8(const Tensor&, const Weight&, Tensor&, WorkspaceArena&, cudaStream_t) {
    reject_fp8_a8();
}

void fp8_attn_input_a8_launch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
                              Fp8A8Workspace, cudaStream_t) {
    reject_fp8_a8();
}

void fp8_gdn_input_a8_launch(const Tensor&, const Weight&, Tensor&, Tensor&, Fp8A8Workspace,
                             cudaStream_t) {
    reject_fp8_a8();
}

void fp8_linear_add_a8_launch(const Tensor&, const Weight&, Tensor&, WorkspaceArena&,
                              cudaStream_t) {
    reject_fp8_a8();
}

void fp8_linear_swiglu_a8_launch(const Tensor&, const Weight&, Tensor&, WorkspaceArena&,
                                 cudaStream_t) {
    reject_fp8_a8();
}

// The same routes of upstream's unified FP8 family.
namespace unified {

void fp8_attn_input_a8_launch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
                              Fp8A8Workspace, cudaStream_t) {
    reject_fp8_a8();
}

void fp8_gdn_input_a8_launch(const Tensor&, const Weight&, Tensor&, Tensor&, Fp8A8Workspace,
                             cudaStream_t) {
    reject_fp8_a8();
}

void fp8_linear_add_a8_launch(const Tensor&, const Weight&, Tensor&, WorkspaceArena&,
                              cudaStream_t) {
    reject_fp8_a8();
}

void fp8_linear_swiglu_a8_launch(const Tensor&, const Weight&, Tensor&, WorkspaceArena&,
                                 cudaStream_t) {
    reject_fp8_a8();
}

// The TMA split-K partials of those routes: none, since no A8 launch runs here.
std::size_t fp8_attn_input_partial_capacity_bytes(std::int32_t) { return 0; }
std::size_t fp8_gdn_input_partial_capacity_bytes(std::int32_t) { return 0; }
std::size_t fp8_linear_add_partial_capacity_bytes(std::int32_t, std::int32_t) { return 0; }
std::size_t fp8_linear_swiglu_partial_capacity_bytes(std::int32_t) { return 0; }

} // namespace unified

} // namespace ninfer::ops::detail
