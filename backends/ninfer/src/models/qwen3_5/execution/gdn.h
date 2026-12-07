#pragma once

#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"
#include "core/device_launch.h"
#include "core/graph_branch.h"

namespace ninfer::models::qwen3_5::execution {

[[nodiscard]] std::size_t gdn_projection_workspace_bytes(const GdnParameters& parameters,
                                                         std::int32_t first, std::int32_t last);
[[nodiscard]] std::size_t gdn_snapshot_workspace_bytes(const GdnParameters& parameters,
                                                       const GdnConfig& config, std::int32_t batch,
                                                       std::int32_t first_width,
                                                       std::int32_t last_width);
[[nodiscard]] std::size_t gdn_record_workspace_bytes(const GdnParameters& parameters,
                                                     const GdnConfig& config, std::int32_t batch,
                                                     std::int32_t first_width,
                                                     std::int32_t last_width);
// `vector_input`: hidden's GGUF q8_1 vector activation in the form vector_input_form names for the
// projection (gdn_norm_control wrote it), read where `basis` leaves hidden as it is. `z_branch`:
// where a part projection's z products that read it may run (ops::gdn_input_proj); the caller
// joins it before it reads z.
void gdn_projection(const Tensor& hidden, const GdnParameters& parameters, Tensor& qkv, Tensor& z,
                    WorkspaceArena& workspace, cudaStream_t stream,
                    InputBasis basis = InputBasis::Primal, const void* vector_input = nullptr,
                    GraphBranch* z_branch = nullptr);
// Returns the basis `hidden` is written in: rotated when the input projection is and the split
// control parents rotate it. A non-null `vector_input` also receives hidden's GGUF q8_1 vector
// activation in that basis, transposed where `transposed` says so; a rotated projection behind the
// single control parent, which the projection rotates itself, receives none.
[[nodiscard]] InputBasis gdn_norm_control(const Tensor& residual, const Tensor& norm, float epsilon,
                                          const GdnParameters& parameters, Tensor& hidden,
                                          Tensor& g, Tensor& beta, WorkspaceArena& workspace,
                                          DeviceExecutionView execution,
                                          void* vector_input = nullptr, bool transposed = false);
void gdn_projection_snapshot(const Tensor& hidden, const GdnParameters& parameters,
                             const GdnConfig& config, Tensor& conv_states,
                             const Tensor& valid_columns, const Tensor& initial_slots,
                             const Tensor& destination_slots, Tensor& query, Tensor& key,
                             Tensor& value, Tensor& z, WorkspaceArena& workspace,
                             cudaStream_t stream, InputBasis basis = InputBasis::Primal,
                             const void* vector_input = nullptr, GraphBranch* z_branch = nullptr);
void gdn_projection_record(const Tensor& hidden, const GdnParameters& parameters,
                           const GdnConfig& config, const Tensor& conv_states,
                           const Tensor& valid_columns, const Tensor& initial_slots,
                           Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                           Tensor& z, WorkspaceArena& workspace, cudaStream_t stream,
                           InputBasis basis = InputBasis::Primal,
                           const void* vector_input = nullptr, GraphBranch* z_branch = nullptr);

} // namespace ninfer::models::qwen3_5::execution
