#include "models/qwen3_5/auxiliary_replicas.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {
namespace {

Tensor auxiliary_tensor(const BoundWeight& weight) {
    return weight_tensor(weight.view,
                         {static_cast<std::int32_t>(weight_element_count(weight.view.shape))});
}

} // namespace

AuxiliaryReplicas::AuxiliaryReplicas(std::span<const BoundWeight> bound, DeviceContext& device) {
    for (const auto& weight : bound) {
        for (const auto& use : weight.uses) {
            for (const WeightId auxiliary : use.auxiliaries()) {
                copy(bound, auxiliary, weight.rank, device);
            }
        }
    }
}

void AuxiliaryReplicas::add(std::span<const BoundWeight> bound, const RpbhUse& basis,
                            std::size_t rank, DeviceContext& device) {
    for (const WeightId table : basis.tables()) { copy(bound, table, rank, device); }
}

void AuxiliaryReplicas::copy(std::span<const BoundWeight> bound, WeightId id, std::size_t rank,
                             DeviceContext& device) {
    const BoundWeight& source = bound[id.index];
    if (source.rank == rank || copies_.contains({id.index, rank})) { return; }
    const Tensor tensor = auxiliary_tensor(source);
    RankBinding bind(device, rank);
    DeviceBuffer replica(tensor.bytes());
    CUDA_CHECK(ninfer::copy_between_devices_and_wait(replica.p, device.rank(rank).device,
                                                     tensor.data, device.rank(source.rank).device,
                                                     tensor.bytes()));
    copies_.emplace(std::pair{id.index, rank}, std::move(replica));
}

Tensor AuxiliaryReplicas::on_rank(std::span<const BoundWeight> bound, WeightId id,
                                  std::size_t rank) const {
    Tensor tensor      = auxiliary_tensor(bound[id.index]);
    const auto replica = copies_.find({id.index, rank});
    if (replica != copies_.end()) {
        tensor.data = replica->second.p;
    } else if (bound[id.index].rank != rank) {
        throw std::logic_error(bound[id.index].name + ": device " + std::to_string(rank) +
                               " reads this table and has no copy of it");
    }
    return tensor;
}

RpbhInput AuxiliaryReplicas::rpbh_input(std::span<const BoundWeight> bound, const RpbhUse& basis,
                                        std::size_t rank) const {
    const auto table = [&](WeightId id) { return on_rank(bound, id, rank).data; };
    RpbhInput out;
    out.permutation = static_cast<const std::int32_t*>(table(basis.permutation));
    out.signs       = static_cast<const std::int8_t*>(table(basis.signs));
    out.rounds      = basis.rounds;
    out.block       = basis.block;
    if (basis.codebook) {
        out.boundaries = static_cast<const float*>(table(*basis.codebook));
        out.codes      = static_cast<const std::int8_t*>(table(*basis.codes));
        out.levels     = basis.levels;
        out.code_scale = basis.code_scale;
        out.eps        = basis.eps;
    }
    return out;
}

ops::WeightInput matrix_input(std::span<const BoundWeight> bound,
                              const AuxiliaryReplicas& replicas, WeightId id) {
    const BoundWeight& weight = bound[id.index];
    if (weight.uses.size() != 1) {
        throw std::invalid_argument(weight.name + ": a weight input needs exactly one use");
    }
    const WeightUse& use = weight.uses.front();
    ops::WeightInput input{weight.view, use.policy, use.activation_input_divisor};
    if (use.hadamard_signs) {
        input.hadamard_signs = replicas.on_rank(bound, *use.hadamard_signs, weight.rank);
    }
    if (use.input_columns) {
        input.input_columns = replicas.on_rank(bound, *use.input_columns, weight.rank);
    }
    if (use.rpbh) { input.rpbh = replicas.rpbh_input(bound, *use.rpbh, weight.rank); }
    return input;
}

Weight token_table(std::span<const BoundWeight> bound, const AuxiliaryReplicas& replicas,
                   WeightId id, const std::optional<RpbhUse>& basis) {
    Weight table = native_weight(bound[id.index].view);
    if (basis) { table.rpbh = replicas.rpbh_input(bound, *basis, bound[id.index].rank); }
    return table;
}

} // namespace ninfer::models::qwen3_5
