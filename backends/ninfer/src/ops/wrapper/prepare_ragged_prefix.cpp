#include "ninfer/ops/prepare_ragged_prefix.h"

#include "ops/launcher/prepare_ragged_prefix.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

void prepare_ragged_prefix(const Tensor& source, const Tensor& lanes, const Tensor& starts,
                           const Tensor& ends, Tensor& destination, Tensor& positions,
                           Tensor& counts, cudaStream_t stream) {
    const std::int32_t width = source.ne[1];
    const std::int32_t batch = destination.ne[2];
    const auto shape_of      = [](const Tensor& tensor) {
        return "d" + std::to_string(static_cast<int>(tensor.dtype)) + "[" +
               std::to_string(tensor.ne[0]) + "," + std::to_string(tensor.ne[1]) + "," +
               std::to_string(tensor.ne[2]) + "," + std::to_string(tensor.ne[3]) + "]c" +
               std::to_string(tensor.is_contiguous() ? 1 : 0) + "p" +
               std::to_string(tensor.data != nullptr ? 1 : 0);
    };
    const auto vector_shape  = [batch](const Tensor& tensor) {
        return tensor.dtype == DType::I32 && tensor.ne[0] == batch && tensor.ne[1] == 1 &&
               tensor.ne[2] == 1 && tensor.ne[3] == 1 && tensor.is_contiguous() &&
               tensor.data != nullptr;
    };
    if (source.dtype != DType::BF16 || destination.dtype != DType::BF16 || source.ne[0] <= 0 ||
        (source.ne[0] % 8) != 0 || width <= 0 || source.ne[2] <= 0 || source.ne[3] != 1 ||
        destination.ne[0] != source.ne[0] || destination.ne[1] != width || batch <= 0 ||
        destination.ne[3] != 1 || positions.dtype != DType::I32 || positions.ne[0] != width ||
        positions.ne[1] != batch || positions.ne[2] != 1 || positions.ne[3] != 1 ||
        !vector_shape(lanes) || !vector_shape(starts) || !vector_shape(ends) ||
        !vector_shape(counts)) {
        throw std::invalid_argument(
            "prepare_ragged_prefix: invalid tensor geometry"
            " src=[" + std::to_string(source.ne[0]) + "," + std::to_string(width) + "," +
                std::to_string(source.ne[2]) + "," + std::to_string(source.ne[3]) +
                "] dst=[" + std::to_string(destination.ne[0]) + "," +
                std::to_string(destination.ne[1]) + "," + std::to_string(destination.ne[2]) +
                "," + std::to_string(destination.ne[3]) + "] batch=" + std::to_string(batch) +
                " pos=[" + std::to_string(positions.ne[0]) + "," +
                std::to_string(positions.ne[1]) + "] src_dtype=" +
                std::to_string(static_cast<int>(source.dtype)) + " dst_dtype=" +
                std::to_string(static_cast<int>(destination.dtype)) +
                " lanes=" + shape_of(lanes) + " starts=" + shape_of(starts) +
                " ends=" + shape_of(ends) + " counts=" + shape_of(counts) +
                " positions=" + shape_of(positions));
    }
    if (source.data == nullptr || destination.data == nullptr || !destination.is_contiguous() ||
        !positions.is_contiguous() || positions.data == nullptr || source.nb[0] != 2 ||
        (source.nb[1] % static_cast<std::int64_t>(sizeof(uint4))) != 0 ||
        (source.nb[2] % static_cast<std::int64_t>(sizeof(uint4))) != 0 ||
        ((reinterpret_cast<std::uintptr_t>(source.data) |
          reinterpret_cast<std::uintptr_t>(destination.data)) &
         15U) != 0U) {
        throw std::invalid_argument(
            "prepare_ragged_prefix: tensors must have aligned dense-column storage");
    }
    detail::prepare_ragged_prefix_launch(source, lanes, starts, ends, destination, positions,
                                         counts, stream);
}

} // namespace ninfer::ops
