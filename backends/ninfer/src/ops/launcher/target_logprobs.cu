// Implements: include/ninfer/ops/target_logprobs.h
// Match: wrapper-validated contiguous tensors and valid vocabulary rows.
// Algorithm assumptions: one independent CTA per column, 1,024 threads for few columns; no global
// workspace.
#include "ops/launcher/target_logprobs.h"

#include "core/device_launch.h"
#include "ops/kernel/target_logprobs.cuh"

namespace ninfer::ops::detail {

void target_logprobs_launch(const Tensor& logits, const Tensor& target_ids, std::int32_t valid_rows,
                            Tensor& output, cudaStream_t stream) {
    const auto columns = static_cast<unsigned int>(logits.ne[1]);
    const auto launch  = [&]<typename Logit>() {
        const auto* data    = static_cast<const Logit*>(logits.data);
        const auto* targets = static_cast<const std::int32_t*>(target_ids.data);
        auto* result        = static_cast<float*>(output.data);
        // A few columns (draft confidences, a verification's tokens) leave most SMs idle: each
        // column's CTA takes the widest block so that its reads and exponentials overlap.
        if (columns <= static_cast<unsigned int>(kTargetLogprobsWideColumns)) {
            target_logprobs_kernel<kTargetLogprobsWideBlock, Logit>
                <<<columns, kTargetLogprobsWideBlock, 0, stream>>>(data, targets, result, valid_rows,
                                                                   logits.ne[0]);
        } else {
            target_logprobs_kernel<kTargetLogprobsBlock, Logit>
                <<<columns, kTargetLogprobsBlock, 0, stream>>>(data, targets, result, valid_rows,
                                                               logits.ne[0]);
        }
    };
    if (logits.dtype == DType::FP32) {
        launch.template operator()<float>();
    } else {
        launch.template operator()<__nv_bfloat16>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
