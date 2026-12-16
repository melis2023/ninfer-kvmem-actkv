#pragma once

#include "models/qwen4_exp/dflash2.h"
#include "models/qwen4_exp/dmtp_model.h"

namespace ninfer::models::qwen4_exp {

// DMTP shares the block drafters' feature capture and context calls. A proposal starts inside
// the MTP chain, after its first step has produced a token and a mixed hidden column per row.
struct DmtpDrafter {
    const DmtpModel& model;
    std::vector<CyclicKVCacheLayerView> history;
    Weight embedding;
    DFlash2Head head;
    int domain;

    void materialize(const DFlash2ContextCall& call, WorkspaceArena& work,
                     cudaStream_t stream) const;
    void extend(int* ids, const Tensor& hidden, const int* frontiers, const int* lanes,
                const ops::SamplingConfig* greedy, int steps, WorkspaceArena& work,
                cudaStream_t stream) const;
    static std::size_t workspace_bytes(const DmtpModel& model, int columns, std::size_t head_bytes);
};

} // namespace ninfer::models::qwen4_exp
