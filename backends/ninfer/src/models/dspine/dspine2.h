#pragma once

// DSpine2 (Qwen4DSpine2DraftModel, config version 2): the Qwen4 draft block whose five layers
// read the target's QSA pages through a QSA reader, mix a QSP bridge hop after every layer but
// the last, run a CLSM Gated DeltaNet reader on three of them, and finish with a Causal Tail
// Corrector that walks the target's LM head seven times.
//
// One anchor conditions seven proposal rows. Only verified target columns advance state.

#include "core/arena.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/dspine/model.h"
#include "ninfer/ops/sampling.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>

namespace ninfer::models::dspine {

// What the DSpine2 drafter reads of the Qwen4 target besides its weights: token rows, the head
// rows, the QSA reader's pages and the GDN reader's states, and the per-request state the
// executor commits between rounds.
struct DSpine2Target {
    std::uint32_t hidden = 0, vocab = 0, layers = 0;
    std::int32_t domain = 0;
    // Token embedding rows and output head rows (row v token v): the target's embedding table
    // and its head as BF16 [hidden, vocab].
    const Weight* embed   = nullptr;
    const Tensor* lm_head = nullptr;
    // Optional quantized RowSplit copies of the head rows: Q4_G64_FP16 or Q8_G32_FP16.
    Weight head_q8{};
    Weight head_q4{};
    // The token rows as a plain BF16 matrix [hidden, vocab] for gather kernels (the QSP's
    // weighted gather reads them; `embed` serves ops::embedding).
    const Tensor* embed_rows = nullptr;
    // Optional quantized RowSplit copies of the token rows for the bridge's weighted gathers.
    Weight embed_q8{};
    Weight embed_q4{};

    // The QSA reader's source per drafter layer: its target QSA layer's per-token KV pages
    // [head_dim, page_tokens, kv_heads, pages] and the sequence's page table.
    struct Qsa {
        Tensor k_pages, v_pages, k_scale, v_scale;
        Tensor block_table; // I32 [entries]
        std::int32_t page_tokens = 0, kv_heads = 0, head_dim = 0;
    };

    std::array<Qsa, 8> qsa{};
    std::uint32_t qsa_layers = 0;

    // The GDN reader's source per drafter layer that runs one: its target layer's recurrent
    // states FP32 [128, 128, value_heads, slots] and convolution windows
    // [channels, width, slots] of the rank's pool.
    struct Gdn {
        Tensor recurrent, conv;
        std::int32_t value_heads = 0;
    };

    std::array<Gdn, 8> gdn{};
    // Per-request state, one row a request of the executor's sequences.
    std::uint32_t requests = 0;
    Tensor h_prev;     // BF16 [requests, hidden]
    Tensor aux_prev;   // BF16 [requests, 5, hidden]
    Tensor selections; // I32 [512,5,columns], saved before indexer scratch is reused
    // Last three committed inputs to target layers 34 and 38, before projection.
    std::array<Tensor, 2> bnd_x;
    Tensor bnd_valid;
    Tensor qsa_slots; // I32 [5, requests, 2048]
    Tensor qsa_cnts;  // I32 [5, requests]
};

// Target features: five auxiliary reads, two GDN inputs and the final hidden state.
struct DSpine2ContextCall {
    Tensor features;  // BF16 [taps * H, W, B]
    Tensor positions; // I32 [W, B]
    Tensor counts;    // I32 [B]
    Tensor lanes;     // I32 [B]
    std::uint32_t min_count = 0, max_count = 0;
};

// One proposal round: `batch` requests, each anchoring at `anchors[b]` at position
// `frontiers[b]`, with `valid_columns[b]` live block columns.
struct DSpine2ProposalCall {
    Tensor anchors;                               // I32 [B]
    Tensor frontiers;                             // I32 [B]
    Tensor valid_columns;                         // I32 [B]
    Tensor lanes;                                 // I32 [B]
    const ops::SamplingConfig* configs = nullptr; // device [B]
    std::int32_t batch = 0, width = 0;
    Tensor drafts;     // I32 [K, B]
    Tensor candidates; // I32 [1024, K, B]
    Tensor proposal_q; // FP32 [1024, K, B]
    Tensor confidence; // FP32 [K, B]
    bool coupled = false;
};

class DSpine2Runtime {
public:
    DSpine2Runtime(const Model& model, DSpine2Target target, std::uint32_t max_context,
                   std::int32_t max_batch, std::int32_t max_width);
    ~DSpine2Runtime();
    DSpine2Runtime(const DSpine2Runtime&)            = delete;
    DSpine2Runtime& operator=(const DSpine2Runtime&) = delete;

    void materialize(const DSpine2ContextCall& call, WorkspaceArena& work,
                     cudaStream_t stream) const;
    void propose(const DSpine2ProposalCall& call, WorkspaceArena& work, cudaStream_t stream) const;
    // The target's resources once they exist (they are allocated after the drafter): replaces
    // the target this runtime was built with.
    void bind(DSpine2Target target);
    [[nodiscard]] std::size_t derived_bytes() const noexcept;
    [[nodiscard]] static std::size_t context_workspace_bytes(const Model& model, std::int32_t width,
                                                             std::int32_t batch);
    [[nodiscard]] static std::size_t
    proposal_workspace_bytes(const Model& model, std::int32_t width, std::int32_t batch);

private:
    struct Plan;
    const Model& model_;
    DSpine2Target target_;
    std::unique_ptr<Plan> plan_;
    std::uint32_t max_context_ = 0;
    std::int32_t max_batch_ = 0, max_width_ = 0;
};

} // namespace ninfer::models::dspine
