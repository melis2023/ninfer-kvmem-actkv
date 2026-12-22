#pragma once
// The Engine core of a Flint (FlintForCausalLM) artifact. The model family has its own load and
// execution (models/flint) and serves prompts through the shared frontend in its Flint dialect.
//
// Up to max_concurrency requests run at once, each on its own executor sequence, admitted in FIFO
// order. A prompt is prefilled in chunks, one request at a time; between its chunks every decoding
// request advances one token, all of them in one batched pass. With the context cache on, a
// sequence keeps its state when its request ends, and a snapshot of its sliding-window rings where
// the prompt's last user turn closes: a later prompt that starts with what the sequence holds, or
// with the prompt up to that point, resumes there instead of prefilling it again. What a sequence
// holds before another request takes it, and its state at the end of a prompt's shared prefixes
// (the leading system messages and tool declarations, a declared cache boundary), go to images in
// pinned host memory within --host-cache-mib; a prompt on any sequence resumes from the longest
// image it starts with, including one stored while it waited for its first prompt chunk.
//
// With --lookup-ngram, a request whose last tokens appeared earlier in its sequence verifies what
// followed them then (up to --draft-tokens) after its next token in one pass; the acceptance keeps
// drafts while they equal the request's own keyed draw, so the output is plain decoding's.
#include "runtime/engine/sequence_core.h"
#include "core/device.h"
#include "models/flint/executor.h"
#include "models/flint/model.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/observability/resources.h"
#include "ninfer/observability/snapshot.h"
#include "ninfer/request.h"
#include "ninfer/types_fwd.h"
#include "runtime/contract/request.h"
#include "runtime/engine/session_slot_record.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <span>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::runtime {

struct FlintInstance {
    static constexpr auto family = "flint";
    using Executor               = models::flint::Executor;
    using Snapshot               = models::flint::SequenceSnapshot;
    using Image                  = models::flint::SequenceImage;
    using Piece                  = models::flint::PromptPiece;

    std::string draft_identity() const {
        return model->dspine() ? "-dspine" + model->dspine()->artifact_hex() : std::string();
    }

    std::uint64_t draft_bytes() const {
        return model->dspine() ? model->dspine()->device_bytes() : 0;
    }

    std::unique_ptr<models::flint::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<models::flint::Executor> executor;
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    // --expert-profile-out: the routing profile written at request boundaries.
    std::filesystem::path record_profile;
};

struct ConstructedFlint {
    std::unique_ptr<FlintInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_flint_artifact(const std::filesystem::path& path);
[[nodiscard]] ConstructedFlint construct_flint(const EngineOptions& options, DeviceContext& device);

using FlintCore = SequenceCore<FlintInstance>;

} // namespace ninfer::runtime
