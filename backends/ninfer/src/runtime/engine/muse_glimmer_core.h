#pragma once
// The Engine core of a Muse Glimmer (MuseGlimmerForCausalLM) artifact. The model family has its own
// load and execution (models/muse_glimmer) and serves prompts through the shared frontend in its
// ATEM dialect.
//
// Up to max_concurrency requests run at once, each on its own executor sequence, admitted in FIFO
// order. A prompt is prefilled in chunks, one request at a time; between its chunks every decoding
// request advances one token, all of them in one batched pass. With the context cache on, a
// sequence keeps its state when its request ends, and a snapshot of its sliding-window rings where
// the prompt's last user turn closes; whole state images go to pinned host memory within
// --host-cache-mib (context_image_store.h).
//
// With --spec dflash2 the artifact's DFlash2 drafter proposes up to --draft-tokens a round; with
// --lookup-ngram a request whose last tokens appeared earlier in its sequence verifies what followed
// them then. The acceptance keeps drafts while they equal the request's own keyed draw, so the
// output is plain decoding's.
#include "core/device.h"
#include "models/muse_glimmer/executor.h"
#include "models/muse_glimmer/model.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/sequence_core.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

namespace ninfer::runtime {

struct MuseGlimmerInstance {
    static constexpr auto family = "muse_glimmer";
    // The generic context image store keeps this family's KVMem conversations as bounded
    // retained session snapshots (--kvmem-sessions).
    static constexpr bool kvmem_session_history = true;
    using Executor               = models::muse_glimmer::Executor;
    using Snapshot               = models::muse_glimmer::SequenceSnapshot;
    using Image                  = models::muse_glimmer::SequenceImage;
    using Piece                  = models::muse_glimmer::PromptPiece;

    using ImageHeader = LoraImageHeader<Image>;

    // A state image holds the drafter's lane when the drafter runs.
    std::string draft_identity() const {
        return executor && executor->draft_tokens() > 0 ? "-dflash2" : std::string();
    }

    // DFlash2 loads through the model binder. Its allocations already contribute
    // to device_bytes(0), so there are no external drafter weights to add.
    std::uint64_t draft_bytes() const { return 0; }

    std::unique_ptr<models::muse_glimmer::Model> model;
    // Draft widths a lone request's adaptive rounds step over, first to last (none where last is
    // below first).
    std::pair<std::uint32_t, std::uint32_t> costly_drafts{1, 0};
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::uint32_t capacity             = 0;
    std::size_t free_after_weights     = 0;
    std::size_t free_after_startup     = 0;
    // No routed experts: no routing profile is ever written.
    std::filesystem::path record_profile;
    std::vector<float> default_lora;
    std::array<std::uint64_t, 2> default_lora_key{};
};

struct ConstructedMuseGlimmer {
    std::unique_ptr<MuseGlimmerInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_muse_glimmer_artifact(const std::filesystem::path& path);
// What `--embedding-residency auto` selects for that artifact (muse_glimmer::host_embedding_suits).
[[nodiscard]] bool muse_glimmer_host_embedding(const std::filesystem::path& path);
[[nodiscard]] ConstructedMuseGlimmer construct_muse_glimmer(const EngineOptions& options,
                                                            DeviceContext& device);

using MuseGlimmerCore = SequenceCore<MuseGlimmerInstance>;

} // namespace ninfer::runtime
