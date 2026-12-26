#pragma once

#include "runtime/contract/resources.h"
#include "runtime/prefix_cache/tap_planner.h"

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/program/ngram_proposer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5 {

namespace frontend {
struct ToolCallOutputContract;
}

inline constexpr std::size_t kPreparedVisionPatchFeatures = 3ULL * 2ULL * 16ULL * 16ULL;
inline constexpr std::uint64_t kRawPatchesPerVisionToken  = 4;
// One item's execution capacity. A prompt's items pass through the Vision tower one at a time, so
// their sum is bounded only by the context and the media live-byte capacity.
inline constexpr std::uint64_t kMaximumVisionItemTokens = 16'384;
inline constexpr std::uint64_t kMaximumVisionItemRawPatches =
    kMaximumVisionItemTokens * kRawPatchesPerVisionToken;

struct PreparedMediaPayload {
    // Exact row-major BF16 input consumed by the Vision patch projection.
    std::unique_ptr<std::uint16_t[]> patches;
    std::size_t patch_elements = 0;
    // A read-only native execution slice owns its cache allocation through this reference.
    std::shared_ptr<const PreparedMediaPayload> backing;
    std::size_t backing_offset = 0;

    [[nodiscard]] std::span<std::uint16_t> mutable_span() noexcept {
        return {patches.get(), patch_elements};
    }

    [[nodiscard]] std::span<const std::uint16_t> span() const noexcept {
        if (backing) { return backing->span().subspan(backing_offset, patch_elements); }
        return {patches.get(), patch_elements};
    }
};

enum class PromptModality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct VisionGrid {
    std::int32_t temporal = 0;
    std::int32_t height   = 0;
    std::int32_t width    = 0;
};

struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct VisionItem {
    PromptModality modality = PromptModality::Image;
    VisionGrid grid;
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    // SHA-256 of the owned encoded media bytes. Grid/modality/span identity is carried
    // separately so this digest binds the content without retaining the request payload.
    std::array<std::uint8_t, 32> content_digest{};
    std::vector<double> timestamps;
    std::vector<TokenSpan> token_spans;
};

enum class RewriteCheckpointKind : std::uint8_t {
    TurnClosure,
    ResponseReplay,
};

struct RewriteCheckpointSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::uint32_t frontier     = 0;
};

struct PromptIdentity {
    bool reusable = true;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    // Exact token frontiers at which this serialization can agree with a typed rewrite captured
    // by an earlier turn. Prefill splits at these frontiers so resumed and root execution use the
    // same GDN decomposition; they are not capture requests by themselves.
    std::vector<std::uint32_t> rewrite_execution_frontiers;
};

inline constexpr std::size_t kPreparedSessionKeyCapacity = kMaximumContextCacheSessionKeyBytes;

struct PreparedSessionKey {
    std::uint16_t size = 0;
    std::array<char, kPreparedSessionKeyCapacity> bytes{};

    [[nodiscard]] std::string_view view() const noexcept { return {bytes.data(), size}; }

    [[nodiscard]] friend bool operator==(const PreparedSessionKey&,
                                         const PreparedSessionKey&) noexcept = default;
};

struct PreparedCacheOpportunity {
    PromptCacheMarkerKind kind       = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
    std::uint32_t frontier           = 0;
    std::uint32_t input_order        = 0;

    [[nodiscard]] friend bool operator==(PreparedCacheOpportunity,
                                         PreparedCacheOpportunity) noexcept = default;
};

struct PreparedContextCache {
    std::optional<PreparedSessionKey> session_key;
    runtime::RetentionClass retention = runtime::RetentionClass::RecentPrivate;
    std::vector<PreparedCacheOpportunity> opportunities;
    // Controls replacement of a named SessionIndex entry, not anonymous source ownership.
    bool update_session_index = true;
};

struct PrepareStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::uint64_t attention_pairs        = 0; // Informational; not enforced against any budget.
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
    std::size_t sampled_tokens           = 0;
};

// Prompt boundary facts for hybrid prefix-cache tap placement
// (docs/maintainer/hybrid-prefix-cache-spec.md §7.1). Frontiers are exact token positions.
struct PreparedTapHints {
    std::vector<runtime::prefix_cache::TapHint> hints;
    // CacheRetentionHint::Disposable: no request continues this one, so it supersedes nothing it
    // resumed from (docs/maintainer/hybrid-prefix-cache-spec.md §9.3).
    bool disposable = false;
};

struct PreparedPromptData {
    // Proposal-only sources, never part of target tokens, positions or cache identity.
    std::vector<std::vector<TokenId>> ngram_sources;
    std::vector<TokenId> ngram_boundaries;
    std::vector<NgramSourceView> ngram_archive_sources;
    std::shared_ptr<const NgramSnapshot> ngram_snapshot;
    // The build of the request's live ngram index over token_ids and ngram_sources, present
    // whenever ngram drafting is enabled and the prompt was prepared for a drafting request.
    // Preparation starts it; admission moves it into the request, whose first proposal waits for
    // it.
    std::shared_ptr<detail::NgramIndexBuild> ngram_index;
    // How the tokenizer writes numbers, for a context lookup's rows (runtime::SeriesDraft).
    std::shared_ptr<const runtime::DigitTokens> digits;
    // Hybrid prefix-cache lookup keys over token_ids (program/prefix/block_keys.h): one chained
    // hash per full 64-token block and, with media, one cumulative Vision key per block.
    std::vector<std::uint64_t> block_hashes;
    std::vector<std::uint64_t> block_extras;
    std::vector<TokenId> token_ids;
    // Exact token range from frontend provenance. Absent means no trusted query;
    // retrieval keeps its recency fallback. Raw token input explicitly uses all rows.
    std::optional<TokenSpan> memory_query;
    // First real user content and the declared tool-definition union. KVMem structural pins
    // use these spans; an absent span falls back to the positional sink.
    std::optional<TokenSpan> first_user_region;
    std::optional<TokenSpan> tools_region;
    // Tool-call arguments of the action that opened the current tool continuation. Set only
    // when the last message is a tool result; KVMem scores history against this span.
    std::optional<TokenSpan> action_query;
    // Proven message boundary before a transient generation header; zero uses all input.
    std::uint32_t memory_input_end = 0;
    std::uint32_t memory_root_end = 0;

    std::vector<std::uint8_t> token_types;
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    // One immutable payload per Vision item, in the same order as vision_items.
    std::vector<std::shared_ptr<const PreparedMediaPayload>> media_payloads;
    std::vector<VisionItem> vision_items;
    PromptIdentity identity;
    PreparedContextCache context_cache;
    PreparedTapHints tap_hints;
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output;
    std::string assistant_continuation;
    bool starts_in_reasoning   = false;
    bool model_opens_reasoning = false;
    std::int32_t memory_think_open = -1, memory_think_close = -1;
    std::vector<TokenSpan> memory_messages;
    // Recent tool-call/result message spans. KVMem pins the tail of this list so the model keeps
    // seeing the last working tool name and call shape even when the budget evicts history.
    // Errors and successful write/edit results are pinned separately: an edit failure must stay
    // visible, or the model re-reads the same large file and repeats the same edit.
    enum class ToolMessageKind : std::uint8_t {
        Call,
        Result,
        Error,
        Mutation,
        Read,
    };
    struct ToolMessageSpan {
        TokenSpan span;
        ToolMessageKind kind = ToolMessageKind::Result;
        std::string file_key;
        // Lower-case tool name. WorkBuddy sends Read/Edit/Write while dsh sends
        // read/edit/write, so classification and de-duplication normalize it.
        std::string tool_name;
    };
    std::vector<ToolMessageSpan> memory_tool_messages;
    // Recent successful tool results, one per (tool, file). Kept separately from
    // the ordinary recent-message list so a WorkBuddy-style Read storm cannot
    // evict the record of what has already been loaded successfully.
    std::vector<ToolMessageSpan> memory_tool_successes;
    PrepareStats prepare;
    std::string graft_name;
    std::uint32_t graft_frontier = 0;
    // The request's scale for each loaded LoRA adapter (frontend/steering.h), zero past them, and
    // what the scales add to the prompt's cache identity: zero when every scale is zero.
    std::array<float, kMaximumLoraAdapters> lora_scales{};
    std::array<std::uint64_t, 2> lora_key{};
    // A chat request with thinking off on a model whose loop adapter contrasts its last pass: it
    // runs without LoopCD-Hidden, which lora_key carries.
    bool loop_cd_off = false;
    PreparedPrompt::ReplyKeeper reply_keeper;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }

    // Payload slots remain indexed one-to-one with vision_items for the lifetime of the prompt.
    // Releasing host storage must not destroy that structural identity while a Vision prefill
    // session can still revisit the same item in a later Text chunk.
    void release_all_media_payloads() noexcept {
        for (auto& payload : media_payloads) { payload.reset(); }
    }
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace ninfer::models::qwen3_5
