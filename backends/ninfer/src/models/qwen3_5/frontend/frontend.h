#pragma once

#include "ninfer/base.h"
#include "ninfer/observability/resources.h"
#include "ninfer/request.h"
#include "ninfer/types_fwd.h"
#include "models/qwen3_5/ngram.h"
#include "models/qwen3_5/frontend/graft.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/registry.h"
#include "runtime/contract/request.h"
#include "runtime/contract/series_draft.h"
#include "runtime/contract/vision_embedding_cache.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5 {

struct Steering;

[[nodiscard]] ModelSamplingDefaults default_sampling(Architecture architecture);

struct FrontendOptions {
    std::filesystem::path chat_template_path;
    // Receives the startup diagnostics of the frontend; read only while it is constructed.
    const DiagnosticObserver* diagnostics = nullptr;
    Architecture architecture              = Architecture::Qwen3_5;
    bool vision_enabled                    = true;
    std::uint32_t max_context              = 2'048;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    // Largest merged-token count one media item may occupy; larger media is downscaled at
    // preprocessing instead of being rejected. Zero leaves the artifact's pixel ceilings.
    std::uint32_t vision_max_merged_tokens = 16384;
    bool vision_adaptive_video             = false;
    // End-of-thinking message injected when a request hits its thinking budget. Empty
    // preserves the built-in canonical control suffix; a message lacking the canonical
    // </think> close serialization gets it appended at startup.
    std::string thinking_budget_message;
    // Derive proposal-only ngram sources from tool results, and bind requests to the
    // cross-request archive.
    bool ngram_sources_enabled = false;
    bool ngram_archive_enabled = false;
    // Engine-automatic long anchors: when nonzero, preparation synthesizes PrivateLongAnchor
    // opportunities at up to this many message boundaries, walking back from the prompt end on a
    // geometrically widening grid, so a later history rewrite diverging there resumes from the
    // retained anchor instead of root. The Engine may raise it after startup through
    // Frontend::publish_long_anchor_limit.
    std::uint32_t automatic_long_anchors = 0;
    // Minimum token gap between consecutive automatic anchors (and between the prompt end and the
    // first one), doubling per anchor; 0 anchors every one of the last boundaries.
    std::uint32_t long_anchor_min_spacing_tokens = 0;
    // When nonzero, preparation proposes a PrivateLongAnchor at every multiple of this many tokens
    // strictly inside the prompt (ContextCacheOptions::progress_anchor_tokens).
    std::uint32_t progress_anchor_tokens = 0;
    // Hidden prompt prefixes a request may select through PromptOptions::graft.
    std::vector<PromptGraft> grafts;
    // The loaded LoRA adapters and control vectors; null without either. A request's
    // PromptOptions::lora scales the adapters.
    std::shared_ptr<const Steering> steering;
    // The model's loop adapter contrasts its last pass (LoopCD-Hidden): a chat prompt with
    // thinking off runs without it (PreparedPromptData::loop_cd_off).
    bool loop_cd = false;
};

struct FrontendResources;
struct PreparedPromptData;
struct PreparedMediaPayload;
class Frontend;
class FrontendTestAccess;
class PreparedPromptAccess;
class PreparedPrompt;

// Engine::submit_branches: prompts that share a prefix, split into that prefix and each prompt's
// own tokens.
struct BranchedPrompt;

// The prefix ends at the deepest explicit cache boundary of the first prompt inside the tokens all
// prompts share, or where they stop agreeing when there is none, and leaves every prompt at least
// one token of its own. It carries the first prompt's cache hints, taps, identity and graft up to
// there, so the cache serves and keeps it as it would that prompt's. Prompts with media are
// refused.
[[nodiscard]] BranchedPrompt split_branches(std::vector<PreparedPrompt> prompts);

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] std::unique_ptr<NgramArchive::Request> bind_ngram(NgramArchive& archive,
                                                                    const NgramSessionHints& hints);
    // Keeps the reply's tokens for the prompts that repeat it (ContextCacheHints::
    // keep_sampled_tokens). Empty when the prompt keeps none; the prompt gives it up.
    using ReplyKeeper = std::function<void(std::span<const TokenId>)>;
    [[nodiscard]] ReplyKeeper take_reply_keeper() noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class FrontendTestAccess;
    friend class PreparedPromptAccess;
    friend BranchedPrompt split_branches(std::vector<PreparedPrompt> prompts);
};

struct BranchedPrompt {
    PreparedPrompt prefix;
    // Each prompt's tokens after the prefix, in order; none is empty.
    std::vector<std::vector<TokenId>> suffixes;
};

class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt
    prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity = true,
                   bool anchor_prompt_end = false, bool speculative_drafting = true,
                   const std::optional<std::vector<LoraScale>>& lora = std::nullopt) const;
    [[nodiscard]] PreparedPrompt append_read_tokens(PreparedPrompt prompt,
                                                    std::span<const TokenId> tokens) const;
    // A copy of `prompt` followed by `generated`, the tokens a request generated after it, for the
    // request to run again from there (a banned-word rewind). It keeps the prompt's media, cache
    // hints and drafting sources, takes the n-gram archive view of `archive` (the request's
    // binding, or null), and adds a resume point at its own end.
    [[nodiscard]] PreparedPrompt continue_prompt(const PreparedPrompt& prompt,
                                                 std::span<const TokenId> generated,
                                                 const NgramArchive::Request* archive) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text,
                                                     bool parse_special = true) const;
    [[nodiscard]] std::string token_bytes(TokenId token) const;
    // How the tokenizer writes numbers, for the drafting of a table's rows (SeriesDraft).
    [[nodiscard]] const runtime::DigitTokens& digit_tokens() const;
    // The public record of a raw logprob record: the bytes of its token and of each alternative,
    // and its typed readout.
    [[nodiscard]] TokenLogprob token_logprob(const runtime::RawTokenLogprob& raw) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    // Forgets the prepared media and the tokens of earlier replies.
    void clear_caches() const noexcept;
    // Borrowed from the model frontend; the executor does not own it.
    [[nodiscard]] runtime::VisionEmbeddingCache* vision_embedding_cache() const noexcept;
    // Request-owned temporary BF16 output; no eviction or blocking on the media budget.
    [[nodiscard]] std::shared_ptr<PreparedMediaPayload>
    try_allocate_vision_output(std::size_t elements) const;
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output               = {},
                        const ThinkingControlOptions& thinking    = {},
                        const StructuredOutputOptions& structured = {},
                        std::span<const std::string> bad_words    = {},
                        std::span<const std::string> banned_scripts = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    // Publishes the resolved long-anchor count. Startup builds the frontend before the sequence
    // plan exists, so the Engine hands the host-cache-resolved value to the grid the capture path
    // will create checkpoints for, before any request is prepared.
    void publish_long_anchor_limit(std::uint32_t anchors) noexcept;
    [[nodiscard]] const std::vector<PromptGraft>& grafts() const noexcept;
    [[nodiscard]] std::uint32_t thinking_control_token_count() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend class FrontendTestAccess;
    friend Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);

// Muse Glimmer 1.5's media bounds from its processor_config.json, within a bound of prompt
// positions an item takes (0: none): the cells of the largest image and of a video's largest pair
// of frames, as the frontend prepares them.
struct MuseMediaCells {
    std::uint32_t image = 0, frame = 0;
};
[[nodiscard]] MuseMediaCells muse_media_cells(const FrontendResources& resources,
                                              std::uint32_t bound);

} // namespace ninfer::models::qwen3_5
