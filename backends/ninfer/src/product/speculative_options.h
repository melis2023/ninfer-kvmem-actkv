#pragma once

#include "ninfer/engine_options.h"
#include "ninfer/model_enums.h"
#include "product/option_layers.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none") { return SpeculativeBackend::None; }
    if (value == "dmtp") { return SpeculativeBackend::DMtp; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    if (value == "dspark") { return SpeculativeBackend::DSpark; }
    if (value == "dspine") { return SpeculativeBackend::DSpine; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::DMtp:
        return "dmtp";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    case SpeculativeBackend::DSpark:
        return "dspark";
    case SpeculativeBackend::DSpine:
        return "dspine";
    }
    return "unknown";
}

// --batch-draft-tokens A,B,...: the most drafts a request in a round of two requests, of three and
// so on.
[[nodiscard]] inline std::vector<std::uint32_t> parse_batch_draft_tokens(std::string_view text) {
    std::vector<std::uint32_t> drafts;
    for (std::size_t start = 0;;) {
        const std::size_t comma      = text.find(',', start);
        const std::string_view piece = text.substr(start, comma - start);
        std::uint32_t value          = 0;
        const auto [end, error] = std::from_chars(piece.data(), piece.data() + piece.size(), value);
        if (piece.empty() || error != std::errc{} || end != piece.data() + piece.size() ||
            value > 15) {
            throw std::invalid_argument("--batch-draft-tokens takes a list of 0..15");
        }
        drafts.push_back(value);
        if (comma == std::string_view::npos) { return drafts; }
        start = comma + 1;
    }
}

// Copy drafting rides along with every drafter but DMTP, DSpark and DSpine unless the command line sets
// its width (a DSpine drafter serves models whose Engines have no copy proposals). Fifteen drafts
// (SpeculativeOptions::kDefaultNgramDraftTokens) is the widest a multi-request batch verifies, so
// the default holds at any concurrency.
inline void apply_default_draft_widths(SpeculativeOptions& options, bool draft_width_explicit,
                                       bool ngram_width_explicit) noexcept {
    if (!draft_width_explicit && options.backend == SpeculativeBackend::DMtp) {
        options.draft_tokens = 7;
    }
    if (!ngram_width_explicit && options.backend != SpeculativeBackend::None &&
        options.backend != SpeculativeBackend::DMtp &&
        options.backend != SpeculativeBackend::DSpark &&
        options.backend != SpeculativeBackend::DSpine) {
        options.ngram_draft_tokens = SpeculativeOptions::kDefaultNgramDraftTokens;
    }
}

// Without --spec the Engine chooses (SpeculativeOptions::automatic), unless a drafting option
// names the backend's own settings.
inline void apply_automatic_speculation(SpeculativeOptions& options, bool backend_explicit) noexcept {
    options.automatic = !backend_explicit && options.backend == SpeculativeBackend::None &&
                        options.draft_tokens == 0;
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    // A value out of range is an error of its own option; the rest are combinations that a later
    // option layer resolves (product/option_layers.h). The floor applies to MTP the command line
    // names or the Engine chooses (no --spec), to Qwen3.8-Flash-Next's DFlash2 drafter, to DSpine
    // and to Inkling 2's DSpark drafter (the model's core refuses it where the drafter has none).
    if (options.draft_min_p && (!std::isfinite(*options.draft_min_p) ||
                                *options.draft_min_p < 0 || *options.draft_min_p > 1)) {
        throw std::invalid_argument("--draft-min-p takes a finite value in [0,1]");
    }
    if (options.draft_min_p && options.backend != SpeculativeBackend::Mtp &&
        options.backend != SpeculativeBackend::DFlash2 &&
        options.backend != SpeculativeBackend::DSpine &&
        options.backend != SpeculativeBackend::DSpark && !options.automatic) {
        throw OptionConflict({"draft-min-p", "spec"},
                             "--draft-min-p requires --spec mtp, dflash2, dspine, dspark or no "
                             "--spec");
    }
    if (options.backend == SpeculativeBackend::DSpine && options.draft_model.empty()) {
        throw OptionConflict({"spec", "draft-model"},
                             "--spec dspine requires --draft-model PATH, the DSpine drafter "
                             "artifact");
    }
    if (options.backend == SpeculativeBackend::DMtp && options.draft_model.empty()) {
        throw OptionConflict({"spec", "draft-model"}, "--spec dmtp requires --draft-model PATH");
    }
    if (!options.draft_model.empty() && options.backend != SpeculativeBackend::DSpine &&
        options.backend != SpeculativeBackend::DMtp) {
        throw OptionConflict({"draft-model", "spec"}, "--draft-model requires --spec dspine or dmtp");
    }
    if (options.draft_confidence &&
        (!std::isfinite(*options.draft_confidence) || *options.draft_confidence < 0 ||
         *options.draft_confidence > 1)) {
        throw std::invalid_argument("--draft-confidence takes a finite value in [0,1]");
    }
    if (options.draft_confidence && options.backend != SpeculativeBackend::DSpark) {
        throw OptionConflict({"draft-confidence", "spec"}, "--draft-confidence requires --spec dspark");
    }
    if (options.draft_experts && options.backend != SpeculativeBackend::DSpark) {
        throw OptionConflict({"draft-experts", "spec"}, "--draft-experts requires --spec dspark");
    }
    if (options.ngram_archive_bytes != 0 &&
        (options.ngram_draft_tokens == 0 || options.ngram_session_bytes < (1ULL << 20) ||
         options.ngram_session_bytes > options.ngram_archive_bytes)) {
        throw OptionConflict({"ngram-archive-mib", "ngram-session-mib", "ngram-draft-tokens", "spec"},
                             "ngram archive requires ngram drafting and session capacity between "
                             "1 MiB and total archive capacity");
    }
    if (options.ngram_draft_tokens != 0 &&
        (options.ngram_draft_tokens > 63 || options.ngram_min_match < 4 ||
         options.ngram_min_match > 64)) {
        throw std::invalid_argument("ngram drafting takes drafts 1..63 and match 4..64");
    }
    if (options.ngram_draft_tokens != 0 && options.backend != SpeculativeBackend::DFlash2 &&
        options.backend != SpeculativeBackend::DFlash && options.backend != SpeculativeBackend::Mtp &&
        options.backend != SpeculativeBackend::DSpine) {
        throw OptionConflict({"ngram-draft-tokens", "spec"},
                             "ngram drafting requires --spec mtp|dflash|dflash2|dspine");
    }
    if (options.draft_gemv_order && (options.backend != SpeculativeBackend::DFlash2 ||
                                     options.mtp_policy != MtpDraftPolicy::Fixed)) {
        throw OptionConflict({"draft-gemv-order", "spec", "adaptive-mtp"},
                             "--draft-gemv-order requires fixed --spec dflash2");
    }
    if (!options.batch_draft_tokens.empty() && options.backend != SpeculativeBackend::DFlash2) {
        throw OptionConflict({"batch-draft-tokens", "spec"},
                             "--batch-draft-tokens requires --spec dflash2");
    }
    if (options.draft_tree > 31) {
        throw OptionConflict({"draft-tree"}, "--draft-tree needs 1..31 nodes");
    }
    if (options.draft_tree && (options.backend != SpeculativeBackend::DFlash2 ||
                               options.mtp_policy != MtpDraftPolicy::Fixed ||
                               options.draft_min_p || options.draft_min_joint_p)) {
        throw OptionConflict({"draft-tree", "spec", "adaptive-mtp", "draft-min-p",
                              "draft-min-joint-p"},
                             "--draft-tree requires fixed --spec dflash2 without a probability floor");
    }
    if (options.draft_min_joint_p) {
        if (options.draft_min_p) {
            throw OptionConflict({"draft-min-joint-p", "draft-min-p"},
                                 "choose either a cumulative or an individual draft floor");
        }
        if (options.backend != SpeculativeBackend::DFlash2) {
            throw OptionConflict({"draft-min-joint-p", "spec"},
                                 "--draft-min-joint-p requires --spec dflash2");
        }
        if (options.mtp_policy != MtpDraftPolicy::Fixed) {
            throw OptionConflict({"draft-min-joint-p", "adaptive-mtp"},
                                 "--draft-min-joint-p conflicts with --adaptive-mtp");
        }
    }
    if (!options.draft_probes && options.backend != SpeculativeBackend::DFlash2) {
        throw OptionConflict({"draft-probes", "spec"}, "--no-draft-probes requires --spec dflash2");
    }
    if (!options.draft_probes && options.mtp_policy != MtpDraftPolicy::Fixed) {
        throw OptionConflict({"draft-probes", "adaptive-mtp"},
                             "--no-draft-probes conflicts with --adaptive-mtp");
    }
    if (options.lookup_draft_tokens > 127) {
        throw std::invalid_argument("--lookup-draft-tokens takes 1..127");
    }
    if (options.lookup_draft_tokens != 0 && options.lookup_ngram == 0) {
        throw OptionConflict({"lookup-draft-tokens", "lookup-ngram"},
                             "--lookup-draft-tokens requires --lookup-ngram");
    }
    if (options.mtp_attention_window.value_or(0) != 0 &&
        (options.backend != SpeculativeBackend::Mtp ||
         *options.mtp_attention_window < options.draft_tokens + 1)) {
        throw OptionConflict(
            {"mtp-attention-window", "spec", "draft-tokens"},
            "--mtp-attention-window requires --spec mtp and at least --draft-tokens + 1 keys");
    }
    // The Qwen3.5-core models also adapt a masked drafter's rounds and Inkling 2 its DSpark
    // drafter's; the other families' Engines refuse that themselves.
    if (options.mtp_policy != MtpDraftPolicy::Fixed && options.backend != SpeculativeBackend::Mtp &&
        options.backend != SpeculativeBackend::DFlash &&
        options.backend != SpeculativeBackend::DFlash2 &&
        options.backend != SpeculativeBackend::DSpine &&
        options.backend != SpeculativeBackend::DSpark) {
        throw OptionConflict({"adaptive-mtp", "spec"},
                             "--adaptive-mtp requires --spec mtp|dflash|dflash2|dspine|dspark");
    }
    switch (options.backend) {
    case SpeculativeBackend::None:
        // --draft-tokens sizes a drafter's rounds; a context lookup's take --lookup-draft-tokens.
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Auto) {
            throw OptionConflict({"lm-head-draft", "draft-tokens", "spec"},
                                 "--lm-head-draft, --full-draft-head and --draft-tokens require "
                                 "--spec mtp|dflash|dflash2|dspark|dspine (a context lookup's "
                                 "rounds take --lookup-draft-tokens)");
        }
        return;
    case SpeculativeBackend::Mtp:
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw OptionConflict({"spec", "draft-tokens"},
                                 std::string("--spec ") + speculative_backend_name(options.backend) +
                                     " requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DFlash2:
        // Without --draft-tokens Inkling 2's round verifies the drafter's whole block; the
        // Qwen3.5-core models and Qwen3.8-Flash-Next refuse that themselves.
        if (options.draft_tokens > 15) {
            throw OptionConflict({"spec", "draft-tokens"},
                                 "--spec dflash2 takes --draft-tokens up to 15");
        }
        return;
    case SpeculativeBackend::DSpark:
        // Without --draft-tokens a round verifies the drafter's whole block.
        if (options.draft_tokens > 15 || options.proposal_head != ProposalHead::Auto) {
            throw OptionConflict({"spec", "draft-tokens", "lm-head-draft"},
                                 "--spec dspark takes --draft-tokens up to 15 and no proposal head");
        }
        return;
    case SpeculativeBackend::DMtp:
        if (options.draft_tokens < 2 || options.draft_tokens > 7) {
            throw OptionConflict({"spec", "draft-tokens"}, "--spec dmtp requires 2 to 7 drafts");
        }
        if (options.proposal_head == ProposalHead::Optimized) {
            throw OptionConflict({"spec", "lm-head-draft"}, "DMTP requires the full target head");
        }
        return;
    case SpeculativeBackend::DSpine:
        // The model's Engine checks the drafts against the drafter's block.
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw OptionConflict({"spec", "draft-tokens"},
                                 "--spec dspine requires --draft-tokens in [1,15]");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

} // namespace ninfer::product
