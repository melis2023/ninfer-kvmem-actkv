#include "models/qwen3_5/frontend/output_session.h"
#include "text/structured_output.h"
#include "text/bad_words.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/deepseek_output.h"
#include "models/qwen3_5/frontend/flint_output.h"
#include "models/qwen3_5/frontend/gemma_output.h"
#include "models/qwen3_5/frontend/hy4_output.h"
#include "models/qwen3_5/frontend/inkling_output.h"
#include "models/qwen3_5/frontend/mistral5_output.h"
#include "models/qwen3_5/frontend/muse_output.h"
#include "models/qwen3_5/frontend/reasoning_loop.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/unicode.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5 {
namespace {
namespace fi                                = frontend;
constexpr std::string_view kThinkClose      = "</think>";
constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";
// A close marker and a line break: the reasoning channel closes at once.
constexpr std::string_view kReasoningClose = "</think>\n";

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

void append_delta(PublishedOutput& output, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!output.empty() && output.back().channel == channel) {
        output.back().text += text;
    } else {
        output.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

std::string consume_generated_utf8(std::string& pending) {
    std::string decoded;
    decoded.reserve(pending.size());
    std::size_t offset = 0;
    while (offset < pending.size()) {
        const auto lead    = static_cast<unsigned char>(pending[offset]);
        std::size_t length = 0;
        if (lead <= 0x7fU) {
            decoded.push_back(pending[offset]);
            ++offset;
            continue;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length = 2;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length = 3;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length = 4;
        } else {
            decoded.append(kUtf8Replacement);
            ++offset;
            continue;
        }

        bool malformed = false;
        for (std::size_t index = 1; index < length; ++index) {
            if (offset + index >= pending.size()) {
                pending.erase(0, offset);
                return decoded;
            }
            const auto byte      = static_cast<unsigned char>(pending[offset + index]);
            unsigned int minimum = 0x80U;
            unsigned int maximum = 0xbfU;
            if (index == 1) {
                if (lead == 0xe0U) {
                    minimum = 0xa0U;
                } else if (lead == 0xedU) {
                    maximum = 0x9fU;
                } else if (lead == 0xf0U) {
                    minimum = 0x90U;
                } else if (lead == 0xf4U) {
                    maximum = 0x8fU;
                }
            }
            if (byte < minimum || byte > maximum) {
                // Replace one maximal subpart. The first byte that cannot continue this sequence
                // is deliberately left for the next iteration, so valid following text is kept.
                decoded.append(kUtf8Replacement);
                offset += index;
                malformed = true;
                break;
            }
        }
        if (malformed) { continue; }

        decoded.append(pending, offset, length);
        offset += length;
    }
    pending.clear();
    return decoded;
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker,
                                  bool allow_complete = false) {
    const std::size_t maximum = std::min(text.size(), marker.size());
    for (std::size_t size = maximum; size != 0; --size) {
        if (!allow_complete && size == marker.size()) { continue; }
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

// The model serializes its reasoning close as "\n</think>\n\n", so only a line break confirms a
// marker. Prose that quotes the marker ("the </think> tag") goes on along the same line.
constexpr bool is_close_separator(char byte) noexcept { return byte == '\r' || byte == '\n'; }

struct ReasoningCloseScan {
    std::size_t close   = std::string::npos; // where the reasoning ends
    std::size_t content = std::string::npos; // where the content starts
    std::size_t hold    = 0;
};

// Generated prose can quote the close marker while discussing the protocol, so a marker counts as
// the reasoning close only when it is followed by a line break, or by the implicit end of the
// turn. A marker inside quoted text is followed by a space, punctuation or an escaped newline and
// stays in the reasoning channel. Markers at the end of the available bytes stay pending until
// their following byte arrives, which keeps a quoted marker from closing the channel across a
// token round. Under a grammar (`exact`) the reasoning text excludes the marker, so its first
// occurrence is the close whatever follows it. Where that grammar also ends the reasoning at a tool
// call, the call's opener (`call`, else empty) closes it too and stays in the content.
ReasoningCloseScan scan_reasoning_close(std::string_view text, bool exact, std::string_view call,
                                        bool implicit_end) {
    const auto close_at = [](std::size_t marker) {
        return ReasoningCloseScan{.close = marker, .content = marker + kThinkClose.size()};
    };
    if (exact) {
        const std::size_t marker = text.find(kThinkClose);
        const std::size_t opener = call.empty() ? std::string_view::npos : text.find(call);
        if (opener < marker) { return ReasoningCloseScan{.close = opener, .content = opener}; }
        if (marker != std::string_view::npos) { return close_at(marker); }
        std::size_t hold = longest_suffix_prefix(text, kThinkClose);
        if (!call.empty()) { hold = std::max(hold, longest_suffix_prefix(text, call)); }
        return ReasoningCloseScan{.hold = hold};
    }
    std::size_t search = 0;
    for (;;) {
        const std::size_t marker = text.find(kThinkClose, search);
        if (marker == std::string_view::npos) { break; }
        const std::size_t after = marker + kThinkClose.size();
        if (after == text.size()) {
            if (implicit_end) { return close_at(marker); }
            return ReasoningCloseScan{.hold = text.size() - marker};
        }
        if (is_close_separator(text[after])) { return close_at(marker); }
        search = after;
    }
    return ReasoningCloseScan{.hold = longest_suffix_prefix(text, kThinkClose, true)};
}

template <std::size_t Size>
consteval std::array<std::size_t, Size> make_prefix_failure_table(std::string_view pattern) {
    std::array<std::size_t, Size> failure{};
    for (std::size_t index = 1; index < Size; ++index) {
        std::size_t matched = failure[index - 1U];
        while (matched != 0 && pattern[index] != pattern[matched]) {
            matched = failure[matched - 1U];
        }
        if (pattern[index] == pattern[matched]) { ++matched; }
        failure[index] = matched;
    }
    return failure;
}

// The end of a prompt-opened reasoning block in the model's output, where the history the
// template renders gains an execution boundary: the canonical close serialization, or the model's
// close token where that token alone closes the reasoning (Qwen4's compact layout, DeepSeek's).
struct PrefixExecutionTracker {
    static constexpr std::string_view kBoundary = fi::kCanonicalReasoningCloseSerialization;
    static constexpr auto kFailure = make_prefix_failure_table<kBoundary.size()>(kBoundary);

    // Returns the byte offset immediately after the first completed boundary in this token.
    [[nodiscard]] std::optional<std::size_t> feed(TokenId token, std::string_view bytes) noexcept {
        if (!tracking) { return std::nullopt; }
        if (close_token) {
            if (token != *close_token) { return std::nullopt; }
            tracking = false;
            return bytes.size();
        }
        for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
            const char byte = bytes[offset];
            while (matched != 0 && byte != kBoundary[matched]) { matched = kFailure[matched - 1U]; }
            if (byte == kBoundary[matched]) { ++matched; }
            if (matched != kBoundary.size()) { continue; }
            tracking = false;
            matched  = 0;
            return offset + 1U;
        }
        return std::nullopt;
    }

    std::size_t matched = 0;
    bool tracking       = false;
    std::optional<TokenId> close_token;
};

// A content token's logprob record, held until the content channel publishes the token's first
// byte, so that a record never precedes its text and a stop string's cut drops the records of the
// bytes it removes.
struct HeldLogprob {
    TokenLogprob record;
    std::uint64_t start = 0; // the token's first byte in content-channel bytes
};

struct DecoderState {
    std::string utf8_pending;
    std::string think_marker_pending;
    // Gemma: inside a channel's header (`thought\n` after <|channel>), and its bytes so far.
    bool gemma_header = false;
    std::string gemma_header_text;
    // Inkling: the kind of block being read.
    fi::InklingBlock inkling_block = fi::InklingBlock::None;
    // Muse: the kind of message being read, its header's bytes so far, and whether a content
    // message opened before (a later one is set apart from it).
    fi::MuseBlock muse_block = fi::MuseBlock::None;
    std::string muse_header;
    bool muse_content_seen = false;
    std::array<std::string, 2> stop_pending;
    bool in_reasoning              = false;
    // A grammar constrains the output: the first close marker ends the reasoning.
    bool exact_close               = false;
    // The call opener that grammar lets end the reasoning without a close marker, else empty.
    std::string_view reasoning_call;
    bool strip_content_leading     = false;
    bool terminal                  = false;
    std::uint64_t decoded_bytes    = 0;
    std::uint32_t reasoning_tokens = 0;
    std::optional<std::uint32_t> matched_stop_order;
    // Generated tokens fed so far, and how many of them had been fed when no byte was last held
    // back (a partial code point, a possible close marker, a possible stop string): a stop
    // string's cut lies in a later token.
    std::uint32_t tokens_fed   = 0;
    std::uint32_t clean_tokens = 0;
    // Bytes fed to the content channel after the leading-whitespace strip, and the part of them
    // published; the difference is held for a possible stop string.
    std::uint64_t content_fed       = 0;
    std::uint64_t content_published = 0;
    // A byte other than white space reached the content channel: the answer has begun.
    bool content_started = false;
    // Open tool-call tracking (when tools are declared and output is not raw): suppresses caller
    // stop strings inside an open tool call and exposes `in_tool_call()` for penalty exemption.
    bool in_tool_call = false;
    std::string tool_tag_pending;
    fi::MarkdownCodeTracker tool_markdown_code;
    std::vector<HeldLogprob> held_logprobs;
    // Records of content tokens whose bytes still wait in utf8_pending for the rest of a code point.
    std::vector<TokenLogprob> utf8_logprobs;
};

struct ToolCallGuard {
    std::string_view open_tag;
    // Empty where nothing closes a call: Mistral 5's calls run to the end of the turn.
    std::string_view close_tag;
    bool respect_markdown_code = false;

    [[nodiscard]] bool active() const noexcept { return !open_tag.empty(); }
};

bool is_preserved_tool_markup(bool qwen_tools, bool flint_tools, bool mistral5_tools,
                              std::string_view token_bytes) {
    if (qwen_tools) { return fi::is_qwen_call_delimiter(token_bytes); }
    if (mistral5_tools) {
        return token_bytes == fi::kMistral5CallOpen || token_bytes == fi::kMistral5Arguments ||
               token_bytes == fi::kMistral5CallId;
    }
    if (flint_tools) {
        return token_bytes == fi::kFlintCallOpen || token_bytes == fi::kFlintCallClose ||
               token_bytes == fi::kFlintKeyOpen || token_bytes == fi::kFlintKeyClose ||
               token_bytes == fi::kFlintValueOpen || token_bytes == fi::kFlintValueClose;
    }
    return false;
}

struct SemanticThinkingState {
    std::optional<std::uint32_t> budget;
    std::string close_pending;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool in_reasoning                   = false;
    bool exact_close                    = false;
    std::string_view reasoning_call;
    bool control_pending                = false;
    bool applied                        = false;
    // Reasoning-loop guard: the words of the round being previewed (the committed history lives in
    // OutputSession::Impl, outside the per-round copy), a word cut by the last token, the recent
    // reasoning the periodic-tail check reads, the next check and what fired.
    ReasoningLoopAction loop = ReasoningLoopAction::Off;
    std::string loop_partial;
    std::string loop_tail;
    std::vector<std::uint64_t> loop_round;
    std::uint32_t loop_next_check      = kLoopCheckTokens;
    bool loop_detected                 = false;
    std::uint32_t loop_thinking_tokens = 0;
    float loop_coverage                = 0.0F;
    // The caller's answer-now request closed the reasoning after this many thinking tokens.
    bool answer_now                          = false;
    std::uint32_t answer_now_thinking_tokens = 0;
};

void feed_semantic_thinking(SemanticThinkingState& state, std::string_view bytes) {
    if (!state.in_reasoning || bytes.empty()) { return; }
    state.close_pending.append(bytes);
    const ReasoningCloseScan scan =
        scan_reasoning_close(state.close_pending, state.exact_close, state.reasoning_call, false);
    if (scan.close != std::string::npos) {
        state.close_pending.clear();
        state.in_reasoning    = false;
        state.control_pending = false;
        return;
    }
    state.close_pending.erase(0, state.close_pending.size() - scan.hold);
}

// A complete free-output `</think>` waiting for the byte after it. The token that confirms it is
// not thinking, and a held marker is the model's own close at a budget boundary.
bool holds_semantic_close(const SemanticThinkingState& state) noexcept {
    return state.in_reasoning && !state.exact_close &&
           std::string_view(state.close_pending).ends_with(kThinkClose);
}

bool holds_presentation_close(const DecoderState& state) noexcept {
    return state.in_reasoning && !state.exact_close && state.utf8_pending.empty() &&
           std::string_view(state.think_marker_pending).ends_with(kThinkClose);
}

bool holds_bytes(const DecoderState& state) noexcept {
    return !state.utf8_pending.empty() || !state.think_marker_pending.empty() ||
           state.gemma_header || !state.stop_pending[0].empty() || !state.stop_pending[1].empty();
}

// Counts a fed token; with nothing held after it, every token so far is before any later cut.
void count_fed_token(DecoderState& state) noexcept {
    ++state.tokens_fed;
    if (!holds_bytes(state)) { state.clean_tokens = state.tokens_fed; }
}

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    // The content-channel bytes that remain published after the cut.
    std::uint64_t content_cut = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

std::size_t stop_hold_size(std::string_view text, OutputChannel channel, const StopPolicy& policy) {
    std::size_t hold = 0;
    for (const StopString& stop : policy.strings) {
        if (stop.channel != channel) { continue; }
        hold = std::max(hold, longest_suffix_prefix(text, stop.text));
    }
    return hold;
}

void feed_channel(DecoderState& state, OutputChannel channel, std::string_view text,
                  const StopPolicy& policy, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match) {
    if (text.empty()) { return; }
    std::string combined          = state.stop_pending[channel_index(channel)];
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;

    if (best_match != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const std::uint64_t byte_cut = combined_start + found;
            const auto order             = static_cast<std::uint32_t>(declaration);
            if (!stop_match_precedes(committed_tokens, byte_cut, order, *best_match)) { continue; }

            PublishedOutput candidate = emitted;
            append_delta(candidate, channel, combined.substr(0, found));
            if (stop.include_in_output) { append_delta(candidate, channel, stop.text); }
            // The combined text starts at the content channel's first unpublished byte.
            const std::uint64_t content_cut =
                state.content_published +
                (channel == OutputChannel::Content
                     ? found + (stop.include_in_output ? stop.text.size() : 0U)
                     : 0U);
            *best_match = StopMatch{.found             = true,
                                    .committed_tokens  = committed_tokens,
                                    .byte_cut          = byte_cut,
                                    .declaration_order = order,
                                    .content_cut       = content_cut,
                                    .output            = std::move(candidate)};
        }
    }

    const std::size_t hold = stop_hold_size(combined, channel, policy);
    append_delta(emitted, channel, combined.substr(0, combined.size() - hold));
    state.stop_pending[channel_index(channel)] = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
    if (channel == OutputChannel::Content) {
        state.content_fed += text.size();
        state.content_published = state.content_fed - hold;
    }
}

void close_channel(DecoderState& state, OutputChannel channel, PublishedOutput& emitted) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    append_delta(emitted, channel, std::move(pending));
    pending.clear();
    if (channel == OutputChannel::Content) { state.content_published = state.content_fed; }
}

// Moves the held records whose first byte the content channel has published to `released`, in
// generation order; a terminal state has published everything it will.
void release_logprobs(DecoderState& state, std::vector<TokenLogprob>& released) {
    std::size_t count = 0;
    while (count < state.held_logprobs.size() &&
           (state.terminal || state.held_logprobs[count].start < state.content_published)) {
        released.push_back(std::move(state.held_logprobs[count].record));
        ++count;
    }
    state.held_logprobs.erase(state.held_logprobs.begin(),
                              state.held_logprobs.begin() + static_cast<std::ptrdiff_t>(count));
    if (state.terminal) {
        for (TokenLogprob& record : state.utf8_logprobs) { released.push_back(std::move(record)); }
        state.utf8_logprobs.clear();
    }
}

// Ends the records at a stop string's cut: the records of tokens with a byte before the cut are
// released, the others belong to the cut bytes and are dropped.
void cut_logprobs(DecoderState& state, std::uint64_t content_cut,
                  std::vector<TokenLogprob>& released) {
    for (HeldLogprob& held : state.held_logprobs) {
        if (held.start < content_cut) { released.push_back(std::move(held.record)); }
    }
    state.held_logprobs.clear();
    state.utf8_logprobs.clear();
}

void emit_content_unguarded(DecoderState& state, std::string_view text, PublishedOutput& emitted) {
    if (text.empty()) { return; }
    append_delta(emitted, OutputChannel::Content, std::string(text));
    state.decoded_bytes += text.size();
    state.content_fed += text.size();
    state.content_published = state.content_fed;
}

void feed_content(DecoderState& state, std::string text, const StopPolicy& policy,
                  const ToolCallGuard& guard, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match) {
    if (state.strip_content_leading) {
        std::size_t begin = 0;
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
            ++begin;
        }
        text.erase(0, begin);
        if (!text.empty()) { state.strip_content_leading = false; }
    }
    if (!state.content_started) {
        state.content_started = std::any_of(text.begin(), text.end(), [](char c) {
            return std::isspace(static_cast<unsigned char>(c)) == 0;
        });
    }
    if (!guard.active()) {
        feed_channel(state, OutputChannel::Content, text, policy, emitted, committed_tokens,
                     best_match);
        return;
    }

    std::string_view remaining = text;
    while (!remaining.empty()) {
        if (!state.in_tool_call) {
            const std::size_t old_pending = state.tool_tag_pending.size();
            std::string combined          = state.tool_tag_pending;
            combined.append(remaining);

            std::size_t open_pos = std::string::npos;
            std::size_t search   = 0;
            while ((open_pos = combined.find(guard.open_tag, search)) != std::string::npos) {
                const std::size_t before_new =
                    open_pos > old_pending ? open_pos - old_pending : 0U;
                if (guard.respect_markdown_code) {
                    fi::MarkdownCodeTracker probe = state.tool_markdown_code;
                    probe.feed(remaining.substr(0, before_new));
                    if (probe.in_code()) {
                        search = open_pos + 1U;
                        continue;
                    }
                }
                break;
            }

            if (open_pos == std::string::npos) {
                feed_channel(state, OutputChannel::Content, remaining, policy, emitted,
                             committed_tokens, best_match);
                if (guard.respect_markdown_code) { state.tool_markdown_code.feed(remaining); }
                const std::size_t hold = longest_suffix_prefix(combined, guard.open_tag);
                state.tool_tag_pending = combined.substr(combined.size() - hold);
                return;
            }

            const std::size_t before_new = open_pos > old_pending ? open_pos - old_pending : 0U;
            if (before_new > 0U) {
                feed_channel(state, OutputChannel::Content, remaining.substr(0, before_new), policy,
                             emitted, committed_tokens, best_match);
                if (best_match != nullptr && best_match->found) { return; }
                if (guard.respect_markdown_code) {
                    state.tool_markdown_code.feed(remaining.substr(0, before_new));
                }
            }
            // Entering an open tool call: flush any partial stop-string prefix that did not match
            // before the opener, then emit the opener bytes directly without stop matching.
            close_channel(state, OutputChannel::Content, emitted);
            const std::size_t open_end = open_pos + guard.open_tag.size();
            const std::size_t tag_new  = open_end - old_pending;
            emit_content_unguarded(state, remaining.substr(before_new, tag_new - before_new),
                                   emitted);
            state.in_tool_call = true;
            state.tool_tag_pending.clear();
            remaining.remove_prefix(tag_new);
        } else {
            if (guard.close_tag.empty()) {
                emit_content_unguarded(state, remaining, emitted);
                return;
            }
            const std::size_t old_pending = state.tool_tag_pending.size();
            std::string combined          = state.tool_tag_pending;
            combined.append(remaining);
            const std::size_t close_pos = combined.find(guard.close_tag);
            if (close_pos == std::string::npos) {
                emit_content_unguarded(state, remaining, emitted);
                const std::size_t hold = longest_suffix_prefix(combined, guard.close_tag);
                state.tool_tag_pending = combined.substr(combined.size() - hold);
                return;
            }
            const std::size_t close_end    = close_pos + guard.close_tag.size();
            const std::size_t consumed_new = close_end - old_pending;
            emit_content_unguarded(state, remaining.substr(0, consumed_new), emitted);
            state.in_tool_call = false;
            state.tool_tag_pending.clear();
            remaining.remove_prefix(consumed_new);
        }
    }
}

void feed_decoded_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                       const ToolCallGuard& guard, PublishedOutput& emitted,
                       std::uint32_t committed_tokens, StopMatch* best_match) {
    if (!state.in_reasoning) {
        feed_content(state, std::string(text), policy, guard, emitted, committed_tokens,
                     best_match);
        return;
    }

    state.think_marker_pending.append(text);
    const ReasoningCloseScan scan = scan_reasoning_close(
        state.think_marker_pending, state.exact_close, state.reasoning_call, false);
    if (scan.close != std::string::npos) {
        feed_channel(state, OutputChannel::Reasoning,
                     std::string_view(state.think_marker_pending).substr(0, scan.close), policy,
                     emitted, committed_tokens, best_match);
        close_channel(state, OutputChannel::Reasoning, emitted);
        std::string content = state.think_marker_pending.substr(scan.content);
        state.think_marker_pending.clear();
        state.in_reasoning          = false;
        state.strip_content_leading = true;
        feed_content(state, std::move(content), policy, guard, emitted, committed_tokens,
                     best_match);
        return;
    }

    const std::size_t safe = state.think_marker_pending.size() - scan.hold;
    feed_channel(state, OutputChannel::Reasoning,
                 std::string_view(state.think_marker_pending).substr(0, safe), policy, emitted,
                 committed_tokens, best_match);
    state.think_marker_pending.erase(0, safe);
}

void feed_token_bytes(DecoderState& state, std::string_view bytes, const StopPolicy& policy,
                      const ToolCallGuard& guard, PublishedOutput& emitted,
                      std::uint32_t committed_tokens, StopMatch* best_match) {
    state.utf8_pending.append(bytes);
    const std::string text = consume_generated_utf8(state.utf8_pending);
    feed_decoded_text(state, text, policy, guard, emitted, committed_tokens, best_match);
}

// The model's stop token after a held `</think>` ends the turn right after it, so the held marker
// is the close; it is resolved before the stop token's own bytes (published when the caller asks
// for them) reach the decoder.
void close_held_reasoning(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                          std::uint32_t committed_tokens) {
    if (!holds_presentation_close(state)) { return; }
    const std::size_t split = state.think_marker_pending.size() - kThinkClose.size();
    feed_channel(state, OutputChannel::Reasoning,
                 std::string_view(state.think_marker_pending).substr(0, split), policy, emitted,
                 committed_tokens, nullptr);
    close_channel(state, OutputChannel::Reasoning, emitted);
    state.think_marker_pending.clear();
    state.in_reasoning          = false;
    state.strip_content_leading = true;
}

void terminalize(DecoderState& state, const StopPolicy& policy, const ToolCallGuard& guard,
                 PublishedOutput& emitted, std::uint32_t committed_tokens) {
    if (!state.utf8_pending.empty()) {
        // A token budget can end between byte-level tokens of one code point.
        // Publish the standard replacement character rather than an invalid
        // UTF-8 suffix; the logical token prefix remains exact.
        state.utf8_pending.clear();
        feed_decoded_text(state, kUtf8Replacement, policy, guard, emitted, committed_tokens,
                          nullptr);
    }
    if (state.in_reasoning) {
        // A close marker still pending at the end of the turn is the model's implicit close.
        const ReasoningCloseScan scan = scan_reasoning_close(
            state.think_marker_pending, state.exact_close, state.reasoning_call, true);
        const std::size_t split =
            scan.close != std::string::npos ? scan.close : state.think_marker_pending.size();
        feed_channel(state, OutputChannel::Reasoning,
                     std::string_view(state.think_marker_pending).substr(0, split), policy, emitted,
                     committed_tokens, nullptr);
        close_channel(state, OutputChannel::Reasoning, emitted);
        if (scan.close != std::string::npos) {
            std::string content = state.think_marker_pending.substr(scan.content);
            state.think_marker_pending.clear();
            state.in_reasoning          = false;
            state.strip_content_leading = true;
            feed_content(state, std::move(content), policy, guard, emitted, committed_tokens,
                         nullptr);
        } else {
            state.think_marker_pending.clear();
        }
    }
    close_channel(state, OutputChannel::Content, emitted);
    state.stop_pending = {};
    state.tool_tag_pending.clear();
    state.terminal = true;
}

DecoderState terminal_state(DecoderState state) {
    state.utf8_pending.clear();
    state.think_marker_pending.clear();
    state.stop_pending = {};
    state.tool_tag_pending.clear();
    state.terminal = true;
    state.held_logprobs.clear();
    state.utf8_logprobs.clear();
    return state;
}

// What an Inkling token puts into the channels, by the block it opens, continues or ends: a
// header and its name nothing, a thinking block's opener nothing (it opens reasoning) and its end
// the close that ends the reasoning at once, a text block's markers nothing, a JSON call's opener
// and end themselves when the request declared tools (the call decoder reads them) and nothing
// otherwise. A block that opens while reasoning is still open closes the reasoning first.
std::string_view inkling_bytes(const fi::InklingMarkers& markers, DecoderState& decoder,
                               TokenId token, std::string_view bytes, bool tools) {
    static const std::string kCloseThenCall =
        std::string(kReasoningClose) + std::string(fi::kInklingCallOpen);
    if (token == markers.header) {
        const bool open      = decoder.in_reasoning;
        decoder.inkling_block = fi::InklingBlock::Header;
        return open ? kReasoningClose : std::string_view{};
    }
    if (token == markers.thinking) {
        decoder.in_reasoning  = true;
        decoder.inkling_block = fi::InklingBlock::Thinking;
        return {};
    }
    if (markers.content(token)) {
        const bool open       = decoder.in_reasoning;
        const bool call       = token == markers.call;
        decoder.inkling_block = call ? fi::InklingBlock::Call : fi::InklingBlock::Text;
        if (call && tools) {
            return open ? std::string_view(kCloseThenCall) : fi::kInklingCallOpen;
        }
        return open ? kReasoningClose : std::string_view{};
    }
    if (token == markers.end) {
        const fi::InklingBlock block = decoder.inkling_block;
        decoder.inkling_block        = fi::InklingBlock::None;
        if (decoder.in_reasoning) { return kReasoningClose; }
        return block == fi::InklingBlock::Call && tools ? fi::kInklingEnd : std::string_view{};
    }
    return decoder.inkling_block == fi::InklingBlock::Header ? std::string_view{} : bytes;
}

// What a Muse Glimmer token puts into the channels, by the message it opens, continues or ends:
// <|start|> and the header after it (`assistant to=RECIPIENT`) nothing; <|message|> nothing, its
// recipient deciding the body: `self` opens reasoning, `user`, `commentary` or none content (a
// paragraph break from an earlier content message), any other a call whose ATEM body goes to the
// content for the call decoder; <|eom|> and <|eot|> the close of a reasoning message and nothing
// otherwise. A message that opens while reasoning is still open closes the reasoning first.
// `raw` is the token's text whether or not it is special, `bytes` what the output shows of it.
std::string_view muse_bytes(const fi::MuseMarkers& markers, DecoderState& decoder, TokenId token,
                            std::string_view raw, std::string_view bytes) {
    static constexpr std::string_view kContentBreak = "\n\n";
    if (token == markers.start) {
        decoder.muse_block = fi::MuseBlock::Header;
        decoder.muse_header.clear();
        return decoder.in_reasoning ? kReasoningClose : std::string_view{};
    }
    if (token == markers.message && decoder.muse_block == fi::MuseBlock::Header) {
        decoder.muse_block = fi::muse_block_for(fi::muse_recipient(decoder.muse_header));
        decoder.muse_header.clear();
        if (decoder.muse_block == fi::MuseBlock::Reasoning) {
            decoder.in_reasoning = true;
            return {};
        }
        if (decoder.muse_block == fi::MuseBlock::Content) {
            const bool again          = decoder.muse_content_seen;
            decoder.muse_content_seen = true;
            return again ? kContentBreak : std::string_view{};
        }
        return {};
    }
    if (token == markers.eom || token == markers.eot) {
        decoder.muse_block = fi::MuseBlock::None;
        return decoder.in_reasoning ? kReasoningClose : std::string_view{};
    }
    if (decoder.muse_block == fi::MuseBlock::Header) {
        decoder.muse_header.append(raw);
        return {};
    }
    return bytes;
}

} // namespace

class OutputSession::Impl {
public:
    Impl(std::shared_ptr<const fi::Tokenizer> tokenizer_, StopPolicy policy_, OutputOptions output,
         bool starts_in_reasoning, ThinkingControlOptions thinking,
         std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens_,
         std::shared_ptr<const fi::ToolCallOutputContract> tool_call_output_,
         std::shared_ptr<const fi::GemmaMarkers> gemma_,
         std::shared_ptr<const fi::FlintMarkers> flint_,
         std::shared_ptr<const fi::DeepSeekMarkers> deepseek_,
         std::shared_ptr<const fi::InklingMarkers> inkling_, std::optional<TokenId> compact_close,
         std::shared_ptr<const fi::Hy4Markers> hy4_,
         std::shared_ptr<const fi::Mistral5Markers> mistral5_,
         std::shared_ptr<const fi::MuseMarkers> muse_, std::optional<fi::MuseBlock> muse_start)
        : gemma(output.raw ? nullptr : std::move(gemma_)),
          flint(output.raw ? nullptr : std::move(flint_)),
          deepseek(output.raw ? nullptr : std::move(deepseek_)),
          inkling(output.raw ? nullptr : std::move(inkling_)),
          hy4(output.raw ? nullptr : std::move(hy4_)),
          mistral5(output.raw ? nullptr : std::move(mistral5_)),
          muse(output.raw ? nullptr : std::move(muse_)), tokenizer(std::move(tokenizer_)),
          policy(std::move(policy_)), thinking_control_tokens(std::move(thinking_control_tokens_)),
          preserve_special(output.raw || output.preserve_special_tokens),
          split_reasoning(starts_in_reasoning && !output.raw),
          // Copied, not moved: the body still asks whether the request declared tools. Gemma's,
          // Flint's, DeepSeek's, Inkling's, Hy4's and Muse's calls go through their own decoders;
          // the Qwen decoder would seed its own opener for a forced call.
          tool_call_output(output.raw || gemma || flint || deepseek || inkling || hy4 || muse
                               ? nullptr
                               : tool_call_output_,
                           output.tool_name_max_length) {
        if (!output.raw) { tool_call_output_contract = tool_call_output_; }
        if (muse) { state.muse_block = muse_start.value_or(fi::MuseBlock::Header); }
        if (thinking.budget && *thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        requested_budget          = thinking.budget;
        early_close_available     = thinking.early_close_available;
        answer_now                = thinking.answer_now;
        state.in_reasoning        = split_reasoning;
        if (deepseek && deepseek->think_close >= 0) {
            close_token = deepseek->think_close;
        } else if (hy4 && hy4->think_close >= 0) {
            close_token = hy4->think_close;
        } else if (!output.raw) {
            close_token = compact_close;
        }
        prefix_execution.tracking    = starts_in_reasoning;
        prefix_execution.close_token = close_token;
        started_in_reasoning         = starts_in_reasoning;
        semantic.budget           = thinking.effective_budget.has_value()
                                        ? thinking.effective_budget
                                        : thinking.budget;
        semantic.loop             = thinking.loop;
        // The semantic tracker counts the model's own thinking tokens for every response that
        // starts in thinking: the request log reports that count (model_thinking_tokens), so it
        // must run without a budget too (upstream Neroued/ninfer#373). The budget caps it and the
        // loop guard reads it. Cost: one close-marker scan per generated thinking token.
        semantic.in_reasoning = starts_in_reasoning;
        collect_open_reasoning = split_reasoning && gemma == nullptr && flint == nullptr &&
                                 !deepseek && !inkling && !hy4 && tool_call_output_ != nullptr;
        if (gemma && tool_call_output_ != nullptr) {
            // A forced call's opener, `<|tool_call>call:NAME{`, is already in the prompt.
            gemma_tools.emplace(tool_call_output_->forced_tool_name);
            tool_guard = ToolCallGuard{.open_tag              = fi::kGemmaCallOpen,
                                       .close_tag             = fi::kGemmaCallClose,
                                       .respect_markdown_code = false};
        } else if (flint && mistral5 && tool_call_output_ != nullptr) {
            // Mistral 5 reasons as Flint does; its calls are control-token markup to the end of
            // the turn, a forced call's opener already in the prompt.
            mistral5_tools.emplace(tool_call_output_);
            tool_guard = ToolCallGuard{.open_tag              = fi::kMistral5CallOpen,
                                       .close_tag             = {},
                                       .respect_markdown_code = false};
        } else if (flint && tool_call_output_ != nullptr) {
            flint_tools.emplace(tool_call_output_);
            tool_guard = ToolCallGuard{.open_tag              = fi::kFlintCallOpen,
                                       .close_tag             = fi::kFlintCallClose,
                                       .respect_markdown_code = true};
        } else if (deepseek && tool_call_output_ != nullptr) {
            deepseek_tools.emplace(tool_call_output_);
            tool_guard = ToolCallGuard{.open_tag              = fi::kDeepSeekCallsOpen,
                                       .close_tag             = fi::kDeepSeekCallsClose,
                                       .respect_markdown_code = false};
        } else if (inkling && tool_call_output_ != nullptr) {
            inkling_tools.emplace(tool_call_output_);
            tool_guard = ToolCallGuard{.open_tag              = fi::kInklingCallOpen,
                                       .close_tag             = fi::kInklingEnd,
                                       .respect_markdown_code = false};
            // A forced call's opener is in the prompt: generation starts in its JSON.
            if (!tool_call_output_->forced_tool_name.empty()) {
                state.inkling_block = fi::InklingBlock::Call;
            }
        } else if (hy4 && tool_call_output_ != nullptr) {
            hy4_tools.emplace(tool_call_output_);
            tool_guard = ToolCallGuard{.open_tag              = fi::kHy4CallsOpen,
                                       .close_tag             = fi::kHy4CallsClose,
                                       .respect_markdown_code = false};
        } else if (muse && tool_call_output_ != nullptr) {
            // A call message's ATEM body; a forced call's prompt ends inside its invoke.
            muse_tools.emplace(tool_call_output_);
            tool_guard = ToolCallGuard{.open_tag              = fi::kMuseCallsOpen,
                                       .close_tag             = fi::kMuseCallsClose,
                                       .respect_markdown_code = false};
        } else if (!output.raw && tool_call_output_ != nullptr) {
            qwen_tools_active = true;
            tool_guard        = ToolCallGuard{.open_tag              = fi::kToolOpen,
                                              .close_tag             = fi::kToolClose,
                                              .respect_markdown_code = true};
        }
        if (tool_guard.active() && !tool_call_output_->forced_tool_name.empty()) {
            state.in_tool_call = true;
        }
    }

    // Gemma's dialect: channel markers open and close reasoning, tool-call markup stays in the
    // content for gemma_tools (present when the request declared tools).
    std::shared_ptr<const fi::GemmaMarkers> gemma;
    std::optional<fi::GemmaToolCallDecoder> gemma_tools;
    // Flint's dialect: the model's own <think> and </think> tokens open and close reasoning,
    // tool-call markup stays in the content for flint_tools (present when the request declared
    // tools).
    std::shared_ptr<const fi::FlintMarkers> flint;
    std::optional<fi::FlintToolCallDecoder> flint_tools;
    // Mistral 5's dialect: Flint's reasoning with [THINK] and [/THINK], and its
    // `[TOOL_CALLS]NAME[ARGS]{...}` calls in the content for mistral5_tools (present when the
    // request declared tools).
    std::shared_ptr<const fi::Mistral5Markers> mistral5;
    std::optional<fi::Mistral5ToolCallDecoder> mistral5_tools;

    // Whether a call the model opens with flint->call_open goes to a decoder.
    [[nodiscard]] bool flint_calls() const noexcept {
        return flint_tools.has_value() || mistral5_tools.has_value();
    }
    // DeepSeek's dialect: the prompt opens reasoning as Qwen's does and the model's </think>
    // token closes it, DSML tool calls stay in the content for deepseek_tools (present when the
    // request declared tools).
    std::shared_ptr<const fi::DeepSeekMarkers> deepseek;
    std::optional<fi::DeepSeekToolCallDecoder> deepseek_tools;
    // The close token of a prompt-opened reasoning block that closes it whatever follows it:
    // DeepSeek's </think>, or Qwen4's where the template writes the answer right after it (its
    // compact layout). Empty for Qwen3.5's spaced layout, where only a line break after the
    // marker confirms it.
    std::optional<TokenId> close_token;

    // Whether `token` is that close token.
    [[nodiscard]] bool closes_reasoning(TokenId token) const noexcept {
        return close_token && token == *close_token;
    }
    // Inkling's dialect: the model writes every block's header itself, its thinking blocks are
    // reasoning, its text blocks content, and its JSON calls go into the content as
    // `<|content_invoke_tool_json|>JSON<|end_message|>` for inkling_tools (present when the
    // request declared tools).
    std::shared_ptr<const fi::InklingMarkers> inkling;
    std::optional<fi::InklingToolCallDecoder> inkling_tools;
    std::shared_ptr<const fi::Hy4Markers> hy4;
    std::optional<fi::Hy4ToolCallDecoder> hy4_tools;
    // Muse Glimmer's dialect: the model writes every message's header itself, its `to=self`
    // messages are reasoning, `to=user` and `to=commentary` ones content, and a call message's
    // ATEM body goes into the content for muse_tools (present when the request declared tools).
    std::shared_ptr<const fi::MuseMarkers> muse;
    std::optional<fi::MuseToolCallDecoder> muse_tools;

    // Whether the model opens its reasoning itself (Gemma's thought channel, Flint's <think>,
    // Inkling's thinking blocks, Muse's `to=self` messages), so the decoder's channel, not the
    // prompt-opened semantic state, says when it reasons.
    [[nodiscard]] bool model_opens_reasoning() const noexcept {
        return gemma || flint || inkling || muse;
    }

    // Whether a token the model writes while its reasoning is open is part of the reasoning's body
    // (what a thinking budget counts), not a marker that ends or frames it.
    [[nodiscard]] bool thinking_body(TokenId token) const noexcept {
        if (muse) { return !muse->markup(token); }
        if (inkling) {
            return token != inkling->end && token != inkling->header && !inkling->content(token);
        }
        if (flint) {
            return token != flint->think_close && (token != flint->call_open || !flint_calls());
        }
        if (gemma) {
            return token != gemma->channel_close &&
                   (token != gemma->call_open || !gemma_tools.has_value());
        }
        return false;
    }

    // The repeated-passage coverage of the committed thinking plus the previewed round's words.
    [[nodiscard]] double loop_coverage(const std::vector<std::uint64_t>& round) const {
        const std::size_t keep =
            kLoopHistoryWords > round.size() ? kLoopHistoryWords - round.size() : 0;
        std::vector<std::uint64_t> words(
            loop_words.end() - static_cast<std::ptrdiff_t>(std::min(keep, loop_words.size())),
            loop_words.end());
        words.insert(words.end(), round.begin(), round.end());
        return repeated_passage_coverage(words);
    }

    // Whether the loop guard reads this point of the output: Qwen's thinking, opened by the prompt
    // and tracked by the semantic state, or the reasoning a Gemma or Flint model opened itself.
    [[nodiscard]] bool loop_reasoning(const DecoderState& decoder,
                                      const SemanticThinkingState& thinking) const noexcept {
        return model_opens_reasoning() ? decoder.in_reasoning : thinking.in_reasoning;
    }

    // Moves the committed round's words into the history (bounded). For models that can reopen
    // thinking blocks across a single response (e.g. Inkling), retain loop history across natural
    // block closes so alternating short thinking/text blocks cannot evade detection.
    void commit_loop_words() {
        if (semantic.loop == ReasoningLoopAction::Off || semantic.loop_detected ||
            (!model_opens_reasoning() && !loop_reasoning(state, semantic))) {
            loop_words.clear();
            loop_words.shrink_to_fit();
            semantic.loop_round.clear();
            semantic.loop_tail.clear();
            return;
        }
        if (semantic.loop_round.empty()) { return; }
        loop_words.insert(loop_words.end(), semantic.loop_round.begin(), semantic.loop_round.end());
        semantic.loop_round.clear();
        if (loop_words.size() > 2 * kLoopHistoryWords) {
            loop_words.erase(loop_words.begin(),
                             loop_words.end() - static_cast<std::ptrdiff_t>(kLoopHistoryWords));
        }
    }

    std::shared_ptr<const fi::Tokenizer> tokenizer;
    StopPolicy policy;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool preserve_special      = false;
    bool qwen_tools_active     = false;
    ToolCallGuard tool_guard;
    bool split_reasoning       = false;
    bool started_in_reasoning  = false;
    bool early_close_available = true;
    std::optional<std::uint32_t> requested_budget;
    std::shared_ptr<AnswerNowSignal> answer_now;
    DecoderState state;
    DecoderState preview_state;
    SemanticThinkingState semantic;
    SemanticThinkingState preview_semantic;
    std::vector<std::uint64_t> loop_words; // committed thinking words (reasoning-loop guard)
    PrefixExecutionTracker prefix_execution;
    PrefixExecutionTracker preview_prefix_execution;
    std::optional<std::uint32_t> preview_execution_split_after;
    PublishedOutput preview_output;
    // Records the preview released with their bytes, and those the last commit published.
    std::vector<TokenLogprob> preview_logprobs;
    std::vector<TokenLogprob> committed_logprobs;
    fi::ToolCallOutputDecoder tool_call_output;
    // The declared tools, for the names of the calls of every dialect (declared_tool_name).
    std::shared_ptr<const fi::ToolCallOutputContract> tool_call_output_contract;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    // Free tool output keeps the open thinking, so a turn that ends inside it can still return the
    // calls stranded there; the text is dropped once the thinking closes.
    bool collect_open_reasoning = false;
    std::string open_reasoning;
    FinishReason preview_finish_reason = FinishReason::None;

    // Holds the record of a token the decoder just fed when its bytes went to the content channel:
    // they raised content_fed, or they wait outside the reasoning block for the rest of a code
    // point. `fed_before` is content_fed before the token.
    void hold_logprob(const runtime::RawTokenLogprob& raw, std::string_view bytes,
                      std::uint64_t fed_before) {
        DecoderState& decoder = preview_state;
        const bool fed        = decoder.content_fed > fed_before;
        if (!fed && (decoder.in_reasoning || decoder.utf8_pending.empty())) { return; }
        TokenLogprob record;
        record.id         = raw.id;
        record.logprob    = raw.logprob;
        record.bytes      = std::string(bytes);
        record.top_ids    = raw.top_ids;
        record.top_values = raw.top_values;
        for (std::size_t k = 0; k < kMaximumTokenLogprobs; ++k) {
            if (raw.top_ids[k] >= 0) {
                record.top_bytes[k] = std::string(tokenizer->decoded_token(raw.top_ids[k]).bytes);
            }
        }
        if (raw.readout_count > 0) {
            const std::size_t count = std::min<std::size_t>(raw.readout_count, kMaximumReadoutTokens);
            record.readout.assign(raw.readout_values.begin(), raw.readout_values.begin() + count);
        }
        if (!fed) {
            decoder.utf8_logprobs.push_back(std::move(record));
            return;
        }
        // Tokens that began this token's code point come first.
        for (TokenLogprob& earlier : decoder.utf8_logprobs) {
            decoder.held_logprobs.push_back(
                HeldLogprob{.record = std::move(earlier), .start = fed_before});
        }
        decoder.utf8_logprobs.clear();
        decoder.held_logprobs.push_back(
            HeldLogprob{.record = std::move(record), .start = fed_before});
    }
    bool preview_ready = false;
    std::shared_ptr<text::GrammarState> grammar;
    std::shared_ptr<text::GrammarState> preview_grammar;

    // The committed session as a separate copy: its own grammar state, no preview.
    [[nodiscard]] std::unique_ptr<Impl> clone() const {
        auto copy = std::make_unique<Impl>(*this);
        copy->preview_grammar.reset();
        copy->preview_ready = false;
        copy->preview_output.clear();
        copy->preview_logprobs.clear();
        copy->committed_logprobs.clear();
        if (grammar) { copy->grammar = std::shared_ptr<text::GrammarState>(grammar->fork()); }
        return copy;
    }
};

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::exchange(other.values_, {})) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) { values_ = std::exchange(other.values_, {}); }
    return *this;
}

void PublishedOutput::clear() noexcept { values_.clear(); }

void PublishedOutput::push_back(OutputDelta value) { values_.push_back(std::move(value)); }

void PublishedOutput::append(PublishedOutput other) {
    for (OutputDelta& delta : other.values_) {
        if (!values_.empty() && values_.back().channel == delta.channel) {
            values_.back().text += delta.text;
            values_.back().logprobs.insert(values_.back().logprobs.end(),
                                           std::make_move_iterator(delta.logprobs.begin()),
                                           std::make_move_iterator(delta.logprobs.end()));
        } else {
            values_.push_back(std::move(delta));
        }
    }
}

// Banned words (bad_words) with rewinds. A suffix of the generated text that begins a banned word
// may still become one: from the token where the earliest such suffix begins (the hold), the
// session publishes nothing, and the request's core keeps the sequence's state before that token
// and the logits that drew it. A token that completes a word takes the request back there: the
// session returns to the copy of itself made before the round in which the hold began and replays
// that round's tokens before the hold, the core restores its state and draws the hold's position
// again with the dropped token banned there. A suffix that dies releases the held output. Where
// the core cannot go back (allow_bad_words_rewind), the masks keep out every completing token.
struct OutputSession::BadWords {
    using Filter = text::BadWordsFilter;
    using State  = Filter::State;
    using Clock  = std::chrono::steady_clock;

    // Rewinds a request may make, and tokens banned at one position, before the masks keep out
    // every completing token instead.
    static constexpr std::uint32_t kMaximumRewinds        = 32;
    static constexpr std::uint32_t kMaximumBansAtPosition = 8;

    // The generated text as the filter reads it: its state, the tokens generated so far (the
    // model's and control spans), and the byte sizes of the latest tokens since the last token
    // without text, enough of them to hold the longest word.
    struct Text {
        State state             = Filter::kStart;
        std::uint32_t generated = 0;
        std::vector<std::uint32_t> recent;
        std::uint64_t recent_bytes = 0;
    };

    std::shared_ptr<const Filter> filter;
    Text text;
    // The hold: the generated token before which the core keeps the sequence's state, and the
    // token there now.
    std::optional<std::uint32_t> hold;
    TokenId hold_token = -1;
    // The session as it stood at generated token `snapshot_at` (the first token of the round in
    // which the hold began, or the hold itself), the text there, and the tokens of that round.
    std::unique_ptr<Impl> snapshot;
    Text snapshot_text;
    std::vector<TokenId> round_tokens;
    std::vector<runtime::RawTokenLogprob> round_logprobs;
    std::uint32_t round_budget = 0;
    FinishReason round_limit   = FinishReason::OutputLimit;
    // What the rounds since the hold began published, held back until it ends.
    PublishedOutput withheld;
    std::vector<TokenLogprob> withheld_logprobs;
    // Whether the core can go back, the rewinds made, the first generated token from which a hold
    // may begin (the core kept no state before it), and the tokens banned at `ban_position`.
    bool core_allows = false;
    std::uint32_t rewinds = 0;
    std::uint32_t floor   = 0;
    std::optional<std::uint32_t> ban_position;
    std::uint32_t bans = 0;
    // What the rewinds cost (BadWordsStats). A round's time is when its preview began, the moment
    // its tokens left the model. `hold_at`: the round that generated the hold's token, which is
    // never before the round that drew the last rewind's position again (a rewind leaves the hold
    // at its position), so the delays of successive rewinds do not overlap. `redraw_since`: a
    // rewind's position waits to be drawn again since then.
    std::uint64_t dropped_tokens = 0;
    double rewind_seconds        = 0.0;
    std::optional<Clock::time_point> hold_at;
    std::optional<Clock::time_point> redraw_since;

    // What commit_preview applies.
    struct Pending {
        // The round's time and its first generated token.
        Clock::time_point at;
        std::uint32_t first = 0;
        Text text;
        std::optional<std::uint32_t> hold;
        TokenId hold_token = -1;
        // A new snapshot (the session before this round), with this round's tokens.
        std::unique_ptr<Impl> snapshot;
        Text snapshot_text;
        std::vector<TokenId> round_tokens;
        std::vector<runtime::RawTokenLogprob> round_logprobs;
        std::uint32_t round_budget = 0;
        FinishReason round_limit   = FinishReason::OutputLimit;
        bool drop_snapshot         = false;
        // This round's output is held back; otherwise the held output is published with it.
        // `release_withheld`: the hold moved into this round, so the output held back before it
        // is published now and this round's is held back.
        bool withhold         = false;
        bool release_withheld = false;
        // A rewind to `ban_position`, which bans `ban_token` there (and every completing token
        // with `ban_completions`); a replay published `replay` first.
        bool rewound = false;
        std::uint32_t ban_position = 0;
        TokenId ban_token          = -1;
        bool ban_completions       = false;
        // The tokens the rewind drops, and when the first of them was generated.
        std::uint32_t dropped = 0;
        Clock::time_point dropped_since;
        bool replayed              = false;
        PublishedOutput replay;
        std::vector<TokenLogprob> replay_logprobs;
    };
    Pending pending;
    bool pending_ready = false;

    void advance(Text& at, std::span<const TokenId> tokens) const {
        for (const TokenId token : tokens) {
            const std::size_t bytes = filter->token_bytes(token);
            const auto next         = filter->advance(at.state, token);
            if (!next) {
                throw std::logic_error("banned-word text advanced over a completed word");
            }
            ++at.generated;
            if (bytes == 0) {
                at.state = Filter::kStart;
                at.recent.clear();
                at.recent_bytes = 0;
                continue;
            }
            at.state = *next;
            at.recent.push_back(static_cast<std::uint32_t>(bytes));
            at.recent_bytes += bytes;
            while (at.recent.size() > 1 &&
                   at.recent_bytes - at.recent.front() >= text::kMaximumBadWordBytes) {
                at.recent_bytes -= at.recent.front();
                at.recent.erase(at.recent.begin());
            }
        }
    }

    // The generated token in which the text's longest suffix that begins a word starts.
    [[nodiscard]] std::optional<std::uint32_t> live_start(const Text& at) const {
        const std::uint32_t depth = filter->depth(at.state);
        if (depth == 0) { return std::nullopt; }
        std::uint64_t bytes = 0;
        for (std::size_t back = 0; back < at.recent.size(); ++back) {
            bytes += at.recent[at.recent.size() - 1 - back];
            if (bytes >= depth) {
                return at.generated - static_cast<std::uint32_t>(back + 1);
            }
        }
        throw std::logic_error("banned-word suffix is longer than the text kept for it");
    }

    // Whether a completed word may take the output back: the core can, the request has rewinds
    // left, and the position it holds has bans left.
    [[nodiscard]] bool rewinds_left() const noexcept {
        return core_allows && rewinds < kMaximumRewinds &&
               !(hold && ban_position == hold && bans >= kMaximumBansAtPosition);
    }

    // Whether the masks keep out every completing token: no rewind is possible for the text's
    // live suffix.
    [[nodiscard]] bool completions_banned() const {
        if (!rewinds_left()) { return true; }
        const auto live = live_start(text);
        return live && *live < floor && !hold;
    }
};

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(
    std::shared_ptr<const frontend::Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
    bool starts_in_reasoning, ThinkingControlOptions thinking,
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output,
    std::shared_ptr<text::GrammarState> grammar,
    std::shared_ptr<const frontend::GemmaMarkers> gemma,
    std::shared_ptr<const frontend::FlintMarkers> flint,
    std::shared_ptr<const frontend::DeepSeekMarkers> deepseek,
    std::shared_ptr<const frontend::InklingMarkers> inkling,
    std::shared_ptr<const text::BadWordsFilter> bad_words, std::optional<TokenId> compact_close,
    std::shared_ptr<const frontend::Hy4Markers> hy4, std::string_view reasoning_call,
    std::shared_ptr<const frontend::Mistral5Markers> mistral5,
    std::shared_ptr<const frontend::MuseMarkers> muse, std::optional<frontend::MuseBlock> muse_start)
    : impl_(std::make_unique<Impl>(
          std::move(tokenizer), std::move(policy), output, starts_in_reasoning, thinking,
          std::move(thinking_control_tokens), std::move(tool_call_output), std::move(gemma),
          std::move(flint), std::move(deepseek), std::move(inkling), compact_close, std::move(hy4),
          std::move(mistral5), std::move(muse), muse_start)) {
    impl_->grammar = std::move(grammar);
    // Banned words alone leave the output's structure as it is without them.
    const bool grammar_constrains = impl_->grammar && impl_->grammar->has_grammar();
    impl_->state.exact_close      = grammar_constrains;
    impl_->semantic.exact_close   = grammar_constrains;
    impl_->state.reasoning_call    = reasoning_call;
    impl_->semantic.reasoning_call = reasoning_call;
    // A grammar admits the stop token only after the thinking closes, at its marker or at a call,
    // so a constrained turn cannot end inside it.
    if (grammar_constrains) { impl_->collect_open_reasoning = false; }
    if (bad_words) {
        if (!impl_->grammar) {
            throw std::logic_error("banned words need the request's grammar state for their masks");
        }
        bad_words_         = std::make_unique<BadWords>();
        bad_words_->filter = std::move(bad_words);
    }
}

std::shared_ptr<text::GrammarState> OutputSession::grammar_state() const {
    return impl_ ? impl_->grammar : nullptr;
}

runtime::OutputDecision
OutputSession::preview_tokens(std::span<const TokenId> tokens, std::uint32_t total_budget_remaining,
                              FinishReason limit_reason,
                              std::span<const runtime::RawTokenLogprob> logprobs) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (!logprobs.empty() && logprobs.size() != tokens.size()) {
        throw std::invalid_argument("logprob records do not align with the generated-token round");
    }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (impl_->semantic.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    impl_->preview_state            = impl_->state;
    impl_->preview_semantic         = impl_->semantic;
    impl_->preview_prefix_execution = impl_->prefix_execution;
    impl_->preview_execution_split_after.reset();
    impl_->preview_output.clear();
    impl_->preview_logprobs.clear();

    std::optional<std::uint32_t> stop_hold;
    bool stop_cut   = false;
    bool hold_alive = false;
    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              runtime::ContinuationAction continuation =
                                  runtime::ContinuationAction::Decode) {
        if (reason != FinishReason::None) { impl_->preview_semantic.control_pending = false; }
        impl_->preview_finish_reason = reason;
        if (impl_->preview_execution_split_after && *impl_->preview_execution_split_after > count) {
            throw std::logic_error("prefix execution split exceeds the accepted token prefix");
        }
        if (impl_->grammar) {
            // Installed only once it admits the round: a rejected round leaves no preview grammar
            // for a later terminal preview to commit.
            auto grammar = impl_->grammar->fork();
            grammar->accept(tokens.first(count));
            impl_->preview_grammar = std::move(grammar);
        }
        impl_->preview_ready = true;
        return runtime::OutputDecision{
            .accepted_tokens              = count,
            .finish_reason                = reason,
            .continuation                 = continuation,
            .prefix_execution_split_after = impl_->preview_execution_split_after,
            .stop_hold_after              = stop_hold,
            .stop_cut                     = stop_cut,
            .stop_hold_alive              = hold_alive,
        };
    };
    // The tokens of this round before the earliest held byte, when a stop string can cut and
    // that byte is in this round (DecoderState::clean_tokens).
    const std::uint32_t fed_before_round = impl_->state.tokens_fed;
    const auto note_stop_hold            = [&](bool cut) {
        const DecoderState& decoder = impl_->preview_state;
        stop_hold.reset();
        hold_alive = !cut && !impl_->policy.strings.empty() && holds_bytes(decoder);
        if (impl_->policy.strings.empty() || decoder.clean_tokens < fed_before_round ||
            (!cut && !holds_bytes(decoder))) {
            return;
        }
        stop_hold = decoder.clean_tokens - fed_before_round;
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::uint32_t count          = static_cast<std::uint32_t>(index + 1);
        const TokenId token                = tokens[index];
        const fi::DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);

        if (const auto boundary = impl_->preview_prefix_execution.feed(token, decoded.bytes);
            boundary && *boundary == decoded.bytes.size()) {
            impl_->preview_execution_split_after = count;
        }

        const bool stop_token =
            std::find(impl_->policy.token_ids.begin(), impl_->policy.token_ids.end(), token) !=
            impl_->policy.token_ids.end();

        // A token that confirms a held close (its first byte is a line break, or it ends the
        // turn) is the first one after the thinking, so neither count includes it.
        const bool presentation_held = holds_presentation_close(impl_->preview_state);
        if (impl_->preview_state.in_reasoning) {
            ++impl_->preview_state.reasoning_tokens;
            if (impl_->thinking_body(token)) { ++impl_->preview_semantic.model_thinking_tokens; }
        }
        SemanticThinkingState& thinking = impl_->preview_semantic;
        // DeepSeek's, Hy4's and compact Qwen4's </think> token closes the reasoning whatever
        // follows it; a line break after it is what closes the channel for the scans, and the
        // content's leading break is dropped.
        const bool token_close = impl_->closes_reasoning(token);
        const std::string_view thinking_bytes =
            token_close ? std::string_view("</think>\n") : decoded.bytes;
        if (thinking.in_reasoning) {
            const bool held = holds_semantic_close(thinking);
            if (held) {
                if (stop_token) {
                    thinking.close_pending.clear();
                    thinking.in_reasoning = false;
                } else {
                    feed_semantic_thinking(thinking, thinking_bytes);
                }
            }
            if (thinking.in_reasoning) {
                ++thinking.model_thinking_tokens;
                if (impl_->early_close_available && thinking.budget &&
                    thinking.model_thinking_tokens > *thinking.budget) {
                    throw std::logic_error("model output exceeded the licensed thinking budget");
                }
                if (thinking.loop != ReasoningLoopAction::Off && !thinking.loop_detected) {
                    append_words(decoded.bytes, thinking.loop_partial, thinking.loop_round);
                    append_tail(decoded.bytes, thinking.loop_tail);
                }
                if (!held) { feed_semantic_thinking(thinking, thinking_bytes); }
            }
        }
        const auto uncount_confirming_token = [&] {
            if (presentation_held && !impl_->preview_state.in_reasoning) {
                --impl_->preview_state.reasoning_tokens;
            }
        };
        DecoderState before_state;
        PublishedOutput before_output;
        if (stop_token && !impl_->policy.publish_stop_token) {
            before_state  = impl_->preview_state;
            before_output = impl_->preview_output;
        }

        if (stop_token && presentation_held) {
            close_held_reasoning(impl_->preview_state, impl_->policy, impl_->preview_output, count);
        }
        StopMatch match;
        const bool keep_tool_special =
            decoded.special &&
            is_preserved_tool_markup(impl_->qwen_tools_active, impl_->flint_tools.has_value(),
                                     impl_->mistral5_tools.has_value(), decoded.bytes);
        std::string_view bytes =
            !impl_->preserve_special && decoded.special && !keep_tool_special ? std::string_view{}
                                                                              : decoded.bytes;
        if (impl_->gemma) {
            const fi::GemmaMarkers& markers = *impl_->gemma;
            DecoderState& decoder           = impl_->preview_state;
            if (token == markers.channel_open) {
                decoder.gemma_header = true;
                decoder.gemma_header_text.clear();
                bytes = {};
            } else if (decoder.gemma_header) {
                // The channel's name and its newline; whatever follows in the token is reasoning.
                decoder.gemma_header_text.append(decoded.bytes);
                const std::size_t newline = decoder.gemma_header_text.find('\n');
                bytes                     = {};
                if (newline != std::string::npos) {
                    decoder.gemma_header = false;
                    decoder.in_reasoning = true;
                    const std::size_t rest =
                        decoder.gemma_header_text.size() - newline - 1;
                    bytes = decoded.bytes.substr(decoded.bytes.size() - rest);
                }
            } else if (token == markers.channel_close) {
                bytes = decoder.in_reasoning ? std::string_view("</think>\n") : std::string_view{};
            } else if (token == markers.call_open && decoder.in_reasoning &&
                       impl_->gemma_tools.has_value()) {
                // The model may open a call without closing its thought: the call ends the
                // reasoning, as <channel|> would, and the call decoder reads it from the content.
                static const std::string kCloseThenCall =
                    std::string(kReasoningClose) + std::string(fi::kGemmaCallOpen);
                bytes = kCloseThenCall;
            } else if (markers.markup(token)) {
                bytes = decoded.bytes;
            }
            if (thinking.loop != ReasoningLoopAction::Off && !thinking.loop_detected &&
                decoder.in_reasoning && impl_->thinking_body(token)) {
                append_words(bytes, thinking.loop_partial, thinking.loop_round);
                append_tail(bytes, thinking.loop_tail);
            }
        } else if (token_close && impl_->preview_state.in_reasoning) {
            bytes = thinking_bytes;
        } else if (impl_->flint) {
            const fi::FlintMarkers& markers = *impl_->flint;
            DecoderState& decoder           = impl_->preview_state;
            if (token == markers.think_open && !decoder.in_reasoning) {
                // The model decided to reason: what follows is reasoning, the marker is neither.
                decoder.in_reasoning = true;
                bytes                = {};
            } else if (token == markers.think_close && decoder.in_reasoning) {
                // The close marker followed by a line break closes the channel at once.
                bytes = std::string_view("</think>\n");
            } else if (token == markers.call_open && decoder.in_reasoning && impl_->flint_calls()) {
                // A call opened before </think> ends the reasoning, as Gemma's does.
                static const std::string kCloseThenCall =
                    std::string(kReasoningClose) + std::string(fi::kFlintCallOpen);
                static const std::string kCloseThenMistral5Call =
                    std::string(kReasoningClose) + std::string(fi::kMistral5CallOpen);
                bytes = impl_->mistral5_tools ? kCloseThenMistral5Call : kCloseThenCall;
            }
            if (thinking.loop != ReasoningLoopAction::Off && !thinking.loop_detected &&
                decoder.in_reasoning && impl_->thinking_body(token)) {
                append_words(bytes, thinking.loop_partial, thinking.loop_round);
                append_tail(bytes, thinking.loop_tail);
            }
        } else if (impl_->inkling) {
            bytes = inkling_bytes(*impl_->inkling, impl_->preview_state, token, bytes,
                                  impl_->inkling_tools.has_value());
            if (thinking.loop != ReasoningLoopAction::Off && !thinking.loop_detected &&
                impl_->preview_state.in_reasoning && token != impl_->inkling->end &&
                token != impl_->inkling->header) {
                append_words(bytes, thinking.loop_partial, thinking.loop_round);
                append_tail(bytes, thinking.loop_tail);
            }
        } else if (impl_->muse) {
            const bool reasoning = impl_->preview_state.in_reasoning;
            bytes = muse_bytes(*impl_->muse, impl_->preview_state, token, decoded.bytes, bytes);
            if (thinking.loop != ReasoningLoopAction::Off && !thinking.loop_detected &&
                reasoning && impl_->thinking_body(token)) {
                append_words(bytes, thinking.loop_partial, thinking.loop_round);
                append_tail(bytes, thinking.loop_tail);
            }
        }
        const std::uint64_t fed_before = impl_->preview_state.content_fed;
        feed_token_bytes(impl_->preview_state, bytes, impl_->policy, impl_->tool_guard,
                         impl_->preview_output, count, &match);
        if (!stop_token) { uncount_confirming_token(); }
        if (!logprobs.empty() && !bytes.empty()) {
            impl_->hold_logprob(logprobs[index], bytes, fed_before);
        }

        if (match.found) {
            // A stop string that stays in the output ends in this token: the tokens before it
            // all stay. Otherwise the cut lies in a token after the last clean point; this token
            // is not counted.
            stop_cut = !impl_->policy.strings[match.declaration_order].include_in_output;
            if (stop_cut) { note_stop_hold(true); }
            cut_logprobs(impl_->preview_state, match.content_cut, impl_->preview_logprobs);
            impl_->preview_state = terminal_state(std::move(impl_->preview_state));
            impl_->preview_state.matched_stop_order = match.declaration_order;
            impl_->preview_output                   = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }

        if (stop_token) {
            if (!impl_->policy.publish_stop_token) {
                impl_->preview_state  = std::move(before_state);
                impl_->preview_output = std::move(before_output);
            }
            terminalize(impl_->preview_state, impl_->policy, impl_->tool_guard,
                        impl_->preview_output, count);
            uncount_confirming_token();
            release_logprobs(impl_->preview_state, impl_->preview_logprobs);
            return complete(count, FinishReason::StopToken);
        }
        count_fed_token(impl_->preview_state);
        release_logprobs(impl_->preview_state, impl_->preview_logprobs);
        // Enforce the thinking budget of reasoning the model opens itself (Inkling's thinking
        // blocks, Flint's <think>, Gemma's thought channel) per token, so a speculative span
        // starting outside reasoning cannot cross the opener, exceed the budget, or open and close
        // a whole reasoning block within one round.
        if (impl_->model_opens_reasoning() && impl_->early_close_available &&
            impl_->preview_state.in_reasoning &&
            !impl_->preview_semantic.applied && impl_->preview_semantic.budget &&
            impl_->preview_semantic.model_thinking_tokens >= *impl_->preview_semantic.budget) {
            const std::uint64_t control =
                impl_->thinking_control_tokens ? impl_->thinking_control_tokens->size() : 0U;
            const std::uint64_t remaining = total_budget_remaining - count;
            if (control > 0 && remaining >= control + 1U) {
                note_stop_hold(false);
                impl_->preview_semantic.control_pending = true;
                return complete(count, FinishReason::None,
                                runtime::ContinuationAction::ApplyTargetControl);
            }
        }
    }
    note_stop_hold(false);

    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        terminalize(impl_->preview_state, impl_->policy, impl_->tool_guard, impl_->preview_output,
                    count);
        release_logprobs(impl_->preview_state, impl_->preview_logprobs);
        return complete(count, limit_reason);
    }
    // A close marker that is the last licensed thinking token is the model's own close at the
    // boundary, not a quote: the budget is spent either way, so no control follows it.
    if (impl_->preview_semantic.budget &&
        impl_->preview_semantic.model_thinking_tokens == *impl_->preview_semantic.budget &&
        holds_semantic_close(impl_->preview_semantic)) {
        impl_->preview_semantic.close_pending.clear();
        impl_->preview_semantic.in_reasoning = false;
    }
    if (impl_->early_close_available && impl_->preview_semantic.in_reasoning &&
        impl_->preview_semantic.budget &&
        impl_->preview_semantic.model_thinking_tokens == *impl_->preview_semantic.budget) {
        impl_->preview_semantic.control_pending = true;
        return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
    }
    // Reasoning-loop guard: once per kLoopCheckTokens thinking tokens, at the end of a round. Gemma
    // and Flint count the tokens of the reasoning they opened. A held close marker defers the check
    // to the next round, which resolves it.
    SemanticThinkingState& semantic     = impl_->preview_semantic;
    const std::uint32_t thinking_tokens = impl_->inkling || impl_->muse
                                              ? semantic.model_thinking_tokens
                                              : impl_->model_opens_reasoning()
                                                    ? impl_->preview_state.reasoning_tokens
                                                    : semantic.model_thinking_tokens;
    // Answer now: a caller's request closes the open reasoning at the end of this round with the
    // control span a reached budget injects. Without room for the span and one more token, or
    // without a close control, the reply keeps reasoning. A held close marker defers it to the
    // next round, which resolves the marker.
    if (impl_->answer_now && impl_->answer_now->requested() && impl_->early_close_available &&
        !semantic.applied && !semantic.answer_now &&
        impl_->loop_reasoning(impl_->preview_state, semantic) && !holds_semantic_close(semantic)) {
        const std::uint64_t control =
            impl_->thinking_control_tokens ? impl_->thinking_control_tokens->size() : 0U;
        const std::uint64_t remaining = total_budget_remaining - count;
        if (control > 0 && remaining >= control + 1U) {
            semantic.answer_now                 = true;
            semantic.answer_now_thinking_tokens = thinking_tokens;
            semantic.control_pending            = true;
            return complete(count, FinishReason::None,
                            runtime::ContinuationAction::ApplyTargetControl);
        }
    }
    if (semantic.loop != ReasoningLoopAction::Off &&
        impl_->loop_reasoning(impl_->preview_state, semantic) && !semantic.applied &&
        !semantic.loop_detected && !holds_semantic_close(semantic) &&
        thinking_tokens >= semantic.loop_next_check) {
        semantic.loop_next_check = (thinking_tokens / kLoopCheckTokens + 1U) * kLoopCheckTokens;
        // Strata reads a periodic tail as full coverage before its word measure; a tail that is
        // periodic around a counter reads the same.
        const double coverage =
            periodic_tail(semantic.loop_tail) || counting_tail(semantic.loop_tail)
                ? 1.0
                : impl_->loop_coverage(semantic.loop_round);
        if (coverage >= kLoopCoverage) {
            semantic.loop_detected        = true;
            semantic.loop_thinking_tokens = thinking_tokens;
            semantic.loop_coverage        = static_cast<float>(coverage);
            const std::uint64_t control =
                impl_->thinking_control_tokens ? impl_->thinking_control_tokens->size() : 0U;
            const std::uint64_t remaining = total_budget_remaining - count;
            // Conclude needs the control span and one post-close model token; a request whose
            // capacity left no room for early close (early_close_available) stops instead.
            if (semantic.loop == ReasoningLoopAction::Conclude && impl_->early_close_available &&
                control > 0 && remaining >= control + 1U) {
                semantic.control_pending = true;
                return complete(count, FinishReason::None,
                                runtime::ContinuationAction::ApplyTargetControl);
            }
            terminalize(impl_->preview_state, impl_->policy, impl_->tool_guard,
                        impl_->preview_output, count);
            release_logprobs(impl_->preview_state, impl_->preview_logprobs);
            return complete(count, FinishReason::OutputLimit);
        }
    }
    return complete(count, FinishReason::None);
}

void OutputSession::preview_nothing() {
    impl_->preview_state            = impl_->state;
    impl_->preview_semantic         = impl_->semantic;
    impl_->preview_prefix_execution = impl_->prefix_execution;
    impl_->preview_execution_split_after.reset();
    impl_->preview_output.clear();
    impl_->preview_logprobs.clear();
    impl_->preview_grammar.reset();
    impl_->preview_finish_reason = FinishReason::None;
    impl_->preview_ready         = true;
}

runtime::OutputDecision
OutputSession::preview_model(std::span<const TokenId> tokens, std::uint32_t total_budget_remaining,
                             FinishReason limit_reason,
                             std::span<const runtime::RawTokenLogprob> logprobs) {
    if (!bad_words_) {
        return preview_tokens(tokens, total_budget_remaining, limit_reason, logprobs);
    }
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (!logprobs.empty() && logprobs.size() != tokens.size()) {
        throw std::invalid_argument("logprob records do not align with the generated-token round");
    }
    BadWords& words              = *bad_words_;
    const BadWords::Filter& filter = *words.filter;
    words.pending                = {};
    words.pending_ready          = true;
    BadWords::Pending& pending   = words.pending;
    const std::uint32_t first    = words.text.generated;
    pending.at                   = BadWords::Clock::now();
    pending.first                = first;
    const auto prefix_logprobs   = [&](std::size_t count) {
        return logprobs.empty() ? logprobs : logprobs.first(count);
    };

    // The first token that completes a word, and where the live suffix began before it.
    BadWords::Text scan = words.text;
    std::optional<std::size_t> completion;
    std::optional<std::uint32_t> live_before;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (!filter.advance(scan.state, tokens[index])) {
            completion  = index;
            live_before = words.live_start(scan);
            break;
        }
        words.advance(scan, tokens.subspan(index, 1));
    }

    if (completion) {
        const std::uint32_t completes = first + static_cast<std::uint32_t>(*completion);
        if (!words.core_allows) {
            // The masks kept every completing token out: the core sampled outside them.
            words.pending_ready = false;
            throw text::GrammarViolation("generated token " + std::to_string(tokens[*completion]) +
                                         " completes a banned word (bad_words)");
        }
        const bool rewinds            = words.rewinds_left();
        // The completed word began in this round, after the hold or with none: the output goes
        // back to where it began, within the round.
        const bool in_round = rewinds && live_before && *live_before >= first &&
                              *live_before >= words.floor &&
                              (!words.hold || *live_before > *words.hold);
        // Back to the hold of an earlier round: the session returns to its copy from before the
        // round in which the hold began and replays that round's tokens before the hold. A replay
        // that would end the turn or apply a control span falls back to banning the completing
        // token where it stands.
        if (!in_round && rewinds && words.hold && *words.hold < first && words.snapshot) {
            const std::uint32_t hold = *words.hold;
            const std::size_t replay = hold - words.snapshot_text.generated;
            std::unique_ptr<Impl> scratch = words.snapshot->clone();
            std::swap(impl_, scratch);
            bool replayed = true;
            PublishedOutput output;
            std::vector<TokenLogprob> records;
            if (replay > 0) {
                try {
                    const std::span<const TokenId> round(words.round_tokens);
                    const std::span<const runtime::RawTokenLogprob> round_logprobs(
                        words.round_logprobs);
                    const runtime::OutputDecision decision = preview_tokens(
                        round.first(replay), words.round_budget, words.round_limit,
                        round_logprobs.empty() ? round_logprobs : round_logprobs.first(replay));
                    replayed = !decision.finished() &&
                               decision.continuation == runtime::ContinuationAction::Decode &&
                               decision.accepted_tokens == replay;
                    if (replayed) {
                        output  = commit_tokens();
                        records = std::exchange(impl_->committed_logprobs, {});
                    }
                } catch (const std::exception&) {
                    replayed = false;
                }
            }
            if (replayed) {
                // The live grammar object, which the core's mask jobs hold, takes the replayed
                // state.
                if (scratch->grammar) {
                    *scratch->grammar = std::move(*impl_->grammar);
                    impl_->grammar    = scratch->grammar;
                }
                scratch.reset();
                preview_nothing();
                pending.text = words.snapshot_text;
                words.advance(pending.text,
                              std::span<const TokenId>(words.round_tokens).first(replay));
                pending.hold            = hold;
                pending.hold_token      = -1;
                pending.rewound         = true;
                pending.ban_position    = hold;
                pending.ban_token       = words.hold_token;
                pending.dropped         = first + static_cast<std::uint32_t>(tokens.size()) - hold;
                pending.dropped_since   = words.hold_at.value_or(pending.at);
                pending.replayed        = true;
                pending.replay          = std::move(output);
                pending.replay_logprobs = std::move(records);
                return runtime::OutputDecision{.bad_words_hold_alive = true,
                                               .bad_words_rewind     = hold};
            }
            std::swap(impl_, scratch);
        }
        // Back within this round: to the hold when it is this round's first token, to where the
        // completed word's suffix began, or to the completing token itself with every completing
        // token banned there (no rewind possible, or the replay fell back).
        std::uint32_t target    = completes;
        bool ban_completions    = true;
        if (in_round) {
            target          = *live_before;
            ban_completions = false;
        } else if (rewinds && words.hold && *words.hold >= first) {
            target          = *words.hold;
            ban_completions = false;
        }
        const std::size_t kept = target - first;
        runtime::OutputDecision decision;
        if (kept > 0) {
            decision = preview_tokens(tokens.first(kept), total_budget_remaining, limit_reason,
                                      prefix_logprobs(kept));
            if (decision.finished() ||
                decision.continuation != runtime::ContinuationAction::Decode ||
                decision.accepted_tokens != kept) {
                // The turn ends, or a control span follows, before the word's first token.
                pending.text = words.text;
                words.advance(pending.text, tokens.first(decision.accepted_tokens));
                pending.drop_snapshot = true;
                return decision;
            }
        } else {
            preview_nothing();
        }
        pending.text = words.text;
        words.advance(pending.text, tokens.first(kept));
        pending.hold            = target;
        pending.hold_token      = -1;
        pending.drop_snapshot   = true;
        pending.rewound         = true;
        pending.ban_position    = target;
        pending.ban_token       = tokens[kept];
        pending.ban_completions = ban_completions;
        pending.dropped         = static_cast<std::uint32_t>(tokens.size() - kept);
        pending.dropped_since   = pending.at;
        decision.bad_words_hold_after = static_cast<std::uint32_t>(kept);
        decision.bad_words_hold_alive = true;
        decision.bad_words_rewind     = target;
        return decision;
    }

    // No word completed. A hold that the core can return to begins at the live suffix when none
    // is kept yet, and moves to it when the suffix now begins in this round, after the kept hold
    // (the suffix that began there died); the session before this round is then its snapshot.
    const bool new_snapshot_possible = words.rewinds_left();
    const auto moves_to = [&](const std::optional<std::uint32_t>& live) {
        return words.hold && live && *live >= first && *live > *words.hold && *live >= words.floor;
    };
    bool may_move = false;
    if (new_snapshot_possible && words.hold && words.snapshot) {
        BadWords::Text probe = words.text;
        words.advance(probe, tokens);
        may_move = moves_to(words.live_start(probe));
    }
    std::unique_ptr<Impl> before;
    if (new_snapshot_possible && (!words.hold || !words.snapshot || may_move)) {
        before = impl_->clone();
    }
    runtime::OutputDecision decision =
        preview_tokens(tokens, total_budget_remaining, limit_reason, logprobs);
    const std::size_t accepted = decision.accepted_tokens;
    pending.text               = words.text;
    words.advance(pending.text, tokens.first(accepted));
    const auto live = words.live_start(pending.text);
    if (decision.finished() || decision.continuation != runtime::ContinuationAction::Decode ||
        !live || !new_snapshot_possible) {
        // The turn ends, a control span follows, nothing may begin a word, or the core cannot
        // go back: nothing is held.
        pending.drop_snapshot = true;
        return decision;
    }
    const bool moved = moves_to(live) && before != nullptr;
    if (words.hold && !moved) {
        // A kept hold stays when the suffix began in an earlier round: a rewind goes back to
        // where the core kept its state.
        pending.hold       = words.hold;
        pending.hold_token = words.hold_token;
        if (*words.hold >= first) { pending.hold_token = tokens[*words.hold - first]; }
    } else if (moved) {
        // The output withheld since the kept hold is final: it is published with this round.
        pending.hold                  = *live;
        pending.hold_token            = tokens[*live - first];
        pending.release_withheld      = true;
        decision.bad_words_hold_after = *live - first;
    } else if (*live >= first && *live >= words.floor) {
        pending.hold                  = *live;
        pending.hold_token            = tokens[*live - first];
        decision.bad_words_hold_after = *live - first;
    } else {
        // The suffix began where the core kept no state (before it allowed rewinds): the masks
        // keep its completion out (completions_banned) and nothing is held.
        pending.drop_snapshot = true;
        return decision;
    }
    if (!words.snapshot || moved) {
        pending.snapshot       = std::move(before);
        pending.snapshot_text  = words.text;
        pending.round_tokens.assign(tokens.begin(), tokens.begin() + accepted);
        if (!logprobs.empty()) {
            pending.round_logprobs.assign(logprobs.begin(), logprobs.begin() + accepted);
        }
        pending.round_budget = total_budget_remaining;
        pending.round_limit  = limit_reason;
    }
    pending.withhold              = true;
    decision.bad_words_hold_alive = true;
    return decision;
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    // A pending control span (a reached budget's or the loop guard's) licenses no model token.
    if (impl_ != nullptr && impl_->semantic.control_pending) { return 0; }
    if (impl_ == nullptr || !impl_->semantic.budget || impl_->semantic.applied ||
        !impl_->early_close_available) {
        return total_budget_remaining;
    }
    if (impl_->model_opens_reasoning()) {
        if (!impl_->state.in_reasoning) { return total_budget_remaining; }
        if (impl_->semantic.model_thinking_tokens >= *impl_->semantic.budget) { return 0; }
        return std::min(total_budget_remaining,
                        *impl_->semantic.budget - impl_->semantic.model_thinking_tokens);
    }
    if (!impl_->semantic.in_reasoning) { return total_budget_remaining; }
    if (impl_->semantic.control_pending ||
        impl_->semantic.model_thinking_tokens >= *impl_->semantic.budget) {
        return 0;
    }
    return std::min(total_budget_remaining,
                    *impl_->semantic.budget - impl_->semantic.model_thinking_tokens);
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->semantic.control_pending || !impl_->thinking_control_tokens) {
        return {};
    }
    return *impl_->thinking_control_tokens;
}

std::uint32_t OutputSession::control_suffix_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->thinking_control_tokens || !impl_->semantic.budget ||
        impl_->semantic.applied) {
        return 0;
    }
    const bool active_reasoning =
        impl_->model_opens_reasoning() ? impl_->state.in_reasoning : impl_->semantic.in_reasoning;
    return impl_->semantic.control_pending || active_reasoning
               ? static_cast<std::uint32_t>(impl_->thinking_control_tokens->size())
               : 0U;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || tokens.size() != expected.size() ||
        !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }
    if (bad_words_) {
        // A control span ends the text a word may span: nothing is held across it.
        BadWords& words              = *bad_words_;
        words.pending                = {};
        words.pending_ready          = true;
        words.pending.text           = words.text;
        words.pending.text.state     = text::BadWordsFilter::kStart;
        words.pending.text.recent.clear();
        words.pending.text.recent_bytes = 0;
        words.pending.text.generated += static_cast<std::uint32_t>(tokens.size());
        words.pending.drop_snapshot  = true;
        words.pending.at             = BadWords::Clock::now();
        words.pending.first          = words.text.generated;
    }

    impl_->preview_state            = impl_->state;
    impl_->preview_semantic         = impl_->semantic;
    impl_->preview_prefix_execution = impl_->prefix_execution;
    impl_->preview_execution_split_after.reset();
    impl_->preview_output.clear();
    impl_->preview_logprobs.clear();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const TokenId token                = tokens[index];
        const fi::DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);
        if (const auto boundary = impl_->preview_prefix_execution.feed(token, decoded.bytes);
            boundary && *boundary == decoded.bytes.size()) {
            impl_->preview_execution_split_after = static_cast<std::uint32_t>(index + 1U);
        }
        if (impl_->preview_state.in_reasoning) { ++impl_->preview_state.reasoning_tokens; }
        if (impl_->inkling) {
            const std::string_view raw_bytes =
                !impl_->preserve_special && decoded.special ? std::string_view{} : decoded.bytes;
            const std::string_view presentation_bytes = inkling_bytes(
                *impl_->inkling, impl_->preview_state, token, raw_bytes,
                impl_->inkling_tools.has_value());
            feed_token_bytes(impl_->preview_state, presentation_bytes, impl_->policy,
                             impl_->tool_guard, impl_->preview_output,
                             static_cast<std::uint32_t>(index + 1), nullptr);
            count_fed_token(impl_->preview_state);
            continue;
        }
        if (impl_->muse) {
            // The guidance is reasoning, <|eom|> ends it, and the next message's header opens.
            const std::string_view shown =
                !impl_->preserve_special && decoded.special ? std::string_view{} : decoded.bytes;
            const std::string_view presentation_bytes =
                muse_bytes(*impl_->muse, impl_->preview_state, token, decoded.bytes, shown);
            feed_token_bytes(impl_->preview_state, presentation_bytes, impl_->policy,
                             impl_->tool_guard, impl_->preview_output,
                             static_cast<std::uint32_t>(index + 1), nullptr);
            count_fed_token(impl_->preview_state);
            continue;
        }
        if (impl_->flint || impl_->gemma) {
            // The guidance is reasoning; the close marker followed by a line break closes the
            // channel, as the model's own close does.
            const TokenId close =
                impl_->flint ? impl_->flint->think_close : impl_->gemma->channel_close;
            const std::string_view presentation_bytes =
                token == close && impl_->preview_state.in_reasoning ? std::string_view("</think>\n")
                : !impl_->preserve_special && decoded.special       ? std::string_view{}
                                                                    : decoded.bytes;
            feed_token_bytes(impl_->preview_state, presentation_bytes, impl_->policy,
                             impl_->tool_guard, impl_->preview_output,
                             static_cast<std::uint32_t>(index + 1), nullptr);
            count_fed_token(impl_->preview_state);
            continue;
        }
        // DeepSeek's, Hy4's and compact Qwen4's </think> token closes the reasoning whatever
        // follows it, as in the model's own output.
        const bool token_close = impl_->closes_reasoning(token);
        const std::string_view thinking_bytes =
            token_close ? std::string_view("</think>\n") : decoded.bytes;
        feed_semantic_thinking(impl_->preview_semantic, thinking_bytes);
        const bool shown_close = token_close && impl_->preview_state.in_reasoning;
        const std::string_view presentation_bytes =
            shown_close ? thinking_bytes
            : token_close || (!impl_->preserve_special && decoded.special) ? std::string_view{}
                                                                           : decoded.bytes;
        feed_token_bytes(impl_->preview_state, presentation_bytes, impl_->policy,
                         impl_->tool_guard, impl_->preview_output,
                         static_cast<std::uint32_t>(index + 1), nullptr);
        count_fed_token(impl_->preview_state);
    }
    if (impl_->preview_semantic.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the thinking phase");
    }
    if ((impl_->split_reasoning || impl_->model_opens_reasoning()) &&
        impl_->preview_state.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the reasoning channel");
    }
    impl_->preview_semantic.control_pending = false;
    impl_->preview_semantic.applied         = true;
    impl_->preview_finish_reason            = FinishReason::None;
    impl_->preview_semantic.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    if (impl_->grammar) {
        auto grammar = impl_->grammar->fork();
        grammar->accept(tokens);
        impl_->preview_grammar = std::move(grammar);
    }
    impl_->preview_ready = true;
    return runtime::OutputDecision{
        .accepted_tokens              = static_cast<std::uint32_t>(tokens.size()),
        .prefix_execution_split_after = impl_->preview_execution_split_after,
    };
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    if (bad_words_) {
        bad_words_->pending               = {};
        bad_words_->pending_ready         = true;
        bad_words_->pending.text          = bad_words_->text;
        bad_words_->pending.drop_snapshot = true;
        bad_words_->pending.at            = BadWords::Clock::now();
        bad_words_->pending.first         = bad_words_->text.generated;
    }
    impl_->preview_state            = impl_->state;
    impl_->preview_semantic         = impl_->semantic;
    impl_->preview_prefix_execution = impl_->prefix_execution;
    impl_->preview_execution_split_after.reset();
    impl_->preview_semantic.control_pending = false;
    impl_->preview_output.clear();
    impl_->preview_logprobs.clear();
    impl_->preview_grammar.reset();
    terminalize(impl_->preview_state, impl_->policy, impl_->tool_guard, impl_->preview_output, 0);
    release_logprobs(impl_->preview_state, impl_->preview_logprobs);
    impl_->preview_finish_reason = reason;
    impl_->preview_ready         = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (!bad_words_) { return commit_tokens(); }
    BadWords& words = *bad_words_;
    if (!words.pending_ready) { std::terminate(); }
    BadWords::Pending pending = std::move(words.pending);
    words.pending             = {};
    words.pending_ready       = false;
    PublishedOutput output    = commit_tokens();
    std::vector<TokenLogprob> records = std::exchange(impl_->committed_logprobs, {});
    if (pending.replayed) {
        // The rounds since the hold began are gone; the replay published its round's tokens
        // before the hold.
        words.withheld.clear();
        words.withheld_logprobs.clear();
        PublishedOutput replay = std::move(pending.replay);
        replay.append(std::move(output));
        output = std::move(replay);
        records.insert(records.begin(), std::make_move_iterator(pending.replay_logprobs.begin()),
                       std::make_move_iterator(pending.replay_logprobs.end()));
    }
    if (words.redraw_since) {
        // The round after a rewind draws its position again: the delay ends here.
        words.rewind_seconds +=
            std::chrono::duration<double>(pending.at - *words.redraw_since).count();
        words.redraw_since.reset();
    }
    if (pending.rewound) {
        ++words.rewinds;
        words.dropped_tokens += pending.dropped;
        words.redraw_since = pending.dropped_since;
        if (words.ban_position != pending.ban_position) {
            words.ban_position = pending.ban_position;
            words.bans         = 0;
        }
        ++words.bans;
        impl_->grammar->ban_at(pending.ban_position,
                               std::span<const TokenId>(&pending.ban_token, 1),
                               pending.ban_completions);
    }
    words.text       = std::move(pending.text);
    words.hold       = pending.hold;
    words.hold_token = pending.hold_token;
    // The hold's token is generated in this round when the hold begins or moves here, or when a
    // rewind's position is drawn again; a rewind's own round has not drawn it yet.
    if (!words.hold) {
        words.hold_at.reset();
    } else if (!pending.rewound && *words.hold >= pending.first) {
        words.hold_at = pending.at;
    }
    if (pending.drop_snapshot || !words.hold) { words.snapshot.reset(); }
    if (pending.snapshot && words.hold) {
        words.snapshot       = std::move(pending.snapshot);
        words.snapshot_text  = std::move(pending.snapshot_text);
        words.round_tokens   = std::move(pending.round_tokens);
        words.round_logprobs = std::move(pending.round_logprobs);
        words.round_budget   = pending.round_budget;
        words.round_limit    = pending.round_limit;
    }
    if (pending.withhold && words.hold && !impl_->state.terminal) {
        PublishedOutput released;
        if (pending.release_withheld) {
            released                  = std::exchange(words.withheld, {});
            impl_->committed_logprobs = std::exchange(words.withheld_logprobs, {});
        }
        words.withheld.append(std::move(output));
        words.withheld_logprobs.insert(words.withheld_logprobs.end(),
                                       std::make_move_iterator(records.begin()),
                                       std::make_move_iterator(records.end()));
        output = std::move(released);
    } else {
        PublishedOutput all = std::exchange(words.withheld, {});
        all.append(std::move(output));
        output = std::move(all);
        std::vector<TokenLogprob> released = std::exchange(words.withheld_logprobs, {});
        released.insert(released.end(), std::make_move_iterator(records.begin()),
                        std::make_move_iterator(records.end()));
        impl_->committed_logprobs = std::move(released);
    }
    impl_->grammar->ban_completions(words.completions_banned());
    return output;
}

void OutputSession::allow_bad_words_rewind(bool allowed) {
    if (!bad_words_) { return; }
    BadWords& words = *bad_words_;
    if (words.pending_ready) {
        throw std::logic_error("banned-word rewinds change between rounds only");
    }
    if (allowed && !words.core_allows) { words.floor = words.text.generated; }
    words.core_allows = allowed;
    if (!allowed) {
        // The core keeps no state to return to: nothing is held from here, and what was held is
        // published with the next round.
        words.hold.reset();
        words.snapshot.reset();
    }
    impl_->grammar->ban_completions(words.completions_banned());
}

PublishedOutput OutputSession::commit_tokens() {
    if (impl_ == nullptr || !impl_->preview_ready) { std::terminate(); }
    if (impl_->preview_grammar) {
        *impl_->grammar = std::move(*impl_->preview_grammar);
        impl_->preview_grammar.reset();
    }
    using std::swap;
    swap(impl_->state, impl_->preview_state);
    swap(impl_->semantic, impl_->preview_semantic);
    swap(impl_->prefix_execution, impl_->preview_prefix_execution);
    impl_->commit_loop_words();
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    impl_->committed_logprobs = std::move(impl_->preview_logprobs);
    impl_->preview_logprobs.clear();
    impl_->preview_ready = false;

    for (OutputDelta& delta : output) {
        // The first answer byte ends the window in which a caller may still ask to answer now.
        if (impl_->answer_now && delta.channel == OutputChannel::Content && !delta.text.empty()) {
            impl_->answer_now->mark_answering();
        }
        if (delta.channel == OutputChannel::Content) {
            delta.text = impl_->gemma_tools      ? impl_->gemma_tools->feed(delta.text)
                         : impl_->flint_tools    ? impl_->flint_tools->feed(delta.text)
                         : impl_->mistral5_tools ? impl_->mistral5_tools->feed(delta.text)
                         : impl_->deepseek_tools ? impl_->deepseek_tools->feed(delta.text)
                         : impl_->inkling_tools  ? impl_->inkling_tools->feed(delta.text)
                         : impl_->hy4_tools      ? impl_->hy4_tools->feed(delta.text)
                         : impl_->muse_tools     ? impl_->muse_tools->feed(delta.text)
                                                 : impl_->tool_call_output.feed(delta.text);
        } else if (delta.channel == OutputChannel::Reasoning && impl_->collect_open_reasoning) {
            impl_->open_reasoning.append(delta.text);
        }
    }
    if (impl_->collect_open_reasoning && !impl_->state.in_reasoning) {
        impl_->collect_open_reasoning = false;
        impl_->open_reasoning         = {};
    }
    if (impl_->state.terminal) {
        fi::ToolCallOutputDecoder::Terminal terminal;
        if (impl_->gemma_tools) {
            auto gemma          = impl_->gemma_tools->finish();
            terminal.content    = std::move(gemma.content);
            terminal.tool_calls = std::move(gemma.tool_calls);
            terminal.diagnostics = gemma.diagnostics;
        } else if (impl_->flint_tools) {
            auto flint           = impl_->flint_tools->finish();
            terminal.content     = std::move(flint.content);
            terminal.tool_calls  = std::move(flint.tool_calls);
            terminal.diagnostics = flint.diagnostics;
        } else if (impl_->mistral5_tools) {
            auto mistral5        = impl_->mistral5_tools->finish();
            terminal.content     = std::move(mistral5.content);
            terminal.tool_calls  = std::move(mistral5.tool_calls);
            terminal.diagnostics = mistral5.diagnostics;
        } else if (impl_->deepseek_tools) {
            auto deepseek        = impl_->deepseek_tools->finish();
            terminal.content     = std::move(deepseek.content);
            terminal.tool_calls  = std::move(deepseek.tool_calls);
            terminal.diagnostics = deepseek.diagnostics;
        } else if (impl_->inkling_tools) {
            auto inkling         = impl_->inkling_tools->finish();
            terminal.content     = std::move(inkling.content);
            terminal.tool_calls  = std::move(inkling.tool_calls);
            terminal.diagnostics = inkling.diagnostics;
        } else if (impl_->hy4_tools) {
            auto hy4             = impl_->hy4_tools->finish();
            terminal.content     = std::move(hy4.content);
            terminal.tool_calls  = std::move(hy4.tool_calls);
            terminal.diagnostics = hy4.diagnostics;
        } else if (impl_->muse_tools) {
            auto muse            = impl_->muse_tools->finish();
            terminal.content     = std::move(muse.content);
            terminal.tool_calls  = std::move(muse.tool_calls);
            terminal.diagnostics = muse.diagnostics;
        } else {
            // The collected thinking survives only when the turn ended without closing it.
            terminal =
                impl_->tool_call_output.finish(impl_->preview_finish_reason, impl_->open_reasoning);
        }
        impl_->tool_calls                            = std::move(terminal.tool_calls);
        if (impl_->tool_call_output_contract) {
            for (GeneratedToolCall& call : impl_->tool_calls) {
                call.name = std::string(
                    fi::declared_tool_name(call.name, *impl_->tool_call_output_contract));
            }
        }
        impl_->tool_call_parse                       = terminal.diagnostics;
        if (!terminal.content.empty()) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : output) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content != nullptr) {
                content->text += terminal.content;
            } else {
                output.push_back(OutputDelta{.channel = OutputChannel::Content,
                                             .text    = std::move(terminal.content)});
            }
        }
    }
    return output;
}

std::vector<TokenLogprob> OutputSession::take_content_logprobs() noexcept {
    return impl_ != nullptr ? std::exchange(impl_->committed_logprobs, {})
                            : std::vector<TokenLogprob>{};
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->tool_calls) : std::vector<GeneratedToolCall>{};
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->tool_call_parse : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

bool OutputSession::reasoning_closed() const noexcept {
    if (impl_ == nullptr) { return false; }
    if (impl_->model_opens_reasoning()) {
        // The model ended a reasoning block, the budget or the loop guard ended it, or the model
        // began its answer without one.
        return impl_->semantic.applied || impl_->state.content_started ||
               (impl_->state.reasoning_tokens > 0 && !impl_->state.in_reasoning);
    }
    return impl_->started_in_reasoning && !impl_->prefix_execution.tracking;
}

bool OutputSession::in_tool_call() const noexcept {
    return impl_ != nullptr && impl_->state.in_tool_call;
}

std::optional<TokenId> OutputSession::banned_token() const noexcept {
    if (impl_ == nullptr || !impl_->semantic.applied) { return std::nullopt; }
    // Keep the reasoning opener (<|content_thinking|>, <think>, <|channel>) banned (and
    // speculation disabled) for the remainder of an early-closed response so a multi-token
    // speculative span cannot close a block, traverse a header, and re-open thinking unmasked.
    if (impl_->inkling) { return impl_->inkling->thinking; }
    // Muse's reasoning opens at a header naming `self`: the token that names it.
    if (impl_->muse && impl_->muse->self_recipient >= 0) { return impl_->muse->self_recipient; }
    if (impl_->flint) { return impl_->flint->think_open; }
    if (impl_->gemma) { return impl_->gemma->channel_open; }
    return std::nullopt;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return ThinkingBudgetStats{
        .requested_budget = impl_->requested_budget,
        // Without early close the cap is never enforced, so there is no effective budget.
        .effective_budget      = impl_->early_close_available ? impl_->semantic.budget : std::nullopt,
        .model_thinking_tokens = impl_->semantic.model_thinking_tokens,
        .injected_tokens       = impl_->semantic.injected_tokens,
        .applied               = impl_->semantic.applied,
        .loop_detected         = impl_->semantic.loop_detected,
        .loop_thinking_tokens  = impl_->semantic.loop_thinking_tokens,
        .loop_coverage         = impl_->semantic.loop_coverage,
        .answer_now            = impl_->semantic.answer_now,
        .answer_now_thinking_tokens = impl_->semantic.answer_now_thinking_tokens,
    };
}

BadWordsStats OutputSession::bad_words_stats() const noexcept {
    if (!bad_words_) { return {}; }
    return BadWordsStats{.rewinds        = bad_words_->rewinds,
                         .dropped_tokens = bad_words_->dropped_tokens,
                         .rewind_seconds = bad_words_->rewind_seconds};
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->state.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *impl_->state.matched_stop_order;
    if (index >= impl_->policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return impl_->policy.strings[index].text;
}

} // namespace ninfer::models::qwen3_5
