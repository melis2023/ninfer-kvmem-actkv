#pragma once

// --loop-adapter, --loop-passes, --loop-cd-mode, --loop-cd-omega, --loop-cd-ref,
// --loop-halt-threshold, --loop-early-exit and --loop-scope, which ninfer, ninfer-serve and
// ninfer-perplexity share: the loop adapter a Qwen3.5-core, Qwen3.8-Flash-Next or DeepSeek-V4.1
// model runs and how, and LoopCD on Inkling 2's looped core (LoopDepthOptions).

#include "ninfer/model_enums.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

// The help lines, in the 32-column layout of ninfer's and ninfer-serve's help.
inline constexpr const char* kLoopDepthHelp =
    "  --loop-adapter PATH           A loop adapter overlay (docs/looped-qwen.md),\n"
    "                                or OWNER/REPO[:FILE] on the Hugging Face Hub:\n"
    "                                its loop, and its MTP head if it has one,\n"
    "                                replace the artifact's own\n"
    "  --loop-passes N               A model with a loop adapter (docs/looped-qwen.md):\n"
    "                                passes over its core layers (default: the\n"
    "                                adapter's, 3 for Looped Qwen3.8-27B, 2 for\n"
    "                                Looped Flash-Next and DeepSeek-V4.1's 1017\n"
    "                                adapters; 1 runs the base model)\n"
    "  --loop-cd-mode hidden|logits|adaptive\n"
    "                                LoopCD's form: hidden extrapolates the last\n"
    "                                pass's state (default); logits runs the\n"
    "                                coda and head again from the reference\n"
    "                                pass and extrapolates the logits; adaptive\n"
    "                                scales that weight by the top-2 margin\n"
    "                                (Inkling 2 only)\n"
    "  --loop-cd-omega X|auto        LoopCD weight, adaptive's largest (auto: the\n"
    "                                artifact's with three or more passes, 0.15\n"
    "                                for Looped Qwen3.8-27B; DeepSeek-V4.1's from\n"
    "                                two passes; 0 turns it off).\n"
    "                                A request with thinking off runs without\n"
    "                                it. Inkling 2: off unless given, for every\n"
    "                                request\n"
    "  --loop-cd-ref prev|first      LoopCD reference: the pass before the last\n"
    "                                (default; Inkling 2: the first pass) or the\n"
    "                                first pass\n"
    "  --loop-halt-threshold X|auto  A DeepSeek-V4.1 adapter with a halting head: a\n"
    "                                token keeps the state of the pass where the\n"
    "                                head's probability reaches X, 0 < X < 1 (auto:\n"
    "                                the artifact's, 0.5 for the 1214 adapters; 0\n"
    "                                lets every token take every pass)\n"
    "  --loop-early-exit on|off      With that head: a decode step whose every\n"
    "                                token has halted skips the passes left. Not\n"
    "                                exact: later tokens read other attention rows\n"
    "                                in those passes, so an answer also depends on\n"
    "                                the drafts and on the requests beside it\n"
    "                                (default off)\n"
    "  --loop-scope all|thinking     A DeepSeek-V4.1 adapter: the generated tokens its\n"
    "                                passes apply to. thinking: the reasoning alone;\n"
    "                                from </think> on, the answer and its tool\n"
    "                                calls take one pass, at about the base model's\n"
    "                                speed. Prompts take every pass (default all)\n";

[[nodiscard]] inline const char* loop_cd_reference_name(LoopCdReference reference) {
    switch (reference) {
    case LoopCdReference::Artifact: return "artifact";
    case LoopCdReference::Previous: return "prev";
    case LoopCdReference::First: return "first";
    }
    return "artifact";
}

[[nodiscard]] inline const char* loop_cd_mode_name(LoopCdMode mode) {
    switch (mode) {
    case LoopCdMode::Hidden: return "hidden";
    case LoopCdMode::Logits: return "logits";
    case LoopCdMode::Adaptive: return "adaptive";
    }
    return "hidden";
}

// Applies `option` when it is one of the loop flags, taking its argument from `value()`; false
// leaves it to the caller.
template <class Value>
bool parse_loop_depth_option(std::string_view option, LoopDepthOptions& out, Value&& value) {
    if (option == "--loop-adapter") {
        const std::string path(value());
        if (path.empty()) { throw std::invalid_argument("--loop-adapter needs a path"); }
        out.adapter = path;
        return true;
    }
    if (option == "--loop-passes") {
        const std::string_view text(value());
        std::uint32_t passes = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), passes);
        if (error != std::errc{} || end != text.data() + text.size() || passes == 0) {
            throw std::invalid_argument("--loop-passes must be a positive integer");
        }
        out.passes = passes;
        return true;
    }
    if (option == "--loop-cd-omega") {
        const std::string text(value());
        if (text == "auto") {
            out.cd_omega.reset();
            return true;
        }
        std::size_t used = 0;
        float omega      = 0;
        try {
            omega = std::stof(text, &used);
        } catch (const std::exception&) { used = 0; }
        if (used != text.size() || !std::isfinite(omega)) {
            throw std::invalid_argument("--loop-cd-omega must be a finite number or auto");
        }
        out.cd_omega = omega;
        return true;
    }
    if (option == "--loop-halt-threshold") {
        const std::string text(value());
        if (text == "auto") {
            out.halt_threshold.reset();
            return true;
        }
        std::size_t used = 0;
        float threshold  = -1;
        try {
            threshold = std::stof(text, &used);
        } catch (const std::exception&) { used = 0; }
        if (used != text.size() || !(threshold >= 0 && threshold < 1)) {
            throw std::invalid_argument("--loop-halt-threshold must lie in [0, 1) or be auto");
        }
        out.halt_threshold = threshold;
        return true;
    }
    if (option == "--loop-early-exit") {
        const std::string_view text(value());
        if (text != "on" && text != "off") {
            throw std::invalid_argument("--loop-early-exit must be on or off");
        }
        out.early_exit = text == "on";
        return true;
    }
    if (option == "--loop-scope") {
        const std::string_view text(value());
        if (text != "all" && text != "thinking") {
            throw std::invalid_argument("--loop-scope must be all or thinking");
        }
        out.scope = text == "all" ? LoopScope::All : LoopScope::Thinking;
        return true;
    }
    if (option == "--loop-cd-mode") {
        const std::string_view text(value());
        if (text == "hidden") {
            out.cd_mode = LoopCdMode::Hidden;
        } else if (text == "logits") {
            out.cd_mode = LoopCdMode::Logits;
        } else if (text == "adaptive") {
            out.cd_mode = LoopCdMode::Adaptive;
        } else {
            throw std::invalid_argument("--loop-cd-mode must be hidden, logits or adaptive");
        }
        return true;
    }
    if (option == "--loop-cd-ref") {
        const std::string_view text(value());
        if (text == "prev") {
            out.cd_reference = LoopCdReference::Previous;
        } else if (text == "first") {
            out.cd_reference = LoopCdReference::First;
        } else {
            throw std::invalid_argument("--loop-cd-ref must be prev or first");
        }
        return true;
    }
    return false;
}

} // namespace ninfer::product
