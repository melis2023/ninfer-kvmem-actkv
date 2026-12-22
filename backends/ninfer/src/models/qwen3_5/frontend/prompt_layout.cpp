#include "models/qwen3_5/frontend/prompt_layout.h"

#include <algorithm>
#include <span>
#include <stdexcept>

namespace ninfer::models::qwen3_5::frontend {
namespace {

constexpr std::string_view kQwenStart   = "<|im_start|>";
constexpr std::string_view kQwenEnd     = "<|im_end|>";
// Gemma 4's turns: <|turn>role\n ... <turn|>, the assistant's role named "model".
constexpr std::string_view kGemmaStart  = "<|turn>";
constexpr std::string_view kGemmaEnd    = "<turn|>";
// Hy4-Flash's turns: <｜hy_start:opensource｜>role<｜hy_middle:opensource｜>...<｜hy_end:opensource｜>.
constexpr std::string_view kHy4Start      = "<｜hy_start:opensource｜>";
constexpr std::string_view kHy4Middle     = "<｜hy_middle:opensource｜>";
constexpr std::string_view kHy4End        = "<｜hy_end:opensource｜>";
constexpr std::string_view kHy4ThinkOpen  = "<think:opensource>";
constexpr std::string_view kHy4ThinkClose = "</think:opensource>";

// Flint's, DeepSeek's and Inkling's turns: a role marker and the turn's text up to the next one;
// no marker closes a turn (DeepSeek's assistant turns end with <｜end▁of▁sentence｜>, Inkling's
// blocks with <|end_message|>, inside the turn).
struct RoleMarker {
    std::string_view marker;
    ChatRole role;
    // A marker directly followed by this one starts no turn of its own.
    std::string_view unless_before = {};
};

// Mistral 5's model writes after [/INST] and after the last of a run of tool results; nothing
// closes its turn but the next marker.
constexpr RoleMarker kMistralRoles[] = {{"[SYSTEM_PROMPT]", ChatRole::System},
                                        {"[INST]", ChatRole::User},
                                        {"[/INST]", ChatRole::Assistant},
                                        {"[TOOL_RESULTS]", ChatRole::Tool},
                                        {"[/TOOL_RESULTS]", ChatRole::Assistant, "[TOOL_RESULTS]"}};
constexpr RoleMarker kFlintRoles[] = {{"<|system|>", ChatRole::System},
                                      {"<|developer|>", ChatRole::Developer},
                                      {"<|user|>", ChatRole::User},
                                      {"<|assistant|>", ChatRole::Assistant},
                                      {"<|observation|>", ChatRole::Tool}};
// DeepSeek's tool results are part of the user turn they follow.
constexpr RoleMarker kDeepSeekRoles[]   = {{"<｜System｜>", ChatRole::System},
                                           {"<｜User｜>", ChatRole::User},
                                           {"<｜Assistant｜>", ChatRole::Assistant}};
// Inkling 2 writes each part of a message as its own block under the message's role marker.
constexpr RoleMarker kInklingRoles[]    = {{"<|message_system|>", ChatRole::System},
                                           {"<|message_user|>", ChatRole::User},
                                           {"<|message_model|>", ChatRole::Assistant},
                                           {"<|message_tool|>", ChatRole::Tool}};
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";

bool template_bytes(const text::TemplateOutput& output, std::size_t begin, std::size_t end) {
    return !text::overlaps(output.literal_spans, begin, end);
}

std::size_t find_marker(const text::TemplateOutput& output, std::string_view marker,
                        std::size_t begin) {
    for (auto pos = output.text.find(marker, begin); pos != std::string::npos;
         pos      = output.text.find(marker, pos + marker.size())) {
        if (template_bytes(output, pos, pos + marker.size())) return pos;
    }
    return std::string::npos;
}

// The first of `roles`' markers at or after `begin`; null where none follows.
const RoleMarker* find_role(const text::TemplateOutput& output, std::span<const RoleMarker> roles,
                            std::size_t begin, std::size_t& at) {
    const RoleMarker* found = nullptr;
    at                      = std::string::npos;
    for (const RoleMarker& role : roles) {
        std::size_t pos = find_marker(output, role.marker, begin);
        while (pos != std::string::npos && !role.unless_before.empty()) {
            const std::size_t next = pos + role.marker.size();
            if (std::string_view(output.text).substr(next, role.unless_before.size()) !=
                    role.unless_before ||
                !template_bytes(output, next, next + role.unless_before.size())) {
                break;
            }
            pos = find_marker(output, role.marker, next);
        }
        if (pos < at) {
            at    = pos;
            found = &role;
        }
    }
    return found;
}

// Muse Glimmer's messages: <|start|>HEADER<|message|>BODY ended by <|eom|> (the role's next
// message follows) or <|eot|>, the header the role and, for an assistant message, its recipient
// (`assistant to=self`, `tool NAME` for a tool result). The generation prompt is a header alone,
// `<|start|>assistant`, which the model completes.
constexpr std::string_view kMuseStart   = "<|start|>";
constexpr std::string_view kMuseMessage = "<|message|>";
constexpr std::string_view kMuseEom     = "<|eom|>";
constexpr std::string_view kMuseEot     = "<|eot|>";

std::optional<ChatRole> muse_role(std::string_view header) {
    const std::string_view word = header.substr(0, header.find(' '));
    if (word == "assistant") return ChatRole::Assistant;
    if (word == "user") return ChatRole::User;
    if (word == "system") return ChatRole::System;
    if (word == "developer") return ChatRole::Developer;
    if (word == "tool") return ChatRole::Tool;
    return std::nullopt;
}

PromptLayout inspect_muse_layout(const text::TemplateOutput& output,
                                 std::span<const Modality> media) {
    PromptLayout result;
    const std::string_view source = output.text;
    for (auto pos = find_marker(output, kMuseStart, 0); pos != std::string::npos;) {
        const std::size_t header_begin = pos + kMuseStart.size();
        const std::size_t next         = find_marker(output, kMuseStart, header_begin);
        const std::size_t limit        = next == std::string::npos ? source.size() : next;
        const std::size_t message      = find_marker(output, kMuseMessage, header_begin);
        if (message == std::string::npos || message > limit) {
            // A header without a body: the generation prompt, which the model completes.
            if (const auto role = muse_role(source.substr(header_begin, limit - header_begin))) {
                result.messages.push_back({*role, pos, limit, limit, limit, false});
                if (*role == ChatRole::Assistant) result.execution_boundaries.push_back(limit);
            }
            pos = next;
            continue;
        }
        const auto role = muse_role(source.substr(header_begin, message - header_begin));
        const std::size_t body_begin = message + kMuseMessage.size();
        const std::size_t close =
            std::min(find_marker(output, kMuseEom, body_begin), find_marker(output, kMuseEot, body_begin));
        const bool closed             = close != std::string::npos && close < limit;
        const std::size_t content_end = closed ? close : limit;
        // <|eom|> and <|eot|> are the same length.
        const std::size_t end = closed ? close + kMuseEot.size() : content_end;
        if (role) {
            result.messages.push_back({*role, pos, body_begin, content_end, end, closed});
            if (*role == ChatRole::Assistant) result.execution_boundaries.push_back(body_begin);
        }
        pos = next;
    }
    // The template writes <|patch|> for each image and <|video|> for each video, in input order.
    for (std::size_t pos = 0; pos < source.size();) {
        const auto image = find_marker(output, "<|patch|>", pos);
        const auto video = find_marker(output, "<|video|>", pos);
        const auto pad   = std::min(image, video);
        if (pad == std::string::npos) break;
        const auto modality        = pad == image ? Modality::Image : Modality::Video;
        constexpr std::size_t size = 9; // <|patch|> and <|video|>
        const auto index           = result.media_placeholders.size();
        if (index >= media.size() || media[index] != modality) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back({{pad, pad + size}, modality, index, pad + size});
        pos = pad + size;
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

// DeepSeek's template writes one <｜deepseek_image｜> per image, in input order; the processor
// expands it into the image's span of the same token. Inkling's writes its image token the same
// way, after an image block's opener.
constexpr std::string_view kDeepSeekImage = "<｜deepseek_image｜>";
constexpr std::string_view kInklingImage  = "<|unused_200054|>";

// Flint's, DeepSeek's and Inkling's layout: each turn ends where the next begins, which closes it,
// since a role marker is a token a turn's text cannot run into (an Inkling message of several
// parts is a turn per part). Flint's template writes no media; DeepSeek's and Inkling's write
// `image_placeholder` for each image.
PromptLayout inspect_marker_layout(const text::TemplateOutput& output,
                                   std::span<const Modality> media,
                                   std::span<const RoleMarker> roles,
                                   std::string_view image_placeholder) {
    if (!media.empty() && image_placeholder.empty()) {
        throw std::invalid_argument("this chat template takes no media");
    }
    PromptLayout result;
    const std::string_view source = output.text;
    std::size_t pos               = 0;
    const RoleMarker* role        = find_role(output, roles, 0, pos);
    while (role != nullptr) {
        const std::size_t content_begin = pos + role->marker.size();
        std::size_t next                = std::string::npos;
        const RoleMarker* following     = find_role(output, roles, content_begin, next);
        const bool closed               = following != nullptr;
        const std::size_t content_end   = closed ? next : source.size();
        result.messages.push_back(
            {role->role, pos, content_begin, content_end, content_end, closed});
        if (role->role == ChatRole::Assistant) {
            result.execution_boundaries.push_back(content_begin);
            if (!closed) {
                // A final assistant prefix that opened a reasoning block and left it open.
                const auto body = source.substr(content_begin, content_end - content_begin);
                result.starts_in_reasoning =
                    body.starts_with("<think>") &&
                    template_bytes(output, content_begin, content_begin + 7) &&
                    find_marker(output, "</think>", content_begin + 7) == std::string::npos;
            }
        }
        role = following;
        pos  = next;
    }
    if (image_placeholder.empty()) return result;
    for (auto at = find_marker(output, image_placeholder, 0); at != std::string::npos;
         at      = find_marker(output, image_placeholder, at + image_placeholder.size())) {
        const auto index = result.media_placeholders.size();
        if (index >= media.size() || media[index] != Modality::Image) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back({{at, at + image_placeholder.size()},
                                             Modality::Image,
                                             index,
                                             at + image_placeholder.size()});
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

} // namespace

std::optional<text::ByteSpan> unique_output_region(const text::TemplateOutput& output,
                                                   std::uint32_t tag) {
    std::optional<text::ByteSpan> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag) continue;
        if (result) return std::nullopt;
        result = text::ByteSpan{region.begin, region.end};
    }
    return result;
}

std::optional<std::size_t> source_boundary(const text::TemplateOutput& output, std::uint32_t tag,
                                           std::size_t offset) {
    std::optional<std::size_t> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag || !region.source_offset) continue;
        const auto begin = *region.source_offset;
        if (offset < begin || offset - begin > region.end - region.begin) continue;
        const auto mapped = region.begin + offset - begin;
        if (result && *result != mapped) return std::nullopt;
        result = mapped;
    }
    for (const auto& mapping : output.boundary_mappings) {
        if (mapping.tag != tag || offset < mapping.source_begin || offset > mapping.source_end)
            continue;
        if (result && *result != mapping.offset) return std::nullopt;
        result = mapping.offset;
    }
    return result;
}

PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                   std::span<const Modality> media, ReasoningLayout reasoning) {
    std::size_t role_at = std::string::npos;
    if (find_marker(output, kQwenStart, 0) == std::string::npos &&
        find_marker(output, kGemmaStart, 0) == std::string::npos &&
        find_marker(output, kHy4Start, 0) == std::string::npos) {
        if (find_marker(output, kMuseStart, 0) != std::string::npos &&
            find_marker(output, kMuseMessage, 0) != std::string::npos) {
            return inspect_muse_layout(output, media);
        }
        if (find_marker(output, "[MODEL_SETTINGS]", 0) != std::string::npos) {
            return inspect_marker_layout(output, media, kMistralRoles, "[IMG]");
        }
        if (find_role(output, kInklingRoles, 0, role_at) != nullptr) {
            return inspect_marker_layout(output, media, kInklingRoles, kInklingImage);
        }
        if (find_role(output, kFlintRoles, 0, role_at) != nullptr) {
            return inspect_marker_layout(output, media, kFlintRoles, {});
        }
        if (find_role(output, kDeepSeekRoles, 0, role_at) != nullptr) {
            return inspect_marker_layout(output, media, kDeepSeekRoles, kDeepSeekImage);
        }
    }
    PromptLayout result;
    const std::string_view source = output.text;
    const bool hy4 =
        find_marker(output, kQwenStart, 0) == std::string::npos &&
        find_marker(output, kGemmaStart, 0) == std::string::npos &&
        find_marker(output, kHy4Start, 0) != std::string::npos;
    const bool gemma =
        !hy4 && find_marker(output, kQwenStart, 0) == std::string::npos &&
        find_marker(output, kGemmaStart, 0) != std::string::npos;
    const std::string_view kStart = hy4 ? kHy4Start : gemma ? kGemmaStart : kQwenStart;
    const std::string_view kEnd   = hy4 ? kHy4End : gemma ? kGemmaEnd : kQwenEnd;
    for (auto pos = find_marker(output, kStart, 0); pos != std::string::npos;) {
        const auto header_end = hy4 ? find_marker(output, kHy4Middle, pos + kStart.size())
                                    : source.find('\n', pos + kStart.size());
        if (header_end == std::string::npos) break;
        const std::size_t body_begin = header_end + (hy4 ? kHy4Middle.size() : 1);
        const auto role = source.substr(pos + kStart.size(), header_end - pos - kStart.size());
        ChatRole parsed;
        if (role == "assistant" || (gemma && role == "model"))
            parsed = ChatRole::Assistant;
        else if (role == "user")
            parsed = ChatRole::User;
        else if (role == "system")
            parsed = ChatRole::System;
        else if (role == "developer")
            parsed = ChatRole::Developer;
        else if (role == "tool")
            parsed = ChatRole::Tool;
        else {
            pos = find_marker(output, kStart, body_begin);
            continue;
        }
        const auto next  = find_marker(output, kStart, body_begin);
        const auto close = find_marker(output, kEnd, body_begin);
        const bool closed =
            close != std::string::npos && (next == std::string::npos || close < next);
        const auto content_end = closed ? close : next == std::string::npos ? source.size() : next;
        auto end               = closed ? close + kEnd.size() : content_end;
        if (closed && !hy4 && end < source.size() && source[end] == '\n') ++end;
        result.messages.push_back({parsed, pos, body_begin, content_end, end, closed});
        if (parsed == ChatRole::Assistant) {
            result.execution_boundaries.push_back(body_begin);
            const std::string_view open_tag  = hy4 ? kHy4ThinkOpen : std::string_view("<think>");
            const std::string_view close_tag = hy4 ? kHy4ThinkClose : std::string_view("</think>");
            const auto body = source.substr(body_begin, content_end - body_begin);
            if (!hy4) {
                const std::string_view open  = reasoning_open(reasoning);
                const std::string_view close = reasoning_close(reasoning);
                if (body.starts_with(open) &&
                    template_bytes(output, body_begin, body_begin + open.size())) {
                    result.execution_boundaries.push_back(body_begin + open.size());
                    const auto reasoning_end =
                        find_marker(output, close, body_begin + open.size());
                    if (reasoning_end != std::string::npos && reasoning_end < content_end) {
                        result.execution_boundaries.push_back(reasoning_end + close.size());
                    }
                }
            }
            if (!closed && next == std::string::npos) {
                // Only the final assistant prefix controls the initial output channel.
                const auto open_end =
                    body.starts_with(open_tag) &&
                            template_bytes(output, body_begin, body_begin + open_tag.size())
                        ? body_begin + open_tag.size()
                        : std::string::npos;
                const auto close_think = open_end == std::string::npos
                                             ? std::string::npos
                                             : find_marker(output, close_tag, open_end);
                result.starts_in_reasoning =
                    open_end != std::string::npos && close_think == std::string::npos;
            }
        }
        pos = next;
    }
    if (hy4) {
        if (!media.empty()) {
            throw std::invalid_argument("Hy4-Flash text frontend takes no media");
        }
        return result;
    }

    // Gemma 4's template writes one <|image|> or <|video|> per media input, in input order; the
    // processor adds the begin and end markers around the soft tokens it expands it into.
    if (gemma) {
        for (std::size_t pos = 0; pos < source.size();) {
            const auto image = find_marker(output, "<|image|>", pos);
            const auto video = find_marker(output, "<|video|>", pos);
            const auto pad   = std::min(image, video);
            if (pad == std::string::npos) break;
            const auto modality = pad == image ? Modality::Image : Modality::Video;
            constexpr std::size_t size = 9; // <|image|> and <|video|>
            const auto index       = result.media_placeholders.size();
            if (index >= media.size() || media[index] != modality) {
                throw std::invalid_argument(
                    "chat template media placeholders must match input count, type and order");
            }
            result.media_placeholders.push_back({{pad, pad + size}, modality, index, pad + size});
            pos = pad + size;
        }
        if (result.media_placeholders.size() != media.size()) {
            throw std::invalid_argument("chat template omitted an input media placeholder");
        }
        return result;
    }
    // Each media input contributes one complete Qwen placeholder in input order.
    for (std::size_t pos = 0; pos < source.size();) {
        const auto image = find_marker(output, "<|image_pad|>", pos);
        const auto video = find_marker(output, "<|video_pad|>", pos);
        const auto pad   = std::min(image, video);
        if (pad == std::string::npos) break;
        const auto modality = pad == image ? Modality::Image : Modality::Video;
        const std::string_view token =
            modality == Modality::Image ? "<|image_pad|>" : "<|video_pad|>";
        if (pad < kVisionStart.size() ||
            source.substr(pad - kVisionStart.size(), kVisionStart.size()) != kVisionStart ||
            source.substr(pad + token.size(), kVisionEnd.size()) != kVisionEnd ||
            !template_bytes(output, pad - kVisionStart.size(),
                            pad + token.size() + kVisionEnd.size())) {
            throw std::invalid_argument(
                "chat template media pad requires a complete Qwen vision wrapper");
        }
        const auto index = result.media_placeholders.size();
        if (index >= media.size() || media[index] != modality) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back({{pad, pad + token.size()},
                                             modality,
                                             index,
                                             pad + token.size() + kVisionEnd.size()});
        pos = pad + token.size();
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

} // namespace ninfer::models::qwen3_5::frontend
