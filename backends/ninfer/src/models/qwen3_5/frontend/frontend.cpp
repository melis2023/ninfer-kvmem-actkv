#include "models/qwen3_5/frontend/frontend.h"

#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/deepseek_output.h"
#include "models/qwen3_5/frontend/flint_output.h"
#include "models/qwen3_5/frontend/gemma_output.h"
#include "models/qwen3_5/frontend/hy4_output.h"
#include "models/qwen3_5/frontend/inkling_output.h"
#include "models/qwen3_5/frontend/maintained_template.h"
#include "models/qwen3_5/frontend/muse_output.h"
#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/mistral5_output.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/steering.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/qwen3_5/frontend/ngram_sources.h"
#include "models/qwen3_5/program/prefix/block_keys.h"
#include "runtime/engine/diagnostics.h"
#include "text/unicode.h"
#include "text/bad_words.h"
#include "text/banned_scripts.h"
#include "text/structured_output.h"
#include <mutex>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {
namespace {

using Json   = nlohmann::json;
using Clock  = std::chrono::steady_clock;
namespace fi = frontend;

constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kThinkingControl =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n</think>\n\n";
static_assert(kThinkingControl.ends_with(fi::kCanonicalReasoningCloseSerialization));
// The early-close guidance of DeepSeek-V4.1, Flint, Gemma 4 and Qwen4's compact layout, which
// each one's close marker follows (</think>, </think>, <channel|> and </think>).
constexpr std::string_view kDeepSeekThinkingGuidance =
    "\n\nConsidering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.";
constexpr double kRescaleFactor = 1.0 / 255.0;
constexpr double kVideoFps      = 2.0;
constexpr int kVideoMinFrames   = 4;
constexpr int kVideoMaxFrames   = 768;

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::int64_t require_integer(const Json& object, std::string_view field,
                             std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an integer");
    }
    return object.at(key).get<std::int64_t>();
}

double require_number(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be a number");
    }
    return object.at(key).get<double>();
}

double number_or_default(const Json& object, std::string_view field, std::string_view resource,
                         double default_value) {
    const std::string key(field);
    return object.contains(key) ? require_number(object, field, resource) : default_value;
}

std::int64_t integer_or_default(const Json& object, std::string_view field,
                                std::string_view resource, std::int64_t default_value) {
    const std::string key(field);
    return object.contains(key) ? require_integer(object, field, resource) : default_value;
}

const Json& require_object(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_object()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an object");
    }
    return object.at(key);
}

std::uint64_t positive_u64(std::int64_t value, std::string_view field) {
    if (value <= 0) { throw std::invalid_argument(std::string(field) + " must be positive"); }
    return static_cast<std::uint64_t>(value);
}

void validate_pixel_pipeline(const Json& config, std::string_view resource) {
    for (const char* flag : {"do_resize", "do_rescale", "do_normalize", "do_convert_rgb"}) {
        if (config.contains(flag) && (!config[flag].is_boolean() || !config[flag].get<bool>())) {
            throw std::invalid_argument(std::string(resource) + "." + flag +
                                        " must be enabled for the compiled pixel pipeline");
        }
    }
    if (config.contains("resample") &&
        (!config["resample"].is_number_integer() || config["resample"].get<int>() != 3)) {
        throw std::invalid_argument(std::string(resource) +
                                    ".resample must select bicubic interpolation");
    }
    if (require_integer(config, "patch_size", resource) != 16 ||
        require_integer(config, "temporal_patch_size", resource) != 2 ||
        require_integer(config, "merge_size", resource) != 2) {
        throw std::invalid_argument(std::string(resource) +
                                    " does not match the compiled Vision patch geometry");
    }
    const auto require_half_triplet = [&](std::string_view field) {
        const std::string key(field);
        if (!config.contains(key) || !config.at(key).is_array() || config.at(key).size() != 3) {
            throw std::invalid_argument(std::string(resource) + "." + key +
                                        " must contain three values");
        }
        for (const Json& value : config.at(key)) {
            if (!value.is_number() || value.get<double>() != 0.5) {
                throw std::invalid_argument(std::string(resource) + "." + key +
                                            " does not match the compiled normalization");
            }
        }
    };
    require_half_triplet("image_mean");
    require_half_triplet("image_std");
    if (number_or_default(config, "rescale_factor", resource, kRescaleFactor) != kRescaleFactor) {
        throw std::invalid_argument(std::string(resource) +
                                    ".rescale_factor does not match the compiled normalization");
    }
}

fi::ProcessorOptions processor_options(const FrontendResources& resources) {
    const Json image =
        parse_resource_json(resources.preprocessor_config_json, "preprocessor_config.json");
    const Json video = parse_resource_json(resources.video_preprocessor_config_json,
                                           "video_preprocessor_config.json");
    validate_pixel_pipeline(image, "preprocessor_config.json");
    validate_pixel_pipeline(video, "video_preprocessor_config.json");

    const Json& image_size = require_object(image, "size", "preprocessor_config.json");
    const Json& video_size = require_object(video, "size", "video_preprocessor_config.json");

    fi::ProcessorOptions options;
    options.image_min_pixels =
        positive_u64(require_integer(image_size, "shortest_edge", "preprocessor_config.json.size"),
                     "image shortest_edge");
    options.image_max_pixels =
        positive_u64(require_integer(image_size, "longest_edge", "preprocessor_config.json.size"),
                     "image longest_edge");
    options.video_min_pixels = positive_u64(
        require_integer(video_size, "shortest_edge", "video_preprocessor_config.json.size"),
        "video shortest_edge");
    options.video_max_pixels = positive_u64(
        require_integer(video_size, "longest_edge", "video_preprocessor_config.json.size"),
        "video longest_edge");
    options.video_fps =
        number_or_default(video, "fps", "video_preprocessor_config.json", kVideoFps);
    options.video_min_frames = static_cast<int>(
        integer_or_default(video, "min_frames", "video_preprocessor_config.json", kVideoMinFrames));
    options.video_max_frames = static_cast<int>(
        integer_or_default(video, "max_frames", "video_preprocessor_config.json", kVideoMaxFrames));
    if (options.video_fps != kVideoFps || options.video_min_frames != kVideoMinFrames ||
        options.video_max_frames != kVideoMaxFrames) {
        throw std::invalid_argument(
            "video_preprocessor_config.json does not match registered sampling defaults");
    }

    return options;
}

// Gemma 4's processor_config.json: patches of 16 pooled 3 x 3, pixels rescaled by 1/255 with no
// normalization (or a mean of 0 and a deviation of 1), bicubic resizing, and the soft-token
// budgets of an image and of a video frame.
fi::GemmaMediaOptions gemma_media_options(const FrontendResources& resources) {
    constexpr std::string_view kResource = "processor_config.json";
    const Json config = parse_resource_json(resources.processor_config_json, kResource);
    const Json& image = require_object(config, "image_processor", kResource);
    const Json& video = require_object(config, "video_processor", kResource);
    fi::GemmaMediaOptions out;
    for (const auto* processor : {&image, &video}) {
        if (require_integer(*processor, "patch_size", kResource) != out.patch ||
            require_integer(*processor, "pooling_kernel_size", kResource) != out.pooling) {
            throw std::invalid_argument(
                "processor_config.json does not match the compiled Gemma 4 patch geometry");
        }
        if (processor->contains("resample") && (!(*processor)["resample"].is_number_integer() ||
                                                (*processor)["resample"].get<int>() != 3)) {
            throw std::invalid_argument(
                "processor_config.json resample must select bicubic interpolation");
        }
        if (number_or_default(*processor, "rescale_factor", kResource, 1.0 / 255.0) !=
            1.0 / 255.0) {
            throw std::invalid_argument(
                "processor_config.json rescale_factor does not match the compiled pixels");
        }
        for (const char* field : {"image_mean", "image_std"}) {
            if (!processor->contains(field)) { continue; }
            const Json& values = processor->at(field);
            const double expected = std::string_view(field) == "image_mean" ? 0.0 : 1.0;
            if (!values.is_array() || values.size() != 3 ||
                std::any_of(values.begin(), values.end(), [&](const Json& value) {
                    return !value.is_number() || value.get<double>() != expected;
                })) {
                throw std::invalid_argument(
                    "processor_config.json normalization does not match the compiled pixels");
            }
        }
    }
    out.image_tokens = fi::gemma_budget_at_most(static_cast<std::uint64_t>(
        positive_u64(require_integer(image, "max_soft_tokens", kResource), "max_soft_tokens")));
    out.video_tokens = fi::gemma_budget_at_most(static_cast<std::uint64_t>(
        positive_u64(require_integer(video, "max_soft_tokens", kResource), "max_soft_tokens")));
    out.frames = static_cast<int>(
        positive_u64(integer_or_default(video, "num_frames", kResource, 32), "num_frames"));
    return out;
}

// DeepSeek-V4.1's processor_config.json (the converter's transcription of the release's
// image_processor.py): patches of 14 merged 3 x 3, the minimum pixels and the token budget of an
// image, no aspect cap, the bicubic resize onto gray 127, values (x / 255 - 0.5) / 0.5.
fi::DeepSeekMediaOptions deepseek_media_options(const FrontendResources& resources) {
    constexpr std::string_view kResource = "processor_config.json";
    const Json config = parse_resource_json(resources.processor_config_json, kResource);
    const Json& image = require_object(config, "image_processor", kResource);
    fi::DeepSeekMediaOptions out;
    const auto values = [&](const char* field, double expected) {
        const Json& v = image.contains(field) ? image.at(field) : Json();
        return v.is_array() && v.size() == 3 &&
               std::all_of(v.begin(), v.end(), [&](const Json& x) {
                   return x.is_number() && x.get<double>() == expected;
               });
    };
    if (require_integer(image, "patch_size", kResource) != out.patch ||
        require_integer(image, "downsample_ratio", kResource) != out.merge ||
        !image.contains("max_wh_ratio") || !image.at("max_wh_ratio").is_null() ||
        require_integer(image, "resample", kResource) != 3 || !values("pad_color", 127.0) ||
        !values("image_mean", 0.5) || !values("image_std", 0.5) ||
        image.value("image_token", std::string()) != fi::kDeepSeekMediaPads.image) {
        throw std::invalid_argument(
            "processor_config.json does not match the compiled DeepSeek-V4.1 image processing");
    }
    out.min_pixels = positive_u64(require_integer(image, "min_pixels", kResource), "min_pixels");
    const std::uint64_t tokens =
        positive_u64(require_integer(image, "max_image_tokens", kResource), "max_image_tokens");
    if (tokens < 4 || tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("processor_config.json max_image_tokens is out of range");
    }
    out.max_tokens = static_cast<std::uint32_t>(tokens);
    return out;
}

// Inkling 2's processor_config.json (the converter's description of the release's image
// processing): patches of 20 merged 2 x 2, the cell budget of an image, padding -1, values
// (x / 255 - 0.5) / 0.5.
fi::ImageGridOptions inkling_media_options(const FrontendResources& resources) {
    constexpr std::string_view kResource = "processor_config.json";
    const Json config = parse_resource_json(resources.processor_config_json, kResource);
    const Json& image = require_object(config, "image_processor", kResource);
    fi::ImageGridOptions out;
    const auto values = [&](const char* field, double expected) {
        const Json& v = image.contains(field) ? image.at(field) : Json();
        return v.is_array() && v.size() == 3 &&
               std::all_of(v.begin(), v.end(), [&](const Json& x) {
                   return x.is_number() && x.get<double>() == expected;
               });
    };
    if (require_integer(image, "patch_size", kResource) != out.patch ||
        require_integer(image, "merge_size", kResource) != out.merge ||
        !image.contains("pad_value") || !image.at("pad_value").is_number() ||
        image.at("pad_value").get<double>() != -1.0 || !values("image_mean", 0.5) ||
        !values("image_std", 0.5) ||
        image.value("image_token", std::string()) != fi::kInklingMediaPads.image) {
        throw std::invalid_argument(
            "processor_config.json does not match the compiled Inkling 2 image processing");
    }
    const std::uint64_t tokens =
        positive_u64(require_integer(image, "max_image_tokens", kResource), "max_image_tokens");
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("processor_config.json max_image_tokens is out of range");
    }
    out.max_tokens = static_cast<std::uint32_t>(tokens);
    return out;
}

// Muse Glimmer 1.5's processor_config.json (the release's, kept as stored): patches of 14 in pairs
// of frames merged 2 x 2, values (x / 255 - 0.5) / 0.5, an image's cell budget; a video's frames a
// second, its most frames, its cell budget a pair and its compression ratio, the square of the
// tower's pooling.
fi::MuseMediaOptions muse_media_options(const FrontendResources& resources) {
    constexpr std::string_view kResource = "processor_config.json";
    const Json config = parse_resource_json(resources.processor_config_json, kResource);
    const Json& image = require_object(config, "image_processor", kResource);
    const Json& video = require_object(config, "video_processor", kResource);
    fi::MuseMediaOptions out;
    const auto values = [](const Json& processor, const char* field, double expected) {
        const Json& v = processor.contains(field) ? processor.at(field) : Json();
        return v.is_array() && v.size() == 3 &&
               std::all_of(v.begin(), v.end(), [&](const Json& x) {
                   return x.is_number() && x.get<double>() == expected;
               });
    };
    for (const Json* processor : {&image, &video}) {
        if (require_integer(*processor, "patch_size", kResource) != out.patch ||
            require_integer(*processor, "merge_size", kResource) != out.merge ||
            require_integer(*processor, "temporal_patch_size", kResource) != 2 ||
            number_or_default(*processor, "rescale_factor", kResource, 1.0 / 255.0) !=
                1.0 / 255.0 ||
            !values(*processor, "image_mean", 0.5) || !values(*processor, "image_std", 0.5)) {
            throw std::invalid_argument(
                "processor_config.json does not match the compiled Muse Glimmer media processing");
        }
    }
    // torchvision resizes Lanczos (1) as it does bicubic (3).
    if (const std::int64_t resample = integer_or_default(image, "resample", kResource, 1);
        resample != 1 && resample != 3) {
        throw std::invalid_argument(
            "processor_config.json resample must select Lanczos or bicubic interpolation");
    }
    const auto bounded = [&](const Json& processor, const char* field) {
        const std::uint64_t value =
            positive_u64(require_integer(processor, field, kResource), field);
        if (value > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("processor_config.json " + std::string(field) +
                                        " is out of range");
        }
        return static_cast<std::uint32_t>(value);
    };
    out.image_tokens = bounded(image, "max_image_tokens");
    out.frame_tokens = bounded(video, "max_video_frame_tokens");
    out.frames       = static_cast<int>(std::min<std::uint64_t>(
        bounded(video, "num_frames"), std::uint64_t(std::numeric_limits<int>::max())));
    out.fps          = number_or_default(video, "fps", kResource, 2.0);
    const std::uint32_t ratio = bounded(video, "video_compression_ratio");
    out.pool                  = 1;
    while (std::uint64_t(out.pool + 1) * std::uint64_t(out.pool + 1) <= ratio) { ++out.pool; }
    if (std::uint32_t(out.pool * out.pool) != ratio || !(out.fps > 0.0) || out.frames < 2) {
        throw std::invalid_argument(
            "processor_config.json video_compression_ratio must be a square and fps and "
            "num_frames positive");
    }
    return out;
}

void validate_tokenizer_config(const FrontendResources& resources) {
    const Json tokenizer_config =
        parse_resource_json(resources.tokenizer_config_json, "tokenizer_config.json");
    if (tokenizer_config.value("add_bos_token", true) ||
        tokenizer_config.value("add_prefix_space", true)) {
        throw std::invalid_argument(
            "tokenizer_config.json does not match Qwen3.5 tokenizer prefix semantics");
    }
    if (!tokenizer_config.contains("pad_token") || !tokenizer_config.at("pad_token").is_string() ||
        tokenizer_config.at("pad_token").get<std::string>() != "<|endoftext|>") {
        throw std::invalid_argument(
            "tokenizer_config.json does not use the official <|endoftext|> pad token");
    }
}

fi::CompiledChatTemplate compile_chat_template(const FrontendResources& resources,
                                               const std::filesystem::path& override_path,
                                               const DiagnosticObserver* diagnostics, bool qwen) {
    if (qwen) { validate_tokenizer_config(resources); }
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    const auto config             = nlohmann::ordered_json::parse(resources.tokenizer_config_json);
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    std::string source(resources.chat_template_jinja);
    std::string name = "artifact:chat_template.jinja";
    if (!override_path.empty()) {
        name = override_path.string();
        std::ifstream file(override_path, std::ios::binary | std::ios::ate);
        if (!file) throw std::invalid_argument("cannot read chat template: " + name);
        const auto size = file.tellg();
        if (size <= 0 || size > 16 * 1024 * 1024) {
            throw std::invalid_argument(
                "chat template must be a nonempty UTF-8 source file up to 16 MiB: " + name);
        }
        source.resize(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(source.data(), static_cast<std::streamsize>(source.size()))) {
            throw std::invalid_argument("cannot read chat template: " + name);
        }
    }
    const auto maintained = override_path.empty() ? fi::maintained_template(source) : std::nullopt;
    const DiagnosticObserver observer = diagnostics ? *diagnostics : DiagnosticObserver{};
    if (maintained && maintained->replaces) {
        runtime::publish_diagnostic(
            observer, DiagnosticLevel::Info,
            "chat template: the artifact stores an earlier text of NInfer's %.*s template; the "
            "current one renders in its place",
            static_cast<int>(maintained->release.size()), maintained->release.data());
        return fi::CompiledChatTemplate::resolve(maintained->source, std::string(maintained->name),
                                                 std::move(tokens));
    }
    auto compiled = fi::CompiledChatTemplate::resolve(source, std::move(name), tokens);
    if (maintained && qwen) {
        compiled.set_fallback(fi::CompiledChatTemplate::resolve(
            maintained->source, std::string(maintained->name), std::move(tokens)));
        runtime::publish_diagnostic(
            observer, DiagnosticLevel::Info,
            "chat template: %.*s's official text; NInfer's %.*s renders the conversations it "
            "refuses (a system or developer message after the first message, tool results without "
            "their user message)",
            static_cast<int>(maintained->release.size()), maintained->release.data(),
            static_cast<int>(maintained->name.size()), maintained->name.data());
    }
    return compiled;
}

[[noreturn]] void throw_processor_error(const fi::ProcessorError& error) {
    switch (error.kind()) {
    case fi::ProcessorErrorKind::BudgetExceeded:
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
    case fi::ProcessorErrorKind::ContextLengthExceeded:
        throw RequestError(RequestErrorKind::ContextLengthExceeded, error.what());
    case fi::ProcessorErrorKind::InvalidMedia:
        throw RequestError(RequestErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown Qwen3.5 processor error kind");
}

[[noreturn]] void throw_context_length_exceeded(std::uint32_t max_context) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       "prepared prompt exceeds Engine max_context " + std::to_string(max_context));
}

std::vector<fi::ChatMessage> convert_messages(std::vector<ChatMessage> messages) {
    std::vector<fi::ChatMessage> result;
    result.reserve(messages.size());
    for (ChatMessage& source : messages) {
        fi::ChatMessage target;
        target.role              = source.role;
        target.reasoning_content = std::move(source.reasoning_content);
        target.tool_call_id      = std::move(source.tool_call_id);
        target.tool_calls.reserve(source.tool_calls.size());
        for (ToolCall& call : source.tool_calls) {
            target.tool_calls.push_back(
                fi::ToolCall{.id             = std::move(call.id),
                             .name           = std::move(call.name),
                             .arguments_json = std::move(call.arguments_json)});
        }
        target.parts.reserve(source.parts.size());
        for (MessagePart& part : source.parts) {
            switch (part.kind) {
            case MessagePartKind::Text:
                target.parts.push_back(fi::ChatPart::text_part(std::move(part.text)));
                target.parts.back().continues_previous = part.continues_previous;
                break;
            case MessagePartKind::Media: {
                if (part.media.bytes.empty()) {
                    throw std::invalid_argument("frontend media input contains no owning bytes");
                }
                fi::MediaData media;
                media.source_name         = std::move(part.media.source_name);
                media.media_type          = std::move(part.media.media_type);
                media.bytes               = std::move(part.media.bytes);
                media.image_resize_policy = part.media.image_resize_policy;
                media.image_detail        = part.media.image_detail;
                switch (part.media.kind) {
                case MediaKind::Image:
                    target.parts.push_back(fi::ChatPart::image(std::move(media)));
                    break;
                case MediaKind::Video:
                    target.parts.push_back(fi::ChatPart::video(std::move(media)));
                    break;
                default:
                    throw std::invalid_argument("frontend media kind is invalid");
                }
                break;
            }
            default:
                throw std::invalid_argument("frontend message-part kind is invalid");
            }
        }
        result.push_back(std::move(target));
    }
    return result;
}

// PromptOptions::response_format as OpenAI's response format object, the two forms mistral-common
// reads, with the schema's members in their given order.
std::string template_response_format(const StructuredOutputOptions& format) {
    using Ordered = nlohmann::ordered_json;
    switch (format.kind) {
    case StructuredOutputKind::None:
        return {};
    case StructuredOutputKind::JsonObject:
        return Ordered{{"type", "json_object"}}.dump();
    case StructuredOutputKind::JsonSchema: {
        Ordered schema = Ordered::parse(format.schema, nullptr, false);
        if (schema.is_discarded()) {
            throw std::invalid_argument("prompt response_format schema is not JSON");
        }
        return Ordered{{"type", "json_schema"}, {"json_schema", {{"schema", std::move(schema)}}}}
            .dump();
    }
    default:
        throw std::invalid_argument("prompt response_format takes a JSON object or a JSON Schema");
    }
}

fi::ChatRenderOptions render_options(const PromptOptions& options, fi::ToolCallSyntax syntax,
                                     std::span<const PromptCacheMarker> cache_markers = {}) {
    std::string response_format = template_response_format(options.response_format);
    fi::ChatRenderOptions rendered{.continuation              = options.continuation,
                                   .enable_thinking           = options.enable_thinking,
                                   .reasoning_effort          = options.reasoning_effort,
                                   .preserve_thinking         = options.preserve_thinking,
                                   .chat_template_kwargs_json = options.chat_template_kwargs_json,
                                   .add_vision_id             = options.add_vision_id,
                                   .tool_jsons                = options.tool_jsons,
                                   .response_format_json      = std::move(response_format),
                                   .forced_tool_name          = options.forced_tool_name,
                                   .open_answer               = options.open_answer,
                                   .tool_call_syntax          = syntax};
    rendered.cache_markers.assign(cache_markers.begin(), cache_markers.end());
    return rendered;
}

// Starts the build of the request's live ngram index over copies of its final prompt tokens and
// tool sources, which the prompt keeps for its own use.
void build_ngram_index(PreparedPromptData& prompt) {
    prompt.ngram_index = detail::NgramIndexBuild::start(prompt.ngram_boundaries, prompt.token_ids,
                                                        prompt.ngram_sources);
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

void assign_text_positions(PreparedPromptData& prompt) {
    const std::size_t count = prompt.token_ids.size();
    prompt.token_types.assign(count, 0);
    prompt.positions.resize(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t index = 0; index < count; ++index) {
            if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("prepared prompt position exceeds int32 range");
            }
            prompt.positions[axis * count + index] = static_cast<std::int32_t>(index);
        }
    }
    prompt.rope_delta = 0;
}

// Returns the number of context positions a graft occupies.
std::uint32_t graft_context_slots(const PromptGraft& graft) {
    if (graft.kind == GraftKind::PrefillKV) {
        return static_cast<std::uint32_t>(graft.tokens.size());
    }
    return graft.n_slots;
}

// Places a graft's tokens at positions [0, n) and shifts everything the rendered prompt produced by
// n. Text-only positions advance by one per token on every M-RoPE axis, so a text prefix moves each
// later position -- Vision grids included -- by exactly n and leaves rope_delta unchanged.
void prepend_graft(const PromptGraft& graft, PreparedPromptData& prompt,
                   std::vector<std::optional<std::uint32_t>>& message_boundaries,
                   std::vector<std::optional<std::uint32_t>>& cache_boundaries) {
    const std::size_t shift = graft.tokens.size();
    const std::size_t count = prompt.token_ids.size();
    const auto shifted      = [shift](std::uint32_t frontier) {
        return static_cast<std::uint32_t>(frontier + shift);
    };

    prompt.token_ids.insert(prompt.token_ids.begin(), graft.tokens.begin(), graft.tokens.end());
    prompt.token_types.insert(prompt.token_types.begin(), shift, 0);
    std::vector<std::int32_t> positions((count + shift) * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        std::int32_t* out = positions.data() + axis * (count + shift);
        for (std::size_t index = 0; index < shift; ++index) {
            out[index] = static_cast<std::int32_t>(index);
        }
        for (std::size_t index = 0; index < count; ++index) {
            out[shift + index] = prompt.positions[axis * count + index] +
                                 static_cast<std::int32_t>(shift);
        }
    }
    prompt.positions = std::move(positions);
    for (VisionItem& item : prompt.vision_items) {
        for (TokenSpan& span : item.token_spans) { span.begin += shift; }
    }
    if (prompt.identity.rewrite_checkpoint) {
        prompt.identity.rewrite_checkpoint->frontier =
            shifted(prompt.identity.rewrite_checkpoint->frontier);
    }
    for (std::uint32_t& frontier : prompt.identity.rewrite_execution_frontiers) {
        frontier = shifted(frontier);
    }
    for (std::optional<std::uint32_t>& boundary : message_boundaries) {
        if (boundary) { boundary = shifted(*boundary); }
    }
    for (std::optional<std::uint32_t>& boundary : cache_boundaries) {
        if (boundary) { boundary = shifted(*boundary); }
    }
}

// For direct_kv/softprompt_kv grafts: prepend n_slots placeholder tokens so that token_ids.size()
// includes the graft's pre-populated positions. The placeholders are never prefilled — they're
// covered by the SharedStablePrefix reuse path — but their presence keeps downstream index
// arithmetic consistent (reuse_base <= prompt_tokens). Positions are extended to form a
// contiguous sequence [0, 1, ..., n_slots + original_count - 1].
void apply_direct_graft(const PromptGraft& graft, PreparedPromptData& prompt,
                        std::vector<std::optional<std::uint32_t>>& message_boundaries,
                        std::vector<std::optional<std::uint32_t>>& cache_boundaries) {
    if (graft.placeholder_ids.size() != graft.n_slots) {
        throw std::logic_error("graft '" + graft.name + "' has no placeholder ids");
    }
    const auto n_slots   = static_cast<std::size_t>(graft.n_slots);
    const auto count     = prompt.token_ids.size();
    const auto new_count = n_slots + count;
    const auto shifted   = [n_slots](std::uint32_t frontier) {
        return static_cast<std::uint32_t>(frontier + n_slots);
    };

    prompt.token_ids.insert(prompt.token_ids.begin(), graft.placeholder_ids.begin(),
                            graft.placeholder_ids.end());
    prompt.token_types.insert(prompt.token_types.begin(), n_slots, std::uint8_t{0});

    std::vector<std::int32_t> new_positions(3 * new_count);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < n_slots; ++i) {
            new_positions[axis * new_count + i] = static_cast<std::int32_t>(i);
        }
        for (std::size_t i = 0; i < count; ++i) {
            new_positions[axis * new_count + n_slots + i] =
                prompt.positions[axis * count + i] + static_cast<std::int32_t>(n_slots);
        }
    }
    prompt.positions = std::move(new_positions);

    for (VisionItem& item : prompt.vision_items) {
        for (TokenSpan& span : item.token_spans) { span.begin += n_slots; }
    }
    if (prompt.identity.rewrite_checkpoint) {
        prompt.identity.rewrite_checkpoint->frontier =
            shifted(prompt.identity.rewrite_checkpoint->frontier);
    }
    for (std::uint32_t& frontier : prompt.identity.rewrite_execution_frontiers) {
        frontier = shifted(frontier);
    }
    for (std::optional<std::uint32_t>& boundary : message_boundaries) {
        if (boundary) { boundary = shifted(*boundary); }
    }
    for (std::optional<std::uint32_t>& boundary : cache_boundaries) {
        if (boundary) { boundary = shifted(*boundary); }
    }
    prompt.graft_name     = graft.name;
    prompt.graft_frontier = static_cast<std::uint32_t>(n_slots);
}

VisionItem convert_vision_item(fi::VisionItem item) {
    VisionItem result;
    result.modality =
        item.modality == fi::Modality::Image ? PromptModality::Image : PromptModality::Video;
    result.grid = VisionGrid{.temporal = item.grid.t, .height = item.grid.h, .width = item.grid.w};
    result.patch_begin    = item.patch_begin;
    result.patch_count    = item.patch_count;
    result.content_digest = item.content_digest;
    result.timestamps     = std::move(item.timestamps);
    result.token_spans.reserve(item.token_spans.size());
    for (const fi::TokenSpan span : item.token_spans) {
        result.token_spans.push_back(TokenSpan{.begin = span.begin, .count = span.count});
    }
    return result;
}

void append_vision_execution_items(PreparedPromptData& result, VisionItem item,
                                   std::shared_ptr<const PreparedMediaPayload> payload,
                                   std::uint32_t batch_tokens) {
    if (batch_tokens == 0 || item.modality != PromptModality::Video) {
        result.vision_items.push_back(std::move(item));
        result.media_payloads.push_back(std::move(payload));
        return;
    }
    const std::size_t groups        = item.grid.temporal;
    const std::size_t group_patches = std::size_t(item.grid.height) * item.grid.width;
    const std::size_t group_tokens  = group_patches / kRawPatchesPerVisionToken;
    if (!group_tokens || group_tokens > batch_tokens || !payload ||
        item.token_spans.size() != groups || item.timestamps.size() != groups ||
        item.patch_count != groups * group_patches ||
        payload->patch_elements != item.patch_count * kPreparedVisionPatchFeatures) {
        throw std::logic_error("invalid native video execution geometry");
    }
    const std::size_t per_batch = batch_tokens / group_tokens;
    if (groups <= per_batch) {
        result.vision_items.push_back(std::move(item));
        result.media_payloads.push_back(std::move(payload));
        return;
    }
    for (std::size_t first = 0; first < groups; first += per_batch) {
        const std::size_t count = std::min(per_batch, groups - first);
        VisionItem slice;
        slice.modality       = item.modality;
        slice.grid           = item.grid;
        slice.grid.temporal  = static_cast<std::int32_t>(count);
        slice.patch_begin    = item.patch_begin + first * group_patches;
        slice.patch_count    = count * group_patches;
        slice.content_digest = item.content_digest;
        slice.timestamps.assign(item.timestamps.begin() + first,
                                item.timestamps.begin() + first + count);
        slice.token_spans.assign(item.token_spans.begin() + first,
                                 item.token_spans.begin() + first + count);
        auto view            = std::make_shared<PreparedMediaPayload>();
        view->backing        = payload;
        view->backing_offset = first * group_patches * kPreparedVisionPatchFeatures;
        view->patch_elements = slice.patch_count * kPreparedVisionPatchFeatures;
        result.vision_items.push_back(std::move(slice));
        result.media_payloads.push_back(std::move(view));
    }
}

StopPolicy merge_stop_policy(const fi::Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                        std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)ninfer::text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

std::optional<std::uint32_t> leading_instruction_boundary(std::span<const ChatRole> roles) {
    std::uint32_t leading = 0;
    while (leading < roles.size() &&
           (roles[leading] == ChatRole::System || roles[leading] == ChatRole::Developer)) {
        ++leading;
    }
    return leading != 0 ? std::optional<std::uint32_t>(leading) : std::nullopt;
}

bool exact_vision_frontier(std::uint32_t frontier, std::span<const VisionItem> items) {
    for (const VisionItem& item : items) {
        if (item.token_spans.empty()) { return false; }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        if (last.count > std::numeric_limits<std::size_t>::max() - last.begin) { return false; }
        const std::size_t end = last.begin + last.count;
        if (first.begin < frontier && frontier < end) { return false; }
    }
    return true;
}

PreparedContextCache
prepare_context_cache(ContextCacheHints hints, std::size_t message_count,
                      std::span<const std::optional<std::uint32_t>> message_boundaries,
                      std::span<const PromptCacheMarker> rendered_markers,
                      std::span<const std::optional<std::uint32_t>> cache_boundaries,
                      std::span<const VisionItem> vision_items,
                      std::optional<std::size_t> engine_tool_marker_index,
                      std::optional<std::uint32_t> leading_boundary,
                      std::uint32_t full_prompt_frontier, std::uint32_t automatic_long_anchors,
                      std::uint32_t long_anchor_min_spacing, std::uint32_t progress_anchor_tokens,
                      std::uint32_t graft_frontier, std::uint32_t direct_graft_slots) {
    if (hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    if (cache_boundaries.size() != rendered_markers.size()) {
        throw std::logic_error("rendered cache marker count changed during preparation");
    }

    PreparedContextCache out;
    if (hints.session_key) {
        if (hints.session_key->empty() || hints.session_key->size() > kPreparedSessionKeyCapacity) {
            throw std::invalid_argument("context cache session_key must contain 1 to 256 bytes");
        }
        PreparedSessionKey key;
        key.size = static_cast<std::uint16_t>(hints.session_key->size());
        std::copy(hints.session_key->begin(), hints.session_key->end(), key.bytes.begin());
        out.session_key = key;
    }
    switch (hints.retention) {
    case CacheRetentionHint::Default:
        out.retention = out.session_key ? runtime::RetentionClass::LiveSession
                                        : runtime::RetentionClass::RecentPrivate;
        break;
    case CacheRetentionHint::LiveSession:
        if (!out.session_key) {
            throw std::invalid_argument("LiveSession retention requires a session_key");
        }
        out.retention = runtime::RetentionClass::LiveSession;
        break;
    case CacheRetentionHint::Disposable:
        out.retention = runtime::RetentionClass::Disposable;
        break;
    default:
        throw std::invalid_argument("context cache retention hint is invalid");
    }
    out.update_session_index = hints.update_session_index;

    for (const PromptCacheMarker marker : hints.markers) {
        switch (marker.kind) {
        case PromptCacheMarkerKind::SharedStablePrefix:
        case PromptCacheMarkerKind::PrivateLongAnchor:
            break;
        default:
            throw std::invalid_argument("context cache marker kind is invalid");
        }
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count > message_count ||
                marker.leading_instruction_bytes != 0 || marker.after_tool_count != 0 ||
                marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache message marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count == 0 || marker.after_message_count > message_count ||
                marker.after_message_part_count == 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count != 0) {
                throw std::invalid_argument("context cache message-part marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes == 0 ||
                marker.after_tool_count != 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache leading-instruction marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count == 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache tool marker is invalid");
            }
            break;
        default:
            throw std::invalid_argument("context cache marker location is invalid");
        }
        if (marker.kind == PromptCacheMarkerKind::SharedStablePrefix &&
            marker.evidence == SharedCandidateEvidence::None) {
            throw std::invalid_argument("shared context cache marker evidence is empty");
        }
    }

    const std::uint32_t progress_anchors =
        progress_anchor_tokens == 0 || full_prompt_frontier == 0
            ? 0U
            : (full_prompt_frontier - 1U) / progress_anchor_tokens;
    out.opportunities.reserve(8U + (hints.allow_engine_prefix_grid ? kPrefixGridCandidates : 0U) +
                              automatic_long_anchors + progress_anchors);
    const auto add_opportunity = [&](PromptCacheMarkerKind kind, SharedCandidateEvidence evidence,
                                     std::uint32_t frontier, std::uint32_t input_order) {
        // A direct graft's positions are restored whole from its pinned slot, so nothing at or
        // below its end is worth capturing: the slot already is that prefix.
        if (frontier <= direct_graft_slots || !exact_vision_frontier(frontier, vision_items)) {
            return;
        }
        const auto duplicate = std::find_if(
            out.opportunities.begin(), out.opportunities.end(), [&](const auto& existing) {
                return existing.kind == kind && existing.frontier == frontier;
            });
        if (duplicate == out.opportunities.end()) {
            out.opportunities.push_back(PreparedCacheOpportunity{.kind        = kind,
                                                                 .evidence    = evidence,
                                                                 .frontier    = frontier,
                                                                 .input_order = input_order});
        } else if (kind == PromptCacheMarkerKind::SharedStablePrefix) {
            duplicate->evidence |= evidence;
        }
    };

    for (std::size_t index = 0; index < hints.markers.size(); ++index) {
        const PromptCacheMarker marker = hints.markers[index];
        std::optional<std::uint32_t> resolved;
        if (marker.location == PromptCacheMarkerLocation::MessageBoundary) {
            if (marker.after_message_count < message_boundaries.size()) {
                resolved = message_boundaries[marker.after_message_count];
            }
        } else {
            if (index < cache_boundaries.size()) { resolved = cache_boundaries[index]; }
        }
        if (!resolved) { continue; }
        add_opportunity(marker.kind, marker.evidence, *resolved, static_cast<std::uint32_t>(index));
    }

    std::uint32_t engine_order = static_cast<std::uint32_t>(hints.markers.size());
    // Every request selecting a graft starts with the same tokens, so the end of the graft is a
    // prefix other requests will match whatever the protocol's own cache policy says. Publishing it
    // is what makes a graft cost one replay instead of one per conversation.
    if (graft_frontier != 0) {
        add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                        SharedCandidateEvidence::EngineStructural, graft_frontier, engine_order++);
    }
    if (hints.allow_engine_automatic_shared_prefixes) {
        if (engine_tool_marker_index && *engine_tool_marker_index < cache_boundaries.size() &&
            cache_boundaries[*engine_tool_marker_index]) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineStructural,
                            *cache_boundaries[*engine_tool_marker_index], engine_order++);
        }
        if (leading_boundary && *leading_boundary < message_boundaries.size() &&
            message_boundaries[*leading_boundary]) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineStructural,
                            *message_boundaries[*leading_boundary], engine_order++);
        }
        add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                        SharedCandidateEvidence::EngineObserved, full_prompt_frontier,
                        engine_order++);
    }
    if (hints.allow_engine_prefix_grid) {
        // Structural boundaries only expose a prefix where the prompt's own shape happens to put
        // one. Two requests that merely start with the same long span - the same pasted document,
        // the same few-shot preamble inside a single user message - share no boundary at all, so
        // neither ever proposes a frontier the other could match.
        //
        // The grid supplies that missing agreement. Frontiers are placed at absolute multiples of a
        // page-sized stride rather than at positions measured from the end of the prompt, so two
        // prompts of unrelated lengths still name the same frontier wherever they still agree. The
        // stride doubles until the grid fits in kPrefixGridCandidates points, which keeps the count
        // bounded and keeps a coarser grid a subset of a finer one - prompts that pick different
        // strides still meet on the multiples of the larger.
        //
        // Every grid point carries EngineObserved and nothing else. That evidence is neither
        // "declared" nor "surplus", so the resource manager will not spend a vacant shared slot on
        // one speculatively; a grid frontier is only ever materialized once two distinct reuse
        // domains have independently proposed it, which is exactly the signal that two callers
        // share that prefix.
        std::uint32_t stride = kPrefixGridPageTokens;
        while (full_prompt_frontier / stride > kPrefixGridCandidates) { stride *= 2U; }
        for (std::uint32_t frontier = stride; frontier <= full_prompt_frontier; frontier += stride) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineObserved, frontier, engine_order++);
        }
    }
    // Automatic private long anchors: message boundaries are where history rewrites diverge, so a
    // request matching an earlier boundary resumes from the retained anchor instead of root.
    // Walking back from the prompt end, a boundary joins the grid only when it lies at least the
    // current spacing below the previous grid point, and the spacing doubles with every point:
    // short tool-loop turns would otherwise put every anchor next to the endpoint, each costing a
    // prefill split and a StateImage for almost no coverage, while deep history stayed unanchored.
    // A boundary already carried as an opportunity (an explicit marker or an engine shared
    // candidate) keeps it and still occupies its grid position; the full prompt frontier is the
    // session endpoint's.
    std::uint32_t grid_positions = 0;
    std::uint32_t grid_point     = full_prompt_frontier;
    std::uint64_t spacing        = long_anchor_min_spacing;
    for (std::size_t index = message_boundaries.size();
         index > 0 && grid_positions < automatic_long_anchors; --index) {
        const std::optional<std::uint32_t> boundary = message_boundaries[index - 1];
        if (!boundary || *boundary == 0 || *boundary >= full_prompt_frontier) { continue; }
        if (static_cast<std::uint64_t>(grid_point - *boundary) < spacing) { continue; }
        ++grid_positions;
        grid_point = *boundary;
        spacing = std::min<std::uint64_t>(spacing * 2U, std::numeric_limits<std::uint32_t>::max());
        if (std::any_of(out.opportunities.begin(), out.opportunities.end(),
                        [&](const auto& existing) { return existing.frontier == *boundary; })) {
            continue;
        }
        add_opportunity(PromptCacheMarkerKind::PrivateLongAnchor,
                        SharedCandidateEvidence::EngineStructural, *boundary, engine_order++);
    }
    // Progress anchors sit at absolute multiples of the stride, whatever the prompt's shape, so a
    // prompt with no message boundary still leaves restore points behind when its prefill is
    // cancelled. The prompt's own end is the endpoint's.
    for (std::uint32_t index = 1; index <= progress_anchors; ++index) {
        const std::uint32_t frontier = index * progress_anchor_tokens;
        if (std::any_of(out.opportunities.begin(), out.opportunities.end(),
                        [&](const auto& existing) { return existing.frontier == frontier; })) {
            continue;
        }
        add_opportunity(PromptCacheMarkerKind::PrivateLongAnchor, SharedCandidateEvidence::None,
                        frontier, engine_order++);
    }
    return out;
}

// Boundary facts for hybrid prefix-cache taps. The Program floors each frontier to a page
// boundary and applies its own priority, spacing and budget rules; this only reports where the
// rendered prompt has reusable structure.
PreparedTapHints prepare_tap_hints(const ContextCacheHints& hints,
                                   std::span<const std::optional<std::uint32_t>> message_boundaries,
                                   std::span<const std::optional<std::uint32_t>> cache_boundaries,
                                   std::optional<std::size_t> engine_tool_marker_index,
                                   std::optional<std::uint32_t> leading_boundary,
                                   const std::optional<RewriteCheckpointSpec>& rewrite_checkpoint) {
    using runtime::prefix_cache::TapHint;
    using runtime::prefix_cache::TapHintKind;
    // Protocol write-policy hints (OpenAI explicit mode, Anthropic cache_control) govern Legacy
    // shared-prefix publication. Hybrid taps are cheap and content-deduplicated, so explicit
    // markers only add taps; automatic placement is never suppressed.
    PreparedTapHints out;
    out.disposable = hints.retention == CacheRetentionHint::Disposable;
    out.hints.reserve(message_boundaries.size() + hints.markers.size() + 3U);
    const auto add = [&](std::optional<std::uint32_t> frontier, TapHintKind kind) {
        if (frontier && *frontier != 0) { out.hints.push_back(TapHint{*frontier, kind}); }
    };
    for (std::size_t index = 0; index < hints.markers.size(); ++index) {
        const PromptCacheMarker& marker = hints.markers[index];
        // Only a client-named breakpoint is honored unconditionally; protocol-automatic markers
        // (OpenAI default caching, Anthropic automatic cache_control) are ordinary structural
        // boundaries that compete with the Engine's own.
        const TapHintKind kind = has_shared_candidate_evidence(
                                     marker.evidence, SharedCandidateEvidence::ExplicitBoundary)
                                     ? TapHintKind::Explicit
                                     : TapHintKind::Structural;
        if (marker.location == PromptCacheMarkerLocation::MessageBoundary) {
            if (marker.after_message_count < message_boundaries.size()) {
                add(message_boundaries[marker.after_message_count], kind);
            }
        } else if (index < cache_boundaries.size()) {
            add(cache_boundaries[index], kind);
        }
    }
    if (engine_tool_marker_index && *engine_tool_marker_index < cache_boundaries.size()) {
        add(cache_boundaries[*engine_tool_marker_index], TapHintKind::Structural);
    }
    if (leading_boundary && *leading_boundary < message_boundaries.size()) {
        add(message_boundaries[*leading_boundary], TapHintKind::Structural);
    }
    if (rewrite_checkpoint) { add(rewrite_checkpoint->frontier, TapHintKind::GenerationOpener); }
    for (const std::optional<std::uint32_t> boundary : message_boundaries) {
        add(boundary, TapHintKind::MessageBoundary);
    }
    return out;
}

// The control span that closes reasoning a model opened: the guidance (or
// --thinking-budget-message, without its own spelling of the close) and the close marker's token.
std::shared_ptr<const std::vector<TokenId>>
model_close_control(const FrontendOptions& options, const fi::Tokenizer& tokenizer,
                    const StopPolicy& defaults, std::string_view close_spelling, TokenId close) {
    std::string guidance(kDeepSeekThinkingGuidance);
    if (!options.thinking_budget_message.empty()) {
        guidance = options.thinking_budget_message;
        if (const auto at = guidance.find(close_spelling); at != std::string::npos) {
            guidance.erase(at);
        }
    }
    std::vector<TokenId> encoded = tokenizer.encode(guidance);
    encoded.push_back(close);
    for (const TokenId token : encoded) {
        if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
            defaults.token_ids.end()) {
            throw std::invalid_argument("thinking budget message contains a default terminal token");
        }
    }
    return std::make_shared<const std::vector<TokenId>>(std::move(encoded));
}

// The post-thinking preset of every model: its thinking preset with temperature 0.2.
ModelSamplingDefaults with_post_thinking(ModelSamplingDefaults sampling) {
    sampling.post_thinking             = sampling.thinking;
    sampling.post_thinking.temperature = 0.2F;
    return sampling;
}

} // namespace

ModelSamplingDefaults default_sampling(Architecture architecture) {
    ModelSamplingDefaults sampling;
    if (architecture == Architecture::Mistral5) {
        // Nano Preview recommends min-p 0.005 at temperature and top-p 1.
        sampling.thinking = {.temperature = 1.0F, .top_k = kSamplingTopKCap, .top_p = 1.0F,
                             .min_p = 0.005F, .presence_penalty = 0.0F, .frequency_penalty = 0.0F};
        sampling.non_thinking = sampling.thinking;
        return with_post_thinking(sampling);
    }
    if (architecture == Architecture::Flint) {
        // Flint's generation_config.json, whether or not it reasons (it decides that itself).
        sampling.thinking      = {.temperature       = 1.0F,
                                  .top_k             = 20,
                                  .top_p             = 0.95F,
                                  .min_p             = 0.0F,
                                  .presence_penalty  = 0.0F,
                                  .frequency_penalty = 0.0F};
        sampling.non_thinking = sampling.thinking;
        return with_post_thinking(sampling);
    }
    if (architecture == Architecture::Inkling2) {
        // Inkling 2's generation_config.json (temperature 1.0, no truncation), thinking or not,
        // with top_k held at the 64 candidates the sampler keeps. A model of its architecture may
        // name its own (artifact_sampling).
        sampling.thinking      = {.temperature       = 1.0F,
                                  .top_k             = kSamplingTopKCap,
                                  .top_p             = 1.0F,
                                  .min_p             = 0.0F,
                                  .presence_penalty  = 0.0F,
                                  .frequency_penalty = 0.0F};
        sampling.non_thinking = sampling.thinking;
        return with_post_thinking(sampling);
    }
    if (architecture == Architecture::Hy4Flash) {
        // Hy4-Flash's generation_config.json (temperature 0.9, top_p 1.0, top_k -1).
        sampling.thinking      = {.temperature       = 0.9F,
                                  .top_k             = kSamplingTopKCap,
                                  .top_p             = 1.0F,
                                  .min_p             = 0.0F,
                                  .presence_penalty  = 0.0F,
                                  .frequency_penalty = 0.0F};
        sampling.non_thinking = sampling.thinking;
        return with_post_thinking(sampling);
    }
    if (architecture == Architecture::DeepSeekV41) {
        // DeepSeek-V4.1's recommended sampling (temperature 1.0, top_p 1.0), thinking or not,
        // with top_k held at the 64 candidates the sampler keeps.
        sampling.thinking      = {.temperature       = 1.0F,
                                  .top_k             = kSamplingTopKCap,
                                  .top_p             = 1.0F,
                                  .min_p             = 0.0F,
                                  .presence_penalty  = 0.0F,
                                  .frequency_penalty = 0.0F};
        sampling.non_thinking = sampling.thinking;
        return with_post_thinking(sampling);
    }
    if (architecture == Architecture::MuseGlimmer) {
        // Muse Glimmer 1.5's generation_config.json (temperature 1.0, top_p 0.95, top_k 64),
        // whether or not it reasons (it decides that itself).
        sampling.thinking      = {.temperature       = 1.0F,
                                  .top_k             = 64,
                                  .top_p             = 0.95F,
                                  .min_p             = 0.0F,
                                  .presence_penalty  = 0.0F,
                                  .frequency_penalty = 0.0F};
        sampling.non_thinking = sampling.thinking;
        return with_post_thinking(sampling);
    }
    if (architecture == Architecture::Gemma4) {
        // generation_config.json of the Gemma 4 releases, thinking or not.
        sampling.thinking      = {.temperature       = 1.0F,
                                  .top_k             = 64,
                                  .top_p             = 0.95F,
                                  .min_p             = 0.0F,
                                  .presence_penalty  = 0.0F,
                                  .frequency_penalty = 0.0F};
        sampling.non_thinking = sampling.thinking;
        return with_post_thinking(sampling);
    }
    sampling.thinking     = {.temperature      = 1.0F,
                             .top_k            = 20,
                             .top_p            = 0.95F,
                             .min_p            = 0.0F,
                             .presence_penalty = architecture == Architecture::Qwen3_5Moe ? 1.5F : 0.0F,
                             .frequency_penalty = 0.0F};
    sampling.non_thinking = {.temperature       = 0.7F,
                             .top_k             = 20,
                             .top_p             = 0.80F,
                             .min_p             = 0.0F,
                             .presence_penalty  = 1.5F,
                             .frequency_penalty = 0.0F};
    return with_post_thinking(sampling);
}

namespace {

// `sampling` with the temperature and top-p of the artifact's generation_config.json where it names
// them: Neutrino-2, an Inkling 2 by its architecture, recommends 0.6 and 0.95.
ModelSamplingDefaults artifact_sampling(ModelSamplingDefaults sampling,
                                        const FrontendResources& resources) {
    const Json config =
        parse_resource_json(resources.generation_config_json, "generation_config.json");
    const auto value = [&](const char* name, float fallback, float least, float most) {
        if (!config.contains(name) || config.at(name).is_null()) { return fallback; }
        const Json& stated = config.at(name);
        const float out    = stated.is_number() ? stated.get<float>() : -1.0F;
        if (!(out >= least && out <= most)) {
            throw std::invalid_argument(std::string("generation_config.json: ") + name +
                                        " outside its range");
        }
        return out;
    };
    sampling.thinking.temperature = value("temperature", sampling.thinking.temperature, 0.0F, 2.0F);
    sampling.thinking.top_p       = value("top_p", sampling.thinking.top_p, 1e-6F, 1.0F);
    sampling.non_thinking         = sampling.thinking;
    return with_post_thinking(sampling);
}

} // namespace

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, FrontendOptions options)
        : chat_template(
              compile_chat_template(resources, options.chat_template_path, options.diagnostics,
                                    options.architecture != Architecture::Gemma4 &&
                                        options.architecture != Architecture::Mistral5 &&
                                        options.architecture != Architecture::Flint &&
                                        options.architecture != Architecture::DeepSeekV41 &&
                                        options.architecture != Architecture::Inkling2 &&
                                        options.architecture != Architecture::Hy4Flash &&
                                        options.architecture != Architecture::MuseGlimmer)),
          tokenizer(resources.tokenizer),
          processor(!options.vision_enabled                             ? fi::ProcessorOptions{}
                    : options.architecture == Architecture::Gemma4      ? fi::ProcessorOptions{}
                    : options.architecture == Architecture::DeepSeekV41 ? fi::ProcessorOptions{}
                    : options.architecture == Architecture::Mistral5    ? fi::ProcessorOptions{}
                    : options.architecture == Architecture::Inkling2    ? fi::ProcessorOptions{}
                    : options.architecture == Architecture::Hy4Flash    ? fi::ProcessorOptions{}
                    : options.architecture == Architecture::MuseGlimmer ? fi::ProcessorOptions{}
                                                                        : processor_options(resources)),
          vision_enabled(options.vision_enabled), max_context(options.max_context),
          automatic_long_anchors(options.automatic_long_anchors),
          long_anchor_min_spacing_tokens(options.long_anchor_min_spacing_tokens),
          progress_anchor_tokens(options.progress_anchor_tokens),
          grafts(std::move(options.grafts)), steering(std::move(options.steering)),
          loop_cd(options.loop_cd) {
        if (progress_anchor_tokens != 0 && progress_anchor_tokens < kMinimumProgressAnchorTokens) {
            throw std::invalid_argument("progress anchors need a stride of at least " +
                                        std::to_string(kMinimumProgressAnchorTokens) + " tokens");
        }
        const bool gemma_media = options.architecture == Architecture::Gemma4 && vision_enabled;
        const bool deepseek_media =
            options.architecture == Architecture::DeepSeekV41 && vision_enabled;
        const bool pixtral = options.architecture == Architecture::Mistral5;
        const bool grid_media = (options.architecture == Architecture::Inkling2 || pixtral) && vision_enabled;
        const bool muse_media = options.architecture == Architecture::MuseGlimmer && vision_enabled;
        if (muse_media) {
            fi::MuseMediaOptions& m = processor.muse.emplace(muse_media_options(resources));
            if (options.vision_max_merged_tokens != 0) {
                m.image_tokens = std::min(m.image_tokens, options.vision_max_merged_tokens);
                m.frame_tokens = std::min(m.frame_tokens, options.vision_max_merged_tokens);
            }
            // Each sampled frame is resized as it is decoded; bound the source work apart.
            processor.max_decoded_video_pixels = 8ULL << 30;
        } else if (grid_media) {
            fi::ImageGridOptions& k = processor.image_grid.emplace(pixtral ? fi::ImageGridOptions{14,2,3025,true} : inkling_media_options(resources));
            if (options.vision_max_merged_tokens != 0) {
                k.max_tokens = std::min(k.max_tokens, options.vision_max_merged_tokens);
            }
        } else if (deepseek_media) {
            fi::DeepSeekMediaOptions& d = processor.deepseek.emplace(deepseek_media_options(resources));
            if (options.vision_max_merged_tokens != 0) {
                d.max_tokens = std::min(d.max_tokens, options.vision_max_merged_tokens);
            }
            if (d.max_tokens < 4) {
                throw std::invalid_argument("--vision-max-merged: a DeepSeek-V4.1 image takes at "
                                            "least 4 prompt positions");
            }
        } else if (gemma_media) {
            fi::GemmaMediaOptions& g = processor.gemma.emplace(gemma_media_options(resources));
            g.max_tokens   = fi::gemma_budget_at_most(options.vision_max_merged_tokens);
            g.image_tokens = std::min(g.image_tokens, g.max_tokens);
            g.video_tokens = std::min(g.video_tokens, g.max_tokens);
        } else {
            fi::bound_merged_tokens(processor, options.vision_max_merged_tokens);
        }
        if (options.vision_adaptive_video && vision_enabled &&
            (options.architecture == Architecture::Qwen4Exp ||
             options.architecture == Architecture::Qwen4)) {
            video_batch_tokens = options.vision_max_merged_tokens == 0
                                     ? static_cast<std::uint32_t>(kMaximumVisionItemTokens)
                                     : options.vision_max_merged_tokens;
            processor.video_group_tokens = std::max<std::uint32_t>(1, video_batch_tokens / 2);
            // Bound source work separately from retained frames (each is resized immediately).
            processor.max_decoded_video_pixels = 8ULL << 30;
        }
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        // A prompt's media count against its context and the live-byte account only: their merged
        // tokens are prompt tokens, and their prepared patches, all referenced until the request's
        // tower has run, take at most the live-byte capacity, which holds at least one item.
        const std::uint64_t vision_tokens = options.max_context;
        // Raw patches per soft token and values per patch: Gemma 4 pools 3 x 3 patches of
        // 3 x 16 x 16, DeepSeek-V4.1 merges 3 x 3 of 3 x 14 x 14, Inkling 2 2 x 2 of 3 x 20 x 20,
        // Qwen 2 x 2 of 2 x 3 x 16 x 16.
        // Muse Glimmer: an image's 2 x 2 patches of 2 x 3 x 14 x 14 (a video pair's 4 x 4 take
        // the raw-patch bound).
        const std::uint64_t muse_video_side =
            muse_media ? std::uint64_t(processor.muse->merge) * processor.muse->pool : 0;
        const std::uint64_t patches_per_token =
            muse_media ? std::uint64_t(processor.muse->merge) * processor.muse->merge
            : grid_media       ? std::uint64_t(processor.image_grid->merge) * processor.image_grid->merge
            : deepseek_media ? std::uint64_t(processor.deepseek->merge) * processor.deepseek->merge
            : gemma_media  ? std::uint64_t(processor.gemma->pooling) * processor.gemma->pooling
                           : kRawPatchesPerVisionToken;
        const std::uint64_t patch_features =
            muse_media ? std::uint64_t(6) * processor.muse->patch * processor.muse->patch
            : grid_media       ? std::uint64_t(3) * processor.image_grid->patch * processor.image_grid->patch
            : deepseek_media ? std::uint64_t(3) * processor.deepseek->patch * processor.deepseek->patch
            : gemma_media  ? std::uint64_t(3) * processor.gemma->patch * processor.gemma->patch
                           : kPreparedVisionPatchFeatures;
        processor.max_vision_tokens = vision_tokens;
        processor.max_raw_patches =
            vision_tokens * std::max(patches_per_token, muse_video_side * muse_video_side);
        if (vision_enabled) {
            processor.max_patch_bytes = options.media_live_bytes;
            const std::uint64_t token_bytes =
                patches_per_token * patch_features * sizeof(std::uint16_t);
            const std::uint64_t item_tokens =
                std::min<std::uint64_t>(vision_tokens, kMaximumVisionItemTokens);
            if (item_tokens * token_bytes > options.media_live_bytes) {
                throw std::invalid_argument(
                    "the media live-byte capacity (--media-live-mib) cannot hold one Vision item "
                    "of " + std::to_string(item_tokens) + " merged tokens (" +
                    std::to_string((item_tokens * token_bytes + (1ULL << 20) - 1) >> 20) +
                    " MiB)");
            }
            media_cache = std::make_shared<fi::MediaPreprocessCache>(
                options.media_cache_bytes, options.media_live_bytes,
                options.media_preprocess_threads);
        }
        if (!tokenizer || resources.public_token_count != tokenizer->vocab_size()) {
            throw std::invalid_argument(
                "Frontend requires the parsed model tokenizer and public token domain");
        }
        digits = std::make_shared<const runtime::DigitTokens>(
            static_cast<TokenId>(tokenizer->vocab_size()),
            [&](TokenId id) {
                return tokenizer->is_valid_token(id) ? tokenizer->decode_token_bytes(id)
                                                     : std::string_view{};
            },
            [&](std::string_view text) { return tokenizer->encode(text); });
        ngram_sources_enabled = options.ngram_sources_enabled;
        ngram_archive_enabled = options.ngram_archive_enabled;
        if (ngram_archive_enabled) {
            ngram_think_open  = tokenizer->encode("<think>");
            ngram_think_close = tokenizer->encode("</think>");
        }
        if (ngram_sources_enabled) {
            for (int id = 0; id < static_cast<int>(tokenizer->vocab_size()); ++id) {
                if (tokenizer->is_special_token(id)) { ngram_boundaries.push_back(id); }
            }
        }
        sampling = default_sampling(options.architecture);
        if (options.architecture == Architecture::Inkling2) {
            sampling = artifact_sampling(sampling, resources);
        }
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        if (options.architecture == Architecture::Gemma4) {
            // Gemma opens its thought channel itself when thinking is on. A reached thinking
            // budget (or --reasoning-loop conclude) closes it with the guidance (or
            // --thinking-budget-message) and <channel|>, and the model answers.
            gemma = std::make_shared<const fi::GemmaMarkers>(fi::GemmaMarkers::from(*tokenizer));
            if (gemma->channel_open >= 0 && gemma->channel_close >= 0) {
                thinking_control_tokens = model_close_control(options, *tokenizer, defaults,
                                                              "<channel|>", gemma->channel_close);
            }
            return;
        }
        if (options.architecture == Architecture::Mistral5) {
            // Like Flint, the model opens its own reasoning. The v15 control IDs are part of
            // the tokenizer contract.
            const fi::Mistral5Markers markers = fi::Mistral5Markers::from(*tokenizer);
            if (markers.think_open != 34 || markers.think_close != 35 || markers.call_open != 9 ||
                markers.arguments != 32) {
                throw std::invalid_argument("Mistral 5 needs Tekken v15 control tokens");
            }
            mistral5 = std::make_shared<const fi::Mistral5Markers>(markers);
            flint    = std::make_shared<const fi::FlintMarkers>(
                fi::FlintMarkers{.think_open = 34, .think_close = 35, .call_open = 9});
            thinking_control_tokens = model_close_control(options, *tokenizer, defaults,
                                                          "[/THINK]", 35);
            return;
        }
        if (options.architecture == Architecture::Flint) {
            // Flint opens its reasoning when it decides to. A reached thinking budget (or
            // --reasoning-loop conclude) closes it with the guidance (or --thinking-budget-message)
            // and </think>, and the model answers.
            flint = std::make_shared<const fi::FlintMarkers>(fi::FlintMarkers::from(*tokenizer));
            if (flint->think_open < 0 || flint->think_close < 0) {
                throw std::invalid_argument("Flint's tokenizer lacks its <think> markers");
            }
            thinking_control_tokens = model_close_control(options, *tokenizer, defaults,
                                                          kThinkClose, flint->think_close);
            return;
        }
        if (options.architecture == Architecture::Inkling2) {
            // Inkling opens its own <|content_thinking|> block and closes it with <|end_message|>.
            // Early-close control (for --reasoning-loop conclude and --default-thinking-budget)
            // injects concise conclusion guidance and <|end_message|>, then opens the next
            // message, <|message_model|>, whose text or call the model writes. Left to choose
            // after <|end_message|>, it ended some turns there, without an answer.
            inkling = std::make_shared<const fi::InklingMarkers>(fi::InklingMarkers::from(*tokenizer));
            if (!inkling->complete()) {
                throw std::invalid_argument("Inkling's tokenizer lacks its block markers");
            }
            std::string guidance =
                "\n\nConsidering the limited time by the user, I have to act or give the solution "
                "based on the thinking directly now.\n";
            if (!options.thinking_budget_message.empty()) {
                guidance = options.thinking_budget_message;
                if (const auto close = guidance.find(fi::kInklingEnd); close != std::string::npos) {
                    guidance.erase(close);
                }
            }
            std::vector<TokenId> encoded = tokenizer->encode(guidance);
            encoded.push_back(inkling->end);
            for (const TokenId token : encoded) {
                if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                    defaults.token_ids.end()) {
                    throw std::invalid_argument("thinking budget message contains a default "
                                                "terminal token");
                }
            }
            encoded.push_back(inkling->header);
            thinking_control_tokens =
                std::make_shared<const std::vector<TokenId>>(std::move(encoded));
            return;
        }
        if (options.architecture == Architecture::MuseGlimmer) {
            // Muse Glimmer names each message's recipient itself: `to=self` opens its reasoning
            // and <|eom|> ends it. A reached thinking budget (or --reasoning-loop conclude) ends it
            // with the guidance (or --thinking-budget-message) and <|eom|>, then opens the next
            // message's header, `<|start|>assistant`; the model names that message's recipient.
            muse = std::make_shared<const fi::MuseMarkers>(fi::MuseMarkers::from(*tokenizer));
            if (!muse->complete()) {
                throw std::invalid_argument("Muse Glimmer's tokenizer lacks its message markers");
            }
            muse_header_open.push_back(muse->start);
            for (const TokenId token : tokenizer->encode(fi::kMuseAssistant)) {
                muse_header_open.push_back(token);
            }
            std::vector<TokenId> control =
                *model_close_control(options, *tokenizer, defaults, fi::kMuseEom, muse->eom);
            control.insert(control.end(), muse_header_open.begin(), muse_header_open.end());
            thinking_control_tokens = std::make_shared<const std::vector<TokenId>>(std::move(control));
            return;
        }
        if (options.architecture == Architecture::Hy4Flash) {
            hy4 = std::make_shared<const fi::Hy4Markers>(fi::Hy4Markers::from(*tokenizer));
            if (hy4->think_close < 0) {
                throw std::invalid_argument("Hy4-Flash's tokenizer lacks its </think:opensource> marker");
            }
            thinking_control_tokens = model_close_control(options, *tokenizer, defaults,
                                                          fi::kHy4ThinkClose, hy4->think_close);
            return;
        }
        if (options.architecture == Architecture::DeepSeekV41) {
            // DeepSeek-V4.1's prompt opens its reasoning as Qwen's does, and its tool calls are
            // DSML. A reached thinking budget closes the reasoning with Qwen's guidance (or
            // --thinking-budget-message) and DeepSeek's </think> token, and the model answers.
            deepseek =
                std::make_shared<const fi::DeepSeekMarkers>(fi::DeepSeekMarkers::from(*tokenizer));
            if (deepseek->think_close < 0) {
                throw std::invalid_argument("DeepSeek-V4.1's tokenizer lacks its </think> marker");
            }
            thinking_control_tokens = model_close_control(options, *tokenizer, defaults,
                                                          kThinkClose, deepseek->think_close);
            return;
        }
        if (chat_template.reasoning_layout() == fi::ReasoningLayout::Compact) {
            // Qwen4's template writes the answer right after </think>, so the model's </think>
            // token closes its reasoning whatever follows it, as DeepSeek's does. A reached
            // thinking budget closes it with the guidance (or --thinking-budget-message) and
            // that token, as the template writes a closed block.
            const std::vector<TokenId> close = tokenizer->encode(std::string(kThinkClose));
            if (close.size() != 1) {
                throw std::invalid_argument("a chat template that writes </think> right before "
                                            "the answer needs </think> as one token");
            }
            compact_close           = close.front();
            thinking_control_tokens = model_close_control(options, *tokenizer, defaults,
                                                          kThinkClose, *compact_close);
        } else {
            thinking_control_tokens = spaced_close_control(options);
        }
        for (const PromptGraft& graft : grafts) {
            const std::uint32_t slots = graft_context_slots(graft);
            if (slots == 0 || slots >= options.max_context) {
                throw std::invalid_argument("graft '" + graft.name +
                                            "' leaves no room for a prompt within max_context");
            }
            for (const TokenId token : graft.tokens) {
                if (!tokenizer->is_valid_token(token)) {
                    throw std::invalid_argument("graft '" + graft.name +
                                                "' contains a token outside the vocabulary");
                }
            }
        }
    }

    // Qwen3.5's control suffix: the guidance (or --thinking-budget-message) and the canonical
    // close serialization, `\n</think>\n\n`, as the template writes a closed block.
    [[nodiscard]] std::shared_ptr<const std::vector<TokenId>>
    spaced_close_control(const FrontendOptions& options) const {
        std::string control_suffix(kThinkingControl);
        const char* control_name = "canonical thinking control suffix";
        if (!options.thinking_budget_message.empty()) {
            control_name = "thinking budget message";
            control_suffix = options.thinking_budget_message;
            if (!control_suffix.ends_with(fi::kCanonicalReasoningCloseSerialization)) {
                control_suffix += fi::kCanonicalReasoningCloseSerialization;
            }
        }
        std::vector<TokenId> encoded = tokenizer->encode(control_suffix);
        if (encoded.empty()) {
            throw std::invalid_argument(std::string("Qwen tokenizer cannot encode the ") +
                                        control_name);
        }
        const std::string exact =
            tokenizer->decode(encoded, fi::DecodeOptions{.skip_special_tokens = false});
        const std::string presented =
            tokenizer->decode(encoded, fi::DecodeOptions{.skip_special_tokens = true});
        if (exact != control_suffix || presented.find(kThinkClose) == std::string::npos) {
            throw std::invalid_argument(std::string("Qwen tokenizer cannot present the ") +
                                        control_name);
        }
        for (const TokenId token : encoded) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument(std::string(control_name) +
                                            " contains a default terminal token");
            }
        }
        return std::make_shared<const std::vector<TokenId>>(std::move(encoded));
    }

    // The syntax the model writes its calls in, which a forced call's opener has to match.
    [[nodiscard]] fi::ToolCallSyntax tool_call_syntax() const noexcept {
        return mistral5   ? fi::ToolCallSyntax::Mistral5
               : gemma    ? fi::ToolCallSyntax::Gemma
               : flint    ? fi::ToolCallSyntax::Flint
               : deepseek ? fi::ToolCallSyntax::DeepSeek
               : inkling  ? fi::ToolCallSyntax::Inkling
               : hy4      ? fi::ToolCallSyntax::Hy4
               : muse     ? fi::ToolCallSyntax::Muse
                          : fi::ToolCallSyntax::Qwen;
    }

    // Gemma 4, Flint and Hy4-Flash write calls in markup that has no grammar for a schema's
    // arguments here.
    [[nodiscard]] bool markup_without_strict_calls() const noexcept {
        return gemma || hy4 || (flint && !mistral5);
    }

    // The graft a request names, or null for none.
    [[nodiscard]] const PromptGraft* find_graft(const std::string& name) const {
        if (name.empty()) { return nullptr; }
        for (const PromptGraft& graft : grafts) {
            if (graft.name == name) { return &graft; }
        }
        throw std::invalid_argument("unknown graft '" + name + "'");
    }

    mutable std::mutex grammar_mutex;
    mutable std::unique_ptr<text::StructuredCompiler> grammar_compiler;
    // The vocabulary with the call markup of tokenizers that store it as special tokens.
    mutable std::unique_ptr<text::StructuredCompiler> call_compiler;
    mutable bool separate_call_vocabulary = false;
    // The tokens as text for banned words (bad_words), made with the first request that bans any.
    mutable std::unique_ptr<text::BadWordsVocabulary> bad_words_vocabulary;
    // The tokens' masks for banned scripts (banned_scripts), made with the first request that
    // bans any.
    mutable std::unique_ptr<text::BannedScriptsVocabulary> banned_scripts_vocabulary;
    fi::CompiledChatTemplate chat_template;
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    std::shared_ptr<const runtime::DigitTokens> digits;
    // The tokens of recent replies (ContextCacheHints::keep_sampled_tokens).
    std::shared_ptr<fi::SampledRuns> sampled_runs = std::make_shared<fi::SampledRuns>();
    fi::ProcessorOptions processor;
    std::uint32_t video_batch_tokens = 0;
    std::shared_ptr<fi::MediaPreprocessCache> media_cache;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    std::shared_ptr<const fi::GemmaMarkers> gemma; // the Gemma 4 dialect, null for Qwen
    // Mistral 5's control tokens; its reasoning goes through `flint`, its calls through its own
    // decoder. Null for the other dialects.
    std::shared_ptr<const fi::Mistral5Markers> mistral5;
    std::shared_ptr<const fi::FlintMarkers> flint; // model-initiated thought delimiters
    std::shared_ptr<const fi::DeepSeekMarkers> deepseek; // the DeepSeek dialect, null for Qwen
    std::shared_ptr<const fi::InklingMarkers> inkling;   // the Inkling dialect, null for Qwen
    // Qwen4's </think> token, which closes the reasoning whatever follows it; empty for a template
    // that writes Qwen3.5's spaced close and for the other dialects.
    std::optional<TokenId> compact_close;
    std::shared_ptr<const fi::Hy4Markers> hy4; // the Hy4-Flash dialect, null for Qwen
    std::shared_ptr<const fi::MuseMarkers> muse; // the Muse Glimmer dialect, null for Qwen
    // `<|start|>assistant`, the tokens a Muse generation prompt ends with.
    std::vector<TokenId> muse_header_open;
    bool ngram_sources_enabled = false;
    bool ngram_archive_enabled = false;
    std::vector<TokenId> ngram_think_open, ngram_think_close;
    std::vector<TokenId> ngram_boundaries;
    bool vision_enabled                          = true;
    std::uint32_t max_context                    = 0;
    // Startup-fixed, published once through Frontend::publish_long_anchor_limit while the Engine
    // is still single-threaded; atomic so the request threads that read it see the published value
    // without a data race on a const shared implementation.
    mutable std::atomic<std::uint32_t> automatic_long_anchors{0};
    std::uint32_t long_anchor_min_spacing_tokens = 0;
    std::uint32_t progress_anchor_tokens         = 0;
    std::vector<PromptGraft> grafts;
    std::shared_ptr<const Steering> steering;
    bool loop_cd = false;

    // A chat prompt that does not start in reasoning runs without LoopCD-Hidden; its states differ
    // from the same tokens' with it, so its cache identity does too. After assign_lora.
    void assign_loop_cd(PreparedPromptData& prompt) const {
        if (!loop_cd || prompt.starts_in_reasoning) { return; }
        prompt.loop_cd_off = true;
        // An odd constant mixed into the adapter identity (zero without adapters).
        constexpr std::uint64_t kLoopCdOff = 0x9e3779b97f4a7c15ULL;
        prompt.lora_key[0] ^= kLoopCdOff;
        prompt.lora_key[1] ^= kLoopCdOff >> 1;
    }

    // The request's adapter scales and their cache identity; before the prompt's block keys,
    // which carry that identity.
    void assign_lora(PreparedPromptData& prompt,
                     const std::optional<std::vector<LoraScale>>& lora) const {
        static const Steering kNone;
        const Steering& loaded          = steering ? *steering : kNone;
        const std::vector<float> scales = resolve_lora_scales(loaded, lora);
        std::copy(scales.begin(), scales.end(), prompt.lora_scales.begin());
        prompt.lora_key = lora_identity(loaded, scales);
    }
};

std::span<const std::int32_t> PreparedPromptData::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != token_ids.size() * 3) {
        throw std::out_of_range("invalid prepared-prompt position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * token_ids.size(), token_ids.size());
}

PreparedPrompt::PreparedPrompt() noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    return PromptSummary{.starts_in_reasoning   = data_->starts_in_reasoning,
                         .model_opens_reasoning = data_->model_opens_reasoning,
                         .prompt_tokens         = checked_token_count(data_->token_ids.size()),
                         .has_media             = data_->has_media()};
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    if (data_ == nullptr) { return {}; }
    const PrepareStats& stats = data_->prepare;
    return PromptPreparationStats{
        .seconds                       = stats.seconds,
        .media_preprocess_seconds      = stats.media_preprocess_seconds,
        .media_preprocess_work_seconds = stats.media_preprocess_work_seconds,
        .tokenize_seconds              = stats.tokenize_seconds,
        .media_items                   = stats.media_items,
        .media_bytes                   = stats.media_bytes,
        .raw_patches                   = stats.raw_patches,
        .vision_tokens                 = stats.vision_tokens,
        .patch_bytes                   = stats.patch_bytes,
        .media_cache_hits              = stats.media_cache_hits,
        .media_cache_misses            = stats.media_cache_misses,
        .media_singleflight_waits      = stats.media_singleflight_waits,
        .built_patch_bytes             = stats.built_patch_bytes,
        .reused_patch_bytes            = stats.reused_patch_bytes,
        .sampled_tokens                = stats.sampled_tokens,
    };
}

PreparedPrompt::ReplyKeeper PreparedPrompt::take_reply_keeper() noexcept {
    return data_ == nullptr ? ReplyKeeper{} : std::exchange(data_->reply_keeper, {});
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    if (data_ == nullptr) { return {}; }
    return data_->token_ids;
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

void Frontend::publish_long_anchor_limit(std::uint32_t anchors) noexcept {
    // Only a frontend that anchors automatically offers the grid the resolved count sizes.
    if (impl_->automatic_long_anchors.load(std::memory_order_relaxed) == 0) { return; }
    impl_->automatic_long_anchors.store(anchors, std::memory_order_relaxed);
}

Frontend make_frontend(const FrontendResources& resources, FrontendOptions options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, options));
}

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

std::unique_ptr<NgramArchive::Request> PreparedPrompt::bind_ngram(NgramArchive& archive,
                                                                  const NgramSessionHints& hints) {
    if (!data_) { return {}; }
    data_->ngram_snapshot.reset();
    if (hints.key.empty()) { return {}; }
    if (hints.reset) { archive.clear(hints.key); }
    // Bounded proposal-only views. The archive owns copied/indexed spans; it never
    // changes this prompt, its token positions, or its prefix-cache identity.
    std::array<NgramSourceView, kNgramRequestSourceCapacity> sources;
    std::size_t count = 0;
    for (int priority = static_cast<int>(NgramSourceKind::Tool); priority >= 0; --priority) {
        if (priority == static_cast<int>(NgramSourceKind::Tool)) {
            for (const auto& source : data_->ngram_sources) {
                if (count == sources.size()) { break; }
                sources[count++] = {source, NgramSourceKind::Tool};
            }
        }
        for (const auto& source : data_->ngram_archive_sources) {
            if (count == sources.size()) { break; }
            if (static_cast<int>(source.kind) == priority) { sources[count++] = source; }
        }
    }
    auto request          = archive.begin(hints.key, std::span(sources).first(count),
                                          data_->ngram_boundaries, hints.parent, hints.parent_generation);
    data_->ngram_snapshot = request ? request->snapshot() : nullptr;
    return request;
}

BranchedPrompt split_branches(std::vector<PreparedPrompt> prompts) {
    if (prompts.empty()) { throw std::invalid_argument("branched prompts are empty"); }
    std::size_t shared = std::numeric_limits<std::size_t>::max();
    for (const PreparedPrompt& prompt : prompts) {
        const PreparedPromptData& data = PreparedPromptAccess::view(prompt);
        if (data.has_media()) { throw std::invalid_argument("branched prompts must be text"); }
        if (data.token_ids.size() < 2) {
            throw std::invalid_argument("a branched prompt needs a token after the shared prefix");
        }
        shared = std::min(shared, data.token_ids.size() - 1U);
    }
    const std::vector<TokenId>& first = PreparedPromptAccess::view(prompts.front()).token_ids;
    for (std::size_t index = 1; index < prompts.size(); ++index) {
        const std::vector<TokenId>& other = PreparedPromptAccess::view(prompts[index]).token_ids;
        std::size_t agree                 = 0;
        while (agree < shared && first[agree] == other[agree]) { ++agree; }
        shared = agree;
    }
    PreparedPromptData data = PreparedPromptAccess::take(std::move(prompts.front()));
    std::uint32_t prefix    = 0;
    for (const PreparedCacheOpportunity& opportunity : data.context_cache.opportunities) {
        if (opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix &&
            has_shared_candidate_evidence(opportunity.evidence,
                                          SharedCandidateEvidence::ExplicitBoundary) &&
            opportunity.frontier <= shared) {
            prefix = std::max(prefix, opportunity.frontier);
        }
    }
    if (prefix == 0) { prefix = checked_token_count(shared); }

    BranchedPrompt out;
    out.suffixes.reserve(prompts.size());
    out.suffixes.emplace_back(data.token_ids.begin() + prefix, data.token_ids.end());
    for (std::size_t index = 1; index < prompts.size(); ++index) {
        const std::vector<TokenId>& tokens = PreparedPromptAccess::view(prompts[index]).token_ids;
        out.suffixes.emplace_back(tokens.begin() + prefix, tokens.end());
        const PrepareStats& stats = PreparedPromptAccess::view(prompts[index]).prepare;
        data.prepare.seconds += stats.seconds;
        data.prepare.tokenize_seconds += stats.tokenize_seconds;
    }

    const std::size_t count = data.token_ids.size();
    std::vector<std::int32_t> positions(std::size_t{3} * prefix);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        std::copy_n(data.positions.begin() + static_cast<std::ptrdiff_t>(axis * count), prefix,
                    positions.begin() + static_cast<std::ptrdiff_t>(axis * prefix));
    }
    data.positions = std::move(positions);
    data.token_ids.resize(prefix);
    data.token_types.resize(prefix);
    const auto beyond = [prefix](std::uint32_t frontier) { return frontier > prefix; };
    std::erase_if(
        data.context_cache.opportunities,
        [&](const PreparedCacheOpportunity& opportunity) { return beyond(opportunity.frontier); });
    std::erase_if(data.tap_hints.hints, [&](const runtime::prefix_cache::TapHint& hint) {
        return beyond(hint.position);
    });
    std::erase_if(data.identity.rewrite_execution_frontiers, beyond);
    if (data.identity.rewrite_checkpoint && beyond(data.identity.rewrite_checkpoint->frontier)) {
        data.identity.rewrite_checkpoint.reset();
    }
    if (data.graft_frontier > prefix) {
        data.graft_name.clear();
        data.graft_frontier = 0;
    }
    // A read drafts nothing: it takes no n-gram index or archive views.
    data.ngram_archive_sources.clear();
    data.ngram_snapshot.reset();
    data.ngram_sources.clear();
    data.ngram_index.reset();
    detail::prompt_block_keys(data, data.block_hashes, data.block_extras);
    out.prefix = PreparedPrompt(std::make_unique<PreparedPromptData>(std::move(data)));
    return out;
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

const PreparedPromptData& FrontendTestAccess::inspect(const PreparedPrompt& prompt) {
    return PreparedPromptAccess::view(prompt);
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const auto start              = Clock::now();
    const PromptOptions options   = input.options;
    ContextCacheHints cache_hints = std::move(input.context_cache);
    if (cache_hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    const PromptGraft* graft = impl_->find_graft(options.graft);
    // The rendered prompt gets whatever context the graft leaves.
    const std::uint32_t prompt_context =
        impl_->max_context - (graft ? graft_context_slots(*graft) : 0U);
    std::vector<ChatRole> message_roles;
    message_roles.reserve(input.messages.size());
    struct ToolMessageMeta {
        PreparedPromptData::ToolMessageKind kind = PreparedPromptData::ToolMessageKind::Result;
        std::string file_key;
        std::string tool_name;
    };
    const auto normalize_tool_name = [](std::string name) {
        std::transform(name.begin(), name.end(), name.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return name;
    };
    const auto tool_file_key = [](const std::string& arguments) -> std::string {
        try {
            const Json value = Json::parse(arguments);
            std::string path;
            if (value.contains("file_path") && value["file_path"].is_string()) {
                path = value["file_path"].get<std::string>();
            } else if (value.contains("path") && value["path"].is_string()) {
                path = value["path"].get<std::string>();
            }
            // WorkBuddy mixes C:/... and C:\... for the same file. Normalize the
            // separator so both spellings share one keep anchor.
            std::replace(path.begin(), path.end(), '\\', '/');
            return path;
        } catch (...) {
        }
        return {};
    };
    std::vector<ToolMessageMeta> tool_meta;
    tool_meta.reserve(input.messages.size());
    std::unordered_map<std::string, std::pair<std::string, std::string>> tool_calls;
    for (const ChatMessage& message : input.messages) {
        message_roles.push_back(message.role);
        ToolMessageMeta meta;
        if (message.role == ChatRole::Assistant && !message.tool_calls.empty()) {
            meta.kind      = PreparedPromptData::ToolMessageKind::Call;
            meta.tool_name = normalize_tool_name(message.tool_calls.front().name);
            meta.file_key  = tool_file_key(message.tool_calls.front().arguments_json);
            for (const ToolCall& call : message.tool_calls) {
                tool_calls[call.id] = {normalize_tool_name(call.name),
                                       tool_file_key(call.arguments_json)};
            }
        } else if (message.role == ChatRole::Tool) {
            std::string text;
            for (const MessagePart& part : message.parts) {
                if (part.kind == MessagePartKind::Text) { text += part.text; }
            }
            const bool is_error =
                text.rfind("Error:", 0) == 0 ||
                text.find("unknown tool") != std::string::npos ||
                text.find("not found") != std::string::npos ||
                text.find("file changed since it was read") != std::string::npos;
            const auto call = tool_calls.find(message.tool_call_id);
            const std::string name =
                call == tool_calls.end() ? std::string{} : call->second.first;
            meta.tool_name = name;
            if (call != tool_calls.end()) { meta.file_key = call->second.second; }
            if (is_error) {
                meta.kind = PreparedPromptData::ToolMessageKind::Error;
            } else if (name == "write" || name == "edit") {
                meta.kind = PreparedPromptData::ToolMessageKind::Mutation;
            } else if (name == "read") {
                meta.kind = PreparedPromptData::ToolMessageKind::Read;
            }
        }
        tool_meta.push_back(std::move(meta));
    }
    const auto tool_call_output = fi::build_tool_call_output_contract(
        options.tool_jsons, !options.tool_jsons.empty(), options.forced_tool_name,
        impl_->markup_without_strict_calls() ? StrictTools::Declared : options.strict_tools);
    const std::optional<std::uint32_t> leading_boundary =
        leading_instruction_boundary(message_roles);
    std::vector<PromptCacheMarker> rendered_markers = cache_hints.markers;
    std::optional<std::size_t> engine_tool_marker_index;
    if (cache_hints.allow_engine_automatic_shared_prefixes && !options.tool_jsons.empty()) {
        engine_tool_marker_index = rendered_markers.size();
        rendered_markers.push_back(PromptCacheMarker{
            .kind             = PromptCacheMarkerKind::SharedStablePrefix,
            .evidence         = SharedCandidateEvidence::EngineStructural,
            .location         = PromptCacheMarkerLocation::ToolBoundary,
            .after_tool_count = static_cast<std::uint32_t>(options.tool_jsons.size()),
        });
    }
    const std::size_t message_count       = input.messages.size();
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }

    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.digits              = impl_->digits;
    result.tool_call_output    = tool_call_output;
    impl_->assign_lora(result, options.lora);
    // A request that does not draft reads one token: it needs no proposal sources or index.
    const bool drafts_ngrams = impl_->ngram_sources_enabled && options.speculative_drafting;
    if (drafts_ngrams) {
        result.ngram_boundaries = impl_->ngram_boundaries;
        std::size_t remaining   = impl_->max_context;
        for (const auto& message : messages) {
            if (remaining == 0) { break; }
            if (message.role != ChatRole::Tool) { continue; }
            for (const auto& part : message.parts) {
                if (remaining == 0) { break; }
                if (part.kind != fi::ChatPartKind::Text) { continue; }
                fi::check_preparation_control(control, "ngram proposal sources");
                fi::for_each_ngram_numbered_source(part.text, [&](std::string&& source) {
                    fi::check_preparation_control(control, "ngram proposal sources");
                    auto tokens = impl_->tokenizer->encode(source, {.max_tokens = remaining});
                    fi::check_preparation_control(control, "ngram proposal sources");
                    remaining -= tokens.size();
                    result.ngram_sources.push_back(std::move(tokens));
                    return remaining != 0;
                });
            }
        }
    }
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    fi::SampledRuns* const sampled =
        cache_hints.keep_sampled_tokens ? impl_->sampled_runs.get() : nullptr;
    std::optional<fi::OpenRun> open_run;
    if (has_media) {
        fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                                impl_->media_cache);
        fi::ProcessedInput processed;
        try {
            processed = processor.process(
                std::move(messages),
                render_options(options, impl_->tool_call_syntax(), rendered_markers), control,
                prompt_context, sampled);
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        result.token_ids.assign(processed.input_ids.begin(), processed.input_ids.end());
        result.starts_in_reasoning   = processed.starts_in_reasoning;
        result.model_opens_reasoning = processed.model_opens_reasoning;
        const auto memory_open  = impl_->tokenizer->encode(" thinking");
        const auto memory_close = impl_->tokenizer->encode("</think>");
        if (memory_open.size() == 1) { result.memory_think_open = memory_open[0]; }
        if (memory_close.size() == 1) { result.memory_think_close = memory_close[0]; }
        impl_->assign_loop_cd(result);
        result.token_types         = std::move(processed.token_types);
        result.positions           = std::move(processed.positions);
        result.rope_delta          = processed.rope_delta;
        result.memory_query        = processed.memory_query
                                         ? std::optional<TokenSpan>(TokenSpan{processed.memory_query->begin,
                                                                              processed.memory_query->count})
                                         : std::nullopt;
        result.first_user_region   = processed.first_user_region
                                         ? std::optional<TokenSpan>(TokenSpan{processed.first_user_region->begin,
                                                                              processed.first_user_region->count})
                                         : std::nullopt;
        result.tools_region        = processed.tools_region
                                         ? std::optional<TokenSpan>(TokenSpan{processed.tools_region->begin,
                                                                              processed.tools_region->count})
                                         : std::nullopt;
        result.action_query        = processed.action_region
                                         ? std::optional<TokenSpan>(TokenSpan{processed.action_region->begin,
                                                                              processed.action_region->count})
                                         : std::nullopt;
        result.vision_items.reserve(processed.vision_items.size());
        result.media_payloads.reserve(processed.media_payloads.size());
        if (processed.vision_items.size() != processed.media_payloads.size()) {
            throw std::logic_error("prepared Vision items and payloads disagree");
        }
        for (std::size_t i = 0; i < processed.vision_items.size(); ++i) {
            append_vision_execution_items(
                result, convert_vision_item(std::move(processed.vision_items[i])),
                std::move(processed.media_payloads[i]), impl_->video_batch_tokens);
        }
        result.prepare.media_items              = processed.stats.media_items;
        result.prepare.media_bytes              = processed.stats.media_bytes;
        result.prepare.raw_patches              = processed.stats.raw_patches;
        result.prepare.vision_tokens            = processed.stats.vision_tokens;
        result.prepare.attention_pairs          = processed.stats.attention_pairs;
        result.prepare.patch_bytes              = processed.stats.patch_bytes;
        result.prepare.media_cache_hits         = processed.stats.media_cache_hits;
        result.prepare.media_cache_misses       = processed.stats.media_cache_misses;
        result.prepare.media_singleflight_waits = processed.stats.media_singleflight_waits;
        result.prepare.built_patch_bytes        = processed.stats.built_patch_bytes;
        result.prepare.reused_patch_bytes       = processed.stats.reused_patch_bytes;
        result.prepare.media_preprocess_seconds = processed.stats.media_preprocess_seconds;
        result.prepare.media_preprocess_work_seconds =
            processed.stats.media_preprocess_work_seconds;
        result.prepare.tokenize_seconds    = processed.stats.tokenize_seconds;
        result.prepare.sampled_tokens      = processed.sampled_tokens;
        open_run                           = processed.open_run;
        result.identity.rewrite_checkpoint = processed.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(processed.rewrite_execution_frontiers);
        message_boundaries = std::move(processed.message_boundaries);
        cache_boundaries   = std::move(processed.cache_boundaries);
    } else {
        const fi::RenderedChat rendered = impl_->chat_template.render(
            messages, render_options(options, impl_->tool_call_syntax(), rendered_markers),
            control);
        result.starts_in_reasoning   = rendered.starts_in_reasoning;
        result.model_opens_reasoning = rendered.model_opens_reasoning;
        impl_->assign_loop_cd(result);
        const auto tokenize_started = Clock::now();
        fi::EncodedChat encoded     = fi::encode_rendered_chat(
            *impl_->tokenizer, rendered, static_cast<std::size_t>(prompt_context) + 1U,
            fi::kQwenMediaPads, sampled);
        result.prepare.tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - tokenize_started).count();
        fi::check_preparation_control(control, "tokenization");
        if (encoded.input_ids.size() > prompt_context) {
            throw_context_length_exceeded(impl_->max_context);
        }
        result.token_ids                   = std::move(encoded.input_ids);
        result.prepare.sampled_tokens      = encoded.sampled_tokens;
        open_run                           = encoded.open_run;
        result.memory_query                = encoded.memory_query
                                                 ? std::optional<TokenSpan>(TokenSpan{encoded.memory_query->begin,
                                                                                      encoded.memory_query->count})
                                                 : std::nullopt;
        result.first_user_region           = encoded.first_user_region
                                                 ? std::optional<TokenSpan>(TokenSpan{encoded.first_user_region->begin,
                                                                                      encoded.first_user_region->count})
                                                 : std::nullopt;
        result.tools_region                = encoded.tools_region
                                                 ? std::optional<TokenSpan>(TokenSpan{encoded.tools_region->begin,
                                                                                      encoded.tools_region->count})
                                                 : std::nullopt;
        result.action_query                = encoded.action_region
                                                 ? std::optional<TokenSpan>(TokenSpan{encoded.action_region->begin,
                                                                                      encoded.action_region->count})
                                                 : std::nullopt;
        result.identity.rewrite_checkpoint = encoded.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(encoded.rewrite_execution_frontiers);
        message_boundaries = std::move(encoded.message_boundaries);
        cache_boundaries   = std::move(encoded.cache_boundaries);
        assign_text_positions(result);
    }
    (void)checked_token_count(result.token_ids.size());
    if (open_run) {
        const auto first = static_cast<std::ptrdiff_t>(open_run->first_token);
        result.reply_keeper =
            [tokenizer = impl_->tokenizer, runs = impl_->sampled_runs, before = open_run->before,
             open = std::vector<int>(result.token_ids.begin() + first, result.token_ids.end())](
                std::span<const TokenId> reply) {
                fi::remember_reply(*tokenizer, *runs, before, open, reply);
            };
    }
    // A graft occupies positions [0, n) in front of the rendered prompt; every frontier the
    // rendered prompt produced moves by n. Applied before anything holds views into the tokens.
    if (graft) {
        if (graft->kind == GraftKind::PrefillKV) {
            prepend_graft(*graft, result, message_boundaries, cache_boundaries);
        } else {
            apply_direct_graft(*graft, result, message_boundaries, cache_boundaries);
        }
    }
    // A direct graft is restored whole from its pinned slot and is the root every capture of the
    // request builds on, so it publishes no prefix of its own; a prefill graft is replayed, and its
    // end is published as a shared prefix.
    const bool is_direct_graft = graft && graft->kind != GraftKind::PrefillKV;
    if (options.continuation == PromptContinuationMode::NewAssistantTurn &&
        !message_boundaries.empty()) {
        result.memory_input_end = message_boundaries.back().value_or(0);
    }
    std::optional<std::uint32_t> last_boundary;
    for (std::size_t i = 0; i + 1 < message_boundaries.size(); ++i) {
        if (message_boundaries[i + 1]) {
            const bool known_start       = message_boundaries[i].has_value() || i == 0;
            const bool tool_result       = i < message_roles.size() &&
                                           message_roles[i] == ChatRole::Tool;
            // Some templates (Muse) render an assistant tool-call message without source
            // provenance of its own, leaving the boundary before its tool result unset. Pair the
            // result with the previous known boundary so the tool result can still be pinned.
            const bool merged_tool_start = !known_start && tool_result && last_boundary.has_value();
            if ((known_start || merged_tool_start) && *message_boundaries[i + 1] > 0) {
                const auto begin = known_start ? message_boundaries[i].value_or(0)
                                               : *last_boundary;
                const auto end   = *message_boundaries[i + 1];
                if (begin < end && end <= result.token_ids.size()) {
                const TokenSpan span{begin, end - begin};
                result.memory_messages.push_back(span);
                if (i < message_roles.size()) {
                    const ChatRole role = message_roles[i];
                    // Keep the assistant tool-call message paired with its tool result. A result
                    // alone shows the output but not the tool name/arguments the model should
                    // imitate.
                    const bool tool_result = role == ChatRole::Tool;
                    const bool tool_call = role == ChatRole::Assistant &&
                        i + 1 < message_roles.size() && message_roles[i + 1] == ChatRole::Tool;
                    if (tool_result || tool_call) {
                        PreparedPromptData::ToolMessageSpan entry;
                        entry.span = span;
                        if (i < tool_meta.size()) {
                            entry.kind      = tool_meta[i].kind;
                            entry.file_key  = tool_meta[i].file_key;
                            entry.tool_name = tool_meta[i].tool_name;
                        }
                        if (tool_result &&
                            entry.kind != PreparedPromptData::ToolMessageKind::Error) {
                            // One success per (tool, file), newest wins. A successful
                            // Edit replaces the older Read anchor for the same file.
                            const auto same = std::find_if(
                                result.memory_tool_successes.begin(),
                                result.memory_tool_successes.end(),
                                [&](const PreparedPromptData::ToolMessageSpan& existing) {
                                    return existing.tool_name == entry.tool_name &&
                                        existing.file_key == entry.file_key;
                                });
                            if (same != result.memory_tool_successes.end()) {
                                result.memory_tool_successes.erase(same);
                            }
                            result.memory_tool_successes.push_back(entry);
                            constexpr std::size_t kMaximumToolSuccesses = 8;
                            if (result.memory_tool_successes.size() > kMaximumToolSuccesses) {
                                result.memory_tool_successes.erase(
                                    result.memory_tool_successes.begin());
                            }
                        }
                        result.memory_tool_messages.push_back(std::move(entry));
                    }
                }
                }
            }
        }
        if (message_boundaries[i + 1]) { last_boundary = message_boundaries[i + 1]; }
    }
    if (impl_->ngram_archive_enabled && options.speculative_drafting) {
        const std::span<const TokenId> tokens(result.token_ids);
        auto add = [&](std::span<const TokenId> span, NgramSourceKind kind, int priority) {
            if (static_cast<int>(kind) == priority && span.size() >= 4 &&
                result.ngram_archive_sources.size() < kNgramRequestSourceCapacity) {
                result.ngram_archive_sources.push_back({span, kind});
            }
        };
        // Use already-encoded message frontiers, not re-tokenized rendered text.
        // Views move with the owning token vector and never participate in KV identity.
        for (int priority = static_cast<int>(NgramSourceKind::Tool); priority >= 0; --priority) {
            for (std::size_t i = 0; i < message_roles.size() && i + 1 < message_boundaries.size();
                 ++i) {
                fi::check_preparation_control(control, "ngram archive sources");
                const auto role = message_roles[i];
                const auto kind = role == ChatRole::Tool        ? NgramSourceKind::Tool
                                  : role == ChatRole::Assistant ? NgramSourceKind::Generated
                                                                : NgramSourceKind::Text;
                if ((static_cast<int>(kind) != priority &&
                     !(role == ChatRole::Assistant && priority == 0)) ||
                    !message_boundaries[i + 1] || (!message_boundaries[i] && i != 0)) {
                    continue;
                }
                auto begin     = message_boundaries[i].value_or(0);
                const auto end = *message_boundaries[i + 1];
                if (begin >= end || end > tokens.size()) { continue; }
                if (impl_->tokenizer->decode_token_bytes(tokens[begin]) == "<|im_start|>") {
                    while (begin < end) {
                        const auto bytes = impl_->tokenizer->decode_token_bytes(tokens[begin++]);
                        if (bytes.find('\n') != std::string_view::npos) { break; }
                    }
                }
                auto body = tokens.subspan(begin, end - begin);
                if (role == ChatRole::Assistant && !impl_->ngram_think_open.empty() &&
                    !impl_->ngram_think_close.empty()) {
                    const auto& open  = impl_->ngram_think_open;
                    const auto& close = impl_->ngram_think_close;
                    const auto marker =
                        std::search(body.begin(), body.end(), open.begin(), open.end());
                    if (marker != body.end() && marker - body.begin() <= 4) {
                        const auto reasoning = marker + open.size();
                        const auto closure =
                            std::search(reasoning, body.end(), close.begin(), close.end());
                        add({reasoning, closure}, NgramSourceKind::Reasoning, priority);
                        if (closure == body.end()) { continue; }
                        body = {closure + close.size(), body.end()};
                    }
                }
                add(body, kind, priority);
            }
        }
    }
    result.identity.reusable = true;
    result.tap_hints         = prepare_tap_hints(cache_hints, message_boundaries, cache_boundaries,
                                                 engine_tool_marker_index, leading_boundary,
                                                 result.identity.rewrite_checkpoint);
    result.context_cache     = prepare_context_cache(
        std::move(cache_hints), message_count, message_boundaries, rendered_markers,
        cache_boundaries, result.vision_items, engine_tool_marker_index, leading_boundary,
        checked_token_count(result.token_ids.size()),
        impl_->automatic_long_anchors.load(std::memory_order_relaxed),
        impl_->long_anchor_min_spacing_tokens, impl_->progress_anchor_tokens,
        (graft && !is_direct_graft) ? graft_context_slots(*graft) : 0U,
        is_direct_graft ? graft_context_slots(*graft) : 0U);
    if (drafts_ngrams) {
        fi::check_preparation_control(control, "ngram index");
        build_ngram_index(result);
    }
    detail::prompt_block_keys(result, result.block_hashes, result.block_extras);
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const PromptOptions options           = input.options;
    fi::SampledRuns* const sampled =
        input.context_cache.keep_sampled_tokens ? impl_->sampled_runs.get() : nullptr;
    const PromptGraft* graft              = impl_->find_graft(options.graft);
    const std::size_t graft_tokens        = graft ? graft_context_slots(*graft) : 0U;
    const std::size_t prompt_context =
        impl_->max_context > graft_tokens ? impl_->max_context - graft_tokens : 0U;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (!has_media) {
        const fi::RenderedChat rendered = impl_->chat_template.render(
            messages, render_options(options, impl_->tool_call_syntax()), control);
        const std::uint32_t count = checked_token_count(
            graft_tokens + fi::count_rendered_chat(*impl_->tokenizer, rendered, prompt_context,
                                                   fi::kQwenMediaPads, sampled));
        fi::check_preparation_control(control, "tokenization");
        return count;
    }

    fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                            impl_->media_cache);
    try {
        return checked_token_count(
            graft_tokens + processor.count_tokens(
                               std::move(messages),
                               render_options(options, impl_->tool_call_syntax()), control,
                               prompt_context, sampled));
    } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
}

runtime::VisionEmbeddingCache* Frontend::vision_embedding_cache() const noexcept {
    return impl_ ? impl_->media_cache.get() : nullptr;
}

void Frontend::clear_caches() const noexcept {
    if (!impl_) { return; }
    impl_->sampled_runs->clear();
    if (impl_->media_cache) { impl_->media_cache->clear(); }
}

std::shared_ptr<PreparedMediaPayload>
Frontend::try_allocate_vision_output(std::size_t elements) const {
    if (!impl_ || !impl_->media_cache) { return {}; }
    return impl_->media_cache->try_allocate_payload(elements);
}

MediaCacheSummary Frontend::media_cache_summary() const {
    if (impl_ == nullptr || !impl_->media_cache) { return {}; }
    const fi::MediaCacheStats stats = impl_->media_cache->stats();
    return MediaCacheSummary{
        .capacity_bytes      = stats.capacity_bytes,
        .live_capacity_bytes = stats.live_capacity_bytes,
        .retained_bytes      = stats.retained_bytes,
        .live_bytes          = stats.live_bytes,
        .entries             = stats.entries,
        .inflight            = stats.inflight,
        .queued_tasks        = stats.queued_tasks,
        .active_tasks        = stats.active_tasks,
        .preprocess_threads  = stats.preprocess_threads,
        .hits                = stats.hits,
        .misses              = stats.misses,
        .singleflight_waits  = stats.singleflight_waits,
        .evictions           = stats.evictions,
        .oversize_bypasses   = stats.oversize_bypasses,
    };
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity,
                                        bool anchor_prompt_end, bool speculative_drafting,
                                        const std::optional<std::vector<LoraScale>>& lora) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(impl_->max_context);
    }
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.digits              = impl_->digits;
    result.token_ids           = std::move(token_ids);
    impl_->assign_lora(result, lora);
    if (impl_->ngram_sources_enabled && speculative_drafting) {
        result.ngram_boundaries = impl_->ngram_boundaries;
        build_ngram_index(result);
    }
    if (impl_->ngram_archive_enabled && speculative_drafting) {
        result.ngram_archive_sources.push_back({result.token_ids, NgramSourceKind::Text});
    }
    assign_text_positions(result);
    detail::prompt_block_keys(result, result.block_hashes, result.block_extras);
    result.identity.reusable                  = allow_prefix_identity;
    result.context_cache.retention            = runtime::RetentionClass::RecentPrivate;
    result.context_cache.update_session_index = false;
    if (allow_prefix_identity && anchor_prompt_end && result.token_ids.size() > 1) {
        // The furthest point the same prompt sent again can resume from: its last token has to
        // run again for the logits. Not part of the prompt identity, so the retained endpoint
        // still serves a later prompt that continues this one.
        const auto frontier = static_cast<std::uint32_t>(result.token_ids.size() - 1U);
        result.context_cache.opportunities.push_back(
            PreparedCacheOpportunity{.kind     = PromptCacheMarkerKind::PrivateLongAnchor,
                                     .evidence = SharedCandidateEvidence::EngineStructural,
                                     .frontier = frontier});
        result.tap_hints.hints.push_back(runtime::prefix_cache::TapHint{
            .position = frontier, .kind = runtime::prefix_cache::TapHintKind::GenerationOpener});
    }
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

PreparedPrompt Frontend::append_read_tokens(PreparedPrompt prompt,
                                            std::span<const TokenId> tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    const std::size_t previous = prompt.data_->token_ids.size();
    if (previous > impl_->max_context || tokens.size() > impl_->max_context - previous) {
        throw_context_length_exceeded(impl_->max_context);
    }
    for (const TokenId token : tokens) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("read token is outside the checkpoint vocabulary");
        }
    }
    auto& data              = *prompt.data_;
    const std::size_t count = previous + tokens.size();
    // mRoPE uses axis-major positions. Appended text resumes at the media-adjusted cursor,
    // while the original image grids, payloads and content identities remain intact.
    std::vector<std::int32_t> positions(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        std::copy_n(data.positions.begin() + axis * previous, previous,
                    positions.begin() + axis * count);
        for (std::size_t index = previous; index < count; ++index) {
            const auto position = static_cast<std::int64_t>(index) + data.rope_delta;
            if (position < 0 || position > std::numeric_limits<std::int32_t>::max()) {
                throw std::invalid_argument("read position exceeds int32 range");
            }
            positions[axis * count + index] = static_cast<std::int32_t>(position);
        }
    }
    // These views refer into token_ids: clear them before its storage can move. Reads never draft.
    data.ngram_sources.clear();
    data.ngram_boundaries.clear();
    data.ngram_archive_sources.clear();
    data.ngram_snapshot.reset();
    data.ngram_index.reset();
    data.reply_keeper = {}; // the reply no longer follows the rendered text
    data.token_ids.insert(data.token_ids.end(), tokens.begin(), tokens.end());
    data.token_types.resize(count, 0);
    data.positions = std::move(positions);
    detail::prompt_block_keys(data, data.block_hashes, data.block_extras);
    return prompt;
}

PreparedPrompt Frontend::continue_prompt(const PreparedPrompt& prompt,
                                         std::span<const TokenId> generated,
                                         const NgramArchive::Request* archive) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    const PreparedPromptData& source = *prompt.data_;
    const std::size_t previous       = source.token_ids.size();
    if (previous > impl_->max_context || generated.size() > impl_->max_context - previous) {
        throw_context_length_exceeded(impl_->max_context);
    }
    for (const TokenId token : generated) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("generated token is outside the checkpoint vocabulary");
        }
    }
    auto prepared                 = std::make_unique<PreparedPromptData>();
    PreparedPromptData& data      = *prepared;
    const std::size_t count       = previous + generated.size();
    data.ngram_sources            = source.ngram_sources;
    data.ngram_boundaries         = source.ngram_boundaries;
    data.ngram_snapshot           = archive != nullptr ? archive->snapshot() : nullptr;
    data.token_ids.reserve(count);
    data.token_ids.assign(source.token_ids.begin(), source.token_ids.end());
    data.token_ids.insert(data.token_ids.end(), generated.begin(), generated.end());
    data.token_types = source.token_types;
    data.token_types.resize(count, 0);
    // Generated text continues at the media-adjusted cursor on every mRoPE axis.
    data.positions.resize(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        std::copy_n(source.positions.begin() + static_cast<std::ptrdiff_t>(axis * previous),
                    previous, data.positions.begin() + static_cast<std::ptrdiff_t>(axis * count));
        for (std::size_t index = previous; index < count; ++index) {
            const auto position = static_cast<std::int64_t>(index) + source.rope_delta;
            if (position < 0 || position > std::numeric_limits<std::int32_t>::max()) {
                throw std::invalid_argument("generated position exceeds int32 range");
            }
            data.positions[axis * count + index] = static_cast<std::int32_t>(position);
        }
    }
    data.rope_delta            = source.rope_delta;
    data.media_payloads        = source.media_payloads;
    data.vision_items          = source.vision_items;
    data.identity              = source.identity;
    data.context_cache         = source.context_cache;
    data.tap_hints             = source.tap_hints;
    data.tool_call_output      = source.tool_call_output;
    data.starts_in_reasoning   = source.starts_in_reasoning;
    data.model_opens_reasoning = source.model_opens_reasoning;
    data.graft_name            = source.graft_name;
    data.graft_frontier        = source.graft_frontier;
    data.lora_scales           = source.lora_scales;
    data.lora_key              = source.lora_key;
    data.digits                = source.digits;
    data.loop_cd_off           = source.loop_cd_off;
    // A later rewind at or after this one resumes from the end of this prompt.
    if (!generated.empty() && data.identity.reusable) {
        const auto frontier = static_cast<std::uint32_t>(count - 1U);
        data.context_cache.opportunities.push_back(
            PreparedCacheOpportunity{.kind     = PromptCacheMarkerKind::PrivateLongAnchor,
                                     .evidence = SharedCandidateEvidence::EngineStructural,
                                     .frontier = frontier});
        data.tap_hints.hints.push_back(runtime::prefix_cache::TapHint{
            .position = frontier, .kind = runtime::prefix_cache::TapHintKind::GenerationOpener});
    }
    // A copy without generated tokens shares the source's index build.
    if (source.ngram_index && generated.empty()) {
        data.ngram_index = source.ngram_index;
    } else if (source.ngram_index) {
        build_ngram_index(data);
    }
    detail::prompt_block_keys(data, data.block_hashes, data.block_extras);
    return PreparedPrompt(std::move(prepared));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text, bool parse_special) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->encode(text, {.parse_added_tokens = parse_special});
}

const runtime::DigitTokens& Frontend::digit_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return *impl_->digits;
}

std::string Frontend::token_bytes(TokenId token) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    if (token < 0 || static_cast<std::size_t>(token) >= impl_->tokenizer->vocab_size()) {
        throw std::out_of_range("token id is outside the tokenizer vocabulary");
    }
    return std::string(impl_->tokenizer->decode_token_bytes(token, false));
}

TokenLogprob Frontend::token_logprob(const runtime::RawTokenLogprob& raw) const {
    TokenLogprob record;
    record.id         = raw.id;
    record.logprob    = raw.logprob;
    record.bytes      = token_bytes(raw.id);
    record.top_ids    = raw.top_ids;
    record.top_values = raw.top_values;
    for (std::size_t k = 0; k < kMaximumTokenLogprobs; ++k) {
        if (raw.top_ids[k] >= 0) { record.top_bytes[k] = token_bytes(raw.top_ids[k]); }
    }
    const std::size_t count = std::min<std::size_t>(raw.readout_count, kMaximumReadoutTokens);
    record.readout.assign(raw.readout_values.begin(),
                          raw.readout_values.begin() + static_cast<std::ptrdiff_t>(count));
    return record;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const StructuredOutputOptions& structured,
                                            std::span<const std::string> bad_words,
                                            std::span<const std::string> banned_scripts) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    std::shared_ptr<text::GrammarState> grammar;
    // The call opener that ends open thinking under this grammar; empty where none does.
    std::string_view reasoning_call;
    text::validate_structured_output(structured);
    const auto& tools       = prompt.data_->tool_call_output;
    const bool strict_tools = tools && fi::has_strict_tools(*tools);
    const bool flint_syntax = impl_->flint && !impl_->mistral5;
    if (strict_tools && impl_->markup_without_strict_calls()) {
        throw std::invalid_argument("strict tool arguments need Qwen's, DeepSeek's, Inkling's, "
                                    "Mistral 5's or Muse Glimmer's tool-call syntax, which " +
                                    std::string(impl_->gemma   ? "Gemma 4"
                                                : flint_syntax ? "Flint"
                                                               : "Hy4-Flash") +
                                    " does not use");
    }
    if (structured.kind != StructuredOutputKind::None && tools && flint_syntax) {
        throw std::invalid_argument("structured output beside tool calls needs Qwen's, "
                                    "DeepSeek's, Inkling's, Mistral 5's or Muse Glimmer's "
                                    "tool-call syntax, which Flint does not use");
    }
    const auto constrain = [&] {
        if (structured.kind != StructuredOutputKind::None &&
            (!caller_stop.token_ids.empty() || !caller_stop.strings.empty() ||
             !caller_stop.include_model_defaults || output.raw || output.preserve_special_tokens ||
             caller_stop.publish_stop_token)) {
            throw std::invalid_argument(
                "structured output requires default stops and decoded text output");
        }
        text::StructuredOutputEnvelope envelope;
        if (prompt.data_->starts_in_reasoning) {
            envelope.reasoning_close  = impl_->hy4 ? fi::kHy4ThinkClose : kThinkClose;
            envelope.reasoning_format = fi::open_reasoning_format(envelope.reasoning_close, {});
        }
        if (impl_->inkling) {
            // Inkling writes its blocks' headers and any thinking blocks before a text block's
            // opener, then the response; beside tools, call blocks before it or a turn of calls
            // instead of it.
            envelope.reasoning_close = std::string(fi::kInklingText);
            if (tools) {
                envelope.reasoning_format            = fi::inkling_blocks_before_text_format(*tools);
                envelope.response_alternative_format = fi::inkling_calls_turn_format(*tools);
            } else {
                envelope.reasoning_format =
                    Json{{"type", "any_text"},
                         {"excludes", Json::array({fi::kInklingText, fi::kInklingCallOpen})}}
                        .dump();
            }
        } else if (impl_->muse) {
            // Muse names each message's recipient itself: any reasoning, commentary and, beside
            // tools, call messages, then the response's `to=user` message; beside tools, a turn of
            // messages with calls and without it instead.
            envelope.reasoning_close = std::string(fi::kMuseResponseHeader);
            if (tools) {
                envelope.reasoning_format = fi::muse_messages_before_response_format(*tools);
                envelope.response_alternative_format = fi::muse_calls_turn_format(*tools);
            } else {
                envelope.reasoning_format =
                    Json{{"type", "any_text"}, {"excludes", Json::array({envelope.reasoning_close})}}
                        .dump();
            }
        } else if (structured.kind != StructuredOutputKind::None && tools) {
            envelope.alternative_format =
                impl_->deepseek   ? fi::deepseek_structured_tool_call_format(*tools)
                : impl_->hy4      ? fi::hy4_structured_tool_call_format(*tools)
                : impl_->gemma    ? fi::gemma_structured_tool_call_format(*tools)
                : impl_->mistral5 ? fi::mistral5_structured_tool_call_format(*tools)
                                  : fi::structured_tool_call_format(*tools);
        }
        std::lock_guard lock(impl_->grammar_mutex);
        // Qwen4, Gemma 4 and Mistral 5 store their call markup as special tokens. The tool grammar
        // needs their bytes to enter and leave a call (and Mistral 5's to reason before its
        // calls). Keep them out of plain response grammars regardless of which kind of request
        // populated the compiler cache first.
        const bool qwen        = impl_->tool_call_syntax() == fi::ToolCallSyntax::Qwen;
        const auto call_markup = [&](std::int32_t token, std::string_view bytes) {
            if (impl_->mistral5) {
                return impl_->mistral5->call_markup(token) ||
                       token == impl_->mistral5->think_open ||
                       token == impl_->mistral5->think_close;
            }
            return qwen ? fi::is_qwen_call_delimiter(bytes)
                        : impl_->gemma != nullptr && impl_->gemma->markup(token);
        };
        // A model can open a call without closing its thinking. Left as thinking, that call is not
        // constrained and the stop token stays masked after it, so the model writes calls until
        // its output limit. It ends the thinking instead, in the grammar and in the session.
        if (tools && prompt.data_->starts_in_reasoning && !impl_->inkling && !impl_->gemma &&
            tools->forced_tool_name.empty()) {
            reasoning_call = impl_->deepseek ? fi::kDeepSeekCallsOpen
                             : impl_->hy4    ? fi::kHy4CallsOpen
                                             : fi::kToolOpen;
            const std::string calls =
                !envelope.alternative_format.empty() ? envelope.alternative_format
                : impl_->deepseek ? fi::deepseek_structured_tool_call_format(*tools)
                                  : fi::structured_tool_call_format(*tools);
            envelope.reasoning_format =
                fi::open_reasoning_format(envelope.reasoning_close, reasoning_call);
            envelope.response_alternative_format =
                fi::calls_ending_reasoning_format(envelope.reasoning_format, calls);
        }
        const auto compiler_for_request = [&]() -> std::unique_ptr<text::StructuredCompiler>& {
            return tools && impl_->separate_call_vocabulary ? impl_->call_compiler
                                                            : impl_->grammar_compiler;
        };
        if (!compiler_for_request()) {
            std::vector<std::string> vocab(impl_->tokenizer->vocab_size());
            const auto markup = [&](std::size_t id) {
                const auto token = static_cast<std::int32_t>(id);
                if (impl_->muse) { return impl_->muse->markup(token); }
                return impl_->inkling && (token == impl_->inkling->header ||
                                          token == impl_->inkling->thinking ||
                                          token == impl_->inkling->text ||
                                          token == impl_->inkling->call ||
                                          token == impl_->inkling->end);
            };
            for (std::size_t id = 0; id < vocab.size(); ++id) {
                if (!impl_->tokenizer->is_valid_token(id)) { continue; }
                const auto bytes = impl_->tokenizer->decode_token_bytes(id, false);
                if (impl_->tokenizer->is_special_token(id) && !markup(id) && bytes != "</think>") {
                    if (!call_markup(id, bytes)) { continue; }
                    impl_->separate_call_vocabulary = true;
                    if (!tools) { continue; }
                }
                vocab[id] = bytes;
            }
            const auto cache_bytes = text::StructuredCompiler::kCacheBytes /
                                     (impl_->separate_call_vocabulary ? 2 : 1);
            compiler_for_request() = std::make_unique<text::StructuredCompiler>(
                std::move(vocab), impl_->tokenizer->default_stop_token_ids(), cache_bytes);
        }
        auto& compiler = *compiler_for_request();
        if (structured.kind != StructuredOutputKind::None && tools && !impl_->inkling &&
            !impl_->muse && !tools->forced_tool_name.empty()) {
            // The turn is the call the prompt opened and any further calls, with no final response
            // for the format to constrain.
            grammar = compiler.compile_format(envelope.alternative_format);
        } else if (structured.kind != StructuredOutputKind::None) {
            grammar = compiler.compile(structured, envelope);
        } else if (impl_->inkling) {
            // Inkling's call blocks can appear anywhere in the turn, with no reasoning close.
            grammar = compiler.compile_format(fi::inkling_tool_call_text_format(*tools));
        } else if (impl_->mistral5) {
            // The model opens its reasoning itself: the format holds it, and no envelope does.
            grammar = compiler.compile_format(fi::mistral5_tool_call_text_format(*tools));
        } else if (impl_->muse) {
            // Muse's messages name their recipients: the format holds every message of the turn.
            grammar = compiler.compile_format(fi::muse_tool_call_text_format(*tools));
        } else {
            const auto format = impl_->deepseek ? fi::deepseek_tool_call_text_format(*tools)
                                                : fi::tool_call_text_format(*tools);
            grammar = compiler.compile_format(format, envelope);
        }
    };
    if (structured.kind != StructuredOutputKind::None || strict_tools) {
        try {
            constrain();
        } catch (const std::invalid_argument&) {
            // Only PromptOptions::strict_tools made these tools strict: without a grammar of them
            // all, the calls are as free as they are without the option.
            if (structured.kind != StructuredOutputKind::None ||
                fi::declares_strict_tools(*tools)) {
                throw;
            }
            reasoning_call = {};
        }
    }
    // The tokens as text: a special token has none, and separates the text around it.
    const auto token_text = [&] {
        std::vector<std::string> text(impl_->tokenizer->vocab_size());
        for (std::size_t id = 0; id < text.size(); ++id) {
            if (impl_->tokenizer->is_valid_token(static_cast<int>(id)) &&
                !impl_->tokenizer->is_special_token(static_cast<int>(id))) {
                text[id] = impl_->tokenizer->decode_token_bytes(static_cast<int>(id), false);
            }
        }
        return text;
    };
    if (!banned_scripts.empty()) {
        const std::vector<std::string> scripts = text::normalize_banned_scripts(banned_scripts);
        const text::BannedScriptsVocabulary* vocabulary = nullptr;
        {
            std::lock_guard lock(impl_->grammar_mutex);
            if (!impl_->banned_scripts_vocabulary) {
                impl_->banned_scripts_vocabulary =
                    std::make_unique<text::BannedScriptsVocabulary>(token_text());
            }
            vocabulary = impl_->banned_scripts_vocabulary.get();
        }
        grammar = text::GrammarState::with_banned_tokens(std::move(grammar),
                                                         vocabulary->tokens(scripts));
    }
    std::shared_ptr<const text::BadWordsFilter> filter;
    if (!bad_words.empty()) {
        const std::vector<std::string> words = text::normalize_bad_words(bad_words);
        const text::BadWordsVocabulary* vocabulary = nullptr;
        {
            std::lock_guard lock(impl_->grammar_mutex);
            if (!impl_->bad_words_vocabulary) {
                impl_->bad_words_vocabulary = std::make_unique<text::BadWordsVocabulary>(token_text());
            }
            vocabulary = impl_->bad_words_vocabulary.get();
        }
        filter  = vocabulary->filter(words);
        grammar = text::GrammarState::with_bad_words(std::move(grammar), filter);
    }
    if (output.raw) {
        // These models open their reasoning themselves, which raw output does not follow.
        if ((impl_->gemma || impl_->flint || impl_->inkling || impl_->muse) &&
            (thinking.budget || thinking.loop != ReasoningLoopAction::Off)) {
            throw std::invalid_argument("raw output of a model that opens its reasoning itself "
                                        "takes no thinking budget and no reasoning-loop guard");
        }
        policy.publish_stop_token = true;
    }
    // The Muse message the prompt leaves open: a forced call's body, the header of a new turn's
    // first message (`<|start|>assistant`), or else a continued content body.
    std::optional<fi::MuseBlock> muse_start;
    if (impl_->muse) {
        const std::vector<TokenId>& ids    = prompt.data_->token_ids;
        const std::vector<TokenId>& opener = impl_->muse_header_open;
        const bool header = ids.size() >= opener.size() &&
                            std::equal(opener.begin(), opener.end(), ids.end() - opener.size());
        muse_start = tools && !tools->forced_tool_name.empty() ? fi::MuseBlock::Call
                     : header                                  ? fi::MuseBlock::Header
                                                               : fi::MuseBlock::Content;
    }
    return OutputSession(
        impl_->tokenizer, std::move(policy), output, prompt.data_->starts_in_reasoning, thinking,
        impl_->thinking_control_tokens, prompt.data_->tool_call_output, std::move(grammar),
        impl_->gemma, impl_->flint, impl_->deepseek, impl_->inkling, std::move(filter),
        impl_->compact_close, impl_->hy4, reasoning_call, impl_->mistral5, impl_->muse, muse_start,
        structured.kind != StructuredOutputKind::None);
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const std::vector<PromptGraft>& Frontend::grafts() const noexcept { return impl_->grafts; }

std::uint32_t Frontend::thinking_control_token_count() const noexcept {
    // Zero when the template has no early-close control; the caller then plans for a bare close.
    if (!impl_->thinking_control_tokens) { return 0U; }
    return static_cast<std::uint32_t>(impl_->thinking_control_tokens->size());
}

MuseMediaCells muse_media_cells(const FrontendResources& resources, std::uint32_t bound) {
    const fi::MuseMediaOptions m = muse_media_options(resources);
    const auto within = [bound](std::uint32_t cells) {
        return bound != 0 ? std::min(cells, bound) : cells;
    };
    return {.image = within(m.image_tokens), .frame = within(m.frame_tokens)};
}

} // namespace ninfer::models::qwen3_5
