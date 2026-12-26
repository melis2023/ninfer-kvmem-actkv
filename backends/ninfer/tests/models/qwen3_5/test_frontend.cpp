#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/program/vision_embedding_key.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "ninfer/engine_options.h"
#include "text/unicode.h"
#include "text/structured_output.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Frontend        = ninfer::models::qwen3_5::Frontend;
using FrontendFactory = ninfer::models::qwen3_5::FrontendTestAccess;
using FrontendOptions = ninfer::models::qwen3_5::FrontendOptions;

struct FrontendResources {
    std::string tokenizer_json, tokenizer_config_json, chat_template_jinja, generation_config_json;
    std::string preprocessor_config_json, video_preprocessor_config_json;
};

Frontend make_frontend(const FrontendResources& source,
                       ninfer::models::qwen3_5::FrontendOptions options) {
    ninfer::models::qwen3_5::FrontendResources parsed{
        source.tokenizer_json,           source.tokenizer_config_json,
        source.chat_template_jinja,      source.generation_config_json,
        source.preprocessor_config_json, source.video_preprocessor_config_json};
    parsed.tokenizer = std::make_shared<const ninfer::models::qwen3_5::frontend::Tokenizer>(
        ninfer::models::qwen3_5::frontend::TokenizerResources{
            source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json});
    parsed.public_token_count = static_cast<std::uint32_t>(parsed.tokenizer->vocab_size());
    return ninfer::models::qwen3_5::make_frontend(parsed, options);
}

Frontend make_frontend(const FrontendResources& source, bool vision = true) {
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled = vision;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return make_frontend(source, options);
}

using PublishedOutput = ninfer::models::qwen3_5::PublishedOutput;
namespace fi          = ninfer::models::qwen3_5::frontend;

constexpr std::string_view kThinkingControlGuidance =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n";
constexpr std::string_view kThinkingControl =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n</think>\n\n";
constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

constexpr ninfer::TokenId kFixtureByteTokenBase = 1'000;
// Ordinary vocabulary tokens (not added tokens, so the output grammar can license them) whose text
// a caller stop string "STOP" can cut. Decode-only: the fixture has no merges to produce them.
constexpr ninfer::TokenId kStopCutToken  = 2'000; // "}STOPjunk"
constexpr ninfer::TokenId kStopTailToken = 2'001; // "OPend"
constexpr ninfer::TokenId kThinkCloseStopToken = 2'002; // "</think>STOP"

constexpr ninfer::TokenId fixture_byte_token(std::uint8_t byte) {
    // Preserve IDs already used by the output-session fixtures. All other bytes live outside the
    // added-token range so the synthetic tokenizer can encode arbitrary UTF-8 test input.
    switch (byte) {
    case static_cast<std::uint8_t>('x'):
        return 0;
    case 0xe4:
        return 10;
    case 0xb8:
        return 11;
    case 0xad:
        return 12;
    case 0x80:
        return 13;
    case 0xe0:
        return 14;
    case 0xed:
        return 15;
    case 0xa0:
        return 16;
    case 0xf4:
        return 17;
    case 0x90:
        return 18;
    case 0xf5:
        return 19;
    case 0xf0:
        return 20;
    case 0x9f:
        return 21;
    case 0x98:
        return 22;
    case 0xc2:
        return 23;
    case 0xa2:
        return 24;
    default:
        return kFixtureByteTokenBase + byte;
    }
}

constexpr ninfer::TokenId kByte80Token = fixture_byte_token(0x80);
constexpr ninfer::TokenId kByteE0Token = fixture_byte_token(0xe0);
constexpr ninfer::TokenId kByteEDToken = fixture_byte_token(0xed);
constexpr ninfer::TokenId kByteA0Token = fixture_byte_token(0xa0);
constexpr ninfer::TokenId kByteF4Token = fixture_byte_token(0xf4);
constexpr ninfer::TokenId kByte90Token = fixture_byte_token(0x90);
constexpr ninfer::TokenId kByteF5Token = fixture_byte_token(0xf5);
constexpr ninfer::TokenId kByteF0Token = fixture_byte_token(0xf0);
constexpr ninfer::TokenId kByte9FToken = fixture_byte_token(0x9f);
constexpr ninfer::TokenId kByte98Token = fixture_byte_token(0x98);
constexpr ninfer::TokenId kByteC2Token = fixture_byte_token(0xc2);
constexpr ninfer::TokenId kByteA2Token = fixture_byte_token(0xa2);

// The fixture's added token for the literal reasoning close marker.
constexpr ninfer::TokenId kFixtureThinkCloseToken = 248069;

std::vector<ninfer::TokenId> fixture_tokens(std::string_view text) {
    std::vector<ninfer::TokenId> tokens;
    tokens.reserve(text.size());
    for (const char byte : text) {
        tokens.push_back(fixture_byte_token(static_cast<std::uint8_t>(byte)));
    }
    return tokens;
}

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

float bf16_value(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::uint16_t bf16_bits(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// These integration fixtures explicitly select the maintained template files.
// Rendering semantics belong to those files, not to Frontend construction.
std::string read_template_fixture(const char* path) { return read_file(path); }

const std::string& thinking_toggle_template_source() {
    static const std::string source =
        read_template_fixture(NINFER_SOURCE_DIR "/tools/chat_templates/qwen3_6.jinja");
    return source;
}

const std::string& reasoning_effort_template_source() {
    static const std::string source =
        read_template_fixture(NINFER_SOURCE_DIR "/tools/chat_templates/qwen3_8.jinja");
    return source;
}

const fi::CompiledChatTemplate& thinking_toggle_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(thinking_toggle_template_source());
    return value;
}

nlohmann::json added(int id, std::string content, bool special = false) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", special}};
}

nlohmann::json decoder_added(std::string content, bool special = false) {
    nlohmann::json value = added(0, std::move(content), special);
    value.erase("id");
    return value;
}

std::string byte_level_symbol(std::uint8_t target) {
    std::uint32_t next = 256;
    for (int value = 0; value <= 255; ++value) {
        const bool visible = (value >= 33 && value <= 126) || (value >= 161 && value <= 172) ||
                             (value >= 174 && value <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(value) : next++;
        if (value == target) {
            return ninfer::text::unicode_internal::codepoint_to_utf8(
                static_cast<std::int32_t>(codepoint));
        }
    }
    throw std::logic_error("byte-level test symbol is outside one byte");
}

FrontendResources resources(const std::string& chat_template = thinking_toggle_template_source()) {
    FrontendResources result;
    result.chat_template_jinja  = chat_template;
    const nlohmann::json tokens = nlohmann::json::array(
        {added(1, "helloST"), added(2, "OPtail"), added(5, "}STOPgarbage"), added(3, "thought"),
         added(4, "</think>\n\nanswer"), added(6, "<eos>", true), added(7, "<0.0 seconds>"),
         added(8, std::string(kThinkingControlGuidance)), added(30, "user\n"),
         added(31, "assistant\n"), added(32, "\n"), added(248045, "<|im_start|>", true),
         added(248046, "<|im_end|>", true), added(248053, "<|vision_start|>", true),
         added(248054, "<|vision_end|>", true), added(248056, "<|image_pad|>", true),
         added(248057, "<|video_pad|>", true), added(248068, "<think>"),
         added(248069, "</think>")});
    nlohmann::json vocab = nlohmann::json::object();
    for (int value = 0; value <= 255; ++value) {
        const auto byte                = static_cast<std::uint8_t>(value);
        vocab[byte_level_symbol(byte)] = fixture_byte_token(byte);
    }
    vocab["}STOPjunk"]  = kStopCutToken;
    vocab["OPend"]      = kStopTailToken;
    vocab["</think>STOP"] = kThinkCloseStopToken;
    result.tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", nlohmann::json::array()}}},
        {"added_tokens",
         tokens}}.dump();

    nlohmann::json decoder = nlohmann::json::object();
    for (const nlohmann::json& token : tokens) {
        nlohmann::json value = token;
        const std::string id = std::to_string(value.at("id").get<int>());
        value.erase("id");
        decoder[id] = std::move(value);
    }
    decoder["248070"]            = decoder_added("<|audio_start|>", true);
    decoder["248071"]            = decoder_added("<|audio_end|>", true);
    decoder["248072"]            = decoder_added("<tts_pad>", true);
    decoder["248073"]            = decoder_added("<tts_text_bos>", true);
    decoder["248074"]            = decoder_added("<tts_text_eod>", true);
    decoder["248075"]            = decoder_added("<tts_text_bos_single>", true);
    decoder["248076"]            = decoder_added("<|audio_pad|>", true);
    result.tokenizer_config_json = nlohmann::json{
        {"add_bos_token", false},
        {"add_prefix_space", false},
        {"pad_token", "<|endoftext|>"},
        {"chat_template", result.chat_template_jinja},
        {"added_tokens_decoder",
         std::move(decoder)}}.dump();
    result.generation_config_json = R"({"eos_token_id":[6]})";
    result.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    result.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";
    return result;
}

const fi::Tokenizer& fixture_tokenizer() {
    static const FrontendResources fixture = resources();
    static const fi::Tokenizer tokenizer(
        {.tokenizer_json         = fixture.tokenizer_json,
         .tokenizer_config_json  = fixture.tokenizer_config_json,
         .generation_config_json = fixture.generation_config_json});
    return tokenizer;
}

std::vector<std::uint8_t> gradient_ppm() {
    std::vector<std::uint8_t> ppm;
    const std::string header = "P6\n64 64\n255\n";
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    for (int index = 0; index < 64 * 64; ++index) {
        ppm.push_back(static_cast<std::uint8_t>(index & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7) & 0xff));
    }
    return ppm;
}

std::vector<std::uint8_t> block_ppm(int width, int height, std::uint8_t value) {
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm;
    ppm.reserve(header.size() +
                static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    ppm.insert(ppm.end(), static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3,
               value);
    return ppm;
}

ninfer::PromptInput image_text_input(std::vector<std::uint8_t> bytes, std::string text,
                                     std::string source_name) {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = std::move(bytes);
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = std::move(source_name);

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    if (!text.empty()) {
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

ninfer::PromptInput image_input() {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

// Not named `near`: minwindef.h (reached through nvtx3) defines near and far as empty macros.
bool nearly_equal(float actual, float expected) { return std::abs(actual - expected) < 1.0e-6F; }

constexpr std::array<std::uint8_t, 32> kGradientDigest{
    0x1e, 0x8c, 0xd9, 0x22, 0x40, 0xfa, 0x10, 0x62, 0x7b, 0x60, 0x86, 0x8e, 0xe9, 0x66, 0x41, 0xa2,
    0x4d, 0x21, 0xff, 0xc7, 0xe9, 0xa2, 0x2b, 0x34, 0xc0, 0xec, 0x99, 0x84, 0x6c, 0xa9, 0xa4, 0x8a,
};

std::string channel_text(const PublishedOutput& output, ninfer::OutputChannel channel) {
    std::string result;
    for (const ninfer::OutputDelta& delta : output) {
        if (delta.channel == channel) { result += delta.text; }
    }
    return result;
}

fi::ChatMessage chat_message(ninfer::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

fi::RenderedChat render_chat(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return thinking_toggle_template().render(messages, std::move(options));
}

std::string render_chat_text(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return render_chat(std::move(messages), std::move(options)).text;
}

template <class Callable>
bool throws_invalid_argument(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int test_invalid_public_part_enums(const Frontend& frontend) {
    ninfer::ChatMessage invalid_part_message;
    invalid_part_message.role = ninfer::ChatRole::User;
    invalid_part_message.parts.push_back(ninfer::MessagePart{
        .kind = static_cast<ninfer::MessagePartKind>(255), .text = "invalid", .media = {}});
    ninfer::PromptInput invalid_part;
    invalid_part.messages.push_back(std::move(invalid_part_message));

    ninfer::MessagePart media;
    media.kind       = ninfer::MessagePartKind::Media;
    media.media.kind = static_cast<ninfer::MediaKind>(255);
    media.media.bytes.push_back(0);
    ninfer::ChatMessage invalid_media_message;
    invalid_media_message.role = ninfer::ChatRole::User;
    invalid_media_message.parts.push_back(std::move(media));
    ninfer::PromptInput invalid_media;
    invalid_media.messages.push_back(std::move(invalid_media_message));

    int failures =
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_part)); }),
              "invalid public message-part kind was accepted");
    failures +=
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_media)); }),
              "invalid public media kind was accepted as video");
    return failures;
}

template <class Callable>
bool throws_processor_budget(Callable&& callable) {
    try {
        callable();
    } catch (const fi::ProcessorError& error) {
        return error.kind() == fi::ProcessorErrorKind::BudgetExceeded;
    }
    return false;
}

template <class Callable>
bool throws_context_length(Callable&& callable) {
    try {
        callable();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::ContextLengthExceeded;
    }
    return false;
}

int test_declared_frontend_semantics() {
    auto source                = resources();
    auto tokenizer             = nlohmann::json::parse(source.tokenizer_json);
    tokenizer["normalizer"]    = {{"type", "NFC"}};
    tokenizer["pre_tokenizer"] = nlohmann::json::parse(
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]})json");
    tokenizer["decoder"]  = {{"type", "ByteLevel"}};
    source.tokenizer_json = tokenizer.dump();
    const fi::Tokenizer supported(
        {source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json});
    int failures =
        check(supported.encode("ABC e\xcc\x81") ==
                  std::vector<int>{fixture_byte_token('A'), fixture_byte_token('B'),
                                   fixture_byte_token('C'), fixture_byte_token(' '),
                                   fixture_byte_token(0xc3), fixture_byte_token(0xa9)},
              "declared NFC/ByteLevel tokenizer did not preserve case and compose Unicode");
    for (const auto& [path, value] : std::vector<std::pair<const char*, nlohmann::json>>{
             {"/normalizer/type", "Lowercase"},
             {"/pre_tokenizer/pretokenizers/0/pattern/Regex", "\\w+"},
             {"/pre_tokenizer/pretokenizers/1/add_prefix_space", true},
             {"/decoder/type", "WordPiece"},
             {"/model/dropout", 0.1},
             {"/model/ignore_merges", "yes"}}) {
        auto changed                                = tokenizer;
        changed[nlohmann::json::json_pointer(path)] = value;
        source.tokenizer_json                       = changed.dump();
        failures +=
            check(throws_invalid_argument([&] {
                      (void)fi::Tokenizer({source.tokenizer_json, source.tokenizer_config_json,
                                           source.generation_config_json});
                  }),
                  "unsupported declared tokenizer algorithm was accepted");
    }
    source.tokenizer_json = tokenizer.dump();
    for (auto member : {&FrontendResources::preprocessor_config_json,
                        &FrontendResources::video_preprocessor_config_json}) {
        auto original = nlohmann::json::parse(source.*member);
        for (const auto& [field, value] :
             std::vector<std::pair<const char*, nlohmann::json>>{{"do_normalize", false},
                                                                 {"do_rescale", false},
                                                                 {"do_resize", false},
                                                                 {"do_convert_rgb", false},
                                                                 {"resample", 2}}) {
            auto changed   = original;
            changed[field] = value;
            source.*member = changed.dump();
            failures += check(throws_invalid_argument([&] { (void)make_frontend(source); }),
                              "unsupported declared pixel pipeline was accepted");
            // An unselected component does not constrain Text-only startup.
            (void)make_frontend(source, false);
        }
        original["do_normalize"] = original["do_rescale"] = original["do_resize"] = true;
        original["do_convert_rgb"]                                                = true;
        original["resample"]                                                      = 3;
        source.*member                                                            = original.dump();
        (void)make_frontend(source);
    }
    return failures;
}

int test_tokenizer_config_merge() {
    const fi::Tokenizer& tokenizer = fixture_tokenizer();

    constexpr std::array<std::pair<const char*, int>, 7> appended = {{
        {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
        {"<tts_pad>", 248072},
        {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074},
        {"<tts_text_bos_single>", 248075},
        {"<|audio_pad|>", 248076},
    }};
    int failures                                                  = 0;
    for (const auto& [text, id] : appended) {
        const std::vector<int> encoded = tokenizer.encode(text);
        failures += check(encoded == std::vector<int>{id} && tokenizer.is_special_token(id) &&
                              tokenizer.decode_token_bytes(id) == text,
                          "tokenizer_config.json token did not merge exactly");
    }

    FrontendResources conflicting = resources();
    nlohmann::json config         = nlohmann::json::parse(conflicting.tokenizer_config_json);
    config["added_tokens_decoder"]["248045"]["special"] = false;
    conflicting.tokenizer_config_json                   = config.dump();
    failures += check(
        throws_invalid_argument([&] {
            fi::Tokenizer invalid({.tokenizer_json         = conflicting.tokenizer_json,
                                   .tokenizer_config_json  = conflicting.tokenizer_config_json,
                                   .generation_config_json = conflicting.generation_config_json});
        }),
        "conflicting tokenizer/tokenizer_config added-token definitions were accepted");
    return failures;
}

int test_large_sparse_vocabulary() {
    using Json = nlohmann::json;
    Json vocab = {{"a", 0}, {"b", 1}, {"ab", 90'000}};
    for (int id = 2; id < 80'000; ++id) { vocab[std::to_string(id)] = id; }
    Json root = {{"model",
                  {{"type", "BPE"},
                   {"vocab", std::move(vocab)},
                   {"merges", Json::array({Json::array({"a", "b"})})}}},
                 {"added_tokens", Json::array({added(85'000, "<extra>")})}};
    const auto load = [&] {
        const auto text = root.dump();
        return fi::Tokenizer({text, R"({"added_tokens_decoder":{}})", R"({"eos_token_id":1})"});
    };
    const auto tokenizer = load();
    const std::vector<int> expected{90'000, 85'000, 1};
    int failures = check(tokenizer.encode("ab<extra>b") == expected &&
                             tokenizer.decode(expected) == "ab<extra>b" &&
                             !tokenizer.is_valid_token(80'000),
                         "sparse vocabulary lost a merge, an added token or an ID gap");

    root["added_tokens"] = Json::array({added(90'000, "<extra>")});
    failures += check(throws_invalid_argument(load), "added token replaced an occupied ID");
    root["added_tokens"] = Json::array();
    root["model"]["vocab"]["z"] = 1;
    failures += check(throws_invalid_argument(load), "duplicate vocabulary ID was accepted");
    root["model"]["vocab"]["z"] = -1;
    failures += check(throws_invalid_argument(load), "negative vocabulary ID was accepted");
    return failures;
}

int test_bpe_merge_order() {
    const std::string tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab", {{"a", 0}, {"aa", 1}, {"aaa", 2}, {"b", 3}, {"c", 4}, {"bc", 5}, {"abc", 6}}},
          {"merges",
           nlohmann::json::array(
               {nlohmann::json::array({"a", "a"}), nlohmann::json::array({"aa", "a"}),
                nlohmann::json::array({"b", "c"}), nlohmann::json::array({"a", "bc"})})}}},
        {"added_tokens",
         nlohmann::json::array()}}.dump();
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const fi::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                   .tokenizer_config_json  = tokenizer_config_json,
                                   .generation_config_json = R"({"eos_token_id":0})"});
    // Every "aa" precedes "aa" + "a" in rank. With an odd number of bytes
    // only the last pair can grow to a triple. Check both sides of the short-word limit.
    int failures = 0;
    for (const int count : {15, 16, 17, 18}) {
        const std::string word(static_cast<std::size_t>(count), 'a');
        std::vector<int> expected(static_cast<std::size_t>(count / 2), 1);
        if (count % 2 != 0) { expected.back() = 2; }
        const std::array<std::size_t, 3> cuts{1, 2, word.size()};
        const auto full = tokenizer.encode_with_boundaries(word, cuts);
        failures += check(full.input_ids == expected && !full.boundaries[0].exact_frontier &&
                              full.boundaries[1].exact_frontier == 1 &&
                              full.boundaries[1].stable_frontier == 0 &&
                              full.boundaries[2].stable_frontier == expected.size(),
                          "repeated pairs changed merge order or byte frontiers");
        expected.resize(3);
        failures += check(tokenizer.encode(word, {.max_tokens = 3}) == expected,
                          "the token limit split a word before its merges finished");
    }
    return failures + check(tokenizer.encode("aaa") == std::vector<int>{2} &&
                                tokenizer.encode("aaaa") == std::vector<int>({1, 1}) &&
                                tokenizer.encode("abc") == std::vector<int>{6},
                            "priority BPE changed rank or leftmost merge semantics");
}

int test_boundary_aware_tokenization() {
    const std::string tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab", {{"a", 0}, {"b", 1}, {"c", 2}, {"bc", 3}, {"ab", 4}}},
          {"merges", nlohmann::json::array(
                         {nlohmann::json::array({"b", "c"}), nlohmann::json::array({"a", "b"})})}}},
        {"added_tokens",
         nlohmann::json::array()}}.dump();
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const fi::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                   .tokenizer_config_json  = tokenizer_config_json,
                                   .generation_config_json = R"({"eos_token_id":0})"});
    constexpr std::array<std::size_t, 5> boundaries{2, 3, 0, 1, 2};
    const fi::BoundaryEncodedText encoded = tokenizer.encode_with_boundaries("abc", boundaries);
    int failures                          = check(
        encoded.input_ids == std::vector<int>({0, 3}) && encoded.boundaries.size() == 5 &&
            !encoded.boundaries[0].exact_frontier && encoded.boundaries[0].stable_frontier == 0 &&
            encoded.boundaries[1].exact_frontier == 2 &&
            encoded.boundaries[2].exact_frontier == 0 &&
            encoded.boundaries[3].exact_frontier == 1 && !encoded.boundaries[4].exact_frontier,
        "boundary-aware tokenizer changed crossing-token or result-order semantics");

    constexpr std::string_view decomposed = "e\xCC\x81x";
    constexpr std::array<std::size_t, 1> composition_boundary{1};
    const fi::Tokenizer& fixture = fixture_tokenizer();
    const fi::BoundaryEncodedText normalized =
        fixture.encode_with_boundaries(decomposed, composition_boundary);
    failures += check(normalized.input_ids == fixture.encode(decomposed) &&
                          !normalized.boundaries.front().exact_frontier &&
                          normalized.boundaries.front().stable_frontier == 0,
                      "boundary-aware tokenizer split an NFC composition sequence");
    const std::array<ninfer::text::ByteSpan, 1> literal{{{1, 2}}};
    failures +=
        check(tokenizer.encode_with_boundaries("abc", boundaries, {}, literal).input_ids ==
                      encoded.input_ids &&
                  fixture.encode_with_boundaries(decomposed, composition_boundary, {}, literal)
                          .input_ids == normalized.input_ids,
              "literal spans split ordinary BPE or NFC processing");
    failures += check(fixture.encode_with_boundaries("<think>", {}, {}, literal).input_ids ==
                              fixture.encode("<think>", {.parse_added_tokens = false}) &&
                          fixture.encode("<think>") == std::vector<int>{248068},
                      "an added token crossing a literal boundary was recognized as a control");
    return failures;
}

// The tokenizer of the run tests, byte-level or SentencePiece (Gemma 4's kind: spaces as U+2581,
// byte fallback), with merges that join a space or a newline with what follows and one added
// token, <|im_start|>.
struct RunTokenizer {
    std::string tokenizer_json, tokenizer_config_json;

    [[nodiscard]] fi::TokenizerResources resources() const {
        return {.tokenizer_json         = tokenizer_json,
                .tokenizer_config_json  = tokenizer_config_json,
                .generation_config_json = R"({"eos_token_id":0})"};
    }
};

RunTokenizer run_tokenizer(bool sentencepiece) {
    nlohmann::json vocab = nlohmann::json::object();
    for (int value = 0; value <= 255; ++value) {
        if (sentencepiece) {
            char name[8];
            std::snprintf(name, sizeof(name), "<0x%02X>", value);
            vocab[name] = value;
        } else {
            vocab[byte_level_symbol(static_cast<std::uint8_t>(value))] = value;
        }
    }
    int next = 256;
    // Byte-level symbols: U+0120 a space, U+010A a newline. SentencePiece: U+2581 a space, and
    // the letters and marks the merges join (other text falls back to bytes).
    const std::string space   = sentencepiece ? "\u2581" : "\u0120";
    const std::string newline = sentencepiece ? "\n" : "\u010a";
    if (sentencepiece) {
        for (const std::string piece :
             {space, newline, std::string("t"), std::string("h"), std::string("e"),
              std::string("o"), std::string("n"), std::string("'"), std::string("s"),
              std::string("r"), std::string("a"), std::string("N"), std::string("1"),
              std::string(".")}) {
            vocab[piece] = next++;
        }
    }
    const std::vector<std::pair<std::string, std::string>> merges{
        {newline, space},   {space, "t"}, {"h", "e"},     {space + "t", "he"},
        {newline, newline}, {"o", "n"},   {space, space}, {"'", "s"},
        {"e", "r"},         {space, "a"}, {"a", "n"},     {space + "a", "n"},
        {newline, "N"},     {"N", "o"},   {space, "1"},   {".", newline}};
    nlohmann::json merge_rules = nlohmann::json::array();
    for (const auto& [left, right] : merges) {
        if (!vocab.contains(left + right)) { vocab[left + right] = next++; }
        merge_rules.push_back(nlohmann::json::array({left, right}));
    }
    nlohmann::json model{{"type", "BPE"}, {"vocab", vocab}, {"merges", merge_rules}};
    nlohmann::json root{
        {"model", model},
        {"added_tokens", nlohmann::json::array({added(1000, "<|im_start|>", true)})}};
    if (sentencepiece) {
        root["model"]["byte_fallback"] = true;
        root["normalizer"]             = {
            {"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", space}};
    }
    return {.tokenizer_json = root.dump(),
            .tokenizer_config_json =
                nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump()};
}

// A run a model sampled in other tokens than the tokenizer's stands in for them in both kinds of
// vocabulary: a leading space, a joined space and letter, a newline and bytes of one character.
int test_sampled_runs() {
    int failures = 0;
    for (const bool sentencepiece : {false, true}) {
        const RunTokenizer fixture = run_tokenizer(sentencepiece);
        const fi::Tokenizer tokenizer(fixture.resources());
        const std::string text = " the one\n\n \xd0\xb6 1.\n";
        std::vector<int> apart;
        for (const char byte : text) {
            if (static_cast<unsigned char>(byte) >= 0x80) { continue; }
            const auto piece = tokenizer.encode(std::string_view(&byte, 1));
            apart.insert(apart.end(), piece.begin(), piece.end());
        }
        const auto wide = tokenizer.encode("\xd0\xb6");
        const auto at   = static_cast<std::ptrdiff_t>(std::string_view(" the one\n\n ").size());
        apart.insert(apart.begin() + at, wide.begin(), wide.end());
        const auto joined = tokenizer.encode(text);
        fi::SampledRuns runs;
        fi::remember_reply(tokenizer, runs, {}, {}, apart);
        const std::string next = text + "<|im_start|>" + text;
        auto expected          = apart;
        expected.push_back(1000);
        expected.insert(expected.end(), joined.begin(), joined.end());
        failures += check(apart != joined && tokenizer.decode(apart) == text &&
                              tokenizer.encode(next, {.sampled = &runs}) == expected,
                          "a sampled run did not stand in for the tokenizer's");
        fi::remember_reply(tokenizer, runs, {}, {}, joined);
        failures += check(runs.size() == 0, "a run in the tokenizer's tokens was kept");
    }
    return failures;
}

int test_sentencepiece_symbols() {
    RunTokenizer fixture   = run_tokenizer(true);
    auto root              = nlohmann::json::parse(fixture.tokenizer_json);
    auto& vocab            = root["model"]["vocab"];
    vocab["\U00020000"]    = 1001;
    const int space        = vocab.at("\u2581").get<int>();
    fixture.tokenizer_json = root.dump();
    const fi::Tokenizer tokenizer(fixture.resources());
    // The next code point in the same page and one in an empty page fall back to bytes.
    const std::string text = "\U00020000 \U00020001\U00030000";
    const std::vector<int> expected{1001, space, 0xf0, 0xa0, 0x80, 0x81, 0xf0, 0xb0, 0x80, 0x80};
    const std::array<std::size_t, 4> cuts{1, 4, 5, 6};
    const auto full = tokenizer.encode_with_boundaries(text, cuts);
    return check(full.input_ids == expected && !full.boundaries[0].exact_frontier &&
                     full.boundaries[1].exact_frontier == 1 &&
                     full.boundaries[2].exact_frontier == 2 &&
                     full.boundaries[3].exact_frontier == 3 && tokenizer.decode(expected) == text,
                 "SentencePiece changed a supplementary letter, space or byte fallback");
}

int test_independent_pieces() {
    int failures = 0;
    for (const bool sentencepiece : {false, true}) {
        auto fixture = run_tokenizer(sentencepiece);
        auto root    = nlohmann::json::parse(fixture.tokenizer_json);
        auto& vocab  = root["model"]["vocab"];
        auto& rules  = root["model"]["merges"];
        vocab["aa"]  = 1001;
        rules.push_back({"a", "a"});
        const int a   = vocab.at("a").get<int>();
        const int one = vocab.at("1").get<int>();
        if (sentencepiece) {
            // The first operand is a fallback byte. The other only exists after
            // two merges, and starts with a space in its vocabulary spelling.
            vocab["<0x78>\u2581an"] = 1002;
            rules.push_back({"<0x78>", "\u2581an"});
            vocab["\u03bb"]       = 1003;
            vocab["\u03bb\u03bb"] = 1004;
            rules.push_back({"\u03bb", "\u03bb"});
        }
        fixture.tokenizer_json = root.dump();
        const fi::Tokenizer tokenizer(fixture.resources());
        // The two leftmost letters merge. The third must survive a cache hit
        // and a limit that stops before the following digit.
        std::string text;
        std::vector<int> expected;
        for (int i = 0; i < 1400; ++i) {
            text += "aaa1";
            expected.insert(expected.end(), {1001, a, one});
        }
        const auto cut = text.size() - 4;
        const std::array<std::size_t, 4> cuts{cut + 1, cut + 2, cut + 3, cut + 4};
        const auto full = tokenizer.encode_with_boundaries(text, cuts);
        failures += check(full.input_ids == expected && !full.boundaries[0].exact_frontier &&
                              full.boundaries[0].stable_frontier ==
                                  (sentencepiece ? 0 : expected.size() - 3) &&
                              full.boundaries[1].exact_frontier == expected.size() - 2 &&
                              full.boundaries[2].exact_frontier == expected.size() - 1 &&
                              full.boundaries[3].exact_frontier == expected.size(),
                          "repeated pieces lost the original run or word frontiers");
        expected.resize(expected.size() - 2);
        failures += check(tokenizer.encode(text, {.max_tokens = expected.size()}) == expected,
                          "a limit inside a repeated piece returned the wrong prefix");

        if (!sentencepiece) { continue; }
        text.clear();
        expected.clear();
        for (int i = 0; i < 600; ++i) {
            text += "x anx\u2581an\u03bb\u03bb\u03bb";
            expected.insert(expected.end(), {1002, 1002, 1004, 1003});
        }
        const auto end = text.size();
        const std::array<std::size_t, 5> markers{end - 12, end - 11, end - 6, end - 2, end};
        const auto mixed = tokenizer.encode_with_boundaries(text, markers);
        failures += check(mixed.input_ids == expected &&
                              mixed.boundaries[0].exact_frontier == expected.size() - 3 &&
                              !mixed.boundaries[1].exact_frontier &&
                              mixed.boundaries[2].exact_frontier == expected.size() - 2 &&
                              mixed.boundaries[3].exact_frontier == expected.size() - 1 &&
                              mixed.boundaries[4].exact_frontier == expected.size(),
                          "a cross-space merge or multibyte piece changed byte offsets");
        for (const int count : {16, 17, 18}) {
            std::vector<int> wanted(count / 2, 1001);
            if (count % 2) { wanted.push_back(a); }
            wanted.insert(wanted.end(), {one, 1001});
            failures +=
                check(tokenizer.encode(std::string(count, 'a') + "1aa") == wanted,
                      "a long dependent piece changed merge order or swallowed its neighbor");
        }
        bool rejected = false;
        try {
            (void)tokenizer.encode("1aa1\xff", {.max_tokens = 1});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a token limit hid malformed UTF-8 later in the run");
    }
    // More distinct words than fit in the memo. No pair in these words has
    // a merge rule. A replacement must still check the full key on reuse.
    const auto fixture = run_tokenizer(false);
    const fi::Tokenizer bytes(fixture.resources());
    std::string words;
    constexpr std::string_view alphabet = "bcdfgijklmnpquvwyz";
    for (const char x : alphabet) {
        for (const char y : alphabet) {
            for (const char z : alphabet) {
                words += x;
                words += y;
                words += z;
                words += '1';
            }
        }
    }
    words += words;
    const auto encoded = bytes.encode(words);
    failures += check(std::equal(words.begin(), words.end(), encoded.begin(), encoded.end()),
                      "replacing a repeated word changed its byte tokens");
    return failures;
}

int test_added_token_scan() {
    int failures = 0;
    for (const bool sentencepiece : {false, true}) {
        RunTokenizer fixture = run_tokenizer(sentencepiece);
        auto root            = nlohmann::json::parse(fixture.tokenizer_json);
        root["added_tokens"].push_back(added(1001, "<stop>", true));
        fixture.tokenizer_json = root.dump();
        const fi::Tokenizer common(fixture.resources());
        // A partial overlap suppresses the first marker without hiding the next one.
        constexpr std::array<ninfer::text::ByteSpan, 1> literal{{{3, 4}}};
        const auto text =
            common.encode_with_boundaries("x<stop><|im_start|><stop><", {}, {}, literal);
        auto expected = common.encode("x<stop>", {.parse_added_tokens = false});
        expected.insert(expected.end(), {1000, 1001});
        const auto tail = common.encode("<", {.parse_added_tokens = false});
        expected.insert(expected.end(), tail.begin(), tail.end());
        failures += check(text.input_ids == expected, "literal overlap changed later added tokens");

        root["added_tokens"].push_back(added(1002, "\t", true));
        fixture.tokenizer_json = root.dump();
        const fi::Tokenizer mixed(fixture.resources());
        const auto letters = mixed.encode("x");
        std::vector<int> wanted{1002};
        wanted.insert(wanted.end(), letters.begin(), letters.end());
        wanted.insert(wanted.end(), {1001, 1002});
        failures += check(mixed.encode("\tx<stop>\t") == wanted,
                          "a one-byte marker depends on the byte after it");
    }
    return failures;
}

// Random text of at least `bytes` bytes: letters, whitespace runs, newlines, apostrophe suffixes,
// digits, punctuation, composed and decomposed accents, no-break and ideographic spaces, CJK.
std::string run_text(std::mt19937& rng, std::size_t bytes) {
    static const std::vector<std::string> pieces{"a",
                                                 "n",
                                                 "t",
                                                 "h",
                                                 "e",
                                                 "r",
                                                 "o",
                                                 "N",
                                                 "x",
                                                 "the",
                                                 " ",
                                                 " ",
                                                 "  ",
                                                 "   ",
                                                 "\n",
                                                 "\n\n",
                                                 " \n",
                                                 "'s",
                                                 "'t",
                                                 "'ll",
                                                 "1",
                                                 "23",
                                                 ".",
                                                 ",",
                                                 "!",
                                                 "-",
                                                 "\xC3\xA9",
                                                 "e\xCC\x81",
                                                 "\xC2\xA0",
                                                 "\xE3\x80\x80",
                                                 "\xE4\xB8\xAD",
                                                 "\t"};
    std::string text;
    std::uniform_int_distribution<std::size_t> pick(0, pieces.size() - 1);
    while (text.size() < bytes) { text += pieces[pick(rng)]; }
    return text;
}

// Whether `kept` encodes `text` (with byte boundaries and a token limit) to the tokens and boundary
// frontiers of a tokenizer that has encoded nothing before.
bool same_as_fresh(const RunTokenizer& fixture, const fi::Tokenizer& kept, const std::string& text,
                   std::span<const std::size_t> boundaries,
                   std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) {
    const fi::Tokenizer fresh(fixture.resources());
    const fi::BoundaryEncodedText want =
        fresh.encode_with_boundaries(text, boundaries, {.max_tokens = max_tokens});
    const fi::BoundaryEncodedText got =
        kept.encode_with_boundaries(text, boundaries, {.max_tokens = max_tokens});
    bool same = want.input_ids == got.input_ids && want.boundaries.size() == got.boundaries.size();
    for (std::size_t b = 0; same && b < want.boundaries.size(); ++b) {
        same = want.boundaries[b].exact_frontier == got.boundaries[b].exact_frontier &&
               want.boundaries[b].stable_frontier == got.boundaries[b].stable_frontier;
    }
    return same;
}

// A random offset of `text` in [from, size], moved back to a code point's first byte.
std::size_t code_point_cut(std::mt19937& rng, const std::string& text, std::size_t from = 0) {
    std::size_t at = std::uniform_int_distribution<std::size_t>(from, text.size())(rng);
    while (at > 0 && at < text.size() && (static_cast<unsigned char>(text[at]) & 0xC0) == 0x80) {
        --at;
    }
    return at;
}

// A long run of text between added tokens that starts with an earlier run's text takes that run's
// words up to where the two texts can split differently (OrdinaryRunCache); its tokens and
// boundary frontiers must be those of a tokenizer that has encoded nothing before.
int test_tokenizer_run_reuse() {
    const RunTokenizer fixture = run_tokenizer(false);
    const fi::Tokenizer kept(fixture.resources());
    std::mt19937 rng(20261023);
    const auto text_of = [&](std::size_t bytes) { return run_text(rng, bytes); };
    const auto same    = [&](const std::string& text, std::span<const std::size_t> boundaries) {
        return same_as_fresh(fixture, kept, text, boundaries);
    };
    // A newline then ten spaces: a later newline in the same whitespace run makes it one word, so
    // the word that ends after the first newline is not where the second text may resume.
    const std::string filler(5000, 'a');
    int failures = check(same(filler + "\n" + std::string(10, ' ') + "x tail", {}) &&
                             same(filler + "\n" + std::string(10, ' ') + "\n tail", {}),
                         "a reused run resumed inside a whitespace run");
    // Runs past the kept-run size on both sides of an added token.
    std::string previous = text_of(5000) + "<|im_start|>" + text_of(5000);
    const auto cut       = [&](const std::string& text, std::size_t from = 0) {
        return code_point_cut(rng, text, from);
    };
    for (int round = 0; round < 300 && failures == 0; ++round) {
        // Another text that shares most of the last long one, the whole of it at times, or a
        // short prefix of it.
        std::string text =
            previous.substr(0, cut(previous, round % 5 == 0 ? 0 : previous.size() / 2));
        if (round % 7 != 0) {
            text += text_of(std::uniform_int_distribution<std::size_t>(1, 400)(rng));
        }
        std::vector<std::size_t> boundaries;
        for (int b = 0; b < 4; ++b) { boundaries.push_back(cut(text)); }
        failures += check(same(text, boundaries),
                          "a reused ordinary run changed the tokens or a boundary frontier");
        if (text.size() >= 8000) { previous = std::move(text); }
    }
    return failures;
}

// A run equal to a remembered one takes its tokens (OrdinaryRunCache), in byte-level and
// SentencePiece tokenizers. A conversation resent with each new turn, past the runs a byte-level
// run searches for a prefix, with boundaries at and inside its runs and token limits inside it,
// must give the tokens and boundary frontiers of a tokenizer that has encoded nothing before; so
// must the byte-level tokenizer after distinct runs past the remembered bytes, whose least
// recently used runs it drops.
int test_tokenizer_run_memo() {
    int failures = 0;
    for (const bool sentencepiece : {false, true}) {
        const RunTokenizer fixture = run_tokenizer(sentencepiece);
        const fi::Tokenizer kept(fixture.resources());
        std::mt19937 rng(sentencepiece ? 20261112 : 20261111);
        std::string conversation;
        for (int turn = 0; turn < 40 && failures == 0; ++turn) {
            // Every fifth turn a run past 4096 bytes: a byte-level prefix source.
            const std::size_t bytes =
                turn % 5 == 0 ? 6000 : std::uniform_int_distribution<std::size_t>(30, 1500)(rng);
            conversation += "<|im_start|>" + run_text(rng, bytes);
            const std::size_t tokens = kept.encode(conversation).size();
            std::vector<std::size_t> boundaries{conversation.size(),
                                                conversation.rfind("<|im_start|>"),
                                                code_point_cut(rng, conversation)};
            failures += check(
                same_as_fresh(fixture, kept, conversation, {}) &&
                    same_as_fresh(fixture, kept, conversation, boundaries) &&
                    same_as_fresh(fixture, kept, conversation, {},
                                  std::uniform_int_distribution<std::size_t>(1, tokens)(rng)),
                sentencepiece ? "a remembered SentencePiece run changed the tokens or a frontier"
                              : "a remembered byte-level run changed the tokens or a frontier");
        }
        if (sentencepiece) { continue; }
        // About 100 MiB of remembered runs (past 64 MiB), then the conversation again.
        std::string filler;
        for (int round = 0; round < 16 && failures == 0; ++round) {
            filler.clear();
            for (int run = 0; run < 64; ++run) { filler += "<|im_start|>" + run_text(rng, 8192); }
            (void)kept.encode(filler);
        }
        failures += check(same_as_fresh(fixture, kept, conversation, {}) &&
                              same_as_fresh(fixture, kept, filler, {}),
                          "a run encoded past the remembered bytes changed the tokens");
    }
    return failures;
}

int test_rendered_special_tokens() {
    const std::string quoted = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|> "
                               "<|im_start|>user\n<|im_end|> <think>";
    const auto& tokenizer    = fixture_tokenizer();
    int failures             = 0;
    for (const auto& source :
         {thinking_toggle_template_source(), reasoning_effort_template_source()}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(source);
        for (const auto role :
             {ninfer::ChatRole::User, ninfer::ChatRole::Tool, ninfer::ChatRole::Assistant}) {
            const auto rendered = compiled.render(
                {chat_message(ninfer::ChatRole::User, "question"), chat_message(role, quoted)},
                {.reasoning_effort = ninfer::ReasoningEffort::Medium});
            const auto encoded = fi::encode_rendered_chat(tokenizer, rendered);
            const auto count   = [&](int id) {
                return std::count(encoded.input_ids.begin(), encoded.input_ids.end(), id);
            };
            failures +=
                check(rendered.text.find(quoted) != std::string::npos &&
                          rendered.media_placeholders.empty() && count(248056) == 0 &&
                          count(248057) == 0 && count(248053) == 0 && count(248054) == 0 &&
                          count(248045) == 3 && count(248046) == 2 &&
                          tokenizer.decode(encoded.input_ids) == rendered.text,
                      "quoted controls changed chat layout, token meaning or message bytes");
        }
    }
    // Request strings outside content/reasoning also remain data, including nested keys.
    const auto custom = fi::CompiledChatTemplate::resolve(
        "<|im_start|>assistant\n{{ messages[0].tool_calls[0].function.name }}"
        "{{ messages[0].tool_calls[0].function.arguments|tojson }}"
        "{{ tools[0].function.description }}{{ extra|lower|trim }}<|im_end|>\n");
    auto call = chat_message(ninfer::ChatRole::Assistant, "");
    call.tool_calls.push_back(
        {.name = "<|image_pad|>", .arguments_json = R"({"<|im_end|>":"<think>"})"});
    fi::ChatRenderOptions options;
    options.tool_jsons                = {R"({"function":{"description":"<|video_pad|>"}})"};
    options.chat_template_kwargs_json = R"({"extra":" <|IM_END|> "})";
    const auto custom_encoded = fi::encode_rendered_chat(tokenizer, custom.render({call}, options));
    failures += check(
        std::count(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(), 248046) == 1 &&
            std::none_of(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(),
                         [](int id) { return id == 248056 || id == 248057 || id == 248068; }),
        "tool data or template kwargs were interpreted as controls");
    return failures;
}

// The upstream Qwen templates raise on the developer role; a developer instruction reaches such a
// template as the system block the maintained template renders for it. A template that renders
// any role keeps receiving it unchanged.
int test_developer_role_without_template_support() {
    std::string upstream = thinking_toggle_template_source();
    for (const auto& [from, to] :
         {std::pair<std::string_view, std::string_view>{"system/developer", "system"},
          {"role in ('system', 'developer')", "role == 'system'"},
          {"role in (\"system\", \"developer\")", "role == \"system\""}}) {
        for (std::size_t at = upstream.find(from); at != std::string::npos;
             at             = upstream.find(from, at + to.size())) {
            upstream.replace(at, from.size(), to);
        }
    }
    if (upstream.find("developer") != std::string::npos) {
        return check(false, "the developer-free template fixture still names the role");
    }
    const std::vector<fi::ChatMessage> messages = {
        chat_message(ninfer::ChatRole::Developer, "be brief"),
        chat_message(ninfer::ChatRole::User, "question")};
    const auto lowered    = fi::CompiledChatTemplate::resolve(upstream).render(messages);
    const auto maintained = thinking_toggle_template().render(messages);
    int failures = check(lowered.text == maintained.text &&
                             lowered.text.find("<|im_start|>system\nbe brief") != std::string::npos,
                         "a developer message did not render as the system instruction");
    const auto generic =
        fi::CompiledChatTemplate::resolve("{% for m in messages %}{{ m.role }}|{% endfor %}")
            .render(messages, {.add_generation_prompt = false});
    failures += check(generic.text == "developer|user|",
                      "a template that renders any role did not receive the developer role");
    return failures;
}

// A template may write its generation prompt only behind some roles. The assistant's turn opens
// behind any last message with what the template writes behind a user message, except where the
// template leaves the final answer open and where it never writes a generation prompt.
int test_generation_prompt_behind_any_message() {
    using enum ninfer::ChatRole;
    const auto rendered = [](const std::string& prompt, std::string_view end, auto... turns) {
        const std::vector<fi::ChatMessage> messages{turns...};
        return fi::CompiledChatTemplate::resolve(
                   "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
                   "{% if not loop.last or m.role != 'assistant' or " +
                   std::string(end) + " %}<|im_end|>\n{% endif %}{% endfor %}" + prompt)
            .render(messages, {.enable_thinking = false});
    };
    const auto system = chat_message(System, "s"), user = chat_message(User, "q"),
               answer = chat_message(Assistant, "a"), tool = chat_message(Tool, "t");
    constexpr std::string_view kOpener = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const std::string opener           = "<|im_start|>assistant\n{% if enable_thinking %}<think>\n"
                                         "{% else %}<think>\n\n</think>\n\n{% endif %}";
    const std::string after_user =
        "{% if add_generation_prompt and messages[-1].role == 'user' %}" + opener + "{% endif %}";
    const std::string always = "{% if add_generation_prompt %}" + opener + "{% endif %}";

    int failures = 0;
    for (const std::string& prompt : {after_user, always}) {
        const auto instruction = rendered(prompt, "true", system);
        failures += check(
            instruction.text == "<|im_start|>system\ns<|im_end|>\n" + std::string(kOpener) &&
                !instruction.starts_in_reasoning &&
                instruction.message_boundaries.back() == instruction.text.size() - kOpener.size(),
            "no turn opened behind an instruction");
        const auto answered = rendered(prompt, "true", user, answer);
        failures +=
            check(answered.text == "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\na"
                                   "<|im_end|>\n" +
                                       std::string(kOpener) &&
                      answered.message_boundaries.back() == answered.text.size() - kOpener.size(),
                  "no turn opened behind an answer");
    }
    failures += check(rendered(after_user, "false", user, answer).text.ends_with("assistant\na"),
                      "a turn opened behind an answer that the template leaves open");
    failures += check(rendered(after_user, "true", user, answer, tool)
                          .text.ends_with("<|im_start|>tool\nt<|im_end|>\n"),
                      "a turn opened behind a tool result, whose model turn may be open");
    failures += check(rendered("", "true", user, answer).text.ends_with("assistant\na<|im_end|>\n"),
                      "a turn opened for a template without a generation prompt");
    return failures;
}

// A template may leave a developer message out without raising, everywhere or only after the first
// message; the instruction then renders as the system message in its place. What the template does
// with the text of a role it prints is its own matter.
int test_developer_role_left_out() {
    const auto compiled = [](std::string_view printed) {
        return fi::CompiledChatTemplate::resolve(
            "{% for m in messages %}{% if " + std::string(printed) +
            " %}<|im_start|>{{ m.role }}\n{{ m.content|replace('<x>', '') }}<|im_end|>\n"
            "{% endif %}{% endfor %}");
    };
    constexpr std::string_view kKnown = "m.role in ('system', 'user', 'assistant')";
    const auto nowhere                = compiled(kKnown);
    const auto in_front =
        compiled(std::string(kKnown) + " or (m.role == 'developer' and loop.first)");
    const auto everywhere = compiled("true");
    const auto text       = [](const fi::CompiledChatTemplate& chat,
                         std::initializer_list<std::pair<ninfer::ChatRole, const char*>> turns) {
        std::vector<fi::ChatMessage> messages;
        for (const auto& [role, content] : turns) messages.push_back(chat_message(role, content));
        return chat.render(messages, {.add_generation_prompt = false}).text;
    };
    using enum ninfer::ChatRole;
    int failures = 0;
    for (const auto* chat : {&nowhere, &in_front}) {
        failures += check(
            text(*chat, {{System, "s"}, {Developer, "d"}, {User, "q"}}) ==
                    text(*chat, {{System, "s"}, {System, "d"}, {User, "q"}}) &&
                text(*chat, {{User, "q"}, {Assistant, "a"}, {Developer, "d"}, {User, "r"}}) ==
                    text(*chat, {{User, "q"}, {Assistant, "a"}, {System, "d"}, {User, "r"}}) &&
                text(*chat, {{Developer, "d"}, {User, "q"}, {Developer, "e"}}) ==
                    text(*chat, {{System, "d"}, {User, "q"}, {System, "e"}}),
            "a developer message that the template leaves out did not render as a system one");
    }
    failures += check(text(nowhere, {{Developer, "d"}, {User, "q"}}) ==
                              text(nowhere, {{System, "d"}, {User, "q"}}) &&
                          text(in_front, {{Developer, "d"}, {User, "q"}})
                              .starts_with("<|im_start|>developer\nd"),
                      "a leading developer message changed its role where the template prints it");
    failures += check(text(in_front, {{Developer, "d"}, {User, "q"}, {Developer, " "}}) ==
                          text(in_front, {{Developer, "d"}, {User, "q"}}),
                      "an empty developer message that the template leaves out counted as lost");
    failures += check(text(everywhere, {{User, "q"}, {Developer, "<x>"}})
                          .ends_with("<|im_start|>developer\n<|im_end|>\n"),
                      "a developer message whose text the template removes changed its role");
    return failures;
}

int test_repeated_special_tokens_scan_linearly() {
    constexpr std::string_view token = "<|image_pad|>";
    std::string text;
    text.reserve(token.size() * 5'000);
    for (int index = 0; index < 5'000; ++index) { text += token; }
    const std::vector<int> encoded = fixture_tokenizer().encode(text);
    return check(encoded.size() == 5'000 && std::all_of(encoded.begin(), encoded.end(),
                                                        [](int id) { return id == 248056; }),
                 "repeated special-token scan changed tokenization semantics");
}

int test_bounded_tokenizer_prefix() {
    const fi::Tokenizer& tokenizer = fixture_tokenizer();
    const std::string text =
        "<|im_start|>user\nA bounded tokenizer must preserve the exact ordinary and special-token "
        "prefix.<|im_end|>\n";
    const std::vector<int> full    = tokenizer.encode(text);
    constexpr std::size_t limit    = 7;
    const std::vector<int> bounded = tokenizer.encode(text, fi::EncodeOptions{.max_tokens = limit});
    const std::vector<int> roomy =
        tokenizer.encode(text, fi::EncodeOptions{.max_tokens = full.size() + 1U});
    return check(full.size() > limit && bounded.size() == limit &&
                     std::equal(bounded.begin(), bounded.end(), full.begin()) && roomy == full,
                 "bounded tokenizer output is not the exact prefix of unbounded tokenization");
}

int test_context_capacity_guard() {
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "quoted <|image_pad|>", .media = {}});
    input.messages.push_back(std::move(message));

    const Frontend counting         = make_frontend(resources(), false);
    const std::uint32_t exact_count = counting.count_tokens(input);
    ninfer::models::qwen3_5::FrontendOptions exact_options;
    exact_options.vision_enabled = false;
    exact_options.max_context    = exact_count;
    const Frontend exact         = make_frontend(resources(), exact_options);
    int failures = check(exact.prepare(input).summary().prompt_tokens == exact_count,
                         "Frontend rejected a prompt exactly at max_context");

    ninfer::models::qwen3_5::FrontendOptions short_options = exact_options;
    short_options.max_context                              = exact_count - 1U;
    const Frontend short_frontend = make_frontend(resources(), short_options);
    failures += check(short_frontend.count_tokens(input) == exact_count,
                      "exact token counting was incorrectly bounded by max_context");
    failures += check(throws_context_length([&] { (void)short_frontend.prepare(input); }),
                      "Frontend accepted a text prompt at max_context + 1");

    std::vector<ninfer::TokenId> exact_tokens(exact_count, 0);
    failures += check(exact.prepare_tokens(exact_tokens).summary().prompt_tokens == exact_count,
                      "prepare_tokens rejected an exact-capacity token vector");
    exact_tokens.push_back(0);
    failures +=
        check(throws_context_length([&] { (void)exact.prepare_tokens(std::move(exact_tokens)); }),
              "prepare_tokens accepted a token vector at max_context + 1");

    ninfer::models::qwen3_5::FrontendOptions media_options = short_options;
    media_options.vision_enabled                           = true;
    const Frontend media_frontend = make_frontend(resources(), media_options);
    failures += check(throws_context_length([&] {
                          (void)media_frontend.prepare(
                              image_text_input({0}, std::string(64, 'x'), "must-not-decode.bin"));
                      }),
                      "over-capacity media prompt was not rejected before media decoding");

    std::atomic<int> control_checks{0};
    ninfer::PreparationControl cancelled_during_tokenization{
        .deadline     = {},
        .cancellation = ninfer::CancellationView(
            [&control_checks] { return control_checks.fetch_add(1) >= 2; }),
    };
    try {
        (void)media_frontend.prepare(
            image_text_input({0}, std::string(64, 'x'), "cancel-before-oversize.bin"),
            cancelled_during_tokenization);
        failures += check(false, "cancelled over-capacity media prompt completed successfully");
    } catch (const ninfer::RequestError& error) {
        failures +=
            check(error.kind() == ninfer::RequestErrorKind::Cancelled && control_checks.load() == 3,
                  "media over-capacity result took priority over tokenization cancellation");
    }
    return failures;
}

int test_selected_template_instruction_prefix() {
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;

    const std::string leading_developer =
        render_chat_text({chat_message(ninfer::ChatRole::Developer, "policy"),
                          chat_message(ninfer::ChatRole::User, "hi")},
                         no_generation);
    int failures = check(leading_developer == "<|im_start|>system\npolicy<|im_end|>\n"
                                              "<|im_start|>user\nhi<|im_end|>\n",
                         "leading developer did not use the existing Qwen system path");

    const std::string late_system =
        render_chat_text({chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "  current diagnostics  ")},
                         no_generation);
    failures += check(late_system == "<|im_start|>user\nhi<|im_end|>\n"
                                     "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "late system turn was not rendered at its original position");
    failures += check(
        render_chat_text({chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::Developer, "  current diagnostics  ")},
                         no_generation) == late_system,
        "developer and system did not lower to the same in-place Qwen block");

    const std::string stable_history =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi")},
                         no_generation);
    const std::string appended_diagnostics =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "current diagnostics")},
                         no_generation);
    failures += check(appended_diagnostics.starts_with(stable_history) &&
                          appended_diagnostics.substr(stable_history.size()) ==
                              "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "appended diagnostics changed the stable serialized history prefix");
    const std::vector<int> stable_tokens   = fixture_tokenizer().encode(stable_history);
    const std::vector<int> appended_tokens = fixture_tokenizer().encode(appended_diagnostics);
    failures +=
        check(appended_tokens.size() > stable_tokens.size() &&
                  std::equal(stable_tokens.begin(), stable_tokens.end(), appended_tokens.begin()),
              "appended diagnostics changed the stable token prefix");

    fi::ChatRenderOptions tools = no_generation;
    tools.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    const std::string tools_with_late_system =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "current diagnostics")},
                         tools);
    const std::size_t tools_position  = tools_with_late_system.find("# Tools");
    const std::size_t policy_position = tools_with_late_system.find("stable policy");
    const std::size_t user_position   = tools_with_late_system.find("<|im_start|>user\nhi");
    const std::size_t diagnostics_position =
        tools_with_late_system.find("<|im_start|>system\ncurrent diagnostics");
    failures +=
        check(tools_position != std::string::npos && policy_position != std::string::npos &&
                  user_position != std::string::npos && diagnostics_position != std::string::npos &&
                  tools_with_late_system.find("# Tools", tools_position + 1) == std::string::npos &&
                  tools_position < policy_position && policy_position < user_position &&
                  user_position < diagnostics_position,
              "late system duplicated or moved the leading tools/instruction block");

    const fi::RenderedChat generated =
        render_chat({chat_message(ninfer::ChatRole::User, "hi"),
                     chat_message(ninfer::ChatRole::System, "current diagnostics")});
    const std::string assistant_header = "<|im_start|>assistant\n";
    const std::size_t header           = generated.text.rfind(assistant_header);
    failures += check(header != std::string::npos && generated.rewrite_checkpoint &&
                          generated.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          generated.rewrite_checkpoint->offset == header &&
                          generated.text.find("current diagnostics<|im_end|>\n", 0) < header,
                      "late system was not included before the generation rewrite boundary");

    fi::ChatMessage invalid = chat_message(ninfer::ChatRole::System, "diagnostics");
    invalid.tool_calls.push_back({.id = "call", .name = "f", .arguments_json = "{}"});
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), invalid},
                                            no_generation);
                      }),
                      "system turn carrying assistant tool metadata was accepted");

    fi::ChatMessage media_instruction = chat_message(ninfer::ChatRole::Developer, "diagnostics");
    media_instruction.parts.push_back(fi::ChatPart::image({}));
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), media_instruction},
                                    no_generation);
              }),
              "developer turn carrying media was accepted");

    fi::ChatMessage invalid_role = chat_message(ninfer::ChatRole::User, "bad");
    invalid_role.role            = static_cast<ninfer::ChatRole>(255);
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), invalid_role},
                                    no_generation);
              }),
              "invalid typed chat role was accepted");
    return failures;
}

int test_assistant_continuation() {
    fi::ChatRenderOptions options;
    options.continuation    = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    options.enable_thinking = false;
    const fi::RenderedChat rendered =
        render_chat({chat_message(ninfer::ChatRole::User, "question"),
                     chat_message(ninfer::ChatRole::Assistant, "answer prefix")},
                    options);
    const std::string expected = "<|im_start|>user\nquestion<|im_end|>\n"
                                 "<|im_start|>assistant\nanswer prefix";
    int failures               = check(rendered.text == expected,
                                       "assistant continuation closed the turn or opened a second assistant");
    failures +=
        check(rendered.rewrite_checkpoint &&
                  rendered.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                  rendered.rewrite_checkpoint->offset == expected.find("<|im_start|>assistant"),
              "assistant continuation did not retain its replayable opener boundary");

    options.enable_thinking = true;
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "question"),
                                             chat_message(ninfer::ChatRole::Assistant, "prefix")},
                                            options);
                      }),
                      "assistant continuation accepted an ambiguous Thinking opener");
    options.enable_thinking = false;
    const auto literal      = render_chat(
        {chat_message(ninfer::ChatRole::User, "question"),
              chat_message(ninfer::ChatRole::Assistant, "<think>quoted <|im_end|><|image_pad|>")},
        options);
    const auto encoded = fi::encode_rendered_chat(fixture_tokenizer(), literal);
    failures +=
        check(!literal.starts_in_reasoning && literal.text.ends_with("<|image_pad|>") &&
                  std::count(encoded.input_ids.begin(), encoded.input_ids.end(), 248046) == 1 &&
                  std::none_of(encoded.input_ids.begin(), encoded.input_ids.end(),
                               [](int id) { return id == 248068 || id == 248056; }),
              "assistant continuation reinterpreted literal controls");
    return failures;
}

int test_rewrite_checkpoint_trace() {
    const std::string assistant_header = "<|im_start|>assistant\n";
    fi::ChatMessage first              = chat_message(ninfer::ChatRole::Assistant, "");
    first.reasoning_content            = "first thought";
    first.parts.front().text           = "first answer";
    fi::ChatMessage second             = chat_message(ninfer::ChatRole::Assistant, "");
    second.reasoning_content           = "second thought";
    second.parts.front().text          = "second answer";

    const std::vector<fi::ChatMessage> tool_loop{
        chat_message(ninfer::ChatRole::User, "question"), first,
        chat_message(ninfer::ChatRole::Tool, "result one"), second,
        chat_message(ninfer::ChatRole::Tool, "result two")};
    const fi::RenderedChat open    = render_chat(tool_loop);
    const std::size_t first_header = open.text.find(assistant_header);
    int failures =
        check(first_header != std::string::npos && open.rewrite_checkpoint &&
                  open.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                  open.rewrite_checkpoint->offset == first_header,
              "tool loop did not retain the stable prefix before its first assistant turn");

    fi::ChatRenderOptions preserve;
    preserve.preserve_thinking         = true;
    const fi::RenderedChat preserved   = render_chat(tool_loop, preserve);
    const std::size_t preserved_header = preserved.text.rfind(assistant_header);
    failures += check(preserved_header != std::string::npos && preserved.rewrite_checkpoint &&
                          preserved.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          preserved.rewrite_checkpoint->offset == preserved_header &&
                          preserved.text.ends_with("<think>\n"),
                      "preserve_thinking did not checkpoint before the generation prologue");

    preserve.enable_thinking             = false;
    const fi::RenderedChat nonthinking   = render_chat(tool_loop, preserve);
    const std::size_t nonthinking_header = nonthinking.text.rfind(assistant_header);
    failures += check(nonthinking_header != std::string::npos && nonthinking.rewrite_checkpoint &&
                          nonthinking.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking.rewrite_checkpoint->offset == nonthinking_header &&
                          nonthinking.text.ends_with("<think>\n\n</think>\n\n"),
                      "non-thinking response replay did not checkpoint before its generation "
                      "prologue");

    std::vector<fi::ChatMessage> next_turn = tool_loop;
    next_turn.push_back(chat_message(ninfer::ChatRole::User, "next question"));
    const fi::RenderedChat next    = render_chat(next_turn);
    const std::size_t final_header = next.text.rfind(assistant_header);
    failures += check(final_header != std::string::npos && next.rewrite_checkpoint &&
                          next.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          next.rewrite_checkpoint->offset == final_header,
                      "new user turn did not move the rewrite boundary before its generation "
                      "opener");

    const fi::RenderedChat branch =
        render_chat({chat_message(ninfer::ChatRole::User, "question"),
                     chat_message(ninfer::ChatRole::User, "summarize the conversation")},
                    preserve);
    const fi::RenderedChat source =
        render_chat({chat_message(ninfer::ChatRole::User, "question")}, preserve);
    failures += check(
        source.rewrite_checkpoint &&
            source.rewrite_checkpoint->kind ==
                ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
            branch.text.starts_with(source.text.substr(0, source.rewrite_checkpoint->offset)) &&
            !branch.text.starts_with(
                source.text.substr(0, source.rewrite_checkpoint->offset + assistant_header.size())),
        "a replacement user suffix lost the stable pre-generation checkpoint");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    const fi::RenderedChat no_assistant =
        render_chat({chat_message(ninfer::ChatRole::User, "question")}, no_generation);
    failures += check(!no_assistant.rewrite_checkpoint,
                      "boundary-less prompt unexpectedly published a rewrite boundary");

    no_generation.preserve_thinking                     = true;
    const fi::RenderedChat preserved_without_generation = render_chat(tool_loop, no_generation);
    failures += check(!preserved_without_generation.rewrite_checkpoint,
                      "response-replay boundary was published without a generation opener");
    no_generation.preserve_thinking = false;

    const fi::RenderedChat wrapped = render_chat(
        {chat_message(ninfer::ChatRole::User, "question"), first,
         chat_message(ninfer::ChatRole::User, "<tool_response>compat result</tool_response>"),
         second},
        no_generation);
    const std::size_t wrapped_first = wrapped.text.find(assistant_header);
    failures += check(wrapped.rewrite_checkpoint &&
                          wrapped.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          wrapped.rewrite_checkpoint->offset == wrapped_first,
                      "bare tool-response wrapper incorrectly advanced the real user turn");
    return failures;
}

// Gemma 4's shape: a tool call and its response stay inside the model's open turn, and after a
// tool response the generation prompt adds nothing. A next turn keeps that whole prompt, so the
// checkpoint is its end (a response replay), not the start of the model's turn; where a next turn
// rewrites the open turn, the turn closure stays.
int test_open_turn_rewrite_checkpoint() {
    // `rewrite_history`: an earlier tool response is shortened once a later message follows it.
    const auto open_turn = [](bool rewrite_history) {
        return fi::CompiledChatTemplate::resolve(
            std::string("{%- set ns = namespace(open=false) -%}"
                        "{%- for m in messages -%}"
                        "{%- if m.role == 'assistant' -%}"
                        "{%- if not ns.open -%}{{- '<|turn>model\\n' -}}{%- set ns.open = true -%}"
                        "{%- endif -%}"
                        "{%- for c in m.tool_calls | default([]) -%}"
                        "{{- '<|tool_call>call:' + c.function.name + '<tool_call|>' -}}"
                        "{%- endfor -%}{{- m.content -}}"
                        "{%- if not m.tool_calls -%}{{- '<turn|>\\n' -}}{%- set ns.open = false -%}"
                        "{%- endif -%}"
                        "{%- elif m.role == 'tool' -%}") +
            (rewrite_history
                 ? "{{- '<|tool_response>' + (m.content if loop.last else 'elided') + "
                   "'<tool_response|>' -}}"
                 : "{{- '<|tool_response>' + m.content + '<tool_response|>' -}}") +
            "{%- else -%}"
            "{%- if ns.open -%}{{- '<turn|>\\n' -}}{%- set ns.open = false -%}{%- endif -%}"
            "{{- '<|turn>' + m.role + '\\n' + m.content + '<turn|>\\n' -}}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt and not ns.open -%}"
            "{{- '<|turn>model\\n' -}}{%- endif -%}");
    };
    auto call = chat_message(ninfer::ChatRole::Assistant, "");
    call.tool_calls.push_back({.id = "c1", .name = "get_record", .arguments_json = R"({"id":1})"});
    const std::vector<fi::ChatMessage> loop{chat_message(ninfer::ChatRole::User, "question"), call,
                                            chat_message(ninfer::ChatRole::Tool, "record one")};
    const std::string model_header = "<|turn>model\n";

    const fi::RenderedChat kept = open_turn(false).render(loop);
    int failures =
        check(kept.text.ends_with("<tool_response|>") && kept.rewrite_checkpoint &&
                  kept.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                  kept.rewrite_checkpoint->offset == kept.text.size(),
              "an open model turn that a next turn keeps did not checkpoint the prompt's end");

    const fi::RenderedChat rewritten = open_turn(true).render(loop);
    failures += check(rewritten.rewrite_checkpoint &&
                          rewritten.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          rewritten.rewrite_checkpoint->offset == rewritten.text.find(model_header),
                      "an open model turn that a next turn rewrites lost its turn closure");
    return failures;
}

// Gemma 4's template writes a message's calls and responses before its text. Text the model wrote
// before its calls renders before them, and the model turn stays open after the response.
int test_gemma_text_before_calls() {
    // The release template's turn rules, reduced to what orders a message and closes its turn.
    const auto compiled = fi::CompiledChatTemplate::resolve(
        "{%- set ns = namespace(prev=none, responded=false) -%}"
        "{%- for m in messages -%}{%- if m.role != 'tool' -%}"
        "{%- set ns.responded = false -%}"
        "{%- set next = namespace(role=none, stop=false) -%}"
        "{%- for later in messages[loop.index0 + 1:] -%}"
        "{%- if not next.stop and later.role != 'tool' -%}"
        "{%- set next.role = later.role -%}{%- set next.stop = true -%}{%- endif -%}"
        "{%- endfor -%}"
        "{%- if not (m.role == 'assistant' and ns.prev == 'assistant') -%}"
        "{{- '<|turn>' + ('model' if m.role == 'assistant' else m.role) + '\n' -}}{%- endif -%}"
        "{%- if m.tool_calls -%}"
        "{%- for c in m.tool_calls -%}"
        "{{- '<|tool_call>call:' + c.function.name + '<tool_call|>' -}}{%- endfor -%}"
        "{%- set scan = namespace(stop=false) -%}"
        "{%- for later in messages[loop.index0 + 1:] -%}"
        "{%- if later.role != 'tool' -%}{%- set scan.stop = true -%}{%- endif -%}"
        "{%- if not scan.stop -%}{{- '<|tool_response>' + later.content + '<tool_response|>' -}}"
        "{%- set ns.responded = true -%}{%- endif -%}"
        "{%- endfor -%}{%- endif -%}"
        "{{- m.content -}}"
        "{%- if m.role == 'assistant' and next.role == 'assistant' and "
        "(not m.tool_calls or ns.responded) -%}"
        "{%- elif not (ns.responded and not m.content and next.role is none) -%}"
        "{{- '<turn|>\n' -}}{%- endif -%}"
        "{%- set ns.prev = m.role -%}"
        "{%- endif -%}{%- endfor -%}"
        "{%- if add_generation_prompt and not ns.responded -%}"
        "{{- '<|turn>model\n' -}}{%- endif -%}");

    auto call = chat_message(ninfer::ChatRole::Assistant, "On it.");
    call.tool_calls.push_back({.id = "c1", .name = "get_record", .arguments_json = R"({"id":1})"});
    std::vector<fi::ChatMessage> history{chat_message(ninfer::ChatRole::User, "question"), call,
                                         chat_message(ninfer::ChatRole::Tool, "record one")};
    const std::string turn = "<|turn>model\nOn it.<|tool_call>call:get_record<tool_call|>"
                             "<|tool_response>record one<tool_response|>";
    fi::ChatRenderOptions options;
    options.tool_call_syntax = fi::ToolCallSyntax::Gemma;

    const fi::RenderedChat loop = compiled.render(history, options);
    int failures = check(loop.text == "<|turn>user\nquestion<turn|>\n" + turn,
                         "text before a call did not render first with the turn left open");

    history.push_back(chat_message(ninfer::ChatRole::User, "next"));
    const fi::RenderedChat next = compiled.render(history, options);
    failures += check(next.text == "<|turn>user\nquestion<turn|>\n" + turn +
                                       "<turn|>\n<|turn>user\nnext<turn|>\n<|turn>model\n",
                      "a next user turn did not close the model turn after the response");
    failures += check(
        next.message_boundaries.size() == history.size() + 1 && next.message_boundaries[1] &&
            next.text.substr(0, *next.message_boundaries[1]) == "<|turn>user\nquestion<turn|>\n",
        "message boundaries lost their input indices around a divided message");

    // Kept thinking of an earlier turn renders only on a message with calls: it stays whole.
    history[1].reasoning_content = "plan";
    options.preserve_thinking    = true;
    const fi::RenderedChat kept  = compiled.render(history, options);
    failures += check(kept.text.find("<tool_response|>On it.") != std::string::npos,
                      "a message with kept thinking was divided");

    options                      = {};
    const fi::RenderedChat other = compiled.render(history, options);
    failures += check(other.text.find("<tool_response|>On it.") != std::string::npos,
                      "another dialect's history was divided");
    return failures;
}

int test_selected_template_recovery_boundary() {
    auto assistant              = chat_message(ninfer::ChatRole::Assistant, "answer");
    assistant.reasoning_content = "retained reasoning";
    const std::vector<std::vector<fi::ChatMessage>> histories{
        {chat_message(ninfer::ChatRole::User, "question"), assistant,
         chat_message(ninfer::ChatRole::Tool, "result")},
        {chat_message(ninfer::ChatRole::Tool, "imported result"), assistant}};
    int failures = 0;
    for (const auto& history : histories) {
        const auto qwen36 = thinking_toggle_template().render(history);
        const auto qwen38 =
            fi::CompiledChatTemplate::resolve(reasoning_effort_template_source()).render(history);
        failures += check(
            qwen36.rewrite_checkpoint && qwen38.rewrite_checkpoint &&
                qwen36.rewrite_checkpoint->offset == qwen36.text.find("<|im_start|>assistant\n") &&
                qwen38.rewrite_checkpoint->offset == qwen38.text.rfind("<|im_start|>assistant\n"),
            "recovery candidates ignored the selected template's default history policy");
    }
    return failures;
}

// The model reads a tool as the maintained templates were trained on it: name, description and
// parameters in that order, without the server's `strict` flag, which still selects the output
// contract's grammar.
int test_tool_definitions_in_prompt() {
    fi::ChatRenderOptions options;
    options.enable_thinking = false;
    options.tool_jsons      = {
        R"({"type":"function","function":{"name":"weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":true}})"};
    const std::string expected =
        R"({"type": "function", "function": {"name": "weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})";
    int failures = 0;
    for (const auto& source :
         {thinking_toggle_template_source(), reasoning_effort_template_source()}) {
        const std::string text =
            fi::CompiledChatTemplate::resolve(source)
                .render({chat_message(ninfer::ChatRole::User, "weather?")}, options)
                .text;
        failures += check(text.find(expected) != std::string::npos &&
                              text.find("strict") == std::string::npos,
                          "a tool reached the prompt out of order or with the strict flag");
    }
    const auto contract = fi::build_tool_call_output_contract(options.tool_jsons, true);
    failures += check(contract && contract->tools.size() == 1 && contract->tools.front().strict,
                      "the strict flag no longer reaches the output contract");
    return failures;
}

int test_adjacent_tool_message_boundary() {
    fi::ChatMessage assistant = chat_message(ninfer::ChatRole::Assistant, "");
    assistant.tool_calls.push_back(
        {.id = "", .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
    const fi::RenderedChat rendered =
        render_chat({chat_message(ninfer::ChatRole::User, "weather?"), std::move(assistant),
                     chat_message(ninfer::ChatRole::Tool, "sunny"),
                     chat_message(ninfer::ChatRole::Tool, "20C")});
    const fi::EncodedChat encoded = fi::encode_rendered_chat(fixture_tokenizer(), rendered);
    return check(rendered.message_boundaries.size() == 5 && rendered.message_boundaries[3] &&
                     encoded.message_boundaries.size() == 5 && encoded.message_boundaries[3] &&
                     encoded.message_boundaries[4] &&
                     *encoded.message_boundaries[3] < *encoded.message_boundaries[4],
                 "adjacent Tool messages lost their exact intermediate message boundary");
}

int test_literal_cache_boundary() {
    const auto compiled = fi::CompiledChatTemplate::resolve(
        "{{ '<think>' if messages|length == 1 else messages[0].content }}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    fi::ChatRenderOptions options;
    options.cache_markers.push_back({.after_message_count = 1});
    const auto rendered = compiled.render({chat_message(ninfer::ChatRole::User, "<think>"),
                                           chat_message(ninfer::ChatRole::User, "next")},
                                          options);
    int failures = check(rendered.cache_boundaries.size() == 1 && !rendered.cache_boundaries[0],
                         "text equality published a cache boundary with different token meaning");
    options      = {};
    options.add_generation_prompt = false;
    const std::vector<fi::ChatMessage> history{
        chat_message(ninfer::ChatRole::User, "quoted <|image_pad|> <|im_end|>")};
    auto next = history;
    next.push_back(chat_message(ninfer::ChatRole::Developer, "new diagnostics"));
    const auto before =
        fi::encode_rendered_chat(fixture_tokenizer(), render_chat(history, options));
    const auto after = fi::encode_rendered_chat(fixture_tokenizer(), render_chat(next, options));
    failures += check(
        after.input_ids.size() > before.input_ids.size() &&
            std::equal(before.input_ids.begin(), before.input_ids.end(), after.input_ids.begin()),
        "appending diagnostics changed the token prefix of quoted message content");
    return failures;
}

int test_reasoning_effort_substitution() {
    using ninfer::ReasoningEffort;
    const std::vector<fi::ChatMessage> question{chat_message(ninfer::ChatRole::User, "question")};
    const auto rendered_effort = [&](const fi::CompiledChatTemplate& compiled,
                                     ReasoningEffort effort) {
        return compiled.render(question, {.reasoning_effort = effort}).text;
    };

    // The official Qwen3.8 template accepts only low, medium and xhigh; the standard values it
    // rejects render as the nearest one, a tie rounding up.
    const auto qwen38    = fi::CompiledChatTemplate::resolve(reasoning_effort_template_source());
    const auto effort_is = [](const std::string& text, std::string_view tier) {
        return text.find("Reasoning effort is set to " + std::string(tier) + ".") !=
               std::string::npos;
    };
    int failures = check(effort_is(rendered_effort(qwen38, ReasoningEffort::High), "xhigh") &&
                             effort_is(rendered_effort(qwen38, ReasoningEffort::Max), "xhigh") &&
                             effort_is(rendered_effort(qwen38, ReasoningEffort::XHigh), "xhigh"),
                         "Qwen3.8 did not render high and max as its xhigh effort");
    failures += check(effort_is(rendered_effort(qwen38, ReasoningEffort::Minimal), "low") &&
                          effort_is(rendered_effort(qwen38, ReasoningEffort::Low), "low"),
                      "Qwen3.8 did not render minimal as its low effort");
    const std::string medium = rendered_effort(qwen38, ReasoningEffort::Medium);
    failures += check(!effort_is(medium, "xhigh") && !effort_is(medium, "low"),
                      "Qwen3.8 changed an effort it accepts");

    // The nearest accepted effort wins in either direction; the substitute is what renders.
    const auto sparse = fi::CompiledChatTemplate::resolve(
        "{%- if reasoning_effort is defined and reasoning_effort not in ('medium', 'max') %}"
        "{{- raise_exception('unsupported effort') }}{%- endif %}"
        "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n"
        "[{{ reasoning_effort | default('unset') }}]");
    failures += check(
        rendered_effort(sparse, ReasoningEffort::High).ends_with("[medium]") &&
            rendered_effort(sparse, ReasoningEffort::XHigh).ends_with("[max]") &&
            rendered_effort(sparse, ReasoningEffort::Minimal).ends_with("[medium]") &&
            sparse.render(question).text.ends_with("[unset]"),
        "a rejected effort did not render as the nearest accepted one");

    // Qwen4-style template: accepts ('xhigh', 'high', 'low', 'off') and raises on 'none'.
    // ReasoningEffort::None, chat_template_kwargs.reasoning_effort='off', and enable_thinking=false
    // must all map cleanly to 'off' without raising.
    const auto qwen4_style = fi::CompiledChatTemplate::resolve(
        "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
        "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', "
        "'off') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}"
        "{%- endif -%}"
        "{%- set effort = 'off' if enable_thinking is defined and not enable_thinking else "
        "(reasoning_effort if reasoning_effort is not none else 'high') -%}"
        "<|im_start|>system\nReasoning effort is set to {{ effort }}.<|im_end|>\n"
        "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n");
    failures += check(
        effort_is(rendered_effort(qwen4_style, ReasoningEffort::None), "off") &&
            effort_is(qwen4_style.render(question, {.chat_template_kwargs_json =
                                                        R"({"reasoning_effort":"off"})"})
                          .text,
                      "off") &&
            effort_is(qwen4_style.render(question, {.enable_thinking = false}).text, "off") &&
            effort_is(rendered_effort(qwen4_style, ReasoningEffort::Medium), "high"),
        "Qwen4-style template did not map none/off and nearest efforts cleanly");

    // A template that cannot render the probe (a lone user message) reveals nothing about its
    // efforts, so none is substituted: an effort it rejects keeps the request's value and raises,
    // where a probed template would have rendered the nearest accepted one.
    const auto unprobed = fi::CompiledChatTemplate::resolve(
        "{%- if messages[0].role != 'system' %}{{- raise_exception('needs a system message') }}"
        "{%- endif %}"
        "{%- if reasoning_effort is defined and reasoning_effort not in ('medium', 'max') %}"
        "{{- raise_exception('unsupported effort') }}{%- endif %}"
        "<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n"
        "<|im_start|>user\n{{ messages[1].content }}<|im_end|>\n<|im_start|>assistant\n"
        "[{{ reasoning_effort | default('unset') }}]");
    const std::vector<fi::ChatMessage> instructed{
        chat_message(ninfer::ChatRole::System, "instructions"),
        chat_message(ninfer::ChatRole::User, "question")};
    failures += check(
        unprobed.render(instructed, {.reasoning_effort = ReasoningEffort::Medium})
                .text.ends_with("[medium]") &&
            throws_invalid_argument([&] {
                (void)unprobed.render(instructed, {.reasoning_effort = ReasoningEffort::High});
            }),
        "a template that fails the probe had an effort substituted");

    // A template that rejects every effort keeps the request's value and raises as before.
    const auto none = fi::CompiledChatTemplate::resolve(
        "{%- if reasoning_effort is defined %}{{- raise_exception('no effort') }}{%- endif %}"
        "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n");
    failures += check(
        throws_invalid_argument([&] { (void)rendered_effort(none, ReasoningEffort::High); }),
        "an effort was invented for a template that accepts none");
    return failures;
}

int test_official_resource_guards() {
    FrontendResources stale_pad     = resources();
    nlohmann::json tokenizer_config = nlohmann::json::parse(stale_pad.tokenizer_config_json);
    tokenizer_config["pad_token"]   = "<|vision_pad|>";
    stale_pad.tokenizer_config_json = tokenizer_config.dump();
    int failures = check(throws_invalid_argument([&] { (void)make_frontend(stale_pad); }),
                         "stale Unsloth pad-token policy was accepted");

    FrontendResources mismatched       = resources();
    nlohmann::json mismatched_config   = nlohmann::json::parse(mismatched.tokenizer_config_json);
    mismatched_config["chat_template"] = reasoning_effort_template_source();
    mismatched.tokenizer_config_json   = mismatched_config.dump();
    const auto standalone              = make_frontend(mismatched, false);
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back({.text = "hello"});
    input.messages.push_back(std::move(message));
    failures += check(standalone.prepare(input).summary().starts_in_reasoning,
                      "tokenizer_config template copy overrode the standalone resource");
    const auto custom   = make_frontend(resources("{{ messages[0].content }}"), false);
    const auto prepared = custom.prepare(input);
    failures += check(!prepared.summary().starts_in_reasoning &&
                          FrontendFactory::inspect(prepared).token_ids ==
                              fixture_tokenizer().encode("hello"),
                      "custom template source was not executed");

    return failures;
}

int test_template_file_execution() {
    struct Temporary {
        std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("ninfer-chat-template-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             ".jinja");

        ~Temporary() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } file;

    const std::string source = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                               "{{ style|default('plain') }}/{{ extra is none }}"
                               "{{ '<|im_start|>assistant\\n' }}";
    {
        std::ofstream stream(file.path);
        stream << source;
    }
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled     = false;
    options.chat_template_path = file.path;
    const auto overridden      = make_frontend(resources("{{ messages[0].content }}"), options);
    {
        std::ofstream stream(file.path);
        stream << "changed after startup";
    }
    ninfer::PromptInput input;
    for (const auto role :
         {ninfer::ChatRole::User, ninfer::ChatRole::System, ninfer::ChatRole::Developer}) {
        ninfer::ChatMessage message;
        message.role = role;
        message.parts.push_back({.text = "text"});
        input.messages.push_back(std::move(message));
    }
    input.options.enable_thinking           = true;
    input.options.chat_template_kwargs_json = R"({"style":"custom","extra":null})";
    const auto prepared                     = overridden.prepare(input);
    const auto expected                     = fixture_tokenizer().encode(
        "user:text|system:text|developer:text|custom/True<|im_start|>assistant\n");
    int failures = check(
        FrontendFactory::inspect(prepared).token_ids == expected &&
            !prepared.summary().starts_in_reasoning &&
            overridden.count_tokens(input) == expected.size(),
        "external source, ordered roles, kwargs, or rendered thinking state were not respected");
    const auto embedded = make_frontend(resources(source), false);
    const auto same     = embedded.prepare(input);
    failures += check(FrontendFactory::inspect(same).token_ids == expected,
                      "embedded and external copies of the same template rendered differently");
    const auto rejects_system = make_frontend(
        resources("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('template "
                  "declines system') }}{% endif %}{% endfor %}ok"),
        false);
    failures += check(throws_invalid_argument([&] { (void)rejects_system.prepare(input); }),
                      "engine replaced a template's own role rule");
    input.options.chat_template_kwargs_json = R"({"messages":[]})";
    failures += check(throws_invalid_argument([&] { (void)overridden.prepare(input); }),
                      "template kwargs overwrote engine-owned messages");
    {
        std::ofstream stream(file.path);
        stream << "{% if %}";
    }
    failures += check(throws_invalid_argument([&] { (void)make_frontend(resources(), options); }),
                      "malformed external template passed startup parsing");
    return failures;
}

// An artifact that stores an official Qwen text renders with it everything the text accepts. The
// conversations it refuses render with the maintained text in the binary. A template given by the
// user, and any edit of an official text, keep their own refusals.
int test_official_qwen_templates() {
    using enum ninfer::ChatRole;
    using Turns           = std::vector<ninfer::ChatMessage>;
    const auto turn       = [](ninfer::ChatRole role, std::string text) {
        ninfer::ChatMessage message;
        message.role = role;
        message.parts.push_back({.text = std::move(text)});
        return message;
    };
    const auto call = [&](std::string text) {
        ninfer::ChatMessage message = turn(Assistant, std::move(text));
        message.reasoning_content   = "look first";
        message.tool_calls          = {
            {.id = "a", .name = "read", .arguments_json = R"({"path":"x","all":true})"},
            {.id = "b", .name = "read", .arguments_json = R"({"path":"y","limit":null})"}};
        return message;
    };
    const auto input = [](Turns turns, bool thinking = true) {
        ninfer::PromptInput result;
        result.messages                = std::move(turns);
        result.options.enable_thinking = thinking;
        result.options.tool_jsons      = {R"({"type":"function","function":{"name":"read"}})"};
        return result;
    };
    const Turns turns = {turn(System, "policy"), turn(User, "question"), call("Reading."),
                         turn(Tool, "X"),        turn(Tool, "Y"),        turn(Assistant, "answer")};
    const auto with   = [&](std::initializer_list<ninfer::ChatMessage> more) {
        Turns result = turns;
        result.insert(result.end(), more);
        return result;
    };
    auto prefill = input(turns, false);
    prefill.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    // The two texts write the third and the last of these differently.
    const std::vector<ninfer::PromptInput> accepted = {
        input({turn(Developer, "policy"), turn(User, "question")}),
        input(with({turn(User, "next")})),
        input({turn(Tool, "X"), turn(User, "question")}),
        input(with({turn(User, "next")}), false),
        prefill,
    };
    const std::vector<ninfer::PromptInput> refused = {
        input(with({turn(System, "reminder"), turn(User, "next")})),
        input(with({turn(User, "next"), turn(Developer, "reminder")}), false),
        input({turn(System, "policy"), turn(Developer, "more policy"), turn(User, "question")}),
        input({turn(System, "policy"), call(""), turn(Tool, "X"), turn(Tool, "Y")}),
    };

    int failures = 0;
    for (const auto& [release, revision, maintained] :
         {std::tuple<const char*, const char*, const std::string&>{
              "Qwen3.6", "qwen3_6_2026-04", thinking_toggle_template_source()},
          {"Qwen3.6", "qwen3_6_2026-11", thinking_toggle_template_source()},
          {"Qwen3.8", "qwen3_8_2026-08", reasoning_effort_template_source()},
          {"Qwen3.8", "qwen3_8_2026-11", reasoning_effort_template_source()}}) {
        const std::string path = std::string(NINFER_SOURCE_DIR "/tests/fixtures/qwen_official/") +
                                 revision + ".jinja";
        const std::string official = read_template_fixture(path.c_str());
        std::vector<ninfer::Diagnostic> lines;
        const ninfer::DiagnosticObserver observer{
            [&](const ninfer::Diagnostic& line) { lines.push_back(line); }};
        const auto frontend = [&](const std::string& stored, const std::string& given = {}) {
            ninfer::models::qwen3_5::FrontendOptions options;
            options.vision_enabled     = false;
            options.max_context        = std::numeric_limits<std::uint32_t>::max();
            options.chat_template_path = given;
            options.diagnostics        = &observer;
            return make_frontend(resources(stored), options);
        };
        const Frontend stored = frontend(official);
        failures += check(lines.size() == 1 && lines[0].level == ninfer::DiagnosticLevel::Info &&
                              lines[0].message.find(release) != std::string::npos,
                          "the maintained text of an official one was not announced in one line");
        const Frontend own    = frontend(maintained);
        const Frontend given  = frontend("{{ messages[0].content }}", path);
        const Frontend edited = frontend(official + "\n");
        failures += check(lines.size() == 1, "another template announced a maintained text");

        const auto tokens = [](const Frontend& frontend, const ninfer::PromptInput& prompt) {
            return FrontendFactory::inspect(frontend.prepare(prompt)).token_ids;
        };
        for (const ninfer::PromptInput& prompt : accepted) {
            failures += check(tokens(stored, prompt) == tokens(given, prompt),
                              "an official text did not render a conversation that it accepts");
        }
        for (const ninfer::PromptInput& prompt : refused) {
            failures += check(tokens(stored, prompt) == tokens(own, prompt) &&
                                  stored.count_tokens(prompt) == tokens(own, prompt).size(),
                              "a conversation that an official text refuses did not render with "
                              "the maintained one");
            for (const Frontend* chosen : {&given, &edited}) {
                failures += check(throws_invalid_argument([&] { (void)chosen->prepare(prompt); }),
                                  "the maintained text rendered for a template of the user's");
            }
        }
    }
    return failures;
}

int test_media_token_ids_come_from_tokenizer() {
    auto source    = resources();
    auto tokenizer = nlohmann::json::parse(source.tokenizer_json);
    auto config    = nlohmann::json::parse(source.tokenizer_config_json);
    for (auto& token : tokenizer["added_tokens"]) {
        if (token["content"] == "<|image_pad|>") { token["id"] = 1600; }
    }
    config["added_tokens_decoder"]["1600"] = config["added_tokens_decoder"]["248056"];
    config["added_tokens_decoder"].erase("248056");
    source.tokenizer_json        = tokenizer.dump();
    source.tokenizer_config_json = config.dump();
    const auto frontend          = make_frontend(source);
    const auto prompt            = frontend.prepare(image_input());
    const auto& data             = FrontendFactory::inspect(prompt);
    return check(data.has_media() &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 1600) > 0 &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 0,
                 "Vision preparation ignored the loaded image token ID");
}

// A graft is a hidden token prefix: the grafted prompt must be exactly the graft followed by the
// ungrafted prompt, with every later position, frontier and Vision span moved by the graft length.
int test_prompt_graft() {
    const ninfer::models::qwen3_5::PromptGraft graft{
        .name   = "product",
        .tokens = {248045, fixture_byte_token('s'), fixture_byte_token('y'), 248046, 32}};
    const std::size_t n = graft.tokens.size();
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled = true;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    options.grafts         = {graft};
    const Frontend frontend = make_frontend(resources(), options);

    const auto text_input = [](std::string graft_name) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.graft = std::move(graft_name);
        return input;
    };
    const auto plain_prompt   = frontend.prepare(text_input(""));
    const auto grafted_prompt = frontend.prepare(text_input("product"));
    const auto& plain         = FrontendFactory::inspect(plain_prompt);
    const auto& grafted       = FrontendFactory::inspect(grafted_prompt);

    std::vector<ninfer::TokenId> expected = graft.tokens;
    expected.insert(expected.end(), plain.token_ids.begin(), plain.token_ids.end());
    int failures = check(grafted.token_ids == expected,
                         "grafted prompt is not the graft followed by the plain prompt");
    bool positions = true;
    for (int axis = 0; axis < 3; ++axis) {
        const auto shifted = grafted.position_axis(axis);
        const auto base    = plain.position_axis(axis);
        for (std::size_t i = 0; i < n; ++i) { positions &= shifted[i] == static_cast<int>(i); }
        for (std::size_t i = 0; i < base.size(); ++i) {
            positions &= shifted[n + i] == base[i] + static_cast<int>(n);
        }
    }
    failures += check(positions && grafted.rope_delta == plain.rope_delta,
                      "graft positions are not contiguous with the prompt");
    failures += check(grafted.identity.rewrite_checkpoint && plain.identity.rewrite_checkpoint &&
                          grafted.identity.rewrite_checkpoint->frontier ==
                              plain.identity.rewrite_checkpoint->frontier + n,
                      "rewrite checkpoint did not move past the graft");
    const auto& opportunities = grafted.context_cache.opportunities;
    failures += check(std::any_of(opportunities.begin(), opportunities.end(),
                                  [&](const auto& opportunity) {
                                      return opportunity.frontier == n &&
                                             opportunity.kind ==
                                                 ninfer::PromptCacheMarkerKind::SharedStablePrefix;
                                  }),
                      "the end of the graft is not offered as a shared prefix");
    failures += check(frontend.count_tokens(text_input("product")) ==
                          frontend.count_tokens(text_input("")) + n,
                      "token counting ignored the graft");
    bool unknown = false;
    try {
        (void)frontend.prepare(text_input("missing"));
    } catch (const std::invalid_argument&) { unknown = true; }
    failures += check(unknown, "an unknown graft name was accepted");

    // Vision spans and their M-RoPE positions move by the graft length too.
    auto image_plain   = image_input();
    auto image_grafted = image_input();
    image_grafted.options.graft = "product";
    const auto plain_image      = frontend.prepare(std::move(image_plain));
    const auto grafted_image    = frontend.prepare(std::move(image_grafted));
    const auto& plain_media     = FrontendFactory::inspect(plain_image);
    const auto& grafted_media   = FrontendFactory::inspect(grafted_image);
    bool media = grafted_media.vision_items.size() == plain_media.vision_items.size() &&
                 grafted_media.rope_delta == plain_media.rope_delta &&
                 grafted_media.token_types.size() == plain_media.token_types.size() + n;
    for (std::size_t item = 0; media && item < plain_media.vision_items.size(); ++item) {
        const auto& before = plain_media.vision_items[item].token_spans;
        const auto& after  = grafted_media.vision_items[item].token_spans;
        media &= before.size() == after.size();
        for (std::size_t span = 0; media && span < before.size(); ++span) {
            media &= after[span].begin == before[span].begin + n &&
                     after[span].count == before[span].count;
        }
    }
    for (int axis = 0; media && axis < 3; ++axis) {
        const auto shifted = grafted_media.position_axis(axis);
        const auto base    = plain_media.position_axis(axis);
        for (std::size_t i = 0; i < base.size(); ++i) {
            media &= shifted[n + i] == base[i] + static_cast<int>(n);
        }
    }
    failures += check(media, "graft did not shift Vision spans and positions");

    // The graft consumes context: a prompt that fits exactly without it no longer fits.
    ninfer::models::qwen3_5::FrontendOptions tight = options;
    tight.max_context =
        static_cast<std::uint32_t>(FrontendFactory::inspect(frontend.prepare(text_input("")))
                                       .token_ids.size());
    const Frontend tight_frontend = make_frontend(resources(), tight);
    failures += check(tight_frontend.prepare(text_input("")).summary().prompt_tokens ==
                          tight.max_context,
                      "tight frontend rejected the ungrafted prompt");
    failures += check(throws_context_length([&] { (void)tight_frontend.prepare(text_input("product")); }),
                      "grafted prompt beyond max_context was accepted");
    return failures;
}

// A direct graft is restored whole from a pinned slot, and the request's own frontiers must move
// past it while everything else about caching stays as for any other prompt: the graft is a root,
// not a reason to skip the cache. Its positions are told apart by token identity, so two grafts and
// a plain prompt can never share a prefix.
int test_direct_graft_context_cache() {
    using ninfer::models::qwen3_5::GraftKind;
    const auto make_graft = [](std::string name, std::vector<ninfer::TokenId> ids) {
        ninfer::models::qwen3_5::PromptGraft graft;
        graft.name            = std::move(name);
        graft.kind            = GraftKind::DirectKV;
        graft.n_slots         = static_cast<std::uint32_t>(ids.size());
        graft.placeholder_ids = std::move(ids);
        return graft;
    };
    const auto first  = make_graft("first", {101, 102, 103, 104, 105, 106});
    const auto second = make_graft("second", {201, 202, 203, 204, 205, 206});
    const std::size_t n = first.n_slots;
    ninfer::models::qwen3_5::FrontendOptions options;
    options.max_context = std::numeric_limits<std::uint32_t>::max();
    options.grafts      = {first, second};
    const Frontend frontend = make_frontend(resources(), options);

    const auto input = [](std::string graft_name) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.graft = std::move(graft_name);
        return input;
    };
    const auto plain_prompt  = frontend.prepare(input(""));
    const auto first_prompt  = frontend.prepare(input("first"));
    const auto second_prompt = frontend.prepare(input("second"));
    const auto& plain        = FrontendFactory::inspect(plain_prompt);
    const auto& grafted      = FrontendFactory::inspect(first_prompt);
    const auto& other        = FrontendFactory::inspect(second_prompt);

    int failures = check(grafted.graft_name == "first" && grafted.graft_frontier == n,
                         "direct graft prompt does not name its pinned slot");
    failures += check(grafted.identity.reusable,
                      "a direct graft request is excluded from the context cache");
    failures += check(grafted.token_ids.size() == plain.token_ids.size() + n &&
                          std::equal(first.placeholder_ids.begin(), first.placeholder_ids.end(),
                                     grafted.token_ids.begin()) &&
                          std::equal(plain.token_ids.begin(), plain.token_ids.end(),
                                     grafted.token_ids.begin() + n),
                      "direct graft prompt is not its placeholder ids followed by the plain prompt");
    failures += check(!std::equal(grafted.token_ids.begin(), grafted.token_ids.begin() + n,
                                  other.token_ids.begin()),
                      "two direct grafts share placeholder ids");
    failures += check(grafted.identity.rewrite_checkpoint && plain.identity.rewrite_checkpoint &&
                          grafted.identity.rewrite_checkpoint->frontier ==
                              plain.identity.rewrite_checkpoint->frontier + n,
                      "rewrite checkpoint did not move past the direct graft");
    failures += check(grafted.identity.rewrite_execution_frontiers.size() ==
                              plain.identity.rewrite_execution_frontiers.size() &&
                          std::equal(plain.identity.rewrite_execution_frontiers.begin(),
                                     plain.identity.rewrite_execution_frontiers.end(),
                                     grafted.identity.rewrite_execution_frontiers.begin(),
                                     [n](std::uint32_t before, std::uint32_t after) {
                                         return after == before + n;
                                     }),
                      "rewrite execution frontiers did not move past the direct graft");
    const auto& opportunities = grafted.context_cache.opportunities;
    failures += check(std::none_of(opportunities.begin(), opportunities.end(),
                                   [&](const auto& opportunity) { return opportunity.frontier <= n; }),
                      "a direct graft offered a capture inside its own restored positions");
    failures += check(grafted.context_cache.retention == plain.context_cache.retention &&
                          opportunities.size() == plain.context_cache.opportunities.size(),
                      "a direct graft changed the request's cache opportunities");
    failures += check(frontend.count_tokens(input("first")) == frontend.count_tokens(input("")) + n,
                      "token counting ignored the direct graft");
    return failures;
}

int test_text_and_image_prepare(const Frontend& frontend) {
    ninfer::ChatMessage text_message;
    text_message.role = ninfer::ChatRole::User;
    text_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput text_input;
    text_input.messages.push_back(std::move(text_message));
    auto text             = frontend.prepare(std::move(text_input));
    const auto& text_data = FrontendFactory::inspect(text);
    const std::vector<ninfer::TokenId> expected{248045,
                                                fixture_byte_token('u'),
                                                fixture_byte_token('s'),
                                                fixture_byte_token('e'),
                                                fixture_byte_token('r'),
                                                32,
                                                0,
                                                248046,
                                                32,
                                                248045,
                                                31,
                                                248068,
                                                32};
    int failures =
        check(text_data.token_ids == expected, "text frontend did not render/tokenize chat");
    failures += check(text_data.identity.rewrite_checkpoint &&
                          text_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          text_data.identity.rewrite_checkpoint->frontier == 9 &&
                          text_data.starts_in_reasoning && !text_data.has_media(),
                      "text frontend did not preserve prefix/thinking identity");
    failures +=
        check(text_data.position_axis(0).back() == 12 && text_data.position_axis(1).back() == 12 &&
                  text_data.position_axis(2).back() == 12,
              "text frontend did not construct axis-major positions");

    ninfer::ChatMessage preserved_message;
    preserved_message.role = ninfer::ChatRole::User;
    preserved_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput preserved_input;
    preserved_input.messages.push_back(std::move(preserved_message));
    preserved_input.options.preserve_thinking = true;
    const auto preserved_prompt               = frontend.prepare(std::move(preserved_input));
    const auto& preserved_data                = FrontendFactory::inspect(preserved_prompt);
    failures += check(preserved_data.identity.rewrite_checkpoint &&
                          preserved_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          preserved_data.identity.rewrite_checkpoint->frontier == 9 &&
                          preserved_data.identity.rewrite_checkpoint->frontier <
                              preserved_data.token_ids.size(),
                      "preserve-thinking prompt did not publish a pre-generation response "
                      "checkpoint");

    ninfer::ChatMessage nonthinking_message;
    nonthinking_message.role = ninfer::ChatRole::User;
    nonthinking_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput nonthinking_input;
    nonthinking_input.messages.push_back(std::move(nonthinking_message));
    nonthinking_input.options.preserve_thinking = true;
    nonthinking_input.options.enable_thinking   = false;
    const auto nonthinking_prompt               = frontend.prepare(std::move(nonthinking_input));
    const auto& nonthinking_data                = FrontendFactory::inspect(nonthinking_prompt);
    failures += check(nonthinking_data.identity.rewrite_checkpoint &&
                          nonthinking_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking_data.identity.rewrite_checkpoint->frontier == 9 &&
                          nonthinking_data.identity.rewrite_checkpoint->frontier <
                              nonthinking_data.token_ids.size() &&
                          !nonthinking_data.starts_in_reasoning,
                      "non-thinking prompt did not publish a pre-generation response checkpoint");

    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage image_message;
    image_message.role = ninfer::ChatRole::User;
    image_message.parts.push_back(std::move(image));
    ninfer::PromptInput image_input;
    image_input.messages.push_back(std::move(image_message));
    image_input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .after_message_count      = 1,
        .kind                     = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
        .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = 1,
    });
    auto prepared             = frontend.prepare(std::move(image_input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    failures += check(prepared_data.has_media() && prepared_data.vision_items.size() == 1,
                      "image frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "image frontend grid/patch/placeholder geometry is incorrect");
        if (!item.token_spans.empty()) {
            const std::size_t span = item.token_spans.front().begin;
            failures += check(
                prepared_data.position_axis(0)[span] == prepared_data.position_axis(1)[span] &&
                    prepared_data.position_axis(1)[span] == prepared_data.position_axis(2)[span] &&
                    prepared_data.position_axis(1)[span + 2] ==
                        prepared_data.position_axis(1)[span] + 1 &&
                    prepared_data.position_axis(2)[span + 1] ==
                        prepared_data.position_axis(2)[span] + 1,
                "image frontend MRoPE positions are incorrect");
        }
    }
    const std::span<const std::uint16_t> image_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        image_patches.size() == 16 * 1536 && prepared_data.prepare.raw_patches == 16 &&
            prepared_data.prepare.vision_tokens == 4 && prepared_data.identity.reusable &&
            prepared_data.identity.rewrite_checkpoint &&
            prepared_data.identity.rewrite_checkpoint->kind ==
                ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
            prepared_data.identity.rewrite_checkpoint->frontier < prepared_data.token_ids.size(),
        "image frontend did not own the expected patch payload and identity");
    if (!prepared_data.vision_items.empty() &&
        !prepared_data.vision_items.front().token_spans.empty()) {
        const auto span            = prepared_data.vision_items.front().token_spans.front();
        const auto explicit_marker = std::find_if(
            prepared_data.context_cache.opportunities.begin(),
            prepared_data.context_cache.opportunities.end(), [](const auto& opportunity) {
                return ninfer::has_shared_candidate_evidence(
                    opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
            });
        // The boundary after the picture, the message's last part, follows its <|vision_end|>.
        failures += check(explicit_marker != prepared_data.context_cache.opportunities.end() &&
                              span.begin + span.count < prepared_data.token_ids.size() &&
                              prepared_data.token_ids[span.begin + span.count] == 248054 &&
                              explicit_marker->frontier == span.begin + span.count + 1,
                          "a boundary after a picture did not follow its <|vision_end|>");
    }
    if (image_patches.size() == 16 * 1536) {
        failures += check(image_patches[0] == bf16_bits(-1.0F) &&
                              image_patches[1] == bf16_bits(1.0F / 127.5F - 1.0F) &&
                              image_patches[256] == bf16_bits(-1.0F) &&
                              image_patches[1536] == bf16_bits(16.0F / 127.5F - 1.0F),
                          "image frontend patch normalization/order is incorrect");
    }
    return failures;
}

int test_template_media_contract() {
    int failures = 0;
    for (const char* source : {"<|image_pad|>", "<|vision_start|><|image_pad|><|vision_end|>"}) {
        failures += check(throws_invalid_argument([&] {
                              (void)fi::CompiledChatTemplate::resolve(source).render(
                                  {chat_message(ninfer::ChatRole::User, "hello")});
                          }),
                          "invalid template-authored media controls were accepted");
    }
    const auto missing =
        make_frontend(resources("{% for m in messages %}{{ m.role }}{% endfor %}"));
    failures += check(throws_invalid_argument([&] { (void)missing.prepare(image_input()); }),
                      "a template that omits an input image was accepted");
    const auto wrong_type = make_frontend(resources("<|vision_start|><|video_pad|><|vision_end|>"));
    failures += check(throws_invalid_argument([&] { (void)wrong_type.prepare(image_input()); }),
                      "template media type mismatch was accepted");
    const auto frontend = make_frontend(resources());
    auto input          = image_input();
    const ninfer::MessagePart quoted{
        .text = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|>"};
    input.messages.front().parts.insert(input.messages.front().parts.begin(), quoted);
    input.messages.front().parts.push_back(quoted);
    const auto prepared = frontend.prepare(input);
    const auto& data    = FrontendFactory::inspect(prepared);
    failures +=
        check(data.vision_items.size() == 1 && data.prepare.vision_tokens == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248053) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248054) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248057) == 0 &&
                  frontend.count_tokens(input) == data.token_ids.size(),
              "literal media markers interfered with real image expansion or token counting");
    return failures;
}

int test_image_resize_merged_token_limit() {
    auto owned                      = resources();
    auto config                     = nlohmann::json::parse(owned.preprocessor_config_json);
    config["size"]["shortest_edge"] = 64 * 32 * 32;
    owned.preprocessor_config_json  = config.dump();
    const auto frontend = make_frontend(owned, FrontendOptions{.vision_max_merged_tokens = 64});

    struct Case {
        int width, height, merged_columns, merged_rows;
    };

    int failures = 0;
    for (const Case c :
         {Case{4096, 32, 64, 1}, Case{32, 4096, 1, 64}, Case{256, 256, 8, 8}, Case{96, 64, 9, 6}}) {
        auto input          = image_text_input(block_ppm(c.width, c.height, 127), {}, "grid.ppm");
        const auto count    = frontend.count_tokens(input);
        const auto prepared = frontend.prepare(std::move(input));
        const auto& data    = FrontendFactory::inspect(prepared);
        const auto& grid    = data.vision_items.at(0).grid;
        const auto message = "incorrect Vision grid or token count for " + std::to_string(c.width) +
                             "x" + std::to_string(c.height);
        failures += check(grid.width == 2 * c.merged_columns && grid.height == 2 * c.merged_rows &&
                              data.prepare.vision_tokens ==
                                  std::uint64_t(c.merged_columns * c.merged_rows) &&
                              count == data.token_ids.size(),
                          message.c_str());
    }
    return failures;
}

// A conversation whose images take more tokens than the context is counted, as a text is, though it
// cannot run.
int test_count_past_the_context() {
    const auto images = [] {
        auto input = image_text_input(block_ppm(256, 256, 127), {}, "a.ppm");
        for (int i = 0; i < 3; ++i) {
            input.messages.front().parts.push_back(input.messages.front().parts.front());
        }
        return input;
    };
    const auto wide   = make_frontend(resources());
    const auto narrow = make_frontend(resources(), FrontendOptions{.max_context = 128});
    int failures      = check(narrow.count_tokens(images()) == wide.count_tokens(images()),
                              "images past the context were not counted");
    bool refused      = false;
    try {
        (void)narrow.prepare(images());
    } catch (const std::exception&) { refused = true; }
    failures += check(refused, "images past the context were prepared");
    return failures;
}

int test_image_resize_rejection_policy() {
    FrontendResources owned = resources();
    owned.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":1048576}})";
    const Frontend frontend = make_frontend(owned);

    ninfer::PromptInput small = image_input();
    small.messages[0].parts[0].media.image_resize_policy =
        ninfer::ImageResizePolicy::RejectOversized;
    int failures = check(frontend.count_tokens(std::move(small)) != 0,
                         "oversized_image=error rejected an image that needed no downsize");

    ninfer::PromptInput oversized =
        image_text_input(block_ppm(2048, 1024, 127), {}, "oversized.ppm");
    oversized.messages[0].parts[0].media.image_resize_policy =
        ninfer::ImageResizePolicy::RejectOversized;
    try {
        (void)frontend.count_tokens(std::move(oversized));
        failures += check(false, "oversized_image=error allowed a required Vision downsize");
    } catch (const ninfer::RequestError& error) {
        failures += check(error.kind() == ninfer::RequestErrorKind::InvalidMedia,
                          "oversized_image=error used the wrong request-error classification");
    }
    return failures;
}

int test_trimmed_source_cache_boundaries() {
    struct Case {
        std::vector<std::string> parts;
        std::size_t marked_part;
        std::string expression;
        std::optional<std::string> prefix;
    };

    const std::vector<Case> cases{
        {{"policy\n"}, 1, "m.content|trim", "policy"},
        {{"\u3000policy\u00a0\r\n"}, 1, "m.content|trim", "policy"},
        {{" \t"}, 1, "m.content|trim", ""},
        {{" \t", "policy\n"}, 1, "m.content|trim", ""},
        {{"policy ", "\t\n"}, 1, "m.content|trim", "policy"},
        {{"stable\n", "dynamic\n"}, 1, "m.content|trim", "stable\n"},
        {{"policy", "\n"}, 2, "m.content|trim", "policy"},
        {{"  policy\n"}, 1, "norm(m.content)", "policy"},
        {{"  policy\n"}, 1, "(' ' ~ m.content ~ ' ')|trim", "policy"},
        {{"policy\n"}, 1, "(m.content|trim) ~ ' suffix'", "policy"},
        {{"xxpolicyxx"}, 1, "m.content.rstrip('x').lstrip('x')", "policy"},
        {{"policy\n"}, 1, "(m.content|trim).rstrip('y')", "polic"},
        {{"policy\n"}, 1, "(m.content|trim)[1:]", "olicy"},
        {{" straße\n"}, 1, "m.content|trim|upper", "STRASSE"},
        {{"x\n"}, 1, "(m.content|trim) ~ 'y'", std::nullopt},
        {{"policy\n"}, 1, "(m.content|trim) ~ '/' ~ (m.content|trim)", std::nullopt},
        {{"policy\n"}, 1, "(m.content|trim)[:-1]", std::nullopt},
        {{"policy\n"}, 1, "m.content[:-1]", std::nullopt},
        {{"policy\n"}, 1, "m.content|trim|tojson", std::nullopt},
        {{"policy\n"}, 1, "'omitted'", std::nullopt},
    };
    int failures = 0;
    for (const auto& item : cases) {
        auto source = resources("{% macro norm(x) %}{{ x|trim }}{% endmacro %}"
                                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ " +
                                item.expression +
                                " }}<|im_end|>\n{% endfor %}"
                                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
        // A trimmed source endpoint can become the interior of an ordinary BPE token.
        auto tokenizer_json                    = nlohmann::json::parse(source.tokenizer_json);
        tokenizer_json["model"]["vocab"]["xy"] = 2003;
        tokenizer_json["model"]["merges"]      = nlohmann::json::array({{"x", "y"}});
        source.tokenizer_json                  = tokenizer_json.dump();
        const fi::Tokenizer tokenizer(
            {source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json});
        const auto frontend = make_frontend(source, false);
        for (const auto role : {ninfer::ChatRole::System, ninfer::ChatRole::User}) {
            ninfer::PromptInput input;
            ninfer::ChatMessage marked;
            marked.role            = role;
            std::size_t source_end = 0;
            for (std::size_t i = 0; i < item.parts.size(); ++i) {
                marked.parts.push_back({.text = item.parts[i]});
                if (i < item.marked_part) source_end += item.parts[i].size();
            }
            input.messages.push_back(std::move(marked));
            ninfer::ChatMessage suffix;
            suffix.role = ninfer::ChatRole::User;
            suffix.parts.push_back({.text = "question"});
            input.messages.push_back(std::move(suffix));
            input.context_cache.allow_engine_automatic_shared_prefixes = false;
            ninfer::PromptCacheMarker marker;
            marker.kind     = ninfer::PromptCacheMarkerKind::SharedStablePrefix;
            marker.evidence = ninfer::SharedCandidateEvidence::ExplicitBoundary;
            if (role == ninfer::ChatRole::System) {
                marker.location = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary;
                marker.leading_instruction_bytes = static_cast<std::uint32_t>(source_end);
            } else {
                marker.location            = ninfer::PromptCacheMarkerLocation::MessagePartBoundary;
                marker.after_message_count = 1;
                marker.after_message_part_count = static_cast<std::uint32_t>(item.marked_part);
            }
            input.context_cache.markers.push_back(marker);
            const auto prepared       = frontend.prepare(input);
            const auto& data          = FrontendFactory::inspect(prepared);
            const auto& opportunities = data.context_cache.opportunities;
            if (item.prefix) {
                const std::string expected =
                    "<|im_start|>" +
                    std::string(role == ninfer::ChatRole::System ? "system" : "user") + "\n" +
                    *item.prefix;
                const bool matches =
                    opportunities.size() == 1 &&
                    opportunities[0].frontier < data.token_ids.size() &&
                    tokenizer.decode(std::span(data.token_ids).first(opportunities[0].frontier)) ==
                        expected;
                if (!matches) {
                    std::cerr << "expression=" << item.expression
                              << " role=" << (role == ninfer::ChatRole::System ? "system" : "user")
                              << " failed to preserve the trimmed source boundary\n";
                }
                failures += check(
                    matches, "trimmed source marker did not resolve to the expected token prefix");
            } else {
                failures +=
                    check(opportunities.empty(),
                          "ambiguous or omitted source boundary created a cache opportunity");
            }
            input.context_cache.markers.clear();
            const auto plain = frontend.prepare(std::move(input));
            failures += check(data.token_ids == FrontendFactory::inspect(plain).token_ids,
                              "cache boundary metadata changed the rendered token sequence");
        }
    }
    return failures;
}

int test_explicit_leading_instruction_cache_boundary() {
    const Frontend frontend           = make_frontend(resources(), false);
    constexpr std::string_view stable = "stable cache section.";
    ninfer::ChatMessage system;
    system.role = ninfer::ChatRole::System;
    system.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::string(stable), .media = {}});
    system.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "\ndynamic working directory", .media = {}});
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "question", .media = {}});

    ninfer::PromptInput input;
    input.messages.push_back(std::move(system));
    input.messages.push_back(std::move(user));
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .kind                      = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .location                  = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary,
        .leading_instruction_bytes = static_cast<std::uint32_t>(stable.size()),
    });

    const auto prepared        = frontend.prepare(std::move(input));
    const auto& data           = FrontendFactory::inspect(prepared);
    const auto explicit_marker = std::find_if(
        data.context_cache.opportunities.begin(), data.context_cache.opportunities.end(),
        [](const auto& opportunity) {
            return ninfer::has_shared_candidate_evidence(
                opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
        });
    return check(explicit_marker != data.context_cache.opportunities.end() &&
                     explicit_marker->kind == ninfer::PromptCacheMarkerKind::SharedStablePrefix &&
                     explicit_marker->frontier != 0 &&
                     explicit_marker->frontier < data.token_ids.size(),
                 "explicit leading-system cache boundary was lost or shadowed by the automatic "
                 "full-system marker");
}

int test_engine_automatic_long_anchor_opportunities() {
    FrontendOptions options;
    options.vision_enabled         = false;
    options.max_context            = std::numeric_limits<std::uint32_t>::max();
    options.automatic_long_anchors = 2;
    const Frontend frontend        = make_frontend(resources(), options);

    const auto user_message = [](std::string_view text) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = std::string(text), .media = {}});
        return message;
    };
    auto input = [&](std::initializer_list<std::string_view> turns) {
        ninfer::PromptInput prompt;
        for (std::string_view turn : turns) { prompt.messages.push_back(user_message(turn)); }
        prompt.options.enable_thinking = false;
        return prompt;
    };
    auto anchor_frontiers = [](const ninfer::models::qwen3_5::PreparedPromptData& data) {
        std::vector<std::uint32_t> frontiers;
        for (const auto& opportunity : data.context_cache.opportunities) {
            if (opportunity.kind == ninfer::PromptCacheMarkerKind::PrivateLongAnchor) {
                frontiers.push_back(opportunity.frontier);
            }
        }
        // Synthesis visits the boundaries deepest first; compare as an ordered set.
        std::sort(frontiers.begin(), frontiers.end());
        return frontiers;
    };

    int failures        = 0;
    const auto prepared = frontend.prepare(
        input({"first message body", "second message body", "third message body"}));
    const auto& data   = FrontendFactory::inspect(prepared);
    const auto anchors = anchor_frontiers(data);
    for (const auto& opportunity : data.context_cache.opportunities) {
        if (opportunity.kind != ninfer::PromptCacheMarkerKind::PrivateLongAnchor) { continue; }
        failures += check(
            ninfer::has_shared_candidate_evidence(
                opportunity.evidence, ninfer::SharedCandidateEvidence::EngineStructural) &&
                !ninfer::has_shared_candidate_evidence(
                    opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary) &&
                opportunity.frontier > 0 && opportunity.frontier < data.token_ids.size(),
            "engine automatic long anchor is not a structural interior message boundary");
    }
    failures += check(anchors.size() == 2 && anchors.front() < anchors.back(),
                      "engine did not anchor the last two message boundaries in order");
    if (anchors.size() == 2) {
        // The first anchored boundary is after the second message: the full prompt and the
        // two-message preparation share exactly that prefix.
        const auto truncated =
            frontend.prepare(input({"first message body", "second message body"}));
        const auto& truncated_data   = FrontendFactory::inspect(truncated);
        const std::uint32_t boundary = anchors.front();
        failures += check(boundary < truncated_data.token_ids.size() &&
                              std::equal(data.token_ids.begin(),
                                         data.token_ids.begin() + std::ptrdiff_t(boundary),
                                         truncated_data.token_ids.begin()),
                          "first engine long anchor is not the second message boundary");
        if (data.identity.rewrite_checkpoint) {
            failures += check(anchors.back() == data.identity.rewrite_checkpoint->frontier,
                              "last engine long anchor is not the final message boundary");
        }
    }

    if (anchors.size() == 2) {
        // An explicit marker at an engine boundary takes over that frontier instead of adding
        // a duplicate; the remaining engine boundary is still synthesized.
        auto marked = input({"first message body", "second message body", "third message body"});
        marked.context_cache.markers.push_back(ninfer::PromptCacheMarker{
            .after_message_count = 2,
            .kind                = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
            .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
        });
        const auto marked_prepared = frontend.prepare(std::move(marked));
        const auto& marked_data    = FrontendFactory::inspect(marked_prepared);
        const auto marked_anchors  = anchor_frontiers(marked_data);
        const auto explicit_at     = std::find_if(
            marked_data.context_cache.opportunities.begin(),
            marked_data.context_cache.opportunities.end(), [&](const auto& opportunity) {
                return opportunity.kind == ninfer::PromptCacheMarkerKind::PrivateLongAnchor &&
                       opportunity.frontier == anchors.front() &&
                       ninfer::has_shared_candidate_evidence(
                           opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
            });
        failures +=
            check(marked_anchors == anchors &&
                      explicit_at != marked_data.context_cache.opportunities.end(),
                  "an explicit marker at an engine boundary did not take over that frontier");
    }

    FrontendOptions disabled        = options;
    disabled.automatic_long_anchors = 0;
    const Frontend plain_frontend   = make_frontend(resources(), disabled);
    const auto plain_prepared       = plain_frontend.prepare(
        input({"first message body", "second message body", "third message body"}));
    const auto& plain_data = FrontendFactory::inspect(plain_prepared);
    failures += check(anchor_frontiers(plain_data).empty(),
                      "long anchors were synthesized with a zero capacity");
    return failures;
}

int test_progress_anchors() {
    // One long user message: it has no interior message boundary, so every anchor comes from the
    // stride alone, at each multiple strictly inside the prompt.
    const auto anchors = [](std::uint32_t stride, std::size_t* token_count) {
        FrontendOptions options;
        options.vision_enabled         = false;
        options.max_context            = std::numeric_limits<std::uint32_t>::max();
        options.progress_anchor_tokens = stride;
        const Frontend frontend        = make_frontend(resources(), options);
        ninfer::PromptInput input;
        std::string text;
        for (int index = 0; index < 1500; ++index) { text += "alpha "; }
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
        input.messages.push_back(std::move(message));
        input.options.enable_thinking = false;
        const auto prepared           = frontend.prepare(std::move(input));
        const auto& data              = FrontendFactory::inspect(prepared);
        *token_count                  = data.token_ids.size();
        std::vector<std::uint32_t> frontiers;
        for (const auto& opportunity : data.context_cache.opportunities) {
            if (opportunity.kind == ninfer::PromptCacheMarkerKind::PrivateLongAnchor) {
                frontiers.push_back(opportunity.frontier);
            }
        }
        std::sort(frontiers.begin(), frontiers.end());
        return frontiers;
    };

    int failures       = 0;
    std::size_t tokens = 0;
    failures += check(anchors(0, &tokens).empty(), "progress anchors were proposed while disabled");
    const std::vector<std::uint32_t> placed = anchors(256, &tokens);
    std::vector<std::uint32_t> expected;
    for (std::uint32_t frontier = 256; frontier < tokens; frontier += 256) {
        expected.push_back(frontier);
    }
    failures += check(tokens > 1024 && placed == expected,
                      "progress anchors are not every multiple of the stride inside the prompt");
    bool rejected = false;
    try {
        (void)anchors(ninfer::kMinimumProgressAnchorTokens - 1U, &tokens);
    } catch (const std::invalid_argument&) { rejected = true; }
    failures += check(rejected, "a progress-anchor stride below the minimum was accepted");

    // A progress anchor that lands on a frontier already carried as an opportunity is not added a
    // second time: the stride is set to an explicit marker's own frontier.
    const auto marked = [](std::uint32_t stride) {
        FrontendOptions options;
        options.vision_enabled         = false;
        options.max_context            = std::numeric_limits<std::uint32_t>::max();
        options.progress_anchor_tokens = stride;
        const Frontend frontend        = make_frontend(resources(), options);
        ninfer::PromptInput input;
        std::string text;
        for (int index = 0; index < 1500; ++index) { text += "alpha "; }
        for (const auto& [role, body] :
             {std::pair{ninfer::ChatRole::User, text},
              std::pair{ninfer::ChatRole::Assistant, std::string("noted")},
              std::pair{ninfer::ChatRole::User, std::string("next")}}) {
            ninfer::ChatMessage message;
            message.role = role;
            message.parts.push_back(ninfer::MessagePart{
                .kind = ninfer::MessagePartKind::Text, .text = body, .media = {}});
            input.messages.push_back(std::move(message));
        }
        input.options.enable_thinking = false;
        input.context_cache.markers.push_back(ninfer::PromptCacheMarker{.after_message_count = 1});
        const auto prepared           = frontend.prepare(std::move(input));
        const auto& data              = FrontendFactory::inspect(prepared);
        std::uint32_t marker_frontier = 0;
        std::vector<std::uint32_t> frontiers;
        for (const auto& opportunity : data.context_cache.opportunities) {
            frontiers.push_back(opportunity.frontier);
            if (ninfer::has_shared_candidate_evidence(
                    opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary)) {
                marker_frontier = opportunity.frontier;
            }
        }
        return std::pair{marker_frontier, frontiers};
    };
    const std::uint32_t marker_frontier = marked(0).first;
    const auto [same_frontier, frontiers] =
        marked(std::max(marker_frontier, ninfer::kMinimumProgressAnchorTokens));
    failures += check(marker_frontier >= ninfer::kMinimumProgressAnchorTokens &&
                          same_frontier == marker_frontier &&
                          std::count(frontiers.begin(), frontiers.end(), marker_frontier) == 1,
                      "a progress anchor duplicated an explicit marker's frontier");
    return failures;
}

int test_engine_automatic_long_anchor_spacing() {
    // With a spacing S, walking back from the prompt end a boundary joins the anchor grid only
    // when it lies at least S * 2^k below the previous grid point (k = anchors already placed).
    // Oracle: the unspaced run anchors every interior boundary; the spaced run must equal the
    // greedy selection over those boundaries.
    const auto make = [](std::uint32_t spacing) {
        FrontendOptions options;
        options.vision_enabled                 = false;
        options.max_context                    = std::numeric_limits<std::uint32_t>::max();
        options.automatic_long_anchors         = 16;
        options.long_anchor_min_spacing_tokens = spacing;
        return make_frontend(resources(), options);
    };
    const auto prompt = [] {
        ninfer::PromptInput input;
        std::string long_text;
        for (int index = 0; index < 200; ++index) { long_text += "alpha "; }
        const std::array<std::string, 9> turns{
            long_text,    "short one",  "short two", std::string(120, 'b'), "short three",
            "short four", "short five", "short six", "final question"};
        for (const std::string& text : turns) {
            ninfer::ChatMessage message;
            message.role = ninfer::ChatRole::User;
            message.parts.push_back(ninfer::MessagePart{
                .kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
            input.messages.push_back(std::move(message));
        }
        input.options.enable_thinking = false;
        return input;
    };
    const auto anchors_of = [](const ninfer::models::qwen3_5::PreparedPromptData& data) {
        std::vector<std::uint32_t> frontiers;
        for (const auto& opportunity : data.context_cache.opportunities) {
            if (opportunity.kind == ninfer::PromptCacheMarkerKind::PrivateLongAnchor) {
                frontiers.push_back(opportunity.frontier);
            }
        }
        std::sort(frontiers.begin(), frontiers.end());
        return frontiers;
    };

    int failures                                = 0;
    const Frontend unspaced_frontend            = make(0);
    const auto unspaced                         = unspaced_frontend.prepare(prompt());
    const auto& unspaced_data                   = FrontendFactory::inspect(unspaced);
    const std::vector<std::uint32_t> boundaries = anchors_of(unspaced_data);
    failures +=
        check(boundaries.size() >= 8, "unspaced run did not anchor every interior boundary");

    constexpr std::uint32_t kSpacing = 8;
    std::vector<std::uint32_t> expected;
    std::uint32_t grid_point = static_cast<std::uint32_t>(unspaced_data.token_ids.size());
    std::uint64_t spacing    = kSpacing;
    for (auto it = boundaries.rbegin(); it != boundaries.rend(); ++it) {
        if (grid_point - *it < spacing) { continue; }
        expected.push_back(*it);
        grid_point = *it;
        spacing *= 2U;
    }
    std::sort(expected.begin(), expected.end());

    const Frontend spaced_frontend           = make(kSpacing);
    const auto spaced                        = spaced_frontend.prepare(prompt());
    const std::vector<std::uint32_t> anchors = anchors_of(FrontendFactory::inspect(spaced));
    failures += check(anchors == expected,
                      "spaced anchors do not follow the geometric grid from the prompt end");
    // The prompt is a few hundred tokens and the spacing reaches 8 * 2^8 tokens within nine
    // anchors, so the grid must skip some of the short tail messages.
    failures += check(!anchors.empty() && anchors.size() < boundaries.size(),
                      "spacing did not thin the anchor grid");
    return failures;
}

int test_media_admission_uses_aggregate_resources(const Frontend& frontend) {
    constexpr std::size_t kMediaItems     = 17;
    const std::vector<std::uint8_t> bytes = gradient_ppm();
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    for (std::size_t index = 0; index < kMediaItems; ++index) {
        ninfer::OwnedMedia media;
        media.kind        = ninfer::MediaKind::Image;
        media.bytes       = bytes;
        media.media_type  = "image/x-portable-pixmap";
        media.source_name = "aggregate-" + std::to_string(index) + ".ppm";
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Media, .text = {}, .media = std::move(media)});
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    int failures        = check(data.prepare.media_items == kMediaItems &&
                                    data.prepare.media_bytes == kMediaItems * bytes.size() &&
                                    data.prepare.raw_patches == kMediaItems * 16 &&
                                    data.prepare.vision_tokens == kMediaItems * 4 &&
                                    data.vision_items.size() == kMediaItems,
                                "frontend retained an item-count admission limit");

    fi::ProcessorOptions options;
    options.max_encoded_media_bytes = bytes.size() * 2 - 1;
    auto cache = std::make_shared<fi::MediaPreprocessCache>(ninfer::kDefaultMediaCacheBytes,
                                                            ninfer::kDefaultMediaLiveBytes);
    fi::Processor processor(fixture_tokenizer(), thinking_toggle_template(), options,
                            std::move(cache));
    fi::ChatMessage internal_message;
    internal_message.role = ninfer::ChatRole::User;
    for (std::size_t index = 0; index < 2; ++index) {
        internal_message.parts.push_back(
            fi::ChatPart::image(fi::MediaData{.bytes       = bytes,
                                              .media_type  = "image/x-portable-pixmap",
                                              .source_name = "byte-budget.ppm"}));
    }
    failures += check(throws_processor_budget([&] {
                          (void)processor.process(std::vector<fi::ChatMessage>{internal_message});
                      }),
                      "processor did not enforce the aggregate encoded-media byte budget");
    return failures;
}

int test_multimodal_prompt_over_removed_32k_cap(const Frontend& frontend) {
    const std::string long_text(40'000, 'x');
    const ninfer::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted =
        frontend.count_tokens(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const ninfer::MediaCacheSummary after_count = frontend.media_cache_summary();
    const auto prepared =
        frontend.prepare(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(counted > 32'768 && data.token_ids.size() == counted,
                         "multimodal prompt retained the removed 32K frontend token cap");
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "multimodal token counting mutated the prepared-media cache");
    failures += check(data.has_media() && data.vision_items.size() == 1,
                      "long multimodal prompt lost its Vision item");
    return failures;
}

ninfer::PromptInput repeated_image_input(const std::vector<std::uint8_t>& bytes, std::size_t count) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    for (std::size_t index = 0; index < count; ++index) {
        ninfer::OwnedMedia media;
        media.kind        = ninfer::MediaKind::Image;
        media.bytes       = bytes;
        media.media_type  = "image/x-portable-pixmap";
        media.source_name = "repeated-" + std::to_string(index) + ".ppm";
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Media, .text = {}, .media = std::move(media)});
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

template <typename Callable>
bool throws_media_budget(Callable&& callable) {
    try {
        callable();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::MediaBudgetExceeded;
    }
    return false;
}

// A prompt's media are bounded by its context and the media live-byte capacity, not by a fixed
// merged-token envelope (#639): eleven images of 3,072 merged tokens (33,792 in all, 36 MiB of
// patches each) prepare, and past --media-live-mib the same images are a media budget refusal.
int test_prompt_media_past_32k_merged_tokens() {
    const std::vector<std::uint8_t> bytes = block_ppm(2048, 1536, 113);
    const Frontend frontend               = make_frontend(resources());
    const auto prepared                   = frontend.prepare(repeated_image_input(bytes, 11));
    const auto& data                      = FrontendFactory::inspect(prepared);
    int failures = check(data.prepare.vision_tokens == 11 * 3'072 && data.vision_items.size() == 11,
                         "a prompt over 32,768 merged media tokens was refused");

    FrontendOptions tight;
    tight.vision_enabled   = true;
    tight.max_context      = std::numeric_limits<std::uint32_t>::max();
    tight.media_live_bytes = 240ULL << 20;
    const Frontend tight_frontend = make_frontend(resources(), tight);
    failures += check(FrontendFactory::inspect(tight_frontend.prepare(repeated_image_input(bytes, 6)))
                              .vision_items.size() == 6,
                      "six images (216 MiB of patches) did not fit a 240 MiB live-byte capacity");
    failures += check(throws_media_budget(
                          [&] { (void)tight_frontend.prepare(repeated_image_input(bytes, 7)); }),
                      "seven images (252 MiB of patches) were not refused at 240 MiB");

    FrontendOptions below = tight;
    below.media_live_bytes = 128ULL << 20;
    bool refused           = false;
    try {
        (void)make_frontend(resources(), below);
    } catch (const std::invalid_argument&) { refused = true; }
    failures += check(refused, "a live-byte capacity below one 16,384-token item was accepted");
    return failures;
}

// Requests preparing media hold their bytes of the live-byte capacity in arrival order: one that
// does not fit beside the held bytes waits until they are released, and one larger than the
// capacity takes all of it.
template <typename Callable>
bool expires_waiting(Callable&& callable) {
    try {
        callable();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::QueueTimeout;
    }
    return false;
}

int test_media_preparation_gate_holds_bytes() {
    const fi::MediaPreprocessCache cache(0, 4ULL << 20, 1);
    const auto soon = [] {
        return ninfer::PreparationControl{.deadline = std::chrono::steady_clock::now() +
                                                      std::chrono::milliseconds(50)};
    };
    auto first   = cache.acquire_request(soon(), 3ULL << 20);
    auto beside  = cache.acquire_request(soon(), 1ULL << 20);
    int failures = check(expires_waiting([&] { (void)cache.acquire_request(soon(), 2ULL << 20); }),
                         "a request was admitted past the held media bytes");
    first.reset();
    auto second = cache.acquire_request(soon(), 2ULL << 20);
    beside.reset();
    second.reset();
    auto whole = cache.acquire_request(soon(), 64ULL << 20);
    failures += check(expires_waiting([&] { (void)cache.acquire_request(soon(), 1); }),
                      "a request was admitted beside one holding the whole capacity");
    // A prompt without media does not wait behind a request that waits for media bytes.
    std::thread waiting([&] {
        (void)expires_waiting([&] {
            (void)cache.acquire_request(
                ninfer::PreparationControl{.deadline = std::chrono::steady_clock::now() +
                                                       std::chrono::milliseconds(400)},
                1ULL << 20);
        });
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    failures += check(!expires_waiting([&] { (void)cache.acquire_request(soon(), 0); }),
                      "a prompt without media waited behind a request for media bytes");
    waiting.join();
    whole.reset();
    auto last = cache.acquire_request(soon(), 1);
    return failures;
}

int test_attention_pairs_are_diagnostic(const Frontend& frontend) {
    constexpr std::uint64_t kRemovedAttentionPairLimit = 128ULL * 1024ULL * 1024ULL;
    const auto prepared =
        frontend.prepare(image_text_input(block_ppm(2048, 1536, 127), {}, "large-grid.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(data.prepare.attention_pairs > kRemovedAttentionPairLimit,
                         "test image did not exceed the removed attention-pair threshold");
    failures += check(data.prepare.raw_patches == 12'288 && data.prepare.vision_tokens == 3'072 &&
                          data.vision_items.size() == 1,
                      "large image did not retain its expected Vision geometry");
    return failures;
}

// OpenAI's low image detail bounds an image at 256 merged Vision tokens; the same bytes at full
// detail keep their own prepared media, and counting agrees with preparation.
int test_low_image_detail(const Frontend& frontend) {
    const auto bytes = block_ppm(2048, 1536, 91);
    auto low         = image_text_input(bytes, {}, "low-detail.ppm");
    low.messages[0].parts[0].media.image_detail = ninfer::ImageDetail::Low;
    const std::size_t low_count = frontend.count_tokens(low);
    const auto low_prepared     = frontend.prepare(std::move(low));
    const auto& low_data        = FrontendFactory::inspect(low_prepared);
    int failures                = check(
        low_data.vision_items.size() == 1 && low_data.prepare.vision_tokens > 0 &&
            low_data.prepare.vision_tokens <= 256 && low_count == low_data.token_ids.size(),
        "a low-detail image was not bounded at 256 Vision tokens");
    for (const auto detail : {ninfer::ImageDetail::Auto, ninfer::ImageDetail::High}) {
        auto full                                    = image_text_input(bytes, {}, "full.ppm");
        full.messages[0].parts[0].media.image_detail = detail;
        const auto full_prepared                     = frontend.prepare(std::move(full));
        const auto& full_data                        = FrontendFactory::inspect(full_prepared);
        failures += check(full_data.prepare.vision_tokens == 3'072 &&
                              full_data.vision_items.front().content_digest !=
                                  low_data.vision_items.front().content_digest,
                          "full detail reused the low-detail preparation of the same bytes");
    }
    return failures;
}

int test_read_continuation(const Frontend& frontend) {
    auto input = image_text_input(block_ppm(128, 96, 91), "Locate the button.", "read.ppm");
    input.options.speculative_drafting = false;
    auto prompt                        = frontend.prepare(std::move(input));
    const auto before                  = FrontendFactory::inspect(prompt);
    const auto suffix                  = frontend.tokenize_text("01", false);
    prompt                             = frontend.append_read_tokens(std::move(prompt), suffix);
    const auto& after                  = FrontendFactory::inspect(prompt);
    const auto old_size                = before.token_ids.size();
    const auto size                    = old_size + suffix.size();
    int failures =
        check(after.token_ids.size() == size && after.has_media() &&
                  after.media_payloads == before.media_payloads &&
                  after.rope_delta == before.rope_delta &&
                  after.vision_items.front().content_digest ==
                      before.vision_items.front().content_digest &&
                  after.lora_key == before.lora_key &&
                  after.context_cache.retention == before.context_cache.retention &&
                  after.context_cache.opportunities == before.context_cache.opportunities &&
                  after.ngram_archive_sources.empty() && !after.ngram_index,
              "a label continuation discarded its image or cache identity");
    bool positions = true;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < old_size; ++i) {
            positions &= after.positions[axis * size + i] == before.positions[axis * old_size + i];
        }
        for (std::size_t i = old_size; i < size; ++i) {
            positions &=
                after.positions[axis * size + i] == static_cast<int>(i) + before.rope_delta &&
                after.token_types[i] == 0 && after.token_ids[i] == suffix[i - old_size];
        }
    }
    failures += check(positions, "a label continuation lost image mRoPE positions");
    bool refused = false;
    try {
        const std::vector<ninfer::TokenId> invalid{-1};
        (void)frontend.append_read_tokens(std::move(prompt), invalid);
    } catch (const std::out_of_range&) { refused = true; }
    failures += check(refused, "a label continuation accepted an invalid token");
    return failures;
}

int test_video_prepare(const Frontend& frontend) {
    ninfer::MessagePart video;
    video.kind              = ninfer::MessagePartKind::Media;
    video.media.kind        = ninfer::MediaKind::Video;
    video.media.bytes       = gradient_ppm();
    video.media.media_type  = "image/x-portable-pixmap";
    video.media.source_name = "single-frame.ppm";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(video));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));

    const ninfer::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted                  = frontend.count_tokens(input);
    const ninfer::MediaCacheSummary after_count  = frontend.media_cache_summary();
    auto prepared                                = frontend.prepare(std::move(input));
    const auto& prepared_data                    = FrontendFactory::inspect(prepared);
    int failures = check(prepared_data.vision_items.size() == 1 && prepared_data.has_media() &&
                             prepared_data.token_ids.size() == counted,
                         "video token counting and preparation geometry diverged");
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "video token counting mutated the prepared-media cache");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.modality == ninfer::models::qwen3_5::PromptModality::Video &&
                      item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.timestamps.size() == 1 && item.timestamps.front() == 0.0 &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "video frontend temporal/grid/placeholder metadata is incorrect");
    }
    const std::span<const std::uint16_t> video_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        video_patches.size() == 16 * 1536 && video_patches[0] == video_patches[256] &&
            prepared_data.prepare.raw_patches == 16 && prepared_data.prepare.vision_tokens == 4 &&
            prepared_data.prepare.media_cache_misses == 1 &&
            prepared_data.prepare.media_cache_hits == 0 && prepared_data.identity.reusable,
        "video frontend did not duplicate the odd temporal frame correctly");
    return failures;
}

int test_cross_round_stop(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<ninfer::TokenId, 1>{1}, 2,
                                                      ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "cross-round stop ended before the stop string was complete");
    // The round's only token holds the match prefix: no token of the round precedes the hold.
    failures += check(first_decision.stop_hold_after == std::optional<std::uint32_t>(0),
                      "a hold that begins in the round did not report where");
    failures += check(first_decision.stop_hold_alive, "a held match prefix was not reported alive");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "cross-round stop did not retain the ambiguous suffix");
    {
        // A token that does not continue the match ends the hold.
        auto other   = frontend.make_output_session(prompt, stop);
        (void)other.preview_model(std::array<ninfer::TokenId, 1>{1}, 3,
                                  ninfer::FinishReason::OutputLimit);
        (void)other.commit_preview();
        const auto released = other.preview_model(std::array<ninfer::TokenId, 1>{32}, 2,
                                                  ninfer::FinishReason::OutputLimit);
        failures += check(!released.finished() && !released.stop_hold_alive &&
                              !released.stop_hold_after,
                          "a match prefix that the next token ended stayed alive");
        (void)other.commit_preview();
    }

    const auto second_decision = session.preview_model(std::array<ninfer::TokenId, 1>{2}, 1,
                                                       ninfer::FinishReason::OutputLimit);
    failures += check(second_decision.accepted_tokens == 1 &&
                          second_decision.finish_reason == ninfer::FinishReason::StopString,
                      "cross-round stop did not select the exact terminal token prefix");
    failures += check(!second_decision.stop_hold_after && second_decision.stop_cut &&
                          !first_decision.stop_cut,
                      "a cut whose hold began in an earlier round reported this round");
    const auto second = session.commit_preview();
    failures += check(second.empty(), "stop marker or same-token suffix leaked to output");
    failures += check(session.matched_stop_string() == std::optional<std::string>("STOP"),
                      "terminal output session lost the matched stop declaration");
    return failures;
}

// A match that begins and ends inside one round: the hold is the token that begins it, unless
// the stop string stays in the output, when every token before the last one stays with it.
int test_stop_hold_in_one_round(const Frontend& frontend) {
    int failures = 0;
    for (const bool included : {false, true}) {
        auto prompt = frontend.prepare_tokens({0});
        ninfer::StopPolicy stop;
        stop.strings.push_back(ninfer::StopString{.text = "STOP", .include_in_output = included});
        auto session        = frontend.make_output_session(prompt, stop);
        const auto decision = session.preview_model(std::array<ninfer::TokenId, 2>{1, 2}, 4,
                                                    ninfer::FinishReason::OutputLimit);
        failures += check(decision.accepted_tokens == 2 &&
                              decision.finish_reason == ninfer::FinishReason::StopString,
                          "a stop string across two tokens of a round did not end it");
        failures += check(included ? !decision.stop_cut && !decision.stop_hold_after
                                   : decision.stop_cut && decision.stop_hold_after ==
                                                              std::optional<std::uint32_t>(0),
                          included ? "a stop string that stays in the output reported a cut"
                                   : "a cut stop string did not hold at its first token");
        (void)session.commit_preview();
    }
    return failures;
}

int test_same_token_stop_priority(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings = {
        ninfer::StopString{.text = "tail", .include_in_output = true},
        ninfer::StopString{.text = "OPtail"},
        ninfer::StopString{.text = "OP", .include_in_output = true},
    };
    auto session        = frontend.make_output_session(prompt, stop);
    const auto decision = session.preview_model(std::array<ninfer::TokenId, 1>{2}, 2,
                                                ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.accepted_tokens == 1 &&
                                    decision.finish_reason == ninfer::FinishReason::StopString,
                                "same-token stop strings did not select a terminal prefix");
    failures += check(decision.stop_hold_after == std::optional<std::uint32_t>(0),
                      "a cut inside the round's first token did not report it");
    const auto output   = session.commit_preview();
    failures += check(output.empty(),
                      "same-token stops did not prefer the earliest byte and declaration order");
    return failures;
}

// A one-token read whose first token is a stop token: a raw session publishes the token and keeps
// its logprob record with the readout; a decoded session leaves both out.
int test_raw_stop_token_record(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::runtime::RawTokenLogprob raw;
    raw.id      = 6;
    raw.logprob = -0.25F;
    raw.top_ids.fill(-1);
    raw.top_ids[0]        = 6;
    raw.top_values[0]     = -0.25F;
    raw.top_ids[1]        = 1;
    raw.top_values[1]     = -2.0F;
    raw.readout_count     = 2;
    raw.readout_values[0] = -2.0F;
    raw.readout_values[1] = -4.5F;
    int failures          = 0;
    for (const bool raw_output : {false, true}) {
        auto session = frontend.make_output_session(prompt, {},
                                                    ninfer::OutputOptions{.raw = raw_output});
        const auto decision =
            session.preview_model(std::array<ninfer::TokenId, 1>{6}, 1,
                                  ninfer::FinishReason::OutputLimit, std::span(&raw, 1));
        failures += check(decision.finish_reason == ninfer::FinishReason::StopToken,
                          "the default stop token did not end the read");
        const auto output = session.commit_preview();
        const std::vector<ninfer::TokenLogprob> records = session.take_content_logprobs();
        if (raw_output) {
            failures += check(channel_text(output, ninfer::OutputChannel::Content) == "<eos>",
                              "a raw session did not publish the stop token");
            failures += check(records.size() == 1 && records[0].id == 6 &&
                                  records[0].top_ids[0] == 6 &&
                                  records[0].readout == std::vector<float>{-2.0F, -4.5F},
                              "a raw session lost the stop token's logprob record");
        } else {
            failures += check(output.empty() && records.empty(),
                              "a decoded session published the stop token or its record");
        }
    }
    return failures;
}

int test_terminal_flush(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<ninfer::TokenId, 1>{1}, 2,
                                                      ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "terminal flush setup unexpectedly finished");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "terminal flush setup did not retain the possible stop suffix");

    const auto terminal = session.preview_terminal(ninfer::FinishReason::Cancelled);
    failures += check(terminal.accepted_tokens == 0 &&
                          terminal.finish_reason == ninfer::FinishReason::Cancelled,
                      "between-round terminal preview returned the wrong decision");
    const auto flushed = session.commit_preview();
    failures += check(channel_text(flushed, ninfer::OutputChannel::Content) == "ST",
                      "between-round terminal preview lost the pending stop suffix");
    return failures;
}

// Free tool output recovers calls the model stranded in thinking it never closed; a closed
// thinking, a quoted marker or a turn cut by its budget keeps everything as reasoning.
int test_open_reasoning_tool_recovery() {
    const Frontend frontend = make_frontend(resources());
    ninfer::PromptInput input;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "x"}}});
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    const auto prompt         = frontend.prepare(std::move(input));
    const ninfer::TokenId eos = frontend.default_stop_policy().token_ids.front();

    const std::string planning = "The listing answers this, so I will run it.\n";
    const std::string call =
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
        "</tool_call>";

    struct Turn {
        std::string reasoning;
        std::string content;
        std::vector<ninfer::GeneratedToolCall> calls;
        ninfer::ToolCallParseDiagnostics diagnostics;
    };

    // `streamed` commits one token per round, as decode does; otherwise one round holds the turn.
    const auto run = [&](const std::string& generated, bool end_with_eos, bool streamed = false) {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
        Turn turn;
        const auto commit = [&] {
            const PublishedOutput output = session.commit_preview();
            turn.reasoning += channel_text(output, ninfer::OutputChannel::Reasoning);
            turn.content += channel_text(output, ninfer::OutputChannel::Content);
        };
        if (streamed) {
            for (const ninfer::TokenId token : tokens) {
                (void)session.preview_model(std::span(&token, 1), 1000,
                                            ninfer::FinishReason::OutputLimit);
                commit();
            }
            tokens.clear();
        }
        if (end_with_eos) { tokens.push_back(eos); }
        const auto budget = static_cast<std::uint32_t>(tokens.size() + (end_with_eos ? 8U : 0U));
        (void)session.preview_model(tokens, budget, ninfer::FinishReason::OutputLimit);
        commit();
        turn.calls       = session.take_tool_calls();
        turn.diagnostics = session.tool_call_parse_diagnostics();
        return turn;
    };

    int failures = 0;
    for (const bool streamed : {false, true}) {
        const Turn turn = run(planning + call, true, streamed);
        failures += check(turn.calls.size() == 1 && turn.calls[0].name == "bash" &&
                              turn.calls[0].arguments_json == R"({"command":"ls"})" &&
                              turn.diagnostics.recovered_from_reasoning &&
                              turn.diagnostics.structured_call_count == 1 && turn.content.empty() &&
                              turn.reasoning == planning + call,
                          streamed ? "a call stranded in unclosed thinking was not recovered "
                                     "across rounds"
                                   : "a call stranded in unclosed thinking was not recovered");
    }
    const auto rejected = [&](const Turn& turn, const std::string& label) {
        return check(turn.calls.empty() && !turn.diagnostics.recovered_from_reasoning &&
                         turn.content.empty(),
                     ("open-thinking recovery fired or leaked content for " + label).c_str());
    };
    failures += rejected(run(planning + call + "\n</think>\n\n", true),
                         "a closed thinking with no content");
    failures += rejected(run(planning + call + "\n</think>\n\n", true, true),
                         "a thinking closed in an earlier round");
    failures +=
        rejected(run("I could emit <tool_call> now, but the question needs no tool.\n", true),
                 "a quoted marker");
    failures += rejected(run(planning + call, false), "a turn cut by its output budget");
    return failures;
}

int test_structured_tool_output() {
    const Frontend frontend = make_frontend(resources());

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"TaskUpdate","parameters":{"type":"object","properties":{"taskId":{"type":"string"},"enabled":{"type":"boolean"},"count":{"type":"integer"}},"required":["taskId"]}}})");
    auto prompt = frontend.prepare(std::move(input));
    auto session =
        frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});

    const std::string generated =
        "Calling.  \n<tool_call>\n<function=TaskUpdate>\n<parameter=taskId>\n1\n"
        "</parameter>\n<parameter=enabled>\n</parameter>\n<parameter=count>\nmany\n"
        "</parameter>\n</function>\n</tool_call>";
    const std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.finish_reason == ninfer::FinishReason::OutputLimit,
                                "tool output did not reach the terminal transaction");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "Calling.",
                      "frontend did not hide the terminal tool-call suffix");
    const std::vector<ninfer::GeneratedToolCall> calls = session.take_tool_calls();
    failures += check(calls.size() == 1 && calls.front().name == "TaskUpdate",
                      "frontend did not publish the structured tool call");
    failures += check(session.tool_call_parse_diagnostics() ==
                          ninfer::ToolCallParseDiagnostics{
                              .marker_seen               = true,
                              .structured_call_count     = 1,
                              .empty_arguments_omitted   = 1,
                              .schema_mismatch_arguments = 1,
                              .fallback_reason = ninfer::ToolCallParseFallbackReason::None,
                          },
                      "frontend did not retain tool-call parse diagnostics");
    if (!calls.empty()) {
        const nlohmann::json arguments = nlohmann::json::parse(calls.front().arguments_json);
        failures += check(arguments.at("taskId").is_string() && arguments.at("taskId") == "1" &&
                              !arguments.contains("enabled") && arguments.at("count") == "many",
                          "frontend did not preserve normalized tool arguments");
    }
    return failures;
}

// A call behind a backtick that the model left unpaired is the turn's call when the model ends its
// turn after it. A caller's stop token or the output limit may have cut the closing backtick.
int test_tool_call_behind_unpaired_backtick() {
    const Frontend frontend = make_frontend(resources());
    ninfer::PromptInput input;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "x"}}});
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    const auto prompt         = frontend.prepare(std::move(input));
    const ninfer::TokenId eos = frontend.default_stop_policy().token_ids.front();
    const std::string call =
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
        "</tool_call>";
    const std::string generated               = "Line 4 (`b), let's verify:" + call;
    const std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
    const ninfer::TokenId callers_stop        = fixture_tokenizer().encode("Q").front();

    int failures = 0;

    struct End {
        const char* name;
        std::optional<ninfer::TokenId> token;
        bool called;
    };

    for (const End& end :
         {End{"the model's end", eos, true}, End{"a caller's stop token", callers_stop, false},
          End{"the output limit", std::nullopt, false}}) {
        ninfer::StopPolicy policy;
        policy.token_ids.push_back(callers_stop);
        auto session = frontend.make_output_session(
            prompt, policy, ninfer::OutputOptions{.tool_name_max_length = 64});
        std::vector<ninfer::TokenId> turn = tokens;
        if (end.token) { turn.push_back(*end.token); }
        (void)session.preview_model(turn, static_cast<std::uint32_t>(turn.size()),
                                    ninfer::FinishReason::OutputLimit);
        const std::string content =
            channel_text(session.commit_preview(), ninfer::OutputChannel::Content);
        const std::vector<ninfer::GeneratedToolCall> calls = session.take_tool_calls();
        failures += check(
            end.called ? calls.size() == 1 && calls.front().name == "bash" &&
                             calls.front().arguments_json == R"({"command":"ls"})" &&
                             content == "Line 4 (`b), let's verify:"
                       : calls.empty() && content == generated,
            (std::string("a call behind an unpaired backtick was misread at ") + end.name).c_str());
    }
    return failures;
}

// Structured output: the constraint's masks follow the committed output and each speculative
// prefix, reasoning stays unconstrained until it closes, and the session refuses a token the
// grammar forbids. The fixture tokenizer has one token per byte, so the oracle is the JSON syntax
// itself.
// A caller stop string can land inside the same token that completes the licensed JSON value, so
// the byte-level cut it applies (mid-token) must be what the grammar is asked to license, not the
// token's full decoded text (which also carries the stop marker and whatever the model emitted
// past it -- neither of those is ever published).
// Mask construction must judge a token a caller stop string cuts by the prefix that is published,
// exactly as preview does once the token is sampled -- not by its full decoded text.
int test_reasoning_split(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    auto prompt                   = frontend.prepare(std::move(input));

    auto canonical_session = frontend.make_output_session(prompt, {});
    const std::vector<ninfer::TokenId> canonical_tokens =
        fixture_tokenizer().encode("thought\n</think>\n\n");
    const auto canonical = canonical_session.preview_model(
        canonical_tokens, static_cast<std::uint32_t>(canonical_tokens.size() + 1U),
        ninfer::FinishReason::OutputLimit);
    int failures =
        check(canonical.accepted_tokens == canonical_tokens.size() && !canonical.finished() &&
                  canonical.prefix_execution_split_after == canonical_tokens.size(),
              "canonical reasoning close did not publish its exact token execution frontier");
    (void)canonical_session.commit_preview();

    auto session = frontend.make_output_session(prompt, {});
    const std::array<ninfer::TokenId, 2> tokens{3, 4};
    const auto decision = session.preview_model(tokens, 2, ninfer::FinishReason::OutputLimit);
    failures += check(decision.accepted_tokens == 2 &&
                          decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                          !decision.prefix_execution_split_after,
                      "reasoning close inside a mixed token produced an execution frontier");
    const auto output = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == "thought",
                      "reasoning channel did not remove the close marker");
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "answer",
                      "content channel did not strip the post-thinking separator");
    failures += check(session.reasoning_tokens() == 2,
                      "reasoning token usage did not count accepted reasoning tokens exactly");
    return failures;
}

ninfer::models::qwen3_5::PreparedPrompt thinking_prompt(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    return frontend.prepare(std::move(input));
}

// With banned words (bad_words) the closes are the same: they constrain no grammar.
int test_reasoning_close_requires_boundary(const Frontend& frontend,
                                           std::span<const std::string> bad_words = {}) {
    auto prompt  = thinking_prompt(frontend);
    auto session = frontend.make_output_session(prompt, {}, {}, {}, {}, bad_words);

    std::vector<ninfer::TokenId> quoted = fixture_tokens("discussing ");
    quoted.push_back(kFixtureThinkCloseToken);
    const auto quoted_decision =
        session.preview_model(quoted, 64, ninfer::FinishReason::OutputLimit);
    const auto quoted_output = session.commit_preview();

    int failures = 0;
    failures +=
        check(quoted_decision.accepted_tokens == quoted.size() && !quoted_decision.finished(),
              "a close candidate at a round boundary ended its round early");
    failures +=
        check(channel_text(quoted_output, ninfer::OutputChannel::Reasoning) == "discussing " &&
                  channel_text(quoted_output, ninfer::OutputChannel::Content).empty(),
              "a close candidate at a round boundary was not held for its following byte");

    const auto quoted_tail = fixture_tokens("'; then hidden\n");
    const auto tail_decision =
        session.preview_model(quoted_tail, 64, ninfer::FinishReason::OutputLimit);
    const auto tail_output = session.commit_preview();
    failures += check(channel_text(tail_output, ninfer::OutputChannel::Reasoning) ==
                              "</think>'; then hidden\n" &&
                          channel_text(tail_output, ninfer::OutputChannel::Content).empty(),
                      "a marker followed by a quote was treated as a reasoning close");

    std::vector<ninfer::TokenId> spaced = {kFixtureThinkCloseToken};
    const auto prose                    = fixture_tokens(" tag ends reasoning.\n");
    spaced.insert(spaced.end(), prose.begin(), prose.end());
    const auto spaced_decision =
        session.preview_model(spaced, 64, ninfer::FinishReason::OutputLimit);
    const auto spaced_output = session.commit_preview();
    failures += check(!spaced_decision.finished() &&
                          channel_text(spaced_output, ninfer::OutputChannel::Reasoning) ==
                              "</think> tag ends reasoning.\n" &&
                          channel_text(spaced_output, ninfer::OutputChannel::Content).empty(),
                      "a marker quoted in prose and followed by a space closed reasoning");

    std::vector<ninfer::TokenId> close = {kFixtureThinkCloseToken};
    const auto answer                  = fixture_tokens("\n\nreal answer");
    close.insert(close.end(), answer.begin(), answer.end());
    const auto close_decision = session.preview_model(close, 64, ninfer::FinishReason::OutputLimit);
    const auto close_output   = session.commit_preview();
    failures +=
        check(channel_text(close_output, ninfer::OutputChannel::Reasoning).empty() &&
                  channel_text(close_output, ninfer::OutputChannel::Content) == "real answer",
              "the real close did not open the content channel");
    return failures;
}

// The model closes its reasoning with the `</think>` token. The same marker spelled by several
// tokens is text it writes about the marker, also where a line break follows it: in the answer to
// a question about chat templates, for one.
int test_spelled_close_is_reasoning(const Frontend& frontend) {
    int failures              = 0;
    const std::string mention = "The template writes\n</think>\n\nbehind it.\n";
    std::vector<ninfer::TokenId> tokens;
    for (const char byte : mention) {
        const auto one = fixture_tokens(std::string(1, byte));
        tokens.insert(tokens.end(), one.begin(), one.end());
    }
    failures +=
        check(std::find(tokens.begin(), tokens.end(), kFixtureThinkCloseToken) == tokens.end(),
              "the spelled marker holds the close token");
    const std::size_t thinking = tokens.size() + 1U;
    tokens.push_back(kFixtureThinkCloseToken);
    const auto answer = fixture_tokens("\n\nIt closes with </think>.");
    tokens.insert(tokens.end(), answer.begin(), answer.end());
    for (const std::size_t round : {tokens.size(), std::size_t{1}, std::size_t{5}}) {
        auto session = frontend.make_output_session(thinking_prompt(frontend), {});
        std::string reasoning;
        std::string content;
        for (std::size_t at = 0; at < tokens.size(); at += round) {
            const std::span<const ninfer::TokenId> part =
                std::span(tokens).subspan(at, std::min(round, tokens.size() - at));
            (void)session.preview_model(part, 1'000, ninfer::FinishReason::OutputLimit);
            const auto output = session.commit_preview();
            reasoning += channel_text(output, ninfer::OutputChannel::Reasoning);
            content += channel_text(output, ninfer::OutputChannel::Content);
        }
        failures += check(reasoning == mention && content.starts_with("It closes with "),
                          "a spelled close marker before a line break ended the reasoning");
        failures += check(session.reasoning_tokens() == thinking &&
                              session.thinking_stats().model_thinking_tokens == thinking,
                          "a spelled close marker ended the count of the thinking tokens");
    }
    return failures;
}

int test_reasoning_close_resolves_at_terminal(const Frontend& frontend) {
    auto prompt  = thinking_prompt(frontend);
    auto session = frontend.make_output_session(prompt, {});

    std::vector<ninfer::TokenId> tokens = fixture_tokens("done thinking");
    tokens.push_back(kFixtureThinkCloseToken);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                ninfer::FinishReason::OutputLimit);
    const auto output   = session.commit_preview();

    int failures = 0;
    failures += check(decision.accepted_tokens == tokens.size() &&
                          decision.finish_reason == ninfer::FinishReason::OutputLimit,
                      "the implicit terminal close changed the round decision");
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == "done thinking" &&
                          channel_text(output, ninfer::OutputChannel::Content).empty(),
                      "the implicit terminal close was published into reasoning");
    return failures;
}

// A close token that waits for its following byte must not change what the thinking is: the
// confirming token is not thinking, a close that is the last licensed budget token is the model's
// own close (no control after it), a stop token right after a held close ends the thinking there,
// and the reasoning-loop guard waits for the held close to resolve.
int test_held_close_accounting(const Frontend& frontend) {
    int failures       = 0;
    const auto thought = fixture_tokens("weighing it up");
    {
        auto session = frontend.make_output_session(
            thinking_prompt(frontend), {}, {},
            ninfer::ThinkingControlOptions{.budget =
                                               static_cast<std::uint32_t>(thought.size() + 1U)});
        std::vector<ninfer::TokenId> tokens = thought;
        tokens.push_back(kFixtureThinkCloseToken);
        const auto boundary = session.preview_model(tokens, 64, ninfer::FinishReason::OutputLimit);
        failures += check(!boundary.finished() &&
                              boundary.continuation == ninfer::runtime::ContinuationAction::Decode,
                          "a close that is the last licensed thinking token requested control");
        (void)session.commit_preview();
        failures += check(session.pending_control_tokens().empty(),
                          "a close at the budget boundary left control armed");
        (void)session.preview_model(fixture_tokens("\n\nanswer"), 64,
                                    ninfer::FinishReason::OutputLimit);
        const auto output = session.commit_preview();
        const auto stats  = session.thinking_stats();
        failures += check(channel_text(output, ninfer::OutputChannel::Content) == "answer" &&
                              !stats.applied && stats.injected_tokens == 0 &&
                              stats.model_thinking_tokens == thought.size() + 1U &&
                              session.reasoning_tokens() == thought.size() + 1U,
                          "a close at the budget boundary was not the model's own close");
    }
    {
        auto session = frontend.make_output_session(thinking_prompt(frontend), {});
        std::vector<ninfer::TokenId> tokens = thought;
        tokens.push_back(kFixtureThinkCloseToken);
        tokens.push_back(frontend.default_stop_policy().token_ids.front());
        const auto decision = session.preview_model(tokens, 64, ninfer::FinishReason::OutputLimit);
        const auto output   = session.commit_preview();
        failures +=
            check(decision.finish_reason == ninfer::FinishReason::StopToken &&
                      channel_text(output, ninfer::OutputChannel::Reasoning) == "weighing it up" &&
                      channel_text(output, ninfer::OutputChannel::Content).empty() &&
                      session.reasoning_tokens() == thought.size() + 1U &&
                      session.thinking_stats().model_thinking_tokens == thought.size() + 1U,
                  "a stop token right after a held close was counted as thinking");
    }
    {
        // With special tokens published, the stop token's own bytes follow the held close: they
        // are content after the close, not a quote that keeps the thinking open.
        ninfer::StopPolicy published;
        published.publish_stop_token = true;
        auto session =
            frontend.make_output_session(thinking_prompt(frontend), published,
                                         ninfer::OutputOptions{.preserve_special_tokens = true});
        std::vector<ninfer::TokenId> tokens = thought;
        tokens.push_back(kFixtureThinkCloseToken);
        const ninfer::TokenId stop = frontend.default_stop_policy().token_ids.front();
        tokens.push_back(stop);
        (void)session.preview_model(tokens, 64, ninfer::FinishReason::OutputLimit);
        const auto output = session.commit_preview();
        failures +=
            check(channel_text(output, ninfer::OutputChannel::Reasoning) == "weighing it up" &&
                      channel_text(output, ninfer::OutputChannel::Content) ==
                          std::string(fixture_tokenizer().decoded_token(stop).bytes),
                  "a published stop token after a held close kept the thinking open");
    }
    {
        // A looping pass whose check boundary falls on a held close: the next token confirms the
        // close, so the guard never reads that thinking as still open.
        std::string looping;
        for (int i = 0; i < 150; ++i) {
            looping += "Wait, let me double-check the case where the list is empty. Then the "
                       "function returns zero, which matches the expected output. ";
        }
        std::vector<ninfer::TokenId> tokens = fixture_tokens(looping);
        tokens.push_back(kFixtureThinkCloseToken);
        auto session = frontend.make_output_session(
            thinking_prompt(frontend), {}, {},
            ninfer::ThinkingControlOptions{.loop = ninfer::ReasoningLoopAction::Stop});
        const auto held =
            session.preview_model(tokens, 1'000'000, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        if (held.finished()) {
            return failures + check(false, "the loop guard read a held close as open thinking");
        }
        (void)session.preview_model(fixture_tokens("\n\nanswer"), 1'000'000,
                                    ninfer::FinishReason::OutputLimit);
        const auto output = session.commit_preview();
        failures += check(tokens.size() > 512 && !session.thinking_stats().loop_detected &&
                              channel_text(output, ninfer::OutputChannel::Content) == "answer",
                          "the loop guard read a held close as open thinking");
    }
    return failures;
}

// Under a grammar the reasoning text excludes `</think>`, so its first occurrence closes the
// thinking whatever follows it: JSON right after the marker is the answer, not reasoning.
int test_constrained_close_is_exact(const Frontend& frontend) {
    auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {}, {},
                                                {ninfer::StructuredOutputKind::JsonObject, {}});
    std::vector<ninfer::TokenId> tokens = fixture_tokens("plan");
    tokens.push_back(kFixtureThinkCloseToken);
    const auto json = fixture_tokens("{\"ok\":true}");
    tokens.insert(tokens.end(), json.begin(), json.end());
    (void)session.preview_model(tokens, 64, ninfer::FinishReason::OutputLimit);
    const auto output = session.commit_preview();
    return check(channel_text(output, ninfer::OutputChannel::Reasoning) == "plan" &&
                     channel_text(output, ninfer::OutputChannel::Content) == "{\"ok\":true}",
                 "a constrained close followed by JSON was not the reasoning close");
}

int test_thinking_budget_ignores_quoted_close(const Frontend& frontend) {
    auto prompt = thinking_prompt(frontend);
    auto session =
        frontend.make_output_session(prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 3});

    const std::vector<ninfer::TokenId> tokens{0, kFixtureThinkCloseToken, 0};
    const auto decision = session.preview_model(tokens, 10, ninfer::FinishReason::OutputLimit);
    const auto output   = session.commit_preview();

    int failures = 0;
    failures +=
        check(!decision.finished() &&
                  decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "a quoted close marker suppressed the thinking budget control");
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == "x</think>x" &&
                          channel_text(output, ninfer::OutputChannel::Content).empty(),
                      "a quoted close marker was not preserved in the reasoning channel");
    return failures;
}

int test_tool_marker_after_quoted_marker() {
    const Frontend frontend = make_frontend(resources());

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    auto prompt = frontend.prepare(std::move(input));
    auto session =
        frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});

    const std::string quoted =
        "<tool_call>\\n<function=shell>\\n<function=command>\\nbroken\\n</parameter>\\n"
        "</function>\\n</tool_call>";
    const std::string generated = "The failure looked like " + quoted +
                                  "\nThen the real call:\n"
                                  "<tool_call>\n<function=bash>\n<parameter=command>\necho ok\n"
                                  "</parameter>\n</function>\n</tool_call>";
    const std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                ninfer::FinishReason::OutputLimit);
    const auto output   = session.commit_preview();
    const std::vector<ninfer::GeneratedToolCall> calls = session.take_tool_calls();

    int failures = 0;
    failures += check(decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                          calls.size() == 1 && calls.front().name == "bash",
                      "a quoted malformed marker demoted the following real tool call");
    if (calls.size() == 1) {
        const nlohmann::json arguments = nlohmann::json::parse(calls.front().arguments_json);
        failures += check(arguments.at("command") == "echo ok",
                          "the recovered tool call lost its arguments");
    }
    failures += check(channel_text(output, ninfer::OutputChannel::Content) ==
                          "The failure looked like " + quoted + "\nThen the real call:",
                      "the quoted marker was not preserved as ordinary content");
    return failures;
}

int test_structured_thinking_control(const Frontend& frontend) {
    auto prompt = thinking_prompt(frontend);
    auto session =
        frontend.make_output_session(prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 2},
                                     {ninfer::StructuredOutputKind::JsonObject, {}});
    const auto grammar = session.grammar_state();
    const auto words   = (fixture_tokenizer().vocab_size() + 31) / 32;
    std::vector<std::uint32_t> before(words), after(words);
    grammar->fill_masks(before, {});
    const auto decision = session.preview_model(std::array<ninfer::TokenId, 2>{0, 0}, 1024,
                                                ninfer::FinishReason::OutputLimit);
    (void)session.commit_preview();
    int failures =
        check(decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "structured reasoning did not reach budget control");
    const auto control = session.pending_control_tokens();
    (void)session.preview_control(control, 1022);
    grammar->fill_masks(after, {});
    const auto x = fixture_byte_token('x');
    failures += check(after[x / 32] & (1U << (x % 32)), "control preview advanced grammar");
    (void)session.commit_preview();
    grammar->fill_masks(after, {});
    failures +=
        check(!(after[x / 32] & (1U << (x % 32))), "forced closure left reasoning unconstrained");
    const auto json_tokens = fixture_tokenizer().encode("{\"ok\":true}");
    (void)session.preview_model(json_tokens, 900, ninfer::FinishReason::OutputLimit);
    const auto output = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "{\"ok\":true}",
                      "structured final content lost after forced reasoning close");
    return failures;
}

// Without a thinking budget the model's thinking tokens are still counted (upstream
// Neroued/ninfer#373: model_thinking_tokens stayed 0 unless a budget was set). The count covers
// the thinking and the close marker token, not the line-break token that confirms the close or the
// rest of the answer, and equals the presentation count.
int test_thinking_tokens_without_budget(const Frontend& frontend) {
    auto prompt                                = thinking_prompt(frontend);
    auto session                               = frontend.make_output_session(prompt, {});
    const std::vector<ninfer::TokenId> thought = fixture_tokenizer().encode("weighing it up");
    std::vector<ninfer::TokenId> tokens        = thought;
    tokens.push_back(kFixtureThinkCloseToken);
    const std::vector<ninfer::TokenId> answer = fixture_tokenizer().encode("\n\nanswer");
    tokens.insert(tokens.end(), answer.begin(), answer.end());
    (void)session.preview_model(tokens, 64, ninfer::FinishReason::OutputLimit);
    const auto output                       = session.commit_preview();
    const ninfer::ThinkingBudgetStats stats = session.thinking_stats();
    return check(channel_text(output, ninfer::OutputChannel::Reasoning) == "weighing it up" &&
                     channel_text(output, ninfer::OutputChannel::Content) == "answer" &&
                     !stats.requested_budget && !stats.effective_budget &&
                     stats.model_thinking_tokens == thought.size() + 1U &&
                     stats.model_thinking_tokens < tokens.size() &&
                     stats.model_thinking_tokens == session.reasoning_tokens() &&
                     stats.injected_tokens == 0 && !stats.applied,
                 "thinking tokens were not counted without a thinking budget");
}

// The reasoning-loop guard through a real output session: thinking that keeps rewriting one
// verification pass fires the guard at a check boundary (Stop ends the request; Conclude requests
// the thinking-close control, after which the model answers in content); varied thinking and Off
// never fire; Conclude without room for the control and one more token, or with early close
// unavailable, stops instead; under a strict tool's grammar the control is accepted and a declared
// call follows it.
int test_reasoning_loop_guard(const Frontend& frontend) {
    std::string varied;
    unsigned state = 7;
    for (int s = 0; s < 260; ++s) {
        state = state * 1103515245U + 12345U;
        varied += "step " + std::to_string(s) + " checks value " +
                  std::to_string((state >> 8) % 9973) + " against bound " +
                  std::to_string((state >> 4) % 811) + ". ";
    }
    std::string looping = varied;
    for (int i = 0; i < 60; ++i) {
        looping += "Wait, let me double-check the case where the list is empty. Then the function "
                   "returns zero, which matches the expected output, so that case is fine. ";
    }
    const std::vector<ninfer::TokenId> loop_tokens   = fixture_tokenizer().encode(looping);
    const std::vector<ninfer::TokenId> varied_tokens = fixture_tokenizer().encode(varied + varied);
    constexpr std::size_t kRound                     = 200;
    constexpr std::uint32_t kLarge                   = 1'000'000;
    using ninfer::ReasoningLoopAction;
    using ninfer::runtime::ContinuationAction;

    // Feeds `tokens` in rounds until a decision ends or asks for control; returns that decision.
    const auto run = [&](auto& session, const std::vector<ninfer::TokenId>& tokens,
                         std::uint32_t budget) {
        ninfer::runtime::OutputDecision last{};
        for (std::size_t at = 0; at < tokens.size(); at += kRound) {
            const std::size_t n = std::min(kRound, tokens.size() - at);
            last = session.preview_model(std::span<const ninfer::TokenId>(tokens.data() + at, n),
                                         budget, ninfer::FinishReason::OutputLimit);
            (void)session.commit_preview();
            budget -= last.accepted_tokens;
            if (last.finished() || last.continuation == ContinuationAction::ApplyTargetControl) {
                break;
            }
        }
        return last;
    };
    const auto loop_options = [](ReasoningLoopAction action) {
        return ninfer::ThinkingControlOptions{.loop = action};
    };

    int failures = 0;
    {
        auto session        = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                           loop_options(ReasoningLoopAction::Stop));
        const auto decision = run(session, loop_tokens, kLarge);
        const auto stats    = session.thinking_stats();
        failures += check(decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                              stats.loop_detected && stats.loop_coverage >= 0.25F &&
                              stats.loop_thinking_tokens >= 512 && !stats.applied,
                          "Stop did not end a looping reasoning at a check");
    }
    std::uint32_t fired_after = 0;
    {
        auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                    loop_options(ReasoningLoopAction::Conclude));
        const auto decision = run(session, loop_tokens, kLarge);
        fired_after         = session.thinking_stats().model_thinking_tokens;
        failures += check(!decision.finished() &&
                              decision.continuation == ContinuationAction::ApplyTargetControl &&
                              session.model_token_budget_remaining(kLarge) == 0,
                          "Conclude did not request the thinking-close control");
        const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
        const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
        failures += check(!control.empty(), "Conclude exposed no control span");
        if (!control.empty()) {
            (void)session.preview_control(control, kLarge);
            (void)session.commit_preview();
            (void)session.preview_model(std::array<ninfer::TokenId, 1>{0}, kLarge,
                                        ninfer::FinishReason::OutputLimit);
            const auto answer = session.commit_preview();
            const auto stats  = session.thinking_stats();
            failures += check(channel_text(answer, ninfer::OutputChannel::Content) == "x" &&
                                  stats.applied && stats.loop_detected &&
                                  stats.injected_tokens == control.size(),
                              "Conclude did not close the thinking and answer in content");
        }
    }
    {
        auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                    loop_options(ReasoningLoopAction::Conclude));
        const auto decision = run(session, varied_tokens, kLarge);
        failures +=
            check(!decision.finished() && decision.continuation == ContinuationAction::Decode &&
                      !session.thinking_stats().loop_detected,
                  "the guard fired on varied reasoning");
    }
    {
        auto session        = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                           ninfer::ThinkingControlOptions{});
        const auto decision = run(session, loop_tokens, kLarge);
        failures += check(!decision.finished() && !session.thinking_stats().loop_detected,
                          "the guard fired while Off");
    }
    {
        // An output limit one token past the firing point leaves no room for the control span
        // plus one post-close token.
        auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                    loop_options(ReasoningLoopAction::Conclude));
        const auto decision = run(session, loop_tokens, fired_after + 1U);
        failures +=
            check(decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                      session.thinking_stats().loop_detected && !session.thinking_stats().applied,
                  "Conclude without room for the control did not stop");
    }
    {
        // A capacity that left no room for early close (a budget the Engine could not enforce)
        // makes Conclude stop even when the output limit is far away.
        auto session = frontend.make_output_session(
            thinking_prompt(frontend), {}, {},
            ninfer::ThinkingControlOptions{.budget                = kLarge - 1U,
                                           .early_close_available = false,
                                           .loop                  = ReasoningLoopAction::Conclude});
        const auto decision = run(session, loop_tokens, kLarge);
        failures +=
            check(decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                      session.thinking_stats().loop_detected && !session.thinking_stats().applied &&
                      session.pending_control_tokens().empty(),
                  "Conclude with early close unavailable did not stop");
    }
    {
        // A strict tool's grammar masks generation from the first thinking token; the guard's
        // control span must be grammar-accepted, and a declared call must still follow.
        ninfer::PromptInput input;
        input.options.enable_thinking = true;
        input.messages.push_back({.role  = ninfer::ChatRole::User,
                                  .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "x"}}});
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"record","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string"}},"required":["x"]}}})");
        auto session = frontend.make_output_session(frontend.prepare(input), {}, {},
                                                    loop_options(ReasoningLoopAction::Conclude));
        failures +=
            check(session.grammar_state() != nullptr, "a strict tool did not constrain the output");
        const auto decision = run(session, loop_tokens, kLarge);
        failures += check(decision.continuation == ContinuationAction::ApplyTargetControl,
                          "Conclude did not fire under a tool constraint");
        const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
        const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
        if (control.empty()) {
            return failures + check(false, "Conclude exposed no control under a strict tool");
        }
        try {
            (void)session.preview_control(control, kLarge);
            (void)session.commit_preview();
            std::vector<ninfer::TokenId> call = fixture_tokenizer().encode(
                "<tool_call>\n<function=record>\n<parameter=x>\nready\n</parameter>\n</"
                "function>\n</tool_call>");
            call.push_back(frontend.default_stop_policy().token_ids.front());
            const auto end = session.preview_model(call, kLarge, ninfer::FinishReason::OutputLimit);
            (void)session.commit_preview();
            const auto calls = session.take_tool_calls();
            failures +=
                check(end.finish_reason == ninfer::FinishReason::StopToken && calls.size() == 1 &&
                          calls[0].name == "record" && session.thinking_stats().applied,
                      "the tool constraint lost its call after Conclude");
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            failures += check(false, "the strict tool grammar rejected the Conclude control span");
        }
    }
    return failures;
}

// A strict call opened before `</think>` ends the thinking: the grammar constrains it and then
// admits the stop token or another call, and the session publishes it as a call, for any split of
// the output into rounds. Left as thinking, the stop token stayed masked after it.
int test_strict_call_ends_open_thinking(const Frontend& frontend) {
    using ninfer::runtime::ContinuationAction;
    int failures = 0;
    ninfer::PromptInput input;
    input.options.enable_thinking = true;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "x"}}});
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"record","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false}}})");
    const auto prompt              = frontend.prepare(input);
    const ninfer::TokenId stop     = frontend.default_stop_policy().token_ids.front();
    constexpr std::uint32_t kLarge = 100'000;
    const std::string thinking     = "I need it.";
    const std::string call         = "<tool_call>\n<function=record>\n<parameter=x>\nready\n</"
                                     "parameter>\n</function>\n</tool_call>";

    struct Turn {
        std::string reasoning;
        std::string content;
        std::vector<ninfer::GeneratedToolCall> calls;
        bool stop_allowed = false;
        bool finished     = false;
        bool control      = false;
    };

    // Feeds `text` in rounds of `round` tokens, then the stop token where the grammar admits it.
    const auto run = [&](const std::string& text, std::size_t round,
                         ninfer::ThinkingControlOptions options     = {},
                         ninfer::StructuredOutputOptions structured = {}) {
        Turn turn;
        auto session       = frontend.make_output_session(prompt, {}, {}, options, structured);
        const auto tokens  = fixture_tokenizer().encode(text);
        const auto publish = [&](const auto& output) {
            for (const auto& delta : output) {
                (delta.channel == ninfer::OutputChannel::Reasoning ? turn.reasoning
                                                                   : turn.content) += delta.text;
            }
        };
        for (std::size_t at = 0; at < tokens.size(); at += round) {
            const std::size_t n = std::min(round, tokens.size() - at);
            const auto decision =
                session.preview_model(std::span<const ninfer::TokenId>(tokens.data() + at, n),
                                      kLarge, ninfer::FinishReason::OutputLimit);
            publish(session.commit_preview());
            if (decision.continuation == ContinuationAction::ApplyTargetControl) {
                turn.control = true;
                return turn;
            }
        }
        std::vector<std::uint32_t> mask((fixture_tokenizer().vocab_size() + 31) / 32);
        session.grammar_state()->fill_masks(mask, {});
        turn.stop_allowed = ((mask[stop / 32] >> (stop % 32)) & 1U) != 0;
        if (turn.stop_allowed) {
            const std::array<ninfer::TokenId, 1> end{stop};
            turn.finished = session.preview_model(end, kLarge, ninfer::FinishReason::OutputLimit)
                                .finish_reason == ninfer::FinishReason::StopToken;
            publish(session.commit_preview());
            turn.calls = session.take_tool_calls();
        }
        return turn;
    };
    const auto rejects = [&](const std::string& text) {
        try {
            (void)run(text, 1);
            return false;
        } catch (const std::exception&) { return true; }
    };

    for (const std::size_t round : {std::size_t{1}, std::size_t{3}, std::size_t{1000}}) {
        const Turn open = run(thinking + call, round);
        failures += check(open.stop_allowed && open.finished,
                          "a strict call in open thinking could not end the turn");
        failures +=
            check(open.calls.size() == 1 && open.calls[0].name == "record" &&
                      nlohmann::json::parse(open.calls[0].arguments_json).at("x") == "ready",
                  "a strict call in open thinking was not returned");
        failures += check(open.reasoning == thinking && open.content.empty(),
                          "a strict call in open thinking leaked into the text");
        failures += check(run(thinking + call + "\n" + call, round).calls.size() == 2 &&
                              run(thinking + call + call, round).calls.size() == 2,
                          "parallel strict calls in open thinking were not returned");
        // Beside a response format the call ends the thinking too.
        const Turn beside =
            run(thinking + call, round, {}, {.kind = ninfer::StructuredOutputKind::JsonObject});
        failures += check(beside.finished && beside.calls.size() == 1 &&
                              beside.reasoning == thinking && beside.content.empty(),
                          "a call in open thinking beside a response format was not returned");
        const Turn closed = run(thinking + "</think>\n\n" + call, round);
        failures += check(closed.calls.size() == 1 && closed.reasoning == thinking,
                          "a strict call after </think> changed");
    }
    failures += check(!run(thinking, 1).stop_allowed, "open thinking admitted the stop token");
    failures += check(rejects(thinking + "<tool_call>\n<function=other>"),
                      "a call in open thinking named an undeclared function");
    failures += check(rejects(thinking + "<tool_call>\n<function=record>\n<parameter=y>"),
                      "a strict call in open thinking escaped its schema");
    failures +=
        check(rejects(thinking + call + " Wait"), "prose followed a call that ended the thinking");
    // A budget that runs out once the call has begun injects nothing into it; one that runs out
    // before it still closes the thinking.
    const auto before = static_cast<std::uint32_t>(fixture_tokenizer().encode(thinking).size());
    const auto opened =
        static_cast<std::uint32_t>(fixture_tokenizer().encode(thinking + "<tool_call>").size());
    ninfer::ThinkingControlOptions budget;
    budget.early_close_available = true;
    budget.budget                = opened + 2;
    const Turn within            = run(thinking + call, 1, budget);
    failures += check(!within.control && within.calls.size() == 1,
                      "a thinking budget cut a call that had ended the thinking");
    budget.budget = before;
    failures += check(run(thinking + call, 1, budget).control,
                      "a thinking budget reached before the call did not close the thinking");
    return failures;
}

// A loop written as one long word (a digit cycle with no spaces) has a single word, so only the
// periodic-tail check can see it: the guard reads the last 2,048 characters as full coverage.
int test_reasoning_loop_periodic_tail(const Frontend& frontend) {
    std::string cycle;
    while (cycle.size() < 4096) { cycle += "31415926535"; }
    const std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(cycle);
    auto session                              = frontend.make_output_session(
        thinking_prompt(frontend), {}, {},
        ninfer::ThinkingControlOptions{.loop = ninfer::ReasoningLoopAction::Stop});
    ninfer::runtime::OutputDecision last{};
    std::uint32_t budget = 1'000'000;
    for (std::size_t at = 0; at < tokens.size() && !last.finished(); at += 256) {
        const std::size_t n = std::min<std::size_t>(256, tokens.size() - at);
        last = session.preview_model(std::span<const ninfer::TokenId>(tokens.data() + at, n),
                                     budget, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        budget -= last.accepted_tokens;
    }
    const auto stats = session.thinking_stats();
    return check(last.finish_reason == ninfer::FinishReason::OutputLimit && stats.loop_detected &&
                     stats.loop_coverage == 1.0F,
                 "a periodic reasoning tail did not fire the reasoning-loop guard");
}

// Answer now through a real output session: a request that arrives while thinking is open closes it
// at the end of the round with the budget's control span, the model then answers in content and
// the signal refuses later requests; a request with no room for the span and one more token keeps
// thinking; a reply already answering refuses the request.
int test_answer_now(const Frontend& frontend) {
    int failures = 0;
    {
        auto prompt = thinking_prompt(frontend);
        auto signal = std::make_shared<ninfer::AnswerNowSignal>();
        auto session = frontend.make_output_session(
            prompt, {}, {}, ninfer::ThinkingControlOptions{.answer_now = signal});
        const auto first = session.preview_model(std::array<ninfer::TokenId, 2>{0, 0}, 64,
                                                 ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        failures += check(first.continuation == ninfer::runtime::ContinuationAction::Decode &&
                              signal->state() == ninfer::AnswerNowSignal::State::Waiting,
                          "thinking without an answer-now request requested control");
        failures += check(signal->request(), "an answer-now request during thinking was refused");
        const auto round = session.preview_model(std::array<ninfer::TokenId, 1>{0}, 62,
                                                 ninfer::FinishReason::OutputLimit);
        failures +=
            check(round.accepted_tokens == 1 && !round.finished() &&
                      round.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
                  "answer now did not close the thinking at the end of the round");
        (void)session.commit_preview();
        const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
        const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
        failures += check(!control.empty() && session.model_token_budget_remaining(61) == 0,
                          "answer now exposed no control span or licensed model tokens");
        (void)session.preview_control(control, 61);
        const auto control_output = session.commit_preview();
        failures += check(channel_text(control_output, ninfer::OutputChannel::Reasoning) ==
                              kThinkingControlGuidance,
                          "answer now did not inject the thinking-close guidance");
        (void)session.preview_model(std::array<ninfer::TokenId, 1>{0},
                                    61U - static_cast<std::uint32_t>(control.size()),
                                    ninfer::FinishReason::OutputLimit);
        const auto answer = session.commit_preview();
        const ninfer::ThinkingBudgetStats stats = session.thinking_stats();
        failures += check(channel_text(answer, ninfer::OutputChannel::Content) == "x" &&
                              stats.applied && stats.answer_now &&
                              stats.answer_now_thinking_tokens == 3 &&
                              stats.model_thinking_tokens == 3 &&
                              stats.injected_tokens == control.size() && !stats.loop_detected,
                          "answer now accounting or the answer after it is incorrect");
        failures += check(signal->state() == ninfer::AnswerNowSignal::State::Requested,
                          "the answered request lost its accepted state");
    }
    {
        // The span and one more token do not fit: the reply keeps thinking.
        auto prompt = thinking_prompt(frontend);
        auto signal = std::make_shared<ninfer::AnswerNowSignal>();
        auto session = frontend.make_output_session(
            prompt, {}, {}, ninfer::ThinkingControlOptions{.answer_now = signal});
        (void)signal->request();
        const auto round = session.preview_model(std::array<ninfer::TokenId, 1>{0}, 3,
                                                 ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        failures += check(round.continuation == ninfer::runtime::ContinuationAction::Decode &&
                              !session.thinking_stats().answer_now,
                          "answer now without room for its control span closed the thinking");
    }
    {
        // A reply past its thinking refuses the request.
        auto prompt = thinking_prompt(frontend);
        auto signal = std::make_shared<ninfer::AnswerNowSignal>();
        auto session = frontend.make_output_session(
            prompt, {}, {}, ninfer::ThinkingControlOptions{.answer_now = signal});
        std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode("short");
        tokens.push_back(kFixtureThinkCloseToken);
        const std::vector<ninfer::TokenId> answer = fixture_tokenizer().encode("\n\nanswer");
        tokens.insert(tokens.end(), answer.begin(), answer.end());
        (void)session.preview_model(tokens, 64, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        failures += check(signal->state() == ninfer::AnswerNowSignal::State::Answering &&
                              !signal->request(),
                          "a reply already answering accepted an answer-now request");
    }
    return failures;
}

int test_thinking_budget_control(const Frontend& frontend) {
    auto prompt = thinking_prompt(frontend);
    ninfer::StopPolicy stop;
    stop.strings.push_back(
        ninfer::StopString{.text = "limited", .channel = ninfer::OutputChannel::Reasoning});
    auto session =
        frontend.make_output_session(prompt, stop, {}, ninfer::ThinkingControlOptions{.budget = 2});
    int failures = check(session.model_token_budget_remaining(20) == 2,
                         "thinking budget did not clamp the model round license");

    const std::array<ninfer::TokenId, 2> model_tokens{0, 0};
    const auto boundary =
        session.preview_model(model_tokens, 20, ninfer::FinishReason::OutputLimit);
    failures +=
        check(boundary.accepted_tokens == model_tokens.size() && !boundary.finished() &&
                  boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "thinking boundary did not request target control");
    const auto model_output = session.commit_preview();
    failures += check(channel_text(model_output, ninfer::OutputChannel::Reasoning) == "xx",
                      "model-origin thinking output was not published before control");

    const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
    failures += check(pending.size() > 1,
                      "thinking boundary did not expose a multi-token canonical control span");
    const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
    const auto control_decision = session.preview_control(control, 18);
    failures +=
        check(control_decision.accepted_tokens == control.size() && !control_decision.finished() &&
                  control_decision.prefix_execution_split_after == control.size(),
              "canonical thinking control was not accepted atomically");
    const auto control_output = session.commit_preview();
    failures += check(channel_text(control_output, ninfer::OutputChannel::Reasoning) ==
                              kThinkingControlGuidance &&
                          channel_text(control_output, ninfer::OutputChannel::Content).empty(),
                      "thinking control was truncated by caller stops or published to content");
    const ninfer::ThinkingBudgetStats stats = session.thinking_stats();
    failures += check(stats.requested_budget == 2 && stats.effective_budget == 2 &&
                          stats.model_thinking_tokens == 2 &&
                          stats.injected_tokens == control.size() && stats.applied &&
                          session.pending_control_tokens().empty() &&
                          session.model_token_budget_remaining(17) == 17,
                      "thinking control accounting or post-close license is incorrect");

    const auto content_decision = session.preview_model(std::array<ninfer::TokenId, 1>{0}, 17,
                                                        ninfer::FinishReason::OutputLimit);
    failures +=
        check(!content_decision.finished(), "post-control model token unexpectedly terminated");
    const auto content_output = session.commit_preview();
    failures += check(channel_text(content_output, ninfer::OutputChannel::Content) == "x",
                      "post-control model output did not enter the content channel");

    auto natural_prompt  = thinking_prompt(frontend);
    auto natural_session = frontend.make_output_session(
        natural_prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
    const auto natural = natural_session.preview_model(std::array<ninfer::TokenId, 2>{3, 4}, 20,
                                                       ninfer::FinishReason::OutputLimit);
    failures += check(!natural.finished() &&
                          natural.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "natural thinking close at the budget boundary requested control");
    (void)natural_session.commit_preview();
    failures += check(natural_session.pending_control_tokens().empty() &&
                          !natural_session.thinking_stats().applied,
                      "natural thinking close left control armed");

    auto terminal_prompt  = thinking_prompt(frontend);
    auto terminal_session = frontend.make_output_session(
        terminal_prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 1});
    const auto terminal = terminal_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 10,
                                                         ninfer::FinishReason::OutputLimit);
    failures += check(terminal.finish_reason == ninfer::FinishReason::StopToken &&
                          terminal.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "terminal token at the thinking boundary did not take priority");
    (void)terminal_session.commit_preview();
    failures += check(terminal_session.pending_control_tokens().empty(),
                      "terminal thinking boundary left control pending");

    auto limit_prompt  = thinking_prompt(frontend);
    auto limit_session = frontend.make_output_session(limit_prompt, {}, {},
                                                      ninfer::ThinkingControlOptions{.budget = 1});
    const auto limited = limit_session.preview_model(std::array<ninfer::TokenId, 1>{0}, 1,
                                                     ninfer::FinishReason::ContextCapacity);
    failures += check(limited.finish_reason == ninfer::FinishReason::ContextCapacity &&
                          limited.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "total capacity did not take priority at the thinking boundary");
    (void)limit_session.commit_preview();

    auto raw_prompt = thinking_prompt(frontend);
    auto raw_session =
        frontend.make_output_session(raw_prompt, {}, ninfer::OutputOptions{.raw = true},
                                     ninfer::ThinkingControlOptions{.budget = 1});
    const auto raw_boundary = raw_session.preview_model(std::array<ninfer::TokenId, 1>{0}, 10,
                                                        ninfer::FinishReason::OutputLimit);
    failures +=
        check(raw_boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "raw presentation disabled semantic thinking control");
    (void)raw_session.commit_preview();
    const std::vector<ninfer::TokenId> raw_tokens(raw_session.pending_control_tokens().begin(),
                                                  raw_session.pending_control_tokens().end());
    (void)raw_session.preview_control(raw_tokens, 9);
    const auto raw_output = raw_session.commit_preview();
    failures += check(channel_text(raw_output, ninfer::OutputChannel::Content) == kThinkingControl,
                      "raw output did not preserve the inserted control representation");
    return failures;
}

int test_thinking_budget_message() {
    ninfer::models::qwen3_5::FrontendOptions message_options;
    message_options.vision_enabled = false;
    message_options.thinking_budget_message = "Time to act now:";
    const std::string expected_control =
        "Time to act now:" + std::string(fi::kCanonicalReasoningCloseSerialization);
    const Frontend message_frontend = make_frontend(resources(), message_options);
    int failures                     = 0;
    auto session = message_frontend.make_output_session(
        thinking_prompt(message_frontend), {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
    const std::array<ninfer::TokenId, 2> model_tokens{0, 0};
    const auto boundary = session.preview_model(model_tokens, 20, ninfer::FinishReason::OutputLimit);
    failures +=
        check(!boundary.finished() &&
                  boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "custom message thinking boundary did not request target control");
    (void)session.commit_preview();
    const std::vector<ninfer::TokenId> control(session.pending_control_tokens().begin(),
                                               session.pending_control_tokens().end());
    const std::string control_text = fixture_tokenizer().decode(
        control, fi::DecodeOptions{.skip_special_tokens = false});
    failures += check(control_text == expected_control,
                      "custom thinking budget message lost its canonical close");
    const auto control_decision =
        session.preview_control(control, static_cast<std::uint32_t>(control.size()) + 4U);
    failures += check(control_decision.accepted_tokens == control.size() &&
                          !control_decision.finished(),
                      "custom thinking control was not accepted atomically");
    const auto control_output = session.commit_preview();
    // The reasoning channel keeps the message plus the leading newline of the canonical close
    // (the serialization "\n</think>\n\n" starts with a newline); the trailing newlines after
    // </think> are stripped from the content channel.
    failures += check(channel_text(control_output, ninfer::OutputChannel::Reasoning) ==
                          "Time to act now:\n" &&
                          channel_text(control_output, ninfer::OutputChannel::Content).empty(),
                      "custom thinking control was truncated or published to content");
    failures += check(session.thinking_stats().injected_tokens == control.size() &&
                          session.thinking_stats().applied,
                      "custom thinking control accounting is incorrect");

    ninfer::models::qwen3_5::FrontendOptions exact_options = message_options;
    exact_options.thinking_budget_message = expected_control;
    const Frontend exact_frontend = make_frontend(resources(), exact_options);
    auto exact_session = exact_frontend.make_output_session(
        thinking_prompt(exact_frontend), {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
    (void)exact_session.preview_model(model_tokens, 20, ninfer::FinishReason::OutputLimit);
    (void)exact_session.commit_preview();
    const std::vector<ninfer::TokenId> exact_tokens(
        exact_session.pending_control_tokens().begin(),
        exact_session.pending_control_tokens().end());
    const std::string exact_text = fixture_tokenizer().decode(
        exact_tokens, fi::DecodeOptions{.skip_special_tokens = false});
    failures += check(exact_text == expected_control,
                      "canonical close was appended to a message that already had it");

    ninfer::models::qwen3_5::FrontendOptions terminal_options = message_options;
    terminal_options.thinking_budget_message = "<eos>";
    failures += check(
        throws_invalid_argument([&] { (void)make_frontend(resources(), terminal_options); }),
        "thinking budget message containing a terminal token was accepted");
    return failures;
}

int test_thinking_budget_branches(const Frontend& frontend) {
    auto prompt = thinking_prompt(frontend);
    auto sample_session =
        frontend.make_output_session(prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
    const std::array<ninfer::TokenId, 2> model_tokens{0, 0};
    (void)sample_session.preview_model(model_tokens, 20, ninfer::FinishReason::OutputLimit);
    (void)sample_session.commit_preview();
    const std::span<const ninfer::TokenId> pending = sample_session.pending_control_tokens();
    const std::uint32_t required = static_cast<std::uint32_t>(pending.size() + 1);

    int failures = 0;
    failures += check(required >= 3, "test fixture assumes required control tokens >= 3");

    // Branch 1 (C <= B or C - B >= R) is the unconstrained path: test_thinking_budget_control
    // drives the cap, control insertion and post-close token for it.

    // 2. Branch 2: C > R and C - B < R (effective budget C - R, available)
    // Multi-round execution with nonzero remaining budget before hitting the cap
    {
        const std::uint32_t b_requested = 10;
        const std::uint32_t b_effective = 4;
        const std::uint32_t total_cap   = b_effective + required;
        auto session = frontend.make_output_session(
            prompt, {}, {},
            ninfer::ThinkingControlOptions{.budget                = b_requested,
                                           .effective_budget      = b_effective,
                                           .early_close_available = true});

        failures += check(session.thinking_stats().requested_budget == b_requested &&
                              session.thinking_stats().effective_budget == b_effective,
                          "Branch 2 stats did not record requested and effective budgets");

        // Round 1: generate 2 tokens. Remaining thinking budget is 4 - 2 = 2 > 0.
        failures += check(session.model_token_budget_remaining(total_cap) == b_effective,
                          "initial model token budget license mismatch");
        const std::array<ninfer::TokenId, 2> round1_tokens{0, 0};
        const auto r1_decision =
            session.preview_model(round1_tokens, total_cap, ninfer::FinishReason::OutputLimit);
        failures += check(
            r1_decision.accepted_tokens == 2 && !r1_decision.finished() &&
                r1_decision.continuation == ninfer::runtime::ContinuationAction::Decode,
            "Branch 2 Round 1 did not decode normally");
        (void)session.commit_preview();

        // Verify remaining budget is nonzero (2 tokens remaining)
        const std::uint32_t rem_cap = total_cap - 2U;
        failures += check(session.model_token_budget_remaining(rem_cap) == 2,
                          "Branch 2 multi-round remaining thinking budget is not 2");

        // Round 2: generate 2 tokens (reaching the effective cap 4). Triggers target control.
        const std::array<ninfer::TokenId, 2> round2_tokens{0, 0};
        const auto r2_decision =
            session.preview_model(round2_tokens, rem_cap, ninfer::FinishReason::OutputLimit);
        failures += check(
            r2_decision.accepted_tokens == 2 && !r2_decision.finished() &&
                r2_decision.continuation ==
                    ninfer::runtime::ContinuationAction::ApplyTargetControl,
            "Branch 2 Round 2 did not request target control at effective budget boundary");
        (void)session.commit_preview();

        // Control insertion with prefix execution split
        const std::span<const ninfer::TokenId> ctrl_span = session.pending_control_tokens();
        failures += check(ctrl_span.size() == required - 1U,
                          "pending control tokens count does not match expected");
        const std::vector<ninfer::TokenId> ctrl_vec(ctrl_span.begin(), ctrl_span.end());
        const auto ctrl_decision = session.preview_control(ctrl_vec, rem_cap - 2U);
        failures += check(!ctrl_decision.finished() &&
                              ctrl_decision.prefix_execution_split_after == ctrl_vec.size(),
                          "Branch 2 control preview did not report atomic prefix split");
        (void)session.commit_preview();

        failures += check(session.thinking_stats().applied &&
                              session.thinking_stats().injected_tokens == ctrl_vec.size() &&
                              session.thinking_stats().model_thinking_tokens == b_effective,
                          "Branch 2 thinking stats not properly updated after control commit");

        // Round 3: post-control model token
        const auto post_decision = session.preview_model(
            std::array<ninfer::TokenId, 1>{0}, 1, ninfer::FinishReason::OutputLimit);
        failures += check(post_decision.accepted_tokens == 1 &&
                              post_decision.finish_reason == ninfer::FinishReason::OutputLimit,
                          "post-control model token was not accepted at output limit");
        const auto post_output = session.commit_preview();
        failures += check(!channel_text(post_output, ninfer::OutputChannel::Content).empty(),
                          "post-control model output did not publish content");
    }

    // 3. Branch 3: C <= R and C > B (early close unavailable; the cap is not enforced)
    // Model token budget must not cut reasoning off at B and session must not request target control
    {
        const std::uint32_t b_requested = 2;
        const std::uint32_t total_cap   = required; // C <= R (and C > B)
        auto session = frontend.make_output_session(
            prompt, {}, {},
            ninfer::ThinkingControlOptions{.budget                = b_requested,
                                           .effective_budget      = b_requested,
                                           .early_close_available = false});

        // The cap is not enforced, so no effective budget is reported.
        failures += check(session.thinking_stats().requested_budget == b_requested &&
                              !session.thinking_stats().effective_budget.has_value(),
                          "Branch 3 reported an effective budget for an unenforced cap");

        // Verify model_token_budget_remaining does NOT cut reasoning off at B
        failures += check(session.model_token_budget_remaining(total_cap) == total_cap,
                          "Branch 3 model_token_budget_remaining prematurely cut reasoning off at B");

        // Generate tokens past B (preview 3 tokens when B = 2)
        const std::array<ninfer::TokenId, 3> tokens_past_b{0, 0, 0};
        const auto past_b_decision =
            session.preview_model(tokens_past_b, total_cap, ninfer::FinishReason::OutputLimit);
        failures += check(
            past_b_decision.accepted_tokens == 3 && !past_b_decision.finished() &&
                past_b_decision.continuation == ninfer::runtime::ContinuationAction::Decode,
            "Branch 3 unexpectedly triggered target control at or past B");
        (void)session.commit_preview();

        failures += check(!session.thinking_stats().applied &&
                              session.pending_control_tokens().empty(),
                          "Branch 3 unexpectedly armed or applied control");

        // Remaining tokens up to total_cap
        const std::uint32_t remaining = total_cap - 3U;
        std::vector<ninfer::TokenId> tail_tokens(remaining, 0);
        const auto tail_decision =
            session.preview_model(tail_tokens, remaining, ninfer::FinishReason::OutputLimit);
        failures += check(
            tail_decision.accepted_tokens == remaining &&
                tail_decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                tail_decision.continuation == ninfer::runtime::ContinuationAction::Decode,
            "Branch 3 did not run thinking to output limit");
        (void)session.commit_preview();

        const auto stats = session.thinking_stats();
        failures += check(stats.model_thinking_tokens == total_cap &&
                              stats.injected_tokens == 0 && !stats.applied,
                          "Branch 3 accounting mismatch after running to output limit");
    }

    // 4. Non-reasoning session: prompt does not start in reasoning
    {
        auto non_reasoning_prompt = frontend.prepare_tokens({0});
        auto session = frontend.make_output_session(
            non_reasoning_prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 10});
        failures += check(session.thinking_stats().requested_budget == 10 &&
                              session.thinking_stats().effective_budget == 10,
                          "non-reasoning session stats mismatch");
    }

    // 5. No-budget session: session has no thinking budget cap
    {
        auto session = frontend.make_output_session(
            prompt, {}, {}, ninfer::ThinkingControlOptions{});
        failures += check(!session.thinking_stats().requested_budget.has_value() &&
                              !session.thinking_stats().effective_budget.has_value(),
                          "uncapped session reported a thinking budget");
    }

    return failures;
}

int test_utf8_and_hidden_eos(const Frontend& frontend) {
    auto prompt             = frontend.prepare_tokens({0});
    auto session            = frontend.make_output_session(prompt, {});
    int failures            = 0;
    std::uint32_t remaining = 4;
    for (const ninfer::TokenId token : {10, 11}) {
        const auto decision = session.preview_model(std::array<ninfer::TokenId, 1>{token},
                                                    remaining, ninfer::FinishReason::OutputLimit);
        failures += check(decision.accepted_tokens == 1 && !decision.finished(),
                          "partial UTF-8 token unexpectedly ended generation");
        const auto output = session.commit_preview();
        remaining -= decision.accepted_tokens;
        failures += check(output.empty(), "partial UTF-8 codepoint was published");
    }
    const auto complete_decision = session.preview_model(
        std::array<ninfer::TokenId, 1>{12}, remaining, ninfer::FinishReason::OutputLimit);
    failures += check(complete_decision.accepted_tokens == 1 && !complete_decision.finished(),
                      "complete UTF-8 token unexpectedly ended generation");
    const auto complete = session.commit_preview();
    failures += check(channel_text(complete, ninfer::OutputChannel::Content) == "中",
                      "UTF-8 codepoint was not published when complete");

    const auto decode_generated = [&](const std::vector<ninfer::TokenId>& tokens,
                                      bool one_token_per_round) {
        auto generated_prompt  = frontend.prepare_tokens({0});
        auto generated_session = frontend.make_output_session(generated_prompt, {});
        std::string text;
        std::uint32_t budget = static_cast<std::uint32_t>(tokens.size());
        if (one_token_per_round) {
            for (const ninfer::TokenId token : tokens) {
                const auto decision =
                    generated_session.preview_model(std::array<ninfer::TokenId, 1>{token}, budget,
                                                    ninfer::FinishReason::OutputLimit);
                budget -= decision.accepted_tokens;
                text += channel_text(generated_session.commit_preview(),
                                     ninfer::OutputChannel::Content);
            }
        } else {
            (void)generated_session.preview_model(tokens, budget,
                                                  ninfer::FinishReason::OutputLimit);
            text = channel_text(generated_session.commit_preview(), ninfer::OutputChannel::Content);
        }
        return text;
    };

    struct Utf8Case {
        std::vector<ninfer::TokenId> tokens;
        std::string expected;
        const char* label;
    };

    const std::string replacement(kUtf8Replacement);
    const std::vector<Utf8Case> utf8_cases = {
        {{10, 1}, replacement + "helloST", "invalid continuation after leading byte"},
        {{10, 11, 1}, replacement + "helloST", "maximal incomplete subpart"},
        {{11, 1}, replacement + "helloST", "isolated continuation byte"},
        {{10, 11}, replacement, "terminal incomplete suffix"},
        {{kByteE0Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement,
         "overlong codepoint"},
        {{kByteEDToken, kByteA0Token, kByte80Token},
         replacement + replacement + replacement,
         "surrogate codepoint"},
        {{kByteF4Token, kByte90Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement + replacement,
         "out-of-range codepoint"},
        {{kByteF5Token, 1}, replacement + "helloST", "invalid leading byte"},
        {{kByteC2Token, kByteA2Token}, "¢", "valid two-byte codepoint"},
        {{kByteF0Token, kByte9FToken, kByte98Token, kByte80Token},
         "😀",
         "valid four-byte codepoint"},
    };
    for (const Utf8Case& test : utf8_cases) {
        const std::string batched = decode_generated(test.tokens, false);
        const std::string split   = decode_generated(test.tokens, true);
        failures += check(batched == test.expected, test.label);
        failures += check(split == test.expected, test.label);
        failures += check(split == batched,
                          "generated UTF-8 recovery changed across decode-round boundaries");
    }

    auto repaired_stop_prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy repaired_stop;
    repaired_stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto repaired_stop_session = frontend.make_output_session(repaired_stop_prompt, repaired_stop);
    const auto repaired_stop_decision = repaired_stop_session.preview_model(
        std::array<ninfer::TokenId, 3>{10, 1, 2}, 3, ninfer::FinishReason::OutputLimit);
    failures += check(repaired_stop_decision.finish_reason == ninfer::FinishReason::StopString,
                      "UTF-8 recovery hid a following stop string");
    const auto repaired_stop_output = repaired_stop_session.commit_preview();
    failures += check(channel_text(repaired_stop_output, ninfer::OutputChannel::Content) ==
                          replacement + "hello",
                      "UTF-8 recovery changed stop-string publication");

    auto repaired_reasoning_prompt  = thinking_prompt(frontend);
    auto repaired_reasoning_session = frontend.make_output_session(repaired_reasoning_prompt, {});
    const auto repaired_reasoning_decision = repaired_reasoning_session.preview_model(
        std::array<ninfer::TokenId, 3>{10, 3, 4}, 3, ninfer::FinishReason::OutputLimit);
    failures +=
        check(repaired_reasoning_decision.finish_reason == ninfer::FinishReason::OutputLimit,
              "UTF-8 recovery changed reasoning termination");
    const auto repaired_reasoning_output = repaired_reasoning_session.commit_preview();
    failures += check(channel_text(repaired_reasoning_output, ninfer::OutputChannel::Reasoning) ==
                              replacement + "thought" &&
                          channel_text(repaired_reasoning_output, ninfer::OutputChannel::Content) ==
                              "answer",
                      "UTF-8 recovery changed reasoning/content channel routing");

    auto eos_prompt         = frontend.prepare_tokens({0});
    auto eos_session        = frontend.make_output_session(eos_prompt, {});
    const auto eos_decision = eos_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 2,
                                                        ninfer::FinishReason::OutputLimit);
    failures += check(eos_decision.accepted_tokens == 1 &&
                          eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "default EOS token did not end generation");
    const auto eos = eos_session.commit_preview();
    failures += check(eos.empty(), "default EOS token was published");

    auto raw_prompt  = frontend.prepare_tokens({0});
    auto raw_session = frontend.make_output_session(
        raw_prompt, {}, ninfer::OutputOptions{.raw = true, .preserve_special_tokens = false});
    const auto raw_eos_decision = raw_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 2,
                                                            ninfer::FinishReason::OutputLimit);
    failures += check(raw_eos_decision.accepted_tokens == 1 &&
                          raw_eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "raw EOS token did not end generation");
    const auto raw_eos = raw_session.commit_preview();
    failures += check(channel_text(raw_eos, ninfer::OutputChannel::Content) == "<eos>",
                      "raw output did not preserve the terminal special token");
    return failures;
}

// Gemma 4's media through the shared frontend (Architecture::Gemma4 with the release's
// processor_config.json): a 768 x 512 picture takes its default budget of 280 as 20 x 13 soft tokens
// (60 x 39 patches) between <|image> and <image|>, 60 at low detail and, at high detail, the
// --vision-max-merged bound rounded down to a budget (600: 560, 28 x 19); its patches are
// 2 p / 255 - 1. A 40-frame 640 x 360 video gives 32 frames of 66 soft tokens, each after its
// mm:ss timestamp. Token counting agrees with preparation.
constexpr ninfer::TokenId kGemmaBoi = 255999, kGemmaImage = 258880, kGemmaEoi = 258882,
                          kGemmaVideo = 258884;

struct GemmaFixture {
    std::string tokenizer_json, tokenizer_config_json, chat_template, generation_config,
        processor_config;
};

GemmaFixture gemma_fixture() {
    const FrontendResources base = resources();
    GemmaFixture out;
    out.chat_template =
        "{%- for message in messages -%}<|turn>{{ message.role }}\n"
        "{%- if message.content is string %}{{ message.content }}{% else %}"
        "{%- for item in message.content %}{% if item.type == 'image' %}<|image|>"
        "{%- elif item.type == 'video' %}<|video|>{% elif item.type == 'text' %}{{ item.text }}"
        "{%- endif %}{% endfor %}{% endif %}<turn|>\n{% endfor -%}"
        "{%- if add_generation_prompt %}<|turn>model\n{% endif -%}";
    nlohmann::json tokenizer = nlohmann::json::parse(base.tokenizer_json);
    nlohmann::json config    = nlohmann::json::parse(base.tokenizer_config_json);
    const std::vector<std::pair<int, std::string>> gemma_tokens{
        {40, "<|channel>"}, {41, "<channel|>"}, {42, "<|tool_call>"}, {43, "<tool_call|>"},
        {44, "<|\"|>"},     {kGemmaBoi, "<|image>"}, {kGemmaImage, "<|image|>"},
        {kGemmaEoi, "<image|>"}, {kGemmaVideo, "<|video|>"}};
    for (const auto& [id, content] : gemma_tokens) {
        tokenizer["added_tokens"].push_back(added(id, content, true));
        config["added_tokens_decoder"][std::to_string(id)] = decoder_added(content, true);
    }
    config["chat_template"]   = out.chat_template;
    out.tokenizer_json        = tokenizer.dump();
    out.tokenizer_config_json = config.dump();
    out.generation_config     = base.generation_config_json;
    out.processor_config      = R"({
      "image_processor": {"patch_size": 16, "pooling_kernel_size": 3, "max_soft_tokens": 280,
                          "resample": 3, "rescale_factor": 0.00392156862745098,
                          "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0]},
      "video_processor": {"patch_size": 16, "pooling_kernel_size": 3, "max_soft_tokens": 70,
                          "num_frames": 32, "image_mean": [0.0, 0.0, 0.0],
                          "image_std": [1.0, 1.0, 1.0]}})";
    return out;
}

Frontend make_gemma_frontend(const GemmaFixture& fixture) {
    ninfer::models::qwen3_5::FrontendResources parsed;
    parsed.tokenizer_json         = fixture.tokenizer_json;
    parsed.tokenizer_config_json  = fixture.tokenizer_config_json;
    parsed.chat_template_jinja    = fixture.chat_template;
    parsed.generation_config_json = fixture.generation_config;
    parsed.processor_config_json  = fixture.processor_config;
    parsed.tokenizer = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{
        fixture.tokenizer_json, fixture.tokenizer_config_json, fixture.generation_config});
    parsed.public_token_count = static_cast<std::uint32_t>(parsed.tokenizer->vocab_size());
    FrontendOptions options;
    options.architecture             = ninfer::models::Architecture::Gemma4;
    options.vision_enabled           = true;
    options.max_context              = 1U << 20;
    options.vision_max_merged_tokens = 600;
    return ninfer::models::qwen3_5::make_frontend(parsed, options);
}

int test_gemma_media_layout() {
    const GemmaFixture fixture = gemma_fixture();
    const Frontend frontend    = make_gemma_frontend(fixture);
    int failures               = 0;
    const auto bytes           = block_ppm(768, 512, 91);
    std::vector<std::array<std::uint8_t, 32>> digests;
    struct Case {
        ninfer::ImageDetail detail;
        int grid_w, grid_h;
    };
    for (const Case c : {Case{ninfer::ImageDetail::Auto, 60, 39}, Case{ninfer::ImageDetail::Low, 30, 18},
                         Case{ninfer::ImageDetail::High, 84, 57}}) {
        auto input = image_text_input(bytes, "Describe it.", "gemma.ppm");
        input.messages[0].parts[0].media.image_detail = c.detail;
        const std::size_t counted = frontend.count_tokens(input);
        const auto prepared       = frontend.prepare(std::move(input));
        const auto& data          = FrontendFactory::inspect(prepared);
        const std::size_t tokens  = std::size_t(c.grid_w / 3) * (c.grid_h / 3);
        if (data.vision_items.size() != 1 || data.media_payloads.size() != 1) {
            failures += check(false, "a Gemma picture did not make one vision item");
            continue;
        }
        const auto& item = data.vision_items.front();
        digests.push_back(item.content_digest);
        failures += check(item.grid.temporal == 1 && item.grid.width == c.grid_w &&
                              item.grid.height == c.grid_h && item.token_spans.size() == 1 &&
                              item.token_spans.front().count == tokens &&
                              counted == data.token_ids.size(),
                          "a Gemma picture's grid, soft tokens or token count is wrong");
        const auto span = item.token_spans.front();
        bool layout     = span.begin > 0 && data.token_ids[span.begin - 1] == kGemmaBoi &&
                      span.begin + span.count < data.token_ids.size() &&
                      data.token_ids[span.begin + span.count] == kGemmaEoi;
        for (std::size_t i = span.begin; i < span.begin + span.count; ++i) {
            layout &= data.token_ids[i] == kGemmaImage && data.token_types[i] == 1;
        }
        failures += check(layout, "a Gemma picture's soft tokens are not <|image> <|image|>... <image|>");
        const auto patches = data.media_payloads.front()->span();
        failures += check(patches.size() == std::size_t(c.grid_w) * c.grid_h * 768 &&
                              std::all_of(patches.begin(), patches.end(),
                                          [](std::uint16_t v) {
                                              return v == bf16_bits(2.0F * 91.0F / 255.0F - 1.0F);
                                          }),
                          "a Gemma picture's patches are not 2 p / 255 - 1");
    }
    failures += check(digests.size() == 3 && digests[0] != digests[1] && digests[1] != digests[2],
                      "one picture at different budgets shared a vision identity");

    {
        // A cache boundary after a message's last part that is a picture (OpenAI's automatic
        // boundary) lands after its <image|>: Gemma writes <|image|> with no closing marker.
        ninfer::MessagePart picture;
        picture.kind              = ninfer::MessagePartKind::Media;
        picture.media.kind        = ninfer::MediaKind::Image;
        picture.media.bytes       = bytes;
        picture.media.media_type  = "image/x-portable-pixmap";
        picture.media.source_name = "gemma.ppm";
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "Describe it.", .media = {}});
        message.parts.push_back(std::move(picture));
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
            .after_message_count      = 1,
            .kind                     = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
            .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
            .after_message_part_count = 2,
        });
        const auto prepared = frontend.prepare(std::move(input));
        const auto& data    = FrontendFactory::inspect(prepared);
        const auto marked   = std::find_if(
            data.context_cache.opportunities.begin(), data.context_cache.opportunities.end(),
            [](const auto& opportunity) {
                return ninfer::has_shared_candidate_evidence(
                    opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
            });
        bool follows = false;
        if (marked != data.context_cache.opportunities.end() && data.vision_items.size() == 1 &&
            data.vision_items.front().token_spans.size() == 1) {
            const auto span = data.vision_items.front().token_spans.front();
            follows         = span.begin + span.count < data.token_ids.size() &&
                      data.token_ids[span.begin + span.count] == kGemmaEoi &&
                      marked->frontier == span.begin + span.count + 1;
        }
        failures += check(follows, "a boundary after a Gemma picture did not follow its <image|>");
    }

    ninfer::MessagePart video;
    video.kind              = ninfer::MessagePartKind::Media;
    video.media.kind        = ninfer::MediaKind::Video;
    video.media.bytes       = [] {
        const std::string data = read_file(NINFER_SOURCE_DIR "/examples/cli/media/temporal_events.mp4");
        return std::vector<std::uint8_t>(data.begin(), data.end());
    }();
    video.media.media_type  = "video/mp4";
    video.media.source_name = "temporal_events.mp4";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(video));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const std::size_t counted = frontend.count_tokens(input);
    const auto prepared       = frontend.prepare(std::move(input));
    const auto& data          = FrontendFactory::inspect(prepared);
    if (data.vision_items.size() != 1) { return failures + check(false, "a Gemma video did not make one vision item"); }
    const auto& item = data.vision_items.front();
    bool frames = item.grid.temporal == 32 && item.grid.width == 33 && item.grid.height == 18 &&
                  item.token_spans.size() == 32 && item.timestamps.size() == 32 &&
                  counted == data.token_ids.size();
    for (std::size_t f = 0; frames && f < item.token_spans.size(); ++f) {
        const auto span = item.token_spans[f];
        // Frame f is source frame f * 40 / 32 of an 8 fps video.
        const int seconds = (int(f) * 40 / 32) / 8;
        const auto stamp  = fixture_tokens("00:0" + std::to_string(seconds) + " ");
        frames &= span.count == 66 && span.begin > stamp.size() &&
                  data.token_ids[span.begin - 1] == kGemmaBoi &&
                  data.token_ids[span.begin + span.count] == kGemmaEoi &&
                  std::equal(stamp.begin(), stamp.end(),
                             data.token_ids.begin() + std::ptrdiff_t(span.begin - 1 - stamp.size()));
        for (std::size_t i = span.begin; i < span.begin + span.count; ++i) {
            frames &= data.token_ids[i] == kGemmaVideo && data.token_types[i] == 2;
        }
    }
    failures += check(frames, "a Gemma video's frames, timestamps or soft tokens are wrong");
    return failures;
}

int test_disabled_vision() {
    auto source = resources();
    source.preprocessor_config_json.clear();
    source.video_preprocessor_config_json.clear();
    const Frontend frontend = make_frontend(source, false);
    int failures = check(throws_invalid_argument([&] { (void)frontend.prepare(image_input()); }),
                         "Vision-disabled frontend accepted media during prepare");
    failures += check(throws_invalid_argument([&] { (void)frontend.count_tokens(image_input()); }),
                      "Vision-disabled frontend accepted media during token counting");

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    failures += check(frontend.prepare(std::move(input)).summary().prompt_tokens != 0,
                      "Vision-disabled frontend rejected a text prompt");
    return failures;
}

int test_invalid_media_classification() {
    const Frontend frontend = make_frontend(resources());
    auto invalid_image      = [] {
        ninfer::PromptInput input                    = image_input();
        input.messages[0].parts[0].media.bytes       = {0x00, 0x01, 0x02};
        input.messages[0].parts[0].media.source_name = "invalid-image.bin";
        return input;
    };
    auto is_invalid_media = [](const auto& operation) {
        try {
            operation();
        } catch (const ninfer::RequestError& error) {
            return error.kind() == ninfer::RequestErrorKind::InvalidMedia;
        }
        return false;
    };
    int failures = check(is_invalid_media([&] { (void)frontend.prepare(invalid_image()); }),
                         "invalid image preparation lost its typed request error");
    failures += check(is_invalid_media([&] { (void)frontend.count_tokens(invalid_image()); }),
                      "invalid image token counting lost its typed request error");
    return failures;
}

int test_media_cache_reuses_immutable_payload() {
    const Frontend frontend = make_frontend(resources());
    auto first              = frontend.prepare(image_input());
    auto second             = frontend.prepare(image_input());
    const auto& first_data  = FrontendFactory::inspect(first);
    const auto& second_data = FrontendFactory::inspect(second);
    int failures            = check(
        first_data.prepare.media_cache_misses == 1 && first_data.prepare.media_cache_hits == 0 &&
            first_data.prepare.built_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "first media preparation did not publish one cache miss");
    failures += check(
        second_data.prepare.media_cache_hits == 1 && second_data.prepare.media_cache_misses == 0 &&
            second_data.prepare.built_patch_bytes == 0 &&
            second_data.prepare.reused_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "second media preparation did not use the prepared-media cache");
    failures +=
        check(first_data.media_payloads.size() == 1 && second_data.media_payloads.size() == 1 &&
                  first_data.media_payloads.front() == second_data.media_payloads.front(),
              "cache hit did not share the immutable per-item patch payload");
    const ninfer::MediaCacheSummary cache = frontend.media_cache_summary();
    failures += check(cache.entries == 1 && cache.misses == 1 && cache.hits == 1 &&
                          cache.retained_bytes == 16 * 1536 * sizeof(std::uint16_t) &&
                          cache.live_bytes == cache.retained_bytes &&
                          cache.preprocess_threads >= 1 && cache.preprocess_threads <= 16,
                      "Frontend media-cache accounting does not describe the retained payload");
    return failures;
}

int test_media_payload_outlives_frontend_cache() {
    ninfer::models::qwen3_5::PreparedPrompt survivor;
    {
        const Frontend frontend = make_frontend(resources());
        survivor                = frontend.prepare(image_input());
    }
    const auto& data = FrontendFactory::inspect(survivor);
    return check(data.media_payloads.size() == 1 && data.media_payloads.front() &&
                     data.media_payloads.front()->patch_elements == 16 * 1536 &&
                     nearly_equal(bf16_value(data.media_payloads.front()->span().front()), -1.0F),
                 "request-pinned media payload did not survive its Frontend cache owner");
}

int test_optional_vision_output_live_account() {
    fi::MediaPreprocessCache cache(0, 8192, 1);
    auto patches = cache.allocate_payload(3072, {});
    int failures = check(cache.stats().live_bytes == 6144, "existing patch bytes");
    auto output  = cache.try_allocate_payload(1024);
    failures += check(bool(output) && cache.stats().live_bytes == 8192,
                      "Vision output charged to shared account");
    const auto evictions = cache.stats().evictions;
    failures += check(!cache.try_allocate_payload(1) && cache.stats().live_bytes == 8192 &&
                          cache.stats().evictions == evictions,
                      "Vision output at full budget refuses without eviction");
    if (output) {
        output->mutable_span()[0] = 0x3f80;
        auto alias                = output;
        output.reset();
        failures += check(cache.stats().live_bytes == 8192 && alias->span()[0] == 0x3f80,
                          "Vision output retained until last owner");
        alias.reset();
    }
    failures += check(cache.stats().live_bytes == 6144, "Vision output release");
    failures += check(!cache.try_allocate_payload(0) &&
                          !cache.try_allocate_payload(std::numeric_limits<std::size_t>::max()),
                      "Vision output rejects empty or overflow");
    patches.reset();
    failures += check(cache.stats().live_bytes == 0, "all media bytes released");
    // The memory account outlives its cache owner.
    std::shared_ptr<ninfer::models::qwen3_5::PreparedMediaPayload> survivor;
    {
        fi::MediaPreprocessCache temporary(0, 8192, 1);
        survivor = temporary.try_allocate_payload(4096);
    }
    failures += check(bool(survivor), "Vision output lifetime independent of cache");
    survivor.reset();
    std::cout << "VISION_OUTPUT_ACCOUNT_TEST failures=" << failures << std::endl;
    return failures;
}

int test_vision_embedding_input_identity() {
    namespace q  = ninfer::models::qwen3_5;
    namespace rt = ninfer::runtime;
    rt::VisionDigest encoder{};
    encoder[0] = 1;
    q::VisionItem item;
    item.grid              = {1, 2, 2};
    item.patch_count       = 4;
    item.content_digest[0] = 7;
    item.token_spans       = {{.begin = 8, .count = 1}};
    q::PreparedMediaPayload payload;
    const auto input = [&](const q::VisionItem& of, std::uint64_t first = 0) {
        return q::vision_embedding_key(encoder, of, payload, first, 1, 4).input;
    };
    const auto key      = q::vision_embedding_key(encoder, item, payload, 0, 1, 4);
    int failures        = check(key.elements() == 4, "qualified input key");
    auto changed        = item;
    changed.patch_begin = 123;
    changed.token_spans = {{.begin = 99, .count = 1}};
    failures += check(input(changed) == key.input, "prompt placement excluded");
    changed                   = item;
    changed.content_digest[0] = 8;
    failures += check(input(changed) != key.input, "media content included");
    changed             = item;
    changed.grid.height = 1;
    changed.grid.width  = 4;
    failures += check(input(changed) != key.input, "geometry included");
    changed          = item;
    changed.modality = q::PromptModality::Video;
    failures += check(input(changed) != key.input, "modality included");
    failures += check(input(item, 8) != key.input, "the unit of a video included");
    payload.backing_offset = 8;
    failures += check(input(item) == input(item), "stable for a slice of a video");
    failures += check(input(item) != key.input, "the slice of a video included");
    payload.backing_offset = 0;
    failures += check(q::vision_embedding_key(encoder, item, payload, 0, 2, 2).input != key.input,
                      "shape included");
    changed                = item;
    changed.content_digest = {};
    failures += check(!q::vision_embedding_key(encoder, changed, payload, 0, 1, 4).elements(),
                      "media without a digest bypass");
    failures += check(q::vision_encoder_instance() != q::vision_encoder_instance(),
                      "an encoder of its own for each loaded model");
    fi::MediaPreprocessCache storage(8, 8, 1);
    rt::VisionEmbeddingCache& cache = storage;
    rt::VisionEmbeddingKey small{.rows = 1, .width = 4};
    small.encoder[0] = 1;
    small.input[0]   = 1;
    bool caught      = false;
    try {
        (void)cache.capture(small, [](auto) { throw std::runtime_error("transfer failed"); });
    } catch (const std::runtime_error&) { caught = true; }
    failures += check(caught && !cache.lookup(small) && storage.stats().live_bytes == 0,
                      "failed transfer releases the allocation without publication");
    const std::uint16_t* written = nullptr;
    const auto kept              = cache.capture(small, [&](auto dst) {
        written = dst.data();
        dst[0]  = 0x3f80;
        failures += check(!cache.lookup(small) && storage.stats().live_bytes == 8,
                                       "capture charged but invisible during transfer");
    });
    failures += check(kept && kept.span().data() == written,
                      "one output fits exactly in the live budget and comes back");
    auto hit = cache.lookup(small);
    failures += check(hit && hit.span().data() == written && hit.span()[0] == 0x3f80,
                      "the cache publishes the charged output without a second copy");
    small.input[0] = 2;
    bool copied    = false;
    failures += check(!cache.capture(small, [&](auto) { copied = true; }) && !copied,
                      "a refused allocation skips the transfer");
    std::cout << "VISION_EMBEDDING_INPUT_IDENTITY_TEST failures=" << failures << std::endl;
    return failures;
}

int test_universal_vision_embedding_contract() {
    namespace rt = ninfer::runtime;
    fi::MediaPreprocessCache storage(16, 32, 1);
    rt::VisionEmbeddingCache& cache = storage;
    rt::VisionEmbeddingKey key{.rows = 2, .width = 2};
    const std::array<std::uint16_t, 4> values{0x3f80, 0x8000, 0x7fc1, 0xffff};
    auto copy = [&](std::span<std::uint16_t> dst) {
        std::copy(values.begin(), values.end(), dst.begin());
    };
    int failures =
        check(!cache.lookup(key) && !cache.capture(key, copy), "unqualified identity bypass");
    key.encoder[0] = 1;
    key.input[0]   = 2;
    failures +=
        check(!cache.lookup(key) && cache.capture(key, copy), "model-neutral miss and store");
    auto hit = cache.lookup(key);
    failures += check(hit && std::equal(values.begin(), values.end(), hit.span().begin()),
                      "exact BF16 bit patterns");
    auto other       = key;
    other.encoder[0] = 3;
    failures += check(!cache.lookup(other), "different encoder misses");
    other          = key;
    other.input[0] = 3;
    failures += check(!cache.lookup(other), "different input misses");
    other          = key;
    other.modality = rt::VisionEmbeddingModality::Video;
    failures += check(!cache.lookup(other), "different modality misses");
    other       = key;
    other.rows  = 1;
    other.width = 4;
    failures += check(!cache.lookup(other), "same size different shape misses");
    other      = key;
    other.rows = ~std::uint64_t{0};
    failures += check(!cache.lookup(other) && !cache.capture(other, copy), "overflow bypass");
    other          = key;
    other.input[0] = 4;
    failures += check(bool(cache.capture(other, copy)), "second entry");
    other.input[0] = 5;
    failures += check(cache.capture(other, copy) && !cache.lookup(key) && hit &&
                          hit.span()[2] == 0x7fc1 && storage.stats().live_bytes == 24,
                      "eviction preserves accounted lease");
    hit = {};
    failures += check(storage.stats().live_bytes == 16, "lease releases live bytes");
    std::cout << "UNIVERSAL_VISION_EMBEDDING_CONTRACT_TEST failures=" << failures << std::endl;
    return failures;
}

int test_vision_embedding_store() {
    using fi::MediaCacheStage;
    fi::MediaPreprocessCache cache(16, 32, 1);
    fi::MediaCacheKey a{.modality = fi::Modality::Image, .stage = MediaCacheStage::VisionEmbedding};
    auto b      = a;
    b.digest[0] = 1;
    auto c      = a;
    c.modality  = fi::Modality::Video;
    auto patch  = a;
    patch.stage = MediaCacheStage::Patches;
    std::array<std::uint16_t, 4> x{0x3f80, 0xbf80, 0, 0x4000};
    auto y     = x;
    y[0]       = 0;
    auto store = [](auto& target, const auto& key, const auto& values) {
        return bool(target.capture_vision_embedding(key, values.size(), [&](auto dst) {
            std::copy(values.begin(), values.end(), dst.begin());
        }));
    };
    int failures = check(!cache.find_vision_embedding(a, 4), "embedding initial miss");
    failures += check(!store(cache, patch, x), "patch stage refused");
    failures += check(store(cache, a, x), "embedding publication");
    failures += check(store(cache, a, x), "idempotent publication");
    failures += check(store(cache, a, y) && cache.find_vision_embedding(a, 4)->span()[0] == x[0],
                      "a published embedding stays");
    failures += check(!cache.find_vision_embedding(a, 5), "shape mismatch misses");
    auto pinned = cache.find_vision_embedding(a, 4);
    failures += check(pinned && std::equal(x.begin(), x.end(), pinned->span().begin()),
                      "embedding BF16 is exact");
    failures += check(store(cache, b, y), "second embedding");
    failures += check(store(cache, c, x), "video embedding");
    failures += check(!cache.find_vision_embedding(a, 4) && pinned && pinned->span()[0] == x[0],
                      "evicted output remains pinned");
    failures += check(cache.stats().retained_bytes == 16 && cache.stats().live_bytes == 24,
                      "evicted reference charged to same live account");
    pinned.reset();
    failures += check(cache.stats().live_bytes == 16, "evicted reference released");
    fi::MediaCacheRequestStats request;
    auto built = cache.get_or_prepare(
        patch, {},
        [&] {
            auto p = cache.allocate_payload(4, {});
            std::copy(y.begin(), y.end(), p->mutable_span().begin());
            return fi::PreparedMedia{.item = {}, .payload = p};
        },
        request);
    failures += check(built.payload && built.payload->span()[0] == 0 &&
                          !cache.find_vision_embedding(b, 4) && cache.find_vision_embedding(c, 4) &&
                          cache.stats().retained_bytes == 16,
                      "shared LRU and stage separation");
    auto full = cache.try_allocate_payload(8);
    failures += check(full && cache.stats().live_bytes == 32 && !store(cache, a, x),
                      "full live account bypass");
    full.reset();
    fi::MediaPreprocessCache disabled(0, 32, 1);
    failures += check(!store(disabled, a, x) && disabled.stats().live_bytes == 0, "disabled cache");
    std::cout << "VISION_EMBEDDING_STORE_TEST failures=" << failures << std::endl;
    return failures;
}


int test_media_live_bytes_follow_last_payload_reference() {
    fi::MediaPreprocessCache cache(0, 1ULL << 20, 1);
    auto payload = cache.allocate_payload(1536, {});
    int failures = check(cache.stats().live_bytes == 1536 * sizeof(std::uint16_t),
                         "media live-byte account did not charge the allocated payload");
    payload.reset();
    failures += check(cache.stats().live_bytes == 0,
                      "media live-byte account did not release the final payload reference");
    return failures;
}

int test_media_cache_singleflight() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20);
    fi::MediaCacheKey key;
    key.digest.front() = 0x5a;

    std::promise<void> producer_started;
    std::future<void> producer_started_future = producer_started.get_future();
    std::promise<void> release_producer;
    std::shared_future<void> release_future = release_producer.get_future().share();
    std::atomic<int> builders{0};
    std::array<fi::PreparedMedia, 2> results;
    std::array<std::exception_ptr, 2> errors;
    std::array<fi::MediaCacheRequestStats, 2> request_stats;

    const auto builder = [&]() {
        const int count = ++builders;
        if (count == 1) { producer_started.set_value(); }
        release_future.wait();
        auto payload                    = cache->allocate_payload(1536, {});
        payload->mutable_span().front() = 42;
        fi::VisionItem item;
        item.grid = {1, 1, 1};
        return fi::PreparedMedia{std::move(item), std::move(payload)};
    };
    const auto run = [&](std::size_t index) {
        try {
            results[index] = cache->get_or_prepare(key, {}, builder, request_stats[index]);
        } catch (...) { errors[index] = std::current_exception(); }
    };

    std::thread first(run, 0);
    producer_started_future.wait();
    std::thread second(run, 1);
    const auto wait_limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (cache->stats().singleflight_waits == 0 &&
           std::chrono::steady_clock::now() < wait_limit) {
        std::this_thread::yield();
    }
    release_producer.set_value();
    first.join();
    second.join();

    return check(!errors[0] && !errors[1] && builders == 1 && results[0].payload &&
                     results[0].payload == results[1].payload &&
                     cache->stats().singleflight_waits == 1,
                 "concurrent identical media did not collapse into one preprocessing flight");
}

int test_media_cache_runs_independent_misses_in_parallel() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20, 4);
    std::array<fi::PendingMedia, 4> pending;
    std::atomic<int> started{0};
    std::atomic<int> active{0};
    std::atomic<int> maximum_active{0};

    for (std::size_t index = 0; index < pending.size(); ++index) {
        fi::MediaCacheKey key;
        key.digest.front() = static_cast<std::uint8_t>(index + 1);
        pending[index]     = cache->begin_prepare(key, {}, [&, index] {
            ++started;
            const int now = ++active;
            int maximum   = maximum_active.load();
            while (now > maximum && !maximum_active.compare_exchange_weak(maximum, now)) {}
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (started.load() != static_cast<int>(pending.size()) &&
                   std::chrono::steady_clock::now() < limit) {
                std::this_thread::yield();
            }
            auto payload                    = cache->allocate_payload(1536, {});
            payload->mutable_span().front() = static_cast<std::uint16_t>(index);
            --active;
            fi::VisionItem item;
            item.grid = {1, 1, 1};
            return fi::PreparedMedia{std::move(item), std::move(payload)};
        });
    }

    fi::MediaCacheRequestStats request_stats;
    std::array<fi::PreparedMedia, 4> results;
    for (std::size_t index = 0; index < pending.size(); ++index) {
        results[index] = cache->await(pending[index], {}, request_stats);
    }
    return check(started == 4 && maximum_active == 4 && request_stats.misses == 4 &&
                     cache->stats().preprocess_threads == 4 && results.back().payload &&
                     results.back().payload->span().front() == 3,
                 "independent media misses did not use the bounded preprocessing pool");
}

int test_many_images_prepare_in_one_parallel_batch() {
    const Frontend frontend = make_frontend(resources());
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    for (int index = 0; index < 19; ++index) {
        ninfer::MessagePart image;
        image.kind               = ninfer::MessagePartKind::Media;
        image.media.kind         = ninfer::MediaKind::Image;
        image.media.bytes        = gradient_ppm();
        image.media.bytes.back() = static_cast<std::uint8_t>(index);
        image.media.media_type   = "image/x-portable-pixmap";
        image.media.source_name  = "parallel-" + std::to_string(index) + ".ppm";
        message.parts.push_back(std::move(image));
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    return check(data.vision_items.size() == 19 && data.media_payloads.size() == 19 &&
                     data.prepare.media_cache_misses == 19 && data.prepare.raw_patches == 19 * 16 &&
                     frontend.media_cache_summary().preprocess_threads > 1,
                 "one request with 19 distinct images did not complete as a parallel media batch");
}

int test_media_preparation_cancellation() {
    const Frontend frontend = make_frontend(resources());
    ninfer::PreparationControl control{
        .deadline     = {},
        .cancellation = ninfer::CancellationView([] { return true; }),
    };
    try {
        (void)frontend.prepare(image_input(), control);
    } catch (const ninfer::RequestError& error) {
        return check(error.kind() == ninfer::RequestErrorKind::Cancelled &&
                         frontend.media_cache_summary().entries == 0,
                     "cancelled media preparation published a cache entry");
    }
    return check(false, "cancelled media preparation completed successfully");
}

int test_ngram_proposal_only_sources() {
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled        = false;
    options.max_context           = 8192;
    const Frontend plain          = make_frontend(resources(), options);
    options.ngram_sources_enabled = true;
    const Frontend enhanced       = make_frontend(resources(), options);
    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back({.kind = ninfer::MessagePartKind::Text,
                          .text = "1: user text\n2: must not\n3: become a shadow\n"});
    input.messages.push_back(user);
    ninfer::ChatMessage tool;
    tool.role = ninfer::ChatRole::Tool;
    tool.parts.push_back({.kind = ninfer::MessagePartKind::Text,
                          .text = "40: def f():\n41:     x = 1\n42:     return x\n"});
    input.messages.push_back(tool);
    auto a             = plain.prepare(input);
    auto b             = enhanced.prepare(input);
    const auto& before = FrontendFactory::inspect(a);
    const auto& after  = FrontendFactory::inspect(b);
    int failures       = check(
        before.token_ids == after.token_ids && before.positions == after.positions &&
            before.token_types == after.token_types && before.rope_delta == after.rope_delta &&
            before.starts_in_reasoning == after.starts_in_reasoning,
        "ngram sources changed target input");
    failures += check(before.ngram_sources.empty() && after.ngram_sources.size() == 1 &&
                          after.ngram_sources[0] ==
                              enhanced.tokenize_text("def f():\n    x = 1\n    return x\n"),
                      "ngram tool sources lost provenance/indentation");
    failures += check(!after.ngram_boundaries.empty(), "ngram special-token boundaries absent");
    options.ngram_archive_enabled            = true;
    const Frontend retaining                 = make_frontend(resources(), options);
    auto retained_input                      = input;
    retained_input.options.preserve_thinking = true;
    ninfer::ChatMessage assistant;
    assistant.role              = ninfer::ChatRole::Assistant;
    assistant.reasoning_content = "Private reasoning about the edit.";
    assistant.parts.push_back(
        {.kind = ninfer::MessagePartKind::Text, .text = "Final code goes here."});
    retained_input.messages.push_back(assistant);
    auto retained_prompt = retaining.prepare(retained_input);
    const auto& retained = FrontendFactory::inspect(retained_prompt);
    using namespace ninfer::models::qwen3_5;
    const auto has_source = [&](std::string_view text, NgramSourceKind kind) {
        const auto expected = retaining.tokenize_text(text);
        return std::any_of(retained.ngram_archive_sources.begin(),
                           retained.ngram_archive_sources.end(), [&](const auto& source) {
                               return source.kind == kind &&
                                      std::search(source.tokens.begin(), source.tokens.end(),
                                                  expected.begin(),
                                                  expected.end()) != source.tokens.end();
                           });
    };
    failures +=
        check(has_source("40: def f():", NgramSourceKind::Tool) &&
                  has_source("Private reasoning about the edit.", NgramSourceKind::Reasoning) &&
                  has_source("Final code goes here.", NgramSourceKind::Generated),
              "archive source roles or reasoning classification lost");
    failures += check(!has_source("assistant\n", NgramSourceKind::Generated),
                      "archive indexed role header");
    const auto target_tokens = retained.token_ids;
    NgramArchive archive;
    auto lease = retained_prompt.bind_ngram(archive, {.key = "frontend-session"});
    failures +=
        check(lease && retained.token_ids == target_tokens && archive.publish(std::move(lease)),
              "archive binding changed target tokens or failed to publish");
    auto compacted_prompt =
        retaining.prepare_tokens(retaining.tokenize_text("New compacted summary."));
    auto compacted = compacted_prompt.bind_ngram(archive, {.key = "frontend-session"});
    failures += check(compacted && compacted->snapshot()->source_count() >= 4,
                      "prepared source views did not survive compaction");
    compacted.reset();
    failures += check(!compacted_prompt.bind_ngram(archive, {}) &&
                          !FrontendTestAccess::inspect(compacted_prompt).ngram_snapshot,
                      "unbound prepared prompt retained a previous archive view");
    // A request that does not draft reads one token: its prompt carries the same target input
    // and no proposal sources, index or archive views.
    auto reading_input                         = retained_input;
    reading_input.options.speculative_drafting = false;
    auto reading_prompt                        = retaining.prepare(reading_input);
    const auto& reading                        = FrontendFactory::inspect(reading_prompt);
    auto drafting_tokens                       = retaining.prepare_tokens(retained.token_ids);
    auto reading_tokens      = retaining.prepare_tokens(retained.token_ids, true, false, false);
    const auto& raw_drafting = FrontendTestAccess::inspect(drafting_tokens);
    const auto& raw_reading  = FrontendTestAccess::inspect(reading_tokens);
    failures +=
        check(reading.token_ids == retained.token_ids && reading.positions == retained.positions &&
                  reading.block_hashes == retained.block_hashes && retained.ngram_index &&
                  !reading.ngram_index && reading.ngram_sources.empty() &&
                  reading.ngram_archive_sources.empty(),
              "a prompt prepared without drafting kept n-gram work or changed its input");
    failures += check(raw_drafting.ngram_index && !raw_reading.ngram_index &&
                          !raw_drafting.ngram_archive_sources.empty() &&
                          raw_reading.ngram_archive_sources.empty() &&
                          raw_reading.token_ids == raw_drafting.token_ids &&
                          raw_reading.block_hashes == raw_drafting.block_hashes,
                      "raw tokens prepared without drafting kept n-gram work");
    options.max_context    = 128;
    const Frontend bounded = make_frontend(resources(), options);
    std::string oversized;
    for (unsigned i = 1; i <= 1024; ++i) {
        oversized += std::to_string(i) + ": value = 123456789\n";
    }
    input.messages.back().parts[0].text = std::move(oversized);
    failures += check(throws_context_length([&] { (void)bounded.prepare(input); }),
                      "proposal sources bypassed the target context limit");
    std::atomic<unsigned> checks{0};
    ninfer::PreparationControl control{
        .deadline     = {},
        .cancellation = ninfer::CancellationView([&] { return checks.fetch_add(1) >= 3; }),
    };
    try {
        (void)bounded.prepare(input, control);
        failures += check(false, "cancelled shadow-source tokenization completed");
    } catch (const ninfer::RequestError& error) {
        failures += check(error.kind() == ninfer::RequestErrorKind::Cancelled && checks.load() == 4,
                          "shadow-source cancellation lost priority to the target context error");
    }
    return failures;
}

} // namespace

constexpr std::string_view kForcedToolDefinition =
    R"({"type":"function","function":{"name":"TaskUpdate","parameters":{"type":"object","properties":{"taskId":{"type":"string"}},"required":["taskId"]}}})";

// A forced tool choice ends the generation prompt with the call opener, so the answer can only
// continue inside that call, and the decoder has to own an opener the model never emits.
int test_forced_tool_call(const Frontend& frontend) {
    fi::ChatRenderOptions forced;
    forced.enable_thinking  = false;
    forced.forced_tool_name = "TaskUpdate";
    forced.tool_jsons.emplace_back(kForcedToolDefinition);
    const std::string prompt_text =
        render_chat_text({chat_message(ninfer::ChatRole::User, "x")}, forced);
    int failures = check(prompt_text.ends_with("<tool_call>\n<function=TaskUpdate>\n"),
                         "forced tool choice did not end the generation prompt with its opener");
    failures += check(prompt_text.find("<think>\n\n</think>") != std::string::npos,
                      "forced tool choice did not keep the reasoning block closed");

    // The syntax picks the opener and nothing else: Gemma's call form replaces Qwen's at the end of
    // the same prompt.
    fi::ChatRenderOptions gemma_forced = forced;
    gemma_forced.tool_call_syntax      = fi::ToolCallSyntax::Gemma;
    const std::string gemma_prompt =
        render_chat_text({chat_message(ninfer::ChatRole::User, "x")}, gemma_forced);
    constexpr std::string_view kQwenOpener  = "<tool_call>\n<function=TaskUpdate>\n";
    constexpr std::string_view kGemmaOpener = "<|tool_call>call:TaskUpdate{";
    failures += check(gemma_prompt.ends_with(kGemmaOpener) && prompt_text.ends_with(kQwenOpener) &&
                          std::string_view(gemma_prompt)
                                  .substr(0, gemma_prompt.size() - kGemmaOpener.size()) ==
                              std::string_view(prompt_text)
                                  .substr(0, prompt_text.size() - kQwenOpener.size()),
                      "the Gemma syntax did not change only the forced call's opener");

    fi::ChatRenderOptions thinking = forced;
    thinking.enable_thinking       = true;
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "x")}, thinking);
                      }),
                      "a forced tool call was opened inside a thinking prompt");

    fi::ChatRenderOptions closed_turn = forced;
    closed_turn.add_generation_prompt = false;
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(ninfer::ChatRole::User, "x")}, closed_turn);
              }),
              "a forced tool call was opened without an answer to open");

    fi::ChatRenderOptions no_tools = forced;
    no_tools.tool_jsons.clear();
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "x")}, no_tools);
                      }),
                      "a forced tool call was opened with no tool declared");

    struct ForcedOutcome {
        std::vector<ninfer::GeneratedToolCall> calls;
        ninfer::ToolCallParseDiagnostics diagnostics;
        std::string content;
    };

    const auto forced_session = [&](const std::string& continuation) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.enable_thinking  = false;
        input.options.forced_tool_name = "TaskUpdate";
        input.options.tool_jsons.emplace_back(kForcedToolDefinition);
        auto prompt  = frontend.prepare(std::move(input));
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        const std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(continuation);
        (void)session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                    ninfer::FinishReason::OutputLimit);
        const auto output = session.commit_preview();
        return ForcedOutcome{.calls       = session.take_tool_calls(),
                             .diagnostics = session.tool_call_parse_diagnostics(),
                             .content     = channel_text(output, ninfer::OutputChannel::Content)};
    };

    const ForcedOutcome complete =
        forced_session("\n<parameter=taskId>\n1\n</parameter>\n</function>\n</tool_call>");
    failures += check(complete.calls.size() == 1 && complete.calls.front().name == "TaskUpdate" &&
                          !complete.diagnostics.forced_call_closed && complete.content.empty(),
                      "the seeded opener did not complete the model's call");

    const ForcedOutcome unclosed =
        forced_session("\n<parameter=taskId>\n1\n</parameter>\n</function>");
    failures += check(unclosed.calls.size() == 1 && unclosed.calls.front().name == "TaskUpdate" &&
                          unclosed.diagnostics.forced_call_closed && unclosed.content.empty(),
                      "a turn ending on the closed function did not become the forced call");

    const ForcedOutcome truncated = forced_session("\n<parameter=taskId>\n1\n</par");
    // An unfinished argument is not completed into the forced call: it is reported back to the
    // model as a malformed call naming the intended tool, and no markup leaks into content.
    failures += check(truncated.calls.size() == 1 &&
                          truncated.calls.front().name == "malformed_tool_call" &&
                          truncated.calls.front().arguments_json.find("TaskUpdate") !=
                              std::string::npos &&
                          !truncated.diagnostics.forced_call_closed &&
                          truncated.diagnostics.malformed_call_reported,
                      "an unfinished argument was not reported as a malformed call");
    failures += check(truncated.content.empty(),
                      "a reported malformed call left markup in content");

    // A response format does not replace the call the prompt opened: the grammar takes the call's
    // arguments and further calls, then the end of the turn.
    ninfer::PromptInput input;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "x"}}});
    input.options.enable_thinking  = false;
    input.options.forced_tool_name = "TaskUpdate";
    input.options.tool_jsons.emplace_back(kForcedToolDefinition);
    const auto constrained = frontend.make_output_session(
        frontend.prepare(std::move(input)), {}, {}, {},
        ninfer::StructuredOutputOptions{.kind = ninfer::StructuredOutputKind::JsonObject});
    const auto admitted = [&](const std::string& prefix, ninfer::TokenId next) {
        const auto state = constrained.grammar_state()->fork();
        try {
            state->accept(fixture_tokenizer().encode(prefix));
        } catch (const std::exception&) { return false; }
        std::vector<std::uint32_t> mask((fixture_tokenizer().vocab_size() + 31) / 32);
        state->fill_masks(mask, {});
        return ((mask[next / 32] >> (next % 32)) & 1U) != 0;
    };
    const std::string body = "<parameter=taskId>\n1\n</parameter>\n</function>\n</tool_call>";
    failures += check(admitted("<", fixture_tokenizer().encode("parameter").front()) &&
                          !admitted("", fixture_tokenizer().encode("{").front()) &&
                          admitted(body, frontend.default_stop_policy().token_ids.front()) &&
                          !admitted(body, fixture_tokenizer().encode("x").front()),
                      "a response format replaced a forced call");
    return failures;
}

// Gemma 4's thought channel, which the model opens itself, feeds the reasoning-loop guard: a pass
// rewritten over and over stops the reply at a check under Stop, Conclude closes the channel with
// the early-close control instead, and varied thinking or Off never fires.
int test_gemma_reasoning_loop_guard() {
    const GemmaFixture fixture = gemma_fixture();
    const Frontend frontend    = make_gemma_frontend(fixture);
    const fi::Tokenizer tokenizer(fi::TokenizerResources{
        fixture.tokenizer_json, fixture.tokenizer_config_json, fixture.generation_config});
    constexpr ninfer::TokenId kChannelOpen = 40;
    std::string varied;
    unsigned state = 11;
    for (int s = 0; s < 260; ++s) {
        state = state * 1103515245U + 12345U;
        varied += "step " + std::to_string(s) + " checks value " +
                  std::to_string((state >> 8) % 9973) + " against bound " +
                  std::to_string((state >> 4) % 811) + ". ";
    }
    std::string looping = varied;
    for (int i = 0; i < 60; ++i) {
        looping += "Wait, let me double-check the case where the list is empty. Then the function "
                   "returns zero, which matches the expected output, so that case is fine. ";
    }
    const auto thought = [&](const std::string& text) {
        std::vector<ninfer::TokenId> tokens{kChannelOpen};
        const std::vector<int> body = tokenizer.encode("thought\n" + text);
        tokens.insert(tokens.end(), body.begin(), body.end());
        return tokens;
    };
    const auto run = [&](ninfer::ReasoningLoopAction action, const std::string& text) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        auto session = frontend.make_output_session(frontend.prepare(input), {}, {},
                                                    ninfer::ThinkingControlOptions{.loop = action});
        const std::vector<ninfer::TokenId> tokens = thought(text);
        ninfer::runtime::OutputDecision last{};
        std::string reasoning;
        std::uint32_t budget = 1'000'000;
        for (std::size_t at = 0;
             at < tokens.size() && !last.finished() &&
             last.continuation != ninfer::runtime::ContinuationAction::ApplyTargetControl;
             at += 200) {
            const std::size_t n = std::min<std::size_t>(200, tokens.size() - at);
            last = session.preview_model(std::span<const ninfer::TokenId>(tokens.data() + at, n),
                                         budget, ninfer::FinishReason::OutputLimit);
            reasoning += channel_text(session.commit_preview(), ninfer::OutputChannel::Reasoning);
            budget -= last.accepted_tokens;
        }
        return std::tuple{last, session.thinking_stats(), reasoning,
                          session.pending_control_tokens().empty()};
    };

    int failures = 0;
    {
        const auto [decision, stats, reasoning, no_control] =
            run(ninfer::ReasoningLoopAction::Stop, looping);
        failures += check(decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                              stats.loop_detected && stats.loop_coverage >= 0.25F &&
                              stats.loop_thinking_tokens >= 512 && !stats.applied && no_control &&
                              reasoning.starts_with("step 0 checks value"),
                          "a looping Gemma thought channel did not stop at a check");
    }
    {
        const auto [decision, stats, reasoning, no_control] =
            run(ninfer::ReasoningLoopAction::Conclude, looping);
        failures += check(!decision.finished() &&
                              decision.continuation ==
                                  ninfer::runtime::ContinuationAction::ApplyTargetControl &&
                              stats.loop_detected && stats.loop_thinking_tokens >= 512 &&
                              !no_control && reasoning.starts_with("step 0 checks value"),
                          "a looping Gemma thought channel under Conclude did not ask for the close");
    }
    {
        const auto [decision, stats, reasoning, no_control] =
            run(ninfer::ReasoningLoopAction::Stop, varied + varied);
        failures += check(!decision.finished() && !stats.loop_detected,
                          "the guard fired on a varied Gemma thought channel");
    }
    {
        const auto [decision, stats, reasoning, no_control] =
            run(ninfer::ReasoningLoopAction::Off, looping);
        failures += check(!decision.finished() && !stats.loop_detected,
                          "the guard fired on a Gemma thought channel while Off");
    }
    return failures;
}

// A forced tool choice on Gemma 4 opens the call in Gemma's own syntax: the generation prompt ends
// with the <|tool_call> token and `call:NAME{`, the decoder starts inside that call, and the model's
// continuation (arguments, then `}<tool_call|>`) becomes one structured call with JSON arguments.
int test_gemma_forced_tool_call() {
    const GemmaFixture fixture = gemma_fixture();
    const Frontend frontend    = make_gemma_frontend(fixture);
    const fi::Tokenizer tokenizer(fi::TokenizerResources{
        fixture.tokenizer_json, fixture.tokenizer_config_json, fixture.generation_config});
    const auto input = [&](std::string_view forced_name) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
        ninfer::PromptInput prompt;
        prompt.messages.push_back(std::move(message));
        prompt.options.enable_thinking  = false;
        prompt.options.forced_tool_name = std::string(forced_name);
        prompt.options.tool_jsons.emplace_back(kForcedToolDefinition);
        return prompt;
    };
    constexpr ninfer::TokenId kCallOpen = 42;

    int failures = 0;
    {
        const auto forced       = frontend.prepare(input("TaskUpdate"));
        const auto& ids         = FrontendFactory::inspect(forced).token_ids;
        std::vector<int> opener = {kCallOpen};
        const std::vector<int> head = tokenizer.encode("call:TaskUpdate{");
        opener.insert(opener.end(), head.begin(), head.end());
        failures += check(ids.size() > opener.size() &&
                              std::equal(opener.begin(), opener.end(), ids.end() - opener.size()),
                          "a forced Gemma prompt did not end with <|tool_call>call:NAME{");
        failures += check(frontend.count_tokens(input("TaskUpdate")) == ids.size(),
                          "token counting disagrees with a forced Gemma prompt");
        const auto free = frontend.prepare(input(""));
        const auto& free_ids = FrontendFactory::inspect(free).token_ids;
        failures += check(std::find(free_ids.begin(), free_ids.end(), kCallOpen) == free_ids.end() &&
                              ids.size() == free_ids.size() + opener.size() &&
                              std::equal(free_ids.begin(), free_ids.end(), ids.begin()),
                          "a forced Gemma prompt differs from the free one beyond its opener");
    }

    struct Outcome {
        std::vector<ninfer::GeneratedToolCall> calls;
        ninfer::ToolCallParseDiagnostics diagnostics;
        std::string streamed;
    };
    // Each piece is one round of model tokens, committed as the engine would; the last one ends the
    // turn, which is also where an unterminated call is judged.
    const auto run = [&](std::string_view forced_name, const std::vector<std::string>& pieces) {
        const auto prompt = frontend.prepare(input(forced_name));
        auto session      = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        Outcome outcome;
        for (std::size_t i = 0; i < pieces.size(); ++i) {
            const std::vector<ninfer::TokenId> tokens = tokenizer.encode(pieces[i]);
            const bool last                           = i + 1 == pieces.size();
            const auto size                           = static_cast<std::uint32_t>(tokens.size());
            (void)session.preview_model(tokens, last ? size : size + 64U,
                                        ninfer::FinishReason::OutputLimit);
            outcome.streamed += channel_text(session.commit_preview(), ninfer::OutputChannel::Content);
        }
        outcome.calls       = session.take_tool_calls();
        outcome.diagnostics = session.tool_call_parse_diagnostics();
        return outcome;
    };
    const std::string q = "<|\"|>";

    // Strings, numbers, booleans, a list and nested objects, across several rounds. Nothing
    // reaches the content stream: the first bytes after the opener already belong to the call.
    const Outcome complete =
        run("TaskUpdate", {"caption:" + q + "a cat, in a hat" + q + ",count:3,", "ratio:0.25,ok:true,",
                           "tags:[" + q + "x" + q + ",2],opts:{n:{k:null,s:" + q + "}" + q + "}}",
                           "}<tool_call|>"});
    failures += check(complete.calls.size() == 1 && complete.calls.front().name == "TaskUpdate" &&
                          complete.streamed.empty() && complete.diagnostics.marker_seen &&
                          complete.diagnostics.structured_call_count == 1 &&
                          !complete.diagnostics.forced_call_closed &&
                          complete.diagnostics.fallback_reason ==
                              ninfer::ToolCallParseFallbackReason::None,
                      "a forced Gemma call did not complete from the seeded opener");
    if (!complete.calls.empty()) {
        failures += check(
            nlohmann::json::parse(complete.calls.front().arguments_json) ==
                nlohmann::json::parse(
                    R"({"caption":"a cat, in a hat","count":3,"ratio":0.25,"ok":true,)"
                    R"("tags":["x",2],"opts":{"n":{"k":null,"s":"}"}}})"),
            "a forced Gemma call's arguments were not read as typed JSON values");
    }

    // The turn ends after the closing brace: the decoder supplies <tool_call|> and nothing else.
    const Outcome unclosed = run("TaskUpdate", {"caption:" + q + "x" + q + "}"});
    failures += check(unclosed.calls.size() == 1 && unclosed.calls.front().name == "TaskUpdate" &&
                          unclosed.diagnostics.forced_call_closed && unclosed.streamed.empty() &&
                          nlohmann::json::parse(unclosed.calls.front().arguments_json) ==
                              nlohmann::json{{"caption", "x"}},
                      "a Gemma turn ending on the closed arguments did not become the forced call");

    // A function without arguments closes at once.
    const Outcome bare = run("TaskUpdate", {"}<tool_call|>"});
    failures += check(bare.calls.size() == 1 && bare.calls.front().arguments_json == "{}" &&
                          !bare.diagnostics.forced_call_closed,
                      "a forced Gemma call without arguments was not read");

    // Anything less complete stays text: only the model's own bytes, not the prompt's opener.
    const Outcome truncated = run("TaskUpdate", {"caption:" + q + "x" + q + ",cou"});
    failures += check(truncated.calls.empty() && !truncated.diagnostics.forced_call_closed &&
                          truncated.diagnostics.fallback_reason ==
                              ninfer::ToolCallParseFallbackReason::MalformedStructure &&
                          truncated.streamed == "caption:" + q + "x" + q + ",cou",
                      "an unfinished forced Gemma call was completed or leaked the prompt's opener");
    const Outcome unreadable = run("TaskUpdate", {"caption " + q + "x" + q + "}<tool_call|>"});
    failures += check(unreadable.calls.empty() &&
                          unreadable.diagnostics.fallback_reason ==
                              ninfer::ToolCallParseFallbackReason::MalformedStructure &&
                          unreadable.streamed == "caption " + q + "x" + q + "}<tool_call|>",
                      "an unreadable forced Gemma call was not returned as the model's text");

    // The forced call comes first; a model that goes on may call again, and that call is the
    // model's own, so a missing marker there is not a closed forced call.
    const Outcome again = run("TaskUpdate", {"id:1}<tool_call|><|tool_call>call:TaskUpdate{id:2}"});
    failures += check(again.calls.size() == 2 && !again.diagnostics.forced_call_closed &&
                          again.streamed.empty(),
                      "a second Gemma call after the forced one was lost or reported as closed");

    // Without a forced choice the decoder is unchanged: text, then the model's own call.
    const Outcome free_call = run("", {"Hi. <|tool_call>call:TaskUpdate{id:" + q + "7" + q +
                                       "}<tool_call|>"});
    failures += check(free_call.calls.size() == 1 && free_call.streamed == "Hi. " &&
                          !free_call.diagnostics.forced_call_closed,
                      "an unforced Gemma tool call changed");
    return failures;
}

// Qwen4's compact reasoning layout. tests/fixtures/qwen4/chat_template.jinja is the Qwen4-35B-A3B
// release's compatibility template (Qwen/Qwen4-35B-A3B tokenizer-compat/chat_template.jinja at
// 849378c8, Apache-2.0) with LF line ends: the release stores CRLF, which the Jinja lexer reads as
// LF. llama.cpp ships the same rendering as models/templates/Qwen4-35B-A3B.jinja. It renders every
// conversation of tests/fixtures/qwen4/chat_cases.json as transformers' Jinja environment renders
// it (the fixture's `expected`, written by jinja2 3.1.6), at each effort the frontend maps onto the
// template's xhigh, high, low and off. It writes a closed block as `<think>R</think>C`, so the
// model's </think> token closes the reasoning whatever follows it.
const std::string& qwen4_template_source() {
    static const std::string source =
        read_template_fixture(NINFER_SOURCE_DIR "/tests/fixtures/qwen4/chat_template.jinja");
    return source;
}

std::vector<fi::ChatMessage> qwen4_messages(const nlohmann::ordered_json& item) {
    std::vector<fi::ChatMessage> messages;
    for (const nlohmann::ordered_json& source : item.at("messages")) {
        fi::ChatMessage message;
        const std::string role = source.at("role");
        message.role           = role == "system"      ? ninfer::ChatRole::System
                                 : role == "user"      ? ninfer::ChatRole::User
                                 : role == "assistant" ? ninfer::ChatRole::Assistant
                                                       : ninfer::ChatRole::Tool;
        const nlohmann::ordered_json content = source.value("content", nlohmann::ordered_json(""));
        if (content.is_array()) {
            for (const nlohmann::ordered_json& block : content) {
                message.parts.push_back(block.at("type") == "image"
                                            ? fi::ChatPart::image(fi::MediaData{})
                                            : fi::ChatPart::text_part(block.at("text")));
            }
        } else if (!content.get<std::string>().empty()) {
            message.parts.push_back(fi::ChatPart::text_part(content.get<std::string>()));
        }
        message.reasoning_content = source.value("reasoning_content", "");
        message.tool_call_id      = source.value("tool_call_id", "");
        for (const nlohmann::ordered_json& call :
             source.value("tool_calls", nlohmann::ordered_json::array())) {
            message.tool_calls.push_back({.id             = call.at("id"),
                                          .name           = call.at("name"),
                                          .arguments_json = call.at("arguments").dump()});
        }
        messages.push_back(std::move(message));
    }
    return messages;
}

std::optional<ninfer::ReasoningEffort> qwen4_effort(const nlohmann::ordered_json& item) {
    if (!item.contains("reasoning_effort")) { return std::nullopt; }
    const std::string name = item["reasoning_effort"];
    if (name == "minimal") { return ninfer::ReasoningEffort::Minimal; }
    if (name == "low") { return ninfer::ReasoningEffort::Low; }
    if (name == "medium") { return ninfer::ReasoningEffort::Medium; }
    if (name == "high") { return ninfer::ReasoningEffort::High; }
    if (name == "xhigh") { return ninfer::ReasoningEffort::XHigh; }
    if (name == "max") { return ninfer::ReasoningEffort::Max; }
    throw std::runtime_error("fixture effort " + name);
}

int test_qwen4_chat_template() {
    const auto compiled = fi::CompiledChatTemplate::resolve(qwen4_template_source(), "qwen4");
    int failures = check(compiled.reasoning_layout() == fi::ReasoningLayout::Compact &&
                             thinking_toggle_template().reasoning_layout() ==
                                 fi::ReasoningLayout::Spaced &&
                             fi::CompiledChatTemplate::resolve(reasoning_effort_template_source())
                                     .reasoning_layout() == fi::ReasoningLayout::Spaced,
                         "the templates' reasoning layouts were misread");
    const auto cases = nlohmann::ordered_json::parse(
        read_file(NINFER_SOURCE_DIR "/tests/fixtures/qwen4/chat_cases.json"));
    for (const nlohmann::ordered_json& item : cases) {
        fi::ChatRenderOptions options;
        options.reasoning_effort = qwen4_effort(item);
        if (item.contains("thinking")) { options.enable_thinking = item["thinking"].get<bool>(); }
        if (item.contains("preserve_thinking")) {
            options.preserve_thinking = item["preserve_thinking"].get<bool>();
        }
        const nlohmann::ordered_json tools = item.value("tools", nlohmann::ordered_json::array());
        for (const nlohmann::ordered_json& tool : tools) {
            options.tool_jsons.push_back(tool.dump());
        }
        const fi::RenderedChat rendered = compiled.render(qwen4_messages(item), options);
        const std::string name          = item.at("name");
        if (rendered.text != item.at("expected").get<std::string>()) {
            std::cerr << "Qwen4 chat case '" << name << "':\n" << rendered.text << '\n';
            ++failures;
        }
        failures += check(rendered.starts_in_reasoning == item.value("thinking", true),
                          "a Qwen4 prompt opened its reasoning only when thinking");
    }

    // An earlier turn's execution boundaries follow its opener and its close.
    const nlohmann::ordered_json& kept = cases.at(7);
    const fi::RenderedChat history     = compiled.render(qwen4_messages(kept), {});
    const std::string turn             = "<|im_start|>assistant\n<think>Count.</think>1";
    const std::size_t at               = history.text.find(turn);
    const auto& boundaries             = history.rewrite_execution_boundaries;
    const auto has                     = [&](std::size_t offset) {
        return std::find(boundaries.begin(), boundaries.end(), offset) != boundaries.end();
    };
    failures += check(at != std::string::npos && has(at + turn.size() - 15) &&
                          has(at + turn.size() - 1),
                      "a compact turn's boundaries do not follow <think> and </think>");

    // A forced call opens right after the closed empty block, as the template writes calls.
    fi::ChatRenderOptions forced;
    forced.enable_thinking  = false;
    forced.forced_tool_name = "get_weather";
    for (const nlohmann::ordered_json& tool : cases.at(6).at("tools")) {
        forced.tool_jsons.push_back(tool.dump());
    }
    const std::string forced_text =
        compiled.render({chat_message(ninfer::ChatRole::User, "x")}, forced).text;
    failures += check(forced_text.ends_with("<|im_start|>assistant\n<think></think><tool_call>\n"
                                            "<function=get_weather>\n"),
                      "a forced Qwen4 call did not open after the closed reasoning block");
    return failures;
}

// Raw output of a compact layout (Qwen4): its </think> token ends the count of the thinking tokens
// as it does in decoded output, so a budget neither fires in the answer nor fails to close.
int test_raw_compact_thinking_budget() {
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture    = ninfer::models::Architecture::Qwen4Exp;
    options.max_context     = 262144;
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), options);
    ninfer::PromptInput input;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Hi"}}});
    const auto prompt  = frontend.prepare(std::move(input));
    const auto session = [&](std::uint32_t budget) {
        return frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.raw = true},
                                            ninfer::ThinkingControlOptions{.budget = budget});
    };
    int failures      = 0;
    auto closed       = session(3);
    const auto answer = closed.preview_model(std::array<ninfer::TokenId, 6>{0, 248069, 0, 0, 0, 0},
                                             20, ninfer::FinishReason::OutputLimit);
    (void)closed.commit_preview();
    failures += check(answer.accepted_tokens == 6 &&
                          answer.continuation == ninfer::runtime::ContinuationAction::Decode &&
                          closed.thinking_stats().model_thinking_tokens <= 2,
                      "raw output counted the answer behind Qwen4's </think> as thinking");
    auto open           = session(2);
    const auto boundary = open.preview_model(std::array<ninfer::TokenId, 2>{0, 0}, 1000,
                                             ninfer::FinishReason::OutputLimit);
    (void)open.commit_preview();
    const std::vector<ninfer::TokenId> control(open.pending_control_tokens().begin(),
                                               open.pending_control_tokens().end());
    failures +=
        check(boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl &&
                  !control.empty() && control.back() == 248069,
              "raw output of Qwen4 did not reach its thinking budget");
    const auto applied = open.preview_control(control, 998);
    (void)open.commit_preview();
    failures += check(applied.accepted_tokens == control.size() && open.thinking_stats().applied,
                      "raw output of Qwen4 did not close at its thinking budget");
    return failures;
}

// Qwen4 stores <think> and </think> as special tokens. The prompt opens the reasoning, so either
// marker in the answer is text.
int test_qwen4_shown_reasoning_markers() {
    auto source = resources(qwen4_template_source());
    auto tokens = nlohmann::json::parse(source.tokenizer_json);
    for (auto& token : tokens["added_tokens"]) {
        if (token["id"] == 248068 || token["id"] == 248069) { token["special"] = true; }
    }
    auto config = nlohmann::json::parse(source.tokenizer_config_json);
    config["added_tokens_decoder"]["248068"]["special"] = true;
    config["added_tokens_decoder"]["248069"]["special"] = true;
    source.tokenizer_json                               = tokens.dump();
    source.tokenizer_config_json                        = config.dump();
    FrontendOptions options;
    options.architecture    = ninfer::models::Architecture::Qwen4Exp;
    options.max_context     = 262144;
    const Frontend frontend = make_frontend(source, options);
    ninfer::PromptInput input;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Hi"}}});
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})"};
    const auto prompt       = frontend.prepare(std::move(input));
    const std::string value = "{{ r }}: <think>a</think>";
    const std::string text  = "Plan</think>The <think> tag and `</think>`.\n<tool_call>\n"
                              "<function=write>\n<parameter=text>\n" +
                              value + "\n</parameter>\n</function>\n</tool_call>";
    int failures            = 0;
    for (const bool streamed : {false, true}) {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        std::vector<ninfer::TokenId> generated = fixture_tokenizer().encode(text);
        generated.push_back(6);
        std::string reasoning, content;
        const std::size_t round = streamed ? 1 : generated.size();
        for (std::size_t at = 0; at < generated.size(); at += round) {
            (void)session.preview_model(std::span(generated).subspan(at, round), 4096,
                                        ninfer::FinishReason::OutputLimit);
            const PublishedOutput output = session.commit_preview();
            reasoning += channel_text(output, ninfer::OutputChannel::Reasoning);
            content += channel_text(output, ninfer::OutputChannel::Content);
        }
        const auto calls = session.take_tool_calls();
        failures += check(prompt.summary().starts_in_reasoning && reasoning == "Plan" &&
                              content == "The <think> tag and `</think>`." && calls.size() == 1 &&
                              nlohmann::json::parse(calls[0].arguments_json) ==
                                  nlohmann::json({{"text", value}}),
                          ("Qwen4's shown markers: [" + reasoning + "] [" + content + "] " +
                           (calls.empty() ? std::string("no call") : calls[0].arguments_json))
                              .c_str());
    }
    return failures;
}

int test_qwen4_native_video_batches() {
    // The existing 40-frame, 8fps fixture exercises multiple temporal groups.
    // The two execution envelopes must produce identical model inputs and patch bytes.
    auto source = resources(qwen4_template_source());
    FrontendOptions small;
    small.architecture             = ninfer::models::Architecture::Qwen4Exp;
    small.max_context              = 262144;
    small.vision_max_merged_tokens = 1024;
    small.vision_adaptive_video    = true;
    FrontendOptions large          = small;
    large.vision_max_merged_tokens = 4096;
    FrontendOptions original       = small;
    original.vision_adaptive_video = false;
    const Frontend checkpoint      = make_frontend(source, original);
    const Frontend batched         = make_frontend(source, small);
    const Frontend whole           = make_frontend(source, large);
    const std::string bytes =
        read_file(NINFER_SOURCE_DIR "/examples/cli/media/temporal_events.mp4");
    ninfer::MessagePart video;
    video.kind       = ninfer::MessagePartKind::Media;
    video.media.kind = ninfer::MediaKind::Video;
    video.media.bytes.assign(bytes.begin(), bytes.end());
    video.media.media_type = "video/mp4";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(video));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto legacy       = checkpoint.prepare(input);
    const auto& legacy_data = FrontendFactory::inspect(legacy);
    const auto counted      = batched.count_tokens(input);
    const auto a            = batched.prepare(input);
    const auto b            = whole.prepare(input);
    const auto& x           = FrontendFactory::inspect(a);
    const auto& y           = FrontendFactory::inspect(b);
    int failures = check(x.token_ids == y.token_ids && x.token_types == y.token_types &&
                             x.positions == y.positions && x.rope_delta == y.rope_delta &&
                             x.token_ids.size() == counted &&
                             x.prepare.vision_tokens == y.prepare.vision_tokens &&
                             x.prepare.vision_tokens > small.vision_max_merged_tokens,
                         "native video batching changed the model prompt");
    failures += check(legacy_data.vision_items.size() == 1 &&
                          legacy_data.prepare.vision_tokens <= small.vision_max_merged_tokens,
                      "default checkpoint geometry changed");
    if (y.vision_items.size() != 1 || x.vision_items.size() <= 1) {
        return failures + check(false, "native Qwen4 video did not split at the workspace limit");
    }
    const auto full    = y.media_payloads.front()->span();
    std::size_t cursor = 0, group = 0;
    bool identical = true;
    for (std::size_t i = 0; i < x.vision_items.size(); ++i) {
        const auto& item   = x.vision_items[i];
        const auto patches = x.media_payloads[i]->span();
        identical =
            identical && x.media_payloads[i]->backing &&
            x.media_payloads[i]->backing_offset == cursor &&
            item.patch_count / 4 <= small.vision_max_merged_tokens &&
            item.grid.height == y.vision_items.front().grid.height &&
            item.grid.width == y.vision_items.front().grid.width &&
            item.patch_begin * ninfer::models::qwen3_5::kPreparedVisionPatchFeatures == cursor &&
            cursor <= full.size() && patches.size() <= full.size() - cursor;
        if (!identical) { break; }
        identical = identical && std::equal(patches.begin(), patches.end(), full.begin() + cursor);
        for (std::size_t j = 0; j < item.timestamps.size(); ++j, ++group) {
            if (group >= y.vision_items.front().timestamps.size()) {
                identical = false;
                break;
            }
            const auto& left  = item.token_spans[j];
            const auto& right = y.vision_items.front().token_spans[group];
            identical         = identical &&
                                item.timestamps[j] == y.vision_items.front().timestamps[group] &&
                                left.begin == right.begin && left.count == right.count;
        }
        cursor += patches.size();
    }
    failures += check(identical && cursor == full.size() &&
                          group == y.vision_items.front().timestamps.size(),
                      "native video batches changed timestamps, token spans or BF16 patch bytes");
    // A genuinely smaller window must resize, not just split the same patches.
    FrontendOptions tiny          = small;
    tiny.vision_max_merged_tokens = 64;
    const Frontend reduced        = make_frontend(source, tiny);
    const auto small_prompt       = reduced.prepare(input);
    const auto& reduced_data      = FrontendFactory::inspect(small_prompt);
    bool bounded                  = reduced_data.token_ids.size() == reduced.count_tokens(input) &&
                                    reduced_data.prepare.vision_tokens < x.prepare.vision_tokens;
    std::vector<double> reduced_times, original_times;
    for (const auto& item : reduced_data.vision_items) {
        const auto group_tokens = std::uint64_t(item.grid.height) * item.grid.width / 4;
        bounded                 = bounded && group_tokens <= tiny.vision_max_merged_tokens / 2 &&
                                  item.patch_count / 4 <= tiny.vision_max_merged_tokens &&
                                  item.grid.height % 2 == 0 && item.grid.width % 2 == 0 &&
                                  item.grid.width > item.grid.height &&
                                  item.content_digest != x.vision_items.front().content_digest;
        reduced_times.insert(reduced_times.end(), item.timestamps.begin(), item.timestamps.end());
    }
    for (const auto& item : x.vision_items) {
        original_times.insert(original_times.end(), item.timestamps.begin(), item.timestamps.end());
    }
    failures += check(bounded && reduced_times == original_times,
                      "adaptive resize must respect the area bound and preserve temporal sampling");
    FrontendOptions short_context = small;
    short_context.max_context     = 1025;
    const Frontend limited        = make_frontend(source, short_context);
    const auto sized              = limited.prepare(input);
    const auto& clipped           = FrontendFactory::inspect(sized);
    failures += check(clipped.prepare.vision_tokens <= short_context.max_context * 3 / 4 &&
                          clipped.prepare.vision_tokens < x.prepare.vision_tokens &&
                          clipped.token_ids.size() == limited.count_tokens(input),
                      "adaptive video exceeds the clip budget or disagrees with token counting");
    const auto repeat = batched.prepare(input);
    const auto& z     = FrontendFactory::inspect(repeat);
    failures +=
        check(z.prepare.media_cache_hits == 1 && z.token_ids == x.token_ids &&
                  z.positions == x.positions && z.vision_items.size() == x.vision_items.size(),
              "native video repeat did not reuse the prepared media");
    return failures;
}

int test_qwen4_reasoning_close() {
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), false);
    // The reasoning and content `tokens` publish, the execution boundary and the reported close.
    const auto split = [&](const ninfer::models::qwen3_5::PreparedPrompt& prompt,
                           const std::vector<ninfer::TokenId>& tokens, bool streamed) {
        auto session = frontend.make_output_session(prompt, {});
        std::string reasoning, content;
        std::optional<std::uint32_t> boundary;
        const auto feed = [&](std::span<const ninfer::TokenId> round, std::uint32_t before) {
            const auto decision =
                session.preview_model(round, 64, ninfer::FinishReason::OutputLimit);
            if (decision.prefix_execution_split_after) {
                boundary = before + *decision.prefix_execution_split_after;
            }
            const auto output = session.commit_preview();
            reasoning += channel_text(output, ninfer::OutputChannel::Reasoning);
            content += channel_text(output, ninfer::OutputChannel::Content);
        };
        if (streamed) {
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                feed(std::span(&tokens[i], 1), static_cast<std::uint32_t>(i));
            }
        } else {
            feed(tokens, 0);
        }
        return std::tuple{reasoning, content, boundary, session.reasoning_closed()};
    };

    // The </think> token closes the reasoning with the answer right after it, in one round or a
    // token per round, and the history's execution boundary follows it.
    const auto prompt                   = thinking_prompt(frontend);
    std::vector<ninfer::TokenId> answer = fixture_tokens("plan");
    answer.push_back(kFixtureThinkCloseToken);
    const auto tail = fixture_tokens("answer");
    answer.insert(answer.end(), tail.begin(), tail.end());
    int failures = 0;
    for (const bool streamed : {false, true}) {
        const auto [reasoning, content, boundary, closed] = split(prompt, answer, streamed);
        failures += check(reasoning == "plan" && content == "answer" && boundary == 5U && closed,
                          "Qwen4's </think> token did not close the reasoning before the answer");
    }

    // The same bytes spelled by other tokens are text the reasoning quotes.
    const auto [quoted_reasoning, quoted_content, quoted_boundary, quoted_closed] =
        split(prompt, fixture_tokens("a</think>b"), false);
    failures += check(quoted_reasoning == "a</think>b" && quoted_content.empty() &&
                          !quoted_boundary && !quoted_closed,
                      "a quoted </think> closed Qwen4's reasoning");

    // With thinking off the prompt closes an empty block and the output is the answer.
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = false;
    const auto off                = frontend.prepare(std::move(input));
    const auto [off_reasoning, off_content, off_boundary, off_closed] =
        split(off, fixture_tokens("answer"), false);
    failures += check(!off.summary().starts_in_reasoning && off_reasoning.empty() &&
                          off_content == "answer",
                      "a Qwen4 prompt without thinking did not answer at once");

    // A reached thinking budget closes the reasoning with the guidance and the </think> token.
    auto session = frontend.make_output_session(prompt, {}, {},
                                                ninfer::ThinkingControlOptions{.budget = 2});
    // The fixture spells the guidance a byte a token.
    constexpr std::uint32_t kOutput = 400;
    const auto reached = session.preview_model(std::array<ninfer::TokenId, 2>{0, 0}, kOutput,
                                               ninfer::FinishReason::OutputLimit);
    (void)session.commit_preview();
    const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
    const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
    const std::vector<int> guidance_ids(control.begin(), control.end() - (control.empty() ? 0 : 1));
    failures += check(
        reached.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl &&
            control.size() > 1 && control.back() == kFixtureThinkCloseToken &&
            fixture_tokenizer().decode(guidance_ids) ==
                "\n\nConsidering the limited time by the user, I have to give the solution based "
                "on the thinking directly now.",
        "Qwen4's thinking control is not the guidance and the </think> token");
    const auto applied = session.preview_control(control, kOutput - 2);
    const auto control_output = session.commit_preview();
    failures += check(applied.accepted_tokens == control.size() &&
                          applied.prefix_execution_split_after == control.size() &&
                          session.reasoning_closed() &&
                          channel_text(control_output, ninfer::OutputChannel::Content).empty(),
                      "Qwen4's thinking control did not close the reasoning");
    (void)session.preview_model(std::array<ninfer::TokenId, 1>{0},
                                kOutput - 2 - static_cast<std::uint32_t>(control.size()),
                                ninfer::FinishReason::OutputLimit);
    failures += check(channel_text(session.commit_preview(), ninfer::OutputChannel::Content) == "x",
                      "the answer after Qwen4's thinking control is not content");
    return failures;
}

int test_shared_vocabulary() {
    // The stop list belongs to the immutable vocabulary. Prompt runs belong to each load.
    const auto same_vocabulary = [](const auto& left, const auto& right) {
        return left != right && &left->default_stop_token_ids() == &right->default_stop_token_ids();
    };
    const RunTokenizer fixture = run_tokenizer(false);
    const auto with_eos        = [&](int eos) {
        return std::string(R"({"eos_token_id":)") + std::to_string(eos) + "}";
    };
    const auto shared = [&](const std::string& generation) {
        return std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{
            fixture.tokenizer_json, fixture.tokenizer_config_json, generation});
    };
    const std::string first = with_eos(101), copy = with_eos(101);
    const auto kept = shared(first);
    int failures    = check(same_vocabulary(shared(copy), kept),
                            "the same assets at another address built a second vocabulary");
    (void)shared(with_eos(102));
    (void)shared(with_eos(103));
    const fi::Tokenizer fresh(
        fi::TokenizerResources{fixture.tokenizer_json, fixture.tokenizer_config_json, first});
    failures +=
        check(kept->encode("shared tokenizer text") == fresh.encode("shared tokenizer text") &&
                  kept->default_stop_token_ids() == fresh.default_stop_token_ids(),
              "a shared tokenizer differs from one built from the same assets");
    const auto reloaded = shared(first);
    failures += check(!same_vocabulary(kept, reloaded), "an evicted vocabulary was retained");
    const auto other = shared(with_eos(102));
    failures += check(!same_vocabulary(other, kept) &&
                          other->default_stop_token_ids() != kept->default_stop_token_ids(),
                      "other assets returned the kept tokenizer");
    failures += check(same_vocabulary(shared(first), reloaded),
                      "the last two vocabularies were not both kept");
    (void)shared(with_eos(103));
    (void)shared(with_eos(104));
    // Encode before the next lookup, which could build a new entry on the freed block.
    failures += check(kept->encode("still usable") == fresh.encode("still usable") &&
                          !same_vocabulary(shared(first), reloaded),
                      "an evicted tokenizer was returned again or no longer worked");
    // A SentencePiece tokenizer (Gemma 4's kind) also keeps working after its entry is evicted.
    const RunTokenizer pieces = run_tokenizer(true);
    const fi::TokenizerResources piece_assets{pieces.tokenizer_json, pieces.tokenizer_config_json,
                                              first};
    const auto piece_kept = std::make_shared<const fi::Tokenizer>(piece_assets);
    (void)shared(with_eos(106));
    (void)shared(with_eos(107));
    const auto piece_fresh = std::make_shared<const fi::Tokenizer>(piece_assets);
    failures +=
        check(piece_kept->encode("the north. 1's") == piece_fresh->encode("the north. 1's") &&
                  !same_vocabulary(piece_fresh, piece_kept),
              "an evicted SentencePiece tokenizer was returned again or no longer worked");
    // Concurrent loads of new assets wait for one build.
    const std::string concurrent = with_eos(105);
    std::vector<std::future<std::shared_ptr<const fi::Tokenizer>>> loads;
    for (int i = 0; i < 8; ++i) {
        loads.push_back(std::async(std::launch::async, [&] { return shared(concurrent); }));
    }
    const auto built = loads.front().get();
    bool same        = built != nullptr;
    for (std::size_t i = 1; i < loads.size(); ++i) {
        same = same && same_vocabulary(loads[i].get(), built);
    }
    failures += check(same, "concurrent loads of the same assets built separate vocabularies");
    return failures;
}

int main() {
    const FrontendResources owned = resources();
    const Frontend frontend       = make_frontend(owned);
    int failures                  = 0;
    failures += test_declared_frontend_semantics();
    failures += test_ngram_proposal_only_sources();
    failures += test_tokenizer_config_merge();
    failures += test_large_sparse_vocabulary();
    failures += test_bpe_merge_order();
    failures += test_boundary_aware_tokenization();
    failures += test_sampled_runs();
    failures += test_sentencepiece_symbols();
    failures += test_independent_pieces();
    failures += test_added_token_scan();
    failures += test_tokenizer_run_reuse();
    failures += test_tokenizer_run_memo();
    failures += test_shared_vocabulary();
    failures += test_rendered_special_tokens();
    failures += test_developer_role_without_template_support();
    failures += test_developer_role_left_out();
    failures += test_generation_prompt_behind_any_message();
    failures += test_repeated_special_tokens_scan_linearly();
    failures += test_bounded_tokenizer_prefix();
    failures += test_context_capacity_guard();
    failures += test_selected_template_instruction_prefix();
    failures += test_assistant_continuation();
    failures += test_rewrite_checkpoint_trace();
    failures += test_open_turn_rewrite_checkpoint();
    failures += test_gemma_text_before_calls();
    failures += test_adjacent_tool_message_boundary();
    failures += test_literal_cache_boundary();
    failures += test_reasoning_effort_substitution();
    failures += test_selected_template_recovery_boundary();
    failures += test_official_resource_guards();
    failures += test_template_file_execution();
    failures += test_official_qwen_templates();
    failures += test_invalid_public_part_enums(frontend);
    failures += test_text_and_image_prepare(frontend);
    failures += test_prompt_graft();
    failures += test_direct_graft_context_cache();
    failures += test_media_token_ids_come_from_tokenizer();
    failures += test_template_media_contract();
    failures += test_image_resize_merged_token_limit();
    failures += test_count_past_the_context();
    failures += test_image_resize_rejection_policy();
    failures += test_explicit_leading_instruction_cache_boundary();
    failures += test_trimmed_source_cache_boundaries();
    failures += test_engine_automatic_long_anchor_opportunities();
    failures += test_engine_automatic_long_anchor_spacing();
    failures += test_progress_anchors();
    failures += test_media_admission_uses_aggregate_resources(frontend);
    failures += test_multimodal_prompt_over_removed_32k_cap(frontend);
    failures += test_prompt_media_past_32k_merged_tokens();
    failures += test_media_preparation_gate_holds_bytes();
    failures += test_attention_pairs_are_diagnostic(frontend);
    failures += test_low_image_detail(frontend);
    failures += test_read_continuation(frontend);
    failures += test_video_prepare(frontend);
    failures += test_cross_round_stop(frontend);
    failures += test_stop_hold_in_one_round(frontend);
    failures += test_same_token_stop_priority(frontend);
    failures += test_raw_stop_token_record(frontend);
    failures += test_terminal_flush(frontend);
    failures += test_structured_tool_output();
    failures += test_tool_call_behind_unpaired_backtick();
    failures += test_open_reasoning_tool_recovery();
    failures += test_forced_tool_call(frontend);
    failures += test_tool_marker_after_quoted_marker();
    failures += test_tool_definitions_in_prompt();
    failures += test_reasoning_split(frontend);
    failures += test_reasoning_close_requires_boundary(frontend);
    failures += test_reasoning_close_requires_boundary(
        frontend, std::vector<std::string>{"<message", "<daily_persona"});
    failures += test_spelled_close_is_reasoning(frontend);
    failures += test_reasoning_close_resolves_at_terminal(frontend);
    failures += test_thinking_tokens_without_budget(frontend);
    failures += test_thinking_budget_control(frontend);
    failures += test_answer_now(frontend);
    failures += test_thinking_budget_ignores_quoted_close(frontend);
    failures += test_qwen4_chat_template();
    failures += test_qwen4_reasoning_close();
    failures += test_qwen4_shown_reasoning_markers();
    failures += test_qwen4_native_video_batches();
    failures += test_held_close_accounting(frontend);
    failures += test_constrained_close_is_exact(frontend);
    failures += test_structured_thinking_control(frontend);
    failures += test_thinking_budget_message();
    failures += test_raw_compact_thinking_budget();
    failures += test_thinking_budget_branches(frontend);
    failures += test_reasoning_loop_guard(frontend);
    failures += test_strict_call_ends_open_thinking(frontend);
    failures += test_reasoning_loop_periodic_tail(frontend);
    failures += test_utf8_and_hidden_eos(frontend);
    failures += test_media_cache_reuses_immutable_payload();
    failures += test_media_payload_outlives_frontend_cache();
    failures += test_media_live_bytes_follow_last_payload_reference();
    failures += test_optional_vision_output_live_account();
    failures += test_vision_embedding_input_identity();
    failures += test_universal_vision_embedding_contract();
    failures += test_vision_embedding_store();
    failures += test_media_cache_singleflight();
    failures += test_media_cache_runs_independent_misses_in_parallel();
    failures += test_many_images_prepare_in_one_parallel_batch();
    failures += test_media_preparation_cancellation();
    failures += test_invalid_media_classification();
    failures += test_disabled_vision();
    failures += test_gemma_media_layout();
    failures += test_gemma_forced_tool_call();
    failures += test_gemma_reasoning_loop_guard();
    // Stop-string guard inside open tool calls, in_tool_call() state tracking, and special
    // <tool_call>/</tool_call> wrapper preservation.
    {
        auto res = resources();
        auto tok = nlohmann::json::parse(res.tokenizer_json);
        // Mark <tool_call> and </tool_call> as special:true added tokens (Qwen4 tokenizer layout).
        const int open_id  = 300;
        const int close_id = 301;
        tok["added_tokens"].push_back({{"id", open_id},
                                       {"content", "<tool_call>"},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"special", true}});
        tok["added_tokens"].push_back({{"id", close_id},
                                       {"content", "</tool_call>"},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"special", true}});
        res.tokenizer_json        = tok.dump();
        const Frontend special_fe = make_frontend(res);

        ninfer::ChatMessage msg;
        msg.role = ninfer::ChatRole::User;
        msg.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "run", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(msg);
        input.options.enable_thinking = false;
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"Write","parameters":{"type":"object","properties":{"body":{"type":"string"}},"required":["body"]}}})");
        // With automatic choice, the model must be able to sample both special delimiters.
        // Check the mask the sampler sees, then the parser after grammar acceptance.
        {
            const auto words = (fixture_tokenizer().vocab_size() + 31) / 32;
            std::vector<std::uint32_t> mask(words);
            const auto allows = [&](int id) { return (mask[id / 32] >> (id % 32)) & 1u; };
            const auto without_tools = [&] {
                auto plain = input;
                plain.options.tool_jsons.clear();
                ninfer::StructuredOutputOptions choice;
                choice.kind    = ninfer::StructuredOutputKind::Choice;
                choice.choices = {"<tool_call>", "hello"};
                auto session = special_fe.make_output_session(special_fe.prepare(std::move(plain)),
                                                               {}, {}, {}, choice);
                session.grammar_state()->fill_masks(mask, {});
                return !allows(open_id);
            };
            failures += check(without_tools(), "a plain grammar admitted special tool markup");
            auto strict = input;
            strict.options.tool_jsons.front() =
                R"({"type":"function","function":{"name":"Write","strict":true,"parameters":{"type":"object","properties":{"body":{"type":"string"}},"required":["body"],"additionalProperties":false}}})";
            const auto prepared = special_fe.prepare(std::move(strict));
            auto constrained = special_fe.make_output_session(prepared, {});
            const auto grammar = constrained.grammar_state();
            grammar->fill_masks(mask, {});
            failures += check(allows(open_id), "strict tools masked the Qwen4 call opener");
            std::vector<ninfer::TokenId> call{open_id};
            const auto body = fixture_tokens(
                "\n<function=Write>\n<parameter=body>\nhello\n</parameter>\n</function>\n");
            call.insert(call.end(), body.begin(), body.end());
            (void)constrained.preview_model(call, 256, ninfer::FinishReason::OutputLimit);
            (void)constrained.commit_preview();
            constrained.grammar_state()->fill_masks(mask, {});
            failures += check(allows(close_id), "strict tools masked the Qwen4 call closer");
            const std::array<ninfer::TokenId, 2> end{
                close_id, special_fe.default_stop_policy().token_ids.front()};
            (void)constrained.preview_model(end, 128, ninfer::FinishReason::OutputLimit);
            (void)constrained.commit_preview();
            const auto calls = constrained.take_tool_calls();
            failures += check(calls.size() == 1 && calls.front().name == "Write" &&
                                  nlohmann::json::parse(calls.front().arguments_json).at("body") == "hello",
                              "a strict call with special delimiters lost its argument");
            failures += check(without_tools(), "tool markup leaked to the next plain grammar");
        }
        auto prompt = special_fe.prepare(std::move(input));

        // Caller stop string "STOP" appears inside the tool call body AND after </tool_call>.
        // Must NOT trigger inside the open call; MUST trigger after </tool_call>.
        ninfer::StopPolicy stops;
        stops.strings.push_back(ninfer::StopString{.text = "STOP"});
        auto session = special_fe.make_output_session(
            prompt, stops, ninfer::OutputOptions{.tool_name_max_length = 64});
        failures += check(!session.in_tool_call(),
                          "unforced session started with in_tool_call() == true");

        const auto part1_prefix = fixture_tokens("Intro ");
        std::vector<ninfer::TokenId> round1 = part1_prefix;
        round1.push_back(open_id);
        const auto part1_body =
            fixture_tokens("\n<function=Write>\n<parameter=body>\nhello STOP world\n</parameter>");
        round1.insert(round1.end(), part1_body.begin(), part1_body.end());
        const auto d1 = session.preview_model(round1, 128, ninfer::FinishReason::OutputLimit);
        failures += check(!d1.finished() && d1.accepted_tokens == round1.size(),
                          "caller stop string inside open <tool_call> prematurely ended generation");
        (void)session.commit_preview();
        failures += check(session.in_tool_call(),
                          "in_tool_call() was false while inside an open <tool_call>");

        std::vector<ninfer::TokenId> round2 = fixture_tokens("\n</function>\n");
        round2.push_back(close_id);
        const auto d2 = session.preview_model(round2, 64, ninfer::FinishReason::OutputLimit);
        failures += check(!d2.finished() && d2.accepted_tokens == round2.size(),
                          "closing </tool_call> did not complete cleanly");
        (void)session.commit_preview();
        failures += check(!session.in_tool_call(),
                          "in_tool_call() remained true after </tool_call> closed");

        const auto round3 = fixture_tokens(" after STOP tail");
        const auto d3 = session.preview_model(round3, 64, ninfer::FinishReason::OutputLimit);
        failures += check(d3.finish_reason == ninfer::FinishReason::StopString,
                          "caller stop string after </tool_call> did not trigger stop");
        (void)session.commit_preview();
        const auto calls = session.take_tool_calls();
        failures += check(calls.size() == 1 && calls.front().name == "Write" &&
                              nlohmann::json::parse(calls.front().arguments_json).at("body") ==
                                  "hello STOP world",
                          "special <tool_call>/</tool_call> or guarded body was not parsed intact");

        // Quoted `<tool_call>` inside Markdown inline code must NOT open in_tool_call or hide STOP.
        ninfer::PromptInput md_input;
        md_input.messages.push_back(msg);
        md_input.options.enable_thinking = false;
        md_input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"Write","parameters":{"type":"object","properties":{"body":{"type":"string"}}}}})");
        auto md_prompt  = special_fe.prepare(std::move(md_input));
        auto md_session = special_fe.make_output_session(
            md_prompt, stops, ninfer::OutputOptions{.tool_name_max_length = 64});
        const auto md_tokens = fixture_tokens("Use `<tool_call>` then STOP here");
        const auto md_dec =
            md_session.preview_model(md_tokens, 64, ninfer::FinishReason::OutputLimit);
        failures += check(md_dec.finish_reason == ninfer::FinishReason::StopString,
                          "quoted <tool_call> in Markdown code suppressed caller stop string");
        (void)md_session.commit_preview();
        failures += check(!md_session.in_tool_call(),
                          "quoted <tool_call> in Markdown code set in_tool_call() == true");
    }
    return failures == 0 ? 0 : 1;
}
