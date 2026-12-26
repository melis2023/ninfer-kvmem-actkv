// Inkling 2 in the shared frontend.
//
// Pre-tokenizer: the word ends of o200k_base's one split against Hugging Face tokenizers' own
// pre-tokenization of the same texts (tests/fixtures/inkling2/pretokenizer_cases.json, generated
// from the release's tokenizer.json). A byte vocabulary without merges makes a token of every
// byte, so the stable frontier of a boundary at every byte is the last word end at or before it.
// A long run that continues a kept one encodes as a fresh tokenizer encodes it.
//
// Whole words: under model.ignore_merges a word the vocabulary holds whole is that token, as
// Hugging Face tokenizers encodes it, and other words merge as usual.
//
// Chat template: the release's template (tests/fixtures/inkling2/chat_template.jinja, Apache-2.0,
// thinkingmachines/Inkling-2-Mini) renders every conversation of
// tests/fixtures/inkling2/chat_cases.json as transformers renders it (the fixture's `expected`),
// at each reasoning effort, with calls, tool results and an image; disabled thinking is effort
// level 0.
//
// Prompt and output: a Frontend over a byte vocabulary with Inkling's marker tokens tokenizes the
// prompt with those tokens, routes thinking blocks to reasoning and text blocks to content, drops
// the headers the model writes, and returns JSON calls as structured calls, one round or a token
// per round; a forced call opens its block after the prompt, and a read of the answer's first token
// its text block; structured output admits the headers
// and thinking before the JSON text block, and no call block without tools.
//
// Call grammars: a strict tool's call blocks hold a declared name and arguments under its schema
// with free blocks around them, a forced strict call starts in its JSON, and a structured response
// beside tools is call blocks before the JSON text block or a turn of calls without one.
//
// Tool calls: InklingToolCallDecoder pulls calls out of streamed content (markers split at every
// byte), returns an unreadable or unterminated call to content, and starts a forced call in its
// JSON.
//
// Images: the processor plans an image's size and grid and writes its patches as llama.cpp's
// inkling2v preprocessor does (tests/fixtures/inkling2/image_cases.json, written by
// tools/reference/inkling2_vision.py's plan and Pillow: plans within and past the budget, the
// patches of a synthetic picture padded with -1 and resized past its budget, and those of
// examples/cli/media/natural_scene.png at the release's budget and at --vision-max-merged 100),
// and a prompt's image becomes one <|unused_200054|> per 2 x 2 cell after <|content_image|>.

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/inkling_output.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/registry.h"
#include "text/structured_output.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifndef NINFER_SOURCE_DIR
#    error "NINFER_SOURCE_DIR is required"
#endif

namespace {

namespace fi      = ninfer::models::qwen3_5::frontend;
using Json        = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::string read_fixture(const std::string& name) {
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/inkling2/" + name,
                       std::ios::binary);
    if (!file) { throw std::runtime_error("missing fixture " + name); }
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}

// The release's split, as its tokenizer.json writes it.
constexpr std::string_view kSplit =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// The marker tokens after the 256 bytes, all special as in the release.
constexpr std::string_view kMarkers[] = {"<|message_user|>",
                                         "<|message_model|>",
                                         "<|message_system|>",
                                         "<|message_tool|>",
                                         "<|content_text|>",
                                         "<|content_image|>",
                                         "<|content_model_end_sampling|>",
                                         "<|content_thinking|>",
                                         "<|end_message|>",
                                         "<|content_tool_error|>",
                                         "<|content_xml|>",
                                         "<|content_invoke_tool_json|>",
                                         "<|content_invoke_tool_text|>",
                                         "<|unused_200054|>",
                                         "<|endoftext|>"};
constexpr int kUserId = 256, kModelId = 257, kSystemId = 258, kTextId = 260, kContentImageId = 261,
              kEosId = 262, kThinkingId = 263, kEndId = 264, kCallId = 267, kImageId = 269;
constexpr int kTokens = 256 + static_cast<int>(std::size(kMarkers));

// GPT-2's byte-to-symbol table, which byte-level BPE vocabularies are written in.
std::string byte_level_symbol(std::uint8_t byte) {
    const auto visible = [](int b) {
        return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    };
    int code = byte;
    if (!visible(byte)) {
        int next = 256;
        for (int b = 0; b < byte; ++b) {
            if (!visible(b)) { ++next; }
        }
        code = next;
    }
    std::string out;
    if (code < 0x80) {
        out.push_back(static_cast<char>(code));
    } else {
        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
    return out;
}

struct TokenizerFiles {
    std::string tokenizer_json, tokenizer_config_json, generation_config_json;
};

// A byte vocabulary behind the release's pipeline (no normalizer, its split, ByteLevel, whole
// words), with `extra` entries and `merges`, and with or without its marker tokens.
TokenizerFiles byte_tokenizer_files(bool markers, const Json& extra = Json::object(),
                                    const Json& merges = Json::array()) {
    Json vocab = Json::object();
    for (int byte = 0; byte < 256; ++byte) {
        vocab[byte_level_symbol(static_cast<std::uint8_t>(byte))] = byte;
    }
    vocab.update(extra);
    Json added   = Json::array();
    Json decoder = Json::object();
    if (markers) {
        int id = 256;
        for (const std::string_view marker : kMarkers) {
            const Json entry = {{"content", std::string(marker)},
                                {"single_word", false},
                                {"lstrip", false},
                                {"rstrip", false},
                                {"normalized", false},
                                {"special", true}};
            Json token       = entry;
            token["id"]      = id;
            added.push_back(token);
            decoder[std::to_string(id)] = entry;
            ++id;
        }
    }
    const Json split = {{"type", "Sequence"},
                        {"pretokenizers",
                         {{{"type", "Split"},
                           {"pattern", {{"Regex", std::string(kSplit)}}},
                           {"behavior", "Isolated"},
                           {"invert", false}},
                          {{"type", "ByteLevel"},
                           {"add_prefix_space", false},
                           {"trim_offsets", true},
                           {"use_regex", false}}}}};
    TokenizerFiles files;
    files.tokenizer_json = Json{{"normalizer", nullptr},
                                {"pre_tokenizer", split},
                                {"decoder",
                                 {{"type", "ByteLevel"},
                                  {"add_prefix_space", true},
                                  {"trim_offsets", true},
                                  {"use_regex", true}}},
                                {"post_processor",
                                 {{"type", "ByteLevel"},
                                  {"add_prefix_space", true},
                                  {"trim_offsets", false},
                                  {"use_regex", true}}},
                                {"model",
                                 {{"type", "BPE"},
                                  {"dropout", nullptr},
                                  {"ignore_merges", true},
                                  {"vocab", vocab},
                                  {"merges", merges}}},
                                {"added_tokens", added}}
                               .dump();
    files.tokenizer_config_json =
        Json{{"added_tokens_decoder", decoder},
             {"eos_token", "<|content_model_end_sampling|>"},
             {"pad_token", "<|endoftext|>"}}
            .dump();
    files.generation_config_json = markers ? Json{{"eos_token_id", kEosId}}.dump()
                                           : std::string(R"({"eos_token_id":0})");
    return files;
}

fi::Tokenizer load(const TokenizerFiles& files) {
    return fi::Tokenizer({.tokenizer_json         = files.tokenizer_json,
                          .tokenizer_config_json  = files.tokenizer_config_json,
                          .generation_config_json = files.generation_config_json});
}

// The word ends of `text`: the distinct stable frontiers of a boundary at every byte.
std::vector<std::size_t> word_ends(const fi::Tokenizer& tokenizer, const std::string& text) {
    std::vector<std::size_t> boundaries(text.size() + 1);
    for (std::size_t i = 0; i <= text.size(); ++i) { boundaries[i] = i; }
    const fi::BoundaryEncodedText encoded = tokenizer.encode_with_boundaries(text, boundaries);
    std::set<std::size_t> ends;
    for (const auto& boundary : encoded.boundaries) {
        if (boundary.stable_frontier != 0) { ends.insert(boundary.stable_frontier); }
    }
    return {ends.begin(), ends.end()};
}

void test_pretokenizer() {
    const fi::Tokenizer tokenizer = load(byte_tokenizer_files(false));
    const Json cases              = Json::parse(read_fixture("pretokenizer_cases.json"));
    for (const Json& item : cases) {
        const std::string text = item.at("text").get<std::string>();
        const auto expected    = item.at("word_ends").get<std::vector<std::size_t>>();
        const auto actual      = word_ends(tokenizer, text);
        if (actual != expected) {
            std::ostringstream got;
            for (const std::size_t end : actual) { got << end << ' '; }
            expect(false, "word ends of " + Json(text).dump() + ": " + got.str());
        }
    }
    // No normalizer: a decomposed accent stays decomposed.
    const std::string decomposed = "e\xcc\x81";
    expect(tokenizer.encode(decomposed).size() == decomposed.size(), "no NFC before Inkling's BPE");
}

void test_run_reuse() {
    // A kept run ends its words where a lower-case letter later on would join a capital run to the
    // word before it, and where a later line break would join a whitespace run into one word; a run
    // that shares it up to there must not reuse those word ends.
    std::string filler;
    while (filler.size() < 6000) { filler += "word, more text; "; }
    for (const auto& [first, second] : std::vector<std::pair<std::string, std::string>>{
             {"\xe0\xb9\x84\xe0\xb8\x97\xe0\xb8\xa2" "ABCDEFGHIJ tail, end.", // Thai, capitals
              "\xe0\xb9\x84\xe0\xb8\x97\xe0\xb8\xa2" "ABCDEFGHIJk tail, end."},
             {"\n" + std::string(10, ' ') + "x tail", "\n" + std::string(10, ' ') + "\n tail"}}) {
        const fi::Tokenizer warm = load(byte_tokenizer_files(false));
        (void)word_ends(warm, filler + first);
        const fi::Tokenizer cold = load(byte_tokenizer_files(false));
        expect(word_ends(warm, filler + second) == word_ends(cold, filler + second),
               "a kept run's undecided word end was reused: " + Json(second).dump());
    }
    // Long runs that share a kept run's text encode as a fresh tokenizer encodes them, whatever
    // follows the shared text: capitals, other letters (CJK and Thai), digits, punctuation, line
    // breaks and contractions.
    const std::vector<std::string> pieces = {"word", "Mixed", "ABC", "x", " ", "  ", "\n",
                                             "\t",   "'s",    "'LL", "1", "2345", ".", ", ",
                                             "//",   "\xe4\xb8\xad\xe6\x96\x87",
                                             "\xe0\xb9\x84\xe0\xb8\x97", "\xc3\xa9",
                                             "e\xcc\x81", "!?", "\xc5\xbf"};
    std::mt19937 rng(20261121);
    std::uniform_int_distribution<std::size_t> pick(0, pieces.size() - 1);
    const auto text_of = [&](std::size_t bytes) {
        std::string text;
        while (text.size() < bytes) { text += pieces[pick(rng)]; }
        return text;
    };
    const fi::Tokenizer warm = load(byte_tokenizer_files(false));
    std::string previous     = text_of(6000);
    (void)word_ends(warm, previous);
    for (int round = 0; round < 40; ++round) {
        std::size_t cut = std::uniform_int_distribution<std::size_t>(4096, previous.size())(rng);
        while (cut < previous.size() && (static_cast<unsigned char>(previous[cut]) & 0xC0) == 0x80) {
            ++cut;
        }
        const std::string next = previous.substr(0, cut) + text_of(64);
        const fi::Tokenizer cold = load(byte_tokenizer_files(false));
        expect(word_ends(warm, next) == word_ends(cold, next) &&
                   warm.encode(next) == cold.encode(next),
               "a run continuing a kept one, round " + std::to_string(round));
        previous = next;
    }
}

void test_whole_words() {
    // "bc" merges; "abc" is in the vocabulary without a merge that builds it.
    const TokenizerFiles files =
        byte_tokenizer_files(false, Json{{"bc", 256}, {"abc", 257}}, Json::array({{"b", "c"}}));
    const fi::Tokenizer tokenizer = load(files);
    expect(tokenizer.encode("abc") == std::vector<int>{257}, "a whole word is its token");
    expect(tokenizer.encode("abcd") == std::vector<int>{'a', 256, 'd'},
           "a word the vocabulary lacks merges");
    expect(tokenizer.encode("x abc") == std::vector<int>{'x', ' ', 'a', 256},
           "a word with its space prefix is another word");
    const auto encoded = tokenizer.encode_with_boundaries("abc!", std::vector<std::size_t>{2, 3});
    expect(encoded.input_ids == std::vector<int>{257, '!'} &&
               !encoded.boundaries[0].exact_frontier &&
               encoded.boundaries[1].exact_frontier == std::optional<std::size_t>(1),
           "a whole word's token ends where the word ends");

    // The byte alphabet spells a space and a multibyte letter differently from their
    // input bytes. A repeated added token retains its literal spelling on output.
    const std::string space  = byte_level_symbol(' ');
    const std::string accent = byte_level_symbol(0xc3) + byte_level_symbol(0xa9);
    auto raw                 = byte_tokenizer_files(
        false,
        Json{{space + "word", 1001}, {accent, 1002}, {space + "alias", 1003}, {"<｜end｜>", 1004}});
    auto root      = Json::parse(raw.tokenizer_json);
    const auto add = [&](int id, const std::string& content) {
        root["added_tokens"].push_back({{"id", id},
                                        {"content", content},
                                        {"special", true},
                                        {"single_word", false},
                                        {"lstrip", false},
                                        {"rstrip", false},
                                        {"normalized", false}});
    };
    add(1003, space + "alias");
    add(1004, "<｜end｜>");
    add(1005, "extra");
    raw.tokenizer_json = root.dump();
    const auto bytes   = load(raw);
    expect(bytes.encode(" word") == std::vector<int>{1001} &&
               bytes.encode("\xc3\xa9") == std::vector<int>{1002},
           "the whole-word lookup lost a space prefix or a multibyte letter");
    expect(bytes.encode(" alias") == std::vector<int>{1003} &&
               bytes.decode_token_bytes(1003) == space + "alias" &&
               bytes.encode("<｜end｜>") == std::vector<int>{1004},
           "a repeated vocabulary token lost its literal spelling or its ordinary match");
    expect(bytes.encode("extra", {.parse_added_tokens = false}) ==
               std::vector<int>{'e', 'x', 't', 'r', 'a'},
           "an added-only token entered the ordinary vocabulary");
}

std::vector<fi::ChatMessage> messages_of(const OrderedJson& item) {
    std::vector<fi::ChatMessage> messages;
    for (const OrderedJson& source : item.at("messages")) {
        fi::ChatMessage message;
        const std::string role    = source.at("role");
        message.role              = role == "system"      ? ninfer::ChatRole::System
                                    : role == "user"      ? ninfer::ChatRole::User
                                    : role == "assistant" ? ninfer::ChatRole::Assistant
                                                          : ninfer::ChatRole::Tool;
        const OrderedJson content = source.value("content", OrderedJson(""));
        if (content.is_array()) {
            for (const OrderedJson& block : content) {
                message.parts.push_back(block.at("type") == "image"
                                            ? fi::ChatPart::image(fi::MediaData{})
                                            : fi::ChatPart::text_part(block.at("text")));
            }
        } else if (!content.get<std::string>().empty()) {
            message.parts.push_back(fi::ChatPart::text_part(content.get<std::string>()));
        }
        message.reasoning_content = source.value("reasoning_content", "");
        message.tool_call_id      = source.value("tool_call_id", "");
        for (const OrderedJson& call : source.value("tool_calls", OrderedJson::array())) {
            message.tool_calls.push_back({.id             = call.at("id"),
                                          .name           = call.at("name"),
                                          .arguments_json = call.at("arguments").dump()});
        }
        messages.push_back(std::move(message));
    }
    return messages;
}

std::optional<ninfer::ReasoningEffort> effort(const OrderedJson& item) {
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

fi::CompiledChatTemplate compiled_template() {
    return fi::CompiledChatTemplate::resolve(read_fixture("chat_template.jinja"), "inkling2",
                                             Json{{"eos_token", "<|content_model_end_sampling|>"},
                                                  {"pad_token", "<|endoftext|>"}});
}

void test_chat_template() {
    const auto compiled     = compiled_template();
    const OrderedJson cases = OrderedJson::parse(read_fixture("chat_cases.json"));
    for (const OrderedJson& item : cases) {
        fi::ChatRenderOptions options;
        options.tool_call_syntax = fi::ToolCallSyntax::Inkling; // the frontend's choice
        options.reasoning_effort = effort(item);
        if (item.contains("thinking")) { options.enable_thinking = item["thinking"].get<bool>(); }
        for (const OrderedJson& tool : item.value("tools", OrderedJson::array())) {
            options.tool_jsons.push_back(tool.dump());
        }
        const auto messages             = messages_of(item);
        const fi::RenderedChat rendered = compiled.render(messages, options);
        expect(rendered.text == item.at("expected").get<std::string>(),
               "chat case '" + item.at("name").get<std::string>() + "':\n" + rendered.text);
        expect(!rendered.starts_in_reasoning, "an Inkling prompt does not open reasoning");
    }
    // A forced call opens its block after the prompt: the header, the function's name and the
    // JSON call's opener.
    const OrderedJson& calls = cases.at(3);
    fi::ChatRenderOptions options;
    options.tool_call_syntax = fi::ToolCallSyntax::Inkling;
    options.enable_thinking  = false;
    options.forced_tool_name = "search";
    for (const OrderedJson& tool : calls.at("tools")) { options.tool_jsons.push_back(tool.dump()); }
    const fi::RenderedChat forced = compiled.render(messages_of(calls), options);
    expect(forced.text.find("Thinking effort level: 0<|end_message|>") != std::string::npos &&
               forced.text.ends_with("<|message_user|><|content_text|>Thanks<|end_message|>"
                                     "<|message_model|>search<|content_invoke_tool_json|>"),
           "forced call opener: " + forced.text);
}

// The converter's processor_config.json of the release's image processing.
const std::string kProcessorConfig =
    R"({"image_processor":{"patch_size":20,"merge_size":2,"max_image_tokens":4096,)"
    R"("pad_value":-1.0,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],)"
    R"("image_token":"<|unused_200054|>","image_token_id":269}})";

ninfer::models::qwen3_5::Frontend inkling_frontend(bool vision = false,
                                                   std::uint32_t max_merged = 16384) {
    // The resources are views the Frontend may keep.
    static const TokenizerFiles files = byte_tokenizer_files(true);
    static const std::string chat     = read_fixture("chat_template.jinja");
    ninfer::models::qwen3_5::FrontendResources resources{
        .tokenizer_json         = files.tokenizer_json,
        .tokenizer_config_json  = files.tokenizer_config_json,
        .chat_template_jinja    = chat,
        .generation_config_json = files.generation_config_json};
    if (vision) { resources.processor_config_json = kProcessorConfig; }
    resources.tokenizer          = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{
        files.tokenizer_json, files.tokenizer_config_json, files.generation_config_json});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture             = ninfer::models::Architecture::Inkling2;
    options.vision_enabled           = vision;
    options.vision_max_merged_tokens = max_merged;
    options.max_context              = std::numeric_limits<std::uint32_t>::max();
    return ninfer::models::qwen3_5::make_frontend(resources, options);
}

std::vector<ninfer::TokenId> bytes(std::string_view text) {
    std::vector<ninfer::TokenId> out;
    for (const char byte : text) { out.push_back(static_cast<unsigned char>(byte)); }
    return out;
}

std::vector<ninfer::TokenId> joined(std::initializer_list<std::vector<ninfer::TokenId>> parts) {
    std::vector<ninfer::TokenId> out;
    for (const auto& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

struct Turn {
    std::string reasoning, content;
    std::vector<ninfer::GeneratedToolCall> calls;
};

// Generates `tokens` and EOS, one round or one token per round.
Turn generate(const ninfer::models::qwen3_5::Frontend& frontend,
              const ninfer::models::qwen3_5::PreparedPrompt& prompt,
              std::vector<ninfer::TokenId> tokens, bool streamed, bool cut = false,
              const std::vector<std::string>& stops = {}) {
    ninfer::StopPolicy policy;
    for (const std::string& text : stops) { policy.strings.push_back({.text = text}); }
    auto session = frontend.make_output_session(prompt, policy,
                                                ninfer::OutputOptions{.tool_name_max_length = 64});
    // `cut`: the output limit ends the output, not the model.
    if (!cut) { tokens.push_back(kEosId); }
    Turn turn;
    const auto commit = [&] {
        for (const ninfer::OutputDelta& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? turn.reasoning : turn.content) +=
                delta.text;
        }
    };
    auto budget = static_cast<std::uint32_t>(tokens.size() + (cut ? 0 : 8));
    if (streamed) {
        for (const ninfer::TokenId token : tokens) {
            (void)session.preview_model(std::span(&token, 1), budget--,
                                        ninfer::FinishReason::OutputLimit);
            commit();
        }
    } else {
        (void)session.preview_model(tokens, budget, ninfer::FinishReason::OutputLimit);
        commit();
    }
    turn.calls = session.take_tool_calls();
    return turn;
}

ninfer::PromptInput user_prompt(std::string text) {
    ninfer::PromptInput input;
    input.messages.push_back(
        {.role  = ninfer::ChatRole::User,
         .parts = {{.kind = ninfer::MessagePartKind::Text, .text = std::move(text)}}});
    input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    return input;
}

const std::string kTool =
    R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}})";

void test_call_grammars(const ninfer::models::qwen3_5::Frontend& frontend);

// Commits `tokens` one at a time: '1' where the session reports its reasoning closed after a
// token, '0' where not.
std::string closed_after(auto& session, const std::vector<ninfer::TokenId>& tokens) {
    std::string closed;
    for (const ninfer::TokenId token : tokens) {
        (void)session.preview_model(std::span(&token, 1), 256, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        closed += session.reasoning_closed() ? '1' : '0';
    }
    return closed;
}

// Post-thinking sampling switches when Inkling closes its first thinking block, or when it begins
// a text block without one; the headers and the block openers before either are not a close.
void test_reasoning_closed() {
    const auto frontend = inkling_frontend();
    const auto prompt   = frontend.prepare(user_prompt("Hi"));
    const auto session  = [&] {
        return frontend.make_output_session(prompt, {},
                                            ninfer::OutputOptions{.tool_name_max_length = 64});
    };
    {
        auto thinking = session();
        const std::string closed =
            closed_after(thinking, joined({{kModelId, kThinkingId},
                                           bytes("ab"),
                                           {kEndId, kModelId, kTextId},
                                           bytes("OK"),
                                           {kEndId}}));
        expect(closed == "0000111111", "a thinking block closes at its end: " + closed);
    }
    {
        auto direct              = session();
        const std::string closed = closed_after(direct, joined({{kModelId, kTextId}, bytes("Hi")}));
        expect(closed == "0011", "an answer without thinking closes at its first byte: " + closed);
    }
}

void test_prompt_and_output() {
    const auto frontend = inkling_frontend();
    const auto prompt   = frontend.prepare(user_prompt("Hi"));
    {
        // The markers are their tokens, the rest bytes; the prompt ends after the user's block.
        const auto ids = prompt.token_ids();
        expect(std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                   joined({{kSystemId, kTextId},
                           bytes("Thinking effort level: 0.9"),
                           {kEndId, kUserId, kTextId},
                           bytes("Hi"),
                           {kEndId}}),
               "prompt tokens");
        expect(!prompt.summary().starts_in_reasoning, "an Inkling prompt does not reason");
        expect(prompt.summary().model_opens_reasoning, "Inkling opens its reasoning itself");
        auto quiet                    = user_prompt("Hi");
        quiet.options.enable_thinking = false;
        expect(frontend.prepare(std::move(quiet)).summary().model_opens_reasoning,
               "Inkling may open a thinking block at its lowest effort");
        const auto raw = frontend.prepare_tokens(
            std::vector<ninfer::TokenId>(ids.begin(), ids.end()), false, false, true, std::nullopt);
        expect(!raw.summary().model_opens_reasoning, "a token prompt leaves no reasoning to open");
    }
    {
        // A read of the answer's first token: the prompt opens a text block for it, and the token
        // read is content.
        auto input                    = user_prompt("Hi");
        input.options.enable_thinking = false;
        input.options.open_answer     = true;
        const auto read               = frontend.prepare(std::move(input));
        const auto ids                = read.token_ids();
        expect(ids.size() > 2 && ids[ids.size() - 2] == kModelId && ids.back() == kTextId,
               "an opened answer ends with a text block's header and opener");
        const Turn turn = generate(frontend, read, bytes("A"), false);
        expect(turn.content == "A" && turn.reasoning.empty(), "an opened answer's token is content");
    }
    for (const bool streamed : {false, true}) {
        // A thinking block, then a text block: reasoning, then content; the headers are neither.
        Turn turn = generate(frontend, prompt,
                             joined({{kModelId, kThinkingId},
                                     bytes("Let me think.\nDone."),
                                     {kEndId, kModelId, kTextId},
                                     bytes("Hello!"),
                                     {kEndId}}),
                             streamed);
        expect(turn.reasoning == "Let me think.\nDone." && turn.content == "Hello!" &&
                   turn.calls.empty(),
               "reasoning then content: [" + turn.reasoning + "] [" + turn.content + "]");
        // Without thinking, and with a thinking block the model left open: the next header
        // closes it.
        turn = generate(frontend, prompt, joined({{kModelId, kTextId}, bytes("Hi!"), {kEndId}}),
                        streamed);
        expect(turn.reasoning.empty() && turn.content == "Hi!", "content only: " + turn.content);
        turn = generate(frontend, prompt,
                        joined({{kModelId, kThinkingId}, bytes("Hmm"), {kModelId, kTextId},
                                bytes("Yes"), {kEndId}}),
                        streamed);
        expect(turn.reasoning == "Hmm" && turn.content == "Yes",
               "an open thinking block closed by a header: [" + turn.reasoning + "] [" +
                   turn.content + "]");
    }
    const std::string call = R"({"name":"get_weather","args":{"city":"Paris","days":3}})";
    {
        // A call that a text block writes in the XML notation of agent harnesses.
        auto input = user_prompt("Weather in Paris?");
        input.options.tool_jsons.push_back(kTool);
        const auto tools      = frontend.prepare(std::move(input));
        const std::string xml = "<function_calls>\n<invoke name=\"get_weather\">\n<parameter "
                                "name=\"city\">Paris</parameter>\n<parameter name=\"days\">3"
                                "</parameter>\n</invoke>\n</function_calls>";
        for (const bool streamed : {false, true}) {
            Turn turn = generate(
                frontend, tools,
                joined({{kModelId, kTextId}, bytes("Checking.\n" + xml), {kEndId}}), streamed);
            expect(turn.content == "Checking." && turn.calls.size() == 1 &&
                       turn.calls[0].name == "get_weather" &&
                       Json::parse(turn.calls[0].arguments_json) ==
                           Json({{"city", "Paris"}, {"days", 3}}),
                   "an XML call: [" + turn.content + "] " + std::to_string(turn.calls.size()));
            // Beside a call of its own it is text.
            turn = generate(frontend, tools,
                            joined({{kModelId, kTextId},
                                    bytes(xml),
                                    {kEndId, kModelId},
                                    bytes("get_weather"),
                                    {kCallId},
                                    bytes(call),
                                    {kEndId}}),
                            streamed);
            expect(turn.content == xml && turn.calls.size() == 1,
                   "an XML call beside a JSON one: [" + turn.content + "] " +
                       std::to_string(turn.calls.size()));
        }
    }
    {
        // The openers of blocks inside a call and inside inline code are text.
        auto input = user_prompt("Weather in Paris?");
        input.options.tool_jsons.push_back(kTool);
        const auto tools = frontend.prepare(std::move(input));
        for (const bool streamed : {false, true}) {
            const Turn turn = generate(frontend, tools,
                                       joined({{kModelId, kTextId},
                                               bytes("Use `"),
                                               {kThinkingId},
                                               bytes("` or `"),
                                               {kTextId},
                                               bytes("`."),
                                               {kEndId, kModelId},
                                               bytes("get_weather"),
                                               {kCallId},
                                               bytes(R"({"name":"get_weather","args":{"city":"a)"),
                                               {kThinkingId},
                                               bytes("b"),
                                               {kTextId},
                                               bytes(R"(c"}})"),
                                               {kEndId}}),
                                       streamed);
            expect(turn.reasoning.empty() &&
                       turn.content == "Use `<|content_thinking|>` or `<|content_text|>`." &&
                       turn.calls.size() == 1 &&
                       Json::parse(turn.calls[0].arguments_json) ==
                           Json({{"city", "a<|content_thinking|>b<|content_text|>c"}}),
                   "shown block openers: [" + turn.reasoning + "] [" + turn.content + "] " +
                       std::to_string(turn.calls.size()));
        }
        const Turn plain = generate(
            frontend, prompt,
            joined({{kModelId, kTextId}, bytes("Use `"), {kThinkingId}, bytes("`."), {kEndId}}),
            false);
        expect(plain.reasoning.empty() && plain.content == "Use `<|content_thinking|>`.",
               "a shown opener without tools: [" + plain.reasoning + "] [" + plain.content + "]");
    }
    {
        // Calls after the reasoning and a text block: the text, the calls structured.
        auto input = user_prompt("Weather in Paris?");
        input.options.tool_jsons.push_back(kTool);
        const auto tools = frontend.prepare(std::move(input));
        for (const bool streamed : {false, true}) {
            const Turn turn = generate(frontend, tools,
                                       joined({{kModelId, kThinkingId},
                                               bytes("Use the tool."),
                                               {kEndId, kModelId, kTextId},
                                               bytes("Checking."),
                                               {kEndId, kModelId},
                                               bytes("get_weather"),
                                               {kCallId},
                                               bytes(call),
                                               {kEndId, kModelId},
                                               bytes("get_weather"),
                                               {kCallId},
                                               bytes(R"({"name":"get_weather","args":{}})"),
                                               {kEndId}}),
                                       streamed);
            expect(turn.reasoning == "Use the tool." && turn.content == "Checking." &&
                       turn.calls.size() == 2 && turn.calls[0].name == "get_weather" &&
                       Json::parse(turn.calls[0].arguments_json) ==
                           Json({{"city", "Paris"}, {"days", 3}}) &&
                       turn.calls[1].arguments_json == "{}",
                   "tool call output: [" + turn.reasoning + "] [" + turn.content + "]");
            // Markdown code ends with its block: a fence left open there quotes no later call.
            const Turn open = generate(frontend, tools,
                                       joined({{kModelId, kTextId},
                                               bytes("Run:\n```\nls"),
                                               {kEndId, kModelId},
                                               bytes("get_weather"),
                                               {kCallId},
                                               bytes(call),
                                               {kEndId}}),
                                       streamed);
            expect(open.content == "Run:\n```\nls" && open.calls.size() == 1,
                   "a call block after an open fence: [" + open.content + "]");
            const Turn shown = generate(frontend, tools,
                                        joined({{kModelId, kTextId},
                                                bytes("```\n"),
                                                {kCallId},
                                                bytes(call),
                                                {kEndId},
                                                bytes("\n```")}),
                                        streamed);
            expect(shown.content == "```\n" + std::string(fi::kInklingCallOpen) + call +
                                        std::string(fi::kInklingEnd) + "\n```" &&
                       shown.calls.empty(),
                   "a call that the answer only shows: [" + shown.content + "]");
            // A call without its block's end, or the last bracket of its JSON too, ends with its
            // message: the next one keeps its own text and call.
            for (const std::string& body : {call, call.substr(0, call.size() - 1)}) {
                const Turn unclosed = generate(frontend, tools,
                                               joined({{kModelId},
                                                       bytes("get_weather"),
                                                       {kCallId},
                                                       bytes(body),
                                                       {kModelId, kTextId},
                                                       bytes("And"),
                                                       {kEndId, kModelId},
                                                       bytes("get_weather"),
                                                       {kCallId},
                                                       bytes(call),
                                                       {kEndId}}),
                                               streamed);
                expect(unclosed.content == "And" && unclosed.calls.size() == 2 &&
                           unclosed.calls[0].arguments_json == unclosed.calls[1].arguments_json,
                       "a call that ends with its message: [" + unclosed.content + "] " +
                           std::to_string(unclosed.calls.size()));
            }
            // The output limit right behind the call, or in the next header: a call.
            for (const std::vector<ninfer::TokenId>& rest :
                 {std::vector<ninfer::TokenId>{}, std::vector<ninfer::TokenId>{kModelId}}) {
                const Turn cut = generate(frontend, tools,
                                          joined({{kModelId, kTextId},
                                                  bytes("```\n"),
                                                  {kCallId},
                                                  bytes(call),
                                                  {kEndId},
                                                  rest}),
                                          streamed, true);
                expect(cut.content == "```\n" && cut.calls.size() == 1,
                       "a call block that the output limit follows: [" + cut.content + "]");
            }
        }
    }
    {
        // A forced call: the prompt ends with the call's opener, the model writes its JSON.
        auto input                     = user_prompt("Weather in Paris?");
        input.options.enable_thinking  = false;
        input.options.forced_tool_name = "get_weather";
        input.options.tool_jsons.push_back(kTool);
        const auto forced = frontend.prepare(std::move(input));
        const auto ids    = forced.token_ids();
        const auto opener = joined({{kModelId}, bytes("get_weather"), {kCallId}});
        expect(ids.size() > opener.size() &&
                   std::vector<ninfer::TokenId>(
                       ids.end() - static_cast<std::ptrdiff_t>(opener.size()), ids.end()) ==
                       opener,
               "forced call prompt ends with the opener");
        Turn turn = generate(frontend, forced, joined({bytes(call), {kEndId}}), false);
        expect(turn.content.empty() && turn.calls.size() == 1 &&
                   Json::parse(turn.calls[0].arguments_json) ==
                       Json({{"city", "Paris"}, {"days", 3}}),
               "forced call output: [" + turn.content + "]");
        turn = generate(frontend, forced, bytes(R"({"name":"other","args":{}})"), false);
        expect(turn.calls.empty() && turn.content == R"({"name":"other","args":{}})",
               "a forced call naming another function returns to content: " + turn.content);
    }
    {
        // Structured output: the headers and any thinking block, the text block's opener, then
        // the JSON.
        const auto session = frontend.make_output_session(
            prompt, {}, {}, {},
            ninfer::StructuredOutputOptions{.kind = ninfer::StructuredOutputKind::JsonObject});
        const auto grammar = session.grammar_state();
        const auto admits  = [&](const std::vector<ninfer::TokenId>& prefix, ninfer::TokenId next) {
            auto state = grammar->fork();
            try {
                state->accept(prefix);
            } catch (const std::exception&) { return false; }
            std::vector<std::uint32_t> mask((kTokens + 31) / 32);
            state->fill_masks(mask, {});
            return (mask[next / 32] & (1U << (next % 32))) != 0;
        };
        expect(grammar != nullptr && admits({}, kModelId) &&
                   admits({kModelId, kThinkingId, 'a', kEndId, kModelId}, kTextId) &&
                   admits({kModelId, kTextId}, '{') && !admits({kModelId, kTextId}, 'x') &&
                   !admits({kModelId, kTextId, '{', '}'}, 'x'),
               "structured output admits headers and thinking, then the JSON");
        expect(!admits({kModelId}, kCallId), "structured output without tools admits no call");
    }
    test_call_grammars(frontend);
}

// Whether `grammar` admits `next` after `prefix`.
bool admits(const std::shared_ptr<ninfer::text::GrammarState>& grammar,
            const std::vector<ninfer::TokenId>& prefix, ninfer::TokenId next) {
    auto state = grammar->fork();
    try {
        state->accept(prefix);
    } catch (const std::exception&) { return false; }
    std::vector<std::uint32_t> mask((kTokens + 31) / 32);
    state->fill_masks(mask, {});
    return (mask[next / 32] & (1U << (next % 32))) != 0;
}

const std::string kStrictTool =
    R"({"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}}})";

void test_call_grammars(const ninfer::models::qwen3_5::Frontend& frontend) {
    const auto prepared = [&](const std::string& tool, std::string_view forced = {}) {
        auto input = user_prompt("Weather in Oslo?");
        input.options.tool_jsons.push_back(tool);
        if (!forced.empty()) {
            input.options.enable_thinking  = false;
            input.options.forced_tool_name = std::string(forced);
        }
        return frontend.prepare(std::move(input));
    };
    const auto opened = joined({{kModelId}, bytes("get_weather"), {kCallId}});
    const auto after  = [&](std::string_view json) { return joined({opened, bytes(json)}); };
    const std::string call = R"({"name":"get_weather","args":{"city":"Oslo"}})";
    {
        // A strict tool: the text around call blocks is free, a call block holds the declared
        // function's name and its arguments under the parameters' schema.
        const auto grammar = frontend.make_output_session(prepared(kStrictTool), {}, {}, {}, {})
                                 .grammar_state();
        expect(grammar != nullptr && admits(grammar, {}, kModelId) &&
                   admits(grammar, {kModelId, kThinkingId, 'a', kEndId, kModelId, kTextId}, 'b') &&
                   admits(grammar, {kModelId, kTextId, 'b', kEndId}, kEosId),
               "strict tool: free blocks around calls");
        expect(admits(grammar, opened, '{') && !admits(grammar, opened, 'x') &&
                   admits(grammar, after(R"({"name":")"), 'g') &&
                   !admits(grammar, after(R"({"name":")"), 'x'),
               "strict tool: the call names a declared function");
        expect(admits(grammar, after(R"({"name":"get_weather","args":{")"), 'c') &&
                   !admits(grammar, after(R"({"name":"get_weather","args":{")"), 'z') &&
                   !admits(grammar, after(R"({"name":"get_weather","args":{"city":"Oslo","days":)"),
                           '"') &&
                   !admits(grammar, after(R"({"name":"get_weather","args":{)"), '}'),
               "strict tool: arguments under the schema (declared, typed, required)");
        expect(admits(grammar, after(call), kEndId) &&
                   admits(grammar, joined({after(call), {kEndId}}), kModelId) &&
                   admits(grammar, joined({after(call), {kEndId}}), kEosId),
               "strict tool: the call block closes and free text follows");
        // Beside a response format, a tool without strict takes any object as arguments.
        const auto loose =
            frontend.make_output_session(prepared(kTool), {}, {}, {},
                                         ninfer::StructuredOutputOptions{
                                             .kind = ninfer::StructuredOutputKind::JsonObject})
                .grammar_state();
        expect(admits(loose, after(R"({"name":"get_weather","args":{")"), 'z'),
               "a tool without strict takes any arguments");
    }
    {
        // A forced strict call: the prompt ends with its opener, the grammar starts in its JSON.
        const auto grammar =
            frontend.make_output_session(prepared(kStrictTool, "get_weather"), {}, {}, {}, {})
                .grammar_state();
        expect(admits(grammar, {}, '{') && !admits(grammar, {}, kModelId) &&
                   !admits(grammar, bytes(R"({"name":"get_weather","args":{")"), 'z') &&
                   admits(grammar, joined({bytes(call), {kEndId}}), kModelId),
               "forced strict call starts in its JSON");
    }
    {
        // A structured response beside tools: call blocks before the text block that holds the
        // JSON, or a turn of calls without one.
        const auto grammar =
            frontend.make_output_session(prepared(kStrictTool), {}, {}, {},
                                         ninfer::StructuredOutputOptions{
                                             .kind = ninfer::StructuredOutputKind::JsonObject})
                .grammar_state();
        expect(admits(grammar, {kModelId, kTextId}, '{') &&
                   !admits(grammar, {kModelId, kTextId}, 'x') &&
                   !admits(grammar, {kModelId, kTextId}, kCallId),
               "structured beside tools: the text block holds the JSON");
        expect(admits(grammar, opened, '{') &&
                   !admits(grammar, after(R"({"name":"get_weather","args":{")"), 'z'),
               "structured beside tools: strict calls");
        expect(admits(grammar, joined({after(call), {kEndId, kModelId}}), kTextId),
               "structured beside tools: the text block after a call");
        expect(admits(grammar, joined({after(call), {kEndId}}), kEosId),
               "structured beside tools: the turn's end after a call");
        expect(!admits(grammar, {kModelId, kThinkingId, 'a', kEndId}, kEosId),
               "structured beside tools: a turn ends with the JSON or a call");
    }
}

std::shared_ptr<const fi::ToolCallOutputContract> weather_contract(std::string_view forced = {}) {
    const std::vector<std::string> tools = {kTool};
    return fi::build_tool_call_output_contract(tools, true, forced);
}

// `ended`: the model ended the turn, not the output limit.
fi::InklingToolCallDecoder::Terminal run(const std::string& text, std::string& streamed,
                                         std::string_view forced = {}, bool ended = true) {
    fi::InklingToolCallDecoder decoder(weather_contract(forced));
    for (const char byte : text) { streamed += decoder.feed(std::string(1, byte)); }
    auto terminal = decoder.finish(ended);
    streamed += terminal.content;
    return terminal;
}

void test_tool_calls() {
    const std::string open  = std::string(fi::kInklingCallOpen);
    const std::string close = std::string(fi::kInklingEnd);
    {
        std::string streamed;
        const auto terminal =
            run("Checking. " + open + R"( {"name":"get_weather","args":{"city":"Oslo"}} )" +
                    close + " Done.",
                streamed);
        expect(streamed == "Checking.  Done.", "text around a call: " + streamed);
        expect(terminal.tool_calls.size() == 1 && terminal.diagnostics.structured_call_count == 1,
               "one call");
        if (terminal.tool_calls.size() == 1) {
            expect(terminal.tool_calls[0].name == "get_weather" &&
                       terminal.tool_calls[0].arguments_json == R"({"city":"Oslo"})",
                   "call arguments: " + terminal.tool_calls[0].arguments_json);
        }
    }
    for (const std::string body :
         {R"({"name":"get_weather","args":[1]})", R"({"args":{}})",
          R"({"name":"x","args":{},"extra":1})", R"({"name":"x","args":{)",
          R"({"name":"x","args":{"a":"b")", R"({"name":"x","args":{"a":1)",
          R"({"name":"x","args":{"a":[1,)", R"({"name":"x","args":[}})",
          R"({"name":"x","args":{"a":"}")"}) {
        // An unreadable call returns to content as it was written, also one the model closed in
        // the middle of a value or with a closer that matches no opener.
        std::string streamed;
        const auto terminal = run("a" + open + body + close + "b", streamed);
        expect(terminal.tool_calls.empty() && streamed == "a" + open + body + close + "b" &&
                   terminal.diagnostics.fallback_reason ==
                       ninfer::ToolCallParseFallbackReason::MalformedStructure,
               "unreadable call returns to content: " + streamed);
    }
    {
        // A call the model closed whose JSON lacks only the closers after its last whole value
        // is read with them; strings may hold braces and escaped quotes.
        const std::string args = R"({"city":"Oslo","when":{"days":[1,2]},"note":"}{ \"]"})";
        const std::string body = R"({"name":"get_weather","args":)" + args + "}";
        for (const std::string tail : {"", " \n"}) {
            const std::string cut = body.substr(0, body.size() - 1) + tail;
            std::string streamed;
            const auto terminal = run("a" + open + cut + close + "b", streamed);
            expect(streamed == "ab" && terminal.tool_calls.size() == 1 &&
                       terminal.diagnostics.recovered &&
                       terminal.diagnostics.recovered_call_count == 1 &&
                       terminal.diagnostics.fallback_reason ==
                           ninfer::ToolCallParseFallbackReason::MalformedStructure,
                   "closed call missing its closers is read: " + streamed);
            if (terminal.tool_calls.size() == 1) {
                expect(terminal.tool_calls[0].arguments_json == args,
                       "repaired call arguments: " + terminal.tool_calls[0].arguments_json);
            }
        }
        std::string streamed;
        for (const std::string bare : {R"({"name":"get_weather","args":{city":"Oslo"}})",
                                       R"({"name":"get_weather", "args": { city":"Oslo"})"}) {
            // The opening quote of a declared parameter is supplied as well.
            streamed.clear();
            const auto terminal = run(open + bare + close, streamed);
            expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                       terminal.tool_calls[0].arguments_json == R"({"city":"Oslo"})" &&
                       terminal.diagnostics.recovered_call_count == 1,
                   "a call without a name's opening quote is read: " + streamed);
        }
        const std::string other = open + R"({"name":"get_weather","args":{town":"Oslo"}})" + close;
        streamed.clear();
        expect(run(other, streamed).tool_calls.empty() && streamed == other,
               "an undeclared name stays as written: " + streamed);
        // The same JSON cut off at the output limit stays content: its arguments may be
        // incomplete.
        streamed.clear();
        const std::string cut = body.substr(0, body.size() - 1);
        const auto terminal   = run(open + cut, streamed, {}, false);
        expect(terminal.tool_calls.empty() && streamed == open + cut,
               "a call cut off before its close is not repaired: " + streamed);
        // A complete call reads strictly, with no recovery recorded.
        streamed.clear();
        const auto strict = run(open + body + close, streamed);
        expect(strict.tool_calls.size() == 1 && !strict.diagnostics.recovered &&
                   strict.diagnostics.recovered_call_count == 0 &&
                   strict.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::None,
               "a complete call is not a recovery");
    }
    {
        // An unterminated call that reads completely is a call; one that does not is content.
        std::string streamed;
        auto terminal = run(open + R"({"name":"get_weather"})", streamed);
        expect(terminal.tool_calls.size() == 1 && streamed.empty() &&
                   terminal.tool_calls[0].arguments_json == "{}",
               "complete unterminated call");
        streamed.clear();
        terminal = run(open + R"({"name":"get_wea)", streamed);
        expect(terminal.tool_calls.empty() && streamed == open + R"({"name":"get_wea)",
               "incomplete call returns to content");
    }
    {
        // A forced call: the prompt holds the opener; the model writes the JSON.
        std::string streamed;
        auto terminal = run(R"({"name":"get_weather","args":{"city":"Lima"}})", streamed,
                            "get_weather");
        expect(terminal.tool_calls.size() == 1 && streamed.empty() &&
                   terminal.diagnostics.forced_call_closed,
               "forced call closed by the decoder");
        streamed.clear();
        terminal = run(R"({"name":"get_)", streamed, "get_weather");
        expect(terminal.tool_calls.empty() && streamed == R"({"name":"get_)",
               "a failed forced call returns only the model's bytes: " + streamed);
    }
}

std::vector<std::uint8_t> synthetic_image(int width, int height) {
    std::vector<std::uint8_t> rgb(std::size_t(width) * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                rgb[(std::size_t(y) * width + x) * 3 + c] =
                    std::uint8_t((x * 7 + y * 13 + c * 101 + (x * y) % 17 * 5) % 256);
            }
        }
    }
    return rgb;
}

std::string words_digest(std::span<const std::uint16_t> words) {
    return fi::sha256_hex(fi::sha256(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(words.data()), words.size() * 2)));
}

void test_image_processing() {
    const OrderedJson cases = OrderedJson::parse(read_fixture("image_cases.json"));
    const fi::ImageGridOptions options;
    for (const OrderedJson& c : cases.at("plans")) {
        const auto plan = fi::image_grid_plan(c[0], c[1], options, c[2]);
        expect(plan.width == c[3] && plan.height == c[4] && plan.grid_w == c[5] &&
                   plan.grid_h == c[6] && plan.cells(options.merge) <= c[2].get<std::uint64_t>(),
               "image plan of " + c.dump());
    }
    const OrderedJson& synthetic = cases.at("synthetic");
    const int width = synthetic["width"], height = synthetic["height"];
    const std::vector<std::uint8_t> rgb = synthetic_image(width, height);
    for (const OrderedJson& c : synthetic.at("patches")) {
        const auto plan = fi::image_grid_plan(width, height, options, c["budget"]);
        expect(plan.width == c["size"][0] && plan.height == c["size"][1] &&
                   plan.grid_w == c["grid"][0] && plan.grid_h == c["grid"][1],
               "synthetic plan at budget " + c["budget"].dump());
        const auto words = fi::inkling_patches(rgb, width, height, plan, options);
        expect(words_digest(words) == c["sha256"].get<std::string>(),
               "synthetic patches at budget " + c["budget"].dump());
    }
}

// A picture between two texts: its patches as the reference derives them, one image token per
// cell after <|content_image|>, in the user's turn of the picture.
void test_image_prompt() {
    const OrderedJson cases = OrderedJson::parse(read_fixture("image_cases.json"));
    for (const OrderedJson& image : cases.at("image")) {
        std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/" + image["path"].get<std::string>(),
                           std::ios::binary);
        std::vector<std::uint8_t> png((std::istreambuf_iterator<char>(file)),
                                      std::istreambuf_iterator<char>());
        expect(!png.empty(), "the example picture reads");
        const std::uint32_t budget = image["budget"];
        const auto frontend        = inkling_frontend(true, budget == 4096 ? 16384 : budget);
        ninfer::PromptInput input;
        ninfer::MessagePart picture;
        picture.kind             = ninfer::MessagePartKind::Media;
        picture.media.kind       = ninfer::MediaKind::Image;
        picture.media.bytes      = std::move(png);
        picture.media.media_type = "image/png";
        const ninfer::MessagePart last_picture = picture;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "A"},
                       std::move(picture),
                       {.kind = ninfer::MessagePartKind::Text, .text = "B"}}});
        input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
        input.options.enable_thinking = false;
        const auto prompt = frontend.prepare(std::move(input));
        const auto& data  = ninfer::models::qwen3_5::FrontendTestAccess::inspect(prompt);
        const int gw = image["grid"][0], gh = image["grid"][1];
        const std::size_t cells = std::size_t(gw / 2) * (gh / 2);
        const std::string label = "budget " + std::to_string(budget) + ": ";
        expect(data.vision_items.size() == 1 && data.media_payloads.size() == 1, label + "one image");
        if (data.vision_items.size() != 1 || data.media_payloads.size() != 1) { continue; }
        const auto& item = data.vision_items.front();
        expect(item.grid.height == gh && item.grid.width == gw && item.token_spans.size() == 1 &&
                   item.token_spans.front().count == cells,
               label + "the image's grid and span");
        expect(words_digest(data.media_payloads.front()->span()) ==
                   image["patches_sha256"].get<std::string>(),
               label + "the image's patches");
        std::vector<ninfer::TokenId> expected =
            joined({{kSystemId, kTextId}, bytes("Thinking effort level: 0"), {kEndId},
                    {kUserId, kTextId}, bytes("A"), {kEndId, kUserId, kContentImageId}});
        const std::size_t begin = expected.size();
        expected.insert(expected.end(), cells, kImageId);
        const auto tail = joined({{kEndId, kUserId, kTextId}, bytes("B"), {kEndId}});
        expected.insert(expected.end(), tail.begin(), tail.end());
        expect(data.token_ids == expected, label + "the image's cells among the prompt's tokens");
        expect(!item.token_spans.empty() && item.token_spans.front().begin == begin,
               label + "the cells start after <|content_image|>");

        // A cache boundary after a message's last part that is the picture (OpenAI's automatic
        // boundary) lands at the end of its cells: the template writes nothing to close them.
        ninfer::PromptInput last;
        last.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "A"}, last_picture}});
        last.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
        last.options.enable_thinking = false;
        last.context_cache.markers.push_back(ninfer::PromptCacheMarker{
            .after_message_count      = 1,
            .kind                     = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
            .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
            .after_message_part_count = 2});
        const auto last_prompt = frontend.prepare(std::move(last));
        const auto& last_data  = ninfer::models::qwen3_5::FrontendTestAccess::inspect(last_prompt);
        const auto marked      = std::find_if(
            last_data.context_cache.opportunities.begin(),
            last_data.context_cache.opportunities.end(), [](const auto& opportunity) {
                return ninfer::has_shared_candidate_evidence(
                    opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
            });
        expect(marked != last_data.context_cache.opportunities.end() &&
                   last_data.vision_items.size() == 1 &&
                   last_data.vision_items.front().token_spans.size() == 1 &&
                   marked->frontier ==
                       last_data.vision_items.front().token_spans.front().begin +
                           last_data.vision_items.front().token_spans.front().count,
               label + "a boundary after the last part, a picture, follows its cells");
    }
    // A video is refused: Inkling 2 reads images only.
    const auto frontend = inkling_frontend(true);
    ninfer::PromptInput input;
    ninfer::MessagePart clip;
    clip.kind             = ninfer::MessagePartKind::Media;
    clip.media.kind       = ninfer::MediaKind::Video;
    clip.media.bytes      = {0, 1, 2, 3};
    clip.media.media_type = "video/mp4";
    input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {std::move(clip)}});
    input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    bool refused = false;
    try {
        (void)frontend.prepare(std::move(input));
    } catch (const std::exception&) { refused = true; }
    expect(refused, "a video is refused");
}

void test_thinking_control_and_loop() {
    const auto frontend = inkling_frontend();
    const auto prompt   = frontend.prepare(user_prompt("Hi"));
    // Thinking budget triggers early-close control (<guidance><|end_message|><|message_model|>) and
    // suppresses re-opening <|content_thinking|> until a non-thinking block opens.
    {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64},
            ninfer::ThinkingControlOptions{.budget = 4});
        const auto open = joined({{kModelId, kThinkingId}, bytes("abcd")});
        const auto decision =
            session.preview_model(open, 256, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        expect(!decision.finished() &&
                   decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
               "Inkling thinking budget requests ApplyTargetControl");
        const auto pending = session.pending_control_tokens();
        expect(pending.size() > 2 && pending[pending.size() - 2] == kEndId &&
                   pending.back() == kModelId,
               "Inkling's thinking control span ends the block and opens the next message");
        if (!pending.empty()) {
            const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
            (void)session.preview_control(control, 250);
            (void)session.commit_preview();
            const auto stats = session.thinking_stats();
            expect(session.reasoning_closed() && stats.applied &&
                       stats.model_thinking_tokens == 4 &&
                       stats.injected_tokens == control.size() &&
                       session.banned_token() == std::optional<ninfer::TokenId>(kThinkingId),
                   "Inkling control excludes injected tokens from model_thinking_tokens and bans "
                   "<|content_thinking|> in the header it opened");
            const auto answer = joined({{kTextId}, bytes("OK"), {kEndId, kEosId}});
            (void)session.preview_model(answer, 199, ninfer::FinishReason::OutputLimit);
            const auto out = session.commit_preview();
            expect(session.banned_token() == std::optional<ninfer::TokenId>(kThinkingId) &&
                       !out.empty(),
                   "Inkling keeps <|content_thinking|> banned across post-conclusion blocks");
        }
    }
    // Speculative round starting in a header crossing <|content_thinking|>, excess reasoning, and
    // <|end_message|> must still stop at the exact budget token and request ApplyTargetControl.
    {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64},
            ninfer::ThinkingControlOptions{.budget = 2});
        const auto header = std::vector<ninfer::TokenId>{kModelId};
        (void)session.preview_model(header, 256, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        const auto spec_span = joined({{kThinkingId}, bytes("abcd"), {kEndId}});
        const auto decision =
            session.preview_model(spec_span, 255, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        expect(decision.accepted_tokens == 3 && !decision.finished() &&
                   decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl &&
                   session.thinking_stats().model_thinking_tokens == 2,
               "Inkling enforces budget per token inside speculative spans crossing <|content_thinking|>");
    }
    // Answer now: a request after the header, before the thinking block, is accepted and closes the
    // block at the end of the first round inside it; a text block marks the reply answering.
    {
        auto signal  = std::make_shared<ninfer::AnswerNowSignal>();
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64},
            ninfer::ThinkingControlOptions{.answer_now = signal});
        (void)session.preview_model(std::vector<ninfer::TokenId>{kModelId}, 256,
                                    ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        expect(signal->request(), "Inkling refused answer now before its thinking block");
        const auto thinking = joined({{kThinkingId}, bytes("ab")});
        const auto decision =
            session.preview_model(thinking, 255, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        expect(decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
               "Inkling answer now did not close the open thinking block");
        const auto pending = session.pending_control_tokens();
        const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
        expect(control.size() > 2 && control[control.size() - 2] == kEndId &&
                   control.back() == kModelId,
               "Inkling answer now control span does not end the block");
        if (!control.empty()) {
            (void)session.preview_control(control, 252);
            (void)session.commit_preview();
            const auto stats = session.thinking_stats();
            expect(stats.applied && stats.answer_now && stats.answer_now_thinking_tokens == 2 &&
                       session.banned_token() == std::optional<ninfer::TokenId>(kThinkingId),
                   "Inkling answer now accounting or opener ban is incorrect");
        }
        auto later  = std::make_shared<ninfer::AnswerNowSignal>();
        auto answer = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64},
            ninfer::ThinkingControlOptions{.answer_now = later});
        (void)answer.preview_model(joined({{kModelId, kTextId}, bytes("OK")}), 256,
                                   ninfer::FinishReason::OutputLimit);
        (void)answer.commit_preview();
        expect(!later->request(), "Inkling accepted answer now inside its text block");
    }
    // Reasoning loop guard retains history across natural <|end_message|> closes so alternating
    // short thinking/text blocks cannot evade detection.
    {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64},
            ninfer::ThinkingControlOptions{.loop = ninfer::ReasoningLoopAction::Conclude});
        const std::string pass =
            "Wait, let me double-check the edge case where the input list is empty. If the list is "
            "empty, the function returns zero, which matches the expected output. ";
        bool triggered = false;
        std::uint32_t budget = 100000;
        for (int block = 0; block < 32 && !triggered; ++block) {
            std::string body;
            for (int r = 0; r < 3; ++r) { body += pass; }
            const auto chunk = joined({{kModelId, kThinkingId}, bytes(body), {kEndId, kModelId, kTextId},
                                       bytes("ok"), {kEndId}});
            for (std::size_t at = 0; at < chunk.size() && !triggered; at += 128) {
                const std::size_t n = std::min<std::size_t>(128, chunk.size() - at);
                const auto d = session.preview_model(
                    std::span<const ninfer::TokenId>(chunk.data() + at, n), budget,
                    ninfer::FinishReason::OutputLimit);
                (void)session.commit_preview();
                budget -= d.accepted_tokens;
                if (d.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl ||
                    d.finished()) {
                    triggered = true;
                }
            }
        }
        expect(triggered && session.thinking_stats().loop_detected,
               "Inkling loop guard catches repeated passages across reopened thinking blocks");
    }
}

} // namespace

int main() {
    try {
        test_pretokenizer();
        test_run_reuse();
        test_whole_words();
        test_chat_template();
        test_prompt_and_output();
        test_reasoning_closed();
        test_tool_calls();
        test_image_processing();
        test_image_prompt();
        test_thinking_control_and_loop();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
