// Muse Glimmer 1.5 in the shared frontend.
//
// Chat template: the release's template (tests/fixtures/muse_glimmer/chat_template.jinja,
// Apache-2.0, meta-models/Muse-Glimmer-1.5-30B) renders every conversation of
// tests/fixtures/muse_glimmer/chat_cases.json as transformers' Jinja environment renders it
// (jinja2 3.1.6 with transformers' sandbox, trim_blocks, lstrip_blocks, loopcontrols, generation
// tag and tojson: the fixture's `expected`): system and developer instructions, each reasoning
// effort, history with reasoning, commentary and calls with tool results, escaped markers and an
// image. Disabled thinking is effort low and an empty closed reasoning message; a forced call opens
// its call message and invoke; a continued answer ends in its content. The prompt layout gives each
// closed message its boundary.
//
// Prompt and output: a Frontend over a byte vocabulary with Muse's marker tokens tokenizes the
// prompt with those tokens, routes `to=self` messages to reasoning and `to=user` and
// `to=commentary` messages to content (a later content message after a paragraph break), drops the
// headers the model writes, and returns ATEM calls as structured calls with their values read by
// the declared types, one round or a token per round; a forced call starts in its invoke; a reached
// thinking budget closes the reasoning with the guidance, <|eom|> and the next header, and bans the
// `=self` recipient; structured output admits the headers and reasoning before the `to=user`
// message's JSON; strict tools constrain each ATEM block's invoke (a forced one from its head) and
// leave the messages around it free; structured output beside tools admits calls before the JSON
// answer or a turn of calls without it.
//
// Tool calls: MuseToolCallDecoder pulls calls out of streamed content (markup split at every byte),
// undoes attribute escapes in names, keeps values as written, returns an unreadable or unterminated
// block to content, and starts a forced call in its invoke.

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/muse_output.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/resources.h"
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
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/muse_glimmer/" + name,
                       std::ios::binary);
    if (!file) { throw std::runtime_error("missing fixture " + name); }
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}

constexpr std::string_view kDateKwargs = R"({"current_date":"2026-12-19"})";

// An o200k-style split, as Muse's tokenizer.json writes one.
constexpr std::string_view kSplit =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// The marker tokens after the 256 bytes, all special as in the release, then two whole words.
constexpr std::string_view kMarkers[] = {"<|begin_of_text|>", "<|end_of_text|>",
                                         "<|eom|>",           "<|eot|>",
                                         "<|start|>",         "<|message|>",
                                         "<|patch|>",         "<|video|>",
                                         "<|finetune_right_pad|>"};
constexpr int kBosId = 256, kEndOfTextId = 257, kEomId = 258, kEotId = 259, kStartId = 260,
              kMessageId = 261, kSelfId = 265, kUserWordId = 266;
constexpr int kTokens = 267;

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

// A byte vocabulary with Muse's markers and the whole words `=self` and `=user`.
TokenizerFiles muse_tokenizer_files() {
    Json vocab = Json::object();
    for (int byte = 0; byte < 256; ++byte) {
        vocab[byte_level_symbol(static_cast<std::uint8_t>(byte))] = byte;
    }
    vocab["=self"] = kSelfId;
    vocab["=user"] = kUserWordId;
    Json added     = Json::array();
    int id         = 256;
    for (const std::string_view marker : kMarkers) {
        added.push_back({{"id", id++},
                         {"content", std::string(marker)},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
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
    files.tokenizer_json =
        Json{{"normalizer", nullptr},
             {"pre_tokenizer", split},
             {"decoder",
              {{"type", "ByteLevel"},
               {"add_prefix_space", true},
               {"trim_offsets", true},
               {"use_regex", true}}},
             // The release's: begin-of-text before the text, where a caller asks for special
             // tokens (the encoder never does; the template writes it).
             {"post_processor",
              {{"type", "TemplateProcessing"},
               {"single",
                {{{"SpecialToken", {{"id", "<|begin_of_text|>"}, {"type_id", 0}}}},
                 {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}}},
               {"special_tokens",
                {{"<|begin_of_text|>",
                  {{"id", "<|begin_of_text|>"},
                   {"ids", {kBosId}},
                   {"tokens", {"<|begin_of_text|>"}}}}}}}},
             {"model",
              {{"type", "BPE"},
               {"dropout", nullptr},
               {"ignore_merges", true},
               {"vocab", vocab},
               {"merges", Json::array()}}},
             {"added_tokens", added}}
            .dump();
    // The release's transformers 5 form: no added_tokens_decoder.
    files.tokenizer_config_json = Json{{"backend", "tokenizers"},
                                       {"bos_token", "<|begin_of_text|>"},
                                       {"eos_token", "<|end_of_text|>"},
                                       {"pad_token", "<|finetune_right_pad|>"}}
                                      .dump();
    files.generation_config_json =
        Json{{"bos_token_id", kBosId}, {"eos_token_id", {kEndOfTextId, kEotId}}}.dump();
    return files;
}

std::vector<fi::ChatMessage> messages_of(const OrderedJson& item) {
    std::vector<fi::ChatMessage> messages;
    for (const OrderedJson& source : item.at("messages")) {
        fi::ChatMessage message;
        const std::string role    = source.at("role");
        message.role              = role == "system"      ? ninfer::ChatRole::System
                                    : role == "developer" ? ninfer::ChatRole::Developer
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
    if (name == "low") { return ninfer::ReasoningEffort::Low; }
    if (name == "medium") { return ninfer::ReasoningEffort::Medium; }
    if (name == "high") { return ninfer::ReasoningEffort::High; }
    if (name == "xhigh") { return ninfer::ReasoningEffort::XHigh; }
    throw std::runtime_error("fixture effort " + name);
}

fi::CompiledChatTemplate compiled_template() {
    return fi::CompiledChatTemplate::resolve(read_fixture("chat_template.jinja"), "muse_glimmer",
                                             Json{{"bos_token", "<|begin_of_text|>"},
                                                  {"eos_token", "<|end_of_text|>"},
                                                  {"pad_token", "<|finetune_right_pad|>"}});
}

fi::ChatRenderOptions render_options(const OrderedJson& item) {
    fi::ChatRenderOptions options;
    options.tool_call_syntax          = fi::ToolCallSyntax::Muse; // the frontend's choice
    options.chat_template_kwargs_json = std::string(kDateKwargs);
    options.reasoning_effort          = effort(item);
    for (const OrderedJson& tool : item.value("tools", OrderedJson::array())) {
        options.tool_jsons.push_back(tool.dump());
    }
    return options;
}

const OrderedJson& case_named(const OrderedJson& cases, std::string_view name) {
    for (const OrderedJson& item : cases) {
        if (item.at("name").get_ref<const std::string&>() == name) { return item; }
    }
    throw std::runtime_error("no chat case " + std::string(name));
}

void test_chat_template() {
    const auto compiled     = compiled_template();
    const OrderedJson cases = OrderedJson::parse(read_fixture("chat_cases.json"));
    for (const OrderedJson& item : cases) {
        const fi::RenderedChat rendered = compiled.render(messages_of(item), render_options(item));
        expect(rendered.text == item.at("expected").get<std::string>(),
               "chat case '" + item.at("name").get<std::string>() + "':\n" + rendered.text);
        expect(!rendered.starts_in_reasoning && rendered.model_opens_reasoning,
               "a Muse prompt leaves the reasoning to the model");
    }
    {
        // Every closed message ends where its <|eot|> ends; the assistant's reasoning, commentary
        // and calls are several messages of one input message.
        const OrderedJson& calls        = case_named(cases, "calls");
        const fi::RenderedChat rendered = compiled.render(messages_of(calls), render_options(calls));
        const std::string& text         = rendered.text;
        const auto after                = [&](std::string_view marker) {
            const std::size_t at = text.find(marker);
            return at == std::string::npos
                       ? std::optional<std::size_t>()
                       : std::optional<std::size_t>(text.find("<|eot|>", at) + 7);
        };
        expect(rendered.message_boundaries.size() == 7 &&
                   rendered.message_boundaries[1] == after("Weather in Paris and Rome?") &&
                   rendered.message_boundaries[3] == after("\nsunny\n") &&
                   rendered.message_boundaries[4] == after("\nrain\n") &&
                   rendered.message_boundaries[5] == after("Rome rainy.") &&
                   rendered.message_boundaries[6] == after("Thanks"),
               "message boundaries of a conversation with calls: " + [&] {
                   std::string shown;
                   for (const auto& boundary : rendered.message_boundaries) {
                       shown += boundary ? std::to_string(*boundary) + " " : "- ";
                   }
                   return shown + "of " + std::to_string(text.size()) + "\n" + text;
               }());
    }
    const OrderedJson& plain = case_named(cases, "plain");
    {
        // Disabled thinking: effort low, and the generation prompt closes an empty reasoning
        // message before the header the model completes.
        auto options            = render_options(plain);
        options.enable_thinking = false;
        const auto rendered     = compiled.render(messages_of(plain), options);
        auto low                = render_options(plain);
        low.reasoning_effort    = ninfer::ReasoningEffort::Low;
        const auto expected     = compiled.render(messages_of(plain), low).text +
                              " to=self<|message|><|eom|><|start|>assistant";
        expect(rendered.text == expected && !rendered.model_opens_reasoning,
               "disabled thinking: " + rendered.text);
    }
    {
        // A forced call opens its call message, the ATEM block and the invoke of the function.
        const OrderedJson& calls = case_named(cases, "calls");
        auto options             = render_options(calls);
        options.enable_thinking  = false;
        options.reasoning_effort = std::nullopt;
        options.forced_tool_name = "search";
        const auto rendered      = compiled.render(messages_of(calls), options);
        expect(rendered.text.ends_with("<|start|>user<|message|>Thanks<|eot|><|start|>assistant "
                                       "to=search<|message|><atem:function_calls>\n<atem:invoke "
                                       "name=\"search\">\n") &&
                   !rendered.model_opens_reasoning,
               "forced call opener: " + rendered.text);
    }
    {
        // A continued answer ends inside its content.
        auto messages = messages_of(plain);
        messages.push_back({.role  = ninfer::ChatRole::Assistant,
                            .parts = {fi::ChatPart::text_part("The answer is")}});
        auto options         = render_options(plain);
        options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        const auto rendered  = compiled.render(messages, options);
        expect(rendered.text.ends_with(
                   "<|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>The "
                   "answer is") &&
                   !rendered.model_opens_reasoning,
               "continuation: " + rendered.text);
    }
    {
        // The template knows four efforts; max renders as xhigh, minimal as low.
        auto options             = render_options(plain);
        options.reasoning_effort = ninfer::ReasoningEffort::Max;
        const auto max           = compiled.render(messages_of(plain), options).text;
        options.reasoning_effort = ninfer::ReasoningEffort::Minimal;
        const auto minimal       = compiled.render(messages_of(plain), options).text;
        expect(max.find("Reasoning strength: 512.") != std::string::npos &&
                   minimal.find("Reasoning strength: 8.") != std::string::npos,
               "efforts the template lacks render as the nearest it has");
    }
}

ninfer::models::qwen3_5::Frontend muse_frontend() {
    // The resources are views the Frontend may keep.
    static const TokenizerFiles files = muse_tokenizer_files();
    static const std::string chat     = read_fixture("chat_template.jinja");
    ninfer::models::qwen3_5::FrontendResources resources{
        .tokenizer_json         = files.tokenizer_json,
        .tokenizer_config_json  = files.tokenizer_config_json,
        .chat_template_jinja    = chat,
        .generation_config_json = files.generation_config_json};
    resources.tokenizer          = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{
        files.tokenizer_json, files.tokenizer_config_json, files.generation_config_json});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture   = ninfer::models::Architecture::MuseGlimmer;
    options.vision_enabled = false;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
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

// A message's header as the model writes it after <|start|> or the prompt's `<|start|>assistant`:
// ` to=` and the recipient, with the whole words the vocabulary holds.
std::vector<ninfer::TokenId> to(std::string_view recipient) {
    if (recipient == "self") { return joined({bytes(" to"), {kSelfId}}); }
    if (recipient == "user") { return joined({bytes(" to"), {kUserWordId}}); }
    return bytes(" to=" + std::string(recipient));
}

std::vector<ninfer::TokenId> next_header() { return joined({{kStartId}, bytes("assistant")}); }

struct Turn {
    std::string reasoning, content;
    std::vector<ninfer::GeneratedToolCall> calls;
};

// Generates `tokens` and <|eot|>, one round or one token per round.
Turn generate(const ninfer::models::qwen3_5::Frontend& frontend,
              const ninfer::models::qwen3_5::PreparedPrompt& prompt,
              std::vector<ninfer::TokenId> tokens, bool streamed, bool cut = false,
              const std::vector<std::string>& stops = {}) {
    ninfer::StopPolicy policy;
    for (const std::string& text : stops) { policy.strings.push_back({.text = text}); }
    auto session = frontend.make_output_session(prompt, policy,
                                                ninfer::OutputOptions{.tool_name_max_length = 64});
    // `cut`: the output limit ends the output, not the model.
    if (!cut) { tokens.push_back(kEotId); }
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
    input.options.continuation              = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.chat_template_kwargs_json = std::string(kDateKwargs);
    return input;
}

const std::string kTool =
    R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}})";
const std::string kStrictTool =
    R"({"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}})";

std::string atem_call(std::string_view name, std::string_view parameters) {
    return "<atem:function_calls>\n<atem:invoke name=\"" + std::string(name) + "\">\n" +
           std::string(parameters) + "</atem:invoke>\n</atem:function_calls>";
}

void test_prompt_and_output() {
    const auto frontend = muse_frontend();
    const auto prompt   = frontend.prepare(user_prompt("Hi"));
    {
        // The markers are their tokens, the rest bytes; the prompt ends with the header the model
        // completes.
        const auto ids    = prompt.token_ids();
        const auto header = joined({{kEotId}, next_header()});
        expect(ids.size() > header.size() && ids.front() == kBosId && ids[1] == kStartId &&
                   std::vector<ninfer::TokenId>(
                       ids.end() - static_cast<std::ptrdiff_t>(header.size()), ids.end()) ==
                       header,
               "prompt tokens");
        expect(!prompt.summary().starts_in_reasoning && prompt.summary().model_opens_reasoning,
               "Muse opens its reasoning itself");
        auto quiet                    = user_prompt("Hi");
        quiet.options.enable_thinking = false;
        const auto off                = frontend.prepare(std::move(quiet));
        const auto off_ids            = off.token_ids();
        const auto closed = joined({{kEotId, kStartId}, bytes("assistant"), to("self"),
                                    {kMessageId, kEomId}, next_header()});
        expect(!off.summary().model_opens_reasoning &&
                   std::vector<ninfer::TokenId>(
                       off_ids.end() - static_cast<std::ptrdiff_t>(closed.size()), off_ids.end()) ==
                       closed,
               "disabled thinking closes an empty reasoning message");
    }
    for (const bool streamed : {false, true}) {
        // A reasoning message, then the answer: reasoning, then content; the headers are neither.
        Turn turn = generate(frontend, prompt,
                             joined({to("self"), {kMessageId}, bytes("Let me think.\nDone."),
                                     {kEomId}, next_header(), to("user"), {kMessageId},
                                     bytes("Hello!")}),
                             streamed);
        expect(turn.reasoning == "Let me think.\nDone." && turn.content == "Hello!" &&
                   turn.calls.empty(),
               "reasoning then content: [" + turn.reasoning + "] [" + turn.content + "]");
        // An answer without reasoning, and a reasoning message the next header closes.
        turn = generate(frontend, prompt, joined({to("user"), {kMessageId}, bytes("Hi!")}), streamed);
        expect(turn.reasoning.empty() && turn.content == "Hi!", "content only: " + turn.content);
        turn = generate(frontend, prompt,
                        joined({to("self"), {kMessageId}, bytes("Hmm"), next_header(), to("user"),
                                {kMessageId}, bytes("Yes")}),
                        streamed);
        expect(turn.reasoning == "Hmm" && turn.content == "Yes",
               "an open reasoning message closed by a header: [" + turn.reasoning + "] [" +
                   turn.content + "]");
        // Commentary, then the answer: two paragraphs of content.
        turn = generate(frontend, prompt,
                        joined({to("commentary"), {kMessageId}, bytes("One."), {kEomId},
                                next_header(), to("user"), {kMessageId}, bytes("Two.")}),
                        streamed);
        expect(turn.content == "One.\n\nTwo." && turn.reasoning.empty(),
               "commentary then answer: " + turn.content);
        // Bytes that are not UTF-8, as a model that repeats raw byte tokens writes them.
        turn = generate(frontend, prompt,
                        joined({to("self"), {kMessageId}, {0xC0, 0xC0}, {kEomId}, next_header(),
                                to("user"), {kMessageId}, {0xC0, 'a', 0xE4, 0xBD}}),
                        streamed);
        expect(turn.reasoning == "\xEF\xBF\xBD\xEF\xBF\xBD" &&
                   turn.content == "\xEF\xBF\xBD" "a\xEF\xBF\xBD",
               "bytes that are not UTF-8 became U+FFFD");
    }
    {
        // Reasoning, commentary and two calls: the commentary is content, the calls structured with
        // their values read by the declared types.
        auto input = user_prompt("Weather in Paris?");
        input.options.tool_jsons.push_back(kTool);
        const auto tools = frontend.prepare(std::move(input));
        for (const bool streamed : {false, true}) {
            const Turn turn = generate(
                frontend, tools,
                joined({to("self"), {kMessageId}, bytes("Use the tool."), {kEomId}, next_header(),
                        to("commentary"), {kMessageId}, bytes("Checking."), {kEomId},
                        next_header(), to("get_weather"), {kMessageId},
                        bytes(atem_call("get_weather",
                                        "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                                        "<atem:parameter name=\"days\">3</atem:parameter>\n")),
                        {kEomId}, next_header(), to("get_weather"), {kMessageId},
                        bytes(atem_call("get_weather",
                                        "<atem:parameter name=\"city\">New\nYork </atem:parameter>\n"))}),
                streamed);
            expect(turn.reasoning == "Use the tool." && turn.content == "Checking." &&
                       turn.calls.size() == 2 && turn.calls[0].name == "get_weather" &&
                       Json::parse(turn.calls[0].arguments_json) ==
                           Json({{"city", "Paris"}, {"days", 3}}) &&
                       turn.calls.size() == 2 &&
                       Json::parse(turn.calls[1].arguments_json) == Json({{"city", "New\nYork "}}),
                   "tool call output: [" + turn.reasoning + "] [" + turn.content + "]");
        }
    }
    {
        // A call message, or an answer, that writes the call without the ATEM names.
        auto input = user_prompt("Weather in Paris?");
        input.options.tool_jsons.push_back(kTool);
        const auto tools      = frontend.prepare(std::move(input));
        const std::string xml = "<function_calls>\n<invoke name=\"get_weather\">\n<parameter "
                                "name=\"city\">Paris</parameter>\n</invoke>\n</function_calls>";
        for (const std::string_view recipient : {"get_weather", "user"}) {
            for (const bool streamed : {false, true}) {
                const Turn turn = generate(
                    frontend, tools, joined({to(recipient), {kMessageId}, bytes(xml)}), streamed);
                expect(turn.content.empty() && turn.calls.size() == 1 &&
                           Json::parse(turn.calls[0].arguments_json) == Json({{"city", "Paris"}}),
                       "an XML call: [" + turn.content + "] " + std::to_string(turn.calls.size()));
            }
        }
    }
    {
        // A tool message whose text runs into a block opener without `<` and an invoke without its
        // name: the text stays content and the recipient names the call.
        auto input = user_prompt("Weather in Paris?");
        input.options.tool_jsons.push_back(kTool);
        const auto tools = frontend.prepare(std::move(input));
        for (const bool streamed : {false, true}) {
            const Turn turn = generate(
                frontend, tools,
                joined({to("get_weather"), {kMessageId},
                        bytes("Checking. atem:function_calls>\n"
                              "<atem:invoke name<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                              "</atem:invoke>\n</atem:function_calls>")}),
                streamed);
            expect(turn.content == "Checking. " && turn.calls.size() == 1 &&
                       turn.calls[0].name == "get_weather" &&
                       Json::parse(turn.calls[0].arguments_json) == Json({{"city", "Paris"}}),
                   "malformed Muse call from a tool message: [" + turn.content + "] " +
                       std::to_string(turn.calls.size()));
        }
    }
    {
        // <|eom|> in a call's argument and in inline code is text when no other message follows it.
        auto input = user_prompt("Weather in Paris?");
        input.options.tool_jsons.push_back(kTool);
        const auto tools = frontend.prepare(std::move(input));
        const auto open =
            joined({to("get_weather"),
                    {kMessageId},
                    bytes("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                          "<atem:parameter name=\"city\">a")});
        const auto close = bytes("b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        for (const bool streamed : {false, true}) {
            Turn turn = generate(frontend, tools,
                                 joined({to("user"),
                                         {kMessageId},
                                         bytes("End with `"),
                                         {kEomId},
                                         bytes("`."),
                                         {kEomId},
                                         next_header(),
                                         open,
                                         {kEomId},
                                         close}),
                                 streamed);
            expect(turn.content == "End with `<|eom|>`." && turn.calls.size() == 1 &&
                       Json::parse(turn.calls[0].arguments_json) == Json({{"city", "a<|eom|>b"}}),
                   "a shown <|eom|>: [" + turn.content + "] " + std::to_string(turn.calls.size()));
            // The message did end there: another one follows, with its header or without <|start|>.
            for (const bool header : {true, false}) {
                turn = generate(frontend, tools,
                                joined({to("user"),
                                        {kMessageId},
                                        bytes("See `x"),
                                        {kEomId},
                                        header ? next_header() : bytes(""),
                                        to("user"),
                                        {kMessageId},
                                        bytes("Done.")}),
                                streamed);
                expect(turn.content == "See `x\n\nDone." && turn.calls.empty(),
                       "an <|eom|> behind an open backtick: [" + turn.content + "]");
                turn = generate(frontend, tools,
                                joined({open,
                                        {kEomId},
                                        header ? next_header() : bytes(""),
                                        to("user"),
                                        {kMessageId},
                                        bytes("Done.")}),
                                streamed);
                expect(turn.content.ends_with("Done.") && turn.calls.empty(),
                       "an <|eom|> in a call that breaks off: [" + turn.content + "]");
            }
        }
    }
    {
        // Calls that end with their message behind the last bracket of an array, without a closing
        // tag. Each message keeps its own call, and what follows is no part of it.
        auto input               = user_prompt("Edit both files.");
        input.options.tool_jsons = {
            R"({"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array"}},"required":["path","edits"]}}})"};
        const auto tools = frontend.prepare(std::move(input));
        const auto call  = [&](std::string_view path, bool closed) {
            std::string body = atem_call(
                "edit", "<atem:parameter name=\"path\">" + std::string(path) +
                            "</atem:parameter>\n<atem:parameter name=\"edits\">[{\"new\":\"1\"}]"
                            "</atem:parameter>\n");
            if (!closed) { body.resize(body.find("}]") + 2); }
            return joined({to("edit"), {kMessageId}, bytes(body)});
        };
        const auto edits = [](const Turn& turn, const std::vector<std::string>& paths) {
            return std::equal(
                turn.calls.begin(), turn.calls.end(), paths.begin(), paths.end(),
                [](const auto& read, const std::string& path) {
                    return read.name == "edit" &&
                           Json::parse(read.arguments_json) ==
                               Json({{"path", path}, {"edits", Json::array({{{"new", "1"}}})}});
                });
        };
        for (const bool streamed : {false, true}) {
            for (const bool header : {true, false}) {
                const auto next = joined({{kEomId}, header ? next_header() : bytes("")});
                for (const bool closed : {true, false}) {
                    const Turn turn =
                        generate(frontend, tools,
                                 joined({call("a", false), next, call("b", closed)}), streamed);
                    expect(turn.content.empty() && edits(turn, {"a", "b"}),
                           "calls that end with their messages: [" + turn.content + "] " +
                               std::to_string(turn.calls.size()));
                }
                // A later message's stop string ends the output again.
                const Turn turn = generate(
                    frontend, tools,
                    joined({call("a", false), next, to("user"), {kMessageId}, bytes("Yes STOP")}),
                    streamed, true, {"STOP"});
                expect(turn.content == "Yes " && edits(turn, {"a"}),
                       "an answer behind a call that ended with its message: [" + turn.content +
                           "] " + std::to_string(turn.calls.size()));
            }
            // The output limit behind the message takes nothing from the call; inside it, it does.
            Turn turn =
                generate(frontend, tools, joined({call("a", false), {kEomId}, next_header()}),
                         streamed, true);
            expect(turn.content.empty() && edits(turn, {"a"}),
                   "a call that ended with its message before a cut: [" + turn.content + "]");
            turn = generate(frontend, tools, call("a", false), streamed, true);
            expect(!turn.content.empty() && turn.calls.empty(),
                   "a call cut at the output limit: [" + turn.content + "]");
        }
    }
    {
        // An empty message to a function that requires no parameter is a call without arguments.
        // One that requires some, or that nobody declared, is nothing; so is a message cut at its
        // start.
        auto input               = user_prompt("Ping, then read.");
        input.options.tool_jsons = {
            R"({"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"note":{"type":"string"}}}}})",
            R"({"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})"};
        const auto tools = frontend.prepare(std::move(input));
        const auto empty = [&](std::string_view name) { return joined({to(name), {kMessageId}}); };
        for (const bool streamed : {false, true}) {
            Turn turn = generate(frontend, tools, empty("ping"), streamed);
            expect(turn.content.empty() && turn.calls.size() == 1 && turn.calls[0].name == "ping" &&
                       turn.calls[0].arguments_json == "{}",
                   "an empty message is a call: [" + turn.content + "]");
            turn = generate(frontend, tools,
                            joined({to("self"),
                                    {kMessageId},
                                    bytes("Ping."),
                                    {kEomId},
                                    next_header(),
                                    empty("ping"),
                                    bytes("\n"),
                                    {kEomId},
                                    next_header(),
                                    empty("ping")}),
                            streamed);
            expect(turn.reasoning == "Ping." && turn.content.empty() && turn.calls.size() == 2,
                   "empty messages after reasoning: [" + turn.reasoning + "] [" + turn.content +
                       "]");
            for (const std::string_view name : {"read", "other"}) {
                turn = generate(frontend, tools, empty(name), streamed);
                expect(turn.content.empty() && turn.calls.empty(),
                       "an empty message to " + std::string(name) + " is no call");
            }
            turn = generate(frontend, tools,
                            joined({empty("ping"), bytes("\n" + atem_call("ping", ""))}), streamed);
            expect(turn.content.empty() && turn.calls.size() == 1,
                   "a call with its markup is one call: [" + turn.content + "]");
            // The next message's header without its <|start|>, with and without `assistant`; text
            // that is no header is content.
            for (const std::string_view opener : {"", "assistant"}) {
                turn = generate(frontend, tools,
                                joined({to("commentary"),
                                        {kMessageId},
                                        bytes("One."),
                                        {kEomId},
                                        bytes(opener),
                                        to("ping"),
                                        {kMessageId},
                                        bytes(atem_call("ping", "")),
                                        {kEomId},
                                        bytes(opener),
                                        to("user"),
                                        {kMessageId},
                                        bytes("Two.")}),
                                streamed);
                expect(turn.content == "One.\n\nTwo." && turn.calls.size() == 1,
                       "a header without <|start|>: [" + turn.content + "]");
            }
            turn = generate(
                frontend, tools,
                joined({to("self"), {kMessageId}, bytes("Ping."), {kEomId}, empty("ping")}),
                streamed);
            expect(turn.reasoning == "Ping." && turn.content.empty() && turn.calls.size() == 1,
                   "a header without <|start|> after reasoning: [" + turn.reasoning + "] [" +
                       turn.content + "]");
            turn = generate(
                frontend, tools,
                joined({to("user"), {kMessageId}, bytes("One."), {kEomId}, bytes(" too late")}),
                streamed);
            expect(turn.content == "One. too late", "text after a message: " + turn.content);
            // Markdown code ends with its message: a fence left open there quotes no later call.
            turn = generate(frontend, tools,
                            joined({to("user"),
                                    {kMessageId},
                                    bytes("Run:\n```\nls"),
                                    {kEomId},
                                    next_header(),
                                    to("ping"),
                                    {kMessageId},
                                    bytes(atem_call("ping", "")),
                                    {kEomId}}),
                            streamed);
            expect(turn.content == "Run:\n```\nls" && turn.calls.size() == 1,
                   "a call message after an open fence: [" + turn.content + "]");
            const std::string example = "Run:\n```\n" + atem_call("ping", "") + "\n```\nDone.";
            turn = generate(frontend, tools, joined({to("user"), {kMessageId}, bytes(example)}),
                            streamed);
            expect(turn.content == example && turn.calls.empty(),
                   "a call that the answer only shows: [" + turn.content + "]");
            // The message ended behind the call: the output limit after it takes nothing away.
            const std::vector<ninfer::TokenId> behind_fence = joined(
                {to("user"), {kMessageId}, bytes("```\nls\n" + atem_call("ping", "")), {kEomId}});
            for (const auto& rest :
                 {std::vector<ninfer::TokenId>{}, next_header(),
                  joined({next_header(), to("self"), {kMessageId}, bytes("x")})}) {
                turn = generate(frontend, tools, joined({behind_fence, rest}), streamed, true);
                expect(turn.content == "```\nls\n" && turn.calls.size() == 1,
                       "a call that ended its message before a cut: [" + turn.content + "]");
            }
            // A stop string inside a call right behind a closing fence is an argument's text.
            turn = generate(
                frontend, tools,
                joined({to("user"),
                        {kMessageId},
                        bytes("```\nls\n```" + atem_call("get_weather",
                                                         "<atem:parameter name=\"city\">a STOP b"
                                                         "</atem:parameter>\n"))}),
                streamed, false, {"STOP"});
            expect(turn.content == "```\nls\n```" && turn.calls.size() == 1 &&
                       turn.calls[0].arguments_json == R"({"city":"a STOP b"})",
                   "a stop string in a call behind a fence: [" + turn.content + "]");
            // Text that could begin a header until the turn ends.
            turn =
                generate(frontend, tools,
                         joined({to("user"), {kMessageId}, bytes("One."), {kEomId}, bytes(" to")}),
                         streamed);
            expect(turn.content == "One. to", "the turn's last word: " + turn.content);
            // A block without its closing tag ends with its message; an empty message after it is
            // a call of its own.
            const std::string block = atem_call("ping", "");
            turn = generate(frontend, tools,
                            joined({to("ping"),
                                    {kMessageId},
                                    bytes(block.substr(0, block.rfind("</atem:function_calls>"))),
                                    {kEomId},
                                    next_header(),
                                    empty("ping")}),
                            streamed);
            expect(turn.content.empty() && turn.calls.size() == 2 && turn.calls[0].name == "ping" &&
                       turn.calls[1].name == "ping",
                   "an empty message after an open block: [" + turn.content + "]");
        }
        auto session = frontend.make_output_session(
            tools, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        const auto cut = empty("ping");
        (void)session.preview_model(cut, static_cast<std::uint32_t>(cut.size()),
                                    ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        expect(session.take_tool_calls().empty(), "a message the output limit cut is no call");
        // A caller's stop token ends the output, not the message.
        ninfer::StopPolicy stop;
        stop.token_ids = {'\n'};
        auto stopped   = frontend.make_output_session(
            tools, stop, ninfer::OutputOptions{.tool_name_max_length = 64});
        (void)stopped.preview_model(joined({cut, bytes("\n")}), 256,
                                    ninfer::FinishReason::OutputLimit);
        (void)stopped.commit_preview();
        expect(stopped.take_tool_calls().empty(), "a caller's stop token ends no message");
        // A stop string inside a call is the call's text, also with the tags' slips; after the
        // call it stops the output.
        for (const std::string_view colon : {":", ""}) {
            const std::string atem = "atem" + std::string(colon);
            ninfer::StopPolicy strings;
            strings.strings.push_back({.text = "STOP"});
            auto calls = frontend.make_output_session(
                tools, strings, ninfer::OutputOptions{.tool_name_max_length = 64});
            std::string content;
            (void)calls.preview_model(
                joined({to("ping"),
                        {kMessageId},
                        bytes("<" + atem + "function_calls><" + atem + "invoke name=\"ping\"><" +
                              atem + "parameter name=\"note\">one STOP two</" + atem +
                              "parameter></" + atem + "invoke></" + atem + "function_calls>"),
                        {kEomId},
                        next_header(),
                        to("user"),
                        {kMessageId},
                        bytes("abc STOP def"),
                        {kEotId}}),
                1024, ninfer::FinishReason::OutputLimit);
            for (const auto& delta : calls.commit_preview()) { content += delta.text; }
            const auto read = calls.take_tool_calls();
            expect(read.size() == 1 && content == "abc " &&
                       Json::parse(read[0].arguments_json) == Json({{"note", "one STOP two"}}),
                   "a stop string in and after a call: [" + content + "]");
        }
    }
    {
        // A forced call: the prompt ends inside the invoke, the model writes its parameters.
        auto input                     = user_prompt("Weather in Paris?");
        input.options.enable_thinking  = false;
        input.options.forced_tool_name = "get_weather";
        input.options.tool_jsons.push_back(kTool);
        const auto forced = frontend.prepare(std::move(input));
        const auto ids    = forced.token_ids();
        const auto opener = joined({{kStartId}, bytes("assistant"), to("get_weather"), {kMessageId},
                                    bytes("<atem:function_calls>\n<atem:invoke "
                                          "name=\"get_weather\">\n")});
        expect(ids.size() > opener.size() &&
                   std::vector<ninfer::TokenId>(
                       ids.end() - static_cast<std::ptrdiff_t>(opener.size()), ids.end()) == opener,
               "forced call prompt ends with the opener");
        Turn turn = generate(frontend, forced,
                             bytes("<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                                   "</atem:invoke>\n</atem:function_calls>"),
                             false);
        expect(turn.content.empty() && turn.calls.size() == 1 &&
                   Json::parse(turn.calls[0].arguments_json) == Json({{"city", "Paris"}}),
               "forced call output: [" + turn.content + "]");
        // A turn that ends after the invoke, without the block's close, is still the call.
        turn = generate(frontend, forced,
                        bytes("<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>"),
                        true);
        expect(turn.content.empty() && turn.calls.size() == 1,
               "forced call without its block close: [" + turn.content + "]");
        // An unreadable forced call returns only the model's bytes.
        turn = generate(frontend, forced, bytes("oops</atem:function_calls>"), false);
        expect(turn.calls.empty() && turn.content == "oops</atem:function_calls>",
               "an unreadable forced call returns to content: " + turn.content);
    }
    {
        // A continued answer: the model's tokens are content.
        ninfer::PromptInput input = user_prompt("Hi");
        input.messages.push_back(
            {.role  = ninfer::ChatRole::Assistant,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "The answer"}}});
        input.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        const auto continued       = frontend.prepare(std::move(input));
        const Turn turn            = generate(frontend, continued, bytes(" is 4."), true);
        expect(turn.content == " is 4." && turn.reasoning.empty(),
               "continued answer: " + turn.content);
    }
    {
        // Structured output: the headers and any reasoning, the answer's header, then the JSON.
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
        const auto answer = joined({to("user"), {kMessageId}});
        const auto think  = joined({to("self"), {kMessageId}, bytes("a"), {kEomId}, next_header()});
        expect(grammar != nullptr && admits({}, ' ') && admits(think, ' ') &&
                   admits(joined({think, answer}), '{') && admits(answer, '{') &&
                   !admits(answer, 'x') && !admits(joined({answer, bytes("{}")}), 'x'),
               "structured output admits headers and reasoning, then the JSON");
    }
    // Whether `grammar` admits `next` after `prefix`; false when it rejects the prefix.
    const auto admits = [](const std::shared_ptr<ninfer::text::GrammarState>& grammar,
                           const std::vector<ninfer::TokenId>& prefix, ninfer::TokenId next) {
        auto state = grammar->fork();
        try {
            state->accept(prefix);
        } catch (const std::exception&) { return false; }
        std::vector<std::uint32_t> mask((kTokens + 31) / 32);
        state->fill_masks(mask, {});
        return (mask[next / 32] & (1U << (next % 32))) != 0;
    };
    const auto call_header = joined({to("get_weather"), {kMessageId}});
    const auto oslo        = joined(
        {call_header,
         bytes(atem_call("get_weather", "<atem:parameter name=\"city\">Oslo</atem:parameter>\n"))});
    const auto think = joined({to("self"), {kMessageId}, bytes("a"), {kEomId}, next_header()});
    {
        // Strict tools: a call block holds a declared tool's invoke with its parameters under the
        // schema; the messages around blocks are free.
        auto strict = user_prompt("Weather?");
        strict.options.tool_jsons.push_back(kStrictTool);
        const auto strict_prompt = frontend.prepare(std::move(strict));
        const auto grammar = frontend.make_output_session(strict_prompt, {}, {}, {}, {}).grammar_state();
        const auto invoke  = joined({call_header, bytes("<atem:function_calls>\n<atem:invoke name=\"")});
        const auto parameter = joined(
            {call_header,
             bytes("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter "
                   "name=\"")});
        const auto no_city =
            joined({call_header, bytes("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<")});
        expect(grammar != nullptr && admits(grammar, {}, ' ') && admits(grammar, think, ' ') &&
                   admits(grammar, invoke, 'g') && !admits(grammar, invoke, 'x') &&
                   admits(grammar, parameter, 'c') && !admits(grammar, parameter, 'd') &&
                   admits(grammar, no_city, 'a') && !admits(grammar, no_city, '/') &&
                   admits(grammar, joined({think, oslo}), kEotId) &&
                   admits(grammar, joined({think, to("user"), {kMessageId}, bytes("Hi")}), kEotId),
               "strict tools constrain call blocks only");
        // A tag quoted in the reasoning or in the answer is text: the message can end behind it.
        const auto quoted = bytes("Calls open with `<atem:function_calls>");
        expect(admits(grammar, joined({to("self"), {kMessageId}, quoted}), '`') &&
                   admits(grammar, joined({to("self"), {kMessageId}, quoted}), kEomId) &&
                   admits(grammar, joined({think, to("user"), {kMessageId}, quoted}), '`') &&
                   admits(grammar, joined({think, to("user"), {kMessageId}, quoted}), kEotId),
               "a quoted tag does not start a call");
        // Whatever a message's recipient, a block that opens it is a call.
        expect(!admits(grammar,
                       joined({to("search"),
                               {kMessageId},
                               bytes("<atem:function_calls>\n<atem:invoke name=\"")}),
                       'x'),
               "a block that opens a message is constrained");
        const Turn turn = generate(frontend, strict_prompt, joined({think, oslo}), false);
        expect(turn.calls.size() == 1 && turn.calls[0].name == "get_weather" &&
                   Json::parse(turn.calls[0].arguments_json) == Json{{"city", "Oslo"}},
               "a strict call is decoded");
        // A forced strict call starts in its invoke.
        auto forced = user_prompt("Weather?");
        forced.options.enable_thinking  = false;
        forced.options.tool_jsons.push_back(kStrictTool);
        forced.options.forced_tool_name = "get_weather";
        const auto forced_prompt        = frontend.prepare(std::move(forced));
        const auto forced_grammar =
            frontend.make_output_session(forced_prompt, {}, {}, {}, {}).grammar_state();
        const auto forced_city = bytes("<atem:parameter name=\"city\">Oslo</atem:parameter>\n");
        expect(forced_grammar != nullptr && admits(forced_grammar, {}, '<') &&
                   !admits(forced_grammar, {}, 'x') &&
                   !admits(forced_grammar, bytes("<"), '/') &&
                   admits(forced_grammar,
                          joined({forced_city, bytes("</atem:invoke>\n</atem:function_calls>")}),
                          kEotId),
               "a forced strict call starts in its invoke");
    }
    {
        // Structured output beside tools: the messages and calls before the answer's header, then
        // the JSON; or a turn of calls without it.
        auto tools = user_prompt("Weather?");
        tools.options.tool_jsons.push_back(kTool);
        const auto tools_prompt = frontend.prepare(std::move(tools));
        const auto grammar =
            frontend
                .make_output_session(
                    tools_prompt, {}, {}, {},
                    ninfer::StructuredOutputOptions{.kind = ninfer::StructuredOutputKind::JsonObject})
                .grammar_state();
        const auto answer = joined({to("user"), {kMessageId}});
        expect(grammar != nullptr && admits(grammar, answer, '{') && !admits(grammar, answer, 'x') &&
                   admits(grammar, joined({think, answer}), '{') &&
                   admits(grammar, joined({think, oslo, {kEomId}, next_header(), answer}), '{') &&
                   admits(grammar, joined({think, oslo}), kEotId) &&
                   !admits(grammar, joined({to("self"), {kMessageId}, bytes("a"), {kEomId}}), kEotId) &&
                   !admits(grammar, joined({call_header, bytes("<atem:function_calls>\n<atem:invoke name=\"")}), 'x'),
               "structured output beside tools admits calls, then the JSON answer");
    }
}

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

// Post-thinking sampling switches when Muse closes its first reasoning message, or when it begins
// an answer without one; the headers before either are not a close.
void test_reasoning_closed() {
    const auto frontend = muse_frontend();
    const auto prompt   = frontend.prepare(user_prompt("Hi"));
    const auto session  = [&] {
        return frontend.make_output_session(prompt, {},
                                            ninfer::OutputOptions{.tool_name_max_length = 64});
    };
    {
        auto thinking            = session();
        const std::string closed = closed_after(
            thinking, joined({to("self"), {kMessageId}, bytes("ab"), {kEomId}, {kStartId}}));
        expect(closed == "000000011", "a reasoning message closes at its <|eom|>: " + closed);
    }
    {
        auto direct              = session();
        const std::string closed = closed_after(direct, joined({to("user"), {kMessageId}, bytes("Hi")}));
        expect(closed == "0000011", "an answer without reasoning closes at its first byte: " + closed);
    }
}

std::shared_ptr<const fi::ToolCallOutputContract> weather_contract(std::string_view forced = {}) {
    const std::vector<std::string> tools = {kTool};
    return fi::build_tool_call_output_contract(tools, true, forced);
}

// `ended`: the model ended the turn, not the output limit.
fi::MuseToolCallDecoder::Terminal run(const std::string& text, std::string& streamed,
                                      std::string_view forced = {}, bool ended = true,
                                      std::string_view recipient = {}) {
    fi::MuseToolCallDecoder decoder(weather_contract(forced));
    if (!recipient.empty()) { decoder.set_recipient(recipient); }
    for (const char byte : text) { streamed += decoder.feed(std::string(1, byte)); }
    auto terminal = decoder.finish(ended);
    streamed += terminal.content;
    return terminal;
}

void test_tool_calls() {
    const std::string city = "<atem:parameter name=\"city\">Oslo</atem:parameter>\n";
    {
        std::string streamed;
        const auto terminal = run("Checking. " + atem_call("get_weather", city) + " Done.", streamed);
        expect(streamed == "Checking.  Done.", "text around a call: " + streamed);
        expect(terminal.tool_calls.size() == 1 && terminal.diagnostics.structured_call_count == 1 &&
                   terminal.tool_calls[0].name == "get_weather" &&
                   terminal.tool_calls[0].arguments_json == R"({"city":"Oslo"})",
               "one call");
    }
    {
        // Two invokes in one block, a value with markup characters and spaces kept as written, a
        // name with escaped quotes and ampersands.
        std::string streamed;
        const auto terminal =
            run(atem_call("get_weather",
                          "<atem:parameter name=\"city\"> a < b & \"c\" </atem:parameter>\n") +
                    "\n" +
                    atem_call("a&amp;b&quot;c", "<atem:parameter name=\"x\">[1, 2]</atem:parameter>\n"),
                streamed);
        expect(streamed == "\n" && terminal.tool_calls.size() == 2 &&
                   Json::parse(terminal.tool_calls[0].arguments_json) ==
                       Json({{"city", " a < b & \"c\" "}}) &&
                   terminal.tool_calls[1].name == "a&b\"c",
               "values and names: " + streamed);
    }
    {
        // Tags without the colon of their names, as low-bit checkpoints write them now and then:
        // one close, every tag, and the close of the first of two values. A value may hold the
        // slip's bytes.
        const auto without_colons = [](std::string text) {
            for (std::size_t at = 0; (at = text.find("atem:", at)) != std::string::npos;) {
                text.erase(at + 4, 1);
            }
            return text;
        };
        const std::string slip = "<atem:parameter name=\"city\">Oslo</atemparameter>\n";
        const std::string days = "<atem:parameter name=\"days\">3</atem:parameter>\n";
        for (const std::string& text : {atem_call("get_weather", slip + days),
                                        without_colons(atem_call("get_weather", city + days)),
                                        atem_call("get_weather", days + slip)}) {
            std::string streamed;
            const auto terminal = run("a" + text + "b", streamed);
            expect(streamed == "ab" && terminal.tool_calls.size() == 1 &&
                       Json::parse(terminal.tool_calls[0].arguments_json) ==
                           Json({{"city", "Oslo"}, {"days", 3}}),
                   "tags without colons: " + streamed);
        }
        std::string streamed;
        const auto terminal =
            run(atem_call("get_weather",
                          "<atem:parameter name=\"city\">a </atemparameter> b</atem:parameter>\n"),
                streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                   Json::parse(terminal.tool_calls[0].arguments_json) ==
                       Json({{"city", "a </atemparameter> b"}}),
               "a value with the slip's bytes: " + streamed);
        streamed.clear();
        const std::string broken = "<atemfunction_calls>text</atemfunction_calls>";
        expect(run(broken, streamed).tool_calls.empty() && streamed == broken,
               "an unreadable block returns to content with its own tags: " + streamed);
    }
    {
        // A namespaced name is the declared tool, its values read by that tool's types.
        std::string streamed;
        const auto terminal = run(
            atem_call("get_weather.get_weather",
                      city + "<atem:parameter name=\"days\">3</atem:parameter>\n"),
            streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                   terminal.tool_calls[0].name == "get_weather" &&
                   Json::parse(terminal.tool_calls[0].arguments_json) ==
                       Json({{"city", "Oslo"}, {"days", 3}}),
               "a namespaced tool name");
    }
    {
        // A broken invoke opener that repeats a proper invoke opener after its head: the proper
        // one names the call.
        std::string streamed;
        const std::string nested =
            "<atem:function_calls>\n<atem:invoke name<atem:invoke name=\"get_weather\">\n" +
            city + "</atem:invoke>\n</atem:function_calls>";
        const auto terminal = run(nested, streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                   terminal.tool_calls[0].name == "get_weather" &&
                   Json::parse(terminal.tool_calls[0].arguments_json) == Json({{"city", "Oslo"}}) &&
                   terminal.diagnostics.recovered,
               "broken invoke head before a proper invoke: " + streamed);
    }
    {
        // A broken invoke opener that lost its name: the call message's recipient names the tool.
        std::string streamed;
        const std::string unnamed =
            "<atem:function_calls>\n<atem:invoke name<atem:parameter name=\"city\">Oslo"
            "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        const auto terminal = run(unnamed, streamed, {}, true, "get_weather");
        expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                   terminal.tool_calls[0].name == "get_weather" &&
                   Json::parse(terminal.tool_calls[0].arguments_json) == Json({{"city", "Oslo"}}) &&
                   terminal.diagnostics.recovered,
               "unnamed invoke takes the recipient: " + streamed);
        // Without a recipient the written parameters identify the one declared tool.
        streamed.clear();
        const auto inferred = run(unnamed, streamed);
        expect(streamed.empty() && inferred.tool_calls.size() == 1 &&
                   inferred.tool_calls[0].name == "get_weather" &&
                   Json::parse(inferred.tool_calls[0].arguments_json) == Json({{"city", "Oslo"}}),
               "unnamed invoke inferred from parameters: " + streamed);
        // The block opener that lost its `<`, with text before it.
        streamed.clear();
        const auto no_lt = run(
            "Checking. atem:function_calls>\n"
            "<atem:invoke name<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>",
            streamed, {}, true, "get_weather");
        expect(streamed == "Checking. " && no_lt.tool_calls.size() == 1 &&
                   no_lt.tool_calls[0].name == "get_weather" &&
                   Json::parse(no_lt.tool_calls[0].arguments_json) == Json({{"city", "Oslo"}}),
               "no-`<` block opener with unnamed invoke: " + streamed);
    }
    for (const std::string body :
         {std::string("<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo"),
          std::string("<atem:invoke name=\"get_weather\">\n</atem:parameter>"),
          std::string("<atem:invoke>\n</atem:invoke>"), std::string("text"), std::string()}) {
        // An unreadable block returns to content as it was written.
        std::string streamed;
        const std::string text = "a<atem:function_calls>" + body + "</atem:function_calls>b";
        const auto terminal    = run(text, streamed);
        expect(terminal.tool_calls.empty() && streamed == text &&
                   terminal.diagnostics.fallback_reason ==
                       ninfer::ToolCallParseFallbackReason::MalformedStructure,
               "unreadable block returns to content: " + streamed);
    }
    {
        // An unterminated block that holds a whole invoke is a call; one that the output limit cut
        // before the invoke's close is content.
        std::string streamed;
        auto terminal = run("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n" + city +
                                "</atem:invoke>\n",
                            streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 1,
               "unterminated block with a whole invoke: " + streamed);
        streamed.clear();
        const std::string cut = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n" + city;
        terminal              = run(cut, streamed, {}, false);
        expect(terminal.tool_calls.empty() && streamed == cut,
               "unterminated block without its invoke close: " + streamed);
    }
    {
        // A forced call starts in its invoke; another function's name is not that call.
        std::string streamed;
        auto terminal = run(city + "</atem:invoke>\n</atem:function_calls>", streamed, "get_weather");
        expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                   terminal.tool_calls[0].name == "get_weather",
               "forced call: " + streamed);
        streamed.clear();
        terminal = run("</atem:invoke>\n<atem:invoke name=\"other\">\n</atem:invoke>\n"
                       "</atem:function_calls>",
                       streamed, "get_weather");
        expect(terminal.tool_calls.size() == 2 && terminal.tool_calls[1].name == "other",
               "a forced call's later invokes may name other functions");
    }
    {
        // A header's recipient.
        expect(fi::muse_recipient("assistant to=self") == "self" &&
                   fi::muse_recipient("assistant to=functions.get_weather") ==
                       "functions.get_weather" &&
                   fi::muse_recipient("assistant") == "" &&
                   fi::muse_block_for("self") == fi::MuseBlock::Reasoning &&
                   fi::muse_block_for("commentary") == fi::MuseBlock::Content &&
                   fi::muse_block_for("") == fi::MuseBlock::Content &&
                   fi::muse_block_for("get_weather") == fi::MuseBlock::Call,
               "recipients");
        for (const std::string_view header : {"", " ", "ass", "assistant", "assistant to",
                                              " to=", " to=get_weather", " to=user\n"}) {
            expect(fi::muse_header_begins(header), "a header begins: " + std::string(header));
        }
        for (const std::string_view text : {"x", "assistants", " too", " to=user Hi"}) {
            expect(!fi::muse_header_begins(text), "no header: " + std::string(text));
        }
    }
}

void test_thinking_control() {
    const auto frontend = muse_frontend();
    const auto prompt   = frontend.prepare(user_prompt("Hi"));
    // A reached budget closes the reasoning with the guidance, <|eom|> and the next header, and
    // bans the `=self` recipient for the rest of the response.
    auto session = frontend.make_output_session(prompt, {},
                                                ninfer::OutputOptions{.tool_name_max_length = 64},
                                                ninfer::ThinkingControlOptions{.budget = 4});
    const auto decision = session.preview_model(joined({to("self"), {kMessageId}, bytes("abcdef")}),
                                                256, ninfer::FinishReason::OutputLimit);
    (void)session.commit_preview();
    expect(!decision.finished() &&
               decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl &&
               session.thinking_stats().model_thinking_tokens == 4,
           "Muse thinking budget requests ApplyTargetControl at its fourth thinking token");
    const auto pending = session.pending_control_tokens();
    const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
    const auto tail = joined({{kEomId}, next_header()});
    expect(control.size() > tail.size() &&
               std::vector<ninfer::TokenId>(control.end() - static_cast<std::ptrdiff_t>(tail.size()),
                                            control.end()) == tail,
           "Muse thinking control ends with <|eom|><|start|>assistant");
    if (control.size() <= tail.size()) { return; }
    (void)session.preview_control(control, 250);
    (void)session.commit_preview();
    const auto stats = session.thinking_stats();
    expect(session.reasoning_closed() && stats.applied && stats.model_thinking_tokens == 4 &&
               stats.injected_tokens == control.size() &&
               session.banned_token() == std::optional<ninfer::TokenId>(kSelfId),
           "Muse control closes the reasoning and bans the =self recipient");
    (void)session.preview_model(joined({to("user"), {kMessageId}, bytes("OK"), {kEotId}}), 200,
                                ninfer::FinishReason::OutputLimit);
    std::string content;
    for (const auto& delta : session.commit_preview()) {
        if (delta.channel == ninfer::OutputChannel::Content) { content += delta.text; }
    }
    expect(content == "OK", "the answer after the control: " + content);
}

} // namespace

int main() {
    try {
        test_chat_template();
        test_prompt_and_output();
        test_reasoning_closed();
        test_tool_calls();
        test_thinking_control();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
