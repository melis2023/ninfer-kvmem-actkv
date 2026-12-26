// Flint in the shared frontend.
//
// Pre-tokenizer: the word ends of Flint's three splits (digits in groups of up to three, CJK runs,
// o200k's words) against Hugging Face tokenizers' own pre-tokenization of the same texts
// (tests/fixtures/flint/pretokenizer_cases.json, generated from the release's tokenizer.json). A
// byte vocabulary without merges makes a token of every byte, so the stable frontier of a boundary
// at every byte is the last word end at or before it. A long run that continues a kept one reuses
// its words only where the next code point decides them: the same text encodes alike with and
// without the kept run.
//
// Chat template: the release's template (tests/fixtures/flint/chat_template.jinja, Apache-2.0,
// RecursiveSI/flint) renders the turns as Hugging Face renders them, each turn ending where the
// next role marker begins; disabled thinking closes an empty reasoning block after the assistant
// marker, and a forced call opens `<tool_call>NAME` after it.
//
// Tool calls: FlintToolCallDecoder pulls GLM-4.7 calls out of streamed content (markers split at
// every byte), types their text values by the declared parameters, returns an unreadable or
// unterminated call to content, and starts a forced call inside its opener.
//
// Thinking control: a thinking budget counts the tokens of the <think> block the model opens, stops
// a round at the budget's last token (inside a round that opens the block too), closes the block
// with the guidance and </think>, and bans <think> for the rest of the response.

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/flint_output.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/registry.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifndef NINFER_SOURCE_DIR
#error "NINFER_SOURCE_DIR is required"
#endif

namespace {

namespace fi = ninfer::models::qwen3_5::frontend;
using Json   = nlohmann::json;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::string read_fixture(const std::string& name) {
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/flint/" + name,
                       std::ios::binary);
    if (!file) { throw std::runtime_error("missing fixture " + name); }
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}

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

// Flint's pre-tokenizer: its three splits, then ByteLevel.
Json flint_pre_tokenizer() {
    const Json split = [] {
        Json splits = Json::array();
        for (const char* pattern :
             {"\\p{N}{1,3}", "[一-龥぀-ゟ゠-ヿ]+",
              "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
              "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}"
              "\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\\p{P}\\p{S}]+"
              "[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}) {
            splits.push_back({{"type", "Split"},
                              {"pattern", {{"Regex", pattern}}},
                              {"behavior", "Isolated"},
                              {"invert", false}});
        }
        splits.push_back({{"type", "ByteLevel"},
                          {"add_prefix_space", false},
                          {"trim_offsets", true},
                          {"use_regex", false}});
        return splits;
    }();
    return {{"type", "Sequence"}, {"pretokenizers", split}};
}

// A byte vocabulary without merges behind Flint's pipeline: no normalizer and its pre-tokenizer.
fi::Tokenizer byte_tokenizer() {
    Json vocab = Json::object();
    for (int byte = 0; byte < 256; ++byte) {
        vocab[byte_level_symbol(static_cast<std::uint8_t>(byte))] = byte;
    }
    const std::string tokenizer_json =
        Json{{"normalizer", nullptr},
             {"pre_tokenizer", flint_pre_tokenizer()},
             {"decoder", {{"type", "ByteLevel"}}},
             {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
             {"added_tokens", Json::array()}}
            .dump();
    const std::string config = Json{{"added_tokens_decoder", Json::object()}}.dump();
    return fi::Tokenizer({.tokenizer_json         = tokenizer_json,
                          .tokenizer_config_json  = config,
                          .generation_config_json = R"({"eos_token_id":0})"});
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
    const fi::Tokenizer tokenizer = byte_tokenizer();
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
    // Encoding keeps every byte: no normalization runs (a decomposed accent stays decomposed).
    const std::string decomposed = "e\xcc\x81";
    expect(tokenizer.encode(decomposed).size() == decomposed.size(), "no NFC before Flint's BPE");
}

void test_run_reuse() {
    // A kept run ends its words where a lower-case letter later on would join a capital run to the
    // word before it; a run that shares it up to that letter must not reuse that word end.
    std::string prefix;
    while (prefix.size() < 6000) { prefix += "word, more text; "; }
    prefix += "\xe0\xb9\x84\xe0\xb8\x97\xe0\xb8\xa2" "ABCDEFGHIJ"; // Thai, then capitals
    const std::string first  = prefix + " tail, end.";
    const std::string second = prefix + "k tail, end.";
    const fi::Tokenizer warm = byte_tokenizer();
    (void)word_ends(warm, first);
    const fi::Tokenizer cold = byte_tokenizer();
    expect(word_ends(warm, second) == word_ends(cold, second),
           "a kept run's word end before a capital was reused");
    // Its punctuation-led word ends are reused, and agree with a fresh encoding.
    const std::string third = prefix.substr(0, 3000) + "different continuation, here.";
    expect(word_ends(warm, third) == word_ends(cold, third), "reused punctuation word ends");
}

void test_chat_template() {
    const auto compiled = fi::CompiledChatTemplate::resolve(
        read_fixture("chat_template.jinja"), "flint",
        Json{{"bos_token", "<|begin_of_text|>"}, {"eos_token", "<|end_of_text|>"}});
    std::vector<fi::ChatMessage> messages(4);
    messages[0].role = ninfer::ChatRole::System;
    messages[0].parts.push_back(fi::ChatPart::text_part("Be brief."));
    messages[1].role = ninfer::ChatRole::User;
    messages[1].parts.push_back(fi::ChatPart::text_part("Weather in Paris?"));
    messages[2].role              = ninfer::ChatRole::Assistant;
    messages[2].reasoning_content = "Call the tool.";
    messages[2].tool_calls.push_back(
        {.id = "c1", .name = "get_weather", .arguments_json = R"({"city":"Paris","days":3})"});
    messages[3].role = ninfer::ChatRole::Tool;
    messages[3].parts.push_back(fi::ChatPart::text_part("sunny"));
    fi::ChatRenderOptions options;
    options.tool_call_syntax = fi::ToolCallSyntax::Flint; // the frontend's choice for Flint
    options.tool_jsons       = {
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})"};
    const fi::RenderedChat rendered = compiled.render(messages, options);
    const std::string tools =
        "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user "
        "query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>{\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"city\": {\"type\": \"string\"}}}}</tools>\n\nFor each function "
        "call, output the function name and "
        "arguments within the following XML format:\n<tool_call>{function-name}<arg_key>"
        "{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n";
    const std::string expected =
        "<|system|>Be brief." + tools + "<|user|>Weather in Paris?<|assistant|><think>Call the "
        "tool.</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
        "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call><|observation|>"
        "<tool_response>sunny</tool_response><|assistant|>";
    expect(rendered.text == expected, "rendered chat:\n" + rendered.text);
    expect(!rendered.starts_in_reasoning, "a Flint prompt does not open reasoning");
    // Each turn ends where the next role marker begins.
    const auto at = [&](std::string_view marker, std::size_t from = 0) {
        return std::optional<std::size_t>(rendered.text.find(marker, from));
    };
    expect(rendered.message_boundaries.size() == 5, "message boundary count");
    if (rendered.message_boundaries.size() == 5) {
        expect(rendered.message_boundaries[1] == at("<|system|>", 1), "system message boundary");
        expect(rendered.message_boundaries[2] == at("<|assistant|>"), "user message boundary");
        expect(rendered.message_boundaries[3] == at("<|observation|>"),
               "assistant message boundary");
    }
    // Disabled thinking: an empty reasoning block after the assistant marker, by enable_thinking or
    // by reasoning effort none; the boundaries stay where they were.
    options.enable_thinking            = false;
    const fi::RenderedChat no_thinking = compiled.render(messages, options);
    expect(no_thinking.text == expected + "<think></think>", "thinking off: " + no_thinking.text);
    expect(no_thinking.message_boundaries == rendered.message_boundaries,
           "thinking off keeps the message boundaries");
    options.enable_thinking  = std::nullopt;
    options.reasoning_effort = ninfer::ReasoningEffort::None;
    expect(compiled.render(messages, options).text == no_thinking.text, "reasoning effort none");
    options.reasoning_effort = std::nullopt;
    // A forced call (thinking off) opens after the empty block, in Flint's syntax.
    options.enable_thinking       = false;
    options.forced_tool_name      = "get_weather";
    const fi::RenderedChat forced = compiled.render(messages, options);
    expect(forced.text == expected + "<think></think><tool_call>get_weather",
           "forced call opener: " + forced.text);
    // A function that requires a parameter: its first argument opens too, which ends the name.
    options.tool_jsons = {
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"};
    const std::string required = compiled.render(messages, options).text;
    expect(required.ends_with("<think></think><tool_call>get_weather<arg_key>"),
           "forced call opener with a required parameter: " + required);
}

std::shared_ptr<const fi::ToolCallOutputContract> weather_contract(std::string_view forced = {}) {
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"code":{"type":"string"},"options":{"type":"object"}}}}})"};
    return fi::build_tool_call_output_contract(tools, true, forced);
}

fi::FlintToolCallDecoder::Terminal run(const std::string& text, std::string& streamed,
                                       std::string_view forced = {}, bool ended_by_model = true) {
    fi::FlintToolCallDecoder decoder(weather_contract(forced));
    for (const char byte : text) { streamed += decoder.feed(std::string(1, byte)); }
    auto terminal = decoder.finish(ended_by_model);
    streamed += terminal.content;
    return terminal;
}

void test_tool_calls() {
    {
        std::string streamed;
        const auto terminal =
            run("Checking. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris"
                "</arg_value><arg_key>days</arg_key><arg_value>3</arg_value><arg_key>code"
                "</arg_key><arg_value>007</arg_value><arg_key>options</arg_key><arg_value>"
                "{\"units\": \"metric\"}</arg_value></tool_call> Done.",
                streamed);
        expect(streamed == "Checking.  Done.", "text around a call: " + streamed);
        expect(terminal.tool_calls.size() == 1, "one call");
        if (terminal.tool_calls.size() == 1) {
            expect(terminal.tool_calls[0].name == "get_weather", "call name");
            expect(Json::parse(terminal.tool_calls[0].arguments_json) ==
                       Json({{"city", "Paris"},
                             {"days", 3},
                             {"code", "007"},
                             {"options", {{"units", "metric"}}}}),
                   "typed arguments: " + terminal.tool_calls[0].arguments_json);
        }
        expect(terminal.diagnostics.structured_call_count == 1, "call count");
    }
    {
        // Two calls, a call without arguments, whitespace between the name and its arguments.
        std::string streamed;
        const auto terminal =
            run("<tool_call>get_weather\n<arg_key>city</arg_key><arg_value>Oslo</arg_value>"
                "</tool_call><tool_call>get_weather</tool_call>",
                streamed);
        expect(streamed.empty(), "nothing but calls");
        expect(terminal.tool_calls.size() == 2, "two calls");
        if (terminal.tool_calls.size() == 2) {
            expect(Json::parse(terminal.tool_calls[0].arguments_json) ==
                       Json({{"city", "Oslo"}}),
                   "first call arguments");
            expect(terminal.tool_calls[1].arguments_json == "{}", "a call without arguments");
        }
    }
    {
        // An unreadable call returns to content as it was written.
        std::string streamed;
        const std::string broken = "<tool_call>get_weather<arg_key>city</arg_key>Paris</tool_call>";
        const auto terminal      = run("a " + broken + " b", streamed);
        expect(terminal.tool_calls.empty(), "no call from broken markup");
        expect(streamed == "a " + broken + " b", "broken call returns to content: " + streamed);
        expect(terminal.diagnostics.fallback_reason ==
                   ninfer::ToolCallParseFallbackReason::MalformedStructure,
               "broken call diagnostics");
    }
    {
        // An unterminated call that reads completely is a call; one that does not is content.
        std::string streamed;
        auto terminal = run("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome"
                            "</arg_value>",
                            streamed);
        expect(terminal.tool_calls.size() == 1 && streamed.empty(), "complete unterminated call");
        streamed.clear();
        terminal = run("<tool_call>get_weather<arg_key>city</arg_key><arg_val", streamed);
        expect(terminal.tool_calls.empty() &&
                   streamed == "<tool_call>get_weather<arg_key>city</arg_key><arg_val",
               "incomplete call returns to content");
        // The model may end its turn after a name alone; a cut turn may have cut the name.
        for (const bool ended : {true, false}) {
            streamed.clear();
            terminal = run("<tool_call>get_weather", streamed, {}, ended);
            expect(terminal.tool_calls.size() == (ended ? 1U : 0U) &&
                       streamed == (ended ? "" : "<tool_call>get_weather"),
                   "a call that ends with its name: " + streamed);
        }
    }
    {
        // A forced call: the prompt holds `<tool_call>get_weather`; the model writes the rest.
        std::string streamed;
        auto terminal = run("<arg_key>city</arg_key><arg_value>Lima</arg_value>", streamed,
                            "get_weather");
        expect(terminal.tool_calls.size() == 1 && streamed.empty(), "forced call");
        expect(terminal.diagnostics.forced_call_closed, "forced call closed by the decoder");
        streamed.clear();
        terminal = run("<arg_key>city", streamed, "get_weather");
        expect(terminal.tool_calls.empty() && streamed == "<arg_key>city",
               "a failed forced call returns only the model's bytes: " + streamed);
        // The model must not continue the forced name into another function's.
        streamed.clear();
        terminal = run("_now<arg_key>city</arg_key><arg_value>Lima</arg_value></tool_call>",
                       streamed, "get_weather");
        expect(terminal.tool_calls.empty() &&
                   streamed == "_now<arg_key>city</arg_key><arg_value>Lima</arg_value></tool_call>",
               "a continued name is no forced call: " + streamed);
    }
    {
        // The prompt of a function that requires a parameter ends in `<arg_key>`.
        const std::vector<std::string> tools = {
            R"({"type":"function","function":{"name":"find","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}})"};
        fi::FlintToolCallDecoder decoder(fi::build_tool_call_output_contract(tools, true, "find"));
        const std::string text     = "text</arg_key><arg_value>a</arg_value></tool_call>"
                                     "<tool_call>other</tool_call>";
        const std::string streamed = decoder.feed(text);
        const auto terminal        = decoder.finish(true);
        expect(streamed.empty() && terminal.content.empty() && terminal.tool_calls.size() == 2 &&
                   terminal.tool_calls[0].name == "find" &&
                   Json::parse(terminal.tool_calls[0].arguments_json) == Json({{"text", "a"}}) &&
                   terminal.tool_calls[1].name == "other",
               "a forced call from its first argument's key: " + streamed + terminal.content);
    }
}

// Flint's role, reasoning and call-opening markers as special tokens after the 256 bytes.
constexpr std::array<std::string_view, 10> kMarkers = {
    "<|begin_of_text|>", "<|end_of_text|>", "<|system|>",    "<|user|>",   "<|assistant|>",
    "<|observation|>",   "<think>",         "</think>",      "<|developer|>", "<tool_call>"};
constexpr int kEosId = 257, kThinkOpenId = 262, kThinkCloseId = 263, kCallOpenId = 265;

ninfer::models::qwen3_5::Frontend flint_frontend() {
    static const std::string chat = read_fixture("chat_template.jinja");
    static const auto files = [] {
        Json vocab = Json::object();
        for (int byte = 0; byte < 256; ++byte) {
            vocab[byte_level_symbol(static_cast<std::uint8_t>(byte))] = byte;
        }
        Json added   = Json::array();
        Json decoder = Json::object();
        int id       = 256;
        for (const std::string_view marker : kMarkers) {
            const Json entry = {{"content", std::string(marker)}, {"single_word", false},
                                {"lstrip", false},                {"rstrip", false},
                                {"normalized", false},            {"special", true}};
            Json token  = entry;
            token["id"] = id;
            added.push_back(token);
            decoder[std::to_string(id)] = entry;
            ++id;
        }
        const Json tokenizer =
            Json{{"normalizer", nullptr},
                 {"pre_tokenizer", flint_pre_tokenizer()},
                 {"decoder", {{"type", "ByteLevel"}}},
                 {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                 {"added_tokens", added}};
        const Json config = {{"added_tokens_decoder", decoder},
                             {"bos_token", "<|begin_of_text|>"},
                             {"eos_token", "<|end_of_text|>"}};
        return std::array<std::string, 3>{tokenizer.dump(), config.dump(),
                                          Json{{"eos_token_id", kEosId}}.dump()};
    }();
    ninfer::models::qwen3_5::FrontendResources resources{.tokenizer_json         = files[0],
                                                         .tokenizer_config_json  = files[1],
                                                         .chat_template_jinja    = chat,
                                                         .generation_config_json = files[2]};
    resources.tokenizer = std::make_shared<const fi::Tokenizer>(
        fi::TokenizerResources{files[0], files[1], files[2]});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture   = ninfer::models::Architecture::Flint;
    options.vision_enabled = false;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return ninfer::models::qwen3_5::make_frontend(resources, options);
}

std::vector<ninfer::TokenId> tokens_of(std::initializer_list<ninfer::TokenId> markers,
                                       std::string_view text = {}) {
    std::vector<ninfer::TokenId> out(markers);
    for (const char byte : text) { out.push_back(static_cast<unsigned char>(byte)); }
    return out;
}

void test_thinking_control() {
    const auto frontend = flint_frontend();
    ninfer::PromptInput input;
    input.messages.push_back(
        {.role  = ninfer::ChatRole::User,
         .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Hi"}}});
    input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    const auto prompt = frontend.prepare(std::move(input));
    expect(frontend.thinking_control_token_count() > 1, "Flint has an early-close control span");
    {
        // Raw output does not follow the reasoning that the model opens itself.
        const auto raw = [&](const ninfer::ThinkingControlOptions& thinking) {
            try {
                (void)frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.raw = true},
                                                   thinking);
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        expect(raw({.budget = 4}) && raw({.loop = ninfer::ReasoningLoopAction::Stop}) && !raw({}),
               "raw output takes no thinking budget and no loop guard");
    }
    {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64},
            ninfer::ThinkingControlOptions{.budget = 4});
        const auto open     = tokens_of({kThinkOpenId}, "abcdef");
        const auto decision = session.preview_model(open, 256, ninfer::FinishReason::OutputLimit);
        std::string reasoning, content;
        const auto take = [&](const auto& deltas) {
            for (const ninfer::OutputDelta& delta : deltas) {
                (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) +=
                    delta.text;
            }
        };
        take(session.commit_preview());
        expect(decision.accepted_tokens == 5 && !decision.finished() &&
                   decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
               "the budget stops the round at its fourth thinking token");
        const auto pending = session.pending_control_tokens();
        expect(!pending.empty() && pending.back() == kThinkCloseId,
               "the control span ends with </think>");
        expect(session.model_token_budget_remaining(250) == 0,
               "a pending control licenses no model token");
        if (!pending.empty()) {
            const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
            (void)session.preview_control(control, 251);
            take(session.commit_preview());
            const auto stats = session.thinking_stats();
            expect(stats.applied && stats.model_thinking_tokens == 4 &&
                       stats.injected_tokens == control.size() &&
                       session.banned_token() == std::optional<ninfer::TokenId>(kThinkOpenId),
                   "the control closes the block, counts only the model's tokens and bans <think>");
            const auto answer = tokens_of({}, "OK");
            (void)session.preview_model(answer, 200, ninfer::FinishReason::OutputLimit);
            take(session.commit_preview());
            const ninfer::TokenId eos = kEosId;
            (void)session.preview_model(std::span(&eos, 1), 198, ninfer::FinishReason::OutputLimit);
            take(session.commit_preview());
            expect(reasoning.starts_with("abcd") &&
                       reasoning.find("Considering the limited time") != std::string::npos &&
                       reasoning.find("</think>") == std::string::npos && content == "OK",
                   "reasoning '" + reasoning + "', content '" + content + "'");
        }
    }
    {
        // A round that opens the block, runs past the budget and closes it stops at the budget.
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64},
            ninfer::ThinkingControlOptions{.budget = 2});
        const auto span     = tokens_of({}, "Hm");
        auto rest           = tokens_of({kThinkOpenId}, "abcd");
        rest.push_back(kThinkCloseId);
        std::vector<ninfer::TokenId> round(span);
        round.insert(round.end(), rest.begin(), rest.end());
        const auto decision = session.preview_model(round, 256, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        expect(decision.accepted_tokens == 5 &&
                   decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl &&
                   session.thinking_stats().model_thinking_tokens == 2,
               "the budget holds inside a round that opens the block");
    }
    {
        // Without a budget the model's own close ends the reasoning and nothing is banned.
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        auto round = tokens_of({kThinkOpenId}, "abc");
        round.push_back(kThinkCloseId);
        const auto decision = session.preview_model(round, 256, ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        expect(decision.continuation == ninfer::runtime::ContinuationAction::Decode &&
                   !session.banned_token() && session.thinking_stats().model_thinking_tokens == 3,
               "an unbudgeted block counts its tokens and bans nothing");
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

// Flint opens <think> itself while thinking is on, and post-thinking sampling switches at its
// </think>, or at the first answer byte when it answers without reasoning (a line break is not
// one).
void test_reasoning_closed() {
    const auto frontend = flint_frontend();
    const auto input    = [](std::optional<bool> thinking) {
        ninfer::PromptInput prompt;
        prompt.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Hi"}}});
        prompt.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
        prompt.options.enable_thinking = thinking;
        return prompt;
    };
    const auto prompt = frontend.prepare(input(std::nullopt));
    expect(prompt.summary().model_opens_reasoning && !prompt.summary().starts_in_reasoning,
           "Flint opens its reasoning itself while thinking is on");
    expect(!frontend.prepare(input(false)).summary().model_opens_reasoning,
           "thinking off closes an empty block in the prompt");
    {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        auto tokens = tokens_of({kThinkOpenId}, "ab");
        tokens.push_back(kThinkCloseId);
        tokens.push_back('O');
        const std::string closed = closed_after(session, tokens);
        expect(closed == "00011", "</think> closes the reasoning: " + closed);
    }
    {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        const std::string closed = closed_after(session, tokens_of({}, "\nHi"));
        expect(closed == "011", "an answer without reasoning closes at its first byte: " + closed);
    }
}

// A call the model opens before </think>: with tools declared the call ends the reasoning, as
// </think> would, and becomes a structured call; without tools its markup stays in the reasoning.
void test_call_in_open_thought() {
    const auto frontend = flint_frontend();
    for (const bool tools : {true, false}) {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Weather?"}}});
        input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
        if (tools) {
            input.options.tool_jsons = {
                R"({"type":"function","function":{"name":"get_weather","parameters":)"
                R"({"type":"object","properties":{"city":{"type":"string"}}}}})"};
        }
        const auto prompt = frontend.prepare(std::move(input));
        auto session      = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
        std::string reasoning, content;
        auto tokens = tokens_of({kThinkOpenId}, "Plan");
        for (const ninfer::TokenId id :
             tokens_of({kCallOpenId},
                       "get_weather<arg_key>city</arg_key><arg_value>Oslo</arg_value></tool_call>")) {
            tokens.push_back(id);
        }
        tokens.push_back(kEosId);
        (void)session.preview_model(tokens, 256, ninfer::FinishReason::OutputLimit);
        for (const ninfer::OutputDelta& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        const auto calls = session.take_tool_calls();
        if (tools) {
            expect(reasoning == "Plan" && content.empty() && calls.size() == 1 &&
                       calls[0].name == "get_weather" &&
                       Json::parse(calls[0].arguments_json) == Json({{"city", "Oslo"}}),
                   "a call before </think> ends the reasoning: reasoning '" + reasoning +
                       "', content '" + content + "', calls " + std::to_string(calls.size()));
        } else {
            expect(reasoning.starts_with("Plan") &&
                       reasoning.find("get_weather<arg_key>") != std::string::npos &&
                       content.empty() && calls.empty(),
                   "without tools the markup stays reasoning: reasoning '" + reasoning + "'");
        }
    }
}

struct Turn {
    std::string reasoning, content;
    std::vector<ninfer::GeneratedToolCall> calls;
};

// Generates `text`, whose markers are their tokens, and EOS: one round, or one token per round.
Turn generate(const ninfer::models::qwen3_5::Frontend& frontend, const std::string& tool,
              std::string_view text, bool streamed,
              const std::vector<std::string>& bad_words = {}) {
    ninfer::PromptInput input;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Hi"}}});
    input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    if (!tool.empty()) { input.options.tool_jsons = {tool}; }
    const auto prompt = frontend.prepare(std::move(input));
    auto session      = frontend.make_output_session(
        prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64}, {}, {}, bad_words);
    std::vector<ninfer::TokenId> tokens;
    while (!text.empty()) {
        std::size_t size = 1;
        int id           = static_cast<unsigned char>(text.front());
        for (std::size_t marker = 0; marker < kMarkers.size(); ++marker) {
            if (text.starts_with(kMarkers[marker])) {
                size = kMarkers[marker].size();
                id   = 256 + static_cast<int>(marker);
            }
        }
        tokens.push_back(id);
        text.remove_prefix(size);
    }
    tokens.push_back(kEosId);
    Turn turn;
    const std::size_t round = streamed ? 1 : tokens.size();
    for (std::size_t at = 0; at < tokens.size(); at += round) {
        (void)session.preview_model(std::span(tokens).subspan(at, round), 4096,
                                    ninfer::FinishReason::OutputLimit);
        for (const ninfer::OutputDelta& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? turn.reasoning : turn.content) +=
                delta.text;
        }
    }
    turn.calls = session.take_tool_calls();
    return turn;
}

// The markers of the reasoning are text where the answer shows them, and open and close reasoning
// elsewhere.
void test_shown_reasoning_markers() {
    const auto frontend = flint_frontend();
    const std::string tool =
        R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})";
    const auto call = [](const std::string& value) {
        return "<tool_call>write<arg_key>text</arg_key><arg_value>" + value +
               "</arg_value></tool_call>";
    };
    const std::string template_text = "{% if t %}<think>{{ t }}</think>{% endif %}";
    // A closing tag of the call in its own argument ends nothing.
    const std::string parser_text =
        "{% if '</tool_call>' in c %}{{ c.split('</think>')[0].split('<think>')[-1] }}{% endif %}";

    struct Case {
        std::string text, reasoning, content, value;
    };

    const std::vector<Case> cases{
        {"<think>Plan</think>Use `<think>` and `</think>`.", "Plan",
         "Use `<think>` and `</think>`.", ""},
        {"See:\n```\n<think>a</think>\n```\nDone.", "", "See:\n```\n<think>a</think>\n```\nDone.",
         ""},
        {"The <think> tag, the </think> tag.", "", "The <think> tag, the </think> tag.", ""},
        {"<think>Plan</think>Sure." + call(template_text), "Plan", "Sure.", template_text},
        // The model's own reasoning: at the start, on a line of its own and after a call.
        {"\n<think>Plan</think>OK", "Plan", "\nOK", ""},
        {"First.\n<think>Plan</think>OK", "Plan", "First.\nOK", ""},
        {"</think>OK", "", "OK", ""},
        {call("a") + "\n<think>Plan</think>OK", "Plan", "\nOK", "a"},
        {call("a") + "<think>Plan</think>OK", "Plan", "OK", "a"},
        {call(parser_text) + "\n<think>Plan</think>OK", "Plan", "\nOK", parser_text},
        // Behind the end of a sentence, or a backtick left alone on an earlier line, it is the
        // model's own; in quotes, brackets, bold, a list or a script without blanks it is named.
        {"Let me check. <think>Plan</think>\nOK", "Plan", "Let me check. OK", ""},
        {"Press the ` key.\n<think>Plan</think>OK", "Plan", "Press the ` key.\nOK", ""},
        {"Use \"<think>\" (<think>) **</think>**", "", "Use \"<think>\" (<think>) **</think>**",
         ""},
        {"1. <think> opens\n- </think> closes", "", "1. <think> opens\n- </think> closes", ""},
        {"使用<think>标签。\n<think>Plan</think>好", "Plan", "使用<think>标签。\n好", ""},
    };
    for (const Case& test : cases) {
        for (const int mode : {0, 1, 2}) {
            // Banned words alone change nothing.
            const bool streamed = mode == 1;
            const std::vector<std::string> bad_words =
                mode == 2 ? std::vector<std::string>{"zzz"} : std::vector<std::string>{};
            const Turn turn = generate(frontend, tool, test.text, streamed, bad_words);
            const bool same = test.value.empty() ? turn.calls.empty()
                                                 : turn.calls.size() == 1 &&
                                                       Json::parse(turn.calls[0].arguments_json) ==
                                                           Json({{"text", test.value}});
            expect(turn.reasoning == test.reasoning && turn.content == test.content && same,
                   "markers in [" + test.text + "]: reasoning [" + turn.reasoning + "], content [" +
                       turn.content + "], calls " + std::to_string(turn.calls.size()));
        }
    }
}

} // namespace

int main() {
    try {
        test_pretokenizer();
        test_run_reuse();
        test_chat_template();
        test_tool_calls();
        test_thinking_control();
        test_reasoning_closed();
        test_call_in_open_thought();
        test_shown_reasoning_markers();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
