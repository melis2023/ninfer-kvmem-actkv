// Mistral 5's tool calls in the shared frontend.
//
// Prompt: tools/chat_templates/mistral5.jinja encodes a chat as mistral-common's
// InstructTokenizerV15 does. The expected texts are mistral-common 2.0's v15 fixtures
// (chat-v15-policy-none-both, chat-v15-reversed-results, chat-v15-call-id-x,
// chat-v15-tool-image-url) with the release's default effort, high, in place of the fixtures'
// none: the tools before the first user turn, calls as [TOOL_CALLS]NAME[ARGS]JSON without ids,
// each result in its own [TOOL_RESULTS] block in the order of the calls it answers, an image
// before the text of its message. A byte vocabulary after Tekken's 1000 control tokens makes
// every marker its control token and every other byte a token of its own.
//
// Output: Mistral5ToolCallDecoder reads the calls as mistral-common's parser does (markers split
// at every byte, braces inside strings, v11's [CALL_ID]); text after the calls is dropped, a call
// that is not one object or that the turn cuts off returns to content. The output session ends
// reasoning at a call the model opens in it, a forced call starts in its arguments, and a strict
// tool's grammar admits mistral-common's v15 shape only.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/mistral5_output.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/registry.h"
#include "text/structured_output.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <optional>
#include <string>
#include <vector>

#ifndef NINFER_SOURCE_DIR
#    error "NINFER_SOURCE_DIR is required"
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

std::string read_source(const std::string& path) {
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/" + path, std::ios::binary);
    if (!file) { throw std::runtime_error("missing " + path); }
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}

// Tekken v15's named control tokens; the others are <SPECIAL_n>.
struct Control {
    int id;
    std::string_view text;
};

constexpr std::array<Control, 26> kControls = {{
    {0, "<unk>"},
    {1, "<s>"},
    {2, "</s>"},
    {3, "[INST]"},
    {4, "[/INST]"},
    {5, "[AVAILABLE_TOOLS]"},
    {6, "[/AVAILABLE_TOOLS]"},
    {7, "[TOOL_RESULTS]"},
    {8, "[/TOOL_RESULTS]"},
    {9, "[TOOL_CALLS]"},
    {10, "[IMG]"},
    {11, "<pad>"},
    {12, "[IMG_BREAK]"},
    {13, "[IMG_END]"},
    {17, "[SYSTEM_PROMPT]"},
    {18, "[/SYSTEM_PROMPT]"},
    {19, "[TOOL_CONTENT]"},
    {32, "[ARGS]"},
    {33, "[CALL_ID]"},
    {34, "[THINK]"},
    {35, "[/THINK]"},
    {36, "[MODEL_SETTINGS]"},
    {37, "[/MODEL_SETTINGS]"},
    {14, "<SPECIAL_14>"},
    {15, "<SPECIAL_15>"},
    {16, "<SPECIAL_16>"},
}};
constexpr int kSpecials = 1000, kTokens = kSpecials + 256;
constexpr int kEos = 2, kCallOpen = 9, kArgs = 32, kCallId = 33, kThinkOpen = 34, kThinkClose = 35;

std::string control_text(int id) {
    for (const Control& control : kControls) {
        if (control.id == id) { return std::string(control.text); }
    }
    return "<SPECIAL_" + std::to_string(id) + ">";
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

// Tekken v15's pre-tokenizer split, as tools/convert/mistral5.py writes it.
constexpr std::string_view kTekkenPattern =
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

ninfer::models::qwen3_5::Frontend mistral_frontend(bool vision = false) {
    static const std::string chat = read_source("tools/chat_templates/mistral5.jinja");
    static const auto files       = [] {
        Json vocab = Json::object();
        for (int byte = 0; byte < 256; ++byte) {
            vocab[byte_level_symbol(static_cast<std::uint8_t>(byte))] = kSpecials + byte;
        }
        Json added   = Json::array();
        Json decoder = Json::object();
        for (int id = 0; id < kSpecials; ++id) {
            const Json entry = {{"content", control_text(id)},
                                {"single_word", false},
                                {"lstrip", false},
                                {"rstrip", false},
                                {"normalized", false},
                                {"special", true}};
            Json token       = entry;
            token["id"]      = id;
            added.push_back(token);
            decoder[std::to_string(id)] = entry;
        }
        const Json tokenizer = {
            {"normalizer", nullptr},
            {"pre_tokenizer",
             {{"type", "Sequence"},
              {"pretokenizers",
               Json::array(
                   {{{"type", "Split"},
                     {"pattern", {{"Regex", kTekkenPattern}}},
                     {"behavior", "Isolated"},
                     {"invert", false}},
                    {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
            {"decoder", {{"type", "ByteLevel"}}},
            {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
            {"added_tokens", added}};
        const Json config = {{"added_tokens_decoder", decoder},
                             {"bos_token", "<s>"},
                             {"eos_token", "</s>"},
                             {"add_bos_token", false}};
        return std::array<std::string, 3>{
            tokenizer.dump(), config.dump(),
            Json{{"bos_token_id", 1}, {"eos_token_id", kEos}, {"pad_token_id", 11}}.dump()};
    }();
    ninfer::models::qwen3_5::FrontendResources resources{.tokenizer_json         = files[0],
                                                         .tokenizer_config_json  = files[1],
                                                         .chat_template_jinja    = chat,
                                                         .generation_config_json = files[2]};
    resources.tokenizer =
        std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{files[0], files[1], files[2]});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture   = ninfer::models::Architecture::Mistral5;
    options.vision_enabled = vision;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return ninfer::models::qwen3_5::make_frontend(resources, options);
}

std::vector<ninfer::TokenId> bytes(std::string_view text) {
    std::vector<ninfer::TokenId> out;
    for (const char byte : text) { out.push_back(kSpecials + static_cast<unsigned char>(byte)); }
    return out;
}

std::vector<ninfer::TokenId> joined(std::initializer_list<std::vector<ninfer::TokenId>> parts) {
    std::vector<ninfer::TokenId> out;
    for (const auto& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

// `text` as this vocabulary encodes a rendered prompt: each named control token its id, every
// other byte its own token.
std::vector<ninfer::TokenId> tokens_of(std::string_view text) {
    std::vector<ninfer::TokenId> out;
    for (std::size_t at = 0; at < text.size();) {
        bool control = false;
        for (const Control& marker : kControls) {
            if (text.substr(at).starts_with(marker.text)) {
                out.push_back(marker.id);
                at += marker.text.size();
                control = true;
                break;
            }
        }
        if (!control) { out.push_back(kSpecials + static_cast<unsigned char>(text[at++])); }
    }
    return out;
}

std::string decoded(std::span<const ninfer::TokenId> ids) {
    std::string out;
    for (const ninfer::TokenId id : ids) {
        out +=
            id < kSpecials ? control_text(id) : std::string(1, static_cast<char>(id - kSpecials));
    }
    return out;
}

ninfer::ChatMessage text_message(ninfer::ChatRole role, std::string text) {
    return {.role  = role,
            .parts = {{.kind = ninfer::MessagePartKind::Text, .text = std::move(text)}}};
}

const std::string kMathTool =
    R"({"type":"function","function":{"name":"math_interpreter","description":"Get the value of an arithmetic expression.","parameters":{"type":"object","properties":{"expression":{"type":"string","description":"Math expression."}}}}})";
const std::string kMathTools =
    R"([AVAILABLE_TOOLS][{"type": "function", "function": {"name": "math_interpreter", "description": "Get the value of an arithmetic expression.", "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "Math expression."}}}}}][/AVAILABLE_TOOLS])";
const std::string kHigh = R"([MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS])";
const std::string kLow  = R"([MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS])";

// chat-v15-policy-none-both and chat-v15-reversed-results: two calls, their results in either
// order, an answer and a user turn after them.
ninfer::PromptInput two_call_chat(bool reversed) {
    ninfer::PromptInput input;
    input.messages.push_back(text_message(ninfer::ChatRole::System, "S"));
    input.messages.push_back(text_message(ninfer::ChatRole::User, "U1"));
    auto calls       = text_message(ninfer::ChatRole::Assistant, "A1");
    calls.tool_calls = {{.id = "aaaaaaaaa", .name = "F1", .arguments_json = "{}"},
                        {.id = "bbbbbbbbb", .name = "F2", .arguments_json = "{}"}};
    input.messages.push_back(std::move(calls));
    auto first          = text_message(ninfer::ChatRole::Tool, "R1");
    first.tool_call_id  = "aaaaaaaaa";
    auto second         = text_message(ninfer::ChatRole::Tool, "R2");
    second.tool_call_id = "bbbbbbbbb";
    if (reversed) { std::swap(first, second); }
    input.messages.push_back(std::move(first));
    input.messages.push_back(std::move(second));
    input.messages.push_back(text_message(ninfer::ChatRole::Assistant, "A2"));
    input.messages.push_back(text_message(ninfer::ChatRole::User, "U2"));
    input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.tool_jsons   = {kMathTool};
    return input;
}

void test_prompt() {
    const auto frontend        = mistral_frontend();
    for (const bool merged : {false, true}) {
        auto input = two_call_chat(false);
        input.messages[2].reasoning_content = "old plan";
        if (merged) {
            input.messages.insert(input.messages.begin() + 2,
                                  text_message(ninfer::ChatRole::Assistant, "intro"));
        }
        for (const std::optional<bool> preserve :
             {std::optional<bool>{}, std::optional<bool>{false}, std::optional<bool>{true}}) {
            input.options.preserve_thinking = preserve;
            const auto prompt               = frontend.prepare(input);
            expect((decoded(prompt.token_ids()).find("[THINK]old plan[/THINK]") !=
                    std::string::npos) == preserve.value_or(true),
                   "closed reasoning follows preserve_thinking");
        }
    }
    {
        using ninfer::models::qwen3_5::RewriteCheckpointKind;
        const auto chat = fi::CompiledChatTemplate::resolve(
            read_source("tools/chat_templates/mistral5.jinja"));
        std::vector<fi::ChatMessage> messages{
            {.role = ninfer::ChatRole::User, .parts = {fi::ChatPart::text_part("question")}},
            {.role = ninfer::ChatRole::Assistant,
             .parts = {fi::ChatPart::text_part("answer")},
             .reasoning_content = "ongoing",
             .tool_calls = {{.id = "aaaaaaaaa", .name = "F1", .arguments_json = "{}"}}},
            {.role = ninfer::ChatRole::Tool,
             .parts = {fi::ChatPart::text_part("result")},
             .tool_call_id = "aaaaaaaaa"}};
        auto closed = messages;
        closed.push_back(messages.front());
        // The two rules that published artifacts embed: print always, drop when undefined.
        for (const char* source :
             {"{% for m in messages %}{{ m.reasoning_content | default('') }}{{ m.content }}"
              "{% endfor %}",
              "{% for m in messages %}{% if preserve_thinking is defined and preserve_thinking %}"
              "{{ m.reasoning_content | default('') }}{% endif %}{{ m.content }}{% endfor %}"}) {
            const auto embedded = fi::CompiledChatTemplate::resolve(source);
            for (const std::optional<bool> preserve :
                 {std::optional<bool>{}, std::optional<bool>{false}, std::optional<bool>{true}}) {
                fi::ChatRenderOptions options;
                options.tool_call_syntax  = fi::ToolCallSyntax::Mistral5;
                options.preserve_thinking = preserve;
                expect((embedded.render(closed, options).text.find("ongoing") !=
                        std::string::npos) == preserve.value_or(true),
                       "embedded templates keep prior reasoning unless a request drops it");
            }
        }
        for (const std::optional<bool> preserve :
             {std::optional<bool>{}, std::optional<bool>{false}, std::optional<bool>{true}}) {
            const bool keep = preserve.value_or(true);
            fi::ChatRenderOptions options;
            options.tool_call_syntax  = fi::ToolCallSyntax::Mistral5;
            options.preserve_thinking = preserve;
            const auto open = chat.render(messages, options);
            expect(open.text.find("[THINK]ongoing[/THINK]") != std::string::npos,
                   "keep reasoning through tool results");
            expect(open.rewrite_checkpoint &&
                       open.rewrite_checkpoint->kind == (keep ? RewriteCheckpointKind::ResponseReplay
                                                             : RewriteCheckpointKind::TurnClosure),
                   "checkpoint reflects reasoning at the next user turn");
        }
    }
    const std::string expected = "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + kMathTools + kHigh +
                                 "[INST]U1[/INST]A1[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{}</s>"
                                 "[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS]A2"
                                 "</s>[INST]U2[/INST]";
    for (const bool reversed : {false, true}) {
        const auto prompt = frontend.prepare(two_call_chat(reversed));
        const auto ids    = prompt.token_ids();
        expect(std::vector<ninfer::TokenId>(ids.begin(), ids.end()) == tokens_of(expected),
               std::string(reversed ? "reversed results: " : "two calls: ") + decoded(ids));
        expect(prompt.summary().model_opens_reasoning && !prompt.summary().starts_in_reasoning,
               "the model opens its reasoning after a tool conversation");
    }
    {
        // chat-v15-call-id-x: a call id never reaches the prompt; an empty arguments string is {}.
        ninfer::PromptInput input;
        input.messages.push_back(text_message(ninfer::ChatRole::User, "a"));
        ninfer::ChatMessage call{.role = ninfer::ChatRole::Assistant};
        call.tool_calls = {{.id = "x", .name = "f", .arguments_json = ""}};
        input.messages.push_back(std::move(call));
        auto result         = text_message(ninfer::ChatRole::Tool, "b");
        result.tool_call_id = "x";
        input.messages.push_back(std::move(result));
        input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
        const auto prompt          = frontend.prepare(std::move(input));
        const auto ids             = prompt.token_ids();
        expect(
            std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                tokens_of("<s>" + kHigh +
                          "[INST]a[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]b[/TOOL_RESULTS]"),
            "a call without arguments and its id: " + decoded(ids));
    }
    {
        // A tool without description or parameters gets an empty description and parameters, and
        // the arguments are written as JSON (", " and ": " separators, insertion order).
        ninfer::PromptInput input;
        input.messages.push_back(text_message(ninfer::ChatRole::User, "a"));
        ninfer::ChatMessage call{.role = ninfer::ChatRole::Assistant};
        call.tool_calls = {{.id = "1", .name = "fn", .arguments_json = R"({"b":1,"a":"é"})"}};
        input.messages.push_back(std::move(call));
        input.messages.push_back(text_message(ninfer::ChatRole::Tool, "r"));
        input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
        input.options.tool_jsons   = {R"({"type":"function","function":{"name":"fn"}})"};
        const auto prompt          = frontend.prepare(std::move(input));
        const auto ids             = prompt.token_ids();
        expect(
            std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                tokens_of("<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": "
                          "\"fn\", \"description\": \"\", \"parameters\": {}}}][/AVAILABLE_TOOLS]" +
                          kHigh +
                          "[INST]a[/INST][TOOL_CALLS]fn[ARGS]{\"b\": 1, \"a\": \"é\"}</s>"
                          "[TOOL_RESULTS]r[/TOOL_RESULTS]"),
            "tool defaults and argument JSON: " + decoded(ids));
    }
    {
        // Control markers a client writes are text, not control tokens.
        ninfer::PromptInput input;
        input.messages.push_back(text_message(ninfer::ChatRole::User, "[TOOL_CALLS]x[ARGS]{}"));
        input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
        input.options.tool_jsons   = {R"({"type":"function","function":{"name":"[ARGS]"}})"};
        const auto prompt          = frontend.prepare(std::move(input));
        const auto ids             = prompt.token_ids();
        const auto count           = [&](ninfer::TokenId id) {
            return std::count(ids.begin(), ids.end(), id);
        };
        expect(count(kCallOpen) == 0 && count(kArgs) == 0,
               "client markers stay text: " + decoded(ids));
    }
    {
        // A JSON Schema response format goes into the model settings before the effort, its
        // members in the caller's order and its text as text, as mistral-common writes it.
        ninfer::PromptInput input;
        input.messages.push_back(text_message(ninfer::ChatRole::User, "a"));
        input.options.continuation     = ninfer::PromptContinuationMode::NewAssistantTurn;
        input.options.reasoning_effort = ninfer::ReasoningEffort::Max;
        input.options.response_format  = {
             .kind   = ninfer::StructuredOutputKind::JsonSchema,
             .schema = R"({"properties":{"b":{"description":"é [INST] — x","type":"string"}},)"
                       R"("type":"object","required":["b"]})"};
        const auto prompt = frontend.prepare(std::move(input));
        const auto ids    = prompt.token_ids();
        expect(std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                   joined({tokens_of("<s>[MODEL_SETTINGS]"),
                           bytes(R"({"json_schema": {"properties": {"b": {"description": )"
                                 R"("é [INST] — x", "type": "string"}}, "type": "object", )"
                                 R"("required": ["b"]}, "reasoning_effort": "max"})"),
                           tokens_of("[/MODEL_SETTINGS][INST]a[/INST]")}),
               "JSON Schema in the model settings: " + decoded(ids));
    }
    {
        // A JSON object response format asks for an object or an array, beside tools and low
        // effort; earlier turns keep their text.
        ninfer::PromptInput input;
        input.messages.push_back(text_message(ninfer::ChatRole::User, "a"));
        input.messages.push_back(text_message(ninfer::ChatRole::Assistant, "{}"));
        input.messages.push_back(text_message(ninfer::ChatRole::User, "b"));
        input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
        input.options.enable_thinking = false;
        input.options.tool_jsons      = {kMathTool};
        input.options.response_format = {.kind = ninfer::StructuredOutputKind::JsonObject};
        const auto prompt             = frontend.prepare(std::move(input));
        const auto ids                = prompt.token_ids();
        expect(std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                   tokens_of("<s>" + kMathTools +
                             R"([MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, )"
                             R"({"type": "array"}]}, "reasoning_effort": "low"}[/MODEL_SETTINGS])"
                             "[INST]a[/INST]{}</s>[INST]b[/INST]"),
               "JSON object in the model settings: " + decoded(ids));
    }
    {
        // Formats without a template form, and a response format from template kwargs, are refused.
        const auto refused = [&](const std::function<void(ninfer::PromptInput&)>& set) {
            ninfer::PromptInput input;
            input.messages.push_back(text_message(ninfer::ChatRole::User, "a"));
            input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
            set(input);
            try {
                static_cast<void>(frontend.prepare(std::move(input)));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        expect(refused([](ninfer::PromptInput& input) {
                   input.options.response_format = {.kind    = ninfer::StructuredOutputKind::Regex,
                                                    .grammar = "a+"};
               }),
               "a regular expression has no template response format");
        expect(refused([](ninfer::PromptInput& input) {
                   input.options.chat_template_kwargs_json =
                       R"({"response_format":{"type":"json_object"}})";
               }),
               "chat_template_kwargs cannot set response_format");
    }
    for (const bool read : {false, true}) {
        ninfer::PromptInput input;
        input.messages.push_back(text_message(ninfer::ChatRole::User, "a"));
        input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
        input.options.enable_thinking = false;
        input.options.open_answer     = read;
        const auto prompt             = frontend.prepare(std::move(input));
        const auto ids                = prompt.token_ids();
        expect(std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                   tokens_of("<s>" + kLow + "[INST]a[/INST]" + (read ? "[THINK][/THINK]" : "")),
               "low effort chat and answer read: " + decoded(ids));
        expect(prompt.summary().model_opens_reasoning == !read,
               "only ordinary low effort chat can open reasoning");
    }
    {
        // chat-v15-prefixed-final: a final assistant message the model continues has no </s>.
        ninfer::PromptInput input;
        input.messages.push_back(text_message(ninfer::ChatRole::User, "a"));
        input.messages.push_back(text_message(ninfer::ChatRole::Assistant, "b"));
        input.options.continuation    = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        input.options.enable_thinking = false;
        const auto prompt             = frontend.prepare(std::move(input));
        const auto ids                = prompt.token_ids();
        expect(std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                   tokens_of("<s>" + kLow + "[INST]a[/INST]b"),
               "continued assistant message: " + decoded(ids));
    }
    {
        // A forced call: thinking off (low effort) and the prompt ends inside the call.
        auto input                     = two_call_chat(false);
        input.options.enable_thinking  = false;
        input.options.forced_tool_name = "math_interpreter";
        const auto prompt              = frontend.prepare(std::move(input));
        const auto ids                 = prompt.token_ids();
        std::string forced             = expected;
        forced.replace(forced.find(kHigh), kHigh.size(), kLow);
        expect(std::vector<ninfer::TokenId>(ids.begin(), ids.end()) ==
                   tokens_of(forced + "[TOOL_CALLS]math_interpreter[ARGS]"),
               "forced call opener: " + decoded(ids));
        expect(!prompt.summary().model_opens_reasoning,
               "the model does not open reasoning inside a forced call");
    }
}

std::shared_ptr<const fi::ToolCallOutputContract> weather_contract(std::string_view forced = {}) {
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})",
        R"({"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"start_line":{"type":"integer"},"end_line":{"type":"integer"}}}}})"};
    return fi::build_tool_call_output_contract(tools, true, forced);
}

// Feeds `text` a byte at a time; `streamed` collects the content.
fi::Mistral5ToolCallDecoder::Terminal run(std::string_view text, std::string& streamed,
                                          std::string_view forced = {},
                                          bool ended_by_model     = true) {
    fi::Mistral5ToolCallDecoder decoder(weather_contract(forced));
    for (const char byte : text) { streamed += decoder.feed(std::string(1, byte)); }
    auto terminal = decoder.finish(ended_by_model);
    streamed += terminal.content;
    return terminal;
}

bool arguments_are(const ninfer::GeneratedToolCall& call, const Json& expected) {
    return Json::parse(call.arguments_json) == expected;
}

void test_decoder() {
    {
        std::string streamed;
        const auto terminal =
            run(R"(Checking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3})", streamed);
        expect(streamed == "Checking." && terminal.tool_calls.size() == 1 &&
                   terminal.tool_calls[0].name == "get_weather" &&
                   arguments_are(terminal.tool_calls[0], {{"city", "Paris"}, {"days", 3}}) &&
                   terminal.diagnostics.structured_call_count == 1 &&
                   terminal.diagnostics.marker_seen &&
                   !terminal.diagnostics.trailing_content_dropped,
               "text, then a call: " + streamed);
    }
    {
        // Two calls; braces and quotes inside strings, nested containers.
        std::string streamed;
        const auto terminal = run(
            R"([TOOL_CALLS]a[ARGS]{"x": "}{\"", "n": {"l": [1, {"b": "]"}]}}[TOOL_CALLS]b[ARGS]{})",
            streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 2 &&
                   terminal.tool_calls[0].name == "a" &&
                   arguments_are(terminal.tool_calls[0],
                                 Json::parse(R"({"x": "}{\"", "n": {"l": [1, {"b": "]"}]}})")) &&
                   terminal.tool_calls[1].name == "b" &&
                   terminal.tool_calls[1].arguments_json == "{}",
               "two calls with nested and quoted braces: " + streamed);
    }
    {
        // v11's call id, whitespace around the name and before the arguments and between calls.
        std::string streamed;
        const auto terminal = run("[TOOL_CALLS] get_weather [CALL_ID]abc123[ARGS] {\"city\": "
                                  "\"Oslo\"}\n[TOOL_CALLS]f[ARGS]{}",
                                  streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 2 &&
                   terminal.tool_calls[0].name == "get_weather" &&
                   arguments_are(terminal.tool_calls[0], {{"city", "Oslo"}}),
               "a call id and whitespace: " + streamed);
    }
    {
        // Text after the calls predicts a result: dropped.
        std::string streamed;
        const auto terminal = run("[TOOL_CALLS]f[ARGS]{} the result is 4", streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                   terminal.diagnostics.trailing_content_dropped,
               "text after a call is dropped: " + streamed);
    }
    {
        // Arguments that are not one object return the call to content as written.
        for (const std::string broken : {std::string("[TOOL_CALLS]get_weather[ARGS]oops"),
                                         std::string("[TOOL_CALLS]get_weather[ARGS][1]"),
                                         std::string(R"([TOOL_CALLS]get_weather[ARGS]{"a" 1})"),
                                         std::string("[TOOL_CALLS][ARGS]{}")}) {
            std::string streamed;
            const auto terminal = run("a " + broken + " b", streamed);
            expect(terminal.tool_calls.empty() && streamed == "a " + broken + " b" &&
                       terminal.diagnostics.fallback_reason ==
                           ninfer::ToolCallParseFallbackReason::MalformedStructure,
                   "broken call returns to content: " + streamed);
        }
    }
    {
        // A turn cut inside a call returns it; a partial opener at the end is text.
        std::string streamed;
        auto terminal = run(R"(x[TOOL_CALLS]get_weather[ARGS]{"city": "Par)", streamed);
        expect(terminal.tool_calls.empty() &&
                   streamed == R"(x[TOOL_CALLS]get_weather[ARGS]{"city": "Par)" &&
                   terminal.diagnostics.fallback_reason ==
                       ninfer::ToolCallParseFallbackReason::MalformedStructure,
               "incomplete call returns to content: " + streamed);
        streamed.clear();
        terminal = run("Hello [TOOL_CA", streamed);
        expect(terminal.tool_calls.empty() && streamed == "Hello [TOOL_CA",
               "a partial opener is text: " + streamed);
        streamed.clear();
        terminal = run("[TOOL_CALLS]get_wea", streamed);
        expect(terminal.tool_calls.empty() && streamed == "[TOOL_CALLS]get_wea",
               "a call cut in its name returns to content: " + streamed);
    }
    {
        // The model ends the turn after a whole list and leaves out the brackets around it.
        const std::string open =
            R"({"questions": [{"header": "Auth", "options": [{"label": "SSH"}, {"label": "Skip"}]})";
        const Json whole = Json::parse(open + "]}");
        std::string streamed;
        auto terminal = run("Hm. [TOOL_CALLS]question[ARGS]" + open + "\n", streamed);
        expect(streamed == "Hm. " && terminal.tool_calls.size() == 1 &&
                   terminal.tool_calls[0].name == "question" &&
                   arguments_are(terminal.tool_calls[0], whole) && terminal.diagnostics.recovered &&
                   terminal.diagnostics.recovered_call_count == 1 &&
                   terminal.diagnostics.structured_call_count == 1,
               "a call without its last brackets is read: " + streamed);
        streamed.clear();
        terminal = run(open, streamed, "question");
        expect(streamed.empty() && terminal.tool_calls.size() == 1 &&
                   arguments_are(terminal.tool_calls[0], whole),
               "a forced call without its last brackets is read: " + streamed);
        // The same text cut at the output limit, and arguments that end inside a value or close a
        // bracket that is not open, stay text.
        streamed.clear();
        terminal = run("[TOOL_CALLS]question[ARGS]" + open, streamed, {}, false);
        expect(terminal.tool_calls.empty() && streamed == "[TOOL_CALLS]question[ARGS]" + open &&
                   !terminal.diagnostics.recovered,
               "a call cut at the limit returns to content: " + streamed);
        for (const std::string broken :
             {std::string(R"({"a": [1, 2)"), std::string(R"({"a": {"b": 1},)"),
              std::string(R"({"a": "b")"), std::string(R"({"a": [1})"), std::string("{")}) {
            streamed.clear();
            terminal = run("[TOOL_CALLS]f[ARGS]" + broken, streamed);
            expect(terminal.tool_calls.empty() && streamed == "[TOOL_CALLS]f[ARGS]" + broken,
                   "arguments that end inside a value return to content: " + streamed);
        }
    }
    {
        // The model leaves out opening quotes of parameter names, an odd and an even number of
        // them.
        const std::string open = "[TOOL_CALLS]read_file[ARGS]";
        std::string streamed;
        const auto terminal =
            run(open + R"({"path": "a.html", start_line": 1, end_line": 100})" + open +
                    R"({"path": "b.js", start_line": 145, "end_line": 180})" + open +
                    R"({ path": "c, start_line\": 2", "end_line": 9})" + open +
                    R"({"path": "d.css", "start_line": 330, "end_line": 450})",
                streamed);
        const std::vector<Json> expected{
            {{"path", "a.html"}, {"start_line", 1}, {"end_line", 100}},
            {{"path", "b.js"}, {"start_line", 145}, {"end_line", 180}},
            {{"path", "c, start_line\": 2"}, {"end_line", 9}},
            {{"path", "d.css"}, {"start_line", 330}, {"end_line", 450}}};
        bool same = terminal.tool_calls.size() == expected.size();
        for (std::size_t call = 0; same && call < expected.size(); ++call) {
            same = terminal.tool_calls[call].name == "read_file" &&
                   arguments_are(terminal.tool_calls[call], expected[call]);
        }
        expect(same && streamed.empty() && terminal.diagnostics.recovered &&
                   terminal.diagnostics.recovered_call_count == 3 &&
                   terminal.diagnostics.structured_call_count == 4,
               "calls without some opening quotes are read: " + streamed);
        // Only a declared parameter gets its quote.
        for (const std::string broken :
             {open + R"({"path": "a", line": 1, x": 2})",
              open + R"({"path": {start_line": 1, a": 2}})",
              "[TOOL_CALLS]f[ARGS]" + std::string(R"({path": "a", b": 1})")}) {
            streamed.clear();
            const auto kept = run(broken, streamed);
            expect(kept.tool_calls.empty() && streamed == broken,
                   "an undeclared name stays as written: " + streamed);
        }
    }
    {
        // A quote left open runs into the calls behind it, which are calls all the same.
        const std::string good = R"([TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"})";
        for (const std::string broken :
             {std::string(R"([TOOL_CALLS]read_file[ARGS]{"path": "a, "end_line": 3})"),
              std::string(R"([TOOL_CALLS]get_weather[ARGS]{"town": 1, town": 2})")}) {
            std::string streamed;
            auto terminal = run("Hm. " + broken + good + "\n" + good, streamed);
            expect(streamed == "Hm. " + broken && terminal.tool_calls.size() == 2 &&
                       arguments_are(terminal.tool_calls[0], {{"city", "Oslo"}}) &&
                       arguments_are(terminal.tool_calls[1], {{"city", "Oslo"}}) &&
                       terminal.diagnostics.fallback_reason ==
                           ninfer::ToolCallParseFallbackReason::MalformedStructure,
                   "the calls behind a broken one are read: " + streamed);
            // Cut at the output limit, the open string may be the argument itself.
            streamed.clear();
            terminal = run(broken + good, streamed, {}, false);
            expect(terminal.tool_calls.empty() && streamed == broken + good,
                   "a cut call keeps its text: " + streamed);
        }
        // Closers left out before a further call.
        std::string streamed;
        auto terminal = run(R"([TOOL_CALLS]f[ARGS]{"a": {"b": [1]})" + good + good, streamed);
        expect(streamed.empty() && terminal.tool_calls.size() == 3 &&
                   arguments_are(terminal.tool_calls[0], Json::parse(R"({"a": {"b": [1]}})")),
               "a call without its last bracket before others: " + streamed);
        // Calls that an argument quotes are text, whether the call is whole or broken.
        for (const std::string arguments :
             {std::string(R"({\"city\": \"Rome\"})"), std::string("{}")}) {
            const std::string quoted =
                R"([TOOL_CALLS]read_file[ARGS]{"path": "{} [TOOL_CALLS]get_weather[ARGS])" +
                arguments + R"(")";
            streamed.clear();
            terminal = run(quoted + "}" + good, streamed);
            expect(streamed.empty() && terminal.tool_calls.size() == 2,
                   "a quoted call: " + streamed);
            streamed.clear();
            terminal = run(quoted + ", x: 1}", streamed);
            expect(terminal.tool_calls.empty() && streamed == quoted + ", x: 1}",
                   "a quoted call in a broken one: " + streamed);
        }
        const std::string bare =
            R"([TOOL_CALLS]f[ARGS]{"a": "say "hi" {} [TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}"})";
        streamed.clear();
        terminal = run(bare, streamed);
        expect(terminal.tool_calls.empty() && streamed == bare,
               "a call quoted without escapes: " + streamed);
    }
    {
        // A forced call: the prompt holds `[TOOL_CALLS]get_weather[ARGS]`.
        std::string streamed;
        auto terminal = run(R"({"city": "Lima"}[TOOL_CALLS]f[ARGS]{})", streamed, "get_weather");
        expect(streamed.empty() && terminal.tool_calls.size() == 2 &&
                   terminal.tool_calls[0].name == "get_weather" &&
                   arguments_are(terminal.tool_calls[0], {{"city", "Lima"}}),
               "forced call and a further one: " + streamed);
        streamed.clear();
        terminal = run(R"({"city)", streamed, "get_weather");
        expect(terminal.tool_calls.empty() && streamed == R"({"city)",
               "a failed forced call returns only the model's bytes: " + streamed);
    }
}

struct Turn {
    std::string reasoning, content;
    std::vector<ninfer::GeneratedToolCall> calls;
};

// Generates `tokens` and </s>, one token a round.
Turn generate(const ninfer::models::qwen3_5::Frontend& frontend,
              const ninfer::models::qwen3_5::PreparedPrompt& prompt,
              std::vector<ninfer::TokenId> tokens, const ninfer::StopPolicy& stop = {}) {
    auto session = frontend.make_output_session(prompt, stop,
                                                ninfer::OutputOptions{.tool_name_max_length = 64});
    tokens.push_back(kEos);
    Turn turn;
    for (const ninfer::TokenId token : tokens) {
        const auto decision =
            session.preview_model(std::span(&token, 1), 4096, ninfer::FinishReason::OutputLimit);
        for (const ninfer::OutputDelta& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? turn.reasoning : turn.content) +=
                delta.text;
        }
        if (decision.finish_reason != ninfer::FinishReason::None) { break; }
    }
    turn.calls = session.take_tool_calls();
    return turn;
}

ninfer::PromptInput weather_prompt(std::vector<std::string> tools, std::string_view forced = {}) {
    ninfer::PromptInput input;
    input.messages.push_back(text_message(ninfer::ChatRole::User, "Weather in Oslo?"));
    input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.tool_jsons   = std::move(tools);
    if (!forced.empty()) {
        input.options.enable_thinking  = false;
        input.options.forced_tool_name = std::string(forced);
    }
    return input;
}

const std::string kWeatherTool =
    R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})";

void test_output_session() {
    const auto frontend = mistral_frontend();
    const auto prompt   = frontend.prepare(weather_prompt({kWeatherTool}));
    const auto call =
        joined({{kCallOpen}, bytes("get_weather"), {kArgs}, bytes(R"({"city": "Oslo"})")});
    {
        const Turn turn =
            generate(frontend, prompt,
                     joined({{kThinkOpen}, bytes("Plan"), {kThinkClose}, bytes("Sure."), call}));
        expect(turn.reasoning == "Plan" && turn.content == "Sure." && turn.calls.size() == 1 &&
                   turn.calls[0].name == "get_weather" &&
                   arguments_are(turn.calls[0], {{"city", "Oslo"}}),
               "reasoning, text and a call: reasoning '" + turn.reasoning + "', content '" +
                   turn.content + "'");
    }
    {
        // A call opened before [/THINK] ends the reasoning.
        const Turn turn = generate(frontend, prompt, joined({{kThinkOpen}, bytes("Plan"), call}));
        expect(turn.reasoning == "Plan" && turn.content.empty() && turn.calls.size() == 1,
               "a call in open reasoning: reasoning '" + turn.reasoning + "', content '" +
                   turn.content + "'");
    }
    {
        // A call in the XML notation of agent harnesses.
        const Turn turn = generate(
            frontend, prompt,
            joined({{kThinkOpen},
                    bytes("Plan"),
                    {kThinkClose},
                    bytes("Sure.\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Oslo"
                          "</parameter>\n</invoke>")}));
        expect(turn.reasoning == "Plan" && turn.content == "Sure." && turn.calls.size() == 1 &&
                   arguments_are(turn.calls[0], {{"city", "Oslo"}}),
               "an XML call: content '" + turn.content + "', calls " +
                   std::to_string(turn.calls.size()));
    }
    {
        // A thought between two calls, and one behind a marker of calls that the text names.
        const auto call =
            joined({{kCallOpen}, bytes("get_weather"), {kArgs}, bytes(R"({"city": "a"})")});
        const auto more = joined({{kThinkOpen}, bytes("More"), {kThinkClose}});
        Turn turn       = generate(frontend, prompt, joined({bytes("Sure."), call, more, call}));
        expect(turn.reasoning == "More" && turn.content == "Sure." && turn.calls.size() == 2,
               "a thought between calls: '" + turn.reasoning + "', '" + turn.content + "'");
        turn =
            generate(frontend, prompt,
                     joined({bytes("The "), {kCallOpen}, bytes(" marker\n"), more, bytes("OK")}));
        expect(turn.reasoning == "More" && turn.calls.empty() &&
                   turn.content == "The [TOOL_CALLS] marker\nOK",
               "a thought behind a named marker: '" + turn.reasoning + "', '" + turn.content + "'");
    }
    {
        // The markers of the reasoning in a call's argument and in inline code are text.
        const Turn turn = generate(frontend, prompt,
                                   joined({{kThinkOpen},
                                           bytes("Plan"),
                                           {kThinkClose},
                                           bytes("Use `"),
                                           {kThinkOpen},
                                           bytes("` and `"),
                                           {kThinkClose},
                                           bytes("`."),
                                           {kCallOpen},
                                           bytes("get_weather"),
                                           {kArgs},
                                           bytes(R"({"city": "a)"),
                                           {kThinkOpen},
                                           bytes("b"),
                                           {kThinkClose},
                                           bytes(R"(c"})")}));
        expect(turn.reasoning == "Plan" && turn.content == "Use `[THINK]` and `[/THINK]`." &&
                   turn.calls.size() == 1 &&
                   arguments_are(turn.calls[0], {{"city", "a[THINK]b[/THINK]c"}}),
               "shown reasoning markers: reasoning '" + turn.reasoning + "', content '" +
                   turn.content + "', calls " + std::to_string(turn.calls.size()));
    }
    {
        // v11's call id between the name and the arguments.
        const Turn turn = generate(frontend, prompt,
                                   joined({{kCallOpen},
                                           bytes("get_weather"),
                                           {kCallId},
                                           bytes("abc123"),
                                           {kArgs},
                                           bytes("{}")}));
        expect(turn.content.empty() && turn.calls.size() == 1 &&
                   turn.calls[0].arguments_json == "{}",
               "a call with an id: content '" + turn.content + "'");
    }
    {
        // A forced call starts in its arguments.
        const auto forced = frontend.prepare(weather_prompt({kWeatherTool}, "get_weather"));
        const Turn turn   = generate(frontend, forced, bytes(R"({"city": "Lima"})"));
        expect(turn.content.empty() && turn.calls.size() == 1 &&
                   turn.calls[0].name == "get_weather" &&
                   arguments_are(turn.calls[0], {{"city", "Lima"}}),
               "forced call: content '" + turn.content + "'");
    }
    {
        // The model ends the turn after a whole list and leaves out the brackets around it.
        const auto open =
            joined({{kCallOpen}, bytes("get_weather"), {kArgs}, bytes(R"({"city": ["Oslo"])")});
        const Turn turn = generate(frontend, prompt, joined({bytes("Sure."), open}));
        expect(turn.content == "Sure." && turn.calls.size() == 1 &&
                   turn.calls[0].name == "get_weather" &&
                   arguments_are(turn.calls[0], {{"city", {"Oslo"}}}),
               "a call without its last bracket: content '" + turn.content + "'");
        // A caller's stop token can fall between two members, so its call stays text.
        const auto cut = joined({open, bytes(",")});
        ninfer::StopPolicy stop;
        stop.token_ids     = {cut.back()};
        const Turn stopped = generate(frontend, prompt, cut, stop);
        expect(stopped.calls.empty() &&
                   stopped.content == R"([TOOL_CALLS]get_weather[ARGS]{"city": ["Oslo"])",
               "a call cut at a caller's stop token: content '" + stopped.content + "'");
    }
    {
        // Without tools, [TOOL_CALLS] neither ends reasoning nor reaches the output.
        const auto plain = frontend.prepare(weather_prompt({}));
        const Turn turn  = generate(frontend, plain, joined({{kThinkOpen}, bytes("Plan"), call}));
        expect(turn.reasoning.starts_with("Plan") && turn.calls.empty() &&
                   turn.reasoning.find("[TOOL_CALLS]") == std::string::npos,
               "without tools the marker stays out: reasoning '" + turn.reasoning + "'");
    }
}

// A thinking budget and --reasoning-loop conclude close the reasoning the model opened with
// [THINK]: the control span (the guidance, then [/THINK]) ends it, and the model's next tokens are
// content.
void test_thinking_control() {
    const auto frontend = mistral_frontend();
    const auto prompt   = frontend.prepare(weather_prompt({}));
    expect(prompt.summary().model_opens_reasoning, "the model opens its reasoning at high effort");
    std::string looping;
    for (int step = 0; step < 120; ++step) {
        looping += "step " + std::to_string(step) + " checks value " +
                   std::to_string(step * 7919 % 9973) + ". ";
    }
    for (int i = 0; i < 60; ++i) {
        looping += "Wait, let me double-check the case where the list is empty. Then the function "
                   "returns zero, which matches the expected output, so that case is fine. ";
    }
    for (const bool loop : {false, true}) {
        const std::string mode = loop ? "loop guard" : "thinking budget";
        auto session           = frontend.make_output_session(
            prompt, {}, {},
            loop ? ninfer::ThinkingControlOptions{.loop = ninfer::ReasoningLoopAction::Conclude}
                           : ninfer::ThinkingControlOptions{.budget = 4});
        Turn turn;
        const auto commit = [&] {
            for (const ninfer::OutputDelta& delta : session.commit_preview()) {
                (delta.channel == ninfer::OutputChannel::Reasoning ? turn.reasoning
                                                                   : turn.content) += delta.text;
            }
        };
        const std::vector<ninfer::TokenId> thought = joined({{kThinkOpen}, bytes(looping)});
        constexpr std::uint32_t kLarge             = 1'000'000;
        ninfer::runtime::OutputDecision last{};
        std::size_t consumed = 0;
        for (const std::size_t width : {std::size_t(1), std::size_t(200)}) {
            // One token a round until the budget could be reached, then wider rounds.
            const std::size_t end = width == 1 ? std::size_t(16) : thought.size();
            for (; consumed < end; consumed += std::min(width, end - consumed)) {
                const std::size_t n = std::min(width, end - consumed);
                last = session.preview_model(std::span(thought.data() + consumed, n), kLarge,
                                             ninfer::FinishReason::OutputLimit);
                commit();
                if (last.finished() ||
                    last.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) {
                    break;
                }
            }
            if (last.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) {
                break;
            }
        }
        expect(last.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl &&
                   (!loop || session.thinking_stats().loop_detected),
               mode + " applies the control span");
        expect(loop || consumed < 16, "the budget closes the reasoning within its first tokens");
        const auto span = session.pending_control_tokens();
        const std::vector<ninfer::TokenId> control(span.begin(), span.end());
        expect(control.size() > 1 && control.back() == kThinkClose &&
                   frontend.thinking_control_token_count() == control.size(),
               mode + "'s control span ends with [/THINK]");
        expect(!session.reasoning_closed(), mode + ": the reasoning is open before the span");
        const auto forced = session.preview_control(control, kLarge);
        expect(forced.accepted_tokens == control.size() && !forced.finished(),
               mode + "'s control span is accepted whole");
        commit();
        expect(session.reasoning_closed(), mode + ": [/THINK] closes the reasoning");
        std::vector<ninfer::TokenId> answer = bytes("Sunny.");
        answer.push_back(kEos);
        (void)session.preview_model(answer, kLarge, ninfer::FinishReason::OutputLimit);
        commit();
        expect(turn.reasoning.ends_with("directly now.") && turn.content == "Sunny." &&
                   turn.reasoning.find("[THINK]") == std::string::npos,
               mode + ": reasoning, then content: [" + turn.reasoning.substr(0, 40) + "...] [" +
                   turn.content + "]");
    }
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

void test_call_grammars() {
    const auto frontend    = mistral_frontend();
    const auto opened      = joined({{kCallOpen}, bytes("get_weather"), {kArgs}});
    const auto after       = [&](std::string_view json) { return joined({opened, bytes(json)}); };
    const std::string call = R"({"city":"Oslo"})";
    {
        // A strict tool: optional reasoning, text, then calls of declared tools under the schema,
        // only further calls after a call.
        const auto grammar =
            frontend
                .make_output_session(frontend.prepare(weather_prompt({kStrictTool})), {}, {}, {},
                                     {})
                .grammar_state();
        expect(grammar != nullptr && admits(grammar, {}, kThinkOpen) &&
                   admits(grammar, joined({{kThinkOpen}, bytes("a")}), kThinkClose) &&
                   !admits(grammar, joined({{kThinkOpen}, bytes("a")}), kCallOpen) &&
                   admits(grammar, joined({{kThinkOpen}, bytes("a"), {kThinkClose}}), kCallOpen) &&
                   admits(grammar, bytes("Hi"), kEos) && admits(grammar, bytes("Hi"), kCallOpen) &&
                   !admits(grammar, bytes("Hi"), kThinkOpen),
               "strict tool: reasoning first, text, calls");
        expect(admits(grammar, opened, kSpecials + '{') &&
                   admits(grammar, {kCallOpen}, kSpecials + 'g') &&
                   !admits(grammar, {kCallOpen}, kSpecials + 'o') &&
                   !admits(grammar, after(R"({")"), kSpecials + 'z') &&
                   !admits(grammar, after(R"({"city":"Oslo","days":)"), kSpecials + '"') &&
                   !admits(grammar, after("{"), kSpecials + '}'),
               "strict tool: a declared name and arguments under the schema");
        expect(admits(grammar, after(call), kEos) && admits(grammar, after(call), kCallOpen) &&
                   !admits(grammar, after(call), kSpecials + 'x'),
               "strict tool: only calls or the end after a call");
        // A tool without strict beside a strict one takes any object.
        const auto loose =
            frontend
                .make_output_session(
                    frontend.prepare(weather_prompt(
                        {kStrictTool, R"({"type":"function","function":{"name":"f"}})"})),
                    {}, {}, {}, {})
                .grammar_state();
        expect(admits(loose, joined({{kCallOpen}, bytes("f"), {kArgs}, bytes(R"({")")}),
                      kSpecials + 'z'),
               "a tool without strict takes any arguments");
    }
    {
        // PromptOptions::strict_tools: a tool without strict is strict too, but not where two
        // definitions of its name disagree.
        const auto constrained = [&](std::vector<std::string> tools) {
            auto input                 = weather_prompt(std::move(tools));
            input.options.strict_tools = ninfer::StrictTools::Unset;
            return frontend.make_output_session(frontend.prepare(std::move(input)), {}, {}, {}, {})
                .grammar_state();
        };
        const std::string unsaid =
            R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}}})";
        const std::string other =
            R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"town":{"type":"string"}}}}})";
        const auto grammar = constrained({unsaid});
        expect(grammar != nullptr && admits(grammar, bytes("Hi"), kEos) &&
                   !admits(grammar, after(R"({")"), kSpecials + 'z') &&
                   !admits(grammar, after(R"({"city":"Oslo","days":)"), kSpecials + '"'),
               "strict_tools: arguments under the schema");
        expect(constrained({unsaid, other}) == nullptr, "strict_tools: ambiguous tools stay free");
    }
    {
        // A forced strict call starts in its arguments.
        const auto grammar =
            frontend
                .make_output_session(frontend.prepare(weather_prompt({kStrictTool}, "get_weather")),
                                     {}, {}, {}, {})
                .grammar_state();
        expect(admits(grammar, {}, kSpecials + '{') && !admits(grammar, {}, kThinkOpen) &&
                   !admits(grammar, bytes(R"({")"), kSpecials + 'z') &&
                   admits(grammar, bytes(call), kCallOpen) && admits(grammar, bytes(call), kEos),
               "forced strict call starts in its arguments");
    }
    {
        // A structured response beside tools: the JSON, or calls in its place.
        const auto grammar =
            frontend
                .make_output_session(frontend.prepare(weather_prompt({kStrictTool})), {}, {}, {},
                                     ninfer::StructuredOutputOptions{
                                         .kind = ninfer::StructuredOutputKind::JsonObject})
                .grammar_state();
        expect(admits(grammar, {}, kSpecials + '{') && admits(grammar, {}, kCallOpen) &&
                   !admits(grammar, {}, kSpecials + 'x') &&
                   !admits(grammar, after(R"({")"), kSpecials + 'z') &&
                   admits(grammar, after(call), kEos) && admits(grammar, after(call), kCallOpen),
               "structured beside tools: the JSON or calls");
    }
}

// A cache boundary after a message's last part (OpenAI's automatic boundary) lands after the whole
// message, before its [/INST], with every image's [IMG_END] in the prefix. Mistral 5 writes [IMG]
// with no closing marker, and fewer bytes than Qwen's <|vision_end|> may follow it; it writes one
// image after only text before that text, as mistral-common does.
void test_image_cache_boundary() {
    const auto frontend = mistral_frontend(true);
    const auto image    = [] {
        const std::string header = "P6\n56 28\n255\n";
        std::vector<std::uint8_t> ppm(header.begin(), header.end());
        ppm.resize(header.size() + 56 * 28 * 3, 128);
        ninfer::MessagePart part;
        part.kind              = ninfer::MessagePartKind::Media;
        part.media.kind        = ninfer::MediaKind::Image;
        part.media.bytes       = std::move(ppm);
        part.media.media_type  = "image/x-portable-pixmap";
        part.media.source_name = "gray.ppm";
        return part;
    };
    const auto text = [](std::string value) {
        return ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(value)};
    };
    constexpr ninfer::TokenId kInstClose = 4, kImageEnd = 13;
    struct Case {
        std::string label;
        std::vector<ninfer::MessagePart> parts;
    };
    const std::string sentence = "Here are two pictures of it.";
    std::vector<Case> cases;
    cases.push_back({"image only", {image()}});
    cases.push_back({"6 characters + image", {text("abcdef"), image()}});
    cases.push_back({"7 characters + image", {text("abcdefg"), image()}});
    cases.push_back({"text + 2 images", {text(sentence), image(), image()}});
    cases.push_back({"2 images + text", {image(), image(), text(sentence)}});
    for (Case& c : cases) {
        const auto images = static_cast<std::size_t>(
            std::count_if(c.parts.begin(), c.parts.end(), [](const ninfer::MessagePart& part) {
                return part.kind == ninfer::MessagePartKind::Media;
            }));
        ninfer::PromptInput input;
        const auto part_count = static_cast<std::uint32_t>(c.parts.size());
        input.messages.push_back({.role = ninfer::ChatRole::User, .parts = std::move(c.parts)});
        input.options.continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
        input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
            .after_message_count      = 1,
            .kind                     = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
            .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
            .after_message_part_count = part_count});
        try {
            const auto prompt = frontend.prepare(std::move(input));
            const auto& data  = ninfer::models::qwen3_5::FrontendTestAccess::inspect(prompt);
            const auto& ids   = data.token_ids;
            const auto marked = std::find_if(
                data.context_cache.opportunities.begin(), data.context_cache.opportunities.end(),
                [](const auto& opportunity) {
                    return ninfer::has_shared_candidate_evidence(
                        opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
                });
            if (marked == data.context_cache.opportunities.end()) {
                expect(false, c.label + ": the boundary after the last part made no opportunity");
                continue;
            }
            const auto prefix = std::span<const ninfer::TokenId>(ids).first(marked->frontier);
            expect(marked->frontier < ids.size() && ids[marked->frontier] == kInstClose &&
                       static_cast<std::size_t>(std::count(prefix.begin(), prefix.end(),
                                                           kImageEnd)) == images,
                   c.label + ": the boundary after the last part is at " +
                       std::to_string(marked->frontier) + " of " + std::to_string(ids.size()) +
                       ", after " + decoded(prefix));
        } catch (const std::exception& error) {
            expect(false, c.label + ": " + error.what());
        }
    }
}

} // namespace

int main() {
    try {
        test_prompt();
        test_image_cache_boundary();
        test_decoder();
        test_output_session();
        test_thinking_control();
        test_call_grammars();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
