// Host unit tests for Tencent Hy4-Flash frontend dialect (tool-call decoder, markup parsing, the
// grammars of constrained output) and Engram n-gram hasher determinism.

#include "models/hy4_flash/engram.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/hy4_output.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/registry.h"
#include "text/structured_output.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer::models::qwen3_5::frontend;
using namespace ninfer::models::hy4_flash;

void require(bool cond, const char* msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

void test_hy4_tool_decoder() {
    auto contract = std::make_shared<ToolCallOutputContract>();
    const std::string payload =
        "Let me check.\n"
        "<tool_calls:opensource>"
        "<tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource>"
        "<arg_value:opensource>Tokyo</arg_value:opensource>"
        "<arg_key:opensource>days</arg_key:opensource>"
        "<arg_value:opensource>3</arg_value:opensource>"
        "</tool_call:opensource>"
        "<tool_call:opensource>get_time"
        "<arg_key:opensource>tz</arg_key:opensource>"
        "<arg_value:opensource>Asia/Tokyo</arg_value:opensource>"
        "</tool_call:opensource>"
        "</tool_calls:opensource>";

    // Single-shot parse
    std::vector<ninfer::GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diag;
    const auto open_pos = payload.find(kHy4CallsOpen);
    const auto inner    = std::string_view(payload).substr(
        open_pos + kHy4CallsOpen.size(),
        payload.find(kHy4CallsClose) - (open_pos + kHy4CallsOpen.size()));
    require(parse_hy4_calls(inner, {}, *contract, {}, calls, diag) == CallBlockState::Read,
            "parse_hy4_calls failed");
    require(calls.size() == 2, "expected 2 parsed tool calls");
    require(calls[0].name == "get_weather", "first tool call name mismatch");
    require(calls[0].arguments_json.find("\"city\":\"Tokyo\"") != std::string::npos,
            "missing city arg");
    require(calls[0].arguments_json.find("\"days\":3") != std::string::npos,
            "missing numeric days arg");
    require(calls[1].name == "get_time", "second tool call name mismatch");

    // Incremental byte-by-byte streaming through Hy4ToolCallDecoder
    Hy4ToolCallDecoder dec(contract);
    std::string content;
    for (std::size_t i = 0; i < payload.size(); ++i) {
        content += dec.feed(std::string_view(payload).substr(i, 1));
    }
    auto tail = dec.finish(true);
    content += tail.content;
    require(content == "Let me check.\n", "streamed content mismatch");
    require(tail.tool_calls.size() == 2, "streamed tool call count mismatch");
    require(tail.tool_calls[0].name == "get_weather" && tail.tool_calls[1].name == "get_time",
            "streamed tool call names mismatch");
}

// Hy4's turn, reasoning and call markers after the 256 bytes, special or not as in the release's
// tokenizer.json, and a template that opens the reasoning or writes it closed.
constexpr std::array<std::string_view, 14> kMarkers = {"<｜hy_start:opensource｜>",
                                                       "<｜hy_middle:opensource｜>",
                                                       "<｜hy_end:opensource｜>",
                                                       kHy4ThinkOpen,
                                                       kHy4ThinkClose,
                                                       kHy4CallsOpen,
                                                       kHy4CallsClose,
                                                       kHy4CallOpen,
                                                       kHy4CallClose,
                                                       kHy4KeyOpen,
                                                       kHy4KeyClose,
                                                       kHy4ValueOpen,
                                                       kHy4ValueClose,
                                                       "</think>"};
constexpr int kTurnMarkers                          = 3;
constexpr int kEndId                                = 258;
constexpr int kTokens                               = 256 + int(kMarkers.size());
// The release's template refuses `none` and `off`; `no_think` is its switch.
constexpr std::string_view kTemplate =
    "{% if reasoning_effort is defined and reasoning_effort in ['none', 'off'] %}{{ "
    "raise_exception('effort') }}{% endif %}"
    "{% for m in messages %}<｜hy_start:opensource｜>{{ m.role }}<｜hy_middle:opensource｜>"
    "{{ m.content }}<｜hy_end:opensource｜>{% endfor %}{% if add_generation_prompt %}"
    "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
    "{% if reasoning_effort == 'no_think' %}</think:opensource>{% endif %}{% endif %}";

// A byte as GPT-2's byte-level vocabularies write it: itself when printable, else U+0100 onwards.
std::string byte_level_symbol(int byte) {
    const auto printable = [](int b) {
        return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    };
    int code = byte;
    if (!printable(byte)) {
        code = 256;
        for (int b = 0; b < byte; ++b) { code += printable(b) ? 0 : 1; }
    }
    if (code < 128) { return {static_cast<char>(code)}; }
    return {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 63))};
}

ninfer::models::qwen3_5::Frontend hy4_frontend() {
    using Json   = nlohmann::json;
    Json vocab   = Json::object();
    Json added   = Json::array();
    Json decoder = Json::object();
    for (int byte = 0; byte < 256; ++byte) { vocab[byte_level_symbol(byte)] = byte; }
    for (int i = 0; i < int(kMarkers.size()); ++i) {
        Json entry                       = {{"content", std::string(kMarkers[i])},
                                            {"single_word", false},
                                            {"lstrip", false},
                                            {"rstrip", false},
                                            {"normalized", false},
                                            {"special", i < kTurnMarkers}};
        decoder[std::to_string(256 + i)] = entry;
        entry["id"]                      = 256 + i;
        added.push_back(entry);
    }
    const std::string tokenizer = Json{
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
        {"added_tokens", added}}.dump();
    const std::string config =
        Json{{"added_tokens_decoder", decoder}, {"eos_token", std::string(kMarkers[2])}}.dump();
    const std::string generation = Json{{"eos_token_id", kEndId}}.dump();
    ninfer::models::qwen3_5::FrontendResources resources{.tokenizer_json         = tokenizer,
                                                         .tokenizer_config_json  = config,
                                                         .chat_template_jinja    = kTemplate,
                                                         .generation_config_json = generation};
    resources.tokenizer =
        std::make_shared<const Tokenizer>(TokenizerResources{tokenizer, config, generation});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture   = ninfer::models::Architecture::Hy4Flash;
    options.vision_enabled = false;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return ninfer::models::qwen3_5::make_frontend(resources, options);
}

// The text's tokens, each marker as its own token.
std::vector<ninfer::TokenId> tokens_of(std::string_view text) {
    std::vector<ninfer::TokenId> out;
    while (!text.empty()) {
        int id             = static_cast<unsigned char>(text.front());
        std::size_t length = 1;
        for (std::size_t i = 0; i < kMarkers.size(); ++i) {
            if (text.starts_with(kMarkers[i])) {
                id     = 256 + int(i);
                length = kMarkers[i].size();
            }
        }
        out.push_back(id);
        text.remove_prefix(length);
    }
    return out;
}

// Whether `grammar` admits the first token of `next` after `prefix`.
bool admits(const ninfer::text::GrammarState& grammar, std::string_view prefix,
            std::string_view next) {
    const auto state = grammar.fork();
    try {
        state->accept(tokens_of(prefix));
    } catch (const std::exception&) { return false; }
    std::vector<std::uint32_t> mask((kTokens + 31) / 32);
    state->fill_masks(mask, {});
    const auto id = static_cast<std::uint32_t>(tokens_of(next).front());
    return (mask[id / 32] & (1U << (id % 32))) != 0;
}

// Constrained output reads Hy4's own markers: its </think:opensource> closes the reasoning before a
// response format, and beside tools the response is the format's text or a block of Hy4 calls.
// Hy4's call markup has no strict grammar, so strict tools are refused.
void test_hy4_grammars() {
    const auto frontend = hy4_frontend();
    const auto prompt   = [&](bool thinking, bool strict, bool tools, std::string forced = {}) {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Weather?"}}});
        input.options.enable_thinking  = thinking;
        input.options.forced_tool_name = std::move(forced);
        if (tools) {
            input.options.tool_jsons.push_back(
                std::string(R"({"type":"function","function":{"name":"get_weather","strict":)") +
                (strict ? "true" : "false") +
                R"(,"parameters":{"type":"object","properties":{"city":{"type":"string"},)" +
                R"("days":{"type":"integer"}},"required":["city"],"additionalProperties":false}}})");
        }
        return frontend.prepare(std::move(input));
    };
    const ninfer::StructuredOutputOptions json{.kind = ninfer::StructuredOutputKind::JsonObject};
    const std::string end   = std::string(kMarkers[2]);
    const std::string close = std::string(kHy4ThinkClose);
    const std::string head  = std::string(kHy4CallsOpen) + std::string(kHy4CallOpen);
    const std::string city  = std::string(kHy4KeyOpen) + "city" + std::string(kHy4KeyClose) +
                              std::string(kHy4ValueOpen) + "Oslo" + std::string(kHy4ValueClose);
    const std::string tail  = std::string(kHy4CallClose) + std::string(kHy4CallsClose);
    {
        const auto input   = prompt(true, false, false);
        auto session       = frontend.make_output_session(input, {}, {}, {}, json);
        const auto grammar = session.grammar_state();
        require(input.summary().starts_in_reasoning, "the prompt opens Hy4's reasoning");
        require(admits(*grammar, "a", close) && admits(*grammar, "a" + close, "{") &&
                    !admits(*grammar, "a" + close, "x") && !admits(*grammar, "a", end) &&
                    !admits(*grammar, "a", "</think>"),
                "a response format follows </think:opensource>");
        (void)session.preview_model(tokens_of("plan" + close + "{\"a\":1}" + end), 256,
                                    ninfer::FinishReason::OutputLimit);
        std::string reasoning, content;
        for (const auto& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        require(reasoning == "plan" && content == "{\"a\":1}", "reasoning, then the response");
    }
    {
        const auto input   = prompt(true, false, true);
        auto session       = frontend.make_output_session(input, {}, {}, {}, json);
        const auto grammar = session.grammar_state();
        require(admits(*grammar, close, "{") && admits(*grammar, close, kHy4CallsOpen) &&
                    !admits(*grammar, close, "x") && !admits(*grammar, close + "<tool_call>", "\n"),
                "beside tools the response is JSON or a block of calls");
        require(admits(*grammar, "a" + head, "g") && !admits(*grammar, "a" + head, "x") &&
                    admits(*grammar, "a" + head + "get_weather" + city + tail, end),
                "a block of calls opened in the reasoning ends it");
        require(admits(*grammar, close + head, "g") && !admits(*grammar, close + head, "x"),
                "a call names a declared function");
        require(admits(*grammar, close + head + "get_weather" + city + tail, end),
                "the turn ends after its calls");
        (void)session.preview_model(
            tokens_of("plan" + close + head + "get_weather" + city + tail + end), 256,
            ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        const auto calls = session.take_tool_calls();
        require(calls.size() == 1 && calls[0].name == "get_weather" &&
                    nlohmann::json::parse(calls[0].arguments_json) ==
                        nlohmann::json({{"city", "Oslo"}}),
                "a call beside a response format is returned");
    }
    {
        const auto session = frontend.make_output_session(prompt(false, false, true, "get_weather"),
                                                          {}, {}, {}, json);
        const auto grammar = session.grammar_state();
        // The tool requires `city`, so the prompt holds the first argument's opener.
        const std::string key_open(kHy4KeyOpen);
        const std::string days = "days" + std::string(kHy4KeyClose) + std::string(kHy4ValueOpen) +
                                 "3" + std::string(kHy4ValueClose);
        require(admits(*grammar, "", "c") && admits(*grammar, "", "d") &&
                    !admits(*grammar, "", kHy4KeyOpen) && !admits(*grammar, "", "{") &&
                    admits(*grammar, city.substr(key_open.size()) + key_open + days + tail, end) &&
                    admits(*grammar, city.substr(key_open.size()) + tail, end) &&
                    !admits(*grammar, days, kHy4KeyOpen),
                "a forced call beside a response format starts in its first argument");
        const auto input  = prompt(false, false, true, "get_weather");
        const auto ids    = input.token_ids();
        const auto ending = tokens_of(head + "get_weather" + key_open);
        require(std::vector<ninfer::TokenId>(ids.end() - std::ptrdiff_t(ending.size()),
                                             ids.end()) == ending,
                "a forced call's prompt ends in its first argument's opener");
        auto free = frontend.make_output_session(input, {}, {}, {}, {});
        (void)free.preview_model(tokens_of(city.substr(key_open.size()) + tail + end), 256,
                                 ninfer::FinishReason::OutputLimit);
        (void)free.commit_preview();
        const auto calls = free.take_tool_calls();
        require(calls.size() == 1 && calls[0].name == "get_weather" &&
                    calls[0].arguments_json == R"({"city":"Oslo"})",
                "a forced call from its first argument's key");
    }
    {
        // A function without required parameters: the prompt ends in its name, which the model must
        // not continue into another function's.
        const std::vector<std::string> tools = {
            R"({"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})"};
        for (const std::string name : {"", "_web"}) {
            Hy4ToolCallDecoder decoder(build_tool_call_output_contract(tools, true, "search"));
            const std::string content = decoder.feed(name + tail);
            const auto terminal       = decoder.finish(true);
            require(terminal.tool_calls.size() == (name.empty() ? 1U : 0U) &&
                        content + terminal.content == (name.empty() ? "" : name + tail),
                    "a forced call is the named function's");
        }
    }
    // A required parameter that the function does not declare opens no argument.
    require(
        !forced_call_opens_argument(*build_tool_call_output_contract(
            std::vector<std::string>{
                R"({"type":"function","function":{"name":"h","parameters":{"type":"object","required":["a"]}}})"},
            true, "h")),
        "an undeclared parameter opened an argument");
    for (const auto& format : {ninfer::StructuredOutputOptions{}, json}) {
        bool refused = false;
        try {
            (void)frontend.make_output_session(prompt(false, true, true), {}, {}, {}, format);
        } catch (const std::invalid_argument&) { refused = true; }
        require(refused, "strict tools are refused for Hy4's call markup");
    }
    // PromptOptions::strict_tools asks for strict calls only where the markup can hold them.
    ninfer::PromptInput lenient;
    lenient.messages.push_back(
        {.role  = ninfer::ChatRole::User,
         .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Weather?"}}});
    lenient.options.strict_tools = ninfer::StrictTools::All;
    lenient.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})");
    require(frontend.make_output_session(frontend.prepare(std::move(lenient)), {}, {}, {}, {})
                    .grammar_state() == nullptr,
            "strict_tools constrained Hy4's call markup");
}

void test_engram_hasher() {
    EngramHash cfg;
    cfg.layers      = {1, 11};
    cfg.layer_rows  = {420, 500};
    cfg.total_rows  = 920;
    cfg.ngram_size  = 3;
    cfg.heads       = 2;
    cfg.head_dim    = 32;
    cfg.pad_id      = 0;
    cfg.multipliers = {{13, 29, 47}, {17, 31, 53}};
    cfg.primes      = {{101, 103, 107, 109}, {113, 127, 131, 137}};
    cfg.offsets     = {{0, 101, 204, 311}, {420, 533, 660, 791}};

    std::vector<std::int32_t> tok_map = {5, 7, -1, 11, 13};
    EngramHasher hasher(cfg, tok_map);
    require(hasher.columns() == 4, "expected 4 columns for ngram_size=3, heads=2");
    require(hasher.rows_per_token() == 8, "expected 8 rows_per_token");

    EngramHasher::History h1;
    std::vector<std::int32_t> seq = {0, 1, 2, 3, 4};
    std::vector<std::uint64_t> ids(seq.size() * hasher.rows_per_token());
    std::vector<std::uint8_t> valid(seq.size());
    hasher.rows(h1, seq, ids.data(), valid.data(), true);
    require(valid[0] == 1 && valid[1] == 1 && valid[2] == 0 && valid[3] == 1 && valid[4] == 1,
            "dead token mask mismatch");
    for (std::uint64_t id : ids) { require(id < cfg.total_rows, "row id out of range"); }

    // Incremental 1-token calls must reproduce batch call bit-for-bit
    EngramHasher::History h2;
    std::vector<std::uint64_t> inc(seq.size() * hasher.rows_per_token());
    std::vector<std::uint8_t> inc_v(seq.size());
    for (std::size_t t = 0; t < seq.size(); ++t) {
        hasher.rows(h2, std::span<const std::int32_t>(seq.data() + t, 1),
                    inc.data() + t * hasher.rows_per_token(), inc_v.data() + t, true);
    }
    require(ids == inc && valid == inc_v, "incremental vs batch EngramHasher mismatch");
}

} // namespace

int main() {
    try {
        test_hy4_tool_decoder();
        test_hy4_grammars();
        test_engram_hasher();
        std::cout << "hy4_flash_frontend_test: PASS\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
