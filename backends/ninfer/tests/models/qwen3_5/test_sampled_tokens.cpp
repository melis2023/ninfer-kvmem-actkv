// The tokens a model sampled for a reply, kept for the prompts that repeat it
// (ContextCacheHints::keep_sampled_tokens).
//
// The oracle is the token sequence itself: a model can write "ab" as `a` `b` where the tokenizer
// has a token `ab`, and the next turn's prompt must then start with the first prompt followed by
// the sampled reply, token for token, while its text stays the rendered chat's. Everything the
// client changed goes back to the tokenizer's tokens, and so does a request that keeps none.
//
// Two dialects cover both shapes of a reply: Qwen's prompt opens the reasoning, so the reply
// continues a run of text the prompt began, and Mistral's reply starts on a run of its own and
// writes a tool call. Their shipped templates render both.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/sampled_runs.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef NINFER_SOURCE_DIR
#    error "NINFER_SOURCE_DIR is required"
#endif

namespace {

namespace q  = ninfer::models::qwen3_5;
namespace fi = q::frontend;
using Json   = nlohmann::json;
using Ids    = std::vector<ninfer::TokenId>;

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

// GPT-2's byte-to-symbol table, which byte-level BPE vocabularies are written in.
std::string byte_level_symbol(std::uint8_t byte) {
    const auto visible = [](int b) {
        return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    };
    int code = byte;
    if (!visible(byte)) {
        code = 256;
        for (int b = 0; b < byte; ++b) { code += visible(b) ? 0 : 1; }
    }
    if (code < 0x80) { return std::string(1, static_cast<char>(code)); }
    return {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 0x3F))};
}

// The markers of both dialects, at Tekken v15's IDs where Mistral 5 asks for them. The other IDs
// below kBytes are Tekken's unnamed control tokens.
const std::map<ninfer::TokenId, std::string_view> kMarkers = {
    {0, "<unk>"},           {1, "<s>"},                 {2, "</s>"},
    {3, "[INST]"},          {4, "[/INST]"},             {5, "[AVAILABLE_TOOLS]"},
    {6, "[/AVAILABLE_TOOLS]"}, {7, "[TOOL_RESULTS]"},   {8, "[/TOOL_RESULTS]"},
    {9, "[TOOL_CALLS]"},    {10, "[IMG]"},              {11, "<pad>"},
    {12, "[IMG_BREAK]"},    {13, "[IMG_END]"},          {17, "[SYSTEM_PROMPT]"},
    {18, "[/SYSTEM_PROMPT]"}, {19, "[TOOL_CONTENT]"},   {32, "[ARGS]"},
    {33, "[CALL_ID]"},      {34, "[THINK]"},            {35, "[/THINK]"},
    {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"}, {100, "<|im_start|>"},
    {101, "<|im_end|>"},    {102, "<think>"},           {103, "</think>"},
    {104, "<tool_call>"},   {105, "</tool_call>"}};
constexpr ninfer::TokenId kBytes = 1000, kAb = 1256, kSpaceAb = 1257;

// A token per byte, `ab` and ` ab` as merges, and the markers.
struct Vocabulary {
    std::string tokenizer, config, generation;
    std::shared_ptr<const fi::Tokenizer> parsed;

    Vocabulary() {
        Json vocab = Json::object(), added = Json::array(), decoder = Json::object();
        for (int byte = 0; byte < 256; ++byte) {
            vocab[byte_level_symbol(static_cast<std::uint8_t>(byte))] = kBytes + byte;
        }
        const std::string space = byte_level_symbol(' ');
        vocab["ab"]             = kAb;
        vocab[space + "ab"]     = kSpaceAb;
        for (ninfer::TokenId id = 0; id < kBytes; ++id) {
            const auto named       = kMarkers.find(id);
            const std::string text = named != kMarkers.end()
                                         ? std::string(named->second)
                                         : "<SPECIAL_" + std::to_string(id) + ">";
            const Json entry       = {{"content", text},   {"single_word", false},
                                      {"lstrip", false},   {"rstrip", false},
                                      {"normalized", false}, {"special", !text.ends_with("think>")}};
            Json token             = entry;
            token["id"]            = id;
            added.push_back(token);
            decoder[std::to_string(id)] = entry;
        }
        tokenizer  = Json{{"model",
                           {{"type", "BPE"},
                            {"vocab", vocab},
                            {"merges", Json::array({"a b", space + " ab"})}}},
                          {"added_tokens", added}}.dump();
        config     = Json{{"added_tokens_decoder", decoder},
                          {"add_bos_token", false},
                          {"bos_token", "<s>"},
                          {"eos_token", "</s>"},
                          {"add_prefix_space", false},
                          {"pad_token", "<|endoftext|>"}}.dump();
        generation = R"({"bos_token_id":1,"eos_token_id":[2,101],"pad_token_id":11})";
        parsed     = std::make_shared<const fi::Tokenizer>(
            fi::TokenizerResources{tokenizer, config, generation});
    }
};

const Vocabulary& vocabulary() {
    static const Vocabulary value;
    return value;
}

q::Frontend make_frontend(ninfer::models::Architecture architecture, const std::string& chat,
                          std::uint32_t max_context = std::numeric_limits<std::uint32_t>::max()) {
    const Vocabulary& v = vocabulary();
    q::FrontendResources resources{.tokenizer_json         = v.tokenizer,
                                   .tokenizer_config_json  = v.config,
                                   .chat_template_jinja    = chat,
                                   .generation_config_json = v.generation};
    resources.tokenizer          = v.parsed;
    resources.public_token_count = static_cast<std::uint32_t>(v.parsed->vocab_size());
    q::FrontendOptions options;
    options.architecture   = architecture;
    options.vision_enabled = false;
    options.max_context    = max_context;
    return q::make_frontend(resources, options);
}

ninfer::TokenId marker(std::string_view text) {
    for (const auto& [id, name] : kMarkers) {
        if (name == text) { return id; }
    }
    throw std::logic_error("no such marker");
}

// `text` a byte at a time, the spelling furthest from the tokenizer's.
Ids by_byte(std::string_view text) {
    Ids out;
    for (const char byte : text) { out.push_back(kBytes + static_cast<unsigned char>(byte)); }
    return out;
}

Ids joined(std::initializer_list<Ids> parts) {
    Ids out;
    for (const Ids& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

ninfer::ChatMessage message(ninfer::ChatRole role, std::string text, std::string reasoning = {}) {
    ninfer::ChatMessage out;
    out.role = role;
    if (!text.empty()) { out.parts.push_back(ninfer::MessagePart{.text = std::move(text)}); }
    out.reasoning_content = std::move(reasoning);
    return out;
}

ninfer::PromptInput input(std::vector<ninfer::ChatMessage> messages, bool keep = true) {
    ninfer::PromptInput out;
    out.messages                          = std::move(messages);
    out.options.enable_thinking           = true;
    out.options.preserve_thinking         = true;
    out.context_cache.keep_sampled_tokens = keep;
    return out;
}

Ids ids_of(const q::PreparedPrompt& prompt) {
    return {prompt.token_ids().begin(), prompt.token_ids().end()};
}

std::string text_of(const Ids& ids) {
    std::string out;
    for (const ninfer::TokenId id : ids) { out += vocabulary().parsed->decode_token_bytes(id); }
    return out;
}

bool starts_with(const Ids& ids, const Ids& prefix) {
    return ids.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
}

using enum ninfer::ChatRole;

void test_opened_reasoning() {
    const auto frontend = make_frontend(ninfer::models::Architecture::Qwen3_5,
                                        read_source("tools/chat_templates/qwen3_8.jinja"));
    const auto user     = message(User, "ab?");
    auto first          = frontend.prepare(input({user}));
    const Ids prompt    = ids_of(first);
    expect(text_of(prompt).ends_with("<think>\n"), "the prompt opens the reasoning");
    // The model writes ` ab` and `ab` a byte at a time in its reasoning and in its answer.
    const Ids reply = joined({by_byte("so ab"), by_byte("\n"), {marker("</think>")},
                              by_byte("\n\nab!"), {marker("<|im_end|>")}});
    auto keep       = first.take_reply_keeper();
    expect(static_cast<bool>(keep), "a cached prompt keeps its reply");
    expect(!first.take_reply_keeper(), "the prompt gives the keeper up");

    const std::vector<ninfer::ChatMessage> turns = {user, message(Assistant, "ab!", "so ab"),
                                                    message(User, "more ab")};
    const Ids before = ids_of(frontend.prepare(input(turns)));
    expect(!starts_with(before, joined({prompt, reply})),
           "the tokenizer spells the reply in other tokens");
    keep(reply);
    auto second     = frontend.prepare(input(turns));
    const Ids after = ids_of(second);
    expect(starts_with(after, joined({prompt, reply})), "the next prompt repeats the reply");
    expect(text_of(after) == text_of(before), "the prompt's text is the same");
    // The runs the reply wrote: "\nso ab\n" with the prompt's newline, and "\n\nab!".
    expect(second.preparation_stats().sampled_tokens == 12, "both runs come from the reply");
    expect(frontend.count_tokens(input(turns)) == after.size(), "the count is the prompt's");
    expect(ids_of(frontend.prepare(input(turns, false))) == before,
           "a request outside the cache takes the tokenizer's tokens");
    expect(!frontend.prepare(input(turns, false)).take_reply_keeper(),
           "a request outside the cache keeps no reply");

    // The later user turn holds " ab" too: only the reply's own place takes its tokens.
    const Ids tail(after.begin() + static_cast<std::ptrdiff_t>(prompt.size() + reply.size()),
                   after.end());
    expect(std::find(tail.begin(), tail.end(), kSpaceAb) != tail.end(),
           "other text keeps the tokenizer's tokens");

    // A second reply: the third prompt repeats both.
    const Ids next = joined({by_byte("ab"), by_byte("\n"), {marker("</think>")}, by_byte("\n\n"),
                             {kAb}, {marker("<|im_end|>")}});
    second.take_reply_keeper()(next);
    auto longer = turns;
    longer.push_back(message(Assistant, "ab", "ab"));
    longer.push_back(message(User, "end"));
    expect(starts_with(ids_of(frontend.prepare(input(longer))), joined({after, next})),
           "a third prompt repeats both replies");

    // Changed text goes back to the tokenizer, at the run that changed and not before it.
    auto edited = turns;
    edited[1]   = message(Assistant, "ab?", "so ab");
    const Ids answer_edited = ids_of(frontend.prepare(input(edited)));
    expect(starts_with(answer_edited, joined({prompt, by_byte("so ab"), by_byte("\n"),
                                              {marker("</think>")}, by_byte("\n\n"), {kAb}})),
           "a changed answer keeps the reasoning's tokens");
    edited[1] = message(Assistant, "ab!", "so, ab");
    const Ids reasoning_edited = ids_of(frontend.prepare(input(edited)));
    expect(reasoning_edited == ids_of(frontend.prepare(input(edited, false))),
           "a changed reasoning leaves nothing of the reply");
    auto moved = turns;
    moved[0]   = message(User, "ab!");
    expect(ids_of(frontend.prepare(input(moved))) == ids_of(frontend.prepare(input(moved, false))),
           "the same reply after another prompt is not this reply");
    // The reply's marker returned as text is text.
    edited    = turns;
    edited[1] = message(Assistant, "ab!<|im_end|>", "so ab");
    expect(ids_of(frontend.prepare(input(edited))).size() >
               joined({prompt, reply}).size() + std::string_view("<|im_end|>").size(),
           "a marker inside the returned text stays text");

    // The model writes the same text again, now in the tokenizer's tokens.
    auto again = frontend.prepare(input({user}));
    again.take_reply_keeper()(joined({by_byte("so"), {kSpaceAb}, by_byte("\n"),
                                      {marker("</think>")}, by_byte("\n\n"), {kAb}, by_byte("!"),
                                      {marker("<|im_end|>")}}));
    expect(ids_of(frontend.prepare(input(turns))) == before, "the latest reply is the one kept");
}

// A reply in more tokens than the tokenizer's, in a context that holds the next prompt only in the
// tokenizer's: the prompt is accepted as it was, and the count agrees with it.
void test_context_limit() {
    const std::string chat = read_source("tools/chat_templates/qwen3_8.jinja");
    const auto user        = message(User, "ab?");
    const Ids reply = joined({by_byte("ab ab ab"), by_byte("\n"), {marker("</think>")},
                              by_byte("\n\nab"), {marker("<|im_end|>")}});
    const std::vector<ninfer::ChatMessage> turns = {user, message(Assistant, "ab", "ab ab ab"),
                                                    message(User, "more")};
    const auto wide = make_frontend(ninfer::models::Architecture::Qwen3_5, chat);
    const Ids plain = ids_of(wide.prepare(input(turns, false)));
    wide.prepare(input({user})).take_reply_keeper()(reply);
    const std::size_t longer = ids_of(wide.prepare(input(turns))).size();
    expect(longer > plain.size(), "the reply's own tokens are more");
    for (std::size_t context = plain.size(); context <= longer; ++context) {
        const auto frontend = make_frontend(ninfer::models::Architecture::Qwen3_5, chat,
                                            static_cast<std::uint32_t>(context));
        frontend.prepare(input({user})).take_reply_keeper()(reply);
        auto prompt = frontend.prepare(input(turns));
        expect(context < longer ? ids_of(prompt) == plain : ids_of(prompt).size() == longer,
               "the prompt fits the context");
        expect(static_cast<bool>(prompt.take_reply_keeper()), "its reply is still kept");
        expect(frontend.count_tokens(input(turns)) == ids_of(prompt).size(),
               "the count is the prompt's at the limit");
    }
    wide.clear_caches();
    expect(ids_of(wide.prepare(input(turns))) == plain, "a cleared cache forgets the replies");
}

void test_tool_call() {
    const auto frontend = make_frontend(ninfer::models::Architecture::Mistral5,
                                        read_source("tools/chat_templates/mistral5.jinja"));
    const auto user     = message(User, "go");
    auto first          = frontend.prepare(input({user}));
    const Ids prompt    = ids_of(first);
    const Ids opening   = joined({{marker("[THINK]")}, by_byte("ab ab"), {marker("[/THINK]")},
                                  {marker("[TOOL_CALLS]")}, by_byte("tab"), {marker("[ARGS]")}});
    const Ids reply = joined({opening, by_byte(R"({"ab": "ab"})"), {marker("</s>")}});
    first.take_reply_keeper()(reply);
    auto call = message(Assistant, "", "ab ab");
    call.tool_calls.push_back({.id = "123456789", .name = "tab", .arguments_json = R"({"ab": "ab"})"});
    auto result         = message(Tool, "ok");
    result.tool_call_id = "123456789";
    const Ids next      = ids_of(frontend.prepare(input({user, call, result})));
    expect(starts_with(next, joined({prompt, reply})), "a reply with a tool call is repeated");
    // Other arguments: the match goes on to the call's arguments.
    call.tool_calls[0].arguments_json = R"({"ab": "b"})";
    const Ids changed                 = ids_of(frontend.prepare(input({user, call, result})));
    expect(starts_with(changed, joined({prompt, opening})) &&
               !starts_with(changed, joined({prompt, reply})),
           "changed arguments keep the tokens before them");
    // Two replies to one prompt: a cut-off reply leaves the runs it finished.
    auto other       = frontend.prepare(input({user}));
    const Ids partly = {marker("[THINK]"), kBytes + 'a', kBytes + 'b'};
    other.take_reply_keeper()(partly);
    expect(starts_with(ids_of(frontend.prepare(input({user, message(Assistant, "x", "ab")}))),
                       joined({prompt, partly, {marker("[/THINK]")}})),
           "a reply cut off in its reasoning is repeated");
}

void test_encoder() {
    const fi::Tokenizer& tokenizer = *vocabulary().parsed;
    fi::SampledRuns runs;
    const auto encode = [&](std::string_view text, std::span<const std::size_t> at = {},
                            std::size_t limit = std::numeric_limits<std::size_t>::max()) {
        return tokenizer.encode_with_boundaries(text, at, {.max_tokens = limit, .sampled = &runs});
    };
    const auto start = encode("<s>x");
    expect(start.open_run && start.open_run->first_token == 1, "the open run starts after <s>");
    const Ids open = by_byte("x");
    fi::remember_reply(tokenizer, runs, start.open_run->before, open, by_byte("ab"));
    // Boundaries inside a kept run: exact between its tokens, the run's start stable.
    const std::array<std::size_t, 4> at = {3, 5, 6, 10};
    const auto kept                     = encode("<s>xab</s>", at);
    expect(kept.input_ids == joined({{marker("<s>")}, by_byte("xab"), {marker("</s>")}}) &&
               kept.sampled_tokens == 3,
           "the run keeps its tokens");
    expect(kept.boundaries[0].exact_frontier == 1U && kept.boundaries[1].exact_frontier == 3U &&
               kept.boundaries[1].stable_frontier == 1 && kept.boundaries[2].exact_frontier == 4U &&
               kept.boundaries[2].stable_frontier == 4 && kept.boundaries[3].exact_frontier == 5U,
           "boundaries of a kept run");
    // The kept tokens are more than the tokenizer's: at the limit the tokenizer's still fit.
    expect(encode("<s>xab", {}, 4).input_ids == joined({{marker("<s>")}, by_byte("x"), {kAb}}),
           "a kept run past the limit gives way");
    // A character cut by the reply's end, and one whose bytes are separate tokens.
    fi::SampledRuns text;
    fi::remember_reply(tokenizer, text, {}, {}, by_byte("ab\xd0"));
    expect(text.size() == 0, "text that is not UTF-8 is not kept");
    fi::remember_reply(tokenizer, text, {}, {}, by_byte("ab\xd0\xb6"));
    expect(text.size() == 1 &&
               tokenizer.encode("ab\xd0\xb6", {.sampled = &text}) == by_byte("ab\xd0\xb6"),
           "a character of several tokens is kept");

    // The store holds what fits, the least recently used first out.
    fi::SampledRuns small(3 * (200 + 4 * sizeof(int)));
    const auto key = [](std::string_view text) {
        fi::TextHash hash;
        hash.add(text);
        return hash;
    };
    for (const std::string_view run : {"a", "b", "c"}) { small.keep(key(run), 1, {1, 2, 3, 4}); }
    expect(small.find(key("a"), 1) != nullptr, "all three fit");
    small.keep(key("d"), 1, {1, 2, 3, 4});
    expect(small.size() == 3 && small.find(key("a"), 1) && !small.find(key("b"), 1) &&
               small.find(key("d"), 1),
           "the least recently used run goes");
    small.keep(key("e"), 1, std::vector<int>(1000, 1));
    expect(small.size() == 3 && !small.find(key("e"), 1), "a run past the whole store is not kept");
}

} // namespace

int main() {
    try {
        test_encoder();
        test_opened_reasoning();
        test_context_limit();
        test_tool_call();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
