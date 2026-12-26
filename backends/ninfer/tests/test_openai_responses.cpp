// Host-only contract tests for the OpenAI Responses adapter. These tests keep request parsing,
// previous_response_id state reconstruction, output encoding, and SSE sequencing independent of
// an Engine instance.

#include "serve/generation_service.h"
#include "serve/openai_responses.h"
#include "serve/structured_output.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = ninfer::serve::RequestJson;
using namespace ninfer::serve;

constexpr char kReasoningSummaryPlaceholder[] =
    "Reasoning summary is not supported. (Ninfer: OpenAI Responses API)";

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

RequestLimits limits() {
    RequestLimits value;
    value.default_max_tokens = 256;
    return value;
}

std::string api_code(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& exception) { return exception.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

ApiError api_error(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& exception) { return exception.error(); } catch (...) {
        return ApiError{.status = 0, .message = "wrong exception"};
    }
    return ApiError{.status = 0, .message = "no exception"};
}

Json parse_event(const std::string& wire) {
    const std::size_t newline = wire.find('\n');
    if (!wire.starts_with("event: ") || newline == std::string::npos || !wire.ends_with("\n\n")) {
        throw std::runtime_error("invalid SSE framing");
    }
    const std::string type   = wire.substr(7, newline - 7);
    const std::string prefix = "data: ";
    if (wire.compare(newline + 1, prefix.size(), prefix) != 0) {
        throw std::runtime_error("missing SSE data field");
    }
    const std::size_t begin = newline + 1 + prefix.size();
    Json payload            = Json::parse(wire.substr(begin, wire.size() - begin - 2));
    if (payload.at("type") != type) { throw std::runtime_error("SSE type mismatch"); }
    return payload;
}

ChatTurn text_turn(ninfer::ChatRole role, std::string text) {
    ChatTurn turn;
    turn.role = role;
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = role == ninfer::ChatRole::Assistant ? "output_text" : "input_text";
    part.text     = std::move(text);
    turn.content.push_back(std::move(part));
    return turn;
}

ChatTurn call_turn(std::initializer_list<std::pair<const char*, const char*>> calls) {
    ChatTurn turn;
    turn.role = ninfer::ChatRole::Assistant;
    for (const auto& [id, name] : calls) {
        turn.tool_calls.push_back(
            ToolCall{.id = id, .name = name, .arguments_json = R"({"value":1})"});
    }
    return turn;
}

StoredOpenAIResponse stored_parent(OpenAIResponseContext context) {
    StoredOpenAIResponse record;
    record.id                = "resp_parent";
    record.session_key       = "responses-session";
    record.response          = Json{{"id", record.id}, {"object", "response"}};
    record.context           = std::move(context);
    record.preserve_thinking = true;
    return record;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                            = "answer";
    outcome.reasoning                       = "thought";
    outcome.prompt_tokens                   = 11;
    outcome.completion_tokens               = 7;
    outcome.reasoning_tokens                = 3;
    outcome.finish_reason                   = ninfer::FinishReason::StopToken;
    outcome.metrics.prefix_cache_hit_tokens = 4;
    return outcome;
}

int test_basic_request_and_resolution() {
    const Json body = {{"model", "qwen3.6-27b"},
                       {"input", "hello"},
                       {"instructions", "be concise"},
                       {"max_output_tokens", 64},
                       {"temperature", 0.3},
                       {"top_p", 0.8},
                       {"post_thinking", Json{{"temperature", 0.2}, {"seed", 7}}},
                       {"reasoning", Json{{"effort", "medium"}}},
                       {"metadata", Json{{"trace", "abc"}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());

    int failures = 0;
    failures += check(request.prompt.model == "qwen3.6-27b", "model parsed");
    failures += check(request.prompt.input_turns.size() == 1 &&
                          request.prompt.input_turns[0].role == ninfer::ChatRole::User &&
                          request.prompt.input_turns[0].content[0].text == "hello",
                      "string input normalized to a user turn");
    failures +=
        check(request.prompt.input_items.size() == 1 &&
                  request.prompt.input_items[0].at("type") == "message" &&
                  request.prompt.input_items[0].at("content")[0].at("type") == "input_text" &&
                  request.prompt.input_items[0].contains("id"),
              "canonical input Item built");
    failures += check(request.prompt.instructions && *request.prompt.instructions == "be concise",
                      "instructions retained outside current input state");
    failures += check(request.requested_max_output_tokens == 64 &&
                          request.prompt.generation.max_tokens == 64,
                      "explicit output budget reaches generation request");
    failures +=
        check(request.prompt.generation.reasoning_effort == RequestedReasoningEffort::Medium,
              "reasoning effort parsed");
    failures += check(request.store && !request.stream && request.parallel_tool_calls,
                      "Responses defaults applied");
    failures += check(request.prompt.generation.post_thinking &&
                          request.prompt.generation.post_thinking->temperature == 0.2 &&
                          request.prompt.generation.post_thinking->seed == 7U,
                      "post_thinking parsed");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_current", true);
    failures += check(resolved.generation.post_thinking.has_value(),
                      "post_thinking survives prompt resolution");
    failures += check(resolved.generation.messages.size() == 2 &&
                          resolved.generation.messages[0].role == ninfer::ChatRole::Developer &&
                          resolved.generation.messages[0].content[0].text == "be concise" &&
                          resolved.generation.messages[1].content[0].text == "hello",
                      "instructions and current input composed in model order");
    failures +=
        check(resolved.session_key == "resp_current" &&
                  resolved.cache_hints.session_key == "resp_current" &&
                  resolved.cache_hints.retention == ninfer::CacheRetentionHint::LiveSession &&
                  resolved.cache_hints.update_session_index,
              "stored root response receives one live Engine session");
    return failures;
}

int test_budgets_and_nonsemantic_hints() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    const OpenAIResponsesCreateRequest omitted =
        parse_openai_responses_create_request(base, limits());
    failures +=
        check(!omitted.requested_max_output_tokens && omitted.prompt.generation.max_tokens == 256,
              "omitted output budget uses the server default without changing its echo");
    for (const int budget : {0, 1, 15}) {
        Json body                 = base;
        body["max_output_tokens"] = budget;
        const OpenAIResponsesCreateRequest parsed =
            parse_openai_responses_create_request(body, limits());
        failures += check(parsed.requested_max_output_tokens == budget &&
                              parsed.prompt.generation.max_tokens == budget,
                          "non-negative output budget accepted");
    }

    // Without --default-max-tokens an omitted budget is derived from the Engine's lane budget; an
    // explicit one never is.
    const RequestLimits derived{.max_context = 4096};
    const OpenAIResponsesCreateRequest derived_omitted =
        parse_openai_responses_create_request(base, derived);
    failures += check(derived_omitted.prompt.generation.derive_output_budget &&
                          derived_omitted.prompt.generation.max_tokens == 4096 &&
                          !derived_omitted.requested_max_output_tokens,
                      "omitted output budget was not marked for the concurrent lane budget");
    Json explicit_budget                 = base;
    explicit_budget["max_output_tokens"] = 64;
    const OpenAIResponsesCreateRequest derived_explicit =
        parse_openai_responses_create_request(explicit_budget, derived);
    failures += check(!derived_explicit.prompt.generation.derive_output_budget &&
                          derived_explicit.prompt.generation.max_tokens == 64,
                      "an explicit output budget was replaced by the derived default");

    Json hints = base;
    hints.update({{"background", false},
                  {"client_metadata", Json{{"session_id", "session-1"}, {"trace", Json::array()}}},
                  {"include", Json::array()},
                  {"max_tool_calls", 0},
                  {"prompt_cache_key", "stable-prefix"},
                  {"prompt_cache_retention", "24h"},
                  {"prompt_cache_options",
                   Json{{"mode", "explicit"}, {"ttl", "30m"}, {"future_hint", true}}},
                  {"safety_identifier", std::string(128, 'x')},
                  {"service_tier", "auto"},
                  {"stream_options", Json{{"include_obfuscation", false}}},
                  {"text", Json{{"format", Json{{"type", "text"}}}, {"verbosity", "medium"}}},
                  {"top_logprobs", 0},
                  {"truncation", "disabled"},
                  {"user", "legacy-user"}});
    const OpenAIResponsesCreateRequest accepted =
        parse_openai_responses_create_request(hints, limits());
    failures += check(accepted.max_tool_calls == 0,
                      "typed nonsemantic hints are accepted without changing generation");

    hints["safety_identifier"] = std::string(129, 'x');
    failures +=
        check(api_error([&] {
                  (void)parse_openai_responses_create_request(hints, limits());
              }).param == "safety_identifier",
              "a safety_identifier over 128 characters is rejected, not thrown past the parser");
    hints["safety_identifier"] = std::string(128, 'x');

    hints["client_metadata"] = nullptr;
    failures += check(parse_openai_responses_create_request(hints, limits()).prompt.model == "m",
                      "null client_metadata is neutral");
    return failures;
}

int test_reasoning_encrypted_content_request() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    Json body       = base;
    body["include"] = Json::array({"reasoning.encrypted_content"});
    const OpenAIResponsesCreateRequest requested =
        parse_openai_responses_create_request(body, limits());
    failures += check(requested.include_reasoning_encrypted_content &&
                          requested.prompt.input_turns.size() == 1 &&
                          requested.prompt.input_turns[0].content[0].text == "hello",
                      "reasoning encrypted content is retained without changing prompt input");

    body["include"] = Json::array();
    failures += check(!parse_openai_responses_create_request(body, limits())
                           .include_reasoning_encrypted_content,
                      "empty include retains the omitted behavior");

    body["include"] = Json::array({"reasoning.encrypted_content",
                                    "reasoning.encrypted_content"});
    failures += check(parse_openai_responses_create_request(body, limits())
                          .include_reasoning_encrypted_content,
                      "duplicate supported include entries are idempotent");

    body["include"] = Json::array({"file_search_call.results"});
    const ApiError unsupported =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(unsupported.status == 400 && unsupported.param == "include" &&
                          unsupported.code == "include_not_supported",
                      "unsupported additional output fields fail precisely");

    body["include"] = Json::array({true});
    const ApiError invalid_entry =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(invalid_entry.status == 400 && invalid_entry.param == "include" &&
                          invalid_entry.message == "include entries must be strings",
                      "include rejects non-string entries");

    body["include"] = "reasoning.encrypted_content";
    const ApiError invalid_shape =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(invalid_shape.status == 400 && invalid_shape.param == "include" &&
                          invalid_shape.message == "include must be an array",
                      "include rejects a non-array value");

    body["include"] = nullptr;
    const ApiError null_shape =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(null_shape.status == 400 && null_shape.param == "include" &&
                          null_shape.message == "include must be an array",
                      "include rejects null when the field is present");
    return failures;
}

int test_typed_items_and_cache_markers() {
    const Json body = {
        {"model", "m"},
        {"input",
         Json::array(
             {Json{{"id", "rs_1"},
                   {"type", "reasoning"},
                   {"summary", Json::array()},
                   {"content",
                    Json::array({Json{{"type", "reasoning_text"}, {"text", "use tools"}}})}},
              Json{{"id", "fc_1"},
                   {"type", "function_call"},
                   {"call_id", "call_1"},
                   {"name", "weather"},
                   {"arguments", R"({"city":"Paris"})"}},
              Json{{"id", "fco_1"},
                   {"type", "function_call_output"},
                   {"call_id", "call_1"},
                   {"output",
                    Json::array({Json{{"type", "input_text"},
                                      {"text", "20C"},
                                      {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}},
                                 Json{{"type", "input_image"},
                                      {"image_url", "data:image/png;base64,AA=="},
                                      {"detail", "low"}},
                                 Json{{"type", "input_video"},
                                      {"video_url", "data:video/mp4;base64,AA=="}}})}},
              Json{{"id", "msg_refusal"},
                   {"type", "message"},
                   {"role", "assistant"},
                   {"status", "incomplete"},
                   {"phase", "commentary"},
                   {"content",
                    Json::array({Json{{"type", "refusal"}, {"refusal", "cannot answer that"}}})}},
              Json{{"id", "msg_1"},
                   {"type", "message"},
                   {"role", "user"},
                   {"content", Json::array({Json{
                                   {"type", "input_text"},
                                   {"text", "describe"},
                                   {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}})}}})}};

    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.prompt.input_turns.size() == 4 &&
                          request.prompt.input_turns[0].role == ninfer::ChatRole::Assistant &&
                          request.prompt.input_turns[0].reasoning_content == "use tools" &&
                          request.prompt.input_turns[0].tool_calls.size() == 1,
                      "reasoning and function call form one assistant turn");
    failures += check(request.prompt.input_turns[1].role == ninfer::ChatRole::Tool &&
                          request.prompt.input_turns[1].content.size() == 3 &&
                          request.prompt.input_turns[1].content[0].cache_boundary_after &&
                          request.prompt.input_turns[1].content[0].cache_boundary_after->kind ==
                              ninfer::PromptCacheMarkerKind::SharedStablePrefix &&
                          request.prompt.input_turns[1].content[1].kind == ContentKind::Image &&
                          request.prompt.input_turns[1].content[1].image_detail ==
                              ninfer::ImageDetail::Low &&
                          request.prompt.input_turns[1].content[2].kind == ContentKind::Video,
                      "typed multimodal tool output and explicit cache marker preserved");
    Json unknown_detail = body;
    unknown_detail["input"][2]["output"][1]["detail"] = "original";
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(unknown_detail, limits());
                      }).code == "image_detail_not_supported",
                      "an unknown input_image detail was accepted");
    RequestLimits lenient        = limits();
    lenient.lenient_image_detail = true;
    const auto lenient_request   = parse_openai_responses_create_request(unknown_detail, lenient);
    failures += check(lenient_request.prompt.input_turns[1].content[1].image_detail ==
                          ninfer::ImageDetail::Auto,
                      "--lenient-image-detail did not read an unknown input_image detail as auto");
    failures += check(request.prompt.input_turns[2].role == ninfer::ChatRole::Assistant &&
                          request.prompt.input_turns[2].content[0].text == "cannot answer that" &&
                          request.prompt.input_items[3].at("status") == "incomplete" &&
                          request.prompt.input_items[3].at("phase") == "commentary",
                      "refusal text and harmless assistant metadata are accepted");
    failures += check(request.prompt.input_turns[3].content[0].cache_boundary_after &&
                          request.prompt.input_turns[3].content[0].cache_boundary_after->kind ==
                              ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                      "message cache marker preserved");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_typed", true);
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[1].tool_call_id == "call_1",
                      "typed Items survive call-graph normalization");
    const ninfer::PromptInput translated = to_prompt_input(
        resolved.generation, ResolvedPromptSemantics{}, [](const ContentPart& part) {
            ninfer::OwnedMedia media;
            media.kind  = part.kind == ContentKind::Image ? ninfer::MediaKind::Image
                                                          : ninfer::MediaKind::Video;
            media.bytes = {1};
            return media;
        });
    failures += check(translated.context_cache.markers.size() == 2 &&
                          translated.context_cache.markers[0].kind ==
                              ninfer::PromptCacheMarkerKind::SharedStablePrefix &&
                          translated.context_cache.markers[0].location ==
                              ninfer::PromptCacheMarkerLocation::MessagePartBoundary &&
                          translated.context_cache.markers[1].kind ==
                              ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                      "Responses breakpoints become shared Engine part boundaries");
    return failures;
}

int test_contiguous_assistant_items() {
    const Json body = {
        {"model", "m"},
        {"input", Json::array({Json{{"id", "msg_user"},
                                    {"type", "message"},
                                    {"role", "user"},
                                    {"content", "Inspect the file"}},
                               Json{{"id", "msg_preamble"},
                                    {"type", "message"},
                                    {"role", "assistant"},
                                    {"status", "incomplete"},
                                    {"phase", "commentary"},
                                    {"content", Json::array({Json{{"type", "output_text"},
                                                                  {"text", "Let me check:"},
                                                                  {"prompt_cache_breakpoint",
                                                                   Json{{"mode", "explicit"}}}}})}},
                               Json{{"id", "fc_read"},
                                    {"type", "function_call"},
                                    {"call_id", "call_read"},
                                    {"name", "read_file"},
                                    {"arguments", R"({"path":"a"})"}},
                               Json{{"id", "fco_read"},
                                    {"type", "function_call_output"},
                                    {"call_id", "call_read"},
                                    {"output", "contents"}},
                               Json{{"id", "msg_continue"},
                                    {"type", "message"},
                                    {"role", "user"},
                                    {"content", "Continue"}}})}};

    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.prompt.input_turns.size() == 4,
                      "contiguous assistant message and call created an extra turn");
    const ChatTurn& assistant = request.prompt.input_turns[1];
    failures +=
        check(assistant.role == ninfer::ChatRole::Assistant && assistant.content.size() == 1 &&
                  assistant.content[0].text == "Let me check:" &&
                  assistant.content[0].cache_boundary_after &&
                  assistant.content[0].cache_boundary_after->kind ==
                      ninfer::PromptCacheMarkerKind::SharedStablePrefix &&
                  assistant.tool_calls.size() == 1 && assistant.tool_calls[0].id == "call_read",
              "assistant preamble, cache marker and function call were not coalesced");
    failures += check(request.prompt.input_turns[2].role == ninfer::ChatRole::Tool &&
                          request.prompt.input_turns[2].tool_call_id == "call_read",
                      "function result did not end the assistant Item group");
    failures += check(request.prompt.input_items.size() == 5 &&
                          request.prompt.input_items[1].at("id") == "msg_preamble" &&
                          request.prompt.input_items[1].at("phase") == "commentary" &&
                          request.prompt.input_items[2].at("type") == "function_call",
                      "semantic grouping changed canonical Responses Item order or metadata");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_grouped", true);
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[1].content.size() == 1 &&
                          resolved.generation.messages[1].tool_calls.size() == 1,
                      "call-graph normalization split the coalesced assistant turn");
    return failures;
}

bool same_assistant_turn(const ChatTurn& left, const ChatTurn& right) {
    if (left.role != ninfer::ChatRole::Assistant || right.role != ninfer::ChatRole::Assistant ||
        left.reasoning_content != right.reasoning_content ||
        left.content.size() != right.content.size() ||
        left.tool_calls.size() != right.tool_calls.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.content.size(); ++index) {
        if (left.content[index].kind != right.content[index].kind ||
            left.content[index].type_raw != right.content[index].type_raw ||
            left.content[index].text != right.content[index].text ||
            left.content[index].cache_boundary_after != right.content[index].cache_boundary_after) {
            return false;
        }
    }
    for (std::size_t index = 0; index < left.tool_calls.size(); ++index) {
        if (left.tool_calls[index].id != right.tool_calls[index].id ||
            left.tool_calls[index].name != right.tool_calls[index].name ||
            left.tool_calls[index].arguments_json != right.tool_calls[index].arguments_json) {
            return false;
        }
    }
    return true;
}

// The value this server writes for a reasoning Item's raw text.
std::string mirrored(const std::string& reasoning) {
    return std::string(kReasoningMirror) + reasoning;
}

int test_response_output_history_round_trip() {
    const OpenAIResponsesCreateRequest source = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "Inspect both files"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"reasoning", Json{{"effort", "low"}, {"summary", "auto"}}},
             {"store", false}},
        limits());
    GenerationOutcome outcome;
    outcome.reasoning     = "I should inspect both paths.";
    outcome.text          = "Let me check:";
    outcome.finish_reason = ninfer::FinishReason::StopToken;
    outcome.tool_calls.push_back(ninfer::GeneratedToolCall{
        .name = "Edit",
        .arguments_json =
            R"({"file_path":"/tmp/probe.cpp","old_string":"old","new_string":"new"})"});
    outcome.tool_calls.push_back(
        ninfer::GeneratedToolCall{.name = "read_file", .arguments_json = R"({"path":"b"})"});
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_round_trip", 1, source, {}, outcome);

    Json input = Json::array(
        {Json{{"type", "message"}, {"role", "user"}, {"content", "Inspect both files"}}});
    for (const Json& item : built.output_items) { input.push_back(item); }
    for (const Json& item : built.output_items) {
        if (item.at("type") == "function_call") {
            input.push_back(Json{{"type", "function_call_output"},
                                 {"call_id", item.at("call_id")},
                                 {"output", "contents"}});
        }
    }
    input.push_back(Json{{"type", "message"}, {"role", "user"}, {"content", "Continue"}});
    Json plain_input = input;
    // As Codex returns it: without the raw text.
    Json mirror_input = input;
    for (Json& item : plain_input) {
        if (item.at("type") == "reasoning") { item.erase("encrypted_content"); }
    }
    for (Json& item : mirror_input) {
        if (item.at("type") == "reasoning") { item.erase("content"); }
    }
    const OpenAIResponsesCreateRequest replay = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", input},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"store", false}},
        limits());
    const OpenAIResponsesCreateRequest plain_replay = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", std::move(plain_input)}, {"store", false}}, limits());
    const OpenAIResponsesCreateRequest mirror_replay = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", std::move(mirror_input)}, {"store", false}}, limits());

    int failures = 0;
    failures += check(
        mirror_replay.prompt.input_turns.size() == 5 &&
            same_assistant_turn(mirror_replay.prompt.input_turns[1],
                                plain_replay.prompt.input_turns[1]) &&
            mirror_replay.prompt.input_items.at(1).at("content") ==
                plain_replay.prompt.input_items.at(1).at("content"),
        "a reasoning Item with only this server's encrypted_content lost its text");
    failures += check(
        built.output_history.size() == 1 && replay.prompt.input_turns.size() == 5 &&
            built.output_items[0].at("encrypted_content") == mirrored(outcome.reasoning) &&
            same_assistant_turn(replay.prompt.input_turns[1], built.output_history[0]) &&
            same_assistant_turn(replay.prompt.input_turns[1], plain_replay.prompt.input_turns[1]),
        "Reasoning Items did not round-trip without changing prompt or cache semantics");
    const auto edit_item =
        std::find_if(built.output_items.begin(), built.output_items.end(), [](const Json& item) {
            return item.at("type") == "function_call" && item.at("name") == "Edit";
        });
    failures += check(
        edit_item != built.output_items.end() &&
            !Json::parse(edit_item->at("arguments").get<std::string>()).contains("replace_all"),
        "Responses output changed an omitted optional tool argument");

    GenerationOutcome incomplete;
    incomplete.reasoning     = "unfinished reasoning";
    incomplete.finish_reason = ninfer::FinishReason::OutputLimit;
    const BuiltOpenAIResponse reasoning_only =
        make_openai_response_object("resp_reasoning_only", 1, source, {}, incomplete);
    const Json reasoning_replay = {
        {"model", "m"},
        {"input",
         Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "Start"}},
                      reasoning_only.output_items[0],
                      Json{{"type", "message"}, {"role", "user"}, {"content", "Continue"}}})}};
    const OpenAIResponsesCreateRequest parsed_reasoning =
        parse_openai_responses_create_request(reasoning_replay, limits());
    failures += check(reasoning_only.output_history.size() == 1 &&
                          parsed_reasoning.prompt.input_turns.size() == 3 &&
                          same_assistant_turn(parsed_reasoning.prompt.input_turns[1],
                                              reasoning_only.output_history[0]),
                      "reasoning-only incomplete output could not be replayed");
    return failures;
}

int test_assistant_item_boundaries_and_errors() {
    const Json first  = Json{{"type", "message"}, {"role", "assistant"}, {"content", "first "}};
    const Json second = Json{{"type", "message"}, {"role", "assistant"}, {"content", "second"}};
    const OpenAIResponsesCreateRequest grouped = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input",
              Json::array({first, second,
                           Json{{"type", "message"}, {"role", "user"}, {"content", "boundary"}},
                           first,
                           Json{{"type", "message"}, {"role", "user"}, {"content", "done"}}})}},
        limits());
    int failures = 0;
    failures += check(grouped.prompt.input_turns.size() == 4 &&
                          grouped.prompt.input_turns[0].content.size() == 2 &&
                          grouped.prompt.input_turns[0].content[0].text == "first " &&
                          grouped.prompt.input_turns[0].content[1].text == "second" &&
                          grouped.prompt.input_turns[2].content.size() == 1,
                      "assistant content Items were not grouped or user boundary was ignored");

    const Json reasoning =
        Json{{"type", "reasoning"},
             {"content", Json::array({Json{{"type", "reasoning_text"}, {"text", "thought"}}})}};
    const Json call = Json{
        {"type", "function_call"}, {"call_id", "call_1"}, {"name", "lookup"}, {"arguments", "{}"}};
    // The history keeps the names a model wrote.
    Json written                                = call;
    written["name"]                             = "functions.look up";
    const OpenAIResponsesCreateRequest replayed = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", Json::array({written, Json{{"type", "function_call_output"},
                                                  {"call_id", "call_1"},
                                                  {"output", "done"}}})}},
        limits());
    failures +=
        check(replayed.prompt.input_turns.at(0).tool_calls.at(0).name == "functions.look up" &&
                  replayed.prompt.input_items.at(0).at("name") == "functions.look up",
              "a replayed function_call name was refused");
    const OpenAIResponsesCreateRequest bare_reasoning = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input",
              Json::array({Json{{"type", "reasoning"}, {"summary", Json::array()}}, first})}},
        limits());
    failures += check(bare_reasoning.prompt.input_turns.size() == 1,
                      "reasoning Item without optional content is accepted");
    const auto rejected = [&](Json input) {
        return api_error([&] {
            (void)parse_openai_responses_create_request(
                Json{{"model", "m"}, {"input", std::move(input)}}, limits());
        });
    };
    // Reasoning after content, and a second reasoning Item, join the turn's reasoning in order: a
    // streamed response whose model reasoned after its content returns them that way.
    const OpenAIResponsesCreateRequest late_reasoning = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", Json::array({reasoning, first, reasoning, second})}},
        limits());
    failures += check(late_reasoning.prompt.input_turns.size() == 1 &&
                          late_reasoning.prompt.input_turns[0].reasoning_content ==
                              "thoughtthought" &&
                          late_reasoning.prompt.input_turns[0].content.size() == 2 &&
                          late_reasoning.prompt.input_turns[0].content[1].text == "second",
                      "reasoning after assistant content did not join the turn in order");
    const ApiError content_after_call = rejected(Json::array({call, first}));
    failures += check(content_after_call.code == "invalid_assistant_history" &&
                          content_after_call.message.find(
                              "assistant message content cannot follow function_call Items") !=
                              std::string::npos,
                      "assistant content after calls was silently reordered");
    RequestLimits lenient                     = limits();
    lenient.lenient_assistant_history         = true;
    const OpenAIResponsesCreateRequest joined = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", Json::array({reasoning, call, first, reasoning,
                                    Json{{"type", "function_call_output"},
                                         {"call_id", "call_1"},
                                         {"output", "ok"}}})}},
        lenient);
    failures += check(joined.prompt.input_turns.size() == 2 &&
                          joined.prompt.input_turns[0].tool_calls.size() == 1 &&
                          joined.prompt.input_turns[0].content.size() == 1 &&
                          joined.prompt.input_turns[0].content[0].text == "first " &&
                          joined.prompt.input_turns[0].reasoning_content == "thought\n\nthought",
                      "--lenient-assistant-history did not join text and reasoning after calls");
    const OpenAIResponsesCreateRequest two_reasoning = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", Json::array({reasoning, reasoning})}}, limits());
    failures += check(two_reasoning.prompt.input_turns.size() == 1 &&
                          two_reasoning.prompt.input_turns[0].reasoning_content == "thoughtthought",
                      "a second reasoning Item overwrote the first");
    return failures;
}

int test_reasoning_metadata_replay() {
    const Json summary     = Json::array({Json{{"type", "summary_text"}, {"text", "display"}}});
    const Json message     = {{"role", "assistant"}, {"content", "visible"}};
    const Json user        = {{"role", "user"}, {"content", "continue"}};
    const ChatTurn visible = text_turn(ninfer::ChatRole::Assistant, "visible");
    RequestLimits lenient  = limits();
    lenient.lenient_assistant_history = true;
    int failures                      = 0;
    for (const Json& meta :
         {Json{{"type", "reasoning"}, {"summary", summary}},
          Json{{"type", "reasoning"}, {"encrypted_content", "opaque"}},
          Json{{"type", "reasoning"},
               {"content", nullptr},
               {"summary", summary},
               {"encrypted_content", "opaque"}},
          Json{{"type", "reasoning"}, {"content", Json::array()}, {"summary", summary}}}) {
        const Json body = {{"model", "m"}, {"input", Json::array({meta, message, user})}};
        const auto error =
            api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
        failures += check(error.status == 400 && error.code == "reasoning_content_not_supported",
                          "strict history accepted reasoning metadata without raw text");

        const auto replay = parse_openai_responses_create_request(body, lenient);
        const auto count  = parse_openai_responses_input_tokens_request(body, lenient);
        failures += check(replay.prompt.input_turns.size() == 2 && count.input_turns.size() == 2 &&
                              same_assistant_turn(replay.prompt.input_turns[0], visible) &&
                              same_assistant_turn(count.input_turns[0], visible),
                          "reasoning metadata changed the prompt or token counting input");
        const auto& saved = replay.prompt.input_items.at(0);
        failures +=
            check(saved.at("type") == "reasoning" && saved.at("content").empty() &&
                      saved.at("summary") == meta.value("summary", Json::array()) &&
                      saved.value("encrypted_content", "") == meta.value("encrypted_content", ""),
                  "replay lost reasoning metadata in the canonical input");
    }

    const Json raw = {
        {"type", "reasoning"},
        {"content", Json::array({Json{{"type", "reasoning_text"}, {"text", "raw"}}})}};
    const Json call = {
        {"type", "function_call"}, {"call_id", "call_1"}, {"name", "lookup"}, {"arguments", "{}"}};
    const Json result = {
        {"type", "function_call_output"}, {"call_id", "call_1"}, {"output", "answer"}};
    const Json meta   = {{"type", "reasoning"}, {"summary", summary}};
    const auto replay = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", Json::array({raw, message, call, meta, result})}}, lenient);
    const auto& turns = replay.prompt.input_turns;
    failures +=
        check(turns.size() == 2 && turns[0].reasoning_content == "raw" &&
                  turns[0].tool_calls.size() == 1 && turns[0].tool_calls[0].id == "call_1" &&
                  turns[1].tool_call_id == "call_1" && turns[1].content.at(0).text == "answer",
              "metadata after a call added a separator or changed the tool interaction");

    const Json invalid = {{"type", "reasoning"}, {"summary", summary}, {"content", summary}};
    const auto error   = api_error([&] {
        (void)parse_openai_responses_create_request(
            Json{{"model", "m"}, {"input", Json::array({invalid, message})}}, lenient);
    });
    failures += check(error.status == 400, "lenient history accepted a summary as reasoning_text");
    return failures;
}

int test_tools_and_effective_subset() {
    const Json weather = {{"type", "function"},
                          {"name", "weather"},
                          {"description", "Get weather"},
                          {"parameters", Json{{"type", "object"}}},
                          {"strict", false}};
    const Json clock   = {{"type", "function"},
                          {"name", "clock"},
                          {"allowed_callers", Json::array({"direct"})},
                          {"defer_loading", false}};
    const Json body    = {
        {"model", "m"},
        {"input", "time"},
        {"tools", Json::array({weather, clock})},
        {"tool_choice",
            Json{{"type", "allowed_tools"},
                 {"mode", "auto"},
                 {"tools", Json::array({Json{{"type", "function"}, {"name", "clock"}}})}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.tools.size() == 2 && request.prompt.generation.tools.size() == 1 &&
                          request.prompt.generation.tools[0].name == "clock",
                      "wire tool list and effective callable subset remain distinct");

    Json none           = body;
    none["tool_choice"] = "none";
    const OpenAIResponsesCreateRequest disabled =
        parse_openai_responses_create_request(none, limits());
    failures += check(disabled.prompt.generation.tool_choice.mode == ToolChoiceMode::None &&
                          !disabled.prompt.generation.uses_tools(),
                      "tool_choice none disables generation tools without deleting their echo");

    Json named           = body;
    named["tool_choice"] = Json{{"type", "function"}, {"name", "clock"}};
    const OpenAIResponsesCreateRequest forced =
        parse_openai_responses_create_request(named, limits());
    failures += check(forced.prompt.generation.tool_choice.forced_name == "clock" &&
                          forced.prompt.generation.tools.size() == 2,
                      "named tool_choice did not force the function it names");

    named["tool_choice"] = Json{{"type", "function"}, {"name", "missing"}};
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(named, limits());
                      }).code == "invalid_tool_choice",
                      "named tool_choice accepted a function absent from tools");

    Json required           = body;
    required["tool_choice"] = "required";
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(required, limits());
                      }).code == "tool_choice_not_supported",
                      "required over several tools stays rejected");
    required["tools"] = Json::array({clock});
    const OpenAIResponsesCreateRequest required_single =
        parse_openai_responses_create_request(required, limits());
    failures += check(required_single.prompt.generation.tool_choice.forced_name == "clock",
                      "required over a single callable tool did not force it");

    Json allowed_required                   = body;
    allowed_required["tool_choice"]["mode"] = "required";
    const OpenAIResponsesCreateRequest one_allowed =
        parse_openai_responses_create_request(allowed_required, limits());
    failures += check(one_allowed.prompt.generation.tool_choice.forced_name == "clock",
                      "allowed_tools narrowed to one function did not force it");

    const Json ordered = Json::parse(
        R"({"model":"m","input":"probe","tools":[{"type":"function","name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}]})");
    const OpenAIResponsesCreateRequest ordered_request =
        parse_openai_responses_create_request(ordered, limits());
    const ninfer::PromptInput ordered_prompt =
        to_prompt_input(ordered_request.prompt.generation, ResolvedPromptSemantics{}, {});
    failures += check(
        ordered_prompt.options.tool_jsons.size() == 1 &&
            ordered_prompt.options.tool_jsons.front() ==
                R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}},"strict":false}})",
        "OpenAI Responses changed tool-schema member order before PromptInput");
    return failures;
}

int test_namespace_tools() {
    const Json clock_namespace = {
        {"type", "namespace"},
        {"name", "mcp__clock"},
        {"description", "Clock service"},
        {"tools", Json::array({Json{{"type", "function"},
                                    {"name", "now"},
                                    {"description", "Read the current time"},
                                    {"parameters", Json{{"type", "object"}}},
                                    {"strict", false},
                                    {"allowed_callers", Json::array({"direct"})},
                                    {"defer_loading", false}}})}};
    const Json weather_namespace = {
        {"type", "namespace"},
        {"name", "mcp__weather"},
        {"description", "Weather service"},
        {"tools", Json::array({Json{{"type", "function"}, {"name", "now"}}})}};
    const Json body = {{"model", "m"},
                       {"input", "time"},
                       {"tools", Json::array({clock_namespace, weather_namespace})},
                       {"tool_choice", Json{{"type", "allowed_tools"},
                                            {"mode", "auto"},
                                            {"tools", Json::array({Json{{"type", "function"},
                                                                        {"namespace", "mcp__clock"},
                                                                        {"name", "now"}}})}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());

    int failures = 0;
    failures += check(request.tools.size() == 2 && request.tools[0].at("type") == "namespace" &&
                          request.tools[0].at("tools")[0].at("name") == "now",
                      "wire namespace grouping is retained in the response echo");
    failures += check(request.prompt.generation.tools.size() == 1 &&
                          request.prompt.generation.tools[0].name == "mcp__clock__now" &&
                          request.prompt.generation.tools[0].description ==
                              "Clock service\n\nRead the current time",
                      "allowed namespace function lowers to one Engine tool with shared context");
    failures +=
        check(request.tool_identities.at("mcp__clock__now").name == "now" &&
                  request.tool_identities.at("mcp__clock__now").wire_namespace == "mcp__clock",
              "Engine identity has an explicit reversible wire mapping");

    GenerationOutcome outcome;
    outcome.finish_reason = ninfer::FinishReason::StopToken;
    outcome.tool_calls.push_back(ninfer::GeneratedToolCall{
        .name = "mcp__clock__now", .arguments_json = R"({"timezone":"UTC"})"});
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_namespace", 1, request, {}, outcome);
    const Json& output = built.body.at("output").at(0);
    failures += check(output.at("name") == "now" && output.at("namespace") == "mcp__clock" &&
                          built.output_history[0].tool_calls[0].name == "mcp__clock__now",
                      "terminal response restores wire identity while stored history stays flat");

    OpenAIResponsesCreateRequest stream_request = request;
    stream_request.stream                       = true;
    OpenAIResponsesEventStream stream("resp_namespace_stream", 1, stream_request, {});
    (void)stream.start();
    const OpenAIResponsesStreamFinish streamed = stream.finish(outcome);
    bool saw_added                             = false;
    bool saw_done                              = false;
    bool saw_item_done                         = false;
    for (const std::string& wire : streamed.events_before_terminal) {
        const Json event = parse_event(wire);
        if (event.at("type") == "response.output_item.added" &&
            event.at("item").at("type") == "function_call") {
            saw_added = event.at("item").at("name") == "now" &&
                        event.at("item").at("namespace") == "mcp__clock";
        } else if (event.at("type") == "response.function_call_arguments.done") {
            saw_done = event.at("name") == "now" && event.at("namespace") == "mcp__clock";
        } else if (event.at("type") == "response.output_item.done" &&
                   event.at("item").at("type") == "function_call") {
            saw_item_done = event.at("item").at("name") == "now" &&
                            event.at("item").at("namespace") == "mcp__clock";
        }
    }
    failures += check(saw_added && saw_done && saw_item_done,
                      "every named SSE function-call event restores the namespace identity");

    const Json history = {
        {"model", "m"},
        {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "time"}},
                               Json{{"type", "function_call"},
                                    {"call_id", "call_clock"},
                                    {"namespace", "mcp__clock"},
                                    {"name", "now"},
                                    {"arguments", "{}"}},
                               Json{{"type", "function_call_output"},
                                    {"call_id", "call_clock"},
                                    {"namespace", "mcp__clock"},
                                    {"name", "now"},
                                    {"output", "12:00"}}})}};
    const OpenAIResponsesCreateRequest replay =
        parse_openai_responses_create_request(history, limits());
    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(replay.prompt, store, "resp_replay", true);
    failures += check(resolved.generation.messages[1].tool_calls[0].name == "mcp__clock__now" &&
                          resolved.generation.messages[2].tool_result_name == "mcp__clock__now" &&
                          replay.prompt.input_items[1].at("namespace") == "mcp__clock" &&
                          replay.prompt.input_items[2].at("namespace") == "mcp__clock",
                      "stateless namespaced call history validates and preserves wire identity");

    Json mismatch                = history;
    mismatch["input"][2]["name"] = "later";
    const OpenAIResponsesCreateRequest mismatched =
        parse_openai_responses_create_request(mismatch, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(mismatched.prompt, store,
                                                                "resp_mismatch", true);
                      }) == "invalid_tool_history",
                      "tool output identity must agree with its call_id");

    store.put(stored_parent(append_openai_response_context(
        {}, {text_turn(ninfer::ChatRole::User, "time"),
             call_turn({{"call_stored_clock", "mcp__clock__now"}})})));
    const OpenAIResponsesCreateRequest stored_replay = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"previous_response_id", "resp_parent"},
             {"input", Json::array({Json{{"type", "function_call_output"},
                                         {"call_id", "call_stored_clock"},
                                         {"namespace", "mcp__clock"},
                                         {"name", "now"},
                                         {"output", "12:00"}}})}},
        limits());
    const OpenAIResponsesResolvedPrompt stored_resolved =
        resolve_openai_responses_prompt(stored_replay.prompt, store, "resp_stored_replay", true);
    failures +=
        check(stored_resolved.generation.messages.back().tool_call_id == "call_stored_clock" &&
                  stored_resolved.generation.messages.back().tool_result_name == "mcp__clock__now",
              "namespaced tool result validates against previous_response_id history");

    Json collision           = body;
    collision["tool_choice"] = "auto";
    collision["tools"].push_back(Json{{"type", "function"}, {"name", "mcp__clock__now"}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(collision, limits());
                      }) == "duplicate_tool_name",
                      "plain and namespaced Engine identities cannot collide");

    Json nested_custom                 = body;
    nested_custom["tool_choice"]       = "auto";
    nested_custom["tools"][0]["tools"] = Json::array({Json{{"type", "custom"}, {"name", "raw"}}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(nested_custom, limits());
                      }) == "tool_type_not_supported",
                      "namespace custom tools remain explicitly unsupported");

    // Hosted tools are dropped rather than rejected on this endpoint too.
    Json hosted           = body;
    hosted["tool_choice"] = "auto";
    hosted["tools"]       = Json::array({Json{{"type", "web_search"}},
                                         Json{{"type", "function"}, {"name", "weather"}}});
    const auto hosted_parsed = parse_openai_responses_create_request(hosted, limits());
    failures += check(hosted_parsed.prompt.generation.tools.size() == 1 &&
                          hosted_parsed.prompt.generation.tools[0].name == "weather",
                      "responses drops a hosted tool and keeps the function tool");

    // parallel_tool_calls=false parses and is carried down to the generation request, which trims
    // the finished response to a single call.
    Json sequential                        = body;
    sequential["tool_choice"]              = "auto";
    sequential["parallel_tool_calls"]      = false;
    const auto sequential_parsed           = parse_openai_responses_create_request(sequential, limits());
    failures += check(!sequential_parsed.parallel_tool_calls &&
                          !sequential_parsed.prompt.generation.parallel_tool_calls,
                      "responses accepts parallel_tool_calls=false and propagates it");

    Json oversized           = body;
    oversized["tool_choice"] = "auto";
    oversized["tools"] =
        Json::array({Json{{"type", "namespace"},
                          {"name", std::string(kMaximumToolNameLength, 'n')},
                          {"tools", Json::array({Json{{"type", "function"}, {"name", "tool"}}})}}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(oversized, limits());
                      }) == "invalid_tool_name",
                      "flattened identities must fit the Engine tool-name contract");
    return failures;
}

int test_explicit_rejections() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    Json value     = base;
    value["tools"] = Json::array({Json{{"type", "function"}, {"name", "f"}, {"strict", true}}});
    const auto strict = parse_openai_responses_create_request(value, limits());
    failures += check(strict.prompt.generation.tools.at(0).strict,
                      "a strict function lost its strict flag");
    failures +=
        check(api_code([&] {
                  (void)drop_unavailable_constraints(strict.prompt.generation, false, false);
              }) == "strict_tools_not_supported",
              "a strict function ran unenforced on a server without grammar masks");

    value          = base;
    value["tools"] = Json::array({Json{{"type", "function"}, {"name", "f"}, {"async", false}}});
    failures += check(
        api_code([&] { (void)parse_openai_responses_create_request(value, limits()); }).empty(),
        "async:false is the neutral synchronous function contract");
    value["tools"][0]["async"] = true;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "async_tools_not_supported",
                      "async:true function tools are rejected explicitly");

    value          = base;
    value["input"] = Json::array(
        {Json{{"role", "user"}, {"content", "hi"}},
         Json{{"type", "function_call"},
              {"call_id", "call_1"},
              {"name", "f"},
              {"arguments", "{}"},
              {"async", false}},
         Json{{"type", "function_call_output"}, {"call_id", "call_1"}, {"output", "ok"}}});
    value["tools"] = Json::array({Json{{"type", "function"}, {"name", "f"}}});
    failures += check(
        api_code([&] { (void)parse_openai_responses_create_request(value, limits()); }).empty(),
        "a replayed synchronous function_call is accepted");
    value["input"][1]["async"] = true;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "async_tools_not_supported",
                      "a replayed asynchronous function_call is rejected explicitly");

    value                    = base;
    value["access_programs"] = Json{{"cyber", "standard"}};
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "access_programs_not_supported",
                      "access_programs is a recognized but unsupported request field");
    value["access_programs"] = nullptr;
    failures += check(
        api_code([&] { (void)parse_openai_responses_create_request(value, limits()); }).empty(),
        "null access_programs is accepted");

    value         = base;
    value["text"]         = Json{{"format", Json{{"type", "json_schema"},
                                                 {"name", "answer"},
                                                 {"strict", true},
                                                 {"schema", Json{{"type", "object"}}}}}};
    const auto structured = parse_openai_responses_create_request(value, limits());
    failures += check(structured.prompt.generation.structured_output.kind ==
                              ninfer::StructuredOutputKind::JsonSchema &&
                          structured.prompt.generation.structured_output.strict &&
                          structured.prompt.text_format.at("type") == "json_schema",
                      "Responses schema retained with strict mode");
    value["text"] = Json{{"format", Json{{"type", "json_schema"}}}};
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "invalid_response_format",
                      "structured output is rejected explicitly");

    value               = base;
    value["background"] = true;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "background_not_supported",
                      "background execution is rejected explicitly");

    value                 = base;
    value["conversation"] = "conv_1";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "conversations_not_supported",
                      "unavailable platform state is rejected explicitly");

    value               = base;
    value["truncation"] = "auto";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "truncation_not_supported",
                      "lossy server truncation is rejected explicitly");

    value                  = base;
    value["made_up_field"] = 1;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "unknown_parameter",
                      "unknown request parameter is rejected");

    for (const Json invalid : {Json("trace"), Json::array(), Json(7)}) {
        value                    = base;
        value["client_metadata"] = invalid;
        failures += check(api_code([&] {
                              (void)parse_openai_responses_create_request(value, limits());
                          }) == "invalid_type",
                          "client_metadata rejects malformed top-level shapes");
    }
    return failures;
}

int test_previous_response_call_graph() {
    OpenAIResponsesStore store(16, 1ULL << 20);
    const OpenAIResponseContext context =
        append_openai_response_context({}, {text_turn(ninfer::ChatRole::User, "run both"),
                                            call_turn({{"call_a", "alpha"}, {"call_b", "beta"}})});
    store.put(stored_parent(context));

    const Json reordered_body = {
        {"model", "m"},
        {"previous_response_id", "resp_parent"},
        {"input",
         Json::array(
             {Json{{"type", "function_call_output"}, {"call_id", "call_b"}, {"output", "B"}},
              Json{{"type", "function_call_output"}, {"call_id", "call_a"}, {"output", "A"}}})}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(reordered_body, limits());
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_child", true);
    int failures = 0;
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[2].tool_call_id == "call_a" &&
                          resolved.generation.messages[3].tool_call_id == "call_b",
                      "complete tool results are normalized to declaration order");
    failures += check(resolved.session_key == "responses-session" &&
                          resolved.generation.preserve_thinking == true &&
                          !resolved.preserve_thinking_semantic_change,
                      "parent continuation inherits session and prompt semantics");

    const OpenAIResponsesResolvedPrompt disposable =
        resolve_openai_responses_prompt(request.prompt, store, "resp_disposable", false);
    failures +=
        check(disposable.session_key == "responses-session" &&
                  disposable.cache_hints.retention == ninfer::CacheRetentionHint::Disposable &&
                  !disposable.cache_hints.update_session_index,
              "store=false consumes parent session without advancing it");

    Json partial     = reordered_body;
    partial["input"] = Json::array(
        {Json{{"type", "function_call_output"}, {"call_id", "call_b"}, {"output", "B"}}});
    const OpenAIResponsesCreateRequest invalid =
        parse_openai_responses_create_request(partial, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(invalid.prompt, store,
                                                                "resp_invalid", true);
                      }) == "invalid_tool_history",
                      "non-prefix partial tool results are rejected");

    Json repeated = reordered_body;
    repeated["input"].push_back(repeated["input"].front());
    const OpenAIResponsesCreateRequest repeated_request =
        parse_openai_responses_create_request(repeated, limits());
    const ApiError repeated_error = api_error([&] {
        (void)resolve_openai_responses_prompt(repeated_request.prompt, store, "resp_repeated",
                                              true);
    });
    failures += check(repeated_error.code == "invalid_tool_history" &&
                          repeated_error.message.starts_with("duplicate function_call_output"),
                      "a second result of one call is rejected");

    Json unknown     = reordered_body;
    unknown["input"] = Json::array(
        {Json{{"type", "function_call_output"}, {"call_id", "call_unknown"}, {"output", "x"}}});
    const OpenAIResponsesCreateRequest unknown_request =
        parse_openai_responses_create_request(unknown, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(unknown_request.prompt, store,
                                                                "resp_unknown", true);
                      }) == "invalid_tool_history",
                      "unknown tool result call_id is rejected");

    OpenAIResponsesCreateRequest missing_parent = request;
    missing_parent.prompt.previous_response_id  = "resp_missing";
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(missing_parent.prompt, store,
                                                                "resp_new", true);
                      }) == "response_not_found",
                      "missing parent response is reported precisely");
    return failures;
}

// A client that never sends previous_response_id or store=true (it manages its own history
// client-side, e.g. resending the full growing transcript every turn) can still name its own
// conversation lineage via prompt_cache_key. That must grant the same cache retention a stored
// session gets, without ever depending on a retrievable Response object.
int test_prompt_cache_key_retention() {
    OpenAIResponsesStore store(16, 1ULL << 20);
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    Json keyed                = base;
    keyed["prompt_cache_key"] = "pi-session-1";
    keyed["store"]            = false;
    const OpenAIResponsesCreateRequest keyed_request =
        parse_openai_responses_create_request(keyed, limits());
    failures += check(keyed_request.prompt.prompt_cache_key == "pi-session-1",
                      "prompt_cache_key reaches the wire-independent prompt");
    failures += check(
        keyed_request.prompt.generation.private_cache_boundary_at_prompt_end,
        "prompt_cache_key grants a private long-anchor opportunity, matching the Anthropic "
        "cache_control:ephemeral path, so a growing tool-calling exchange keeps a resumable point "
        "past the single automatic TurnClosure boundary");
    const OpenAIResponsesResolvedPrompt keyed_resolved =
        resolve_openai_responses_prompt(keyed_request.prompt, store, "resp_keyed_1", false);
    failures += check(
        keyed_resolved.cache_hints.session_key == "pi-session-1" &&
            keyed_resolved.cache_hints.retention == ninfer::CacheRetentionHint::LiveSession &&
            keyed_resolved.cache_hints.update_session_index && !keyed_resolved.session_key,
        "prompt_cache_key grants LiveSession retention without store or a stored session_key");

    Json unkeyed     = base;
    unkeyed["store"] = false;
    const OpenAIResponsesCreateRequest unkeyed_request =
        parse_openai_responses_create_request(unkeyed, limits());
    const OpenAIResponsesResolvedPrompt unkeyed_resolved =
        resolve_openai_responses_prompt(unkeyed_request.prompt, store, "resp_unkeyed_1", false);
    failures += check(!unkeyed_resolved.cache_hints.session_key &&
                          unkeyed_resolved.cache_hints.retention ==
                              ninfer::CacheRetentionHint::Disposable &&
                          !unkeyed_resolved.cache_hints.update_session_index,
                      "store=false with no prompt_cache_key stays Disposable as before");
    failures += check(!unkeyed_request.prompt.generation.private_cache_boundary_at_prompt_end,
                      "no prompt_cache_key grants no private long-anchor opportunity, unchanged");

    // prompt_cache_key must never override an existing previous_response_id chain: the
    // store=false-consumes-parent-without-advancing behavior must be unchanged.
    const OpenAIResponseContext context =
        append_openai_response_context({}, {text_turn(ninfer::ChatRole::User, "hi")});
    store.put(stored_parent(context));
    Json chained = {{"model", "m"},
                    {"previous_response_id", "resp_parent"},
                    {"prompt_cache_key", "pi-session-1"},
                    {"input", "next"}};
    const OpenAIResponsesCreateRequest chained_request =
        parse_openai_responses_create_request(chained, limits());
    const OpenAIResponsesResolvedPrompt chained_resolved =
        resolve_openai_responses_prompt(chained_request.prompt, store, "resp_chained_1", false);
    failures += check(
        chained_resolved.session_key == "responses-session" &&
            chained_resolved.cache_hints.retention == ninfer::CacheRetentionHint::Disposable &&
            !chained_resolved.cache_hints.update_session_index,
        "prompt_cache_key does not upgrade a store=false reply to an existing parent session");
    return failures;
}

int test_reasoning_summary_options() {
    const auto parse = [](Json reasoning) {
        return parse_openai_responses_create_request(
            Json{{"model", "m"}, {"input", "hello"}, {"reasoning", std::move(reasoning)}}, limits());
    };
    const auto rejected = [&](Json reasoning) {
        return api_error([&] { (void)parse(std::move(reasoning)); });
    };
    int failures = 0;

    for (const char* style : {"auto", "concise", "detailed"}) {
        const auto request = parse(Json{{"effort", "low"}, {"summary", style}});
        failures += check(request.prompt.generation.reasoning_effort ==
                              RequestedReasoningEffort::Low,
                          "a summary hint must not disturb reasoning.effort");
        failures += check(parse(Json{{"generate_summary", style}}).prompt.generation
                                  .reasoning_effort == std::nullopt,
                          "the generate_summary alias is accepted");
    }
    failures += check(parse(Json{{"summary", "auto"}, {"generate_summary", "auto"}})
                              .prompt.generation.reasoning_effort == std::nullopt,
                      "matching summary and generate_summary are accepted");
    failures += check(parse(Json{{"summary", nullptr}}).prompt.generation.reasoning_effort ==
                          std::nullopt,
                      "a null summary is treated as absent");

    const ApiError bad_value = rejected(Json{{"summary", "verbose"}});
    failures += check(bad_value.status == 400 && bad_value.param == "reasoning.summary" &&
                          bad_value.code == "invalid_value",
                      "an unknown summary style is rejected on its own parameter");
    failures += check(rejected(Json{{"summary", 1}}).param == "reasoning.summary",
                      "a non-string summary is rejected");
    failures += check(rejected(Json{{"generate_summary", "x"}}).param ==
                          "reasoning.generate_summary",
                      "an invalid generate_summary names its own parameter");
    failures += check(rejected(Json{{"summary", "auto"}, {"generate_summary", "concise"}}).code ==
                          "invalid_value",
                      "conflicting summary and generate_summary are rejected");
    for (const char* key : {"context", "mode"}) {
        failures += check(rejected(Json{{key, "x"}}).code == "reasoning_option_not_supported",
                          "reasoning options that change model input stay rejected");
    }

    const OpenAIResponsesCreateRequest request = parse(Json{{"summary", "auto"}});
    OpenAIResponsesRuntimeValues runtime;
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_test", 1, request, runtime, sample_outcome());
    // This line answers a requested summary with its placeholder item and echoes the style
    // (test_response_object holds the item's content); the base reported none.
    failures += check(built.body.at("reasoning").at("summary") == "auto" &&
                          built.body.at("output")[0].at("summary").size() == 1,
                      "a requested summary is echoed and answered with the placeholder");
    return failures;
}

int test_response_object() {
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "hello"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"reasoning", Json{{"effort", "low"}, {"summary", "concise"}}},
             {"store", false}},
        limits());
    OpenAIResponsesRuntimeValues runtime;
    runtime.temperature = 0.6F;
    runtime.top_p       = 0.95F;
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_test", 123, request, runtime, sample_outcome());
    const Json& response = built.body;
    int failures         = 0;
    // RequestJson keeps insertion order and compares objects in it; the response is built with
    // sorted keys, so the expected parts are written in that order.
    const Json summary =
        Json::array({Json{{"text", kReasoningSummaryPlaceholder}, {"type", "summary_text"}}});
    failures += check(response.at("object") == "response" && response.at("status") == "completed" &&
                          response.at("completed_at").is_number_integer(),
                      "completed response has a completion timestamp");
    failures +=
        check(response.at("reasoning").at("summary") == "concise" &&
                  response.at("output")[0].at("summary") == summary &&
                  response.at("output")[0].at("content")[0].at("text") == "thought" &&
                  response.at("output")[0].at("encrypted_content") == mirrored("thought"),
              "reasoning placeholders preserve raw reasoning in both replays");
    failures += check(response.at("max_output_tokens").is_null(),
                      "omitted output budget remains null in the response");
    failures += check(response.at("output").size() == 2 &&
                          response.at("output")[0].at("type") == "reasoning" &&
                          response.at("output")[1].at("type") == "message",
                      "reasoning and message are emitted as typed output Items");
    failures += check(
        response.contains("access_programs") && response.at("access_programs").is_null() &&
            response.at("output")[1].at("content")[0].at("logprobs").is_array() &&
            response.at("usage").at("input_tokens_details").at("cache_write_tokens") == 0,
        "the response lacks the required access_programs, logprobs or cache_write_tokens field");
    failures += check(
        response.at("usage").at("input_tokens_details").at("cached_tokens") == 4 &&
            response.at("usage").at("output_tokens") == 7 &&
            response.at("usage").at("output_tokens_details").at("reasoning_tokens") == 3 &&
            response.at("usage").at("total_tokens") == 18 && built.output_history.size() == 1 &&
            built.output_history[0].reasoning_content == "thought",
        "summary placeholder does not enter usage or persisted reasoning history");

    const OpenAIResponsesCreateRequest omitted_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"store", false}}, limits());
    const BuiltOpenAIResponse omitted_summary = make_openai_response_object(
        "resp_omitted_summary", 123, omitted_request, runtime, sample_outcome());
    failures += check(omitted_summary.body.at("reasoning").at("summary").is_null() &&
                          omitted_summary.body.at("output")[0].at("summary").empty() &&
                          !omitted_summary.body.at("output")[0].contains("encrypted_content"),
                      "omitted reasoning output options retain the default Item shape");

    GenerationOutcome answer_only = sample_outcome();
    answer_only.reasoning.clear();
    answer_only.reasoning_tokens = 0;
    const BuiltOpenAIResponse without_reasoning =
        make_openai_response_object("resp_answer_only", 123, request, runtime, answer_only);
    failures += check(without_reasoning.body.at("reasoning").at("summary") == "concise" &&
                          without_reasoning.body.at("output").size() == 1 &&
                          without_reasoning.body.at("output")[0].at("type") == "message",
                      "requested summary does not invent a reasoning Item");

    GenerationOutcome incomplete = sample_outcome();
    incomplete.text.clear();
    incomplete.finish_reason = ninfer::FinishReason::OutputLimit;
    const BuiltOpenAIResponse limited =
        make_openai_response_object("resp_limit", 123, request, runtime, incomplete);
    failures += check(limited.body.at("status") == "incomplete" &&
                          limited.body.at("completed_at").is_null() &&
                          limited.body.at("output").size() == 1 &&
                          limited.body.at("output")[0].at("type") == "reasoning" &&
                          limited.body.at("output")[0].at("encrypted_content") == mirrored("thought"),
                      "reasoning-only incomplete output does not invent an empty message");

    GenerationOutcome tools = sample_outcome();
    tools.text.clear();
    tools.reasoning.clear();
    tools.tool_calls.push_back(
        ninfer::GeneratedToolCall{.name = "weather", .arguments_json = R"({"city":"Paris"})"});
    const BuiltOpenAIResponse tool_response =
        make_openai_response_object("resp_tool", 123, request, runtime, tools);
    const Json& item = tool_response.body.at("output").at(0);
    failures += check(item.at("type") == "function_call" &&
                          item.at("call_id").get<std::string>().starts_with("call_") &&
                          tool_response.output_history[0].tool_calls[0].id ==
                              item.at("call_id").get<std::string>(),
                      "wire and continuation history share one stable function call_id");
    return failures;
}

ninfer::TokenLogprob sample_logprob_record() {
    ninfer::TokenLogprob record;
    record.id      = 42;
    record.logprob = -0.25F;
    record.bytes   = "hi";
    record.top_ids.fill(-1);
    record.top_ids[0]    = 42;
    record.top_values[0] = -0.25F;
    record.top_bytes[0]  = "hi";
    record.top_ids[1]    = 7;
    record.top_values[1] = -1.0F;
    record.top_bytes[1]  = "yo";
    return record;
}

int test_logprobs_response() {
    int failures    = 0;
    const Json body = {{"model", "m"},
                       {"input", "hello"},
                       {"include", Json::array({"message.output_text.logprobs"})},
                       {"top_logprobs", 2}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    failures += check(request.prompt.generation.logprobs &&
                          request.prompt.generation.top_logprobs == 2,
                      "Responses include and top_logprobs reach the Engine");
    failures += check(
        api_code([&] {
            Json invalid = {{"model", "m"},
                            {"input", "hello"},
                            {"include", Json::array({"message.output_text.annotations"})}};
            (void)parse_openai_responses_create_request(invalid, limits());
        }) == "include_not_supported",
        "unknown include entry is rejected");

    GenerationOutcome outcome = sample_outcome();
    outcome.content_logprobs.push_back(sample_logprob_record());
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_lp", 1, request, {}, outcome);
    const Json& part = built.body.at("output").at(1).at("content").at(0);
    failures += check(part.at("type") == "output_text" && part.at("logprobs").is_array(),
                      "Responses output_text carries aggregate LogProb[]");
    const Json& entry = part.at("logprobs").at(0);
    failures += check(entry.at("token") == "hi" && entry.at("logprob") == -0.25 &&
                          entry.at("bytes") == Json::array({104, 105}) &&
                          entry.at("top_logprobs").size() == 2,
                      "Responses aggregate LogProb has token, logprob, bytes and top_logprobs");
    failures += check(built.body.at("top_logprobs") == 2,
                      "Responses body reports the requested top_logprobs");

    OpenAIResponsesEventStream encoder("resp_lp_stream", 1, request, {});
    (void)encoder.start();
    const std::vector<ninfer::TokenLogprob> records = {sample_logprob_record()};
    bool found = false;
    for (const std::string& wire : encoder.content_delta("hi", records)) {
        const Json payload = parse_event(wire);
        if (payload.at("type") == "response.output_text.delta") {
            const Json& streamed = payload.at("logprobs");
            found = payload.at("delta") == "hi" && streamed.size() == 1 &&
                    streamed[0].at("token") == "hi" && !streamed[0].contains("bytes") &&
                    streamed[0].at("top_logprobs").size() == 2;
        }
    }
    failures += check(found, "a streamed text delta carries its tokens' log probabilities");
    const OpenAIResponsesCreateRequest plain = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}}, limits());
    failures += check(!plain.prompt.generation.logprobs,
                      "Responses gather no log probabilities unless asked");
    return failures;
}

int test_sse_sequence_and_failures() {
    OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(Json{{"model", "m"},
                                                   {"input", "hello"},
                                                   {"include", Json::array(
                                                                   {"reasoning.encrypted_content"})},
                                                   {"reasoning", Json{{"summary", "detailed"}}},
                                                   {"stream", true}},
                                              limits());
    OpenAIResponsesEventStream encoder("resp_stream", 123, request, {});
    std::vector<std::string> wire = encoder.start();
    std::vector<std::string> next = encoder.reasoning_delta("thought");
    wire.insert(wire.end(), next.begin(), next.end());
    next = encoder.content_delta("ans");
    wire.insert(wire.end(), next.begin(), next.end());
    OpenAIResponsesStreamFinish finish = encoder.finish(sample_outcome());
    wire.insert(wire.end(), finish.events_before_terminal.begin(),
                finish.events_before_terminal.end());
    wire.push_back(encoder.terminal(finish.response));

    int failures                    = 0;
    std::uint64_t expected_sequence = 0;
    std::string text_deltas;
    std::string summary_deltas;
    std::string reasoning_id;
    std::vector<std::string> event_types;
    const Json summary =
        Json::array({Json{{"text", kReasoningSummaryPlaceholder}, {"type", "summary_text"}}});
    for (const std::string& event : wire) {
        failures += check(event.find("[DONE]") == std::string::npos,
                          "Responses stream does not use Chat [DONE]");
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        event_types.push_back(type);
        failures += check(payload.at("sequence_number") == expected_sequence++,
                          "SSE sequence numbers are contiguous");
        if (type == "response.output_item.added" && payload.at("item").at("type") == "reasoning") {
            reasoning_id = payload.at("item").at("id").get<std::string>();
            failures += check(payload.at("output_index") == 0 &&
                                  payload.at("item").at("summary") == summary &&
                                  !payload.at("item").contains("encrypted_content"),
                              "reasoning output_item.added defers raw encrypted content");
        } else if (type == "response.output_item.done" &&
                   payload.at("item").at("type") == "reasoning") {
            failures += check(payload.at("output_index") == 0 &&
                                  payload.at("item").at("id") == reasoning_id &&
                                  payload.at("item").at("summary") == summary &&
                                  payload.at("item").at("encrypted_content") == mirrored("thought"),
                              "reasoning output_item.done carries the complete raw mirror");
        } else if (type.starts_with("response.reasoning_summary_")) {
            failures +=
                check(payload.at("item_id") == reasoning_id && payload.at("output_index") == 0 &&
                          payload.at("summary_index") == 0,
                      "reasoning summary events retain stable Item indices");
            if (type == "response.reasoning_summary_part.added") {
                failures +=
                    check(payload.at("part") == Json{{"text", ""}, {"type", "summary_text"}},
                          "reasoning summary part starts empty");
            } else if (type == "response.reasoning_summary_text.delta") {
                summary_deltas += payload.at("delta").get<std::string>();
            } else if (type == "response.reasoning_summary_text.done") {
                failures += check(payload.at("text") == kReasoningSummaryPlaceholder,
                                  "reasoning summary text done carries the placeholder");
            } else if (type == "response.reasoning_summary_part.done") {
                failures += check(payload.at("part") == summary.at(0),
                                  "reasoning summary part done carries the placeholder");
            }
        }
        if (type == "response.output_text.delta") {
            text_deltas += payload.at("delta").get<std::string>();
        }
    }
    const std::vector<std::string> expected_types = {"response.created",
                                                     "response.in_progress",
                                                     "response.output_item.added",
                                                     "response.reasoning_summary_part.added",
                                                     "response.reasoning_summary_text.delta",
                                                     "response.reasoning_summary_text.done",
                                                     "response.reasoning_summary_part.done",
                                                     "response.content_part.added",
                                                     "response.reasoning_text.delta",
                                                     "response.reasoning_text.done",
                                                     "response.content_part.done",
                                                     "response.output_item.done",
                                                     "response.output_item.added",
                                                     "response.content_part.added",
                                                     "response.output_text.delta",
                                                     "response.output_text.delta",
                                                     "response.output_text.done",
                                                     "response.content_part.done",
                                                     "response.output_item.done",
                                                     "response.completed"};
    failures +=
        check(event_types == expected_types && summary_deltas == kReasoningSummaryPlaceholder,
              "SSE emits the complete reasoning summary lifecycle in order");
    failures += check(
        parse_event(wire.front()).at("type") == "response.created" &&
            parse_event(wire.back()).at("type") == "response.completed" &&
            parse_event(wire.back()).at("response").at("reasoning").at("summary") == "detailed" &&
            parse_event(wire.back()).at("response").at("output")[0].at("summary") == summary &&
            parse_event(wire.back())
                    .at("response")
                    .at("output")[0]
                    .at("encrypted_content") == mirrored("thought") &&
            text_deltas == "answer",
        "SSE starts, reconstructs output, and terminates canonically");

    OpenAIResponsesCreateRequest no_summary_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream no_summary_stream("resp_no_summary", 123, no_summary_request, {});
    std::vector<std::string> no_summary_wire = no_summary_stream.start();
    next                                     = no_summary_stream.reasoning_delta("thought");
    no_summary_wire.insert(no_summary_wire.end(), next.begin(), next.end());
    OpenAIResponsesStreamFinish no_summary_finish = no_summary_stream.finish(sample_outcome());
    no_summary_wire.insert(no_summary_wire.end(), no_summary_finish.events_before_terminal.begin(),
                           no_summary_finish.events_before_terminal.end());
    bool saw_summary_event = false;
    bool saw_empty_summary = false;
    bool saw_encrypted_content = false;
    for (const std::string& event : no_summary_wire) {
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        saw_summary_event = saw_summary_event || type.starts_with("response.reasoning_summary_");
        if ((type == "response.output_item.added" || type == "response.output_item.done") &&
            payload.at("item").at("type") == "reasoning") {
            saw_empty_summary = payload.at("item").at("summary").empty();
            saw_encrypted_content =
                saw_encrypted_content || payload.at("item").contains("encrypted_content");
        }
    }
    failures += check(!saw_summary_event && saw_empty_summary && !saw_encrypted_content,
                      "omitted reasoning options emit neither summary nor encrypted placeholders");

    OpenAIResponsesEventStream failed("resp_failed", 123, std::move(request), {});
    (void)failed.start();
    const Json failure = parse_event(failed.failed(
        ApiError{.status = 500, .type = "server_error", .message = "stopped", .code = "stopped"}));
    failures += check(failure.at("type") == "response.failed" &&
                          failure.at("response").at("status") == "failed" &&
                          failure.at("response").at("completed_at").is_null() &&
                          failure.at("response").at("error").at("code") == "server_error" &&
                          failure.at("response").at("error").at("message") == "stopped (stopped)",
                      "runtime failure uses response.failed with no completion timestamp");

    OpenAIResponsesCreateRequest cancelled_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream cancelled("resp_cancelled", 123, cancelled_request, {});
    (void)cancelled.start();
    GenerationOutcome cancelled_outcome;
    cancelled_outcome.finish_reason                    = ninfer::FinishReason::Cancelled;
    const OpenAIResponsesStreamFinish cancelled_finish = cancelled.finish(cancelled_outcome);
    const Json cancelled_terminal = parse_event(cancelled.terminal(cancelled_finish.response));
    failures += check(cancelled_terminal.at("type") == "response.failed" &&
                          cancelled_terminal.at("response").at("status") == "cancelled",
                      "cancelled generation uses the protocol terminal failure event");

    OpenAIResponsesEventStream image_failure("resp_image", 123, cancelled_request, {});
    (void)image_failure.start();
    const Json image_error =
        parse_event(image_failure.failed(
                        ApiError{.status = 400, .message = "bad image", .code = "invalid_image"}))
            .at("response")
            .at("error");
    failures += check(image_error == Json{{"code", "invalid_image"}, {"message", "bad image"}},
                      "a failure code of the wire enum was not kept as it is");
    return failures;
}

// A model that reasons after its content (a template that opens the text block in the prompt):
// the Items open and close in the order it wrote them, the terminal output holds the same Items,
// and returning them restores the reasoning and the content.
int test_sse_reasoning_after_content() {
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "hello"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"stream", true}},
        limits());
    int failures   = 0;
    const auto run = [&](const std::vector<std::pair<bool, std::string>>& deltas,
                         const GenerationOutcome& outcome) {
        OpenAIResponsesEventStream encoder("resp_late", 123, request, {});
        std::vector<std::string> wire = encoder.start();
        for (const auto& [reasoning, text] : deltas) {
            std::vector<std::string> next =
                reasoning ? encoder.reasoning_delta(text) : encoder.content_delta(text);
            wire.insert(wire.end(), next.begin(), next.end());
        }
        OpenAIResponsesStreamFinish finish = encoder.finish(outcome);
        wire.insert(wire.end(), finish.events_before_terminal.begin(),
                    finish.events_before_terminal.end());
        wire.push_back(encoder.terminal(finish.response));
        std::vector<Json> events;
        for (const std::string& event : wire) { events.push_back(parse_event(event)); }
        return events;
    };
    // The Items' order, each done Item's text, and whether one was added while another was open.
    const auto items = [&](const std::vector<Json>& events) {
        std::vector<Json> done;
        bool overlapped = false;
        int open        = -1;
        for (const Json& event : events) {
            if (event.at("type") == "response.output_item.added") {
                overlapped = overlapped || open >= 0;
                open       = event.at("output_index").get<int>();
            } else if (event.at("type") == "response.output_item.done") {
                overlapped = overlapped || event.at("output_index") != open;
                open       = -1;
                done.push_back(event.at("item"));
            }
        }
        return std::pair{done, overlapped};
    };
    const auto text_of = [](const Json& item) {
        return item.at("content").at(0).at("text").get<std::string>();
    };

    GenerationOutcome outcome = sample_outcome();
    outcome.reasoning         = "first thought, second thought";
    outcome.text              = "answer, amended";
    const std::vector<Json> events =
        run({{true, "first thought"}, {false, "answer"}, {true, ", second thought"},
             {false, ", amended"}},
            outcome);
    const auto [done, overlapped] = items(events);
    const Json output             = events.back().at("response").at("output");
    failures += check(done.size() == 4 && !overlapped && done[0].at("type") == "reasoning" &&
                          done[1].at("type") == "message" && done[2].at("type") == "reasoning" &&
                          done[3].at("type") == "message" && text_of(done[0]) == "first thought" &&
                          text_of(done[1]) == "answer" &&
                          text_of(done[2]) == ", second thought" &&
                          text_of(done[3]) == ", amended" &&
                          done[2].at("encrypted_content") == mirrored(", second thought"),
                      "reasoning after content did not stream as Items in the model's order");
    bool same_output = output.size() == done.size();
    for (std::size_t i = 0; same_output && i < done.size(); ++i) {
        same_output = output[i].at("id") == done[i].at("id") &&
                      output[i].at("type") == done[i].at("type") &&
                      text_of(output[i]) == text_of(done[i]);
    }
    failures += check(same_output, "the terminal output differs from the streamed Items");

    Json input = Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "hello"}}});
    for (const Json& item : output) { input.push_back(item); }
    input.push_back(Json{{"type", "message"}, {"role", "user"}, {"content", "next"}});
    const OpenAIResponsesCreateRequest returned =
        parse_openai_responses_create_request(Json{{"model", "m"}, {"input", input}}, limits());
    const ChatTurn& assistant = returned.prompt.input_turns.at(1);
    std::string content;
    for (const auto& part : assistant.content) { content += part.text; }
    failures += check(returned.prompt.input_turns.size() == 3 &&
                          assistant.reasoning_content == outcome.reasoning &&
                          content == outcome.text,
                      "returned Items did not restore the reasoning and the content");

    // Content first, then the only reasoning: the message is the first Item.
    GenerationOutcome late = sample_outcome();
    late.reasoning         = "checked";
    late.text              = "answer";
    const auto [late_done, late_overlapped] = items(run({{false, "answer"}, {true, "checked"}}, late));
    failures += check(late_done.size() == 2 && !late_overlapped &&
                          late_done[0].at("type") == "message" &&
                          late_done[1].at("type") == "reasoning" &&
                          text_of(late_done[1]) == "checked",
                      "reasoning after the only content did not follow the message Item");

    // A held-back tail of each channel at the end joins the open Item of its kind first.
    GenerationOutcome tails = sample_outcome();
    tails.reasoning         = "thought";
    tails.text              = "answer";
    const auto [tail_done, tail_overlapped] = items(run({{true, "tho"}, {false, "ans"}}, tails));
    failures += check(tail_done.size() == 3 && !tail_overlapped &&
                          text_of(tail_done[0]) == "tho" && text_of(tail_done[1]) == "answer" &&
                          text_of(tail_done[2]) == "ught",
                      "terminal tails did not join the open Item first");
    return failures;
}

int test_input_tokens_uses_shared_state_path() {
    OpenAIResponsesStore store(8, 1ULL << 20);
    store.put(stored_parent(
        append_openai_response_context({}, {text_turn(ninfer::ChatRole::User, "parent"),
                                            text_turn(ninfer::ChatRole::Assistant, "answer")})));

    const OpenAIResponsesPromptRequest request = parse_openai_responses_input_tokens_request(
        Json{{"model", "m"},
             {"previous_response_id", "resp_parent"},
             {"instructions", "count this"},
             {"input", "next"},
             {"tools",
              Json::array(
                  {Json{{"type", "namespace"},
                        {"name", "mcp__clock"},
                        {"tools", Json::array({Json{{"type", "function"}, {"name", "now"}}})}}})}},
        limits());
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request, store, std::nullopt, false);
    int failures = 0;
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[0].role == ninfer::ChatRole::Developer &&
                          resolved.generation.messages.back().content[0].text == "next",
                      "input token counting resolves instructions, parent, and current input");
    failures += check(resolved.generation.tools.size() == 1 &&
                          resolved.generation.tools[0].name == "mcp__clock__now",
                      "input token counting uses the namespace tool translation path");
    failures += check(nlohmann::json::parse(make_openai_response_input_tokens_body(9)) ==
                          nlohmann::json{{"object", "response.input_tokens"}, {"input_tokens", 9}},
                      "input token count response shape");
    return failures;
}

// vLLM's bad_words on Responses: parsed like Chat Completions, never an unknown parameter, and
// refused by input token counting, which does not generate.
int test_bad_words_extension() {
    Json body    = {{"model", "m"}, {"input", "hello"}, {"bad_words", Json::array({" <message"})}};
    int failures = check(parse_openai_responses_create_request(body, limits())
                                 .prompt.generation.bad_words == std::vector<std::string>{"<message"},
                         "Responses bad_words were not parsed");
    body["bad_words"] = Json::array({""});
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(body, limits());
                      }).param == "bad_words",
                      "an empty Responses bad_words entry was accepted");
    Json counting = {{"model", "m"}, {"input", "hello"}, {"bad_words", Json::array({"<a"})}};
    failures += check(api_error([&] {
                          (void)parse_openai_responses_input_tokens_request(counting, limits());
                      }).param == "bad_words",
                      "input token count accepted bad_words");
    return failures;
}

int test_thinking_budget_extension() {
    Json body    = {{"model", "m"}, {"input", "hello"}};
    int failures = check(!parse_openai_responses_create_request(body, limits())
                              .prompt.generation.thinking_budget,
                         "absent Responses thinking_budget was not left unset");
    body["thinking_budget"] = 512;
    failures += check(parse_openai_responses_create_request(body, limits())
                              .prompt.generation.thinking_budget == 512U,
                      "Responses thinking_budget was not parsed");
    body["thinking_budget"] = nullptr;
    failures += check(!parse_openai_responses_create_request(body, limits())
                           .prompt.generation.thinking_budget,
                      "null Responses thinking_budget was not left unset");
    for (const Json& invalid : {Json(0), Json(-5), Json("512"), Json(1.5)}) {
        body["thinking_budget"] = invalid;
        failures += check(api_error([&] {
                              (void)parse_openai_responses_create_request(body, limits());
                          }).param == "thinking_budget",
                          "invalid Responses thinking_budget was accepted: " + invalid.dump());
    }
    // Input token counting never generates, so it does not accept a generation cap.
    Json counting = {{"model", "m"}, {"input", "hello"}, {"thinking_budget", 512}};
    failures += check(api_error([&] {
                          (void)parse_openai_responses_input_tokens_request(counting, limits());
                      }).param == "thinking_budget",
                      "input token count accepted a thinking_budget");
    return failures;
}

int test_graft_extension() {
    Json body = {{"model", "m"}, {"input", "hello"}, {"graft", "product"}};
    int failures =
        check(parse_openai_responses_create_request(body, limits()).prompt.generation.graft ==
                  "product",
              "Responses graft name was not parsed");
    body["graft"] = "";
    failures += check(parse_openai_responses_create_request(body, limits()).prompt.generation.graft ==
                          "",
                      "empty Responses graft did not explicitly select none");
    body["graft"] = nullptr;
    failures += check(!parse_openai_responses_create_request(body, limits()).prompt.generation.graft,
                      "null Responses graft was not left unset");
    body["graft"] = true;
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(body, limits());
                      }).param == "graft",
                      "non-string Responses graft was accepted");
    return failures;
}

int test_lora_extension() {
    Json body = {{"model", "m"},
                 {"input", "hello"},
                 {"lora", Json::array({{{"id", 0}, {"scale", 1.5}}})}};
    const auto lora = parse_openai_responses_create_request(body, limits()).prompt.generation.lora;
    int failures    = check(lora && lora->size() == 1 && lora->front().id == 0 &&
                                lora->front().scale == 1.5F,
                            "Responses lora was not parsed");
    body["lora"] = Json::object();
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(body, limits());
                      }).param == "lora",
                      "a non-array Responses lora was accepted");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_graft_extension();
    failures += test_lora_extension();
    failures += test_thinking_budget_extension();
    failures += test_bad_words_extension();
    failures += test_basic_request_and_resolution();
    failures += test_budgets_and_nonsemantic_hints();
    failures += test_reasoning_encrypted_content_request();
    failures += test_typed_items_and_cache_markers();
    failures += test_contiguous_assistant_items();
    failures += test_response_output_history_round_trip();
    failures += test_assistant_item_boundaries_and_errors();
    failures += test_reasoning_metadata_replay();
    failures += test_tools_and_effective_subset();
    failures += test_namespace_tools();
    failures += test_explicit_rejections();
    failures += test_previous_response_call_graph();
    failures += test_prompt_cache_key_retention();
    failures += test_reasoning_summary_options();
    failures += test_response_object();
    failures += test_sse_reasoning_after_content();
    failures += test_logprobs_response();
    failures += test_sse_sequence_and_failures();
    failures += test_input_tokens_uses_shared_state_path();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
