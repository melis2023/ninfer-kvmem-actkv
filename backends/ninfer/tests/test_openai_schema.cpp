#include "serve/generation_service.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"
#include "serve/structured_output.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = ninfer::serve::RequestJson;
using namespace ninfer::serve;

int check(bool condition, const std::string& label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

template <typename Function>
ApiError api_error(Function&& function) {
    try {
        function();
    } catch (const ApiException& exception) { return exception.error(); }
    return ApiError{.status = 0, .message = "no exception"};
}

template <typename Function>
bool throws_logic(Function&& function) {
    try {
        function();
    } catch (const std::logic_error&) { return true; }
    return false;
}

RequestLimits limits() { return RequestLimits{.default_max_tokens = 512}; }

Json base_request() {
    return Json{{"model", "qwen"},
                {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
}

OpenAIChatRequest parse(Json body) { return parse_chat_completion_request(body, limits()); }

ResolvedPromptSemantics semantics(const GenerationRequest& request) {
    ServeOptions server;
    return resolve_prompt_semantics(request, server);
}

ninfer::PromptInput prompt(const GenerationRequest& request) {
    return to_prompt_input(request, semantics(request), {});
}

ninfer::RequestOptions options(const GenerationRequest& request) {
    ServeOptions server;
    return to_request_options(request, server, semantics(request), true);
}

Json parse_sse(const std::string& event) {
    constexpr std::string_view prefix = "data: ";
    if (!event.starts_with(prefix) || !event.ends_with("\n\n")) {
        throw std::runtime_error("invalid SSE framing");
    }
    return Json::parse(event.substr(prefix.size(), event.size() - prefix.size() - 2));
}

int test_request_envelope_and_sampling() {
    int failures                  = 0;
    Json body                     = base_request();
    body["stream"]                = true;
    body["stream_options"]        = Json{{"include_usage", true}, {"include_obfuscation", false}};
    body["max_completion_tokens"] = 48;
    body["max_tokens"]            = 9;
    body["temperature"]           = 0.7;
    body["top_p"]                 = 0.8;
    body["presence_penalty"]      = 0.3;
    body["frequency_penalty"]     = -0.2;
    body["seed"]                  = -1;
    body["top_k"]                 = 17;
    body["min_p"]                 = 0.05;
    body["timings_per_token"]     = true;
    body["return_progress"]       = true;

    const OpenAIChatRequest request = parse(body);
    failures += check(request.model == "qwen", "model remains in OpenAI envelope");
    failures += check(request.stream && request.include_usage, "stream metadata parsed");
    failures += check(request.timings_per_token && request.return_progress,
                      "llama.cpp response observations remain in the protocol envelope");
    failures += check(request.output_tokens_explicit && request.generation.max_tokens == 48,
                      "max_completion_tokens wins and explicitness stays in envelope");
    failures += check(request.generation.sampling.seed == std::numeric_limits<std::uint64_t>::max(),
                      "signed seed maps modulo 2^64");
    failures +=
        check(request.generation.sampling.top_k == 17 && request.generation.sampling.min_p == 0.05,
              "compatible sampler extensions parsed");
    const ninfer::RequestOptions translated = options(request.generation);
    failures +=
        check(translated.execution.sampling.top_k == 17, "top_k reaches Engine request options");
    failures +=
        check(translated.execution.sampling.min_p && *translated.execution.sampling.min_p == 0.05F,
              "min_p reaches Engine request options");
    failures +=
        check(translated.execution.sampling.seed == std::numeric_limits<std::uint64_t>::max(),
              "signed seed reaches Engine request options");
    failures += check(!translated.execution.post_thinking_sampling,
                      "post-thinking sampling stays off without a post_thinking object");

    Json post_thinking                    = base_request();
    post_thinking["post_thinking"]        = Json{{"temperature", 0.1}, {"top_k", 4}};
    const ninfer::RequestOptions switched = options(parse(post_thinking).generation);
    failures += check(switched.execution.post_thinking_sampling &&
                          switched.execution.post_thinking_sampling->temperature == 0.1F &&
                          switched.execution.post_thinking_sampling->top_k == 4 &&
                          !switched.execution.post_thinking_sampling->top_p,
                      "post_thinking fields reach Engine request options");
    post_thinking["post_thinking"] = Json::object();
    failures +=
        check(options(parse(post_thinking).generation).execution.post_thinking_sampling.has_value(),
              "an empty post_thinking object selects the preset");
    for (const Json& bad : {Json(0.2), Json{{"temperature", -2.5}}, Json{{"top_k", -1}},
                            Json{{"stop", "x"}}, Json{{"seed", 1.5}}}) {
        post_thinking["post_thinking"] = bad;
        failures +=
            check(api_error([&] { (void)parse(post_thinking); }).param.starts_with("post_thinking"),
                  "invalid post_thinking rejected: " + bad.dump());
    }
    {
        ServeOptions server;
        server.post_thinking_overrides.emplace();
        server.post_thinking_overrides->temperature = 0.3F;
        server.post_thinking_overrides->top_k       = 8;
        server.greedy                               = true;
        post_thinking["post_thinking"]              = Json{{"top_k", 2}};
        const GenerationRequest request             = parse(post_thinking).generation;
        const ninfer::RequestOptions merged =
            to_request_options(request, server, semantics(request), true);
        failures += check(merged.execution.post_thinking_sampling &&
                              merged.execution.post_thinking_sampling->top_k == 2 &&
                              merged.execution.post_thinking_sampling->temperature == 0.0F,
                          "request post_thinking fields over server ones, --greedy over both");
        const ninfer::RequestOptions server_only =
            to_request_options(parse(base_request()).generation, server,
                               semantics(parse(base_request()).generation), true);
        failures += check(server_only.execution.post_thinking_sampling &&
                              server_only.execution.post_thinking_sampling->top_k == 8,
                          "--post-thinking applies to a request without its own object");
    }

    const OpenAIChatRequest defaults = parse(base_request());
    failures +=
        check(!defaults.stream && !defaults.include_usage && !defaults.output_tokens_explicit &&
                  !defaults.timings_per_token && !defaults.return_progress &&
                  defaults.generation.max_tokens == limits().default_max_tokens,
              "protocol defaults remain outside GenerationRequest");
    failures += check(!defaults.generation.derive_output_budget,
                      "a --default-max-tokens cap was marked for derivation");
    const RequestLimits derived{.max_context = 4096};
    const OpenAIChatRequest derived_omitted = parse_chat_completion_request(base_request(), derived);
    failures += check(derived_omitted.generation.derive_output_budget &&
                          derived_omitted.generation.max_tokens == 4096,
                      "an omitted limit without a server cap was not marked for derivation");
    Json explicit_limit          = base_request();
    explicit_limit["max_tokens"] = 32;
    const OpenAIChatRequest derived_explicit = parse_chat_completion_request(explicit_limit, derived);
    failures += check(!derived_explicit.generation.derive_output_budget &&
                          derived_explicit.generation.max_tokens == 32,
                      "an explicit limit was marked for derivation");
    ServeOptions server;
    server.default_thinking_budget = 256;
    GenerationRequest gen_req = derived_omitted.generation;
    gen_req.thinking_budget = 256;
    const ninfer::RequestOptions translated_derived =
        to_request_options(gen_req, server, semantics(gen_req), true);
    failures += check(derived_omitted.generation.derive_output_budget &&
                          translated_derived.execution.thinking.budget == 256,
                      "derived output budget request retained thinking budget in translation");
    // The reasoning-loop guard reaches every thinking request, constrained ones included, and no
    // request with thinking disabled.
    server.reasoning_loop             = ninfer::ReasoningLoopAction::Conclude;
    GenerationRequest constrained_req = derived_omitted.generation;
    constrained_req.structured_output = {ninfer::StructuredOutputKind::JsonObject, {}};
    // JSON mode alone defaults thinking off; this request asks for it.
    ResolvedPromptSemantics thinking = semantics(constrained_req);
    thinking.enable_thinking         = true;
    failures +=
        check(to_request_options(constrained_req, server, thinking, true).execution.thinking.loop ==
                  ninfer::ReasoningLoopAction::Conclude,
              "a thinking request did not receive the reasoning-loop guard");
    ResolvedPromptSemantics no_thinking = thinking;
    no_thinking.enable_thinking         = false;
    failures += check(
        to_request_options(constrained_req, server, no_thinking, true).execution.thinking.loop ==
            ninfer::ReasoningLoopAction::Off,
        "a non-thinking request received the reasoning-loop guard");

    Json malformed              = base_request();
    malformed["stream_options"] = true;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "stream_options",
                      "malformed stream_options rejected");
    malformed                      = base_request();
    malformed["timings_per_token"] = "yes";
    failures += check(api_error([&] { (void)parse(malformed); }).param == "timings_per_token",
                      "non-boolean timings_per_token rejected");
    malformed                    = base_request();
    malformed["return_progress"] = 1;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "return_progress",
                      "non-boolean return_progress rejected");
    return failures;
}

int test_structured_output() {
    int failures            = 0;
    auto body               = base_request();
    body["response_format"] = Json{{"type", "json_object"}};
    auto generation         = parse(body).generation;
    failures += check(options(generation).execution.structured_output.kind ==
                          ninfer::StructuredOutputKind::JsonObject,
                      "JSON mode reaches Engine");
    failures += check(semantics(generation).enable_thinking == false,
                      "JSON mode disables thinking default");
    const auto check_effort = [&](Json request) {
        ServeOptions server;
        server.default_reasoning_effort = RequestedReasoningEffort::High;
        const auto implied = resolve_prompt_semantics(parse(request).generation, server);
        failures += check(implied.enable_thinking == false && !implied.reasoning_effort,
                          "structured default takes precedence over server effort");
        request["reasoning_effort"] = "high";
        const auto explicit_high = resolve_prompt_semantics(parse(request).generation, server);
        failures += check(explicit_high.enable_thinking == true &&
                              explicit_high.reasoning_effort == ninfer::ReasoningEffort::High,
                          "structured request keeps explicit high effort");
    };
    check_effort(body);
    const auto json_prompt = prompt(generation);
    failures += check(json_prompt.messages.front().role == ninfer::ChatRole::System &&
                          json_prompt.messages.front().parts.back().text.find("raw JSON") !=
                              std::string::npos,
                      "JSON response contract is visible to the model");
    {
        // --no-structured-output-instruction keeps the caller's messages, with or without a
        // leading system message, while the grammar still reaches the Engine.
        ServeOptions server;
        server.structured_output_instruction = false;
        const auto as_sent = [&](const GenerationRequest& request) {
            return to_prompt_input(request, resolve_prompt_semantics(request, server), {});
        };
        const auto user_only = as_sent(generation);
        failures += check(user_only.messages.size() == 1 &&
                              user_only.messages.front().role == ninfer::ChatRole::User &&
                              user_only.messages.front().parts.size() == 1 &&
                              user_only.messages.front().parts.front().text == "hello",
                          "--no-structured-output-instruction added a message");
        auto with_system        = body;
        with_system["messages"] = Json::array({Json{{"role", "system"}, {"content", "Be brief."}},
                                               Json{{"role", "user"}, {"content", "hello"}}});
        const auto system_prompt = as_sent(parse(with_system).generation);
        failures += check(system_prompt.messages.size() == 2 &&
                              system_prompt.messages.front().parts.size() == 1 &&
                              system_prompt.messages.front().parts.front().text == "Be brief.",
                          "--no-structured-output-instruction changed the system message");
        failures += check(to_request_options(generation, server,
                                             resolve_prompt_semantics(generation, server), true)
                                  .execution.structured_output.kind ==
                              ninfer::StructuredOutputKind::JsonObject,
                          "--no-structured-output-instruction dropped the constraint");
    }
    body["response_format"] = Json{
        {"type", "json_schema"},
        {"json_schema", Json{{"name", "answer"},
                             {"strict", true},
                             {"schema", Json{{"type", "object"},
                                             {"properties", Json{{"x", Json{{"type", "integer"}}}}},
                                             {"required", Json::array({"x"})},
                                             {"additionalProperties", false}}}}}};
    generation = parse(body).generation;
    check_effort(body);
    failures += check(prompt(generation)
                              .messages.front()
                              .parts.back()
                              .text.find(generation.structured_output.schema) != std::string::npos,
                      "API-only response schema reaches the prompt");
    failures += check(options(generation).execution.structured_output.kind ==
                              ninfer::StructuredOutputKind::JsonSchema &&
                          options(generation).execution.structured_output.strict,
                      "strict JSON schema reaches Engine");
    {
        auto lenient = body;
        lenient["response_format"]["json_schema"].erase("strict");
        lenient["response_format"]["json_schema"]["description"] = nullptr;
        failures += check(!parse(lenient).generation.structured_output.strict,
                          "a json_schema without strict:true keeps JSON Schema defaults");
    }
    for (const auto& extra :
         {Json{{"enable_thinking", true}}, Json{{"reasoning_effort", "high"}}}) {
        auto enabled = body;
        enabled.update(extra);
        failures += check(semantics(parse(enabled).generation).enable_thinking == true,
                          "structured output preserves explicit reasoning");
    }
    for (const auto& extra : {Json{{"stop", "}"}}}) {
        auto invalid = body;
        invalid.update(extra);
        failures +=
            check(api_error([&] { (void)semantics(parse(invalid).generation); }).status == 400,
                  "incompatible structured output rejected");
    }
    body["response_format"]["json_schema"]["schema"]["not"] = Json::object();
    failures += check(api_error([&] { (void)parse(body); }).status == 400,
                      "unsupported schema keyword rejected");
    return failures;
}

// A record whose token has `bytes` and `logprob`, with the alternatives `bytes` and "a".
ninfer::TokenLogprob logprob_record(std::string bytes, float logprob) {
    ninfer::TokenLogprob record;
    record.id    = 7;
    record.bytes = bytes;
    record.top_ids.fill(-1);
    record.top_ids[0]    = 7;
    record.top_values[0] = std::max(logprob, -0.5F);
    record.top_bytes[0]  = std::move(bytes);
    record.top_ids[1]    = 64;
    record.top_values[1] = -1.5F;
    record.top_bytes[1]  = "a";
    record.logprob       = logprob;
    return record;
}

int test_standard_field_policy() {
    int failures  = 0;
    auto rejected = [&](const char* key, Json value, const char* code) {
        Json body            = base_request();
        body[key]            = std::move(value);
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == key && error.code == code,
                          std::string(key) + " non-neutral value rejected");
    };

    rejected("n", 2, "n_not_supported");
    rejected("logit_bias", Json{{"12", 1}}, "logit_bias_not_supported");
    rejected("response_format", Json{{"type", "json_schema"}}, "invalid_response_format");
    rejected("modalities", Json::array({"text", "audio"}), "modality_not_supported");
    rejected("web_search_options", Json::object(), "web_search_not_supported");
    rejected("moderation", Json::object(), "moderation_not_supported");
    rejected("verbosity", "high", "verbosity_not_supported");
    rejected("store", true, "store_not_supported");
    rejected("functions", Json::array({Json{{"name", "legacy"}}}), "legacy_tools_not_supported");

    Json neutral                      = base_request();
    neutral["n"]                      = 1;
    neutral["logit_bias"]             = Json{{"12", 0}, {"13", 0.0}};
    neutral["logprobs"]               = false;
    neutral["top_logprobs"]           = 0;
    neutral["response_format"]        = Json{{"type", "text"}};
    neutral["modalities"]             = Json::array({"text"});
    neutral["audio"]                  = Json{{"voice", "alloy"}};
    neutral["prediction"]             = Json{{"type", "content"}, {"content", "expected"}};
    neutral["verbosity"]              = "medium";
    neutral["store"]                  = false;
    neutral["functions"]              = Json::array();
    neutral["function_call"]          = "auto";
    neutral["metadata"]               = Json{{"trace", "client"}};
    neutral["user"]                   = "user-1";
    neutral["safety_identifier"]      = "safe-1";
    neutral["prompt_cache_key"]       = "cache-1";
    neutral["prompt_cache_options"]   = Json{{"retention", "24h"}};
    neutral["prompt_cache_retention"] = "24h";
    neutral["service_tier"]           = "priority";
    neutral["future_unknown_field"]   = Json{{"value", 1}};
    failures += check(parse(neutral).generation.messages.size() == 1,
                      "neutral controls and advisory hints are accepted");

    Json logprobs             = base_request();
    logprobs["logprobs"]      = true;
    logprobs["top_logprobs"]  = 5;
    logprobs["stream"]        = true;
    const OpenAIChatRequest asked = parse(logprobs);
    failures += check(asked.generation.reported_top_logprobs() == 5 &&
                          options(asked.generation).execution.logprobs,
                      "logprobs and top_logprobs reach the Engine, streamed or not");
    failures += check(!parse(base_request()).generation.reported_top_logprobs() &&
                          !options(parse(base_request()).generation).execution.logprobs,
                      "a request without logprobs gathers none");
    for (const auto& [key, value] : std::vector<std::pair<const char*, Json>>{
             {"top_logprobs", 21}, {"top_logprobs", -1}, {"logprobs", "yes"}}) {
        Json body = logprobs;
        body[key] = value;
        failures += check(api_error([&] { (void)parse(body); }).param == key,
                          std::string(key) + " outside its domain was accepted");
    }
    Json alternatives_only            = base_request();
    alternatives_only["top_logprobs"] = 2;
    failures += check(api_error([&] { (void)parse(alternatives_only); }).param == "top_logprobs",
                      "top_logprobs without logprobs was accepted");

    Json zero_limit                     = base_request();
    zero_limit["max_completion_tokens"] = 0;
    const OpenAIChatRequest zero        = parse(zero_limit);
    failures += check(zero.output_tokens_explicit && zero.generation.max_tokens == 0,
                      "an explicit zero output limit reaches Engine's no-generation path");

    // llama.cpp's n_predict overrides both OpenAI spellings; any negative value is no limit.
    Json n_predict                     = base_request();
    n_predict["n_predict"]             = 7;
    n_predict["max_completion_tokens"] = 48;
    n_predict["max_tokens"]            = 9;
    const OpenAIChatRequest predicted  = parse(n_predict);
    failures += check(predicted.output_tokens_explicit && predicted.generation.max_tokens == 7 &&
                          !predicted.generation.derive_output_budget,
                      "n_predict wins over max_completion_tokens and max_tokens");
    n_predict["n_predict"]            = -2;
    const OpenAIChatRequest unlimited = parse(n_predict);
    failures += check(unlimited.output_tokens_explicit && unlimited.generation.derive_output_budget,
                      "a negative n_predict is no limit");
    Json negative_limit          = base_request();
    negative_limit["max_tokens"] = -2;
    failures += check(api_error([&] { (void)parse(negative_limit); }).param == "max_tokens",
                      "max_tokens below -1 was accepted");
    return failures;
}

int test_constrained_decoding_extensions() {
    int failures = 0;

    // Each vLLM and llama.cpp spelling reaches the Engine as the constraint it names.
    struct Case {
        const char* field;
        Json value;
        ninfer::StructuredOutputKind kind;
    };

    const std::vector<Case> active = {
        {"grammar", "root ::= \"yes\" | \"no\"", ninfer::StructuredOutputKind::Grammar},
        {"structured_outputs", Json{{"json", Json{{"type", "object"}}}},
         ninfer::StructuredOutputKind::JsonSchema},
        {"structured_outputs", Json{{"regex", "[a-z]+"}}, ninfer::StructuredOutputKind::Regex},
        {"structured_outputs", Json{{"choice", Json::array({"yes", "no"})}},
         ninfer::StructuredOutputKind::Choice},
        {"structured_outputs", Json{{"grammar", "root ::= [0-9]+"}},
         ninfer::StructuredOutputKind::Grammar},
        {"structured_outputs", Json{{"json_object", true}},
         ninfer::StructuredOutputKind::JsonObject},
        {"guided_json", Json{{"type", "object"}}, ninfer::StructuredOutputKind::JsonSchema},
        {"guided_json", "{\"type\":\"integer\"}", ninfer::StructuredOutputKind::JsonSchema},
        {"guided_regex", "[a-z]+", ninfer::StructuredOutputKind::Regex},
        {"guided_choice", Json::array({"yes", "no"}), ninfer::StructuredOutputKind::Choice},
        {"guided_grammar", "root ::= \"yes\" | \"no\"", ninfer::StructuredOutputKind::Grammar},
    };
    for (const auto& [field, value, kind] : active) {
        Json body                     = base_request();
        body[field]                   = value;
        const OpenAIChatRequest given = parse(body);
        failures += check(given.generation.structured_output.kind == kind &&
                              given.generation.structured_output_param == field,
                          std::string(field) + " does not reach the Engine as its constraint");
    }
    Json choice             = base_request();
    choice["guided_choice"] = Json::array({"left", "right"});
    failures += check(parse(choice).generation.structured_output.choices ==
                          std::vector<std::string>{"left", "right"},
                      "guided_choice lost its options");
    Json closed = base_request();
    closed["structured_outputs"] =
        Json{{"json", Json{{"type", "object"}}}, {"disable_additional_properties", true}};
    failures += check(parse(closed).generation.structured_output.strict,
                      "disable_additional_properties does not close objects");

    // Malformed constraints, two constraints at once, or one beside response_format are refused
    // on the field that carries them.
    const std::vector<std::pair<Json, std::string>> refused = {
        {Json{{"guided_regex", "[a-"}}, "guided_regex"},
        {Json{{"guided_grammar", "root ::= missing"}}, "guided_grammar"},
        {Json{{"guided_choice", Json::array()}}, "guided_choice"},
        {Json{{"guided_choice", Json::array({"a", 1})}}, "guided_choice"},
        {Json{{"guided_json", "{not json"}}, "guided_json"},
        {Json{{"structured_outputs", Json{{"regex", "a"}, {"choice", Json::array({"a"})}}}},
         "structured_outputs.choice"},
        {Json{{"structured_outputs", Json{{"structural_tag", "{}"}}}},
         "structured_outputs.structural_tag"},
        {Json{{"structured_outputs", Json::object()}}, "structured_outputs"},
        {Json{{"guided_regex", "a"}, {"guided_choice", Json::array({"a"})}}, "guided_choice"},
        {Json{{"guided_regex", "a"}, {"response_format", Json{{"type", "json_object"}}}},
         "guided_regex"},
        {Json{{"guided_whitespace_pattern", " "}}, "guided_whitespace_pattern"},
    };
    for (const auto& [fields, param] : refused) {
        Json body = base_request();
        for (const auto& [key, value] : fields.items()) { body[key] = value; }
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == param && error.code == "invalid_response_format",
                          "a malformed or conflicting constraint is refused on " + param +
                              " (got " + error.param + ")");
    }

    Json neutral                  = base_request();
    neutral["grammar"]            = "";
    neutral["structured_outputs"] = nullptr;
    neutral["guided_json"]        = nullptr;
    neutral["guided_regex"]       = nullptr;
    neutral["guided_choice"]      = nullptr;
    neutral["guided_grammar"]     = nullptr;
    const OpenAIChatRequest plain = parse(neutral);
    failures +=
        check(plain.generation.messages.size() == 1 &&
                  plain.generation.structured_output.kind == ninfer::StructuredOutputKind::None,
              "neutral constrained-decoding extension values constrain nothing");

    // A server without grammar masks refuses a constraint on the field that asked for it, or
    // drops it under --unconstrained-response-format.
    Json regex                          = base_request();
    regex["guided_regex"]               = "[a-z]+";
    const GenerationRequest constrained = parse(regex).generation;
    const ApiError unavailable =
        api_error([&] { (void)drop_unavailable_constraints(constrained, false, false); });
    failures += check(unavailable.code == "response_format_not_supported" &&
                          unavailable.param == "guided_regex",
                      "a constraint ran unenforced on a server without grammar masks");
    const auto unenforced = drop_unavailable_constraints(constrained, false, true);
    failures += check(unenforced &&
                          unenforced->structured_output.kind == ninfer::StructuredOutputKind::None,
                      "--unconstrained-response-format did not drop the constraint");
    failures += check(!drop_unavailable_constraints(constrained, true, false),
                      "a server with grammar masks dropped a constraint");
    return failures;
}

Json function_tool(std::string name = "weather", bool strict = false) {
    return Json{{"type", "function"},
                {"function", Json{{"name", std::move(name)},
                                  {"description", "Get weather"},
                                  {"parameters", Json{{"type", "object"}}},
                                  {"strict", strict}}}};
}

int test_tool_name_diagnostics() {
    int failures = 0;

    Json body                                    = base_request();
    body["tools"]                               = Json::array({function_tool("weather")});
    body["tools"][0]["function"]["name"]        = "mcp.weather";
    const std::string limit_spec =
        "[A-Za-z0-9_-]{1," + std::to_string(kMaximumToolNameLength) + "}";
    const ApiError invalid_name                  = api_error([&] { (void)parse(body); });
    failures += check(invalid_name.status == 400 &&
                          invalid_name.param == "tools[0].function.name" &&
                          invalid_name.message.find("'mcp.weather'") != std::string::npos &&
                          invalid_name.message.find("11 bytes") != std::string::npos &&
                          invalid_name.message.find(limit_spec) != std::string::npos,
                      "invalid tool name rejection names the value, its length, and its location");

    body["tools"][0]["function"]["name"] = Json::array({"not", "a", "string"});
    const ApiError non_string             = api_error([&] { (void)parse(body); });
    failures += check(non_string.param == "tools[0].function.name" &&
                          non_string.message.find("must be a string") != std::string::npos &&
                          non_string.message.find("array") != std::string::npos,
                      "non-string tool name rejection reports the actual JSON type");

    body                                 = base_request();
    body["tools"]                        = Json::array({function_tool("weather")});
    body["tools"][0]["function"]["name"] = "bad\nname";
    const ApiError escaped               = api_error([&] { (void)parse(body); });
    failures += check(escaped.message.find("bad\\x0aname") != std::string::npos &&
                          escaped.message.find('\n') == std::string::npos,
                      "control characters in a rejected name are escaped, not embedded raw");

    // Regression for VS Code Copilot agent traffic: MCP activation wrappers are
    // synthesized as "activate_fallback_mcp_<server>_<tool>" and exceed the
    // OpenAI 64-byte limit; the Engine must accept them up to the shared cap.
    const std::string mcp_name =
        "activate_fallback_mcp_pgsql-tools_pgsql_get_dashboard_metric_data";
    body["tools"][0]["function"]["name"] = mcp_name;
    const OpenAIChatRequest mcp_ok        = parse(body);
    failures += check(mcp_name.size() == 65 && mcp_ok.generation.tools.size() == 1 &&
                          mcp_ok.generation.tools[0].name == mcp_name,
                      "MCP wrapper names longer than 64 bytes are accepted");

    Json history = base_request();
    history["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "hi"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_1"},
                                 {"type", "function"},
                                 {"function", Json{{"name", ""}, {"arguments", "{}"}}}}})}}});
    const ApiError history_error = api_error([&] { (void)parse(history); });
    failures += check(history_error.param == "messages[1].tool_calls[0].function.name" &&
                          history_error.message.find("must not be empty") != std::string::npos,
                      "an empty historical tool_call name reports its message location");

    Json allowed        = base_request();
    allowed["tools"]    = Json::array({function_tool("weather")});
    allowed["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "bad.name"}}})}}}};
    const ApiError allowed_error = api_error([&] { (void)parse(allowed); });
    failures += check(allowed_error.param == "tool_choice.allowed_tools.tools[0].name",
                      "invalid allowed_tools name reports its location");
    allowed["tool_choice"]["allowed_tools"]["tools"][0] =
        Json{{"type", "function"}, {"function", Json{{"name", "missing"}}}};
    failures += check(api_error([&] { (void)parse(allowed); }).param ==
                          "tool_choice.allowed_tools.tools[0].function.name",
                      "an undeclared allowed_tools name in the Chat form reports its location");

    return failures;
}

int test_tools() {
    int failures                      = 0;
    Json body                         = base_request();
    body["tools"]                     = Json::array({function_tool()});
    const OpenAIChatRequest automatic = parse(body);
    failures += check(automatic.generation.uses_tools(), "function tools default to auto");
    failures += check(prompt(automatic.generation).options.tool_jsons.size() == 1,
                      "auto tools reach PromptInput");
    // The definition keeps the member order the templates were trained on; `strict` rides along
    // for the output contract and the frontend leaves it out of the prompt.
    failures += check(
        prompt(automatic.generation).options.tool_jsons[0] ==
            R"({"type":"function","function":{"name":"weather","description":"Get weather","parameters":{"type":"object"},"strict":false}})",
        "a tool definition did not reach the prompt as name, description, parameters");
    // A second call repeats the first call's markup and name, so a request that offers tools
    // samples without the preset's presence penalty unless the request or the server names one.
    failures += check(options(automatic.generation).execution.sampling.presence_penalty == 0.0F,
                      "a request with tools kept the preset's presence penalty");
    failures += check(!options(parse(base_request()).generation).execution.sampling.presence_penalty,
                      "a request without tools lost the preset's presence penalty");
    Json penalized                = body;
    penalized["presence_penalty"] = 1.0;
    failures +=
        check(options(parse(penalized).generation).execution.sampling.presence_penalty == 1.0F,
              "a request with tools lost its own presence penalty");
    ServeOptions penalizing;
    penalizing.sampling_overrides.presence_penalty = 0.5F;
    failures += check(to_request_options(automatic.generation, penalizing,
                                         semantics(automatic.generation), true)
                              .execution.sampling.presence_penalty == 0.5F,
                      "a request with tools lost the server's presence penalty");
    Json post             = body;
    post["post_thinking"] = Json{{"temperature", 0.1}};
    const ninfer::RequestOptions post_options = options(parse(post).generation);
    failures += check(post_options.execution.post_thinking_sampling &&
                          post_options.execution.post_thinking_sampling->presence_penalty == 0.0F,
                      "a request with tools kept the post-thinking preset's presence penalty");
    post["post_thinking"] = Json{{"presence_penalty", 0.7}};
    failures += check(options(parse(post).generation)
                              .execution.post_thinking_sampling->presence_penalty == 0.7F,
                      "a request with tools lost its own post-thinking presence penalty");

    body["tools"][0]["future_item_field"]                 = "ignored";
    body["tools"][0]["function"]["future_function_field"] = "ignored";
    const std::string normalized_definition = prompt(parse(body).generation).options.tool_jsons[0];
    failures += check(normalized_definition.find("future_item_field") == std::string::npos &&
                          normalized_definition.find("future_function_field") == std::string::npos,
                      "unknown tool fields do not silently alter the model prompt");

    body["tool_choice"]          = "none";
    body["parallel_tool_calls"]  = false;
    const OpenAIChatRequest none = parse(body);
    failures +=
        check(!none.generation.uses_tools() && prompt(none.generation).options.tool_jsons.empty(),
              "tool_choice none makes parallel_tool_calls neutral and removes executable tools");
    failures += check(!options(none.generation).execution.sampling.presence_penalty,
                      "tool_choice none did not restore the preset's presence penalty");

    body["parallel_tool_calls"]             = true;
    body["enable_thinking"]                 = false;
    body["tool_choice"]                     = "required";
    const GenerationRequest required_single = parse(body).generation;
    failures += check(required_single.tool_choice.forced_name == "weather" &&
                          prompt(required_single).options.forced_tool_name == "weather",
                      "required over a single callable tool forces that function");
    body["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "weather"}}}};
    failures += check(parse(body).generation.tool_choice.forced_name == "weather",
                      "named tool choice forces that function");
    body["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "missing"}}}};
    failures += check(api_error([&] { (void)parse(body); }).param == "tool_choice",
                      "named tool choice rejects a function absent from tools");
    body["enable_thinking"] = true;
    body["tool_choice"]     = Json{{"type", "function"}, {"function", Json{{"name", "weather"}}}};
    failures += check(api_error([&] { (void)prompt(parse(body).generation); }).code ==
                          "tool_choice_not_supported",
                      "a forced choice with reasoning enabled is rejected");
    body.erase("enable_thinking");
    const GenerationRequest default_reasoning = parse(body).generation;
    failures += check(semantics(default_reasoning).enable_thinking == false &&
                          prompt(default_reasoning).options.enable_thinking == false &&
                          prompt(default_reasoning).options.forced_tool_name == "weather",
                      "a forced choice turns off reasoning that only a default enabled");
    ServeOptions thinking_server;
    thinking_server.enable_thinking = true;
    failures +=
        check(resolve_prompt_semantics(default_reasoning, thinking_server).enable_thinking == false,
              "a forced choice turns off reasoning that the server default enables");
    ServeOptions effort_server;
    effort_server.default_reasoning_effort = RequestedReasoningEffort::Low;
    const ResolvedPromptSemantics forced_effort =
        resolve_prompt_semantics(default_reasoning, effort_server);
    failures += check(forced_effort.enable_thinking == false && !forced_effort.reasoning_effort,
                      "a forced choice turns off reasoning that the server default effort enables");
    body["reasoning_effort"] = "high";
    failures += check(api_error([&] { (void)prompt(parse(body).generation); }).code ==
                          "tool_choice_not_supported",
                      "a forced choice with a requested reasoning effort is rejected");
    body.erase("reasoning_effort");

    {
        Json plain = base_request();
        const GenerationRequest omitted = parse(plain).generation;
        const ResolvedPromptSemantics defaulted = resolve_prompt_semantics(omitted, effort_server);
        failures += check(defaulted.enable_thinking == true &&
                              defaulted.reasoning_effort == ninfer::ReasoningEffort::Low,
                          "the server default effort applies when the request names none");
        plain["reasoning_effort"] = "high";
        const ResolvedPromptSemantics explicit_effort =
            resolve_prompt_semantics(parse(plain).generation, effort_server);
        failures += check(explicit_effort.reasoning_effort == ninfer::ReasoningEffort::High,
                          "a request effort overrides the server default effort");
        plain["reasoning_effort"] = "off";
        const ResolvedPromptSemantics off_effort =
            resolve_prompt_semantics(parse(plain).generation, effort_server);
        failures += check(off_effort.enable_thinking == false &&
                              off_effort.reasoning_effort == ninfer::ReasoningEffort::None,
                          "reasoning_effort='off' aliases 'none' and disables thinking");
        plain.erase("reasoning_effort");
        plain["enable_thinking"] = false;
        const ResolvedPromptSemantics disabled =
            resolve_prompt_semantics(parse(plain).generation, effort_server);
        failures += check(disabled.enable_thinking == false && !disabled.reasoning_effort,
                          "a request that disables thinking ignores the server default effort");
    }

    body                        = base_request();
    body["tools"]               = Json::array({function_tool(), function_tool("search")});
    body["tool_choice"]         = "required";
    const ApiError over_several = api_error([&] { (void)parse(body); });
    failures += check(over_several.code == "tool_choice_not_supported" &&
                          over_several.message.find("several tools") != std::string::npos,
                      "required over several tools stays rejected");

    body          = base_request();
    body["tools"] = Json::array({function_tool(), function_tool("search")});
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "search"}}})}}}};
    const GenerationRequest allowed = parse(body).generation;
    failures += check(allowed.tools.size() == 1 && allowed.tools[0].name == "search" &&
                          prompt(allowed).options.tool_jsons.size() == 1,
                      "allowed_tools auto narrows the executable function set");
    body["tool_choice"]["allowed_tools"]["tools"][0] =
        Json{{"type", "function"}, {"function", Json{{"name", "search"}}}};
    const GenerationRequest chat_form = parse(body).generation;
    failures += check(chat_form.tools.size() == 1 && chat_form.tools[0].name == "search",
                      "allowed_tools entries in the Chat form narrow the function set");

    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"mode", "auto"},
             {"tools", Json::array({Json{{"type", "function"}, {"name", "weather"}}})}};
    const GenerationRequest direct_allowed = parse(body).generation;
    failures += check(direct_allowed.tools.size() == 1 && direct_allowed.tools[0].name == "weather",
                      "direct allowed_tools compatibility shape is accepted");
    body["tool_choice"]["mode"] = "required";
    failures += check(parse(body).generation.tool_choice.forced_name == "weather",
                      "allowed_tools narrowed to one function forces it");
    body["tool_choice"]["mode"]             = "auto";
    body["tool_choice"]["tools"][0]["name"] = "missing";
    failures += check(
        api_error([&] { (void)parse(body); }).param == "tool_choice.allowed_tools.tools[0].name",
        "allowed_tools rejects names absent from the declared tool set");

    body          = base_request();
    body["tools"] = Json::array({function_tool("weather", true)});
    const OpenAIChatRequest strict_tools = parse(body);
    failures += check(
        strict_tools.generation.tools.size() == 1 && strict_tools.generation.tools[0].strict == true &&
            prompt(strict_tools.generation).options.tool_jsons[0].find("\"strict\":true") !=
                std::string::npos,
        "a strict tool did not reach the prompt as strict");
    // Without grammar masks a Chat Completions strict flag is advisory: the tool runs non-strict.
    const auto advisory = drop_unavailable_constraints(strict_tools.generation, false, false);
    failures += check(advisory && prompt(*advisory).options.tool_jsons[0].find(
                                      "\"strict\":false") != std::string::npos,
                      "a strict tool was refused instead of advisory without grammar masks");
    {
        // --strict-tools reaches the prompt beside tools only, and a tool without the flag stays
        // apart from one that says false, which `all` covers.
        ServeOptions server;
        server.strict_tools = ninfer::StrictTools::All;
        const auto made     = [&](const Json& request) {
            const GenerationRequest generation = parse(request).generation;
            return to_prompt_input(generation, resolve_prompt_semantics(generation, server), {});
        };
        Json unsaid = body;
        unsaid["tools"][0]["function"].erase("strict");
        const auto strict_by_default = made(unsaid);
        failures += check(strict_by_default.options.strict_tools == ninfer::StrictTools::All &&
                              strict_by_default.options.tool_jsons[0].find("strict") ==
                                  std::string::npos &&
                              prompt(parse(unsaid).generation).options.strict_tools ==
                                  ninfer::StrictTools::Declared,
                          "--strict-tools did not reach a tool without strict");
        unsaid["tool_choice"] = "none";
        failures += check(made(unsaid).options.strict_tools == ninfer::StrictTools::Declared,
                          "--strict-tools reached a request without tools");
    }
    body["tools"] = Json::array({Json{{"type", "custom"},
                                      {"custom",
                                       Json{{"name", "shell"},
                                            {"description", "Run a shell command"},
                                            {"format", Json{{"type", "grammar"},
                                                             {"grammar", "start: /.+/"}}}}}}});
    const GenerationRequest custom_tools = parse(body).generation;
    failures += check(custom_tools.tools.size() == 1 && custom_tools.tools[0].name == "shell" &&
                          custom_tools.tools[0].input_schema_json.find("\"input\"") !=
                              std::string::npos &&
                          custom_tools.tools[0].input_schema_json.find("start: /.+/") !=
                              std::string::npos,
                      "custom tools are served as a single-string-input function");

    // A hosted tool is the server's to run. NInfer has no executor, and the caller is not waiting
    // on one either, so the declaration is dropped instead of failing a request the client cannot
    // change: agent harnesses declare web_search unconditionally.
    body          = base_request();
    body["tools"] = Json::array({Json{{"type", "web_search"}}, function_tool()});
    const GenerationRequest hosted = parse(body).generation;
    failures += check(hosted.tools.size() == 1 && hosted.tools[0].name == "weather",
                      "hosted web_search is dropped and the function tool survives");
    body["tools"] = Json::array({Json{{"type", "web_search_preview_2025_03_11"}}});
    failures += check(parse(body).generation.tools.empty(),
                      "dated hosted tool spellings are dropped by family");
    body["tools"] = Json::array({Json{{"type", "web_search"}}});
    failures += check(!parse(body).generation.uses_tools(),
                      "a request whose only tool is hosted still parses, with no callable tools");

    // parallel_tool_calls=false is honoured by trimming the response to one call rather than
    // refused; the request must survive parsing for that to be possible.
    body                        = base_request();
    body["tools"]               = Json::array({function_tool()});
    body["parallel_tool_calls"] = false;
    const GenerationRequest sequential = parse(body).generation;
    failures += check(!sequential.parallel_tool_calls && sequential.uses_tools(),
                      "parallel_tool_calls=false is accepted alongside tools");
    body["parallel_tool_calls"] = true;
    failures += check(parse(body).generation.parallel_tool_calls,
                      "parallel_tool_calls=true is the default contract");
    body["parallel_tool_calls"] = false;
    body.erase("tools");
    failures += check(parse(body).generation.tools.empty(),
                      "parallel_tool_calls=false is neutral without tools");
    body["tool_choice"] = "auto";
    failures +=
        check(parse(body).generation.tools.empty(), "tool_choice auto is neutral without tools");

    Json history = base_request();
    history["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "weather?"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_1"},
                                 {"type", "function"},
                                 {"function", Json{{"name", "weather"},
                                                   {"arguments", R"({"city": "Oslo"})"}}}}})}},
         Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "sunny"}}});
    failures += check(parse(history).generation.has_tool_history(),
                      "tool-call history lowers to Engine tool history");

    Json mixed_assistant        = base_request();
    mixed_assistant["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "inspect"}},
         Json{{"role", "assistant"},
              {"content", "I will inspect it"},
              {"tool_calls",
               Json::array({Json{
                   {"id", "call_2"},
                   {"type", "function"},
                   {"function", Json{{"name", "inspect"}, {"arguments", R"({"path":"a"})"}}}}})}}});
    const GenerationRequest mixed_request  = parse(mixed_assistant).generation;
    const ninfer::PromptInput mixed_prompt = prompt(mixed_request);
    failures += check(mixed_request.messages[1].cache_boundary_after &&
                          !mixed_request.messages[1].content[0].cache_boundary_after &&
                          !mixed_prompt.context_cache.markers.empty() &&
                          mixed_prompt.context_cache.markers.back().location ==
                              ninfer::PromptCacheMarkerLocation::MessageBoundary &&
                          mixed_prompt.context_cache.markers.back().after_message_count == 2,
                      "automatic caching stops after a complete assistant text/tool-call turn");

    const Json ordered = Json::parse(
        R"({"model":"qwen","messages":[{"role":"user","content":"probe"}],"tools":[{"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}}]})");
    const ninfer::PromptInput ordered_prompt = prompt(parse(ordered).generation);
    failures += check(
        ordered_prompt.options.tool_jsons.size() == 1 &&
            ordered_prompt.options.tool_jsons.front() ==
                R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}})",
        "OpenAI Chat changed tool-schema member order before PromptInput");
    return failures;
}

int test_messages_and_media() {
    int failures                   = 0;
    Json body                      = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", "alpha"}}, Json{{"type", "text"}, {"text", "beta"}}});
    const ninfer::PromptInput translated = prompt(parse(body).generation);
    failures += check(translated.messages[0].parts.size() == 2 &&
                          translated.messages[0].parts[0].text == "alpha" &&
                          translated.messages[0].parts[1].text == "beta",
                      "adjacent text parts preserve exact text without inserted newline");

    body                           = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "image_url"},
              {"image_url", Json{{"url", "https://example.test/a.png"}, {"detail", "auto"}}}},
         Json{{"type", "video_url"}, {"video_url", "https://example.test/a.mp4"}}});
    const GenerationRequest media = parse(body).generation;
    failures += check(media.media_item_count() == 2 &&
                          media.messages[0].content[0].kind == ContentKind::Image &&
                          media.messages[0].content[1].kind == ContentKind::Video,
                      "image and video compatibility inputs normalize to Engine media");

    failures += check(media.messages[0].content[0].image_detail == ninfer::ImageDetail::Auto,
                      "image detail auto was not kept");
    for (const auto& [name, detail] : {std::pair{"low", ninfer::ImageDetail::Low},
                                       std::pair{"high", ninfer::ImageDetail::High}}) {
        body["messages"][0]["content"][0]["image_url"]["detail"] = name;
        failures += check(parse(body).generation.messages[0].content[0].image_detail == detail,
                          "an OpenAI image detail was not carried to the media");
    }
    body["messages"][0]["content"][0]["image_url"]["detail"] = "original";
    failures += check(api_error([&] { (void)parse(body); }).code == "image_detail_not_supported",
                      "an unknown image detail was accepted");
    RequestLimits lenient        = limits();
    lenient.lenient_image_detail = true;
    const auto lenient_media     = parse_chat_completion_request(body, lenient).generation;
    failures += check(lenient_media.messages[0].content[0].image_detail ==
                              ninfer::ImageDetail::Auto &&
                          lenient_media.messages[0].content[0].unknown_image_detail.empty(),
                      "--lenient-image-detail did not read an unknown detail as auto");
    body["messages"][0]["content"][0]["image_url"]["detail"] = "auto";

    auto content_rejected = [&](const char* role, const char* type) {
        Json invalid                   = base_request();
        invalid["messages"][0]["role"] = role;
        invalid["messages"][0]["content"] =
            Json::array({Json{{"type", type}, {type, "https://example.test/x"}}});
        return api_error([&] { (void)parse(invalid); }).code == "modality_not_supported";
    };
    failures +=
        check(content_rejected("assistant", "image_url"), "assistant media history rejected");
    failures +=
        check(content_rejected("assistant", "video_url"), "assistant video history rejected");
    failures += check(content_rejected("system", "image_url"),
                      "system media rejected at protocol boundary");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "capture it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_capture"},
                                 {"type", "function"},
                                 {"function", Json{{"name", "capture"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"},
              {"tool_call_id", "call_capture"},
              {"content",
               Json::array({Json{{"type", "text"}, {"text", "captured"}},
                            Json{{"type", "image_url"},
                                 {"image_url", Json{{"url", "https://example.test/capture.png"},
                                                    {"detail", "auto"}}}}})}}});
    const GenerationRequest tool_image = parse(body).generation;
    failures += check(tool_image.messages.back().role == ninfer::ChatRole::Tool &&
                          tool_image.messages.back().tool_call_id == "call_capture" &&
                          tool_image.messages.back().content.size() == 2 &&
                          tool_image.messages.back().content[0].kind == ContentKind::Text &&
                          tool_image.messages.back().content[1].kind == ContentKind::Image,
                      "tool result text and image parts normalize to one tool turn");

    body["messages"].back()["content"] = Json::array(
        {Json{{"type", "video_url"}, {"video_url", "https://example.test/capture.mp4"}}});
    const GenerationRequest tool_video = parse(body).generation;
    failures += check(tool_video.messages.back().role == ninfer::ChatRole::Tool &&
                          tool_video.messages.back().content.size() == 1 &&
                          tool_video.messages.back().content[0].kind == ContentKind::Video,
                      "a tool result's video is a media part of its turn");

    body = base_request();
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "input_audio"}, {"input_audio", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "input audio rejected");
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "file"}, {"file", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "file input rejected");

    body                        = base_request();
    body["messages"][0]["name"] = "speaker";
    const GenerationRequest named_user = parse(body).generation;
    failures += check(named_user.messages.size() == 1 &&
                          named_user.messages[0].role == ninfer::ChatRole::User &&
                          named_user.messages[0].content.size() == 1,
                      "user message name is accepted and ignored");

    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls",
         Json::array({Json{{"id", "call_1"},
                           {"type", "function"},
                           {"function", Json{{"name", "get_status"}, {"arguments", "{}"}}}}})}});
    body["messages"].push_back(Json{
        {"role", "tool"}, {"name", "get_status"}, {"tool_call_id", "call_1"}, {"content", "ok"}});
    const GenerationRequest named_tool_history = parse(body).generation;
    const ChatTurn& named_tool                 = named_tool_history.messages.back();
    failures += check(named_tool.role == ninfer::ChatRole::Tool &&
                          named_tool.tool_call_id == "call_1" && !named_tool.tool_result_name &&
                          named_tool.content.size() == 1 && named_tool.content[0].text == "ok",
                      "tool message name is an ignored compatibility extension");

    body["messages"].back()["name"] = Json::array();
    failures +=
        check(api_error([&] { (void)parse(body); }).message == "message name must be a string",
              "tool message name remains type checked");

    body                           = base_request();
    body["messages"][0]["name"]    = "";
    body["messages"][0]["content"] = Json::array();
    failures += check(parse(body).generation.messages[0].content.empty(),
                      "empty names and empty content arrays remain neutral");

    body = base_request();
    body["messages"].push_back(
        Json{{"role", "assistant"},
             {"content", Json::array({Json{{"type", "refusal"}, {"refusal", "part"}}})},
             {"refusal", "top-level"}});
    const GenerationRequest refusal_history = parse(body).generation;
    const ChatTurn& refusal                 = refusal_history.messages.back();
    failures += check(refusal.content.size() == 2 && refusal.content[0].text == "part" &&
                          refusal.content[1].text == "top-level",
                      "assistant refusal history is preserved as assistant text");

    body = base_request();
    body["messages"].push_back(Json{{"role", "assistant"}});
    failures += check(parse(body).generation.messages.back().content.empty(),
                      "an empty assistant history turn is representable");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "run it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"function_call", Json{{"name", "legacy"}, {"arguments", R"({"value":1})"}}}},
         Json{{"role", "function"}, {"name", "legacy"}, {"content", "done"}}});
    const GenerationRequest legacy = parse(body).generation;
    failures += check(legacy.messages[1].tool_calls.size() == 1 &&
                          legacy.messages[1].tool_calls[0].name == "legacy" &&
                          legacy.messages[2].role == ninfer::ChatRole::Tool,
                      "legacy function-call history lowers to Engine tool history");
    failures += check(!legacy.messages[1].tool_calls[0].id.empty() &&
                          legacy.messages[2].tool_call_id == legacy.messages[1].tool_calls[0].id,
                      "a legacy call and its result share a made id");

    // Arguments of the history: none and null are the empty object, and text that is not a JSON
    // object is a 400 that names its place.
    for (const char* arguments : {"", " ", "null"}) {
        body["messages"][1]["function_call"]["arguments"] = arguments;
        failures += check(parse(body).generation.messages[1].tool_calls[0].arguments_json == "{}",
                          "a call without arguments keeps the empty object");
    }
    for (const char* arguments : {R"({"path": "x)", "[1]", "text"}) {
        body["messages"][1]["function_call"]["arguments"] = arguments;
        try {
            (void)parse(body);
            failures += check(false, "history arguments that are no JSON object were accepted");
        } catch (const ApiException& e) {
            failures += check(e.error().param == "messages[1].function_call.arguments",
                              "the refused arguments are named");
        }
    }
    body["messages"][1]["function_call"]["arguments"] = "{}";

    body["messages"][2]["content"] = nullptr;
    failures += check(parse(body).generation.messages[2].role == ninfer::ChatRole::Tool,
                      "legacy function message accepts null content");

    body["messages"] = Json::array(
        {Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", ""},
                                 {"type", "function"},
                                 {"function", Json{{"name", "weather"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"}, {"tool_call_id", ""}, {"content", "done"}}});
    failures += check(parse(body).generation.has_tool_history(),
                      "string tool-call identifiers may be empty without changing history");

    body["messages"].back() = Json{{"role", "tool"}, {"tool_call_id", "c"}, {"content", "done"}};
    body["messages"][body["messages"].size() - 2]["tool_calls"][0]["id"] = "c";
    body["messages"][body["messages"].size() - 2]["tool_calls"][0]["function"]["name"] =
        "mcp.server.get weather";
    failures += check(parse(body).generation.has_tool_history(),
                      "history tool-call names are not restricted to the definition charset");
    return failures;
}

// JSON inside a string of the request, which the body's own limit does not see.
int test_deep_json_in_strings() {
    const auto nested = [](std::size_t levels) {
        std::string text = "1";
        for (std::size_t i = 0; i < levels; ++i) { text = "{\"a\":" + text + "}"; }
        return text;
    };
    const auto history = [&](std::size_t levels) {
        Json body        = base_request();
        body["messages"] = Json::array(
            {Json{{"role", "user"}, {"content", "go"}},
             Json{{"role", "assistant"},
                  {"content", nullptr},
                  {"tool_calls",
                   Json::array({Json{
                       {"id", "a"},
                       {"type", "function"},
                       {"function", Json{{"name", "probe"}, {"arguments", nested(levels)}}}}})}},
             Json{{"role", "tool"}, {"tool_call_id", "a"}, {"content", "ok"}}});
        return api_error([&] { (void)parse(std::move(body)); });
    };
    int failures = check(history(128).message == "no exception", "128 levels of arguments");
    for (const std::size_t levels : {std::size_t{129}, std::size_t{100000}}) {
        const ApiError error = history(levels);
        failures +=
            check(error.status == 400 && error.message.find("128 levels") != std::string::npos,
                  "arguments nested " + std::to_string(levels) + " deep: " + error.message);
    }
    return failures;
}

// The results after an assistant message take the order of its calls; results that do not each name
// a different call of that message keep the order they arrived in.
int test_tool_result_order() {
    const Json user = {{"role", "user"}, {"content", "go"}};
    const auto call = [](const char* ids) {
        Json calls = Json::array();
        for (const char id : std::string_view(ids)) {
            calls.push_back(Json{{"id", std::string(1, id)},
                                 {"type", "function"},
                                 {"function", Json{{"name", "probe"}, {"arguments", "{}"}}}});
        }
        return Json{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", std::move(calls)}};
    };
    const auto result = [](const char* id) {
        return Json{{"role", "tool"}, {"tool_call_id", id}, {"content", id}};
    };
    // The results' texts in prompt order, `.` for every other message.
    const auto order = [](Json messages) {
        Json body        = base_request();
        body["messages"] = std::move(messages);
        std::string out;
        for (const ChatTurn& turn : parse(std::move(body)).generation.messages) {
            out += turn.role == ninfer::ChatRole::Tool ? turn.content.at(0).text : ".";
        }
        return out;
    };
    int failures = 0;
    failures +=
        check(order(Json::array({user, call("abc"), result("c"), result("a"), result("b")})) ==
                  "..abc",
              "parallel tool results did not take the order of their calls");
    failures += check(order(Json::array({user, call("abc"), result("c"), result("a")})) == "..ac",
                      "part of the tool results did not take the order of the calls");
    failures += check(order(Json::array({user, call("ab"), result("b"), result("a"), user,
                                         call("ba"), result("a"), result("b"), user})) ==
                          "..ab..ba.",
                      "tool results did not follow the calls of their own assistant message");
    failures +=
        check(order(Json::array({user, call("ab"), result("b"), result("x"), result("a")})) ==
                      "..bxa" &&
                  order(Json::array({user, call("ab"), result("b"), result("a"), result("b")})) ==
                      "..bab" &&
                  order(Json::array({user, call("aab"), result("b"), result("a"), result("a")})) ==
                      "..baa",
              "tool results without a call of their own were reordered");
    failures += check(order(Json::array({user, call("ab"), result("b"), user, result("a")})) ==
                          "..b.a",
                      "a tool result was moved across another message");
    return failures;
}

int test_reasoning_and_extensions() {
    int failures = 0;
    Json body    = base_request();
    body["reasoning_effort"] = "default";
    failures += check(!parse(body).generation.reasoning_effort.has_value(),
                      "reasoning_effort default alias resolves to the server-configured level");
    body["reasoning_effort"] = "auto";
    failures += check(!parse(body).generation.reasoning_effort.has_value(),
                      "reasoning_effort auto alias resolves to the server-configured level");
    body["reasoning_effort"] = "xhigh";
    failures += check(parse(body).generation.reasoning_effort == RequestedReasoningEffort::XHigh,
                      "explicit reasoning_effort still reaches the Engine");
    body = base_request();
    body["messages"].push_back(Json{{"role", "assistant"},
                                    {"content", "answer"},
                                    {"reasoning_content", "thought"},
                                    {"reasoning", "thought"}});
    failures += check(parse(body).generation.messages.back().reasoning_content == "thought",
                      "assistant reasoning aliases normalize");
    body["messages"].back()["reasoning"] = "different";
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting assistant reasoning aliases rejected");
    body["messages"].back()["reasoning_content"] = "";
    failures += check(parse(body).generation.messages.back().reasoning_content == "different",
                      "an empty reasoning alias does not conflict with a meaningful alias");
    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"}, {"content", nullptr}, {"reasoning_content", "unfinished thought"}});
    failures +=
        check(parse(body).generation.messages.back().reasoning_content == "unfinished thought",
              "reasoning-only assistant history is preserved");

    body                         = base_request();
    body["enable_thinking"]      = true;
    body["preserve_thinking"]    = false;
    body["chat_template_kwargs"] = Json{{"enable_thinking", true}, {"preserve_thinking", false}};
    const GenerationRequest normalized = parse(body).generation;
    failures += check(normalized.enable_thinking == true && normalized.preserve_thinking == false,
                      "Qwen/vLLM template aliases normalize");
    body["chat_template_kwargs"]["enable_thinking"] = false;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting thinking aliases rejected");
    body                         = base_request();
    body["chat_template_kwargs"] = Json{{"future", 1}};
    failures +=
        check(Json::parse(parse(body).generation.chat_template_kwargs_json).at("future") == 1,
              "custom template keyword did not survive protocol parsing");
    body["chat_template_kwargs"] = Json{{"future", nullptr}};
    failures += check(parse(body).generation.messages.size() == 1,
                      "null unknown template option is neutral");

    body                        = base_request();
    body["repetition_penalty"]  = 1.0;
    body["mm_processor_kwargs"] = Json{{"max_pixels", nullptr}};
    failures +=
        check(parse(body).generation.messages.size() == 1, "neutral ecosystem defaults accepted");
    body["repetition_penalty"] = 1.1;
    failures +=
        check(api_error([&] { (void)parse(body); }).code == "repetition_penalty_not_supported",
              "non-neutral repetition penalty rejected");
    body                        = base_request();
    body["mm_processor_kwargs"] = Json{{"max_pixels", 100}};
    failures +=
        check(api_error([&] { (void)parse(body); }).code == "mm_processor_kwargs_not_supported",
              "non-empty media processor kwargs rejected");

    // Request efforts reach the template unchanged; the compiled template renders one it rejects
    // as its nearest accepted effort. Claude Code sends 'high', pi 'minimal'.
    body                     = base_request();
    body["reasoning_effort"] = "high";
    ResolvedPromptSemantics resolved = semantics(parse(body).generation);
    failures += check(resolved.reasoning_effort == ninfer::ReasoningEffort::High &&
                          resolved.enable_thinking == true,
                      "request effort high did not reach the template unchanged");
    body["reasoning_effort"] = "minimal";
    failures += check(semantics(parse(body).generation).reasoning_effort ==
                          ninfer::ReasoningEffort::Minimal,
                      "request effort minimal did not reach the template unchanged");

    // --default-reasoning-effort fills in for thinking requests that state no effort, and is
    // logged as the server's choice rather than the client's.
    ServeOptions server;
    server.default_reasoning_effort = RequestedReasoningEffort::Max;
    const GenerationRequest plain   = parse(base_request()).generation;
    resolved                        = resolve_prompt_semantics(plain, server);
    failures += check(resolved.reasoning_effort == ninfer::ReasoningEffort::Max &&
                          resolved.enable_thinking == true &&
                          !resolved.requested_reasoning_effort.has_value(),
                      "server effort default did not apply to a request without one");
    server.default_reasoning_effort = RequestedReasoningEffort::Medium;
    body                            = base_request();
    body["reasoning_effort"]        = "low";
    resolved                        = resolve_prompt_semantics(parse(body).generation, server);
    failures += check(resolved.reasoning_effort == ninfer::ReasoningEffort::Low &&
                          resolved.requested_reasoning_effort == RequestedReasoningEffort::Low,
                      "request effort did not override the server default");
    body                         = base_request();
    body["chat_template_kwargs"] = Json{{"reasoning_effort", "xhigh"}};
    failures += check(resolve_prompt_semantics(parse(body).generation, server).reasoning_effort ==
                          ninfer::ReasoningEffort::XHigh,
                      "template-kwargs effort did not override the server default");
    body                    = base_request();
    body["enable_thinking"] = false;
    resolved                = resolve_prompt_semantics(parse(body).generation, server);
    failures += check(!resolved.reasoning_effort && resolved.enable_thinking == false,
                      "server effort default applied to a non-thinking request");
    // Chat Completions keeps the thinking switch and the effort coupled: an effort that enables
    // thinking conflicts with a request that turns it off.
    for (const auto& disabling :
         {Json{{"enable_thinking", false}},
          Json{{"chat_template_kwargs", Json{{"enable_thinking", false}}}}}) {
        body = base_request();
        body.update(disabling);
        body["reasoning_effort"] = "high";
        failures += check(api_error([&] { (void)semantics(parse(body).generation); }).code ==
                              "conflicting_template_option",
                          "disabled thinking with an enabling effort was not refused");
    }
    body                     = base_request();
    body["enable_thinking"]  = false;
    body["reasoning_effort"] = "none";
    failures += check(semantics(parse(body).generation).enable_thinking == false,
                      "disabled thinking with reasoning_effort none was not accepted");
    server.enable_thinking = false;
    resolved               = resolve_prompt_semantics(plain, server);
    failures += check(!resolved.reasoning_effort && resolved.enable_thinking == false,
                      "server effort default overrode --no-thinking");
    body                     = base_request();
    body["reasoning_effort"] = "medium";
    resolved                 = resolve_prompt_semantics(parse(body).generation, server);
    failures += check(resolved.reasoning_effort == ninfer::ReasoningEffort::Medium &&
                          resolved.enable_thinking == true,
                      "request effort under --no-thinking did not enable thinking");
    return failures;
}

// vLLM's bad_words: normalized into the Engine's options, malformed fields refused on the field,
// and refused on a server without grammar masks whatever --unconstrained-response-format says.
int test_bad_words() {
    int failures      = 0;
    Json body         = base_request();
    body["bad_words"] = Json::array({"<message", "  <think", "<message"});
    const GenerationRequest banned = parse(body).generation;
    failures += check(banned.bad_words == std::vector<std::string>{"<message", "<think"},
                      "bad_words lose leading whitespace and duplicates");
    failures += check(options(banned).execution.bad_words == banned.bad_words,
                      "bad_words reach the Engine's options");
    for (const Json& malformed : {Json("<message"), Json::array({"<a", 3}), Json::array({" "}),
                                  Json::array({std::string(300, 'x')})}) {
        body["bad_words"]    = malformed;
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == "bad_words" && error.code == "invalid_bad_words",
                          "malformed bad_words refused: " + malformed.dump().substr(0, 40));
    }
    body["bad_words"] = nullptr;
    failures += check(parse(body).generation.bad_words.empty(), "null bad_words ban nothing");
    const ApiError unavailable =
        api_error([&] { (void)drop_unavailable_constraints(banned, false, true); });
    failures += check(unavailable.code == "bad_words_not_supported" &&
                          unavailable.param == "bad_words",
                      "bad_words ran unenforced on a server without grammar masks");
    failures += check(!drop_unavailable_constraints(banned, true, false),
                      "a server with grammar masks dropped bad_words");
    return failures;
}

// NInfer's banned_scripts: normalized into the Engine's options, the server's --banned-script for
// a request that names none and none for an empty list, malformed fields refused on the field, and
// refused on a server without grammar masks.
int test_banned_scripts() {
    int failures = 0;
    Json body    = base_request();
    ServeOptions server;
    server.banned_scripts = {"Han"};
    const auto with_server = [&](const GenerationRequest& request) {
        return to_request_options(request, server, semantics(request), true);
    };
    failures += check(with_server(parse(body).generation).execution.banned_scripts ==
                          std::vector<std::string>{"Han"},
                      "a request without banned_scripts takes the server's");
    body["banned_scripts"] = Json::array();
    failures += check(with_server(parse(body).generation).execution.banned_scripts.empty(),
                      "an empty banned_scripts bans none");
    body["banned_scripts"]         = Json::array({"hira", "Katakana", "HIRAGANA"});
    const GenerationRequest banned = parse(body).generation;
    failures += check(banned.banned_scripts == std::vector<std::string>{"Hiragana", "Katakana"},
                      "banned_scripts are normalized");
    failures += check(with_server(banned).execution.banned_scripts == *banned.banned_scripts,
                      "banned_scripts reach the Engine's options");
    for (const Json& malformed : {Json("Han"), Json::array({"Han", 3}), Json::array({"Common"}),
                                  Json::array({"Klingon"})}) {
        body["banned_scripts"] = malformed;
        const ApiError error   = api_error([&] { (void)parse(body); });
        failures += check(error.param == "banned_scripts" && error.code == "invalid_banned_scripts",
                          "malformed banned_scripts refused: " + malformed.dump());
    }
    body["banned_scripts"] = nullptr;
    failures += check(!parse(body).generation.banned_scripts, "null banned_scripts is absent");
    const ApiError unavailable =
        api_error([&] { (void)drop_unavailable_constraints(banned, false, true); });
    failures += check(unavailable.code == "banned_scripts_not_supported" &&
                          unavailable.param == "banned_scripts",
                      "banned_scripts ran unenforced on a server without grammar masks");
    return failures;
}

int test_stops_and_ranges() {
    int failures                            = 0;
    Json body                               = base_request();
    body["stop"]                            = Json::array({"A", "B"});
    const ninfer::RequestOptions translated = options(parse(body).generation);
    failures += check(translated.stop.strings.size() == 4,
                      "each stop string applies to Content and Reasoning");
    failures += check(translated.stop.strings[0].channel == ninfer::OutputChannel::Content &&
                          translated.stop.strings[1].channel == ninfer::OutputChannel::Reasoning,
                      "stop channel ordering is explicit");
    failures += check(translated.stop.include_model_defaults,
                      "checkpoint stop tokens apply when ignore_eos is absent");

    body["ignore_eos"]                       = true;
    const ninfer::RequestOptions ignore_eos = options(parse(body).generation);
    failures += check(!ignore_eos.stop.include_model_defaults,
                      "ignore_eos suppresses the checkpoint's stop tokens");
    failures += check(ignore_eos.stop.strings.size() == 4,
                      "ignore_eos keeps caller-supplied stop strings");
    body.erase("stop");
    failures += check(parse(body).generation.ignore_eos, "ignore_eos parses without a stop field");
    body["ignore_eos"] = "true";
    failures += check(api_error([&] { (void)parse(body); }).param == "ignore_eos",
                      "non-boolean ignore_eos rejected");
    body.erase("ignore_eos");

    body["stop"] = Json::array({"1", "2", "3", "4", "5"});
    failures += check(api_error([&] { (void)parse(body); }).param == "stop",
                      "more than four stop strings rejected");
    body["stop"] = "";
    failures +=
        check(api_error([&] { (void)parse(body); }).param == "stop", "empty stop string rejected");

    body = base_request();
    failures += check(options(parse(body).generation).stop.include_model_defaults,
                      "an omitted ignore_eos keeps the checkpoint's own stop tokens");
    body["ignore_eos"] = false;
    failures += check(options(parse(body).generation).stop.include_model_defaults,
                      "ignore_eos false keeps the checkpoint's own stop tokens");
    body["ignore_eos"] = true;
    failures += check(parse(body).generation.ignore_eos &&
                          !options(parse(body).generation).stop.include_model_defaults,
                      "ignore_eos suppresses the checkpoint's own stop tokens");
    body["stop"] = Json::array({"A"});
    failures += check(options(parse(body).generation).stop.strings.size() == 2 &&
                          !options(parse(body).generation).stop.include_model_defaults,
                      "ignore_eos leaves caller stop strings in place");
    body.erase("stop");
    body["ignore_eos"] = "true";
    failures += check(api_error([&] { (void)parse(body); }).param == "ignore_eos",
                      "a non-boolean ignore_eos is rejected");

    // The translator owns the sampler value range. Above the 64-candidate domain it clamps;
    // negative values stay errors. Temperature has no upper bound and penalties none at all.
    body                                 = base_request();
    body["top_k"]                        = 100;
    body["temperature"]                  = 3.5;
    body["presence_penalty"]             = 4.0;
    body["frequency_penalty"]            = -3.0;
    const GenerationRequest wide_top_k   = parse(body).generation;
    failures += check(options(wide_top_k).execution.sampling.top_k == 64 &&
                          options(wide_top_k).execution.sampling.temperature == 3.5F &&
                          options(wide_top_k).execution.sampling.presence_penalty == 4.0F &&
                          options(wide_top_k).execution.sampling.frequency_penalty == -3.0F,
                      "Engine translator did not keep wide sampling values (top_k clamped to 64)");
    body.erase("temperature");
    body.erase("presence_penalty");
    body.erase("frequency_penalty");
    body["post_thinking"]                = Json{{"top_k", 65}};
    failures += check(options(parse(body).generation).execution.post_thinking_sampling->top_k == 64,
                      "post_thinking top_k was not clamped to the candidate domain");
    body.erase("post_thinking");
    body["top_k"]                        = -3;
    const GenerationRequest invalid_top_k = parse(body).generation;
    failures += check(api_error([&] { (void)options(invalid_top_k); }).param == "top_k",
                      "Engine translator accepted a negative top_k");
    body["top_k"]                         = 5;
    body["min_p"]                         = 1.1;
    const GenerationRequest invalid_min_p = parse(body).generation;
    failures += check(api_error([&] { (void)options(invalid_min_p); }).param == "min_p",
                      "min_p range enforced by common Engine translator");
    return failures;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                                = "answer";
    outcome.reasoning                           = "thought";
    outcome.prompt_tokens                       = 20;
    outcome.completion_tokens                   = 7;
    outcome.reasoning_tokens                    = 3;
    outcome.finish_reason                       = ninfer::FinishReason::StopToken;
    outcome.metrics.prefix_cache_hit_tokens     = 12;
    outcome.metrics.prompt_wall_seconds         = 0.04;
    outcome.metrics.generation_wall_seconds     = 0.03;
    outcome.metrics.speculative_draft_tokens    = 9;
    outcome.metrics.speculative_accepted_tokens = 6;
    return outcome;
}

OpenAIChatResponseIdentity identity() {
    return OpenAIChatResponseIdentity{.id = "chatcmpl-test", .model = "qwen", .created = 42};
}

int test_aggregate_response() {
    int failures              = 0;
    GenerationOutcome outcome = sample_outcome();
    Json response             = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["message"]["content"] == "answer" &&
                          response["choices"][0]["message"]["reasoning_content"] == "thought" &&
                          response["choices"][0]["message"]["refusal"].is_null(),
                      "aggregate response separates reasoning and content");
    failures += check(response["choices"][0]["logprobs"].is_null(),
                      "aggregate choice carries nullable logprobs");
    GenerationOutcome with_logprobs = outcome;
    with_logprobs.content_logprobs  = {logprob_record("\xE4\xBD", -0.5F),
                                       logprob_record("x", -9999.0F)};
    const Json reported =
        Json::parse(make_chat_completion_response(identity(), with_logprobs, 2));
    const Json& entry = reported["choices"][0]["logprobs"]["content"][0];
    failures +=
        check(reported["choices"][0]["logprobs"]["content"].size() == 2 &&
                  reported["choices"][0]["logprobs"]["refusal"].is_null() &&
                  entry["token"] == "\xEF\xBF\xBD\xEF\xBF\xBD" &&
                  entry["bytes"] == Json::array({0xE4, 0xBD}) && entry["logprob"] == -0.5 &&
                  entry["top_logprobs"].size() == 2 && entry["top_logprobs"][1]["token"] == "a" &&
                  entry["top_logprobs"][1]["bytes"] == Json::array({0x61}),
              "token log probabilities have the OpenAI content shape");
    failures += check(reported["choices"][0]["logprobs"]["content"][1]["logprob"] == -9999.0,
                      "a token outside its top set reports OpenAI's sentinel");
    const Json trimmed =
        Json::parse(make_chat_completion_response(identity(), with_logprobs, 0));
    failures += check(trimmed["choices"][0]["logprobs"]["content"][0]["top_logprobs"].empty(),
                      "top_logprobs 0 reports no alternatives");
    failures += check(Json::parse(make_chat_completion_response(identity(), with_logprobs))
                          ["choices"][0]["logprobs"]
                              .is_null(),
                      "logprobs stay null unless the request asked for them");
    failures += check(response["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          response["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3,
                      "aggregate usage exposes cache hits and reasoning tokens");
    failures += check(
        response["timings"]["cache_n"] == 12 && response["timings"]["prompt_n"] == 8 &&
            response["timings"]["prompt_ms"] == 40.0 &&
            response["timings"]["prompt_per_second"] == 200.0 &&
            response["timings"]["predicted_n"] == 7 &&
            response["timings"]["predicted_ms"] == 30.0 &&
            response["timings"]["predicted_per_second"] == 200.0 &&
            response["timings"]["draft_n"] == 9 && response["timings"]["draft_n_accepted"] == 6,
        "aggregate timings use exact cache and N-1 generation intervals");
    failures += check(!response.contains("id_slot") && !response.contains("session_digest"),
                      "an unretained session advertised a slot identity");
    GenerationOutcome retained = outcome;
    retained.id_slot           = 3;
    retained.session_digest    = "0123456789abcdef";
    const Json slotted = Json::parse(make_chat_completion_response(identity(), retained));
    failures += check(slotted["id_slot"] == 3 && slotted["session_digest"] == "0123456789abcdef",
                      "aggregate response omits the retained slot identity");
    GenerationOutcome malformed = outcome;
    malformed.text              = "\xC0" "a";
    const Json replaced = Json::parse(make_chat_completion_response(identity(), malformed));
    failures += check(replaced["choices"][0]["message"]["content"] == "\xEF\xBF\xBD" "a",
                      "a completion with bytes that are not UTF-8 failed to render");
    ApiError unreadable;
    unreadable.message = "bad \xC0";
    failures += check(Json::parse(make_error_body(unreadable))["error"]["message"] ==
                          "bad \xEF\xBF\xBD",
                      "an error with bytes that are not UTF-8 failed to render");

    outcome.text.clear();
    outcome.tool_calls.push_back(ninfer::GeneratedToolCall{
        .name = "Edit",
        .arguments_json =
            R"({"file_path":"/tmp/probe.cpp","old_string":"old","new_string":"new"})"});
    response         = Json::parse(make_chat_completion_response(identity(), outcome));
    const Json& call = response["choices"][0]["message"]["tool_calls"][0];
    failures += check(response["choices"][0]["finish_reason"] == "tool_calls" &&
                          response["choices"][0]["message"]["content"].is_null(),
                      "aggregate tool call has OpenAI terminal shape");
    failures += check(
        call["id"].get<std::string>().starts_with("call_") && call["function"]["name"] == "Edit" &&
            !Json::parse(call["function"]["arguments"].get<std::string>()).contains("replace_all"),
        "OpenAI adapter owns wire tool-call identifiers");
    return failures;
}

int test_stream_response() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true);
    Json role = parse_sse(stream.start());
    failures += check(role["choices"][0]["delta"]["role"] == "assistant" &&
                          role["choices"][0]["logprobs"].is_null() && role["usage"].is_null(),
                      "stream starts with role, nullable logprobs, and null usage");
    Json reasoning = parse_sse(stream.reasoning_delta("thought"));
    Json content   = parse_sse(stream.content_delta("ans"));
    failures += check(reasoning["choices"][0]["delta"]["reasoning_content"] == "thought" &&
                          content["choices"][0]["delta"]["content"] == "ans" &&
                          content["choices"][0]["logprobs"].is_null(),
                      "stream separates reasoning and content deltas");

    OpenAIChatStream logprob_stream(identity(), false, false, false, false, 1);
    (void)logprob_stream.start();
    const std::vector<ninfer::TokenLogprob> records = {logprob_record("an", -0.25F),
                                                       logprob_record("s", -0.75F)};
    const Json paired = parse_sse(logprob_stream.content_delta("ans", records));
    failures += check(paired["choices"][0]["delta"]["content"] == "ans" &&
                          paired["choices"][0]["logprobs"]["content"].size() == 2 &&
                          paired["choices"][0]["logprobs"]["content"][1]["token"] == "s" &&
                          paired["choices"][0]["logprobs"]["content"][0]["top_logprobs"].size() ==
                              1,
                      "a streamed content chunk carries its tokens' log probabilities");

    GenerationOutcome outcome             = sample_outcome();
    const std::vector<std::string> events = stream.finish(outcome);
    failures +=
        check(events.size() == 4, "finish emits buffered suffix, terminal, usage, and done");
    failures += check(parse_sse(events[0])["choices"][0]["delta"]["content"] == "wer",
                      "terminal content suffix is emitted exactly once");
    failures += check(parse_sse(events[1])["choices"][0]["finish_reason"] == "stop",
                      "stream terminal finish reason emitted");
    const Json usage = parse_sse(events[2]);
    failures += check(usage["choices"].empty() &&
                          usage["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          usage["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3 &&
                          usage["timings"]["predicted_n"] == 7,
                      "dedicated stream usage carries token accounting and terminal timings");
    failures += check(events.back() == "data: [DONE]\n\n", "stream ends with DONE sentinel");

    OpenAIChatStream choiced_stream(identity(), true, false, false, true);
    (void)choiced_stream.start();
    (void)choiced_stream.reasoning_delta("thought");
    (void)choiced_stream.content_delta("ans");
    const std::vector<std::string> choiced_events = choiced_stream.finish(outcome);
    const Json choiced_usage                      = parse_sse(choiced_events[2]);
    failures += check(choiced_usage["choices"].size() == 1 &&
                          choiced_usage["choices"][0]["delta"].empty() &&
                          choiced_usage["choices"][0]["finish_reason"].is_null() &&
                          choiced_usage["usage"]["completion_tokens"] ==
                              usage["usage"]["completion_tokens"],
                      "usage-chunk-choice keeps usage accounting with a zero-delta choice");
    // The retained slot identity rides the last chunk that carries terminal timings: the usage
    // chunk when usage is requested, otherwise the finish chunk.
    GenerationOutcome retained = sample_outcome();
    retained.id_slot           = 1;
    retained.session_digest    = "fedcba9876543210";
    OpenAIChatStream with_usage(identity(), true);
    (void)with_usage.start();
    const std::vector<std::string> usage_events = with_usage.finish(retained);
    failures += check(parse_sse(usage_events[usage_events.size() - 2])["id_slot"] == 1 &&
                          !parse_sse(usage_events[usage_events.size() - 3]).contains("id_slot"),
                      "stream usage chunk omits the retained slot identity");
    OpenAIChatStream without_usage(identity(), false);
    (void)without_usage.start();
    const std::vector<std::string> plain_events = without_usage.finish(retained);
    const Json plain_finish = parse_sse(plain_events[plain_events.size() - 2]);
    failures += check(plain_finish["choices"][0]["finish_reason"] == "stop" &&
                          plain_finish["session_digest"] == "fedcba9876543210",
                      "stream finish chunk omits the retained slot identity without usage");

    OpenAIChatStream mismatch(identity(), false);
    (void)mismatch.start();
    (void)mismatch.content_delta("different");
    failures += check(throws_logic([&] { (void)mismatch.finish(outcome); }),
                      "stream encoder rejects terminal/content divergence");

    OpenAIChatStream tool_stream(identity(), false);
    (void)tool_stream.start();
    GenerationOutcome tool_outcome;
    tool_outcome.tool_calls.push_back(ninfer::GeneratedToolCall{
        .name = "Edit", .arguments_json = R"({"file_path":"/tmp/probe.cpp"})"});
    tool_outcome.finish_reason                 = ninfer::FinishReason::StopToken;
    const std::vector<std::string> tool_events = tool_stream.finish(tool_outcome);
    const Json tool_delta                      = parse_sse(tool_events[0]);
    failures += check(
        tool_delta["choices"][0]["delta"]["tool_calls"][0]["id"].get<std::string>().starts_with(
            "call_") &&
            tool_delta["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "Edit" &&
            parse_sse(tool_events[1])["choices"][0]["finish_reason"] == "tool_calls",
        "stream encoder owns stable OpenAI tool-call shape");
    return failures;
}

// Reasoning after content (a template that opens the text block in the prompt, Inkling 2) streams
// as reasoning_content deltas after the content ones, live and as a terminal tail.
int test_stream_reasoning_after_content() {
    int failures = 0;
    OpenAIChatStream stream(identity(), false);
    (void)stream.start();
    (void)stream.content_delta("answer");
    const Json late = parse_sse(stream.reasoning_delta("checked"));
    failures += check(late["choices"][0]["delta"]["reasoning_content"] == "checked" &&
                          !late["choices"][0]["delta"].contains("content"),
                      "reasoning after content did not stream as a reasoning_content delta");
    GenerationOutcome outcome             = sample_outcome();
    outcome.text                          = "answer";
    outcome.reasoning                     = "checked twice";
    const std::vector<std::string> events = stream.finish(outcome);
    failures += check(events.size() == 3 &&
                          parse_sse(events[0])["choices"][0]["delta"]["reasoning_content"] ==
                              " twice" &&
                          parse_sse(events[1])["choices"][0]["finish_reason"] == "stop" &&
                          events[2] == "data: [DONE]\n\n",
                      "a terminal reasoning tail after content was not emitted");
    return failures;
}

int test_stream_observations() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true, true, true);
    const Json role = parse_sse(stream.start());
    failures += check(!role.contains("timings") && !role.contains("prompt_progress"),
                      "transport role chunk precedes Engine observations");

    stream.note_start(
        ninfer::GenerationStart{.prompt = {.prompt_tokens = 32}, .reused_prompt_tokens = 12});
    const Json initial = parse_sse(stream.initial_prompt_progress());
    failures +=
        check(initial["choices"][0]["delta"].empty() && initial["prompt_progress"]["total"] == 32 &&
                  initial["prompt_progress"]["cache"] == 12 &&
                  initial["prompt_progress"]["processed"] == 12 &&
                  initial["prompt_progress"]["time_ms"] == 0,
              "initial prompt progress begins at the admitted cache frontier");
    failures += check(initial["timings"]["prompt_n"] == 20 && initial["timings"]["prompt_ms"] == 0.0 &&
                          initial["timings"]["prompt_per_second"] == 0.0 &&
                          initial["timings"]["predicted_n"] == 0,
                      "initial prompt progress carries a zero prompt-only timing snapshot");

    const Json middle = parse_sse(stream.prompt_progress(ninfer::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 20,
        .elapsed_ns              = 57000000,
    }));
    failures += check(middle["prompt_progress"]["processed"] == 20 &&
                          middle["prompt_progress"]["time_ms"] == 57,
                      "prompt progress exposes a cumulative completed frontier");
    failures += check(middle["timings"]["prompt_ms"] == 57.0 &&
                          middle["timings"]["prompt_per_token_ms"] == 7.125 &&
                          middle["timings"]["prompt_per_second"] == 1000.0 * 8.0 / 57.0 &&
                          middle["timings"]["predicted_n"] == 0,
                      "prompt progress timings observe the processed suffix so far");
    const Json complete = parse_sse(stream.prompt_progress(ninfer::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 32,
        .elapsed_ns              = 100000000,
    }));
    failures +=
        check(complete["prompt_progress"]["processed"] == complete["prompt_progress"]["total"],
              "final prompt progress reaches the complete prompt");
    failures += check(complete["timings"]["prompt_per_token_ms"] == 5.0 &&
                          complete["timings"]["prompt_per_second"] == 200.0,
                      "final prompt progress timings span the complete prompt suffix");

    OpenAIChatStream plain(identity(), false, false, true);
    (void)plain.start();
    plain.note_start(
        ninfer::GenerationStart{.prompt = {.prompt_tokens = 8}, .reused_prompt_tokens = 0});
    const Json plain_progress = parse_sse(plain.initial_prompt_progress());
    failures += check(!plain_progress.contains("timings"),
                      "prompt progress omits timings without timings_per_token");

    stream.note_timing(ninfer::GenerationTimingObservation{
        .generated_tokens = 1, .prompt_elapsed_ns = 110000000, .generation_elapsed_ns = 0});
    stream.note_timing(ninfer::GenerationTimingObservation{
        .generated_tokens      = 3,
        .prompt_elapsed_ns     = 110000000,
        .generation_elapsed_ns = 20000000,
    });
    const Json content = parse_sse(stream.content_delta("answer"));
    failures +=
        check(content["timings"]["prompt_n"] == 20 && content["timings"]["predicted_n"] == 3 &&
                  content["timings"]["predicted_per_second"] == 100.0,
              "visible output uses the latest independent commit observation");

    GenerationOutcome outcome = sample_outcome();
    outcome.reasoning.clear();
    const std::vector<std::string> terminal = stream.finish(outcome);
    failures += check(parse_sse(terminal[1])["timings"]["predicted_n"] == 7,
                      "terminal usage replaces live timing with exact final accounting");
    return failures;
}

int test_common_objects() {
    int failures      = 0;
    Json unbounded          = base_request();
    unbounded["max_tokens"] = -1;
    {
        const OpenAIChatRequest parsed = parse(unbounded);
        failures += check(parsed.generation.derive_output_budget && parsed.output_tokens_explicit,
                          "max_tokens -1 takes the concurrent lane budget");
    }
    unbounded["max_tokens"] = -2;
    failures += check(api_error([&] { (void)parse(unbounded); }).param == "max_tokens",
                      "a negative max_tokens other than -1 is rejected");
    Json without_model = base_request();
    without_model.erase("model");
    failures += check(parse(without_model).model.empty(),
                      "Chat Completions accepts a request that omits the model");
    for (const Json& unnamed : {Json(""), Json(nullptr)}) {
        without_model["model"] = unnamed;
        failures += check(parse(without_model).model.empty(),
                          "Chat Completions accepts an empty or null model as the served one");
    }
    without_model["model"] = 42;
    failures += check(api_error([&] { (void)parse(without_model); }).param == "model",
                      "a model that is present must still be a string");
    const ninfer::ModelMetadata metadata{
        .model_id       = "qwen3.6-27b",
        .weights_id     = "groupwise-int",
        .vocab_size     = 248077,
        .embedding_size = 5120,
        .native_context = 262144,
        .parameters     = 27000000000ULL,
        .weight_bytes   = 17000000000ULL,
    };
    const ModelDescription text_only{
        .id = "qwen", .max_model_len = 240000, .vision = false, .metadata = metadata};
    const ModelDescription vision{
        .id = "qwen", .max_model_len = 240000, .vision = true, .metadata = metadata};
    const Json models = Json::parse(make_models_list(vision, 7));
    failures +=
        check(models["data"][0]["id"] == "qwen" && models["data"][0]["max_model_len"] == 240000 &&
                  models["data"][0]["context_window"] == 240000 &&
                  models["data"][0]["context_length"] == 240000 &&
                  models["data"][0]["modalities"]["vision"] == true,
              "models list advertises the configured context limit under every field name and "
              "vision");
    const Json list_meta = models["data"][0]["meta"];
    failures += check(list_meta["n_vocab"] == 248077 && list_meta["n_ctx"] == 240000 &&
                          list_meta["n_ctx_train"] == 262144 && list_meta["n_embd"] == 5120 &&
                          list_meta["n_params"] == 27000000000ULL &&
                          list_meta["size"] == 17000000000ULL &&
                          list_meta["ftype"] == "groupwise-int",
                      "models list exposes the llama.cpp-compatible model meta");
    failures += check(models["data"][0]["status"]["value"] == "loaded",
                      "models list marks the resident model as loaded");
    const Json index = make_api_index("qwen");
    failures += check(index["object"] == "api_base" && index["model"] == "qwen",
                      "the API base index names the configured model alias");
    bool lists_chat = false;
    for (const auto& endpoint : index["endpoints"]) {
        lists_chat = lists_chat || (endpoint["method"] == "POST" &&
                                    endpoint["path"] == "/v1/chat/completions");
    }
    failures += check(lists_chat, "the API base index lists Chat Completions");
    const Json model = Json::parse(make_model_object(text_only, 7));
    failures += check(model["max_model_len"] == 240000 && model["context_window"] == 240000 &&
                          model["context_length"] == 240000 &&
                          model["modalities"]["vision"] == false,
                      "model lookup advertises the configured context limit and vision");
    failures += check(model["meta"]["n_embd"] == 5120 && model["meta"]["n_ctx_train"] == 262144 &&
                          model["meta"]["ftype"] == "groupwise-int",
                      "model lookup exposes the llama.cpp-compatible model meta");
    failures += check(model["architecture"] ==
                          Json{{"input_modalities", Json::array({"text"})},
                               {"output_modalities", Json::array({"text"})}},
                      "a text-only server advertised media input");
    const Json vision_input = Json::array({"text", "image", "video"});
    failures += check(models["data"][0]["architecture"]["input_modalities"] == vision_input &&
                          Json::parse(make_model_object(vision, 7))["architecture"]
                                                                    ["input_modalities"] ==
                              vision_input,
                      "a --vision server did not advertise image and video input");
    ModelDescription unloaded;
    unloaded.id            = "asleep";
    unloaded.max_model_len = 65536;
    unloaded.status        = "unloaded";
    unloaded.loaded_facts  = false;
    const Json listed      = Json::parse(make_model_object(unloaded, 7));
    failures += check(listed["max_model_len"] == 65536 && listed["context_length"] == 65536 &&
                          listed["status"]["value"] == "unloaded" && !listed.contains("meta"),
                      "a model that is not loaded lost its context limit");
    const Json error = Json::parse(make_error_body(
        ApiError{.status = 400, .message = "bad", .param = "messages", .code = "invalid"}));
    failures += check(error["error"]["param"] == "messages" && error["error"]["code"] == "invalid",
                      "OpenAI common error shape remains stable");
    return failures;
}

int test_thinking_budget_extension() {
    Json body    = base_request();
    int failures = check(!parse(body).generation.thinking_budget,
                         "absent thinking_budget was not left unset");
    body["thinking_budget"] = nullptr;
    failures += check(!parse(body).generation.thinking_budget,
                      "null thinking_budget was not left unset");
    body["thinking_budget"] = 512;
    failures += check(parse(body).generation.thinking_budget == 512U,
                      "thinking_budget was not parsed");
    body["thinking_budget"] = 1;
    failures += check(parse(body).generation.thinking_budget == 1U,
                      "the smallest positive thinking_budget was rejected");
    for (const Json& invalid : {Json(0), Json(-5), Json("512"), Json(1.5), Json(true)}) {
        body["thinking_budget"] = invalid;
        failures += check(api_error([&] { (void)parse(body); }).param == "thinking_budget",
                          "invalid thinking_budget was accepted: " + invalid.dump());
    }
    return failures;
}

int test_graft_extension() {
    Json body       = base_request();
    int failures    = check(!parse(body).generation.graft, "absent graft was not left unset");
    body["graft"]   = nullptr;
    failures       += check(!parse(body).generation.graft, "null graft was not left unset");
    body["graft"]   = "";
    failures       += check(parse(body).generation.graft == "",
                            "empty graft did not explicitly select none");
    body["graft"]   = "product";
    failures       += check(parse(body).generation.graft == "product", "graft name was not parsed");
    body["graft"]   = 5;
    failures       += check(api_error([&] { (void)parse(body); }).param == "graft",
                            "non-string graft was accepted");
    return failures;
}

// llama.cpp's per-request LoRA scales: [{id, scale}], ids checked against the loaded adapters later.
int test_lora_extension() {
    Json body    = base_request();
    int failures = check(!parse(body).generation.lora, "absent lora was not left unset");
    body["lora"] = Json::array({{{"id", 1}, {"scale", 0.5}}, {{"id", 0}, {"scale", -1}}});
    const auto lora = parse(body).generation.lora;
    failures += check(lora && lora->size() == 2 && (*lora)[0].id == 1 &&
                          (*lora)[0].scale == 0.5F && (*lora)[1].id == 0 &&
                          (*lora)[1].scale == -1.0F,
                      "lora entries were not parsed in order");
    body["lora"] = Json::array();
    failures += check(parse(body).generation.lora && parse(body).generation.lora->empty(),
                      "an empty lora list did not select no adapter");
    for (const Json& invalid : {Json(5), Json::array({{{"id", 0}}}),
                                Json::array({{{"id", -1}, {"scale", 1}}}),
                                Json::array({{{"id", 8}, {"scale", 1}}}),
                                Json::array({{{"id", 0.5}, {"scale", 1}}}),
                                Json::array({{{"id", 0}, {"scale", "1"}}})}) {
        body["lora"] = invalid;
        failures += check(api_error([&] { (void)parse(body); }).param == "lora",
                          "invalid lora was accepted: " + invalid.dump());
    }
    return failures;
}

} // namespace

int test_assistant_continuation_mode() {
    int failures = 0;
    const Json trailing_assistant = Json{
        {"model", "qwen"},
        {"messages", Json::array({Json{{"role", "system"}, {"content", "system prompt"}},
                                  Json{{"role", "user"}, {"content", "question"}},
                                  Json{{"role", "assistant"}, {"content", "partial answer..."}}})}};
    // Without --assistant-prefill a trailing assistant message is history, and a new turn opens.
    failures += check(parse(trailing_assistant).generation.continuation ==
                          ninfer::PromptContinuationMode::NewAssistantTurn,
                      "a trailing assistant message became a prefill without --assistant-prefill");

    RequestLimits prefill_limits    = limits();
    prefill_limits.assistant_prefill = true;
    const auto parse_prefill        = [&](const Json& body) {
        return parse_chat_completion_request(body, prefill_limits);
    };
    Json ending_with_user = trailing_assistant;
    ending_with_user["messages"].push_back(Json{{"role", "user"}, {"content", "follow-up"}});
    failures += check(parse_prefill(ending_with_user).generation.continuation ==
                          ninfer::PromptContinuationMode::NewAssistantTurn,
                      "a conversation ending with a user message became a prefill");

    // Thinking left to the server default resolves enabled, and a prefill cannot open a
    // thinking turn, so only an explicit disable continues.
    const auto continued = parse_prefill(trailing_assistant);
    failures += check(continued.generation.continuation ==
                          ninfer::PromptContinuationMode::ContinueFinalAssistant,
                      "--assistant-prefill did not continue a trailing assistant message");
    failures += check(api_error([&] { (void)semantics(continued.generation); }).code ==
                          "assistant_prefill_not_supported",
                      "a prefill with default thinking was not refused");
    Json with_call = trailing_assistant;
    with_call["messages"].back()["tool_calls"] = Json::array(
        {Json{{"id", "call_1"},
              {"type", "function"},
              {"function", Json{{"name", "lookup"}, {"arguments", "{}"}}}}});
    failures += check(api_error([&] { (void)parse_prefill(with_call); }).code ==
                          "assistant_prefill_not_supported",
                      "a prefill carrying a tool call was accepted");
    Json no_thinking               = trailing_assistant;
    no_thinking["enable_thinking"] = false;
    const auto disabled            = parse_prefill(no_thinking);
    failures += check(semantics(disabled.generation).enable_thinking == false &&
                          prompt(disabled.generation).options.continuation ==
                              ninfer::PromptContinuationMode::ContinueFinalAssistant,
                      "a prefill with thinking disabled did not reach the prompt as a continuation");
    return failures;
}

// A Chat request that names its conversation gets the private long anchor at the end of its prompt
// that Responses (prompt_cache_key) and Anthropic (cache_control) requests get.
int test_prompt_cache_key_grants_long_anchor() {
    int failures = 0;
    failures += check(!parse(base_request()).generation.private_cache_boundary_at_prompt_end,
                      "a Chat request that names no conversation gets no long anchor");

    Json keyed                = base_request();
    keyed["prompt_cache_key"] = "pi-session-1";
    failures += check(parse(keyed).generation.private_cache_boundary_at_prompt_end,
                      "a Chat prompt_cache_key grants a long anchor at the end of the prompt");
    keyed["prompt_cache_key"] = nullptr;
    failures += check(!parse(keyed).generation.private_cache_boundary_at_prompt_end,
                      "a null prompt_cache_key names no conversation");
    keyed["prompt_cache_key"] = "";
    failures += check(!parse(keyed).generation.private_cache_boundary_at_prompt_end,
                      "an empty prompt_cache_key names no conversation");

    // A gateway that namespaces keys per user sends more than the API's 64 bytes.
    keyed["prompt_cache_key"] = std::string(ninfer::kMaximumContextCacheSessionKeyBytes, 'k');
    failures += check(parse(keyed).generation.private_cache_boundary_at_prompt_end,
                      "a prompt_cache_key up to the session-key limit is accepted");
    keyed["prompt_cache_key"] = std::string(ninfer::kMaximumContextCacheSessionKeyBytes + 1U, 'k');
    failures += check(api_error([&] { (void)parse(keyed); }).param == "prompt_cache_key",
                      "a longer prompt_cache_key is rejected");

    Json identified                 = base_request();
    identified["safety_identifier"] = std::string(128, 'x');
    failures += check(!parse(identified).generation.messages.empty(),
                      "a safety_identifier of 128 characters is accepted");
    identified["safety_identifier"] = std::string(129, 'x');
    failures += check(api_error([&] { (void)parse(identified); }).param == "safety_identifier",
                      "a longer safety_identifier is rejected");
    return failures;
}

int main() {
    int failures = 0;
    failures += test_prompt_cache_key_grants_long_anchor();
    failures += test_graft_extension();
    failures += test_lora_extension();
    failures += test_thinking_budget_extension();
    failures += test_request_envelope_and_sampling();
    failures += test_structured_output();
    failures += test_standard_field_policy();
    failures += test_constrained_decoding_extensions();
    failures += test_tools();
    failures += test_tool_name_diagnostics();
    failures += test_messages_and_media();
    failures += test_deep_json_in_strings() + test_tool_result_order();
    failures += test_reasoning_and_extensions();
    failures += test_stops_and_ranges();
    failures += test_bad_words();
    failures += test_banned_scripts();
    failures += test_aggregate_response();
    failures += test_stream_response();
    failures += test_stream_reasoning_after_content();
    failures += test_stream_observations();
    failures += test_common_objects();
    failures += test_assistant_continuation_mode();
    if (failures == 0) { std::cout << "OpenAI Chat protocol tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
