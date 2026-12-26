#include "product/prompt_input/prompt_input.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

class TemporaryInput final {
public:
    TemporaryInput()
        : path_(std::filesystem::temp_directory_path() /
                ("ninfer-prompt-input-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                 ".json")) {}

    ~TemporaryInput() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    TemporaryInput(const TemporaryInput&)            = delete;
    TemporaryInput& operator=(const TemporaryInput&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

// The results after an assistant message take the order of its calls, as on the HTTP endpoints;
// results that do not each name a different call of that message keep the file's order.
bool tool_results_follow_their_calls() {
    const std::string user = R"({"role":"user","content":"go"})";
    // An assistant message with a call for each character of `ids`; `-` is a call without an id.
    const auto calls = [](std::string_view ids) {
        std::string list;
        for (const char id : ids) {
            list += list.empty() ? "{" : ",{";
            if (id != '-') { list += R"("id":")" + std::string(1, id) + "\","; }
            list += R"("function":{"name":"probe","arguments":{}}})";
        }
        return R"({"role":"assistant","content":null,"tool_calls":[)" + list + "]}";
    };
    const auto result = [](const std::string& id) {
        return R"({"role":"tool","tool_call_id":")" + id + R"(","content":")" + id + "\"}";
    };
    const auto unnamed = [](const std::string& text) {
        return R"({"role":"tool","content":")" + text + "\"}";
    };
    const struct {
        std::vector<std::string> messages;
        std::string_view expected; // the results' texts in prompt order, `.` for another message
        const char* failure;
    } cases[] = {
        {{user, calls("abc"), result("c"), result("a"), result("b")},
         "..abc",
         "parallel tool results did not take the order of their calls"},
        {{user, calls("abc"), result("c"), result("a")},
         "..ac",
         "part of the tool results did not take the order of the calls"},
        {{user, calls("ab"), result("b"), result("a"), calls("ba"), result("a"), result("b")},
         "..ab.ba",
         "tool results did not follow the calls of their own assistant message"},
        {{user, calls("abc"), result("c"), result("b"), user, result("a")},
         "..bc.a",
         "a tool result was moved across another message"},
        {{user, calls("ab"), result("b"), result("x"), result("a")},
         "..bxa",
         "tool results beside one of an unknown call were reordered"},
        {{user, calls("ab"), result("b"), result("a"), result("b")},
         "..bab",
         "tool results of which two name one call were reordered"},
        {{user, calls("aab"), result("b"), result("a"), result("a")},
         "..baa",
         "tool results of calls that share an id were reordered"},
        {{user, calls("ab"), result("b"), unnamed("1")},
         "..b1",
         "tool results beside one without an id were reordered"},
        {{user, calls("--"), unnamed("2"), unnamed("1")},
         "..21",
         "tool results without ids were reordered"},
        {{user, calls("a-"), unnamed("1"), result("a")},
         "..a1",
         "a result without an id was not matched to the only call without one"},
    };
    bool passed = true;
    for (const auto& [messages, expected, failure] : cases) {
        std::string json;
        for (const std::string& message : messages) {
            json += (json.empty() ? "[" : ",") + message;
        }
        const auto prompt = ninfer::product::prompt_from_messages_json(json + "]", false, false);
        std::string order;
        for (const ninfer::ChatMessage& message : prompt.messages) {
            order += message.role == ninfer::ChatRole::Tool ? message.parts.at(0).text : ".";
        }
        if (order != expected) {
            std::cerr << failure << ": " << order << " instead of " << expected << '\n';
            passed = false;
        }
    }
    // Calls without an id and their results are paired, for the templates that look one up by it.
    const auto prompt = ninfer::product::prompt_from_messages_json(
        "[" + user + "," + calls("a--") + "," + unnamed("1") + "," + result("a") + "," + unnamed("2") +
            "]",
        false, false);
    const auto& made = prompt.messages.at(1).tool_calls;
    if (made.at(0).id != "a" || made.at(1).id != "call_1_0" || made.at(2).id != "call_1_1" ||
        prompt.messages.at(2).tool_call_id != "a" ||
        prompt.messages.at(3).tool_call_id != made.at(1).id ||
        prompt.messages.at(3).parts.at(0).text != "1" ||
        prompt.messages.at(4).tool_call_id != made.at(2).id) {
        std::cerr << "calls without ids were not paired with their results\n";
        passed = false;
    }
    return passed;
}

} // namespace

int main() {
    TemporaryInput input_file;
    const std::string tool =
        R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}})";
    const std::string arguments = R"({"zeta":"last","alpha":1})";
    {
        std::ofstream output(input_file.path());
        if (!output) {
            std::cerr << "failed to create prompt-input fixture\n";
            return 1;
        }
        output << "{\"tools\":[" << tool
               << "],\"messages\":[{\"role\":\"user\",\"content\":\"probe\"},"
                  "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\","
                  "\"type\":\"function\",\"function\":{\"name\":\"probe\",\"arguments\":"
               << arguments << "}}]}]}";
    }

    const ninfer::PromptInput prompt =
        ninfer::product::prompt_from_messages(input_file.path(), false, false);
    std::ifstream stream(input_file.path());
    const std::string serialized{std::istreambuf_iterator<char>(stream),
                                  std::istreambuf_iterator<char>()};
    const auto memory = ninfer::product::prompt_from_messages_json(serialized, false, false);
    if (memory.options.tool_jsons != prompt.options.tool_jsons ||
        memory.messages.size() != prompt.messages.size() ||
        memory.messages[1].tool_calls.front().arguments_json != arguments) {
        std::cerr << "in-memory messages parsing changed tools or argument ordering\n";
        return 1;
    }
    for (const auto invalid : {"{", "{\"messages\":[]}",
                               "{\"messages\":[{\"role\":\"unknown\",\"content\":\"x\"}]}"}) {
        bool rejected = false;
        try {
            (void)ninfer::product::prompt_from_messages_json(invalid, false, false);
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { std::cerr << "invalid messages accepted\n"; return 1; }
    }
    if (!tool_results_follow_their_calls()) { return 1; }
    if (prompt.options.tool_jsons != std::vector<std::string>{tool} ||
        prompt.messages.size() != 2 || prompt.messages[1].tool_calls.size() != 1 ||
        prompt.messages[1].tool_calls.front().arguments_json != arguments) {
        std::cerr << "local messages JSON changed prompt-bearing object member order\n";
        return 1;
    }
    auto constrained = prompt;
    constrained.context_cache.markers.push_back(
        {.after_message_count      = 1,
         .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
         .after_message_part_count = 1});
    ninfer::product::apply_structured_output_instruction(
        constrained, {ninfer::StructuredOutputKind::JsonObject, {}});
    if (constrained.messages.size() != 3 ||
        constrained.messages.front().role != ninfer::ChatRole::System ||
        constrained.messages[1].parts[0].text != prompt.messages[0].parts[0].text ||
        constrained.context_cache.markers[0].after_message_count != 2 ||
        constrained.context_cache.markers[0].after_message_part_count != 1) {
        std::cerr << "structured instruction changed caller content or cache boundary\n";
        return 1;
    }
    auto leading                  = ninfer::product::prompt_from_text("answer", false);
    leading.messages.front().role = ninfer::ChatRole::System;
    leading.context_cache.markers.push_back(
        {.location                  = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary,
         .leading_instruction_bytes = 3});
    ninfer::product::apply_structured_output_instruction(
        leading, {ninfer::StructuredOutputKind::JsonObject, {}});
    if (leading.messages.size() != 1 || leading.messages[0].parts.size() != 2 ||
        leading.messages[0].parts[0].text != "answer" ||
        !leading.messages[0].parts[1].text.starts_with("\n\n") ||
        !leading.messages[0].parts[1].continues_previous ||
        leading.context_cache.markers[0].leading_instruction_bytes != 3) {
        std::cerr << "structured instruction moved caller instruction boundary\n";
        return 1;
    }
    auto formatted = prompt;
    ninfer::product::apply_response_format(
        formatted, {.kind = ninfer::StructuredOutputKind::Regex, .grammar = "a+"});
    const bool regex_kept_out =
        formatted.options.response_format.kind == ninfer::StructuredOutputKind::None;
    ninfer::product::apply_response_format(formatted,
                                           {.kind   = ninfer::StructuredOutputKind::JsonSchema,
                                            .schema = R"({"type":"object"})",
                                            .strict = true});
    if (!regex_kept_out ||
        formatted.options.response_format.kind != ninfer::StructuredOutputKind::JsonSchema ||
        formatted.options.response_format.schema != R"({"type":"object"})" ||
        formatted.messages.size() != prompt.messages.size()) {
        std::cerr << "response format did not reach the template options alone\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
