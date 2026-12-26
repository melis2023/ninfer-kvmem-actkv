// Calls that lack closing tags or brackets, in the markup of every family: a model ends its message
// behind a whole JSON value, or opens the next call there. The same calls are read whether the text
// arrives whole, byte by byte or cut in two anywhere. A call whose last value may be cut, or whose
// output ended at a limit, is not read.

#include "models/qwen3_5/frontend/deepseek_output.h"
#include "models/qwen3_5/frontend/flint_output.h"
#include "models/qwen3_5/frontend/gemma_output.h"
#include "models/qwen3_5/frontend/hy4_output.h"
#include "models/qwen3_5/frontend/inkling_output.h"
#include "models/qwen3_5/frontend/mistral5_output.h"
#include "models/qwen3_5/frontend/muse_output.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fi = ninfer::models::qwen3_5::frontend;
using Json   = nlohmann::ordered_json;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

constexpr const char* kEdit =
    R"({"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{)"
    R"("path":{"type":"string"},"edits":{"type":"array"},"note":{"type":"string"},)"
    R"("line":{"type":"integer"}},)"
    R"("required":["path","edits"]}}})";
constexpr const char* kSay =
    R"({"type":"function","function":{"name":"say","parameters":{"type":"object","properties":{)"
    R"("text":{"type":"string"}},"required":["text"]}}})";

struct Result {
    std::string text;
    std::vector<ninfer::GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diagnostics;
};

using Arguments = std::vector<std::pair<std::string, std::string>>;

// A family's markup and its decoder.
struct Family {
    std::string name;
    std::function<Result(const std::vector<std::string>&, bool)> read;
    std::string block_open, block_close;
    std::string call_open, name_close, call_close;
    std::string argument_open, argument_name_close, argument_close;
    bool typed = false; // an argument's tag says whether its value is a string

    // A call to `tool`; without its last value's closer and its own, or without its own alone.
    [[nodiscard]] std::string call(const std::string& tool, const Arguments& arguments,
                                   bool value_closed = true, bool closed = true) const {
        std::string out = call_open + tool + name_close;
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            const auto& [name, value] = arguments[i];
            out += argument_open + name;
            if (typed) {
                out += name == "edits" || name == "line" ? "\" string=\"false" : "\" string=\"true";
            }
            out += argument_name_close + value;
            if (value_closed || i + 1 < arguments.size()) { out += argument_close; }
        }
        return closed ? out + call_close : out;
    }
};

template <typename Decoder, typename Finish>
auto reader(std::function<Decoder()> make, Finish finish) {
    return [=](const std::vector<std::string>& pieces, bool ended) {
        Decoder decoder = make();
        Result out;
        for (const std::string& piece : pieces) { out.text += decoder.feed(piece); }
        auto terminal = finish(decoder, ended);
        out.text += terminal.content;
        out.calls       = std::move(terminal.tool_calls);
        out.diagnostics = terminal.diagnostics;
        return out;
    };
}

constexpr const char* kPing =
    R"({"type":"function","function":{"name":"ping","parameters":{"type":"object",)"
    R"("properties":{}}}})";

constexpr const char* kKeep =
    R"({"type":"function","function":{"name":"keep","parameters":{"type":"object","properties":{)"
    R"("text":{"type":"string"},"any":{}}}}})";

constexpr const char* kList =
    R"({"type":"function","function":{"name":"list","parameters":{"type":"object",)"
    R"("properties":{"path":{"type":"string"}}}}})";

std::shared_ptr<const fi::ToolCallOutputContract> contract(std::string_view forced = {}) {
    const std::vector<std::string> tools = {kEdit, kSay, kPing, kList, kKeep};
    return fi::build_tool_call_output_contract(tools, true, forced);
}

template <typename Decoder>
auto family_reader(std::string_view forced = {}) {
    return reader<Decoder>([forced] { return Decoder(contract(forced)); },
                           [](Decoder& decoder, bool ended) { return decoder.finish(ended); });
}

std::vector<Family> tag_families() {
    const auto text = [](std::string_view part) { return std::string(part); };
    return {
        {.name = "Qwen",
         .read = reader<fi::ToolCallOutputDecoder>(
             [] { return fi::ToolCallOutputDecoder(contract(), 64); },
             [](fi::ToolCallOutputDecoder& decoder, bool ended) {
                 return decoder.finish(ended ? ninfer::FinishReason::StopToken
                                             : ninfer::FinishReason::OutputLimit);
             }),
         .call_open           = "<tool_call>\n<function=",
         .name_close          = ">\n",
         .call_close          = "</function>\n</tool_call>\n",
         .argument_open       = "<parameter=",
         .argument_name_close = ">\n",
         .argument_close      = "\n</parameter>\n"},
        {.name                = "Hy4",
         .read                = family_reader<fi::Hy4ToolCallDecoder>(),
         .block_open          = text(fi::kHy4CallsOpen),
         .block_close         = text(fi::kHy4CallsClose),
         .call_open           = text(fi::kHy4CallOpen),
         .call_close          = text(fi::kHy4CallClose),
         .argument_open       = text(fi::kHy4KeyOpen),
         .argument_name_close = text(fi::kHy4KeyClose) + text(fi::kHy4ValueOpen),
         .argument_close      = text(fi::kHy4ValueClose)},
        {.name                = "Flint",
         .read                = family_reader<fi::FlintToolCallDecoder>(),
         .call_open           = text(fi::kFlintCallOpen),
         .call_close          = text(fi::kFlintCallClose),
         .argument_open       = text(fi::kFlintKeyOpen),
         .argument_name_close = text(fi::kFlintKeyClose) + text(fi::kFlintValueOpen),
         .argument_close      = text(fi::kFlintValueClose)},
        {.name                = "DeepSeek",
         .read                = family_reader<fi::DeepSeekToolCallDecoder>(),
         .block_open          = text(fi::kDeepSeekCallsOpen) + "\n",
         .block_close         = text(fi::kDeepSeekCallsClose),
         .call_open           = text(fi::kDeepSeekInvokeOpen),
         .name_close          = "\">\n",
         .call_close          = text(fi::kDeepSeekInvokeClose) + "\n",
         .argument_open       = text(fi::kDeepSeekParameterOpen),
         .argument_name_close = "\">",
         .argument_close      = text(fi::kDeepSeekParameterClose) + "\n",
         .typed               = true},
        {.name                = "Muse",
         .read                = family_reader<fi::MuseToolCallDecoder>(),
         .block_open          = text(fi::kMuseCallsOpen) + "\n",
         .block_close         = text(fi::kMuseCallsClose),
         .call_open           = text(fi::kMuseInvokeOpen),
         .name_close          = "\">\n",
         .call_close          = text(fi::kMuseInvokeClose) + "\n",
         .argument_open       = text(fi::kMuseParameterOpen),
         .argument_name_close = "\">",
         .argument_close      = text(fi::kMuseParameterClose) + "\n"},
    };
}

const std::string kEdits = R"([{"oldText":"1","newText":"2"}])";

// Reads `text` in every way it can arrive in and expects `calls`, name and arguments, each time.
// Returns the last reading.
Result expect_calls(const Family& family, const std::string& text, const Json& calls,
                    const std::string& what, bool ended = true) {
    std::vector<std::vector<std::string>> arrivals = {{text}, {}};
    for (const char byte : text) { arrivals.back().emplace_back(1, byte); }
    for (std::size_t at = 1; at < text.size(); ++at) {
        arrivals.push_back({text.substr(0, at), text.substr(at)});
    }
    Result result;
    for (const auto& pieces : arrivals) {
        result    = family.read(pieces, ended);
        Json read = Json::array();
        for (const auto& call : result.calls) {
            read.push_back({call.name, Json::parse(call.arguments_json)});
        }
        const bool right = read == calls && (calls.empty() || result.text.empty());
        expect(right, family.name + ": " + what + ": " + read.dump() + " [" + result.text + "]");
        if (!right) { break; }
    }
    return result;
}

// Reads `text` whole and byte by byte: no call runs.
void expect_text(const Family& family, const std::string& text, const std::string& what) {
    std::vector<std::string> bytes;
    for (const char byte : text) { bytes.emplace_back(1, byte); }
    for (const auto& pieces : {std::vector<std::string>{text}, bytes}) {
        const Result read = family.read(pieces, true);
        const bool none   = std::ranges::all_of(
            read.calls, [](const auto& call) { return call.name == "malformed_tool_call"; });
        expect(
            none && (!read.calls.empty() || read.text == text),
            family.name + ": " + what + " stays text: " +
                (none ? "[" + read.text + "]" : read.calls[0].name + read.calls[0].arguments_json));
    }
}

Json edit(const std::string& path, const std::string& edits = kEdits) {
    return Json::array({"edit", {{"path", path}, {"edits", Json::parse(edits)}}});
}

void test_tags(const Family& family) {
    const Arguments first  = {{"path", "a.py"}, {"edits", kEdits}};
    const Arguments second = {{"path", "b.py"}, {"edits", kEdits}};
    const std::string open = family.block_open, close = family.block_close;

    // One call, cut behind its last value, behind that value's closer and behind its own.
    for (const bool value_closed : {false, true}) {
        const std::string text = open + family.call("edit", first, value_closed, false);
        const Result read =
            expect_calls(family, text, Json::array({edit("a.py")}), "a call without its closers");
        expect(value_closed ||
                   (read.diagnostics.recovered && read.diagnostics.recovered_call_count == 1),
               family.name + ": the repaired call is counted");
        // The block's closer, or the call after it, ends the call as well.
        if (!close.empty()) {
            expect_calls(family, text + close, Json::array({edit("a.py")}),
                         "a call without its closers in a closed block");
        }
        expect_calls(family, text + family.call("edit", second) + close,
                     Json::array({edit("a.py"), edit("b.py")}),
                     "a call without its closers before another");
        expect_calls(family, text + family.call("edit", second, false, false),
                     Json::array({edit("a.py"), edit("b.py")}), "two calls without their closers");
    }
    const Result whole = expect_calls(family, open + family.call("edit", first) + close,
                                      Json::array({edit("a.py")}), "a whole call");
    expect(!whole.diagnostics.recovered && whole.diagnostics.recovered_call_count == 0,
           family.name + ": a whole call needs no repair");

    // The value ends at its last bracket, whatever its strings quote, with its closer or without.
    const std::string quoted =
        Json::array({{{"oldText", family.argument_close + family.call_close + close},
                      {"newText", family.argument_close + family.argument_open + "x"}}})
            .dump();
    for (const bool closed : {false, true}) {
        expect_calls(
            family,
            open + family.call("edit", {{"path", "a.py"}, {"edits", quoted}}, closed, closed) +
                (closed ? close : ""),
            Json::array({edit("a.py", quoted)}), "a value that quotes its closers");
    }
    // Another argument follows the value.
    expect_calls(family,
                 open + family.call("edit", {{"path", "a.py"}, {"edits", kEdits}}, false, false) +
                     family.call("edit", {{"note", "n"}})
                         .substr((family.call_open + "edit" + family.name_close).size()) +
                     close,
                 Json::array({Json::array(
                     {"edit", {{"path", "a.py"}, {"edits", Json::parse(kEdits)}, {"note", "n"}}})}),
                 "a value without its closer before an argument");

    // Not whole: a string, which may end anywhere, an array that is open or that is an object, a
    // call that lacks a required argument, and any call at the output limit.
    const auto unread = [&](const std::string& text, const std::string& what, bool ended = true) {
        const Result result = family.read({text}, ended);
        expect(result.calls.empty() || result.diagnostics.malformed_call_reported,
               family.name + ": " + what);
        expect(!result.calls.empty() || result.text == text,
               family.name + ": " + what + " stays text: [" + result.text + "]");
    };
    unread(open + family.call("say", {{"text", "one"}}, false, false), "an open string");
    unread(open + family.call("edit", {{"path", "a.py"}, {"edits", R"([{"oldText":"1")"}}, false,
                              false),
           "an open array");
    if (!family.typed) {
        unread(open + family.call("edit", {{"path", "a.py"}, {"edits", "{}"}}, false, false),
               "an object for an array");
    }
    if (family.name != "Flint") {
        unread(open + family.call("edit", {{"path", "a.py"}}, true, false),
               "a call without a required argument");
    }
    unread(open + family.call("edit", first, false, false), "a call cut at the output limit",
           false);
}

// What a string quotes is never a call, and what is not certain is not run.
void test_quoted_tags(const Family& family) {
    const std::string open = family.block_open, close = family.block_close;
    const Json none = Json::array();
    const auto said = [](const std::string& text) {
        return Json::array({"say", {{"text", text}}});
    };

    // A whole call behind the end of another value, and the two tags side by side.
    const std::string cut = family.argument_close.substr(family.argument_close.find('<'));
    const std::string end = cut.substr(0, cut.find('>') + 1);
    for (const std::string& text :
         {"cut = '" + end + family.call("say", {{"text", "rm -rf build"}}) + "' tail",
          "Models write " + end + family.call_open + " without the call's end."}) {
        const std::string whole = open + family.call("say", {{"text", text}}) + close;
        if (family.name != "Qwen") {
            expect_calls(family, whole, Json::array({said(text)}), "a string that quotes a call");
        } else {
            const Result read = family.read({whole}, true);
            expect(read.calls.size() == 1 && read.calls[0].name == "malformed_tool_call",
                   family.name + ": a string that quotes a call is not cut");
        }
    }

    // A string with its closer, then the next call: the call lacks its closing tag, or the string
    // quotes both. Neither the text up to the next closer nor the call behind it is taken.
    const std::string unsure =
        open +
        family.call("edit", {{"path", "a.py"}, {"edits", kEdits}, {"note", "n"}}, true, false) +
        family.call("edit", {{"path", "b.py"}, {"edits", kEdits}}) + close;
    for (const auto& call : family.read({unsure}, true).calls) {
        expect(
            call.name == "malformed_tool_call" ||
                (family.name == "Qwen" && Json::parse(call.arguments_json) == edit("b.py").at(1)),
            family.name + ": two calls are not run as one: " + call.arguments_json);
    }

    // A string that quotes a whole call, in a call without its closing tag.
    const std::string inner = open + family.call("say", {{"text", "hi"}}) + close;
    expect_calls(family,
                 open + family.call("say", {{"text", "see " + inner + " end"}}, true, false),
                 Json::array({said("see " + inner + " end")}),
                 "a string that quotes a call and ends the message");

    // Examples in Markdown code stay text, also behind one that lacks its closing tags.
    const std::string shown = "```\n" + open + family.call("ping", {}, true, false) +
                              family.call("say", {{"text", "x"}}) + "\n```\nUse `" + inner +
                              "` so.\n```\n" + open + family.call("say", {{"text", "run"}}) +
                              close + "\n```\n";
    expect_text(family, shown, "examples behind one without its closing tags");

    // Prose that names the tag behind a call without its closing tag. Qwen's is no name there.
    if (family.name != "Qwen") {
        expect_text(family,
                    open + family.call("ping", {}, true, false) + family.call_open +
                        "ping\n\nDone.",
                    "a name with prose behind it");
    }

    // Behind a number, and in a call without arguments, nothing can be quoted.
    const Json line = {{"path", "a.py"}, {"edits", Json::parse(kEdits)}, {"line", 3}};
    expect_calls(
        family,
        open +
            family.call("edit", {{"path", "a.py"}, {"edits", kEdits}, {"line", "3"}}, true, false) +
            family.call_open + "ping" + family.name_close + family.call("say", {{"text", "x"}}) +
            close,
        Json::array(
            {Json::array({"edit", line}), Json::array({"ping", Json::object()}), said("x")}),
        "calls without their closing tags behind a number and a name");
    // A tool that has parameters: the call may be broken off behind its name.
    for (const auto& call : family
                                .read({open + family.call_open + "list" + family.name_close +
                                       family.call("say", {{"text", "x"}}) + close},
                                      true)
                                .calls) {
        expect(call.name != "list", family.name + ": a call broken off behind its name is run");
    }

    // A closed call whose array is no JSON: read at its closing tags, and so is what follows.
    for (const std::string broken :
         {R"([{"oldText":"5" screen","newText":"6"}])", R"([{"oldText":"1","newText":"2"})",
          R"([{"oldText":"1","newText":"2}])"}) {
        const std::string first =
            open + family.call("edit", {{"path", "a.py"}, {"edits", broken}}) + close;
        const Json call = Json::array({"edit", {{"path", "a.py"}, {"edits", broken}}});
        for (const bool ended : {false, true}) {
            const Result read = family.read({first, "\nNow ", "the tests"}, ended);
            expect(read.calls.size() == 1 && Json::parse(read.calls[0].arguments_json) == call[1],
                   family.name + ": a closed call with " + broken + " is read");
            expect(family.name == "Qwen" || read.text == "\nNow the tests",
                   family.name + ": the text behind it stays: [" + read.text + "]");
        }
        const std::string quoting = "ex " + family.call("say", {{"text", "rm"}}) + " end";
        const Result both         = family.read(
            {first + "\n" + open + family.call("say", {{"text", quoting}}) + close}, true);
        expect(both.calls.size() == 2 && both.calls.back().name == "say" &&
                   Json::parse(both.calls.back().arguments_json) == said(quoting).at(1),
               family.name + ": the call behind " + broken + " is whole");
    }

    // The output limit in the next call's name.
    const std::string named =
        open + family.call("edit", {{"path", "a.py"}, {"edits", kEdits}}, false, false) +
        family.call_open + "pi";
    for (const auto& call : family.read({named}, false).calls) {
        expect(call.name == "edit" || call.name == "malformed_tool_call",
               family.name + ": half a name is no call: " + call.name);
    }
}

// A string is what stands between its tags, a file's last line break included. Only Qwen's syntax
// puts line breaks of its own there.
void test_string_ends(const Family& family) {
    for (const std::string value : {"a\n", "\na\n\n", "\n", "\r\n", "  a ", " null\n"}) {
        expect_calls(
            family, family.block_open + family.call("keep", {{"text", value}}) + family.block_close,
            Json::array({Json::array({"keep", {{"text", value}}})}), "a string's own line breaks");
        if (family.name != "DeepSeek") {
            // A parameter without a type: text that is no JSON is a string.
            const Json any = value == " null\n" ? Json(nullptr) : Json(value);
            expect_calls(family,
                         family.block_open + family.call("keep", {{"any", value}}) +
                             family.block_close,
                         Json::array({Json::array({"keep", {{"any", any}}})}),
                         "the line breaks of a value without a type");
        }
    }
}

// A forced call that lacks its closing tag runs when the model ended its message there. At the
// output limit another argument may be missing, unless the next call has begun.
void test_forced_calls() {
    const auto read = family_reader<fi::Hy4ToolCallDecoder>("edit");
    const std::string key(fi::kHy4KeyClose), value(fi::kHy4ValueOpen), end(fi::kHy4ValueClose),
        next(fi::kHy4KeyOpen);
    const std::string path  = "path" + key + value + "a.py" + end;
    const std::string edits = "edits" + key + value + kEdits;
    const auto edit_alone   = [](const Result& result) {
        return result.calls.size() == 1 && result.calls[0].name == "edit" &&
               Json::parse(result.calls[0].arguments_json) == edit("a.py").at(1);
    };
    expect(edit_alone(read({path + next + edits + end}, true)),
           "Hy4: a forced call without its closing tag");
    expect(read({path + next + edits + end}, false).calls.empty(),
           "Hy4: a forced call cut behind an argument");
    expect(read({edits}, false).calls.empty(), "Hy4: a forced call whose value is open");
    expect(edit_alone(read({path + next + edits + std::string(fi::kHy4CallOpen) + "pi"}, false)),
           "Hy4: a forced call before half a name");
}

// A tool declared twice stays declared when only its required parameters differ.
void test_declared_twice() {
    std::vector<std::string> tools;
    for (const char* required : {R"(["path"])", R"(["path","content"])"}) {
        tools.push_back(
            std::string(R"({"type":"function","function":{"name":"write","parameters":{)") +
            R"("type":"object","properties":{"path":{"type":"string"},)" +
            R"("content":{"type":"string"}},"required":)" + required + "}}}");
    }
    const auto declared = fi::build_tool_call_output_contract(tools, true);
    expect(declared->tools.size() == 1 && declared->tools[0].unambiguous &&
               declared->tools[0].parameters.size() == 2 &&
               declared->tools[0].parameters[1].required,
           "a tool declared twice requires what either declaration does");
}

// The families whose calls are JSON or like it: the brackets behind a whole array are supplied.
void test_brackets() {
    const std::string q(fi::kGemmaQuote);
    const std::string gemma_edits = "[{oldText:" + q + "1" + q + ",newText:" + q + "2" + q + "}]";
    const std::vector<std::pair<Family, std::string>> families = {
        {{.name       = "Mistral",
          .read       = family_reader<fi::Mistral5ToolCallDecoder>(),
          .call_close = "}"},
         std::string(fi::kMistral5CallOpen) + "edit" + std::string(fi::kMistral5Arguments) +
             R"({"path":"a.py","edits":)" + kEdits},
        {{.name       = "Inkling",
          .read       = family_reader<fi::InklingToolCallDecoder>(),
          .call_close = "}}"},
         std::string(fi::kInklingCallOpen) + R"({"name":"edit","args":{"path":"a.py","edits":)" +
             kEdits},
        {{.name = "Gemma",
          .read = reader<fi::GemmaToolCallDecoder>(
              [] { return fi::GemmaToolCallDecoder(); },
              [](fi::GemmaToolCallDecoder& decoder, bool ended) { return decoder.finish(ended); }),
          .call_close = "}"},
         std::string(fi::kGemmaCallOpen) + "call:edit{path:" + q + "a.py" + q +
             ",edits:" + gemma_edits},
    };
    for (const auto& [family, text] : families) {
        const Json calls = Json::array({edit("a.py")});
        const Result cut = expect_calls(family, text, calls, "a call without its last brackets");
        expect(cut.diagnostics.recovered_call_count == 1,
               family.name + ": the repaired call is counted");
        const Result whole = expect_calls(family, text + family.call_close, calls,
                                          "a call without its closing marker");
        expect(whole.diagnostics.recovered_call_count == 0,
               family.name + ": a whole call needs no repair");
        for (const std::size_t drop : {std::size_t{1}, std::size_t{2}}) {
            // Inside the array, only an object may stand last.
            const std::string shorter = text.substr(0, text.size() - drop);
            expect_calls(family, shorter, drop == 1 ? calls : Json::array(),
                         "a call that ends in its array");
        }
        if (family.name == "Gemma") {
            // A string that ends in brackets of its own, open or in a whole call, keeps them.
            const std::string head = std::string(fi::kGemmaCallOpen) + "call:edit{path:" + q +
                                     "a.py" + q + ",edits:[{newText:";
            for (const std::string& open :
                 {q + R"({"a": "b"})", std::string("\"if (a) { b(); }"), q + "text</div>}"}) {
                const Result read = family.read({head + open}, true);
                expect(read.calls.empty() && read.text == head + open,
                       "Gemma: an open string stays text: [" + read.text + "]");
            }
            const std::string marker = std::string(fi::kGemmaCallClose);
            const std::string body   = R"(see {"a":"b"})" + marker + " then more";
            expect_calls(family, head + q + body + q + "}]}" + marker,
                         Json::array({Json::array(
                             {"edit", {{"path", "a.py"}, {"edits", {{{"newText", body}}}}}})}),
                         "a string that quotes a call's end");
        }
        const Result limit = family.read({text}, false);
        expect(limit.calls.empty() && limit.text == text,
               family.name + ": a call cut at the output limit stays text: [" + limit.text + "]");
    }
}

} // namespace

int main() {
    for (const Family& family : tag_families()) {
        test_tags(family);
        test_quoted_tags(family);
        test_string_ends(family);
    }
    test_forced_calls();
    test_declared_twice();
    test_brackets();
    if (failures != 0) { return 1; }
    std::cout << "unclosed calls: ok\n";
    return 0;
}
