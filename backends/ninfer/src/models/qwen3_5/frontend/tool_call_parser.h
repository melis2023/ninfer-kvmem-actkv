#pragma once

#include "ninfer/request.h"

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

inline constexpr std::string_view kToolOpen  = "<tool_call>";
inline constexpr std::string_view kToolClose = "</tool_call>";

[[nodiscard]] constexpr bool is_qwen_call_delimiter(std::string_view bytes) {
    return bytes == kToolOpen || bytes == kToolClose;
}

// Qwen's tool syntax carries each argument as untyped text. This terminal contract records only
// the supported top-level JSON Schema types needed to normalize that text. A type mismatch remains
// a structured call for consumer validation; recursive validation is outside this non-strict
// contract.
struct ToolCallOutputContract {
    enum class SchemaType : std::uint8_t {
        Null    = 1U << 0U,
        Boolean = 1U << 1U,
        Integer = 1U << 2U,
        Number  = 1U << 3U,
        String  = 1U << 4U,
        Object  = 1U << 5U,
        Array   = 1U << 6U,
    };

    struct TypeSet {
        std::uint8_t bits = 0;
    };

    enum class NormalizationPolicy : std::uint8_t {
        Legacy,
        DeclaredTypes,
    };

    struct Parameter {
        std::string name;
        NormalizationPolicy policy = NormalizationPolicy::Legacy;
        TypeSet types;
        // The only strings it takes, where its schema lists them (enum, const).
        std::optional<std::vector<std::string>> strings;
        bool required = false;
    };

    struct Tool {
        std::string name;
        std::vector<Parameter> parameters;
        bool unambiguous = true;
        // Its schema requires a parameter, so a call without arguments is not a whole one.
        bool requires_arguments = false;
        // Declared `strict: true`, or made strict by PromptOptions::strict_tools: its arguments
        // are generated under its parameters' JSON Schema (schema_json) rather than as free text.
        bool strict = false;
        // The definition says `strict: true` itself, so its arguments must follow its schema.
        bool declared_strict = false;
        std::string schema_json;
    };

    std::vector<Tool> tools;
    bool enforce_declared_names = false;
    // Function whose call opener the rendered prompt already carries, empty when the model chooses
    // freely. It lives here because the prompt that carries the opener is the only thing that knows
    // it: a second, independently supplied copy could name a different tool and the continuation
    // would be attributed to that one. The Qwen decoder and, for a Gemma 4 request, the Gemma
    // decoder both start inside that call; the syntax of the opener is the model's own.
    std::string forced_tool_name;
};

// Markdown code state of a text read so far: an open fence (a run of three or more backticks or
// tildes; a run of the same character at least as long, alone on its line, closes it) or an odd
// count of backticks in the current paragraph (inline code). A tool-call marker of free output
// inside a fence is a quoted example and stays text. Inline code exists only where its closing
// backtick follows, so a call behind an unpaired backtick is settled by what comes after it.
class MarkdownCodeTracker {
public:
    void feed(std::string_view text);
    // Whether the next byte lies inside a code fence or in inline code. A line that closes the
    // fence so far has closed it.
    [[nodiscard]] bool in_code() const noexcept;
    // Whether it lies inside a code fence, or on the line that opens one.
    [[nodiscard]] bool in_fence() const noexcept;

private:
    // The unfinished line behind its indentation, as far as a fence needs it.
    struct Line {
        char lead          = '\0'; // its first character, '\0' while it is blank
        std::uint32_t run  = 0;    // how many of that character it begins with
        bool in_run        = false;
        bool bare          = true;  // nothing but white space behind that run
        std::uint32_t tail = 0;     // of that character, the run that a later part of it ends with
        bool closed        = false; // a later part holds three of them
    };

    void end_line();
    void end_ticks() noexcept;
    // Whether the line opens a fence, or closes the open one.
    [[nodiscard]] bool opens_fence() const noexcept;
    [[nodiscard]] bool closes_fence() const noexcept;

    Line line_;
    char fence_              = '\0'; // the open fence's character, '\0' when none is open
    std::uint32_t fence_len_ = 0;    // the open fence's opening run length
    // Inline code of the current paragraph: the length of the backtick run that opened it, which
    // only a run as long closes, 0 outside it; and the run that the text ends with.
    std::uint32_t span_  = 0;
    std::uint32_t ticks_ = 0;
    bool apostrophe_     = false; // the last byte is one
};

// The length of the longest suffix of `text` that begins `marker` (shorter than the marker).
[[nodiscard]] std::size_t partial_suffix(std::string_view text, std::string_view marker) noexcept;

// The answer's text around a family's calls, and which of the calls that text only shows. A call
// whose opener lies in Markdown code (MarkdownCodeTracker::in_code) is held until what follows
// settles it: a call when the model ended its message there, having left the code open, and text
// when anything but further calls follows or the output was cut. A further call that lies outside
// the code even then, behind a blank line that ends inline code, is a call in either case.
class CallText {
public:
    // What the decoder has read so far.
    struct Output {
        std::string& content; // the text to publish next
        std::vector<GeneratedToolCall>& calls;
        ToolCallParseDiagnostics& diagnostics;
    };

    // Moves the text of `pending` before the next opener, one of `tags`, to the content, drops the
    // opener and returns it. Without one it returns nothing and leaves in `pending` only what more
    // text has to settle.
    // `behind_call`: set, with that text left in `pending`, where the text comes right behind a
    // call that it settled.
    [[nodiscard]] std::string_view take_opener(std::string& pending,
                                               std::span<const std::string_view> tags, Output out,
                                               bool* behind_call = nullptr);

    // Whether the opener taken last lies in Markdown code.
    [[nodiscard]] bool in_code() const noexcept { return in_code_; }

    // Whether calls wait for the text behind them.
    [[nodiscard]] bool holds_calls() const noexcept { return !held_.empty(); }

    // Whether that opener lies in Markdown code and `body`, the text behind it, holds another
    // outside that code: an example that leaves a value open would take the call after it for the
    // rest of the value.
    [[nodiscard]] bool holds_opener(std::string_view body) const;

    // Whether the call in `body`, read at the first closers of its values (ValueReading::First),
    // ends inside one: it holds_opener(), or one of `closers`, a value's, stands in `rest`, the
    // text behind the call, before the next opener.
    [[nodiscard]] bool cuts_value(std::string_view body, std::string_view rest,
                                  std::span<const std::string_view> closers) const;

    // The call behind that opener, or behind the one that the prompt holds, has closed: `body` is
    // what the model wrote of it up to its closing tag `close`, `read` whether it was read into the
    // calls. One that was not is text; in Markdown code only its opener is, and the rest goes back
    // to `pending`.
    void close_call(bool read, std::string_view body, std::string_view close, std::string& pending,
                    Output out);
    // Prose only names the opener taken last: it is text, and `body`, what was read behind it, goes
    // back to `pending`.
    void quote_opener(std::string_view body, std::string& pending, Output out);
    // The turn ended inside that call. Returns whether it is one of the turn's calls; its text
    // joins the content otherwise. `unread`: the end of `body` that a cut left behind the calls
    // read from it, which is text.
    [[nodiscard]] bool finish_call(bool read, std::string_view body, bool ended_by_model,
                                   Output out, std::string_view unread = {});
    // The turn ended outside a call.
    void finish_text(std::string_view pending, bool ended_by_model, Output out);
    // A message ended or another began: Markdown code ends with its message.
    void begin_message(Output out);

private:
    // The first call behind the held ones that lies outside the code: where it begins in the held
    // text and among the calls, and the diagnostics before it.
    struct Outside {
        std::size_t text = 0;
        std::size_t call = 0;
        ToolCallParseDiagnostics before;
    };

    void publish(std::string_view text, Output out);
    // `markdown`: the text of a call counts as the answer's Markdown, not as a word in it.
    void hold(std::string_view text, bool markdown = false);
    // Makes the held calls that lie in the code text.
    void release(Output out);
    // Forgets the held text: its calls are settled.
    void settle();
    // Whether the calls read in Markdown code name functions. The text after a tag that the answer
    // only names can read as a call.
    [[nodiscard]] bool names_functions(Output out) const;

    MarkdownCodeTracker code_;  // of the content
    MarkdownCodeTracker shown_; // of the content with the held text behind it
    std::string_view opener_;   // the last one taken; empty for a call that the prompt opened
    std::array<std::string_view, 4> tags_{}; // the family's openers
    // Where the last opener in `body` begins, or npos.
    [[nodiscard]] std::size_t last_opener(std::string_view body) const noexcept;
    bool in_code_ = false;
    std::string held_; // calls in Markdown code as the model wrote them, and white space after them
    std::optional<Outside> outside_;
    std::string space_; // the white space after that call and those that follow it
    // The calls and diagnostics before the held ones.
    std::size_t first_ = 0;
    ToolCallParseDiagnostics before_;
    std::size_t unread_ = 0; // openers in Markdown code since the last call that was read
};

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

// `json` with the closers of the objects and arrays it leaves open, when its last byte outside
// whitespace closes one: the model ended the call after a whole value and dropped only the closers
// that follow it. Nothing when a string is open, a closer has no opener, nothing is open, or the
// text ends inside a value (an opener, a comma, a colon, a key, a number, a literal or a string),
// where appending closers would invent where the model's value ends.
[[nodiscard]] std::optional<std::string> close_trailing_containers(std::string_view json);

// A call's JSON, read a byte at a time: where its value ends, and its text with the opening quotes
// that the model left out of parameter names (`{"path": "a", line": 1}`). Only a declared
// parameter of `tool` gets one, in the object of the arguments, `arguments_depth` objects deep;
// JSON without such a name comes back as it is.
class CallJson {
public:
    explicit CallJson(const ToolCallOutputContract::Tool* tool = nullptr,
                      std::uint32_t arguments_depth            = 1)
        : tool_(tool), arguments_depth_(arguments_depth) {}

    // Whether the value is complete with this byte.
    bool take(char byte);

    // Whether a value has begun and has not ended.
    [[nodiscard]] bool open() const noexcept { return depth_ != 0; }

    [[nodiscard]] const std::string& text() const noexcept { return text_; }

    // Whether the text has quotes that the model left out.
    [[nodiscard]] bool repaired() const noexcept { return repaired_; }

private:
    // Where a name can begin or lies, in the object of the arguments.
    enum class Key : std::uint8_t { None, Expected, Bare };

    const ToolCallOutputContract::Tool* tool_;
    std::uint32_t arguments_depth_;
    std::uint32_t depth_ = 0;
    bool in_string_      = false;
    bool escaped_        = false;
    bool repaired_       = false;
    Key key_             = Key::None;
    std::size_t bare_    = 0; // where the name without its opening quote begins
    std::string text_;
};

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled,
                                std::string_view forced_tool_name = {},
                                StrictTools strict_tools          = StrictTools::Declared);

// The declared tool a generated name means. Models trained on namespaced functions write
// `functions.bash`, `bash.bash` or `bash.exec` for a declared `bash`: a name no tool declares is the
// one declared tool whose name is what precedes its first dot or follows its last one. A declared
// name, and a name that fits no tool or several, comes back as it is. The result views `name` or
// `contract`.
[[nodiscard]] std::string_view declared_tool_name(std::string_view name,
                                                  const ToolCallOutputContract& contract);

// The declared tool that a generated name means, null when there is none or no contract.
[[nodiscard]] const ToolCallOutputContract::Tool*
declared_tool(std::string_view name, const ToolCallOutputContract* contract);

// A call whose arguments came as untyped text between tags, (name, value) pairs in order (Flint's,
// Hy4's and Muse's), with each value read by its declared parameter's types; a mismatch or an
// undeclared parameter is counted in `diagnostics` and kept. A string stays as written, its first
// and last line breaks included.
[[nodiscard]] GeneratedToolCall normalize_untyped_tool_call(
    std::string_view name, std::span<const std::pair<std::string_view, std::string_view>> arguments,
    const ToolCallOutputContract& contract, ToolCallParseDiagnostics& diagnostics);

// The tags around a call's argument values in a syntax that writes them raw, without escapes
// (Flint's, Hy4's, DeepSeek's and Muse's).
struct ArgumentValueTags {
    std::span<const std::string_view> open;       // a value's opener, up to its attributes
    std::span<const std::string_view> before;     // what a call has right before that opener
    std::span<const std::string_view> close;      // its closers
    std::span<const std::string_view> next;       // what opens the next argument
    std::span<const std::string_view> call_close; // the call's closers; empty: the text's end
    std::span<const std::string_view> call_open;  // what opens the next call
};

// What a value may be, other than a string: then nothing in it quotes a tag, unless a string inside
// an array or object does.
struct JsonForms {
    std::string_view brackets; // `[`, `{` or both, which open the array or object
    bool scalar = false;       // a number, `true`, `false` or `null`
};

// How a block of calls reads: `Open` when a value has no end yet, so that the block's closing tag
// may be a quoted one and the block go on after it.
enum class CallBlockState : std::uint8_t { Read, Open, Malformed };

// Which closers a value may quote.
enum class ValueReading : std::uint8_t {
    // Those in the strings of a JSON array or object, and those of a whole argument.
    Json,
    // Those of a whole argument. An array or object that does not end is read as any other text.
    Arguments,
    // None: the first closer with a fitting successor ends its value, or the first one of all. But
    // where the next call's opener follows a closer, either the call lacks its closing tag or the
    // value quotes both, and the value is not read.
    First,
};

// What ends the text of a call or a block of them.
enum class CallTextEnd : std::uint8_t {
    Cut,     // the output limit or a stop string
    Block,   // the closing tag
    Message, // the model, without that tag
};

struct CallReading {
    ValueReading values = ValueReading::Json;
    CallTextEnd end     = CallTextEnd::Block;
};

// The calls of a block's text, appended to `out`. `read_one(at, first, call, diagnostics)` reads
// the one at `at`, moves `at` past it and returns its state. `out` stays as it was when a call is
// unreadable, unless `cut_from` is given: then the calls before it are read, and `*cut_from` is
// where the text of the one that a cut fell into begins, or the end of the text.
template <typename ReadOne>
[[nodiscard]] CallBlockState
read_call_block(std::string_view region, std::vector<GeneratedToolCall>& out,
                ToolCallParseDiagnostics& diagnostics, std::size_t* cut_from, ReadOne&& read_one) {
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics counted = diagnostics;
    std::size_t at                   = 0;
    for (;;) {
        while (at < region.size() && std::isspace(static_cast<unsigned char>(region[at])) != 0) {
            ++at;
        }
        if (at == region.size()) { break; }
        const std::size_t begin               = at;
        const ToolCallParseDiagnostics before = counted;
        GeneratedToolCall call;
        if (const CallBlockState state = read_one(at, calls.empty(), call, counted);
            state != CallBlockState::Read) {
            if (cut_from == nullptr || calls.empty()) { return state; }
            at      = begin;
            counted = before;
            break;
        }
        calls.push_back(std::move(call));
    }
    if (calls.empty()) { return CallBlockState::Malformed; }
    if (cut_from != nullptr) { *cut_from = at; }
    diagnostics = counted;
    diagnostics.structured_call_count += static_cast<std::uint32_t>(calls.size());
    out.insert(out.end(), std::make_move_iterator(calls.begin()),
               std::make_move_iterator(calls.end()));
    return CallBlockState::Read;
}

struct ArgumentValueEnd {
    std::size_t at     = 0;
    std::size_t closer = 0;     // the size of its closer; 0: missing
    bool json          = false; // a whole JSON value that is no string
};

// Where the value at `at` ends. A value may quote the tags themselves, a whole call included, so
// the closer of a quoted argument ends nothing, and one that neither the next argument nor the
// call's end follows is the value's text. An opener that does not stand where a call has one is
// text as well. Nothing when no closer ends the value (ValueReading).
// `forms`: declared_json_forms. An array or object ends with its last bracket, whatever its strings
// quote. Models leave out the closer behind one: the next argument, the call's end, the next call
// or the text's end follows instead.
[[nodiscard]] std::optional<ArgumentValueEnd>
find_argument_value_end(std::string_view text, std::size_t at, const ArgumentValueTags& tags,
                        CallReading reading, const JsonForms& forms);

// Whether a call without its closing tag may end at `at`, behind an argument or its name. `json`:
// behind an ArgumentValueEnd::json, or without an argument. A string may quote its closer with the
// next call's opener or the block's end, so behind one only the end of the message ends the call.
[[nodiscard]] bool ends_without_tag(std::string_view text, std::size_t at,
                                    const ArgumentValueTags& tags, CallReading reading, bool json);

// A call that lacked some of its closing tags or brackets was read with them supplied.
void count_repaired_call(ToolCallParseDiagnostics& diagnostics);

// The forms of a value of the parameter: those of its declared types, and none where it may be a
// string.
[[nodiscard]] JsonForms declared_json_forms(const ToolCallOutputContract::Tool* tool,
                                            std::string_view parameter) noexcept;

// Whether a call that the model ended without its closing tag is whole: `given` holds of the name
// of every parameter that its declared tool requires, and of one at least where the tool has any,
// since a call broken off behind its name looks the same as one without arguments.
template <typename Given>
[[nodiscard]] bool has_required_arguments(const ToolCallOutputContract::Tool* tool, Given given) {
    if (tool == nullptr || !tool->unambiguous) { return false; }
    bool any = tool->parameters.empty();
    for (const auto& parameter : tool->parameters) {
        const bool present = given(std::string_view(parameter.name));
        if (parameter.required && !present) { return false; }
        any = any || present;
    }
    return any;
}

// The tool whose call the prompt opened; std::invalid_argument when the contract does not declare
// it.
[[nodiscard]] const ToolCallOutputContract::Tool&
forced_tool(const ToolCallOutputContract& contract);

// Whether the prompt opens the first argument of the forced call as well as its name, in a syntax
// where only that markup ends the name (Flint's and Hy4's): a tool that requires a parameter. The
// model may otherwise continue the name into another one.
[[nodiscard]] bool forced_call_opens_argument(const ToolCallOutputContract& contract) noexcept;

// Native Qwen tool-call envelope for a structured final-response request. A strict tool's
// arguments follow its parameters' JSON Schema; another's remain non-strict values, with each
// declared parameter emitted at most once in declaration order. When the prompt opened a forced
// call, the format is the rest of that call and any further calls.
[[nodiscard]] std::string structured_tool_call_format(const ToolCallOutputContract& contract);

[[nodiscard]] bool has_strict_tools(const ToolCallOutputContract& contract) noexcept;
// Whether a definition says `strict: true` itself.
[[nodiscard]] bool declares_strict_tools(const ToolCallOutputContract& contract) noexcept;

// A strict tool's parameters' JSON Schema, normalized, under which its arguments are generated. A
// schema strict arguments cannot honor (unsupported, not an object, or uniqueItems, which only the
// final-response path enforces) throws std::invalid_argument.
[[nodiscard]] std::string strict_tool_parameters_schema(const ToolCallOutputContract::Tool& tool);

// For a response without a structured final format: free text in which every tool call follows
// the envelope above, starting inside the forced call when the prompt opened one. An XGrammar
// structural-tag format. A strict tool's schema that strict arguments cannot honor (unsupported,
// or uniqueItems, which only the final-response path enforces) throws std::invalid_argument.
[[nodiscard]] std::string tool_call_text_format(const ToolCallOutputContract& contract);

// For a constrained response that starts in thinking. A model can open a call without closing its
// thinking: the call then ends the thinking. The first format is the thinking up to its close
// marker or `call`, the family's call opener (empty without tools); the second a whole response
// whose thinking ends at a call: that text, then nothing but `calls`, the family's
// *_structured_tool_call_format.
[[nodiscard]] std::string open_reasoning_format(std::string_view close, std::string_view call);
[[nodiscard]] std::string calls_ending_reasoning_format(const std::string& reasoning,
                                                        const std::string& calls);

// `code` is the Markdown code state of the text before `text`: a marker inside a fence is skipped.
// Behind an unpaired backtick, calls in the template's form are the turn when they take the text to
// its end and `ended_by_model`; a closing backtick or other text after them makes them a quoted
// example, and a cut leaves them text.
[[nodiscard]] ParsedToolCallOutput
parse_qwen_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                            const ToolCallOutputContract& contract, MarkdownCodeTracker code = {},
                            bool ended_by_model = true);

// Incrementally publishes bytes that are provably outside a possible terminal Qwen tool-call
// suffix; a marker inside a code fence is published as text, and a call behind an unpaired backtick
// is held until what follows it settles whether it is quoted. At terminal time, valid calls are
// retained structurally. A region that opens a function but fails the strict reader goes through
// recovery: readable calls are kept and an unreadable one becomes a call to the reserved error
// tool. Only markup that never opens a function is restored verbatim. When the prompt already
// carries the opener of a forced call, the decoder is seeded with that opener, because the model
// never emits it.
class ToolCallOutputDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length);

    // A reader for the answers of a model with another call syntax, which can still write its calls
    // in these forms. The text from the opener of a call to a declared tool on, outside Markdown
    // code, is held to the end of the answer; everything else is text as it stands.
    [[nodiscard]] static ToolCallOutputDecoder
    foreign(std::shared_ptr<const ToolCallOutputContract> contract,
            std::size_t max_tool_name_length);

    [[nodiscard]] std::string feed(std::string_view text);
    // The end of a foreign answer: the held calls when they reach its end, unless the answer has
    // calls in the model's own syntax (`native_calls`), and text otherwise.
    [[nodiscard]] Terminal finish_foreign(bool native_calls);
    // `open_reasoning` is the thinking of a turn that ended without closing it. When the turn ended
    // on the model's stop token and no content was fed, complete declared calls that end that
    // thinking become the structured turn.
    [[nodiscard]] Terminal finish(FinishReason reason             = FinishReason::StopToken,
                                  std::string_view open_reasoning = {});

private:
    // Reads `text` outside a held region: publishes to `visible` and returns the bytes read, fewer
    // than given when a call behind an unpaired backtick begins (open_code_call_ then holds it).
    std::size_t scan(std::string_view text, std::string& visible);
    void publish(std::string_view bytes, std::string& visible);

    std::shared_ptr<const ToolCallOutputContract> contract_;
    std::string trailing_whitespace_;
    std::string tool_region_;
    // A call behind an unpaired backtick, from the whitespace before its marker on, while it may
    // still be the turn's call.
    std::string open_code_call_;
    // Its bytes up to the last </tool_call> whose following text was read.
    std::size_t open_code_checked_ = 0;
    // A '<' and what follows while it can still grow into a tool-call region opener.
    std::string pending_marker_;
    // Markdown code state of the published text, and of the text before the held region or call.
    MarkdownCodeTracker code_;
    MarkdownCodeTracker region_code_;
    // Bytes of tool_region_ that came from the prompt's opener rather than from the model. The
    // fallback path returns the region as ordinary content, and these must not appear there.
    std::size_t seeded_prefix_bytes_  = 0;
    std::size_t max_tool_name_length_ = 0;
    bool saw_tool_marker_             = false;
    bool fed_content_                 = false;
    bool forced_                      = false;
    bool foreign_                     = false;
    bool finished_                    = false;
};

} // namespace ninfer::models::qwen3_5::frontend
