#include "models/qwen3_5/frontend/tool_call_parser.h"

#include "text/exact_json.h"
#include "text/schema_forms.h"
#include "text/schema_normalization.h"
#include "text/structured_output.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json                = nlohmann::ordered_json;
using Contract            = ToolCallOutputContract;
using FallbackReason      = ToolCallParseFallbackReason;
using NormalizationPolicy = Contract::NormalizationPolicy;
using SchemaType          = Contract::SchemaType;
using TypeSet             = Contract::TypeSet;

constexpr std::string_view kFunctionOpen  = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParamOpen     = "<parameter=";
constexpr std::string_view kParamClose    = "</parameter>";
constexpr std::string_view kFunctionCallsOpen  = "<function_calls>";
constexpr std::string_view kFunctionCallsClose = "</function_calls>";
constexpr std::string_view kThinkOpen          = "<think>";
constexpr std::string_view kThinkClose         = "</think>";

// Reserved name for a call the recovery pass could not read. No client declares it, so the client
// answers with an unknown-tool error and nothing runs; the arguments tell the model what went wrong.
constexpr std::string_view kMalformedCallTool = "malformed_tool_call";

// Markers tried as the start of the structured turn, the first one included.
constexpr std::size_t kMaxMarkerAttempts = 16;

struct RawParameter {
    std::string_view name;
    std::string_view value;
    bool json = false; // a whole JSON value of its declared types, none of which is a string
};

struct RawToolCall {
    std::string_view name;
    std::vector<RawParameter> parameters;
    bool json_last = true; // the parameter that was read last is `json`, or there is none yet
    // Whether the syntax puts a line break before and after each value (Qwen's). In the others a
    // line break there is the value's own.
    bool framed = true;
};

enum class JsonValueKind : std::uint8_t {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Object,
    Array,
};

enum class ParameterNormalization : std::uint8_t {
    Emitted,
    Omitted,
    SchemaMismatch,
};

struct NormalizedParameter {
    ParameterNormalization disposition = ParameterNormalization::Emitted;
    std::string json_value;
};

constexpr bool is_format_whitespace(char byte) {
    return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}

constexpr bool is_ascii_digit(char byte) { return byte >= '0' && byte <= '9'; }

constexpr bool is_ascii_alphanumeric(char byte) {
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || is_ascii_digit(byte);
}

std::string_view trim_format_whitespace(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_format_whitespace(text[begin])) { ++begin; }
    std::size_t end = text.size();
    while (end > begin && is_format_whitespace(text[end - 1])) { --end; }
    return text.substr(begin, end - begin);
}

std::string rtrim_format_whitespace(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && is_format_whitespace(text[end - 1])) { --end; }
    return std::string(text.substr(0, end));
}

void skip_format_whitespace(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && is_format_whitespace(text[pos])) { ++pos; }
}

bool starts_with_at(std::string_view text, std::size_t pos, std::string_view prefix) {
    return pos <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

// A function or parameter tag. Beside the Qwen forms (<function=NAME>, <parameter=NAME>), agent
// harnesses write <function name="NAME">, <invoke name="NAME"> and <param name="NAME">. Every
// opening tag is closed by its own kind.
struct TagForm {
    std::string_view open; // followed by '=' or whitespace
    std::string_view close;
};

constexpr TagForm kFunctionForms[]  = {{"<function", "</function>"}, {"<invoke", "</invoke>"}};
constexpr TagForm kParameterForms[] = {{"<parameter", "</parameter>"}, {"<param", "</param>"}};

bool opens_tag(std::string_view text, std::size_t pos, const TagForm& form) {
    if (!starts_with_at(text, pos, form.open)) { return false; }
    const std::size_t next = pos + form.open.size();
    return next < text.size() && (text[next] == '=' || is_format_whitespace(text[next]));
}

template <std::size_t N>
const TagForm* tag_form_at(std::string_view text, std::size_t pos, const TagForm (&forms)[N]) {
    for (const TagForm& form : forms) {
        if (opens_tag(text, pos, form)) { return &form; }
    }
    return nullptr;
}

std::string_view unquote(std::string_view text) {
    text = trim_format_whitespace(text);
    if (text.size() >= 2 && (text.front() == '"' || text.front() == '\'') &&
        text.back() == text.front()) {
        return trim_format_whitespace(text.substr(1, text.size() - 2));
    }
    // A lone leading quote is an unterminated value, which callers reject as an empty name.
    if (!text.empty() && (text.front() == '"' || text.front() == '\'')) { return {}; }
    return text;
}

// The name in a tag header: `=NAME`, or a `name` attribute, quoted or not. Other attributes are
// skipped whole, so `filename="x"` never supplies the name. Empty when there is none.
std::string_view tag_name(std::string_view header) {
    header = trim_format_whitespace(header);
    if (header.starts_with('=')) { return unquote(header.substr(1)); }
    std::size_t pos = 0;
    while (pos < header.size()) {
        skip_format_whitespace(header, pos);
        const std::size_t attribute_begin = pos;
        while (pos < header.size() && header[pos] != '=' && !is_format_whitespace(header[pos])) {
            ++pos;
        }
        const std::string_view attribute = header.substr(attribute_begin, pos - attribute_begin);
        skip_format_whitespace(header, pos);
        if (pos == header.size() || header[pos] != '=') { continue; }
        ++pos;
        skip_format_whitespace(header, pos);
        std::string_view value;
        if (pos < header.size() && (header[pos] == '"' || header[pos] == '\'')) {
            const std::size_t close = header.find(header[pos], pos + 1);
            // An unterminated quoted value is malformed, not a name that runs to the `>`.
            if (close == std::string_view::npos) { return {}; }
            value = header.substr(pos + 1, close - pos - 1);
            pos   = close + 1;
        } else {
            const std::size_t value_begin = pos;
            while (pos < header.size() && !is_format_whitespace(header[pos]) &&
                   header[pos] != '/') {
                ++pos;
            }
            value = header.substr(value_begin, pos - value_begin);
        }
        if (attribute == "name") { return trim_format_whitespace(value); }
    }
    return {};
}

// The header between an opening tag's name and its '>'.
std::string_view tag_header(std::string_view text, std::size_t pos, const TagForm& form,
                            std::size_t& tag_end) {
    const std::size_t header_begin = pos + form.open.size();
    tag_end                        = text.find('>', header_begin);
    if (tag_end == std::string_view::npos) { return {}; }
    return text.substr(header_begin, tag_end - header_begin);
}

// Openers of a tool-call region: the wrapper, the container, and a bare function of any form.
constexpr std::string_view kToolMarkers[] = {
    kToolOpen, kFunctionCallsOpen, "<function=", "<function ", "<invoke=", "<invoke "};

bool could_open_marker(std::string_view prefix) {
    return std::any_of(std::begin(kToolMarkers), std::end(kToolMarkers),
                       [&](std::string_view marker) { return marker.starts_with(prefix); });
}

bool opens_marker(std::string_view text) {
    return std::any_of(std::begin(kToolMarkers), std::end(kToolMarkers),
                       [&](std::string_view marker) { return text.starts_with(marker); });
}

// A bare function inside an unclosed <tool_call> or <function_calls> belongs to that opener's
// region, so it never starts a region of its own.
bool inside_open_wrapper(std::string_view text, std::size_t pos) {
    const std::string_view before = text.substr(0, pos);
    const auto unclosed           = [&](std::string_view open, std::string_view close) {
        const std::size_t opened = before.rfind(open);
        if (opened == std::string_view::npos) { return false; }
        const std::size_t closed = before.rfind(close);
        return closed == std::string_view::npos || closed < opened;
    };
    return unclosed(kToolOpen, kToolClose) || unclosed(kFunctionCallsOpen, kFunctionCallsClose);
}

// The first region opener at or after `from`.
std::size_t find_tool_marker(std::string_view text, std::size_t from) {
    for (std::size_t pos = text.find('<', from); pos != std::string_view::npos;
         pos             = text.find('<', pos + 1)) {
        if (!opens_marker(text.substr(pos))) { continue; }
        if (starts_with_at(text, pos, kToolOpen) || starts_with_at(text, pos, kFunctionCallsOpen) ||
            !inside_open_wrapper(text, pos)) {
            return pos;
        }
    }
    return std::string_view::npos;
}

bool opens_call(std::string_view text, std::size_t pos) {
    return starts_with_at(text, pos, kToolOpen) ||
           tag_form_at(text, pos, kFunctionForms) != nullptr;
}

bool valid_function_name(std::string_view name, std::size_t max_name_length) {
    if (name.empty() || name.size() > max_name_length) { return false; }
    return std::all_of(name.begin(), name.end(), [](char byte) {
        return is_ascii_alphanumeric(byte) || byte == '_' || byte == '-';
    });
}

constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

constexpr bool admits_type(TypeSet types, SchemaType type) {
    return (types.bits & type_bit(type)) != 0;
}

bool schema_type(std::string_view name, SchemaType& type) {
    if (name == "null") {
        type = SchemaType::Null;
    } else if (name == "boolean") {
        type = SchemaType::Boolean;
    } else if (name == "integer") {
        type = SchemaType::Integer;
    } else if (name == "number") {
        type = SchemaType::Number;
    } else if (name == "string") {
        type = SchemaType::String;
    } else if (name == "object") {
        type = SchemaType::Object;
    } else if (name == "array") {
        type = SchemaType::Array;
    } else {
        return false;
    }
    return true;
}

// What a schema admits: types, and the only strings where it lists them. Every type is what a
// schema that says nothing about types admits.
struct Admitted {
    static constexpr std::uint8_t kEvery = 0x7F;

    TypeSet types{kEvery};
    std::optional<std::vector<std::string>> strings;
};

// The types that a `type` keyword names. A number may be an integer.
Admitted named_types(const Json& definition) {
    Admitted out{.types = {}};
    const auto add = [&](const Json& name) {
        SchemaType type;
        if (!name.is_string() || !schema_type(name.get_ref<const std::string&>(), type)) {
            return false;
        }
        out.types.bits |= type_bit(type);
        if (type == SchemaType::Number) { out.types.bits |= type_bit(SchemaType::Integer); }
        return true;
    };
    const bool read = definition.is_array()
                          ? !definition.empty() && std::ranges::all_of(definition, add)
                          : add(definition);
    return read ? out : Admitted{};
}

// The types of the values that `enum` or `const` lists.
Admitted listed_values(std::span<const Json> values) {
    Admitted out{.types = {}, .strings = std::vector<std::string>{}};
    for (const Json& value : values) {
        SchemaType type = SchemaType::Null;
        if (value.is_string()) {
            type = SchemaType::String;
            out.strings->push_back(value.get<std::string>());
        } else if (value.is_boolean()) {
            type = SchemaType::Boolean;
        } else if (value.is_number_integer()) {
            type = SchemaType::Integer;
        } else if (value.is_number()) {
            type = SchemaType::Number;
        } else if (value.is_object()) {
            type = SchemaType::Object;
        } else if (value.is_array()) {
            type = SchemaType::Array;
        }
        out.types.bits |= type_bit(type);
    }
    return out;
}

void intersect(Admitted& with, Admitted other) {
    with.types.bits &= other.types.bits;
    if (with.strings && other.strings) {
        std::erase_if(*with.strings, [&](const std::string& value) {
            return std::ranges::find(*other.strings, value) == other.strings->end();
        });
    } else if (other.strings) {
        with.strings = std::move(other.strings);
    }
}

void unite(Admitted& with, Admitted other) {
    const bool strings = admits_type(with.types, SchemaType::String);
    with.types.bits |= other.types.bits;
    if (!admits_type(other.types, SchemaType::String)) { return; }
    if (!strings) {
        with.strings = std::move(other.strings);
    } else if (with.strings && other.strings) {
        with.strings->insert(with.strings->end(), other.strings->begin(), other.strings->end());
    } else {
        with.strings.reset();
    }
}

using Parameters = std::vector<std::pair<std::string, Admitted>>;

// Reads what a tool's schema says about its parameters. A schema may refer to itself, so the depth
// and the number of the parts read are bounded; a part past a bound admits anything.
class SchemaReader {
public:
    explicit SchemaReader(const Json& root) : root_(root) {}

    // The parameters that the schema declares itself and those of the schemas it refers to and
    // combines. A name declared more than once admits what any of them does.
    [[nodiscard]] Parameters parameters() {
        Parameters out;
        collect(root_, 0, out);
        return out;
    }

private:
    static constexpr int kMaxDepth = 16;

    bool enter(const Json& schema, int depth) {
        return schema.is_object() && depth <= kMaxDepth && parts_left_ > 0 && --parts_left_ > 0;
    }

    // The schema that a local `$ref` names, or null.
    [[nodiscard]] const Json* referred(const Json& schema) const {
        const auto ref = schema.find("$ref");
        if (ref == schema.end() || !ref->is_string()) { return nullptr; }
        const auto& path = ref->get_ref<const std::string&>();
        if (!path.starts_with('#')) { return nullptr; }
        try {
            const Json::json_pointer pointer(path.substr(1));
            return root_.contains(pointer) ? &root_.at(pointer) : nullptr;
        } catch (const Json::exception&) { return nullptr; }
    }

    // What `schema` admits: all of its keywords hold together.
    Admitted admitted(const Json& schema, int depth) {
        Admitted out;
        if (!enter(schema, depth)) { return out; }
        if (const Json* target = referred(schema)) { intersect(out, admitted(*target, depth + 1)); }
        if (const auto type = schema.find("type"); type != schema.end()) {
            Admitted named = named_types(*type);
            // OpenAPI 3.0 writes a nullable type so.
            if (schema.contains("nullable") && schema.at("nullable") == true) {
                named.types.bits |= type_bit(SchemaType::Null);
            }
            intersect(out, std::move(named));
        }
        if (const auto value = schema.find("const"); value != schema.end()) {
            intersect(out, listed_values({&*value, 1}));
        }
        if (const auto values = schema.find("enum"); values != schema.end() && values->is_array()) {
            intersect(out, listed_values(values->get_ref<const Json::array_t&>()));
        }
        if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array()) {
            for (const Json& part : *all) { intersect(out, admitted(part, depth + 1)); }
        }
        for (const char* key : {"anyOf", "oneOf"}) {
            const auto alternatives = schema.find(key);
            if (alternatives == schema.end() || !alternatives->is_array() ||
                alternatives->empty()) {
                continue;
            }
            Admitted any{.types = {}};
            for (const Json& alternative : *alternatives) {
                unite(any, admitted(alternative, depth + 1));
            }
            intersect(out, std::move(any));
        }
        return out;
    }

    void collect(const Json& schema, int depth, Parameters& out) {
        if (!enter(schema, depth)) { return; }
        if (const auto properties = schema.find("properties");
            properties != schema.end() && properties->is_object()) {
            for (const auto& [name, property] : properties->items()) {
                const auto known = std::ranges::find(out, name, &Parameters::value_type::first);
                if (known == out.end()) {
                    out.emplace_back(name, admitted(property, 0));
                } else {
                    unite(known->second, admitted(property, 0));
                }
            }
        }
        if (const Json* target = referred(schema)) { collect(*target, depth + 1, out); }
        for (const char* key : {"allOf", "anyOf", "oneOf"}) {
            const auto parts = schema.find(key);
            if (parts == schema.end() || !parts->is_array()) { continue; }
            for (const Json& part : *parts) { collect(part, depth + 1, out); }
        }
    }

    const Json& root_;
    std::size_t parts_left_ = 100000;
};

// Strict mode closes an object whose schema has no additionalProperties and an array whose schema
// has no items. In a schema that was not written for it, a value whose schema declares nothing of
// its contents stays open, as JSON Schema has it. Empty `properties` declare nothing, except the
// parameters' own (`parameters`): such a tool takes none.
void keep_open_values_open(Json& schema, bool parameters = false) {
    if (!schema.is_object()) { return; }
    for (const char* key : {"properties", "$defs", "definitions"}) {
        const auto parts = schema.find(key);
        if (parts == schema.end() || !parts->is_object()) { continue; }
        for (auto& [name, part] : parts->items()) { keep_open_values_open(part); }
    }
    for (const char* key : {"anyOf", "oneOf", "allOf", "prefixItems"}) {
        const auto parts = schema.find(key);
        if (parts == schema.end() || !parts->is_array()) { continue; }
        for (Json& part : *parts) { keep_open_values_open(part); }
    }
    for (const char* key : {"items", "additionalProperties"}) {
        if (const auto part = schema.find(key); part != schema.end()) {
            keep_open_values_open(*part);
        }
    }
    const auto type  = schema.find("type");
    const auto takes = [&](const char* name) {
        return type != schema.end() &&
               (*type == name ||
                (type->is_array() && std::ranges::find(*type, Json(name)) != type->end()));
    };
    const bool object = takes("object"), array = takes("array");
    const auto declared = schema.find("properties");
    if (object && !schema.contains("additionalProperties") &&
        (declared == schema.end() ||
         (!parameters && declared->is_object() && declared->empty()))) {
        schema["additionalProperties"] = true;
    }
    if (array && !schema.contains("items") && !schema.contains("prefixItems")) {
        schema["items"] = Json::object();
    }
}

// Makes a tool strict that does not say whether it is. It stays as declared where its schema
// declares no parameters or has no grammar.
void make_strict(Contract::Tool& tool, const Json& parameters) {
    constexpr std::array declaring{"properties", "additionalProperties", "$ref",
                                   "anyOf",      "oneOf",                "allOf"};
    if (std::ranges::none_of(declaring, [&](const char* key) { return parameters.contains(key); })) {
        return;
    }
    Json schema = parameters;
    keep_open_values_open(schema, /*parameters=*/true);
    tool.schema_json = schema.dump();
    try {
        tool.strict = text::has_strict_grammar(strict_tool_parameters_schema(tool));
    } catch (const std::invalid_argument&) {}
    if (!tool.strict) { tool.schema_json.clear(); }
}

Contract::Tool compile_tool_contract(const Json& definition, StrictTools strict_tools) {
    Contract::Tool contract;
    if (!definition.is_object()) { return contract; }
    const auto function = definition.find("function");
    if (function == definition.end() || !function->is_object()) { return contract; }
    const auto name = function->find("name");
    if (name == function->end() || !name->is_string()) { return contract; }
    contract.name = name->get<std::string>();

    const auto strict = function->find("strict");
    const auto schema = function->find("parameters");
    const bool says   = strict != function->end() && strict->is_boolean();
    contract.strict   = says && strict->get<bool>();
    contract.declared_strict = contract.strict;
    if (contract.strict) {
        contract.schema_json = schema != function->end() && schema->is_object()
                                   ? schema->dump()
                                   : std::string(R"({"type":"object","properties":{}})");
    }
    if (schema == function->end() || !schema->is_object()) { return contract; }
    if (!contract.strict && (strict_tools == StrictTools::All ||
                             (strict_tools == StrictTools::Unset && !says))) {
        make_strict(contract, *schema);
    }
    Parameters parameters = SchemaReader(*schema).parameters();
    const auto required    = schema->find("required");
    const auto is_required = [&](const std::string& name) {
        return required != schema->end() && required->is_array() &&
               std::any_of(required->begin(), required->end(), [&](const auto& entry) {
                   return entry.is_string() && entry.template get_ref<const std::string&>() == name;
               });
    };

    contract.parameters.reserve(parameters.size());
    for (auto& [name, admitted] : parameters) {
        Contract::Parameter parameter;
        parameter.name              = std::move(name);
        parameter.required          = is_required(parameter.name);
        contract.requires_arguments = contract.requires_arguments || parameter.required;
        // A schema that admits every type, or none, says nothing about how to read a value.
        if (admitted.types.bits != 0 && admitted.types.bits != Admitted::kEvery) {
            parameter.policy  = NormalizationPolicy::DeclaredTypes;
            parameter.types   = admitted.types;
            parameter.strings = std::move(admitted.strings);
        }
        contract.parameters.push_back(std::move(parameter));
    }
    return contract;
}

bool same_contract(const Contract::Tool& lhs, const Contract::Tool& rhs) {
    if (lhs.parameters.size() != rhs.parameters.size() || lhs.strict != rhs.strict ||
        lhs.requires_arguments != rhs.requires_arguments || lhs.schema_json != rhs.schema_json) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.parameters.size(); ++i) {
        const Contract::Parameter& left  = lhs.parameters[i];
        const Contract::Parameter& right = rhs.parameters[i];
        if (left.name != right.name || left.policy != right.policy ||
            left.types.bits != right.types.bits || left.strings != right.strings) {
            return false;
        }
    }
    return true;
}

void append_tool_contract(Contract& contracts, const Json& definition, StrictTools strict_tools) {
    Contract::Tool compiled = compile_tool_contract(definition, strict_tools);
    if (compiled.name.empty()) { return; }
    const auto existing =
        std::find_if(contracts.tools.begin(), contracts.tools.end(),
                     [&](const auto& tool) { return tool.name == compiled.name; });
    if (existing == contracts.tools.end()) {
        contracts.tools.push_back(std::move(compiled));
        return;
    }
    if (!existing->unambiguous) { return; }
    if (!same_contract(*existing, compiled)) {
        existing->parameters.clear();
        existing->unambiguous = false;
        existing->strict      = existing->declared_strict;
        return;
    }
    for (std::size_t i = 0; i < compiled.parameters.size(); ++i) {
        existing->parameters[i].required |= compiled.parameters[i].required;
    }
}

const Contract::Tool* find_tool_contract(const Contract& contract, std::string_view tool_name) {
    const auto tool =
        std::find_if(contract.tools.begin(), contract.tools.end(),
                     [&](const auto& candidate) { return candidate.name == tool_name; });
    return tool == contract.tools.end() ? nullptr : &*tool;
}

const Contract::Parameter* find_parameter_contract(const Contract::Tool& tool,
                                                   std::string_view parameter_name) {
    const auto parameter =
        std::find_if(tool.parameters.begin(), tool.parameters.end(),
                     [&](const auto& candidate) { return candidate.name == parameter_name; });
    return parameter == tool.parameters.end() ? nullptr : &*parameter;
}

std::string_view remove_parameter_framing_newlines(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    if (text.starts_with("\r\n")) {
        begin = 2;
    } else if (text.starts_with('\n')) {
        begin = 1;
    }
    if (end >= begin + 2 && text.substr(end - 2, 2) == "\r\n") {
        end -= 2;
    } else if (end > begin && text[end - 1] == '\n') {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool ascii_case_equal(std::string_view text, std::string_view lowercase) {
    if (text.size() != lowercase.size()) { return false; }
    for (std::size_t i = 0; i < text.size(); ++i) {
        char byte = text[i];
        if (byte >= 'A' && byte <= 'Z') { byte = static_cast<char>(byte + ('a' - 'A')); }
        if (byte != lowercase[i]) { return false; }
    }
    return true;
}

bool json_number_is_integer(std::string_view number) {
    std::size_t pos = number.starts_with('-') ? 1 : 0;
    if (pos >= number.size()) { return false; }

    const std::size_t integer_begin = pos;
    while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
    const std::size_t integer_end = pos;

    std::size_t fraction_begin = pos;
    std::size_t fraction_end   = pos;
    if (pos < number.size() && number[pos] == '.') {
        fraction_begin = ++pos;
        while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
        fraction_end = pos;
    }

    bool exponent_negative     = false;
    std::size_t exponent_value = 0;
    if (pos < number.size() && (number[pos] == 'e' || number[pos] == 'E')) {
        ++pos;
        if (pos < number.size() && (number[pos] == '+' || number[pos] == '-')) {
            exponent_negative = number[pos] == '-';
            ++pos;
        }
        const std::size_t cap = number.size();
        while (pos < number.size() && is_ascii_digit(number[pos])) {
            const std::size_t digit = static_cast<std::size_t>(number[pos] - '0');
            if (exponent_value != cap) {
                if (exponent_value > cap / 10 || (exponent_value == cap / 10 && digit > cap % 10)) {
                    exponent_value = cap;
                } else {
                    exponent_value = exponent_value * 10 + digit;
                }
            }
            ++pos;
        }
    }
    if (integer_begin == integer_end || pos != number.size()) { return false; }

    bool coefficient_is_zero   = true;
    std::size_t trailing_zeros = 0;
    const auto observe_digit   = [&](char digit) {
        if (digit == '0') {
            ++trailing_zeros;
        } else {
            coefficient_is_zero = false;
            trailing_zeros      = 0;
        }
    };
    for (std::size_t i = integer_begin; i < integer_end; ++i) { observe_digit(number[i]); }
    for (std::size_t i = fraction_begin; i < fraction_end; ++i) { observe_digit(number[i]); }
    if (coefficient_is_zero) { return true; }

    const std::size_t fraction_digits = fraction_end - fraction_begin;
    if (!exponent_negative) {
        if (exponent_value >= fraction_digits) { return true; }
        return fraction_digits - exponent_value <= trailing_zeros;
    }
    if (exponent_value > trailing_zeros) { return false; }
    return fraction_digits <= trailing_zeros - exponent_value;
}

// Whether an argument's text is JSON that the arguments' own object can hold.
bool is_json_value(std::string_view value) {
    return Json::accept(value.begin(), value.end()) &&
           !text::nests_too_deep(value, text::kMaxJsonNesting - 1);
}

bool classify_json_value(std::string_view value, JsonValueKind& kind) {
    if (value.empty() || !is_json_value(value)) { return false; }
    switch (value.front()) {
    case 'n':
        kind = JsonValueKind::Null;
        return true;
    case 't':
    case 'f':
        kind = JsonValueKind::Boolean;
        return true;
    case '"':
        kind = JsonValueKind::String;
        return true;
    case '{':
        kind = JsonValueKind::Object;
        return true;
    case '[':
        kind = JsonValueKind::Array;
        return true;
    default:
        if (value.front() == '-' || is_ascii_digit(value.front())) {
            kind = json_number_is_integer(value) ? JsonValueKind::Integer : JsonValueKind::Number;
            return true;
        }
        return false;
    }
}

bool admits_value(TypeSet types, JsonValueKind kind) {
    switch (kind) {
    case JsonValueKind::Null:
        return admits_type(types, SchemaType::Null);
    case JsonValueKind::Boolean:
        return admits_type(types, SchemaType::Boolean);
    case JsonValueKind::Integer:
        return admits_type(types, SchemaType::Integer) || admits_type(types, SchemaType::Number);
    case JsonValueKind::Number:
        return admits_type(types, SchemaType::Number);
    case JsonValueKind::String:
        return admits_type(types, SchemaType::String);
    case JsonValueKind::Object:
        return admits_type(types, SchemaType::Object);
    case JsonValueKind::Array:
        return admits_type(types, SchemaType::Array);
    }
    return false;
}

constexpr bool admits_container_or_boolean(TypeSet types) {
    return admits_type(types, SchemaType::Array) || admits_type(types, SchemaType::Object) ||
           admits_type(types, SchemaType::Boolean);
}

std::string encode_json_string(std::string_view value) { return Json(std::string(value)).dump(); }

NormalizedParameter normalize_declared_parameter(std::string_view encoded_value,
                                                 const Contract::Parameter& parameter,
                                                 bool syntax_frames) {
    const TypeSet types           = parameter.types;
    const std::string_view framed = remove_parameter_framing_newlines(encoded_value);
    if (admits_type(types, SchemaType::String)) {
        // An optional string is null only as the bare word, which the templates write for it.
        if (admits_type(types, SchemaType::Null) && ascii_case_equal(framed, "null")) {
            return {.json_value = "null"};
        }
        // Text that is none of the listed strings may be a value of another type.
        if (parameter.strings &&
            std::ranges::find(*parameter.strings, framed) == parameter.strings->end()) {
            Contract::Parameter other = parameter;
            other.types.bits &= static_cast<std::uint8_t>(~type_bit(SchemaType::String));
            NormalizedParameter value =
                normalize_declared_parameter(encoded_value, other, syntax_frames);
            if (value.disposition == ParameterNormalization::Emitted) { return value; }
        } else if (parameter.strings) {
            return {.json_value = encode_json_string(framed)};
        }
        // The templates write a string and the JSON of any other value the same way. A whole array,
        // object, `true` or `false` is read as the value the schema admits beside the string. A
        // number may be an identifier or a version, whose digits a client's number would change, so
        // it stays text.
        const std::string_view value = trim_format_whitespace(framed);
        JsonValueKind kind;
        if (admits_container_or_boolean(types) && classify_json_value(value, kind) &&
            (kind == JsonValueKind::Array || kind == JsonValueKind::Object ||
             kind == JsonValueKind::Boolean) &&
            admits_value(types, kind)) {
            return {.json_value = std::string(value)};
        }
        return {.json_value = encode_json_string(syntax_frames ? framed : encoded_value)};
    }

    const std::string_view value = trim_format_whitespace(framed);
    if (value.empty()) { return {.disposition = ParameterNormalization::Omitted}; }

    JsonValueKind kind;
    if (classify_json_value(value, kind)) {
        return {.disposition = admits_value(types, kind) ? ParameterNormalization::Emitted
                                                         : ParameterNormalization::SchemaMismatch,
                .json_value  = std::string(value)};
    }

    if (admits_type(types, SchemaType::Boolean)) {
        if (ascii_case_equal(value, "true")) { return {.json_value = "true"}; }
        if (ascii_case_equal(value, "false")) { return {.json_value = "false"}; }
    }
    return {.disposition = ParameterNormalization::SchemaMismatch,
            .json_value  = encode_json_string(syntax_frames ? framed : encoded_value)};
}

NormalizedParameter normalize_parameter(std::string_view encoded_value,
                                        const Contract::Parameter* parameter, bool syntax_frames) {
    if (parameter != nullptr && parameter->policy == NormalizationPolicy::DeclaredTypes) {
        return normalize_declared_parameter(encoded_value, *parameter, syntax_frames);
    }

    const std::string_view value = trim_format_whitespace(encoded_value);
    if (is_json_value(value)) { return {.json_value = std::string(value)}; }
    return {.json_value = encode_json_string(
                syntax_frames ? remove_parameter_framing_newlines(encoded_value) : encoded_value)};
}

// The JSON array or object at `at`, behind white space, that one of `brackets` opens.
struct JsonContainer {
    // Where it ends; npos for none and for one that is no JSON.
    std::size_t end = std::string_view::npos;
    bool open       = false; // the text ends inside it, and it is JSON up to there
};

// Whether `text` is the beginning of a JSON value.
bool begins_json(std::string_view text) {
    try {
        (void)Json::parse(text.begin(), text.end());
        return false;
    } catch (const Json::parse_error& error) {
        // One past the last byte: the text ended too early.
        return error.byte > text.size();
    }
}

JsonContainer json_container(std::string_view text, std::size_t at, std::string_view brackets) {
    skip_format_whitespace(text, at);
    if (at == text.size() || brackets.find(text[at]) == std::string_view::npos) { return {}; }
    std::size_t depth = 0;
    bool in_string    = false;
    for (std::size_t end = at; end < text.size(); ++end) {
        const char byte = text[end];
        if (in_string) {
            if (byte == '\\') {
                ++end;
            } else if (byte == '"') {
                in_string = false;
            }
            continue;
        }
        if (byte == '"') {
            in_string = true;
        } else if (byte == '[' || byte == '{') {
            ++depth;
        } else if ((byte == ']' || byte == '}') && --depth == 0) {
            const std::string_view value = text.substr(at, end + 1 - at);
            if (!is_json_value(value)) { return {}; }
            return {.end = end + 1};
        }
    }
    return {.open = begins_json(text.substr(at))};
}

// Whether `text` is a JSON number, `true`, `false` or `null` between white space.
bool is_json_scalar(std::string_view text) {
    text = trim_format_whitespace(text);
    // No number that a model writes is longer.
    return !text.empty() && text.size() <= 64 && text.front() != '"' && text.front() != '[' &&
           text.front() != '{' && Json::accept(text.begin(), text.end());
}

// The strict reader accepts only complete, declared calls. The lenient one, used by the recovery
// pass on a call the strict reader rejected, also takes an undeclared name (the client answers
// with its own unknown-tool error), a parameter whose close tag is missing right before its
// function closes, a call missing only its outer close tag, and, of a call that has every argument
// its tool requires, a missing function close behind a whole JSON value or at the end of the
// message, and that of an array or object before it. `ended`: the model ended its message with the
// text.
class QwenToolRegionParser {
public:
    QwenToolRegionParser(std::string_view text, std::size_t max_name_length,
                         const Contract& contract, bool lenient = false, bool ended = false)
        : text_(text), max_name_length_(max_name_length), contract_(contract), lenient_(lenient),
          ended_(ended) {}

    // One call starting at pos: a <tool_call> or a bare function. On failure pos is left inside
    // the call.
    FallbackReason parse_one(std::size_t& pos, RawToolCall& call) const {
        if (starts_with_at(text_, pos, kToolOpen)) { return parse_tool_call(pos, call); }
        return parse_function(pos, call);
    }

    [[nodiscard]] std::uint32_t duplicate_parameters_repaired() const noexcept {
        return duplicate_parameters_repaired_;
    }

    // Calls from the start to the end of the text. `first_end` receives the end of a complete call
    // that opens it.
    FallbackReason parse(std::vector<RawToolCall>& calls, std::size_t* first_end = nullptr) const {
        std::size_t pos = 0;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (pos == text_.size()) {
                return calls.empty() ? FallbackReason::MalformedStructure : FallbackReason::None;
            }
            if (consume(pos, kFunctionCallsOpen)) {
                const std::size_t before = calls.size();
                for (;;) {
                    skip_format_whitespace(text_, pos);
                    if (consume(pos, kFunctionCallsClose)) { break; }
                    RawToolCall call;
                    const FallbackReason failure = parse_function(pos, call);
                    if (failure != FallbackReason::None) { return failure; }
                    calls.push_back(std::move(call));
                }
                if (calls.size() == before) { return FallbackReason::MalformedStructure; }
                continue;
            }
            if (!opens_call(text_, pos)) {
                return calls.empty() ? FallbackReason::MalformedStructure
                                     : FallbackReason::TrailingContent;
            }

            RawToolCall call;
            const FallbackReason failure = parse_one(pos, call);
            if (failure != FallbackReason::None) { return failure; }
            if (calls.empty() && first_end != nullptr) { *first_end = pos; }
            calls.push_back(std::move(call));
        }
    }

private:
    bool consume(std::size_t& pos, std::string_view token) const {
        if (!starts_with_at(text_, pos, token)) { return false; }
        pos += token.size();
        return true;
    }

    FallbackReason parse_tool_call(std::size_t& pos, RawToolCall& call) const {
        if (!consume(pos, kToolOpen)) { return FallbackReason::MalformedStructure; }
        skip_format_whitespace(text_, pos);
        const FallbackReason failure = parse_function(pos, call);
        if (failure != FallbackReason::None) { return failure; }
        skip_format_whitespace(text_, pos);
        if (consume(pos, kToolClose)) { return FallbackReason::None; }
        if (lenient_ && (pos == text_.size() || starts_with_at(text_, pos, kToolOpen))) {
            return FallbackReason::None;
        }
        return FallbackReason::MalformedStructure;
    }

    FallbackReason parse_function(std::size_t& pos, RawToolCall& call) const {
        const TagForm* form = tag_form_at(text_, pos, kFunctionForms);
        if (form == nullptr) { return FallbackReason::MalformedStructure; }
        std::size_t tag_end = 0;
        call.name = declared_tool_name(tag_name(tag_header(text_, pos, *form, tag_end)), contract_);
        if (tag_end == std::string_view::npos ||
            !valid_function_name(call.name, max_name_length_)) {
            return FallbackReason::InvalidToolName;
        }
        if (!lenient_ && contract_.enforce_declared_names &&
            find_tool_contract(contract_, call.name) == nullptr) {
            return FallbackReason::UndeclaredTool;
        }
        pos = tag_end + 1;

        for (;;) {
            skip_format_whitespace(text_, pos);
            if (consume(pos, form->close)) { return FallbackReason::None; }
            if (lenient_ && ends_call(pos, call) &&
                has_required_arguments(
                    find_tool_contract(contract_, call.name), [&](std::string_view name) {
                        return std::ranges::find(call.parameters, name, &RawParameter::name) !=
                               call.parameters.end();
                    })) {
                return FallbackReason::None;
            }
            const FallbackReason failure = parse_parameter(pos, form->close, call);
            if (failure != FallbackReason::None) { return failure; }
        }
    }

    FallbackReason parse_parameter(std::size_t& pos, std::string_view function_close,
                                   RawToolCall& call) const {
        const TagForm* form = tag_form_at(text_, pos, kParameterForms);
        if (form == nullptr) { return FallbackReason::MalformedStructure; }
        std::size_t tag_end         = 0;
        const std::string_view name = tag_name(tag_header(text_, pos, *form, tag_end));
        if (tag_end == std::string_view::npos || name.empty()) {
            return FallbackReason::MalformedStructure;
        }

        const std::size_t value_begin = tag_end + 1;
        std::size_t value_end         = 0;
        std::size_t next              = 0;
        const JsonForms forms = declared_json_forms(find_tool_contract(contract_, call.name), name);
        const JsonContainer json = json_container(text_, value_begin, forms.brackets);
        const ContainerClose close =
            json.end == std::string_view::npos
                ? ContainerClose::None
                : close_container(json.end, *form, function_close, value_end, next);
        if (close == ContainerClose::Missing && !lenient_) {
            return FallbackReason::MalformedStructure;
        }
        if (close != ContainerClose::None) {
            // Both ends are set.
        } else if (lenient_ &&
                   find_unclosed_parameter_end(value_begin, function_close, value_end)) {
            next = value_end;
        } else if (find_parameter_close(value_begin, *form, function_close, value_end)) {
            next = value_end + form->close.size();
        } else {
            return FallbackReason::MalformedStructure;
        }
        const std::string_view value = text_.substr(value_begin, value_end - value_begin);
        const bool whole = close != ContainerClose::None || (forms.scalar && is_json_scalar(value));
        // A repeated parameter keeps its last value, as JSON object syntax would, rather than
        // discarding an otherwise well-formed call.
        const auto existing = std::find_if(call.parameters.begin(), call.parameters.end(),
                                           [&](const RawParameter& p) { return p.name == name; });
        if (existing != call.parameters.end()) {
            existing->value = value;
            existing->json  = whole;
            ++duplicate_parameters_repaired_;
        } else {
            call.parameters.push_back(RawParameter{.name = name, .value = value, .json = whole});
        }
        call.json_last = whole;
        pos = next;
        return FallbackReason::None;
    }

    // Whether a call without its function's close tag ends at `pos`. A string may quote a close tag
    // and the markup after it, so behind one only the end of the message ends the call.
    bool ends_call(std::size_t pos, const RawToolCall& call) const {
        if (ended_ && pos == text_.size()) { return true; }
        const bool closed = starts_with_at(text_, pos, kToolClose);
        if (call.json_last) { return closed || starts_with_at(text_, pos, kToolOpen); }
        if (!closed || !ended_) { return false; }
        pos += kToolClose.size();
        skip_format_whitespace(text_, pos);
        return pos == text_.size();
    }

    // What follows a whole JSON array or object: its close tag; none, but the next parameter or the
    // end of the function or the call; or text that makes it no JSON value.
    enum class ContainerClose : std::uint8_t { None, Found, Missing };

    // A declared JSON array or object ends at `json_end`, with its last bracket, whatever its
    // strings quote.
    ContainerClose close_container(std::size_t json_end, const TagForm& form,
                                   std::string_view function_close, std::size_t& value_end,
                                   std::size_t& next) const {
        std::size_t pos = json_end;
        skip_format_whitespace(text_, pos);
        if (starts_with_at(text_, pos, form.close)) {
            value_end = pos;
            next      = pos + form.close.size();
            return ContainerClose::Found;
        }
        if ((ended_ && pos == text_.size()) || starts_with_at(text_, pos, kToolClose) ||
            starts_with_at(text_, pos, kToolOpen) || starts_with_at(text_, pos, function_close) ||
            tag_form_at(text_, pos, kParameterForms) != nullptr) {
            value_end = next = json_end;
            return ContainerClose::Missing;
        }
        return ContainerClose::None;
    }

    // A value that runs straight into its function's close tag, with no parameter tag of any
    // kind on the way. Any parameter markup in between makes the boundary a guess, and a guessed
    // boundary could cut a command short, so that stays unreadable.
    bool find_unclosed_parameter_end(std::size_t value_begin, std::string_view function_close,
                                     std::size_t& value_end) const {
        const std::size_t close = text_.find(function_close, value_begin);
        if (close == std::string_view::npos) { return false; }
        const std::string_view value = text_.substr(value_begin, close - value_begin);
        if (value.find("</param") != std::string_view::npos ||
            value.find("<param") != std::string_view::npos) {
            return false;
        }
        value_end = close;
        return true;
    }

    // A nested opening tag of the same kind, complete before `limit`.
    bool find_parameter_open_before(std::size_t scan, std::size_t limit, const TagForm& form,
                                    std::size_t& open_end) const {
        std::size_t candidate = text_.find(form.open, scan);
        while (candidate != std::string_view::npos && candidate < limit) {
            std::size_t tag_end = 0;
            // A tag that closes itself (`<parameter name="a"/>`) opens nothing.
            if (opens_tag(text_, candidate, form) &&
                !tag_name(tag_header(text_, candidate, form, tag_end)).empty() && tag_end < limit &&
                text_[tag_end - 1] != '/') {
                open_end = tag_end + 1;
                return true;
            }
            candidate = text_.find(form.open, candidate + 1);
        }
        return false;
    }

    // The format has no escape, so a value that quotes its own closing tag is ambiguous. A closer
    // ends the value only where the call can go on after it (after whitespace): the end of the
    // output, another parameter, the tool close, or the function's own close followed by the end,
    // the tool close, the next call or the container close. A closer that runs into a call opener
    // or a reasoning tag is a broken call rather than payload, so it still ends the value and the
    // break is reported. Anything else after it -- text, a function close that runs on into text,
    // or markup such as the HTML or template of a Write/Edit payload -- makes it value text.
    bool ends_value(std::size_t pos, std::string_view function_close) const {
        skip_format_whitespace(text_, pos);
        if (pos == text_.size() || tag_form_at(text_, pos, kParameterForms) != nullptr ||
            starts_with_at(text_, pos, kToolClose) || opens_call(text_, pos) ||
            starts_with_at(text_, pos, kFunctionCallsOpen) ||
            starts_with_at(text_, pos, kFunctionCallsClose) ||
            starts_with_at(text_, pos, kThinkOpen) || starts_with_at(text_, pos, kThinkClose)) {
            return true;
        }
        if (!starts_with_at(text_, pos, function_close)) { return false; }
        pos += function_close.size();
        skip_format_whitespace(text_, pos);
        return pos == text_.size() || starts_with_at(text_, pos, kToolClose) ||
               opens_call(text_, pos) || starts_with_at(text_, pos, kFunctionCallsClose);
    }

    bool find_parameter_close(std::size_t value_begin, const TagForm& form,
                              std::string_view function_close, std::size_t& value_end) const {
        std::size_t depth = 1;
        std::size_t scan  = value_begin;
        for (;;) {
            const std::size_t close = text_.find(form.close, scan);
            if (close == std::string_view::npos) { return false; }

            std::size_t nested_open_end = 0;
            if (find_parameter_open_before(scan, close, form, nested_open_end)) {
                ++depth;
                scan = nested_open_end;
                continue;
            }

            if (depth != 1 || ends_value(close + form.close.size(), function_close)) { --depth; }
            if (depth == 0) {
                value_end = close;
                return true;
            }
            scan = close + form.close.size();
        }
    }

    std::string_view text_;
    std::size_t max_name_length_;
    const Contract& contract_;
    bool lenient_;
    bool ended_;
    mutable std::uint32_t duplicate_parameters_repaired_ = 0;
};

// Of a strict tool, whose grammar takes a parameter's text for a string or for the JSON of another
// type: the reading that meets the schema, where the usual one (normalize_declared_parameter) does
// not.
void read_by_schema(NormalizedParameter& read, const RawParameter& raw,
                    const Contract::Parameter& parameter, const Json& schema) {
    if (!schema.contains("properties") || !schema["properties"].contains(raw.name)) { return; }
    const Json& declared = schema["properties"].at(std::string(raw.name));
    const auto fit       = [&](const std::string& json) {
        return text::fits_schema(Json::parse(json), declared, schema);
    };
    const text::SchemaFit usual = fit(read.json_value);
    if (usual == text::SchemaFit::Yes) { return; }
    const std::string_view framed = remove_parameter_framing_newlines(raw.value);
    std::string other             = encode_json_string(framed);
    if (read.json_value.starts_with('"')) {
        const std::string_view value = trim_format_whitespace(framed);
        JsonValueKind kind;
        if (!classify_json_value(value, kind) || kind == JsonValueKind::String ||
            !admits_value(parameter.types, kind)) {
            return;
        }
        other = value;
    }
    if (fit(other) > usual) { read.json_value = std::move(other); }
}

GeneratedToolCall normalize_raw_tool_call(const RawToolCall& raw, const Contract& contract,
                                          ToolCallParseDiagnostics& diagnostics) {
    const std::string_view name = declared_tool_name(raw.name, contract);
    const Contract::Tool* tool  = find_tool_contract(contract, name);
    if (tool != nullptr && !tool->unambiguous) { tool = nullptr; }

    std::optional<Json> schema; // of a strict tool, once a parameter needs it
    std::string arguments = "{";
    bool first            = true;
    for (const RawParameter& raw_parameter : raw.parameters) {
        const Contract::Parameter* parameter =
            tool == nullptr ? nullptr : find_parameter_contract(*tool, raw_parameter.name);
        NormalizedParameter normalized =
            normalize_parameter(raw_parameter.value, parameter, raw.framed);
        if (tool != nullptr && parameter == nullptr) {
            normalized.disposition = ParameterNormalization::SchemaMismatch;
        }
        if (parameter != nullptr && tool->strict &&
            normalized.disposition == ParameterNormalization::Emitted &&
            admits_type(parameter->types, SchemaType::String) &&
            parameter->types.bits != type_bit(SchemaType::String)) {
            if (!schema) {
                try {
                    schema = Json::parse(strict_tool_parameters_schema(*tool));
                } catch (const std::invalid_argument&) {
                    schema = Json::object(); // a family without strict tools never read it
                }
            }
            read_by_schema(normalized, raw_parameter, *parameter, *schema);
        }
        if (normalized.disposition == ParameterNormalization::Omitted) {
            ++diagnostics.empty_arguments_omitted;
            continue;
        }
        if (normalized.disposition == ParameterNormalization::SchemaMismatch) {
            ++diagnostics.schema_mismatch_arguments;
        }

        if (!first) { arguments.push_back(','); }
        first = false;
        arguments += encode_json_string(raw_parameter.name);
        arguments.push_back(':');
        arguments += normalized.json_value;
    }
    arguments.push_back('}');

    return GeneratedToolCall{.name = std::string(name), .arguments_json = std::move(arguments)};
}

ParsedToolCallOutput fallback(const std::string& text, ToolCallParseDiagnostics diagnostics = {}) {
    ParsedToolCallOutput out;
    out.content     = text;
    out.diagnostics = diagnostics;
    return out;
}

// The function a region or call opens, after its wrapper or container opener, or null.
const TagForm* opened_function(std::string_view text, std::size_t& pos) {
    if (starts_with_at(text, pos, kToolOpen)) {
        pos += kToolOpen.size();
    } else if (starts_with_at(text, pos, kFunctionCallsOpen)) {
        pos += kFunctionCallsOpen.size();
    }
    skip_format_whitespace(text, pos);
    return tag_form_at(text, pos, kFunctionForms);
}

// Markup that never opens a function is prose about tool calls, not an attempt at one. The Qwen
// form counts from its opener; another form only with a name, so prose about a <function ...> tag
// stays prose.
bool region_opens_function(std::string_view region) {
    std::size_t pos         = 0;
    const TagForm* function = opened_function(region, pos);
    if (function == nullptr) { return false; }
    if (starts_with_at(region, pos, kFunctionOpen)) { return true; }
    std::size_t tag_end = 0;
    return !tag_name(tag_header(region, pos, *function, tag_end)).empty() &&
           tag_end != std::string_view::npos;
}

std::string malformed_call_arguments(std::string_view call_text, std::size_t max_name_length) {
    Json arguments          = Json::object();
    std::size_t pos         = 0;
    const TagForm* function = opened_function(call_text, pos);
    if (function != nullptr) {
        std::size_t tag_end         = 0;
        const std::string_view name = tag_name(tag_header(call_text, pos, *function, tag_end));
        if (tag_end != std::string_view::npos && valid_function_name(name, max_name_length)) {
            arguments["intended_function"] = std::string(name);
        }
    }
    const std::string_view function_close = function != nullptr ? function->close : kFunctionClose;
    arguments["error"] =
        call_text.find(function_close) == std::string_view::npos
            ? "The output ended before the tool call was closed, so nothing was executed. Issue "
              "the call again; if it was long, split the work into smaller calls."
            : "The tool call markup was malformed, so nothing was executed. Issue the call again "
              "with every parameter opened and closed by its own tag.";
    return arguments.dump();
}

// The strict pass rejected the region. Calls it can read still stand; a call it cannot read gets
// the lenient reader, and a call neither can read is reported as a call to the reserved error
// tool, so the model sees an error and retries instead of its turn ending on raw markup. Nothing
// after that point is trusted. Text after the last call is a tool result the model went on to
// imagine, and it is dropped.
void recover_tool_calls(std::string_view region, std::size_t max_name_length,
                        const Contract& contract, bool ended_by_model, ParsedToolCallOutput& out) {
    const QwenToolRegionParser strict(region, max_name_length, contract);
    const QwenToolRegionParser lenient(region, max_name_length, contract, true, ended_by_model);
    std::size_t pos = 0;
    for (;;) {
        skip_format_whitespace(region, pos);
        if (pos == region.size()) { break; }
        if (starts_with_at(region, pos, kFunctionCallsOpen)) {
            pos += kFunctionCallsOpen.size();
            continue;
        }
        if (starts_with_at(region, pos, kFunctionCallsClose)) {
            pos += kFunctionCallsClose.size();
            continue;
        }
        if (!opens_call(region, pos)) {
            out.diagnostics.trailing_content_dropped = true;
            break;
        }
        const std::size_t start = pos;
        RawToolCall call;
        const std::uint32_t strict_repaired = strict.duplicate_parameters_repaired();
        if (strict.parse_one(pos, call) == FallbackReason::None) {
            out.diagnostics.duplicate_parameters_repaired +=
                strict.duplicate_parameters_repaired() - strict_repaired;
            out.tool_calls.push_back(normalize_raw_tool_call(call, contract, out.diagnostics));
            continue;
        }
        pos  = start;
        call = {};
        const std::uint32_t lenient_repaired = lenient.duplicate_parameters_repaired();
        if (lenient.parse_one(pos, call) == FallbackReason::None) {
            out.diagnostics.duplicate_parameters_repaired +=
                lenient.duplicate_parameters_repaired() - lenient_repaired;
            ++out.diagnostics.recovered_call_count;
            out.tool_calls.push_back(normalize_raw_tool_call(call, contract, out.diagnostics));
            continue;
        }
        out.tool_calls.push_back(GeneratedToolCall{
            .name           = std::string(kMalformedCallTool),
            .arguments_json = malformed_call_arguments(region.substr(start), max_name_length)});
        out.diagnostics.malformed_call_reported = true;
        break;
    }
    out.diagnostics.recovered = true;
}

} // namespace

std::string_view declared_tool_name(std::string_view name, const ToolCallOutputContract& contract) {
    if (find_tool_contract(contract, name) != nullptr) { return name; }
    const std::size_t first = name.find('.');
    if (first == std::string_view::npos) { return name; }
    const Contract::Tool* head = find_tool_contract(contract, name.substr(0, first));
    const Contract::Tool* tail = find_tool_contract(contract, name.substr(name.rfind('.') + 1));
    if (head != nullptr && tail != nullptr && head != tail) { return name; }
    const Contract::Tool* tool = tail != nullptr ? tail : head;
    return tool != nullptr ? std::string_view(tool->name) : name;
}

GeneratedToolCall normalize_untyped_tool_call(
    std::string_view name, std::span<const std::pair<std::string_view, std::string_view>> arguments,
    const ToolCallOutputContract& contract, ToolCallParseDiagnostics& diagnostics) {
    RawToolCall raw{.name = name, .framed = false};
    raw.parameters.reserve(arguments.size());
    for (const auto& [key, value] : arguments) {
        // A repeated argument keeps its last value, as Qwen's do.
        const auto existing = std::find_if(raw.parameters.begin(), raw.parameters.end(),
                                           [&](const RawParameter& p) { return p.name == key; });
        if (existing != raw.parameters.end()) {
            existing->value = value;
            ++diagnostics.duplicate_parameters_repaired;
        } else {
            raw.parameters.push_back(RawParameter{.name = key, .value = value});
        }
    }
    return normalize_raw_tool_call(raw, contract, diagnostics);
}

void MarkdownCodeTracker::feed(std::string_view text) {
    const auto blank = [](char byte) {
        return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\f' || byte == '\v';
    };
    for (const char byte : text) {
        if (byte == '\n') {
            end_line();
            continue;
        }
        if (byte == '`') {
            ++ticks_;
        } else {
            end_ticks();
        }
        // TeX quotes a word as ``word''.
        if (span_ == 2 && byte == '\'' && apostrophe_) { span_ = 0; }
        apostrophe_ = byte == '\'';
        if (line_.lead == '\0') {
            if (blank(byte)) { continue; }
            line_ = {.lead = byte, .run = 1, .in_run = true};
        } else if (line_.in_run && byte == line_.lead) {
            ++line_.run;
        } else {
            line_.in_run = false;
            line_.bare   = line_.bare && blank(byte);
            line_.tail   = byte == line_.lead ? line_.tail + 1 : 0;
            line_.closed = line_.closed || line_.tail == 3;
        }
    }
}

void MarkdownCodeTracker::end_ticks() noexcept {
    if (ticks_ == 0) { return; }
    if (span_ == 0) {
        span_ = ticks_;
    } else if (span_ == ticks_) {
        span_ = 0;
    }
    ticks_ = 0;
}

// Three or more backticks or tildes, and an info string that does not close them on the same line
// (that is inline code).
bool MarkdownCodeTracker::opens_fence() const noexcept {
    return (line_.lead == '`' || line_.lead == '~') && line_.run >= 3 && !line_.closed;
}

// A run of the opener's character at least as long as the opener's, followed only by white space,
// so a content line such as `~~~shell` or a shorter `~~~` inside a `~~~~` block stays inside the
// block.
bool MarkdownCodeTracker::closes_fence() const noexcept {
    return line_.lead == fence_ && line_.run >= fence_len_ && line_.bare;
}

void MarkdownCodeTracker::end_line() {
    end_ticks();
    if (fence_ != '\0') {
        if (closes_fence()) { fence_ = '\0'; }
        span_ = 0;
    } else if (opens_fence()) {
        // The fence ends the paragraph, so a backtick left unmatched before it opens nothing after
        // it.
        fence_     = line_.lead;
        fence_len_ = line_.run;
        span_      = 0;
    } else if (line_.lead == '\0') {
        span_ = 0; // a blank line ends the paragraph and any inline code left open in it
    }
    line_ = {};
}

bool MarkdownCodeTracker::in_code() const noexcept {
    if (fence_ != '\0') { return !closes_fence(); }
    // The backticks that the text ends with open or close inline code.
    return ticks_ == 0 ? span_ != 0 : span_ != ticks_;
}

bool MarkdownCodeTracker::in_fence() const noexcept {
    return fence_ != '\0' ? !closes_fence() : opens_fence();
}

std::size_t partial_suffix(std::string_view text, std::string_view marker) noexcept {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

namespace {

// `before` with what `now` has recorded since `split`.
ToolCallParseDiagnostics recorded_since(ToolCallParseDiagnostics before,
                                        const ToolCallParseDiagnostics& split,
                                        const ToolCallParseDiagnostics& now) {
    using Diagnostics = ToolCallParseDiagnostics;
    for (const auto count :
         {&Diagnostics::structured_call_count, &Diagnostics::empty_arguments_omitted,
          &Diagnostics::schema_mismatch_arguments, &Diagnostics::duplicate_parameters_repaired,
          &Diagnostics::recovered_call_count}) {
        before.*count += now.*count - split.*count;
    }
    before.marker_seen = now.marker_seen;
    before.recovered   = before.recovered || now.recovered_call_count != split.recovered_call_count;
    if (now.fallback_reason != split.fallback_reason ||
        now.recovered_call_count != split.recovered_call_count) {
        before.fallback_reason = now.fallback_reason;
    }
    return before;
}

} // namespace

// What a call is in the Markdown of the answer around it, whatever its values hold.
constexpr std::string_view kCallWord = "x";

void CallText::publish(std::string_view text, Output out) {
    code_.feed(text);
    out.content.append(text);
}

void CallText::hold(std::string_view text, bool markdown) {
    if (held_.empty()) { shown_ = code_; }
    const std::size_t call = std::min(text.find_first_not_of(" \t\r\n"), text.size());
    shown_.feed(text.substr(0, call));
    if (call != text.size()) { shown_.feed(markdown ? text.substr(call) : kCallWord); }
    held_.append(text);
}

void CallText::settle() {
    held_.clear();
    outside_.reset();
    space_.clear();
}

void CallText::release(Output out) {
    const auto first = out.calls.begin() + static_cast<std::ptrdiff_t>(first_);
    if (outside_) {
        out.calls.erase(first, out.calls.begin() + static_cast<std::ptrdiff_t>(outside_->call));
        out.diagnostics = recorded_since(before_, outside_->before, out.diagnostics);
        code_           = shown_;
        out.content.append(held_, 0, outside_->text);
        publish(space_, out);
    } else {
        out.calls.erase(first, out.calls.end());
        out.diagnostics = before_;
        if (!held_.empty()) { code_ = shown_; }
        out.content.append(held_);
    }
    settle();
}

std::size_t CallText::last_opener(std::string_view body) const noexcept {
    std::size_t at = std::string_view::npos, end = 0;
    for (const std::string_view tag : tags_) {
        const std::size_t found = tag.empty() ? std::string_view::npos : body.rfind(tag);
        if (found == std::string_view::npos) { continue; }
        if (found + tag.size() > end || (found + tag.size() == end && found < at)) {
            at  = found;
            end = found + tag.size();
        }
    }
    return at;
}

bool CallText::holds_opener(std::string_view body) const {
    const std::size_t at = in_code_ ? last_opener(body) : std::string_view::npos;
    if (at == std::string_view::npos) { return false; }
    MarkdownCodeTracker inner = held_.empty() ? code_ : shown_;
    inner.feed(opener_);
    inner.feed(body.substr(0, at));
    return !inner.in_code();
}

bool CallText::cuts_value(std::string_view body, std::string_view rest,
                          std::span<const std::string_view> closers) const {
    if (holds_opener(body)) { return true; }
    for (const std::string_view tag : tags_) {
        if (!tag.empty()) { rest = rest.substr(0, rest.find(tag)); }
    }
    return std::ranges::any_of(closers, [&](std::string_view closer) {
        return rest.find(closer) != std::string_view::npos;
    });
}

std::string_view CallText::take_opener(std::string& pending, std::span<const std::string_view> tags,
                                       Output out, bool* behind_call) {
    std::copy_n(tags.begin(), std::min(tags.size(), tags_.size()), tags_.begin());
    if (!held_.empty()) {
        const std::size_t text = std::min(pending.find_first_not_of(" \t\r\n"), pending.size());
        if (outside_) {
            space_.append(pending, 0, text);
        } else {
            hold(std::string_view(pending).substr(0, text));
        }
        pending.erase(0, text);
        bool unsettled = false;
        for (const std::string_view tag : tags) {
            if (pending.starts_with(tag)) {
                pending.erase(0, tag.size());
                in_code_ = !outside_ && shown_.in_code();
                if (!in_code_ && !outside_) {
                    outside_ = Outside{held_.size(), out.calls.size(), out.diagnostics};
                }
                return opener_ = tag;
            }
            unsettled = unsettled || tag.starts_with(pending);
        }
        if (unsettled) { return {}; }
        if (outside_ && behind_call != nullptr) {
            pending.insert(0, space_);
            space_.clear();
            release(out);
            *behind_call = true;
            return {};
        }
        release(out);
    }
    const auto take = [&](std::size_t bytes) {
        publish(std::string_view(pending).substr(0, bytes), out);
        pending.erase(0, bytes);
    };
    for (;;) {
        std::size_t open = std::string::npos;
        std::string_view tag;
        std::size_t hold = 0;
        for (const std::string_view candidate : tags) {
            const std::size_t at = pending.find(candidate);
            if (at < open) {
                open = at;
                tag  = candidate;
            }
            hold = std::max(hold, partial_suffix(pending, candidate));
        }
        if (open == std::string::npos) {
            take(pending.size() - hold);
            return {};
        }
        take(open);
        // The line breaks that a tag begins with may close a fence.
        MarkdownCodeTracker before = code_;
        before.feed(tag.substr(0, std::min(tag.find_first_not_of(" \t\r\n"), tag.size())));
        in_code_ = before.in_code();
        if (in_code_) {
            if (pending.size() == tag.size()) { return {}; }
            if (pending[tag.size()] == '`') {
                take(tag.size()); // the answer names the tag
                continue;
            }
            first_  = out.calls.size();
            before_ = out.diagnostics;
        }
        pending.erase(0, tag.size());
        return opener_ = tag;
    }
}

bool CallText::names_functions(Output out) const {
    return std::none_of(out.calls.begin() + static_cast<std::ptrdiff_t>(first_), out.calls.end(),
                        [](const GeneratedToolCall& call) {
                            return call.name.find_first_of("`\n") != std::string::npos;
                        });
}

void CallText::close_call(bool read, std::string_view body, std::string_view close,
                          std::string& pending, Output out) {
    if (read && !in_code_) { return; }
    if (read && names_functions(out)) {
        unread_ = 0;
        // An example that breaks off in a value takes the text up to the next example's end for it,
        // with the end of its own code.
        hold(std::string(opener_).append(body).append(close),
             last_opener(body) != std::string_view::npos);
        return;
    }
    if (in_code_ || !held_.empty()) { release(out); }
    if (!in_code_) {
        // The text of a broken call is no Markdown of the answer; prose that names the tag is, up
        // to the example behind it.
        out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
        if (const std::size_t last = last_opener(body); last != std::string_view::npos) {
            code_.feed(opener_);
            code_.feed(body.substr(0, last));
            code_.feed(kCallWord);
        }
        out.content.append(opener_).append(body).append(close);
        return;
    }
    publish(opener_, out);
    // The body may hold the opener of a call that can be read. After many that could not, only the
    // last one is tried.
    if (++unread_ >= kMaxMarkerAttempts) {
        const std::size_t last = std::min(last_opener(body), body.size());
        publish(body.substr(0, last), out);
        body.remove_prefix(last);
    }
    pending.insert(0, close).insert(0, body);
}

void CallText::quote_opener(std::string_view body, std::string& pending, Output out) {
    if (in_code_ || !held_.empty()) { release(out); }
    if (!in_code_) {
        out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    }
    publish(opener_, out);
    pending.insert(0, body);
}

bool CallText::finish_call(bool read, std::string_view body, bool ended_by_model, Output out,
                           std::string_view unread) {
    if (read && ended_by_model && (!in_code_ || names_functions(out))) {
        settle();
        return true;
    }
    if (in_code_ || !held_.empty()) { release(out); }
    if (in_code_) {
        publish(opener_, out);
        publish(body, out);
        return false;
    }
    if (read && unread.empty()) { return true; }
    out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    out.content.append(opener_).append(read ? unread : body);
    return read;
}

void CallText::finish_text(std::string_view pending, bool ended_by_model, Output out) {
    if (!held_.empty() && !(ended_by_model && pending.empty())) { release(out); }
    settle();
    publish(pending, out);
}

void CallText::begin_message(Output out) {
    code_ = {};
    settle();
    first_  = out.calls.size();
    before_ = out.diagnostics;
    unread_ = 0;
}

std::optional<std::string> close_trailing_containers(std::string_view json) {
    std::vector<char> open;
    bool in_string = false;
    bool escaped   = false;
    for (const char c : json) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            open.push_back(c == '{' ? '}' : ']');
        } else if (c == '}' || c == ']') {
            if (open.empty() || open.back() != c) { return std::nullopt; }
            open.pop_back();
        }
    }
    const std::size_t last = json.find_last_not_of(" \t\r\n");
    if (in_string || open.empty() || last == std::string_view::npos ||
        (json[last] != '}' && json[last] != ']')) {
        return std::nullopt;
    }
    std::string closed(json.substr(0, last + 1));
    closed.append(open.rbegin(), open.rend());
    return closed;
}

bool CallJson::take(char byte) {
    text_.push_back(byte);
    if (in_string_) {
        if (escaped_) {
            escaped_ = false;
        } else if (byte == '\\') {
            escaped_ = true;
        } else if (byte == '"') {
            in_string_ = false;
        }
        return false;
    }
    if (key_ == Key::Expected && !is_format_whitespace(byte)) {
        key_  = Key::Bare;
        bare_ = text_.size() - 1;
    }
    switch (byte) {
    case '"':
        if (key_ == Key::Bare && text_.size() - 1 != bare_) {
            const std::string_view name =
                std::string_view(text_).substr(bare_, text_.size() - 1 - bare_);
            if (find_parameter_contract(*tool_, name) != nullptr) {
                text_.insert(bare_, 1, '"');
                repaired_ = true;
                key_      = Key::None;
                return false;
            }
        }
        in_string_ = true;
        key_       = Key::None;
        return false;
    case '{':
    case '[':
        ++depth_;
        key_ = byte == '{' && tool_ != nullptr && depth_ == arguments_depth_ ? Key::Expected
                                                                             : Key::None;
        return false;
    case '}':
    case ']':
        key_ = Key::None;
        return depth_ != 0 && --depth_ == 0;
    case ',':
        key_ = tool_ != nullptr && depth_ == arguments_depth_ ? Key::Expected : Key::None;
        return false;
    default:
        return false;
    }
}

const ToolCallOutputContract::Tool* declared_tool(std::string_view name,
                                                  const ToolCallOutputContract* contract) {
    return contract == nullptr ? nullptr
                               : find_tool_contract(*contract, declared_tool_name(name, *contract));
}

std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled,
                                std::string_view forced_tool_name, StrictTools strict_tools) {
    if (!enabled) { return {}; }
    auto contract                    = std::make_shared<ToolCallOutputContract>();
    contract->enforce_declared_names = true;
    contract->forced_tool_name.assign(forced_tool_name);
    contract->tools.reserve(tool_jsons.size());
    for (const std::string& tool_json : tool_jsons) {
        const Json definition = Json::parse(tool_json, nullptr, false);
        if (!definition.is_discarded()) {
            append_tool_contract(*contract, definition, strict_tools);
        }
    }
    return contract;
}

namespace {

Json format_whitespace() { return Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}}; }

Json literal_format(std::string text) {
    return Json{{"type", "const_string"}, {"value", std::move(text)}};
}

bool declares_unique_items(const Json& schema) {
    if (schema.is_object()) {
        const auto unique = schema.find("uniqueItems");
        if (unique != schema.end() && unique->is_boolean() && unique->get<bool>()) { return true; }
        for (const auto& [key, value] : schema.items()) {
            if (key != "const" && key != "enum" && key != "default" && key != "examples" &&
                declares_unique_items(value)) {
                return true;
            }
        }
    } else if (schema.is_array()) {
        for (const auto& value : schema) {
            if (declares_unique_items(value)) { return true; }
        }
    }
    return false;
}

// A strict tool's arguments: its parameters, as the chat template frames them, under its schema.
Json strict_arguments_format(const Contract::Tool& tool) {
    return Json{{"type", "qwen_xml_parameter"},
                {"json_schema", Json::parse(strict_tool_parameters_schema(tool))}};
}

// What one call to `tool` holds after its function opener `<function=NAME>`: its parameters, the
// function close, the call close and the whitespace after it.
Json::array_t call_after_opener(const Contract::Tool& tool) {
    if (!tool.unambiguous) {
        throw std::invalid_argument("structured output requires unambiguous tool definitions");
    }
    Json::array_t elements;
    if (tool.strict) {
        elements.push_back(strict_arguments_format(tool));
        elements.push_back(format_whitespace());
    } else {
        for (const auto& parameter : tool.parameters) {
            if (parameter.name.empty() || parameter.name.find('>') != std::string::npos) {
                throw std::invalid_argument("tool parameter cannot be represented in Qwen XML");
            }
            Json value{{"type", "any_text"},
                       {"excludes", Json::array({kParamClose, kParamOpen, kFunctionClose, kToolOpen,
                                                 kToolClose})}};
            Json tagged{{"type", "tag"},
                        {"begin", std::string(kParamOpen) + parameter.name + ">"},
                        {"content", value},
                        {"end", kParamClose}};
            elements.push_back(
                Json{{"type", "optional"},
                     {"content", Json{{"type", "sequence"},
                                      {"elements", Json::array({tagged, format_whitespace()})}}}});
        }
    }
    elements.push_back(literal_format(std::string(kFunctionClose)));
    elements.push_back(format_whitespace());
    elements.push_back(literal_format(std::string(kToolClose)));
    elements.push_back(format_whitespace());
    return elements;
}

// One call to `tool` from `<tool_call>` on.
Json call_format(const Contract::Tool& tool) {
    Json::array_t elements = {literal_format(std::string(kToolOpen)), format_whitespace(),
                              literal_format(std::string(kFunctionOpen) + tool.name + ">"),
                              format_whitespace()};
    for (Json& element : call_after_opener(tool)) { elements.push_back(std::move(element)); }
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

} // namespace

std::string strict_tool_parameters_schema(const ToolCallOutputContract::Tool& tool) {
    StructuredOutputOptions schema;
    schema.kind   = StructuredOutputKind::JsonSchema;
    schema.schema = tool.schema_json;
    schema.strict = true;
    try {
        text::validate_structured_output(schema);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument("strict tool " + tool.name + ": " + error.what());
    }
    Json parameters = Json::parse(text::normalize_json_schema(tool.schema_json));
    if (parameters.is_object() && parameters.contains("type") && parameters["type"].is_array() &&
        std::ranges::find(parameters["type"], Json("object")) != parameters["type"].end()) {
        parameters["type"] = "object"; // a call's arguments are always an object
    }
    if (!parameters.is_object() ||
        (parameters.contains("type") && parameters["type"] != "object")) {
        throw std::invalid_argument("strict tool " + tool.name +
                                    ": parameters must be an object schema");
    }
    if (declares_unique_items(parameters)) {
        throw std::invalid_argument("strict tool " + tool.name +
                                    ": uniqueItems is not supported in strict tool arguments");
    }
    return parameters.dump();
}

std::optional<ArgumentValueEnd> find_argument_value_end(std::string_view text, std::size_t at,
                                                        const ArgumentValueTags& tags,
                                                        CallReading reading,
                                                        const JsonForms& forms) {
    // The tag of `any` that `text` has at `pos`; empty for none.
    const auto tag_at = [&](std::size_t pos, std::span<const std::string_view> any) {
        for (const std::string_view tag : any) {
            if (starts_with_at(text, pos, tag)) { return tag; }
        }
        return std::string_view{};
    };
    if (!forms.brackets.empty()) {
        const JsonContainer json = json_container(text, at, forms.brackets);
        if (json.open && reading.values == ValueReading::Json) { return std::nullopt; }
        if (json.end != std::string_view::npos) {
            std::size_t pos = json.end;
            skip_format_whitespace(text, pos);
            if (const std::size_t size = tag_at(pos, tags.close).size(); size != 0) {
                return ArgumentValueEnd{.at = pos, .closer = size, .json = true};
            }
            if ((pos == text.size() && reading.end != CallTextEnd::Cut) ||
                !tag_at(pos, tags.next).empty() || !tag_at(pos, tags.call_close).empty() ||
                !tag_at(pos, tags.call_open).empty()) {
                return ArgumentValueEnd{.at = json.end, .closer = 0, .json = true};
            }
        }
    }
    const bool quotes = reading.values != ValueReading::First;

    // The positions of any of `tags` from `at` on, in order. The next one of each tag is kept, so
    // a tag that the text lacks is looked for once.
    struct Positions {
        std::string_view text;
        std::span<const std::string_view> tags;
        std::array<std::size_t, 2> next{};

        std::size_t from(std::size_t pos) {
            std::size_t first = std::string_view::npos;
            for (std::size_t i = 0; i < tags.size(); ++i) {
                if (next[i] < pos) { next[i] = text.find(tags[i], pos); }
                first = std::min(first, next[i]);
            }
            return first;
        }
    };

    const auto positions = [&](std::span<const std::string_view> any) {
        Positions out{.text = text, .tags = any};
        if (any.size() > out.next.size()) { throw std::logic_error("too many forms of a tag"); }
        for (std::size_t i = 0; i < any.size(); ++i) { out.next[i] = text.find(any[i], at); }
        return out;
    };
    // The first opener from `pos` on that stands where a call has one.
    Positions opens      = positions(tags.open);
    const auto next_open = [&](std::size_t pos) {
        for (;;) {
            pos = opens.from(pos);
            if (pos == std::string_view::npos) { return pos; }
            std::string_view before = text.substr(at, pos - at);
            while (!before.empty() && std::isspace(static_cast<unsigned char>(before.back()))) {
                before.remove_suffix(1);
            }
            if (std::any_of(tags.before.begin(), tags.before.end(),
                            [&](std::string_view tag) { return before.ends_with(tag); })) {
                return pos;
            }
            ++pos;
        }
    };
    const auto opens_next_call = [&](std::size_t pos) {
        skip_format_whitespace(text, pos);
        return !tag_at(pos, tags.call_open).empty();
    };
    const auto ends_value = [&](std::size_t pos) {
        skip_format_whitespace(text, pos);
        if (!tag_at(pos, tags.next).empty()) { return true; }
        if (pos == text.size() &&
            (tags.call_close.empty() || reading.end == CallTextEnd::Message)) {
            return true;
        }
        const std::string_view call_close = tag_at(pos, tags.call_close);
        if (call_close.empty()) { return false; }
        pos += call_close.size();
        skip_format_whitespace(text, pos);
        return pos == text.size() || !tag_at(pos, tags.call_open).empty() ||
               (reading.end == CallTextEnd::Cut &&
                std::any_of(
                    tags.call_open.begin(), tags.call_open.end(),
                    [&](std::string_view tag) { return tag.starts_with(text.substr(pos)); }));
    };
    std::size_t depth = 1;
    std::size_t open  = quotes ? next_open(at) : std::string_view::npos;
    Positions closes  = positions(tags.close);
    std::size_t close = closes.from(at);
    if (forms.scalar && close != std::string_view::npos &&
        is_json_scalar(text.substr(at, close - at))) {
        return ArgumentValueEnd{
            .at = close, .closer = tag_at(close, tags.close).size(), .json = true};
    }
    std::optional<ArgumentValueEnd> first;
    while (close != std::string_view::npos) {
        while (open < close) {
            ++depth;
            open = next_open(open + 1);
        }
        const std::size_t size = tag_at(close, tags.close).size();
        if (!first) { first = {.at = close, .closer = size}; }
        if (depth != 1) {
            --depth;
        } else if (ends_value(close + size)) {
            return ArgumentValueEnd{.at = close, .closer = size};
        } else if (!quotes && opens_next_call(close + size)) {
            return std::nullopt;
        }
        close = closes.from(close + size);
    }
    return quotes ? std::nullopt : first;
}

bool ends_without_tag(std::string_view text, std::size_t at, const ArgumentValueTags& tags,
                      CallReading reading, bool json) {
    if (at == text.size()) {
        return reading.end == CallTextEnd::Message || (json && reading.end == CallTextEnd::Block);
    }
    return json && std::any_of(tags.call_open.begin(), tags.call_open.end(),
                               [&](std::string_view tag) { return starts_with_at(text, at, tag); });
}

void count_repaired_call(ToolCallParseDiagnostics& diagnostics) {
    diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    diagnostics.recovered       = true;
    ++diagnostics.recovered_call_count;
}

JsonForms declared_json_forms(const ToolCallOutputContract::Tool* tool,
                              std::string_view parameter) noexcept {
    if (tool == nullptr || !tool->unambiguous) { return {}; }
    const auto* declared = find_parameter_contract(*tool, parameter);
    if (declared == nullptr || declared->policy != NormalizationPolicy::DeclaredTypes ||
        admits_type(declared->types, SchemaType::String)) {
        return {};
    }
    const auto admits = [&](SchemaType type) { return admits_type(declared->types, type); };
    const bool array  = admits(SchemaType::Array);
    return {.brackets = admits(SchemaType::Object) ? (array ? "[{" : "{") : (array ? "[" : ""),
            .scalar   = admits(SchemaType::Null) || admits(SchemaType::Boolean) ||
                        admits(SchemaType::Integer) || admits(SchemaType::Number)};
}

const ToolCallOutputContract::Tool& forced_tool(const ToolCallOutputContract& contract) {
    const auto forced =
        std::find_if(contract.tools.begin(), contract.tools.end(),
                     [&](const auto& t) { return t.name == contract.forced_tool_name; });
    if (forced == contract.tools.end()) {
        throw std::invalid_argument("the forced tool is not declared");
    }
    return *forced;
}

bool forced_call_opens_argument(const ToolCallOutputContract& contract) noexcept {
    return std::any_of(contract.tools.begin(), contract.tools.end(), [&](const auto& tool) {
        return tool.name == contract.forced_tool_name && tool.requires_arguments;
    });
}

std::string structured_tool_call_format(const ToolCallOutputContract& contract) {
    Json alternatives = Json::array();
    for (const auto& tool : contract.tools) { alternatives.push_back(call_format(tool)); }
    if (alternatives.empty()) { return {}; }
    const Json call{{"type", "or"}, {"elements", std::move(alternatives)}};
    Json::array_t elements;
    if (contract.forced_tool_name.empty()) {
        elements = {format_whitespace(), Json{{"type", "plus"}, {"content", call}}};
    } else {
        // The prompt ends inside the forced call, after its function opener.
        elements = call_after_opener(forced_tool(contract));
        elements.push_back(Json{{"type", "star"}, {"content", call}});
    }
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}}.dump();
}

bool declares_strict_tools(const ToolCallOutputContract& contract) noexcept {
    return std::any_of(contract.tools.begin(), contract.tools.end(),
                       [](const auto& tool) { return tool.declared_strict; });
}

bool has_strict_tools(const ToolCallOutputContract& contract) noexcept {
    return std::any_of(contract.tools.begin(), contract.tools.end(),
                       [](const auto& tool) { return tool.strict; });
}

std::string tool_call_text_format(const ToolCallOutputContract& contract) {
    // A call is one tag opened by `<tool_call>` and dispatched on the function its body names;
    // the text around calls is free.
    Json bodies = Json::array();
    for (const auto& tool : contract.tools) {
        Json::array_t elements = {format_whitespace(),
                                  literal_format(std::string(kFunctionOpen) + tool.name + ">"),
                                  format_whitespace()};
        Json::array_t after    = call_after_opener(tool);
        // The tag's own end is the call close and what follows it is free text again.
        after.resize(after.size() - 2);
        for (Json& element : after) { elements.push_back(std::move(element)); }
        bodies.push_back(Json{{"type", "sequence"}, {"elements", std::move(elements)}});
    }
    Json calls{{"type", "triggered_tags"},
               {"triggers", Json::array({kToolOpen})},
               {"tags", Json::array({Json{{"type", "tag"},
                                          {"begin", kToolOpen},
                                          {"content", Json{{"type", "or"}, {"elements", bodies}}},
                                          {"end", kToolClose}}})},
               {"at_least_one", false},
               {"stop_after_first", false}};
    if (contract.forced_tool_name.empty()) { return calls.dump(); }
    // The prompt ends inside the forced call, after its function opener.
    Json::array_t elements = call_after_opener(forced_tool(contract));
    elements.push_back(std::move(calls));
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}}.dump();
}

std::string open_reasoning_format(std::string_view close, std::string_view call) {
    // OutputSession reads `</think>` as a close in every family.
    Json excludes = Json::array({"</think>"});
    if (close != "</think>") { excludes.push_back(close); }
    if (!call.empty()) { excludes.push_back(call); }
    return Json{{"type", "any_text"}, {"excludes", std::move(excludes)}}.dump();
}

std::string calls_ending_reasoning_format(const std::string& reasoning, const std::string& calls) {
    return Json{{"type", "sequence"},
                {"elements", Json::array({Json::parse(reasoning), Json::parse(calls)})}}
        .dump();
}

namespace {

// The region a terminal parse accepts: the first one that the strict reader parses to the end of
// the text. `first` is the first marker outside Markdown code whose region recovery may read, and
// `first_failure` that region's failure; `begin` stays npos when no region parses.
struct AcceptedRegion {
    std::size_t first = std::string_view::npos;
    std::size_t begin = std::string_view::npos;
    std::vector<RawToolCall> calls;
    std::uint32_t duplicate_parameters_repaired = 0;
    FallbackReason first_failure                = FallbackReason::MalformedStructure;
};

// Whether `text`, from a marker on, opens a call as the chat templates write it: <tool_call>, a
// line break, then <function=NAME> and a parameter or the function's close.
enum class TemplateCall : std::uint8_t {
    No,
    Unfinished, // the text ends before it is settled
    Yes,
};

TemplateCall opens_template_call(std::string_view text, std::size_t max_name_length) {
    std::size_t pos = 0;
    // Reads `token` at pos: Unfinished when the text ends inside it.
    const auto read = [&](std::string_view token) {
        const std::string_view rest = text.substr(pos, token.size());
        if (rest == token) {
            pos += token.size();
            return TemplateCall::Yes;
        }
        return token.starts_with(rest) ? TemplateCall::Unfinished : TemplateCall::No;
    };
    if (const TemplateCall wrapper = read(kToolOpen); wrapper != TemplateCall::Yes) {
        return wrapper;
    }
    const std::size_t gap = pos;
    skip_format_whitespace(text, pos);
    if (pos == text.size()) { return TemplateCall::Unfinished; }
    const std::string_view breaks = text.substr(gap, pos - gap);
    if (std::count(breaks.begin(), breaks.end(), '\n') != 1) { return TemplateCall::No; }
    if (const TemplateCall opener = read(kFunctionOpen); opener != TemplateCall::Yes) {
        return opener;
    }
    const std::size_t name_end = text.find_first_of(">`\n", pos);
    if (name_end == std::string_view::npos) {
        return text.size() - pos <= max_name_length ? TemplateCall::Unfinished : TemplateCall::No;
    }
    if (text[name_end] != '>') { return TemplateCall::No; }
    pos = name_end + 1;
    skip_format_whitespace(text, pos);
    const TemplateCall close = read(kFunctionClose);
    return close != TemplateCall::No ? close : read(kParamOpen);
}

// Whether `text`, a region that the strict reader rejects, is declared calls that lack no more than
// closing tags, none of which took in the call after it.
bool lacks_only_tags(std::string_view text, std::size_t max_name_length, const Contract& contract,
                     bool ended_by_model) {
    std::vector<RawToolCall> calls;
    return QwenToolRegionParser(text, max_name_length, contract, true, ended_by_model)
                   .parse(calls) == FallbackReason::None &&
           std::all_of(calls.begin(), calls.end(), [&](const RawToolCall& call) {
               return find_tool_contract(contract, call.name) != nullptr &&
                      std::all_of(call.parameters.begin(), call.parameters.end(),
                                  [](const RawParameter& parameter) {
                                      return parameter.json || parameter.value.find(kToolOpen) ==
                                                                   std::string_view::npos;
                                  });
           });
}

// Generated prose can quote a tool-call marker before the real turn. Each marker is tried in order
// and the first region that consumes the text to its end is accepted; earlier markers stay
// ordinary content. Every attempt can scan to the end of the text, so an output that keeps
// repeating the marker is tried only up to a bound. The bound counts from the first marker, not
// the last, so no call of a multi-call turn is ever left behind as text. With
// `stop_after_complete_call`, a first region that opens with a complete call, or that lacks only
// closing tags, is the real turn, and no later marker is tried.
//
// A marker inside a code fence is a quoted example, never a call. So is one behind an unpaired
// backtick, unless calls in the template's form run from it to the end of a turn the model ended:
// inline code would have been closed after them.
AcceptedRegion find_accepted_region(std::string_view text, std::size_t max_tool_name_length,
                                    const Contract& contract, MarkdownCodeTracker code,
                                    bool stop_after_complete_call, bool ended_by_model) {
    // Candidates only move forward, so the tracker reads each byte once.
    std::size_t tracked    = 0;
    const auto next_marker = [&](std::size_t from) {
        std::size_t found = find_tool_marker(text, from);
        while (found != std::string_view::npos) {
            code.feed(text.substr(tracked, found - tracked));
            tracked = found;
            if (!code.in_code() || (!code.in_fence() &&
                                    opens_template_call(text.substr(found), max_tool_name_length) ==
                                        TemplateCall::Yes)) {
                break;
            }
            found = find_tool_marker(text, found + 1);
        }
        return found;
    };
    AcceptedRegion region;
    // A later marker can lie in the value of a broken call behind an unpaired backtick, where a cut
    // or recovery must not run what the value quotes.
    bool in_broken_call   = false;
    std::size_t candidate = next_marker(0);
    for (std::size_t attempt = 0;
         candidate != std::string_view::npos && attempt < kMaxMarkerAttempts; ++attempt) {
        const bool open_code  = code.in_code();
        const bool certain    = !open_code && !in_broken_call;
        std::size_t first_end = 0;
        std::vector<RawToolCall> calls;
        const QwenToolRegionParser parser(text.substr(candidate), max_tool_name_length, contract);
        const FallbackReason failure = parser.parse(calls, &first_end);
        if (failure == FallbackReason::None && (certain || ended_by_model)) {
            region.begin                         = candidate;
            region.calls                         = std::move(calls);
            region.duplicate_parameters_repaired = parser.duplicate_parameters_repaired();
            return region;
        }
        std::size_t next = candidate + 1;
        if (open_code) {
            // A complete call is read whole, with what its values quote.
            if (calls.empty()) {
                in_broken_call = true;
            } else {
                next = candidate + first_end;
            }
        } else if (certain && region.first == std::string_view::npos) {
            region.first         = candidate;
            region.first_failure = failure;
            if (stop_after_complete_call &&
                (!calls.empty() || (failure == FallbackReason::MalformedStructure &&
                                    lacks_only_tags(text.substr(candidate), max_tool_name_length,
                                                    contract, ended_by_model)))) {
                break;
            }
        }
        candidate = next_marker(next);
    }
    return region;
}

void publish_region_calls(const AcceptedRegion& region, const Contract& contract,
                          ParsedToolCallOutput& out) {
    out.diagnostics.duplicate_parameters_repaired = region.duplicate_parameters_repaired;
    out.tool_calls.reserve(region.calls.size());
    for (const RawToolCall& raw : region.calls) {
        out.tool_calls.push_back(normalize_raw_tool_call(raw, contract, out.diagnostics));
    }
}

// A turn that ended inside its thinking can hold the calls it meant to make. The same region
// search as the answer applies, without its recovery: from a marker it does not quote, the rest of
// the thinking must be nothing but complete, declared calls. Prose after a call, a quoted
// marker or a cut call leaves the thinking as reasoning, and the thinking before the accepted
// region is never returned.
ParsedToolCallOutput parse_open_reasoning_calls(std::string_view reasoning,
                                                std::size_t max_tool_name_length,
                                                const Contract& contract) {
    const AcceptedRegion region =
        find_accepted_region(reasoning, max_tool_name_length, contract, {}, false, true);
    ParsedToolCallOutput out;
    if (region.begin == std::string_view::npos) { return out; }
    publish_region_calls(region, contract, out);
    out.diagnostics.marker_seen              = true;
    out.diagnostics.recovered_from_reasoning = true;
    out.diagnostics.structured_call_count    = static_cast<std::uint32_t>(out.tool_calls.size());
    out.is_tool_call_response                = true;
    return out;
}

} // namespace

ParsedToolCallOutput parse_qwen_tool_call_output(const std::string& text,
                                                 std::size_t max_tool_name_length,
                                                 const ToolCallOutputContract& contract,
                                                 MarkdownCodeTracker code, bool ended_by_model) {
    const std::string_view source(text);
    const AcceptedRegion region = find_accepted_region(source, max_tool_name_length, contract,
                                                       std::move(code), true, ended_by_model);
    if (region.first == std::string_view::npos && region.begin == std::string_view::npos) {
        return fallback(text);
    }

    ParsedToolCallOutput out;
    out.diagnostics.marker_seen = true;
    if (region.begin == std::string_view::npos) {
        // No marker opens a region that parses: recover what the first one's region holds.
        out.diagnostics.fallback_reason    = region.first_failure;
        const std::string_view tool_region = source.substr(region.first);
        if (!region_opens_function(tool_region)) { return fallback(text, out.diagnostics); }
        out.content = rtrim_format_whitespace(source.substr(0, region.first));
        recover_tool_calls(tool_region, max_tool_name_length, contract, ended_by_model, out);
    } else {
        out.content = rtrim_format_whitespace(source.substr(0, region.begin));
        publish_region_calls(region, contract, out);
    }

    out.diagnostics.structured_call_count = static_cast<std::uint32_t>(out.tool_calls.size());
    out.is_tool_call_response             = true;
    return out;
}

ToolCallOutputDecoder::ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                                             std::size_t max_tool_name_length)
    : contract_(std::move(contract)), max_tool_name_length_(max_tool_name_length) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    const std::string& forced_tool_name = contract_->forced_tool_name;
    // The generation prompt ends with exactly this opener, so generation resumes inside the call
    // and the region the parser sees has to begin where the prompt left off.
    tool_region_.append(kToolOpen);
    tool_region_.push_back('\n');
    tool_region_.append(kFunctionOpen);
    tool_region_.append(forced_tool_name);
    tool_region_.append(">\n");
    seeded_prefix_bytes_ = tool_region_.size();
    saw_tool_marker_     = true;
    forced_              = true;
}

ToolCallOutputDecoder
ToolCallOutputDecoder::foreign(std::shared_ptr<const ToolCallOutputContract> contract,
                               std::size_t max_tool_name_length) {
    ToolCallOutputDecoder out(nullptr, max_tool_name_length);
    out.contract_ = std::move(contract);
    out.foreign_  = true;
    return out;
}

namespace {

// Bytes of `held`, a region of a foreign answer behind its leading white space, that are text
// because their opener names no declared function; 0 while the region can still be calls.
std::size_t foreign_text_bytes(std::string_view held, const Contract& contract) {
    constexpr std::size_t kMaxHeader = 1024; // bytes between a function's marker and its '>'
    std::size_t pos                  = held.find('<');
    for (const std::string_view wrapper : {kFunctionCallsOpen, kToolOpen}) {
        if (!starts_with_at(held, pos, wrapper)) { continue; }
        pos += wrapper.size();
        const std::size_t opened = pos;
        skip_format_whitespace(held, pos);
        const std::string_view rest = held.substr(pos);
        if (could_open_marker(rest)) { return 0; }
        if (!opens_marker(rest)) { return opened; }
    }
    const TagForm* function = tag_form_at(held, pos, kFunctionForms);
    if (function == nullptr) { return pos + 1; }
    std::size_t tag_end         = 0;
    const std::string_view name = tag_name(tag_header(held, pos, *function, tag_end));
    if (tag_end == std::string_view::npos) {
        return held.size() - pos > kMaxHeader ? pos + function->open.size() : 0;
    }
    return find_tool_contract(contract, declared_tool_name(name, contract)) == nullptr ? tag_end + 1
                                                                                       : 0;
}

// Bytes of `held`, a call behind an unpaired backtick that starts at `marker`, which are settled as
// quoted: its opener, or its first call when other text follows the calls. 0 while they may still
// be the turn's calls. In the call, `checked` bytes hold every </tool_call> whose following text
// was read.
std::size_t quoted_call_bytes(std::string_view held, std::size_t marker,
                              std::size_t max_name_length, const Contract& contract,
                              std::size_t& checked) {
    const std::string_view region = held.substr(marker);
    switch (opens_template_call(region, max_name_length)) {
    case TemplateCall::No:
        return marker + kToolOpen.size();
    case TemplateCall::Unfinished:
        return 0;
    case TemplateCall::Yes:
        break;
    }
    const std::size_t checked_before = checked;
    for (;;) {
        const std::size_t close = region.find(kToolClose, checked);
        if (close == std::string_view::npos) { break; }
        std::size_t after = close + kToolClose.size();
        skip_format_whitespace(region, after);
        if (after == region.size() || could_open_marker(region.substr(after))) { break; }
        checked = close + kToolClose.size();
    }
    if (checked == checked_before) { return 0; }
    std::vector<RawToolCall> calls;
    std::size_t first_end = 0;
    const QwenToolRegionParser parser(region, max_name_length, contract);
    return parser.parse(calls, &first_end) == FallbackReason::TrailingContent ? marker + first_end
                                                                              : 0;
}

} // namespace

// Every published byte also feeds the code tracker; held whitespace joins it when published, so the
// tracker always describes the text before the held bytes.
void ToolCallOutputDecoder::publish(std::string_view bytes, std::string& visible) {
    visible.append(bytes);
    code_.feed(bytes);
}

std::string ToolCallOutputDecoder::feed(std::string_view text) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    if (text.empty()) { return {}; }
    if (!contract_) { return std::string(text); }
    fed_content_ = true;

    std::string visible;
    std::string settled; // a quoted call's bytes that are read again as ordinary text
    while (!text.empty()) {
        if (saw_tool_marker_) {
            tool_region_.append(text);
            const std::size_t read = foreign_ ? foreign_text_bytes(tool_region_, *contract_) : 0;
            if (read == 0) { break; }
            publish(std::string_view(tool_region_).substr(0, read), visible);
            settled = tool_region_.substr(read);
            text    = settled;
            tool_region_.clear();
            saw_tool_marker_ = false;
            continue;
        }
        if (open_code_call_.empty()) {
            text.remove_prefix(scan(text, visible));
            if (open_code_call_.empty()) { continue; }
        }
        open_code_call_.append(text);
        const std::size_t quoted =
            quoted_call_bytes(open_code_call_, open_code_call_.find(kToolOpen),
                              max_tool_name_length_, *contract_, open_code_checked_);
        if (quoted == 0) { break; }
        publish(std::string_view(open_code_call_).substr(0, quoted), visible);
        settled = open_code_call_.substr(quoted);
        text    = settled;
        open_code_call_.clear();
    }
    return visible;
}

std::size_t ToolCallOutputDecoder::scan(std::string_view text, std::string& visible) {
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char byte = text[index];
        if (!pending_marker_.empty()) {
            pending_marker_.push_back(byte);
            if (opens_marker(pending_marker_)) {
                MarkdownCodeTracker before_marker = code_;
                before_marker.feed(trailing_whitespace_);
                const bool in_code = before_marker.in_code();
                if (in_code &&
                    (foreign_ || pending_marker_ != kToolOpen || before_marker.in_fence())) {
                    // A quoted example inside Markdown code: the marker is text.
                    publish(trailing_whitespace_, visible);
                    trailing_whitespace_.clear();
                    publish(pending_marker_, visible);
                    pending_marker_.clear();
                    continue;
                }
                region_code_      = code_;
                std::string& held = in_code ? open_code_call_ : tool_region_;
                held              = std::move(trailing_whitespace_);
                trailing_whitespace_.clear();
                held.append(pending_marker_);
                pending_marker_.clear();
                saw_tool_marker_   = !in_code;
                open_code_checked_ = 0;
                return index + 1;
            }
            if (could_open_marker(pending_marker_)) { continue; }
            // The byte that ended the candidate can start the next one, so it is read again.
            pending_marker_.pop_back();
            publish(trailing_whitespace_, visible);
            trailing_whitespace_.clear();
            publish(pending_marker_, visible);
            pending_marker_.clear();
        }

        if (byte == '<') {
            pending_marker_.push_back(byte);
        } else if (is_format_whitespace(byte)) {
            trailing_whitespace_.push_back(byte);
        } else {
            publish(trailing_whitespace_, visible);
            trailing_whitespace_.clear();
            publish(std::string_view(&byte, 1), visible);
        }
    }
    return text.size();
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::finish_foreign(bool native_calls) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    finished_ = true;
    Terminal out;
    if (saw_tool_marker_ && !native_calls) {
        const AcceptedRegion region = find_accepted_region(tool_region_, max_tool_name_length_,
                                                           *contract_, region_code_, false, true);
        if (region.begin != std::string_view::npos) {
            ParsedToolCallOutput parsed;
            publish_region_calls(region, *contract_, parsed);
            const auto count = static_cast<std::uint32_t>(parsed.tool_calls.size());
            out.content =
                rtrim_format_whitespace(std::string_view(tool_region_).substr(0, region.begin));
            out.tool_calls                        = std::move(parsed.tool_calls);
            out.diagnostics                       = parsed.diagnostics;
            out.diagnostics.marker_seen           = true;
            out.diagnostics.fallback_reason       = FallbackReason::MalformedStructure;
            out.diagnostics.recovered             = true;
            out.diagnostics.recovered_call_count  = count;
            out.diagnostics.structured_call_count = count;
            return out;
        }
    }
    out.content = trailing_whitespace_ + pending_marker_ + tool_region_;
    return out;
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::finish(FinishReason reason,
                                                              std::string_view open_reasoning) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    finished_ = true;
    if (!contract_) { return {}; }

    // Only a turn the model ended itself recovers calls from its open thinking: an output,
    // context or cancellation cut leaves a call it was still deliberating over unexecuted, and a
    // stop string is the client's own end.
    if (!forced_ && reason == FinishReason::StopToken && !open_reasoning.empty() && !fed_content_) {
        ParsedToolCallOutput recovered =
            parse_open_reasoning_calls(open_reasoning, max_tool_name_length_, *contract_);
        if (recovered.is_tool_call_response) {
            return Terminal{.content     = {},
                            .tool_calls  = std::move(recovered.tool_calls),
                            .diagnostics = recovered.diagnostics};
        }
    }

    if (!open_code_call_.empty()) {
        tool_region_     = std::move(open_code_call_);
        saw_tool_marker_ = true;
        open_code_call_.clear();
    }
    ParsedToolCallOutput parsed =
        parse_qwen_tool_call_output(tool_region_, max_tool_name_length_, *contract_, region_code_,
                                    reason == FinishReason::StopToken);
    if (forced_ && parsed.diagnostics.fallback_reason != FallbackReason::None) {
        // A turn that ends after the function closed is a complete call missing only its outer
        // tag. Supplying that tag invents no argument byte; anything less complete keeps what
        // the recovery pass made of it.
        std::string completed = rtrim_format_whitespace(tool_region_);
        if (std::string_view(completed).ends_with(kFunctionClose)) {
            completed.push_back('\n');
            completed.append(kToolClose);
            ParsedToolCallOutput closed =
                parse_qwen_tool_call_output(completed, max_tool_name_length_, *contract_);
            if (closed.diagnostics.fallback_reason == FallbackReason::None) {
                closed.diagnostics.forced_call_closed = true;
                parsed                                = std::move(closed);
                tool_region_                          = std::move(completed);
            }
        }
    }
    if (saw_tool_marker_ && parsed.is_tool_call_response) {
        // The parser reports the held bytes before the accepted structured region, which are the
        // bytes after an earlier quoted marker that this decoder has not published yet.
        std::string content = std::move(parsed.content);
        trailing_whitespace_.clear();
        tool_region_.clear();
        pending_marker_.clear();
        return Terminal{.content     = std::move(content),
                        .tool_calls  = std::move(parsed.tool_calls),
                        .diagnostics = parsed.diagnostics};
    }

    std::string tail = std::move(trailing_whitespace_);
    tail.append(pending_marker_);
    pending_marker_.clear();
    // Only what the model produced. A forced turn that never formed a closing region still
    // carries the prompt's opener at the head of the region, and returning it would put bytes the
    // model never generated into the response. saw_tool_marker_ is set in the constructor for a
    // forced turn, so feed() never rebuilds the region and the prefix stays at its head.
    tail.append(std::string_view(tool_region_).substr(seeded_prefix_bytes_));
    seeded_prefix_bytes_ = 0;
    tool_region_.clear();
    return Terminal{
        .content = std::move(tail), .tool_calls = {}, .diagnostics = parsed.diagnostics};
}

} // namespace ninfer::models::qwen3_5::frontend
