#include "text/schema_forms.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::text {
namespace {

using Json = nlohmann::ordered_json;

template <std::size_t N>
bool one_of(std::string_view word, const std::array<std::string_view, N>& words) {
    return std::find(words.begin(), words.end(), word) != words.end();
}

// Keywords that describe a value and assert nothing. The first ones stay in the schema.
bool is_annotation(std::string_view key) {
    static constexpr std::array<std::string_view, 8> kept{"$schema", "title",      "description",
                                                          "default", "examples",   "$comment",
                                                          "$defs",   "definitions"};
    return one_of(key, kept);
}

bool is_dropped_annotation(std::string_view key) {
    static constexpr std::array<std::string_view, 9> dropped{
        "deprecated",   "readOnly",        "writeOnly",        "example",
        "externalDocs", "contentEncoding", "contentMediaType", "markdownDescription",
        "discriminator"};
    return one_of(key, dropped) || key.starts_with("x-");
}

// A format of strings that the grammar compiler has a pattern for, and the lengths it allows.
struct Format {
    std::string_view name;
    std::size_t shortest;
    std::size_t longest = std::numeric_limits<std::size_t>::max();
};

const Format* asserted_format(std::string_view name) {
    static constexpr std::array<Format, 11> formats{{{"date", 10, 10},
                                                     {"date-time", 20},
                                                     {"time", 9},
                                                     {"duration", 3},
                                                     {"uuid", 36, 36},
                                                     {"email", 3},
                                                     {"ipv4", 7, 15},
                                                     {"ipv6", 2, 45},
                                                     {"hostname", 1},
                                                     {"uri", 2},
                                                     {"uri-reference", 0}}};
    const auto it = std::find_if(formats.begin(), formats.end(),
                                 [&](const Format& format) { return format.name == name; });
    return it == formats.end() ? nullptr : &*it;
}

// Whether every string of `format` is within the lengths that `schema` allows.
bool within_lengths(const Format& format, const Json& schema) {
    const auto holds = [&](const char* key, const auto& test) {
        const auto it = schema.find(key);
        return it == schema.end() || (it->is_number_unsigned() && test(it->get<std::uint64_t>()));
    };
    return holds("minLength", [&](std::uint64_t bound) { return bound <= format.shortest; }) &&
           holds("maxLength", [&](std::uint64_t bound) { return bound >= format.longest; });
}

// JSON Schema's types as bits. An integer is a number too.
using Types = std::uint8_t;
constexpr std::array<std::pair<std::string_view, Types>, 7> kTypes{{{"null", 1},
                                                                    {"boolean", 2},
                                                                    {"string", 4},
                                                                    {"integer", 8},
                                                                    {"number", 8 | 16},
                                                                    {"array", 32},
                                                                    {"object", 64}}};
constexpr Types kString = 4, kObject = 64, kAnyType = 127;

// Of a `type` keyword's value; empty for one that is no type or list of types.
std::optional<Types> read_types(const Json& value) {
    const auto one = [](const Json& name) -> std::optional<Types> {
        if (!name.is_string()) { return std::nullopt; }
        for (const auto& [type, bits] : kTypes) {
            if (name.get_ref<const std::string&>() == type) { return bits; }
        }
        return std::nullopt;
    };
    if (!value.is_array()) { return one(value); }
    Types types = 0;
    for (const Json& name : value) {
        const auto bits = one(name);
        if (!bits) { return std::nullopt; }
        types |= *bits;
    }
    return types == 0 ? std::nullopt : std::optional(types);
}

Types type_of(const Json& value) {
    if (value.is_null()) { return 1; }
    if (value.is_boolean()) { return 2; }
    if (value.is_string()) { return kString; }
    if (value.is_array()) { return 32; }
    if (value.is_object()) { return kObject; }
    if (value.is_number_integer()) { return 8; }
    const double number = value.get<double>();
    return std::isfinite(number) && std::floor(number) == number ? 8 : 16;
}

// The type that a keyword is about, 0 for another keyword. Values of other types pass it.
Types keyword_type(std::string_view key) {
    static constexpr std::array<std::string_view, 3> strings{"minLength", "maxLength", "pattern"};
    static constexpr std::array<std::string_view, 5> numbers{
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"};
    static constexpr std::array<std::string_view, 5> arrays{"items", "prefixItems", "minItems",
                                                            "maxItems", "uniqueItems"};
    static constexpr std::array<std::string_view, 7> objects{
        "properties",    "required",      "additionalProperties", "patternProperties",
        "propertyNames", "minProperties", "maxProperties"};
    if (key == "format" || one_of(key, strings)) { return kString; }
    if (one_of(key, numbers)) { return 8 | 16; }
    if (one_of(key, arrays)) { return 32; }
    return one_of(key, objects) ? kObject : 0;
}

// OpenAPI 3.0's `nullable`, which it ties to a type beside it.
bool is_nullable(const Json& schema) {
    const auto it = schema.find("nullable");
    return it != schema.end() && *it == true && schema.contains("type") &&
           read_types(schema["type"]).has_value();
}

bool lists(const Json& schema, const char* key, const std::string& name) {
    const auto list = schema.find(key);
    return list != schema.end() && list->is_array() &&
           std::find(list->begin(), list->end(), Json(name)) != list->end();
}

const Json* property(const Json& schema, const std::string& name) {
    const auto all = schema.find("properties");
    if (all == schema.end() || !all->is_object()) { return nullptr; }
    const auto it = all->find(name);
    return it == all->end() ? nullptr : &*it;
}

// Calls `visit` with each schema directly inside `schema`.
template <typename Schema, typename Visit>
void each_child(Schema& schema, const Visit& visit) {
    static constexpr std::array<std::string_view, 5> maps{
        "properties", "patternProperties", "$defs", "definitions", "dependentSchemas"};
    static constexpr std::array<std::string_view, 4> lists{"anyOf", "allOf", "oneOf",
                                                           "prefixItems"};
    static constexpr std::array<std::string_view, 9> single{
        "additionalProperties",  "propertyNames",   "contains", "not", "if", "then", "else",
        "unevaluatedProperties", "unevaluatedItems"};
    if (!schema.is_object()) { return; }
    for (auto& [key, value] : schema.items()) {
        if ((one_of(key, maps) && value.is_object()) ||
            ((one_of(key, lists) || key == "items") && value.is_array())) {
            for (auto& child : value) { visit(child); }
        } else if (one_of(key, single) || key == "items") {
            visit(value);
        }
    }
}

// The sign and the magnitude of a whole number of up to 64 bits, however it is written.
std::optional<std::pair<bool, std::uint64_t>> whole_number(const Json& value) {
    if (value.is_number_unsigned()) { return std::pair(false, value.get<std::uint64_t>()); }
    if (value.is_number_integer()) {
        const auto number = value.get<std::int64_t>();
        return std::pair(number < 0, number < 0
                                         ? std::uint64_t{0} - static_cast<std::uint64_t>(number)
                                         : static_cast<std::uint64_t>(number));
    }
    const double number = value.get<double>(), magnitude = std::abs(number);
    if (!(magnitude < 0x1p64) || std::floor(number) != number) { return std::nullopt; }
    return std::pair(number < 0, static_cast<std::uint64_t>(magnitude));
}

// Equal values have one text: numbers by their value, objects in any order of their keys.
std::string canonical_text(const Json& value) {
    if (value.is_number()) {
        const auto whole = whole_number(value);
        return whole ? (whole->first ? "-" : "") + std::to_string(whole->second) : value.dump();
    }
    if (value.is_array()) {
        std::string out = "[";
        for (const Json& item : value) { out += canonical_text(item) + ","; }
        return out + "]";
    }
    if (value.is_object()) {
        std::map<std::string, std::string> items;
        for (const auto& [key, item] : value.items()) {
            items[Json(key).dump()] = canonical_text(item);
        }
        std::string out = "{";
        for (const auto& [key, item] : items) { out += key + ":" + item + ","; }
        return out + "}";
    }
    return value.dump();
}

// The values that `const` or `enum` list, empty without them.
std::optional<std::set<std::string>> listed_values(const Json& schema, Types types = kAnyType) {
    std::set<std::string> out;
    const auto add = [&](const Json& value) {
        if ((type_of(value) & types) != 0) { out.insert(canonical_text(value)); }
    };
    if (schema.contains("const")) {
        add(schema["const"]);
    } else if (schema.contains("enum") && schema["enum"].is_array()) {
        for (const Json& value : schema["enum"]) { add(value); }
    } else {
        return std::nullopt;
    }
    return out;
}

// The types a schema admits by `type` and `nullable`.
Types admitted_types(const Json& schema) {
    const Types named =
        schema.contains("type") ? read_types(schema["type"]).value_or(kAnyType) : kAnyType;
    return static_cast<Types>(named | (is_nullable(schema) ? 1 : 0));
}

class Rewriter {
public:
    explicit Rewriter(Json root) : root_(std::move(root)) {
        define_targets();
        require_discriminators(root_);
    }

    // What `ref` names inside `root`, null for a reference this does not read.
    static const Json* resolve(const Json& root, const Json& ref) {
        if (!ref.is_string()) { return nullptr; }
        const auto& text = ref.get_ref<const std::string&>();
        if (text == "#") { return &root; }
        if (!text.starts_with("#/") || text.find_first_of("~%") != std::string::npos) {
            return nullptr;
        }
        const Json::json_pointer at(text.substr(1));
        return root.contains(at) ? &root.at(at) : nullptr;
    }

    Json rewrite() const {
        Json out = node(root_, {});
        refuse_circles(out);
        return out;
    }

private:
    Json root_;
    // Of a definition's name, the properties that a `discriminator` on it names.
    std::map<std::string, std::set<std::string>> tags_;

    // The definition that `ref` names, empty for another reference.
    static std::string definition(const Json& ref) {
        if (!ref.is_string()) { return {}; }
        const auto& text = ref.get_ref<const std::string&>();
        for (const std::string_view prefix : {"#/$defs/", "#/definitions/"}) {
            if (text.starts_with(prefix) &&
                text.find_first_of("/~%", prefix.size()) == std::string::npos) {
                return text;
            }
        }
        return {};
    }

    const Json* resolve(const Json& ref) const { return resolve(root_, ref); }

    // Nodes move when they are rewritten, definitions do not.
    void define_targets() {
        if (!root_.is_object()) { return; }
        std::map<std::string, std::string> names;
        std::set<std::string> taken;
        if (root_.contains("$defs") && root_["$defs"].is_object()) {
            for (const auto& [name, schema] : root_["$defs"].items()) { taken.insert(name); }
        }
        std::vector<std::pair<std::string, Json>> added;
        const Json original = root_;
        const auto rename   = [&](Json& schema, const auto& self) -> void {
            if (schema.is_object() && schema.contains("$ref")) {
                Json& ref          = schema["$ref"];
                const Json* target = definition(ref).empty() && ref != "#" ? resolve(ref) : nullptr;
                if (target != nullptr && (target->is_object() || target->is_boolean())) {
                    auto [it, fresh] = names.try_emplace(ref.get<std::string>());
                    if (fresh) {
                        std::size_t index = names.size();
                        do {
                            it->second = "target" + std::to_string(index++);
                        } while (!taken.insert(it->second).second);
                        added.emplace_back(it->second,
                                           original.at(Json::json_pointer(it->first.substr(1))));
                    }
                    ref = "#/$defs/" + it->second;
                }
            }
            each_child(schema, [&](Json& child) { self(child, self); });
        };
        Json renamed = root_;
        rename(renamed, rename);
        for (std::size_t i = 0; i < added.size(); ++i) { // grows with the references of its own
            Json target = added[i].second;
            rename(target, rename);
            added[i].second = std::move(target);
        }
        if (added.empty() || (renamed.contains("$defs") && !renamed["$defs"].is_object())) {
            return;
        }
        for (auto& [name, target] : added) { renamed["$defs"][name] = std::move(target); }
        root_ = std::move(renamed);
    }

    // Throws for a reference that leads back to itself before any value: it describes nothing.
    static void refuse_circles(const Json& root) {
        std::set<std::string> open, sound, walked;
        const auto circles = [&](const Json& at, const auto& self) -> bool {
            if (!at.is_object()) { return false; }
            if (at.contains("$ref") && at["$ref"].is_string()) {
                const auto& ref    = at["$ref"].get_ref<const std::string&>();
                const Json* target = resolve(root, at["$ref"]);
                if (target == nullptr || sound.contains(ref)) { return false; }
                if (!open.insert(ref).second) { return true; }
                const bool circle = self(*target, self);
                open.erase(ref);
                if (!circle) { sound.insert(ref); }
                return circle;
            }
            const auto any = at.find("anyOf");
            return any != at.end() && any->is_array() && !any->empty() &&
                   std::all_of(any->begin(), any->end(),
                               [&](const Json& branch) { return self(branch, self); });
        };
        const auto walk = [&](const Json& at, const auto& self) -> void {
            if (circles(at, circles)) {
                throw std::invalid_argument("a $ref leads back to itself");
            }
            if (!at.is_object()) { return; }
            if (at.contains("$ref") && at["$ref"].is_string() &&
                walked.insert(at["$ref"].get<std::string>()).second) {
                if (const Json* target = resolve(root, at["$ref"])) { self(*target, self); }
            }
            if (at.contains("$defs") || at.contains("definitions")) {
                Json used = at; // definitions count where something refers to them
                used.erase("$defs");
                used.erase("definitions");
                each_child(used, [&](const Json& child) { self(child, self); });
            } else {
                each_child(at, [&](const Json& child) { self(child, self); });
            }
        };
        walk(root, walk);
    }

    static std::optional<std::string> tag(const Json& schema) {
        const auto it = schema.find("discriminator");
        if (it == schema.end() || !it->is_object() || !it->contains("propertyName") ||
            !it->at("propertyName").is_string()) {
            return std::nullopt;
        }
        return it->at("propertyName").get<std::string>();
    }

    void require_discriminators(const Json& schema) {
        if (schema.is_object()) {
            if (const auto name = tag(schema)) {
                for (const char* key : {"oneOf", "anyOf"}) {
                    if (!schema.contains(key) || !schema[key].is_array()) { continue; }
                    for (const Json& branch : schema[key]) {
                        if (!branch.is_object() || !branch.contains("$ref")) { continue; }
                        const std::string target = definition(branch["$ref"]);
                        const Json* found        = resolve(branch["$ref"]);
                        if (!target.empty() && found != nullptr &&
                            property(*found, *name) != nullptr) {
                            tags_[target].insert(*name);
                        }
                    }
                }
            }
        }
        each_child(schema, [&](const Json& child) { require_discriminators(child); });
    }

    // Whether no value meets both schemas, as far as this proof goes. `tag` is a property that
    // both require beside what they say themselves.
    bool disjoint(const Json& a, const Json& b, const std::string& tag, int depth,
                  std::size_t& steps) const {
        if (a == false || b == false) { return true; }
        if (!a.is_object() || !b.is_object() || depth == 0 || steps == 0) { return false; }
        --steps;
        for (const auto& [one, other] : {std::pair(&a, &b), std::pair(&b, &a)}) {
            const auto apart = [&](const Json& part) {
                return disjoint(part, *other, tag, depth - 1, steps);
            };
            if (one->contains("$ref")) {
                const Json* target = resolve(one->at("$ref"));
                if (target != nullptr && apart(*target)) { return true; }
            }
            for (const char* key : {"allOf", "anyOf", "oneOf"}) {
                const auto parts = one->find(key);
                if (parts == one->end() || !parts->is_array() || parts->empty()) { continue; }
                if (std::string_view(key) == "allOf"
                        ? std::any_of(parts->begin(), parts->end(), apart)
                        : std::all_of(parts->begin(), parts->end(), apart)) {
                    return true;
                }
            }
        }
        const Types a_types = admitted_types(a), b_types = admitted_types(b);
        const Types shared = a_types & b_types;
        if (shared == 0) { return true; }
        const auto a_values = listed_values(a, shared), b_values = listed_values(b, shared);
        for (const auto& values : {a_values, b_values}) {
            if (values) { steps -= std::min(steps, values->size()); }
        }
        if ((a_values && a_values->empty()) || (b_values && b_values->empty())) { return true; }
        if (a_values && b_values &&
            std::none_of(a_values->begin(), a_values->end(),
                         [&](const std::string& value) { return b_values->contains(value); })) {
            return true;
        }
        if (shared != kObject) { return false; }
        // An object that has the property needs it to meet both.
        for (const auto& [one, other] : {std::pair(&a, &b), std::pair(&b, &a)}) {
            std::vector<std::string> required;
            if (!tag.empty()) { required.push_back(tag); }
            if (one->contains("required") && one->at("required").is_array()) {
                for (const Json& name : one->at("required")) {
                    if (name.is_string()) { required.push_back(name.get<std::string>()); }
                }
            }
            for (const std::string& name : required) {
                const Json *mine = property(*one, name), *theirs = property(*other, name);
                if (theirs == nullptr && other->contains("additionalProperties") &&
                    other->at("additionalProperties") == false &&
                    !other->contains("patternProperties")) {
                    return true;
                }
                if (mine != nullptr && theirs != nullptr &&
                    disjoint(*mine, *theirs, {}, depth - 1, steps)) {
                    return true;
                }
            }
        }
        return false;
    }

    // The schema behind the references of `schema`, null for a circle and for a missing one.
    const Json* behind_references(const Json* schema) const {
        for (int depth = 0; schema != nullptr && schema->is_object() && depth < 16; ++depth) {
            if (!schema->contains("$ref")) { return schema; }
            schema = resolve(schema->at("$ref"));
        }
        return nullptr;
    }

    // Whether each branch lists its values, or those of the property `name` that it requires, and
    // no two branches share one.
    bool apart_by_constants(const Json& branches, const std::string& name, bool is_tag) const {
        std::set<std::string> seen;
        for (const Json& branch : branches) {
            const Json* at = behind_references(&branch);
            if (at != nullptr && !name.empty()) {
                const bool present =
                    admitted_types(*at) == kObject && (is_tag || lists(*at, "required", name));
                at = present ? behind_references(property(*at, name)) : nullptr;
            }
            const auto values = at == nullptr ? std::nullopt : listed_values(*at);
            if (!values) { return false; }
            for (const std::string& value : *values) {
                if (!seen.insert(value).second) { return false; }
            }
        }
        return true;
    }

    bool exclusive(const Json& branches, const std::string& tag) const {
        // The common unions, in one pass however many branches they have.
        if (apart_by_constants(branches, {}, false) ||
            (!tag.empty() && apart_by_constants(branches, tag, true))) {
            return true;
        }
        if (const Json* first = behind_references(&branches[0]);
            first != nullptr && first->contains("required") && first->at("required").is_array()) {
            for (const Json& name : first->at("required")) {
                if (name.is_string() &&
                    apart_by_constants(branches, name.get<std::string>(), false)) {
                    return true;
                }
            }
        }
        std::size_t steps = 100000;
        for (std::size_t i = 0; i < branches.size(); ++i) {
            for (std::size_t j = i + 1; j < branches.size(); ++j) {
                if (!disjoint(branches[i], branches[j], tag, 16, steps)) { return false; }
            }
        }
        return true;
    }

    // `required`: properties that the schema needs beside its own.
    Json node(const Json& original, const std::set<std::string>& required) const {
        if (!original.is_object()) { return original; }
        const std::string tag_name = tag(original).value_or("");
        // Whether each branch of this union names the property; else it is not one to rely on.
        const auto tagged = [&](const Json& branches) {
            return !tag_name.empty() &&
                   std::all_of(branches.begin(), branches.end(), [&](const Json& branch) {
                       // The property is required in definitions and in the branch itself, not
                       // in the root behind `#`.
                       const bool refers = branch.is_object() && branch.contains("$ref");
                       if (refers && definition(branch["$ref"]).empty()) { return false; }
                       const Json* at = refers ? resolve(branch["$ref"]) : &branch;
                       return at != nullptr && at->is_object() &&
                              property(*at, tag_name) != nullptr;
                   });
        };
        Json schema = Json::object();
        for (const auto& [key, value] : original.items()) {
            if (is_dropped_annotation(key)) { continue; }
            if ((key == "$defs" || key == "definitions") && value.is_object()) {
                Json definitions = Json::object();
                for (const auto& [name, child] : value.items()) {
                    const auto tags =
                        &original == &root_ ? tags_.find("#/" + key + "/" + name) : tags_.end();
                    definitions[name] =
                        node(child, tags == tags_.end() ? std::set<std::string>{} : tags->second);
                }
                schema[key] = std::move(definitions);
            } else if ((key == "oneOf" || key == "anyOf") && value.is_array() && !value.empty()) {
                const bool by_tag = tagged(value);
                Json branches     = Json::array();
                for (const Json& branch : value) {
                    const bool inlined = branch.is_object() && !branch.contains("$ref");
                    branches.push_back(node(branch, by_tag && inlined
                                                        ? std::set<std::string>{tag_name}
                                                        : std::set<std::string>{}));
                }
                const bool any              = key == "oneOf" && !original.contains("anyOf") &&
                                              exclusive(value, by_tag ? tag_name : std::string());
                schema[any ? "anyOf" : key] = std::move(branches);
            } else {
                // One keyword at a time, so that each_child() finds the schemas inside it.
                Json one = Json::object();
                one[key] = value;
                each_child(one, [&](Json& child) { child = node(child, {}); });
                schema[key] = std::move(one[key]);
            }
        }
        for (const std::string& name : required) {
            if (!schema.contains("required")) { schema["required"] = Json::array(); }
            if (schema["required"].is_array() && !lists(schema, "required", name)) {
                schema["required"].push_back(name);
            }
        }
        return split_types(single_member(std::move(schema)));
    }

    static Json single_member(Json schema) {
        const auto all = schema.find("allOf");
        if (all == schema.end() || !all->is_array()) { return schema; }
        Json members = Json::array();
        for (const Json& member : *all) {
            if (member != true && member != Json::object()) { members.push_back(member); }
        }
        if (members.empty()) {
            schema.erase("allOf");
            return schema;
        }
        if (members.size() != 1 || !members[0].is_object()) { return schema; }
        Json merged = members[0];
        for (const auto& [key, value] : schema.items()) {
            if (key == "allOf" || key == "nullable") { continue; }
            if (!is_annotation(key) ||
                ((key == "$defs" || key == "definitions") && merged.contains(key))) {
                return schema;
            }
            merged[key] = value;
        }
        return merged;
    }

    static Json split_types(Json schema) {
        const auto type = schema.find("type");
        std::optional<Types> types;
        if (type != schema.end()) { types = read_types(*type); }
        if (const auto nullable = schema.find("nullable");
            nullable != schema.end() && nullable->is_boolean() && (types || type == schema.end())) {
            if (is_nullable(schema) && (*types & 1) == 0) {
                Json names =
                    schema["type"].is_array() ? schema["type"] : Json::array({schema["type"]});
                names.push_back("null");
                schema["type"] = std::move(names);
                types          = *types | Types{1};
            }
            schema.erase("nullable");
        }
        if (schema.contains("propertyNames") &&
            (schema["propertyNames"] == true || schema["propertyNames"] == Json::object() ||
             schema["propertyNames"] == Json{{"type", "string"}})) {
            schema.erase("propertyNames"); // a name is a string
        }
        if (const auto it = schema.find("format"); it != schema.end() && it->is_string()) {
            const Format* format = asserted_format(it->get_ref<const std::string&>());
            const bool strings   = !types || (*types & kString) != 0;
            if (format == nullptr || !strings || schema.contains("pattern") ||
                !within_lengths(*format, schema)) {
                schema.erase("format");
            } else {
                schema.erase("minLength");
                schema.erase("maxLength");
            }
        }
        if (!types) { return schema; }
        if (schema.contains("enum") && schema["enum"].is_array() && !schema.contains("const")) {
            Json admitted = Json::array();
            for (const Json& value : schema["enum"]) {
                if ((type_of(value) & *types) != 0) { admitted.push_back(value); }
            }
            const bool plain = schema["type"].is_string() && admitted == schema["enum"];
            if (plain || admitted.empty()) { return schema; }
            schema["enum"] = std::move(admitted);
            schema.erase("type");
            return schema;
        }
        if (!schema["type"].is_array()) { return schema; }
        if (schema.contains("const")) {
            if ((type_of(schema["const"]) & *types) != 0) { schema.erase("type"); }
            return schema;
        }
        // A list is fine as it is without these.
        static constexpr std::array<std::string_view, 7> single{
            "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
            "pattern", "format"};
        if (std::none_of(schema.items().begin(), schema.items().end(),
                         [](const auto& item) { return one_of(item.key(), single); })) {
            return schema;
        }
        Json out = Json::object(), branches = Json::array();
        for (const auto& [key, value] : schema.items()) {
            if (key == "type") {
                out["anyOf"] = Json::array(); // in its place
            } else if (is_annotation(key)) {
                out[key] = value;
            } else if (keyword_type(key) == 0) {
                return schema;
            }
        }
        std::set<std::string> seen;
        for (const Json& name : schema["type"]) {
            // "number" admits the integers.
            if (!seen.insert(name.get<std::string>()).second ||
                (name == "integer" && (*types & 16) != 0)) {
                continue;
            }
            Json branch    = Json::object();
            branch["type"] = name;
            for (const auto& [key, value] : schema.items()) {
                if ((keyword_type(key) & *read_types(name)) != 0) { branch[key] = value; }
            }
            branches.push_back(std::move(branch));
        }
        if (branches.size() == 1) {
            for (const auto& [key, value] : branches[0].items()) { out[key] = value; }
            out.erase("anyOf");
        } else {
            out["anyOf"] = std::move(branches);
        }
        return out;
    }
};

} // namespace

bool same_json_value(const Json& left, const Json& right) {
    return canonical_text(left) == canonical_text(right);
}

SchemaFit fits_schema(const Json& value, const Json& schema, const Json& root, int depth) {
    if (schema.is_boolean()) { return schema == true ? SchemaFit::Yes : SchemaFit::No; }
    if (!schema.is_object() || depth == 0) { return SchemaFit::Unknown; }
    if (schema.contains("$ref")) {
        const Json* target = Rewriter::resolve(root, schema["$ref"]);
        return target == nullptr ? SchemaFit::Unknown
                                 : fits_schema(value, *target, root, depth - 1);
    }
    SchemaFit fit    = SchemaFit::Yes;
    const auto need  = [&](SchemaFit part) { fit = std::min(fit, part); };
    const auto hold  = [&](bool part) { need(part ? SchemaFit::Yes : SchemaFit::No); };
    const Types type = type_of(value);
    hold((type & admitted_types(schema)) != 0);
    if (const auto listed = listed_values(schema)) {
        hold(listed->contains(canonical_text(value)));
    }
    if (const auto any = schema.find("anyOf"); any != schema.end() && any->is_array()) {
        SchemaFit best = SchemaFit::No;
        for (const Json& branch : *any) {
            best = std::max(best, fits_schema(value, branch, root, depth - 1));
        }
        need(best);
    }
    for (const auto& [key, bound] : schema.items()) {
        if ((keyword_type(key) & type) == 0) { continue; }
        const auto count = [&](std::size_t size, bool least) {
            hold(!bound.is_number_unsigned() ||
                 (least ? size >= bound.get<std::uint64_t>() : size <= bound.get<std::uint64_t>()));
        };
        if (key == "minLength" || key == "maxLength") {
            const auto& text = value.get_ref<const std::string&>();
            count(static_cast<std::size_t>(std::count_if(
                      text.begin(), text.end(),
                      [](char byte) { return (static_cast<unsigned char>(byte) & 0xC0) != 0x80; })),
                  key == "minLength");
        } else if (key == "minItems" || key == "maxItems") {
            count(value.size(), key == "minItems");
        } else if (key == "minimum") {
            hold(value >= bound);
        } else if (key == "maximum") {
            hold(value <= bound);
        } else if (key == "exclusiveMinimum") {
            hold(value > bound);
        } else if (key == "exclusiveMaximum") {
            hold(value < bound);
        } else if (key == "required" && bound.is_array()) {
            for (const Json& name : bound) {
                hold(name.is_string() && value.contains(name.get<std::string>()));
            }
        } else if (key != "uniqueItems" && key != "properties" && key != "additionalProperties" &&
                   key != "items" && key != "prefixItems") {
            need(SchemaFit::Unknown); // a pattern, a format and what this does not read
        }
    }
    if (value.is_object() && !schema.contains("anyOf")) {
        const Json additional = schema.value("additionalProperties", Json(false));
        for (const auto& [name, item] : value.items()) {
            const Json* declared = property(schema, name);
            need(fits_schema(item, declared != nullptr ? *declared : additional, root, depth - 1));
        }
    }
    if (value.is_array()) {
        const Json first  = schema.value("prefixItems", Json::array());
        const Json others = schema.value("items", Json(true));
        for (std::size_t i = 0; i < value.size(); ++i) {
            need(fits_schema(value[i], i < first.size() ? first[i] : others, root, depth - 1));
        }
    }
    return fit;
}

void refuse_deep_schema(const Json& root) {
    const auto refuse = [](const std::string& what) {
        throw std::invalid_argument(what + " more than " + std::to_string(kMaxSchemaNesting) +
                                    " levels deep");
    };
    const auto check_groups = [&](std::string_view pattern) {
        int depth     = 0;
        bool in_class = false;
        for (std::size_t i = 0; i < pattern.size(); ++i) {
            const char c = pattern[i];
            if (c == '\\') {
                ++i;
            } else if (in_class || c == '[') {
                in_class = c != ']';
            } else if (c == '(' && ++depth > kMaxSchemaNesting) {
                refuse("a pattern nests its groups");
            } else if (c == ')') {
                --depth;
            }
        }
    };
    // The levels from `at`, itself one, down to its deepest schema, in the order of their use:
    // definitions count where something refers to them.
    std::unordered_map<const Json*, int> heights; // of the schemas behind references, 0 while open
    const auto height = [&](const Json& at, int depth, const auto& self) -> int {
        const auto check = [&](int levels) {
            if (levels > kMaxSchemaNesting) {
                refuse("the schema, its references followed, nests");
            }
        };
        check(depth);
        if (!at.is_object()) { return 1; }
        int most = 0;
        if (const auto ref = at.find("$ref"); ref != at.end()) {
            if (const Json* target = Rewriter::resolve(root, *ref); target != nullptr) {
                if (heights.try_emplace(target, 0).second) {
                    const int levels = self(*target, depth + 1, self);
                    heights[target]  = levels;
                }
                most = heights[target];
                check(depth + most);
            }
        }
        if (const auto pattern = at.find("pattern"); pattern != at.end() && pattern->is_string()) {
            check_groups(pattern->get_ref<const std::string&>());
        }
        const auto visit = [&](const Json& child) {
            most = std::max(most, self(child, depth + 1, self));
        };
        if (at.contains("$defs") || at.contains("definitions")) {
            Json used = at;
            used.erase("$defs");
            used.erase("definitions");
            each_child(used, visit);
        } else {
            each_child(at, visit);
        }
        return most + 1;
    };
    height(root, 1, height);
}

Json rewrite_schema_forms(Json schema) { return Rewriter(std::move(schema)).rewrite(); }

} // namespace ninfer::text
