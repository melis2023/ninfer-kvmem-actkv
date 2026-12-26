#include "ninfer/request.h"
#include "text/structured_output.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#    include <thread>
#else
#    include <pthread.h>
#endif
using namespace ninfer;
using namespace ninfer::text;

void require(bool value, const char* what) {
    if (!value) { throw std::runtime_error(what); }
}

bool matches(const std::shared_ptr<GrammarState>& grammar, std::string_view text) {
    const auto trial = grammar->fork();
    std::vector<TokenId> tokens;
    for (const unsigned char byte : text) { tokens.push_back(byte); }
    tokens.push_back(256);
    try {
        trial->accept(tokens);
        return true;
    } catch (const std::logic_error&) { return false; }
}

// What common generators of schemas write, with values that are and are not valid under them.
void test_schema_forms(StructuredCompiler& compiler) {
    struct Form {
        std::string schema;
        std::vector<std::string> valid, invalid;
    };

    const std::string pets =
        R"("$defs":{"Cat":{"type":"object","properties":{"kind":{"const":"cat","default":"cat"},)"
        R"("lives":{"type":"integer"}},"required":["lives"]},"Dog":{"type":"object","properties":)"
        R"({"kind":{"const":"dog","default":"dog"},"name":{"type":"string"}},"required":["name"]}})";
    const std::string either = R"("oneOf":[{"$ref":"#/$defs/Cat"},{"$ref":"#/$defs/Dog"}])";
    const std::vector<Form> forms{
        // OpenAI's documentation of strict schemas.
        {R"({"type":["string","null"],"enum":["celsius","fahrenheit"]})",
         {R"("celsius")"},
         {"null", R"("kelvin")"}},
        {R"({"type":["string","null"],"enum":["a",null,1]})", {R"("a")", "null"}, {"1"}},
        {R"({"type":"number","enum":[1,2.5,"a"]})", {"1", "2.5"}, {R"("a")", "2"}},
        {R"({"type":["integer","null"],"minimum":0,"maximum":10,"default":null})",
         {"0", "10", "null"},
         {"-1", "11", "1.5", R"("1")"}},
        {R"({"type":["number","integer","null"],"exclusiveMinimum":0})",
         {"1", "0.5", "null"},
         {"0", "-1", "true"}},
        {R"({"type":["string","null"],"pattern":"^[a-z]+$"})",
         {R"("ab")", "null"},
         {R"("AB")", R"("")"}},
        {R"({"type":["string","array"],"format":"date","items":{"type":"integer"},"minItems":1})",
         {R"("2026-12-24")", "[1]"},
         {R"("24.12.")", "[]", R"(["a"])"}},
        {R"({"type":["string","integer"],"const":"a"})", {R"("a")"}, {"1"}},
        {R"({"type":"string","nullable":true,"maxLength":2})", {R"("ab")", "null"}, {R"("abc")"}},
        {R"({"type":"string","nullable":false})", {R"("ab")"}, {"null"}},
        {R"({"type":"integer","format":"uint32","minimum":0})", {"7"}, {"-7"}},
        {R"({"type":"string","format":"password","minLength":2})", {R"("ab")"}, {R"("a")"}},
        {R"({"type":"string","format":"uuid","minLength":36,"maxLength":36})",
         {R"("123e4567-e89b-12d3-a456-426614174000")"},
         {R"("123e4567-e89b-12d3-a456-42661417400g")"}},
        {R"({"type":"string","format":"uri","minLength":1,"maxLength":4})",
         {R"("a:b")", R"("a b")"},
         {R"("http://a.b")", R"("")"}},
        {R"({"type":"string","format":"date","pattern":"^2026"})",
         {R"("2026")"},
         {R"("2025-01-01")"}},
        {R"({"const":9007199254740993,"enum":[9007199254740993]})",
         {"9007199254740993"},
         {"9007199254740992"}},
        // Pydantic's reference with a description, and its older form.
        {R"({"allOf":[{"$ref":"#/$defs/A"}],"title":"T","$defs":{"A":{"type":"boolean"}}})",
         {"true"},
         {"1"}},
        {R"({"type":"object","properties":{"a":{"type":"integer","deprecated":true,"x-order":1}},)"
         R"("propertyNames":{"type":"string"},"readOnly":true})",
         {R"({"a":1})"},
         {R"({"a":"b"})"}},
        // schemars' enumeration: values apart, and objects of one key.
        {R"({"oneOf":[{"type":"string","enum":["Unit"]},{"type":"object","properties":{"Pair":)"
         R"({"type":"integer"}},"required":["Pair"],"additionalProperties":false},{"type":"object",)"
         R"("properties":{"Text":{"type":"string"}},"required":["Text"],)"
         R"("additionalProperties":false}]})",
         {R"("Unit")", R"({"Pair":1})", R"({"Text":"a"})"},
         {R"("Pair")", R"({"Pair":"a"})", "{}"}},
        {"{" + either + R"(,"discriminator":{"propertyName":"kind"},)" + pets + "}",
         {R"({"kind":"cat","lives":9})", R"({"kind":"dog","name":"a"})"},
         {R"({"kind":"dog","lives":9})", R"({"lives":9})", R"({"kind":"cow","lives":9})"}},
        {R"({"oneOf":[{"type":"integer","minimum":0},{"type":"null"}]})", {"0", "null"}, {"-1"}},
        // A reference into a node that the list of types splits.
        {R"({"type":"object","properties":{"a":{"type":["array","integer"],"minimum":0,"items":)"
         R"({"type":"boolean"}},"b":{"$ref":"#/properties/a/items"}},"required":["a","b"],)"
         R"("additionalProperties":false})",
         {R"({"a":3,"b":true})", R"({"a":[true],"b":false})"},
         {R"({"a":-3,"b":true})", R"({"a":3,"b":3})"}},
        // The same beside a definition of the name that such a reference would get.
        {R"({"type":"object","properties":{"a":{"type":"object","properties":{"x":{"type":)"
         R"("integer"},"y":{"type":"string"}},"required":["x","y"],"additionalProperties":false},)"
         R"("b":{"$ref":"#/properties/a/properties/x"},"c":{"$ref":"#/properties/a/properties/y"}},)"
         R"("required":["b","c"],"additionalProperties":false,"$defs":{"target1":{"type":"null"}}})",
         {R"({"b":1,"c":"s"})"},
         {R"({"b":"s","c":"s"})", R"({"b":1,"c":1})"}},
        // References that end, and one that repeats itself beside another branch.
        {R"({"$ref":"#/$defs/A","$defs":{"A":{"anyOf":[{"$ref":"#/$defs/A"},{"type":"integer"}]}}})",
         {"1"},
         {"null"}},
        {R"({"type":"object","properties":{"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]}},)"
         R"("required":["next"],"additionalProperties":false})",
         {R"({"next":{"next":null}})"},
         {R"({"next":{}})"}},
        {R"({"$schema":"https://json-schema.org/draft/2019-09/schema","type":"null"})",
         {"null"},
         {"1"}},
        {R"({"$schema":"http://json-schema.org/draft-07/schema","type":"null"})", {"null"}, {"1"}},
    };
    for (const Form& form : forms) {
        for (const bool strict : {false, true}) {
            const auto grammar =
                compiler.compile({StructuredOutputKind::JsonSchema, form.schema, strict});
            for (const std::string& value : form.valid) {
                require(matches(grammar, value), (form.schema + " lost " + value).c_str());
            }
            for (const std::string& value : form.invalid) {
                require(!matches(grammar, value), (form.schema + " accepted " + value).c_str());
            }
        }
    }
    for (const std::string& refused : std::vector<std::string>{
             // Both branches may hold, or nothing shows that they cannot.
             R"({"oneOf":[{"type":"integer"},{"type":"number"}]})",
             R"({"oneOf":[{"type":"boolean","nullable":true},{"type":"null"}]})",
             R"({"oneOf":[{"type":"string","enum":["a","b"]},{"const":"b"}]})",
             R"({"oneOf":[{"enum":[1,2]},{"const":2.0}]})", "{" + either + "," + pets + "}",
             R"({"oneOf":[{"type":"object","properties":{"a":{"const":1}},"required":["a"]},)"
             R"({"type":"object","properties":{"b":{"const":2}},"required":["b"]}]})",
             // The root behind `#` need not have the property.
             R"({"type":"object","properties":{"kind":{"const":"node"},"child":{"oneOf":[{"$ref":)"
             R"("#"},{"$ref":"#/$defs/Leaf"}],"discriminator":{"propertyName":"kind"}}},"$defs":)"
             R"({"Leaf":{"type":"object","properties":{"kind":{"const":"leaf"}}}}})",
             // References that lead back to themselves.
             R"({"$ref":"#"})", R"({"allOf":[{"$ref":"#"}]})", R"({"anyOf":[{"$ref":"#"}]})",
             R"({"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}}})",
             R"({"type":"array","items":{"$ref":"#/$defs/A"},"$defs":{"A":{"$ref":"#/$defs/A"}}})",
             R"({"allOf":[{"type":"string"},{"maxLength":3}]})",
             R"({"allOf":[{"type":"string"}],"maxLength":3})",
             R"({"type":["string","null"],"enum":[1,2]})",
             R"({"const":9007199254740993,"enum":[9007199254740992.0]})",
             R"({"type":["integer","null"],"minimum":3,"maximum":2})",
             R"({"type":["string","null"],"pattern":"a","maxLength":3})",
             R"({"type":"object","minProperties":1})", R"({"type":"integer","multipleOf":2})",
             R"({"$schema":"http://json-schema.org/draft-04/schema#"})"}) {
        bool failed = false;
        try {
            compiler.compile({StructuredOutputKind::JsonSchema, refused});
        } catch (const std::invalid_argument&) { failed = true; }
        require(failed, (refused + " was not refused").c_str());
    }

    // Large unions whose branches differ by a constant.
    nlohmann::ordered_json constants, tagged;
    for (int i = 0; i < 1000; ++i) {
        const std::string name = "v" + std::to_string(i);
        constants["oneOf"].push_back({{"const", name}, {"title", name}});
        tagged["oneOf"].push_back({{"$ref", "#/$defs/" + name}});
        tagged["$defs"][name] = {{"type", "object"},
                                 {"properties", {{"kind", {{"const", name}}}}},
                                 {"required", {"kind"}},
                                 {"additionalProperties", false}};
    }
    const auto named = compiler.compile({StructuredOutputKind::JsonSchema, constants.dump()});
    require(matches(named, R"("v999")") && !matches(named, R"("v1000")"),
            "a large union of constants was misread");
    const auto kinds = compiler.compile({StructuredOutputKind::JsonSchema, tagged.dump()});
    require(matches(kinds, R"({"kind":"v999"})") && !matches(kinds, R"({"kind":"v1000"})"),
            "a large tagged union was misread");
}

void test_string_formats(StructuredCompiler& compiler) {
    struct Format {
        const char* name;
        std::vector<const char*> valid, invalid;
    };

    for (const Format& format : std::vector<Format>{
             {"email",
              {"a@b.co", "first.last+tag@sub.example.com", R"("q q"@a.b)", R"("a\"b"@a.b)"},
              {"a", "a@", "a..b@c.d", "a@b-", R"("q@a.b)", R"(\"q\"@a.b)"}},
             {"uuid",
              {"123e4567-e89b-12d3-a456-426614174000"},
              {"123e4567e89b12d3a456426614174000", "123e4567-e89b-12d3-a456-42661417400g"}},
             {"ipv4",
              {"0.0.0.0", "192.168.10.255"},
              {"01.2.3.4", "256.1.1.1", "1.2.3", "1.2.3.00"}},
             {"ipv6",
              {"::", "::1", "1::", "2001:db8::ff00:42:8329", "1:2:3:4:5:6:7:8",
               "1:2:3:4:5:6:1.2.3.4", "::ffff:1.2.3.4", "64:ff9b::1.2.3.4"},
              {"1:2:3:4:5:6:7", "12345::", "1::2::3", "::01.2.3.4", "1:2:3:4:5:6:7:8:9"}},
             {"hostname", {"a", "Example.com", "a-b.c1.org"}, {"-a.com", "a-.com", "a..b", ""}},
             {"uri",
              {"http://a.b/c?d=e#f", "h2:x", "mailto:x@y.z", "https://u:p@h:80/a//b/"},
              {"/a", "http://a b", "http://a:b/", "2h:x"}},
             {"uri-reference",
              {"/a/b", "../x?y", "#f", "", "http://a.b", "a:b"},
              {"a b", "-:b", "%g"}},
             {"duration",
              {"P1D", "P1Y2M3D", "PT1H30M", "P2W"},
              {"P", "PT", "P1Y3D", "P12M3", "1D"}}}) {
        const auto grammar =
            compiler.compile({StructuredOutputKind::JsonSchema,
                              nlohmann::json{{"type", "string"}, {"format", format.name}}.dump()});
        for (const std::string value : format.valid) {
            require(matches(grammar, nlohmann::json(value).dump()),
                    (std::string(format.name) + " lost " + value).c_str());
        }
        for (const std::string value : format.invalid) {
            require(!matches(grammar, nlohmann::json(value).dump()),
                    (std::string(format.name) + " accepted " + value).c_str());
        }
    }
}

// A group that may be absent or repeated is there whole, however it starts and nests.
void test_repeated_groups(StructuredCompiler& compiler) {
    struct Case {
        std::string pattern, grammar;
        std::vector<std::string> valid, invalid;
    };

    for (const Case& test : std::vector<Case>{
             {"a([0-9]+c)?", R"("a" ([0-9]+ "c")?)", {"a", "a1c", "a12c"}, {"a1", "a12", "ac"}},
             {"([0-9]*c)?", R"(([0-9]* "c")?)", {"", "c", "1c"}, {"1", "11"}},
             {"(b(a+c)?d)?", R"(("b" ("a"+ "c")? "d")?)", {"", "bd", "bacd"}, {"bad", "ba"}},
             {"((bc){2}){0,1}", R"((("b" "c"){2}){0,1})", {"", "bcbc"}, {"bc", "bcbcbc"}},
             {"((bc){2}){1,2}", R"((("b" "c"){2}){1,2})", {"bcbc", "bcbcbcbc"}, {"bc", "bcbcbc"}},
             {"((bc){2}){0,2}", R"((("b" "c"){2}){0,2})", {"", "bcbc"}, {"bc", "bcbcbc"}},
             {"(b(ac){1,2}){1,}",
              R"(("b" ("a" "c"){1,2}){1,})",
              {"bac", "bacacbac"},
              {"", "b", "bacacac", "bacbacacac"}},
             {"(ba{1,2}){0,}", R"(("b" "a"{1,2}){0,})", {"", "ba", "babaa"}, {"b", "babaaa"}},
             {"((b{3,})?){1,}", R"((("b"{3,})?){1,})", {"", "bbb", "bbbb"}, {"b", "bb"}},
             {"(b{1,2}c){2,}", R"(("b"{1,2} "c"){2,})", {"bcbc", "bcbbcbc"}, {"bc", "bcbbbc"}}}) {
        const auto check = [&](const char* kind, const std::shared_ptr<GrammarState>& grammar,
                               const char* quote) {
            for (const std::string& value : test.valid) {
                require(matches(grammar, quote + value + quote),
                        (test.pattern + " as " + kind + " lost " + value).c_str());
            }
            for (const std::string& value : test.invalid) {
                require(!matches(grammar, quote + value + quote),
                        (test.pattern + " as " + kind + " accepted " + value).c_str());
            }
        };
        const auto of = [&](StructuredOutputKind kind, const std::string& text) {
            StructuredOutputOptions options{kind, {}};
            options.grammar = text;
            return compiler.compile(options);
        };
        check("a schema's pattern",
              compiler.compile(
                  {StructuredOutputKind::JsonSchema,
                   nlohmann::json{{"type", "string"}, {"pattern", "^(" + test.pattern + ")$"}}
                       .dump()}),
              "\"");
        check("a regular expression", of(StructuredOutputKind::Regex, test.pattern), "");
        check("a grammar", of(StructuredOutputKind::Grammar, "root ::= " + test.grammar), "");
    }
}

// A schema as deep as a request may write it, its references included, compiles on a thread with
// Windows' stack of 1 MiB; a deeper one is refused before anything walks it.
void test_deep_schemas(StructuredCompiler& compiler) {
    const auto references = [](int levels) {
        std::string schema = R"({"$defs":{)";
        for (int i = 1; i < levels - 1; ++i) {
            schema += "\"d" + std::to_string(i) + R"(":{"anyOf":[{"$ref":"#/$defs/d)" +
                      std::to_string(i + 1) + R"("},{"type":"null"}]},)";
        }
        return schema + "\"d" + std::to_string(levels - 1) +
               R"(":{"type":"integer"}},"$ref":"#/$defs/d1"})";
    };
    const auto objects = [](int levels) {
        std::string schema = R"({"$defs":{)";
        for (int i = 1; i < levels; ++i) {
            schema += (i == 1 ? "\"d" : ",\"d") + std::to_string(i) +
                      R"(":{"type":"object","properties":{"a":{"$ref":"#/$defs/d)" +
                      std::to_string(i + 1) + R"("}}})";
        }
        return schema + ",\"d" + std::to_string(levels) +
               R"(":{"type":"integer"}},"$ref":"#/$defs/d1"})";
    };
    const auto groups = [](int levels) {
        return R"({"type":"string","pattern":"^)" + std::string(levels, '(') + "a" +
               std::string(levels, ')') + R"($"})";
    };
    const auto compiles = [&](const std::string& schema) {
        try {
            (void)compiler.compile({StructuredOutputKind::JsonSchema, schema});
            return true;
        } catch (const std::invalid_argument&) { return false; }
    };
    std::string failure;
    const auto check = [&] {
        for (const int levels : {8, 100}) {
            if (!compiles(references(levels)) || !compiles(objects(levels)) ||
                !compiles(groups(levels))) {
                failure = "a schema " + std::to_string(levels) + " levels deep is refused";
            }
        }
        for (const int levels : {300, 3000, 30000}) {
            if (compiles(references(levels)) || compiles(objects(levels)) ||
                compiles(groups(levels))) {
                failure = "a schema " + std::to_string(levels) + " levels deep compiles";
            }
        }
        // Many schemas side by side and one that leads back into itself are not deep.
        std::string wide =
            R"({"$defs":{"n":{"type":"object","properties":{"next":{"anyOf":)"
            R"([{"$ref":"#/$defs/n"},{"type":"null"}]}}}},"type":"object","properties":{)";
        for (int i = 0; i < 1000; ++i) {
            wide += (i == 0 ? "\"p" : ",\"p") + std::to_string(i) + R"(":{"$ref":"#/$defs/n"})";
        }
        if (!compiles(wide + "}}")) { failure = "a wide recursive schema is refused"; }
    };
#ifdef _WIN32
    std::thread(check).join();
#else
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 1U << 20);
    pthread_t thread;
    const auto body = [](void* work) -> void* {
        (*static_cast<const decltype(check)*>(work))();
        return nullptr;
    };
    require(pthread_create(&thread, &attributes, body,
                           const_cast<void*>(static_cast<const void*>(&check))) == 0,
            "no thread for the deep schemas");
    pthread_join(thread, nullptr);
    pthread_attr_destroy(&attributes);
#endif
    require(failure.empty(), failure.c_str());
}

int main() {
    try {
        std::vector<std::string> vocab(257);
        for (int i = 0; i < 256; ++i) { vocab[i] = std::string(1, static_cast<char>(i)); }
        StructuredCompiler compiler(vocab, {256});
        test_schema_forms(compiler);
        test_string_formats(compiler);
        test_repeated_groups(compiler);
        test_deep_schemas(compiler);
        const auto schema =
            R"({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2}},"required":["a","b"],"additionalProperties":false})";
        auto state          = compiler.compile({StructuredOutputKind::JsonSchema, schema});
        constexpr int words = 9;
        std::vector<std::uint32_t> before(words), after(words);
        state->fill_masks(before, {});
        require((before['{' / 32] & (1U << ('{' % 32))) != 0, "object start masked");
        require((before['[' / 32] & (1U << ('[' % 32))) == 0, "schema permits wrong root");
        require((before[8] & 1U) == 0, "premature EOS permitted");
        auto preview           = state->fork();
        const std::string json = "{\"a\":\"é😀\\n\\\"\",\"b\":[-1,23]}";
        std::vector<TokenId> ids;
        for (unsigned char ch : json) { ids.push_back(ch); }
        preview->accept(ids);
        state->fill_masks(after, {});
        require(before == after, "preview advanced committed grammar");
        *state = std::move(*preview);
        state->fill_masks(after, {});
        require((after[8] & 1U) != 0, "completed JSON cannot stop");
        state->accept(std::vector<TokenId>{256});
        require(nlohmann::json::parse(json).at("b").size() == 2, "invalid JSON fixture");

        const auto open_schema =
            R"({"type":"object","properties":{"a":{"type":"integer"},"東京":{"type":"boolean"},"quote\"":{"type":"boolean"}},"required":["a","東京"],"additionalProperties":{"type":"string"}})";
        const auto accepts = [&](const std::string& value) {
            auto grammar = compiler.compile({StructuredOutputKind::JsonSchema, open_schema});
            std::vector<TokenId> tokens;
            for (unsigned char ch : value) { tokens.push_back(ch); }
            tokens.push_back(256);
            try {
                grammar->accept(tokens);
                return true;
            } catch (const std::logic_error&) { return false; }
        };
        require(accepts(R"({"a":1,"東京":true,"other":"x"})"), "open object lost valid extra key");
        require(!accepts(R"({"a":1,"東京":true,"\u0061":"bad"})"),
                "escaped key bypasses property type");
        require(!accepts(R"({"a":1,"東京":true,"東京":"bad"})"),
                "Unicode key bypasses property type");
        require(!accepts(R"({"a":1,"東京":true,"quote"":"bad"})"), "invalid key escape accepted");

        auto recursive = compiler.compile(
            {StructuredOutputKind::JsonSchema, R"({"type":"array","items":{"$ref":"#"}})"});
        std::vector<TokenId> recursive_tokens;
        for (unsigned char ch : std::string("[[],[[]]]")) { recursive_tokens.push_back(ch); }
        recursive_tokens.push_back(256);
        recursive->accept(recursive_tokens);

        auto bounded = compiler.compile(
            {StructuredOutputKind::JsonSchema, R"({"type":"string","minLength":2,"maxLength":2})"});
        bounded->accept(std::vector<TokenId>{'"'});
        bounded->fill_masks(after, {});
        for (int control = 0; control < 32; ++control) {
            require((after[control / 32] & (1U << (control % 32))) == 0,
                    "bounded string permits unescaped control character");
        }
        std::vector<TokenId> unicode;
        for (unsigned char ch : std::string("é😀\"")) { unicode.push_back(ch); }
        bounded->accept(unicode);
        bounded->fill_masks(after, {});
        require((after[8] & 1U) != 0, "bounded string did not count Unicode code points");

        // A root string's bounds leave the grammar like those inside an object; under anyOf they
        // stay and compile to a chain of rules (one per count still allowed). Either way every
        // length from minLength to maxLength closes, escapes and multi-byte scalars count once,
        // and neither a shorter nor a longer string does.
        const auto root_bounded = R"({"type":"string","minLength":2,"maxLength":40})";
        const auto chained =
            R"({"anyOf":[{"type":"string","minLength":2,"maxLength":40},{"type":"integer"}]})";
        for (const char* schema : {root_bounded, chained}) {
            const auto within = [&](const std::string& body) {
                auto grammar = compiler.compile({StructuredOutputKind::JsonSchema, schema});
                std::vector<TokenId> tokens{'"'};
                for (unsigned char ch : body) { tokens.push_back(ch); }
                tokens.push_back('"');
                tokens.push_back(256);
                try {
                    grammar->accept(tokens);
                    return true;
                } catch (const std::logic_error&) { return false; }
            };
            require(!within("a"), "string under minLength accepted");
            require(within("ab"), "string at minLength rejected");
            require(within(std::string(40, 'x')), "string at maxLength rejected");
            require(!within(std::string(41, 'x')), "string over maxLength accepted");
            require(within(std::string(38, 'x') + "\\n\\u00e9"), "escapes do not count as one scalar");
            require(!within(std::string(39, 'x') + "\\n\\u00e9"), "escaped scalars exceed maxLength");
            require(within(std::string(37, 'x') + "é😀\\\""), "multi-byte scalars do not count once");
        }
        {
            auto grammar = compiler.compile({StructuredOutputKind::JsonSchema, root_bounded});
            grammar->accept(std::vector<TokenId>{'"', 'x'});
            grammar->fill_masks(after, {});
            require((after['"' / 32] & (1U << ('"' % 32))) == 0, "mask closes a root string under minLength");
            grammar->accept(std::vector<TokenId>(39, 'x'));
            grammar->fill_masks(after, {});
            require((after['"' / 32] & (1U << ('"' % 32))) != 0, "mask cannot close a root string at maxLength");
            require((after['x' / 32] & (1U << ('x' % 32))) == 0, "mask extends a root string past maxLength");
        }

        // Inside an object the bounds leave the grammar and the string constraint state enforces
        // them: the same lengths close, and the masks at the bounds say so.
        const auto object_bounded =
            R"({"type":"object","properties":{"s":{"type":"string","minLength":2,"maxLength":40}},"required":["s"]})";
        const auto in_object = [&](const std::string& body) {
            auto grammar = compiler.compile({StructuredOutputKind::JsonSchema, object_bounded});
            std::vector<TokenId> tokens;
            for (unsigned char ch : "{\"s\":\"" + body + "\"}") { tokens.push_back(ch); }
            tokens.push_back(256);
            try {
                grammar->accept(tokens);
                return true;
            } catch (const std::logic_error&) { return false; }
        };
        require(!in_object("a"), "object string under minLength accepted");
        require(in_object("ab"), "object string at minLength rejected");
        require(in_object(std::string(40, 'x')), "object string at maxLength rejected");
        require(!in_object(std::string(41, 'x')), "object string over maxLength accepted");
        require(in_object(std::string(38, 'x') + "\\n\\u00e9"), "object escapes do not count once");
        require(!in_object(std::string(39, 'x') + "\\n\\u00e9"), "object escapes exceed maxLength");
        require(in_object(std::string(37, 'x') + "é😀\\\""), "object multi-byte scalars do not count once");
        {
            auto grammar = compiler.compile({StructuredOutputKind::JsonSchema, object_bounded});
            std::vector<TokenId> prefix;
            for (unsigned char ch : std::string("{\"s\":\"x")) { prefix.push_back(ch); }
            grammar->accept(prefix);
            grammar->fill_masks(after, {});
            require((after['"' / 32] & (1U << ('"' % 32))) == 0, "mask closes a string under minLength");
            std::vector<TokenId> fill(39, 'x');
            grammar->accept(fill);
            grammar->fill_masks(after, {});
            require((after['"' / 32] & (1U << ('"' % 32))) != 0, "mask cannot close a string at maxLength");
            require((after['x' / 32] & (1U << ('x' % 32))) == 0, "mask extends a string past maxLength");
            require((after['\\' / 32] & (1U << ('\\' % 32))) == 0, "mask starts an escape past maxLength");
            // A draft column conditioned on drafts follows the same bound.
            auto drafted = compiler.compile({StructuredOutputKind::JsonSchema, object_bounded});
            drafted->accept(prefix);
            std::vector<TokenId> drafts(38, 'x');
            std::vector<std::uint32_t> columns(words * (drafts.size() + 1));
            drafted->fill_masks(columns, drafts);
            const auto last = std::span(columns).subspan(drafts.size() * words, words);
            require((last['x' / 32] & (1U << ('x' % 32))) != 0, "draft column at 39 scalars cannot extend");
            require((last['"' / 32] & (1U << ('"' % 32))) != 0, "draft column at 39 scalars cannot close");
            // The columns, filled in parallel, equal the masks of the grammar after each draft
            // prefix one at a time; after a rejected draft they are unrestricted.
            for (const std::string draft : {std::string(45, 'x'), std::string("xx\"}") + std::string(3, 'x')}) {
                auto parallel = compiler.compile({StructuredOutputKind::JsonSchema, object_bounded});
                parallel->accept(prefix);
                const std::vector<TokenId> ids(draft.begin(), draft.end());
                std::vector<std::uint32_t> all(words * (ids.size() + 1));
                parallel->fill_masks(all, ids);
                bool reachable = true;
                for (std::size_t j = 0; j <= ids.size(); ++j) {
                    std::vector<std::uint32_t> single(words, ~std::uint32_t{0});
                    if (reachable) {
                        auto one = compiler.compile({StructuredOutputKind::JsonSchema, object_bounded});
                        one->accept(prefix);
                        try {
                            one->accept(std::span(ids.data(), j));
                            one->fill_masks(single, {});
                        } catch (const std::logic_error&) {
                            reachable = false;
                            std::fill(single.begin(), single.end(), ~std::uint32_t{0});
                        }
                    }
                    require(std::equal(single.begin(), single.end(), all.begin() + j * words),
                            "a parallel draft column differs from its sequential mask");
                }
            }
        }

        auto whitespace          = compiler.compile({StructuredOutputKind::JsonObject, {}});
        bool too_much_whitespace = false;
        try {
            whitespace->accept(std::vector<TokenId>(9, ' '));
        } catch (const std::logic_error&) { too_much_whitespace = true; }
        require(too_much_whitespace, "unbounded whitespace run accepted");

        auto object = compiler.compile({StructuredOutputKind::JsonObject, {}});
        std::vector<TokenId> drafts{'{', '"', 'x', '"', ':', '[', '1', ',', '2', ']', '}'};
        std::vector<std::uint32_t> masks(words * (drafts.size() + 1));
        object->fill_masks(masks, drafts);
        for (std::size_t i = 0; i < drafts.size(); ++i) {
            require(masks[i * words + drafts[i] / 32] & (1U << (drafts[i] % 32)),
                    "valid speculative draft masked");
        }
        require(masks[drafts.size() * words + 8] & 1U, "bonus mask missing EOS");
        object->fill_masks(before, {});
        require(before[0] == masks[0], "draft traversal advanced committed grammar");
        const auto tokens_for = [](std::string_view value) {
            std::vector<TokenId> tokens;
            for (unsigned char ch : value) { tokens.push_back(ch); }
            return tokens;
        };
        const auto accepts_value = [&](const std::shared_ptr<GrammarState>& grammar,
                                       const std::string& value) {
            auto trial  = grammar->fork();
            auto tokens = tokens_for(value);
            tokens.push_back(256);
            try {
                trial->accept(tokens);
                return true;
            } catch (const std::logic_error&) { return false; }
        };
        const auto accepts_schema_value = [&](const std::string& schema_value, const std::string& json_value) {
            return accepts_value(compiler.compile({StructuredOutputKind::JsonSchema, schema_value}), json_value);
        };
        const std::string anchored = R"({"type":"string","pattern":"^code-[AB][0-9]+$"})";
        require(accepts_schema_value(anchored, R"("code-A12")"), "anchored pattern lost valid value");
        require(!accepts_schema_value(anchored, R"("bad-code-A12")"), "start anchor ignored");
        require(!accepts_schema_value(anchored, R"("code-A12bad")"), "end anchor ignored");
        const std::string searched = R"({"type":"string","pattern":"code"})";
        require(accepts_schema_value(searched, R"("prefix-code-suffix")"), "pattern search became full match");
        require(accepts_schema_value(searched, R"("\ncode\n")"), "JSON escaping weakened regex search");
        require(!accepts_schema_value(searched, R"("prefix-only")"), "search pattern ignored");
        const std::string single = R"({"type":"string","pattern":"^.$"})";
        require(accepts_schema_value(single, R"("\"")"), "escaped quote does not match logical character");
        require(!accepts_schema_value(single, std::string("\"") + char(1) + "\""), "pattern allowed raw JSON control byte");
        const std::string calendar = R"({"type":"string","format":"date"})";
        for (const auto* value : {"2000-02-29", "2024-02-29", "2026-04-30", "0001-01-01"}) {
            require(accepts_schema_value(calendar, nlohmann::json(value).dump()), "calendar lost valid date");
        }
        for (const auto* value : {"1900-02-29", "2025-02-29", "2026-04-31", "2026-13-01", "0000-01-01"}) {
            require(!accepts_schema_value(calendar, nlohmann::json(value).dump()), "invalid calendar date accepted");
        }
        const std::string timestamp = R"({"type":"string","format":"date-time"})";
        require(accepts_schema_value(timestamp, R"("2024-02-29T23:59:59.125+08:00")"), "timestamp lost fractional timezone value");
        require(accepts_schema_value(timestamp, R"("2026-10-03t12:30:00z")"), "timestamp lost lowercase separators");
        require(!accepts_schema_value(timestamp, R"("2026-02-30T12:00:00Z")"), "timestamp ignored calendar date");
        require(!accepts_schema_value(timestamp, R"("2026-10-03T24:00:00Z")"), "timestamp ignored time bounds");
        require(!accepts_schema_value(timestamp, R"("2026-10-03T12:00:00")"), "timestamp lost required timezone");

        auto object_union = compiler.compile({StructuredOutputKind::JsonSchema,
            R"({"anyOf":[{}],"type":"object"})"});
        require(accepts_value(object_union, "{}") && !accepts_value(object_union, "1"),
                "anyOf common type was dropped");
        auto rating = compiler.compile(
            {StructuredOutputKind::JsonSchema, R"({"type":"number","minimum":0,"maximum":10})"});
        require(accepts_value(rating, "0") && accepts_value(rating, "10") &&
                    accepts_value(rating, "9.5"),
                "inclusive number bounds lost valid values");
        for (int i = -80; i <= 240; ++i) {
            const double value  = i / 16.0;
            const auto spelling = nlohmann::json(value).dump();
            if (accepts_value(rating, spelling)) {
                const double decoded = nlohmann::json::parse(spelling).get<double>();
                require(decoded >= 0 && decoded <= 10, "number escaped independent range oracle");
            }
        }
        auto exclusive = compiler.compile(
            {StructuredOutputKind::JsonSchema,
             R"({"type":"number","exclusiveMinimum":-0.25,"exclusiveMaximum":0.25})"});
        require(accepts_value(exclusive, "0") && accepts_value(exclusive, "0.249999") &&
                    !accepts_value(exclusive, "0.25") && !accepts_value(exclusive, "-0.25") &&
                    !accepts_value(exclusive, "1e2"),
                "exclusive number bounds weakened");
        auto integer =
            compiler.compile({StructuredOutputKind::JsonSchema,
                              R"({"type":"integer","minimum":-2,"exclusiveMaximum":3})"});
        for (int i = -10; i <= 10; ++i) {
            require(accepts_value(integer, std::to_string(i)) == (i >= -2 && i < 3),
                    "integer range disagrees with independent oracle");
        }
        require(!accepts_value(integer, "1.5"), "integer accepted a fraction");
        auto tiny =
            compiler.compile({StructuredOutputKind::JsonSchema,
                              R"({"type":"number","minimum":0.000001,"maximum":0.000002})"});
        require(accepts_value(tiny, "0.000001") && accepts_value(tiny, "0.000002") &&
                    !accepts_value(tiny, "0") && !accepts_value(tiny, "0.000003"),
                "number precision boundary escaped bounds");

        auto reasoning = compiler.compile({StructuredOutputKind::JsonObject, {}},
                                          {.reasoning_close = "</think>"});
        reasoning->accept(tokens_for("reasoning with << overlap </thi"));
        const auto crossing = tokens_for("nk>{\"ok\":true}");
        std::vector<std::uint32_t> crossing_masks(words * (crossing.size() + 1));
        reasoning->fill_masks(crossing_masks, crossing);
        for (std::size_t i = 0; i < crossing.size(); ++i) {
            require(crossing_masks[i * words + crossing[i] / 32] & (1U << (crossing[i] % 32)),
                    "reasoning-to-JSON speculative transition masked a valid token");
        }
        require(!(crossing_masks[3 * words + 'p' / 32] & (1U << ('p' % 32))),
                "reasoning grammar escaped into final prose");
        require(crossing_masks[crossing.size() * words + 8] & 1U, "final bonus EOS missing");
        require(accepts_value(reasoning, "nk>{}"), "draft masks advanced committed phase");
        require(accepts_value(reasoning, "nk>\n\n{}"), "canonical close whitespace rejected");
        require(!accepts_value(reasoning, "nk>plain text</think>{}"),
                "a second reasoning close bypassed the first boundary");
        auto mixed_vocab = vocab;
        mixed_vocab.push_back("</think>{");
        mixed_vocab.push_back("</think>prose");
        StructuredCompiler mixed_compiler(mixed_vocab, {256});
        auto mixed = mixed_compiler.compile({StructuredOutputKind::JsonObject, {}},
                                            {.reasoning_close = "</think>"});
        mixed->fill_masks(before, {});
        require((before[8] & 2U) && !(before[8] & 4U),
                "single token spanning reasoning and content escaped grammar");
        mixed->accept(std::vector<TokenId>{257, '}', 256});
        for (const char* bad :
             {R"({"type":"array","uniqueItems":true})",
              R"({"$ref":"#/$defs/a~1b","$defs":{"a/b":{"const":1},"a~1b":{"const":2}}})",
              R"({"oneOf":[{},{}]})", R"({"$ref":"https://example.org/schema"})",
              R"({"const":1,"type":"string"})",
              R"({"type":"integer","minimum":3,"maximum":2})", R"({"type":"number","minimum":"0"})",
              R"({"type":"number","minimum":0.0000001,"maximum":0.0000002})", R"({"minimum":0})",
              R"({"type":"number","minimum":1e30})"}) {
            bool failed = false;
            try {
                compiler.compile({StructuredOutputKind::JsonSchema, bad});
            } catch (const std::invalid_argument&) { failed = true; }
            require(failed, "unsupported constraint silently accepted");
        }
        // A regex, a choice and a GBNF grammar match the whole response, with or without the
        // reasoning envelope, and a malformed one fails before any vocabulary is involved.
        const auto with = [&](StructuredOutputKind kind, std::string grammar,
                              std::vector<std::string> choices = {}) {
            StructuredOutputOptions options{kind, {}};
            options.grammar = std::move(grammar);
            options.choices = std::move(choices);
            return options;
        };
        auto regex = compiler.compile(with(StructuredOutputKind::Regex, "[a-c]{2}-[0-9]+"));
        require(accepts_value(regex, "ab-12") && !accepts_value(regex, "ab-") &&
                    !accepts_value(regex, "xab-1") && !accepts_value(regex, "ab-1 "),
                "regex does not match the whole response");
        auto choice = compiler.compile(
            with(StructuredOutputKind::Choice, {}, {"yes", "no", "say \"maybe\"\n\\"}));
        require(accepts_value(choice, "yes") && accepts_value(choice, "no") &&
                    accepts_value(choice, "say \"maybe\"\n\\") && !accepts_value(choice, "ye") &&
                    !accepts_value(choice, "yesno") && !accepts_value(choice, "No"),
                "choice admits other than exactly one option");
        auto gbnf = compiler.compile(with(StructuredOutputKind::Grammar,
                                          "# a GBNF list\nroot ::= item (\",\" item)*\n"
                                          "item ::= \"-\"? [0-9]{1,3} | \"x\"\n"));
        require(accepts_value(gbnf, "1,x,-23") && !accepts_value(gbnf, "1,") &&
                    !accepts_value(gbnf, "y") && !accepts_value(gbnf, "1234"),
                "grammar does not match from its root rule");
        auto thought = compiler.compile(with(StructuredOutputKind::Choice, {}, {"red", "blue"}),
                                        {.reasoning_close = "</think>"});
        require(accepts_value(thought, "mull it over</think>\n\nblue") &&
                    !accepts_value(thought, "mull</think>green") && !accepts_value(thought, "blue"),
                "choice after reasoning lost the reasoning close or the options");
        // Behind a reasoning phase the schema's grammar is written out and read again: a letter of
        // Latin-1 before a hexadecimal digit stays that letter in names, constants and options.
        for (const char* close : {"", "</think>"}) {
            const std::string before_answer = *close ? std::string("hm") + close : std::string();
            auto accented                   = compiler.compile(
                {StructuredOutputKind::JsonSchema,
                 R"({"type":"object","properties":{"année":{"enum":["España","°C","Größe","жук"]}},
                    "required":["année"],"additionalProperties":false})"},
                {.reasoning_close = close});
            for (const char* value : {"España", "°C", "Größe", "жук"}) {
                require(accepts_value(accented, before_answer + "{\"année\":\"" + value + "\"}"),
                        "an accented option was refused");
            }
            require(!accepts_value(accented, before_answer + "{\"année\":\"Espa\xE0\xBC\x9A\"}") &&
                        !accepts_value(accented, before_answer + "{\"annee\":\"°C\"}"),
                    "an accented option became another text");
        }
        for (const auto& bad :
             {with(StructuredOutputKind::Regex, "[a-"), with(StructuredOutputKind::Regex, ""),
              with(StructuredOutputKind::Grammar, "root ::= missing"),
              with(StructuredOutputKind::Grammar, "start ::= \"a\""),
              with(StructuredOutputKind::Choice, {}, {}),
              with(StructuredOutputKind::Choice, {}, {"a", ""}),
              with(StructuredOutputKind::JsonObject, "[a-z]")}) {
            bool failed = false;
            try {
                validate_structured_output(bad);
            } catch (const std::invalid_argument&) { failed = true; }
            require(failed, "malformed regex, grammar or choice accepted");
        }
        // Inside a length-bounded string the masks come from the counted repetition's budget
        // (multi-scalar tokens, partial UTF-8 and escapes, closing tokens at the bounds). Every
        // mask must equal what the grammar's own token acceptance admits.
        {
            std::vector<std::string> wide(256);
            for (int i = 0; i < 256; ++i) { wide[i] = std::string(1, static_cast<char>(i)); }
            for (const char* token : {"ab",
                                      "abc",
                                      "abcd",
                                      "abcdef",
                                      "\\n",
                                      "\\u00",
                                      "\\u00e9",
                                      "\\ud83d",
                                      "\\ude00",
                                      "\xc3\xa9",
                                      "\xf0\x9f\x98\x80",
                                      "\xf0\x9f",
                                      "\x98\x80",
                                      "\"",
                                      "x\"",
                                      "ab\"",
                                      "\"}",
                                      "\",",
                                      "x\",\"",
                                      "\\\"",
                                      "1\"",
                                      "\"]",
                                      "a\xc3"}) {
                wide.emplace_back(token);
            }
            const int eos = static_cast<int>(wide.size());
            wide.emplace_back();
            StructuredCompiler wide_compiler(wide, {eos});
            const std::size_t wide_words = (wide.size() + 31) / 32;
            const std::vector<std::pair<const char*, std::vector<std::string>>> walks = {
                {R"({"anyOf":[{"type":"string","minLength":2,"maxLength":5},{"type":"integer"}]})",
                 {"\"ab\\u00e9xy\"", "\"\xc3\xa9\xf0\x9f\x98\x80x\""}},
                {R"({"type":"object","properties":{"s":{"type":"string","maxLength":4}},"required":["s"]})",
                 {"{\"s\":\"\\n\\\"ab\"}", "{\"s\":\"\\ud83d\\ude00abc\"}"}},
                {R"({"type":"array","items":{"type":"string","minLength":1,"maxLength":3},"maxItems":2})",
                 {"[\"a\\u00e9b\",\"\xc3\xa9\"]"}},
            };
            for (const auto& [schema, texts] : walks) {
                for (const auto& text : texts) {
                    auto grammar =
                        wide_compiler.compile({StructuredOutputKind::JsonSchema, schema});
                    for (std::size_t at = 0; at <= text.size(); ++at) {
                        std::vector<std::uint32_t> masks(wide_words);
                        grammar->fill_masks(masks, {});
                        for (int token = 0; token < static_cast<int>(wide.size()); ++token) {
                            auto trial       = grammar->fork();
                            bool admits      = true;
                            const TokenId id = token;
                            try {
                                trial->accept(std::span<const TokenId>(&id, 1));
                            } catch (const std::logic_error&) { admits = false; }
                            const bool masked = (masks[token / 32] >> (token % 32)) & 1U;
                            if (masked != admits) {
                                throw std::runtime_error(
                                    "bounded-string mask disagrees with acceptance at byte " +
                                    std::to_string(at) + " of " + text + " for token " +
                                    std::to_string(token));
                            }
                        }
                        if (at < text.size()) {
                            grammar->accept(
                                std::vector<TokenId>{static_cast<unsigned char>(text[at])});
                        }
                    }
                }
            }
        }
        std::cout << "OK structured grammar: masks, transaction, UTF-8, schema, EOS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
