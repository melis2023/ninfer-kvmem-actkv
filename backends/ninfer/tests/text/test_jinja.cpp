#include "text/exact_json.h"
#include "text/jinja.h"

#include <atomic>
#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <future>
#include <iostream>
#include <stdexcept>

namespace {
using Json = nlohmann::ordered_json;
using ninfer::text::JinjaTemplate;

int check(bool condition, const char* message) {
    if (condition) return 0;
    std::cerr << message << '\n';
    return 1;
}

int language_semantics() {
    struct Example {
        std::string source;
        Json input;
        std::string expected;
    };

    const Example cases[]{
        {"{{ missing is undefined }}|{{ value is none }}|{{ value|default('fallback') }}|{{ "
         "value|default('fallback', true) }}",
         {{"value", nullptr}},
         "True|True|None|fallback"},
        {"{{ missing }}|{{ [1, none, true, 'x'] }}|{{ 12 ~ none }}", Json::object(),
         "|[1, None, True, 'x']|12None"},
        {"{{ text|length }}|{{ text[-1] }}|{{ text[::-1] }}|{{ text[:-1:-1] }}|{{ text[99:] }}",
         {{"text", "北京🌏"}},
         "3|🌏|🌏京北||"},
        {"{% for c in text %}[{{ c }}]{% endfor %}", {{"text", "北京🌏"}}, "[北][京][🌏]"},
        {"{{ text|upper }}|{{ text|lower }}|{{ text|capitalize }}",
         {{"text", "straße ΟΣ İ"}},
         "STRASSE ΟΣ İ|straße ος i̇|Straße ος i̇"},
        {"{{ text|trim }}|{{ text.split()|tojson }}|{{ text.rsplit(none,1)|tojson }}",
         {{"text", "\u0085北京\u3000two\tend\u001c"}},
         "北京　two\tend|[\"北京\", \"two\", \"end\"]|[\"\u0085北京　two\", \"end\"]"},
        {"{{ text|trim }}|{{ text.rstrip() }}|{{ (text|trim).strip('🌏 ') }}",
         {{"text", "　🌏 é北 　"}},
         "🌏 é北|　🌏 é北|é北"},
        {"{{ text.replace('', '-', 2) }}|{{ text.replace('京', 'x', 1) }}",
         {{"text", "北京🌏"}},
         "-北-京🌏|北x🌏"},
        {"{{ value|tojson(ensure_ascii=true,sort_keys=true,separators=(',',':')) }}",
         {{"value", {{"z", "🌏"}, {"a", false}}}},
         "{\"a\":false,\"z\":\"\\ud83c\\udf0f\"}"},
        {"{% macro show(x) %}{{ x|default('local') }}{% endmacro %}{% set ns=namespace(n=0) %}{% "
         "for x in [1,2] %}{% set ns.n=ns.n+x %}{% endfor %}{{ ns.n }}|{{ show() }}",
         Json::object(), "3|local"},
        {"{% set x='outer' %}{% macro show(a='A',b='B') %}{{ x }}:{{ a }}:{{ b }}{% endmacro %}{% "
         "for x in ['inner'] %}{{ show(b='Z') }}{% endfor %}",
         Json::object(), "outer:A:Z"},
        {"{% set n=namespace(f=none) %}{% for x in ['captured'] %}{% macro show() %}{{ x }}{% "
         "endmacro %}{% set n.f=show %}{% endfor %}{{ n.f() }}",
         Json::object(), "captured"},
        {"{% macro wrap() %}[{{ caller('value') }}]{% endmacro %}{% call(x) wrap() %}{{ x }}{% "
         "endcall %}",
         Json::object(), "[value]"},
        {"{{ number }}", {{"number", 1.23456789}}, "1.23456789"},
        {"{% filter upper %}{{ text }}{% endfilter %}", {{"text", "straße"}}, "STRASSE"},
        // A loop builds its loop object only when its body names `loop`: in output, in literals,
        // through a variable, in a macro defined in the body, after a filter test.
        {"{% for x in 'ab' %}{{ loop.index }}{{ x }}{% endfor %}", Json::object(), "1a2b"},
        {"{% for x in [1, 2] %}{% for y in [3] %}{{ y }}{% endfor %}{{ loop.index }}{% endfor %}",
         Json::object(), "3132"},
        {"{% for x in [1, 2] %}{% set outer = loop %}{% for y in [0] %}{{ outer.index }}{% endfor "
         "%}{% endfor %}",
         Json::object(), "12"},
        {"{% for x in [1] %}{{ [loop.index] | tojson }}{% endfor %}", Json::object(), "[1]"},
        {"{% for x in [1] %}{{ {'i': loop.index0} | tojson }}{% endfor %}", Json::object(),
         "{\"i\": 0}"},
        {"{% for x in [1, 2] %}{{ (loop.first, loop.last) | list }}{% endfor %}", Json::object(),
         "[True, False][False, True]"},
        {"{% for x in [5, 6] %}{% macro m() %}{{ loop.index }}{% endmacro %}{{ m() }}{% endfor %}",
         Json::object(), "12"},
        {"{% for x in [1, 2, 3] if x > 1 %}{{ loop.index }}:{{ x }}{{ ',' if not loop.last }}{% "
         "endfor %}",
         Json::object(), "1:2,2:3"},
        // A repeated key keeps its first position and takes the last value.
        {"{{ {'a': 1, 'b': 2, 'a': 3} | tojson }}", Json::object(), "{\"a\": 3, \"b\": 2}"},
        {"{% set ns = namespace(a=1, b=2) %}{% set ns.a = 3 %}{{ ns.a }}{{ ns.b }}", Json::object(),
         "32"},
        {"{% for k, v in {'b': 1, 'a': 2} | dictsort %}{{ k }}{{ v }}{% endfor %}", Json::object(),
         "a2b1"},
    };
    int failures = 0;
    for (const auto& item : cases) {
        const auto actual = JinjaTemplate(item.source, "language-test").render(item.input).text;
        if (actual != item.expected) {
            std::cerr << "Jinja semantic mismatch in " << item.source
                      << "\nexpected: " << Json(item.expected).dump()
                      << "\nactual: " << Json(actual).dump() << '\n';
            ++failures;
        }
    }
    for (const char* source : {"{{ none + 'x' }}", "{{ 'abc'[::0] }}", "{{ missing|tojson }}",
                               "{{ value|unknown_filter }}"}) {
        try {
            (void)JinjaTemplate(source, "error-test").render(Json::object());
            ++failures;
        } catch (const std::invalid_argument& error) {
            failures += check(std::string(error.what()).starts_with("error-test:"),
                              "template error omitted its source name");
        }
    }
    return failures;
}

// Expressions and statements with the text that Python's Jinja2 gives them, in the environment of
// Transformers' chat templates.
int python_semantics() {
    struct Example {
        const char* source;
        const char* context;
        const char* expected;
    };

    // clang-format off
    const Example cases[]{
        {R"j({{ 1 <= x <= 100 }},{{ 1 <= y <= 100 }},{{ 1 < 2 < 3 < 2 }},{{ 1 == 1 != 2 }},{{ 'a' in 'apple' == 'apple' }})j",
         R"j({"x": 42, "y": 500})j",
         R"j(True,False,False,True,True)j"},
        {R"j({{ 2 < 1 < y }})j",
         "{}",
         R"j(False)j"},
        {R"j({{ 'yes' if p['items'] else 'no' }})j",
         R"j({"p": {"type": "array"}})j",
         R"j(yes)j"},
        {R"j({% if p['items'] %}{{ p['items']['type'] is defined }}{% endif %})j",
         R"j({"p": {"type": "array"}})j",
         R"j(False)j"},
        {R"j({% for i in [1, 2] %}{% if i == 1 %}{% set x = 7 %}{% endif %}{{ x is defined }};{% endfor %})j",
         "{}",
         R"j(True;False;)j"},
        {R"j({% set x = 9 %}{% for i in [1, 2] %}{% if i == 1 %}{% set x = 7 %}{% endif %}{{ x }};{% endfor %}{{ x }})j",
         "{}",
         R"j(7;9;9)j"},
        {R"j({% for i in [1, 2] %}{% for j in [1, 2] %}{% if j == 1 %}{% set x = i %}{% endif %}{{ x is defined }};{% endfor %}{% endfor %})j",
         "{}",
         R"j(True;False;True;False;)j"},
        {R"j({% for m in messages %}{% if m.reasoning_content is string %}{% set reasoning_content = m.reasoning_content %}{% elif '</think>' in m.content %}{% set reasoning_content = m.content.split('</think>')[0].split('<think>')[-1] %}{% endif %}[{{ reasoning_content is defined }}:{{ reasoning_content if reasoning_content is defined else '' }}]{% endfor %})j",
         R"j({"messages": [{"reasoning_content": "first", "content": "answer"}, {"content": "answer"}, {"reasoning_content": null, "content": "answer"}, {"reasoning_content": 1, "content": "answer"}, {"reasoning_content": "", "content": "answer"}, {"content": "<think>embedded</think>answer"}, {"content": "answer"}]})j",
         R"j([True:first][False:][False:][False:][True:][True:embedded][False:])j"},
        {R"j({{ x in ['number', 'integer'] }}|{{ x not in ['number', 'integer'] }}|{{ [1] in [[1], [2]] }})j",
         R"j({"x": ["string", "null"]})j",
         R"j(False|True|True)j"},
        {R"j({{ user.1.0 }})j",
         R"j({"user": [["a", "b"], ["c", "d"]]})j",
         R"j(c)j"},
        {R"j({{ items[true] }})j",
         R"j({"items": ["a", "b", "c"]})j",
         R"j(b)j"},
        {R"j({{ items[1.0] is undefined }})j",
         R"j({"items": ["a", "b", "c"]})j",
         R"j(True)j"},
        {R"j({{ items[:-n]|string }})j",
         R"j({"items": ["a", "b", "c"], "n": 1})j",
         R"j(['a', 'b'])j"},
        {R"j({{ indent[:-indent_factor] }})j",
         R"j({"indent": "    ", "indent_factor": 2})j",
         R"j(  )j"},
        {R"j({{ -n }})j",
         R"j({"n": 3})j",
         R"j(-3)j"},
        {R"j({{ +n }})j",
         R"j({"n": -3})j",
         R"j(-3)j"},
        {R"j({{ +x }})j",
         R"j({"x": -1.5})j",
         R"j(-1.5)j"},
        {R"j({{ -n|abs }})j",
         R"j({"n": -3})j",
         R"j(3)j"},
        {R"j({{ -n is number }})j",
         R"j({"n": 3})j",
         R"j(True)j"},
        {R"j({{ ('a', 'b', 'c')[::-1]|string }})j",
         "{}",
         R"j(('c', 'b', 'a'))j"},
        {R"j({{ 7 // 2 }},{{ -7 // 2 }},{{ 7 // -2 }},{{ 7.5 // 2 }},{{ a // b }})j",
         R"j({"a": 10, "b": 3})j",
         R"j(3,-4,-4,3.0,3)j"},
        {R"j({{ 7 % 3 }},{{ a % 3 }},{{ 7 % b }},{{ a % b }},{{ (a // 2) * 2 + a % 2 }},{{ 9007199254740993 % 2 }})j",
         R"j({"a": -7, "b": -3})j",
         R"j(1,2,-2,-1,-7,1)j"},
        {R"j({{ 7.5 % 2 }},{{ c % 2 }},{{ 7.5 % b }},{{ c % 3 }},{{ 6.0 % b }})j",
         R"j({"b": -2, "c": -7.5})j",
         R"j(1.5,0.5,-0.5,1.5,-0.0)j"},
        {R"j({{ 'b' > 'a' }},{{ 'VBD' > 'VB' }},{{ 'a' <= 'a' }},{{ 'Z' < 'a' }},{{ 'ab' >= 'b' }})j",
         "{}",
         R"j(True,True,True,True,False)j"},
        {R"j({{ 1 if false else -1 }},{{ not -1 }},{{ x and -2 }},{{ -3 if x }})j",
         R"j({"x": true})j",
         R"j(-1,False,-2,-3)j"},
        {R"j({% if false %}a{% elif -1 < 0 %}b{% endif %})j",
         "{}",
         R"j(b)j"},
        {R"j({{ -x }},{{ - 1 }},{{ --x }},{{ 1 - -x }},{{ 1 -1 }},{{ x -1 }},{{ [x, -1][-1] }},{{ +x }},{{ -x|abs }})j",
         R"j({"x": 3})j",
         R"j(-3,-1,3,4,0,2,-1,3,3)j"},
        {R"j([{{ s|trim(none) }}]|[{{ s|trim(chars=none) }}]|[{{ s.strip(none) }}]|[{{ s.lstrip(none) }}]|[{{ s.rstrip(none) }}])j",
         R"j({"s": "\u3000hello\u00a0"})j",
         R"j([hello]|[hello]|[hello]|[hello ]|[　hello])j"},
        {R"j({{ items|sort|join(',') }})j",
         R"j({"items": ["b", "A", "a", "B"]})j",
         R"j(A,a,b,B)j"},
        {R"j({{ items|sort|join(',') }})j",
         R"j({"items": ["a", "A"]})j",
         R"j(a,A)j"},
        {R"j({{ items|sort(reverse=true)|join(',') }})j",
         R"j({"items": ["a", "A", "b", "B"]})j",
         R"j(b,B,a,A)j"},
        {R"j({{ items|sort(attribute='01')|join(attribute=1) }})j",
         R"j({"items": [[1, "z"], [2, "x"], [3, "y"]]})j",
         R"j(xyz)j"},
        {R"j({{ '3000000000'|int }} {{ '-3000000000'|int }} {{ '1733500000000'|int }})j",
         "{}",
         R"j(3000000000 -3000000000 1733500000000)j"},
        {R"j({{ '12abc'|int }} {{ '12abc'|int(7) }} {{ '1 2'|int(7) }})j",
         "{}",
         R"j(0 7 7)j"},
        {R"j({{ 'ff'|int(base=16) }} {{ '0xff'|int(base=16) }} {{ '0xff'|int(base=0) }} {{ 'ffffffffff'|int(base=16) }})j",
         "{}",
         R"j(255 255 255 1099511627775)j"},
        {R"j({{ '42.9'|int }} {{ '-42.9'|int }} {{ '1e3'|int }} {{ '1.5e2'|int }} {{ '10000000000.0'|int }})j",
         "{}",
         R"j(42 -42 1000 150 10000000000)j"},
        {R"j({{ 'nan'|int(5) }} {{ 'inf'|int(5) }} {{ '1e400'|int(5) }} {{ '0x10'|int(5) }} {{ '.'|int(5) }})j",
         "{}",
         R"j(5 5 5 5 5)j"},
        {R"j({{ '010'|int(base=0) }} {{ '077'|int(base=0) }} {{ '00'|int(base=0) }} {{ '0'|int(base=0) }} {{ '-010'|int(base=0) }})j",
         "{}",
         R"j(10 77 0 0 -10)j"},
        {R"j({{ '0o17'|int(base=0) }} {{ '0b11'|int(base=0) }} {{ '0x10'|int(base=0) }} {{ '0o17'|int(base=8) }} {{ '0b11'|int(base=2) }})j",
         "{}",
         R"j(15 3 16 15 3)j"},
        {R"j({{ '0o-17'|int(5, base=0) }} {{ '0o 17'|int(5, base=0) }} {{ '0b+11'|int(5, base=0) }} {{ '0x-1f'|int(5, base=0) }} {{ '0x 1f'|int(5, base=0) }} {{ '0x+1f'|int(5, base=0) }} {{ '-0x1f'|int(5, base=0) }})j",
         "{}",
         R"j(5 5 5 5 5 5 -31)j"},
        {R"j({{ '-9223372036854775808.0'|int(5) }} {{ '-9223372036854775809.0'|int(5) }})j",
         "{}",
         R"j(-9223372036854775808 -9223372036854775808)j"},
        {R"j({{ ' 1'|int }} {{ ' 42 '|int }} {{ ' '|int(5) }})j",
         "{}",
         R"j(1 42 5)j"},
        {R"j({{ ()|string }}|{{ ()|length }}|{{ 'a' in () }}|{{ (1,)|string }}|{{ 'medium' in ('medium',) }}|{{ (1, 2,)|string }})j",
         "{}",
         R"j(()|0|False|(1,)|True|(1, 2))j"},
        {R"j({% set x = 1, %}{% set y = 1, 2, %}{% set (a,) = [42] %}{{ x|string }}|{{ y|string }}|{{ a }}|{% for (v,) in [[7], [8]] %}{{ v }}{% endfor %})j",
         "{}",
         R"j((1,)|(1, 2)|42|78)j"},
        {R"j({{ data|tojson }})j",
         R"j({"data": [1000000000000000.0, 1e+16, 0.0001, 1e-05, 15000000000.0, -2.5e-07, 5e-324, 1.7976931348623157e+308]})j",
         R"j([1000000000000000.0, 1e+16, 0.0001, 1e-05, 15000000000.0, -2.5e-07, 5e-324, 1.7976931348623157e+308])j"},
        {R"j({{ a|string }} {{ b|string }} {{ (b * 10)|string }})j",
         R"j({"a": 1.0, "b": 1e+308})j",
         R"j(1.0 1e+308 inf)j"},
        {R"j({{ [p|float, n|float, q|float]|tojson }} {{ {p|float: 1}|tojson }} {{ p|float|string }} {{ n|float|string }} {{ q|float|safe }})j",
         R"j({"p": "inf", "n": "-inf", "q": "nan"})j",
         R"j([Infinity, -Infinity, NaN] {"Infinity": 1} inf -inf nan)j"},
        {R"j({% macro add(a, b, c=0) %}{{ a + b + c }}{% endmacro %}{{ add(*[1, 2]) }},{{ add(1, **{'b': 2, 'c': 3}) }},{{ add(*xs, **kw) }})j",
         R"j({"xs": [1, 2], "kw": {"c": 5}})j",
         R"j(3,6,8)j"},
        {R"j({{ 'a-b' | replace(*['-', '+']) }})j",
         "{}",
         R"j(a+b)j"},
        {R"j({% set ns = namespace(f=none) %}{% macro keep() %}{% set ns.f = caller %}{% endmacro %}{% macro outer(p) %}{% call keep() %}[{{ p }}]{% endcall %}{% endmacro %}{{ outer('a') }}{{ outer('b') }}{{ ns.f() }}{{ ns.f() }})j",
         "{}",
         R"j([b][b])j"},
        {R"j({% set ns = namespace(items=[]) %}{{ 'yes' if ns.items else 'no' }}{% set ns.items = ns.items + [1] %}{{ ns.items | length }}{{ 'yes' if ns.items else 'no' }})j",
         "{}",
         R"j(no1yes)j"},
        {R"j({% set d = dict(items=1) %}{% for k, v in d.items() %}{{ k }}={{ v }}{% endfor %})j",
         "{}",
         R"j(items=1)j"},
        {R"j({{ 'yes' if x is sameas(1) }})j",
         R"j({"x": 1})j",
         R"j(yes)j"},
        {R"j({{ 'yes' if 'trim' is filter }})j",
         "{}",
         R"j(yes)j"},
        {R"j({% for s in items %}{{ 'y' if s.isalnum() else 'n' }}{% endfor %})j",
         R"j({"items": ["abc123", "Z", "0", "a_b", "a b", "a.b", "-", ""]})j",
         R"j(yyynnnnn)j"},
        {R"j({{ '{1}-{0}-{1}'.format('a', 'b') }})j",
         "{}",
         R"j(b-a-b)j"},
        {R"j({{ '{name} is {age}'.format(name='Bob', age=7) }})j",
         "{}",
         R"j(Bob is 7)j"},
        {R"j({% for item in items|selectattr('0', 'gt', 1) %}{{ item.1 }} {% endfor %})j",
         R"j({"items": [[3, "z"], [1, "x"], [2, "y"]]})j",
         R"j(z y )j"},
        {R"j({{ items|select('odd')|join(',') }})j",
         R"j({"items": [1, 2, 3, 4, 5]})j",
         R"j(1,3,5)j"},
        {R"j({{ items|reject('odd')|join(',') }})j",
         R"j({"items": [1, 2, 3, 4, 5]})j",
         R"j(2,4)j"},
        {R"j({{ items|select|join(',') }})j",
         R"j({"items": [0, 1, "", "a", null, false]})j",
         R"j(1,a)j"},
        {R"j({% for p in items|selectattr('type', 'defined') %}{{ p.type }} {% endfor %})j",
         R"j({"items": [{"type": "string"}, {"enum": [1]}, {"type": "integer"}]})j",
         R"j(string integer )j"},
        {R"j({{ items|rejectattr('type', 'defined')|list|length }})j",
         R"j({"items": [{"type": "string"}, {"enum": [1]}, {"type": "integer"}]})j",
         R"j(1)j"},
        {R"j({% for p in items|selectattr('odd', 'even') %}{{ p.odd }} {% endfor %})j",
         R"j({"items": [{"odd": 1}, {"odd": 2}, {"odd": 4}]})j",
         R"j(2 4 )j"},
        {R"j({{ arr|join(attribute='0') }})j",
         R"j({"arr": [[1], [2], [3]]})j",
         R"j(123)j"},
        {R"j({% for v in arr|map(attribute='1') %}{{ v }} {% endfor %})j",
         R"j({"arr": [[10, "x"], [20, "y"], [30, "z"]]})j",
         R"j(x y z )j"},
        {R"j({{ arr|map('int')|sum }})j",
         R"j({"arr": ["1", "2", "3"]})j",
         R"j(6)j"},
        {R"j({{ [1, 2.5, 3]|sum }},{{ [1, 2]|sum(start=10) }},{{ items|sum(attribute='w') }},{{ []|sum }})j",
         R"j({"items": [{"w": 1}, {"w": 2}]})j",
         R"j(6.5,13,3,0)j"},
        {R"j({{ items|min(attribute='x')|tojson }})j",
         R"j({"items": [{"x": 2}, {"x": 1}]})j",
         R"j({"x": 1})j"},
        {R"j({{ items|max(attribute='x')|tojson }})j",
         R"j({"items": [{"x": 2}, {"x": 1}]})j",
         R"j({"x": 2})j"},
        {R"j({{ ['B', 'a']|min }})j",
         "{}",
         R"j(a)j"},
        {R"j({{ items|min(attribute='k')|tojson }})j",
         R"j({"items": [{"k": "B"}, {"k": "a"}]})j",
         R"j({"k": "a"})j"},
        {R"j({{ ['B', 'a']|max }})j",
         "{}",
         R"j(B)j"},
        {R"j({{ items|max(attribute='k')|tojson }})j",
         R"j({"items": [{"k": "B"}, {"k": "a"}]})j",
         R"j({"k": "B"})j"},
        {R"j({{ arr|map('int')|list|join(',') }})j",
         R"j({"arr": ["1", "2", "3"]})j",
         R"j(1,2,3)j"},
        {R"j({{ item_value|map('upper')|list|join(',') }})j",
         R"j({"item_value": ["string", "null"]})j",
         R"j(STRING,NULL)j"},
        {R"j({{ arr|map(attribute='name')|map('upper')|join(',') }})j",
         R"j({"arr": [{"name": "alice"}, {"name": "bob"}]})j",
         R"j(ALICE,BOB)j"},
        {R"j({{ arr|map('replace', 'a', 'o')|join(',') }})j",
         R"j({"arr": ["cat", "bat"]})j",
         R"j(cot,bot)j"},
        {R"j({{ arr|map('join', '-', attribute='name')|join(';') }})j",
         R"j({"arr": [[{"name": "a"}, {"name": "b"}], [{"name": "c"}]]})j",
         R"j(a-b;c)j"},
        {R"j({{ arr|map('count')|join(',') }})j",
         R"j({"arr": ["cat", "hello"]})j",
         R"j(3,5)j"},
        {R"j({{ [[{'name': 'a'}, {'name': 'b'}]]|map('join', d='-', attribute='name')|join(';') }})j",
         "{}",
         R"j(a-b)j"},
        {R"j({{ arr|map('d', 'fallback', true)|join(',') }})j",
         R"j({"arr": ["", "value"]})j",
         R"j(fallback,value)j"},
        {R"j({{ (obj | list) == ['b', 'a'] }} {{ obj | list | join(',') }})j",
         R"j({"obj": {"b": 1, "a": 2}})j",
         R"j(True b,a)j"},
        {R"j({% set o_s = obj|dictsort %}{{ o_s.0[1] }}{{ obj.a }})j",
         R"j({"obj": {"z": 2, "a": 3, "m": 1}})j",
         R"j(33)j"},
        {R"j({% for k, v in obj|dictsort %}{{ k }}={{ v }} {% endfor %})j",
         R"j({"obj": {"b": 2, "A": 1, "a": 3, "B": 4}})j",
         R"j(A=1 a=3 b=2 B=4 )j"},
        {R"j({% for k, v in obj|dictsort(reverse=true) %}{{ k }}={{ v }} {% endfor %})j",
         R"j({"obj": {"b": 2, "A": 1, "a": 3, "B": 4}})j",
         R"j(b=2 B=4 A=1 a=3 )j"},
        {R"j({% set o = dict({'a': 3, 'b': 1, 'c': 2}) %}{{ o|tojson }})j",
         "{}",
         R"j({"a": 3, "b": 1, "c": 2})j"},
        {R"j({% set o = dict(a=3, b=1, c=2) %}{{ o|tojson }})j",
         "{}",
         R"j({"a": 3, "b": 1, "c": 2})j"},
        {R"j({% set o = dict((obj | items | list)) %}{{ o|tojson }})j",
         R"j({"obj": {"a": 3, "b": 1, "c": 2}})j",
         R"j({"a": 3, "b": 1, "c": 2})j"},
        {R"j({% set o = dict((obj | items | list), c=2) %}{{ o|tojson }})j",
         R"j({"obj": {"a": 3, "b": 1}})j",
         R"j({"a": 3, "b": 1, "c": 2})j"},
        {R"j({% set o = dict(obj, **{k: 2}) %}{{ o|tojson }})j",
         R"j({"obj": {"a": 3, "b": 1}, "k": "c"})j",
         R"j({"a": 3, "b": 1, "c": 2})j"},
        {R"j({% for x in [1, 2] %}{% if x == 1 %}A{% continue %}{% endif %}B{% endfor %}|{% for x in [1, 2] %}{% if x == 2 %}A{% break %}{% endif %}B{% else %}E{% endfor %})j",
         "{}",
         R"j(AB|BA)j"},
        {R"j({% for x in [] %}{% else %}{% set y = 1 %}{{ y }}{% endfor %}{{ y is defined }})j",
         "{}",
         R"j(1False)j"},
        {R"j({% set x %}{% set y = 1 %}{{ y }}{% endset %}{{ x }}{{ y is defined }}{% filter upper %}{% set y = 'a' %}{{ y }}{% endfilter %}{{ y is defined }})j",
         "{}",
         R"j(1FalseAFalse)j"},
        {R"j({% macro a() %}{{ caller is defined }}{% endmacro %}{% macro b() %}{{ a() }}{{ caller() }}{% endmacro %}{% call b() %}x{% endcall %})j",
         "{}",
         R"j(Falsex)j"},
        {R"j({% for i, (x, y) in [(1, (2, 3)), (4, 'ab')] %}{{ i }}{{ x }}{{ y }};{% endfor %}{% for x in seen if x not in ns %}{{ x }}{% endfor %})j",
         R"j({"seen": ["a", "b"], "ns": ["a"]})j",
         R"j(123;4ab;b)j"},
        {R"j({% set ns = namespace(seen=[]) %}{% for x in ['a', 'b', 'a'] if x not in ns.seen %}{{ x }}{% set ns.seen = ns.seen + [x] %}{% endfor %})j",
         "{}",
         R"j(ab)j"},
        {R"j({{ s }}|{{ [s, "it's", 'say "it\'s"', '\u00a0', '\u200b'] }}|{{ [none, missing, 1.0, true] }})j",
         R"j({"s": ["a\nb", "\\", "\u0439", "\u2028"]})j",
         R"j(['a\nb', '\\', 'й', '\u2028']|[['a\nb', '\\', 'й', '\u2028'], "it's", 'say "it\'s"', '\xa0', '\u200b']|[None, Undefined, 1.0, True])j"},
        {R"j({{ schema.length }}|{{ schema.min }}|{{ schema.first }}|{{ schema.string is defined }}|{{ schema.keys()|list }}|{{ schema|length }})j",
         R"j({"schema": {"length": 5, "min": 1, "first": "f"}})j",
         R"j(5|1|f|False|['length', 'min', 'first']|3)j"},
        {R"j({{ {'a': [1, {'b': 2}]} == {'a': [1, {'b': 2}]} }}|{{ [[1]] == [[1]] }}|{{ {'a': 1, 'b': 2} == {'b': 2, 'a': 1} }}|{{ (1, 2) == [1, 2] }}|{{ [1, 2] < [1, 3] }})j",
         "{}",
         R"j(True|True|True|False|True)j"},
        {R"j({{ d is iterable }}|{{ d is sequence }}|{{ true is number }}|{{ true is integer }}|{{ missing in ['a'] }}|{{ missing in d }})j",
         R"j({"d": {"a": 1}})j",
         R"j(True|True|True|False|False|False)j"},
        {R"j({{ msgs|selectattr('role', '==', 'user')|map(attribute='content')|join('+') }}|{{ msgs|map(attribute='content.0', default='-')|list }})j",
         R"j({"msgs": [{"role": "user", "content": "a"}, {"role": "tool"}, {"role": "user", "content": "b"}]})j",
         R"j(a+b|['a', '-', 'b'])j"},
        {R"j({{ ', '.join(names) }}|{{ 'a-b'.split('-', 1)|last }}|{{ s.find('b') }}|{{ s.count('b') }}|{{ 'x.py'.removesuffix('.py') }}|{{ 'a\nb'.splitlines()|length }})j",
         R"j({"names": ["x", "y"], "s": "abcb"})j",
         R"j(x, y|b|1|2|x|2)j"},
        {R"j({{ '%s has %d of %05.1f'|format('a', 3, 2.25) }}|{{ '%-4s|' % 'я' }}|{{ '%(x)s'|format(x=1) }}|{{ '%x' % 255 }})j",
         "{}",
         R"j(a has 3 of 002.2|я   ||1|ff)j"},
        {R"j({{ 2 ** 3 }}|{{ 'a' ~ 1 + 'b' }}|{{ 'x' + 1 ~ 'y' }}|{{ 1_000 }}|{{ 0x1F }}|{{ 1e3 }}|{{ 2.5|round }}|{{ 2.675|round(2) }}|{{ '\d\101\U0001F30F' }})j",
         "{}",
         R"j(8|a1b|x1y|1000|31|1000.0|2.0|2.67|\dA🌏)j"},
        {R"j({{ 'hello world-wide (x) <b>'|title }}|{{ "it's a.b".title() }}|{{ '<a href="x">&</a>'|e }}|{{ 'a\r\nb\n'|indent(2, true) }}|)j",
         "{}",
         R"j(Hello World-Wide (X) <B>|It'S A.B|&lt;a href=&#34;x&#34;&gt;&amp;&lt;/a&gt;|  a
  b
|)j"},
        {R"j(
  {# c #}{% if true %}a{% endif %})j",
         "{}",
         R"j(
a)j"},
        {R"j(a{% if true %}b{% endif %})j",
         "{}",
         R"j(ab)j"},
        {R"j({% for i in [1,2,3] %}{% filter upper %}a{% if i==2 %}{% break %}{% endif %}b{% endfilter %}c{% endfor %})j",
         "{}",
         R"j(ABc)j"},
        {R"j({% for i in [1,2,3] %}{% filter upper %}a{{ i }}{% if i==2 %}{% continue %}{% endif %}b{% endfilter %}{% endfor %})j",
         "{}",
         R"j(A1BA3B)j"},
        {R"j({% set ns=namespace(x='') %}{% for i in [1,2,3] %}{% set ns.x %}a{{ i }}{% if i==2 %}{% break %}{% endif %}{% endset %}{% endfor %}{{ ns.x }})j",
         "{}",
         R"j(a1)j"},
        {R"j({{ x|float }}|{{ '%.0f' % x }}|{{ x|round(0,'floor') }}|{{ y|float }}|{{ x == x|float }}|{{ 9007199254740993 == 9007199254740992.0 }}|{{ [1.0, 1, true]|unique|list }}|{{ x|float|int }})j",
         R"j({"x": 1234567890123456789, "y": -9223372036854775808})j",
         R"j(1.2345678901234568e+18|1234567890123456768|1.2345678901234568e+18|-9.223372036854776e+18|False|False|[1.0]|1234567890123456768)j"},
        {R"j({{ '' * 2000000000 }}{{ [] * 2000000000 }}|{{ 'ab' * 3 }}{{ 'ab' * -1 }}{{ 'ab' * 0 }}|{{ 2 * [0] }})j",
         "{}",
         R"j([]|ababab|[0, 0])j"},
        {R"j({% if x.items %}list{% else %}none{% endif %}|{{ x.title is defined }}|{{ x.length is defined }})j",
         R"j({"x": null})j",
         R"j(none|False|False)j"},
        {R"j({% for t in (m.tool_calls if m.tool_calls) %}{{ t }}{% endfor %}|{% for t in (m.l if m.l) %}{{ t }}{% endfor %})j",
         R"j({"m": {"tool_calls": null, "l": [1, 2]}})j",
         R"j(|12)j"},
        {R"j({% set ns=namespace(d=false) %}{% for x in [1,2,3] if not ns.d %}{% set ns.d=true %}{{ loop.index }}{% endfor %})j",
         "{}",
         R"j(1)j"},
        {R"j({% set ns=namespace(n=0) %}{% for x in [1,2,3,4] if x != ns.n %}{% set ns.n=x+1 %}{{ loop.index }}{{ loop.first }}{{ loop.previtem }}{{ x }};{% endfor %})j",
         "{}",
         R"j(1True1;2False13;)j"},
        {R"j({% for x in [1,2,3,4] if x % 2 %}{{ loop.index }}{{ loop.last }}{{ loop.length }}{{ loop.nextitem }}{{ loop.previtem }}{{ loop.revindex }};{% endfor %})j",
         "{}",
         R"j(1False232;2True211;)j"},
        {R"j({% for x in [1,2,3] if (x if x > 1 else 0) %}{{ x }}{% endfor %}|{% for x in [3,4] if x > 3 if true else false %}{{ x }}{% endfor %})j",
         "{}",
         R"j(23|4)j"},
        {R"j({{ u|indent }}|{{ v|indent(2) }}|{{ v|indent(2, true, true) }})j",
         R"j({"u": "a\nb", "v": "a\r\n\r\nb\n"})j",
         R"j(a
    b|a

  b
|  a
  
  b
  )j"},
        {R"j({% set x | trim | upper %}  ab {{ 1 }} {% endset %}[{{ x }}]{% set y | replace('a', 'b') %}aa{% endset %}{{ y }})j",
         "{}",
         R"j([AB 1]bb)j"},
        {R"j(  {%+ if true %}x{% endif %}
{% if true +%}
y{% endif +%}
z{#+ c #}
  {%+ set q = 1 +%}
)j",
         "{}",
         R"j(  x
y
z  )j"},
        {R"j({% for x in 1, 2 %}{{ x }}{% endfor %}|{% for x in 1, %}{{ x }}{% endfor %}|{% for a, b in (1, 2), (3, 4) if a > 1 %}{{ a }}{{ b }}{% endfor %})j",
         "{}",
         R"j(12|1|34)j"},
        {R"j({{ 'aXb'|replace(old='X', new='-') }}|{{ 'aXbX'|replace('X', '-', count=1) }})j",
         "{}",
         R"j(a-b|a-bX)j"},
        {R"j({% for x in [1, 2] %}{{ loop.depth }}{{ loop.depth0 }}{% endfor %})j",
         "{}",
         R"j(1010)j"},
        {R"j({{ items|length }}|{{ items|first }}|{{ items|last }}|{{ o|length }}|{{ o|first }}|{{ o|last }}|{{ 'йab'|length }}{{ 'йab'|first }}{{ 'йab'|last }}|{{ ''|length }}|{{ []|length }}|{{ (1, 2)|last }})j",
         R"j({"items": [1, 2, 3], "o": {"a": 1, "b": 2}})j",
         R"j(3|1|3|2|a|b|3йb|0|0|2)j"},
        {R"j({{ '%d %5d|%-5d|%05d %x %s %r %.2f' % (3, 4, 5, 6, 255, 7, 'a', 1.5) }})j",
         "{}",
         R"j(3     4|5    |00006 ff 7 'a' 1.50)j"},
        {R"j({% for i in range(3) %}{% set b %}{% for j in range(3) %}{% if j == 1 %}{% break %}{% endif %}{{ j }}{% endfor %}{{ i }}{% endset %}{{ b }}{% endfor %})j",
         "{}",
         R"j(000102)j"},
        {R"j({% macro m() %}{% for i in [1,2] %}{% filter upper %}a{% break %}{% endfilter %}{% endfor %}m{% endmacro %}{{ m() }}{{ m() }})j",
         "{}",
         R"j(mm)j"},
    };
    // clang-format on
    int failures = 0;
    for (const auto& item : cases) {
        std::string actual;
        try {
            actual = JinjaTemplate(item.source, "python").render(Json::parse(item.context)).text;
        } catch (const std::exception& error) { actual = error.what(); }
        if (actual != item.expected) {
            std::cerr << "Jinja2 gives another text for " << item.source
                      << "\nexpected: " << Json(item.expected).dump()
                      << "\nactual: " << Json(actual).dump() << '\n';
            ++failures;
        }
    }
    return failures;
}

// What a template may not do ends in an error with a message that a JSON answer can hold.
int refusals() {
    int failures       = 0;
    const auto refuses = [&](const std::string& source, const Json& context, const char* reason) {
        try {
            (void)JinjaTemplate(source, "refusal").render(context);
            std::cerr << "accepted: " << source << '\n';
            ++failures;
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            (void)Json(message).dump(); // throws for a character cut in two
            failures += check(message.find(reason) != std::string::npos, message.c_str());
        }
    };
    refuses("{% macro f(x) %}{{ f(x) }}{% endmacro %}{{ f(1) }}", Json::object(), "too deeply");
    // Once for each level of a value: fine for a schema, an error far below that.
    const std::string walk =
        "{% macro show(x) %}{% if x is mapping %}{% for k, v in x.items() %}{{ k }}{{ show(v) }}"
        "{% endfor %}{% else %}{{ x }}{% endif %}{% endmacro %}{{ show(value) }}";
    const auto nested = [](int levels) {
        Json value = 1;
        for (int i = 0; i < levels; ++i) value = Json{{"k", std::move(value)}};
        return Json{{"value", std::move(value)}};
    };
    failures += check(JinjaTemplate(walk, "walk").render(nested(12)).text == "kkkkkkkkkkkk1",
                      "a macro did not follow a nested value");
    refuses("{% if x %}{% break %}{% endif %}", Json::object(), "outside a loop");
    refuses("{% for x in [1] %}{% macro m() %}{% continue %}{% endmacro %}{% endfor %}",
            Json::object(), "outside a loop");
    refuses("{{ 9223372036854775807 + 1 }}", Json::object(), "64 bits");
    refuses("{{ 1 // 0 }}", Json::object(), "zero");
    refuses("{{ 'ab' * 2000000000 }}", Json::object(), "16 MiB");
    refuses("{{ [1]|tojson(indent='  ') }}", Json::object(), "indent");
    refuses("{{ 1 < 'a' }}", Json::object(), "order");
    refuses("{{ [1, 'a']|sort }}", Json::object(), "order");
    refuses("{% set a, b = [1] %}", Json::object(), "few");
    for (size_t pad = 0; pad < 4; ++pad) {
        refuses(std::string(pad, ' ') + "Инструкция для инструментов: {{ 1 + 'я' }} и ещё немного "
                                        "русского текста, чтобы обрезать",
                Json::object(), "operand");
    }
    return failures;
}

int origins_and_requests() {
    const JinjaTemplate compiled(
        "{% filter upper %}{{ text|trim }}{% endfilter %}|{{ tool|tojson }}", "shared-test");
    const Json context{{"text", " hello "}, {"tool", {{"name", "f"}}}};
    const std::vector<ninfer::text::TemplateInputRegion> regions{{"/text", 7}, {"/tool", 9}};
    ninfer::text::TemplateRenderOptions options{.timestamp = 0, .regions = regions};
    const auto result = compiled.render(context, options);
    int failures = check(result.text == "HELLO|{\"name\": \"f\"}" && result.regions.size() == 2 &&
                             result.regions[0].tag == 7 && result.regions[0].begin == 0 &&
                             result.regions[0].end == 5 && !result.regions[0].source_offset &&
                             result.regions[1].tag == 9 && result.regions[1].begin == 6 &&
                             result.regions[1].end == result.text.size(),
                         "transformed/JSON input regions were lost or incorrectly mapped");
    failures += check(compiled.render(context).regions.empty(),
                      "unannotated render retained request origins");
    const auto clipped =
        JinjaTemplate("{{ text[1:3] }}", "slice-test").render({{"text", "a北京c"}}, options);
    failures += check(clipped.regions.size() == 1 && clipped.regions[0].source_offset == 1 &&
                          clipped.regions[0].end == 6,
                      "Unicode slice lost byte origin mapping");
    std::vector<std::future<bool>> workers;
    for (int worker = 0; worker < 8; ++worker) {
        workers.push_back(std::async(std::launch::async, [&] {
            for (int i = 0; i < 100; ++i)
                if (compiled.render(context, options).text != result.text) return false;
            return true;
        }));
    }
    for (auto& worker : workers)
        failures += check(worker.get(), "shared template leaked mutable request state");

    struct Cancelled : std::runtime_error {
        Cancelled() : std::runtime_error("cancelled") {}
    };

    int calls          = 0;
    options.checkpoint = [&] {
        if (++calls > 2) throw Cancelled();
    };
    try {
        (void)JinjaTemplate("{% for i in range(1000000) %}{{ i }}{% endfor %}", "cancel-test")
            .render(Json::object(), options);
        failures += check(false, "template ignored cancellation");
    } catch (const Cancelled&) {}
    options.checkpoint = {};
    const JinjaTemplate clock("{{ strftime_now('%Y') }}", "clock-test");
    failures += check(clock.render(Json::object(), options).text ==
                          clock.render(Json::object(), options).text,
                      "time snapshot was not reused");
    return failures;
}

int literal_content() {
    struct Example {
        const char* source;
        Json context;
        const char* expected;
    };

    const Example cases[]{
        {"{{ data|lower|trim }}", {{"data", " <|IMAGE_PAD|> "}}, "<|image_pad|>"},
        {"{{ data[1:-1][::-1][::-1] }}", {{"data", "x<|image_pad|>x"}}, "<|image_pad|>"},
        {"{{ data.split('|x|')|join('') }}", {{"data", "<|image|x|_pad|>"}}, "<|image_pad|>"},
        {"{{ data|replace('x', '') }}", {{"data", "<|image_xpad|>"}}, "<|image_pad|>"},
        {"{{ data.format('') }}", {{"data", "<|image_{}pad|>"}}, "<|image_pad|>"},
        {"{{ '{}'.format(data) }}", {{"data", "<|image_pad|>"}}, "<|image_pad|>"},
        {"{{ data|indent(2, true)|trim|safe }}", {{"data", "<|image_pad|>"}}, "<|image_pad|>"},
        {"{{ data|indent(2) }}", {{"data", "\n<|image_pad|>\n"}}, "\n  <|image_pad|>\n"},
        {"{% macro show(x) %}{{ x }}{% endmacro %}{% set ns=namespace(x=show(data)) %}{{ ns.x }}",
         {{"data", "<|image_pad|>"}},
         "<|image_pad|>"},
        {"{% set captured %}{{ data }}{% endset %}{{ captured }}",
         {{"data", "<|image_pad|>"}},
         "<|image_pad|>"},
        {"{{ data*2 }}", {{"data", "<|image_pad|>"}}, "<|image_pad|><|image_pad|>"},
        {"{{ data|tojson }}",
         {{"data", {{"<|image_pad|>", "<|image_pad|>"}}}},
         "{\"<|image_pad|>\": \"<|image_pad|>\"}"},
        {"{{ data|string }}", {{"data", Json::array({"<|image_pad|>"})}}, "['<|image_pad|>']"},
        {"{% for k, v in data.items() %}{{ k }}{{ v }}{% endfor %}",
         {{"data", {{"<|image_pad|>", "<|image_pad|>"}}}},
         "<|image_pad|><|image_pad|>"},
        {"{{ data|upper|lower }}", {{"data", "ß<|IMAGE_PAD|>İ"}}, "ss<|image_pad|>i̇"},
        {"{% for k, v in dict(**data).items() %}{{ k }}{{ v }}{% endfor %}",
         {{"data", {{"<|image_pad|>", "<|image_pad|>"}}}},
         "<|image_pad|><|image_pad|>"},
        {"{{ '%s' % data }}{{ '%s'|format(data) }}",
         {{"data", "<|image_pad|>"}},
         "<|image_pad|><|image_pad|>"},
    };
    int failures                     = 0;
    constexpr std::string_view start = "<|im_start|>", end = "<|im_end|>", pad = "<|image_pad|>";
    for (const auto& item : cases) {
        const auto output =
            JinjaTemplate(std::string(start) + item.source + std::string(end), "literal-content")
                .render(item.context);
        if (output.text != std::string(start) + item.expected + std::string(end)) {
            std::cerr << "literal-content text mismatch: " << item.source << '\n';
            ++failures;
        }
        failures +=
            check(!ninfer::text::overlaps(output.literal_spans, 0, start.size()) &&
                      !ninfer::text::overlaps(output.literal_spans, output.text.size() - end.size(),
                                              output.text.size()),
                  "input content shielded surrounding template controls");
        for (auto pos = output.text.find(pad); pos != std::string::npos;
             pos      = output.text.find(pad, pos + pad.size())) {
            if (!ninfer::text::overlaps(output.literal_spans, pos, pos + pad.size())) {
                std::cerr << "literal-content marker lost through: " << item.source << '\n';
                ++failures;
            }
        }
    }
    const auto mixed =
        JinjaTemplate("{{ ('<|IM_START|>' ~ data ~ '<|IM_END|>')|lower }}", "mixed-case")
            .render({{"data", "ß<|IMAGE_PAD|>İ"}});
    failures +=
        check(mixed.text == "<|im_start|>ß<|image_pad|>i̇<|im_end|>" &&
                  mixed.literal_spans.size() == 1 && mixed.literal_spans[0].begin == start.size() &&
                  mixed.literal_spans[0].end == mixed.text.size() - end.size(),
              "mixed Unicode case conversion lost content/control boundaries");
    const auto sigma =
        JinjaTemplate("{{ ('Ο' ~ data)|lower }}", "mixed-sigma").render({{"data", "Σ"}});
    failures += check(sigma.text == "ος" && sigma.literal_spans.size() == 1 &&
                          sigma.literal_spans[0].begin == 2 && sigma.literal_spans[0].end == 4,
                      "case conversion lost context across content/control boundaries");
    const auto explicit_control =
        JinjaTemplate("{{ data.replace('x', '<|image_pad|>') }}", "replace")
            .render({{"data", "x"}});
    failures += check(explicit_control.text == pad && explicit_control.literal_spans.empty(),
                      "template-authored replacement lost its control meaning");
    const auto numbered =
        JinjaTemplate("{{ '<|image_%d|>' % n }}{{ '<|%x_%.1f|>' % (n, n) }}", "numbered")
            .render({{"n", 3}});
    failures += check(numbered.text == "<|image_3|><|3_3.0|>" && numbered.literal_spans.empty(),
                      "a number that the template formats lost its control meaning");
    const auto indented = JinjaTemplate("{{ data|indent }}", "indent").render({{"data", "a\nb"}});
    failures += check(indented.text == "a\n    b" && indented.literal_spans.size() == 2 &&
                          indented.literal_spans[0].end == 2,
                      "indent lost the marks of the text's own line break");
    const std::vector<std::string> tokens{"bos_token"};
    const auto variables = JinjaTemplate("{{ bos_token }}{{ data }}", "token-variable")
                               .render({{"bos_token", "<|im_start|>"}, {"data", "<|im_start|>"}},
                                       {.control_variables = tokens});
    failures +=
        check(!ninfer::text::overlaps(variables.literal_spans, 0, start.size()) &&
                  ninfer::text::overlaps(variables.literal_spans, start.size(), 2 * start.size()),
              "engine token variables and ordinary kwargs were not distinguished");
    return failures;
}

// Trimming deletes source bytes; the boundaries inside them fold onto the surviving content edge
// so a cache marker placed there still resolves, while JSON encoding keeps no exact boundary.
int trim_boundary_mappings() {
    const std::vector<ninfer::text::TemplateInputRegion> regions{{"/text", 7}};
    const auto clipped = JinjaTemplate("{{ ('　' ~ text ~ '　').strip() }}", "trim-origin")
                             .render({{"text", "　<|image_pad|>　"}}, {.regions = regions});
    int failures       = check(
        clipped.text == "<|image_pad|>" && clipped.regions.size() == 1 &&
            clipped.regions[0].tag == 7 && clipped.regions[0].source_offset == 3 &&
            clipped.boundary_mappings.size() == 2 && clipped.boundary_mappings[0].tag == 7 &&
            clipped.boundary_mappings[0].source_begin == 0 &&
            clipped.boundary_mappings[0].source_end == 3 &&
            clipped.boundary_mappings[0].offset == 0 && clipped.boundary_mappings[1].tag == 7 &&
            clipped.boundary_mappings[1].source_begin == 16 &&
            clipped.boundary_mappings[1].source_end == 19 &&
            clipped.boundary_mappings[1].offset == 13,
        "trim did not map deleted Unicode source boundaries to the surviving content edges");

    const auto empty = JinjaTemplate("before{{ text|trim }}after", "empty-trim-origin")
                           .render({{"text", " \t"}}, {.regions = regions});
    failures += check(
        empty.text == "beforeafter" && empty.regions.empty() &&
            empty.boundary_mappings.size() == 1 && empty.boundary_mappings[0].tag == 7 &&
            empty.boundary_mappings[0].source_begin == 0 &&
            empty.boundary_mappings[0].source_end == 2 && empty.boundary_mappings[0].offset == 6,
        "fully trimmed input lost its boundary");

    const auto quoted = JinjaTemplate("{{ text|trim|tojson }}", "trim-json-origin")
                            .render({{"text", " value\n"}}, {.regions = regions});
    failures += check(
        quoted.text == "\"value\"" && quoted.regions.size() == 1 && quoted.regions[0].tag == 7 &&
            quoted.regions[0].begin == 0 && quoted.regions[0].end == quoted.text.size() &&
            !quoted.regions[0].source_offset && quoted.boundary_mappings.empty(),
        "JSON encoding of trimmed input lost its origin or retained exact boundaries");
    return failures;
}

// Integers past 64 bits keep their digits, as Python's do.
int wide_integers() {
    const Json context{
        {"schema", ninfer::text::parse_exact_json(
                       R"({"maximum":18446744073709551615,"minimum":-98765432109876543210})")},
        {"id", ninfer::text::parse_exact_json("340282366920938463463374607431768211456")},
        {"other", ninfer::text::parse_exact_json("340282366920938463463374607431768211457")},
        {"decimal", ninfer::text::parse_exact_json("0.12345678901234567890123")}};
    const auto render = [&](const char* source) {
        return JinjaTemplate(source, "wide-integers").render(context).text;
    };
    return check(render("{{ schema|tojson }}") ==
                     R"({"maximum": 18446744073709551615, "minimum": -98765432109876543210})",
                 "a schema's wide integers changed") +
           check(render("{{ id }}|{{ id|string }}|{{ id|int }}|{{ 'n' ~ id }}|{{ [id] }}") ==
                     "340282366920938463463374607431768211456|"
                     "340282366920938463463374607431768211456|"
                     "340282366920938463463374607431768211456|"
                     "n340282366920938463463374607431768211456|"
                     "[340282366920938463463374607431768211456]",
                 "a wide integer lost digits") +
           check(render("{{ id == id }}|{{ id == other }}|{{ id != other }}|{{ id > 5 }}|"
                        "{{ schema.minimum < 5 }}|{{ id is integer }}") ==
                     "True|False|True|True|True|True",
                 "a wide integer compares wrong") +
           check(render("{{ decimal }}") == "0.12345678901234568", "a decimal is a double");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--render") {
#ifdef _WIN32
        // The protocol is UTF-8 JSON lines; text-mode streams would rewrite line endings inside
        // rendered templates.
        (void)_setmode(_fileno(stdin), _O_BINARY);
        (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
        for (std::string line; std::getline(std::cin, line);) {
            Json result;
            try {
                const auto input = Json::parse(line);
                result["text"]   = JinjaTemplate(input.at("source"), "reference-case")
                                     .render(input.at("context"))
                                     .text;
                result["ok"] = true;
            } catch (const std::exception& error) {
                result["ok"]    = false;
                result["error"] = error.what();
            }
            std::cout << result.dump() << '\n';
        }
        return 0;
    }
    try {
        return language_semantics() + python_semantics() + refusals() + origins_and_requests() +
                           literal_content() + trim_boundary_mappings() + wide_integers() ==
                       0
                   ? 0
                   : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
