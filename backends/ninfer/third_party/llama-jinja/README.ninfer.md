# NInfer Jinja source base

This maintained implementation originates from [llama.cpp](https://github.com/ggml-org/llama.cpp),
commit [`7609846557c50f9d984719a9e1e8c5f3d02f807b`](https://github.com/ggml-org/llama.cpp/commit/7609846557c50f9d984719a9e1e8c5f3d02f807b),
`common/jinja/`, under the MIT license; see [LICENSE](LICENSE).

NInfer maintains this fork for chat-template rendering and adopts upstream fixes selectively.
Python's Jinja2, set up as Transformers sets it up (`trim_blocks`, `lstrip_blocks`, loop controls,
`tojson` without escapes of non-ASCII text), is the reference: within the forms below a template
gives the same text here as there.

- Scopes: each iteration of a loop, its `{% else %}`, `{% set %}` and `{% filter %}` blocks, macros
  and call blocks have variables of their own.
- The order of operators, chained comparisons, `//`, `**`, signs, tuples, `*list` and `**dict`
  arguments, nested targets of a loop, and a test's one argument without parentheses.
- A loop's `if` sees what the iterations before it did, unless the body asks for those behind it
  (`loop.last`, `loop.length`, `loop.nextitem`).
- Integers of 64 bits with an error past them, floats, and `repr()` as Python writes them.
- Methods apart from filters: `schema.length` is the schema's own key.
- Python's string literals (`\xHH`, `\uHHHH`, octal, an unknown escape as it stands), and `{%+` and
  `+%}`.
- The filters `abs`, `capitalize`, `count`, `default`, `dictsort`, `escape`, `first`, `float`,
  `format`, `indent`, `int`, `items`, `join`, `last`, `length`, `list`, `lower`, `map`, `max`, `min`,
  `reject`, `rejectattr`, `replace`, `reverse`, `round`, `safe`, `select`, `selectattr`, `sort`,
  `string`, `sum`, `title`, `tojson`, `trim`, `unique` and `upper`.

These end in an error: `{% include %}`, `{% import %}`, `{% block %}`, `{% with %}`, `{% raw %}`,
`{% do %}`, recursive loops, `loop.cycle()`, `loop.changed()`, more arguments than a macro names,
format specs in `str.format()`, a string as `tojson`'s indent, `round` to a negative precision, a
text repeated past 16 MiB, and the filters, tests and methods that the code does not name
(`str.center()`, `list.index()`). In a macro, `varargs` and `kwargs` are undefined.

Two things differ from Jinja2. There is no `Markup`: `safe` gives its text as it is, so `escape`
behind it and `safe` text joined to other text escape nothing on their own. And a template may read
a value that is not there: `missing.key` is undefined and `missing.items()` is empty.

A macro that calls itself without an end is an error on a thread with a stack of 1 MiB or more; the
render may take half of that, about 250 levels of a macro that walks a nested value.

Unicode case data is generated from Unicode 17.0.0 `SpecialCasing.txt` and
`DerivedCoreProperties.txt`, under [UNICODE-LICENSE](UNICODE-LICENSE):

```bash
python3 tools/generate_jinja_unicode.py /path/to/unicode-17.0.0
```
