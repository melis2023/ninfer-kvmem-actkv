# Structured output

Constrain JSON, match a schema or exclude words and scripts.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## JSON schemas and text constraints

NInfer uses the vendored XGrammar v0.2.7 C++ compiler and token matcher to constrain final
response content. This requires no model conversion or additional weights. Ordinary decoding,
MTP, DFlash, and DFlash2 share the same target sampling contract, including CUDA Graphs,
streaming, prefix reuse, and mixed constrained/unconstrained concurrent requests. A string's
`minLength`/`maxLength` is a counted repetition whose token masks are compiled once, independent
of the count: a token inside the string is decided by the characters it adds against those left.

Every model computes a constrained request's masks on host threads while the GPU runs the step
that needs them: the next token's mask, or in a speculative round one mask per draft position,
filled in parallel. Speculation is automatic: a constrained request verifies drafts (MTP,
DFlash/DFlash2, a context lookup) while its masks take at most 4 ms, which the verification
hides, and decodes without drafts while they cost more, resuming once they are cheap again.
A costly mask holds only its own request. The other families' Engines run the decode step
without it: the row keeps its logits and samples once the mask is ready, while the other requests
go on. The Qwen3.5 family computes such a request's next mask after each of its tokens and leaves
the request out of decode rounds until the mask is ready. A mask over 5 s fails its request with
an explicit error, and so does a decoding request of another family without a token for 120 s
([Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#structured-output)). A generated token the grammar does not admit, which the
masks should have excluded, fails its own request with an internal error (HTTP 500) and leaves
the others running; in the Qwen3.5 family it still fails the whole engine when it arrives while
another request's admission or prompt-state capture holds the context cache.

It is opt-in: start the server with `--structured-output` (the CLI's `--json` and `--json-schema`
enable it for their run). That reserves one grammar mask plane per draft position and lane; a
DFlash or DFlash2 round then carries two host grammar stages, and another round waits on the
masks' upload event before sampling, even when no request is constrained.
Without it the server keeps the default path unchanged and refuses a constrained request with HTTP
400 `response_format_not_supported`; with `--unconstrained-response-format` it generates such a
request unconstrained instead, for clients that send a JSON format on every request and parse the
answer themselves.

Chat Completions accepts:

```json
{
  "model": "your-model-id",
  "messages": [{"role": "user", "content": "Give the city and temperature as JSON."}],
  "max_tokens": 128,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "weather",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "city": {"type": "string"},
          "temperature": {"type": "number"}
        },
        "required": ["city", "temperature"],
        "additionalProperties": false
      }
    }
  }
}
```

Use `response_format: {"type":"json_object"}` for any JSON object. JSON Schema mode can also
constrain other root types. Responses uses the flat form
`text.format: {"type":"json_schema","name":"weather","strict":true,"schema":{...}}` and
reports that format in its Response object. Anthropic Messages accepts
`output_config.format: {"type":"json_schema","schema":{...}}`.

Chat Completions, `/v1/completions` and `/completion` also take the constrained-decoding fields
of vLLM and llama.cpp. A request may carry one of them, and not beside `response_format` or
`json_schema`:

| Field | The final content is |
|---|---|
| `structured_outputs.json`, `guided_json` (a schema object or its JSON text) | JSON under that schema |
| `structured_outputs.json_object: true` | any JSON object |
| `structured_outputs.regex`, `guided_regex` | a whole match of the regular expression |
| `structured_outputs.choice`, `guided_choice` | exactly one of the listed strings |
| `structured_outputs.grammar`, `guided_grammar`, `grammar` (llama.cpp; empty is none) | a sentence of the GBNF grammar, from its rule `root` |

Regular expressions and grammars use XGrammar's dialects: its regex syntax and its EBNF, which
reads llama.cpp's GBNF (`::=` rules, character classes, `*`, `+`, `?`, `{m,n}` and `#`
comments). `structured_outputs.disable_additional_properties: true` makes a schema strict;
`disable_fallback` and `disable_any_whitespace` are accepted without effect, since NInfer has
no fallback backend and bounds whitespace runs anyway. `structured_outputs.structural_tag` and
`guided_whitespace_pattern` are refused. A malformed pattern, grammar, choice list or schema, or
two constraints at once, fails with HTTP 400 `invalid_response_format` on the field that carried
it.

Supported schema constraints are `type`, `properties`, `required`, `additionalProperties`,
`items`, `prefixItems`, `minItems`, `maxItems`, `minLength`, `maxLength`, `enum`, `const`,
`anyOf`, `pattern`, asserted `format` (`date`, `date-time`, `time`), `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `$defs`, `definitions`,
and local fragment `$ref` (including recursive schemas).
Annotations `$schema`, `title`, `description`, `default`, `examples`, and `$comment`
do not impose generation constraints. Other keywords are rejected with HTTP 400: this includes
`multipleOf`, other formats, `oneOf`, `allOf`, and conditionals.
Unsupported `uniqueItems` item domains and intersections are also rejected.
Object required lists contain unique string names. A required name forbidden by
additionalProperties is rejected; required additional names in open objects inherit the
additional-property value schema. Schema cache identities preserve complete serialized
values and declaration order, including annotation-like property names and literal data.
A const/enum intersection is supported when the constant is an enum member;
incompatible intersections are rejected. Value equivalence preserves object-key
semantics, array order, numeric equality and boolean/number distinctions.
Common `type` and `required` assertions beside `anyOf` are distributed to every
branch as intersections; branch-specific assertions remain intact. Conflicting
branches are removed only when impossibility is proved. Other unimplemented
applicator intersections still fail compilation.
`maxProperties` is an asserted object upper bound. A `$id` is accepted as harmless
resource metadata only if its resource subtree contains no schema references;
scoped reference resolution through resource identifiers remains unsupported.
`uniqueItems: true` uses request-owned semantic token masks for unrestricted
string arrays and finite string enum/const arrays. Equivalent JSON escape spellings
are compared as decoded strings; finite domains cannot repeat a value or continue
after exhaustion. Arrays limited to zero/one items are inherently unique. Item
pattern/format/length intersections and ambiguous union contexts that cannot be
proved safe are rejected; arbitrary unique object/number arrays are not advertised.
Semantic state follows accepted tokens, independent forks and speculative draft
columns, including reasoning-to-JSON boundaries. Ordinary schemas have no semantic
vocabulary-filter pass.
Pattern/format require explicit string type. Patterns use JSON Schema search semantics and
JSON-aware escaping; unsupported regex syntax fails compilation. Anchors must occur at the
pattern boundaries; anchored top-level alternation requires an explicit group.
Dot and whitespace classes follow ECMA262 Unicode semantics. Backreferences, boundary
assertions, inline flags, lookarounds and unknown alphabetic escapes are rejected.
Whitespace class escapes adjacent to a range hyphen, spaced repetition counts and
stacked/lazy quantifiers are unsupported. Unicode escapes require scalar values or
valid paired surrogate spellings; an unsupported branch fails the whole schema.
Pattern/format cannot be combined with each other or length constraints. Temporal formats
validate Gregorian month lengths and leap years, positive four-digit years, and RFC 3339
timezones; leap-second spellings are outside the generated subset.
Numeric bounds require an explicit `integer` or `number` type and finite values within
`+/- (2^53-1)`. Integer bounds must be whole numbers. Bounded numbers use ordinary decimal
notation with at most six fractional digits; a range with no representable value is rejected.
Reference-bearing `$id` scopes and external references are rejected. An explicit `$schema` must be JSON Schema 2020-12
or draft-07. Local references use `#` or literal object paths such as `#/$defs/node`;
escaped or empty path segments are rejected. Strings accept Unicode scalar values via raw UTF-8, short JSON escapes or Unicode
escapes (including valid surrogate pairs); lone surrogates and malformed UTF-8 are
rejected. Length bounds count decoded Unicode scalars, independent of escape spelling. Nonnegative length/item bounds
must fit a signed 32-bit integer. `$ref` cannot have sibling constraints; `anyOf` permits
the proven common `type`/`required` intersections described above. `const` and `enum`
allow a matching single `type` declaration and compatible const/enum intersections,
but no other sibling constraints. Move other assertions into the referenced schema
or each union branch. Missing `additionalProperties`
and `items` retain JSON Schema defaults unless the schema is strict (see below). Properties are emitted in schema declaration order;
this is a valid subset of the requested schema. Whitespace between JSON elements is bounded to
eight characters per run to prevent whitespace-only generation loops. Additional-property key spellings are restricted
where necessary to prevent escaped aliases from overwriting declared typed properties.
`strict:false` does not disable enforcement. With `strict:true` (Chat `json_schema.strict`,
Responses `text.format.strict`), an object schema without `additionalProperties` admits only its
declared properties, as OpenAI's strict mode requires; Anthropic `output_config.format` schemas are
always strict.

Structured responses default to thinking disabled when no reasoning mode or budget is requested.
This default takes precedence over `--default-reasoning-effort`. On Mistral 5 it selects
low effort. Its response grammar starts with final content even if the request sets a higher
effort in the prompt.

On models that start in reasoning, the server supports explicit thinking and thinking budgets.
The server returns reasoning in its normal channel,
and the first reasoning-close delimiter transitions to constrained final content. Active tools are
also supported. After reasoning, a response can emit native Qwen tool calls or the final JSON value.
The schema applies to final content, not reasoning or tool arguments. Tool responses have their normal
tool-call finish reason and need not contain a JSON content value. Tool definitions and thinking
settings may remain enabled on later requests after tool results are supplied.

Serving also exposes the requested format and schema to the model as a leading instruction,
asking for raw JSON without Markdown fences and retaining tools for information gathering; for a
regular expression, a choice or a grammar the instruction gives the pattern, the options or the
grammar text instead.
This helps the model choose the intended final-answer branch when tools remain enabled; the
token grammar enforces validity independently. Tool selection and termination remain model
decisions under `tool_choice:"auto"`; use `tool_choice:"none"` when no further tools are needed.
Requests without an explicit response format receive no format instruction or grammar.
Start the server with `--no-structured-output-instruction` to keep a constrained request's messages
as the caller sent them, for example when the caller's prompt already describes the format, or when
a request must reach the model as it would on another engine. The token grammar still enforces the
format. A JSON object or JSON Schema format also reaches the chat template as `response_format`,
with or without the instruction: Mistral 5 Nano's template writes the schema into its model
settings as mistral-common does ([Mistral 5 prompts](mistral5.md#prompts-and-generation)); the
other families' templates do not read it. `chat_template_kwargs` cannot set `response_format`.

The native tool envelope restricts calls to declared names and emits each declared parameter at most
once, in the declaration order shown in the prompt. A non-strict tool's parameter values are free
text; delimiter spellings that would make Qwen XML ambiguous are excluded. Every family but Flint
writes these calls in its own markup: DeepSeek-V4.1's DSML, Inkling 2's and Hy4-Flash's call
blocks, Muse Glimmer's ATEM blocks, Mistral 5 Nano's `[TOOL_CALLS]NAME[ARGS]{...}`, whose
arguments are any JSON object, and Gemma 4's `<|tool_call>call:NAME{...}<tool_call|>`, whose
arguments are free text. When
`tool_choice` forced a call, the turn is that call and any further calls, and the response format
does not apply to it.

A tool marked `strict: true` (Chat `function.strict`, the Responses and Anthropic tool `strict`)
gets its arguments under its parameters' JSON Schema, in the Qwen XML form the chat template
shows (`<parameter=NAME>`, a newline, the value, a newline, `</parameter>`): a string value is raw
text and any other value JSON, required parameters appear, undeclared ones cannot, and the schema
rules above apply. The schema must describe an object and cannot use `uniqueItems`. This holds
with or without a response format; without one, text around the calls stays free and only the
calls are constrained, starting inside the opened call when `tool_choice` forced it. With automatic
choice, the grammar accepts Qwen's opening and closing call markers even when the tokenizer
stores them as special tokens. DeepSeek-V4.1's
strict calls follow the same rules in its DSML form (`<｜DSML｜ parameter name="NAME"
string="true">` for a string value, `string="false">` and the JSON for any other). Inkling 2's
strict calls hold the JSON its call blocks carry, `{"name":NAME,"args":{...}}` with the arguments
under the schema; beside a response format its call blocks come before the text block that holds
the response, or the turn holds call blocks and no text block. Mistral 5 Nano's strict calls hold
the JSON object after `[ARGS]` under the schema; beside a response format the turn is the response
or the calls, without a reasoning block. Muse Glimmer's strict calls hold each parameter as its
template writes it (`<atem:parameter name="NAME">`, the value, `</atem:parameter>`), a string value
raw and any other value JSON, under the schema; beside a response format its reasoning, commentary
and call messages come before the `to=user` message that holds the response, or the turn holds
calls and no `to=user` message. Gemma 4, Hy4-Flash and
Flint refuse strict tools with HTTP 400, as their own tool-call markup has no grammar for a
schema's arguments here; Flint also refuses a response format beside tools. Without
`--structured-output`, Chat Completions treats `strict` as the advisory flag OpenAI-compatible
servers commonly do and runs the tool non-strict; Responses and Anthropic Messages refuse it with
HTTP 400 `strict_tools_not_supported`, unless `--unconstrained-response-format` lets it run
non-strict.

Many agents never send `strict`, and some send `strict: false` on every tool. Beside
`--structured-output`, `--strict-tools unset` treats a tool without the flag as strict, and
`--strict-tools all` also one with `strict: false`. In such a tool's schema an object that declares
no properties and an array that declares no items take any contents, where a tool marked
`strict: true` admits only empty ones. A tool stays free where its schema declares no parameters or
uses a keyword or pattern the grammar does not cover, and every tool does in Gemma 4, Hy4-Flash and
Flint. Every request with tools then runs under a grammar, which adds the CPU's mask work to each of
its decode rounds.

Custom stops and assistant-prefill continuation are rejected with a response format. Public C++
callers select `ExecutionOptions::structured_output` and use default stops and decoded text
output.

Only normal completed final-content responses guarantee complete content that satisfies the format
(for JSON, a complete document under the supported schema). Token/context limits, cancellation,
transport failure, or generation errors can leave a partial document; inspect the finish reason or
Responses status before parsing it as complete. SSE content deltas are ordinary partial JSON bytes;
concatenate them before parsing. Constraints guarantee format, not factual accuracy or semantic task
success.

Masks are applied before target top-k/top-p/min-p filtering at **every** speculative position,
including correction and bonus tokens. Drafts are proposed without the mask (with
`--gumbel-sampling`, an MTP-style drafter's draws from its own distribution); every verification
draw -- MTP and DFlash coupled draws, DFlash2 accept/reject and residual sampling -- uses the
constrained target distribution. Per-request grammar
state advances only with Engine output commit, and is never restored from a prompt/KV cache.
DFlash/DFlash2 CUDA Graphs contain a host matcher node between draft generation and verification;
this adds a CPU synchronization point and mask transfers per round. No speedup claim is implied.

### Banned words

`bad_words` (vLLM's field) lists strings that the generated text never contains. Chat Completions,
`/v1/completions`, `/completion`, `/v1/responses` and `/v1/messages` accept it:

```json
{
  "model": "your-model-id",
  "messages": [{"role": "user", "content": "Answer the last message."}],
  "bad_words": ["<message", "<daily_persona", "<think"]
}
```

The text is the bytes of the generated tokens in order, reasoning and tool-call text included. A
token that the tokenizer marks special (a turn, channel or tool-call marker) has no text and
separates the text around it, so a string cannot span it. A string is banned whatever tokens would
write it, and so in every token sequence that vLLM bans for it (its own tokenization and the one
after a space), and also inside a longer word (`<text` inside `<textarea`). Matching is
case-sensitive. Bans apply from the first generated token; the prompt does not count.

The field is an array of at most 128 distinct non-empty strings of at most 256 bytes; each string
loses its leading spaces, tabs and line breaks, as in vLLM, and duplicates count once. A malformed
field fails with HTTP 400 `invalid_bad_words`. The bans use the structured-output token masks,
so they need `--structured-output`; without it a request with `bad_words` fails with HTTP 400
`bad_words_not_supported`. They combine with a response format or strict tools in one mask per
position; a position where nothing is left fails the request.

A reply does not write the start of a banned string and then turn away from it. From the token where
text that can still become a banned string begins (the hold), the request holds its output back and
keeps what it needs to return there: the sequence's state before that token and the logits that drew
it. When the text can no longer become a string, the held output is published. When that text dies
and later text that can become a string begins in the same round (one token, or the several a
speculative round verifies), the hold moves there and the output before it is published. When a
token completes a string, the request goes back: it drops the hold's token and every token after it,
returns the sequence to its state before them, and draws the hold's position again from the kept
logits with the dropped token banned there. A string that begins and completes in one round goes
back to its own first token there. A string whose start overlaps a longer start that began in an
earlier round (`<<x` written as `<<<x`, one byte a round) goes back to that earlier start. The
output never holds the dropped tokens; a stream receives held text when its hold ends, so a string's
first tokens delay the stream. Logprobs follow the published tokens. The masks of every round ban
the tokens that hold a whole string and the tokens a rewind banned at that position.

A request rewinds at most 32 times and bans at most 8 tokens at one position. Past either limit,
and where a family cannot reach back to the hold (below), each round's masks keep out every token
that would complete a string instead: the model may then write most of a string before the ban
stops it, and it continues with another token. How each family goes back:

| Family | Going back | Reach and cost |
|---|---|---|
| Qwen3.5, 3.6 and 3.8 (`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`) | The request's sequence ends and the request queues again at the head of the queue: its prompt is the submitted one followed by the generated tokens it keeps, and its first draw is the rewound position. | Any distance. The context cache resumes the new prompt from the deepest state it holds: one token short of its end when the hold began in the round that completed the string, after that round's first token (a speculative round); otherwise a state at or before the submitted prompt's end, so the generated tokens up to the hold run again as prompt tokens (each requeue asks the cache for a resume point at its own prompt's end, for a later rewind). Without the context cache, or for a prompt that may not be reused, the whole prompt runs again. The result's timings add up every sequence's prefill and decode. |
| Qwen3.8-Flash-Next, Edge0 and dense Qwen4 | The recurrent state is copied when the hold begins, into the snapshot a stop string's hold uses, and restored; attention rows are kept by position. | Any distance. The snapshot takes a sequence's recurrent state (74 MiB for Flash-Next), which `--structured-output` allocates also without the context cache. A hold that begins inside a speculative round ends that round's commit at the hold's token, and the tokens after it run in the next step. While a hold is alive a stop string keeps no state of its own, so a turn it cuts there leaves no resume point at the cut. |
| Gemma 4 | The windowed blocks' rings keep rows past the window; full-attention rows are kept by position. No state is copied. | With drafts (`--spec mtp`, `dspine`, `dflash` or `dspark`; rings of 1280 rows for a window of 1024), 256 positions less a round's drafts; without drafts, the 32 decode steps after the hold begins, whose overwritten rows a hold keeps. |
| Flint | The rings keep 768 positions for a window of 513; full-attention rows are kept by position. No state is copied. | 255 positions less a round's drafts. |
| DeepSeek-V4.1 | The window rings and compressor tails are copied when the hold begins and restored; compressed rows are kept by position. | Any distance. With `--structured-output` and the context cache off, the copies take two more copies of each sequence's window rings (5.3 MiB each), as the context cache's checkpoints do. A hold that begins inside a speculative round is copied as the round commits, with no extra pass. |
| Inkling 2 | The rings and the convolution and recurrent-head histories keep the last 32 positions. No state is copied. | 29 positions less a round's drafts. |
| Muse Glimmer | The rings keep 2,112 positions for a window of 2,048, and 2,128 with drafts; full-attention rows are kept by position. No state is copied. | 64 positions without drafts, 65 to 79 with them. |
| Mistral 5 Nano | The recurrent state is copied when the hold begins, into a buffer of its size that `--structured-output` allocates for each sequence, and restored; attention rows are kept by position. | Any distance. The buffer takes a sequence's recurrent state (27 MiB). A hold that begins inside a speculative round is copied from the round's per-token states as it commits; where the round keeps only the state before it (drafts × sequences × that state above 1 GiB), the commit runs the kept tokens again in two parts. |

The kept logits take one BF16 row of the vocabulary a sequence (0.5 MiB for Gemma 4). Bans hold at
every speculative position: each column of a verification round masks after the drafts before it,
so a draft with a banned token is rejected, and a draft that completes a string is accepted and
then taken back with the rest of the hold. Drafts are proposed without the bans. A request with
only banned words keeps its drafts (MTP, DFlash, DFlash2, DSpark, a context lookup): its masks
take microseconds and fill on the engine thread with no mask thread. The first request with a new
list builds the list's filter (an Aho-Corasick automaton of the strings and the vocabulary's tokens
by their bytes); the last eight lists are kept. The engine's first request with banned words also
reads the bytes of every token of the vocabulary, which delays its first token once (on an RTX
A5000: 0.17 s for Gemma 4, 0.12 s for Inkling 2, 0.10 s for DeepSeek-V4.1).

The request log's `request_done.result` records a request's rewinds (`bad_words_rewinds`), the
generated tokens they dropped (`bad_words_dropped_tokens`: those the rounds had generated at or
after each rewind's position), and the delay they added to the reply (`bad_words_rewind_seconds`):
for each rewind, the wall time from the round that generated its first dropped token to the round
that committed the token drawn again there, including the requeue and prefill of a Qwen3.5-core
rewind. The text after the token drawn again is another reply, with its own number of decode
rounds, which this delay does not count. The console's done line adds
`bad_words N rewinds, D dropped, T` when a request rewound, and [Metrics](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#metrics) sum the three
over completed requests.

### Banned scripts

`banned_scripts` (an NInfer field) lists Unicode scripts whose letters the generated text never
contains. The endpoints that take `bad_words` take it too:

```json
{
  "model": "your-model-id",
  "messages": [{"role": "user", "content": "Explain the KV cache in English."}],
  "banned_scripts": ["CJK"]
}
```

A script is a value of the Unicode Script property (Unicode 17): its long name (`Han`, `Hiragana`,
`Katakana`, `Hangul`, `Cyrillic`, `Arabic`) or its four-letter code (`Hani`, `Cyrl`), in any case,
with spaces or hyphens for underscores. `CJK` names Han, Hiragana, Katakana, Hangul and Bopomofo,
and `Katakana_Or_Hiragana` names Hiragana and Katakana. The field is an array of at most 32
entries, or `null`; an unknown name, `Common`, `Inherited` or `Unknown` fails with HTTP 400
`invalid_banned_scripts`. A request without the field bans the scripts of the server's
`--banned-script` options (repeatable; none by default), and `[]` bans none. The bans use the
structured-output token masks, so they need `--structured-output`; without it a request that bans
a script fails with HTTP 400 `banned_scripts_not_supported`, and `--banned-script` refuses to
start.

A sign that several scripts share belongs to the Common or Inherited script and stays allowed:
digits, punctuation (CJK punctuation such as `、` and `。` too), the long vowel mark `ー`, fullwidth
forms, emoji and combining marks. The text is the bytes of the generated tokens, reasoning and
tool-call text included; a special token has none. A token is banned when its bytes hold a letter
of a banned script, or end inside a character that bytes after them could make a letter of a
banned script: byte-level pieces of characters count. So a character of another script that
begins with the same bytes as a banned letter is written only by tokens that end past those bytes.

The bans do not depend on the text before a token, so the masks of every position and every
speculative column keep the same tokens out: a draft that holds one is rejected, and a request
never goes back as it does for a banned word. A request with only banned scripts or words keeps
its drafts, and its masks fill on the engine thread with no mask thread. The first request with a
new list builds the list's mask over the vocabulary; the last eight lists are kept. The engine's
first request with banned scripts also reads the bytes of every token of the vocabulary once.
