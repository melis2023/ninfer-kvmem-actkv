# OpenAI Chat Completions API

Send messages, use tools and control reasoning or token probabilities.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## OpenAI Chat Completions

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

The endpoint supports:

- `system`, `developer`, `user`, `assistant`, and `tool` history, plus legacy `function` history;
- string content and ordered text/refusal parts; adjacent parts are preserved without inserted
  separators, and empty wire content remains an empty turn;
- User `image_url` parts, tool-result `image_url` parts used by compatible clients, and the User
  `video_url` extension using data URIs, or HTTP(S) URLs on a server started with
  [`--media-urls`](https://iamwavecut.github.io/ninfer-all/docs/media.html#media-urls); image `detail` `auto`, `high` or `low` (see
  [image detail](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#image-detail));
- nonnegative `max_completion_tokens` and the legacy `max_tokens` spelling; zero performs prompt
  processing without generation; llama.cpp's `-1` ("no limit", the WebUI's default) and omitting
  both apply the [default output limit](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#default-output-limit); llama.cpp's `n_predict` overrides
  both, as on llama.cpp's server, and any negative `n_predict` is no limit;
- `temperature` (any value from `0`, with no upper bound), `top_p`, presence/frequency penalties
  (any finite value), and signed integer `seed`;
- the compatible `top_k` and `min_p` (`0..1`) sampler extensions; `top_k` is a non-negative
  integer, and a value above the sampler's 64-candidate domain is clamped to 64 rather than
  rejected, on every endpoint and in `post_thinking`; the request log records the effective value;
- the `post_thinking` extension object (see [post-thinking sampling](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#post-thinking-sampling));
- up to four non-empty stop strings, applied to both reasoning and answer output;
- the `ignore_eos` benchmarking extension shared with vLLM, SGLang and llama.cpp: a boolean,
  default `false`, that drops the checkpoint's own stop tokens so generation runs to the output
  budget (`finish_reason:"length"`) unless a caller-supplied stop string or context capacity ends
  it first. Caller stop strings still apply; any other value type is rejected with 400. Output past
  the model's natural end is not meaningful text. `/v1/responses` and `/v1/messages` do not
  honor it;
- vLLM's `bad_words`, strings that the reply never contains, with `--structured-output` (see
  [Banned words](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words));
- NInfer's `banned_scripts`, Unicode scripts whose letters the reply never contains, with
  `--structured-output` (see [Banned scripts](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-scripts));
- `n:1` and text-only `modalities`;
- `response_format` of type `text`, `json_object`, or `json_schema` (`name`, optional
  `description`, `schema` and `strict`), and the vLLM and llama.cpp constraint fields
  (`structured_outputs`, `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`,
  `grammar`); they need `--structured-output` and are enforced token by token, see
  [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output);
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`, optionally shaped by `--usage-chunk-choice` for strict client
  parsers;
- function tools and free-form `custom` tools, the latter served to the model as a
  single-string-input function under the caller's own tool name so callers that dispatch by name
  keep working;
- `tool_choice` `auto`, `none`, a named function, `required` over a single callable tool, or
  `allowed_tools` in either mode, which force that call; a `custom` selection is accepted as
  advisory narrowing;
- `function.strict:true`, enforced with `--structured-output` and advisory without it (see
  [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)), and `parallel_tool_calls:false`, honored by keeping
  the first call; `--strict-tools unset` treats a tool without `strict` as strict, `all` also one with `false`;
- assistant tool-call history, tool-result messages, and legacy function-call history;
- the top-level `reasoning_effort` field, where the `default` and `auto` aliases resolve to the
  server-configured level;
- `enable_thinking` and `preserve_thinking`, either at top level or in
  `chat_template_kwargs`;
- the `graft` extension selecting a [prompt graft](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#prompt-grafts);
- llama.cpp's `lora` field, the request's [LoRA adapter scales](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors);
- the `thinking_budget` extension, a positive per-request [thinking cap](#openai-chat-completions);
- Assistant `reasoning_content` and `reasoning` history aliases.

Options whose observable behavior the Engine cannot provide are rejected when they request that
behavior. This includes constrained output on a server without `--structured-output` (unless
it runs with `--unconstrained-response-format`), nonzero `logit_bias`, audio/file input or audio
output, `required` tool choice over several callable tools, web search, moderation, low/high verbosity, stored Chat Completions, and non-empty legacy `functions`.
Each capability rejection identifies the affected field and the guarantee NInfer cannot provide.

Semantically neutral fields do not make an otherwise executable request fail. All-zero
`logit_bias`, `logprobs:false`, `verbosity:"medium"`, empty legacy tool controls,
text-only `audio` configuration, and `prediction` are accepted without changing Engine execution.
Metadata, user/safety identifiers, service-tier and prompt-cache hints are likewise advisory.
`prompt_cache_key` (at most 256 bytes, beyond the API's 64 so that a gateway can namespace keys per
user) is not a prefix identity, but a non-empty key, on Chat Completions as on Responses, makes the
Engine keep a private long-anchor checkpoint at the end of the prompt, so an agent loop with no new
user turn between requests resumes from its previous request. Unknown top-level fields are ignored.

A string `name` on any message is accepted and ignored, as the optional OpenAI participant label
that agent frameworks use to tag injected messages and that some clients mirror onto tool results.
It does not participate in tool identity, prompt rendering, or output, so distinct names do not
create distinct participants. Non-string values are malformed. A legacy `function` message may
carry `content:null`.

Function names replayed in message history (`tool_calls`, `function_call`, `function` messages)
must be non-empty strings but are not restricted to the definition charset, so history from other
clients or models round-trips unchanged. Tool definitions and tool choices still require
`[A-Za-z0-9_-]`. `allowed_tools` entries use the Chat form
`{"type":"function","function":{"name":...}}`; the flat `{"type":"function","name":...}` form is
also accepted.

For commonly generated OpenAI-compatible payloads, `repetition_penalty` is accepted only at its
neutral value `1`, and `mm_processor_kwargs` when empty or containing only null values. String-form
image/video URLs are also accepted.

Malformed protocol values return field-specific HTTP 400 errors. Invalid media sources, bytes, or
decoded content use `invalid_media`; remote fetch and timeout failures retain their dedicated
server-error codes. Failures in the normalized prompt contract use `invalid_prompt`; typed capacity
and availability failures retain their dedicated codes. Internal invariant failures are not
relabeled as client input errors.

The request `model` must equal the public model ID: the artifact `identity.model_id` by default, or
the explicit `--model-id` override. A Chat Completions request that omits `model` or sends it null
or empty, as the llama.cpp WebUI does, is served by the loaded model. Reasoning is returned separately as `reasoning_content`; answer
text remains in `content`.

Across Chat Completions, Responses, and Anthropic Messages, an explicit top-level tool-parameter
type controls conversion of Qwen's untyped parameter text. String-admitting values remain strings;
other explicitly typed values are decoded as JSON without coercion. NInfer does not validate
generated arguments against the full JSON Schema.

Tool calls are read in the Qwen form (`<tool_call>` around `<function=NAME>` with
`<parameter=NAME>` values) and in the forms agent harnesses write: `<function name="NAME">`,
`<invoke name="NAME">` and `<param name="NAME">`, bare or inside a `<function_calls>` container.
Every opening tag must be closed by its own kind.

String values keep tool-call markup and balanced nested parameter tags as text. The format has no
escape, so a closing parameter tag inside a value is read by what follows it: ordinary text makes it
value text, while `<` or the end of the output, after optional whitespace, makes it the end of the
value. A value therefore cannot contain a closing parameter tag followed by markup, nor an unmatched
nested parameter opener; either makes the call malformed.

A marker inside Markdown code is a quoted example and stays text: inside a fenced block (a run of
three or more backticks or tildes, closed by a run of the same character at least as long on a line
of its own) or inside inline code (an odd number of backticks earlier in the same paragraph; a
blank line or a fence ends the paragraph). Only the text before the marker decides, so streamed and
complete responses agree, and quoted examples stream as they arrive. A marker after a closed fence
still opens a call. Strict tools' grammar completes a call the model opens inside code, and that
call is still returned as text.

Generated prose can quote tool-call markup before the real call. Unless the first marker's region
opens with a complete call, each marker is tried in order, and the first complete region that
consumes the rest of the response becomes the structured turn; quoted markup before it stays
ordinary content. At most sixteen markers are tried, the first one included, so an output that
keeps repeating the marker costs a bounded amount of parsing. A region that opens a function but
does not parse is recovered: complete calls before the failure are kept, a call that cannot be read
is returned as a call to the reserved `malformed_tool_call` tool, whose arguments tell the model
what went wrong so that it retries, and text after it is dropped.

A call names a declared tool in every family's markup. A namespaced form of one (`functions.bash`,
`bash.bash` or `bash.exec` for `bash`) is returned under the declared name when exactly one tool
fits; any other undeclared name reaches the client as the model wrote it.

A model sometimes writes its tool calls inside its thinking and ends the turn with its stop token
without closing the thinking, so no call reaches the answer. Such calls are still returned: when,
from a marker (found by the same rules as in the answer) to the end of that thinking, there is
nothing but complete calls to declared tools, those calls become the structured turn, and the
operational log notes the recovery at Info severity. The thinking stays reasoning, including the
calls' text, and none of it is published as content. Nothing is recovered when the thinking was
closed, when the turn published any content, when it ended at the output limit, context capacity,
a stop string or a cancellation, or when prose, a quoted marker or a cut call follows the last
call; the recovery pass for broken calls does not apply to thinking. Under strict tools the grammar
admits the stop token only after the thinking closes, so a constrained turn never ends inside it.
Instead, a call the model opens while its thinking is open (`<tool_call>`, DeepSeek-V4.1's calls
block) ends the thinking there: the call is constrained like any other, and only further calls or
the end of the turn can follow it. A `response_format` beside tools does the same, also for
Hy4-Flash's calls block.
Gemma 4's, Flint's, DeepSeek-V4.1's, Inkling 2's, Mistral 5 Nano's and Muse Glimmer's tool calls
are read by their own decoders and are not recovered from their reasoning. Muse Glimmer writes each
call as a message of its own (`to=NAME`), so its reasoning messages hold none. Instead, when the request declares tools, a
call that Gemma 4, Flint, Inkling 2 or Mistral 5 Nano opens while its reasoning is still open ends
the reasoning there, as the close marker would, and is read as a call: Gemma 4 can open
`<|tool_call>` without writing `<channel|>` first, and Mistral 5 Nano `[TOOL_CALLS]` without
`[/THINK]`.
Each of these models opens a call with one token. DeepSeek-V4.1 opens a calls block with several
tokens of text, so a block inside its reasoning stays reasoning.

Messages enter the selected template in their input order, except that a Gemma 4 assistant message
with both text and tool calls enters it as two messages of one turn, so that its text renders before
the calls ([Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html)). The maintained Qwen templates keep system/developer messages at
their original positions. With `--assistant-prefill` a final assistant
message is an assistant prefill, as on `/v1/messages`: generation continues that turn in place
instead of opening a new assistant turn after it. The prefill must be text only, and a prefill whose
thinking is not explicitly disabled (top-level or `chat_template_kwargs` `enable_thinking`, or
`reasoning_effort: "none"`) is refused with `assistant_prefill_not_supported`.

Prompt-bearing JSON objects retain their received member order through request parsing and prompt
rendering, including tool schemas and historical tool inputs. Canonical model-origin tool arguments
retain that member order in aggregate and streaming responses, so an unmodified replay reconstructs
the same ordered tool call. NInfer does not canonicalize semantically equivalent JSON: if a client
reorders members, inserts defaults, or otherwise rewrites a tool object, the changed rendered input
does not match the model-held endpoint and can reuse only an earlier exact checkpoint.

`--chat-template FILE` selects a local Jinja template; by default, the server uses the template
stored in the artifact. See the [CLI guide](https://iamwavecut.github.io/ninfer-all/docs/cli.html#text-input) for an example.

Clients send a wider effort vocabulary than the maintained Qwen templates accept (`low`, `medium`,
`xhigh`). This fork collapses `minimal` onto `low` and `high`/`max` onto `xhigh` before rendering,
so OpenAI and Claude Code requests that send `high` do not fail inside the template.

Control-token spellings quoted in message content, tool data or ordinary template kwargs are
encoded as text. Media placeholders come from the template and bind to actual image/video inputs.

`chat_template_kwargs` passes a JSON object to the template in Chat Completions, Responses and
Anthropic Messages. Values duplicated in typed request fields must agree. Null standard options
mean unspecified; other null values remain `none`. Messages, tools, generation mode and tokenizer
special tokens cannot be overridden through kwargs.

`--default-thinking-budget N` sets a positive default thinking-token cap for requests that start
in thinking mode. Non-thinking requests receive no cap. It may coexist with `--no-thinking`
because requests can explicitly enable thinking. A request overrides this default with a positive
integer: `thinking_budget` on Chat Completions and Responses (a NInfer extension, accepted at top
level), or `thinking:{"type":"enabled","budget_tokens":N}` on Anthropic Messages (a value of at
least 1024, per that protocol). A request that does not think receives no cap, whatever it sends.
The models of Inkling 2, Flint, Muse Glimmer and Gemma 4 open their reasoning themselves: an
Inkling 2 chat request always takes the cap, a Flint or Muse Glimmer one unless it turns thinking
off, and a Gemma 4 one when it turns thinking on.

Add `--default-thinking-budget 512` to the startup command to cap model-origin thinking at 512
tokens for every thinking-enabled request.

A thinking request keeps output for its answer, with a budget or without: when only
`--thinking-answer-reserve` tokens (512 by default) of its output limit and the close below are left
and the reasoning is still open, the reasoning closes as at a budget, so the reply ends with an
answer and not inside its thinking. A budget near or above the output limit is lowered to that
point. The reserve is at most a third of the output limit, or 64 tokens where a third is less; a
limit of 91 tokens or less keeps none. `--thinking-answer-reserve 0` turns it off. Qwen4-35B-A3B
UD-IQ4_XS answered truetok's core questions that think (MATH-500, GPQA Diamond, IFEval, MMLU-Pro;
output limits of 2,560 and 1,536 tokens) with no empty reply instead of 18 of 93 and solved 63
instead of 56; none that it had solved without the reserve was lost.

Generated reasoning closes at a `</think>` followed by a line break (the model writes
`\n</think>\n\n`) or by the end of the turn. A `</think>` the model quotes while reasoning,
followed by a space, punctuation or other text on the same line, stays reasoning, so the rest of
the thinking is not published as the answer. A marker at the end of a decode round waits for the
next byte; the token that confirms it is not counted as thinking, and a stop token right after it
ends the thinking there. Under a grammar (`response_format`, strict tools) the reasoning cannot
contain the marker, so its first `</think>` is the close whatever follows it, and beside tools the
opener of a call closes it too. A chat template that
writes the answer right after `</think>` ([Qwen4-35B-A3B's](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#chat-template))
makes the model's `</think>` token the close whatever follows it, as DeepSeek-V4.1's is; the same
text spelled by other tokens stays reasoning.

At the cap boundary, Engine first honors a natural `</think>`, stop condition, cancellation, or
total output/context limit. A `</think>` that is the last licensed thinking token is the model's
own close: no guidance follows it. If thinking remains open, it commits Qwen's canonical early-close
guidance and close marker to the same model sequence without sampling, streams the guidance as a
reasoning delta, and continues normal content or tool-call generation. Inserted tokens count in
completion usage and the request's `max_tokens`/`max_output_tokens` budget.

Near the end of the output window the early-close guidance may not fit. Let B be the requested
thinking budget, C the output the request can still produce (the smaller of its output limit and
the context left after the prompt, counting the final writable position), and R the number of tokens
that early close needs: the tokenizer-derived guidance and close marker plus one post-close model
token. R depends on the model's tokenizer and is not a fixed number; with
`--thinking-budget-message` the guidance is that message, so R grows with its token count. A request is never rejected
because C falls in B < C < B + R; Engine resolves it as follows:

- C <= B, or C - B >= R: the budget is B and early close is available, as above.
- C > R (and C - B < R): the effective budget is C - R, which is always below B. Early-close
  guidance and at least one post-close model token still fit.
- C <= R (and C > B): the budget cannot be enforced, so thinking runs to the output limit with no
  guidance inserted. The response can end inside the reasoning with empty content.

Logs report the requested budget, and the effective budget when it differs. A request that cannot
enforce its budget reports the requested value only. The server does not promise that the model will
emit nonempty content or a tool call after the marker. `model_thinking_tokens` in the request log
counts the model's thinking tokens for every Qwen thinking request, with or without a budget.
DeepSeek-V4.1 counts its thinking tokens, and a reached budget closes its reasoning with the
guidance and its `</think>` token, as Qwen's does. Inkling 2 counts the tokens of every thinking
block it opens in a response (not their headers and end markers); a reached budget closes the open
block with the guidance and `<|end_message|>`, and the rest of the response can open no thinking
block (`<|content_thinking|>` is masked). Flint counts the tokens of the `<think>` block it opens
and Gemma 4 those of its thought channel (not the channel's name); a reached budget closes the
block with the guidance and `</think>` (Gemma 4: `<channel|>`), and the rest of the response can
open no other (`<think>` or `<|channel>` is masked). Muse Glimmer counts the tokens of its `to=self`
messages (not their headers); a reached budget ends the open one with the guidance and `<|eom|>`,
then writes the next message's `<|start|>assistant`, and the rest of the response can open no
reasoning message (the `=self` recipient is masked).

`--reasoning-loop off|stop|conclude` (default `off`) guards thinking-enabled requests against a
model that keeps rewriting the same passages in its thinking, which token penalties do not catch
because every pass varies a little.

- **Check.** Every 512 model-origin thinking tokens, at the end of a decode round that does not
  end on a `</think>` still waiting for its next byte, the guard tests three signs of a loop.
  First, the last 1,024 characters of the thinking repeat one period of at most 64 characters, as a
  loop written without spaces does. Second, the last 2,048 do so once every run of digits is read as
  one number, the period holds a number, and through at least eight periods every number of the period
  moves by a step of its own, one of them nonzero, as a loop that counts (`'time1','time2',...` or
  `item 1 of 50, item 2 of 50, ...`) does. A counter beside a number that changes otherwise
  (`step 7 checks value 4821`) is an enumeration of worked values and does not fire. Numbers of the
  tail's first and last runs, which its ends may cut, are not read. Third, the thinking is split into
  words (a run of letters, digits and `_`, ASCII case folded) and every other non-space character,
  each a word of its own, and at least 25 % of the last 2,000 words lie inside a 12-word passage
  that occurs at least three times in the last 30,000 words. A passage repeated twice (a recap) does
  not count. The word measure and its thresholds are those of Strata's `reasoning_loop_recovery` and
  its periodic-tail check (measured on other models; NInfer has not re-tuned them, and reads the
  period in 1,024 characters where Strata reads 2,048). The counting check fired on none of 1,950
  s1K-1.1 thinking trajectories and 14,822 Bespoke-Stratos-17k assistant replies of 4,096
  characters or more, checked every 2,000 bytes. Replayed token by token (Qwen3.5 tokenizer) through
  the whole guard, the 2,000 s1K-1.1 trajectories and the 13,035 Bespoke-Stratos-17k thoughts of
  4,096 characters or more fire it 1,527 times: the word measure 137 of the 1,000 DeepSeek-R1
  trajectories, 576 of the 1,000 Gemini ones and 813 of the Bespoke thoughts, the period once, the
  counter never. Most of these are math whose formulas repeat (every symbol is a word).
- **`stop`** ends the reply there with `finish_reason` `length` (Anthropic `max_tokens`).
- **`conclude`** commits the same control span a reached thinking budget does (Qwen's early-close
  guidance plus `</think>`), so the model answers from the thinking it has; no prompt is read again.
  When the remaining output budget cannot hold the span and one more token, or the request's
  thinking budget could not be enforced (early close unavailable, above), it stops instead.
- **Gemma 4, Flint, Inkling 2 and Muse Glimmer.** The guard reads the thought channel (Flint: the
  `<think>` block; Inkling 2: its `<|content_thinking|>` blocks, counted across the blocks of one
  response; Muse Glimmer: its `to=self` messages) the model opens and counts its tokens, and
  `conclude` closes it as a reached budget does: Inkling 2 with the guidance and `<|end_message|>`,
  Flint with the guidance and `</think>`, Gemma 4 with the guidance and `<channel|>`, Muse Glimmer
  with the guidance, `<|eom|>` and the next message's header. DeepSeek-V4.1 concludes as Qwen does, with the same guidance and
  its own `</think>` token.
- It applies to constrained requests too (tool constraints, `response_format`): the control span
  goes through the same grammar-checked path as a thinking budget, so a constrained request can
  still answer or call a tool after `conclude`. With `stop`, a constrained request ends as an
  interrupted one (completed calls only).
- The console line and the request log (`reasoning_loop_detected`,
  `reasoning_loop_thinking_tokens`, `reasoning_loop_coverage`) record each firing; `server_start`
  records the mode as `reasoning_loop`. It can mistake a long, deliberately repeated checklist for a
  loop; keep it off where the thinking legitimately repeats whole passages.

### Answer now

`POST /v1/answer_now` with `{"request_id": "<id>"}` ends the thinking of a running reply, and the
reply goes on to its answer in the same response. The id is the reply's response header:
`x-request-id` for Chat Completions and Responses, `request-id` for Anthropic Messages; every one of
these replies, streaming or not, carries it from its first byte. The reply closes its thinking at
the end of its next decode round with the control span a reached thinking budget commits (above),
so no prompt is read again; a reply still queued or reading its prompt accepts the call and closes
at its first round. Gemma 4, Flint, Inkling 2 and Muse Glimmer close the reasoning block (Muse
Glimmer: message) they opened, as their budget does, and can open no other in that response.

| Response | Meaning |
|---|---|
| `200 {"request_id": "<id>", "status": "accepted"}` | the reply closes its thinking at the end of its next round in thinking; a repeated call is accepted again |
| `404 request_not_found` | no running reply has this id: it has finished, or the id is wrong |
| `409 already_answering` | the reply has published answer text, or it does not reason (thinking off) |

A reply whose remaining output budget cannot hold the control span and one more token, or whose
thinking budget could not be enforced (early close unavailable, above), keeps thinking. The console
line and the request log (`answer_now`, `answer_now_thinking_tokens`) record the thinking tokens
before the close. Raw-prompt completions have no thinking to end and are not enrolled.

For Chat Completions, `reasoning_effort: "none"` requests disabled thinking. The other standard
values (`minimal`, `low`, `medium`, `high`, `xhigh`, `max`) reach the template unchanged.

Templates accept different subsets of those values: the official Qwen3.8 template raises for
anything but `low`, `medium` and `xhigh`. NInfer renders each value once when the template loads,
and a request for a value the template rejects renders with the nearest accepted value, a tie
rounding up: on Qwen3.8, `high` and `max` render as `xhigh` and `minimal` as `low`, so clients such
as Claude Code that send `high` work against it, while a template that accepts `high` receives it.
This applies to every endpoint, `chat_template_kwargs.reasoning_effort`,
`--default-reasoning-effort` and the CLI's `--reasoning-effort`. `off` is accepted as an alias for
`none` (disabling thinking), and both map to whichever disable keyword the template accepts (`none`,
`off`, or omitting `reasoning_effort` with `enable_thinking=false`). The values are tried on a
one-message chat; a template that rejects every value, or cannot render that chat at all (one that
requires a system message, for example), keeps the request's value and its error. Request logs
record the effort the client asked for.

`--default-reasoning-effort` sets the effort for requests that name none. It yields to everything
the request decides: a request effort replaces it, and a request that disables thinking, forces a
tool call or prefills the assistant turn is served as if it were unset. A structured response
without a request-level thinking mode, effort or budget also skips the server default.
On Mistral 5 this selects low effort, and the response grammar starts at the answer. `none` turns thinking off
by default; any other value conflicts with `--no-thinking` and fails startup. Request logs record
only the effort a request named itself: one the server default filled in is logged as `null`, and
`server_start` records the default as `default_reasoning_effort`.

`preserve_thinking` controls reasoning retention according to the selected template. Request
options override server defaults set with `--no-thinking` and `--preserve-thinking`. Unspecified
thinking, effort and preservation options use the template's defaults; the Qwen3.8 template's effort
is `xhigh` ([templates](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#resources-files-and-inspection)). A client that sends no
effort, as Qwen Code 0.25.3 did in a
[field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-qwen-code-with-dflash2), therefore thinks at
`xhigh` on Qwen3.8 unless the server sets `--default-reasoning-effort`.

Streaming begins with an assistant-role chunk, sends separate reasoning and content deltas, then a
finish-reason chunk and `[DONE]`. When `stream_options.include_usage` is true, a final empty
`choices` chunk contains completed usage. Aggregate and streamed usage include cached prompt tokens
and reasoning-token details; choices carry `logprobs: null` when log probabilities were not
requested, and aggregate assistant messages carry `refusal: null` because refusal output is not
supported.

#### Token log probabilities

`logprobs: true` asks a Chat Completions request for each content token's log probability, and
`top_logprobs` (`0..20`, which needs `logprobs: true`) for that many of the most likely tokens at
its position. A Responses request asks with `include: ["message.output_text.logprobs"]` or a nonzero
`top_logprobs`. Both routes answer with and without streaming, for every model family, speculative
decoding included.

The values describe the distribution the token was drawn from, before truncation: the logits after
the structured-output mask and the presence and frequency penalties, divided by the temperature (1
for greedy decoding) and normalized over the whole vocabulary. `top_k`, `top_p` and `min_p` do not
change them. A token the mask excludes never appears among the alternatives, so a constrained
position can report fewer than asked, and a sampled token outside its position's 20 most likely
tokens reports OpenAI's `-9999.0`. Under speculative decoding a verified position's penalties count
the drafts before it, as its sampling does. The reduction over the vocabulary splits every row the
same way, so a position's values have the same bits whether its logits are reduced alone, in a
verification pass or beside other requests' rows.

Records cover the content channel: every generated token after the reasoning block and the
whitespace that closes it, the markup of a tool call included; reasoning tokens and the stop token
have none. A record travels with its text: a stream sends it with the chunk that publishes the
token's first byte (whitespace held back while a tool call may follow arrives after its record), and
a stop string drops the records of the tokens it cuts. Each record has `token` (the token's bytes as
text, with `U+FFFD` for a sequence that is not valid UTF-8 on its own), `logprob`, `bytes` and
`top_logprobs`. A Chat Completions choice carries them as `logprobs.content` with `refusal: null`,
streamed chunks as their choice's `logprobs`; a Responses `output_text` part carries them as
`logprobs`, and `response.output_text.delta` and `.done` carry them without `bytes`.

A request that does not ask gathers nothing.

### llama.cpp-compatible request observations

Every successful Chat Completions response includes a top-level `timings` object. This is a
llama.cpp-compatible response extension, not an OpenAI field. In a stream it is attached to the
last JSON chunk before `[DONE]`: the empty `choices` usage chunk when
`stream_options.include_usage` is true, otherwise the finish-reason chunk.

```json
{
  "timings": {
    "cache_n": 4096,
    "prompt_n": 4096,
    "prompt_ms": 83.0,
    "prompt_per_token_ms": 0.020263671875,
    "prompt_per_second": 49349.39759036145,
    "predicted_n": 129,
    "predicted_ms": 1140.0,
    "predicted_per_token_ms": 8.90625,
    "predicted_per_second": 112.28070175438596
  }
}
```

`cache_n` is the exact Engine-proven reused prompt prefix and `prompt_n` is the remaining prompt
suffix, so `cache_n + prompt_n` equals `usage.prompt_tokens`. Prompt time starts when admission
commits that exact reuse choice and ends when the first output token is committed. Generation time
starts at that first token and ends at the last committed output token. Accordingly, generation
speed uses `max(predicted_n - 1, 0)` token intervals; the first token belongs to prompt latency and
is not counted again as a decode interval. Zero-token, one-token, zero-duration, and exact-cache-hit
cases report finite zero rates rather than `NaN` or infinity. Speculative requests additionally
include terminal `draft_n` and `draft_n_accepted` when draft work occurred.

Set top-level `timings_per_token: true` on a streaming request to attach the latest cumulative
timing snapshot to each visible reasoning or content chunk and, when `return_progress` is also
enabled, to each prompt-processing chunk. During prompt processing that snapshot is prompt-only:
`predicted_n`, `predicted_ms`, `predicted_per_token_ms`, and `predicted_per_second` remain zero
until the first output commit, `prompt_ms` is the elapsed wall time since committed admission, and
the prompt rates span the processed suffix (`processed - cache`) tokens rather than the complete
prompt. This does not enable terminal timings, which are always present. A model commit that is
temporarily hidden by UTF-8, stop-string, reasoning, or tool-call buffering still advances the
cumulative token count; the next visible chunk observes that committed frontier. The option
increases response serialization and transport volume and is off by default.

Set top-level `return_progress: true` together with `stream: true` to receive prompt-processing
chunks:

```json
{
  "prompt_progress": {
    "total": 8192,
    "cache": 4096,
    "processed": 6144,
    "time_ms": 41
  },
  "timings": {
    "cache_n": 4096,
    "prompt_n": 4096,
    "prompt_ms": 41.5,
    "prompt_per_token_ms": 0.020263671875,
    "prompt_per_second": 49349.39759036145,
    "predicted_n": 0,
    "predicted_ms": 0.0,
    "predicted_per_token_ms": 0.0,
    "predicted_per_second": 0.0
  }
}
```

The `timings` object appears only when `timings_per_token: true` is also set. It reports the same
prompt-only live snapshot described above: `time_ms` is integral milliseconds while
`timings.prompt_ms` keeps sub-millisecond precision, and the prompt rates cover the 2,048
processed suffix tokens so far.

The initial event has `processed == cache`. Later cumulative events are published only after the
corresponding prefill unit commits, may be coalesced when the consumer is slower than prefill, and
never move backwards. The final event has `processed == total` and precedes the first output delta.
For an exact full-prefix hit, the initial event already has `cache == processed == total` and no
synthetic prompt work is reported. `time_ms` is elapsed wall time since committed admission;
clients may calculate actual suffix progress as `(processed-cache)/(total-cache)` when the
denominator is nonzero.
