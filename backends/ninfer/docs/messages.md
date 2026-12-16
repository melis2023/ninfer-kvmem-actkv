# Anthropic Messages API

Pass messages and tools to the Anthropic endpoint.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Anthropic Messages

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

The endpoint accepts top-level System text, ordered User/Assistant/System history, text and image
blocks (base64 sources, or `url` sources with [`--media-urls`](https://iamwavecut.github.io/ninfer-all/docs/media.html#media-urls)), Thinking history, tool-use history, tool results, user-defined tools, aggregate responses,
and Anthropic SSE. Consecutive User or Assistant messages are joined without adding separators.
System messages in `messages` may appear anywhere, including first, between two User messages,
directly after an Assistant message, or last; each renders as its own System turn at that position
after the top-level `system` text, so appending one keeps the earlier rendered prompt reusable. The
one excluded position is between an Assistant `tool_use` and the User message carrying its
`tool_result`, which is rejected as invalid tool history. A final text-only Assistant message
is an Assistant prefill: generation continues its existing text instead of opening another turn.
Assistant prefill cannot contain media, Thinking, or tool calls and cannot start with Thinking
enabled; Thinking left to the server default counts as enabled, so a prefill needs it disabled
explicitly.

`max_tokens` is optional for local clients and otherwise uses the
[default output limit](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#default-output-limit); a positive
value is the complete output budget. `max_tokens:0` is rejected because NInfer does not expose a
completed zero-output cache-prewarm lifecycle. `temperature` (`0` or more, past Anthropic's `1`),
`top_p`, `top_k` (clamped to 64 like the OpenAI endpoints), `stop_sequences`, vLLM's [`bad_words`](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words) and NInfer's [`banned_scripts`](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-scripts) enter Engine
execution. A matched custom stop is returned as
`stop_reason:"stop_sequence"` together with the actual `stop_sequence`; context exhaustion returns
`model_context_window_exceeded`.

Thinking supports `disabled`, `between_tools`, `adaptive`, and `enabled`. `between_tools`, the
lowest setting of Claude models that refuse `disabled`, turns off up-front thinking and leaves only
optional progress notes between tool calls; the served templates write no such notes, so it runs as
`disabled`. Enabled Thinking requires
`budget_tokens >= 1024`, and that budget is passed to Engine. Unlike the Anthropic API, a budget at
or above `max_tokens` is accepted: thinking closes where the
[answer reserve](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)
begins. Clients such as Qwen Code send a fixed budget while shrinking `max_tokens` to the context
left. Visible
Thinking is returned with an opaque compatibility signature; SSE emits its `signature_delta`
before closing the block. Request lowering reconstructs the local prompt from the visible
`thinking` text and treats `signature` as non-semantic transport metadata, so retained history
remains usable across serve restarts.

`thinking.display:"omitted"`, which current Claude Code sends on every request, returns each
Thinking block with an empty `thinking` string and no `thinking_delta` events. Its `signature`
(`signature_delta` when streaming) is `ninfer-reasoning.v1:` followed by the Base64 reasoning text,
so the reasoning stays out of the visible transcript but comes back with the block the client
echoes. When a replayed Thinking block has empty `thinking` and such a signature, request lowering
restores the reasoning from it, so the prompt (and its prefix-cache identity) is the one
`summarized` display would give; non-empty `thinking` text takes precedence, any other signature
stays non-semantic metadata, and a malformed NInfer signature fails with
`invalid_thinking_signature`. The signature is not encrypted or authenticated: this is a local
trusted server, and the value is the same reasoning text `summarized` display shows.
`thinking.display:"updates"` is served as `omitted`: the Anthropic API returns under it only the
progress notes a Claude model writes between tool calls, which these models' templates do not
write, so each Thinking block comes back empty with the reasoning in its signature. Count Tokens
ignores `display`. `preserve_thinking` remains a NInfer extension for closed-turn reasoning
history, `graft` selects a [prompt graft](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#prompt-grafts), and llama.cpp's `lora` field sets the
request's [LoRA adapter scales](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors). `output_config.effort` passes its
protocol-validated value to the selected template, substituting the nearest value the template
accepts as described above. As in the Anthropic API, effort is independent of the Thinking switch:
with Thinking `disabled` or `between_tools`, a valid effort (which Claude Code sends) is accepted
and dropped, because the templates apply effort only to a thinking turn, and the request runs
without reasoning. Without a `thinking` field, an effort other than `none` turns thinking on, as a
Chat Completions `reasoning_effort` does. `output_config.format` accepts
`{"type":"json_schema","schema":{...}}`, enforced strictly (see [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)); Count Tokens ignores it.

User-defined tools support `name`, `description`, object `input_schema`, `input_examples`, and
`strict`, which constrains the tool's input to its schema as described under [Structured
output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output). `tool_choice` `auto`, `none`, `tool` naming a declared tool, and `any`
over a single callable tool are executable; the last two require reasoning to be disabled for the
request. `any` over several tools is advisory: NInfer cannot make the model pick one of them, so the
tools stay offered under automatic selection (Qwen Code sends `any` for its JSON side queries such
as its permission classifier, session title and next-speaker check); `any` without tools is
rejected. `disable_parallel_tool_use:true` is honoured as `parallel_tool_calls:false` is on the
OpenAI endpoints: the response keeps the first tool call and drops the rest. Deferred tools, tools
that exclude direct model calls, Anthropic-provided/server tools, toolsets, MCP, and containers are
rejected because their required constraint or executor is absent. `tool_result` preserves text/image
order and marks `is_error:true` explicitly in the model prompt. For a visible Assistant tool-use
turn, the next User turn must provide exactly one leading result for every declared ID; valid
results are matched by ID and normalized to call order. A history that begins with results remains
valid as a truncated or imported conversation.

Ephemeral `cache_control` on the request, tools, System blocks, and User text/image frontiers is a
best-effort retention hint. NInfer maps representable breakpoints to exact prompt frontiers, keeps
the latest markers allowed by the Engine configuration, and ignores TTL and unrepresentable cache
hints rather than rejecting generation. The Engine's own discovery of repeated prefixes (published
after their second sighting) stays on beside the request-level automatic `cache_control` boundary,
as on the OpenAI endpoints. Reuse still requires exact rendered-token compatibility;
aggregate usage reports verified reused tokens in `cache_read_input_tokens` and leaves cache
creation unknown. Streaming emits `message_start` after Engine admission commits the prefix
selection and before transfer/prefill output, so its uncached/cache-read split is already exact;
terminal cumulative usage matches the aggregate response.

Documents, Search Results, Files, server-tool results, container uploads, and
other execution-dependent blocks are rejected with the missing capability identified. Metadata,
service tier, inference geography, protocol-version/beta headers, cache TTL, and unknown advisory
fields do not block an otherwise executable request. The request `model` is any non-empty local
proxy label and is echoed in the response; it does not select the resident artifact.

Every Messages response carries a `request-id` header; error bodies also carry `request_id` and use
Anthropic error categories. Local admission overload maps to HTTP 529 and queue/media timeouts to
HTTP 504. Streaming owns the full Anthropic block lifecycle for Thinking, text, and tool use.

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without generation. It shares the same prompt normalization, tools, Thinking mode, Assistant
prefill, media processing, and cache-marker interpretation as Messages; output-only sampling and
streaming fields do not affect the count:

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```
