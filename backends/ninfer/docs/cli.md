# NInfer CLI

Run `ninfer` for one request against a v3 or v4 `.ninfer` file. Use [the server](https://iamwavecut.github.io/ninfer-all/docs/serving.html) for repeated requests.
[Install the program](https://iamwavecut.github.io/ninfer-all/docs/) and [download the weights](https://iamwavecut.github.io/ninfer-all/docs/models.html#upstream-weights) first.
For [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), use the MXFP4 v4 file on one GPU with optional host or disk experts.
For [OpenUncensored direction adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters), [Muse Glimmer LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer) or [Mistral 5 LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-mistral-5), add `--lora adapter.gguf` or `--lora-scaled adapter.gguf:0.5`.
The commands use a local build and Qwen3.8-27B `groupwise-int` with INT8 KV storage.

| Reference | Use this page to |
|---|---|
| [Speculative decoding options](https://iamwavecut.github.io/ninfer-all/docs/drafting.html) | Select a drafter and control the number of proposed tokens. |
| [CLI option reference](https://iamwavecut.github.io/ninfer-all/docs/options.html) | Check syntax and defaults for `ninfer`. The [server flags](https://iamwavecut.github.io/ninfer-all/docs/server-options.html) cover `ninfer-serve`. |
| [Launch files and downloads](https://iamwavecut.github.io/ninfer-all/docs/configuration.html) | Load a configuration, override its options or fetch weights from the Hub. |
| [Flash-Next expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) | Limit expert slots on each GPU and interpret the startup memory report. |
| [Memory and CPU settings](https://iamwavecut.github.io/ninfer-all/docs/memory.html) | Size the context, select CPU sockets and diagnose stalled work. |

## Text input

```bash
./build/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Summarize the difference between prefill and decode." \
  --max-context 32768 \
  --max-new 8192 \
  --kv-dtype int8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

Exactly one of `--prompt` and `--messages` is required. The CLI normally omits `--kv-capacity`, so
the shared Main Text KV pool follows the example's 32,768-token `--max-context`.

Answer content is streamed to stdout. Reasoning, model loading (including the registered target and
canonical `weights_id`), timings, throughput, GPU memory, and speculative-decoding statistics are
written to stderr, so stdout can be redirected independently. FFmpeg's media-decoding messages are
records prefixed `media |`: FFmpeg errors are warnings and everything milder is `debug`.

```bash
./build/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Return one sentence." \
  --max-context 4096 \
  --max-new 64 \
  --kv-dtype int8 \
  > answer.txt 2> run.log
```

`--chat-template FILE` overrides the artifact's built-in template with a local Jinja file.
Changes to the file take effect after restarting NInfer:

```bash
./build/apps/ninfer models/qwen3_8_27b.ninfer \
  --chat-template tools/chat_templates/qwen3_8.jinja --prompt "Hello"
```

For ordinary chat, omitted thinking and effort options use the template's defaults.
For [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html),
the CLI selects final content only unless you set an effort or thinking budget. On Mistral 5
that default selects low effort. `--no-thinking` or
`--reasoning-effort none` (alias `off`) requests disabled thinking; other effort values cannot be combined with
`--no-thinking`. The template interprets the selected effort; a value the template rejects renders
as the nearest one it accepts, and `none`/`off` maps to whichever disable keyword the template expects (see [serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)). `--greedy` selects exact argmax
decoding independently.

`--thinking-budget N` places a positive upper bound on accepted model-origin tokens while the
new-turn Qwen thinking block remains open. If the model has not emitted `</think>` at that exact
boundary, Engine appends [Qwen's canonical early-close guidance](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md)
and `</think>` to the same resident sequence without sampling, publishes the guidance through the
reasoning stream, then resumes ordinary generation from the updated context. A natural thinking
close, stop condition, cancellation, or total output/context limit at the boundary takes priority
and suppresses this insertion. The option cannot be combined with `--no-thinking` or
`--reasoning-effort none`, which both disable thinking, but it can be combined with any other
`--reasoning-effort`.

`--reasoning-loop off|stop|conclude` (default `off`) ends the reply (`stop`) or closes the thinking
with the same control span and lets the model answer (`conclude`) when the open thinking keeps
repeating itself. Every 512 thinking tokens the guard checks three signs: 25 % of the last 2,000
words lie inside a 12-word passage seen three times, the last 1,024 characters repeat one period of
at most 64 characters, or the last 2,048 do so with their numbers masked while every number of the period
keeps its own step and one of them moves (a loop that counts, `'time1','time2',...`; a counter
beside values that change otherwise is an enumeration and does not fire). `conclude` stops
instead when the output left cannot hold the control span and one more token (Inkling 2 closes its
thinking block with the guidance and `<|end_message|>`, Flint its `<think>` block with the guidance
and `</think>`, Gemma 4 its thought channel with the guidance and `<channel|>`, Mistral 5 Nano its `[THINK]` block
with the guidance and `[/THINK]`, Muse Glimmer its `self` message with the guidance, `<|eom|>`
and `<|start|>assistant`). The run summary
prints `reasoning loop`
when the guard fires. The option cannot be combined with `--no-thinking`. The check and its
limits are described in [serving](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions), under `--reasoning-loop`.

`--max-new` counts every committed generated token, including internally inserted control tokens.
The inserted suffix is never truncated, and a request is never rejected for lacking room for it.
When the output capacity left after the budget cannot hold the complete tokenizer-derived control
suffix plus one post-close model token, Engine lowers the effective budget so both fit. When the
whole capacity is no larger than that, the budget cannot be enforced, so thinking runs to the
`--max-new` limit and may end inside the reasoning. With a budget or without, the Engine keeps the
last `--thinking-answer-reserve` tokens of `--max-new` for the answer
([serving](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)). The run summary prints `effective thinking
budget` when it differs from the requested one, and nothing extra when the budget is unenforced; the
exact rule is in [Chat Completions](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions).

Normal output sends the inserted guidance to stderr as reasoning. `--print-token-ids` includes the
inserted IDs, while `--raw-output` preserves the raw control representation.

For example, this allows at most 512 model-origin thinking tokens while retaining enough total
output capacity for the inserted suffix and the answer:

```bash
./build/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Explain speculative decoding, then give a concise conclusion." \
  --max-context 4096 \
  --max-new 1024 \
  --thinking-budget 512 \
  --kv-dtype int8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

## Startup memory profile

GPU residency is frozen when the Engine starts
(`ninfer-serve MODEL --memory-plan` [prints it](https://iamwavecut.github.io/ninfer-all/docs/memory.html#memory-plan) without reading the weights):

- no `--spec` omits MTP/DFlash/DFlash2 weights and state and the optimized proposal head, except
  where the Engine chooses a drafter (Qwen3.8-Flash-Next and Gemma 4 with host experts,
  Qwen4-35B-A3B also with device experts, Mistral 5 Nano with device experts, with host experts
  from Volta on and with disk experts on such cards of at least 30 GiB, Qwen3.8-27B,
  Qwen3.6-35B-A3B and DeepSeek-V4.1 serving one request on one Volta or newer card, [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting)
  serving up to two requests with 7 drafts on one Volta or newer GPU at concurrency 1,
  4 otherwise). See `--spec` below.
- `--spec mtp`, `--spec dflash` (35B-A3B), and `--spec dflash2` (Qwen3.8-27B, Qwen3.6-35B-A3B,
  Qwen3.8-Flash-Next, Qwen4-35B-A3B, Muse Glimmer) load only the selected speculative backend;
- `--spec dspine --draft-model PATH` loads that drafter artifact on the device of the model's head
  and derives its head-write table from the head;
- a speculative backend loads the artifact's optimized proposal head when it stores one, or reads
  its rows from the output head where they are that head's own GGUF rows, unless
  `--full-draft-head` keeps the drafts on the full output head and omits it;
- Vision is disabled by default, omitting its weights and Vision-specific unified-workspace extent;
- `--vision` loads the weights, expands the one Program workspace for Vision encode/handoff, and
  enables image/video input.
- The server keeps the output of the Vision tower in a
  [Vision embedding cache](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache) for later requests.
- For Qwen4 and Flash-Next text requests, the server can keep
  [prefill boundaries fixed](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#stable-prefill) when requests share a prefix.
- The one-request CLI uses root-only context mode, so it does not reserve an extra Device
  checkpoint StateImage or capture a continuation that no later request could consume.

The complete `.ninfer` inventory is still validated. These choices are not lazy loading: an Engine
started without Vision rejects media and cannot enable Vision later. DFlash/DFlash2 and Vision may
be enabled together; these backends apply to generated-text decode after multimodal prefill and does not
accelerate Vision encode. The default speculative and Vision settings produce the smallest resident
profile.

## Structured messages

`--messages` accepts either a non-empty JSON message array or an object containing `messages`
and an optional `tools` array.

```json
[
  {
    "role": "system",
    "content": "Answer concisely."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "image",
        "image": "examples/cli/media/visual_chart.png"
      },
      {
        "type": "text",
        "text": "Describe the chart."
      }
    ]
  }
]
```

Run message files from the repository root when they contain repository-relative media paths:

```bash
./build/apps/ninfer models/qwen3_8_27b.ninfer \
  --messages examples/cli/messages/image_chart.json \
  --max-context 8192 \
  --max-new 128 \
  --kv-dtype int8 \
  --vision \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

Supported roles are `system`, `developer`, `user`, `assistant`, and `tool`.
The selected template formats these roles. The maintained Qwen templates keep system/developer
messages at their input positions.

Message content may be a string or an ordered array containing:

| Content type | Source field | Accepted source |
|---|---|---|
| text | `text` | string |
| image / image_url | `image` or `image_url` | local path, HTTP(S) URL, or base64 data URI |
| video / video_url | `video` or `video_url` | local path, HTTP(S) URL, or base64 data URI |

`image_url` and `video_url` may be strings or objects containing a string `url`. The decoded
formats are listed in [media formats](https://iamwavecut.github.io/ninfer-all/docs/media.html#media-formats). Assistant
history may include `reasoning_content` and `tool_calls`; a tool result uses role `tool` and
`tool_call_id`.

See [`examples/cli/`](https://iamwavecut.github.io/ninfer-all/examples/cli/) for committed text, image, video, mixed-media, thinking,
long-decode, and long-context inputs.

## JSON and JSON Schema output

`--json` constrains output to a JSON object. `--json-schema FILE` constrains it to the supported
JSON Schema subset described in [serving](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output). Thinking defaults off;
an explicit `--reasoning-effort` or `--thinking-budget` retains reasoning before the constrained answer.
The two format flags are mutually exclusive and reject raw output and custom stops. The CLI adds
the requested format/schema to the model's instructions before tokenization. They work with
ordinary, MTP, DFlash and DFlash2 execution.

```bash
./build/apps/ninfer model.ninfer --prompt 'Return the city as JSON' --json --max-new 128
./build/apps/ninfer model.ninfer --prompt 'Return a weather record' --json-schema weather.schema.json --max-new 128
```

Read the reported finish reason: an output/context limit or cancellation can truncate the JSON.
