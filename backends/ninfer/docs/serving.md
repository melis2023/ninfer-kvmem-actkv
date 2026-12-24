# HTTP serving

Start `ninfer-serve` with a [launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) for your model.
The default address is `http://127.0.0.1:8080`. [Check readiness](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#startup-readiness) before sending a request.
For [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), use `configs/nemochonk-nano-host.ini`. Enable `--vision` for image input. Requests can select low, high or max reasoning effort, call tools and, with `--structured-output`, ask for a JSON response format. Video is unavailable.
For [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#endpoints), use its WebSocket or step endpoint.

```bash
ninfer-serve --config configs/bonsai2.5-27b-mtp.ini
```

[Send a first request](https://iamwavecut.github.io/ninfer-all/#quick-start) · [Troubleshoot startup](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html)

## Interfaces and server settings

| Reference | Use this page to |
|---|---|
| [Flash-Next expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) | Limit expert slots on each GPU and interpret the startup memory report. |
| [Model routing and replicas](https://iamwavecut.github.io/ninfer-all/docs/routing.html) | Route requests to different models or run several copies of one model. |
| [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html) | Constrain JSON, match a schema or exclude words and scripts. |
| [Server endpoints](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html) | Check readiness, inspect slots, monitor usage or suspend a model. |
| [OpenAI Chat Completions API](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html) | Send messages, use tools and control reasoning or token probabilities. |
| [Images and video](https://iamwavecut.github.io/ninfer-all/docs/media.html) | Submit media, allow remote URLs and control image reuse. |
| [Text completion and reranking](https://iamwavecut.github.io/ninfer-all/docs/completion.html) | Send a raw prompt, count tokens or rank documents. |
| [Typed decision API](https://iamwavecut.github.io/ninfer-all/docs/decisions.html) | Read probabilities for up to 255 choices per question, rotate and calibrate choices and limit the share that starts a reasoning pass. |
| [OpenAI Responses API](https://iamwavecut.github.io/ninfer-all/docs/responses.html) | Create a response, stream events and continue a conversation. |
| [Anthropic Messages API](https://iamwavecut.github.io/ninfer-all/docs/messages.html) | Pass messages and tools to the Anthropic endpoint. |
| [Grafts and adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html) | Load a prompt prefix or set per-request LoRA scales, including [OpenUncensored edits](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters). |
| [Server command reference](https://iamwavecut.github.io/ninfer-all/docs/server-options.html) | Set startup limits, storage, sampling and network options. |
| [Server logs](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html) | Interpret startup memory, request timing and errors. |
| [Server context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html) | Select a cache tier and control prefix reuse. |
| [Request scheduling](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html) | Plan concurrent work, queue capacity and output limits. |
| [Drafting and vision memory](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html) | Tune MTP drafts, attention windows and vision placement at startup. |

## Start the server

See [CUDA synchronization](https://iamwavecut.github.io/ninfer-all/docs/memory.html#cuda-synchronization) for the shared `NINFER_CUDA_SYNC` setting.
The options can also come from a file: `--config FILE` reads them, the command line overrides the
file, and `configs/` holds one for each [launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html)
([launch configuration files](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files)). A Hugging Face repository,
`OWNER/REPO` or `OWNER/REPO:FILE`, may stand for the artifact's path: the server fetches the file
into the Hub's cache before it starts ([artifacts from the Hub](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#artifacts-from-the-hugging-face-hub)).

```bash
./build/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype rk4v4 \
  --device-state-slots 2 \
  --host-state-slots 8 \
  --host-kv-mib 8192 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

The command uses the official Qwen3.8-27B `groupwise-int` artifact. Each request has a
240,000-token logical ceiling. A shared
240,000-token Main Text KV pool serves admitted requests; either request may use the full capacity
when running alone, and two requests run concurrently when their complete reservations fit.

With `C=2` and two extra Device checkpoint slots, the process owns two active StateImage guarantees
plus a global pool of two Device-resident checkpoints. Eight pinned Host State slots and 8 GiB of
pinned Host KV retain inactive continuations under Device pressure. Active request capacity is two.

`--host-state-slots` and `--host-kv-mib` are independent allocations, so their sum — not
`--host-kv-mib` alone — is the Host RAM the process pins: a Host StateImage costs one
`memory.host_state_image_bytes` regardless of the prefix depth it resumes. `--host-cache-mib N`
replaces both with a single ceiling: the engine sizes the Host state pool from the checkpoint
inventory the capture path creates, `(2 + max-long-anchors-per-continuation) * private
continuations + shared prefixes` images, then, with `--auto-long-anchors` and a nonzero anchor
count, spends the remaining state headroom under the half-budget cap on **more long anchors per
continuation** — up to the count whose re-prefill gap still outweighs one StateImage — re-sizes the
pool for the grown count, gives Host KV the remaining bytes, and refuses to start if that state
footprint would exceed half the budget. A budget therefore never lowers the configured anchor
count, and the count it resolves is the one the frontend grid, the ResourceManager and the Program
all use; without automatic anchoring only client markers and the engine's endpoint and branch
anchors create anchors, so the count stays as configured. Both unit costs and the derived split are reported in the `server_start` memory
ledger.

Other artifacts use the same command shape with their own path. For 35B-A3B DFlash, replace the MTP
selection with `--spec dflash --draft-tokens 7 --lm-head-draft`. Qwen3.8-27B
artifacts with DFlash2 companion weights also support `--spec dflash2 --draft-tokens 7`. DFlash2
accepts draft counts 1..15 and supports the same sampling, concurrency, prefix reuse, and
image/video request surfaces. It may remain combined with
`--vision`.

When `--model-id` is omitted, the server advertises and accepts the artifact's `metadata.name`,
falling back to its architecture name when no name is stored. An explicit `--model-id` is a public
HTTP alias override and does not select or alter model execution.

Vision is disabled by default: its weights and Vision-specific unified-workspace extent are not
allocated, and media requests and token-count requests fail with HTTP 400 `vision_disabled`. Add
`--vision` when the server must accept image or video input. Speculative residency is likewise
frozen by `--spec mtp|dflash|dflash2` and `--draft-tokens`; omitting `--spec` loads no speculative backend,
except for the artifacts that draft by default ([`--spec`](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#server-options); `--spec none` turns that off).
[Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting) with its drafter uses 7 DFlash2 drafts at
`--max-concurrency 1` on a single Volta or newer GPU and 4 on other setups at concurrency 1 or 2; with
GGUF blocks one request takes 1 to 15 drafts, adapting, on Ampere and newer, and 3 on an older GPU.
A selected backend also loads the artifact's optimized proposal head when it stores one
(`--full-draft-head` keeps the full output head instead). DFlash on 35B-A3B and DFlash2 on
Qwen3.8-27B can be combined with `--vision`; each accelerates generated-text decode after multimodal prefill, while Vision encode
and prefill remain outside speculative acceleration. A later request cannot enable a capability
omitted at startup. The artifact need only contain the Text backbone and the optional components
selected for this process.

On Qwen4 and Flash-Next, [`--qsa-indexer-dtype`](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys)
sets the storage format of the sparse-attention index independently of the KV cache.

## Stop the server

Press Ctrl+C twice to stop the server. The first press only shows a prompt on the console's bottom
line, beneath the statistics panel: `Press Ctrl+C again within 5 s to save the prefix cache and
close` (`… to close` without `--prefix-cache-file`). Without an interactive console, the prompt is
logged as a warning. A second press within those 5 seconds stops the server; otherwise the prompt
disappears and serving continues. Ctrl+Break (also what a parent process sends with
`GenerateConsoleCtrlEvent`), closing the console window and `SIGTERM` stop at once.

Stopping refuses new connections, and every running and queued request ends with an HTTP 503
`service_unavailable` error, or an error event on a stream that has already started. The Engine
then saves the prefix cache when `--prefix-cache-file` is set, while the bottom line shows
`Closing: saving the prefix cache | Press Ctrl+C again to exit without saving`. The process exits
after logging `server stopped` and the save result. One more Ctrl+C during the stop exits at once
(exit code 130) without saving: an unfinished save stops, its temporary file is deleted, and the
previous file is kept. Ctrl+C with console text selected only copies the text. Windows ends the
process about 5 seconds after its console window is closed, so stop with Ctrl+C when a large Host
tier must be saved. Before the server is ready, one Ctrl+C ends startup at once.

With `--admin-token TOKEN` the same stop is reachable over HTTP as `POST /shutdown`, a route
that exists only while the token is set -- without it the port answers 404. The request carries
`TOKEN` as a bearer or `x-api-key` header, and with `--api-key` set it carries that key too, since
the route is an API route: the engine key as the bearer, the token as `x-api-key`:

```bash
curl -X POST http://127.0.0.1:8080/shutdown \
  -H 'Authorization: Bearer local-secret' \
  -H 'x-api-key: stop-token'
```

A wrong or missing token is a 401. A correct one is acknowledged with 202 and
`{"status":"stopping",...}`; the stop itself runs moments later, off the request's own thread,
because stopping closes the listener that would flush the response. From then on it is the stop
above: new connections are refused, every running and queued request ends with a 503, the prefix
cache saves when `--prefix-cache-file` is set, and the process exits after the save. A repeated
request finds the route already gone, and one more Ctrl+C during the stop exits at once without
saving, as with the console stop. The route is not on `--stats-port`, and like every route it
answers 503 `model_loading` while the model is still loading.

An Engine-wide failure (an error the Engine's worker cannot attribute to one request) fails every
queued request and refuses every new one, and the Engine never recovers from it. A single-model
server then stops on its own and exits with status 2, distinct from startup failures (1), so a
supervisor such as a container restart policy reloads the model instead of keeping a dead endpoint
up. A router instead unloads the failed model once its requests are gone and reports it as failed in
`GET /models`; its next request loads it again.

A device that stops finishing work raises no CUDA error: a thread that waits for it stays in the
driver, while `/health` and the other endpoints keep answering. The process watches for this in two
ways, each with a limit of 120 s while no host service of the device (host or disk experts, the CPU
share of expert products) answers it:

- Every thread's waits for the device. A wait past the limit prints
  `ninfer: the <name> (thread <TID>) has waited <N> s for CUDA device <D> (<wait>) ...` on stderr;
  a thread without a name, such as the startup thread that loads the model, is `thread <TID>`.
- Every device in use. Every 5 s the process copies 4 bytes to the device, runs a one-thread
  kernel and copies the word back, on a stream of its own. A probe past the limit prints
  `ninfer: CUDA device <D> has not finished a probe ...`. This also covers a device that no thread
  waits for, such as one whose thread is held inside a kernel launch or a copy from pageable memory.
  The probe does not see one stream stop while the device still runs the others; the waits do.
  The probes end 30 s after the last wait for the device and start again when a request arrives.
  An idle server therefore lets a GeForce card drop its clocks: an RTX 3090 that holds
  Qwen4-35B-A3B or Gemma 4 26B-A4B goes from about 95 W to 16 W within a minute. A device that
  stops while the server is idle is found at the next request.

Either message is followed by `abort()`, as on a CUDA error: the process ends with `SIGABRT`, or,
as a container's PID 1, which ignores its own `SIGABRT`, with the fault glibc's `abort()` raises
next (a general-protection fault in libc on x86-64). Only a new process recovers the device, so run
the server under a supervisor that restarts it, such as a container restart policy. Time the process
stands still (a stop signal, a debugger, a paused container) does not count toward the limit.
[`NINFER_DEVICE_STALL_SECONDS`](https://iamwavecut.github.io/ninfer-all/docs/memory.html#device-stall-watch) changes the limit or turns both watches
off.

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic
`x-api-key` header. `GET /health` and CORS preflight requests remain unauthenticated; `GET /v1/load`,
`GET /stats` and `GET /metrics` require the key, on `--stats-port` too. Registered, `POST /shutdown`
requires the key like every API route, and its own `--admin-token` on top of it (see
[Stop the server](#stop-the-server)).

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

`--cors` adds permissive browser CORS headers. It is disabled by default. A preflight's
`Access-Control-Request-Headers` are allowed on top of the fixed list, so browser clients that send
their own headers (a WebUI's `x-conversation-id`) pass the preflight.

After the listening line, startup prints the URLs to open: the API base (`/v1`) and the WebUI when
one is served. A wildcard bind address (`0.0.0.0`, `::`) is announced through loopback, since a
browser does not accept it as a destination.

## Active LoRA adapters

When the selected model has [LoRA adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html)
loaded, the server sends `X-NInfer-LoRA` on generation responses for Chat Completions,
Responses, Anthropic Messages, text completions and llama.cpp completion.
Read the HTTP header once, including for a stream. The JSON array lists the adapters
with nonzero scales in load order.

```http
X-NInfer-LoRA: [{"id":0,"name":"Muse-Glimmer-1.5-30B-OpenUncensored.gguf","scale":1.0,"source":"default"}]
```

Each entry gives the adapter ID, filename without directories, effective scale and source.
`default` means the request inherited the server settings. `request` means the request supplied
its own list. If an ID occurs more than once, its last scale wins. The header value is `[]`
when all loaded adapters are off, including after `"lora": []`. The server omits the header
when the model has no external LoRA adapters. An embedded ablation has no adapter ID.
