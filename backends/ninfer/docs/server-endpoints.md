# Server endpoints

Check readiness, inspect slots, monitor usage or suspend a model.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | process health and build version (see [Server version](#server-version)) |
| `GET /v1/load` | serving capacity, current load, and monotonic token counters (see [Load](#load)) |
| `GET /metrics` | Prometheus text with llama.cpp's `--metrics` series plus NInfer's (see [Metrics](#metrics)) |
| `GET /stats` | the `/v1/load` snapshot plus the ingress peak and every Engine counter since startup (see [Stats](#stats)) |
| `GET /slots` | per-cell occupancy of the private context cache (see [Slots](#slots)) |
| `POST /slots/{id}?action=save\|restore\|erase` | save a retained session to a file, restore one, or evict one (see [Slots](#slots)) |
| `POST /v1/cache/clear` | forget every earlier prompt (see [Clear the cache](#clear-the-cache)) |
| `POST /shutdown` | the graceful stop with the Ctrl+Break semantics; registered only when `--admin-token` is set, on the main listener (see [Stop the server](https://iamwavecut.github.io/ninfer-all/docs/serving.html#stop-the-server)) |
| `GET /props` | llama.cpp-shaped server properties: default sampling, context, lanes, modalities (see [Props](#props)) |
| `GET /lora-adapters` | the loaded LoRA adapters with their ids and startup scales (see [LoRA adapters and control vectors](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors)) |
| `GET /v1` | endpoint index for the announced API base: the model alias and this table |
| `GET /v1/models` | configured OpenAI model alias, effective context limit (`max_model_len`, also as `context_window` and `context_length`), input modalities (`modalities.vision` and an OpenRouter-style `architecture`), and a llama.cpp-compatible `meta` object (see [Models](#models)) |
| `GET /v1/models/{id}` | lookup of the configured alias with the same fields |
| `GET /v1/models/{id}/residency` | whether the model is resident or suspended, what a suspend releases and holds (see [Model suspend](#model-suspend)) |
| `POST /v1/models/{id}/suspend`, `POST /v1/models/{id}/resume` | give the model's device memory back while idle, and take it again (`--model-suspend`) |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/completions` | OpenAI legacy completion of a raw prompt (see [Raw-prompt completion](https://iamwavecut.github.io/ninfer-all/docs/completion.html#raw-prompt-completion-and-the-tokenizer)) |
| `POST /completion`, `POST /completions` | llama.cpp's native completion of a raw prompt |
| `POST /tokenize`, `POST /detokenize` | the model's tokenizer, in llama.cpp's shape |
| `POST /apply-template` | the prompt a chat request renders to, as text, without generation |
| `POST /v1/rerank`, `POST /rerank` (and `/reranking`) | documents ranked by relevance to a query, scored by the model (see [Rerank](https://iamwavecut.github.io/ninfer-all/docs/completion.html#rerank)) |
| `POST /v1/systemone` | typed questions about a state answered by the model, TypeSafe's System One API (see [Typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions)) |
| `POST /v1/decisions` | the same reads in OpenAI's Decisions API shape |
| `POST /v1/decide` | AnyJev single and batch typed decisions with shared-prefix batching (see [AnyJev compatibility](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#anyjev-compatibility)) |
| `GET /v1/stats` | AnyJev decision escalation counters (`decisions`, `escalated`, `cot_share`; `GET /stats` unchanged) |
| `GET /models`, `POST /models/load\|unload\|sleep`, `GET /models/sse` | llama.cpp's router API: the catalog and its lifecycle (see [Several models](https://iamwavecut.github.io/ninfer-all/docs/routing.html#several-models-router)) |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |
| `POST /v1/answer_now` | end a running reply's thinking now; the reply answers in the same response (see [Answer now](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#answer-now)) |

Anthropic SDKs append `/v1/messages` to their base URL, so their base URL is
`http://127.0.0.1:8080`, while OpenAI SDKs take `http://127.0.0.1:8080/v1`. A client given the
OpenAI-style base URL requests `/v1/v1/...`; every `/v1/...` path above also answers under that
doubled prefix, with the same behavior, errors, request IDs, and log endpoint names.

Every OpenAI-compatible response carries a unique `x-request-id` header, including streaming and
error responses. Anthropic endpoints use their separate `request-id` contract.

All three generation SSE endpoints emit the standard `: keep-alive` comment after five seconds
without a protocol event. The comment is transport-only: SSE clients ignore it, and it does not
change generated text, event ordering, usage, stored Responses, or request logs. Anthropic Messages
follows each comment with the protocol's `ping` event, which clients skip: a client that abandons a
request whose first event is late does not count comments, so a queued or long-prefilling request
would otherwise be dropped by it. Accepted connections also use TCP keepalive and a 15-second
retransmission limit (`TCP_USER_TIMEOUT` on Linux, `TCP_MAXRTMS` on Windows); together with the
heartbeat,
a dead or unacknowledging peer is normally cancelled within about 20 seconds, including while the
request is waiting or prefilling. A peer whose TCP stack remains connected and acknowledges data
cannot be distinguished from a reading application; proxies must close their upstream NInfer
connection when the downstream client disappears.

The HTTP transport is thread-per-connection, and a worker stays with a connection for its whole
life, including the idle window between keep-alive requests. The pool therefore reserves one base
worker per admissible request (`max_concurrency + max_pending_requests + 1`) and grows on demand up
to 64 further workers for connections that are merely open; the extra workers retire once idle.
Without that headroom a client-side connection pool of otherwise idle sockets occupies every worker
and the server accepts real requests strictly one at a time.

### Props

`GET /props` serves clients that discover a llama.cpp server, such as llama.cpp's WebUI. It is
read-only and fills only the llama.cpp fields NInfer can state truthfully:

```json
{"default_generation_settings": {"n_ctx": 65536, "speculative": false,
   "params": {"n_predict": -1, "max_tokens": -1, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
              "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": -1}},
 "total_slots": 1, "model_alias": "qwen3.8-27b", "model_path": "models/qwen3_8_27b.ninfer",
 "modalities": {"vision": false, "audio": false}, "build_info": "ninfer 2026-10-25.1+2026-10-25.1-5-gb3402a6fd (nvcc 13.4.92, 120a)",
 "endpoint_slots": true, "endpoint_props": true, "endpoint_metrics": true,
 "cors_proxy_enabled": false}
```

`n_ctx` is `--max-context` and `total_slots` is `--max-concurrency`. `n_predict` and its alias
`max_tokens` are the [default output limit](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#default-output-limit): `-1`, llama.cpp's "no fixed
cap", when it is derived per request from the prompt and lane share, or the `--default-max-tokens`
cap. The sampler is the loaded model's preset for the default thinking mode (thinking unless
`--no-thinking`) under the process sampling flags and `--greedy`; request fields still override it
per request. `seed` is `--seed`, or `-1` when requests draw a fresh random seed. `model_alias` is the
public model id and `model_path` the artifact path the server was started with.
`cors_proxy_enabled` reports `--webui-mcp-proxy` (see [WebUI](#webui)). `build_info` is
`ninfer <version> (<toolchain>)` (see [Server version](#server-version)). There is no `chat_template` or writable
`POST /props`.

### Server version

The running build is reported from one string, `<version>+<build id>`: `ninfer-serve --version`
and `ninfer --version` print it and exit without loading a model; `GET /health` returns it as
`{"status": "ok", "version": "2026-10-25.1+2026-10-25.1-5-gb3402a6fd"}`; every response,
the `503` during model load and `401` failures included, carries it in an `X-NInfer-Version`
header; and the startup log, the `server_start` record and `/props` `build_info` include it.
`--version`, the startup log line `build ...` and `build_info` add the build's toolchain in
parentheses: the CUDA compiler release and the architectures, for example
`(nvcc 13.4.92, 75 80 86 89 120a)`. The same sources can compile wrong with another nvcc release
([toolkit gates](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#cuda-toolkits)), so a report needs both. A portable release
package's launcher prints only the version; its archive name carries the toolkit.
The version is the build's release tag (`YYYY-MM-DD.N`): a published release reports the tag it is
released under; any other build reports the release tag at or before its commit, or `untagged` when
its checkout has no tags. The build id is `git describe --always --tags` of
the compiled tree with `-dirty` when its product sources differ from `HEAD`, or the
`NINFER_BUILD_ID` environment variable of the build when it is set, as on rented build hosts that
compile a snapshot without git metadata.

### Startup readiness

The server binds its port and starts accepting connections before the Engine has loaded weights
and finished warmup, so a port clash is reported in milliseconds rather than after loading. On
Linux the listener sets `SO_REUSEADDR` beside cpp-httplib's `SO_REUSEPORT`, so connections left in
`TIME_WAIT` by a stopped NInfer, or by another server that sets only `SO_REUSEADDR` (llama.cpp,
uvicorn), do not block the next bind of the port for about a minute. Every
route -- including `/health`, `OPTIONS`, and requests that would otherwise be unauthenticated --
answers `503` with `Retry-After: 2` until warmup completes, in the target's own error shape:

```json
{"error":{"message":"The model is still loading. Retry shortly.","type":"service_unavailable","code":"model_loading"}}
```

`POST /v1/messages` and `/v1/messages/count_tokens` receive the Anthropic envelope instead, with a
`request_id` field and a `request-id` header, matching every other error response on those
endpoints:

```json
{"type":"error","error":{"type":"api_error","message":"The model is still loading. Retry shortly."},"request_id":"req_..."}
```

A readiness probe should poll `GET /health` (or any endpoint) and expect `503` until the model is
ready rather than treating an accepted TCP connection as a signal of readiness.

After startup, a worker out-of-memory failure (and, with `--recover-invariant-failures`, a broken
internal invariant) fails only the requests that were running or being admitted, waits for the
device, releases and if necessary rebuilds the context cache, and keeps serving the queue. A read of
the model's files that fails (disk experts, n-gram or Engram rows) likewise fails only the running
requests, with `unavailable`, in every family that reads them while it serves. Non-finite logits (a
token the sampler cannot name) end only the request whose row produced them, with an HTTP 500
`numerical_failure` error or an error event on a started stream, and the other requests continue. A NaN that reaches a MoE router first (an
overflowed hidden state) still selects distinct experts in range, so it travels on to the logits
instead of faulting the device. When non-finite logits appear at the end of a prompt, a
Qwen3.5-core model takes the out-of-memory recovery (nothing vouches for what that pass cached), and
the other families drop the stored prefixes of that prompt. Each
recovery is counted as a top-level `engine_recoveries` counter on the request log's `throughput`
event and as `ninfer:engine_recoveries_total` on [Metrics](#metrics). `GET /health` turns `503` for
good after any other worker failure, when a recovery cannot complete, or after eight recoveries in
a row (no work unit completing between them and less than 30 seconds apart), and then the server
needs a restart. Every worker failure is logged with its exception text: as a warning when the
Engine recovers, as an error when it stops serving.

### Load

`GET /v1/load` is a cheap, pollable snapshot for load balancers and gateways that schedule across
several servers. It requires the API key when one is configured, answers `503 model_loading` until
warmup completes like every other route, and reads only the Engine's already-published runtime
counters and the ingress count, so polling it does not wait on or delay the GPU executor.

```bash
curl http://127.0.0.1:8080/v1/load -H 'Authorization: Bearer local-secret'
```

```json
{
  "object": "ninfer.load",
  "model": "qwen3.8-27b",
  "uptime_seconds": 812.4,
  "capacity": {"max_concurrency": 4, "max_pending_requests": 32, "max_admitted_requests": 36,
               "max_context": 65536, "kv_capacity_tokens": 131072, "kv_capacity_pages": 2048,
               "kv_page_tokens": 64, "device_state_slots": 8, "host_state_slots": 24,
               "host_kv_bytes": 17179869184},
  "requests": {"admitted": 6, "running": 4, "prefilling": 1, "decode_ready": 3, "waiting": 2,
               "materializing": 0},
  "occupancy": {"device_main_kv_pages": 1500, "device_main_kv_tokens": 96000,
                "device_state_slots": 5, "host_state_slots": 7, "host_kv_bytes": 2147483648},
  "counters": {"computed_prefill_tokens": 48200113, "committed_decode_tokens": 6120452,
               "reused_prompt_tokens": 30911840, "decode_rounds": 861307,
               "decode_row_rounds": 2448180, "shared_prefill_passes": 5120,
               "shared_prefill_requests": 14830}
}
```

- `uptime_seconds` counts from the moment the server became ready, not from process start.
- `capacity` is fixed once the Engine is ready. `max_admitted_requests` is
  `max_concurrency + max_pending_requests`, the ingress bound described in
  [Execution behavior](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior); `kv_capacity_tokens` is the resolved page-aligned Main
  KV pool and `kv_page_tokens` its page size. An Engine without KV pages (every family but the
  Qwen3.5-core models; `kv_capacity_pages` 0) gives each sequence a cache of `max_context` positions,
  so its `kv_capacity_tokens` is `max_context` times `max_concurrency`. With `--kv-page-budget` such
  a family reports the pool's pages here, but no occupied pages or tokens under `occupancy`.
- For the Qwen3.5 prefix tree, `occupancy.host_state_slots` counts host state images,
  including pending writes. `occupancy.host_kv_bytes` counts KV blocks and partial pages.
  With separate limits, each capacity covers only its own pool. With one shared budget,
  each capacity is the maximum if the other pool is empty. Do not add these maxima.
- `requests.admitted` counts requests holding ingress capacity, from preparation until the response
  is released; a new generation request is rejected with `server_overloaded` (HTTP 429, or 529 on
  Anthropic endpoints, with [`Retry-After`](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior)) when it would exceed
  `max_admitted_requests`. `running` counts occupied execution lanes (at most
  `max_concurrency`), of which `prefilling` are the lanes that own a staged prefill and
  `decode_ready` the lanes in the decode batch. `waiting` counts requests submitted to the Engine
  FIFO that have not been admitted to a lane, including those held back until their KV entitlement
  fits.
- `occupancy` reports current Main KV pages (and tokens), Device and Host StateImage slots, and Host
  KV bytes in use. Main KV occupancy includes retained reusable prefixes, which the resource planner
  may evict under pressure, so a full pool does not by itself mean new requests will wait. The
  families other than the Qwen3.5-core models have StateImage slots of 0, and their
  `device_main_kv_tokens` is the sum of their sequences' cached lengths, a retained conversation's
  included. They keep their device KV without pages (`kv_capacity_pages` 0) unless
  `--kv-page-budget` gives them a pool; `device_main_kv_pages` then counts the pages their sequences
  hold, those granted to a request and not yet written included.
- `counters` are monotonic since startup; derive rates by differencing two polls.
  `computed_prefill_tokens` excludes prefix-reused prompt tokens (reported separately in
  `reused_prompt_tokens`). `committed_decode_tokens` counts tokens committed by decode rounds and
  excludes each request's first token, which prefill emits; with speculative decoding a round commits
  several tokens per row. `decode_row_rounds` is the sum of decode batch sizes over `decode_rounds`.
  `shared_prefill_passes` counts prefill passes that computed prompt steps of several requests at
  once (a Qwen3.5-core model's last chunks, or the next steps of text prompts on Gemma 4, Flint,
  Inkling 2 and DeepSeek-V4.1), and `shared_prefill_requests` the requests in those passes.
- Gauges and counters come from the snapshot the Engine publishes at execution boundaries, so they
  can trail the instant of the poll by up to one boundary.

### Stats

`GET /stats` is the `/v1/load` report (`object` `ninfer.stats`) with `requests.peak_admitted`, the
most requests admitted at once since startup, and the Engine's counters since startup in the shape of
the request log's `throughput` record (see [Structured request log](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html#structured-request-log)):
`tokens`, `throughput_tokens_per_second` averaged over the uptime, `scheduler`, `decode_batch`,
`host_work` and the `context_cache` counters and gauges, and for Qwen3.8-Flash-Next the
`ngram_table` reads (the block appears after the first row read) and, with host or disk experts,
the `experts` counters. `queue` holds `depth`, the number of
requests waiting for admission, and `entries`: the first 16 of them in submission order, each with
its Engine `request_id`, `position` and `wait_seconds`, refreshed at least once a second while
requests wait. It needs the API key like `/v1/load` and, like it, reads only published snapshots.
Dashboards poll it, or the same route on `--stats-port`.

### Model suspend

With `--model-suspend`, an idle server can give its device memory back to the GPU without exiting
and take it again later, for instance to let another program use the card for a while. Every device
allocation the model owns -- weights, KV cache and recurrent state, workspace, on every device of a
`--devices` split -- sits at a fixed address whose physical memory a suspend releases; the CUDA
Graphs, block tables and Host caches stay as they are. A resume maps fresh memory at the same
addresses, uploads the weights and copies the retained state back, so conversations retained before
the suspend reuse their prefixes afterwards exactly as before. It needs CUDA virtual memory
management on every device and cannot be combined with `--wddm-evictable-budget`. The other
families have no suspend and refuse the flag at startup, except where a
[router](https://iamwavecut.github.io/ninfer-all/docs/routing.html#several-models-router) gives it to all its models.

```bash
curl -X POST http://127.0.0.1:8080/v1/models/qwen3.8-27b/suspend -d '{}'
curl -X POST http://127.0.0.1:8080/v1/models/qwen3.8-27b/suspend -d '{"auto_resume": false}'
curl http://127.0.0.1:8080/v1/models/qwen3.8-27b/residency
curl -X POST http://127.0.0.1:8080/v1/models/qwen3.8-27b/resume -d '{}'
```

A suspend runs only while nothing is queued, admitted or running and answers
`409 model_busy` otherwise; it never cancels work. While suspended nothing executes. With
`auto_resume` (the default, `--no-auto-resume` changes it, a suspend body may override it), the next
generation request resumes the model and then runs, its wait counting toward the queue timeout;
without it requests fail with `503` and `GET /health` reports the server unavailable. A failed
resume (the device no longer has the memory, say) fails the requests waiting on it, leaves the
model suspended with its state intact and reports `last_error`; the next request or `resume`
retries. Session save, restore and erase resume the model first, under the same rule. Stopping a
suspended server, or unloading a sleeping model of a [router](https://iamwavecut.github.io/ninfer-all/docs/routing.html),
writes the prefix cache file (`--prefix-cache-file`) from host memory and leaves the GPU alone. With
the disk tier (`--disk-kv-path`) the stop resumes the model when `auto_resume` is set; otherwise it
exits without saving what only the device held.

| Option | Effect |
|---|---|
| `--suspend-snapshot pageable` | default: the retained state goes to ordinary host memory allocated at suspend, sized to what is live (free KV pages are skipped), and freed after the resume |
| `--suspend-snapshot pinned` | a page-locked block sized for the whole persistent state is reserved at startup and kept: transfers at full bus speed, that much host memory for the life of the server |
| `--suspend-weights artifact` | default: a resume reads the weights again from the artifact, whose files the server keeps open |
| `--suspend-weights host` | a suspend copies the weights to host memory (in the snapshot memory): as much host memory as the weights while suspended, resume at bus speed |

`GET /v1/models/{id}/residency` returns `state` (`resident` or `suspended`), `auto_resume`,
`releasable_device_bytes`, `host_snapshot_bytes` and `host_reserved_bytes`, the suspend and resume
counts, the last of each with its duration and the bytes it moved (`state_bytes`, `weight_bytes`,
`artifact_read_bytes`), and `last_error`. Suspend and resume answer with the same object.

### Slots

A slot identifies a conversation. In the prefix tree the slot refers to its checkpoints
without copying KV. There is one public slot per lane by default. With an explicit
`--max-private-continuations` limit the tree can keep more slots than active lanes.
A continued conversation can reuse its slot. A new one takes an empty slot or replaces
an inactive session.
`GET /slots` reads only published state and does not wait on the GPU.

```json
[{"id": 0, "is_processing": false, "retained": true, "session_digest": "8c3f1e0a7b2d4c19",
  "checkpoints": [{"frontier": 1812, "session_digest": "51d0..."},
                  {"frontier": 2409, "session_digest": "e27a90c4d15b3f68"}],
  "n_ctx": 131072, "n_prompt_tokens": 2410, "n_prompt_tokens_cache": 2410, "speculative": true}]
```

A retained slot reports the session depth as both token counts, its session digest (FNV-1a 64 of
the token ids, 16 hex characters) and the checkpoints a later request can resume from, each with the
digest of its prefix. The endpoint checkpoint sits at the executed frontier, which is usually one
token short of the session: the last sampled token is recorded but not yet in the KV or the
recurrent state, so the next turn executes it first. A slot an
active request will publish into reports `is_processing` with that request's prompt and reused
tokens. Chat Completions responses carry the slot and digest a finished session was retained under
as top-level `id_slot` and `session_digest`, on the aggregate response and on the final streamed
chunk that carries timings.

With `--slot-save-path DIR`, `POST /slots/{id}?action=...` persists sessions across restarts and
evictions. Without it the route answers `501 slot_persistence_disabled`.

| Action | Body | Response |
|---|---|---|
| `save` | `{"filename": NAME, "if_digest": DIGEST?}` | `id_slot`, `filename`, `n_saved` tokens, `n_written` bytes, `session_digest`, `timings.save_ms` |
| `restore` | `{"filename": NAME}` | `id_slot`, `filename`, `n_restored` tokens, `n_read` bytes, `session_digest`, `timings.restore_ms` |
| `erase` | `{"if_digest": DIGEST?}` | `id_slot`, `n_erased` tokens (0 for an empty slot) |

`NAME` is 1-128 characters of `[A-Za-z0-9._-]`, may not start or end with a dot, and may not be a
Windows device name; files live directly in `DIR`. Names are case-insensitive: the server stores and
reports them lowercase, so one file never has two names. `if_digest` makes save or erase conditional on the slot
still holding that session, checked atomically with the operation. Restore replaces whatever the
slot held and makes the restored session an ordinary cache entry that any request with a matching
prefix reuses, including from its checkpoints. A snapshot restores only on a server with the same
model artifact, weight formats, KV dtype, speculative backend, draft tokens and draft head; DFlash
servers do not support persistence.

The server writes the bytes to a temporary
name and renamed, and end with their length and a checksum, which restore verifies before it
allocates anything. Up to eight threads copy, hash and read a deep session's bytes. A save returns
once the operating system has the file in its page cache, before the drive does.

With prefix reuse enabled, the default Qwen3.5 hybrid cache reports one slot per execution
lane. While a request runs, the slot lists the prompt and reused token counts. When the request
publishes an endpoint, the slot reports the session digest and its surviving checkpoints.
The reply includes the slot and digest only for a retained endpoint. A short continuation may
reuse an earlier checkpoint without publishing one. The slot then has no retained session.
Reassigning the lane or evicting the endpoint clears the association. Reading the slot neither
pins cache pages nor counts as a cache hit.

With `--slot-save-path`, the hybrid cache keeps endpoints even for short replies. A file
contains the session tokens, full blocks once, and the surviving checkpoints with their
partial pages. Save needs temporary RAM for one file image. Restore shares matching blocks
and checkpoints. With a host tier, the missing pages must fit there.
With `--host-cache-mib 0`, the device must have enough pages and snapshot slots.
The transfer uses temporary RAM for one page or one state image.
Save reads any device-only pages directly into the file image. Keep the same build, artifact path and
modification time, adapters and execution settings. Erase removes the slot association and
its exclusive checkpoints. Other branches can still reuse shared pages.

Use release `2026-12-31.6` for old catalog files. The server refuses to restore or overwrite these files.
Slot files require prefix reuse. The disk tier (`--disk-kv-path`) uses the prompt digest
to identify evicted conversations.

On every family but the Qwen3.5-core models a slot is one of the Engine's `--max-concurrency`
sequences, and its session what the sequence holds once no request runs
on it.
A save copies the session into the [context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families) and
writes its images to the file: its checkpoint (where a next turn that renders the last reply again
resumes) and its end. A restore reads them back into the cache and the end into the sequence, so
the next turn resumes as it would have on the live server. A file restores only on a server of the
same artifact, KV format and drafter, and ends with a checksum that restore verifies first; the
host cache (`--host-cache-mib`) must hold its images, and keeps them while the file is written.
These families refuse `--auto-save-evicted` at startup.

Saves and restores of a session of about 61,000 tokens on one RTX 3090, three of each in two server
runs, the file in a page cache with room for it (EPYC 7543, PCIe 4.0 x8, CUDA 13.4):

| Session | File | Save | Restore |
|---|---|---|---|
| Qwen3.8-27B, BF16 KV | 4.31 GiB | 1.1-1.7 s | 1.0-1.1 s |
| Qwen4-35B-A3B UD-IQ4_XS, BF16 KV | 2.85 GiB | 0.5-1.1 s | 0.8-1.0 s |

The next turn after a restore reuses the saved tokens and returns the same text as on the server
that saved them.

Errors: `409 slot_busy` while the slot or any context-cache transaction is in use (retry),
`409 slot_session_mismatch` for a failed `if_digest`, `400 invalid_slot`, `invalid_action`,
`invalid_filename`, `400 slot_save_failed`/`slot_restore_failed` for a missing, corrupt or
incompatible file or a slot with nothing to save, and `503 service_unavailable` while the server
stops or the model is suspended, or when the driver has no memory for the session's copy (retry).
A failed restore leaves the slot empty.

With `--auto-save-evicted`, a session last saved to or restored from a file is written back to that
file, on a background thread, before an involuntary eviction destroys it, whether a request or
another session's restore takes its room. Continuing the conversation keeps the binding, so the file
tracks its newest turn. The hybrid cache follows an exact continuation from a bound
endpoint, including its last sampled token. Reassigning the lane or evicting its endpoint
writes the session only if it grew. An explicit erase never writes.
A spill never replaces a file with a shallower copy of the session than the last save or restore
recorded, and at most two spills wait for the writer. An explicit save, restore or erase of a file
supersedes every spill of it still waiting (a restore first writes the waiting spills of the file it
reads, so it reads the newest state). The operational log reports each spill, skip or failure.

Snapshots are uncompressed. Besides its KV pages, a session stores one recurrent-state image per
checkpoint it retains (endpoint, rewrite checkpoint, long anchors), about 150 MB each on the 27B, so
even a short session is a few hundred MB: a 39-token Qwen3.8-27B session takes 295 MiB.

### Clear the cache

`POST /v1/cache/clear` makes the model forget every earlier prompt: retained sessions, checkpoints
and cached prefixes on the GPUs, in host memory and in the disk tier (`--disk-kv-path`), prepared
images, the tokens of earlier replies, and the answers kept for repeated reads. The next request reads its whole prompt, as after a
start. Saved session files, stored Responses and the weights stay, and so does the startup's reserved
memory. The body is empty or `{}`, and `?model=` names one of several models. The answer is
`{"model": ID, "cleared": true}`, or `409 cache_busy` while a request runs; requests that wait in
the queue start afterwards.

### Metrics

`GET /metrics` serves the Prometheus text format, also on `--stats-port`. Like `/v1/load` it
requires the API key when one is configured and reads only already-published counters. The
`llamacpp:` series keep the names and meanings of llama.cpp's `--metrics`, so dashboards and
autoscalers built for it read this server unchanged. Token and time counters come from the Engine's
per-unit totals (every executed prefill unit and decode round, whichever request it served), so
they advance during a long request rather than at its completion, and their ratio is a real rate.

| Series | Type | Meaning |
|---|---|---|
| `llamacpp:prompt_tokens_total` | counter | prompt tokens computed by prefill; prefix-cache hits excluded |
| `llamacpp:prompt_seconds_total` | counter | prefill execution time |
| `llamacpp:tokens_predicted_total` | counter | tokens committed by decode rounds |
| `llamacpp:tokens_predicted_seconds_total` | counter | decode execution time |
| `llamacpp:prompt_tokens_seconds` | gauge | prompt tokens over prefill seconds |
| `llamacpp:predicted_tokens_seconds` | gauge | decoded tokens over decode seconds |
| `llamacpp:n_decode_total` | counter | decode rounds executed |
| `llamacpp:n_busy_slots_per_decode` | gauge | average requests per decode round |
| `llamacpp:kv_cache_usage_ratio` | gauge | occupied share of the device KV cache: pages over the pool's pages, or for an Engine without KV pages its tokens over `kv_capacity_tokens` |
| `llamacpp:kv_cache_tokens` | gauge | tokens held in the device KV cache, a retained conversation's included |
| `llamacpp:requests_processing` | gauge | requests holding an execution lane |
| `llamacpp:requests_deferred` | gauge | requests waiting for admission |
| `ninfer:requests_total` | counter | requests completed with an outcome |
| `ninfer:requests_failed_total` | counter | accepted requests that ended in an error |
| `ninfer:requests_rejected_total` | counter | generation requests rejected during preparation, one per `request_rejected` request-log event: overload, invalid or oversized prompt or media. Unparseable and oversized (413) HTTP bodies are not counted; failures after acceptance, including a queue timeout after submission, count in `requests_failed_total` |
| `ninfer:requests_admitted` | gauge | requests holding server ingress capacity, in any phase |
| `ninfer:prefix_cache_hit_tokens_total` | counter | prompt tokens of completed requests served from a cached prefix |
| `ninfer:reused_prompt_tokens_total` | counter | prompt tokens restored from the context cache instead of prefilled |
| `ninfer:draft_tokens_total` | counter | speculative draft tokens proposed for completed requests |
| `ninfer:draft_accepted_tokens_total` | counter | speculative draft tokens accepted for completed requests |
| `ninfer:bad_words_rewinds_total` | counter | [banned-word](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words) rewinds of completed requests |
| `ninfer:bad_words_dropped_tokens_total` | counter | generated tokens those rewinds dropped |
| `ninfer:bad_words_rewind_seconds_total` | counter | delay those rewinds added to their replies, in seconds |
| `ninfer:context_cache_exhausted_requests_total` | counter | requests failed because the context cache had no placement for them |
| `ninfer:engine_recoveries_total` | counter | host-side worker failures the Engine survived instead of latching unavailable |
| `ninfer:uptime_seconds` | gauge | seconds since the Engine became ready |
| `ninfer:waiting_cancelled_requests_total` | counter | requests the client cancelled while they waited for admission (Qwen3.5 cores, as are the five series below) |
| `ninfer:waiting_expired_requests_total` | counter | requests that reached `--pending-timeout-ms` before admission |
| `ninfer:waiting_abandoned_seconds_total` | counter | time those cancelled and expired requests had waited |
| `ninfer:cancelled_prefills_total` | counter | requests cancelled while their prompt prefilled |
| `ninfer:cancelled_prefill_computed_tokens_total` | counter | prompt tokens those requests had computed |
| `ninfer:cancelled_prefills_salvaged_total` | counter | cancelled prefills the context cache kept, at the point they reached or at their deepest anchor, so the retry resumes there |
| `ninfer:paced_prefill_steps_total` | counter | prefill steps `--prefill-stall-budget-ms` cut short while another stream generated |
| `ninfer:paced_prefill_deferred_tokens_total` | counter | prompt tokens those steps left to later steps |
| `ninfer:kv_lease_reclaimed_extensions_total` | counter | `--kv-lease-growth` windows extended after retained cache was released for them |
| `ninfer:kv_lease_cut_requests_total` | counter | requests whose `--kv-lease-growth` window could not grow and that nothing could be parked for, so the answer ended with `finish_reason=length` before its `max_tokens` |
| `ninfer:kv_lease_parked_requests_total` | counter | requests [parked](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#parking) because a `--kv-lease-growth` window could not grow: the sequence ended and the request queued again where it stood (a request parked twice counts twice) |
| `ninfer:parked_requests` | gauge | parked requests waiting in the queue to resume |
| `ninfer:context_selections_total{source}` | counter | admissions by the context-cache source they started from: `root` (a miss, prefilled from token zero), `private_endpoint`, `private_turn_closure`, `private_response_replay`, `private_long_anchor`, `shared_stable_prefix`; the hit rate is 1 - root / all |
| `ninfer:context_pressure_events_total{event}` | counter | what pressure planning did to inactive owners: `private_owner_evicted`, `private_owner_degraded`, `shared_owner_evicted`, `shared_owner_degraded`, `checkpoint_dropped` |
| `ninfer:context_pressure_searches_total{result}` | counter | pressure planning searches: `started`, `budget_exhausted`, `maximal_fallback` |
| `ninfer:context_transfer_bytes_total{object,direction}` | counter | context-cache bytes moved between Device and Host: `object` `state`, `main_kv` or `backend_kv`, `direction` `d2h` or `h2d`. The prefix tree counts each transferred partial tail as one page per enabled pool. The totals exclude slab padding. |
| `ninfer:context_transfer_seconds_total` | counter | time admissions waited for context-cache transfers |
| `ninfer:context_historical_fork_hits_total` | counter | admissions that forked a historical checkpoint instead of the latest endpoint |
| `ninfer:context_occupancy{pool}` | gauge | `device_state_slots`, `host_state_slots`, `device_main_kv_pages`, `device_backend_kv_pages`, `device_kv_tokens`, `host_kv_bytes` in use, and `host_pinned_bytes`, the host memory the cache holds for its entries and for more; an Engine without KV pages (every family but the Qwen3.5-core models, unless `--kv-page-budget` gives it a pool) has only `device_kv_tokens`, `host_kv_bytes` and `host_pinned_bytes` |
| `ninfer:gpu_utilization_percent{device}` | gauge | share of NVML's last sample period in which a kernel ran, 0-100 |
| `ninfer:gpu_memory_utilization_percent{device}` | gauge | share of that period in which device memory was read or written, 0-100 |
| `ninfer:gpu_memory_used_bytes{device}`, `ninfer:gpu_memory_total_bytes{device}` | gauge | device memory in use by all processes, and the device's total |
| `ninfer:gpu_temperature_celsius{device}` | gauge | GPU die temperature |
| `ninfer:gpu_power_watts{device}`, `ninfer:gpu_power_limit_watts{device}` | gauge | board power draw and the enforced power limit |
| `ninfer:gpu_sm_clock_mhz{device}`, `ninfer:gpu_memory_clock_mhz{device}` | gauge | SM and memory clocks |

The `ninfer:gpu_` series are read from NVML at each request to `/metrics`, for every CUDA device the
process sees (`device` is its CUDA ordinal, matched to NVML by PCI bus id). A value NVML does not
report gives no sample; a host without NVML gives none of these series.

### WebUI

A build configured with `-DNINFER_WEBUI_DIR=<dir>` compiles the files of a built WebUI into
`ninfer-serve` and serves them on `GET /`; any other `GET` path outside the API routes returns the
entry page, for the UI's client-side router. The static files need no API key, the API routes it
calls still do. `--no-webui` turns it off at startup. The Linux release packages and the Docker
images carry llama.cpp's WebUI at the release `scripts/fetch-webui.sh` pins, and so do the Windows
packages. The packages' `setup-chat.sh` and `setup-chat.ps1` pick a model by the GPU's memory and
`chat.sh` and `chat.bat` open its page in the browser. The build never downloads anything: `scripts/fetch-webui.sh [tag]` unpacks one of
llama.cpp's released WebUIs, which speaks this server's `/props`, `/slots`, `/v1/models` and
streamed Chat Completions, and prints the directory to configure with.

```bash
./scripts/fetch-webui.sh
cmake -S . -B build -DNINFER_WEBUI_DIR=<the directory it printed>
```

`--ui-config-file PATH` gives the WebUI settings that survive a restart: the file holds one JSON
object of the WebUI's setting keys, which `/props` reports as `ui_settings` and the WebUI applies
in place of its own defaults. Configured MCP servers are its `mcpServers` key, a JSON string of an
array of `{url, headers}` entries. A missing file, malformed JSON or a value that is not an object
stops the server at startup. Every client that may read `/props` sees the file, headers included.

```json
{"mcpServers": "[{\"url\": \"http://127.0.0.1:9000/mcp\"}]", "theme": "dark"}
```

The WebUI's MCP client cannot reach an MCP server from the browser: the Streamable HTTP transports
answer POST from a raw writer without CORS headers. `--webui-mcp-proxy` serves the `/cors-proxy`
relay that the WebUI's "Use llama-server proxy" option targets (the target in the `url` query
parameter, its headers prefixed with `x-llama-server-proxy-header-`) and reports
`cors_proxy_enabled` in `/props`. The relay streams and forwards to any `http://` or `https://`
host it is given, and verifies an HTTPS server's certificate against the
[same trusted certificates](https://iamwavecut.github.io/ninfer-all/docs/media.html#trusted-certificates) as media URL fetches; it never retries an
`https://` target over plain HTTP. It requires `--api-key` like every API route; the
WebUI sends its configured key unprefixed beside the MCP server's prefixed headers. It holds at most
1 MiB of a reply the browser has not read yet and stops reading the MCP server until the browser
catches up. It reaches any host, so enable it only on a trusted bind address.

### Models

`GET /v1/models` and `GET /v1/models/{id}` return the configured public OpenAI model alias
(defaults to the artifact `metadata.name`, overridable with `--model-id`) together with the
effective `max_model_len` (the `--max-context` ceiling). No client ecosystem agrees on one name for
the context limit, so the same value is also reported as `context_window` (Anthropic's Models API)
and `context_length` (OpenRouter, Ollama). Input modalities appear twice: `modalities.vision`
(whether `--vision` accepts images) and an OpenRouter-style `architecture` object,
`{"input_modalities": ["text", "image", "video"], "output_modalities": ["text"]}`, whose image and
video entries appear only with `--vision`. A `meta` object in the shape exposed by `llama.cpp`
completes it. The `meta` facts describe the registered artifact behind the alias:

| Field | Meaning |
|---|---|
| `n_vocab` | tokenizer token domain |
| `n_ctx` | configured per-request context ceiling (equal to `max_model_len`) |
| `n_ctx_train` | model native/training context |
| `n_embd` | model embedding width |
| `n_params` | total logical weight elements across the registered artifact tensors |
| `size` | encoded weight payload bytes of the registered artifact |
| `ftype` | encoded tensor formats of the artifact, joined with `+` when mixed |

`GET /v1/models/{id}` returns the same object for the single configured alias and a `404` for any
other id.
