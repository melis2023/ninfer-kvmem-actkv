# Request scheduling

Plan concurrent work, queue capacity and output limits.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Execution behavior

The server owns one resident Engine with a startup-fixed capacity of `1..64` active generation
requests (`1..8` with a block drafter). At each decode boundary, every decode-ready request is
compacted into one batch and processed by one model traversal and, when graphs are enabled and the
batch has at most eight requests, one exact-batch CUDA Graph replay; a batch of more launches its
kernels directly. MTP normally drafts for up to eight requests at once.
The Flash-Next family with all experts on the GPU can draft one token per request for batches
of 9 to 32. Larger batches decode without drafts. A Qwen3.5-core model still runs the MTP layer
over each sampled token to keep its KV current. Drafting resumes when the batch fits again.
A request joins that batch only after its staged prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

The default is one request at a time (`--max-concurrency 1`), the fastest setting for a single client.
More lanes take prompt steps and a workspace sized for several requests, and bring nothing to a burst
of requests that do not share a prefix. Qwen4-35B-A3B UD-IQ4_XS with MTP on an RTX 5090 D (575 W, CUDA
13.4, the table in RAM), prompt and decode tok/s of one client and the seconds until every request of
a burst (9,189 prompt tokens each) has its answer:

| `--max-concurrency` | Prompt, 7,859 / 23,474 tokens | Decode, three prompts | Burst of 1 | 2 | 4 | 8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17,620 / 18,020 | 455, 693, 579 | 0.64 | 0.69 | 1.39 | 2.68 |
| 2 | 16,476 / 16,350 | 451, 639, 490 | 0.76 | 0.76 | 1.49 | 2.80 |
| 4 | 16,703 / 16,405 | 448, 638, 559 | 0.71 | 0.79 | 1.45 | 2.69 |
| 8 | 16,701 / 16,416 | 432, 641, 554 | 0.74 | 0.74 | 1.40 | 2.75 |

Raise it when short answers must not wait behind a long one, or when many clients decode at once.

On Qwen3.5-core models (including Qwen3.6 and Qwen3.8-27B), concurrent prefill is on by default.
Waiting requests can enter free lanes while other prompts prefill. This can change the order of
first tokens and when requests leave the queue. Use `--no-concurrent-prefill` to delay admission
until every staged prompt finishes or has only a last chunk that can share a pass. Qwen4 and
Flash-Next have a separate scheduler that fills free slots regardless of this switch.

Whenever admission is open, every waiting request a free lane can take is admitted at
once. Each prefill unit advances one chunk of the staged lane with the shortest remaining prompt,
so a short or prefix-cached request is not held behind a long prompt for its whole prefill; a lane
passed over eight times runs next, so a long prompt is not starved. Over
[pipeline stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html#overlapped-prompt-chunks)
a unit may run several chunks at once, one on each device. On a Qwen3.5-core model, when
that chunk is the last of a text prompt, the last chunks of other staged lanes ride along in the
same pass, up to `--prefill-chunk` tokens together: one pass over the model instead of one per
request; a request under a grammar samples its row with its own first mask. A last chunk
shares a pass unless the prompt has media, an exact cache tap or capture lies in the chunk,
the speculative drafter works over it (a request that drafts runs its drafter over its prompt; a
decision read does not), or the model is split over several devices. `/v1/load` and `/stats` count
these passes as `shared_prefill_passes`. Requests that arrive together share them best:
`submit_group` puts several requests in the queue at once, so the first does not start alone before
the others arrive. A branched read, the decision and rerank endpoints' reads of one request, runs
its state's last chunk and its branches as blocks of these passes, up to 64 blocks a pass.

Gemma 4, Flint, Inkling 2, DeepSeek-V4.1, Mistral 5 Nano and Muse Glimmer share prompt passes too. The prompt step of the
request with the shortest remaining prompt takes the next steps of other text prompts that are
prefilling, shortest remaining first, while they fit `--prefill-chunk` tokens together; a step that
does not end its prompt may take the room that is left, 64 tokens at least. Every layer's products,
norms, routers and experts take the rows of all the prompts in one call, so the weights are read
(and missing host or disk experts are copied) once a pass instead of once a prompt, and the first
tokens of a burst of short prompts come after one pass instead of one pass and its decode rounds
each. Each prompt keeps its own keys, values, windows, recurrent states and Engram history. A row's
arithmetic follows the width of its pass, as in a decode step of several requests, so a prompt in a
shared pass and the same prompt alone may round differently. A drafter's taps of each prompt's
rows go into that request's own state, so drafting does not keep a prompt out of a shared pass. A
prompt runs alone when it has media or branches, for
a prompt span of host or disk experts (a step of several chunks run block by block), on
DeepSeek-V4.1 for a step in which its prefill tail skips rows of blocks 21 to 39 (the early
chunks of a long prompt), and when a prompt it could start from the stored prefix of a prompt in
the pass waits for that prefix.

On a Qwen3.5-core model the waiting one-token requests (decision reads) are ordered by remaining
work, as PrefillOnly (arXiv 2505.07203) schedules prefill-only jobs: they trade the queue positions
they hold, the fewest prompt tokens (branches included) first, less 4,096 tokens per second waited,
so a long read is not starved. Other requests keep their positions, and while the scheduler protects
a blocked head nothing moves. Gemma 4 and Flash-Next admit in arrival order.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`, and a `Retry-After` header with the seconds
in which the server expects to finish a request: the mean time that recent requests held their
places, over the number of places, from 1 to 60. OpenAI's and Anthropic's client libraries wait that
long before they retry. Token-count requests (Anthropic `count_tokens`, Responses `input_tokens`)
run the same preparation without generating; a separate capacity of the same size bounds how many
run at once, and beyond it they are rejected as overloaded, as generation requests are. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
There is no unbounded overflow queue. Because there is no preemption, a queued request waits out the
generations ahead of it, so the deadline has to be scaled to the longest response the deployment
allows rather than to a connection timeout: at C1 on an RTX 3090 a single 6,500-token response
occupies the engine for about 106 seconds. The 600,000 ms default admits a queued caller behind
roughly ten such responses; lower it only to fail fast on purpose.

With `--no-concurrent-prefill` one request owns the staged prefill at a time (or several whose last
chunks share a pass), and before each prefill chunk the executor runs
`--decode-rounds-per-prefill` decode rounds while other requests generate (by default the chunk
over 64: 8 at chunk 512, 16 at 1024; proportionally fewer, at least one, before a shorter prefill
unit such as a short prompt's), so `--prefill-chunk` sets the worst-case pause every active
stream sees while a new prompt is ingested, and the decode rounds set how much of the GPU the
streams keep meanwhile. With strict alternation (`1`) a stream got one token per chunk. The
following measurements predate the decode rounds and used strict alternation: on an RTX 3090
ingesting a 4,900-token prompt behind four active streams, the largest inter-token gap measured
1,043 ms at chunk 1024, 515 ms at 512, and 312 ms at 256, against an 82 ms median decode interval;
the ingesting request's own prefill rate fell only from 1,135 to 1,130 to 1,110 tok/s. Prefill is
not batched across requests at any chunk size, so a smaller chunk trades almost no ingestion
throughput for a proportionally smaller stall. The shipped concurrent launcher uses 512.

A large chunk pays off where a prefill step reads the weights once for all its tokens, as the cuBLAS
prefill route does (`--prefill-cublas`). `--prefill-stall-budget-ms` keeps that chunk for a prompt
that prefills alone and cuts a step only while other requests generate: to the largest multiple of
128 tokens, at least 512, that the prefill cost model, scaled by the observed to predicted step
times, expects to fit the budget. A deeper prefix costs more attention per token and is cut harder.
`ninfer:paced_prefill_steps_total` counts the steps it cut and
`ninfer:paced_prefill_deferred_tokens_total` the prompt tokens they left to later steps. On an RTX
3090 with Qwen3.8-27B (DFlash2, chunk 2048, cuBLAS prefill), a 15.6K-token prompt arriving next to
a generating stream paused that stream for up to 0.83 s per step without a budget, 0.35-0.36 s at
250 ms and 0.59-0.62 s at 500 ms; the new prompt's first token came 11% and 2% later.

Past `--max-concurrency 8` the budget is `round`: the decode rounds' measured time, with steps
down to 256 tokens. A step of 256 tokens still takes several rounds, so the pause stays above two
rounds; it is the step that bounds it. On an RTX 3090 (`--kv-dtype rk8v4`), clients that each send
a 2,000-token document and read 256 tokens (`serve_load.py --profile document`), November 28, one
run each; the shortest step is set at 128, 256 and 384 tokens to show the trade:

| Model, requests | Prefill steps | Inter-token p50 / p99 | First token p50 | Output |
|---|---|---:|---:|---:|
| Ternary Bonsai 2, 64 | whole chunks (`--prefill-stall-budget-ms 0`) | 17.6 / 438.0 ms | 35.5 s | 219.4 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 384 tokens | 15.5 / 160.8 ms | 37.2 s | 211.3 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 256 tokens (the default) | 15.8 / 122.1 ms | 38.5 s | 206.1 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 128 tokens | 17.7 / 100.9 ms | 42.9 s | 184.1 tok/s |
| Qwen3.8-27B, 32 | whole chunks | 30.5 / 752.5 ms | 32.7 s | 110.3 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 384 tokens | 26.5 / 393.3 ms | 33.8 s | 109.5 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 256 tokens (the default) | 26.4 / 267.5 ms | 33.9 s | 108.1 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 128 tokens | 29.9 / 200.1 ms | 38.9 s | 94.7 tok/s |

Qwen3.8-27B ran its default drafts with `--max-concurrency 32 --max-context 2560` (64 requests'
recurrent state does not fit a 24 GB card beside its weights); one of its 32 documents exceeded
2,560 tokens and was refused, so its rows count 31. Streams that decode beside new prompts pause
a third (Qwen3.8-27B) to a quarter (Bonsai 2) as long at the 99th percentile as with whole chunks,
and the GPU delivers 2.0% and 6.1% fewer tokens: each cut step adds a decode round that reads the
weights for the few requests then generating. Steps down to 128 tokens pause 25% and 17% shorter
for 12.5% and 10.7% fewer tokens than 256. `--prefill-stall-budget-ms 0` gives the throughput back.

On Qwen4Exp models, `ninfer-serve --peer-prefill-span-chunks N` limits a prefill step
and a packed span to N chunks when at least two requests are prefilling and one has
at most N chunks left. A span that finishes its leading prompt can pack at most
one extra chunk behind it. The limit applies at scheduling boundaries. It cannot
interrupt a span that is already running. A lone prompt keeps its full spans.
Use `1` through `8` to enable the limit. The default `0` disables it. Other model
families ignore the option. Different batch shapes can change rounding.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Media requests additionally share one preparation permit, so a waiting
media request retains the same cancellation and timeout deadline. Model output is bounded by the
same finite request count and each request's effective output-token limit; output callbacks and
network serialization run outside the GPU executor and do not delay formation of the next batch.

`--max-context` is each sequence's logical ceiling. `--kv-capacity` fixes the shared Main Text KV
pool used by active requests and retained prefixes. `auto` accounts for the complete enabled runtime
and leaves 1 GiB of sizing headroom; omitting the option makes it follow `--max-context`. An
explicit capacity leaves 64 MiB of each device free: CUDA loads a kernel on its first launch, and a
request can reach kernels that startup did not launch, such as the last chunk of a long prompt. The
CUDA Graph driver-state allowance reserved against that budget is computed from the enabled
graph profiles and concurrency unless `--cuda-graph-allowance-mib` supplies an explicit total; a
too-small value risks CUDA out-of-memory at graph capture and a too-large one shrinks the KV pool.
Capacity resolves once at startup. The reservation also holds the Device state slots beyond one per
lane: the hybrid cache's `--device-snapshot-slots` (about 75 MiB each for Qwen3.8-27B with
`--gdn-state-fp16`) or the catalog's `--device-state-slots`. A default snapshot slot count gives
way to the capacity: when an explicit `--kv-capacity`, or under `auto` one `--max-context` window
beside the headroom, does not fit beside them, startup keeps the most slots that let it fit, down to
one, and logs the change. A start that still does not fit fails with the bytes it needs and names
what to lower: `--kv-capacity` or `--max-context` (`--kv-headroom-mib` under `auto`) and, while
more slots are held than the cache needs, the slot option with the size of one slot.

Admission reserves the full prompt-plus-effective-output page entitlement through request
completion. A request remains queued until a legal resource plan can satisfy that entitlement.
With `--kv-lease-growth` admission instead reserves the prompt plus a bounded Device KV window over
the remaining output (4096 tokens, or `--prefill-chunk` when larger) and extends it at each
decode-round boundary, so a client that asks for far more output than it generates does not hold
the prefix cache out of the pool. When the pool cannot extend the window, idle retained cache
owners are released least recently used first; if that is not enough, a request is parked.

The families with an Engine core of their own reserve one `--max-context` cache per sequence unless
`ninfer-serve --kv-page-budget N` puts the caches in one pool. There, admission grants a request
its prompt, effective output and one speculative round's drafts before it starts, idle sequences
give their pages back least recently used first, and a request that still does not fit waits in
arrival order ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).

### No waiting requests

`--max-pending-requests 0` makes the capacity for generation requests, and the separate one for token
counts, `--max-concurrency`. While that many requests hold capacity, the next one gets
`server_overloaded` at once (HTTP 429, or 529 on Anthropic endpoints), so a router in front of
several servers can send it to another one.

- An accepted request can still wait in the Engine, up to `--pending-timeout-ms`: behind another
  request's prefill, or until the KV pool has room for it beside the running ones.
- A request holds its capacity during CPU and media preparation and until its response is sent. A
  client that opens its next connection as soon as it reads `[DONE]` can, rarely, be refused.
- Some requests take capacity for up to `--max-concurrency` Engine requests at a time: decisions with
  media or with `reasoning_margin`, and a rerank or decision that does not run as one branched read,
  as on a Qwen3.5-core model split into pipeline stages. Beside other traffic they can be refused
  after part of their work has run. Send them to a server that has a waiting queue.

### Parking

A parked request's sequence ends after its current decode round, its state goes to the prefix
cache as a finished turn's does, and the request queues again at the head of the queue with its
generated tokens as part of its prompt. Its client's stream stays open and pauses; when the pool
has room again the cache resumes the request from the deepest state it holds (the Device blocks
that are left, or the Host pool `--host-cache-mib` sizes) and the stream continues where it stopped.
A parked request does not expire in the queue (`--pending-timeout-ms`). The request whose window
cannot grow parks itself, except the oldest active request (by arrival), which is never parked:
the youngest decoding request parks for it, and it sits out the rounds until the pages come back.
The pool holds at least one `--max-context` window (a page per lane where that is more), so the
oldest request alone always reaches its end. Only when nothing can be parked (the oldest request is
the only one decoding, or the others prefill) does the request complete at the frontier its window
covers and report `finish_reason=length` before reaching `max_tokens`. A branched read
(`Engine::submit_branches`) is never parked. Parks show in `/metrics`
(`ninfer:kv_lease_parked_requests_total`, `ninfer:parked_requests`) and in the request log
(`kv_parks`).

On an RTX 3090 with Ternary Bonsai 2 (`--max-concurrency 64 --max-context 8192 --kv-capacity
173760 --kv-dtype rk8v4 --spec none`), 64 clients that each ask for 7,000 tokens at once need
448,000 tokens of KV, 2.6 times the pool. Without parking 38 of the 64 answers ended at 4,053 to
5,396 tokens, 351,021 tokens in all, in 521 s. With parking 25 requests parked once each, every
answer reached 7,000 tokens, 448,000 in all, in 691 s: 648 against 673 tok/s (-3.7%); the
inter-token p99 was 120.8 against 121.4 ms, and the last request's first token came at 462 s
against 235 s.

### Default output limit

A request that omits its output limit (`n_predict`, `max_completion_tokens` and `max_tokens` on Chat
Completions, `max_output_tokens` on Responses, `max_tokens` on Messages) receives the largest budget
that still lets every configured lane be admitted at the same time. Once its prompt is prepared, the
Engine finds the largest output whose admission entitlement -- Main KV pages for the prompt and
output, plus the MTP draft-window or DFlash backend KV pages when speculation is on -- fits one
lane's share (`1/--max-concurrency`) of each KV pool, and clamps it to the remaining context
(`--max-context` minus the prompt). With the prefix cache on, a Qwen3.5-core lane also keeps pages
of its share free for the cache's snapshot copies: one per snapshot a request may capture (the
hybrid cache's `--cache-taps-per-request`, 8 with a Host tier; the catalog's 7 prompt candidates)
plus one. A snapshot whose frontier falls inside a 64-token page copies that page, and a repeat of
the prompt that resumes there keeps the copy pinned while it takes its own. Neither page is part of
a request's entitlement, so an entitlement that fills the pool leaves a repeated prompt no such
snapshot to resume from. With one lane, or a pool of at least `--max-concurrency` times
`--max-context` plus those pages, the budget is the whole remaining context, so long reasoning runs
are not cut at an arbitrary count; with one lane and `--kv-capacity` equal to `--max-context` it is
the remaining context less those pages (576 tokens with a Host tier). With several lanes over a
smaller pool, each limitless request stays inside its share and they all run concurrently. A prompt
that leaves no output beside the spare pages is sized without them, and one that alone overruns one
lane's share can never run beside full-share lanes, so it keeps the whole remaining context.

A run that exhausts the budget finishes with `finish_reason:"length"`, Responses `incomplete` with
reason `max_output_tokens`, or Anthropic `stop_reason:"max_tokens"`, or
`stop_reason:"model_context_window_exceeded"` when the budget was the remaining context. An explicit
request limit always wins, and `--default-max-tokens N` replaces the derived default with a fixed
cap (still bounded by the remaining context). An explicit limit whose entitlement fills the pool
runs, but publishes no snapshot inside a page and resumes from none. Chat Completions
`max_tokens: -1`, llama.cpp's "no limit" that its WebUI sends by default, always receives the
derived budget, even with `--default-max-tokens`. The JSONL request record reports the budget actually submitted as
`requested_output_tokens`.

Each reusable checkpoint contains KV and complete continuation state. At admission, capture, and
finish boundaries, resource pressure may keep it on Device, move its StateImage and/or KV replicas
to pinned Host memory, or evict it. The planner compares incoming-request work with the later
recovery cost imposed on retained checkpoints. Active requests retain their state and completion
reservations, and placement choices preserve model semantics. The full policy and invariants are
defined in [Resource scheduling and context cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix
skips Vision execution, while new suffix media is encoded normally. The completion log reports the
reused token count as `cache=`.

The completion log reports one of six reuse paths: `root`, `private_endpoint`,
`private_turn_closure`, `private_response_replay`, `private_long_anchor`, or
`shared_stable_prefix`. Reuse validation covers KV, recurrent state, hidden state, selected-backend
state, and the exact prompt frontier. With stable `preserve_thinking=true`, the auxiliary checkpoint
rolls to the message frontier immediately before the current response's deterministic generation
prologue. A normalized response, compact-summary instruction, or replacement user suffix therefore
replays the small generation prologue and only the changed suffix while retaining the complete
stable conversation prefix. Stable `false` places the turn-closure checkpoint before the first
assistant opener in the open turn, so closing that turn can recompute its opener and omit its
reasoning without discarding the preceding conversation.

`preserve_thinking` selects the capture frontier for newly created checkpoints. Existing exact
checkpoints remain reusable across a mode change. If the desired boundary is behind the selected
reuse frontier and has no snapshot, the Engine keeps the valid hit and defers the new checkpoint. A
later request that diverges before every retained checkpoint starts from root. The JSONL completion
record exposes the restored checkpoint as `prefix_reuse_path`. Reasoning-effort changes participate
in rendered-token identity and exact-prefix selection.

An appended mid-conversation system message is an ordinary prompt suffix, so an unchanged prior
history remains eligible for `private_endpoint`. If the client modifies, removes, or moves a
historical system message, the token prefix genuinely differs and a miss/reset is correct.

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools or constrain their arguments. Final JSON responses can
use [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output).

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
