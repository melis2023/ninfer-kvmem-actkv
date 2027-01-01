# Flash-Next memory

Budget KV space and reuse prompts across sequences.

[Return to Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)

## Native FP16 KV

`--kv-dtype fp16` selects IEEE binary16 K/V storage for Flash-Next and Edge0. The default remains
`bf16`; this option changes runtime cache precision, independent of the artifact's expert and
n-gram formats. It also accepts the flat launch setting `"kv-dtype": "fp16"`.

Key/value projections output FP32; key RMSNorm and RoPE stay FP32 until append rounds K and V
once, nearest-even, into FP16. Sparse attention reads those half values directly with FP32
accumulation, without a BF16 intermediate or the quantized formats' Hadamard rotation. Main and
MTP layers, paged storage, host streaming and tensor-parallel KV-head shares use the same path.
Queries, residual activations, the indexer, GDN state and a DFlash2 drafter's local cache keep their
existing representations. This follows Basalt's cache-production boundary, rather than its entire
engine's arithmetic; it does not promise identical generated answers.

FP16 and BF16 both use two bytes per value. With 12 attention layers, two KV heads and 256 values
per head, main K/V is 24,576 bytes per token: 6 GiB for one full 262,144-position context, before
MTP and other state. Streaming changes where those bytes reside. FP16 keeps three more fraction
bits but has a smaller exponent range: values can underflow or overflow where BF16 would remain
finite. The option is a precision choice, rather than a compression or speed guarantee. Gemma 4,
Flint, Inkling 2 and Muse Glimmer keep their F16 caches under this name too; Qwen3.5-core models and DeepSeek-V4.1 refuse
it.

FP16 against BF16 on Flash-Next Q2_0 with host experts and the IQ4_NL table, on an RTX 3090
(`ninfer-perplexity`, total NLL in nats). A recall text lists unique random five-digit rooms and
codes, then the same lines in another order; its row is the NLL of the second list, each code up to
half the text back:

| text | scored tokens | BF16 | FP16 | FP16 against BF16 |
|---|---:|---:|---:|---:|
| WikiText, first 40 KB | 9,481 | 9,110.74 | 9,118.63 | +0.09% |
| recall 32K, seed 1 | 16,350 | 9,856.67 | 9,831.75 | -0.25% |
| recall 32K, seed 2 | 16,350 | 10,004.82 | 9,791.49 | -2.1% |
| recall 64K, seed 1 | 32,745 | 19,888.54 | 20,088.04 | +1.0% |
| recall 64K, seed 2 | 32,745 | 22,142.36 | 22,119.06 | -0.1% |
| recall 128K, seed 1 | 65,505 | 53,286.61 | 57,751.11 | +8.4% |
| recall 128K, seed 2 | 65,505 | 43,566.38 | 44,017.20 | +1.0% |

Forty eight-way choice reads over each list (`/v1/systemone`) picked the right code 40 times of 40
in both formats from 8K to 128K tokens, and a request took as long in one as in the other (19 and
20 s at 8K, 31 at 32K, 48 at 64K, 83 and 84 at 128K, `ninfer-serve --max-context 131072`). Prefill
runs at the same rate in both (587.6 against 588.5 tok/s over the 64K recall text, the KV streamed
from pinned memory past 32,768 positions). With FP32 keys and values, a BF16 query and FP64
attention over 1K to 256K synthetic keys, FP16 storage leaves a 2.4 to 3.1 times smaller output
error than BF16 at every length; in the model the differences go both ways, with no trend in
length, so BF16 stays the default.

## Pooled index keys

For Qwen4 and Flash-Next, `ninfer-serve` and `ninfer-perplexity` accept
`--qsa-indexer-dtype fp32|bf16|int8|fp8_e4m3`. The indexer stores one key per four
positions. It scores those keys in FP32 to select the blocks for sparse attention.
This setting is independent of `--kv-dtype`. A smaller format can change the selection
and the generated output. Use the same format when comparing perplexity runs.

| Format | Storage per key | Qwen4-35B-A3B at 524,288 positions per sequence |
|---|---:|---:|
| `fp32` (default) | 512 bytes | 704 MiB |
| `bf16` | 256 bytes | 352 MiB |
| `int8` with one FP32 scale | 132 bytes | 181.5 MiB |
| `fp8_e4m3` without scaling | 128 bytes | 176 MiB |

These figures cover the pooled keys of the ten main sparse-attention layers and the MTP
layer. The keys stay on the GPU even when KV streams from host memory.

## Streamed sparse-attention KV

Each query of a sparse-attention layer reads 512 blocks of four positions that the indexer selects
and its own incomplete block, so most of a long context's KV sits unread at each step. With
`--kv-resident N` below `--max-context` (by default 32,768 positions with host or disk experts;
with device experts on one GPU, where every position's KV would leave less than 320 MiB beside the
sequences' snapshots once the rest is allocated, as many as leave that room beside a layer's staging
copy and the prompt span, at least 32,768, or 16,384 under the memory conditions below) a sequence keeps each of the 12 layers' whole KV in pinned host memory, addressed by the
GPU, and the device holds a pool of N / 4 blocks per layer (at least 513 for each query one call
reads it with: each token of a verification window, and eight on one GPU with GGUF experts on the
device and no loop adapter, where passes of more than eight tokens, a run of a control span's tokens
included, keep a decode step's bits by reading it eight queries a call). Before each decode or verification call's attention, a kernel looks up every
block the queries read, claims the missing ones, gives each a pool slot by a CLOCK sweep (a slot the
call uses is never taken), copies them across the bus from the host copy and re-points the table;
the blocks the call wrote are copied again when it reads them, so no slot holds bytes older than the
host copy. A prompt chunk reads its layer's whole history from a device staging copy, refreshed from
the host copy once per span of chunks. With GGUF experts on one GPU, the expert phase can
use the staging key plane as scratch after attention finishes. The next attention stages its
history again. This leaves the resident pool and explicit KV limits intact. A single sequence
without a block drafter can group small chunks into spans of up to 4,096 tokens when memory
permits after startup. The attention reads the same bytes either way: a streamed and
a resident sequence give the same logits. The device memory saved goes to the expert cache with host
or disk experts, and lets a longer context fit beside device experts. The residency scheme follows
Strata's `kv_stream` (MIT).

On an RTX 4090 (450 W, CUDA 12.9.2), Qwen4-35B-A3B UD-IQ4_XS, BF16 table on disk,
INT8 KV, one sequence at a context of 1,048,576 and Vision overlay, these are single
100,000-token prompts after warmup. The time covers prefill. The two configurations
in each row gave the same 64 output tokens with greedy decoding. The MTP and plain
rows use different chunk sizes and gave different tokens. The resident KV capacity
stayed at 30,116 positions per layer with MTP and 32,768 without it.

| Drafts | Chunk | Span in tokens, separate / shared scratch | Time in seconds, separate / shared | Free MiB, separate / shared |
|---|---:|---:|---:|---:|
| Automatic MTP | 128 | 1,024 / 4,096 | 22.50 / 18.71 | 225 / 177 |
| None | 1,024 | 2,048 / 2,048 | 16.33 / 12.38 | 147 / 131 |

With MTP, shared scratch also lets the sequence take a longer span. Without MTP it
lets the experts process several chunks together in the same span. The BF16 table
can be warmer on the second run, so the times include that effect.

On one GPU with device experts, when startup has already selected a streamed pool before it
allocates the text workspace, the streamed Vision tower can use the space of that workspace and
the staging copy together. The next text chunk reloads its history from the host. The KV pool,
the host copy and the encoded image embeddings keep their own storage.

With automatic KV placement and a drafter, the Engine plans the smaller pool before allocating
the text workspace if either of these conditions holds after loading the weights.

- The pooled keys and the scores of a prompt chunk need more than half the free device memory.
- Full KV exceeds the free memory and the estimated streamed prompt budget also exceeds it.
  The estimate includes the pooled keys, a 16,384-position pool a sequence, twice the staging copy
  (one copy allows for text activations and scratch), the FP32 Gated DeltaNet matrices in each
  sequence's live state, snapshot and hold, and 320 MiB of headroom.

In the second case several sequences take one pool a layer that they share, of at least 32,768
positions, instead of one each, and the automatic prompt chunk is at most 512 tokens. Their
snapshots go to pinned host memory where the device has no room for them. Where the shared pool does
not fit either the chunk is at most 128 tokens or the verification batch size, whichever is larger.
One sequence takes at most 256 tokens. This applies with or without Vision. An explicit
`--prefill-chunk` keeps its size.

Qwen4-35B-A3B UD-IQ4_XS with eight sequences of 147,456 positions, INT8 KV, the n-gram table in RAM
and device experts, a chunk of 128 tokens with a pool for each sequence -> one of 512 tokens with
the shared pool, tok/s:

| | RTX 4090, 450 W | RTX 3090, 370 W |
|---|---:|---:|
| Prompt of 2,109 tokens | 3,386 -> 6,107 | 2,159 -> 4,852 |
| Prompt of 31,443 tokens | 2,930 -> 6,666 | 1,981 -> 5,117 |
| Decode after each, one request | 348, 331 -> 359, 338 | 278, 268 -> 263, 257 |
| Decode, four summaries | 541 -> 535 | 469 -> 458 |
| Decode, two summaries beside two code answers | 1,308 -> 1,170 | 1,093 -> 951 |
| Decode, four summaries beside four code answers | 698 -> 649 | 588 -> 559 |

One sequence of 1,048,576 positions with the same model, KV format and table placement on the
RTX 4090, prompt tok/s in two runs:

| Prompt tokens | Chunk of 128 | 256 | 512 |
|---|---:|---:|---:|
| 3,216 | 6,830, 7,059 | 8,342, 8,557 | 6,264, 6,231 |
| 24,457 | 7,224, 7,253 | 8,597, 8,648 | 6,346, 6,351 |
| 65,301 | 6,886, 6,931 | 8,263, 8,290 | 5,721, 5,716 |
| 791,014 (one run) | 4,678 | 5,313 | |
| 24,457 with the Vision tower (one run) | 7,273 | 7,471 | |

The answer to the shortest prompt is the same text at the three sizes and decoded at 782-789 tok/s
with 128 and 256. The answers to the others differ, as they do between any two chunk sizes.

The indexer scores every block of a query's history before it selects 512, four bytes a block and
query in the workspace, beside each attention layer's pooled keys (512 bytes a block). A block of 256
threads scores up to eight queries over up to eight passes of 64 blocks: the most of both that still
leaves every SM a block of threads, chosen on the device from the blocks the call sees, so a graph
replayed at any position keeps the SMs busy. The keys are those of one query a block of threads, bit
for bit; on an RTX 3090 the scoring took 0.19-0.98 of that form's time at 11 points between 1 and 32
queries and 2,048 and 262,144 blocks, and a 190,322-token summary decoded 6.1% faster. With device
experts at any KV residency, the indexer budgets the scores of 1,024 queries over 262,144
positions (about 256 MiB). A larger call scores a multiple of 256 queries at a time, at least
256 except for the last span. Every span keeps the scoring and selection routes of the full
call, including a one-query remainder. At 1,048,576 positions, 1,024 queries take four spans
instead of 1 GiB at once. The automatic KV placement estimate still uses the full chunk.
Beside a drafter short of memory
the pool also keeps at least 16,384 positions. The memory goes to the drafter, or to the prompt's
history span and its expert groups ([execution](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution)). On an RTX 3090 that lets
Qwen4-35B-A3B's MTP block and DFlash2 drafter start at 917,504 and 1,048,576 positions, where they
ran out of memory, and without drafts gives a 992,028-token prompt a span with expert groups: 2.91k
tok/s instead of 2.52k, the same tokens
([measured](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#long-contexts-with-device-experts)). With host experts, where the
memory goes to the expert cache, spans cost 3.7% of the prompt speed at 1,048,098 tokens and gained
no decode speed, so they stay off there.

Up to 6,144 blocks (24,576 positions), one block of threads selects a query's 512 from its whole row
of scores in three to five reads. A longer row is cut into parts of 4,096 blocks. A sample of the row
gives a score that a little more than 512 blocks are expected to reach, each part keeps the blocks
that reach it in one read, and one block of threads selects the 512 among those. Where the parts keep
fewer than 512 or more than 4,096 blocks, the query is selected from its whole row, so every query
gets the same blocks in the same order either way. A prompt call's launches end at the blocks that its
last query sees. On an RTX 3090 the selection of 1,024 queries over 250,000 blocks took 1.92 ms
where whole rows took 6.81 ms, and that of one query 23 µs where 4,096-block parts without the sample
took 97 µs; scores made to mislead the sample took up to five times the whole rows' time. On an RTX
4090 (450 W; UD-IQ4_XS, INT8 KV, device experts, MTP with up to four drafts) a 791,014-token prompt
ran at 4,674 tok/s instead of 4,321 and the answer after it at 256.5 tok/s instead of 243.8; prompts
of 28,647 and 208,038 tokens at contexts from 49,152 to 1,048,576 ran within 1.3% of the whole rows'
speed, with the same answers.

### Selective KV staging

A short append can load just the 64-position pages that contain a selected four-position
block or an incomplete block. The host copy already includes the append. The next full
stage reloads the history. The [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#selective-kv-staging)
selects this path for a partial chunk with two INT8 KV heads and 196,608 through 262,144
preceding positions. It takes 64 to 257 queries on an RTX 4090 and 64 to 128 on an RTX 3090.
A whole chunk can reuse the full stage across a span. Copying selected pages for every chunk took 28.11 s for the
cold prompt below against 22.59 s with the full stage.

One RTX 4090 at 450 W, Linux, CUDA 13.4.3, Qwen4-35B-A3B UD-IQ4_XS, device experts,
BF16 table in RAM, INT8 KV, 262,144 positions with 16,384 resident, 1,024-token chunks,
one request at a time, no drafting. A warm-up of 1,024 tokens, then a 200,000-token code
prompt and four appends to the previous prompt and its answer. The server processes the
last token again. Each request generated 16 greedy tokens. One pass with each setting.
The built-in profile ran first. All 80 generated token IDs matched.

| Prompt tokens processed | Full stage, prefill ms | Profile, prefill ms | Full stage, request ms | Profile, request ms |
| ---: | ---: | ---: | ---: | ---: |
| 200,000 | 22,522.79 | 22,507.82 | 22,641.81 | 22,649.85 |
| 65 | 126.59 | 67.90 | 281.53 | 219.82 |
| 257 | 151.86 | 111.61 | 275.71 | 228.91 |
| 1,025 | 253.10 | 252.10 | 408.25 | 369.12 |
| 76 | 126.90 | 74.26 | 279.46 | 198.95 |

The cold prompt and the 1,025-token append use the same path in both runs. Request time
includes the local HTTP client sending the entire prefix and reading the answer.

On an RTX 3090 at 350 W (PCIe 4, Linux, CUDA 12.9), the same workload with a Q8_0 table
in RAM started from 254,000 tokens. The table gives means in the order full, profile,
profile, full. All 16 output IDs matched at each step. Only the 64 through 128 query
steps select pages. On another RTX 3090 at 370 W with PCIe 3 and a BF16 table, selecting
pages for 241 and 257 queries after 258,000 tokens increased mean prefill time by 9.2%
and 5.0%. The profile keeps the full copy for those lengths.

| Prompt tokens processed | Full stage, prefill ms | Profile, prefill ms | Full stage, request ms | Profile, request ms |
| ---: | ---: | ---: | ---: | ---: |
| 254,000 | 57,901.40 | 57,939.33 | 58,077.03 | 58,117.72 |
| 64 | 237.54 | 166.73 | 412.54 | 354.38 |
| 65 | 244.23 | 175.54 | 413.94 | 352.55 |
| 76 | 243.55 | 183.22 | 416.95 | 358.64 |
| 120 | 253.67 | 198.80 | 417.28 | 363.48 |
| 128 | 256.30 | 200.29 | 409.83 | 352.89 |
| 129 | 263.33 | 263.12 | 426.51 | 413.01 |
| 241 | 286.66 | 288.71 | 443.19 | 443.64 |
| 257 | 297.95 | 298.37 | 453.87 | 451.54 |
| 33 | 224.71 | 224.62 | 388.53 | 378.44 |
| 1,025 | 510.04 | 509.50 | 669.16 | 678.63 |

## Sequences, KV and the context cache

`--kv-dtype` stores the KV cache of the 12 sparse-attention layers in any of the 13 formats the
Qwen3.5 family uses. A position costs 24 KiB in `bf16` (the default), 18.4 KiB in the lossless
`bf16p`, 12.4 KiB in `int8`, 12.1 KiB
in `fp8`, 9.6 KiB in `rk8v4`, 9.4 KiB in `k8v4`, 6.8 KiB in `nvfp4`, 6.6 KiB in `rk4v4` and
`rk4v4-e8`, 5.1 KiB in `rk2v4-e8`, and 6.5, 5.0 and 3.5 KiB in the [sealed](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv)
`sk4v4`, `sk4v2` and `sk2v2`. The [pooled index keys](#pooled-index-keys) add 1.5 KiB
a position in the default FP32 format over the twelve main sparse-attention layers. The sparse attention decodes each row it reads, keys in the
rotated basis the cache stores them in. What the quantized formats cost in quality has not been
measured on this model yet.

`--max-concurrency N` (one to 64) runs that many requests at once, each on its own sequence with
private recurrent state and a KV reservation (the KV of `--max-context`
positions, 24 KiB a position in BF16 and less in a quantized `--kv-dtype`, plus 74 MiB of recurrent
state and 74 MiB for the snapshot of it that the context cache and branched reads take, allocated
at startup, and another 74 MiB for a hold, below). The startup line reports the snapshots and holds
as `snapshots N MiB`; a `--max-concurrency` whose snapshots and holds a device lacks the memory for
stops at startup and says about how many sequences fit. Qwen4-35B-A3B's take 62 MiB each: on an
RTX 3090, GSQ-RCO IQ3_S at 64 sequences of 2,048 positions would need 7,897 MiB of them beside
871 MiB free and stops with `about 33 sequences fit`; 33 start and decode a burst of 33 requests
together, and 34 stop. `ninfer-serve --kv-page-budget N` instead gives the sequences one shared
context store of the pages N MiB hold ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)). Requests are admitted
in arrival order. Prompts prefill a step at a time, each step from the prompt with the fewest tokens
left, so a short or cached request is not held behind a long prompt for its whole prefill (a prompt
passed over eight times goes next, and a prompt with media, once begun, finishes first). A step is
one chunk or, on one GPU, a span of chunks. With host or disk experts the limit is eight
chunks, or sixteen at `--max-concurrency 1`; a long prompt with disk experts and the automatic cache
then runs in [longer ones](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#long-prompts-with-disk-experts). With device experts, spans usually hold
two, four or eight chunks depending on the memory left after snapshots and holds. A single
sequence with streamed KV can group more small chunks as described above. These limits
apply with or without media (see [Execution](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution)). While other requests decode,
a span is two chunks at most,
since they wait for the whole step. Before a step, while requests are decoding, they run
`--decode-rounds-per-prefill` rounds (by default the chunk size over 64, 16 at the default chunk)
for each chunk's worth of prompt the step computes, at least one, so a short prompt gets in after
one round and the streams keep their share during a long one; each round is one batched pass whose
experts read their weights once for the whole batch, so the batch costs little more than one token
while the experts dominate the step. The mixers' projections and the steps without state (the
Gated DeltaNet and sparse-attention input projections, gates, norms and rotation, and their output
gates and projections) also run over every request's columns at once, in calls of up to eight
columns; only the convolution, recurrence, KV append, indexer and attention run request by
request, on each request's own state. A vector product gives a column the same bits at any width
up to eight, so a batched round computes what the requests' separate rounds would. On an RTX 3090
with host experts (IQ3_S, 2026-11-04), eight requests released at once (about 1,100 prompt tokens
and 128 answer tokens each) finished 2.0-4.2% faster with MTP over the nine `--kv-dtype` formats,
and 11.5% faster without drafts (BF16 KV). A speculative round counts as the tokens
its requests fed on average, so drafting streams get as many tokens per chunk as plain ones and
hold a prompt back no longer.

On one GPU, a step of a prompt without media or branched reads also takes the next chunks of the
other such prompts that are prefilling, in the same order, while they fit the span: their chunks
reach each layer together, so the layer's uncached experts cross the bus once for all of them, and
with device experts the chunks wider than 64 tokens (with IQ1_M experts, wider than their matrix
kernel's least call: [Execution](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution)) run in one expert call, which reads each routed
expert's weights once for all of them. A step that does not end its prompt takes whole chunks, so each prompt runs the chunks it would run alone and computes the same bits. A prompt that would resume from a
prefix another prompt of the step is about to keep waits for it, and a step that passes a shared
prefix (below) runs alone. On the RTX 3090 above (host
experts), eight requests got their last first token after 6.2-6.7 s instead of 19.3-20.9 s
(9.5-9.7 instead of 22.8-23.7 s with BF16 KV) and finished 1.77-1.94 times as fast with MTP over
the nine formats and 1.78 times as fast without drafts; two and four requests finished 1.37 and
1.50-1.56 times as fast (BF16 KV).

With the context cache on (the default), a sequence keeps its state when its request ends, and a
snapshot of its recurrent state where the prompt's last user turn closes (or at the prompt's end
when the template marks no turn), 74 MiB on the device: a later prompt that continues what the
sequence holds resumes from its live state, and one that repeats the prompt up to that point (the
next turn of a chat, which renders the previous answer without its reasoning) resumes from the
snapshot.
A turn that a stop string ends resumes where its visible text ends. The sequence keeps only the
tokens before the one that begins the stop string's match: a round that holds such a token commits
the tokens before it, and the next step reads the rest. A match that stays open keeps a second
snapshot of the sequence there (another 74 MiB a sequence, with the context cache or
`--structured-output`, whose [banned words](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words) go back to the same snapshot),
which the turn goes back to when the stop string ends it in a later step, so the next prompt
continues that state.
Either way only the new tokens are prefilled; the response's prompt summary reports how many were
reused. A request goes to the free sequence that holds the longest such prefix of its prompt.
A prefix with images or video is the same only with the same media at the same places (each
image's or video's content digest, grid and timestamps); a prompt that resumes past them
encodes only its media after the prefix.
`--no-prefix-reuse` (ninfer-serve) prefills every prompt from scratch, without the step ends below
or at the turn closure.

What a sequence gives up for a new request (its turn-closure snapshot and the state it ended in,
each of 128 tokens or more, the end of a disposable request such as a decision read excepted) is
kept as an image in host memory, and so is the state where the frontend marks a prefix other
requests share (the end of the leading system messages, of the tool declarations, a declared
cache boundary, 128 tokens or more): a prompt step ends there, or with host or disk experts on one
GPU, where the tokens on each side fill more than a narrow chunk (64 tokens, 8 with
`--expert-tail-skip`), a span runs on past it in the chunks two steps split there would run and keeps the state
there as it passes, so the experts cross the bus once for both sides
([measured](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#media-conversations-on-one-rtx-4090)). Requests can reuse a shared prefix on any sequence.
Before the first prefill step, a request checks for a longer match if another request has stored
an image since admission. For example, three prompts can start with the same cached system
message and a new passage that ends at a shared cache marker. Once one prompt stores the passage,
the others can resume after it even if they already loaded the system message. With
[`--host-cache-sharing`](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#shared-pages), concurrent text requests can also use the fork
inside an unmarked message. The sequences share complete KV pages and the target indexer's
pooled FP32 keys for those pages. A rewind into a shared page copies both before writing.
The incomplete index block and the MTP index stay private. The admission event reports the
initial match. Progress and the final result include any additional tokens reused before the
first step.

With [`--stable-prefill`](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#stable-prefill), shared text prefixes end at complete
prompt chunks. A peer can then reuse a prefix without changing the arithmetic width of
another request. Each reader computes the remaining partial chunk.

An image is the paged KV and pooled keys
of its positions, its recurrent state, and the MTP block's, about 114 MB plus 26 KiB a position in
BF16 KV; a conversation's images keep the pages of its earlier tokens once
([Shared pages](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#shared-pages)).
The store reuses pinned 8 MiB pages. On native Linux it pins a reserve at startup: two images of a
whole context, within a quarter of the budget. A thread pins the reserve back when the
free pages fall short of half of it, or of the images that the running requests can store. After
50 ms without work it adds what the images took since the last pause: at least the reserve, at most
a quarter of the budget. So the store holds
the largest total its images have reached and what the next requests need, within the budget. A
request waits for pages only if the free ones run out. [Concurrent prefix
reuse](#concurrent-prefix-reuse) measured pages prepared for each running request.
`ninfer:context_occupancy{pool="host_pinned_bytes"}` shows what the store holds. A driver without
memory that it can add beside the GPU's work ([context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html))
has the whole budget pinned at startup. Under WDDM, including WSL2, only images pin
pages, leaving 1 GiB of shared GPU memory for later pins
([Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)). Pinning while a request waits is slow where the
experts and the page cache fill the host's memory: on an RTX 4090 host with IQ3_S host experts,
pinning the two images of a 32K-token prompt held a short prompt after it for 2.3 s, and faulting
in pageable memory for them 1.8 s; into the pages pinned at startup they copy in 15 ms, and the
short prompt's first token came 0.45 s after it arrived (2.9 s before). Pinning the startup
pages (2 GiB with the default 8 GiB budget) adds about 2 s to startup. The other families pin
the same way on native Linux, and their whole store at startup under WDDM. A prompt that continues a kept prefix further than any free
sequence resumes from its image, copied back into a sequence. `--host-kv-mib` (or `--host-cache-mib`) is the budget, 8 GiB by
default; past it the least recently used images go to the disk tier with `--disk-kv-path DIR`
(`--disk-kv-gib`, 64 by default), one file each under a directory per artifact, KV format, MTP
draft width and n-gram table (its SHA-256, or none), or are dropped without one. A different verify
width or another n-gram table can change sequence state, so those runs cannot restore another
profile's images.
A request that does not draft (a decision read) runs its prompt without the MTP block, so its
sequence's snapshots and images carry no MTP state and serve only requests that do not draft.
With `--disk-kv-restore` a
prompt also resumes from an image on
disk, which a later run finds there too. A long last message also keeps an image inside it, where a
later prompt with the same document and another question resumes, and the images also go to a
prefix cache file and session slot files ([Serving](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)).

Structured output (`--structured-output` for the server, `--json`/`--json-schema` for the CLI) works
as for Gemma 4 ([Structured output](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#structured-output)): the grammar's token mask applies
to every sampled token, it is computed on a thread of its own while the step runs, a row whose mask
is late samples once it is ready without holding the others, and a request drafts while its masks
take at most 4 ms. So do
[token log probabilities](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#token-log-probabilities): a request that asks gathers each
sampled token's top 20 from the same logits before sampling.

`--vision` loads the Vision tower of an artifact converted with it (0.9 GB of BF16 weights on the
first device, beside the token embedding) and takes images and video as the Qwen3.5 family does:
the frontend renders the media tokens, the tower encodes the prompt's media before its first
chunk, and their merged embeddings replace those tokens' embeddings. A media prompt rotates its
positions on the three RoPE axes the frontend computes (text positions on all three, then each
later token at its index plus the prompt's offset); it prefills in a pass of its own. The context
cache keeps media prompts as it keeps text ones: the next turn of a conversation with images
resumes past them, and the tower encodes only the media after the resumed prefix. It encodes them
in rounds of as many items as `--vision-max-merged` merged tokens hold (one item at least): the
prompt prefills to the vision start of the first item left, then the next round encodes from
there, so a prompt's media are bounded by the context, not by that limit. The MTP block follows media prompts too, so their
requests draft: the cell before a media token takes that token's merged embedding, and the cells
rotate at the target's positions, on the three axes over media.

Repeated media reuse the tower's
[output from RAM](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache) even after a different text prefix.

The optional `--vision-adaptive-video` mode uses resource-bounded video geometry and native temporal
execution items; see [media preprocessing](https://iamwavecut.github.io/ninfer-all/docs/media.html#media-urls). Checkpoint geometry remains the default.

With the experts in host memory or on disk, where the weights leave no room for the requests' whole
context beside it, or with `--vision-residency overlay`, the tower stays in pinned host memory
instead ([why](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#vision-residency)). Each item's blocks
upload into a window at the start of the first device's workspace, two layer slots taking turns a
layer ahead of the encode, and the item encodes there with the same kernels on the same weights:
tokens and log probabilities are the resident tower's. The window is sized at startup for the
largest item `--vision-max-merged` allows (1,036 MiB at the default 16,384 merged tokens, 165 MiB
at 640) and replaces the resident tower's encode workspace; with host experts under the automatic
expert cache, its part beyond what the text calls use is an expert cache slot between prompts,
which an item that reaches it takes back as a wide prompt pass does. Every item uploads the whole
tower (856 MiB): on an RTX 3090 (PCIe 4.0 x16) an image of about 190 merged tokens took 44 ms
against 21 ms resident, three images over two rounds 184 ms against 128 ms. On that card the Coder
IQ1_M with host experts kept 17,403 MiB of experts on the device against 15,785 MiB with the tower
resident. The request log's `overlay=` field counts the items and the bytes they uploaded. `cpu` is
refused.

### Parallel video items

With a streamed tower, `--vision-adaptive-video`, tensor parallelism, one sequence, device experts
and `--no-vision-embedding-cache`, GPUs of one model encode consecutive complete items of a video
at the same time. Each GPU needs a free window in its existing workspace. Items must have the same
geometry and contiguous input slices. No item is split, so each keeps the bits of the serial
encoder, and the text model receives them in order.

Temporary BF16 outputs use up to 64 MiB from the live media budget. A shorter group or serial
execution takes over if memory is short.

### Concurrent prefix reuse

On an RTX 4090 at 450 W (Linux, CUDA 12.9), eight clients used Qwen4-35B-A3B UD-IQ4_XS
with a BF16 table on disk, INT8 KV, 2,048 positions, 1,024-token chunks and no drafting.
After warm-up, each sent four 80-token prompts with 80 tokens of output, then a 640-token
prompt, an append, an edit and a branch, with 64 tokens of output each. The order was
fixed reserve, growing reserve, growing reserve, fixed reserve. All 128 responses per
setting and the counts of reused tokens matched.

The growing reserve raised aggregate output from 337 to 401 tokens/s. Time to first
token fell from 469 to 208 ms at the median and from 2,190 to 1,530 ms at p99. The
longest gap between chunks of output grew from 141 to 159 ms. The server used 286 to
305 MiB more resident host memory after the branch. Appends ranged from 0.2% slower
to 4.9% faster across the two pairs. Edits and branches improved in both.
