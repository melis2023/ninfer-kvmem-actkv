# Drafting and vision memory

Tune MTP drafts, attention windows and vision placement at startup.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Adaptive MTP

The [single-request tests](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#drafting-and-first-token-latency) select the drafter and
draft limit explicitly. They compare decode speed and time to first token with drafting off.
Use the [automatic settings](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--spec) to test the server defaults.

With `--adaptive-mtp`, `--draft-tokens K` is the most drafts an MTP round verifies; every round
still proposes `K` for the next one. Each request tracks how far its drafts survive, position by
position, with a fast and a slow moving average; the Engine prices each verification width from the
round times it has measured at that width and batch size for the requests that run (a width they have
not run is priced by how the widths compared at startup and for earlier requests; an Engine without
startup times takes one and three drafts in turn in its first rounds; in the Flash-Next
and Gemma 4 Engines a round of several requests also leaves out times more than 64 rounds old, which
may date from a cold expert cache) and picks the width with
the most expected committed tokens per second over this round and the next. A width changes only
after it has won several rounds, and a width is probed upward when every row's drafts have kept
surviving. While three drafts are ready the width stays at three or more, so the Engine captures
CUDA Graphs for widths `min(3, K)..K`: the graph memory, and the startup capture time, grow with the
number of widths. Committed tokens are still the target's greedy choices, but attention splits its
reduction by the verify width, so a near-tie can resolve differently at another width, as it does
between two fixed `--draft-tokens` settings (`--invariant-attention` removes attention's part of
that difference; the other Ops keep theirs). The per-request log reports the rounds run at each
width and the width changes.

With `--spec dflash`, `dflash2` or `dspine` on a Qwen3.5-core model, `--adaptive-mtp` lets each
round without a copy draft and verify either `--draft-tokens K` drafts or K/2 (rounded down; with
K = 1 it changes nothing). A masked drafter makes a round's drafts in one pass at the round's width,
so the narrow round also drafts less. Each request keeps three moving averages over about ten
rounds: the tokens a narrow round commits, how often all K/2 of its drafts survive, and how many
more a wide round keeps after such a prefix. The wide round's expected tokens are the first plus
the product of the other two, which narrow rounds keep current: a DSpine block is causal, so its
narrow drafts are the wide round's first K/2 (a DFlash or DFlash2 block attends both ways, so there
the sum is an approximation). Round times grow as contexts lengthen, so the width that is not
running is priced from the running width's current time and the ratio of the two measured close
together; each batch size measures that ratio over four rounds of the other width, and again over
two every 96 rounds. A width changes after it has led by 2% for four rounds in a row, and a new
request starts from the pooled averages of the requests before it. The Engine captures CUDA Graphs
for both widths, and the KV sizing reserves graph memory for both: on an RTX 5090 with eight
requests and an 8,192-token window, DSpine's graphs measured 264 MiB against 186 MiB with one width,
but the reservation doubled to 4.5 GiB and the KV pool fell from 52,544 tokens to 15,680, which
`--cuda-graph-allowance-mib 2304` restored. Compute 8.6 and 12.0 now reserve the measured 24 MiB a
graph class instead of 96 MiB ([context and memory](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory)), 1,152 MiB for these
classes, so the two widths no longer cost that card its one-width pool; on other cards the option
still keeps it. On that card with Qwen3.8-27B
(`ninfer-serve`, `bf16` KV, no copy rounds), in decode tok/s:

| Workload | Drafter | 7 drafts | 15 drafts | `--adaptive-mtp`, 15 |
|---|---|---:|---:|---:|
| Python module, one request | DSpine | 341.7 | 486.8 | 354.8 |
| Python module, one request | DFlash2 | 311.6 | 411.0 | 414.6 |
| English prose, one request | DSpine | 182.2 | 160.3 | 182.3 |
| English prose, one request | DFlash2 | 192.9 | 167.8 | 195.4 |
| Model card set, one request at a time | DSpine | not run | 315.8 | 312.8 |
| Model card set, eight requests | DSpine | 604.9 | 480.1 | 561.0 |
| Model card set, eight requests | DFlash2 | 629.1 | 520.1 | 601.1 |

The two long requests decode 1,024 tokens with thinking off. The model card set is two prompts a
dataset from GSM8K, MATH-500, HumanEval, MBPP and MT-Bench at reasoning effort `xhigh` and up to
2,048 tokens, one request at a time (mean per-request decode tok/s), or eight a dataset at eight
requests (aggregate tok/s, every run with a 52,544-token KV pool: the adaptive runs pass
`--cuda-graph-allowance-mib 2304`). Each cell is one run; a repeated fixed run measured 594.5 for
DSpine's 7 drafts and 486.6 for its 15. With eight requests the adaptive width is 15-17% faster
than 15 drafts and 4-7% slower than 7. With one request it is between 1.0% slower and 1.3% faster
than the faster fixed width, except on DSpine's Python answer. DSpine's Python answer under
`--adaptive-mtp` is another text: its rounds were 151 of 171 wide, but a wide round kept 5.1
drafts on average against 7.4 in the fixed answer. Greedy answers change with the width, so a
single long request can land on text the drafter predicts better or worse. On the card set one
request at a time, a wide round kept 4.9 drafts against 4.4 at a fixed 15, and wide rounds right
after narrow ones kept 5.7, so the narrow rounds leave the drafter's context intact.

The Flash-Next, Gemma 4, Flint, Mistral 5, Muse Glimmer, DeepSeek-V4.1 and Inkling 2 Engines verify a round's
rows packed at their own widths: a request verifies its anchor and the drafts it can take (its own
extent after the draft floor, a lookup's length, and its output budget), not the widest request's.
A round where a request gathers logprobs keeps every request at the round's width. With
`--adaptive-mtp` the Gemma 4 and Flash-Next Engines also plan each request's extent (the Flash-Next
Engine only a lone request's, see below):
they price a round by the rows it verifies, from the round times measured at each total, and keep
the extents that give the most expected committed tokens per second, so a request whose drafts stop
surviving verifies fewer of them while one whose drafts survive verifies all. A request still
verifies its first draft in its first four rounds and once after eight rounds without it, so a plan
that cut it to none learns when its drafts survive again. The Qwen3.5 Programs
keep one width per round (their verification runs from CUDA Graphs per batch and width; attention
and Gated DeltaNet already skip the columns past each request's extent). The Flash-Next Engine's
controller picks the width of a lone request's round; a round of several requests drafts three
steps at most, each request verifying its drafts up to the floor: a
batch drafts until each of its requests has reached the floor or the round's width, so wider rounds
ran nearly every step for all of them and were slower than plain steps
([MTP with several requests](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-with-several-requests)).

The Inkling 2 Engine also times a lone DSpark or DFlash2 request's rounds against plain decoding, since at a
long context a round can cost more than the tokens it keeps save. It keeps decayed sums of the
tokens committed and the seconds spent in the running mode; after a run of steps it runs the other
mode for a few (4 plain steps, or 8 rounds while the request decodes plainly, after one warm-up
step each) and switches when that mode committed tokens more than 3% faster. Plain steps that beat
the rounds by less than 25% run only once they also beat 8 rounds timed after the probe (after one
warm-up round): a reply's first rounds after a short prompt wait for experts the device cache does
not hold yet and draft narrower than its later ones (Mistral 5 Nano on an RTX 3090: 79.8 tok/s in
the first 16 rounds, 113 to 172 later, 82.6 in plain steps). The first run is 16 steps; a probe that keeps the mode doubles the next run up to 1,024 steps, or quadruples it up to
4,096 when the probed mode trailed by more than 25%, and a switch starts again from 64. A plain step
only slows down as the context grows, so while rounds lead the plain rate last measured by more
than 10% the plain probe is skipped. Plain steps still write the drafter's caches, so a round can
follow any plain step, and both modes commit the target's own tokens, so the text does not change.
A new request starts with drafts.

Steps of several requests go through the same gate, one for each count of decoding requests up to
eight, in the Qwen3.5 Programs' MTP rounds and in the Flash-Next, Gemma 4, Flint, Mistral 5, Muse
Glimmer, DeepSeek-V4.1, Hy4-Flash and Inkling 2 Engines: a step is timed when every decoding request takes
it and nothing else runs beside, and the count runs plain steps while those commit tokens faster
than rounds. How a card's rounds grow with the rows they verify sets the count from which plain
steps win (on an RTX 3090 Qwen4-35B-A3B's MTP rounds win for one and two requests and lose at four
and eight). The gates outlive requests, except that a lone request's rounds gain by how far its
own drafts survive, which its text decides: a request that decodes alone after another starts in
rounds and probes plain steps after 64 steps, since a text's first rounds may keep fewer drafts
than its later ones. A round gains less the more rows it verifies, so a count no step has reached
starts in plain steps where a smaller count runs them and in rounds where a larger count runs them,
probing the other mode after 64 steps; otherwise it takes the mode of the nearest count that has
run (the smaller of two as near), or rounds, and probes after 16. Plain steps keep the drafter's
state current; the Flash-Next Engine defers its MTP block's catch-up over a run of plain steps of
the same requests (up to 16 steps of eight requests; 4 MiB of device memory on Qwen4-35B-A3B) and
runs it in one pass before anything else reads the block.

## MTP attention window

Each MTP draft step attends over the whole history of its cache, so at a long context the draft
reads as many keys as one target attention layer, once per draft. A window keeps that read
constant: the draft head attends to the first 64 keys and the newest `N` (at least
`--draft-tokens + 1`, rounded out to whole 64-key pages) before its first query. By default
(`--mtp-attention-window auto`) a Qwen3.5-core model's draft reads the newest 4096 keys from
position 32768 on and the whole history before it; `--mtp-attention-window N` sets a window of `N`
keys from the first position, and `0` reads the whole history everywhere. Other families' drafters
read their whole history and refuse a nonzero window. The Engine rebinds the draft's page table to
those pages and shifts its positions, so the attention kernels are the unwindowed ones.
`server_start` records the window (`auto` or the width).

Only the drafts see the window: target verification attends to everything and alone chooses the
committed tokens. The window changes which drafts survive, and a round's verification arithmetic
depends on how many drafts it holds, so where two candidates are nearly tied a greedy reply can
differ from one without the window, as an MTP reply can differ from plain decoding.

Qwen3.8-27B GSQ-RCO IQ3_S with `rk8v4` KV and three drafts on an RTX 3090, 128 decoded tokens
after each prompt:

| Prompt tokens | Whole history (tok/s) | Window 4096 (tok/s) | Change |
|---:|---:|---:|---:|
| 6,734 | 113.78 | 110.76 | −2.7% |
| 53,423 | 103.69 | 104.72 | +1.0% |
| 106,935 | 90.32 | 94.48 | +4.6% |
| 162,840 | 85.87 | 90.79 | +5.7% |

The window of this table starts at the first position; `auto` leaves a prompt below 32768 tokens
whole. At 6,734 tokens `auto` and `0` decoded the same reply at 113.65 and 113.54 tok/s, and at
40,704 tokens the same reply at 107.12 and 105.87 tok/s (+1.2%).

The same model and card at 105,897 prompt tokens, `auto` against `0` per KV format, one run each (a
round is three drafts and their verification):

| KV format | Whole history (tok/s) | `auto` (tok/s) | Change | ms per round, whole / `auto` | Same reply |
|---|---:|---:|---:|---:|---|
| `bf16` | 82.10 | 82.41 | +0.4% | 40.0 / 37.9 | no |
| `bf16p` | 59.59 | 63.68 | +6.9% | 55.1 / 49.0 | no |
| `int8` | 79.78 | 90.37 | +13.3% | 31.5 / 30.6 | no |
| `fp8` | 68.03 | 67.19 | −1.2% | 38.9 / 37.6 | no |
| `k8v4` | 67.65 | 74.06 | +9.5% | 39.1 / 36.8 | no |
| `nvfp4` | 69.96 | 80.79 | +15.5% | 36.8 / 35.7 | no |
| `rk8v4` | 101.44 | 103.67 | +2.2% | 31.3 / 30.4 | no |
| `rk4v4` | 93.87 | 100.93 | +7.5% | 32.0 / 31.2 | yes |
| `rk4v4-e8` | 82.93 | 90.51 | +9.1% | 32.2 / 31.0 | no |
| `rk2v4-e8` | 72.74 | 79.61 | +9.4% | 33.8 / 33.0 | no |

Every format's round got shorter. Where the reply changed, its drafts survived at a different rate,
which moves the decode rate either way: with `fp8` 49% of the drafts survived against 54% without
the window, so it decoded 1.2% slower despite rounds 1.3 ms shorter.

On an RTX 5070 Ti the same model with `rk8v4` and a window of 4096 from the first position decoded
138.91 against 135.87 tok/s at 6,734 tokens (+2.2%) and 130.92 against 129.63 at 44,816 (+1.0%), with
the same replies.

## Vision residency

By default (`--vision-residency auto`) the Vision tower stays on the GPU, except in three cases
where it goes to pinned host memory (`overlay`):

- the routed experts of an MoE model are in host memory or on disk: the tower's device memory then
  holds more of them;
- Qwen3.8-Flash-Next or Qwen4 with every expert on one GPU, where the weights do not leave room for
  the requests' whole context beside the tower;
- Qwen3.8-Flash-Next, Qwen4, Gemma 4, DeepSeek-V4.1, Inkling 2 or Mistral 5 Nano, where the GPU
  refuses the requests' state, KV or CUDA Graphs at startup: the Engine frees the attempt, logs a
  warning and loads again.

The first table gives the decode speed, in tok/s, of the same five
replies (two texts, a conversation of two 1,024 x 1,024 images and a follow-up turn) and the time to
the first token of the two image prompts, the mean of two runs, on an RTX PRO 4500 Blackwell (200 W)
held to 11,600 MiB of free memory, with the experts in host memory and INT8 KV, 2026-12-15:

| Model | Tower | Text 1 | Text 2 | Image 1 | Image 2 | Follow-up | Image prompts |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | `resident` | 167.4 | 163.5 | 146.3 | 167.5 | 147.2 | 1,007 and 989 ms |
| | `overlay` | 186.8 | 188.3 | 172.0 | 189.3 | 159.6 | 934 and 907 ms |
| Gemma 4 26B-A4B | `resident` | 245.4 | 257.8 | 232.6 | 240.8 | 219.2 | 447 and 382 ms |
| | `overlay` | 265.3 | 281.3 | 251.4 | 255.0 | 230.2 | 415 and 342 ms |
| Inkling 2 Mini | `resident` | 85.3 | 81.1 | 87.6 | 82.2 | 85.5 | 1,233 and 939 ms |
| | `overlay` | 87.3 | 90.2 | 89.6 | 84.1 | 87.8 | 1,255 and 917 ms |

With every expert on the GPU and room for the context, Qwen4-35B-A3B and Gemma 4 decode within
1 tok/s of each other either way and an image prompt takes 5 to 27 ms longer with `overlay`, so the
tower stays there. Where the context's KV and index keys do not fit beside it, a resident tower
narrows the prompt steps and leaves fewer graphs. Qwen4-35B-A3B UD-IQ4_XS with INT8 KV, the MTP
block and the IQ4_NL table in RAM on an RTX 4090 (24 GB), one request after another, 2026-12-15:

| `--max-context` | Tower | Prompt of 1,890, 24,457 and 65,336 tokens, tok/s | Decode after each, tok/s | First image prompt |
|---:|---|---:|---:|---:|
| 65,536 | `resident` | 7,126, 8,240, 7,798 | 334, 348, 307 | 271 ms |
| | `overlay` (`auto`) | 9,760, 12,642, 12,462 | 379, 383, 362 | 362 ms |
| 131,072 | `resident` | 7,258, 8,166, 7,308 | 335, 349, 305 | 307 ms |
| | `overlay` (`auto`) | 8,551, 10,451, 10,298 | 357, 374, 324 | 328 ms |
| 262,144 | `resident` | does not start | | |
| | `overlay` (`auto`) | 8,838, 9,866, 9,161 | 335, 343, 299 | 348 ms |

The second and third prompts reused 1,280 and 23,808 tokens.

The tower also stays for the Qwen3.5 core, whose overlay borrows its window from the weights on the
device: with host experts, Qwen3.6-35B-A3B NVFP4 leaves 896 MiB of them, and an encode window of the
default `--vision-max-merged` needs 960 MiB.

`resident` keeps the Vision tower, its encode workspace and the item handoff on the device for the
process lifetime. `overlay` removes that cost on memory-tight cards: the tower lives in pinned host
memory, the sequence plan reserves nothing for Vision, and each image is encoded inside a bounded
window whose device memory is borrowed for the duration of the encode.

A window is funded from free KV pages when they cover it. Those pages hold nothing, so nothing is
copied, the text weights stay mapped, and the encode runs on its own stream while other lanes keep
decoding: the lane that owns the image simply yields its prefill units until the encode completes.
The pages are out of circulation while the loan is open, so the admission capacity shrinks with it
and no request is ever admitted into memory that has been lent away. A device holds one window at a
time: a lane that must encode while another lane's early encode holds the window waits for that
encode to finish and returns its window first; the other lane's embeddings wait in its pinned slot.

When free pages cannot cover the window, it falls back to the evict-ranked tail of the text weights
(lm_head, token embedding, draft head, MTP head), restored from a pinned mirror before the prefill
unit ends. That window is exclusive: the borrowed weights are unmapped, so nothing else runs until
it closes. The fallback is always available, so a vision request never fails for lack of memory,
and a KV cache smaller than one window simply uses it for every image.

Either way the window streams the tower through two layer slots, lands the embeddings in pinned
memory, and the prefill then uploads only each chunk's embedding columns. A follow-up turn over the
same image reuses the prefix and opens no window. Embeddings are produced by the same kernels on the
same bytes, so completions are identical between residencies. `--vision-max-merged N` bounds one
item's merged tokens (media above it is downscaled at preprocessing) and sizes the window. The
request log line reports `overlay=<windows>x<conc|excl|mixed> <ms> (evict <MiB> <ms>, restore <ms>,
staged <MiB>)` and the JSON record carries `vision_overlay`, including `exclusive_windows`.

Qwen3.8-Flash-Next and Qwen4 have no evict-ranked weight pool to borrow from: with `overlay` each
item streams the tower's blocks through a window at the start of the first device's workspace,
sized at startup for `--vision-max-merged`, which the expert cache borrows between prompts when the
experts are on the host ([Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#sequences-kv-and-the-context-cache)).
The request log counts their items as exclusive windows, with no evicted or restored bytes.

`--vision-residency cpu` (or `--vision-cpu`, which also sets `--vision`) keeps no Vision memory on
the device at all: the tower is decoded to FP32 host memory at load (about 1.7 GiB for the Qwen3.6
tower) and each image is encoded on CPU threads, then uploaded a chunk's columns at a time like an
overlay result. The encode of the next image runs beside other lanes' decode, and the lane that
owns it yields its prefill units until it completes, but it is slow: on a 12-core desktop CPU a
512x512 image takes seconds, and the cost grows with the square of the patches, so this residency
caps `--vision-max-merged` at 256 unless it is given. One encode runs at a time across the process.
The CPU encoder computes in FP32 where the device encoder rounds activations to BF16, so embeddings
agree closely but not bit for bit. It reads the tower's weights in the official artifacts' grouped
formats as well as BF16, FP8 and NVFP4; a projection stored with a Hadamard rotation or an input
gather is refused at load.

Gemma 4 places its tower the same three ways with its own mechanics: `overlay` keeps the 27
blocks' matrices in pinned host memory and streams them through a two-block device window during
each encode (about 0.14 GiB of device memory instead of 1.07 GiB), and `cpu` runs an FP32 tower
with AVX2/FMA kernels. Its budgets, layout and measurements are in [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#images-and-video).
DeepSeek-V4.1 keeps its tower `resident` or `overlay`, which streams the 32 blocks' matrices
through a two-block device window as Gemma 4's does, and refuses `cpu`
([DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#images)).

## Image detail

OpenAI's image `detail` (Chat Completions `image_url.detail`, Responses `input_image.detail`) is
accepted as `auto`, `high` or `low`. `auto` and `high` see the image at the resolution
`--vision-max-merged` allows, which is NInfer's normal preprocessing. `low` bounds the image at the
area of a 512 x 512 picture, 256 merged Vision tokens (or the server's bound when that is smaller),
for a cheaper and coarser look. The same bytes at both details are prepared, cached and reused as
two different images. Any other value is refused with `image_detail_not_supported`, or read as
`auto` when the server runs with `--lenient-image-detail`. Gemma 4 maps the three to its budgets:
`low` 70 soft tokens, `auto` the release's 280, `high` the `--vision-max-merged` bound (1120 by
default). DeepSeek-V4.1 gives an image's span at most the release's 1024 prompt positions (fewer
with `--vision-max-merged`) at `auto` and `high`, and a quarter of that at `low`.
