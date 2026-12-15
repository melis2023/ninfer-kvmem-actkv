# HTTP serving

`build/apps/ninfer-serve` loads one v3 `.ninfer` artifact and exposes OpenAI-, Anthropic- and
llama.cpp-compatible HTTP endpoints over one resident NInfer Engine, or serves a catalog of
artifacts as a [router](#several-models-router), one Engine per loaded model.

## Start the server

See [CUDA synchronization](cli.md#cuda-synchronization) for the shared `NINFER_CUDA_SYNC` setting.
The options can also come from a file: `--config FILE` reads them, the command line overrides the
file, and `configs/` holds one for each [launch recipe](recipes.md)
([launch configuration files](cli.md#launch-configuration-files)). A Hugging Face repository,
`OWNER/REPO` or `OWNER/REPO:FILE`, may stand for the artifact's path: the server fetches the file
into the Hub's cache before it starts ([artifacts from the Hub](cli.md#artifacts-from-the-hugging-face-hub)).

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
except for a Flash-Next artifact with its MTP block and host experts, or a Gemma 4 artifact with its
assistant and host or disk experts, which drafts three tokens a round (`--spec none` turns that off).
A selected backend also loads the artifact's optimized proposal head when it stores one
(`--full-draft-head` keeps the full output head instead). DFlash on 35B-A3B and DFlash2 on
Qwen3.8-27B can be combined with `--vision`; each accelerates generated-text decode after multimodal prefill, while Vision encode
and prefill remain outside speculative acceleration. A later request cannot enable a capability
omitted at startup. The artifact need only contain the Text backbone and the optional components
selected for this process.

### Adaptive MTP

With `--adaptive-mtp`, `--draft-tokens K` is the most drafts an MTP round verifies; every round
still proposes `K` for the next one. Each request tracks how far its drafts survive, position by
position, with a fast and a slow moving average; the Engine prices each verification width from
the round times it has measured at that width and batch size (a width not yet run is priced from
a relative cost shape scaled by the widths that have) and picks the width with the most expected
committed tokens per second over this round and the next. A width changes only after it has won
several rounds, and a width is probed upward when every row's drafts have kept surviving. While
three drafts are ready the width stays at three or more, so the Engine captures CUDA Graphs for
widths `min(3, K)..K`: the graph memory, and the startup capture time, grow with the number of
widths. Committed tokens are still the target's greedy choices, but attention splits its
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
graph class instead of 96 MiB ([context and memory](cli.md#context-and-memory)), 1,152 MiB for these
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

The Flash-Next, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 Engines verify a round's rows packed at their
own widths: a request verifies its anchor and the drafts it can take (its own extent after the
draft floor, a lookup's length, and its output budget), not the widest request's. A round where a
request gathers logprobs keeps every request at the round's width. With `--adaptive-mtp` these
Engines also plan each request's extent (the Flash-Next Engine only a lone request's, see below):
they price a round by the rows it verifies, from the round times measured at each total, and keep
the extents that give the most expected committed tokens per second, so a request whose drafts stop
surviving verifies fewer of them while one whose drafts survive verifies all. The Qwen3.5 Programs
keep one width per round (their verification runs from CUDA Graphs per batch and width; attention
and Gated DeltaNet already skip the columns past each request's extent). The Flash-Next Engine's
controller picks the width of a lone request's round; a round of several requests drafts three
steps at most, each request verifying its drafts up to the floor: a
batch drafts until each of its requests has reached the floor or the round's width, so wider rounds
ran nearly every step for all of them and were slower than plain steps
([MTP with several requests](qwen3-8-flash-next.md#mtp-with-several-requests)).

The Inkling 2 Engine also times a lone DSpark or DFlash2 request's rounds against plain decoding, since at a
long context a round can cost more than the tokens it keeps save. It keeps decayed sums of the
tokens committed and the seconds spent in the running mode; every 64 steps it runs the other mode
for a few (4 plain steps, or 8 rounds while the request decodes plainly, after one warm-up step
each) and switches when that mode committed tokens more than 3% faster. A plain step only slows
down as the context grows, so while rounds lead the plain rate last measured by more than 10% the
plain probe is skipped. Plain steps still write the drafter's caches, so a round can follow any
plain step, and both modes commit the target's own tokens, so the text does not change. A new
request starts with drafts.

### MTP attention window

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

### Vision residency

`--vision` keeps the Vision tower, its encode workspace and the item handoff resident for the
process lifetime. `--vision-residency overlay` removes that cost on memory-tight cards: the tower
lives in pinned host memory, the sequence plan reserves nothing for Vision, and each image is
encoded inside a bounded window whose device memory is borrowed for the duration of the encode.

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
with AVX2/FMA kernels. Its budgets, layout and measurements are in [Gemma 4](gemma4.md#images-and-video).
DeepSeek-V4.1 keeps its tower `resident` or `overlay`, which streams the 32 blocks' matrices
through a two-block device window as Gemma 4's does, and refuses `cpu`
([DeepSeek-V4.1](deepseek-v41.md#images)).

### Image detail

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

## Several models (router)

Started with `--models-dir` or `--models-preset` and no artifact path, the server is a router in
llama.cpp's sense: it serves every model of a catalog at one address, loads each on demand, and
keeps at most `--models-max` loaded at once (default 1, 0 for no limit). Where llama.cpp's router
starts one server process per model, every model here is an Engine in the one process.

```bash
./build/apps/ninfer-serve --models-dir models --models-max 1 --model-suspend \
  --max-context 65536 --sleep-idle-seconds 600
```

- `--models-dir DIR` serves every `.ninfer` directly in `DIR` under its file stem, and every
  subdirectory holding exactly one `.ninfer` under the subdirectory's name.
- `--models-preset FILE` is an INI file in llama.cpp's preset format. `[*]` holds options for every
  model; any other section is a model: `model = PATH` (or `artifact`), `alias = a, b` for further
  names, `load-on-startup = true`, and any serve option without its leading dashes, as in a
  [launch configuration file](cli.md#launch-configuration-files): `kv-capacity = 65536`, a switch
  `model-suspend = true` or `false`, and every other word (`device-profile = off`) the option's
  value. A section named after a model of `--models-dir` configures that model and needs no path.
  Comments start with `;` or `#`.
- Each model's options are layers, lowest first: `[*]`, the model's own section, the router's
  `--config` files, then the router's command line. A later layer overrides an earlier one by the
  rules of [launch configuration files](cli.md#launch-configuration-files). Each model is
  configured exactly as a single-model server started with those options would be, except that the
  host, port and API key are the router's.

A request names its model in the body's `model` field (POST) or in the `model` query parameter
(GET); a request that names none gets the most recently used loaded model. A model that is not
loaded is loaded first, or woken when it sleeps, unless `--no-models-autoload` is set (per request,
`?autoload=0|1` overrides it; `--models-autoload` names the default); the request then fails with
503 `model_not_loaded`. An unknown name
is a 404 `model_not_found`, and a failed load a 503 `model_load_failed`.

To make room, the least recently used model without requests in flight goes to sleep when it was
started with [`--model-suspend`](#model-suspend), and is unloaded otherwise. A sleeping model keeps
its Engine, host caches and retained conversations and gives back its device memory; it wakes in
about two seconds where a cold load takes over ten (27B, RTX 3090: 1.8 s against 11.6 s), and its
retained conversations reuse their prefixes as before. A model with requests in flight is never put
to sleep or unloaded under them: the request that needs the room waits for them to finish (up to
ten minutes, then 503). When every loaded model has requests in flight and the request has waited
`--models-switch-seconds N` (default 30), the least recently used busy model that has been loaded
for `--models-hold-seconds N` (default 60) drains: it takes no new requests, which wait as for a
model that is not loaded, finishes the ones it runs, and then makes way, and the room it leaves goes
to the model the waiting request asked for before any other. A model under constant load so lets
the others in after the switch delay plus its longest running request, and the hold time keeps two
loaded models from changing places on every request. `--models-switch-seconds 0` never drains a
model. `--sleep-idle-seconds N` puts a model idle for N seconds to sleep (it needs
`--model-suspend`) and `--unload-idle-seconds N` unloads one; both apply to a single-model server
too. Only requests count as use: polling a model's state (`/props`, `/metrics`, `/slots`) does not
keep it awake. A model whose Engine fails Engine-wide is unloaded and loads again on its next request
(see [Stop the server](#stop-the-server)).

On an RTX 3090 with Ternary Bonsai 2 27B and Qwen3.8-27B in the catalog (`--models-max 1
--max-concurrency 8`), eight clients sent Bonsai 512-token requests one after another and a ninth
asked Qwen3.8-27B for 16 tokens 30 s in. Its answer came 54.8 s later: the 30 s switch delay,
Bonsai's running requests (7.8 s) and Qwen's load (10.9 s). Without draining it waited 224.3 s,
until the eight clients stopped. Bonsai's longest request took 29.5 s against 16.6 s: the requests
sent during the switch waited for Qwen's answer and Bonsai's load (8.8 s).

| Method and path | Behavior |
|---|---|
| `GET /models` | every catalog model: `status.value` (`unloaded`, `loading`, `loaded`, `sleeping`, `unloading`), `status.args` (its serve arguments), `status.draining` while a loaded model takes no new requests to make way for another, `status.failed` and `status.error` after a failed load, `aliases`, `path`; a loaded or sleeping model adds the fields of [`GET /v1/models`](#models) |
| `POST /models/load` | `{"model": "<id>"}`: load the model, or wake it when it sleeps |
| `POST /models/unload` | `{"model": "<id>"}`: unload it once its requests have finished |
| `POST /models/sleep` | `{"model": "<id>"}`: NInfer's addition, put an idle model to sleep; `409 model_busy` while it has requests |
| `GET /models/sse` | one event per status change: `{"model": "<id>", "event": "model_status", "data": {"status": "<state>"}}`, with `failed` and `error` after a failed load |

Read-only endpoints (`/props`, `/slots`, `/v1/load`, `/metrics`, `/v1/models/{id}/residency`) report
a sleeping model as it is and neither load nor wake it. Neither do `/tokenize`, `/detokenize` and
`/apply-template`, which run on the host. The `/models` routes exist on a single-model server too,
whose catalog is its one model.

## Structured output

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
A costly mask holds only its own request. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next run the decode step
without it: the row keeps its logits and samples once the mask is ready, while the other requests
go on. The Qwen3.5 family computes such a request's next mask after each of its tokens and leaves
the request out of decode rounds until the mask is ready. A mask over 5 s fails its request with
an explicit error, and so does a Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 or Flash-Next decoding request without a token for 120 s
([Gemma 4](gemma4.md#structured-output)). A generated token the grammar does not admit, which the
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
Explicit thinking and thinking budgets are supported: reasoning is returned in its normal channel,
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
format.

The native tool envelope restricts calls to declared names and emits each declared parameter at most
once, in the declaration order shown in the prompt. A non-strict tool's parameter values are free
text; delimiter spellings that would make Qwen XML ambiguous are excluded.

A tool marked `strict: true` (Chat `function.strict`, the Responses and Anthropic tool `strict`)
gets its arguments under its parameters' JSON Schema, in the Qwen XML form the chat template
shows (`<parameter=NAME>`, a newline, the value, a newline, `</parameter>`): a string value is raw
text and any other value JSON, required parameters appear, undeclared ones cannot, and the schema
rules above apply. The schema must describe an object and cannot use `uniqueItems`. This holds
with or without a response format; without one, text around the calls stays free and only the
calls are constrained, starting inside the opened call when `tool_choice` forced it. DeepSeek-V4.1's
strict calls follow the same rules in its DSML form (`<｜DSML｜ parameter name="NAME"
string="true">` for a string value, `string="false">` and the JSON for any other). Inkling 2's
strict calls hold the JSON its call blocks carry, `{"name":NAME,"args":{...}}` with the arguments
under the schema; beside a response format its call blocks come before the text block that holds
the response, or the turn holds call blocks and no text block. Gemma 4 and
Flint refuse strict tools with HTTP 400, as their own tool-call markup has no grammar here; Flint
also refuses a response format beside tools. Without
`--structured-output`, Chat Completions treats `strict` as the advisory flag OpenAI-compatible
servers commonly do and runs the tool non-strict; Responses and Anthropic Messages refuse it with
HTTP 400 `strict_tools_not_supported`, unless `--unconstrained-response-format` lets it run
non-strict.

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
`bad_words N rewinds, D dropped, T` when a request rewound, and [Metrics](#metrics) sum the three
over completed requests.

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
- Every device of the server. Every 5 s the process copies 4 bytes to the device, runs a one-thread
  kernel and copies the word back, on a stream of its own. A probe past the limit prints
  `ninfer: CUDA device <D> has not finished a probe ...`. This also covers a device that no thread
  waits for: an idle server, or a thread held inside a kernel launch or a copy from pageable memory.
  The probe does not see one stream stop while the device still runs the others; the waits do.

Either message is followed by `abort()`, as on a CUDA error: the process ends with `SIGABRT`, or,
as a container's PID 1, which ignores its own `SIGABRT`, with the fault glibc's `abort()` raises
next (a general-protection fault in libc on x86-64). Only a new process recovers the device, so run
the server under a supervisor that restarts it, such as a container restart policy. Time the process
stands still (a stop signal, a debugger, a paused container) does not count toward the limit.
[`NINFER_DEVICE_STALL_SECONDS`](cli.md#device-stall-watch) changes the limit or turns both watches
off.

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | process health and build version (see [Server version](#server-version)) |
| `GET /v1/load` | serving capacity, current load, and monotonic token counters (see [Load](#load)) |
| `GET /metrics` | Prometheus text with llama.cpp's `--metrics` series plus NInfer's (see [Metrics](#metrics)) |
| `GET /stats` | the `/v1/load` snapshot plus the ingress peak and every Engine counter since startup (see [Stats](#stats)) |
| `GET /slots` | per-cell occupancy of the private context cache (see [Slots](#slots)) |
| `POST /slots/{id}?action=save\|restore\|erase` | save a retained session to a file, restore one, or evict one (see [Slots](#slots)) |
| `POST /shutdown` | the graceful stop with the Ctrl+Break semantics; registered only when `--admin-token` is set, on the main listener (see [Stop the server](#stop-the-server)) |
| `GET /props` | llama.cpp-shaped server properties: default sampling, context, lanes, modalities (see [Props](#props)) |
| `GET /lora-adapters` | the loaded LoRA adapters with their ids and startup scales (see [LoRA adapters and control vectors](#lora-adapters-and-control-vectors)) |
| `GET /v1` | endpoint index for the announced API base: the model alias and this table |
| `GET /v1/models` | configured OpenAI model alias, effective context limit (`max_model_len`, also as `context_window` and `context_length`), input modalities (`modalities.vision` and an OpenRouter-style `architecture`), and a llama.cpp-compatible `meta` object (see [Models](#models)) |
| `GET /v1/models/{id}` | lookup of the configured alias with the same fields |
| `GET /v1/models/{id}/residency` | whether the model is resident or suspended, what a suspend releases and holds (see [Model suspend](#model-suspend)) |
| `POST /v1/models/{id}/suspend`, `POST /v1/models/{id}/resume` | give the model's device memory back while idle, and take it again (`--model-suspend`) |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/completions` | OpenAI legacy completion of a raw prompt (see [Raw-prompt completion](#raw-prompt-completion-and-the-tokenizer)) |
| `POST /completion`, `POST /completions` | llama.cpp's native completion of a raw prompt |
| `POST /tokenize`, `POST /detokenize` | the model's tokenizer, in llama.cpp's shape |
| `POST /apply-template` | the prompt a chat request renders to, as text, without generation |
| `POST /v1/rerank`, `POST /rerank` (and `/reranking`) | documents ranked by relevance to a query, scored by the model (see [Rerank](#rerank)) |
| `POST /v1/systemone` | typed questions about a state answered by the model, TypeSafe's System One API (see [Typed decisions](#typed-decisions)) |
| `POST /v1/decisions` | the same reads in OpenAI's Decisions API shape |
| `GET /models`, `POST /models/load\|unload\|sleep`, `GET /models/sse` | llama.cpp's router API: the catalog and its lifecycle (see [Several models](#several-models-router)) |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |
| `POST /v1/answer_now` | end a running reply's thinking now; the reply answers in the same response (see [Answer now](#answer-now)) |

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
`max_tokens` are the [default output limit](#default-output-limit): `-1`, llama.cpp's "no fixed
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
([toolkit gates](build-linux.md#cuda-toolkits)), so a report needs both. A portable release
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
device, releases and if necessary rebuilds the context cache, and keeps serving the queue. A
Flash-Next model file read that fails (disk experts or n-gram rows) likewise fails only the running
requests, with `unavailable`. Non-finite logits (a token the sampler cannot name) end only the
request whose row produced them, with an HTTP 500 `numerical_failure` error or an error event on a
started stream, and the other requests continue. A NaN that reaches a MoE router first (an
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
  [Execution behavior](#execution-behavior); `kv_capacity_tokens` is the resolved page-aligned Main
  KV pool and `kv_page_tokens` its page size. An Engine without KV pages (Gemma 4, Flint,
  DeepSeek-V4.1, Inkling 2, Qwen3.8-Flash-Next; `kv_capacity_pages` 0) gives each sequence a cache
  of `max_context` positions, so its `kv_capacity_tokens` is `max_context` times `max_concurrency`.
- `requests.admitted` counts requests holding ingress capacity, from preparation until the response
  is released; a new generation request is rejected with `server_overloaded` (HTTP 429, or 529 on
  Anthropic endpoints) when it would exceed `max_admitted_requests`. `running` counts occupied execution lanes (at most
  `max_concurrency`), of which `prefilling` are the lanes that own a staged prefill and
  `decode_ready` the lanes in the decode batch. `waiting` counts requests submitted to the Engine
  FIFO that have not been admitted to a lane, including those held back until their KV entitlement
  fits.
- `occupancy` reports current Main KV pages (and tokens), Device and Host StateImage slots, and Host
  KV bytes in use. Main KV occupancy includes retained reusable prefixes, which the resource planner
  may evict under pressure, so a full pool does not by itself mean new requests will wait. Gemma 4,
  Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next keep their device KV without pages
  (`kv_capacity_pages` 0): their `device_main_kv_tokens` is the sum of their sequences' cached
  lengths, a retained conversation's included, and their pages and StateImage slots stay 0.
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
the request log's `throughput` record (see [Structured request log](#structured-request-log)):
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
management on every device and cannot be combined with `--wddm-evictable-budget`. Gemma 4,
Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next have no suspend and refuse the flag at
startup.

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
suspended server resumes it to save the prefix cache and the disk tier when `auto_resume` is set;
otherwise it exits without saving what only the device held.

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

A slot is one private context-cache cell: the place a finished conversation is retained so its next
turn reuses the cached prefix. There are `--max-private-continuations` slots. `GET /slots` lists them
like llama.cpp's endpoint and reads only published state, so it never waits on the GPU:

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
servers do not support persistence. Files are written to a temporary name and renamed, and end
with a checksum that restore verifies before it allocates anything. Slots belong to the
checkpoint catalog: `--slot-save-path` selects it in place of the default hybrid prefix cache, and
the slot options are refused with `--use-alt-prefix-caching` and `--no-prefix-reuse`. They are
independent of the disk tier
(`--disk-kv-path`), which spills evicted conversations on its own, keyed by prompt digest.

On Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next a slot is one of the Engine's
`--max-concurrency` sequences, and its session what the sequence holds once no request runs on it.
A save copies the session into the [context cache](#context-cache-of-the-other-families) and
writes its images to the file: its checkpoint (where a next turn that renders the last reply again
resumes) and its end. A restore reads them back into the cache and the end into the sequence, so
the next turn resumes as it would have on the live server. A file restores only on a server of the
same artifact, KV format and drafter, and ends with a checksum that restore verifies first; the
host cache (`--host-cache-mib`) must hold its images. These families refuse `--auto-save-evicted`
at startup. Inkling 2 on an RTX 3090, a 4,073-token session: two images in 587 MiB, saved in 1.8 s
and restored in 0.76 s; after a restart and a restore, the next turn reused the same 4,026 tokens
as on the live server, with the same tokens and log probabilities.

Errors: `409 slot_busy` while the slot or any context-cache transaction is in use (retry),
`409 slot_session_mismatch` for a failed `if_digest`, `400 invalid_slot`, `invalid_action`,
`invalid_filename`, and `400 slot_save_failed`/`slot_restore_failed` for a missing, corrupt or
incompatible file or a slot with nothing to save. A failed restore leaves the slot empty.

With `--auto-save-evicted`, a session last saved to or restored from a file is written back to that
file, on a background thread, before an involuntary eviction destroys it. Continuing the
conversation keeps the binding, so the file tracks its newest turn. An explicit erase never writes.
A spill never replaces a file with a shallower copy of the session than the last save or restore
recorded, and at most two spills wait for the writer. An explicit save, restore or erase of a file
supersedes every spill of it still waiting (a restore first writes the waiting spills of the file it
reads, so it reads the newest state). The operational log reports each spill, skip or failure. Snapshots are uncompressed. Besides its KV pages, a session stores one recurrent-state
image per checkpoint it retains (endpoint, rewrite checkpoint, long anchors), about 150 MB each on
the 27B, so even a short session is a few hundred MB: a 39-token Qwen3.8-27B session saved as
295 MiB, with save and restore at about 0.3 s each on an RTX 3090.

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
| `ninfer:bad_words_rewinds_total` | counter | [banned-word](#banned-words) rewinds of completed requests |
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
| `ninfer:kv_lease_parked_requests_total` | counter | requests [parked](#parking) because a `--kv-lease-growth` window could not grow: the sequence ended and the request queued again where it stood (a request parked twice counts twice) |
| `ninfer:parked_requests` | gauge | parked requests waiting in the queue to resume |
| `ninfer:context_selections_total{source}` | counter | admissions by the context-cache source they started from: `root` (a miss, prefilled from token zero), `private_endpoint`, `private_turn_closure`, `private_response_replay`, `private_long_anchor`, `shared_stable_prefix`; the hit rate is 1 - root / all |
| `ninfer:context_pressure_events_total{event}` | counter | what pressure planning did to inactive owners: `private_owner_evicted`, `private_owner_degraded`, `shared_owner_evicted`, `shared_owner_degraded`, `checkpoint_dropped` |
| `ninfer:context_pressure_searches_total{result}` | counter | pressure planning searches: `started`, `budget_exhausted`, `maximal_fallback` |
| `ninfer:context_transfer_bytes_total{object,direction}` | counter | context-cache bytes moved between Device and Host: `object` `state`, `main_kv` or `backend_kv`, `direction` `d2h` or `h2d` |
| `ninfer:context_transfer_seconds_total` | counter | time admissions waited for context-cache transfers |
| `ninfer:context_historical_fork_hits_total` | counter | admissions that forked a historical checkpoint instead of the latest endpoint |
| `ninfer:context_occupancy{pool}` | gauge | `device_state_slots`, `host_state_slots`, `device_main_kv_pages`, `device_backend_kv_pages`, `device_kv_tokens`, `host_kv_bytes` in use; an Engine without KV pages (Gemma 4, Flint, DeepSeek-V4.1, Inkling 2, Qwen3.8-Flash-Next) has only `device_kv_tokens` and `host_kv_bytes` |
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
images carry llama.cpp's WebUI at the release `scripts/fetch-webui.sh` pins; the Windows packages
carry none. The build never downloads anything: `scripts/fetch-webui.sh [tag]` unpacks one of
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
[same trusted certificates](#trusted-certificates) as media URL fetches; it never retries an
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
  [`--media-urls`](#media-urls); image `detail` `auto`, `high` or `low` (see
  [image detail](#image-detail));
- nonnegative `max_completion_tokens` and the legacy `max_tokens` spelling; zero performs prompt
  processing without generation; llama.cpp's `-1` ("no limit", the WebUI's default) and omitting
  both apply the [default output limit](#default-output-limit); llama.cpp's `n_predict` overrides
  both, as on llama.cpp's server, and any negative `n_predict` is no limit;
- `temperature` (any value from `0`, with no upper bound), `top_p`, presence/frequency penalties
  (any finite value), and signed integer `seed`;
- the compatible `top_k` and `min_p` (`0..1`) sampler extensions; `top_k` is a non-negative
  integer, and a value above the sampler's 64-candidate domain is clamped to 64 rather than
  rejected, on every endpoint and in `post_thinking`; the request log records the effective value;
- the `post_thinking` extension object (see [post-thinking sampling](#post-thinking-sampling));
- up to four non-empty stop strings, applied to both reasoning and answer output;
- the `ignore_eos` benchmarking extension shared with vLLM, SGLang and llama.cpp: a boolean,
  default `false`, that drops the checkpoint's own stop tokens so generation runs to the output
  budget (`finish_reason:"length"`) unless a caller-supplied stop string or context capacity ends
  it first. Caller stop strings still apply; any other value type is rejected with 400. Output past
  the model's natural end is not meaningful text. `/v1/responses` and `/v1/messages` do not
  honor it;
- vLLM's `bad_words`, strings that the reply never contains, with `--structured-output` (see
  [Banned words](#banned-words));
- `n:1` and text-only `modalities`;
- `response_format` of type `text`, `json_object`, or `json_schema` (`name`, optional
  `description`, `schema` and `strict`), and the vLLM and llama.cpp constraint fields
  (`structured_outputs`, `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`,
  `grammar`); they need `--structured-output` and are enforced token by token, see
  [Structured output](#structured-output);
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
  [Structured output](#structured-output)), and `parallel_tool_calls:false`, honored by keeping
  the first call;
- assistant tool-call history, tool-result messages, and legacy function-call history;
- the top-level `reasoning_effort` field, where the `default` and `auto` aliases resolve to the
  server-configured level;
- `enable_thinking` and `preserve_thinking`, either at top level or in
  `chat_template_kwargs`;
- the `graft` extension selecting a [prompt graft](#prompt-grafts);
- llama.cpp's `lora` field, the request's [LoRA adapter scales](#lora-adapters-and-control-vectors);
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
Gemma 4's, Flint's, DeepSeek-V4.1's and Inkling 2's tool calls are read by their own decoders and are not
recovered from their reasoning. Instead, when the request declares tools, a call that Gemma 4, Flint
or Inkling 2 opens while its reasoning is still open ends the reasoning there, as the close marker
would, and is read as a call: Gemma 4 can open `<|tool_call>` without writing `<channel|>` first.
Each of these models opens a call with one token. DeepSeek-V4.1 opens a calls block with several
tokens of text, so a block inside its reasoning stays reasoning.

Messages enter the selected template in their input order, except that a Gemma 4 assistant message
with both text and tool calls enters it as two messages of one turn, so that its text renders before
the calls ([Gemma 4](gemma4.md)). The maintained Qwen templates keep system/developer messages at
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
stored in the artifact. See the [CLI guide](cli.md#text-input) for an example.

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
least 1024 and below `max_tokens`, per that protocol). A request that does not think receives no
cap, whatever it sends. The models of Inkling 2, Flint and Gemma 4 open their reasoning themselves:
an Inkling 2 chat request always takes the cap, a Flint one unless it turns thinking off, and a
Gemma 4 one when it turns thinking on.

Add `--default-thinking-budget 512` to the startup command to cap model-origin thinking at 512
tokens for every thinking-enabled request.

Generated reasoning closes at a `</think>` followed by a line break (the model writes
`\n</think>\n\n`) or by the end of the turn. A `</think>` the model quotes while reasoning,
followed by a space, punctuation or other text on the same line, stays reasoning, so the rest of
the thinking is not published as the answer. A marker at the end of a decode round waits for the
next byte; the token that confirms it is not counted as thinking, and a stop token right after it
ends the thinking there. Under a grammar (`response_format`, strict tools) the reasoning cannot
contain the marker, so its first `</think>` is the close whatever follows it. A chat template that
writes the answer right after `</think>` ([Qwen4-35B-A3B's](qwen4-35b-a3b.md#chat-template))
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
open no other (`<think>` or `<|channel>` is masked).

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
- **Gemma 4, Flint and Inkling 2.** The guard reads the thought channel (Flint: the `<think>`
  block; Inkling 2: its `<|content_thinking|>` blocks, counted across the blocks of one response)
  the model opens and counts its tokens, and `conclude` closes it as a reached budget does: Inkling
  2 with the guidance and `<|end_message|>`, Flint with the guidance and `</think>`, Gemma 4 with
  the guidance and `<channel|>`. DeepSeek-V4.1 concludes as Qwen does, with the same guidance and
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
at its first round. Gemma 4, Flint and Inkling 2 close the reasoning block they opened, as their
budget does, and can open no other in that response.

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
tool call or prefills the assistant turn is served as if it were unset. `none` turns thinking off
by default; any other value conflicts with `--no-thinking` and fails startup. Request logs record
only the effort a request named itself: one the server default filled in is logged as `null`, and
`server_start` records the default as `default_reasoning_effort`.

`preserve_thinking` controls reasoning retention according to the selected template. Request
options override server defaults set with `--no-thinking` and `--preserve-thinking`. Unspecified
thinking, effort and preservation options use the template's defaults; the Qwen3.8 template's effort
is `xhigh` ([templates](weight-conversion.md#resources-files-and-inspection)). A client that sends no
effort, as Qwen Code 0.25.3 did in a
[field report](performance/field-reports.md#rtx-4090-qwen-code-with-dflash2), therefore thinks at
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

### Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be base64 data URLs, or HTTP(S) URLs on a server started with
[`--media-urls`](#media-urls), as this example needs.

### Media URLs

The server fetches the HTTP(S) image and video URLs of a request (Chat Completions, Responses,
Messages, `/v1/systemone` and `/v1/decisions`) only when it is started with `--media-urls SIZE`,
for example `--media-urls 20M`, or `media-urls = 20M` in a
[launch configuration file](cli.md#launch-configuration-files). SIZE is the largest file that one
URL may return: a number with the unit `K`, `M` or `G`, each a power of 1024 (`KB`, `KiB` and the
like are the same), at most `256M`. The default `0` refuses every media URL with 400
`media_urls_disabled`; data URLs need no option. A request's media together stay within 256 MiB
and `--max-request-mib`.

A fetch:

- uses HTTP or HTTPS only, verifies the server's TLS certificate and host name, and sends no
  credentials, goes through no proxy and decodes no `Content-Encoding`;
- connects only to the address that the host name resolved to, and only when that address is
  outside loopback, private, shared, link-local, documentation, benchmarking, reserved and multicast
  networks, including the IPv6 forms that carry such an IPv4 address;
- follows at most 3 redirects, checks each new address the same way, and refuses a redirect from
  HTTPS to HTTP;
- stops at SIZE bytes, 5 s without a connection, 60 s in all, or the request's deadline or
  cancellation.

A refused URL or address returns 400 `invalid_media`, a file over SIZE 400
`media_budget_exceeded`, a failed fetch 502 `media_fetch_failed` (an untrusted certificate among
them) and a timeout 504 `media_fetch_timeout`.

#### Trusted certificates

HTTPS (media URLs and the [MCP relay](#webui)) uses Mbed TLS 4.3.0, which every build compiles in
from its pinned release (TLS 1.2 and 1.3), so no build needs a system TLS or HTTP library. It
trusts the PEM bundle that the `SSL_CERT_FILE` environment variable names, else the certificate
directory that `SSL_CERT_DIR` names, else the system's certificates: on Windows the certificate
store, on Linux the first of `/etc/ssl/certs/ca-certificates.crt`, `/etc/pki/tls/certs/ca-bundle.crt`,
`/etc/ssl/ca-bundle.pem`, `/etc/pki/tls/cacert.pem` and `/etc/ssl/cert.pem` that exists (else the
first of the directories `/etc/ssl/certs`, `/etc/pki/tls/certs` and `/usr/share/ca-certificates`).
The container images install Ubuntu's or Debian's `ca-certificates`. A host without any of these
needs `SSL_CERT_FILE`.

### Media formats

Linux builds, the Linux archives and the container images contain FFmpeg 9.0.2, built with only
these formats ([`cmake/NinferFFmpeg.cmake`](../cmake/NinferFFmpeg.cmake)):

| Media | Formats |
|---|---|
| Images | JPEG, PNG, WebP, BMP, GIF, PPM, PGM, PBM |
| Video containers | MP4, MOV, WebM, Matroska, animated GIF |
| Video codecs | H.264, HEVC, AV1, VP8, VP9, MPEG-4 Part 2 |

Decoding ignores audio tracks. A file in another format returns HTTP 400 `invalid_media`.
`tests/test_media_decode.cpp` decodes a sample of each listed format and refuses AVI, FFV1 video
in Matroska and TIFF. The Windows archives decode through the FFmpeg DLLs they ship, which come from
vcpkg and have a different set of formats; PNG images decode without FFmpeg there.

Text and media requests use one complete-prompt context contract. After chat-template rendering and
media-token expansion, the result must fit Engine `--max-context`. The current Vision runtime also
has a 32,768 merged-token envelope (131,072 raw patches); the effective Vision limit is therefore
`min(--max-context, 32768)`. There is no fixed image/video item-count limit: item count is admitted
through aggregate source-byte, decoded-pixel, raw-patch, Vision-token, and live-memory budgets.

Media cache misses run as independent decode → resize → BF16-pack tasks on a bounded host worker
pool. Prepared payloads are keyed by SHA-256 of the acquired bytes plus modality, so repeated media
in later requests reuses the exact immutable BF16 patch input; concurrent identical misses use one
single-flight build. `--media-cache-mib` bounds LRU-retained payloads, while
`--media-live-mib` bounds every cache-, request-, or runtime-referenced payload. Cache eviction does
not invalidate a request reference, and live bytes are returned only when the final reference is
released. A request-level preparation gate derived from the live limit prevents concurrent partial
builds from deadlocking the memory account.

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded`, including
the prepared token count and configured context ceiling. A media preprocessing resource rejection
returns HTTP 400 `media_budget_exceeded`. HTTP 413 `request_too_large` is reserved for a raw request
body that exceeds `--max-request-mib` before JSON parsing; it is not used for model-context or media
resource errors.

## Raw-prompt completion and the tokenizer

llama.cpp's native `POST /completion` (also `/completions`) and OpenAI's legacy
`POST /v1/completions` continue a raw prompt: no chat template, no reasoning block, no tool
parsing. The text the model generates is returned as it is, `<think>` tags included, and its
special tokens are not. The prompt is a string, an array of token ids, or token ids and strings
mixed (`[248045, "user\nHi"]`); special-token text in a string encodes as that token. llama.cpp's
array of several prompts is refused (`multiple_prompts_not_supported`): one request produces one
completion. A one-element array is that one prompt.

```bash
curl http://127.0.0.1:8080/completion -d '{"prompt": "The capital of France is", "n_predict": 16,
  "temperature": 0, "stop": ["\n"]}'
curl http://127.0.0.1:8080/v1/completions -d '{"prompt": "The capital of France is",
  "max_tokens": 16, "stream": true, "stream_options": {"include_usage": true}}'
```

Both accept `temperature` (below zero samples greedily), `top_k` (zero or below is the widest
candidate set, 64), `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`, `seed` (negative for
a random one), `stop` (a string or up to 32 strings), [`bad_words`](#banned-words), `ignore_eos`,
`stream`, `timings_per_token`,
`response_format`, the vLLM and llama.cpp constraint fields of [Structured
output](#structured-output) (`grammar` among them), and llama.cpp's `cache_prompt` (`false` keeps
the request out of the context cache). The output limit is llama.cpp's `n_predict`, then
`max_tokens`. Any negative `n_predict` is no limit; so is any negative `max_tokens` on
`/completion`, and `-1` on `/v1/completions`. Omitted, it is the [default output
limit](#default-output-limit).
llama.cpp sampler controls NInfer does not have are accepted at their neutral values and refused
otherwise, each with `<field>_not_supported`: `repeat_penalty` (1), `typical_p` (1), `tfs_z` (1),
`dynatemp_range` (0), `mirostat` (0), `xtc_probability` (0), `dry_multiplier` (0), `top_n_sigma` (0
or below), `n_probs` (0), `n_indent` (0) and `t_max_predict_ms` (0 or below); a nonzero
`logit_bias` is refused too. `lora` sets the request's
[LoRA adapter scales](#lora-adapters-and-control-vectors). `samplers`, `n_keep`, `min_keep`, `id_slot` and the parameters of the
controls above are accepted without effect.

`/completion` adds llama.cpp's `json_schema` (the bare schema; `{}` admits any JSON object; needs
`--structured-output`), `return_tokens`, `return_progress` and `response_fields` (the response
keeps only the named fields; `generation_settings/n_predict` names a nested one and is reported
under that path). Its response is llama.cpp's object: `content`, `tokens` (with `return_tokens`),
`stop`, `stop_type` (`eos`, `word` with `stopping_word`, `limit`, or `none`), `tokens_predicted`
(the stop token included), `tokens_evaluated` (the prompt), `tokens_cached` (prompt tokens the
context cache supplied), `prompt` (as text), `generation_settings` (the settings the request
resolved to), `has_new_line`, `truncated` (always false: NInfer never shifts the context),
`id_slot`, `model` and `timings`. Streamed, each event carries the next `content` with the running
`tokens_predicted`, and the last is the full object with an empty `content`; the generated token
ids, which the chunks do not carry, come in that last object's `tokens`. There is no `[DONE]`.

`/v1/completions` adds OpenAI's `echo` (the prompt text precedes the completion, and opens the
stream) and `stream_options.include_usage`, accepts `n`, `best_of` and `logprobs` only at 1, 1 and
0, and refuses a non-empty `suffix` (fill-in-the-middle, `suffix_not_supported`). Its response is a
`text_completion` object with `choices[0].text` and `finish_reason` (`stop` or `length`), `usage`,
and llama.cpp's `timings`; a stream ends with the finish chunk, the usage chunk when asked for, and
`[DONE]`.

The context cache retains a raw request's state at its end, so a prompt that continues an earlier
prompt and its completion (a client resending the conversation with the next turn) resumes from
it. A raw prompt has no message structure to checkpoint inside it, so a prompt of at least 512
tokens also keeps a private checkpoint one token short of its end, from which the same prompt sent
again (a regenerated completion) resumes: measured on an RTX 3090 with a 27B model, a repeated
1,602-token prompt reused 1,601 tokens and its time to first token fell from 615 ms to 26 ms. The
checkpoint costs one more prefill pass, about 20 ms there, which is why shorter prompts go without.

The tokenizer endpoints answer from the host, so they do not wake a sleeping model:

| Method and path | Request | Response |
|---|---|---|
| `POST /tokenize` | `content`; `parse_special` (default true: special-token text encodes as that token); `with_pieces`; `add_special` (accepted; Qwen checkpoints add no BOS) | `{"tokens": [ids]}`, or `[{"id", "piece"}]` with `with_pieces`, a piece that is not whole UTF-8 given as its bytes |
| `POST /detokenize` | `tokens` | `{"content": text}`, special tokens included |
| `POST /apply-template` | a Chat Completions body | `{"prompt": text}`: the prompt the request renders to, the assistant opener included |

## Rerank

`POST /v1/rerank` (also `/rerank`, `/v1/reranking`, `/reranking`) ranks documents by their
relevance to a query, in the shape of Jina's and llama.cpp's rerank API, with the served chat model
as the judge. Each document becomes one prompt in Qwen3-Reranker's formulation -- a system turn
asking whether the document meets the requirements of the instruction and the query, answered only
"yes" or "no", thinking off -- and its `relevance_score` is P(yes) / (P(yes) + P(no)) over the
first answer token's exact log probabilities ("Yes" and "No" counted with them). A general chat
model is not trained as a reranker, so its scores order documents well but are not calibrated
across queries. No startup option is needed.

```bash
curl http://127.0.0.1:8080/v1/rerank -d '{"query": "What is a panda?", "top_n": 2,
  "documents": ["The giant panda is a bear species endemic to China.", "Paris is in France."]}'
```

The request takes `query`, `documents` (strings or `{"text": ...}` objects, at most 1000), `top_n`
(every document by default), `return_documents` (default true) and NInfer's `instruction`, which
says what relevance means (Qwen3-Reranker's default: "Given a web search query, retrieve relevant
passages that answer the query"). The response is a list of `results`, best first, each with its
`index`, `relevance_score` and `document.text`, and `usage.prompt_tokens` over all judgements. A
request with `texts` instead of `documents` follows TEI, as llama.cpp's `/rerank` does: a bare
array of `{"index", "score"}`, with `text` when `return_text` is set. The judgements of a request
run as one branched read ([Typed decisions](#typed-decisions)): the system turn and the query run
once, and each document runs as a branch after them. A Qwen3.5-core model split over several
devices runs no branched reads, and on a Qwen3.5-core model a branch holds at most
`--prefill-chunk` tokens; there, or when a document is longer, the judgements run a lane's worth
(`--max-concurrency`) at a time, each window submitted as one group.

## Typed decisions

`POST /v1/systemone` answers typed questions about a `state` in the shape of TypeSafe's System One
API, as llama.cpp, vLLM and Ollama serve it, and `POST /v1/decisions` takes the same reads in the
shape of OpenAI's Decisions API. The served chat model is the decision model: each question becomes
one prompt -- a fixed system turn asking for one label, then the state, the question and its
options under one-token labels (`A`.. for a choice, `yes`/`no` for a noul, `0`.. for a score),
thinking off (on Flint an empty reasoning block, [Flint](flint.md#what-runs); on Inkling 2 an
opened text block, [Inkling 2](inkling2.md#what-runs)) -- and its answer is read from the first
reply token's exact log probabilities of
those labels (a noul's `yes` and `Yes`, `no` and `No` added up), without sampling past it. No
startup option is needed; every model family reads the labels exactly.

```bash
curl http://127.0.0.1:8080/v1/systemone -d '{
  "state": {"ticket": "My card was charged twice for one order."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "payments and refunds", "shipping": "deliveries"}},
    "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"},
    "tone": {"type": "score", "instructions": "How upset is the customer?",
             "criteria": ["calm", "annoyed", "furious"]}}}'
```

The request takes `state` (a string, or JSON that the prompt shows as its compact text),
`questions` (an object of 1 to 200 question ids, each `{type, instructions, criteria}`, asked in
request order) and optionally `instructions` (context placed ahead of the state) and
`chat_template_kwargs` (accepted for compatibility; thinking stays off). A `choice` lists 2 to 255
options as `{name: description or null}`, a `score` 2 to 10 level descriptions lowest first, and a
`noul` takes no criteria or `{"true": ..., "false": ...}` descriptions. A choice of up to 26 options
is labeled `A`..`Z`; a wider one `00`..`99`, or `000`.. past 100 options, and each label is read a
digit at a time: one read for the first digit, one for the next digit after each first digit, its
probability the product along the label. Unknown fields, `joint` reads and a thinking request are
refused with 400; `audio` and `videos` fields and audio data with 501.

Images and video need a model with a vision tower started with `--vision` (otherwise 501).
System One takes `files` and its alias `images` (arrays of sources), and the `image_url` parts of
a `state` made of chat messages (an array of `{role, content}` messages, or an object with a
`messages` array), which leave the state's text; `/v1/decisions` takes `input_image` parts
(`image_url`, optional `detail`) in its input messages. A source is an image or video data URL
(`data:image/...;base64,...`, `data:video/...`) or an image's HTTP(S) URL, which the server fetches
only with [`--media-urls`](#media-urls). Each source is acquired once per request, before its
reads. Every read places the media, `files` first, then `images`, then the state's own, ahead of
the state, inside the part that the state's cache boundary closes; `state` may be left out of a
request about its media alone. `input_image.file_id` is refused with 400. A label of several
digits keeps the prepared images, their positions and their cache identity as its digits are
appended. Each question's request holds its own copy of the acquired bytes; these copies,
including Runoff's extra requests, are bounded together at 512 MiB.

### Image boxes

System One also accepts `box` questions alongside `choice`, `noul` and `score`:

```bash
curl http://127.0.0.1:8080/v1/systemone -d '{
  "state": "a checkout screen", "images": ["data:image/png;base64,iVBORw0KGgo..."],
  "questions": {
    "visible": {"type": "noul", "instructions": "Is a checkout button visible?"},
    "button": {"type": "box", "instructions": "Where is the checkout button?",
               "criteria": {"step": 0.01, "aggregate": "mode"}}}}'
```

A box needs an image in `files`, `images`, the state's image parts or `conversation`. Its answer has
`type: "box"`, `box: {top, bottom, left, right}`, `confidence`, `aggregate`, and `edges`. Coordinates are fractions
of the whole image, measured downward and rightward from its top-left corner. Each edge is scored
on a grid covering 0 to 1. The optional `criteria.step` defaults to `0.01` and must divide that
interval evenly into 2 to 255 values. Like a choice's options, a grid of up to 26 values (a step of
0.04 or more) is labeled `A`..`Z` and a finer one with digits; Flint, DeepSeek-V4.1 and Inkling 2,
whose tokenizers group digits, refuse digit labels with 400, so they read a box with a step of 0.04 or
more. `criteria.aggregate` is `mode` (default), `mean` or `median`;
the mean is snapped to the nearest grid point, ties to the lower point. Crossed edge pairs are
sorted. Each entry in `edges` reports `modal`, `mean`, `median`, the modal `probability`, and
`moved` when sorting changed that edge. Box confidence is the least concentrated edge's confidence:
one minus its expected distance from the mode divided by a uniform grid's mean distance from 0.5,
clamped to 0..1. Per-edge label masses and readout provenance are under `diagnostics.<id>`.

The normalized box shape follows [TypeSafe's Box primitive](https://docs.typesafe.ai/primitives/box);
the grid controls and the edge details are NInfer's extensions.
This route uses the `images` contract above, rather than TypeSafe's hosted asset-upload protocol.
One box expands into four coordinate questions, which count toward the 200-question read limit.
Multi-digit grids require a read per trie node, so cost is not simply proportional to grid size.
Boxes use the existing vision preparation and context cache; no second model is loaded.
Their coordinates and confidence come from the served chat model, not a calibrated detector.
For an absent target a box still returns coordinates; pair it with a noul and apply the caller's
own visibility threshold. `/v1/decisions` keeps its existing choice/predicate/score contract.

### Read configuration and responses

Five settings change how the questions are asked, in both endpoints:

- `conversation`: an OpenAI chat completion request body (`messages`, and `tools` and
  `chat_template_kwargs` as the agent sent them). Its messages come first, rendered as that
  request's prompt is, with a cache boundary after the last message, so a session the context
  cache holds for the conversation serves every question, which then costs only its own tokens;
  the decision instructions, the state (optional with a conversation) and the question follow in a
  new user turn. The conversation's images and video are read as its request reads them.
- `layout`: `state_first` (the default) or `schema_first`, which puts the questions with their
  options ahead of the state, so the state comes last before the reply. A conversation keeps
  `state_first`.
- `runoff: true` answers each `choice` by Runoff, whose answer does not depend on the options'
  order: every option is first judged alone as a yes-or-no read, the options are kept by
  decreasing odds of yes until they hold 99% of the normalized odds and number at least three,
  and those are compared in listings where each takes every position, their probabilities the
  geometric mean over the listings. An option outside that set keeps its pointwise probability.
  It costs one read per option plus one per kept option. It needs `state_first`.
- `recheck_margin` (0 to 1, default 0): an answer whose `margin` lies below it is read again alone,
  outside any shared pass, and that read is its answer, so near ties do not depend on what else ran
  with them.
- `reasoning_margin` (0 to 1, default 0) with `reasoning_budget` (1 to 65,536 tokens, default
  1,024): an answer whose `margin` still lies below `reasoning_margin` after any recheck is asked
  again with thinking on. The model reasons about the same question greedily in up to
  `reasoning_budget` tokens (the family's control span closes a reasoning cut short), and the
  labels are read exactly at the first token of the answer that follows, which becomes the answer:
  a read whose prompt is the question's, continued by the generated tokens up to that answer.
  `diagnostics.<id>.reasoning` then holds `tokens` (those generated before the answer),
  `one_pass_probabilities` (the answer without reasoning, in the question's option order) and
  `one_pass_margin`, from which a client can mix the two. A reasoning that reaches no answer leaves
  the answer as it was. Each such question costs a generation and a read; a lane's worth
  (`--max-concurrency`) of the generations run at once.

The response holds `answers` by question id: a `choice` with the most likely option, its
`probabilities` by option (summing to 1) and `confidence`; a `noul` with `noul` (the probability of
yes) and the same `probabilities` and `confidence`; a `score` with `score` (the expected level index,
weighted by probability), the `legend` and `probabilities` by level index, and `confidence`. Every
choice/noul/score answer also carries `margin`, its most likely option's probability less the
second's, by which `reasoning_margin` or a client sends a near tie on to reasoning. Probabilities are the softmax over
the labels; `confidence` is the chosen label's probability over
the whole vocabulary, its share of the labels times `diagnostics.<id>.label_mass`, the probability
the model put on the labels at all. `diagnostics.<id>.argmax_is_label` says whether the model's most
likely token was one of the labels, and `readout` whether the labels were read exactly (`exact`) or
from the top alternatives (`top_k`, where a label outside them counts as likely as the least likely
alternative, its upper bound). `usage.input_tokens` sums the prompts of every read and
reasoning, and `output_tokens` counts one token per label read (including subsequent digits and
optional rechecks) and every token a reasoning generated.
The probabilities are those of a general chat model
under this prompt, not calibrated to any data. The Qwen3.5 family reads them from FP32 logits; the
other families' head logits are BF16, so two options such a model scores within one BF16 step (about
0.1 nat at these magnitudes) share one probability. A label the tokenizer does not hold as one token
is refused with 400.

`POST /v1/decisions` takes OpenAI's request -- `input` as a string or user messages with string
content or `input_text` parts, `questions` as an array of `{type, name, instructions}` with
`choices: [{value, description}]` (string or boolean values, echoed with their type) for a `choice`
and `levels: [{label, description}]` for a `score`; a `predicate` is a noul -- within the same
limits, and answers with `answers` in question order: a `predicate` with its `probability`, a
`choice` with `choice`, `probabilities: [{value, probability}]` and `confidence`, a `score` with
`score`, `probabilities: [{value, label, probability}]` and `confidence`, and every answer with its
`margin`; `name` is echoed, null for an unnamed question. `diagnostics` is an array in question
order with each answer's `label_mass`, `argmax_is_label` and `readout`, as System One's carries them
by id. `safety_identifier` is accepted and ignored; streaming, tools and refusal scoring are not
implemented.

Every read of a request starts with the same system turn, context and state, and its prompt carries
explicit cache boundaries after the system turn and after the state, so the first read about a new
state resumes after the system turn. The reads of a request run as one branched read on one lane
(`Engine::submit_branches`): the state runs once, or resumes from the context cache, and each
question runs as a branch that sees only the state and itself, in shared passes that hold no
other request's tokens. On a Qwen3.5-core model the branches run as blocks of shared prefill
passes, up to 64 blocks and `--prefill-chunk` tokens a pass. On Gemma 4, Flint and Inkling 2 a
pass holds up to 256 branches and 2048 tokens, each branch continuing the state in cache slots of
its own; on Flint and Inkling 2 the state's last chunk runs in the first of these passes, ahead of
the branches, when the first branch fits beside it, so a question about a new short state costs one pass. On
DeepSeek-V4.1 the branches run one after another, each from a copy of the state, the state's last
chunk first. On
Flash-Next a pass holds up to `--prefill-chunk` tokens: each branch's recurrent layers start from
the state at its end, and each layer's routed experts run over every branch's tokens at once, so a
routed expert the device cache lacks crosses the bus once a pass. The state's last chunk runs in
the first of these passes, ahead of the branches, when the first branch fits beside it: each layer
leaves the state at the chunk's end in a device snapshot as it finishes the chunk, the later
branches and passes start from that snapshot, and the context cache stores its image of the state
from it, so a question about a new short state costs one pass. A branch longer than a pass runs
alone from a device snapshot of the state, and so does every branch on a Flash-Next model whose
sparse-attention KV streams from host memory (`--kv-resident`). A request with media runs no
branched read, since a branch's prompt is its tokens alone: its reads go the way described next,
each preparing the same owned media through the frontend's bounded media cache while later reads
resume past them, and past the state, from the context cache. Continued digit reads keep the
image's geometry and mRoPE positions. A Runoff choice adds a second
branched read for its listings, and `recheck_margin` one read per near tie. A Qwen3.5-core model split over several devices runs no branched reads, and on a
Qwen3.5-core model a branch holds at most `--prefill-chunk` tokens; there, when a question with
its options is longer, or with media, the first question runs alone and leaves the state in the context cache,
and the rest resume from it a lane's worth (`--max-concurrency`) at a time, each window submitted
as one group. The reads draft
nothing: under `--spec` the drafter runs over the state only up to its boundary, whose snapshot
keeps the drafter's state for generation requests, and over no question; Flash-Next runs no MTP
block over a read's prompt at all, and its cache images of such prompts serve only requests that
do not draft. The reads are disposable: a read supersedes nothing it resumed from, keeps no cache
tap or image past the state, the checkpoint catalog evicts the reads' own continuations first, and
they start no session lineage under `--derive-session-keys`. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Flash-Next keep an image
of the state at its boundary in their host store when copying it back costs less than computing it
again, and requests submitted as one group are admitted together, so the first to reach the
boundary stores the state and the others resume from it.

The server keeps the records of the last 8,192 branched reads (about 1 KiB each), by the read's
whole prompt, its readout tokens and the alternatives it reports: a read asked again exactly answers
from its record without running, and a request whose reads all have one runs nothing on the Engine
(its `usage` still counts every read's prompt). A record is the read's answer as first read, beside
the questions of that request. A `recheck_margin` read always runs, alone, and keeps no record.

On an RTX 3090 with four lanes, Ternary Bonsai 2 27B answered one question about a cached state in
58 ms on a 370-token state and 85 ms on a 13.5K-token state, four in 0.10 s and 0.19 s, and sixteen
in 0.35 s and 0.68 s; the first question about a new 13.5K-token state took 5.4 s, the state's
prefill. Gemma 4 26B-A4B took 50 and 73 ms for one question, 0.08 and 0.16 s for four and 0.20 and
0.48 s for sixteen; Qwen3.8-Flash-Next (Q2_0, `--expert-residency host`) 0.31 and 0.34 s, 0.54 and
0.60 s, and 0.88 and 0.96 s, each branch pass copying the routed experts the device cache lacks;
about a new 370-token state, where the first pass runs the state's last chunk with the questions
that fit beside it, it answered one question in 0.88 s, four in 0.96 s and sixteen in 1.39 s, and one about a new
13.5K-token state in 6.0 s.
Sixteen questions asked again answered from the branch memo in 11-13 ms about the short state and
in 62 ms (Bonsai, Flash-Next) and 0.25 s (Gemma) about the long one, the time to render and
tokenize their prompts. Sixteen questions about a cached 2K-token state beside a streaming
256-token chat completion took 0.42 s on Bonsai and slowed the chat's decode from 89 to 79
tokens/s; 0.26 s on Gemma, from 204 to 177 tokens/s; and 0.89 s on Flash-Next, from 92 to 79
tokens/s. The SystemOne bench attached to issue #64 (160 cases of three questions, about 180 tokens
per read; `scripts/pods/decision_ab.py`) took 22.3-22.6 s with one client and 22.0-22.3 s with four
on Bonsai under `bf16`, `int8` and `rk2v4-e8`, 24.6 and 24.3 s under `--spec mtp`, 24.7 and 24.3 s
under `--spec dflash2`, and 22.3 and 21.9 s with the checkpoint catalog (`--auto-prefix-grid
--auto-long-anchors --derive-session-keys`); 21.0-23.1 s and 20.5-22.6 s on Gemma over the nine
`--kv-dtype` formats, and 22.9 and 22.5 s under `--spec mtp`; 143.8 s on Flash-Next under `bf16`
with one client.

A branch attends to the state through the KV cache, so its answer carries the cache format's
rounding, and the width of a pass changes how its kernels (and, outside the Qwen3.5 family, the
head's BF16 logits) round. On that
bench, against each question read as a request of its own, Bonsai's answers moved by at most 0.06
in probability under `bf16` and `int8` with no pick changed, and by 0.27 under `rk2v4-e8`, 5 of 480
picks; Gemma's picks changed 5 to 10 of 480 times under `bf16`, `fp8`, `int8`, `k8v4` and `rk8v4`,
13 to 30 under `rk4v4`, `nvfp4` and `rk4v4-e8`, and 85 under `rk2v4-e8`, where those requests
themselves change 97 picks between `bf16` and `rk2v4-e8`; Flash-Next's 9 under `bf16`, its answers
moving by at most 0.29. The moved picks are near ties both ways: of the bench's labelled questions,
those the requests of their own answered right and the shared passes wrong numbered 5 and 100 over
the measured configurations, and the reverse 3 and 85 (Bonsai, Gemma; a sign test gives p = 0.73
and 0.30). Answers do not depend on
what runs beside them: one and four clients gave the same probabilities on all three models, and
`recheck_margin` reads a near tie again alone. With the system turn the labels held 98-99% of the
first token's probability on Bonsai, where the user turn alone left 60-90%.

## OpenAI Responses Core

NInfer implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
supported model instances use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field; the
wire response contains typed `output` Items.

### Create request fields

| Field | NInfer Responses Core contract |
|---|---|
| `model` | required non-empty string; must equal the artifact-derived public model ID or explicit `--model-id` override |
| `input` | string or typed Item array; it may be omitted or empty only when `previous_response_id` already supplies a user query |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `max_output_tokens` | non-negative integer; omission executes with the [default output limit](#default-output-limit) but remains `null` in the Response object |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number, `0` or more |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `client_metadata` | Codex client extension; an object or `null`, accepted as opaque tracing metadata with no generation effect |
| `reasoning.effort` | `none` requests disabled thinking; other standard effort values pass to the selected template |
| `reasoning.summary`, `reasoning.generate_summary` | `auto`, `concise` or `detailed` (other values are rejected, and the two must agree when both are sent); a value requests the same fixed protocol placeholder summary without changing model execution, and is echoed in the response. `reasoning.context` and `reasoning.mode` are rejected with `reasoning_option_not_supported` |
| `chat_template_kwargs` | template parameters as a JSON object; standard options merge with typed fields |
| `preserve_thinking` | alias for `chat_template_kwargs.preserve_thinking`; conflicting values are rejected |
| `graft` | NInfer extension: name of a [prompt graft](#prompt-grafts), or `null`; also accepted by input token count |
| `lora` | llama.cpp's [LoRA adapter scales](#lora-adapters-and-control-vectors), or `null`; also accepted by input token count |
| `thinking_budget` | NInfer extension: positive per-request [thinking cap](#openai-chat-completions), or `null`; rejected by input token count, which does not generate |
| `bad_words` | vLLM's [banned words](#banned-words), or `null`; needs `--structured-output`; rejected by input token count |
| `text.format` | `text`, `json_object`, or flat `json_schema`; see [structured output](#structured-output) |
| `tools` | direct function definitions or namespace groups containing function definitions; see below |
| `tool_choice` | `auto`, `none`, a named function, `required` over a single callable tool, or function-only `allowed_tools` in either mode; a namespaced selection carries both `namespace` and `name` |
| `parallel_tool_calls` | `true` by default; `false` is accepted only when no effective tool is callable |
| `max_tool_calls` | non-negative integer accepted as a hosted-tool no-op; NInfer does not execute hosted tools |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | integer in `[0,20]`; a nonzero value also asks for [token log probabilities](#token-log-probabilities) |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | omitted, empty, or any of `reasoning.encrypted_content`, which requests the local raw-reasoning mirror described below, and `message.output_text.logprobs`, which requests [token log probabilities](#token-log-probabilities) |
| `stream_options.include_obfuscation` | optional boolean; accepted as a transport hint, but this local server emits no padding |
| cache and client hints | valid `prompt_cache_key` (at most 256 bytes; it keeps a private long anchor at the prompt end and names the cache session of a response that is neither stored nor chained to a previous one), `prompt_cache_options`, `prompt_cache_retention`, `safety_identifier` (at most 128 characters), and `user` values |

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored. When a rejection is caused by a
specific value, the error names that value (ASCII-escaped and truncated), its size where relevant,
and its location in the request, both in the error `param` (for example `tools[0].function.name`
or `messages[2].tool_calls[0].function.name`) and in the message text.

### Input Item contract

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text` |
| `output_text` | assistant-message replay part containing string `text` |
| `refusal` | assistant-message replay part; its text enters assistant history |
| `input_image` | user- or assistant-message part with a data-URI or ([`--media-urls`](#media-urls)) HTTP(S) `image_url`; `detail` `auto`, `high` or `low` (see [image detail](#image-detail)); requires server `--vision` |
| `input_video` | NInfer extension with a data-URI or ([`--media-urls`](#media-urls)) HTTP(S) `video_url`; requires server `--vision` |
| `reasoning` | raw replay Item with `reasoning_text` content (`content` itself may be omitted); summary/encrypted metadata may accompany raw text but cannot replace it |
| `function_call` | completed assistant call with optional `id` and namespace, plus required `call_id`, `name`, and JSON-object string `arguments`; `async` may only be `false` |
| `function_call_output` | completed result with required `call_id` and optional matching name/namespace assertion; `output` may be a string or a non-empty array of `input_text`/`input_image` parts |

Contiguous assistant-owned Items form one assistant history turn: `reasoning` and assistant
message content, then `function_call`. Multiple message Items append their content parts, multiple
reasoning Items join in order, before or after content (a response whose model reasoned after its
content streams its reasoning that way), multiple calls retain declaration order, and a
reasoning-only turn is retained. A user, system, developer, or `function_call_output` Item ends the
group; content or reasoning after a call, which the turn would render before it, fails with
`invalid_assistant_history` unless `--lenient-assistant-history` joins it. Results are validated by
`call_id` and reordered to call declaration order before prompt rendering; unknown, duplicate, or
unrepresentable partial result sets fail with `invalid_tool_history`. Canonical input Items retain
client order. Input Item IDs are preserved when supplied and generated otherwise; duplicate IDs
fail.

System and developer message Items retain their positions in the input array. Top-level
`instructions` is represented as a leading developer turn for the current request; target-specific
role lowering occurs only in the Qwen family frontend.

An `input_text`, `input_image`, or tool-result part may carry
`prompt_cache_breakpoint:{"mode":"explicit"}`. Up to four such values become shared stable-prefix
boundaries; they affect reuse opportunities, not prompt identity or output semantics. String
message status/phase metadata is accepted but has no Qwen prompt representation.

`input_file`, `input_audio`, image `file_id`, reasoning metadata without raw reasoning text,
partial tool Items, and other Item/content types are not supported. HTTP media URLs
stored in a response chain are fetched again when that chain is continued; use data URIs when the
historical media bytes must be immutable.

### Function tools

Responses function definitions may be declared directly rather than inside Chat Completions'
nested `function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  },
  "strict": false
}
```

They may also be grouped in a Responses namespace:

```json
{
  "type": "namespace",
  "name": "mcp__weather",
  "description": "Weather service",
  "tools": [{"type": "function", "name": "get_current"}]
}
```

NInfer gives each namespace/function pair a distinct internal Engine identity and restores the
separate `namespace` and `name` fields in aggregate output, SSE events, and replayed Items. The same
function name may therefore appear in different namespaces. Namespace members remain ordinary
client-executed functions; this does not add a remote MCP executor.

NInfer renders a function definition in the Qwen prompt, whichever protocol declared it, as
`{"type":"function","function":{"name":…,"description":…,"parameters":…}}` in declaration order
and without `strict`, which only selects the server's output contract, and parses model output
into separate `function_call` output Items. Each output has a protocol Item `id` (`fc_...`) and a distinct
`call_id` (`call_...`). The client executes the function and sends a `function_call_output` Item in
a later request. Only functions in the current effective tool set can become structured calls;
undeclared model output remains ordinary text. `allowed_tools` filters that set without changing
declaration order, while `tool_choice:"none"` disables structured tool output even when the history
contains earlier calls. A function definition's `async` may be `false`; `async:true` fails with
`async_tools_not_supported`, because the turn-based tool loop has no non-blocking call protocol.

A forced selection names one function: `tool_choice` naming it directly, `required`, or
`allowed_tools` with mode `required` over a single callable tool. NInfer executes it by ending the
generation prompt with that call's opener in the model's own call syntax, so the answer can only
continue inside the call: `<tool_call>\n<function=NAME>\n` for Qwen, `<|tool_call>call:NAME{` for
Gemma 4, where `<|tool_call>` is the special token the chat template writes for an earlier call,
`<tool_call>NAME` for Flint, `\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n` for
DeepSeek-V4.1, and `<|message_model|>NAME<|content_invoke_tool_json|>` for Inkling 2, whose call
JSON then names the function again. It
therefore requires a fresh answer position and a prompt without a thinking block: reasoning that
the request itself enables is rejected with `tool_choice_not_supported`, while reasoning that only a
default turns on, the server's or the chat template's, is switched off for that request. `required`
over several callable tools is rejected too, because the function itself would still be sampled. The forced call is present and first in the output; a model that keeps writing may
add further calls, exactly as under `auto` with parallel calls enabled. Output decoding starts
inside the opened call, so no text can precede it, and a turn that ends after the call's last
argument but before its closing tag (`</tool_call>`, `<tool_call|>` for Gemma 4) still returns the
call, with `forced_call_closed` set.

A function's `strict:true` constrains its arguments to its schema on a server started with
`--structured-output` and is refused without it, unless `--unconstrained-response-format` lets it
run non-strict (see [Structured output](#structured-output)). NInfer does not execute functions,
so hosted tools, remote MCP tools, and custom free-form tools are rejected. Deferred
loading, output schemas, and caller restrictions that exclude direct invocation are also rejected
because their semantics cannot be honored.

### Response object and usage

A terminal wire response has `object: "response"`, one of `completed`, `incomplete`, or
`cancelled` in `status`, and a typed `output` array. NInfer may emit:

- a `reasoning` item containing raw `reasoning_text`; it returns a placeholder summary if
  `reasoning.summary` is requested;
- an assistant `message` containing an `output_text` part;
- one or more `function_call` Items.

When `include:["reasoning.encrypted_content"]` is requested, reasoning Items also
carries en `encrypted_content` equal to its raw `reasoning_text`. This field is **not**
**encrypted** and provides no confidentiality.

Ordinary model/string stops produce `completed`. Output-token or context-capacity exhaustion
produces `incomplete` with `incomplete_details.reason: "max_output_tokens"`. Errors accepted after
an SSE response has started produce `response.failed`, whose `error.code` is one of the API's enum
values: `server_error` unless the failure already uses one, with its own code appended to
`error.message`. Validation and preparation errors remain normal HTTP error responses. Every
response carries `access_programs: null`. `completed_at` is populated only for completed Responses. A
reasoning-only incomplete result contains no invented empty assistant message.

Usage is checkpoint-native:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17, "cache_write_tokens": 0},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

`input_tokens` includes the chat template and expanded media tokens. `cached_tokens` is the exact
checkpoint-proven prompt prefix reused by Engine; `cache_write_tokens` is always `0`, because NInfer
does not count the tokens a request leaves in the cache. `output_tokens` is the count of accepted generated token
IDs, including a withheld stop token when applicable. `reasoning_tokens` is counted in the Qwen
output decoder while accepted tokens are still in the reasoning channel; it is not estimated by
re-tokenizing decoded text.

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added` and `response.content_part.added`;
3. zero or more `response.reasoning_text.delta` or `response.output_text.delta` events;
4. matching `*.done`, `response.content_part.done`, and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

For a reasoning Item requested with any string-valued `reasoning.summary`, its
`response.output_item.added` and `.done` payloads carry the same placeholder summary. Immediately
after the Item is added, the stream emits `response.reasoning_summary_part.added`,
`response.reasoning_summary_text.delta`, `response.reasoning_summary_text.done`, and
`response.reasoning_summary_part.done` with `summary_index:0`, then continues with the raw
`reasoning_text` content lifecycle. Omitted or `null` summary requests emit none of these summary
events and retain an empty Item `summary` array.

For `include:["reasoning.encrypted_content"]`, the in-progress
`response.output_item.added` Item omits `encrypted_content` because the complete reasoning text is
not available yet. `response.output_item.done` and the terminal Response output contain the same
complete raw mirror. A response with no reasoning Item emits no encrypted placeholder.

Items open and close one after another in the order the model writes them. A model that reasons
after its content (Inkling 2 under a template that opens the text block in the prompt) gets a
reasoning Item after the message, and content after that goes to a new message Item; the terminal
Response output holds the same Items, and a request that returns them joins their reasoning and
their content again. Chat Completions streams such reasoning as `reasoning_content` deltas after
`content` ones, and Anthropic Messages as a new Thinking block after the text block.

Function arguments use `response.function_call_arguments.delta` and `.done`. IDs, output indices,
and content indices remain stable, and concatenated deltas equal the terminal Item. Responses SSE
does not emit the Chat Completions `[DONE]` sentinel. With tools enabled, ordinary answer text still
streams immediately; only an ambiguous tool-call marker prefix or the structured tool region is
held. Tool markup that never opens a function is flushed back as ordinary text without losing bytes.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store. They are lost on restart and are not OpenAI's durable cloud retention service.

`previous_response_id` reconstructs the complete stored input/output Item history before the new
input. The current `instructions` value is placed first but is not saved into the continuation
context, matching the Responses rule that previous top-level instructions do not carry forward.
Function definitions are request configuration rather than conversation Items and must be sent
again on tool-result turns. The reconstructed prompt follows the ordinary Engine path, so compatible
checkpoint reuse applies naturally.

A stored Response also retains its resolved `preserve_thinking` value. A child which omits the
field inherits the parent value. An explicit different value creates a new semantic branch; prompt
rendering and identity still determine reuse. Changing the boolean alone never invalidates an exact
checkpoint already proved compatible by the model runtime.

For Engine-local reuse, a stored root Response receives one bounded session key derived from its
response ID, and every `previous_response_id` child inherits that key. `store:false` roots remain
anonymous; a `store:false` child may read its inherited session checkpoint but does not replace the
stored chain's latest endpoint. Response-store eviction or deletion removes the HTTP object, not an
independently retained Engine checkpoint; the latter remains bounded by the Engine's own retention
and pressure policy. No session key or cache marker is added to the HTTP schema.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found`; stream recovery and non-empty `include` are rejected rather than ignored |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc|desc` (default `desc`); image URLs are redacted unless `include=message.input_image.image_url` |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

`store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction and
explicit deletion also make an ID unavailable. A single Response larger than the configured store
capacity fails with `response_store_capacity_exceeded` rather than silently pretending it was
stored.

### Responses input token count

`POST /v1/responses/input_tokens` uses the same prompt path as Create and does not run generation.
It accepts `model`, `input`, `instructions`, `previous_response_id`, reasoning, function tools and
tool choice, supported text/truncation values, and the `preserve_thinking` extension. Parent lookup,
call-ID normalization, template rendering, and media expansion are therefore identical to the
corresponding Create request:

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

Unsupported Create fields include Conversations, prompt templates, context management,
`access_programs`, hosted moderation, `include` values other than
`reasoning.encrypted_content`, background execution, compaction, files/audio, and
OpenAI-hosted/MCP/custom tools. Except for the two explicitly documented placeholders,
these are compatibility boundaries rather than silently accepted approximations.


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
blocks (base64 sources, or `url` sources with [`--media-urls`](#media-urls)), Thinking history, tool-use history, tool results, user-defined tools, aggregate responses,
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
[default output limit](#default-output-limit); a positive
value is the complete output budget. `max_tokens:0` is rejected because NInfer does not expose a
completed zero-output cache-prewarm lifecycle. `temperature` (`0` or more, past Anthropic's `1`),
`top_p`, `top_k` (clamped to 64 like the OpenAI endpoints), `stop_sequences` and vLLM's [`bad_words`](#banned-words) enter Engine
execution. A matched custom stop is returned as
`stop_reason:"stop_sequence"` together with the actual `stop_sequence`; context exhaustion returns
`model_context_window_exceeded`.

Thinking supports `disabled`, `between_tools`, `adaptive`, and `enabled`. `between_tools`, the
lowest setting of Claude models that refuse `disabled`, turns off up-front thinking and leaves only
optional progress notes between tool calls; the served templates write no such notes, so it runs as
`disabled`. Enabled Thinking requires
`budget_tokens >= 1024`, and that budget is passed to Engine. Unlike the Anthropic API, a budget at
or above `max_tokens` is accepted: the output limit ends thinking before the budget can, so the
budget takes no effect. Clients such as Qwen Code send a fixed budget while shrinking `max_tokens`
to the context left. Visible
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
history, `graft` selects a [prompt graft](#prompt-grafts), and llama.cpp's `lora` field sets the
request's [LoRA adapter scales](#lora-adapters-and-control-vectors). `output_config.effort` passes its
protocol-validated value to the selected template, substituting the nearest value the template
accepts as described above. As in the Anthropic API, effort is independent of the Thinking switch:
with Thinking `disabled` or `between_tools`, a valid effort (which Claude Code sends) is accepted
and dropped, because the templates apply effort only to a thinking turn, and the request runs
without reasoning. Without a `thinking` field, an effort other than `none` turns thinking on, as a
Chat Completions `reasoning_effort` does. `output_config.format` accepts
`{"type":"json_schema","schema":{...}}`, enforced strictly (see [Structured output](#structured-output)); Count Tokens ignores it.

User-defined tools support `name`, `description`, object `input_schema`, `input_examples`, and
`strict`, which constrains the tool's input to its schema as described under [Structured
output](#structured-output). `tool_choice` `auto`, `none`, `tool` naming a declared tool, and `any`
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

## Prompt grafts

A prompt graft is a hidden conversation prefix, for example a system turn plus an assistant
acknowledgement, which the operator loads at startup and a request selects by name. Grafts are
[phantom-kv](https://github.com/lordx64/phantom-kv) containers (format_version 1): a safetensors
file plus a `.json` sidecar beside it. A `prefill_kv` graft carries token ids that NInfer replays;
a trained `softprompt_kv` or `direct_kv` graft carries cache state that NInfer writes directly
(both described below).

```bash
ninfer-serve model.ninfer --graft v1=grafts/qwen38-27b/v1.bin --graft red=grafts/qwen38-27b/red.bin
```

A request selects one with the top-level `"graft": "NAME"` field on OpenAI Chat Completions,
Responses (create and input token count) and Anthropic Messages. A name the server did not load
fails with `400 unknown_graft`, and a non-string value fails as a malformed `graft` field.

`--default-graft NAME` makes one loaded graft the default for requests that state none. It must
name a `--graft`, or the server refuses to start.

Grafts are local files; the repository and release archives ship none. `scripts/run.sh` and
`scripts/run.bat` pass `--graft NAME=<file>` for every `NAME.bin` with its `NAME.json` sidecar in
`grafts/<model key>/` beside `models/` (or `NINFER_GRAFT_DIR`), serve without grafts when there are
none, skip them under `NINFER_GRAFTS=off`, and pass `--default-graft` from `NINFER_DEFAULT_GRAFT`.

| request `graft` | without `--default-graft` | with `--default-graft D` |
|---|---|---|
| absent or `null` | none | `D` |
| `""` | none | none (explicit opt-out) |
| `"X"` | `X` | `X` |

A grafted request runs exactly as if the graft's hidden turns preceded its own messages. The
graft's tokens occupy positions `[0, n)` and the request's own rendered prompt starts at `n`. With
greedy decoding, output is identical to sending those turns as literal messages. The rendered
prompt should carry no system turn of its own, because the graft already holds one. Graft tokens
count toward `--max-context` and the reported prompt/input tokens.

A `prefill_kv` container also stores the cache state that phantom-kv computed for the graft
(attention K/V and Gated DeltaNet conv/recurrent state). NInfer does not inject that state for this
kind. It replays the graft's own token ids through its own prefill, which is exact for the loaded weights and KV
storage and covers every layer, including the MTP draft layer. The end of the graft is offered to
the shared-prefix cache, so conversations after the first reuse the whole graft instead of
re-prefilling it. When the shared catalog is already full of other prefixes, the engine's
admission rule for structural candidates admits the graft on its second use.

Startup validates each graft against the loaded model and refuses to start on any mismatch:
- the per-layer attention/linear-attention layout;
- the KV-head, conv and recurrent-state geometry;
- the sidecar's payload sha256;
- the replay ids against the vocabulary.

Trained `softprompt_kv` and `direct_kv` grafts carry no replayable token ids. Their stored K/V and
Gated DeltaNet state are instead written at startup into a pinned shared-prefix slot, and grafted
requests start from it. Because nothing is replayed, these grafts cover the text layers only: the
graft carries no draft-backend state, so under `--spec` the MTP or DFlash cache over the graft's
positions is zero-filled and the draft proposes without graft context there. Output is unchanged,
because the target verifies every proposal against the injected state; only the acceptance rate
can fall. Each one holds a Device StateImage and a shared-prefix slot for the life of the server;
startup adds them on top of `--device-state-slots` and `--max-shared-prefixes`, and a disabled
context cache refuses them. Grafted requests use the context cache like any other: the pinned slot
is the root, and later turns and shared prefixes are captured after it. In the prompt the graft's
positions are held by ids derived from the container's sha256, so a cached prefix is only ever
matched by requests using the same graft. With `--devices`, each layer's K/V and state are written on the device
of the stage that holds that layer. The pinned slot belongs to the checkpoint catalog, so a `--graft` selects
the catalog in place of the default hybrid prefix cache.

## LoRA adapters and control vectors

Qwen3.5-core models read two kinds of llama.cpp residual edits: control vectors, which every request
runs with, and LoRA adapters that remove one direction from the residual, which each request scales.
Gemma 4, Flint, Inkling 2, Qwen3.8-Flash-Next and DeepSeek-V4.1 refuse both at startup.

```bash
ninfer-serve model.ninfer --lora-scaled abliterate.gguf:0 \
  --control-vector-scaled happy.gguf:0.8 --control-vector-layer-range 10 40
```

A control vector is a llama.cpp control vector GGUF: F32 tensors `direction.N`, each added to the
residual after layer N (zero-based, N >= 1, as llama.cpp). `--control-vector` adds a file at scale 1,
`--control-vector-scaled FNAME:SCALE` at its own scale, and several files add up.
`--control-vector-layer-range START END` keeps only layers START to END; a range that keeps no layer
of the files refuses startup. The files, scales and range are part of the persisted cache's
fingerprint and of the disk tier's directory name, so a cache written without them is not read with
them.

A LoRA adapter is a llama.cpp LoRA GGUF (`general.type` `adapter`, `adapter.type` `lora`) for the
model's architecture (`qwen35` or `qwen35moe`). NInfer runs the form that abliteration tools write:
rank one at every site, the same `lora_b = -r` at every site, and sites only on `token_embd`,
`attn_output`, `ssm_out` and `ffn_down`. Each site's write o becomes o - s * alpha * r (r^T o), with s
the request's scale and alpha the file's `adapter.lora.alpha` (one without it). This is what llama.cpp
computes when the adapter's `lora_a` is r^T W, W being the site's weight. NInfer does not read
`lora_a` and does not check it against the weights: an adapter of another form steers the model
differently from llama.cpp. Startup refuses a rank above one, a `lora_b` that differs between sites,
any other projection (`attn_q`, the MoE experts and so on) and activated LoRA, naming the tensor.
At most 8 adapters load, and their edits add up.

A request scales the adapters with llama.cpp's `lora` field on every API:
`"lora": [{"id": 0, "scale": 1.5}]`. `id` is the adapter's position in the `--lora` and
`--lora-scaled` order. Each listed adapter runs at its scale and every other adapter at 0, so
`"lora": []` turns them all off. A request without `lora` runs each adapter at its startup scale,
which `--lora-init-without-apply` makes 0. An id past the loaded adapters fails with
`400 unknown_lora_adapter`; a malformed entry fails as a malformed `lora` field.
`GET /lora-adapters` lists `[{"id", "path", "scale"}]` with the startup scales. NInfer has no
`POST /lora-adapters`: the startup scales stay fixed while the server runs.

The adapter files and scales are part of a prompt's cache identity: a cached prefix serves only
requests that run the same adapters at the same scales, and requests whose scales are all 0 share
the cache of a server without adapters. The hybrid prefix cache keeps no state snapshot inside the
first 64-token block for a request with a nonzero scale, so such a request reuses whole blocks only.
Direct grafts (`softprompt_kv`, `direct_kv`) do not load beside adapters or control vectors, because
their stored state comes from the unedited model; `prefill_kv` grafts do. MTP and DFlash drafters
run unedited: the output stays the steered model's, because the target verifies every draft, but
the acceptance rate can fall.

Each adapter site is one more kernel per step. On an RTX 3090 with Ternary Bonsai 2 27B, a request
with AtomicChat's abliteration adapter at scale 1 decodes at 83.9 tok/s against the plain model's
90.9 (−7.8%) and prefills 1.4% slower; adapters loaded at scale 0 cost 1.8% of decode, and a
control vector on one layer 0.1%.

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

## Server options

The table lists executable defaults. The startup example selects a long-context INT8/MTP3 profile.

| Option | Meaning | Default |
|---|---|---:|
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--stats-port N` | also serve `GET /health`, `/stats`, `/v1/load` and `/metrics` on port `N` of the same address, with one worker of their own, so a dashboard or watchdog is never queued behind the connections the request pool serves; the readiness and API-key rules are the main listener's | off |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--admin-token KEY` | the admin credential; register the admin routes, of which `POST /shutdown`, the HTTP form of the Ctrl+Break graceful stop, is the first; the request carries `KEY` as a bearer or `x-api-key` (with `--api-key` set, that key as the other header) (see [Stop the server](#stop-the-server)) | unset |
| `--model-id ID` | override the public OpenAI model alias | artifact `identity.model_id` |
| `--max-context N` | logical context ceiling of each sequence | `8192` |
| `--rope-yarn` | past the model's native window, YaRN at factor `--max-context` / native instead of plain RoPE, for every family: the Qwen3.5 text and MTP layers, Qwen3.8-Flash-Next's sparse attention with its indexer and MTP block, Gemma 4's full-attention blocks (its sliding-window blocks never leave their window); Flint, whose full-attention blocks carry no rotation, and Inkling 2, whose attention carries none, refuse it. Qwen documents the extension for its models; for Gemma 4 it is the same mathematics without a published or measured quality ([Gemma 4](gemma4.md#running)). The `server_start` record's `engine.rope` names the rotation the Engine resolved | off |
| `--rope-yarn-factor F` | YaRN at a fixed factor in `[1,4]` for every position whatever `--max-context` is, as Qwen documents one factor per deployment; it grows neither the default context nor the KV pool, and long-context extrapolation is not a quality guarantee | `1` (as `--rope-yarn` decides) |
| `--rope-scaling-factor F` | instead of YaRN, linear position interpolation for the Qwen3.5 text and MTP layers: a position past `--rope-scaling-original-context` rotates at original + (position - original) / F, so positions up to it keep their exact angles; `[1,32]`, excludes `--rope-yarn` and `--rope-yarn-factor`, and raises neither the four-times-native window cap nor the KV pool. The DFlash adapter keeps its plain RoPE; Qwen3.8-Flash-Next and Gemma 4 refuse it and take YaRN only, Flint and Inkling 2 refuse both | `1` (off) |
| `--rope-scaling-original-context N` | the interpolation threshold | the native window |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `auto` with the hybrid prefix cache and `--max-context` with the checkpoint catalog up to 8 requests; past 8 the catalog's pool is `auto` too, since one window of 2048 tokens holds 32 pages of 64 tokens and every request needs one | `auto`; `--max-context` with the checkpoint catalog up to `--max-concurrency 8` |
| `--kv-headroom-mib N` | device memory in MiB that `--kv-capacity auto` leaves free after sizing the KV pool; requires `auto`. `--vram-headroom-mib` is accepted as an alias | `1024` |
| `--kv-host-mib N\|auto` | Qwen3.5 family on one device under Linux: continue the KV pool into N MiB of pinned host memory that the GPU reads in place, exact but slower for the part of a context there ([KV host tier](cli.md#kv-host-tier)); `auto` sizes it for every request to reach `--max-context` | `0` (off) |
| `--max-concurrency N\|auto` | maximum admitted requests, `1..64`; `auto` admits as many as fit once the weights are loaded, each with its recurrent state and one `--max-context` KV window (with an explicit `--kv-capacity`, as many as its pages hold whole windows), and logs the count with each request's state and KV. With `--spec mtp` up to 64: a round of more than 8 requests decodes without drafts (a Qwen3.5-core model runs MTP over each request's new token, so it keeps pace) and drafting resumes once 8 or fewer remain; with a block drafter (`dflash`, `dflash2`, `dspark`, `dspine`), at most 8 (`auto` stops there); Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next refuse `auto` | `1` |
| `--max-pending-requests N` | additional requests allowed to wait for admission | `max(16, --max-concurrency)` |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `600000` |
| `--recover-invariant-failures` | a broken internal invariant in the Engine worker fails the active and materializing requests and leaves the waiting ones queued, as recovery from out of memory does, instead of failing the Engine; eight consecutive recoveries without a completed unit still fail it | off |
| `--prefill-chunk N` | text-prefill chunk; with an `int8` or `rk*` KV cache a Qwen3.5-core model runs the nearby multiple of 128 that best fills the GPU's prompt-attention waves, up to 256 tokens more (see [device profiles](device-profiles.md)) | `1024`; `4096` for native MoE experts in host memory or files; `2048` for Qwen3.8-Flash-Next with `--tensor-parallel` when every device has room ([prompt pieces](maintainer/pipeline-stages.md#tensor-parallelism-of-qwen38-flash-next)); `2048` for DeepSeek-V4.1, which takes at most `4096` and a narrower chunk where the card lacks room ([its prompt chunks](deepseek-v41.md#prompt-spans)) |
| `--prefill-tail exact\|full\|N` | DeepSeek-V4.1: the prompt rows that blocks 21 to 39, which keep no compressed cache, run: `exact` runs those the kept state and the last token's logits depend on, from the prompt chunk at or below them, so the output is `full`'s; `full` runs every row; `N` (at least 128) runs the last `N` rows before each kept state, a lossy mode: the output changes ([the prefill tail](deepseek-v41.md#the-prefill-tail)) | `exact` |
| `--decode-rounds-per-prefill N` | Decode rounds that run before each prefill chunk while other requests generate, so a long prompt does not leave them one token per chunk; proportionally fewer, at least one, before a shorter prefill unit, so a short prompt gets in after one round; `1` alternates strictly, a larger value keeps streams responsive and makes the prompt finish later. Qwen3.8-Flash-Next counts a speculative round as the tokens its requests fed on average | `0` (`--prefill-chunk` / 64) |
| `--prefill-stall-budget-ms N\|round` | While other requests generate, cut each prefill step to the largest multiple of 128 tokens, at least 512, that the prefill cost model predicts to take at most N ms; the model's costs are scaled by the ratio of observed to predicted step times. Every token of the other streams then waits about N ms instead of a whole chunk, and the new prompt prefills slower; a lone prompt keeps the whole chunk. `round` takes the decode rounds' measured time as the budget and cuts down to 256 tokens, so a stream waits for one decode round and one step of at least 256 prompt tokens ([measured](#execution-behavior)). Qwen3.5-family models only | `round` past `--max-concurrency 8`, else `0` (off) |
| `--peer-prefill-span-chunks N` | Qwen4Exp core: while at least two requests prefill and one of them has at most N chunks of prompt left, cap one prefill step and a packed span's budget at N chunks, so the short request's first token waits for a capped span instead of a full span packed behind the long prompt; a lone prompt keeps full spans. Output is unchanged and other families ignore the option ([execution behavior](#execution-behavior)) | `0` (off); at most `8` |
| `--fast-prefill-kernel` | prefill an `int8` or `rk*` KV cache with the fast prompt-attention kernel (FP16 PV accumulation per 64-key tile), an `fp8` cache with its in-register dequant kernel, and, on Blackwell, an `nvfp4` cache past 2048 visible keys with its fast kernel (QK on block-scaled FP4 Tensor Cores); a small perplexity cost (see [perplexity](perplexity.md)). Without the flag the [device profile](device-profiles.md)'s `attn_prompt_fast` decides for the `int8`/`rk*` and `nvfp4` caches, and the built-in profiles turn the kernel on where it measured faster; the `fp8` cache never takes the fast kernel from the profile, because that key was measured on the INT8-family kernel only and the fast kernel changes the output, so a default `--kv-dtype fp8` run keeps the standard kernel and the flag (or `NINFER_PROMPT_FAST=1` for diagnosis) is the only route to it | the device profile for the `int8`/`rk*` and `nvfp4` caches; the standard kernel for `fp8` |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--log-colours on\|off` | `on` colours the console log's levels and gives every statistic of the operational lines a stable colour; `off` keeps the log plain; a redirected stderr is always plain | levels coloured on a console |
| `--log-stats-panel on\|off` | pin the session statistics panel beneath the console log on an interactive terminal | off |
| `--log-level trace\|debug\|info\|warning\|error\|critical\|off` | pretty stderr verbosity | `info` |
| `--device N` | CUDA device index | `0` |
| `--devices A,B,...` | one pipeline stage per listed CUDA device (2 to 8; the cards may differ where the build runs on each; see [pipeline stages](maintainer/pipeline-stages.md)); on the Qwen3.5 family MTP, DFlash, DFlash2 and resident or CPU Vision run across the stages (the Vision tower stays on the first device; `--vision-residency overlay` is refused); overrides `--device` | none |
| `--stage-layers A,B,...` | layers per stage, in `--devices` order; omitted means a split chosen from each device's free memory | memory-balanced |
| `--tensor-parallel` | the `--devices` share every layer instead of dividing the layers: GDN heads, KV heads with their query heads and cache, and dense FFN rows or MoE experts per device, the head, the shared expert and MTP on the first; Qwen3.5-core models in every weight format, MoE experts on the devices ([tensor parallelism](maintainer/pipeline-stages.md#tensor-parallelism)); Qwen3.8-Flash-Next by GDN key heads, sparse-attention KV heads and GGUF expert banks on the devices ([its tensor parallelism](maintainer/pipeline-stages.md#tensor-parallelism-of-qwen38-flash-next)); Gemma 4, Flint and Inkling 2 divide only their routed experts on the devices, DeepSeek-V4.1-Flash its host or disk experts ([expert parallelism](maintainer/pipeline-stages.md#expert-parallelism-of-the-other-moe-families)) | off |
| `--tensor-split A,B,...` | with `--tensor-parallel`, the relative size of each device's share, one positive number per `--devices` entry; shares end on whole stored blocks, so the split is the nearest one the weights allow; on a Qwen MoE divided by whole experts the first device's share includes the shared expert it runs, so it takes fewer routed experts | by each card's measured copy bandwidth (cards of one model take the mean of theirs), capped by its free memory beside the Engine's reservation |
| `--tensor-attention heads\|positions` | with `--tensor-parallel` on a Qwen3.5-core model, how attention divides: `heads` gives each device a range of KV heads with their query heads and cache planes, the devices past the KV heads holding none; `positions` gives every device every head of the cache pages `p % devices == device`, and the devices merge their partial outputs ([attention by positions](maintainer/pipeline-stages.md#attention-by-positions)) | `heads` |
| `--expert-placement contiguous\|hot` | with `--tensor-parallel` over Gemma 4, Flint or Inkling 2 device experts, which routed experts each device holds: `contiguous` a run of consecutive experts per device, the same for every layer; `hot` each layer's most routed experts on the first device, the next most routed on the next, by the `--expert-profile` counts or the family's built-in profile. Each device holds as many experts either way (`--tensor-split`), and the results do not change; `hot` decodes faster where the split gives the first device a small share and slower at an even split ([measurements](maintainer/pipeline-stages.md#expert-parallelism-of-the-other-moe-families)) | `contiguous` |
| `--tensor-parallel-transport auto\|host\|peer-read\|peer-write` | with `--tensor-parallel` on a Qwen3.5-core model or Qwen3.8-Flash-Next, how the devices exchange their partial sums: through pinned host memory (`host`, any cards), by reading or by writing each other's memory (`peer-read`, `peer-write`, which need peer access between every pair of devices), or `auto`: each exchange size takes whichever route was fastest when the engine timed them on these devices at startup, which the startup log lists ([choosing a route](maintainer/pipeline-stages.md#tensor-parallelism)) | `auto` |
| `--tensor-parallel-prompt-partials fp32\|bf16\|int8` | with `--tensor-parallel` on a Qwen3.5-core model or Qwen3.8-Flash-Next, how a prompt chunk's partial sums cross between the GPUs: as computed (`fp32`), rounded to BF16 (`bf16`, half their bytes) or to 8-bit blocks of 32 values with a scale (`int8`, 9/32 of their bytes). Rounding speeds up prefill where host transfers bound it, but rounds each device's partial, so prompt outputs and perplexity differ slightly ([rounded prompt partials](maintainer/pipeline-stages.md#tensor-parallelism)); decode and verification keep FP32 | `fp32` |
| `--invariant-attention` | Qwen3.5-core models: every text attention call of 1 to 16 columns per sequence (64 for one sequence verifying a lookup window longer than 15) reduces its keys in fixed segments of the context, so a column's attention output is the same bytes at any decode width, verification window and batch ([invariant attention](maintainer/qwen3_5-model.md#invariant-attention)); MTP attention keeps its tuned splits | off |
| `--expert-residency device\|host\|disk` | routed MoE experts on GPU, in pinned host memory, or in artifact files: [native Qwen](maintainer/qwen3_5-model.md#routed-expert-residency), [Gemma 4](gemma4.md#expert-residency), [Flint](flint.md#expert-residency), [Inkling 2](inkling2.md#expert-residency), [DeepSeek-V4.1](deepseek-v41.md#expert-residency) and [Flash-Next](qwen3-8-flash-next.md#run). Native Qwen, Gemma 4, Flint, Inkling 2 and DeepSeek-V4.1 bring misses into whole-layer device banks | `device` |
| `--embedding-residency auto\|device\|host` | Qwen3.5 family, and with `host` Qwen3.8-Flash-Next's family on one device or pipeline stages: the input token embedding in the GPU's weight arena, or in pinned host memory mapped into the GPU, which the gather reads in place over the bus each step. The table's VRAM goes to the KV cache (Qwen3.8-27B: 388 MiB for an IQ2_S table, 1.26 GiB for Q8); output is unchanged. `host` excludes `--embedding-q4/q6` and is refused for an artifact whose embedding is tied to the output head and for the other families. `auto` selects `host` where the freed VRAM goes to a pool that takes all free memory (`--kv-capacity auto` with the hybrid prefix cache, both defaults, or the device cache of host or disk experts: Qwen3.6-35B-A3B NVFP4 with host experts on an RTX 5070 Ti decoded 0.3–1.2% and prefilled 0.9–3.5% faster with the same answers), no drafting reads the table or more than eight requests may run (`--spec none` without `--lookup-ngram`, the default, or `--max-concurrency` above 8: a draft step gathers its token's row over the bus on the round's critical path, and MTP with 3 drafts decoded 0.15–0.39% slower; rounds of more than eight requests run without drafts, and Qwen3.8-27B with MTP 3 at `--max-concurrency 64 --max-context 2048` on an RTX 5090 held 106,368 tokens of KV against 57,728 with the table on the device, at 210.8, 883.9 and 1,369.7 tok/s for 1, 8 and 64 requests against 200.1, 877.9 and 1,374.2), the table is untied and not transcoded, no Vision overlay borrows it, the driver is a Linux one (not Windows or WSL2, where WDDM charges pinned memory to the GPU's shared segment) and the host keeps 4 GiB available beside it and every routed expert that is off the GPU; `device` otherwise, and always for Flash-Next's and the other families. The startup log names a host table | `auto` |
| `--expert-cache-mib N\|auto` | with host or disk experts, device memory for the most used experts; native Qwen, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 allow `0` and then keep only their layer banks, and Flash-Next disk mode needs a cache. With automatic KV, native Qwen gives the cache priority over KV beyond one request's context | `auto` (what is free after startup) |
| `--expert-host-mib N` | Host experts: pin at most `N` MiB of them, in the artifact's order; the rest are read from the artifact's files as disk experts are, with the same results. By default the pinned block holds as many as fit the host's available memory and, on Windows and WSL2, what the GPU's shared memory segment can still lock (WDDM's budget, about half of Windows' memory however much WSL2 is given) less 4 GiB for what startup pins later. `N` replaces that segment estimate: the block then ends at `N` MiB, the available memory or the first part the host refuses, and a block that takes the whole segment can make a later startup pin fail. A part the host refuses ends the block and gives up to 4 GiB of the parts before it back for what startup pins later; the startup line names what ended it. Qwen3.8-Flash-Next GGUF experts that do not all fit run as disk experts, each copied from its pinned bytes where the block holds it ([Flash-Next](qwen3-8-flash-next.md#host-experts-that-do-not-all-fit)). Needs `--expert-residency host` | as many as fit |
| `--expert-misses staged\|mapped` | Qwen3.8-Flash-Next only, GGUF host experts: copy each missing expert to the device while the cached experts run, into a cache slot when the [expert tier](qwen3-8-flash-next.md#the-expert-cache) admits it (`staged`), or let the expert kernels read the missing ones across the bus (`mapped`) | `staged` |
| `--expert-dma-share F\|auto` | Host or disk experts: the GPU's share of a call's cache misses, `0..1`; the CPU computes the rest (GGUF and Qwen3.5/3.6 MoE experts: the GPU's results bit for bit); `auto` splits each such call by the copy and CPU times measured on earlier calls and copies every miss of Flash-Next native experts. Flash-Next host experts' calls of 9 to 64 tokens give the CPU only missing experts with at most eight pairs, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 decode and verification calls of 9 to 64 tokens only when their experts take the vector kernels ([GGUF products](gguf.md#products)); wider Flash-Next calls, other Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 calls of more than eight tokens, and Qwen3.5/3.6 prompt calls at or past the codec's prefill frontier and calls of more than 64 tokens always use the GPU ([the CPU share](qwen3-8-flash-next.md#the-cpu-share)); DeepSeek-V4.1's `auto` copies every miss of disk experts ([its CPU share](deepseek-v41.md#the-cpu-share)) | `auto` |
| `--iq1m-experts matrix\|vector` | DeepSeek-V4.1 and Qwen3.8-Flash-Next: IQ1_M routed experts of calls past eight tokens on the integer matrix kernel once a call routes more than 16 rows to each expert on average for their gate and up products and 6 for their down products (the vector kernel below), or always on the vector kernel in groups of eight columns; the two round the sums differently, so outputs differ slightly ([IQ1_M experts](deepseek-v41.md#iq1_m-experts-in-prompt-chunks)) | `matrix` |
| `--expert-tail-skip N` | Qwen3.8-Flash-Next only, GGUF host experts with staged misses: a decode or verification call leaves out each routed expert its device cache lacks when every token of the call ranks it past place `N` (`1..9`) of its top ten; the other experts keep their router weights, so results change | off |
| `--expert-route-bias B` | Host or disk experts: `0..1` added to the routing score of each expert the GPU holds when a decode or verification call chooses a layer's experts, so more of them are cache hits; the chosen experts keep the weights of their unbiased scores. Lossy: which experts a call takes, and so its output, depend on what the cache holds; prompts route as trained. Not with `--tensor-parallel` or Flash-Next native host experts ([route bias](cli.md#route-bias-toward-held-experts)) | `0` (off) |
| `--expert-prefill-buffers 1\|2` | Qwen3.8-Flash-Next only, GGUF host experts: device buffers a long prompt's uncached experts are copied into; `2` copies the next layer's while the current layer's experts run, when half the free memory holds both. With the automatic cache the buffers hold expert cache slots between prompts ([the expert cache](qwen3-8-flash-next.md#the-expert-cache)) | `2` with the automatic expert cache, else `1` |
| `--expert-cpu-threads N` | Host or disk experts with a CPU share: `1..256` CPU threads, the calling one included, pinned one to a physical core | `min(physical cores, usable CPUs / 2)`, at least one. Usable CPUs: the process's affinity mask, bounded by a container's CPU quota; physical cores: those in the mask. A 30-CPU container quota gives 15 threads, a 16-core/32-thread desktop 16 |
| `--expert-cache-adaptive` | Qwen3.8-Flash-Next only: replace cold cached experts between calls; changes the CPU/GPU arithmetic partition | off |
| `--expert-profile PATH` | host or disk experts: fill the expert cache from counts recorded for the same artifact and bank geometry; with `--expert-placement hot`, the counts that rank each layer's experts | the model family's built-in profile, where the build has one |
| `--expert-profile-out PATH` | host or disk experts: record expert counts for this artifact after requests | none |
| `--expert-mirror DIR` | disk experts: `DIR` on a second drive holds copies of the artifact's files under the same names; reads alternate between the two drives by 1 MiB stripe of the file offset, and results do not change ([disk expert reads](expert-disk-reads.md)) | none |
| `--expert-direct auto\|on\|off` | disk experts on Linux: the NVMe drive writes the experts straight into device memory through NInfer's kernel modules (`kernel/ninfer-direct`); `auto` uses that when the modules are loaded and a self-test read passes, `on` fails startup otherwise; results do not change. Not yet run on hardware ([disk expert reads](expert-disk-reads.md)) | `auto` |
| `--ngram-table PATH` | Qwen3.8-Flash-Next: the n-gram table artifact of a model published without its table, or any table of the model's shape in any row format in place of its own ([another table of the same shape](qwen3-8-flash-next.md#another-table-of-the-same-shape)); DeepSeek-V4.1: its Engram table artifact | the model's own table |
| `--ngram-residency disk\|ram\|ram-hot` | Qwen3.8-Flash-Next: where the n-gram rows come from: the table's file, 16 rows per token; all of the table in RAM; or the rows a hot-row profile ranks first in RAM and the rest from the file (see [the n-gram rows](qwen3-8-flash-next.md#the-n-gram-rows)); DeepSeek-V4.1 reads its Engram rows the same three ways (24 per token in each of its two Engram blocks; [the Engram table](deepseek-v41.md#the-engram-table)) | `disk` |
| `--ngram-io buffered\|direct\|mmap` | Qwen3.8-Flash-Next: how rows are read from the file: through the OS page cache, past it, or out of a mapping | `buffered` |
| `--ngram-io-depth N` | Qwen3.8-Flash-Next: row reads in flight, `1..1024` | `64` |
| `--ngram-dedupe on\|off` | Qwen3.8-Flash-Next and DeepSeek-V4.1, rows read from the file: a pass that addresses one row several times (a repeated n-gram) reads it once and copies it to the others; the rows are the same either way | `on` |
| `--ngram-read-ahead on\|off` | DeepSeek-V4.1, rows read from the file: while a prompt step computes, read the Engram rows of the sequence's next prompt step into a second pinned buffer ([the Engram table](deepseek-v41.md#the-engram-table)); the rows are the same either way | `on` |
| `--ngram-hot-profile PATH` | `ram-hot`: override the selected table's embedded profile with a `ninfer-ngram-profile` file | selected table's embedded profile |
| `--ngram-ram-mib N` | `disk`: budget for cached rows and their index (`0` disables); `ram-hot`: budget for the profile's resident rows and index | `0` for disk; `4096` for ram-hot |
| `--ngram-lock` | `ram`, `ram-hot`: lock the resident rows in physical memory (`mlock`, `VirtualLock`) | off |
| `--no-ngram-table` | Qwen3.8-Flash-Next: run without the n-gram table, a non-standard experimental mode (the Q2_0 release's WikiText-2 perplexity rises from 2.66 to 5.01) | off |
| `--device-profile auto\|off\|calibrate` | the per-GPU [route profile](device-profiles.md): `auto` uses the stored or built-in one and calibrates a device that has none, `off` keeps the compiled routes, `calibrate` measures anew | `auto` |
| `--device-profile-path FILE` | profile file instead of the user cache | the user cache |
| `--context-cost-presets FILE` | optional runtime context-cost preset registry | generic + compiled defaults |
| `--max-request-mib N` | body-size limit before JSON parsing | `384` |
| `--media-cache-mib N` | LRU-retained prepared BF16 media payloads; `0` disables retention | `1024` |
| `--media-urls SIZE` | fetch the HTTP(S) image and video URLs of requests, each up to SIZE (`512K`, `20M`, at most `256M`; [Media URLs](#media-urls)); `0` refuses them | `0` |
| `--media-live-mib N` | all live prepared BF16 media payloads | `2048` |
| `--media-preprocess-threads N` | bounded media preprocessing workers; `0` selects at most 16 from host concurrency | `0` |
| `--request-log-jsonl FILE` | append full-precision server/request records | disabled |
| `--request-log-max-mib N` | rotate the request log once it reaches N MiB: the file is renamed to `FILE.1`, older copies move up to `FILE.<keep>` and the oldest is dropped, and the new file starts with the `server_start` record; requires `--request-log-jsonl` | `0` (one unbounded file) |
| `--request-log-keep N` | rotated request logs kept; `0` keeps none | `4` |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |
| `--kv-dtype bf16\|fp16\|int8\|fp8\|rk8v4\|rk4v4\|rk4v4-e8\|rk2v4-e8\|nvfp4\|k8v4\|bf16p\|mxfp8` | KV-cache storage. `fp16` is [native FP16 for Flash-Next and Edge0](qwen3-8-flash-next.md#native-fp16-kv), with FP32 K/V production and one FP16 rounding; other families retain their existing profiles. `rk8v4` is opt-in RotorQuant, `rk4v4` opt-in Lloyd-Max 4-bit keys, `rk4v4-e8` opt-in E8-lattice INT4 keys and `rk2v4-e8` opt-in E8 root-code keys; those nine are accepted on every build target; `bf16p` is opt-in BF16 packed losslessly into 23% fewer bytes, for Qwen3.5 and Qwen3.8-Flash-Next from sm_75, without `--tensor-attention positions` (see [Context and memory](cli.md#context-and-memory)); for Qwen3.8-Flash-Next it is the storage of the sparse-attention layers' KV; Flint stores its full-attention blocks in `int8`, `rk8v4` or `rk4v4` (its keys Hadamard-rotated), or keeps F16 (`bf16`, `fp16`), its sliding rings F16 in each ([Flint](flint.md#kv-cache)); Inkling 2 stores its full-attention visits in `mxfp8` (its default, and no other family's format), `int8`, `rk8v4` or `rk4v4`, or keeps F16 (`bf16`, `fp16`), its windowed rings F16 in each ([Inkling 2](inkling2.md#kv-cache)) | `bf16`; `mxfp8` for Inkling 2 |
| `--kv-resident N\|all\|auto` | Qwen3.8-Flash-Next: positions of each sparse-attention layer's KV a sequence keeps in device memory; past them the layers' KV streams from pinned host memory (see [streamed KV](qwen3-8-flash-next.md#streamed-sparse-attention-kv)) | `auto`: 32,768 with host or disk experts; with device experts all, or 32,768 on one GPU where every position's KV would take more than half the memory free after the weights, 16,384 where a drafter runs and the indexer would take more than half that memory |
| `--loop-kv per-pass\|last-full\|last-all` | Inkling 2: the keys and values of its looped core's three passes. `per-pass` keeps every pass's own; `last-full` keeps only the last pass's for the core's two full-attention layers, which the earlier passes read for the positions before a call, half the KV that grows with the context in every `--kv-dtype`; `last-all` also shares the core's windowed rings, transformers' `last_loop`. Both raise the perplexity (+0.85% and +2.23% on WikiText, more for decoded tokens), depend on how the tokens are split into calls, so DSpark changes the reply, and other families refuse them (see [Inkling 2](inkling2.md#shared-loop-kv)) | `per-pass` |
| `--loop-adapter PATH\|OWNER/REPO[:FILE]` | a [loop adapter](looped-qwen.md#running) overlay attached to a Qwen3.5-core dense, Qwen3.8-Flash-Next or DeepSeek-V4.1 artifact of its geometry: its `loop`, and its `mtp` when it has one, replace the artifact's own | unset: the artifact's own `loop`, if any |
| `--loop-passes N` | a model with a [loop adapter](looped-qwen.md#running): passes over its core layers, 1 to the adapter's 8; 1 runs the base model | the adapter's: 3 for Looped Qwen3.8-27B, 2 for [Looped Qwen3.8-Flash-Next](looped-qwen.md#looped-qwen38-flash-next) and [Looped DeepSeek-V4.1](looped-qwen.md#looped-deepseek-v41) |
| `--loop-cd-mode hidden\|logits\|adaptive` | LoopCD's form: `hidden` extrapolates the last pass's state before the coda; `logits` (Inkling 2) runs the coda and head a second time from the reference pass's core output and extrapolates the logits from those, `adaptive` with the weight scaled by one less the top-2 probability margin ([LoopCD-Logits](inkling2.md#loopcd-logits)); a loop adapter refuses `logits` and `adaptive` ([why](looped-qwen.md#loopcd-logits)) | `hidden` |
| `--loop-cd-omega X\|auto` | LoopCD weight (`adaptive`: its largest), 0 off; a [loop adapter](looped-qwen.md#running) runs a request with thinking off without it; Inkling 2 ([LoopCD-Hidden](inkling2.md#loopcd-hidden), [LoopCD-Logits](inkling2.md#loopcd-logits)) applies it to every request, and `logits` and `adaptive` need it | `auto`: the adapter's with three or more passes (0.15 for Looped Qwen3.8-27B, 0 for Looped Qwen3.8-Flash-Next), a DeepSeek-V4.1 adapter's from two (0 for `r5a-000300`, 0.3 for `r5a-000250`), else 0; Inkling 2 off |
| `--loop-cd-ref prev\|first` | LoopCD's reference: the pass before the last or the first | the adapter's (`prev`); Inkling 2 `first` |
| `--spec none\|mtp\|dflash\|dflash2\|dspark\|dspine` | speculative backend; Qwen3.8-Flash-Next takes `mtp` from an artifact converted with its MTP block (see [MTP speculative decoding](qwen3-8-flash-next.md#mtp-speculative-decoding)) and `dflash2` from one carrying its DFlash2 drafter (see [DFlash2 speculative decoding](qwen3-8-flash-next.md#dflash2-speculative-decoding)), Gemma 4 from one converted with its assistant, and the 31B `dflash` or `dspark` from one converted with that drafter (see [DFlash and DSpark drafters](gemma4.md#dflash-and-dspark-drafters-for-the-31b)); DeepSeek-V4.1 takes `dspark` from an artifact converted with its DSpark drafter (see [the DSpark drafter](deepseek-v41.md#the-dspark-drafter)), as Inkling 2 does (see [Inkling 2](inkling2.md#what-runs)), which also takes `dflash2` from an artifact converted with incoai's DFlash2 drafter (see [DFlash2 on Inkling 2](maintainer/dflash.md#inkling-2)); every family takes `dspine` with `--draft-model` (see [DSpine](maintainer/dspine.md)); Flint has no drafter of its own and takes `--lookup-ngram` without `--spec` | for Flash-Next artifacts with host experts `dflash2` with 4 drafts (with `--draft-min-p 0.7`) on one device when they carry the DFlash2 drafter, else (over pipeline stages too) `mtp` with 3 drafts (with `--draft-min-p 0.5`) when they carry the MTP block, a round of several requests with a CPU share verifying at most 64 tokens ([MTP with several requests](qwen3-8-flash-next.md#mtp-with-several-requests)); for [Edge0](edge0.md#drafting) artifacts also with device experts and `--max-concurrency 1`; `mtp` with 3 drafts for Gemma 4 artifacts with their assistant and host or disk experts; `dspark` with 3 drafts adapting (`--adaptive-mtp`, with `--draft-min-p 0.5`) for Inkling 2 artifacts with their drafter at `--max-concurrency 1`; otherwise off. A drafter chosen this way that leaves the requests' state, KV and workspace too little device memory gives way: the engine warns and loads again without drafts |
| `--draft-model PATH` | DSpine only: the drafter artifact, trained for the model | unset |
| `--draft-tokens N` | `1..15` for MTP, DFlash and DFlash2; `1..7` for the DFlash2 drafters of Qwen3.8-Flash-Next and Inkling 2 (their block of 8), Gemma 4's assistant and its DFlash and DSpark drafters, and the context lookup of Flint, DeepSeek-V4.1 and Inkling 2; DSpark up to its block, `1..5` on DeepSeek-V4.1 and `1..7` on Inkling 2 and Gemma 4; for DSpine up to its block less one and at most 15, or 7 on Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 | unset (their lookup: 3; DSpark: its block, 5 or 7; Inkling 2's DFlash2: 7) |
| `--draft-min-p P` | Flash-Next MTP and DFlash2, Inkling 2's DSpark and DFlash2, the Gemma 4 31B's DSpark, and DSpine on every family but the Qwen3.5 core: verify a round's drafts through the first at or below this probability (MTP: its absolute probability, which also ends the drafting; DFlash2 and DSpine: the drafter's confidence; Inkling 2's DSpark: the drafter's probability of its draft; the Gemma 4 31B's DSpark: the drafter's confidence; Inkling 2's DFlash2: the selector's confidence, as Flash-Next's); see [MTP](qwen3-8-flash-next.md#mtp-speculative-decoding), [DFlash2](qwen3-8-flash-next.md#dflash2-speculative-decoding) and [DSpine](maintainer/dspine.md#verification-by-family) | `0` (off) with `--spec`; `0.5` when the engine chooses MTP or Inkling 2's DSpark and `0.7` when it chooses DFlash2 (no `--spec`), unless set |
| `--draft-experts N` | DSpark only: each drafter block keeps its `N` most routed experts on the GPU and routes among them, the rest in pinned memory; `0` keeps all ([details](deepseek-v41.md#the-drafters-experts)) | `64` with the STQ drafter and host or disk experts, otherwise all |
| `--draft-confidence C` | DSpark only: verify a round's drafts up to the first its confidence head scores below `C` (`0..1`); `0` verifies every draft | `0.5` |
| `--lm-head-draft` | require the optimized proposal head | used when the artifact stores it |
| `--full-draft-head` | draft through the full output head even when the artifact stores a proposal head | off |
| `--adaptive-mtp` | MTP, and DFlash/DFlash2/DSpark/DSpine on Qwen3.8-Flash-Next and Gemma 4: each round verifies 3..`--draft-tokens` drafts (Qwen3.8-Flash-Next and Gemma 4: 1..`--draft-tokens` for a lone request, drafting only those, and up to three in a round of several on Flash-Next), the width favored by the drafts' measured survival and the measured round cost; DFlash, DFlash2 and DSpine on Qwen3.5-core models: each round without a copy drafts and verifies `--draft-tokens` or half of them, chosen the same way; Inkling 2's DSpark and DFlash2: a lone request's round drafts 1..`--draft-tokens`, and the request decodes plainly while its measured rounds commit tokens slower; see [Adaptive MTP](#adaptive-mtp) | off |
| `--mtp-attention-window auto\|N` | MTP only: the draft head attends to the first 64 keys and the newest `N` before its query; verification keeps full attention; `0` reads the whole history; see [MTP attention window](#mtp-attention-window) | `auto` (Qwen3.5-core models: 4096 from position 32768) |
| `--lookup-ngram N` | context-lookup drafting alongside `--spec` (Qwen3.8-Flash-Next: `--spec mtp` or `dflash2`; Flint, which has no drafter, and Inkling 2 without it): the last `N` tokens are matched against the sequence so far and what followed is proposed, from the occurrence the sequence was already copying while it still matches, else from the newest; exact, since verification rejects a wrong guess | `0` (off) |
| `--ngram-draft-tokens N` | copy drafting alongside `--spec`: up to `N` tokens (1..63; above 15 only at `--max-concurrency 1`; with DFlash, DFlash2 or DSpine at least `--draft-tokens`) copied from earlier prompt, tool-result or output text that the last `--ngram-min-match` tokens match, verified by the target; `0` disables it; see [Ngram copy proposals](ngram.md) | `15` with `--spec`, else `0` |
| `--ngram-min-match N` | shortest match a copy is drawn from, `4..64` | `12` |
| `--ngram-archive-mib N` | RAM archive that keeps finished requests' copy sources for later requests naming the same `X-NInfer-Draft-Session` | `0` (off) |
| `--ngram-session-mib N` | per-session share of that archive, 1 MiB up to the archive size | `128` |
| `--ngram-native-sessions` | with the archive, also recognize the session identities Kilo, Codex and Claude send | off |
| `--prefill-cublas` | hand wide prefill GEMMs to cuBLAS: a large prefill speedup for a small perplexity cost, and it wants a larger `--prefill-chunk` to pay (see [quality trades](maintainer/quality-trade-experiments.md)) | off |
| `--nvfp4-w4a8-int` | run NVFP4 weights on the int8 tensor cores (W4A8), prefill and decode alike: activations are quantised to int8 with one scale per token and 32 columns, the stored E2M1 codes widen to int8 exactly, and their E4M3 group scales apply in FP32. About 1.2-1.4% relative error from the activation quantisation; on an RTX 50-series card it replaces the W4A4 routes, and GGUF NVFP4 routed experts (Inkling 2, Edge0's NVFP4 builds) take their int8 activations as on other cards. The device profile's `nvfp4_int8/*` keys choose the wide kernel | off: BF16 activations (W4A16) before Blackwell, W4A4 on it |
| `--nvfp4-w4a16` | on an RTX 50-series card, run NVFP4 weights on the dequantising BF16-activation routes (W4A16) instead of W4A4, more precise and slower; GGUF NVFP4 routed experts, which have no A16 matrix route, keep int8 activations as on other cards. Other cards run them so by default, so there it changes nothing. Wins over `--nvfp4-w4a8-int` | off |
| `--no-prefill-cublas-projections` | with `--prefill-cublas`, keep the attention and GDN input projections off that route | projections on |
| `--no-prefill-a8` | prefill every projection on the A16 routes instead of the integer-activation ones | integer routes |
| `--mlp-a8-decode` | integer-activation MLP gate_up at decode and verify widths | off |
| `--lm-head-q4`, `--lm-head-q6` | store the output head as Q4 or Q6 while loading (Q4 costs +0.69% perplexity, Q6 +0.01%) | off |
| `--embedding-q4`, `--embedding-q6` | store the token embedding as Q4 or Q6 while loading | off |
| `--mtp-experts-q4` | Qwen3.6-35B-A3B: store the MTP layer's routed experts in the text layers' formats | off |
| `--gdn-state-fp16` | keep the GDN recurrent state in FP16, which halves each Host StateImage ([quality trades](maintainer/quality-trade-experiments.md)) | FP32 |
| `--default-max-tokens N` | output limit when omitted by a request; see [default output limit](#default-output-limit) | largest budget that keeps every lane admissible |
| `--default-thinking-budget N` | positive thinking cap inherited by thinking-enabled requests | unset |
| `--no-webui` | stop serving a WebUI built in with `NINFER_WEBUI_DIR` | served when built in |
| `--webui-mcp-proxy` | relay the WebUI's MCP traffic at `/cors-proxy` (http and https targets) | off |
| `--ui-config-file PATH` | a JSON object of WebUI settings, reported as `/props` `ui_settings` ([WebUI](#webui)) | none |
| `--structured-output` | enforce response formats (JSON, JSON Schema, regex, choice, GBNF) and strict tool arguments (see [Structured output](#structured-output)) | off |
| `--unconstrained-response-format` | without `--structured-output`, generate a constrained request or strict tools unconstrained instead of refusing them | off |
| `--no-structured-output-instruction` | keep a constrained request's messages as sent, without the format instruction; the grammar alone enforces the format (see [Structured output](#structured-output)) | instruction added |
| `--assistant-prefill` | continue a Chat Completions request's trailing assistant message in place, as `/v1/messages` does | off |
| `--lenient-assistant-history` | accept Responses input whose assistant message content or reasoning follows `function_call` Items in one run: it joins that run's assistant turn, as Messages flattens content blocks, and the template renders it before the calls. Without it such input fails with `invalid_assistant_history` rather than being silently reordered | off |
| `--lenient-image-detail` | read an OpenAI image `detail` other than `auto`, `low` or `high` as `auto` instead of failing with `image_detail_not_supported`, for clients that send values NInfer does not know (see [image detail](#image-detail)) | off |
| `--thinking-budget-message TEXT` | message a thinking-enabled request receives at its thinking budget instead of the built-in notice; the canonical `</think>` close is appended when missing | built-in |
| `--reasoning-loop off\|stop\|conclude` | reasoning-loop guard for thinking-enabled requests: end the reply or close the thinking when it keeps repeating itself (details under [OpenAI Chat Completions](#openai-chat-completions)) | `off` |
| `--default-reasoning-effort E` | effort for requests that name none: `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` | unset |
| `--vision` | enable media input and load Vision GPU allocations | off |
| `--vision-residency resident\|overlay\|cpu` | `overlay` keeps the Vision tower in pinned host memory and encodes each image inside a window borrowed from the evict-ranked text weight tail, so `--vision` no longer reserves device memory and `--kv-capacity auto` resolves the no-vision capacity; requires `--vision` and CUDA virtual memory management; Gemma 4 keeps its tower's blocks pinned and streams them through a two-block device window instead. `--vision-offload on\|off` is accepted as an alias for `overlay\|resident`. `cpu` decodes the tower to host FP32 and encodes on CPU threads with no device Vision memory (see [Vision residency](#vision-residency)); it caps `--vision-max-merged` at 256 unless given. Qwen3.8-Flash-Next and Qwen4 keep their tower resident or, with `overlay`, stream its blocks from pinned memory through a two-block device window (refusing `cpu`) | `resident` |
| `--vision-cpu` | `--vision` with `--vision-residency cpu` | off |
| `--vision-max-merged N` | merged-token budget of one media item, `[64, 16384]`; larger images and video frame pairs are downscaled at preprocessing instead of being rejected, and the overlay window is sized for it. Gemma 4 (at least 70): the most soft tokens an image or video frame takes, rounded down to its budgets 70, 140, 280, 560, 1120; an image takes 280 (70 at `detail: low`, this bound at `detail: high`), a video frame 70 | 16384 |
| `--no-cuda-graph` | disable CUDA Graph decode; Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 then keep 256 MiB free for kernel loading instead of their 320 MiB graph reserve | graphs on, except host or disk experts under WDDM |
| `--cuda-graph` | CUDA Graph decode also where it is off by default: Qwen3.5 MoE, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 with host or disk experts on Windows and under WSL2, where such graphs hung ([Windows](build-windows.md#build)) | see `--no-cuda-graph` |
| `--gpu-clock-floor MHZ` | hold the graphics clock of the model's GPUs at MHZ or more while requests run and for 2 s after the last one (NVML locked clocks; an idle card then returns to the driver's clocks and idle power), so the stages of a layer pipeline do not wait at idle clocks (four RTX 3060 under Windows idled at 210 MHz between stages; two RTX 4090 under Linux kept their boost clocks without it, and decode stayed within 0.6 %). Giving the clocks back resets the cards' locked clocks, including a lock set before the start; a killed process leaves them locked until `nvidia-smi -rgc`. Needs administrator rights on Windows and root on Linux (a container usually lacks them); without them the start reports it and keeps the driver's clocks | off |
| `--cuda-graph-allowance-mib N` | total CUDA Graph driver-state allowance in MiB, subtracted from the KV sizing budget | computed |
| `--wddm-evictable-budget` | Windows builds: budget the KV cache against dedicated memory less the weights and a 512 MiB desktop floor, committing the device arenas at startup; another process taking memory can then slow generation | off |
| `--no-prefix-reuse` | disable compatible-prefix caching | prefix reuse on |
| `--use-alt-prefix-caching` | the hybrid prefix cache ([spec](maintainer/hybrid-prefix-cache-spec.md)), the default: content-addressed 64-token KV blocks shared across requests plus sparse state snapshots. It configures itself: `--kv-capacity` defaults to `auto` (free VRAM becomes Device block cache) and `--host-cache-mib` sizes the one pinned Host pool that blocks and snapshots share. Without this flag or `--use-original-prefix-caching`, an option only the checkpoint catalog serves selects the catalog instead: its capacities (`--device-state-slots`, `--host-state-slots`, `--host-kv-mib`, `--max-private-continuations`, `--max-shared-prefixes`, `--max-long-anchors-per-continuation`), its anchors and policies (`--auto-long-anchors`, `--long-anchor-spacing`, `--branch-anchors`, `--no-endpoint-anchors`, `--progress-anchor-tokens`, `--auto-prefix-grid`, `--derive-session-keys`, `--context-cache-policy`, `--release-diverged-checkpoints`, `--thorough-admission-search`, `--recency-eviction`, `--value-aware-demote`), the disk tier, slot files, several `--devices`, `--no-prefix-reuse` or a `--graft`. Named, the flag keeps the hybrid cache over several `--devices` (pipeline stages or `--tensor-parallel`) and rejects the other options instead. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next keep their own context caches, which the catalog options configure; they refuse this flag, the hybrid options below other than `--prefix-cache-file`, and `--graft` at startup. Requests that share a new prefix with one still prefilling wait for its snapshot instead of prefilling the prefix again, which needs `--concurrent-prefill` to admit them meanwhile. On an RTX 3090 with Qwen3.8-27B (`rk4v4`, 131K context) the agentic replay of `bench/agentic_ab` (seed 42, half scale) ran with an average time to first token of 55.6 s instead of 97.9 s on the catalog, served 84 % of prompt tokens from the cache instead of 46 %, and finished in 43.6 instead of 60.2 minutes; its one history-edit turn took 389 s instead of 183 s, and decode ran 1.4 % slower | default |
| `--use-original-prefix-caching` | select the checkpoint catalog in place of the hybrid prefix cache. Rejected together with `--use-alt-prefix-caching` and with the hybrid options below | off |
| `--device-snapshot-slots N` | hybrid: Device state snapshot slots (`1..64`). Left at its default, the count drops, to one at the least, when the `--kv-capacity` asked for (or under `auto` one `--max-context` window beside the headroom) would not fit beside it, and startup logs `device snapshot slots 3 -> 1 to fit the requested KV capacity`; a given count is kept, and a capacity that does not fit beside it fails naming this option and the size of one slot | `min(max-concurrency, 8) + 2`, fewer where the KV capacity needs their memory |
| `--cache-taps-per-request N` | hybrid: new prefill state snapshots per request (`0..64`) | `8`; `2` without a Host tier |
| `--cache-tap-ladder N` | hybrid: history-snapshot ladder base G; flexible taps at `prompt − G·2^k` | `max(4096, 2 * prefill-chunk)` |
| `--cache-tap-min-gap N` | hybrid: minimum tokens between ladder snapshots | `max(1024, prefill-chunk)` |
| `--prefix-cache-file PATH` | hybrid: at startup, restore the Host tier from `PATH` if the file exists; when the server stops ([Stop the server](#stop-the-server)), save it there once running and queued requests are cancelled (every Host-backed snapshot and the block path it resumes through). A save cut short is abandoned and the previous file kept: one more Ctrl+C during the stop also deletes the unfinished `PATH.tmp`, while Windows ending a closed console's process about 5 s after the close leaves it until the next save, so stop large caches with Ctrl+C. `PATH` may be relative (resolved against the launch directory) or absolute, e.g. `--prefix-cache-file "e:\NInfer-Deploy-V3\file.cache"`. Its directory must exist, and the flag needs a Host tier (not `--host-cache-mib 0`). A file written for another artifact, KV format, speculative backend, RoPE scaling or `ninfer-serve` binary is ignored and replaced at shutdown. The startup log reports what was restored. Saving writes up to `--host-cache-mib` of data. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next save and restore the images of their [context cache](#context-cache-of-the-other-families) instead, also beside the checkpoint catalog's options (`--host-kv-mib`, `--disk-kv-path`, `--slot-save-path`); the other families refuse it beside them at startup. | off: nothing is saved or restored |
| `--device-state-slots N` | extra Device checkpoint StateImages beyond the active-lane guarantee | `min(max-concurrency, 8)` |
| `--host-state-slots N` | pinned Host StateImage capacity | `8` |
| `--host-kv-mib N` | shared pinned Host Main/Backend KV byte capacity in MiB | `8192` |
| `--host-cache-mib N\|auto` | single pinned Host RAM ceiling for the whole retention tier in MiB. Hybrid mode: the slab pool KV blocks and state snapshots share, split at run time by eviction value; `0` keeps the cache on the Device only, and a nonzero budget below one snapshot is rejected. Default cache: the engine derives the Host StateImage slot count from the checkpoint inventory the capture path creates, spends the remaining state headroom on more long anchors per continuation when `--auto-long-anchors` is on, and gives Host KV the remainder. `auto` sizes it once the weights are loaded (and, for Qwen3.8-Flash-Next, its experts pinned) from the host memory still available, the smaller of the system's available memory and what the process's memory cgroup allows, less `--host-cache-reserve-mib` and, with Vision, the media caches, and never above `--host-cache-max-mib` or `--host-cache-percent` of the machine's memory; for a machine that serves this one process, since pinned pages cannot be reclaimed. Replaces `--host-state-slots` and `--host-kv-mib`, which are rejected alongside it. Qwen3.8-Flash-Next and Gemma 4 keep their sequences' state images within this budget (or `--host-kv-mib`). | hybrid `8192`; otherwise unset (component flags used) |
| `--host-cache-reserve-mib N` | with `--host-cache-mib auto`: host memory left free for what grows after startup (request buffers, the response store, graph instantiation) | `3072` |
| `--host-cache-max-mib N` | with `--host-cache-mib auto`: the largest budget it may choose, for a host whose memory other processes share | none |
| `--host-cache-percent N` | with `--host-cache-mib auto`: the largest budget as a percentage (1..100) of the machine's memory (physical, or the lower cgroup limit) | none |
| `--stable-prefill` | Qwen4 and Flash-Next text generation: compute each prompt chunk independently and reuse only complete chunks ([stable prefill](#stable-prefill)). This can increase time to first token. | off |
| `--host-cache-sharing` | every family but Qwen3.5's core: later host images of a conversation share the pages of the prefix an earlier one saved ([Shared pages](#shared-pages)); a Qwen3.5-core model refuses it, since its cache shares KV blocks already; `--no-host-cache-sharing` keeps whole copies everywhere | on for those families |
| `--max-private-continuations N` | private continuation descriptor capacity | `2 * max-concurrency` |
| `--max-shared-prefixes N` | Engine-wide shared stable-prefix descriptor capacity | `max(max-concurrency, 7)` |
| `--max-long-anchors-per-continuation N` | private long-anchor limit per continuation; with `--auto-long-anchors`, `--host-cache-mib` raises it within the state inventory it funds and never lowers it | `2`, `4` with `--auto-long-anchors` |
| `--derive-session-keys` | a request that names no session -- Chat Completions and Messages carry none -- gets a key derived from its instruction messages and first user message, which stay fixed for the conversation's life. The conversation then keeps a session lineage and live-session retention for its checkpoints, as a Responses conversation does. A client compaction rewrites the first user message and starts a new key | off |
| `--auto-long-anchors` | the engine anchors up to that many message boundaries of every request itself, so a later request that rewrites earlier history -- a compacted or edited transcript -- resumes from the nearest retained anchor instead of root; each anchor costs a prefill split and a StateImage whether or not the client ever rewrites | off |
| `--branch-anchors` | before a request is planned, the engine finds the deepest point its prompt matches a retained conversation or shared prefix token for token; when that owner's checkpoints all end at least 1024 tokens below it, the request captures a private long anchor there, so the next request that diverges at the same point (an agent branching off a long shared history) resumes from it instead of re-prefilling the matched tail. Costs a catalog scan per planned request and, where it fires, a prefill split and a StateImage; it uses the long-anchor capacity. Setting it selects the checkpoint catalog. | off |
| `--no-endpoint-anchors` | do not keep endpoint anchors. By default a request that resumes a retained conversation at its endpoint and extends it keeps that endpoint as a private long anchor, taken from the resumed state before the new turn is prefilled (no prefill split), so a later request that diverges right there -- another reply to the same answer, an edited last message -- resumes from it instead of re-prefilling the conversation from root. Such a request keeps the conversation where the cache holds the branch beside it, and otherwise rewrites the conversation from the anchor, as a regenerated reply does from its turn checkpoint. On an RTX 4090 with Qwen3.8-27B (IQ3_S) and the default cache, the first token of such a branch of a 30.7K-token conversation came after 108-110 ms instead of 9.4-9.5 s; the continued turn that takes the anchor paid 7-8 ms more (110-111 ms instead of 102-104 ms), a Host copy of the 147 MiB state because both Device slots were taken. It fires where the endpoint lies at least 1024 tokens above the conversation's deeper long anchors, costs a StateImage per firing and uses the long-anchor capacity. Setting it selects the checkpoint catalog. | kept |
| `--progress-anchor-tokens N` | every prompt offers a private long anchor at each multiple of `N` tokens strictly inside it, so a prompt with no message boundary (one very long user message) holds checkpoints while it prefills. A client that times out or disconnects part way through such a prefill and retries resumes where the cancelled prefill stopped when its live state can be kept, and otherwise (under MTP until the last chunk) from the deepest anchor, instead of token zero. The anchors share `--max-long-anchors-per-continuation` with every other long anchor; each costs a StateImage and may split a prefill chunk. `0` disables; a nonzero value must be at least `256`. Setting it selects the checkpoint catalog; the hybrid prefix cache's ladder snapshots cover the same case. | `16384` |
| `--long-anchor-spacing N` | with `--auto-long-anchors`, the minimum token gap between automatic anchors, doubling per anchor walking back from the prompt end (anchor k sits at least `N * 2^k` tokens below the previous grid point), so short tool-loop turns do not each cost an anchor and deep history stays covered; `0` anchors every one of the last boundaries | `1024` |
| `--max-cache-markers-per-request N` | caller marker input-complexity bound | `4` |
| `--slot-save-path DIR` | enable `POST /slots/{id}` save/restore/erase with files in `DIR` (created at startup); see [Slots](#slots) | disabled |
| `--auto-save-evicted` | write an evicted session back to its bound slot file; requires `--slot-save-path` | off |
| `--disk-kv-path DIR` | disk tier under the Host tier; see [Disk tier](#disk-tier) | off |
| `--disk-kv-gib N` | disk tier budget in GiB | `64` |
| `--disk-kv-restore` | seed a new request's matching prefix from the disk tier | write-only |
| `--disk-kv-directstorage` | read restores through Microsoft DirectStorage; Windows builds with `-DNINFER_DIRECTSTORAGE=ON` only, untested | mapped reads |
| `--context-cache-policy default\|rolling` | `rolling`: within one cache session (a Responses `prompt_cache_key`), a capture that extends a resident checkpoint the request matched exactly inherits that resident's demand, so a conversation whose prompt only grows keeps rolling its frontier forward; with conversations sharing a prefix, one conversation's extension can evict the prefix the others use | `default` |
| `--concurrent-prefill` | admit waiting requests to free lanes while other requests prefill, instead of holding admission until the staged prefill finishes; without it a staged prefill whose last chunk can share a pass with others still admits them ([Execution behavior](#execution-behavior)) | off |
| `--kv-lease-growth` | admission reserves the prompt plus a 4096-token output window (or `--prefill-chunk` when larger) instead of the whole `max_tokens` budget and extends it at decode-round boundaries, releasing idle retained cache owners least recently used first when the pool is short, then [parking](#parking) a request; an answer whose smallest step does not fit and that nothing can be parked for ends with `finish_reason=length` before `max_tokens`; `--no-kv-lease-growth` turns it off | on past `--max-concurrency 8`, else off |
| `--recency-eviction` | pressure ranks private conversations and shared prefixes in one least-recently-used order (latest hit or publication): a request that does not fit gives up the fewest oldest owners that make it fit and spares those it does not need, instead of clearing every owner it cannot reuse; kept owners, shared prefixes included, are demoted to Host where it has room, and the search may fully evict only inside that tail and only an owner Host cannot take. A private checkpoint that finds the state pools full reclaims the idle conversation that is oldest in this order, not the oldest publication | off |
| `--value-aware-demote` | pressure search charges evicting a private conversation its rank by rebuild cost among the request's victims, so among otherwise equal plans it keeps the conversations most expensive to rebuild, demoted to Host, and evicts the cheapest; it only reorders a bounded search, which can then settle on a different plan | off |
| `--thorough-admission-search` | a new request's admission searches up to 250 ms for its reuse plan at every boundary, even while other requests decode (otherwise 50 ms idle, 10 ms busy), and a request whose plan saves more earns a longer base grant; every eligible option with an uncertain forecast gets its own short discovery grant (otherwise one per search), an option already generated for a candidate is always assessed, and the gain a search may spend against is the request's own re-prefill rather than a share of it per runnable request; a running decode can then pause up to that long when a request arrives | off |
| `--release-diverged-checkpoints` | a private checkpoint of one cache session whose next request diverges from it at the checkpoint's frontier keeps no retention value, so it is the first to go when the cache needs room; a checkpoint that merely cannot serve the request, another session's or a shared prefix, keeps its value. A client that switches back to an earlier branch of the conversation loses that branch's cache | off |
| `--no-thinking` | disable thinking by default | thinking on |
| `--preserve-thinking` | preserve closed-turn assistant reasoning by default | off |
| `--graft NAME=PATH` | load a [prompt graft](#prompt-grafts) a request may select by name; repeatable | none |
| `--default-graft NAME` | apply a loaded graft to requests that state none; `"graft": ""` opts out | none |
| `--lora FNAME[,FNAME...]` | load llama.cpp [LoRA adapters](#lora-adapters-and-control-vectors) that remove a residual direction, at scale 1; repeatable, at most 8 | none |
| `--lora-scaled FNAME:SCALE[,...]` | load adapters at the given startup scales | none |
| `--lora-init-without-apply` | start every adapter at scale 0, so only requests that name it run it | off |
| `--control-vector FNAME[,...]` | add llama.cpp [control vectors](#lora-adapters-and-control-vectors) to the residual at scale 1; repeatable | none |
| `--control-vector-scaled FNAME:SCALE[,...]` | add control vectors at the given scales | none |
| `--control-vector-layer-range START END` | add only the control vectors of layers START to END | every layer a file names |
| `--cors` | permissive browser CORS headers | off |
| `--usage-chunk-choice` | give the streamed usage chunk a zero-delta choice, for strict client parsers that reject the OpenAI-conformant empty `choices` array | off |
| `--temperature F` | process-level temperature override | unset |
| `--top-p F` | process-level top-p override | unset |
| `--top-k N` | process-level top-k override (`0..64`; zero selects the top-64 cap) | unset |
| `--min-p F` | process-level min-p override | unset |
| `--presence-penalty F` | process-level presence-penalty override | unset |
| `--frequency-penalty F` | process-level frequency-penalty override | unset |
| `--seed N` | fixed seed when a request omits one | fresh random seed per request |
| `--gumbel-sampling` | draw sampled tokens by Gumbel-max over keyed noise, and MTP-style and DSpark drafts as the drafter's own draws under that noise ([the CLI's coupled draws](cli.md#speculative-decoding)); a seed gives other tokens than the default draw | off |
| `--greedy` | force exact argmax for all requests | off |
| `--post-thinking` | sample the answer of every thinking request with the post-thinking preset once its reasoning closes | off |
| `--post-thinking-temperature F`, `--post-thinking-top-p F`, `--post-thinking-top-k N` | post-thinking overrides; each implies `--post-thinking` | preset |
| `--post-thinking-sampler temp=F,top_p=F,top_k=N[,min_p=F,presence=F,frequency=F]` | the same overrides in one flag | preset |

Context-cost coefficients resolve once at startup from generic defaults, matching compiled values,
and optional transfer or prefill entries from `--context-cost-presets FILE`. Prefill entries match
the hardware and a signature derived from the actual Text/Vision configuration, bindings and Uses.
A new representation without a matching measurement uses generic prefill coefficients. A malformed
file aborts startup; the operational context-cost record and JSONL `server_start` identify the
selected source.

Engine selects sampling defaults from the loaded architecture and the request's resolved thinking mode.
Qwen3.6-27B, Qwen3.8-27B and the artifacts built from it, and Qwen3.8-Flash-Next use
`1.0/0.95/20/0/0` for temperature/top-p/top-k/min-p/presence penalty in thinking mode and
`0.7/0.80/20/0/1.5` in non-thinking mode. Qwen3.6-35B-A3B differs only in its thinking presence
penalty, which is `1.5`.
Frequency penalty is `0` for all registered presets. Process flags override registered values,
request fields override process flags, and `--greedy` finally forces temperature `0`.
A request that offers tools (`tools` with a `tool_choice` other than `none`, on every protocol)
samples without the presence penalty unless the request or `--presence-penalty` sets one: a second
tool call repeats the first call's markup and function name, and under `1.5` the model drops calls
it would otherwise make. The request log records the resolved value.

### Post-thinking sampling

A thinking request samples its reasoning and its answer with one preset. Post-thinking sampling
switches the device sampler once, at the first decode round after the model closes its reasoning
block, to a second preset: the thinking preset with temperature `0.2`. A model that opens its
reasoning itself (Inkling 2, and Flint and Gemma 4 while thinking is on) switches when it closes its
first reasoning block, or at its first answer byte when it answers without reasoning. Gemma 4,
Flint, Inkling 2, DeepSeek-V4.1 and Qwen3.8-Flash-Next decode such a request without drafts until
the switch; on the other models, tokens that a speculative round accepts together with the close
keep the reasoning sampler. It is off by default. The server enables
it for every thinking request with `--post-thinking` or any `--post-thinking-*` override; a single
request enables it with a `post_thinking` object on Chat Completions, Responses or Messages:

```json
{"post_thinking": {"temperature": 0.1, "top_k": 10}}
```

The object accepts `temperature` (`0` or more), `top_p`, `top_k`, `min_p`,
`presence_penalty`, `frequency_penalty` and `seed`; an empty object selects the preset. Request
fields override the server's post-thinking flags, omitted fields come from the preset, an omitted
seed continues the request's seed, and `--greedy` forces temperature `0` in both phases. A request
without thinking (a raw completion prompt included), or one whose reasoning never closes, keeps its
original sampler. The JSONL
`request_done` record reports `post_thinking_sampling` when the switch happened.

For `C=--max-concurrency` and `H=--device-state-slots`, total Device StateImage capacity is `C+H`:
`C` slots guarantee active requests and `H` is a global checkpoint pool. A running request keeps
its own checkpoints (its prompt's rewrite checkpoint, its long anchors) until it finishes, so a
capture that would leave fewer free images than free request lanes goes to Host State, or without
Host State is skipped: with `H` smaller than `C` (the default past eight requests) every lane is
still admitted, and a request that skipped its capture resumes its next turn from an earlier
checkpoint. A Qwen3.5-core model keeps
`min(C, 8)` more images beside the catalog: the state where a stop string's match began, which a
turn returns to when the stop string ends it rounds later, so the next turn resumes there. Up to
eight requests each have one; past eight a request takes a free one when a stop string's match
begins, and a request that finds none free resumes such a turn's next turn from the prompt's
checkpoint. A start whose KV capacity does not fit beside them drops them and logs it; such a
turn's next turn then resumes from the prompt's checkpoint. Host State and Host KV are independent startup-fixed
pinned-memory capacities; Host KV is shared by Main and the selected Backend pool and is consumed in
physical page extents. `--no-prefix-reuse` selects root-only Engine mode and cannot be combined with
any of the seven explicit context-cache capacity flags, including zero-valued flags.

Run `./build/apps/ninfer-serve --help` for the exact option contract.

Serve writes human-readable operational records to stderr using
`YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message`. Normal output covers material startup milestones,
readiness, request lifecycle, fixed-interval throughput, and shutdown; `--log-level debug` exposes
internal startup and resource-planning detail. FFmpeg's media-decoding messages are records
prefixed `media |`, so they never write inside the statistics panel: FFmpeg errors are warnings,
and its warnings and notices, such as swscaler's `deprecated pixel format` notice for each JPEG,
are `debug`. A terminal may use one transient line during startup, but Serve throughput is always a
persistent record. Redirected stderr contains no terminal control
sequences.

With `--log-stats-panel on`, on an interactive terminal that accepts VT cursor control and at `info`
verbosity or more, Serve pins a session statistics panel beneath the scrolling records.
Records scroll above it and remain in the scrollback; the panel is redrawn after each record and
left on screen as ordinary output at exit. It has one row over every completed request and, once
more than ten have completed, one over the last ten:

| Column | Aggregate |
|---|---|
| TTFT | mean time to first token |
| cached | prefix-cache hit tokens / prompt tokens |
| prefill | computed (non-cached) prompt tokens / prefill seconds, in tok/s |
| decode | output tokens after the first / decode seconds, in tok/s (per-request rate, not batch throughput) |
| `<DRAFTER>`, acc/rnd | model-drafter (MTP or DFlash) accepted / drafted tokens, and accepted tokens per model-drafted round; n-gram rounds are excluded |
| ngram, ng rnds | n-gram accepted / drafted tokens and verification rounds |
| archive | n-gram archive accepted / drafted tokens, shown once the archive has drafted |

The table is 77 columns wide, 86 with the archive column, so it fits a console window snapped to
half of a 1920-pixel screen; a narrower window cuts the rows at its edge.

Ratios and rates divide summed tokens by summed seconds, so each request weighs by its size. The
title counts completed, failed, cancelled, and rejected requests and, while throughput reporting is
enabled, the current running and waiting requests. The panel only reads the same outcomes as the
`req#N done` records; it changes no request behavior.

Pretty values use readable units and rounded rates; use the independent request JSONL for complete
fields and full precision. Operational records never contain prompts, generated text,
request bodies, credentials, or arbitrary client error messages.
If a tool marker is returned to text because its structure or tool identity cannot be represented,
Serve emits one warning with only the failure classification, never the generated markup.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or MTP blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

Add `--request-log-jsonl profiles/bench/run/server.requests.jsonl` to the startup command to write
the log at that path.

Every line is one `ninfer_serve_request_log` schema-v30 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Successful request-start records include request-scoped acquisition,
media-preprocessing wall/work, tokenizer, cache hit/miss/single-flight, and payload-size fields;
they do not infer request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `server_start` | build version, artifact path, architecture, public name, actual formats and prefill signature; resolved Engine and context-cache capacities and switches, the rotation past the native window the Engine resolved (`engine.rope`: type `none` or `yarn`, factor, native window; Qwen3.8-Flash-Next reports it, the other families `null`), n-gram drafting options, thinking/non-thinking sampler defaults plus process overrides, thinking-history and thinking-budget defaults, Device arenas, the optional non-additive Vision layout inside the unified workspace, Host State/KV capacity and occupancy, KV sizing ledger, CUDA Graph allowance and measured cost, CUDA/GPU environment, redacted argv, and `arguments`: the redacted options the server runs with, its `--config` files merged under the command line ([launch configuration files](cli.md#launch-configuration-files)) |
| `request_start` | protocol, resolved sampler and seed, requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape, the number of distinct banned words (`bad_word_count`) |
| `request_rejected` | parsed request shape, requested reasoning effort, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call parse diagnostics, request-owned materialization cost/search diagnostics, thinking-budget application counters, reasoning-loop guard firing, answer-now closes, banned-word rewinds (`bad_words_rewinds`, `bad_words_dropped_tokens`, `bad_words_rewind_seconds`), [parks](#parking) (`kv_parks`), unrounded request-stage seconds, per-request Engine Host exposure, and complete speculative-decoding counters including n-gram and draft-archive counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges, and decode-round batch statistics |

`requested_reasoning_effort` and `preserve_thinking` record the explicit options, or `null` when
unspecified. `enable_thinking` records whether the response starts in thinking mode.

`request_done.materialization` is the context-cache decision committed for that request: predicted
immediate, future-loss and total nanoseconds (`predicted_now_ns`, `predicted_future_loss_ns`,
`predicted_total_ns`, and `initial_predicted_total_ns` before search); `targets_evaluated`,
`projection_work`, `planning_elapsed_ns` and `search_elapsed_ns`; `stop_reason`; `budget_exhausted`;
`selected_degradation_units` and `selected_maximal_fallback`; `best_reuse_prompt_tokens`, the most
prompt reuse any admission candidate offered regardless of the plan chosen (beside a `root` plan, 0
means no reusable prefix was found and a large value means the planner priced reuse out); and the
optional-search accounting
`first_improvement_ns` (or `null`), `incumbent_improvements`, `search_work`, `search_granted_ns`,
`search_renewals`, `search_discovery_used`, `search_overshoot_ns`, `search_stop_phase` and
`search_boundary_limited`. Stop reasons are `no_pressure`, `queue_exhausted`, `target_budget`,
`expansion_capacity`, `time_budget`, `insufficient_expected_gain` and `work_budget`; `time_budget`
means the wall or control allowance ran out, while a request too cheap to justify optional search
reports `insufficient_expected_gain`. Search phases are `none`, `setup`, `construction`,
`assessment`, `expansion` and `refinement`. Search is bounded and heuristic; these diagnostics do not
claim model or global optimality, and aborted planning attempts are not published. With the
environment variable `NINFER_MAT_DEBUG` set, admission also writes its raw inputs to stderr: a
`[candgen]` line for each catalogued checkpoint it did or did not turn into a candidate, and
`[mat-debug]` lines for each identity cost, fast selection, assessed target and denied search step,
the last with the gain and economic bound behind the denial.
`cached_prefix_tokens` and `restored_host_bytes` describe a hybrid prefix-cache admission and are `0`
with the checkpoint catalog. `cached_prefix_tokens` is the longest prompt prefix held as cached KV
blocks, whether or not it was reusable: reuse also needs a state snapshot inside it, so a gap to
`prefix_cache_hit_tokens` is prefix lost to snapshot placement. `restored_host_bytes` is what the
admission copied back from the Host tier; those copies overlap the request's first prefill pass, so
their time is part of its prefill.

`request_done.result.tool_call_parse` records whether a complete marker was seen, the structured
call count, empty non-string arguments omitted during normalization, schema-mismatched arguments
preserved for consumer validation, `duplicate_parameters_repaired`, and a stable fallback reason. A
parameter named more than once in one call keeps its last value, as in JSON object syntax, and
counts once in `duplicate_parameters_repaired` for each repeat instead of demoting the call to text.
`forced_call_closed` reports a forced call whose closing tag (`</tool_call>`, or `<tool_call|>` for
Gemma 4) the decoder supplied. When the strict
pass rejects a region, `recovered` reports that a recovery pass still produced calls from it (with
`recovered_call_count` the calls only that pass kept), `malformed_call_reported` that an unreadable
call became a call to the reserved error tool, and `trailing_content_dropped` that text after the
last call was dropped. `recovered_from_reasoning` is true when the structured calls came from a
turn that ended inside its unclosed thinking. Fallback reasons are `none`, `malformed_structure`,
`invalid_tool_name`, `undeclared_tool`, and `trailing_content`. These counters contain no tool
arguments or generated text.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `prefill`, `decode`, and `total`
as full-precision JSON numbers. Its `speculative` object contains `backend`, `draft_window`, `rounds`,
`drafted_tokens`, `accepted_tokens`, `fallback_steps`, and `accepted_per_position`, and under
`--adaptive-mtp` also `window_transitions` and `rounds_per_window`. Rates can be derived downstream
from raw token counts and seconds instead of rounded stderr strings. `ngram_rounds`,
`ngram_drafted_tokens`, and `ngram_accepted_tokens` are the part of `rounds`, `drafted_tokens`, and
`accepted_tokens` whose proposal came from n-gram copy drafting, and `ngram_archive_rounds`,
`ngram_archive_drafted_tokens`, and `ngram_archive_accepted_tokens` the part of those whose copy
source was the retained draft archive (see [n-gram drafting](ngram.md)). The
`speculative.ngram_archive` object reports that archive at the end of the request: `enabled` when
the server has one (`--ngram-archive-mib`), `bound` when the request was bound to a draft session,
`published` when its input and output were published into it, `generation` as the session's latest
completed generation, `sources` and `session_bytes` as the bound session's retained source count and
bytes, `total_bytes` as the whole archive's bytes, and `sampling_seed` as the effective seed after
request-domain separation for a request that named a session, otherwise `null`.

For `server_start.memory`, `workspace.capacity_bytes` is the only physical workspace allocation.
When Vision is enabled, `vision_workspace` reports the `residency` (`resident`, `overlay` or `cpu`),
the aggregate prompt and maximum-item token bounds plus encode peak and handoff layout/usage within
that same allocation; these bytes must not be added to `workspace.capacity_bytes`. The field is
`null` when Vision is disabled.
`cuda_graph_allowance_bytes` is the CUDA Graph memory the KV sizing reserved, and
`cuda_graph_measured_bytes` the Device memory graph preparation actually took at startup (`0`
without CUDA Graphs, `null` when no free Device memory was left to measure it by, as under WDDM
with the card full); the startup log warns when the second exceeds the first.

`server_start.engine` records `ngram_draft_window` and `ngram_min_match` (`--ngram-draft-tokens`,
`0` when n-gram drafting is off, and `--ngram-min-match`), the draft-archive budgets
`ngram_archive_bytes` and `ngram_session_bytes` (`--ngram-archive-mib`, `0` keeps drafting
request-local, and `--ngram-session-mib`), and `ngram_native_sessions`. Its `context_cache` object
records the resolved capacities and the `rolling_retention`, `release_diverged_checkpoints`,
`thorough_admission_search`, `recency_eviction`, `value_aware_demote`, `kv_lease_growth`,
`automatic_long_anchors`, `branch_anchors`, `endpoint_anchors` and `long_anchor_min_spacing_tokens` settings, the
cache `mode` (`legacy` or `hybrid`), the
`host_cache_budget_bytes`, and with the hybrid prefix cache a `hybrid` object with the resolved
snapshot slots, taps per request, tap ladder and minimum gap and whether the Host tier persists.

`request_done.engine_timing` separates FIFO `queue_wait_seconds`, blocking
`device_wait_exposed_seconds`, and five mutually exclusive Host-active exposure phases under
`host_exposed_seconds`: `engine_boundary`, `program_submit`, `program_post`,
`engine_commit_output`, and `engine_maintenance`. `total` is exactly their sum and excludes Device
wait. The nested `decode` object reports the request's decode-class Host exposure, Device wait, and
round count; `units` reports its prefill/control unit counts. In a compact batch every participating
request is delayed by the full round, so these values explain request latency but **must not be
summed across concurrent requests**.

The JSONL file contains no generated response text and never records an API-key value; `argv`
replaces that value with `<redacted>`. The existing stderr summaries remain available for operators
but are rounded and are not the aggregation source. Console lines use local
`[YYYY-MM-DD HH:MM:SS.mmm] [level]` timestamps. Engine runtime diagnostics are ordinary records
prefixed `engine |` that `--log-level` filters: the device route profile the Engine installs and a
calibration it runs are `info`; an ignored or unsaved profile, recovery from out of memory or,
with `--recover-invariant-failures`, from a broken invariant, and context stores rebuilt after it
are warnings; a worker crash or repeated recoveries that fail every pending request are errors. OpenAI Responses, OpenAI Chat, and Anthropic
generation requests receive a request ID when they enter synchronous preparation. Successful
preparation produces `request_start`; a preparation failure produces `request_rejected` without a
matching start. Later generation failures produce `request_error`. Schema/model validation
rejections before preparation and token-count-only calls are not measurement requests and do not
receive request IDs.

By default the server persistently reports aggregate activity every five seconds. `prefill` counts
prompt suffix tokens actually computed during the interval, excluding prefix-cache hits, as each
Engine step ends. Qwen3.8-Flash-Next on one GPU computes a span of up to 16 prompt chunks (eight
with device experts) layer by layer in one step, and counts each layer's share of the span's tokens
as the layer is queued, so the intervals inside a span show its rate; Gemma 4, Flint and
Inkling 2 count a prompt span of host or disk experts (up to eight chunks) when it ends. `decode`
counts tokens finally committed by decode rounds, excluding the first token produced by prefill.
For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected tokens.
Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
same interval. The
`running`, `prefilling`, `decode_ready`, `waiting`, `materializing`, `capture_pending`, and
`terminal_pending` fields are the Engine scheduler snapshot at the end of the interval. The JSONL
`context_cache` object reports selection, capture, transfer, COW, pressure spill, private/shared
owner degradation and eviction, private owner demotion to Host (`pressure.private_owners_demoted`, a
subset of `private_owners_degraded`), checkpoint drop, pressure search, budget exhaustion, maximal fallback, and historical-fork
counters as interval deltas; `occupancy` and `last_selection` are end-of-interval gauges. Materialization predictions are
request-owned and appear only on the corresponding `request_done` event. The top-level
`engine_recoveries` field is the interval delta of the worker-recovery counter described above; it
is not part of `context_cache` because a recovery is an engine-wide event, not a context-cache
operation.
`pressure.searches` counts plans accepted into Program resource transactions, including a transaction that later ends in
request-local abort; committed victim counters likewise report the resulting stable cache changes.
`salvage.published` counts cancelled requests whose live state was published as a continuation
endpoint at its last committed frontier, or, for a prefill whose live state cannot be (under MTP
before its last chunk), whose anchors were published as a continuation without an endpoint.
`captures.skipped` counts capture offers the Program declined because they were not physically
feasible: unlike `captures.aborted` it has no other trace, so it is the counter for silent retention
loss. `occupancy.device_main_kv_lease_pages` and `device_backend_kv_lease_pages` are the part of
`device_main_kv_pages` and `device_backend_kv_pages` that active requests hold as reservation but
have not yet written. `occupancy.device_kv_tokens` is the device KV's tokens of an Engine without KV
pages (0 where pages count it).

With the hybrid prefix cache, `context_cache.hybrid` is present once the cache has inserted a
block or holds a snapshot. `device_blocks` (Device-resident 64-token KV blocks), `evictable_blocks`
(those Device eviction may drop now), `tree_blocks` (blocks on the Device or Host), `snapshots`,
`host_capacity_bytes` and `host_used_bytes` are end-of-interval gauges; the rest are interval
deltas. `snapshot_hits` counts admissions that resumed from a snapshot and `reused_tokens` the
prompt tokens they reused. `blocks_inserted` counts new tree blocks, `blocks_reattached` blocks whose
existing tree entry took a request's Device pages, and `blocks_duplicate` committed blocks the tree
already held on the Device, whose pages were released. `taps_created` and `taps_skipped` count
planned prefill snapshots published and dropped, and `endpoints_created` end-of-answer snapshots.
`host_image_writes`, `host_block_writes`, `host_image_restores`, `host_block_restores`,
`host_write_bytes` and `host_restore_bytes` count Host-tier write-through and restores.
`evicted_blocks` counts Device block evictions, `host_snapshot_evictions` snapshots evicted from the
Host tier, `host_dead_reclaims` Host slabs reclaimed from KV that no snapshot can reach, and
`unbacked_node_losses` Device evictions of blocks with no Host copy, which remove them and the
blocks after them from the cache.

With Qwen3.8-Flash-Next and its n-gram table, `ngram_table` reports the interval's row reads:
`rows` the rows the passes addressed (16 a token), `resident_rows` those RAM served
(`ram`, `ram-hot`, or the `disk` row cache), `batches` the passes and `read_seconds` their read time
summed, `read_latency_us` the `p50` and `p99` of a pass's read as the upper bound of its
power-of-two histogram bucket, and `stalls` and `stall_seconds` the passes whose PLE layer waited
for its rows after the layers before it and the device time it waited.

With host- or disk-resident experts (Flash-Next, native Qwen3.5/3.6 MoE, Gemma 4), `experts`
reports the interval's routed (token, expert) pairs as `routes`, those served from a device slot as
`hits`, the pairs the CPU computed as `cpu_routes`, the experts copied into device slots as
`admitted`, the expert bytes copied to the devices as `transferred_bytes`, and the current number
of device `slots`. For native Qwen and Gemma, `admitted` and `slots` include the slots of layer
banks lent to the cache between prompts.

The JSONL `throughput.host_work` object is the aggregation authority: the Engine worker counts each
wall-time segment once, independent of batch size. `elapsed_seconds` contains the same five
mutually exclusive Host phases and their `total`; `device_wait_seconds` is separate.
`work_class_seconds` splits Host and Device-wait time into decode, prefill, and control classes.
`detail_subset_seconds` and `detail_invocations` expose admission, context-transaction, replica, and
stats-publication slow paths; these detail values are already contained in a top-level Host phase
and must not be added to `total`. Per-round, per-row-round, and per-invocation normalized values are
`null` when their denominator is zero. The stderr interval line shows only total Host milliseconds,
decode Host/device-wait microseconds per round, boundary, and maintenance; use JSONL for analysis.
Intervals with context materialization or retention activity are retained even when they contain no
token execution; only fully idle intervals are omitted. Downstream measurement should prefer the
raw counters and seconds over rounded stderr rates.

### Disk tier

`--disk-kv-path DIR` adds a disk tier under the Host tier. When a private continuation is evicted,
by pressure or by the catalog limit, it is written there before its memory is released: its KV pages
as a prefix chain, the StateImage at its endpoint, and the tail page and StateImage of its rewrite
seam and of its three earliest long anchors. The continuations still resident at shutdown are
written the same way. Pages are keyed by the prefix digest at their last token and by the execution
profile, so an identical prefix is stored once, and the files survive restarts. Each artifact (and
each [DSpine](maintainer/dspine.md) drafter beside it) gets its own subdirectory and each KV format,
stride and YaRN setting its own files, so one model or profile never restores another's KV. `--disk-kv-gib` (default 64) is the total budget, split
65/25/10 across Main KV, Backend KV and StateImages (85/15 without a backend); the least recently
used page goes first. The files are sparse until written, and a torn page fails its CRC and reads as
a miss. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next keep a disk tier of their
own ([below](#context-cache-of-the-other-families)).

With `--disk-kv-restore`, a request with no resident prefix looks for the longest frontier `E` on
disk whose StateImage and KV chain match its own prompt, is admitted as reusing `E`, and has `[0, E)`
copied into its sequence before prefill starts at `E`; under MTP the StateImage's hidden state
extends the draft KV to `E`. A restore is abandoned after 8 seconds, and any miss or failure falls
back to recomputing the prompt, so a result never depends on the disk contents. Restores read with
eight threads and run on the engine thread, so other lanes pause during one; media prompts are never
restored. Without the flag the tier only writes. Writes of an evicted owner during admission proceed
a batch at a time between decode rounds; an owner released elsewhere is written within 20 seconds,
and shutdown writes for at most 60.

On Windows, a build configured with `-DNINFER_DIRECTSTORAGE=ON` fetches the DirectStorage 1.3
runtime and offers `--disk-kv-directstorage`: a restore then reads its pages into host memory
through a DirectStorage queue, every page of a staging batch in flight at once, instead of copying
from the mapped files. Each page is still checked against its CRC, and a batch that fails or does
not complete within 10 seconds falls back to the mapped reads. This path has been checked to compile
against Windows headers but has not been run.

### Context cache of the other families

Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next (with [dense Qwen4](qwen4-dense.md))
keep a context cache of their own: images of a sequence's whole state in pinned host memory, within
`--host-kv-mib` (or `--host-cache-mib`, 8 GiB by default). A sequence's state goes to an image
before another request takes the sequence, and so does the state where the frontend marks a prefix
that requests share, when copying it back costs less than computing it again; each family's guide
says what an image holds ([Gemma 4](gemma4.md#prefix-reuse), [Flint](flint.md#prefix-reuse),
[DeepSeek-V4.1](deepseek-v41.md#prefix-reuse), [Inkling 2](inkling2.md#prefix-reuse),
[Qwen3.8-Flash-Next](qwen3-8-flash-next.md#sequences-kv-and-the-context-cache)). A prompt on any
sequence resumes from the longest image it starts with. An image larger than the budget is not
kept, on disk either: Gemma 4 31B's of a 6,434-token prompt takes 3.1 GiB. Where a chat request's
last message ends, a sequence keeps a snapshot on the device instead of an image, which a repeat of
the prompt resumes from, and so does the next turn when the template renders what followed
differently; it goes to an image when another request takes the sequence. A next turn that keeps
what the template put after that message resumes past it: Gemma 4, Flint and Inkling 2 take the
sequence back to where the new prompt departs from what it read, when their sliding-window rings
still hold that position's window; DeepSeek-V4.1, whose images take about 1 KB a position, keeps an
image where the last message ends and its snapshot where the prompt ends. Beyond that:

- **A document, then another question.** A prompt whose last message holds at least 768 tokens
  also keeps an image inside it, at the last multiple of 256 tokens at least 512 tokens before the
  message ends; with a shorter last message after one that long, at the boundary between them;
  never inside an image or video, and none within 64 tokens of another state the prompt keeps. A
  later prompt with the same document and a different question of up to 512 tokens resumes there,
  in the same message or the next. Inkling 2 on an RTX 3090, a record table and a question in one
  5,130-token user message: a different question reused 4,608 tokens, and its prompt took about
  480 ms instead of 2,565 ms. With experts in host memory or the artifact's files each prompt step
  copies or reads the experts it routes to, so a checkpoint between two step ends would cost every
  such prompt one more pass of them; the checkpoint then moves down to the end of a prompt step,
  counted from where the prompt resumes (every span of up to eight chunks, 16,384 tokens with host
  experts on an RTX 3090 or RTX 4090, every chunk where the device cache holds every expert, and
  the prompt's other kept states), and a prompt with no such end in reach keeps none. A prompt
  chunk's rows round with the chunk, so a prompt whose checkpoint lies off that grid can get
  another reply with its experts off the GPU than on it (a 2,305-token Gemma 4 prompt cut at 1,792
  tokens against 2,048). On
  DeepSeek-V4.1 with host experts, a checkpoint inside the span had made a 4,808-token prompt take
  7.4 s instead of 5.2 s, and a different question then 2.0 s instead of 4.6 s; Gemma 4, Flint and
  Inkling 2 measured the same trade ([prompt
  spans](performance.md#prompt-spans-with-host-and-disk-experts)). Qwen3.8-Flash-Next keeps the state inside its
  span and needs no move. The prompt that keeps a checkpoint pays for it: Inkling 2's first
  question above took 2,597 ms instead of 2,472 ms without one (its last chunk runs in two steps
  and the image is copied), and on DeepSeek-V4.1 a 20,459-token prompt with its checkpoint at
  16,384 took 17.0 s instead of 14.9 s, since the state kept there makes blocks 21 to 39 run the
  two chunks before it ([the prefill tail](deepseek-v41.md#the-prefill-tail)); a different question
  then took 4.6 s instead of 13.7 s.
- **An edit before the last message.** A prompt that departs from what a sequence or an image
  read before its last message (an earlier message edited or dropped) resumes before that
  departure, and also keeps an image at the last multiple of 256 tokens at or before it, past where
  it resumed and at least 1,024 tokens in (128 on Qwen3.8-Flash-Next); never inside an image or
  video, and none within 64 tokens of another state the prompt keeps. The conversation's next
  prompt, which keeps that edit and departs after it, resumes there instead of at the shared
  prefix. Inkling 2 with host experts on an RTX 3060, three requests of a conversation whose
  fourth and then sixth message changed
  ([#547](https://github.com/iamwavecut/ninfer-all/issues/547)): the third, 60,444 tokens, reused
  30,464 instead of 11,162 and took 31.9 s instead of 49.3 s; the second, which keeps the image,
  took 48.7 s against 49.0 s.
- **Disk tier.** With `--disk-kv-path DIR` the least recently used images go to files, one each,
  in a directory per artifact, KV format and drafter beneath `DIR`, within `--disk-kv-gib`;
  without it they are dropped. A clean stop writes the images still only in host memory there too.
  With `--disk-kv-restore` a prompt also resumes from a file, also one a previous run left; without
  it the tier only writes. Inkling 2 with a 400 MiB host budget: the
  different question read its 320 MiB image back from disk, and its prompt took about 690 ms.
- **Prefix cache file.** With `--prefix-cache-file PATH` the server writes every image to `PATH` at
  a clean stop, the most recently used first, and reads them back at startup while the host budget
  holds them; a file another build wrote is not read. Inkling 2 after the probe above: 29 images in
  8.46 GB.
- **Session slots.** `POST /slots/{id}` saves and restores a sequence's session through the same
  images ([Slots](#slots)).

#### Stable prefill

On Qwen4 and Flash-Next, a concurrent request can introduce a cache checkpoint in the
middle of a prompt chunk. A shorter matrix product can round differently. Even with
temperature zero, the next token can then change.

Use `--stable-prefill` to keep the same text prefill steps with and without prefix reuse.
The engine starts at token zero and runs one chunk at a time, including a shorter final
chunk when needed. It rounds cache markers and shared prefixes down to a whole number of
chunks. A repeat must still compute the chunk that contains the last prompt token to obtain
its logits. For a common prefix of 1,698 tokens and `--prefill-chunk 512`, readers can reuse
1,536 tokens and compute the remaining 162 prefix tokens with their own question.

This mode can increase time to first token. In particular, short prompts have no complete
chunk to reuse. The engine does not pack prompts together or resume from a generated
continuation. Media prompts and branched reads bypass prefix reuse in this mode. The cache
stores these text checkpoints separately for each effective chunk size.

For comparisons, keep the same weights, device split, chunk size, KV format and decoding
settings. This option controls prompt boundaries. It does not fix a sampling seed or make
different GPU kernels, model builds or speculative decoders numerically identical.

#### Shared pages

With `--host-cache-sharing` (the default), concurrent Qwen4 and Flash-Next text requests can
share a prefix even inside an unmarked message. The first request saves the state at the fork.
While those pages are live, other sequences that restore the image refer to the same complete
64-token KV pages, their scales and the target indexer's 16 pooled FP32 keys per page. This
works with resident and streamed KV. A rewind into a shared page copies the page and its pooled
keys before the sequence writes to it. The incomplete index block, the MTP index, any page that
MTP can still update, recurrent state and streamed device replicas stay private.
`RuntimeStats::shared_kv_tokens` counts the duplicate positions avoided. Startup still reserves
enough space for unrelated requests. `--no-host-cache-sharing` disables both kinds of sharing.

An image starts with the append-only KV of its whole 1,024-token blocks, block after block, and a
later image of the same conversation takes the 8 MiB pages that such blocks fill from the earlier
image and copies only what follows: the new blocks, the part of the last page, and the state that
every token changes (recurrent state, sliding-window rings, the drafter's). A page goes back to the
pool with the last image that holds it. With `--no-host-cache-sharing` every image is a whole copy,
so a conversation whose sequence other requests take between its turns keeps its first tokens' KV
once a turn.

Two images share a page only where one sequence wrote it, or loaded it from the other image:
conversations that only start with the same tokens keep their own copies, and after an edited or
regenerated turn the images share the pages before it. The prefix cache file holds a shared page
once and shares it again when it is read back; the disk tier's and the slots' files hold whole
images. Images written with and without sharing do not load into each other. A resumed prompt
continues from the same bytes either way.

Two chats that took turns on one sequence, with a 12 GiB budget on an RTX 3090 (DeepSeek-V4.1
without its Engram table): the images' host memory after five turns of each chat, and the prefix
cache file after 18 requests, the later ones also on a branch of one chat.

| Model | Tokens a chat | Images, off | Images, on | File, off | File, on |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ1_S, `int8` KV | 17.7K | 5.16 GiB | 2.54 GiB | 12.36 GB | 4.48 GB |
| Flint UD-Q4_K_XL, host experts | 10.8K | 3.87 GiB | 1.62 GiB | 11.23 GB | 3.33 GB |
| Gemma 4 26B-A4B | 17.4K | 8.17 GiB | 6.12 GiB | 12.46 GB | 11.43 GB |
| Inkling 2 Mini UD-IQ4_XS | 11.5K | 9.42 GiB | 6.73 GiB | 12.37 GB | 12.59 GB |
| DeepSeek-V4.1-Flash Coder IQ2_XXS, host experts | 10.8K | 0.25 GiB | 0.24 GiB | 0.49 GB | 0.37 GB |

By the 18th request Gemma 4 and Inkling 2 had dropped images for the budget without sharing and
none with it. They gain less because their sliding-window rings are not shared, and DeepSeek-V4.1
because its images are a few pages long. Answers and cached tokens were the same with and without
sharing in every request, also after a restart through the file. The 18 requests took 19.4 s
without it and 15.7 s with it on Qwen4-35B-A3B, 12.2 and 11.9 s on Gemma 4, 18.1 and 17.8 s on
Inkling 2, 100.0 and 100.1 s on DeepSeek-V4.1 (one run each), and 13.1 and 12.7 to 12.8 s on Flint
(two runs).

Restoring a state block by block takes longer, and saving one that shares its pages far less. Two
Qwen4-35B-A3B UD-IQ1_S chats of 119K and 228K tokens that took turns on one sequence of an RTX 3090
(`int8` KV, a 40 GiB budget, one run each way), in each chat's four later turns:

| | 119K tokens, whole copies | 119K, shared | 228K, whole copies | 228K, shared |
|---|---:|---:|---:|---:|
| Restore | 60-61 ms | 69-70 ms | 113-114 ms | 130-131 ms |
| Save | 62 ms | 2.8-3.6 ms | 115-116 ms | 3.2-3.6 ms |
| Time to first token | 1.36-1.58 s | 0.22 s | 0.42-0.93 s | 0.29-0.30 s |

A chat's first image is a whole copy either way: at 226,560 tokens it took 115 ms as it was and
144 ms in blocks. Without sharing the time to first token includes pinning host pages for the whole
copies.

A prompt resumed from an image read back from the disk tier, the prefix cache file or a slot file
gets the same greedy tokens and log probabilities as one resumed from the image the live server
kept (Inkling 2, four questions after a restart, each way).

## Execution behavior

The server owns one resident Engine with a startup-fixed capacity of `1..64` active generation
requests (`1..8` with a block drafter). At each decode boundary, every decode-ready request is
compacted into one batch and processed by one model traversal and, when graphs are enabled and the
batch has at most eight requests, one exact-batch CUDA Graph replay; a batch of more launches its
kernels directly. Rounds of drafts verify at most eight requests. With MTP, a batch of more decodes
without drafts; a Qwen3.5-core model runs the MTP layer over each request's sampled token, so MTP's
KV keeps pace and the next round of eight or fewer drafts again.
A request joins that batch only after its staged prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row. A staged prefill holds
admission back until it finishes, unless every staged prefill has only a last chunk left that can
share a pass (below). With `--concurrent-prefill` waiting requests are still admitted to free lanes
while others prefill, so a new request's admission and prefill overlap the prefill and decode of
the others. Whenever admission is open, every waiting request a free lane can take is admitted at
once. Each prefill unit advances one chunk of the staged lane with the shortest remaining prompt,
so a short or prefix-cached request is not held behind a long prompt for its whole prefill; a lane
passed over eight times runs next, so a long prompt is not starved. On a Qwen3.5-core model, when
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

Gemma 4, Flint, Inkling 2 and DeepSeek-V4.1 share prompt passes too. The prompt step of the
request with the shortest remaining prompt takes the next steps of other text prompts that are
prefilling, shortest remaining first, while they fit `--prefill-chunk` tokens together; a step that
does not end its prompt may take the room that is left, 64 tokens at least. Every layer's products,
norms, routers and experts take the rows of all the prompts in one call, so the weights are read
(and missing host or disk experts are copied) once a pass instead of once a prompt, and the first
tokens of a burst of short prompts come after one pass instead of one pass and its decode rounds
each. Each prompt keeps its own keys, values, windows, recurrent states and Engram history. A row's
arithmetic follows the width of its pass, as in a decode step of several requests, so a prompt in a
shared pass and the same prompt alone may round differently. A prompt runs alone when it has media
or branches, when the model drafts with a DSpine drafter (on Inkling 2 also a DFlash2 drafter), for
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
capacity returns HTTP 429 with code `server_overloaded`. Token-count requests (Anthropic
`count_tokens`, Responses `input_tokens`) run the same preparation without generating; a separate
capacity of the same size bounds how many run at once, and beyond it they are rejected as
overloaded, as generation requests are. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
There is no admission ETA or unbounded overflow queue. Because there is no preemption, a queued
request waits out the generations ahead of it, so the deadline has to be scaled to the longest
response the deployment allows rather than to a connection timeout: at C1 on an RTX 3090 a single
6,500-token response occupies the engine for about 106 seconds. The 600,000 ms default admits a
queued caller behind roughly ten such responses; lower it only to fail fast on purpose.

Without `--concurrent-prefill` one request owns the staged prefill at a time (or several whose last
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

On Qwen4Exp models, which use a separate scheduler, a packed prefill span of up to eight chunks can
put the first token of a short request that arrives beside a long prompt behind several of the long
prompt's chunks. `--peer-prefill-span-chunks N` (default `0`, off; at most `8`) caps one prefill step
and a packed span's budget at N chunks while at least two requests prefill and one has at most N
chunks of prompt left, so the short request runs after a capped span instead of the rest of a full
one. A lone prompt keeps full spans. The option changes scheduling only and leaves output unchanged;
other families do not consult it.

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
defined in [Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md).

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
use [structured output](#structured-output).

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
