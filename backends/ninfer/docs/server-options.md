# Server command reference

Set startup limits, storage, sampling and network options.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Server options

Each entry gives the accepted syntax and the default when you omit the flag.

### Network and identity

#### `--host`

`--host H` · **Default** `127.0.0.1`

Listen address.

#### `--port`

`--port N` · **Default** `8080`

Listen port.

#### `--stats-port`

`--stats-port N` · **Default** off

Also serve `GET /health`, `/stats`, `/v1/load` and `/metrics` on port `N` of the same address, with one worker of their own, so a dashboard or watchdog is never queued behind the connections the request pool serves; the readiness and API-key rules are the main listener's.

#### `--api-key`

`--api-key KEY` · **Default** unset

Required bearer or `x-api-key` value.

#### `--admin-token`

`--admin-token KEY` · **Default** unset

The admin credential; register the admin routes, of which `POST /shutdown`, the HTTP form of the Ctrl+Break graceful stop, is the first; the request carries `KEY` as a bearer or `x-api-key` (with `--api-key` set, that key as the other header) (see [Stop the server](https://iamwavecut.github.io/ninfer-all/docs/serving.html#stop-the-server)).

#### `--model-id`

`--model-id ID` · **Default** artifact `identity.model_id`

Override the public OpenAI model alias.

### Context length and KV allocation

#### `--max-context`

`--max-context N` · **Default** `8192`

Logical context ceiling of each sequence.

#### `--rope-yarn`

**Default** off

Past the model's native window, YaRN at factor `--max-context` / native instead of plain RoPE, for every family: the Qwen3.5 text and MTP layers, Qwen3.8-Flash-Next's sparse attention with its indexer and MTP block, Gemma 4's full-attention blocks (its sliding-window blocks never leave their window); Flint and Muse Glimmer, whose full-attention blocks carry no rotation, Inkling 2 and Mistral 5 Nano, whose attention carries none, and DeepSeek-V4.1, whose compressed blocks carry the release's own YaRN, refuse it. Qwen documents the extension for its models; for Gemma 4 it is the same mathematics without a published or measured quality ([Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#running)). The `server_start` record's `engine.rope` names the rotation the Engine resolved.

#### `--rope-yarn-factor`

`--rope-yarn-factor F` · **Default** `1` (as `--rope-yarn` decides, or the factor of a model released with YaRN)

YaRN at a fixed factor in `[1,4]` for every position whatever `--max-context` is, as Qwen documents one factor per deployment; it grows neither the default context nor the KV pool, and long-context extrapolation is not a quality guarantee. A model whose own configuration scales its rotation ([Agnes-3.1-Pro](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#agnes-31-pro), factor 4) carries that factor in its artifact and runs with it unless this option names another one above `1`.

#### `--rope-scaling-factor`

`--rope-scaling-factor F` · **Default** `1` (off)

Instead of YaRN, linear position interpolation for the Qwen3.5 text and MTP layers: a position past `--rope-scaling-original-context` rotates at original + (position - original) / F, so positions up to it keep their exact angles; `[1,32]`, excludes `--rope-yarn` and `--rope-yarn-factor`, and raises neither the four-times-native window cap nor the KV pool. The DFlash adapter keeps its plain RoPE; Qwen3.8-Flash-Next and Gemma 4 refuse it and take YaRN only, Flint, Inkling 2 and Muse Glimmer refuse both.

#### `--rope-scaling-original-context`

`--rope-scaling-original-context N` · **Default** the native window

The interpolation threshold.

#### `--kv-capacity`

`--kv-capacity N|auto` · **Default** `auto`; `--max-context` with the checkpoint catalog up to `--max-concurrency 8`

Explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `auto` with the hybrid prefix cache and `--max-context` with the checkpoint catalog up to 8 requests; past 8 the catalog's pool is `auto` too, since one window of 2048 tokens holds 32 pages of 64 tokens and every request needs one.

#### `--kv-headroom-mib`

`--kv-headroom-mib N` · **Default** `1024`

Device memory in MiB that `--kv-capacity auto` leaves free after sizing the KV pool; requires `auto`. `--vram-headroom-mib` is accepted as an alias.

#### `--kv-host-mib`

`--kv-host-mib N|auto` · **Default** `0` (off)

Qwen3.5 family on one device under Linux: continue the KV pool into N MiB of pinned host memory that the GPU reads in place, exact but slower for the part of a context there ([KV host tier](https://iamwavecut.github.io/ninfer-all/docs/memory.html#kv-host-tier)); `auto` sizes it for every request to reach `--max-context`.

### Concurrency and prefill

#### `--max-concurrency`

`--max-concurrency N|auto` · **Default** `1`

Maximum admitted requests, `1..64`; `auto` admits as many as fit once the weights are loaded, each with its recurrent state and one `--max-context` KV window (with an explicit `--kv-capacity`, as many as its pages hold whole windows), and logs the count with each request's state and KV. With `--spec mtp` up to 64: a round of more than 8 requests (32 on Qwen3.8-Flash-Next's family with device experts) decodes without drafts (a Qwen3.5-core model runs MTP over each request's new token, so it keeps pace) and drafting resumes once no more remain; with a block drafter (`dmtp`, `dflash`, `dflash2`, `dspark`, `dspine`), at most 8 (`auto` stops there); Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2, Muse Glimmer and Qwen3.8-Flash-Next refuse `auto`. One lane is the fastest for a single client ([Execution behavior](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior)).

#### `--max-pending-requests`

`--max-pending-requests N` · **Default** `max(16, --max-concurrency)`

Additional requests allowed to wait for admission; `0` refuses a request past `--max-concurrency` at once ([no waiting requests](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#no-waiting-requests)).

#### `--pending-timeout-ms`

`--pending-timeout-ms N` · **Default** `600000`

Maximum preparation-plus-admission wait.

#### `--recover-invariant-failures`

**Default** off

A broken internal invariant in the Engine worker fails the active and materializing requests and leaves the waiting ones queued, as recovery from out of memory does, instead of failing the Engine; eight consecutive recoveries without a completed unit still fail it.

#### `--prefill-chunk`

`--prefill-chunk N` · **Default** `1024`; `4096` for native MoE experts in host memory or files; up to `4096` for one sequence of Qwen4 or Qwen3.8-Flash-Next with every expert and the KV on one GPU and room for it ([prompt steps](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#prompt-steps-of-one-sequence)); `2048` for Qwen3.8-Flash-Next with `--tensor-parallel` when every device has room ([prompt pieces](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-qwen38-flash-next)); `2048` for DeepSeek-V4.1, which takes at most `4096` and a narrower chunk where the card lacks room ([its prompt chunks](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans)); `8192` for Mistral 5 Nano with device experts and `2048` with host or disk experts, each at most the context and halved down to `256` where the card lacks room ([Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution))

Text-prefill chunk; with an `int8` or `rk*` KV cache a Qwen3.5-core model runs the nearby multiple of 128 that best fills the GPU's prompt-attention waves, up to 256 tokens more (see [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)).

#### `--prefill-tail`

`--prefill-tail exact|full|N` · **Default** `exact`

DeepSeek-V4.1: the prompt rows that blocks 21 to 39, which keep no compressed cache, run: `exact` runs those the kept state and the last token's logits depend on, from the prompt chunk at or below them, so the output is `full`'s; `full` runs every row; `N` (at least 128) runs the last `N` rows before each kept state, a lossy mode: the output changes ([the prefill tail](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-prefill-tail)).

#### `--decode-rounds-per-prefill`

`--decode-rounds-per-prefill N` · **Default** `0` (`--prefill-chunk` / 64)

Decode rounds that run before each prefill chunk while other requests generate, so a long prompt does not leave them one token per chunk; proportionally fewer, at least one, before a shorter prefill unit, so a short prompt gets in after one round; `1` alternates strictly, a larger value keeps streams responsive and makes the prompt finish later. Qwen3.8-Flash-Next counts a speculative round as the tokens its requests fed on average.

#### `--prefill-stall-budget-ms`

`--prefill-stall-budget-ms N|round` · **Default** `round` past `--max-concurrency 8`, else `0` (off)

While other requests generate, cut each prefill step to the largest multiple of 128 tokens, at least 512, that the prefill cost model predicts to take at most N ms; the model's costs are scaled by the ratio of observed to predicted step times. Every token of the other streams then waits about N ms instead of a whole chunk, and the new prompt prefills slower; a lone prompt keeps the whole chunk. `round` takes the decode rounds' measured time as the budget and cuts down to 256 tokens, so a stream waits for one decode round and one step of at least 256 prompt tokens ([measured](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior)). Qwen3.5-family models only.

#### `--peer-prefill-span-chunks`

`--peer-prefill-span-chunks N` · **Default** `0` (off), maximum `8`

Limit Qwen4Exp prefill spans while a short prompt waits. See [execution behavior](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior).

#### `--fast-prefill-kernel`

**Default** the device profile for the `int8`/`rk*` and `nvfp4` caches; the standard kernel for `fp8`

Prefill an `int8` or `rk*` KV cache with the fast prompt-attention kernel (FP16 PV accumulation per 64-key tile), an `fp8` cache with its in-register dequant kernel, and, on Blackwell, an `nvfp4` cache past 2048 visible keys with its fast kernel (QK on block-scaled FP4 Tensor Cores); a small perplexity cost (see [perplexity](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html)). Without the flag the [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)'s `attn_prompt_fast` decides for the `int8`/`rk*` and `nvfp4` caches, and the built-in profiles turn the kernel on where it measured faster; the `fp8` cache never takes the fast kernel from the profile, because that key was measured on the INT8-family kernel only and the fast kernel changes the output, so a default `--kv-dtype fp8` run keeps the standard kernel and the flag (or `NINFER_PROMPT_FAST=1` for diagnosis) is the only route to it.

### Diagnostics

#### `--log-stats-interval-ms`

`--log-stats-interval-ms N` · **Default** `5000`

Aggregate throughput report interval; `0` disables it.

#### `--log-colours`

`--log-colours on|off` · **Default** levels coloured on a console

`on` colours the console log's levels and gives every statistic of the operational lines a stable colour; `off` keeps the log plain; a redirected stderr is always plain.

#### `--log-stats-panel`

`--log-stats-panel on|off|graph` · **Default** off

Pin the session statistics panel beneath the console log on an interactive terminal. `graph` adds live prefill and decode throughput bars and sparklines above the table, drawn with terminal block characters and updated every `--log-stats-interval-ms`.

#### `--log-level`

`--log-level trace|debug|info|warning|error|critical|off` · **Default** `info`

Pretty stderr verbosity.

#### `--memory-plan`

`--memory-plan` · **Default** off

Print the memory that the other options take on these devices, then exit. The server does not read the weights and does not open its port ([memory plan](https://iamwavecut.github.io/ninfer-all/docs/memory.html#memory-plan)).

### Devices and parallelism

#### `--device`

`--device N` · **Default** `0`

CUDA device index.

#### `--devices`

`--devices A,B,...` · **Default** none

One pipeline stage per listed CUDA device (2 to 8; the cards may differ where the build runs on each; see [pipeline stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html)); on the Qwen3.5 family MTP, DFlash, DFlash2 and resident or CPU Vision run across the stages (the Vision tower stays on the first device; `--vision-residency overlay` is refused). Prompts longer than one `--prefill-chunk` [overlap the stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html#overlapped-prompt-chunks); decode runs them in sequence. Overrides `--device`.

#### `--copies`

`--copies "A;B,C;..."` · **Default** none

One copy of the model per device list (2 to 8 lists), served under one name; each request goes to the copy that holds its prefix or has the most room ([copies of one model](https://iamwavecut.github.io/ninfer-all/docs/routing.html#copies-of-one-model)).

#### `--stage-layers`

`--stage-layers A,B,...` · **Default** memory-balanced

Layers per stage, in `--devices` order; omitted means a split chosen from each device's free memory.

#### `--tensor-parallel`

**Default** off

The `--devices` share every layer instead of dividing the layers: GDN heads, KV heads with their query heads and cache, and dense FFN rows or MoE experts per device, the head, the shared expert and MTP on the first; Qwen3.5-core models in every weight format, MoE experts on the devices ([tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism)); Qwen3.8-Flash-Next by GDN key heads, sparse-attention KV heads and GGUF expert banks on the devices ([its tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-qwen38-flash-next)); Gemma 4, Flint, Inkling 2 and Mistral 5 Nano divide only their routed experts on the devices, DeepSeek-V4.1-Flash and Mistral 5 Nano their host or disk experts ([expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)). Muse Glimmer splits attention heads, their KV and MLP rows across GPUs ([Muse tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-muse-glimmer)).

#### `--tensor-split`

`--tensor-split A,B,...` · **Default** by each card's measured copy bandwidth (cards of one model take the mean of theirs), capped by its free memory beside the Engine's reservation

With `--tensor-parallel`, the relative size of each device's share, one positive number per `--devices` entry (DeepSeek-V4.1-Flash also takes `0` for the first device, which then holds no routed experts); shares end on whole stored blocks, so the split is the nearest one the weights allow; on a Qwen MoE divided by whole experts the first device's share includes the shared expert it runs, so it takes fewer routed experts.

#### `--tensor-attention`

`--tensor-attention heads|positions` · **Default** `heads`

With `--tensor-parallel` on a Qwen3.5-core model, how attention divides: `heads` gives each device a range of KV heads with their query heads and cache planes, the devices past the KV heads holding none; `positions` gives every device every head of the cache pages `p % devices == device`, and the devices merge their partial outputs ([attention by positions](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#attention-by-positions)).

#### `--expert-placement`

`--expert-placement contiguous|hot` · **Default** `contiguous`

With `--tensor-parallel` over Gemma 4, Flint, Inkling 2 or Mistral 5 Nano device experts, which routed experts each device holds: `contiguous` a run of consecutive experts per device, the same for every layer; `hot` each layer's most routed experts on the first device, the next most routed on the next, by the `--expert-profile` counts, embedded v4 counts or the family's built-in profile. Each device holds as many experts either way (`--tensor-split`), and the results do not change. For Gemma 4, Flint and Inkling 2, `hot` decodes faster where the split gives the first device a small share and slower at an even split ([measurements](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)); Mistral 5 Nano decoded slower with `hot` at both an even split and `1,4` ([measurements](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism)).

#### `--tensor-parallel-transport`

`--tensor-parallel-transport auto|host|peer-read|peer-write` · **Default** `auto`

With `--tensor-parallel` on a Qwen3.5-core model or Qwen3.8-Flash-Next, how the devices exchange their partial sums: through pinned host memory (`host`, any cards), by reading or by writing each other's memory (`peer-read`, `peer-write`, which need peer access between every pair of devices), or `auto`: each exchange size takes whichever route was fastest when the engine timed them on these devices at startup, which the startup log lists ([choosing a route](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism)).

#### `--tensor-parallel-prompt-partials`

`--tensor-parallel-prompt-partials fp32|bf16|int8` · **Default** `fp32`

With `--tensor-parallel` on a Qwen3.5-core model or Qwen3.8-Flash-Next, how a prompt chunk's partial sums cross between the GPUs: as computed (`fp32`), rounded to BF16 (`bf16`, half their bytes) or to 8-bit blocks of 32 values with a scale (`int8`, 9/32 of their bytes). Rounding speeds up prefill where host transfers bound it, but rounds each device's partial, so prompt outputs and perplexity differ slightly ([rounded prompt partials](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism)); decode and verification keep FP32.

#### `--invariant-attention`

**Default** off

Qwen3.5-core models: every text attention call of 1 to 16 columns per sequence (64 for one sequence verifying a lookup window longer than 15) reduces its keys in fixed segments of the context, so a column's attention output is the same bytes at any decode width, verification window and batch ([invariant attention](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#invariant-attention)); MTP attention keeps its tuned splits.

### Expert placement and execution

#### `--experts-per-token`

`--experts-per-token N` · **Default** model setting

[Experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing). Force 1 to 16 routed experts per token.

#### `--expert-token-alpha`

**Default** off

With `--experts-per-token` on Qwen3.5/3.6 MoE, Qwen4 MoE or Flash-Next, use the trained expert count to normalize router weights.

#### `--expert-residency`

`--expert-residency device|host|disk` · **Default** `device`

Routed MoE experts on GPU, in pinned host memory, or in artifact files: [native Qwen](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#routed-expert-residency), [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency), [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#expert-residency), [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#expert-residency), [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#expert-residency), [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#serving-and-placements), [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#run), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#running), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#run) and [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#run). Native Qwen, Gemma 4, Flint, Inkling 2, Hy4-Flash, DeepSeek-V4.1 and Mistral 5 Nano bring misses into whole-layer device banks.

#### `--embedding-residency`

`--embedding-residency auto|device|host` · **Default** `auto`

Qwen3.5 family, Mistral 5 Nano, and with `host` Qwen3.8-Flash-Next's family on one device or pipeline stages and Muse Glimmer: the input token embedding in the GPU's weight arena, or in pinned host memory mapped into the GPU, which the gather reads in place over the bus each step. The table's VRAM goes to the KV cache (Qwen3.8-27B: 388 MiB for an IQ2_S table, 1.26 GiB for Q8; Mistral 5 Nano: 1.5 GiB; Muse Glimmer: 722 MiB, or 2.5 GiB for the BF16 table of its GGUF artifact); output is unchanged. `host` excludes `--embedding-q4/q6` and is refused for an artifact whose embedding is tied to the output head and for the other families. `auto` selects `host` beside Mistral 5 Nano's host or disk experts and for Muse Glimmer's BF16 table where the host has room for it (not under Windows' WDDM). For the Qwen3.5 family it selects `host` where the freed VRAM goes to a pool that takes all free memory (`--kv-capacity auto` with the hybrid prefix cache, both defaults, or the device cache of host or disk experts: Qwen3.6-35B-A3B NVFP4 with host experts on an RTX 5070 Ti decoded 0.3–1.2% and prefilled 0.9–3.5% faster with the same answers), no drafting reads the table or more than eight requests may run (`--spec none` without `--lookup-ngram`, the default, or `--max-concurrency` above 8: a draft step gathers its token's row over the bus on the round's critical path, and MTP with 3 drafts decoded 0.15–0.39% slower; rounds of more than eight requests run without drafts, and Qwen3.8-27B with MTP 3 at `--max-concurrency 64 --max-context 2048` on an RTX 5090 held 106,368 tokens of KV against 57,728 with the table on the device, at 210.8, 883.9 and 1,369.7 tok/s for 1, 8 and 64 requests against 200.1, 877.9 and 1,374.2), the table is untied and not transcoded, no Vision overlay borrows it, the driver is a Linux one (not Windows or WSL2, where WDDM charges pinned memory to the GPU's shared segment) and the host keeps 4 GiB available beside it and every routed expert that is off the GPU; `device` otherwise, and always for Flash-Next's family, Muse Glimmer's packed tables and the other families. The startup log names a host table.

#### `--expert-cache-mib`

`--expert-cache-mib N|auto` · **Default** `auto` (what is free after startup)

With host or disk experts, device memory for the most used experts; native Qwen, Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Mistral 5 Nano allow `0` and then keep only their layer banks, and Flash-Next disk mode needs a cache. For Flash-Next, Qwen4-35B-A3B and Edge0 GGUF experts, `N` caps the sum of all device cache slots, including borrowed memory. The cache may use less. Disk slots must hold the widest layer call. With automatic KV, native Qwen gives the cache priority over KV beyond one request's context. With GGUF host or disk experts, Flash-Next and Qwen4-35B-A3B also keep experts in [context memory that no conversation has reached](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#experts-in-unused-context-memory).

#### `--expert-host-mib`

`--expert-host-mib N` · **Default** as many as fit

Pin at most `N` MiB of host experts. The remaining experts stay in [locked host memory](#--expert-locked-mib)
or in the artifact files. The [expert profile](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit)
determines the order when available. Otherwise the engine uses artifact order.

On Windows and WSL2 the automatic allowance is the smallest remaining shared memory budget
divided by the number of physical GPUs in use, less 4 GiB for later allocations. An explicit
`N` overrides this allowance. Available RAM and the first failed registration still limit the block.
Requires `--expert-residency host`.

#### `--expert-locked-mib`

`--expert-locked-mib N` · **Default** what the available memory holds

Host experts the pinned block does not hold: keep at most `N` MiB of them, in the pinned block's order, in ordinary host memory that the engine locks where the host allows (`mlock`, `VirtualLock`); a miss on one is copied from there into the staging buffers and the CPU share computes it in place, instead of reading the artifact's files, with the same results. By default the block takes what the available memory past the pinned block holds less 4 GiB; `0` reads them all from the files. The startup line names the locked amount ([host experts that do not all fit](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit)). Needs `--expert-residency host`.

#### `--expert-misses`

`--expert-misses staged|mapped` · **Default** `staged`

Qwen3.8-Flash-Next only, GGUF host experts: copy each missing expert to the device while the cached experts run, into a cache slot when the [expert tier](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) admits it (`staged`), or let the expert kernels read the missing ones across the bus (`mapped`).

#### `--expert-dma-share`

`--expert-dma-share F|auto` · **Default** `auto`

Host or disk experts: the GPU's share of a call's cache misses, `0..1`; the CPU computes the rest (GGUF and Qwen3.5/3.6 MoE experts: the GPU's results bit for bit); `auto` splits each such call by the copy and CPU times measured on earlier calls and copies every miss of Flash-Next native experts. Flash-Next host experts' calls of 9 to 64 tokens give the CPU only missing experts with at most eight pairs, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 decode and verification calls of 9 to 64 tokens only when their experts take the vector kernels ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)); wider Flash-Next calls, other Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 calls of more than eight tokens, and Qwen3.5/3.6 prompt calls at or past the codec's prefill frontier and calls of more than 64 tokens always use the GPU ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share)); DeepSeek-V4.1's `auto` copies every miss of disk experts ([its CPU share](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-cpu-share)).

For partially pinned Qwen4-35B-A3B GGUF, an explicit `1` with automatic cache size selects [shared stream slots](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit) for single-request decode where the cache would hold less than half of the experts. Long prompts run more slowly there.

#### `--iq1m-experts`

`--iq1m-experts matrix|vector` · **Default** `matrix`

DeepSeek-V4.1 and Qwen3.8-Flash-Next: IQ1_M routed experts of calls past eight tokens on the integer matrix kernel once a call routes more than 16 rows to each expert on average for their gate and up products and 6 for their down products (the vector kernel below), or always on the vector kernel in groups of eight columns; the two round the sums differently, so outputs differ slightly ([IQ1_M experts](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#iq1_m-experts-in-prompt-chunks)).

#### `--expert-tail-skip`

`--expert-tail-skip N` · **Default** off

Qwen3.8-Flash-Next only, GGUF host experts with staged misses: a decode or verification call leaves out each routed expert its device cache lacks when every token of the call ranks it past place `N` (`1..9`, below the active expert count) of its selected experts; the other experts keep their router weights, so results change.

#### `--expert-route-bias`

`--expert-route-bias B` · **Default** `0` (off)

Host or disk experts: `0..1` added to the routing score of each expert the GPU holds when a decode or verification call chooses a layer's experts, so more of them are cache hits; the chosen experts keep the weights of their unbiased scores. Lossy: which experts a call takes, and so its output, depend on what the cache holds; prompts route as trained. Not with `--tensor-parallel` or Flash-Next native host experts ([route bias](https://iamwavecut.github.io/ninfer-all/docs/options.html#route-bias-toward-held-experts)).

#### `--expert-prefill-buffers`

`--expert-prefill-buffers 1|2` · **Default** `2` with the automatic expert cache, else `1`

Qwen3.8-Flash-Next only, GGUF host experts: device buffers a long prompt's uncached experts are copied into; `2` copies the next layer's while the current layer's experts run, when half the free memory holds both. Within the cache limit the buffers can hold expert cache slots between prompts ([the expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)).

#### `--expert-cpu-threads`

`--expert-cpu-threads N` · **Default** one per physical core of the process's affinity mask, under a container's CPU quota as many cores as the quota's share of the mask's CPUs covers, and one usable CPU in eight stays free. A 16-core/32-thread desktop gives 16 threads, a 30-CPU quota on such cores 15, a 24-core processor without hyper-threading 21

Host or disk experts with a CPU share: `1..256` CPU threads including the caller. On Windows the pool uses at most one thread per physical core in the allowed affinity mask of the calling group, even with an explicit count.

#### `--expert-cache-adaptive`

**Default** off

Qwen3.8-Flash-Next only: replace cold cached experts between calls; changes the CPU/GPU arithmetic partition.

#### `--expert-profile`

`--expert-profile PATH` · **Default** embedded v4 counts, then the family profile if available

Host or disk experts: fill the expert cache from counts recorded for the same artifact and bank geometry; with `--expert-placement hot`, the counts that rank each layer's experts.

#### `--expert-profile-out`

`--expert-profile-out PATH` · **Default** none

Host or disk experts: record expert counts for this artifact after requests.

#### `--expert-map`

`--expert-map FILE` · **Default** none

Host or disk experts: count every expert's routes in `FILE` while serving, for a viewer in another process ([expert map](https://iamwavecut.github.io/ninfer-all/docs/expert-map.html)).

#### `--expert-mirror`

`--expert-mirror DIR` · **Default** none

Disk experts: `DIR` on a second drive holds copies of the artifact's files under the same names; reads alternate between the two drives by 1 MiB stripe of the file offset, and results do not change ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).

#### `--expert-direct`

`--expert-direct auto|on|off` · **Default** `auto`

Disk experts on Linux: the NVMe drive writes the experts straight into device memory through NInfer's kernel modules (`kernel/ninfer-direct`); `auto` uses that when the modules are loaded and a self-test read passes, `on` fails startup otherwise; results do not change. Not yet run on hardware ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).

### N-gram tables

#### `--ngram-table`

`--ngram-table PATH` · **Default** the model's own table

Supply a separate n-gram or Engram table. Use the table for the model and release. See [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html), [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table) and [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#serving-and-placements).

#### `--ngram-residency`

`--ngram-residency disk|ram|ram-hot` · **Default** `disk`

Qwen3.8-Flash-Next: where the n-gram rows come from: the table's file, 16 rows per token, which Linux hosts with the memory to spare read into the page cache after the start; all of the table in RAM; or the rows a hot-row profile ranks first in RAM and the rest from the file (see [the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)); DeepSeek-V4.1 reads its Engram rows the same three ways (24 per token in each of its two Engram blocks; [the Engram table](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table)).

#### `--ngram-io`

`--ngram-io buffered|direct|mmap` · **Default** `buffered`

Qwen3.8-Flash-Next: how rows are read from the file: through the OS page cache, past it, or out of a mapping.

#### `--ngram-io-depth`

`--ngram-io-depth N` · **Default** `64`

Qwen3.8-Flash-Next: row reads in flight, `1..1024`.

#### `--ngram-dedupe`

`--ngram-dedupe on|off` · **Default** `on`

Qwen3.8-Flash-Next and DeepSeek-V4.1, rows read from the file: a pass that addresses one row several times (a repeated n-gram) reads it once and copies it to the others; the rows are the same either way.

#### `--ngram-read-ahead`

`--ngram-read-ahead on|off` · **Default** `on`

DeepSeek-V4.1, rows read from the file: while a prompt step computes, read the Engram rows of the sequence's next prompt step into a second pinned buffer ([the Engram table](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table)); the rows are the same either way.

#### `--ngram-hot-profile`

`--ngram-hot-profile PATH` · **Default** selected table's embedded profile

`ram-hot`: override the selected table's embedded profile with a `ninfer-ngram-profile` file.

#### `--ngram-ram-mib`

`--ngram-ram-mib N` · **Default** `0` for disk; `4096` for ram-hot

`disk`: budget for cached rows and their index (`0` disables); `ram-hot`: budget for the profile's resident rows and index.

#### `--ngram-lock`

**Default** off

`ram`, `ram-hot`: lock the resident rows in physical memory (`mlock`, `VirtualLock`).

#### `--no-ngram-table`

**Default** off

Qwen3.8-Flash-Next: run without the n-gram table, a non-standard experimental mode (the Q2_0 release's WikiText-2 perplexity rises from 2.66 to 5.01).

### Calibration

#### `--device-profile`

`--device-profile auto|off|calibrate` · **Default** `auto`

The per-GPU [route profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html): `auto` uses the stored or built-in one and calibrates a device that has none, `off` keeps the compiled routes, `calibrate` measures anew.

#### `--device-profile-path`

`--device-profile-path FILE` · **Default** the user cache

Profile file instead of the user cache.

#### `--context-cost-presets`

`--context-cost-presets FILE` · **Default** generic + compiled defaults

Optional runtime context-cost preset registry.

### Media limits

#### `--max-request-mib`

`--max-request-mib N` · **Default** `384`

Body-size limit before JSON parsing.

#### `--media-cache-mib`

`--media-cache-mib N` · **Default** `1024`

LRU-retained prepared BF16 media payloads; `0` disables retention.

#### `--media-urls`

`--media-urls SIZE` · **Default** `0`

Fetch the HTTP(S) image and video URLs of requests, each up to SIZE (`512K`, `20M`, at most `256M`; [Media URLs](https://iamwavecut.github.io/ninfer-all/docs/media.html#media-urls)); `0` refuses them.

#### `--media-live-mib`

`--media-live-mib N` · **Default** `2048`

All live prepared BF16 media payloads, and so those of one request; holds at least one item of 16,384 merged tokens.

#### `--media-preprocess-threads`

`--media-preprocess-threads N` · **Default** `0`

Bounded media preprocessing workers; `0` selects at most 16 from host concurrency.

### Request logs and response storage

#### `--request-log-jsonl`

`--request-log-jsonl FILE` · **Default** disabled

Append full-precision server/request records.

#### `--request-log-max-mib`

`--request-log-max-mib N` · **Default** `0` (one unbounded file)

Rotate the request log once it reaches N MiB: the file is renamed to `FILE.1`, older copies move up to `FILE.<keep>` and the oldest is dropped, and the new file starts with the `server_start` record; requires `--request-log-jsonl`.

#### `--request-log-keep`

`--request-log-keep N` · **Default** `4`

Rotated request logs kept; `0` keeps none.

#### `--response-store-max-records`

`--response-store-max-records N` · **Default** `1024`

Maximum locally retained Responses objects.

#### `--response-store-max-mib`

`--response-store-max-mib N` · **Default** `256`

Total local Response envelope/Item/context budget.

### KV formats and residency

#### `--kv-dtype`

`--kv-dtype bf16|fp16|int8|fp8|rk8v4|rk4v4|rk4v4-e8|rk2v4-e8|nvfp4|k8v4|bf16p|sk4v4|sk4v2|sk2v2|mxfp8` · **Default** `bf16`; `mxfp8` for Inkling 2; `fp8` for Mistral 5 Nano

KV-cache storage. `fp16` is [native FP16 for Flash-Next and Edge0](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#native-fp16-kv), with FP32 K/V production and one FP16 rounding; other families retain their existing profiles. `rk8v4` is opt-in RotorQuant, `rk4v4` opt-in Lloyd-Max 4-bit keys, `rk4v4-e8` opt-in E8-lattice INT4 keys and `rk2v4-e8` opt-in E8 root-code keys; those nine are accepted on every build target; `bf16p` is opt-in BF16 packed losslessly into 23% fewer bytes, for Qwen3.5 and Qwen3.8-Flash-Next from sm_75, without `--tensor-attention positions` (see [Context and memory](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory)); for Qwen3.8-Flash-Next it is the storage of the sparse-attention layers' KV; Flint stores its 14 full-attention blocks and Muse Glimmer its 13 full-attention layers in `int8`, `rk8v4`, `rk4v4`, `fp8`, `nvfp4`, `k8v4`, `mxfp8`, `rk4v4-e8` or `rk2v4-e8` (the rk4v4 and E8 keys Hadamard-rotated), or keep F16 (`bf16`, `fp16`), their sliding rings F16 in each, and refuse `bf16p` ([Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#kv-cache), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#kv-cache)); Inkling 2 stores its full-attention visits in `mxfp8` (its default), `int8`, `rk8v4`, `rk4v4`, `fp8`, `nvfp4`, `k8v4`, `rk4v4-e8` or `rk2v4-e8`, all unrotated, or keeps F16 (`bf16`, `fp16`), its windowed rings F16 in each, and refuses `bf16p` ([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#kv-cache)). Mistral 5 Nano keeps its target layers' keys, values and index keys in E4M3 rows (`fp8`, its default; `int8`, `mxfp8` and `bf16p` select them too) or BF16 rows (`bf16`, `fp16`), or codes the keys and values in `k8v4`, `nvfp4`, `rk8v4`, `rk4v4`, `rk4v4-e8` or `rk2v4-e8` with the index keys exact ([Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution)). `sk4v4`, `sk4v2` and `sk2v2` are opt-in [sealed pages](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv): four or two bits a key and a value, trellis-coded a 64-token page at a time, for every family but Gemma 4, DeepSeek-V4.1 and Hy4-Flash, on every build target (Mistral 5 Nano: its keys and values, the index keys exact).

#### `--qsa-indexer-dtype`

`--qsa-indexer-dtype fp32|bf16|int8|fp8_e4m3` · **Default** `fp32`

Qwen4 and Flash-Next store the [pooled index keys](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys)
on the GPU. Smaller formats save memory but can change which blocks the model reads.

#### `--kv-resident`

`--kv-resident N|all|auto` · **Default** `auto`: all with tensor parallelism, otherwise 32,768 with host or disk experts; with device experts all, or on one GPU, where every position's KV would leave less than 320 MiB beside the sequences' snapshots once the rest is allocated, as many as leave that room beside a layer's staging copy and the prompt span, at least 32,768 (16,384 for a drafter when the indexer needs over half the free memory or the streamed prompt budget exceeds it)

Qwen4 and Flash-Next: positions of each sparse-attention layer's KV a sequence keeps in device memory; past them the layers' KV streams from pinned host memory (see [streamed KV](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv)). With tensor parallelism, explicit streaming supports [Qwen4-35B-A3B on two GPUs](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#streamed-kv-with-tensor-parallelism) with INT8 KV, one sequence, device experts and ordinary decode or MTP. A [sealed](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) KV stays on the device whole: `auto` keeps every position there and a number is refused.

#### `--kv-page-budget`

`--kv-page-budget N` · **Default** `0` (separate caches)

[Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool) in MiB for the context-sized KV of every sequence: Gemma 4, Flint, Mistral 5 Nano, Muse Glimmer, DeepSeek-V4.1, Hy4-Flash and Inkling 2 map their caches' pages from it as requests grow, and Flash-Next and Qwen4 size their shared context store with it. One whole sequence of `--max-context` positions must fit; Flash-Next and Qwen4 also need two or more sequences, and over several GPUs count the pages of all of them together. Requests wait for pages in the admission queue, and idle prefixes give theirs back. Qwen3.5-family models size their paged KV with [`--kv-capacity`](#--kv-capacity) instead.

### Loop adapters

#### `--loop-kv`

`--loop-kv per-pass|last-full|last-all` · **Default** `per-pass`

Inkling 2: the keys and values of its looped core's three passes. `per-pass` keeps every pass's own; `last-full` keeps only the last pass's for the core's two full-attention layers, which the earlier passes read for the positions before a call, half the KV that grows with the context in every `--kv-dtype`; `last-all` also shares the core's windowed rings, transformers' `last_loop`. Both raise the perplexity (+0.85% and +2.23% on WikiText, more for decoded tokens), depend on how the tokens are split into calls, so DSpark changes the reply, and other families refuse them (see [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#shared-loop-kv)).

#### `--loop-adapter`

`--loop-adapter PATH|OWNER/REPO[:FILE]` · **Default** unset: the artifact's own `loop`, if any

A [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running) overlay attached to a Qwen3.5-core dense, Qwen3.8-Flash-Next, Qwen4-35B-A3B or DeepSeek-V4.1 artifact of its geometry: its `loop`, and its `mtp` when it has one, replace the artifact's own.

#### `--loop-passes`

`--loop-passes N` · **Default** the adapter's: 3 for Looped Qwen3.8-27B and [Looped Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b), 2 for [Looped Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#looped-qwen38-flash-next) and [Looped DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41)

A model with a [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running): passes over its core layers, 1 to the adapter's 8; 1 runs the base model.

#### `--loop-cd-mode`

`--loop-cd-mode hidden|logits|adaptive` · **Default** `hidden`

LoopCD's form: `hidden` extrapolates the last pass's state before the coda; `logits` (Inkling 2) runs the coda and head a second time from the reference pass's core output and extrapolates the logits from those, `adaptive` with the weight scaled by one less the top-2 probability margin ([LoopCD-Logits](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-logits)); a loop adapter refuses `logits` and `adaptive` ([why](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#loopcd-logits)).

#### `--loop-cd-omega`

`--loop-cd-omega X|auto` · **Default** `auto`: the adapter's with three or more passes (0.15 for Looped Qwen3.8-27B, 0 for Looped Qwen3.8-Flash-Next and Looped Qwen4-35B-A3B), a DeepSeek-V4.1 adapter's from two (0 for `r5a-000300`, 0.3 for `r5a-000250`), else 0; Inkling 2 off

LoopCD weight (`adaptive`: its largest), 0 off; a [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running) runs a request with thinking off without it; Inkling 2 ([LoopCD-Hidden](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-hidden), [LoopCD-Logits](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-logits)) applies it to every request, and `logits` and `adaptive` need it.

#### `--loop-cd-ref`

`--loop-cd-ref prev|first` · **Default** the adapter's (`prev`; `first` for Looped Qwen4-35B-A3B); Inkling 2 `first`

LoopCD's reference: the pass before the last or the first.

### Speculative decoding

#### `--spec`

`--spec none|mtp|dmtp|dflash|dflash2|dspark|dspine` · **Default** for Flash-Next artifacts with host experts `dflash2` with 4 drafts (with `--draft-min-p 0.7`) on one device when they carry the DFlash2 drafter (not Qwen4-35B-A3B's), else (over pipeline stages too) `mtp` with 3 drafts (with `--draft-min-p 0.5`) when they carry the MTP block, a round of several requests with a CPU share verifying at most 64 tokens ([MTP with several requests](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-with-several-requests)); for [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#drafting) artifacts also with device experts and `--max-concurrency 1`; `mtp` with 6 drafts (with `--draft-min-p 0.9`) for [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#running) artifacts with host experts and, at `--max-concurrency` 1 to 32 on one device, with device experts, plain steps for the counts of requests whose plain steps decode faster ([Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)), also where they carry the DFlash2 drafter; beside Qwen4-35B-A3B's MTP at `--max-concurrency 1` on one device, with device or host experts, a [context lookup](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#context-lookup) of 8 tokens (`--lookup-ngram 8`); `mtp` for Gemma 4 artifacts with their assistant, with 3 drafts with host or disk experts and, on 26B-A4B with device weights at `--max-concurrency 1` on one device, with 6 drafts (with `--draft-min-p 0.9`) beside a [context lookup](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#speculative-decoding-with-the-assistant) of 8 tokens; `dspark` with 3 drafts adapting (`--adaptive-mtp`, with `--draft-min-p 0.5`) for Inkling 2 artifacts with their drafter at `--max-concurrency 1`; `mtp` with 2 drafts for [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation) at `--max-concurrency 1` with device experts, with host experts on Volta and newer cards (up to `--max-concurrency 2`) and with disk experts on those with at least 30 GiB of memory, both with `--draft-min-p 0.5` (0.8 on Turing), beside a context lookup of 8 tokens (`--lookup-ngram 8`); `dflash2` for [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting) artifacts with their drafter up to `--max-concurrency 2` (7 drafts at `--max-concurrency 1` on a single Volta or newer GPU, with a GGUF's text blocks 1 to 15 adapting (`--adaptive-mtp`) on Ampere and newer and 3 on older cards, 4 otherwise), at `--max-concurrency 1` beside a context lookup of 8 tokens (`--lookup-ngram 8`), which drafts alone for Muse Glimmer artifacts without one; a context lookup of 8 tokens (`--lookup-ngram 8`) for Flint at `--max-concurrency 1`; for Qwen3.5-core artifacts at `--max-concurrency 1` on one Volta or newer card, [`dflash2` with 5 drafts](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#drafter-choice) for the dense Qwen3.8-27B on Ampere and newer cards (7 drafts on Volta, except for a GGUF's blocks) when its artifact carries the DFlash2 drafter and the official vocabulary, else `mtp` with 3 drafts when it carries the MTP block (Qwen3.6-35B-A3B too), with the copy proposals `--spec` gives them; [`dspark`](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter) for DeepSeek-V4.1 artifacts with their drafter at `--max-concurrency 1` on Volta and newer cards, with device experts or with host experts that the CPU shares (with `--draft-confidence 0.7`), unless `--lookup-ngram` is set; otherwise off. A drafter chosen this way that leaves the requests' state, KV and workspace too little device memory gives way: the engine warns and loads again without drafts

[DMTP](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dmtp-drafting) requires Qwen4-35B-A3B with MTP and a companion file. Qwen3.8-Flash-Next takes `mtp` from an artifact converted with its MTP block (see [MTP speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-speculative-decoding)) and `dflash2` from one carrying its DFlash2 drafter (see [DFlash2 speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#dflash2-speculative-decoding)), Gemma 4 from one converted with its assistant, and the 31B `dflash` or `dspark` from one converted with that drafter (see [DFlash and DSpark drafters](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#dflash-and-dspark-drafters-for-the-31b)); DeepSeek-V4.1 takes `dspark` from an artifact converted with its DSpark drafter (see [the DSpark drafter](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter)), as Inkling 2 does (see [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs)), which also takes `dflash2` from an artifact converted with incoai's DFlash2 drafter (see [DFlash2 on Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html#inkling-2)); Muse Glimmer takes `dflash2` from an artifact converted with Meta's DFlash2 assistant (see [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting)); every family but Muse Glimmer takes `dspine` with `--draft-model` (see [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html)); Flint has no drafter of its own and takes `--lookup-ngram` without `--spec`.

#### `--draft-model`

`--draft-model PATH` · **Default** unset

DMTP or DSpine drafter artifact trained for the model.

#### `--draft-tokens`

`--draft-tokens N` · **Default** unset (DSpark: its block, 5 or 7; Inkling 2's DFlash2: 7; Muse Glimmer with explicit `--spec dflash2`: 15); refused without `--spec`

DMTP takes 2 to 7 drafts including the first MTP token (default 7). `1..15` for MTP, DFlash and DFlash2; `1..7` for the DFlash2 drafters of Qwen3.8-Flash-Next and Inkling 2 (their block of 8), Gemma 4's assistant and its DFlash and DSpark drafters; DSpark up to its block, `1..5` on DeepSeek-V4.1 and `1..7` on Inkling 2 and Gemma 4; for DSpine up to its block less one and at most 15, or 7 on Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2; `1..3` for Mistral 5 Nano's MTP block.

#### `--no-draft-probes`

**Default** probes on. For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fixed-draft-rounds)
with one slot and explicit `--spec dflash2`, disable timing-based switches to plain decoding.
Use a fixed draft limit. The probability floor and output limits still apply.
This can slow down requests that accept few drafts or have expensive grammar masks.

#### `--draft-tree`

`--draft-tree N` · **Default** off. Range 1 to 31 proposed nodes.

For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#proposal-trees)
with explicit `--spec dflash2`, verify alternate continuations. Use one slot, one GPU,
unsealed F16 KV and a fixed draft limit. This disables timed probes and excludes
probability floors. Context lookup takes priority. Greedy requests without penalties,
grammar, banned words or logprobs use the tree when there is no copy. Other requests
use the chain.

#### `--draft-min-joint-p`

`--draft-min-joint-p P` · **Default** off. Range 0 to 1. Zero disables the cutoff.

For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#cumulative-confidence)
with one slot and explicit `--spec dflash2`, verify through the first token whose
cumulative confidence is at or below P. Mutually exclusive with `--draft-min-p`
and `--adaptive-mtp`. Changing the verification width can change the output.

#### `--draft-min-p`

`--draft-min-p P` · **Default** `0` (off) with `--spec`; `0.5` when the engine chooses Flash-Next MTP or Inkling 2's DSpark, `0.9` when it chooses Qwen4-35B-A3B's MTP or the Gemma 4 26B-A4B's with device experts, `0.7` when it chooses Flash-Next's DFlash2 and `0.5` when it chooses Mistral 5 Nano's MTP beside host or disk experts, `0.8` on Turing (no `--spec`), unless set

Gemma 4 MTP, Mistral 5 Nano MTP, Flash-Next MTP and DFlash2, Inkling 2's DSpark and DFlash2, Muse Glimmer's DFlash2, the Gemma 4 31B's DSpark, and DSpine on every family but the Qwen3.5 core, Hy4-Flash and Mistral 5 Nano: verify a round's drafts through the first at or below this probability (MTP: the proposed token’s absolute probability; DFlash2 and DSpine: the drafter's confidence; Inkling 2's DSpark: the drafter's probability of its draft; the Gemma 4 31B's DSpark: the drafter's confidence; Inkling 2's DFlash2: the selector's confidence, as Flash-Next's); see [MTP](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-speculative-decoding), [DFlash2](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#dflash2-speculative-decoding) and [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html#verification-by-family).

#### `--draft-experts`

`--draft-experts N` · **Default** `64` with the STQ drafter and host or disk experts, otherwise all

DSpark only: each drafter block keeps its `N` most routed experts on the GPU and routes among them, the rest in pinned memory; `0` keeps all ([details](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-drafters-experts)).

#### `--draft-confidence`

`--draft-confidence C` · **Default** `0.5`

DSpark only: verify a round's drafts up to the first its confidence head scores below `C` (`0..1`); `0` verifies every draft.

#### `--lm-head-draft`

**Default** used when the artifact stores it

Require the optimized proposal head.

#### `--full-draft-head`

**Default** off

Draft through the full output head even when the artifact stores a proposal head.

#### `--adaptive-mtp`

**Default** off

MTP, and DFlash/DFlash2/DSpark/DSpine on Qwen3.8-Flash-Next and Gemma 4: each round verifies 3..`--draft-tokens` drafts (Qwen3.8-Flash-Next and Gemma 4: 1..`--draft-tokens` for a lone request, drafting only those, and up to three in a round of several on Flash-Next), the width favored by the drafts' measured survival and the measured round cost; DFlash, DFlash2 and DSpine on Qwen3.5-core models: each round without a copy drafts and verifies `--draft-tokens` or half of them, chosen the same way; Inkling 2's DSpark and DFlash2: a lone request's round drafts 1..`--draft-tokens`, and the request decodes plainly while its measured rounds commit tokens slower; Mistral 5 Nano's MTP: each round drafts 1..`--draft-tokens` (at most 3), chosen the same way; see [Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp).

#### `--mtp-attention-window`

`--mtp-attention-window auto|N` · **Default** `auto` (Qwen3.5-core models: 4096 from position 32768)

MTP only: the draft head attends to the first 64 keys and the newest `N` before its query; verification keeps full attention; `0` reads the whole history; see [MTP attention window](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#mtp-attention-window).

### Copy proposals

#### `--lookup-ngram`

`--lookup-ngram N` · **Default** `0` (off); without `--spec` `8` for Flint at `--max-concurrency 1`, and on one device beside the automatic MTP of Qwen4-35B-A3B (with device experts up to `--max-concurrency 32`, with host experts at `1`) and of Gemma 4 26B-A4B with device experts at `--max-concurrency 1`, and beside Mistral 5 Nano's automatic MTP and Muse Glimmer's automatic DFlash2 at `--max-concurrency 1` (alone for a Muse Glimmer artifact without its drafter)

Context-lookup drafting alongside `--spec` (Qwen3.8-Flash-Next: `--spec mtp` or `dflash2`; Flint, which has no drafter, Inkling 2, DeepSeek-V4.1, Mistral 5 Nano and Muse Glimmer without it): the last `N` tokens are matched against the sequence so far and what followed is proposed (up to `--lookup-draft-tokens`), from the occurrence the sequence was already copying while it still matches, for 64 tokens past an edit from the nearest occurrence of its last four tokens within 64 positions of that copy (`N` above 4), else from the newest; exact, since verification rejects a wrong guess.

#### `--lookup-draft-tokens`

`--lookup-draft-tokens N` · **Default** `7`; `31` on Qwen3.8-Flash-Next's family on one device with device-resident GGUF experts; `3` on Inkling 2, DeepSeek-V4.1 and Hy4-Flash

The drafts a context lookup proposes a round, apart from the drafter's `--draft-tokens`: `1..63` on Qwen3.8-Flash-Next's family (above 31 only for full copies from the prompt after a fully accepted round of at least 31, more than 15 only on one device with device-resident GGUF experts, whose verification of up to 64 columns keeps the text of decoding without drafts; several requests share those columns), `1..7` on Gemma 4, Inkling 2, Flint, DeepSeek-V4.1, Hy4-Flash and Mistral 5 Nano; `1..127` on Muse Glimmer (up to 63 with sealed KV). Above 15, a single Muse request can also extend a full DFlash2 proposal with a matching continuation from the context. The combined proposal stays within the lookup limit. Needs `--lookup-ngram`; Qwen3.5-core models refuse it (their lookup stays within the drafter's round, and `--ngram-draft-tokens` copies past it).

#### `--ngram-draft-tokens`

`--ngram-draft-tokens N` · **Default** `15` with MTP, DFlash or DFlash2, otherwise `0`

Copy drafting alongside `--spec`: up to `N` tokens (1..63; above 15 only at `--max-concurrency 1`; with DFlash, DFlash2 or DSpine at least `--draft-tokens`) copied from earlier prompt, tool-result or output text that the last `--ngram-min-match` tokens match, verified by the target; `0` disables it; see [Ngram copy proposals](https://iamwavecut.github.io/ninfer-all/docs/ngram.html).

#### `--ngram-min-match`

`--ngram-min-match N` · **Default** `12`

Shortest match a copy is drawn from, `4..64`.

#### `--ngram-archive-mib`

`--ngram-archive-mib N` · **Default** `0` (off)

RAM archive that keeps finished requests' copy sources for later requests naming the same `X-NInfer-Draft-Session`.

#### `--ngram-session-mib`

`--ngram-session-mib N` · **Default** `128`

Per-session share of that archive, 1 MiB up to the archive size.

#### `--ngram-native-sessions`

**Default** off

With the archive, also recognize the session identities Kilo, Codex and Claude send.

### Projection and state precision

#### `--fast-prefill`

**Default** off

Run the lossy prompt routes a family offers beyond its defaults; decode is unchanged. Qwen3.5-core models take `--prefill-cublas`: Qwen3.8-27B on an RTX 3090 reached the first token of a 68,622-token prompt in 45.1 s instead of 56.2 s and of a 4,235-token one in 1.85 s instead of 2.58 s, for +0.156% perplexity. Mistral 5 Nano and Flash multiply a prompt's text-layer matrices on the integer kernels, the weights rounded to Q8_0 once a layer and the inputs to Q8_1, except on Volta and Turing cards, which keep their FP16 tensor cores, and A100-class cards, which keep their BF16 ones: the integer kernels were not faster there (a 64,000-token prompt on an A100 PCIe took 14.6 s with them instead of 11.5 s). A prompt's routed experts run as E4M3 products as well on cards with E4M3 tensor cores (the RTX 40 series and Blackwell) and as int8 products on the RTX 30 series and A100-class cards. With RAM experts a 64,000-token prompt reached the first token in 4.7 s instead of 5.8 s on an RTX 5090, in 7.2 s instead of 8.8 s on an RTX 4090 and in 14.6 s instead of 17.8 s on an RTX 3090, and with disk experts in 119 s instead of 146 s on a Tesla P40, as fast as without it at 4,096 tokens; perplexity rose by 0.083% on the RTX 5090 and fell by 0.036% on the RTX 3090, and the expert cache gives up 0.19 GiB to the workspace (see [quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#fast-prefill)). Muse Glimmer on Ada cards (`sm_89`) runs a prompt's NVFP4 blocks on the int8 tensor cores, as `--nvfp4-w4a8-int` runs every pass: an RTX 4090 reached the first token of a 64,000-token prompt in 22.7 s instead of 28.9 s and of a 4,097-token one in 1.3 s instead of 1.7 s, for +0.017% perplexity. Other cards keep its default routes, which were faster on an RTX 3090 (49.6 s against 52.7 s) and, as W4A4, on Blackwell ([details](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fast-prefill)). Other families keep their routes; the GGUF families' prompts already round their inputs to Q8_1.

#### `--prefill-cublas`

**Default** off

Hand wide prefill GEMMs to cuBLAS: a large prefill speedup for a small perplexity cost, and it wants a larger `--prefill-chunk` to pay (see [quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html)).

#### `--nvfp4-w4a8-int`

**Default** off: BF16 activations (W4A16) before Blackwell, W4A4 on it

Run NVFP4 weights on the int8 tensor cores (W4A8), prefill and decode alike: activations are quantised to int8 with one scale per token and 32 columns, the stored E2M1 codes widen to int8 exactly, and their E4M3 group scales apply in FP32. About 1.2-1.4% relative error from the activation quantisation; on an RTX 50-series card it replaces the W4A4 routes, and GGUF NVFP4 routed experts (Inkling 2, Edge0's NVFP4 builds) take their int8 activations as on other cards; the NVFP4 device experts of a Qwen4-35B-A3B [NVFP4 conversion](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint) leave the BF16 tensor cores of their decode calls for the integer kernels. The device profile's `nvfp4_int8/*` keys choose the wide kernel.

#### `--int4-w4a8`

**Default** off: BF16 activations (W4A16)

Multiply packed INT4 weights (Muse Glimmer's [INT4 release](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4)) by INT8 activations, one scale a token, in the text model's blocks and head at every width. Meta trained the release with these activations. On an RTX 4090 a 64,000-token document reads in 18.1 s instead of 35.1, for +0.36% perplexity (see [quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html)). The drafter's own matrices keep BF16 activations. Under `--tensor-parallel` each rank scales its own part of a split input. Other weights ignore the option; Muse Glimmer says so at startup.

#### `--nvfp4-w4a16`

**Default** off

On an RTX 50-series card, run NVFP4 weights on the dequantising BF16-activation routes (W4A16) instead of W4A4, more precise and slower; GGUF NVFP4 routed experts, which have no A16 matrix route, keep int8 activations as on other cards. Other cards run them so by default, so there it changes nothing. Wins over `--nvfp4-w4a8-int`.

#### `--no-prefill-cublas-projections`

**Default** projections on

With `--prefill-cublas`, keep the attention and GDN input projections off that route.

#### `--no-prefill-a8`

**Default** integer routes

Prefill every projection on the A16 routes instead of the integer-activation ones.

#### `--mlp-a8-decode`

**Default** off

Integer-activation MLP gate_up at decode and verify widths.

#### `--ada-fp8`

**Default** off

Enable FP8 activations on Ada for eligible Qwen3.5 and Qwen4Exp projections and Qwen4-35B-A3B experts. The build must include `89`, as both native release variants do. Qwen3.5 requires Ada or Blackwell on every rank. Qwen4Exp uses A16 on older ranks. Blackwell keeps its native routes with either setting. See [measurements](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-4090-fp8-a8-2026-11.html) and [quality](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#ada-fp8-activations-sm_89).

#### `--fp8-fuse-rmsnorm`

**Default** off

Fuse attention and MLP input normalization with FP8 A8 quantization on eligible projections.

#### `--fp8-fuse-gated-norm`

**Default** off

Fuse the GDN output norm with FP8 A8 quantization on eligible projections.

#### `--lm-head-q4`

`--lm-head-q4`, `--lm-head-q6` · **Default** off

Store the output head as Q4 or Q6 while loading (Q4 costs +0.69% perplexity, Q6 +0.01%).

#### `--embedding-q4`

`--embedding-q4`, `--embedding-q6` · **Default** off

Store the token embedding as Q4 or Q6 while loading.

#### `--mtp-experts-q4`

**Default** off

Qwen3.6-35B-A3B: store the MTP layer's routed experts in the text layers' formats.

#### `--gdn-state-fp16`

**Default** FP32

Keep the GDN recurrent state of the Qwen3.5 core, Qwen3.8-Flash-Next and Qwen4 in FP16, which halves it in each sequence, snapshot and Host StateImage ([quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#fp16-gdn-state)).

### Token budgets

#### `--default-max-tokens`

`--default-max-tokens N` · **Default** largest budget that keeps every lane admissible

Output limit when omitted by a request; see [default output limit](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#default-output-limit).

#### `--default-thinking-budget`

`--default-thinking-budget N` · **Default** unset

Positive thinking cap inherited by thinking-enabled requests.

#### `--thinking-answer-reserve`

`--thinking-answer-reserve N` · **Default** `512`

Output tokens a thinking request keeps for its answer, with a thinking budget or without ([answer reserve](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)); `0` keeps none.

### Web interface

#### `--no-webui`

**Default** served when built in

Stop serving a WebUI built in with `NINFER_WEBUI_DIR`.

#### `--webui-mcp-proxy`

**Default** off

Relay the WebUI's MCP traffic at `/cors-proxy` (http and https targets).

#### `--ui-config-file`

`--ui-config-file PATH` · **Default** none

A JSON object of WebUI settings, reported as `/props` `ui_settings` ([WebUI](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#webui)).

### Output constraints and reasoning

#### `--structured-output`

**Default** off

Enforce response formats (JSON, JSON Schema, regex, choice, GBNF) and strict tool arguments (see [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)).

#### `--strict-tools`

`--strict-tools off|unset|all` · **Default** off

Treat tools as strict that do not ask for it: `unset` those whose definition has no `strict`, `all` also those with `strict: false`, which some clients send on every tool; needs `--structured-output` (see [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)).

#### `--banned-script`

`--banned-script NAME` · **Default** none

A Unicode script whose letters the reply to a request without `banned_scripts` never contains, repeatable; needs `--structured-output` (see [Banned scripts](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-scripts)).

#### `--unconstrained-response-format`

**Default** off

Without `--structured-output`, generate a constrained request or strict tools unconstrained instead of refusing them.

#### `--no-structured-output-instruction`

**Default** instruction added

Keep a constrained request's messages as sent, without the format instruction; the grammar alone enforces the format (see [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)).

#### `--prompt-logprobs`

**Default** off

Score the prompt of a `/v1/completions` request sent with `echo` and `logprobs`: each prompt token's log probability and top alternatives (see [Completion](https://iamwavecut.github.io/ninfer-all/docs/completion.html)). Reserves one 256-column logits tile; requests without prompt scoring run as without the option.

#### `--decision-max-cot-share`

`--decision-max-cot-share F|off` · **Default** uncapped

Limit the share of [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#read-configuration-and-responses) that may start a reasoning pass. Set `F` from 0 to 1. All clients and models on this server share the limit. Use `off` to remove it.

#### `--decision-cot-window`

`--decision-cot-window N` · **Default** `1000`

Count the last `N` questions, including the current question. Set `N` to 0 to count all questions since server startup. A finite window uses one byte per recent question plus queue overhead. The cumulative limit needs only counters.

#### `--assistant-prefill`

**Default** off

Continue a Chat Completions request's trailing assistant message in place, as `/v1/messages` does.

#### `--lenient-assistant-history`

**Default** off

Accept assistant text or reasoning after a `function_call` in the same Responses input turn. The template renders the text and reasoning before the calls. By default this order fails with `invalid_assistant_history`.

This option also accepts Responses reasoning Items with only a summary or `encrypted_content`. The server retains the metadata in the input Items. Only raw `reasoning_text` enters the prompt. Malformed content still fails validation.

#### `--lenient-image-detail`

**Default** off

Read an OpenAI image `detail` other than `auto`, `low` or `high` as `auto` instead of failing with `image_detail_not_supported`, for clients that send values NInfer does not know (see [image detail](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#image-detail)).

#### `--thinking-budget-message`

`--thinking-budget-message TEXT` · **Default** built-in

Message a thinking-enabled request receives at its thinking budget instead of the built-in notice; the canonical `</think>` close is appended when missing.

#### `--reasoning-loop`

`--reasoning-loop off|stop|conclude` · **Default** `off`

Reasoning-loop guard for thinking-enabled requests: end the reply or close the thinking when it keeps repeating itself (details under [OpenAI Chat Completions](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)).

#### `--default-reasoning-effort`

`--default-reasoning-effort E` · **Default** unset

Set the default effort to `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`.
[Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html) without
a request-level reasoning mode or budget takes precedence and starts with final content.

### Vision

#### `--vision`

**Default** off

Enable media input and load Vision GPU allocations.

#### `--vision-residency`

`--vision-residency auto|resident|overlay|cpu` · **Default** `auto`

`auto` is `overlay` with the routed experts off the GPU, the tower's memory then holding more of them (a Qwen3.5-core model's tower stays), or where the tower leaves the requests' context too little device memory, and `resident` otherwise ([Vision residency](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#vision-residency)). `overlay` keeps the Vision tower in pinned host memory and encodes each image inside a window borrowed from the evict-ranked text weight tail, so `--vision` no longer reserves device memory and `--kv-capacity auto` resolves the no-vision capacity; requires `--vision` and CUDA virtual memory management; Gemma 4 keeps its tower's blocks pinned and streams them through a two-block device window instead. `--vision-offload on|off` is accepted as an alias for `overlay|resident`. `cpu` decodes the tower to host FP32 and encodes on CPU threads with no device Vision memory (see [Vision residency](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#vision-residency)); it caps `--vision-max-merged` at 256 unless given. Qwen3.8-Flash-Next and Qwen4 keep it resident or, with `overlay`, in pinned memory, each item's blocks streaming through a window that starts the first device's workspace, sized at startup for `--vision-max-merged`, and refuse `cpu` ([Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#sequences-kv-and-the-context-cache)); DeepSeek-V4.1, Inkling 2, Mistral 5 Nano and Muse Glimmer keep it resident or, with `overlay`, stream its blocks from pinned memory through a two-block device window, and refuse `cpu` ([Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#images-and-video)).

#### `--vision-cpu`

**Default** off

`--vision` with `--vision-residency cpu`.

#### `--vision-max-merged`

`--vision-max-merged N` · **Default** 16384

Merged-token budget of one media item, `[64, 16384]`; larger images and video frame pairs are downscaled at preprocessing instead of being rejected, and the overlay window is sized for it. Gemma 4 (at least 70): the most soft tokens an image or video frame takes, rounded down to its budgets 70, 140, 280, 560, 1120; an image takes 280 (70 at `detail: low`, this bound at `detail: high`), a video frame 70. Mistral 5 Nano: the most cells an image takes, at most 3025 and the context.

#### `--vision-embedding-cache`

**Default** on with `--vision`

Keep the tower's output for images and videos in the [media cache](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache) and reuse it in later requests; `--no-vision-embedding-cache` encodes them again.

#### `--vision-adaptive-video`

**Default** off

Opt-in native adaptive video geometry for Qwen4/Flash-Next; bounded by the Vision window, context and live media bytes.

### Graphs and device clocks

#### `--no-cuda-graph`

**Default** graphs on, including Flash-Next host and disk experts under WDDM. See `--cuda-graph` for exceptions.

Disable CUDA Graph decode; Gemma 4, Flint, DeepSeek-V4.1, Inkling 2, Mistral 5 Nano and Muse Glimmer then keep 256 MiB free for kernel loading instead of their 320 MiB graph reserve.

#### `--cuda-graph`

**Default** see `--no-cuda-graph`

CUDA Graph decode also where it is off by default: Qwen3.5 MoE, Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Mistral 5 Nano with host or disk experts on Windows and under WSL2, where such graphs hung ([Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)).

#### `--gpu-clock-floor`

`--gpu-clock-floor MHZ` · **Default** off

Hold the graphics clock of the model's GPUs at MHZ or more while requests run and for 2 s after the last one (NVML locked clocks; an idle card then returns to the driver's clocks and idle power), so the stages of a layer pipeline do not wait at idle clocks (four RTX 3060 under Windows idled at 210 MHz between stages; two RTX 4090 under Linux kept their boost clocks without it, and decode stayed within 0.6 %). Giving the clocks back resets the cards' locked clocks, including a lock set before the start; a killed process leaves them locked until `nvidia-smi -rgc`. Needs administrator rights on Windows and root on Linux (a container usually lacks them); without them the start reports it and keeps the driver's clocks.

#### `--cuda-graph-allowance-mib`

`--cuda-graph-allowance-mib N` · **Default** computed

Total CUDA Graph driver-state allowance in MiB, subtracted from the KV sizing budget.

#### `--wddm-evictable-budget`

**Default** off

Windows builds: budget the KV cache against dedicated memory less the weights and a 512 MiB desktop floor, committing the device arenas at startup; another process taking memory can then slow generation.

### Prefix caching

#### `--no-prefix-reuse`

**Default** prefix reuse on

Disable compatible-prefix caching.

#### `--use-alt-prefix-caching`

**Default** default

The hybrid prefix cache ([spec](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html)), the default: content-addressed 64-token KV blocks shared across requests plus sparse state snapshots. It configures itself: `--kv-capacity` defaults to `auto` (free VRAM becomes Device block cache) and `--host-cache-mib` sizes the one pinned Host pool that blocks and snapshots share. Without this flag or `--use-original-prefix-caching`, an option only the checkpoint catalog serves selects the catalog instead: its capacities (`--device-state-slots`, `--host-state-slots`, `--host-kv-mib`, `--max-private-continuations`, `--max-shared-prefixes`, `--max-long-anchors-per-continuation`), its anchors and policies (`--auto-long-anchors`, `--long-anchor-spacing`, `--branch-anchors`, `--no-endpoint-anchors`, `--progress-anchor-tokens`, `--auto-prefix-grid`, `--derive-session-keys`, `--context-cache-policy`, `--release-diverged-checkpoints`, `--thorough-admission-search`, `--recency-eviction`, `--value-aware-demote`), the disk tier, slot files, several `--devices`, `--no-prefix-reuse` or a `--graft`. Named, the flag keeps the hybrid cache over several `--devices` (pipeline stages or `--tensor-parallel`) and rejects the other options instead. Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and Qwen3.8-Flash-Next keep their own context caches, which the catalog options configure; they refuse this flag, the hybrid options below other than `--prefix-cache-file`, and `--graft` at startup. Requests that share a new prefix with one still prefilling wait for its snapshot instead of prefilling the prefix again, which uses concurrent prefill (on by default) to admit them meanwhile. On an RTX 3090 with Qwen3.8-27B (`rk4v4`, 131K context) the agentic replay of `bench/agentic_ab` (seed 42, half scale) ran with an average time to first token of 55.6 s instead of 97.9 s on the catalog, served 84 % of prompt tokens from the cache instead of 46 %, and finished in 43.6 instead of 60.2 minutes; its one history-edit turn took 389 s instead of 183 s, and decode ran 1.4 % slower.

#### `--use-original-prefix-caching`

**Default** off

Select the checkpoint catalog in place of the hybrid prefix cache. Rejected together with `--use-alt-prefix-caching` and with the hybrid options below.

#### `--device-snapshot-slots`

`--device-snapshot-slots N` · **Default** `min(max-concurrency, 8) + 2`, fewer where the KV capacity needs their memory

Hybrid: Device state snapshot slots (`1..64`). Left at its default, the count drops, to one at the least, when the `--kv-capacity` asked for (or under `auto` one `--max-context` window beside the headroom) would not fit beside it, and startup logs `device snapshot slots 3 -> 1 to fit the requested KV capacity`; a given count is kept, and a capacity that does not fit beside it fails naming this option and the size of one slot.

#### `--cache-taps-per-request`

`--cache-taps-per-request N` · **Default** `8`; `2` without a Host tier

Hybrid: new prefill state snapshots per request (`0..64`).

#### `--cache-tap-ladder`

`--cache-tap-ladder N` · **Default** `max(4096, 2 * prefill-chunk)`

Hybrid: history-snapshot ladder base G; flexible taps at `prompt − G·2^k`.

#### `--cache-tap-min-gap`

`--cache-tap-min-gap N` · **Default** `max(1024, prefill-chunk)`

Hybrid: minimum tokens between ladder snapshots.

#### `--prefix-cache-file`

`--prefix-cache-file PATH` · **Default** off: nothing is saved or restored

Hybrid: at startup, restore the Host tier from `PATH` if the file exists; when the server stops ([Stop the server](https://iamwavecut.github.io/ninfer-all/docs/serving.html#stop-the-server)), save it there once running and queued requests are cancelled (every Host-backed snapshot and the block path it resumes through). A save cut short is abandoned and the previous file kept: one more Ctrl+C during the stop also deletes the unfinished `PATH.tmp`, while Windows ending a closed console's process about 5 s after the close leaves it until the next save, so stop large caches with Ctrl+C. `PATH` may be relative (resolved against the launch directory) or absolute, e.g. `--prefix-cache-file "e:\NInfer-Deploy-V3\file.cache"`. Its directory must exist, and the flag needs a Host tier (not `--host-cache-mib 0`). A file written for another artifact, KV format, speculative backend, RoPE scaling or `ninfer-serve` binary is ignored and replaced at shutdown. The startup log reports what was restored. Saving writes up to `--host-cache-mib` of data. Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and Qwen3.8-Flash-Next save and restore the images of their [context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families) instead, also beside the checkpoint catalog's options (`--host-kv-mib`, `--disk-kv-path`, `--slot-save-path`); the other families refuse it beside them at startup.

### Host cache and state slots

#### `--device-state-slots`

`--device-state-slots N` · **Default** `min(max-concurrency, 8)`

Extra Device checkpoint StateImages beyond the active-lane guarantee.

#### `--host-state-slots`

`--host-state-slots N` · **Default** `8`

Pinned Host StateImage capacity.

#### `--host-kv-mib`

`--host-kv-mib N` · **Default** `8192`

Shared pinned Host Main/Backend KV byte capacity in MiB.

#### `--host-cache-mib`

`--host-cache-mib N|auto` · **Default** hybrid `8192`; otherwise unset (component flags used)

Single pinned Host RAM ceiling for the whole retention tier in MiB. Hybrid mode: the slab pool KV blocks and state snapshots share, split at run time by eviction value; `0` keeps the cache on the Device only, and a nonzero budget below one snapshot is rejected. Default cache: the engine derives the Host StateImage slot count from the checkpoint inventory the capture path creates, spends the remaining state headroom on more long anchors per continuation when `--auto-long-anchors` is on, and gives Host KV the remainder. `auto` sizes it once the weights are loaded (and, for Qwen3.8-Flash-Next, its experts pinned) from the host memory still available, the smaller of the system's available memory, what the process's memory cgroup allows and, on Windows and WSL2, what every GPU's shared memory segment can still lock, less `--host-cache-reserve-mib` and, with Vision, the media caches, and never above `--host-cache-max-mib` or `--host-cache-percent` of the machine's memory; for a machine that serves this one process, since pinned pages cannot be reclaimed. Replaces `--host-state-slots` and `--host-kv-mib`, which are rejected alongside it. Qwen3.8-Flash-Next and Gemma 4 keep their sequences' state images within this budget (or `--host-kv-mib`).

#### `--host-cache-reserve-mib`

`--host-cache-reserve-mib N` · **Default** `3072`

With `--host-cache-mib auto`: host memory left free for what grows after startup (request buffers, the response store, graph instantiation).

#### `--host-cache-max-mib`

`--host-cache-max-mib N` · **Default** none

With `--host-cache-mib auto`: the largest budget it may choose, for a host whose memory other processes share.

#### `--host-cache-percent`

`--host-cache-percent N` · **Default** none

With `--host-cache-mib auto`: the largest budget as a percentage (1..100) of the machine's memory (physical, or the lower cgroup limit).

#### `--stable-prefill`

**Default** off

Qwen4 and Flash-Next text generation: compute each prompt chunk independently and reuse only complete chunks ([stable prefill](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#stable-prefill)). This can increase time to first token.

#### `--host-cache-sharing`

**Default** on for those families

Every family but Qwen3.5's core: later host images of a conversation share the pages of the prefix an earlier one saved ([Shared pages](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#shared-pages)); a Qwen3.5-core model refuses it, since its cache shares KV blocks already; `--no-host-cache-sharing` keeps whole copies everywhere.

### Continuations and anchors

#### `--max-private-continuations`

`--max-private-continuations N` · **Default** `2 * max-concurrency`

Private continuation descriptor capacity.

#### `--max-shared-prefixes`

`--max-shared-prefixes N` · **Default** `max(max-concurrency, 7)`

Engine-wide shared stable-prefix descriptor capacity.

#### `--max-long-anchors-per-continuation`

`--max-long-anchors-per-continuation N` · **Default** `2`, `4` with `--auto-long-anchors`

Private long-anchor limit per continuation; with `--auto-long-anchors`, `--host-cache-mib` raises it within the state inventory it funds and never lowers it.

#### `--derive-session-keys`

**Default** off

A request that names no session -- Chat Completions and Messages carry none -- gets a key derived from its instruction messages and first user message, which stay fixed for the conversation's life. The conversation then keeps a session lineage and live-session retention for its checkpoints, as a Responses conversation does. A client compaction rewrites the first user message and starts a new key.

#### `--auto-long-anchors`

**Default** off

The engine anchors up to that many message boundaries of every request itself, so a later request that rewrites earlier history -- a compacted or edited transcript -- resumes from the nearest retained anchor instead of root; each anchor costs a prefill split and a StateImage whether or not the client ever rewrites.

#### `--branch-anchors`

**Default** off

Before a request is planned, the engine finds the deepest point its prompt matches a retained conversation or shared prefix token for token; when that owner's checkpoints all end at least 1024 tokens below it, the request captures a private long anchor there, so the next request that diverges at the same point (an agent branching off a long shared history) resumes from it instead of re-prefilling the matched tail. Costs a catalog scan per planned request and, where it fires, a prefill split and a StateImage; it uses the long-anchor capacity. Setting it selects the checkpoint catalog.

#### `--no-endpoint-anchors`

**Default** kept

Do not keep endpoint anchors. By default a request that resumes a retained conversation at its endpoint and extends it keeps that endpoint as a private long anchor, taken from the resumed state before the new turn is prefilled (no prefill split), so a later request that diverges right there -- another reply to the same answer, an edited last message -- resumes from it instead of re-prefilling the conversation from root. Such a request keeps the conversation where the cache holds the branch beside it, and otherwise rewrites the conversation from the anchor, as a regenerated reply does from its turn checkpoint. On an RTX 4090 with Qwen3.8-27B (IQ3_S) and the default cache, the first token of such a branch of a 30.7K-token conversation came after 108-110 ms instead of 9.4-9.5 s; the continued turn that takes the anchor paid 7-8 ms more (110-111 ms instead of 102-104 ms), a Host copy of the 147 MiB state because both Device slots were taken. It fires where the endpoint lies at least 1024 tokens above the conversation's deeper long anchors, costs a StateImage per firing and uses the long-anchor capacity. Setting it selects the checkpoint catalog.

#### `--progress-anchor-tokens`

`--progress-anchor-tokens N` · **Default** `16384`

Every prompt offers a private long anchor at each multiple of `N` tokens strictly inside it, so a prompt with no message boundary (one very long user message) holds checkpoints while it prefills. A client that times out or disconnects part way through such a prefill and retries resumes where the cancelled prefill stopped when its live state can be kept, and otherwise (under MTP until the last chunk) from the deepest anchor, instead of token zero. The anchors share `--max-long-anchors-per-continuation` with every other long anchor; each costs a StateImage and may split a prefill chunk. `0` disables; a nonzero value must be at least `256`. Setting it selects the checkpoint catalog; the hybrid prefix cache's ladder snapshots cover the same case.

#### `--long-anchor-spacing`

`--long-anchor-spacing N` · **Default** `1024`

With `--auto-long-anchors`, the minimum token gap between automatic anchors, doubling per anchor walking back from the prompt end (anchor k sits at least `N * 2^k` tokens below the previous grid point), so short tool-loop turns do not each cost an anchor and deep history stays covered; `0` anchors every one of the last boundaries.

#### `--max-cache-markers-per-request`

`--max-cache-markers-per-request N` · **Default** `4`

Caller marker input-complexity bound.

### Slot files and disk cache

#### `--slot-save-path`

`--slot-save-path DIR` · **Default** disabled

Enable `POST /slots/{id}` save/restore/erase with files in `DIR` (created at startup); see [Slots](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#slots).

#### `--auto-save-evicted`

**Default** off

Write an evicted session back to its bound slot file; requires `--slot-save-path`.

#### `--disk-kv-path`

`--disk-kv-path DIR` · **Default** off

Disk tier under the Host tier; see [Disk tier](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#disk-tier).

#### `--disk-kv-gib`

`--disk-kv-gib N` · **Default** `64`

Disk tier budget in GiB.

#### `--disk-kv-restore`

**Default** write-only

Seed a new request's matching prefix from the disk tier.

#### `--disk-kv-directstorage`

**Default** mapped reads

Read restores through Microsoft DirectStorage; Windows builds with `-DNINFER_DIRECTSTORAGE=ON` only, untested.

### Cache policy

#### `--context-cache-policy`

`--context-cache-policy default|rolling` · **Default** `default`

`rolling`: within one cache session (a Responses `prompt_cache_key`), a capture that extends a resident checkpoint the request matched exactly inherits that resident's demand, so a conversation whose prompt only grows keeps rolling its frontier forward; with conversations sharing a prefix, one conversation's extension can evict the prefix the others use.

#### `--concurrent-prefill`

`--concurrent-prefill`, `--no-concurrent-prefill` · **Default** on

Qwen3.5-core models admit waiting requests to free lanes during prefill. Disable this to delay admission unless the last chunks can share a pass ([Execution behavior](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior)).

#### `--kv-lease-growth`

**Default** on past `--max-concurrency 8`, else off

Admission reserves the prompt plus a 4096-token output window (or `--prefill-chunk` when larger) instead of the whole `max_tokens` budget and extends it at decode-round boundaries, releasing idle retained cache owners least recently used first when the pool is short, then [parking](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#parking) a request; an answer whose smallest step does not fit and that nothing can be parked for ends with `finish_reason=length` before `max_tokens`; `--no-kv-lease-growth` turns it off.

#### `--recency-eviction`

**Default** off

Pressure ranks private conversations and shared prefixes in one least-recently-used order (latest hit or publication): a request that does not fit gives up the fewest oldest owners that make it fit and spares those it does not need, instead of clearing every owner it cannot reuse; kept owners, shared prefixes included, are demoted to Host where it has room, and the search may fully evict only inside that tail and only an owner Host cannot take. A private checkpoint that finds the state pools full reclaims the idle conversation that is oldest in this order, not the oldest publication.

#### `--value-aware-demote`

**Default** off

Pressure search charges evicting a private conversation its rank by rebuild cost among the request's victims, so among otherwise equal plans it keeps the conversations most expensive to rebuild, demoted to Host, and evicts the cheapest; it only reorders a bounded search, which can then settle on a different plan.

#### `--thorough-admission-search`

**Default** off

A new request's admission searches up to 250 ms for its reuse plan at every boundary, even while other requests decode (otherwise 50 ms idle, 10 ms busy), and a request whose plan saves more earns a longer base grant; every eligible option with an uncertain forecast gets its own short discovery grant (otherwise one per search), an option already generated for a candidate is always assessed, and the gain a search may spend against is the request's own re-prefill rather than a share of it per runnable request; a running decode can then pause up to that long when a request arrives.

#### `--release-diverged-checkpoints`

**Default** off

A private checkpoint of one cache session whose next request diverges from it at the checkpoint's frontier keeps no retention value, so it is the first to go when the cache needs room; a checkpoint that merely cannot serve the request, another session's or a shared prefix, keeps its value. A client that switches back to an earlier branch of the conversation loses that branch's cache.

### Reasoning and adapters

#### `--no-thinking`

**Default** thinking on

Disable thinking by default.

#### `--preserve-thinking`

**Default** off

Preserve closed-turn assistant reasoning by default.

#### `--graft`

`--graft NAME=PATH` · **Default** none

Load a [prompt graft](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#prompt-grafts) a request may select by name; repeatable.

#### `--default-graft`

`--default-graft NAME` · **Default** none

Apply a loaded graft to requests that state none; `"graft": ""` opts out.

#### `--lora`

Available on Qwen3.5-core, Mistral 5, [Qwen4-35B-A3B, Inkling 2 Mini, DeepSeek-V4.1-Flash 1214](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters) and [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer).

`--lora FNAME[,FNAME...]` · **Default** none

Load GGUF [LoRA adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors) that remove residual directions at scale 1. Repeat the option for up to eight files.

#### `--lora-scaled`

`--lora-scaled FNAME:SCALE[,...]` · **Default** none

Load adapters at the given startup scales.

#### `--lora-init-without-apply`

**Default** off

Start every adapter at scale 0, so only requests that name it run it.

#### `--control-vector`

`--control-vector FNAME[,...]` · **Default** none

Add llama.cpp [control vectors](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors) to the residual at scale 1; repeatable.

#### `--control-vector-scaled`

`--control-vector-scaled FNAME:SCALE[,...]` · **Default** none

Add control vectors at the given scales.

#### `--control-vector-layer-range`

`--control-vector-layer-range START END` · **Default** every layer a file names

Add only the control vectors of layers START to END.

### Protocol options

#### `--cors`

**Default** off

Permissive browser CORS headers.

#### `--usage-chunk-choice`

**Default** off

Give the streamed usage chunk a zero-delta choice, for strict client parsers that reject the OpenAI-conformant empty `choices` array.

### Sampling

#### `--temperature`

`--temperature F` · **Default** unset

Process-level temperature override.

#### `--top-p`

`--top-p F` · **Default** unset

Process-level top-p override.

#### `--top-k`

`--top-k N` · **Default** unset

Process-level top-k override (`0..64`; zero selects the top-64 cap).

#### `--min-p`

`--min-p F` · **Default** unset

Process-level min-p override.

#### `--presence-penalty`

`--presence-penalty F` · **Default** unset

Process-level presence-penalty override.

#### `--frequency-penalty`

`--frequency-penalty F` · **Default** unset

Process-level frequency-penalty override.

#### `--seed`

`--seed N` · **Default** fresh random seed per request

Fixed seed when a request omits one.

#### `--gumbel-sampling`

**Default** off

Draw sampled tokens by Gumbel-max over keyed noise, and the drafts of MTP-style and DSpark drafters, of the DFlash2 drafters of Muse Glimmer, Inkling 2 and Qwen3.8-Flash-Next and of the Gemma 4 31B's DSpark drafter as the drafter's own draws under that noise ([the CLI's coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)); a seed gives other tokens than the default draw.

#### `--greedy`

**Default** off

Force exact argmax for all requests.

#### `--post-thinking`

**Default** off

Sample the answer of every thinking request with the post-thinking preset once its reasoning closes.

#### `--post-thinking-temperature`

`--post-thinking-temperature F`, `--post-thinking-top-p F`, `--post-thinking-top-k N` · **Default** preset

Post-thinking overrides; each implies `--post-thinking`.

#### `--post-thinking-sampler`

`--post-thinking-sampler temp=F,top_p=F,top_k=N[,min_p=F,presence=F,frequency=F]` · **Default** preset

The same overrides in one flag.

## Startup costs and sampling defaults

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
first reasoning block, or at its first answer byte when it answers without reasoning. The other
families decode such a request without drafts until the switch; on the Qwen3.5-core models, tokens
that a speculative round accepts together with the close keep the reasoning sampler. It is off by default. The server enables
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

With `--log-stats-panel on` or `--log-stats-panel graph`, on an interactive terminal that accepts VT
cursor control and at `info` verbosity or more, Serve pins a session statistics panel beneath the
scrolling records. Records scroll above it and remain in the scrollback; the panel is redrawn after
each record and left on screen as ordinary output at exit. With `graph`, the panel first shows two
live throughput graphs (the last 56 stats intervals): a `PRE` prefill bar and a `DEC` decode bar,
each with a `█`/`░`-style block bar, the current rate and token count, the recent peak, and a
`▁▂▃▄▅▆▇█` sparkline history, in cyan and green. The table follows beneath them. It has one row
over every completed request and, once more than ten have completed, one over the last ten:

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
