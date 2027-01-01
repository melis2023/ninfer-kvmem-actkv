# Memory and CPU settings

Size the context, select CPU sockets and diagnose stalled work.

[Return to NInfer CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html)

## CUDA synchronization

`NINFER_CUDA_SYNC` selects the CUDA device synchronization schedule at startup for both the CLI
and HTTP server, on every device the Engine uses. When unset, CUDA's own default applies (`auto`), a
heuristic that spins while the host has more cores than active CUDA contexts. `spin` always
spins, trading one busy core for the lowest synchronization latency. Use `blocking` to let the
waiting thread sleep; the decode performance cost depends on the host. `yield` yields the CPU
while waiting.

```bash
NINFER_CUDA_SYNC=blocking ./build/apps/ninfer models/qwen3_8_27b.ninfer --prompt "Hello"
```

The Engine-ready log reports the selected mode and the driver model (native Linux, WSL2, or WDDM
with whether Windows' hardware-accelerated GPU scheduling is on). Empty or unrecognized values, or failure to apply
the schedule, fail startup. This controls device scheduling (including stream synchronization);
it does not override individual CUDA event creation flags.

## Hosts with several CPU sockets

On Linux the Engine runs on the CPUs of the GPU's socket: the thread that loads the model moves
there before CUDA starts, its other threads inherit the mask, and the host memory they touch first
(streamed KV, host experts, snapshots, staging) comes from that socket's NUMA nodes while they have
free pages. The log names the node and the number of CPUs:

```text
CPUs: the Engine's threads run on the 64 CPUs of the GPU's socket (NUMA node 0)
```

The CPUs that `taskset`, `numactl` or a container's cpuset chose stay as chosen: the Engine moves
only when the process may run on every CPU of the GPU's socket and on others beside them. It moves
nothing where the kernel names no node for the GPU (a virtual machine, WSL2), where the devices of
`--devices` sit on different sockets, or on Windows, whose scheduler places the threads.

Where the devices of `--devices` sit on different sockets, the buffers through which a divided model
exchanges its experts' inputs and parts still come from the first device's socket: that device
writes every input and reads every part. With the buffers on the socket where the process happened
to start, the same prompt ran at one of two speeds from one start to the next ([measurements](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)).

Qwen4-35B-A3B UD-IQ4_XS with INT8 KV, the n-gram table read from its file and the automatic drafts on
two two-socket hosts, one request after another, 2026-12-15. "Other socket" pins the server there
with `taskset`; "left to the kernel" lets it run on all CPUs but one, so the Engine moves nothing:

| Host | Workload | GPU's socket | Left to the kernel | Other socket |
|---|---|---:|---:|---:|
| RTX 4090, EPYC 7452 | `--max-context 262144`, KV streamed, a 24,457-token prompt, tok/s | 10,333-10,375 | 7,134-9,979 | 7,379-7,524 |
| | host experts, 11,600 MiB of device memory, decode after a 3,216-token prompt, tok/s | 260-268 | 249-267 | 213-238 |
| RTX PRO 4500 Blackwell, EPYC 7B13 | the same decode | 296-303 | 217-239 | 256-272 |
| | the same decode after a 24,457-token prompt | 171-176 | 123-135 | 162-166 |

## Device stall watch

A device that stops finishing work raises no CUDA error, so the CLI, the HTTP server and the tools
end the process instead: when a wait of any thread for the device, or a probe the process submits
every 5 s to each device in use, lasts 120 s while no host service answers the device ([Stop the
server](https://iamwavecut.github.io/ninfer-all/docs/serving.html#stop-the-server) shows the messages). `NINFER_DEVICE_STALL_SECONDS` sets that
limit in whole seconds, and `0` turns the waits' watch and the probes off. Below its first line the
message lists every wait in progress (the thread, its seconds, the device and the kind of wait),
each host service of host or disk experts (the sequences its device requested, it prepared and
completed, the device retired and it released, and what it has done for how many seconds: the step
of the request it serves and whether it copies by kernel or with the copy engine), and the driver
model: native Linux, WSL2, or WDDM with whether Windows' hardware-accelerated GPU
scheduling is on. Set the limit under tools that slow the device many times over, such as Nsight
Compute and compute-sanitizer, where one wait can last minutes:

```bash
NINFER_DEVICE_STALL_SECONDS=0 ncu --set full \
  ./build/apps/ninfer models/qwen3_8_27b.ninfer --prompt "Hello"
```

A value that is not a whole number of seconds fails startup.

## Context and memory

The registered model IDs have a native context limit of 262,144 tokens. `--max-context` accepts up
to four times that, 1,048,576 tokens, with plain RoPE or YaRN (`--rope-yarn`) past the native
window. Every family rotates by the exact product of a position and its FP32 frequency, which a
rounded FP32 product misses by up to 0.03 radians at a million positions. What fits depends on the
card, the artifact, the media workload, the output budget and the KV format. The artifact describes
its model configuration and weight representations;
`--kv-dtype` independently selects runtime KV storage, BF16 by default. Nine formats — `bf16`,
`int8`, `fp8`, `rk8v4`, `rk4v4`, `rk4v4-e8`, `rk2v4-e8`, `k8v4`, `nvfp4` — are accepted on every
build target, and the tenth, `bf16p`, from sm_75 on: the Blackwell-only `mma.sync...kind::f8f6f4` restriction applies to FP8/NVFP4
*weights and activations*, not to KV storage. The three [sealed formats](#sealed-kv), `sk4v4`, `sk4v2`
and `sk2v2`, run on every target too. Measured size, decode speed and perplexity of seven of
them on an RTX 3090 are in [performance](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#kv-formats-on-qwen38-27b) and the
[configuration calculator](https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html).

Flash-Next and Edge0 also accept [`fp16`](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#native-fp16-kv) on every build
target. K/V production stays FP32 until a single FP16 cache store; remaining activations retain
their existing types. Its cache byte footprint equals BF16's, with finer fraction precision and
a narrower finite range. BF16 stays the default. Gemma 4, Flint, Inkling 2 and Muse Glimmer keep
F16 caches under either name. The Qwen3.5 Program's attention reads BF16 keys and values from BF16 projections and refuses
`fp16`. Inkling 2 stores its eight full-attention visits in MXFP8 without `--kv-dtype`
(`mxfp8`, the format its release trained with, 16.5 KiB a token against F16's 32); its `int8`,
`rk8v4` and `rk4v4` quantize the same visits' planes unrotated (the K and V come out of their
convolutions clipped and RMS-normed), 16.5, about 12.75 and 8.75 KiB a token, and so do its `fp8`,
`k8v4`, `nvfp4`, `rk4v4-e8` and `rk2v4-e8`, 16.25, 12.6, 9, 8.75 and 6.75 KiB a token; the sliding
visits' rings stay F16 ([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#kv-cache)); `--loop-kv last-full` halves those visits' bytes
in any of them, at a perplexity cost ([shared loop KV](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#shared-loop-kv)). Mistral 5 Nano (its E4M3 rows), Flint and Muse Glimmer also take `mxfp8`. Flint keeps F16
without `--kv-dtype` and quantizes its 14 full-attention blocks under `int8`, `rk8v4` and `rk4v4`,
14.4, 11.2 and 7.7 KiB a token against F16's 28, and under `fp8`, `mxfp8`, `k8v4`, `nvfp4`,
`rk4v4-e8` and `rk2v4-e8`, 14.2, 14.4, 11.0, 7.9, 7.7 and 5.9 KiB a token, `rk4v4` and the E8 keys
Hadamard-rotated; the sliding blocks' rings stay F16 ([Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#kv-cache)).
Muse Glimmer quantizes its 13 full-attention blocks the same way, 6.7, 5.2 and 3.6 KiB a token
against F16's 13, and also under `fp8`, `mxfp8`, `k8v4`, `nvfp4`, `rk4v4-e8` and `rk2v4-e8`, 6.6,
6.7, 5.1, 3.7, 3.6 and 2.7 KiB a token; its sliding blocks' rings stay F16 too
([Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#kv-cache)).
Mistral 5 Nano rounds its keys, values and index keys to E4M3 over a power of two a 128 and stores
them so under `fp8`, its default: 656 bytes a position and layer against `bf16`'s 1,280, with the
same values; `int8`, `mxfp8` and `bf16p` store these rows, `fp16` the BF16 ones. Its `k8v4`,
`nvfp4`, `rk8v4`, `rk4v4`, `rk4v4-e8` and `rk2v4-e8` code the keys and values as the other
families do, the index keys exact, in 352 to 544 bytes, and its `sk4v4`, `sk4v2` and `sk2v2` seal
them a 64-token page at a time, the index keys exact ([Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution)).

`rk8v4` is the best all-round choice: rotated INT8 keys with a packed signed int4 value plane,
about 23% smaller than INT8 for about 0.082% perplexity, and the flattest decode curve of any
format measured. `nvfp4` buys the most context — 45% smaller than INT8 — at about 13% of decode
speed at a 32K cache depth. `rk4v4` keeps `rk8v4`'s values and stores keys as 4-bit Lloyd-Max
indices: 31% smaller than `rk8v4`, within 3% of `nvfp4`'s size, better perplexity than `nvfp4`
(+0.21% against INT8) and `rk8v4`'s decode speed, so it is the choice when context is the limit.
`rk4v4-e8` has `rk4v4`'s size but snaps each octet of a scaled G64 key group to the nearest E8
lattice point before the codes are clamped to [-8, 7]; the coset bit is not stored, so per-value
error is no better than plain INT4. `rk2v4-e8` stores each 8-dimension key block in two bytes, the
nearest of E8's 240 roots and a byte holding a log-radius and a residual axis: 216 bytes per token
and KV head against 280 for `rk4v4-e8` and 408 for `rk8v4`, the one format that holds 1,048,576
tokens beside Ternary Bonsai 2 on a 24 GB card, at a quality cost (quick-corpus perplexity 5.631 to
5.820 on Bonsai 2, and fewer accepted DFlash2 drafts). `fp8` and `k8v4` are each beaten by `rk8v4`
on size, speed and quality together, so neither has a niche.

`bf16p` keeps every BF16 bit in 23% fewer bytes: a K or V row of 256 values takes 392 bytes instead
of 512, 784 bytes per token and KV head against 1,024, so the answers equal `bf16`'s token for
token. The form is Infernix's: each value keeps its sign and seven fraction bits, and a 4-bit offset
from the row's 14-binade exponent window; up to six exponents outside the window go into an 8-byte
side record. A row that needs more has no packed form: it is stored as NaN, and its request ends as
one with non-finite logits (none did in the runs below). Qwen3.5 models and Qwen3.8-Flash-Next take
it; Gemma 4 (an F16 cache), Volta and `--tensor-attention positions` refuse it, and Flint,
Inkling 2 and DeepSeek-V4.1 keep their own caches. On an RTX PRO 6000 Blackwell Server (2026-11-10, 256 greedy
tokens, two runs each, the same tokens in every pair), Qwen3.8-Flash-Next UD-IQ2_XS with its experts
on the GPU decoded as fast as under `bf16` at a 30,216-token prompt (111.4-113.6 against
110.9-113.4 tok/s) and prefilled 1-4% faster. Ternary Bonsai 2 decoded 12.5% slower at a
6,797-token prompt (121.8 against 139.2 tok/s), 24% slower at 30,216 tokens (91.9 against 120.8)
and 13% slower with MTP (223.5-223.8 against 255.9-257.4), and prefilled up to 18% slower (5.85k
against 7.09-7.16k tok/s at 30,216 tokens): its dense attention kernels decode each packed tile
into shared memory before the tensor-core products, and took 2.1 (prompt) and 2.5 (decode) times
as long per call as with BF16 tiles. On an RTX 4090 the same Bonsai runs decoded 6.7% slower at
6,797 tokens (93.8 against 100.4-100.6 tok/s), 12.6% slower at 30,216 (75.1 against 85.9-86.0) and
3.3% slower with MTP (176.4 against 182.4-182.5), and prefilled 5-14% slower. The prepared prompt
must fit
`--max-context`; generation stops at the remaining context capacity when necessary.
`--kv-capacity N` controls the shared physical Main Text KV pool independently and is rounded up to
the 64-token page size; an explicit capacity, given or following `--max-context`, leaves 64 MiB of
each device free for the kernels CUDA loads on their first launch. `--kv-capacity auto` loads the
selected weights, measures the remaining GPU memory, and directly chooses the largest legal page
capacity for the complete enabled runtime layout. This includes the selected speculative backend,
fixed sequence state, unified workspace, and CUDA Graph allowance, while leaving the default 1 GiB
automatic headroom unallocated. The allowance prices each MTP or DFlash graph class at 24 MiB per 64
text layers on compute 8.6 (RTX 30 series) and 12.0 (RTX 50 series, RTX PRO 6000 Blackwell), from
startup measurements of at most 14.5 MiB a class; other cards keep 64 to 96 MiB a class. Qwen3.8-27B
with `rk8v4` KV on an RTX 3090 holds 250,368 KV tokens instead of 142,464 with DFlash2 5 and four
requests, and 353,536 instead of 328,704 with MTP 3; an RTX 5070 Ti now starts MTP 3 with four
requests at `--max-context 40960`. It does not probe allocations or resize the pool at request time.
The single-request CLI normally leaves the option omitted so it follows
`--max-context`; the distinction matters primarily to a concurrent Engine or server.

### Shared growing caches

With host or disk experts, the sequences of Mistral 5 Nano, Flint, Gemma 4, DeepSeek-V4.1 and
Inkling 2 map their attention caches only as far as each position reaches, beside an expert cache
that gives experts back to make room and takes the room back when a sequence ends. Where the caches
of all sequences cannot reach `--max-context` even with the narrowest prompt chunk, but one whole
context fits, the sequences share the room there is. A warning names the positions they share. A
request holds the rows of its prompt, output limit and drafts while it runs and waits in the queue
while they do not fit; idle sequences give theirs back, least recently used first and the request's
own sequence last, after the [context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html)
takes their state. No running request is stopped for another. Drafts chosen without `--spec` that
do not fit give way first. `--expert-cache-mib N` reserves every sequence's whole context instead,
and `--kv-page-budget N` uses the pool below.

Sequences with host experts on an RTX 4090 that did not start before:

| Model | Sequences | `--max-context` | Caches needed without sharing | Free after the weights | Shared positions |
|---|---:|---:|---:|---:|---:|
| Flint UD-Q4_K_XL, F16 KV | 8 | 131,072 | 29,698 MiB | 21,689 MiB | 668,416 |
| Gemma 4 26B-A4B, BF16 KV | 8 | 262,144 | 24,530 MiB | 22,023 MiB | 1,521,152 |
| DeepSeek-V4.1-Flash Coder IQ2_XXS, Engram IQ4_NL table | 32 | 1,048,576 | 28,975 MiB | 17,569 MiB | 13,338,112 |
| DeepSeek-V4.1-Flash Coder IQ2_XXS, Engram IQ4_NL table | 64 | 1,048,576 | 57,950 MiB | 17,569 MiB | 12,390,912 |
| Inkling 2 Mini UD-IQ1_M, MXFP8 KV | 8 | 262,144 | 37,095 MiB | 22,517 MiB | 1,039,360 |

Eight greedy requests at once gave the same answers as each request alone, on DeepSeek-V4.1 with
8, 32 and 64 sequences. The pool
of the same room is slower where the experts live off the device, because it takes its pages from
the expert cache at startup: Mistral 5 Nano's eight sequences of 1,048,576 positions decoded
87.6 tok/s after a 4,169-token prompt while sharing, 73.5 with a pool of one context (5,248 MiB)
and 57.1 with a pool as large as the shared room (their expert caches 12,350, 6,167 and
1,508 MiB).

### Shared KV page pool

The families with an Engine core of their own give each sequence a KV cache sized for
`--max-context`, so `--max-concurrency 8` holds eight whole contexts even when most requests use a
fraction of one. `ninfer-serve --kv-page-budget N` puts those caches in one pool of N MiB of device
memory instead; the default, zero, keeps separate caches. Qwen3.5-family models already share a
paged pool, which [`--kv-capacity`](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--kv-capacity) sizes.

| Family | KV in the pool |
|---|---|
| Gemma 4 | the full-attention layers' values |
| Flint, Muse Glimmer | the full-attention blocks' keys and values |
| Mistral 5 Nano | the attention layers' rows |
| DeepSeek-V4.1 | the compressed rows |
| Hy4-Flash | the sparse layers' latent KV and pooled index keys |
| Inkling 2 | the full-attention visits' quantized planes or sealed pages ([details](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#shared-kv-page-pool)) |
| Flash-Next, Qwen4 | the pages of the shared context store |

With a [sealed](#sealed-kv) format the pool holds the sealed pages, and each sequence keeps its edge
rows. Window rings, recurrent and convolution states, checkpoints and workspace stay with each sequence.
The kernels read the pooled rows at the same addresses as separate caches, so the arithmetic and
the output of a batch do not change.

The pool takes its whole budget from the device at startup, in granules of the CUDA virtual-memory
granularity (2 MiB), and maps them behind the caches as requests need them. Before a request
starts, the engine grants it the positions of its prompt, its effective output limit and one
speculative round's drafts, at most `--max-context`, and keeps them until the request ends; a
finished request keeps only the positions it wrote, for prefix reuse. When a grant does not fit
beside the busy requests' grants, idle sequences give their pages back, least recently used first,
after the [context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html) takes
their prefix when it is on. If that is not enough, the request waits in arrival order and
[`--pending-timeout-ms`](https://iamwavecut.github.io/ninfer-all/docs/serving.html) applies. A
smaller output limit lets more requests run together.

Each cache row a sequence writes holds at least one granule, so a short request takes more than its
positions: a Muse Glimmer sequence in BF16 holds at least 104 MiB (13 full blocks, four rows each),
and a whole 65,536-token context takes 884 MiB of pages for its 832 MiB of positions. One whole
sequence of `--max-context` positions must fit; startup refuses a smaller budget and names the MiB
it needs. The pool replaces the
elastic growth of separate caches, and with host or disk experts the expert cache is sized beside
it.

```sh
ninfer-serve Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --max-context 65536 \
  --max-concurrency 8 --kv-page-budget 2048
```

Flash-Next and Qwen4 keep their sparse-attention KV in pages of 64 positions already. With a
budget, their sequences share one context store of the pages N MiB hold (on the device, or for
streamed layers in pinned host memory) instead of a context each; a budget that holds every
sequence's whole context keeps the contexts apart. This needs two or more sequences. Over several
GPUs, N counts the pages of all of them together: each GPU keeps its KV heads' share of every page
with `--tensor-parallel`, or its own layers' pages in pipeline stages.

### Memory plan

`ninfer-serve MODEL [options] --memory-plan` answers whether a configuration fits before a start:
it prints the devices' memory, the pinned host memory and the capacity lines of a normal start, and
exits. Status 0 means the plan fit at that time. A failed plan prints its error and exits with 1. It does not listen on the port, write a cache or slot file, or
record an expert profile.

The figures come from the start itself: the engine allocates every weight, cache, workspace and
graph on the devices, with zeros in place of the weights. So the plan needs the card, its free
memory and, with host experts, the pinned host memory. Stop another server on the same card first,
or the plan shows what is left beside it. Only the weights and the n-gram rows are not read.

A later process can see different free memory and transfer rates. With host or disk experts,
Mistral 5 and DeepSeek-V4.1 measure the median of three host transfers on each GPU when the
caches cannot hold all experts. When they can, only device copy speed matters. To compare
the same placement in both processes, supply the same `--tensor-split` weights to both.
For example, `--tensor-split 186,326` assigns 186 of 512 experts to the first of two GPUs.

With Qwen4-35B-A3B on a Tesla V100 (32 GB), the plan printed the figures of the start in all six
configurations:

| Options | Weights | State and workspace | Expert cache | Pinned host memory | Free | Plan | Start |
|---|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ4_XS, no drafts, context 16,384 | 18.5 GiB | 4.43 GiB | — | — | 8.28 GiB | 10.4 s | 12.5 s |
| automatic drafts, two requests of 32,768 | 19.3 GiB | 3.85 GiB | — | — | 7.84 GiB | 13.3 s | 15.5 s |
| `--expert-residency host`, 32,768 | 2.54 GiB | 4.04 GiB | 16.8 GiB | 16.8 GiB | 7.81 GiB | 17.4 s | 16.0 s |
| `--expert-residency disk`, 32,768 | 2.29 GiB | 1.03 GiB | 16.8 GiB | — | 11.2 GiB | 11.3 s | 12.7 s |
| `--vision`, 16,384 | 20.1 GiB | 5.52 GiB | — | — | 5.44 GiB | 15.7 s | 20.2 s |
| NVFP4 Abliterated, 16,384 | 20.9 GiB | 4.49 GiB | — | — | 5.65 GiB | 17.8 s | 20.3 s |

The files were in the page cache, so the start read them at 4 to 9 GiB/s: most of a start is the other
work, which the plan repeats. A start from storage also waits for the weights, and the plan does not.

Every model that `ninfer-serve` loads takes the option, also through `--config`. The router
(`--models-dir`) and `--copies` refuse it: plan each model or copy by itself. `ninfer`, `ninfer-perplexity`
and Dexter-1 do not have it.

### Sealed KV

`--kv-dtype sk4v4`, `sk4v2` and `sk2v2` code the KV cache a page of 64 tokens at a time, four or two
bits a key and a value. The method is SealKV's ([arXiv 2612.02036](https://arxiv.org/abs/2612.02036)):
each block of 16 rows gives up its mean, and the rest goes into a trellis code, whose steps are
closer together than those of a plain 4-bit or 2-bit grid. A request's first page and its last 64 to 127 tokens
before the current one stay INT8, so what the model reads most loses least.

| Format | Bits a key / value | Bytes a token and KV head (D = 256) | Against `rk4v4` |
|---|---|---:|---:|
| `sk4v4` | 4 / 4 | 278 | -1% |
| `sk4v2` | 4 / 2 | 214 | -24% |
| `sk2v2` | 2 / 2 | 150 | -46% |

Each sequence state also holds its INT8 rows: 129 KiB a layer and KV head, 8.3 MiB in all on
Qwen3.8-27B (16 layers of 4 KV heads).

Measured with Qwen3.8-27B GSQ-RCO IQ3_S on an RTX 3090, one run each (2026-12-16). The perplexities
are over 57,337 tokens of a book and of C++ code in windows of 8,192. The look-ups ask for 150 of 576
seven-digit codes that stand in three prompts of about 100,000 characters, under station names one
letter apart. The speeds are of a 33,934-token prompt:

| Format | Perplexity, book | Perplexity, code | Look-ups right | Prefill | Decode |
|---|---:|---:|---:|---:|---:|
| `bf16` | 6.8767 | 1.7369 | 124 of 150 | 1.52K tok/s | 49.2 tok/s |
| `sk4v4` | 6.8767 | 1.7373 | 123 | 1.66K tok/s | 56.7 tok/s |
| `rk4v4` | 6.8856 | 1.7404 | 125 | 1.66K tok/s | 56.5 tok/s |
| `sk4v2` | 6.8836 | 1.7404 | 128 | 1.66K tok/s | 56.7 tok/s |
| `sk2v2` | 6.9071 | 1.7482 | 127 | 1.65K tok/s | 57.3 tok/s |

`sk4v4` scores as `bf16` does, `sk4v2` as `rk4v4` does in 24% less memory, and `sk2v2` 0.4-0.7%
worse than `bf16`. The look-ups tell none of the formats apart: a few answers more or less are chance.

Two bits a value can change what a model decides to do. The look-ups call the numbers "vault codes",
and Qwen4-35B-A3B UD-IQ1_S declined to give them in 8 of 80 sampled answers with `sk4v2` and in 8 of
80 with `sk2v2`, but in none of 80 with `int8`, `rk4v4` or `sk4v4`. Called "catalogue numbers", it
found 117 of 150 with `sk2v2` and 103 with `int8`. Qwen3.8-27B declined in none of 80 with any of the
five formats. Prefer `sk4v4` where the answers must stay those of a larger cache, and try the 2-bit
formats on your own prompts first.

On Qwen4-35B-A3B UD-IQ1_S (RTX 3090, device experts, 6,000-token prompts, no drafts) one request
decodes at 179 tok/s with `sk4v4` or `sk2v2` and 185 with `int8`, and four at 399, 398 and 389 in all.

Qwen3.5-core models, Flash-Next, Edge0, Qwen4, Flint and Inkling 2 take the three formats, with one
or many requests, speculation, the context cache, pipeline stages and tensor parallelism by heads. An
MTP block or drafter beside them keeps its own cache in `rk4v4`. Mistral 5 seals its target layers'
keys and values, keeps their index keys in E4M3 rows and its MTP block in BF16, and verifies up to 63
drafts a round. Muse Glimmer seals its 13 full-attention blocks with one or many requests, its
DFlash2 drafter and the context cache, on one GPU; the drafter's caches stay F16. Gemma 4,
DeepSeek-V4.1 and Hy4-Flash refuse them, and so do `--kv-resident` with a number, `--graft` and `--tensor-attention positions`. The layout and the kernels are in
[Sealed KV cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/sealed-kv.html).

### KV host tier

`--kv-host-mib N|auto` continues the Qwen3.5 family's KV pool past the device into N MiB of pinned
host memory. The pool's last pages are host memory mapped at the same device addresses, and the
kernels read and write them across the bus in place, so the answers are the ones the all-device
pool gives, byte for byte. `auto` adds the pages that every request needs to reach
`--max-context` (`--kv-capacity` when given), within the host's available memory less 4 GiB, the
hybrid cache's host budget and the media caches. Requests take device pages first: a request runs at
full speed until its context outgrows the device pages, and from then on every decode step reads the
host part across the bus once, and every prompt chunk reads it several times.

Measured with Qwen3.8-27B GSQ-RCO IQ3_S, `--kv-dtype rk8v4 --gdn-state-fp16`, one request,
128 greedy tokens (2026-11-27):

| Card, bus | Pool | Prompt | Of it on the host | Prefill | Decode |
|---|---|---:|---:|---:|---:|
| RTX 3090, PCIe 4.0 x16 | device only, 455,104 tokens | 162,840 | — | 1,138 tok/s | 44.6 tok/s |
| RTX 3090, PCIe 4.0 x16 | `--kv-headroom-mib 7168 --kv-host-mib auto`: 64,000 of 262,144 on the host | 162,840 | 0 | 1,136 tok/s | 44.6 tok/s |
| RTX 3090, PCIe 4.0 x16 | `--kv-headroom-mib 10240 --kv-host-mib auto`: 187,392 of 262,144 on the host | 162,840 | 88,088 | 488 tok/s | 8.6 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | `--kv-host-mib auto`: 145,472 of 262,144 on the host | 97,867 | 0 | 1,954 tok/s | 52.6 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | the same | 203,563 | 86,891 | 255 tok/s | 11.2 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | the same with `--spec mtp --draft-tokens 3 --mtp-attention-window 0`: 203,840 on the host | 203,563 | 145,259 | 230 tok/s | 28.1 tok/s |
| RTX 5070 Ti 16 GB, PCIe 5.0 x16 | the same with the default [MTP attention window](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#mtp-attention-window) | 203,563 | 145,259 | 230 tok/s | 29.9 tok/s |
| RTX 3090, PCIe 4.0 x16 | `--spec dflash2 --draft-tokens 5`, device only, 291,072 tokens | 81,528 | — | 1,351 tok/s | 116.8 tok/s |
| RTX 3090, PCIe 4.0 x16 | the same with `--kv-headroom-mib 6144 --kv-host-mib auto`: 186,944 of 262,144 on the host | 81,528 | 6,328 | 1,340 tok/s | 114.2 tok/s |
| RTX 3090, PCIe 4.0 x16 | DFlash2 5, device only | 105,897 | — | 1,279 tok/s | 97.2 tok/s |
| RTX 3090, PCIe 4.0 x16 | DFlash2 5 with the tier | 105,897 | 30,697 | 1,078 tok/s | 61.9 tok/s |

Each 1,000 tokens on the host add about 1.1 ms to a decode step on PCIe 4.0, and about 0.8 ms on
PCIe 5.0 (against an all-device step extrapolated from the 97,867-token row). MTP pays that read
once per round for all the tokens the round verifies: with three drafts the RTX 5070 Ti decodes
2.5 times as fast as without, although its larger Program leaves 58,304 tokens on the device instead
of 116,672.
DFlash2 pays the read once per round: 0.8 ms more a round with 6,328 tokens on the host and 20.3
ms more with 30,697. The answers of the first three RTX 3090 rows are identical, and so are the
answers of each DFlash2 pair. Without the tier the RTX 5070 Ti does not
start this model at `--max-context 131072`. A smaller KV format holds more on the device at full
speed for a quality cost (`rk4v4`, `rk2v4-e8` above); the tier keeps the format's exact values. The
tier runs on one device with the routed experts on the GPU, under a native Linux driver (not Windows
or WSL2), and refuses a DFlash drafter with full-attention layers (Qwen3.6-35B-A3B's), whose
head-major pool has no page tail to place in host memory; MTP and DFlash2 run with it. Vision windows
and the expert cache borrow device pages only.

At Engine startup NInfer reserves model weights, persistent sequence state, one phase-reused
Program workspace, and a separate CUDA Graph driver allowance. With Vision enabled, that one
workspace contains a general execution prefix and a fixed item-output handoff region. Vision encode
may reuse the full backing before producing the output; Text/MTP/decode work remains inside the
general prefix while the handoff is live. The capacity is therefore the maximum legal simultaneous
extent, not the sum of Text, Vision scratch, and Vision output allocations. Text prefill uses
`min(--prefill-chunk,--max-context)`; Vision encodes a prompt's items one at a time, so their sum is
bounded by `--max-context`, and plans Device execution for the registered 16,384-token maximum
single item. Requests perform no
project-owned device allocation or growth. Context-cache capacity controls are intentionally absent
from this one-request interface; the persistent Engine and server routes own cross-request reuse and
optional Host backing.

All weight, sequence, workspace, and graph allocations are released when the Engine is destroyed.
