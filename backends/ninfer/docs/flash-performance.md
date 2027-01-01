# Flash-Next performance

Compare GPU, RAM and disk placement under measured conditions.

[Return to Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)

## Measurements

### Expert placements

Greedy decoding, one request, the generate test (`ninfer_qwen4_exp_generate_real`) without drafts.
Decode is measured over a short answer (78 tokens for Q2_0, 81 or 82 for IQ3_S) and over the first
five tokens after a 4,463-token prompt; prefill is that prompt in 512-token chunks, which with host
or disk experts ran as a span of eight chunks and a last chunk of 367 tokens (the span of that
build; an engine of one sequence now takes the prompt as one span). Host memory is
the process's peak resident set (with host experts, the pinned bank), device memory the most
`nvidia-smi` showed in use. With host or disk experts the expert cache takes the memory the GPU has
free and fills while the requests run.

One GPU, October 26, 2026, a build of `master` with CUDA 13.4 (`120a` on the RTX 5090, `sm_86` on
the others), the n-gram table as the separate artifact, one run per row:

- RTX 5090: 575 W, PCIe 5.0 x16, a 16-core Ryzen 9 7950X and 124 GB of RAM.
- RTX 4090: 450 W, PCIe 4.0 x16, a 48-core EPYC 7K62 and 503 GB of RAM.
- RTX 3090: 370 W, PCIe 3.0 x16, two 26-core Xeon Platinum 8272CL sockets (four NUMA nodes) and
  1.5 TB of RAM. The test ran pinned to the CPUs of the GPU's NUMA node after the model files'
  pages were evicted, so the pinned bank and the page cache are on that node.

| Card | Release | Experts | Device memory | Host memory | Decode, short answer | Decode after 4,463 tokens | Prefill |
|---|---|---|---:|---:|---:|---:|---:|
| RTX 5090 | Q2_0 | pinned host memory | 30.1 GiB | 33.3 GiB | 97.8 tok/s | 83.2 tok/s | 3,290 tok/s |
| RTX 5090 | Q2_0 | disk, the files in the page cache | 30.1 GiB | 1.7 GiB + page cache | 72.1 tok/s | 102.9 tok/s | 1,827 tok/s |
| RTX 5090 | Q2_0 | disk, the files' pages evicted every second | 30.1 GiB | 1.7 GiB | 37.7 tok/s | 66.4 tok/s | 1,108 tok/s |
| RTX 5090 | IQ3_S | pinned host memory | 30.1 GiB | 48.7 GiB | 82.5 tok/s | 70.7 tok/s | 2,451 tok/s |
| RTX 5090 | IQ3_S | disk, the files in the page cache | 30.1 GiB | 2.0 GiB + page cache | 56.4 tok/s | 35.5 tok/s | 770 tok/s |
| RTX 5090 | IQ3_S | disk, the files' pages evicted every second | 30.1 GiB | 2.0 GiB | 28.5 tok/s | 16.7 tok/s | 399 tok/s |
| RTX 4090 | Q2_0 | pinned host memory | 22.1 GiB | 33.1 GiB | 73.9 tok/s | 66.9 tok/s | 1,801 tok/s |
| RTX 4090 | Q2_0 | disk, the files in the page cache | 22.1 GiB | 1.5 GiB + page cache | 46.5 tok/s | 42.5 tok/s | 1,144 tok/s |
| RTX 4090 | Q2_0 | disk, the files' pages evicted every second | 22.1 GiB | 1.5 GiB | 21.0 tok/s | 14.6 tok/s | 558 tok/s |
| RTX 3090 | Q2_0 | pinned host memory | 22.2 GiB | 33.1 GiB | 39.1 tok/s | 45.7 tok/s | 663 tok/s |
| RTX 3090 | Q2_0 | disk, the files in the page cache | 22.1 GiB | 1.5 GiB + page cache | 27.8 tok/s | 27.5 tok/s | 503 tok/s |
| RTX 3090 | Q2_0 | disk, the files' pages evicted every second | 22.1 GiB | 1.5 GiB | 19.7 tok/s | 14.4 tok/s | 474 tok/s |
| RTX 3090 | IQ3_S | pinned host memory | 22.2 GiB | 48.5 GiB | 27.1 tok/s | 33.1 tok/s | 438 tok/s |
| RTX 3090 | IQ3_S | disk, the files in the page cache | 22.1 GiB | 1.7 GiB + page cache | 17.4 tok/s | 13.7 tok/s | 256 tok/s |
| RTX 3090 | IQ3_S | disk, the files' pages evicted every second | 22.1 GiB | 1.7 GiB | 12.3 tok/s | 6.0 tok/s | 179 tok/s |

- **Prompt spans.** With host or disk experts a prompt longer than a chunk prefills in spans of up
  to eight chunks (sixteen now for one request at a time, below), so a layer's missing experts
  cross the host link once per span rather than once per chunk; the chunk still sets each call's
  width. With experts on the device a prompt takes a span where memory allows: with expert groups,
  or, where KV streams and the whole span does not fit, a narrower one whose chunks share expert
  calls in smaller groups or not at all, and which copies each layer's history to the device once
  per span. The startup line names the span (`prompt chunks of 1024 tokens in spans of 8192
  (N MiB)`, with `, expert groups` where all its chunks share expert calls and `, expert groups of
  N` where groups of N tokens do). The CLI with 1,024-token chunks and MTP drafts
  on the 7,680-token needle prompt with Q2_0 disk experts, 16 greedy tokens, this build
  against one that ran disk experts chunk by chunk with the MTP block's experts in the text layers'
  slots, interleaved on the same hosts, two runs each:

  | Card | Model files | Prefill, tok/s | Decode after it, tok/s |
  |---|---|---:|---:|
  | RTX 5090 | in the page cache | 1,830 against 449-450 | 114.7-114.8 against 31.4-31.9 |
  | RTX 5090 | pages evicted every second | 970-1,000 against 194-196 | 55.7-58.6 against 15.4 |
  | RTX 4090 | in the page cache | 1,640-1,670 against 494 | 44.8-44.9 against 23.7-24.0 |
  | RTX 4090 | pages evicted every second | 532-549 against 131-133 | 12.4-12.7 against 13.6-13.9 |
  | RTX 3090 | in the page cache | 927-988 against 305-307 | 30.2-31.0 against 17.4 |
  | RTX 3090 | pages evicted every second | 469-471 against 103-104 | 12.3-12.4 against 6.4-6.5 |

- **Decode after the prompt.** Against the same test chunk by chunk (and without the releases), on
  the same hosts, the Q2_0 rows prefill 3.9-4.3 times as fast with host experts, 1.0-1.4 times
  from the page cache and 1.0-2.0 times with the pages evicted. The five tokens after the prompt
  decode 10-12% slower from disk (2% faster on the RTX 3090 with the pages evicted): the span's last
  chunk keeps its experts, but this prompt ends in a separate 367-token chunk; without the releases
  the RTX 5090 decoded them at the rate chunk by chunk. With host experts they decode 1% slower on
  the RTX 5090, 8% slower on the RTX 4090 and 2% faster on the RTX 3090.
- **Spans of sixteen chunks.** On November 10, 2026 a rented RTX 5090 (575 W, driver 595.91.07,
  CUDA 13.4; EPYC 7543, 12.75 CPUs of a host other tenants loaded to 24-56 of its 120 threads) ran
  the UD-IQ2_XS release from the CLI with host experts, 1,024-token chunks and no drafts, this build
  against one held at spans of eight chunks, in interleaved pairs. Prefill, tok/s:

  | Prompt | Spans of eight chunks | Sixteen (one request at a time) |
  |---|---:|---:|
  | 7,680 tokens, one span either way | 4.20k, 3.89k | 4.26k, 3.75k |
  | 20,181 tokens | 4.01k, 3.90k | 4.34k, 4.29k |
  | 32,256 tokens | 4.33k, 4.23k, 4.13k | 5.28k, 5.22k, 5.30k |
  | 64,512 tokens | 4.77k, 3.83k | 5.31k, 5.23k |
  | 32,256 tokens, disk experts in the page cache | 1.84k, 1.69k | 2.38k, 2.29k |
  | 32,235 tokens, the DFlash2 drafter loaded | 4.76k, 3.81k | 5.24k, 5.31k |
  | 32,235 tokens, `--expert-cache-mib 7000` | 3.13k, 2.90k | 4.30k, 4.33k |

  The answers were the same text. With the span's stack in the automatic cache between prompts
  the engine started with 23.4 GiB of expert cache (14,544 slots) instead of 23.1 GiB (14,400);
  with disk experts, whose stream did not borrow the stack then, with 23.2 instead of 23.6 GiB.
  The 256 tokens after a 32,235-token prompt decoded at 73.0-80.7 tok/s (median 76.3 of five runs) against 75.1-80.8
  (77.5). After a 52-token prompt they decoded at 78.1-85.6 (median 82.4 of eight runs) against
  76.2-86.4 (81.8) on the build before the change; ten pairs against the eight-chunk build of an
  earlier commit gave 76.5-86.0 (81.4) against 81.2-86.6 (84.7), and that build ran 1.2% ahead of
  the build before the change as well, so the host's load, not the spans, sets these differences.
  Not measured: another card, a prompt step between the decode rounds of other requests, and the
  DeepSeek-V4.1 executor, whose spans are 16,384 tokens already.
- **NUMA.** Unpinned on another two-socket RTX 3090 host (Xeon E5-2690 v4), Q2_0 decoded the short
  answer 9% slower with host experts and 43% slower with disk experts in the page cache than pinned
  to the GPU's node.
  The Engine runs on [the GPU's socket](https://iamwavecut.github.io/ninfer-all/docs/memory.html#hosts-with-several-cpu-sockets) by itself.
- **The host.** Host and disk experts cross the host link, and disk experts are read by the CPU
  threads, so these rows measure the host as much as the card.

Every expert on the GPUs, and the RTX PRO 6000, October 5 and 6, 2026, earlier builds: CUDA 12.8
and the table inside the artifact on the two RTX 3090 Ti; CUDA 12.8 and the separate table on two
RTX 4090s at 450 W (PCIe 4.0 x16, no peer access) in a cloud VM with two EPYC 7543 sockets, both
GPUs on NUMA node 0, and 694 GB of RAM; on Blackwell a `120a` build with CUDA 13.1 and the separate
table, single-GPU rows pinned to the CPUs of the GPU's NUMA node:

- RTX PRO 6000 Blackwell Workstation Edition: 600 W, a PCIe 4.0 x16 host link, 64 vCPUs and
  1.1 TB of RAM; short answer 87 tokens for IQ3_S.
- RTX 5090s: boards with a 600 W default limit, PCIe 5.0 x16, 512 threads and 1 TB of RAM; short
  answer 81 tokens for IQ3_S.

The ranges are two runs.

| Hardware and placement | Release | Device memory | Host memory | Decode, short answer | Decode after 4,463 tokens | Prefill |
|---|---|---:|---:|---:|---:|---:|
| 2× RTX 3090 Ti (PCIe, no P2P), experts on the GPUs (`--devices 0,1`) | Q2_0 | 18.4 + 19.4 GB | 0.7 GB | 90.2 tok/s | 107 tok/s | 1,504 tok/s |
| 2× RTX 4090, experts on the GPUs (`--devices 0,1`) | Q2_0 | 18.5 + 19.4 GiB | 0.8 GiB | 92.6-100.7 tok/s | 116-120 tok/s | 3,482-3,734 tok/s |
| 2× RTX 5090, experts on the GPUs (`--devices 0,1`) | Q2_0 | 18.8 + 19.6 GiB | 0.9 GiB | 136.1-136.3 tok/s | 157.0-157.2 tok/s | 3,807-3,811 tok/s |
| 2× RTX 5090, experts on the GPUs (`--devices 0,1`) | IQ3_S | 26.5 + 27.8 GiB | 1.0 GiB | 121.6-121.9 tok/s | 141.8-142.0 tok/s | 3,310-3,341 tok/s |
| RTX PRO 6000, experts on the GPU | Q2_0 | 37.7 GiB | 0.8 GiB | 136.0-139.7 tok/s | 160.7-162.6 tok/s | 2,925-2,952 tok/s |
| RTX PRO 6000, experts on the GPU | IQ3_S | 53.7 GiB | 1.0 GiB | 123.8-125.9 tok/s | 146.8-146.9 tok/s | 2,540-2,541 tok/s |
| RTX PRO 6000, experts in pinned host memory | Q2_0 | 38.5 GiB | 34.0 GB pinned | 54.8-55.0 tok/s | 67.7-70.0 tok/s | 1,296-1,297 tok/s |
| RTX PRO 6000, experts in pinned host memory | IQ3_S | 55.0 GiB | 50.3 GB pinned | 29.3 tok/s | 31.2 tok/s | 803 tok/s |
| RTX PRO 6000, experts on disk, the files in the page cache | Q2_0 | 93.6 GiB | 1.0 GiB + page cache | 75.9 tok/s | 115.8 tok/s | 2,024 tok/s |
| RTX PRO 6000, experts on disk, the files in the page cache | IQ3_S | 93.5 GiB | 1.2 GiB + page cache | 65.6 tok/s | 106.0 tok/s | 1,661 tok/s |
| RTX PRO 6000, experts on disk, the files' pages evicted every second | Q2_0 | 93.5 GiB | 1.0 GiB | 35.1 tok/s | 87.1 tok/s | 1,000 tok/s |
| RTX PRO 6000, experts on disk, the files' pages evicted every second | IQ3_S | 93.5 GiB | 1.2 GiB | 28.7 tok/s | 78.6 tok/s | 773 tok/s |

- **Device expert cache.** On the PRO 6000 the cache takes 94 GB, and nearly every expert ends up
  resident.
- **CUDA graphs** add 27% to the short-answer decode on the two RTX 5090s (107.0 tok/s eager), 23
  to 26% on the PRO 6000, 11% on the two RTX 3090 Ti, and 1% and 10% on the two RTX 4090s in their
  two runs (91.5-91.7 tok/s eager); disk experts decoded eagerly in these builds.

Every GSQ-RCO release (Q2_0, IQ2_XS, IQ3_XXS, IQ3_S and the Coder IQ1_M) answers the generate
test's prompts with disk and host experts, with and without CUDA graphs; with disk experts the
process peaks at 1.05 to 1.19 GB of RAM. The published layout (models without the table, the shared
table artifact) passed device, host and disk placements, batched against single decoding, a
restored snapshot, an image question per release and the server's concurrency, prefix reuse and
JSON Schema checks on one NVIDIA L40S.

Where a decode step goes, from an Nsight Systems trace of the generate test's graph-replayed steps
(Q2_0, every expert on that L40S): about 1,780 kernels and copies in 10.6 ms, 0.5 ms of it idle
between them. A token read about 4 GB of weights when the hyper-connection projections were BF16,
the largest share (1.27 GB, more than the ten routed experts of every layer, 0.66 GB); they are
Q8_0 now, 0.67 GB.

### Host and disk experts over two RTX 4090s

Two RTX 4090s (450 W, PCIe without peer access, so the stages' transfers go through host memory)
in a Vast container with an EPYC 7713 and 503 GB of RAM ran the Q2_0 release with its IQ4_NL table
on two pipeline stages, 2026-11-07. Host and disk experts scored the first 40 KB of the WikiText
stream (`scripts/pods/residency_check.sh` with `ARGS='--devices 0,1'`) at perplexity 2.540839
each, the value one GPU gives with either. Through `ninfer-serve`, one request at a time, 64 greedy
tokens after a 15-token and after a 5,879-token prompt, each configuration run once:

| Experts | Options | Drafts | Expert cache | Prefill, 5,879 tokens | Decode, short / long |
|---|---|---|---:|---:|---:|
| host, one GPU | `--max-context 32768` | DFlash2, 4 | | 2,581 tok/s | 116.8 / 127.4 tok/s |
| host, two stages | `--max-context 32768` | MTP, 3 | 17.8 + 16.3 GiB | 3,806 tok/s | 204.0 / 208.5 tok/s |
| disk, two stages | `--ngram-residency disk --max-context 131072 --kv-capacity 131072 --kv-dtype rk8v4` | none | 20.4 + 19.9 GiB | 1,128 tok/s | 44.4 / 104.6 tok/s |

All three gave the same tokens. The two caches together hold nearly every expert, so after its
first reads the disk run decodes from the GPUs; its short prompt came first, with the caches cold.
Before this build either placement over stages stopped at the first expert copy of the second GPU.

### Host experts on one RTX 3090

One RTX 3090 (24 GB, PCIe 4.0 x16) with an i9-11900KF and 125 GB RAM, driver 580.82.09 and
CUDA 13.1 ran the Q2 model (GSQ-RCO Q2_0 with the IQ4_NL table) through `ninfer-serve` with host
experts, int8 KV, an 8,192-position context and one request at a time. Three prompts (a Python
LRU cache, the blue sky, the history of the Great Wall in Chinese) ran in that order twice, 256
greedy output tokens each, so a prompt's second run follows the other two. Each binary ran every
configuration once; the baseline is commit `a9155e0`.

| Mode | Baseline decode, tok/s (first / second run) | October 9 build |
|---|---|---|
| plain, code / prose / Chinese | 69.2/78.4, 77.9/80.6, 74.1/79.4 | 87.3/92.3, 93.7/94.3, 93.4/94.3 |
| MTP 2 drafts | 68.6/70.0, 71.9/73.4, 57.2/62.4 | 118.8/118.6, 117.3/114.8, 95.8/101.2 |
| MTP 3 drafts | 66.7/66.9, 67.2/68.3, 53.0/57.5 | 121.2/122.6, 117.7/111.1, 90.0/94.6 |
| MTP 4 drafts | 63.1/62.2, 60.5/60.9, 44.9/48.2 | 111.1/105.9, 101.9/96.2, 74.6/78.5 |
| disk experts, code / prose (first run) | 64.5, 66.8 | 68.1, 71.4 |

The baseline predates the tiered admission of staged misses and Q2_0's transposed decoding. Run
back to back, a repeated prompt decodes at
98.5 (code) and 100.4 (prose) tokens/s plain and 137.6 and 123.7 with three drafts. A cache that
admitted every miss into the least recently used slot let a passing decode evict the experts other
prompts keep routing to; the tiers (below 1.5, below 6, and more routes) restored second-run starts
of 212-305 ms instead of 284-397 ms on a second RTX 3090 for at most 4.4% of first-run decode.

### Host experts and long contexts on one RTX 4090

One RTX 4090 (450 W, PCIe 4.0 x16, driver 590.48.01, CUDA 12.8) in a Vast container with two
EPYC 7742 sockets, a 61.44-CPU quota and 503 GB of RAM ran the IQ3_S release with its IQ4_NL table
through `ninfer-serve`: host experts, one request at a time, 256 greedy output tokens, every server
pinned to the GPU's NUMA node (`taskset -c 0-63,128-191`), 2026-10-20. The baseline is commit
`5ed86dff9`, the build before the expert tier, the CPU share by default, MTP by default and the
streamed sparse-attention KV; its default copies every miss and drafts nothing, and its MTP row
adds `--spec mtp --draft-tokens 3 --expert-dma-share auto`.

At a 65,536-position context, a Python LRU cache prompt and a blue-sky prompt twice and a
31,865-token document once per server, two rounds in rotated server order (eight short answers
per row):

| Build | Expert cache | Decode, short prompts | Decode after 31,865 tokens | Prefill | Bus bytes |
|---|---:|---|---|---|---:|
| baseline | 14,288 MiB | 61.4-75.5 (68.3) tok/s | 68.7 tok/s | 2,833-2,846 tok/s | 660 GB |
| baseline, MTP and CPU share | 14,080 MiB | 66.5-77.1 (71.4) tok/s | 66.5-75.0 tok/s | 2,576-2,714 tok/s | 901 GB |
| defaults | 16,059 MiB | 72.6-82.5 (77.0) tok/s | 66.0-79.0 tok/s | 2,840 tok/s | 223 GB |
| defaults, 59 CPU threads | 16,059 MiB | 70.2-77.8 (73.1) tok/s | 64.4-75.6 tok/s | 2,818-2,831 tok/s | 218 GB |
| defaults, 59 CPU threads, `--kv-resident all` | 15,264 MiB | 68.7-76.9 (71.8) tok/s | 63.2-75.2 tok/s | 2,833-2,859 tok/s | 226 GB |

The bus bytes are every expert byte the server copied to the GPU over its ten requests. The rows
with 59 CPU threads (the pool's size before it took half the CPUs) ran in one sitting with the
baseline; the defaults ran about an hour later on the same host. The defaults copy a quarter of the baseline MTP row's bytes and decode the
short prompts 7.8% faster on its mean, with overlapping ranges; streamed and resident KV decode
alike at this context. Before the prefill buffers became cache slots the 59-thread defaults' cache
held 14,776 MiB and decoded the short prompts at 64.9-72.0 (68.3) tok/s.

An Nsight Systems trace of one 256-token code answer shows where the step goes instead. With the
defaults (then a 59-thread CPU pool) the GPU spent 39% of the answer computing, 38% in the kernels
that wait for the host's expert service (the missing experts' copies and the CPU's products) and
23% idle, and the copies took 23.8 GB; the baseline's MTP row spent 41%, 38% and 21%, with
42.5 GB of copies.

At a 458,752-position context, the same two short prompts and a 136,077-token document once,
one server each: the baseline keeps every layer's KV on the device and has 4,589 MiB left for
experts; the defaults keep the 12 sparse-attention layers' KV in pinned host memory (11,648 MiB)
with 832 MiB of their blocks on the device, and the cache takes 14,643 MiB.

| Build | Expert cache | Decode, code / prose | Decode after 136,077 tokens | Prefill |
|---|---:|---|---|---|
| baseline | 4,589 MiB | 39.2 / 43.0 tok/s | 37.7 tok/s | 2,612 tok/s |
| defaults, 59 CPU threads, `--kv-resident all` | 4,755 MiB | 39.0 / 31.3 tok/s | 34.7 tok/s | 2,548 tok/s |
| defaults, 59 CPU threads | 14,643 MiB | 70.0 / 67.2 tok/s | 62.3 tok/s | 2,700 tok/s |
| defaults | 14,643 MiB | 70.3 / 67.3 tok/s | 67.6 tok/s | 2,708 tok/s |

The baseline's and the defaults' answers part after a few tokens to a few hundred. Since the CPU's
products of K-quant, Q4_0 and Q5_0 blocks were made equal to the GPU's, the GPU's vector kernels
round each step of those slices' products, the one change to the GPU arithmetic of this release's
decode, which keeps 177 tensors in Q4_K, Q5_K and Q6_K; prompt chunks run the matrix kernels, which
did not change. The defaults' configurations (with and without lent buffers, 30 or 59 CPU threads,
streamed or resident KV) give each other's answers token for token with equal log probabilities, and
the 40 KB perplexity slice scores 1.980071 on both builds.

### The CPU share on one RTX 4090

The RTX 4090 host of the previous section, servers pinned to the GPU's NUMA node, the IQ3_S release
at a 65,536-position context with its other defaults, 2026-10-20. Three prompts (a Python LRU
cache, the blue sky, the history of the Great Wall in Chinese) ran twice per server with 256 greedy
output tokens, in two rounds whose server order rotates: 12 answers per row.

| `--expert-dma-share`, `--expert-cpu-threads` | Decode, tok/s (range, mean) | Misses on the CPU | Bus bytes per token |
|---|---|---:|---:|
| 1, the GPU only | 62.7-75.2, 68.4 | — | 172.5 MB |
| `auto`, 59 threads | 64.3-78.6, 71.1 | 37.3% | 85.8 MB |
| `auto`, 16 threads | 65.4-82.8, 74.2 | 29.9% | 102.4 MB |

Every answer with a CPU share has the GPU-only answer's tokens and log probabilities. The bus bytes
are every expert byte the server copied, prompt chunks included, over the tokens it generated. An
expert the CPU computes takes no slot and crosses no bus, so the share halves the bytes; decode
gains less, 4% with 59 threads and 8% with 16: the bus no longer bounds a step on this host. With
59 threads the CPU took a larger share of the misses and still decoded slower than with 16 in 11 of
the 12 pairs of answers. A second sweep (the same three prompts once per server, two rounds) decoded
at a mean of 72.5 tok/s with 8 threads, 74.4 with 16, 74.3 with 24, 73.4 with 32 and 71.3 with 59,
every answer equal; the default pool takes half the process's CPUs (30 here). Spinning on all 61
CPUs of the container's quota, the pool had the process throttled in 208 of 211 scheduling periods
while it decoded.

A second RTX 4090 rental with a 30-CPU quota (the same release and context, 2026-10-20, a later
build) answered the Python and blue-sky prompts twice and a 31,865-token prompt once per server:

| `--expert-cpu-threads` | Decode, tok/s: Python, blue sky, 32K prompt, Python, blue sky | Throttled periods |
|---|---|---:|
| 8 | 81.8, 76.4, 70.4, 82.0, 76.4 | 4 of 291 |
| 15 (the default here) | 84.8, 79.5, 75.2, 84.5, 84.0 | 3 of 278 |
| 22 | 91.3, 82.8, 77.4, 91.4, 87.0 | 4 of 270 |
| 29 | 92.3, 85.2, 76.5, 92.6, 86.7 | 13 of 271 |

Every answer was equal. Here more threads decoded 3-8% faster at 22 than at the default, where the
first host gained nothing past 16; the default stays at half the CPUs, and `--expert-cpu-threads`
tunes a host.

### The expert tier's paced rounds on one RTX 4090

One RTX 4090 with a Ryzen 9 9950X (32 CPUs, the default 15-thread pool), the IQ3_S release at a
65,536-position context with its other defaults, 2026-10-20: one server per `--kv-dtype` format and
build, the Python LRU cache and blue-sky prompts twice and the 31,865-token prompt once, 256 greedy
output tokens. Starting a round's swaps a quarter per pass instead of all after the round's pass
([the expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)) cut the GPU's wait for the first layer's misses from 2.6 to
0.9 ms a step and decoded faster with every format:

| `--kv-dtype` | bf16 | int8 | fp8 | k8v4 | nvfp4 | rk8v4 | rk4v4 | rk4v4-e8 | rk2v4-e8 |
|---|---|---|---|---|---|---|---|---|---|
| Decode, whole round / paced, tok/s | 86.7 / 91.8 | 88.9 / 93.0 | 85.3 / 92.4 | 90.8 / 95.3 | 86.8 / 92.8 | 92.7 / 94.6 | 89.0 / 97.2 | 88.1 / 93.6 | 75.6 / 82.9 |
| Paced / whole round, geometric mean | 1.058 | 1.045 | 1.083 | 1.049 | 1.068 | 1.018 | 1.093 | 1.063 | 1.096 |

Over the 45 pairs of answers the paced build decoded 0.970-1.144 times as fast, 1.064 on the
geometric mean; three pairs (two rk8v4 and one int8 blue-sky answer) were slower. Every answer had
the same tokens.

On the same host `auto` had read the CPU's gate and up time as nearly zero in about two of five
calls: the CPU pool's calling thread could return before the last job's thread stamped its end, and
read the previous phase's stamp. With the stamp in place before the pool returns, the same 45 pairs
decoded 0.985-1.128 times as fast, 1.031 on the geometric mean; per format 0.990 (rk4v4, all five
pairs slower by 0.2-1.5%) to 1.068 (k8v4). Every answer had the same tokens.

### Weight read-ahead

A decode call reads each layer's weights into the card's L2 cache ahead of the kernels that take
them, as [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead) does on a card whose L2 cache holds
16 MiB or more; with host or disk experts, in calls of one token. The GSQ-RCO Coder IQ1_M release
with the IQ4_NL table on one RTX 5090 at 600 W (driver 595.91.07, Ryzen 7 7700; CUDA 13.4, the
build for `75;80;86;89;120a`, 2026-12-07), the build before and this one in turn, a two-turn
coding chat of 256 greedy tokens a turn, tok/s of the first and the second turn:

| Experts | Drafts | Before | Now |
|---|---|---:|---:|
| host | none | 164.7 / 165.3 | 178.4 / 178.1 |
| host | automatic MTP | 294.2 / 276.2 | 294.4 / 276.3 |
| disk | none | 98.3 / 129.2 | 106.5 / 140.6 |

Every answer had the tokens of the build before. With 16 slots, host experts, INT8 KV and no
drafts, 1, 2, 4 and 8 requests ran at 138.1, 201.3, 268.9 and 333.3 tok/s before and at 144.7,
198.8, 272.7 and 358.2 now; over six passes of 1,024 tokens two requests averaged 200.2 and 203.1.
After a 6,500-token prompt the two turns (192 tokens each, with logprobs) decoded at 155.6 / 157.5
before and 169.5 / 170.4 now, with the same tokens and logprobs. `ninfer-perplexity` on the first
40 KB of `wikitext/00.txt` (9,234 tokens, INT8 KV) gives 4.217452 with host experts and with disk
experts, the value before.

A call of several tokens keeps the copy engine for its misses and reads nothing ahead: with the
lanes in every call up to eight tokens, MTP rounds ran at 292.5 / 274.9 tok/s against 294.4 / 276.2
before, and with the copy kernel in calls of two tokens two requests averaged 197.4 against 203.1.

### MTP

The Q2_0 release with Unsloth's `shared-Q8_0` MTP block, converted into one file with its
table, on two RTX 3090s (350 W, PCIe 4.0 x16, one GPU per socket of an EPYC 7663 host with 629 GB
of RAM, no peer access), 2026-10-07: greedy decoding of a 117-token answer to a 37-token coding
prompt, two runs each. Every speculative output is the plain decode's, token for token.

| Placement | Drafts | Decode | Drafts accepted | Tokens a round |
|---|---:|---:|---:|---:|
| 2× RTX 3090, experts on the GPUs | none | 92.9-93.0 tok/s | | |
| 2× RTX 3090, experts on the GPUs | 1 | 130.1-130.9 tok/s | 96.6% | 1.97 |
| 2× RTX 3090, experts on the GPUs | 2 | 150.3-150.5 tok/s | 91.5% | 2.83 |
| 2× RTX 3090, experts on the GPUs | 3 | 167.8-171.0 tok/s | 95.6% | 3.87 |
| 2× RTX 3090, experts on the GPUs | 4 | 171.9-173.6 tok/s | 91.0% | 4.64 |
| RTX 3090, experts in pinned host memory | none | 39.3-44.1 tok/s | | |
| RTX 3090, experts in pinned host memory | 3 | 47.4-49.4 tok/s | 95.6% | 3.87 |

Coding answers are what MTP drafts best; a prose answer (80 tokens on the water cycle) keeps 38.6%
of three drafts, 2.16 tokens a round, and decodes at 91.6 tok/s, no faster than without drafts.
With host experts a verification's four columns route to up to four times as many experts, each
missing one crossing the bus, so three drafts gained about 12% here; after the October 9
host-expert work three drafts decode 90-123 tok/s against 87-94 plain (table above).

### Media conversations on one RTX 4090

One RTX 4090 (480 W) in a Vast container with an EPYC 7713 ran the Q2_0 release with its table and
`--vision` through `ninfer-serve`, 2026-11-07: host experts, one request at a time, the release's
DFlash2 drafts (the default), a four-turn chat whose system text is the first 24,000 characters of
the WikiText stream, a 768x512 image in the first and third user turns, greedy answers of up to 128
tokens with thinking off, each turn sending the whole history again; then a conversation with the
same system text and another question, and a text conversation with characters 30,000-54,000.
Three starts of each build, interleaved: before media prompts were cached (`d6a658b8a`), the first
build that cached them (`0c08dfefd`), and `e38464e9b`, whose first step passes the system text's end.
The client sent each request as soon as the last answer came:

| Turn | Prompt tokens | `d6a658b8a` | `0c08dfefd`: reused, prefill | `e38464e9b` |
|---|---:|---:|---:|---:|
| 1, image | 5,831 | 1.55-1.67 s | 0, 2.82-3.17 s | 1.60-1.76 s |
| 2 | 5,985 | 1.35-1.38 s | 5,958, 0.11-0.15 s | 0.12-0.14 s |
| 3, image | 6,422-6,434 | 1.45 s | 6,006, 1.03-1.31 s | 1.03-1.15 s |
| 4 | 6,572-6,586 | 1.48-1.52 s | 6,548, 0.10-0.12 s | 0.11-0.12 s |
| Same system text | 5,441 | 1.32-1.34 s | 5,417, 0.66-0.88 s | 0.75-0.78 s |

The four turns prefilled in 5.86-6.03 s, 4.07-4.64 s and 2.87-3.14 s. In `0c08dfefd` the first
turn's step ended at the system text, whose state the store keeps for the next conversation, and
the image and question after it were a second pass, which with host experts copied the experts
again; here one span runs both sides and keeps the state at the system text's end as it passes. The
third turn's 416 new tokens still take one pass that copies the experts. `e38464e9b`'s answers are
`0c08dfefd`'s; `d6a658b8a`'s differ from the first turn on, since its media prompts did not end
steps at the cache's frontiers (the end of the system text and of the last user message).

The text conversation's first turn (6,383 tokens, nothing reused, the same answer in all three
builds) took 1.60-1.63 s in `d6a658b8a` and 2.57-2.77 s in the later two. The earlier conversations'
images had taken the host pages pinned at startup (about 1.9 GB here), so storing the next images
pinned more pages while the request waited; run before the media conversation, it took 1.72-1.89 s
in all three (one start each). The store pinned pages only until it held its budget (8 GiB by
default) and reused them after; `d6a658b8a` stored no media images. No request left the Engine the
50 ms of idle time after which these builds pinned free pages back on native Linux. Later builds pin
in the background, and the store holds what its images need
([context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html)). Windows and WSL2
pin pages on demand to leave shared GPU memory available for inference.

Another RTX 4090 (450 W) host with an EPYC 9334 ran the same chat on 2026-11-08 against
`e38464e9b` and the next build, which pinned free pages back while it was idle, with the client
pausing before each request after the first; three starts of each build, interleaved, the server on
the GPU's NUMA node (`taskset`). Prompt times as the server reports them, `e38464e9b` / that build:

| Client pause | 0 | 0.1 s | 3 s |
|---|---:|---:|---:|
| Text conversation, turn 1 | 2.10-2.21 / 2.14-2.17 s | 2.07-2.10 / 2.06-2.07 s | 2.06-2.08 / 1.49-1.50 s |
| Text conversation, turn 2 | 0.25-0.30 / 0.29-0.30 s | 0.26 / 0.24-0.25 s | 0.26-0.27 / 0.09-0.10 s |
| Same system text | 0.43-0.45 / 0.43 s | 0.42-0.44 / 0.27-0.28 s | 0.42-0.45 / 0.13 s |
| Media turns 2 and 4, client's wall time | 0.23, 0.43-0.44 / 0.23, 0.43-0.44 s | 0.23-0.24, 0.43-0.45 / 0.25-0.26, 0.46 s | 0.24, 0.45 / 0.24-0.25, 0.44-0.45 s |

With 3 s pauses the free pages were pinned back before each request, so storing images no longer
pinned pages while a request waited: the text conversation's first turn took less than it takes as
the first request after startup (1.61-1.62 s in both builds, two starts with the text conversation
first). With 0.1 s pauses about one chunk was pinned before the next request came, and a short turn
that came during a chunk waited for it, up to 30 ms. Without pauses both builds took the same times.
A 64 MiB chunk pinned in 32 ms on this host (median of 24, at most 35 ms; 128 MiB took 61 ms). Both
builds gave the same answers in every turn. The later build decoded at 0.999-1.008 of `e38464e9b`'s rate
a turn without pauses, 0.986-0.998 with 0.1 s pauses and 0.980-1.023 with 3 s pauses (geomeans
1.003, 0.992 and 0.999); it pinned nothing while a request ran.

With `--spec mtp --draft-tokens 3` the media requests draft. They decoded the four answers at 135.7,
178.5, 118.6 and 163.7 tok/s, against 70.9, 88.4, 87.6 and 99.2 with `--spec none`, the same tokens
(the media cache's first build, one start each, on an earlier rental of the same kind). Without
drafts the three builds decode at the same rate: over the chat above and the same chat without its
system text, two starts each with `--spec none`, 78.7, 79.9 and 81.6 tok/s, and `d6a658b8a` with
`--spec mtp` (which did not draft media requests there) 77.3; `e38464e9b` against `0c08dfefd`, with
the same answers, 0.90-1.10 a turn. With DFlash2 drafts it decoded the table's answers at 0.78-1.21
of `0c08dfefd`'s rate a turn, 1.3% and 0.4% below it overall in two sets of three starts; the second
window of DFlash2 features that a span keeps for one sequence takes 50 MiB of workspace and left the
expert cache 89 MiB smaller.

### Hyper-connections in Q8_0

The hyper-connection projections (97 down/up pairs and 96 inject matrices) are stored as ggml Q8_0,
0.67 GB instead of 1.27 GB in BF16. On the rented RTX 3090 of the tier measurements, plain decode
went from 81.3-93.6 to 84.5-97.7 tok/s and decode with three MTP drafts from 84.5-114.4 to 83.0-120.4.
Up to eight tokens the kernels decode the weights to exact FP32 values; wider calls round them to
BF16 for the tensor-core products
([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#prompt-attention-on-tensor-cores)). For target decoding and verification calls of up to eight tokens,
the device profile selects the [hyper-connection schedule](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) at width
one. This keeps the order of the sums when the batch or draft count changes.
For each group of four FP32 values in stream normalization, the kernel rounds the
square of the second value first. It adds the other squares with fused multiply-adds
in the order first, third, fourth. This fixes which product rounds before the first
addition across CUDA compiler versions.

Perplexity with host experts (4,096-token windows advancing by 2,048, int8 KV):

| Corpus | BF16 | Q8_0 | Change |
|---|---:|---:|---:|
| `perplexity-1m` | 3.93783 | 3.93842 | +0.015% |
| `perplexity-heldout-2026-09` | 4.69573 | 4.69673 | +0.021% |

### Prompt attention on tensor cores

The sparse attention Op at 1,024 queries over 2,051 positions (the first query at position 16,384),
the SIMT kernel's time over the tensor-core kernel's, 2026-11-23:

| KV format | RTX PRO 4500 Blackwell | RTX 3090 | RTX 2080 Ti |
|---|---:|---:|---:|
| `bf16` | 3.15 | 2.76 | 0.32 |
| `fp16` | 2.01 | 1.67 | 1.21 |
| `bf16p` | 1.46 | 1.18 | 0.20 |
| `int8` | 1.19 | 0.94 | 1.73 |
| `rk8v4` | 1.18 | 0.95 | 1.40 |
| `fp8` | 1.36 | 0.99 | 1.56 |
| `k8v4` | 1.34 | 0.99 | 1.53 |
| `nvfp4` | 1.30 | 1.07 | 1.57 |
| `rk4v4` | 1.17 | 1.04 | 1.48 |
| `rk4v4-e8` | 1.17 | 1.04 | 1.50 |
| `rk2v4-e8` | 1.07 | 1.07 | 1.53 |

The engine runs the tensor-core kernel where the column is above 1: Blackwell in every format,
Ampere and Ada in all but the four 8-bit-key formats, Turing in all but `bf16` and `bf16p`. From
Ampere on `int8` has a tensor-core kernel of its own
([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#prompt-attention-on-tensor-cores)), which the table does not
include. The Turing column is an Op result only: no Flash-Next prompt was timed on a Turing card.

The IQ3_S release with host experts (`ninfer-serve --expert-residency host --max-context 65536
--spec none`), one request with a 31,867-token and one with a 5,468-token prompt, prefill in
tokens/s, one to five runs each:

| GPU | KV | 31,867 tokens, SIMT | tensor cores | 5,468 tokens, SIMT | tensor cores |
|---|---|---:|---:|---:|---:|
| RTX 3090 (Xeon W-2170B) | `bf16` | 2,128-2,156 | 2,504-2,514 | 1,464-1,589 | 1,455-1,573 |
| RTX PRO 4500 Blackwell | `bf16` | 2,708-2,867 | 3,339-3,384 | 2,159-2,314 | 2,339-2,889 |
| RTX PRO 4500 Blackwell | `int8` | 2,771 | 2,855 | 2,578 | 2,647 |
| RTX 4090 (EPYC 7B13) | `bf16` | 3,899-4,276 | 4,832-4,945 | 2,407-2,922 | 2,372-2,868 |
| RTX 4090 (EPYC 7B13) | `rk4v4` | 4,190 | 4,284 | 2,904 | 2,903 |

A 5,468-token prompt spends little of its time in attention, so its spread is the host's. The
32K answers have the same tokens; some 4K answers differ in later tokens.

The tensor-core outputs are not the SIMT kernel's bits, so a later layer's indexer can select other
blocks. Perplexity of the first 40 KB of WikiText (9,234 tokens, host experts) on the RTX 3090,
mean NLL: `bf16` 0.683973 with the SIMT kernel, 0.689371 (+0.79%) with the tensor-core kernel;
an earlier form that took the probabilities in two BF16 parts gave 0.678268 (-0.83%). The next
120 KB of the same file (28,977 tokens) on the RTX 4090: 1.292431 with the SIMT kernel, 1.296269
(+0.30%) with the tensor-core kernel. A run that computed the tensor-core outputs and then
overwrote them with the SIMT kernel's gave 0.683973, so the kernel changes nothing but its outputs.

### Against llama.cpp

llama.cpp runs the same GGUFs with the experts on the CPU (`--n-cpu-moe 48`). On the IQ3_S host
above (23 threads) llama-bench gives 29.6 tok/s decode (tg128) and 312 tok/s prefill (pp512) for
IQ3_S, and 12.7 and 368 tok/s for Q2_0; the Q2_0 RTX 3090 host (32 threads) gave 11.2 and 267
tok/s for Q2_0. Its speed follows the host CPU, and its Q2_0 CPU path is the slower one.

Perplexity agrees with llama.cpp: over the first 72 KB of the WikiText sample in
`eval/corpora/perplexity-1m`, 2,560-token windows advancing by 1,024 targets (llama.cpp's
`--ppl-stride 1024 -c 2048`, which widens the window to 2,560), the fourteen windows both evaluate
identically (14,336 targets) give, with a BF16 KV cache in both:

| Release | NInfer | llama.cpp | Window by window |
|---|---:|---:|---|
| Q2_0 | 2.6579 | 2.6502 | -0.014 to +0.016 nats |
| IQ3_S | 2.1317 | 2.1278 | -0.022 to +0.016 nats |

Q2_0 read 2.6558 on the RTX 3090 before wide MoE calls moved to ggml's matrix kernel and wide
hyper-connection reads to BF16 GEMMs. On an L40S the four combinations of the two changes give
2.6489 (both, today's kernels), 2.6494 (the matrix kernel alone), 2.6495 (neither) and 2.6555 (the
GEMMs alone): rounding-order differences within 0.25% that move with the kernel mix and the GPU,
not a loss from either change.

The two agree as closely deep into a long context. On the four PG-19 streams of `perplexity-1m`
joined (261,412 tokens), 65,536-token windows advancing by 32,768 targets (llama.cpp's
`--ppl-stride 32768 -c 49152`) score only the last 32,768 positions of each window, all of them
far past the 2,051 below which the sparse layers attend densely. The five windows both evaluate
identically (163,840 targets), on two RTX 5090s with a BF16 KV cache:

| Window | NInfer | llama.cpp | Difference |
|---|---:|---:|---:|
| 1 | 7.6956 | 7.6874 | +0.0011 nats |
| 2 | 8.9497 | 8.9476 | +0.0002 nats |
| 3 | 9.8699 | 9.8700 | 0.0000 nats |
| 4 | 9.0243 | 9.0153 | +0.0010 nats |
| 5 | 5.6261 | 5.6275 | -0.0002 nats |
| All five | 8.0834 | 8.0802 | +0.0004 nats |

NInfer is the CUDA 12.9 `120a` build that served the evaluation below, llama.cpp `a7fb71f` with
CUDA 12.9 and every layer on the GPUs (2026-10-06). llama.cpp's window values come from its
running perplexity, printed to four decimals, so they are good to about 0.0003 nats. Perplexity
runs prompt passes only; the decode steps that wrote the evaluation's answers are not part of it.

### Reasoning benchmarks

Accuracy on the two reasoning benchmarks of the GSQ-RCO card that EvalScope scores without a code
sandbox, for the Q2_0 release with its table, every expert on two RTX 5090s (`--devices 0,1`), a
BF16 KV cache and six requests at a time: thinking on, temperature 1.0, top-p 0.95, top-k 20 and
one sampled run as in the Qwen3.8-27B campaigns, but at most 106,000 output tokens, what six
sequences hold on the two cards beside the weights
([`eval/configs/qwen3_8_flash_next_reasoning.yaml`](../eval/configs/qwen3_8_flash_next_reasoning.yaml),
2026-10-05). The answers cut at that limit were then continued from where they stopped up to the
27B campaigns' budgets, 122,880 output tokens for AIME and 245,760 for GPQA:

| Benchmark | NInfer, 106,000 tokens | Cut there | NInfer, 27B budgets | Q2_0, model card | BF16, model card |
|---|---:|---:|---:|---:|---:|
| AIME 2025 | 93.33 (28/30) | 1 | 93.33 (28/30) | 96.67 | 100.00 |
| GPQA-Diamond | 84.34 (167/198) | 10 | 86.36 (171/198) | 89.39 | 91.92 |

The card does not state its sampling, output limit or number of runs. A cut answer has given no
answer and counts as wrong; of the answers that finished within 106,000 tokens, 28 of 29 (AIME)
and 167 of 188 (GPQA) are right. One run of GPQA-Diamond's 198 questions has a standard error of
about 2.6 points, so the 106,000-token score sits two standard errors below the card. Nine of the
ten cut GPQA answers were still reasoning coherently at the limit and one was repeating a codon of
its question's DNA sequence; the cut AIME answer was still calculating. Continued by the same server
binary with the same sampling (the request's rendered chat prompt and the reasoning so far, sent as
a raw prompt; EvalScope's own answer extraction scores the result), four of the ten GPQA answers
came out right and four wrong, and two ran out without an answer, one still reasoning at 245,760
tokens and the looping one at the server's 247,000-token context; the AIME answer reached 122,880
still calculating. With those budgets GPQA-Diamond sits 3.0 points below the card, about 1.2
standard errors.

The answers are long: AIME 2025's averaged 26,100 output tokens (median 13,700), GPQA-Diamond's
23,200 (median 9,100), and 27 GPQA answers ran past 65,536. The run took 7 h 44 min (AIME
1 h 12 min, GPQA 6 h 33 min): 5.37 million output tokens at 193 tokens per second across the six
requests. The server was a `120a` build of `3e842a91` with CUDA 12.9, from before `120a` builds
moved to CUDA 13.1; the kernels 12.9 was found to miscompile serve an NVFP4 KV cache, which this
run did not use, and the same binary's prompt passes match llama.cpp over the long windows above.
