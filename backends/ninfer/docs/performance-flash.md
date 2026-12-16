# Flash-Next and Edge0 results

Compare expert placements and prompt lengths.

[Compare measurement methods](https://iamwavecut.github.io/ninfer-all/docs/performance.html#measurement-methods) · [GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards)

## Qwen3.8-Flash-Next

### Expert placements

Greedy, one request. Decode is measured over a short answer (78 tokens for Q2_0, 81 to 87 for
IQ3_S) and over the first tokens after a 4,463-token prompt; prefill is that prompt. Host memory
is the process's peak resident set, device memory the most `nvidia-smi` showed. The host-memory
and disk rows of one card use its free memory as the expert cache. The single RTX 5090, RTX 4090
and RTX 3090 rows are the generate test of October 26 in 512-token prefill chunks (with host or disk
experts a span of eight chunks and a last chunk of 367 tokens), one run each;
the others come from builds of October 5 and 6, where a range is two runs
([hosts and builds](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#expert-placements)).

| Card | Release | Experts | Device memory | Host memory | Decode, short answer | Decode after 4,463 tokens | Prefill |
|---|---|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 | Q2_0 | on the GPU | 37.7 GiB | 0.8 GiB | 136.0-139.7 | 160.7-162.6 | 2,925-2,952 |
| RTX PRO 6000 | IQ3_S | on the GPU | 53.7 GiB | 1.0 GiB | 123.8-125.9 | 146.8-146.9 | 2,540-2,541 |
| RTX PRO 6000 | Q2_0 | pinned host memory | 38.5 GiB | 34.0 GB | 54.8-55.0 | 67.7-70.0 | 1,296-1,297 |
| RTX PRO 6000 | IQ3_S | pinned host memory | 55.0 GiB | 50.3 GB | 29.3 | 31.2 | 803 |
| RTX PRO 6000 | Q2_0 | disk, in the page cache | 93.6 GiB | 1.0 GiB | 75.9 | 115.8 | 2,024 |
| RTX PRO 6000 | IQ3_S | disk, in the page cache | 93.5 GiB | 1.2 GiB | 65.6 | 106.0 | 1,661 |
| RTX PRO 6000 | Q2_0 | disk, pages evicted every second | 93.5 GiB | 1.0 GiB | 35.1 | 87.1 | 1,000 |
| RTX PRO 6000 | IQ3_S | disk, pages evicted every second | 93.5 GiB | 1.2 GiB | 28.7 | 78.6 | 773 |
| 2× RTX 5090 | Q2_0 | on the GPUs | 18.8 + 19.6 GiB | 0.9 GiB | 136.1-136.3 | 157.0-157.2 | 3,807-3,811 |
| 2× RTX 5090 | IQ3_S | on the GPUs | 26.5 + 27.8 GiB | 1.0 GiB | 121.6-121.9 | 141.8-142.0 | 3,310-3,341 |
| RTX 5090 | Q2_0 | pinned host memory | 30.1 GiB | 33.3 GiB | 97.8 | 83.2 | 3,290 |
| RTX 5090 | IQ3_S | pinned host memory | 30.1 GiB | 48.7 GiB | 82.5 | 70.7 | 2,451 |
| RTX 5090 | Q2_0 | disk, in the page cache | 30.1 GiB | 1.7 GiB | 72.1 | 102.9 | 1,827 |
| RTX 5090 | IQ3_S | disk, in the page cache | 30.1 GiB | 2.0 GiB | 56.4 | 35.5 | 770 |
| RTX 5090 | Q2_0 | disk, pages evicted every second | 30.1 GiB | 1.7 GiB | 37.7 | 66.4 | 1,108 |
| RTX 5090 | IQ3_S | disk, pages evicted every second | 30.1 GiB | 2.0 GiB | 28.5 | 16.7 | 399 |
| 2× RTX 4090 | Q2_0 | on the GPUs | 18.5 + 19.4 GiB | 0.8 GiB | 92.6-100.7 | 116-120 | 3,482-3,734 |
| RTX 4090 | Q2_0 | pinned host memory | 22.1 GiB | 33.1 GiB | 73.9 | 66.9 | 1,801 |
| RTX 4090 | Q2_0 | disk, in the page cache | 22.1 GiB | 1.5 GiB | 46.5 | 42.5 | 1,144 |
| RTX 4090 | Q2_0 | disk, pages evicted every second | 22.1 GiB | 1.5 GiB | 21.0 | 14.6 | 558 |
| 2× RTX 3090 Ti | Q2_0 | on the GPUs | 18.4 + 19.4 GB | 0.7 GB | 90.2 | 107 | 1,504 |
| RTX 3090 | Q2_0 | pinned host memory | 22.2 GiB | 33.1 GiB | 39.1 | 45.7 | 663 |
| RTX 3090 | IQ3_S | pinned host memory | 22.2 GiB | 48.5 GiB | 27.1 | 33.1 | 438 |
| RTX 3090 | Q2_0 | disk, in the page cache | 22.1 GiB | 1.5 GiB | 27.8 | 27.5 | 503 |
| RTX 3090 | IQ3_S | disk, in the page cache | 22.1 GiB | 1.7 GiB | 17.4 | 13.7 | 256 |
| RTX 3090 | Q2_0 | disk, pages evicted every second | 22.1 GiB | 1.5 GiB | 19.7 | 14.4 | 474 |
| RTX 3090 | IQ3_S | disk, pages evicted every second | 22.1 GiB | 1.7 GiB | 12.3 | 6.0 | 179 |
| L40S (48 GB) | Coder IQ1_M | pinned host memory | | | 35 | | 1,648 |
| L40S (48 GB) | Coder IQ1_M | disk, in the page cache | | | 42 | | 1,938 |

The Coder IQ1_M rows are the 28.4 GiB model beside the shared n-gram table on one NVIDIA L40S (48 GB).
The host link carries host and disk experts: PCIe 5.0 x16 on the RTX 5090 hosts, 4.0 x16 on the
RTX PRO 6000 and RTX 4090 hosts, 3.0 x16 on the two-socket RTX 3090 host, whose rows ran pinned to
the GPU's NUMA node. With host or disk experts a prompt prefills in spans of up to eight chunks, so
a layer's missing experts cross the link once per span. From the CLI with its defaults, Q2_0 disk
experts in the page cache and a 7,680-token prompt, the RTX 5090 prefilled at 1,830 tok/s and
decoded the 16 tokens after it at 115 tok/s, against 450 and 32 when disk experts ran chunk by
chunk ([all three cards](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#expert-placements)).

Other cards ran the Q2_0 release from the CLI with other prompts, 128 generated tokens, a cold
expert cache, the files in the page cache (most or all of them on the 8 and 12 GB cards); prefill /
decode tok/s with the expert-cache hits:

| Card | Experts | Prompt | Prefill / decode | Hits |
|---|---|---:|---|---:|
| TITAN RTX, two | on the GPUs, two pipeline stages | 144 tokens | — / 76.0 | |
| TITAN RTX | pinned host memory | 144 tokens | — / 53.5 | 43.7% |
| TITAN RTX | disk | 144 tokens | — / 30.3 | 83.5% |
| Tesla V100 | pinned host memory | 66 tokens | 38.8 / 35.9 | 58.6% |
| Tesla V100 | disk | 66 tokens | 38.2 / 30.8 | 81.0% |
| RTX 3060 | pinned host memory | 69 / 2,273 tokens | 58.9 / 39.9; 569 / 38.2 | 51.3%; 26.4% |
| RTX 3060 | disk | 69 / 2,273 tokens | 37.9 / 23.5; 215 / 22.9 | 70.2%; 44.2% |
| RTX 3060 Ti | pinned host memory | 69 / 2,273 tokens | 73.3 / 33.0; 723 / 30.6 | 29.3%; 13.7% |
| RTX 3060 Ti | disk | 69 / 2,273 tokens | 52.8 / 17.6; 356 / 16.4 | 39.9%; 23.3% |

The RTX 3060 and 3060 Ti hold 4.9 to 5.3 GiB and 0.9 to 1.3 GiB of expert cache; their
host-memory rows peak at 32.7 GiB of RAM, their disk rows at 1.2 to 1.3 GiB.

### Long contexts with host experts on one RTX 4090

The IQ3_S release through `ninfer-serve` with host experts and its defaults (three MTP drafts, the
CPU share, the streamed sparse-attention KV), against commit `5ed86dff9` with three drafts and the
CPU share; 256 greedy tokens after short prompts and after a long document
([details](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#host-experts-and-long-contexts-on-one-rtx-4090)):

| Context | Build | Expert cache | Decode, short prompts | Decode after the document | Prefill |
|---:|---|---:|---|---|---:|
| 65,536 | `5ed86dff9` | 14,080 MiB | 66.5-77.1 | 66.5-75.0 (31,865 tokens) | 2,576-2,714 |
| 65,536 | defaults | 16,059 MiB | 72.6-82.5 | 66.0-79.0 (31,865 tokens) | 2,840 |
| 458,752 | `5ed86dff9`, no drafts | 4,589 MiB | 39.2-43.0 | 37.7 (136,077 tokens) | 2,612 |
| 458,752 | defaults | 14,643 MiB | 67.3-70.3 | 67.6 (136,077 tokens) | 2,708 |

The same release, context and prompts on a second RTX 4090 rental (a container with a 30-CPU
quota, pinned to the GPU's NUMA node), 2026-10-20, against `c04ea310` for every `--kv-dtype`;
decode in tok/s over the two short prompts answered twice and after the document, and its prefill,
as `c04ea310` / current:

| `--kv-dtype` | Decode, short prompts: `c04ea310` | current | Decode after the document | Prefill of the document |
|---|---|---|---|---|
| `bf16` | 78.0-82.6 | 78.9-86.1 | 72.8 / 74.4 | 2,861 / 3,736 |
| `int8` | 79.9-85.9 | 79.5-85.6 | 75.0 / 75.7 | 2,842 / 3,678 |
| `fp8` | 80.8-89.2 | 81.0-90.4 | 76.2 / 76.0 | 2,767 / 3,599 |
| `k8v4` | 83.0-90.4 | 81.5-91.8 | 75.9 / 77.6 | 2,778 / 3,562 |
| `nvfp4` | 76.3-84.0 | 75.9-87.8 | 72.7 / 77.0 | 2,774 / 3,546 |
| `rk8v4` | 82.6-95.9 | 80.7-93.9 | 74.9 / 77.9 | 2,858 / 3,704 |
| `rk4v4` | 80.4-89.1 | 83.5-91.6 | 74.3 / 78.9 | 2,835 / 3,667 |
| `rk4v4-e8` | 76.5-87.6 | 79.0-91.2 | 71.9 / 73.2 | 2,865 / 3,710 |
| `rk2v4-e8` | 69.1-74.4 | 69.2-73.3 | 60.2 / 60.9 | 2,829 / 3,667 |

Decode changed by 0.956-1.062 times over the 45 measurements (geometric mean 1.016), within the
spread of repeated runs; every answer equals `c04ea310`'s. The document prefilled 1.27-1.31 times
as fast (two prefill buffers by default), and the first token of a short prompt after it came in
0.45-0.71 s instead of 1.03-2.75 s (sequence images in pages pinned at startup). Startup took 0-2.9 s
longer, most of it pinning those pages; device memory was within 80 MiB.

### MTP

Two RTX 3090s (350 W), the Q2_0 release with Unsloth's `shared-Q8_0` MTP block, greedy decoding of
a 117-token answer to a 37-token coding prompt, two runs each; every speculative output is the
plain decode's, token for token:

| Placement | Drafts | Decode, tok/s | Drafts accepted | Tokens a round |
|---|---:|---:|---:|---:|
| 2× RTX 3090, experts on the GPUs | none | 92.9-93.0 | | |
| 2× RTX 3090, experts on the GPUs | 1 | 130.1-130.9 | 96.6% | 1.97 |
| 2× RTX 3090, experts on the GPUs | 2 | 150.3-150.5 | 91.5% | 2.83 |
| 2× RTX 3090, experts on the GPUs | 3 | 167.8-171.0 | 95.6% | 3.87 |
| 2× RTX 3090, experts on the GPUs | 4 | 171.9-173.6 | 91.0% | 4.64 |

A prose answer keeps 38.6% of three drafts and gains nothing.

### Serving with host experts on one RTX 3090

`ninfer-serve`, INT8 KV, an 8,192-position context, one request at a time; three prompts (Python
code, prose, Chinese) twice, 256 greedy tokens each; decode tok/s of the first / second run:

| Mode | Code | Prose | Chinese |
|---|---|---|---|
| no drafter | 87.3 / 92.3 | 93.7 / 94.3 | 93.4 / 94.3 |
| MTP 2 | 118.8 / 118.6 | 117.3 / 114.8 | 95.8 / 101.2 |
| MTP 3 | 121.2 / 122.6 | 117.7 / 111.1 | 90.0 / 94.6 |
| MTP 4 | 111.1 / 105.9 | 101.9 / 96.2 | 74.6 / 78.5 |
| disk experts, first run | 68.1 | 71.4 | |

### Up to 64 requests with host experts

`ninfer-serve --max-concurrency 64 --kv-dtype rk8v4 --expert-residency host --no-prefix-reuse --ngram-table <table>`, `serve_load.py --profile chat`: N
short-chat requests of 256 tokens arrive together, EOS ignored; tok/s while all N decode at once
(`steady_tps`).
A round of more than eight requests decodes without drafts; eight or fewer verify MTP drafts.

| Card | `--max-context` | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| A40, UD-IQ2_XS, IQ4_NL table | 2,048 | 153.2 | 167.8 | 197.1 | 215.6 | 230.5 |

At `--max-concurrency 8` eight requests decode 139.4 tok/s.

### Prompt spans with device experts

`ninfer-serve --max-concurrency 32 --max-context 2048 --kv-dtype bf16 --ngram-table <table>`, the
experts on the GPU, `serve_load.py --profile chat`: N short-chat requests of 256 tokens arrive
together, EOS ignored; the median first token, tok/s over the whole load (`aggregate_tps`) and while
all N decode at once (`steady_tps`). A40, GSQ-RCO Coder IQ1_M with the IQ4_NL table, November 28,
one run each. Before is `4d26602349`, whose prompt steps with device experts were one chunk each;
current packs the prompts' chunks into [spans](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution).

| N | Build | First token, ms | Aggregate | Steady |
|---:|---|---:|---:|---:|
| 8 | before | 1,249.5 | 141.24 | 153.24 |
| | current | 618.9 | 148.54 | 154.44 |
| 32 | before | 6,070.0 | 187.44 | 216.27 |
| | current | 2,767.1 | 204.96 | 218.88 |

### Quality

The first 72 KB of the WikiText sample in `perplexity-1m`, 2,560-token windows advancing by 1,024,
BF16 KV, the fourteen windows llama.cpp evaluates identically: Q2_0 2.6579 on an RTX 3090, 2.6489
on an L40S and 2.6509 on the Tesla V100 (llama.cpp 2.6502); IQ3_S 2.1317 (llama.cpp 2.1278). Over
five 65,536-token windows of PG-19 on two RTX 5090s: 8.0834 against llama.cpp's 8.0802. Host and
disk experts give the same perplexity on every card checked (2.6057 on the V100 over the first
40 KB, 2.53655 on the TITAN RTX over the first 40,000 bytes of `wikitext/00.txt`, INT8 KV).

## Looped Qwen3.8-Flash-Next

Jason Titus's [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#looped-qwen38-flash-next) (two passes over layers
16-31) on the UD-IQ2_XS artifact, two A40 (300 W), December 2, 2026. CLI, 256 greedy tokens after a
code prompt, decode in tok/s:

| Configuration | `T = 1` | `T = 2` |
|---|---:|---:|
| Tensor parallelism over two, device experts | 85.0 | 58.6 |
| Tensor parallelism, MTP 3 | 132.5 | 96.7 |
| Tensor parallelism, DFlash2 4 | 131.8 | 98.7 |
| Two pipeline stages, device experts | 67.9 | 48.0 |
| One A40, host experts, DFlash2 4 | 115.3 | 90.8 |

Perplexity, the reference slice, KV formats and memory are in
[the guide's measurements](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#flash-next-measurements).

## Edge0-145B and Edge0-120B

Every release on one A40, with each expert placement that fits it, with and without MTP, and against the publisher's engine: [Edge0 measurements](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#measurements).
