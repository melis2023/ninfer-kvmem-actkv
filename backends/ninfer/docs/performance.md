# Performance

Start with the [GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html) to check compatibility.
Choose a metric for your workload in the [eight-GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html).

- **Time to first token.** On the 32,768-token Qwen3.8 test, the RTX PRO 6000 Server Edition
  started the answer sooner than the RTX 5090. The [decode ranking](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts)
  reversed once generation began. For Qwen4, check the [file cache and run order](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#file-cache-and-run-order-on-the-rtx-3090-ti) before comparing first-token times.
- **Decode speed.** For one request on RTX 4090 and 5090, compare the [best median and peak](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks)
  at each prompt length. The fastest single answer can use a different drafter or n-gram table.
- **Qwen4 quality.** Prefer [BF16 in RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables) if it fits.
  Otherwise, use BF16 on disk. The [perplexity comparison](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality) uses the same
  two weight formats as the GeForce test and holds the GPU and table residency fixed.
- **Memory.** The RTX 5080 kept [Qwen4](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b) and [Inkling](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#inkling-2-mini)
  experts in host RAM. The GPU-only tables exclude these placements.

The [measurement reports](#measurement-pages) cover other builds, power limits, formats and concurrency levels.

| Reference | Use this page to |
|---|---|
| [Qwen4 results](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html) | Compare expert placement, context length and drafting. See also the [release checks](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html). |
| [Ternary Bonsai results](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html) | Compare generations 2 and 2.5 by card, context and drafter. |
| [Qwen results](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html) | Compare Qwen3.8 dense weights, loop adapters and Qwen3.6 MoE. |
| [Flash-Next and Edge0 results](https://iamwavecut.github.io/ninfer-all/docs/performance-flash.html) | Compare expert placements and prompt lengths. |
| [Muse Glimmer results](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#measurements) | Choose a draft width for one request or compare 1 to 64 clients on eight GPUs. |
| [Gemma and Flint results](https://iamwavecut.github.io/ninfer-all/docs/performance-gemma-flint.html) | Compare GPU throughput and context settings. |
| [DeepSeek and Inkling results](https://iamwavecut.github.io/ninfer-all/docs/performance-deepseek-inkling.html) | Compare server and Engine measurements under the stated conditions. |

## Measurement methods

In the [GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#reproduce-the-comparison), 512 and 32,768 count **input** tokens
after chat formatting. Each request generates 129 tokens. The first ends prefill, and the next
128 determine the decode rate. The tables give medians across three tasks.

The other reports use these methods.

- **Server**: `ninfer-serve` with one request at a time and
  [`tools/bench/refbench.py`](https://iamwavecut.github.io/ninfer-all/tools/bench/#reference-measurements-refbenchpy), greedy,
  thinking off. *Short chat* is the mean decode rate of five 512-token answers; a depth is a cold
  document of that many tokens followed by an answer of about 400 words; prompt time is the
  server's time to the first token.
- **Engine**: `ninfer_bench`, the Engine without HTTP. `pp512` is a 512-token prompt, `tg128` 128
  decoded tokens.
- **CLI**: one `ninfer` request; its summary gives the prompt and decode rates.

Numbers from different methods, hosts or builds are not read against each other as a benchmark.
Drafters are written as MTP or DFlash2 with their draft count; acceptance is accepted / drafted
drafts with the tokens committed per verify round in brackets.

## Cards

See [hosts and power limits](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#hardware) for the single-GPU comparison, from the Pascal P40 and Volta V100 to Blackwell.
The table below also lists configurations from other reports.

| Card | Memory | Build | Power limit | Measured on |
|---|---:|---|---|---|
| RTX PRO 6000 Blackwell Workstation Edition | 96 GB | `120a` | 600 W | [reference](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html), [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#measurements), [DeepSeek](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#measurements), [Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#prompt-length), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| RTX PRO 6000 Blackwell Server Edition | 96 GB | `120a` | 600 W | [Four models](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts), [GGUF across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html) |
| RTX 5090 | 32 GB | `120a` | 575 W; 450 W for the earlier IQ3_S test; 600 W boards for Flash-Next, Qwen4 and Muse Glimmer | [Qwen drafting](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks), [reference](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html), [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#measurements), [GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#measurements), [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#measurements), [DeepSeek](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#measurements), [GGUF across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html), [Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#prompt-length), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| RTX 5080 | 16 GB | `120a` | 360 W | [Four models](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), [WSL2](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5080-wsl2) |
| RTX 5070 Ti | 16 GB | `120a` | 300 W | [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-ti-windows-11), [Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-ti-ternary-bonsai-25) |
| RTX 5060 Ti, one, two and four | 16 GB each | `120a` | 180 W | [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5060-ti-two-and-four-cards), [GGUF across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html) |
| RTX 4090 | 24 GB | `89` | 450 W; 500 W boards for Flint | [Qwen drafting](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks), [reference](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html), [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#measurements), [GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#measurements), [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#measurements), [DeepSeek](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#measurements), [Looped DeepSeek](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#deepseek-v41-measurements), [field reports](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html), [GGUF across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html), [Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#prompt-length), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| L40S | 48 GB | `89` | 350 W | [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#measurements), [GGUF across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html) |
| A100-SXM4-80GB, A100-SXM4-40GB | 80 GB, 40 GB | `80` | 400 W | [GGUF across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html), [Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html) |
| A100-PCIE-40GB | 40 GB | `80` | 250 W | [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| A100-PCIE-80GB | 80 GB | `80` | 300 W | [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| RTX 3090 Ti | 24 GB | `86` | 450 W | [Four models](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html) |
| RTX 3090 Ti | 24 GB | `86` | 480 W | [December 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-3090-ti-2026-12.html) |
| RTX 3090 Ti, two | 24 GB each | `86` | | [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#measurements) |
| A40 | 48 GB | `86` | 300 W | [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#measurements), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#measurements), [Looped Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#flash-next-measurements) |
| RTX 3090 | 24 GB | `86` | 350 W baseline, 300 to 420 W across reports | [Four models](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts), [Reference tests](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements) and the model reports above, [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| RTX 3060 | 12 GB | `86`, the image | 170 W | [small cards](https://iamwavecut.github.io/ninfer-all/docs/performance/small-cards-2026-10.html) |
| RTX 3060 Ti | 8 GB | `86`, the image | 200 W | [small cards](https://iamwavecut.github.io/ninfer-all/docs/performance/small-cards-2026-10.html) |
| TITAN RTX | 24 GB | `75` | 280 W | [TITAN RTX](https://iamwavecut.github.io/ninfer-all/docs/performance/titan-rtx-2026-10.html) |
| Quadro RTX 6000 | 24 GB | `75` | 250 W; 260 W boards for Mistral 5 Nano and Muse Glimmer | [Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| RTX 2080 Ti | 11 GB | `75`, the image | 250 W | [small cards](https://iamwavecut.github.io/ninfer-all/docs/performance/small-cards-2026-10.html) |
| Tesla T10, two | 16 GB each | `75` | | [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#tesla-t10-two-cards) |
| Tesla V100-SXM2-16GB | 16 GB | `70` | 300 W | [Tesla V100](https://iamwavecut.github.io/ninfer-all/docs/performance/tesla-v100-2026-10.html) |
| Tesla V100-SXM2-32GB | 32 GB | `70` | 300 W default, 250 W in one Qwen4 test | [Four models at 300 W](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), [Qwen4 at 250 W](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-a-tesla-v100), [32 GB follow-up](https://iamwavecut.github.io/ninfer-all/docs/performance/tesla-v100-2026-10.html#follow-up-on-the-32-gb-and-16-gb-cards-15-16-october), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| Tesla P40 | 24 GB | `61` | 250 W | [Four models](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| Tesla V100-FHHL-16GB | 16 GB | `70` | 150 W | [Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html) |

## Weight loading

The loader uploads device weights in file order. For contiguous spans over 8 MiB it uses
up to four pinned 8 MiB buffers with at most two reads in flight. Host weights use up to
eight workers with 16 MiB blocks. Model probes share [parsed directories](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html)
within a process. The cache holds up to four entries. With the Qwen4-35B-A3B QUASAR IQ2_S
directory under four file names, process RSS rose from 7 MiB before the first open to
79 MiB after one entry and 158 MiB after four. These figures include memory the allocator
retained after the readers closed.

**Model switches.** On Linux with an RTX 3090, a Samsung 970 EVO (PCIe 3.0) and CUDA 13.4,
`serve --models-max 1` switched between two Qwen4-35B-A3B artifacts of 20.2 and 19.0 GiB.
Each switch measured a four-token request to the unloaded model after evicting both files
from the page cache. Each row covers eight switches in two passes in opposite orders.
Greedy output matched for three 96-token prompts per model. The two changes were measured
separately.

| Configuration | Median | Range |
|---|---:|---:|
| Four 64 MiB buffers, four reads, separate parses | 42.28 s | 41.28–43.34 s |
| Shared directory only | 37.62 s | 36.78–38.60 s |
| Four 8 MiB buffers and two reads only | 15.88 s | 15.64–16.10 s |

**Pinned host buffers.** For blocks of at least 64 MiB the allocator checks that every
visible device can read registered memory at its host address. It requests huge pages where
available, touches the new pages in parallel and registers the block for all devices.
It uses `cudaHostAlloc` for smaller blocks and when the mapping, registration or address
check fails. A late refusal incurs the first touch before the retry.

Other pinned blocks, the routed experts in host memory among them, request huge pages where
the IOMMU translates a visible device's DMA (`iommu_group/type` `DMA` or `DMA-FQ`).
There a device copy walks the block page by page: a 128 MiB registered buffer copied to an
RTX 3090 at 13.06 GB/s from 4 KiB pages and at 24.49 GB/s from huge pages (an i7-12700,
issue #1034). On a RunPod host with the IOMMU in identity mode (2x EPYC 7H12, RTX 3090,
PCIe 4.0 x16), both copied at 26.3 GB/s, and huge pages delayed the start: Flash-Next's
51.2 GiB of host weights took 19.3 s instead of 13.8 s while the kernel compacted memory for
them, with prompt and decode speeds within 5% at 4,096 and 65,017 tokens.

Behind an identity IOMMU a block requests huge pages only over the part that three quarters of
the free huge blocks cover (`/proc/buddyinfo`), counted on the NUMA nodes its threads may run
on, each node as many as the node with the fewest. Where those counts cannot be read (a Vast.ai
container refused `/proc/buddyinfo`), it requests none. On a RunPod host with an identity IOMMU (2x EPYC 7763,
RTX 4090, PCIe 4.0 x16), the first node held 111 GiB in free huge blocks and the second none:

| Qwen4-35B-A3B, `--expert-residency host` | Before | Huge pages over free blocks |
|---|---|---|
| Server on the first node: weights ready (19.3 GiB) | 3.4–3.5 s | 1.5 s |
| Server on the first node: engine ready | 6.6–6.7 s | 4.7–4.8 s |
| Server on both nodes, which asks for none: weights ready | 3.8–3.9 s | 3.7–3.9 s |

Each cell spans four starts on the first node and two on both, in alternating order; the
answers were identical, and the prompt (3,481–3,778 tok/s) and decode (343–362 tok/s) of a
4,150-token prompt stayed within one spread. A 16 GiB block touched from the second node's
CPUs took 1.23 and 8.88 s with huge pages against 1.55 and 1.56 s without, while the kernel
compacted memory for them.

On the RTX 3090 above, Qwen4-35B-A3B pins 3,630 MiB of streamed sparse-attention KV.
The contributor measured parallel first touch and registration without the huge-page hint
against b87bdbe. The median switch fell from 10.78 s (10.56–11.17 s) to 9.65 s
(9.46–9.73 s), with 16 switches per build in opposite orders. The median time from
weights ready to engine ready fell from 2.57 s to 1.65 s. Greedy output matched.

On a Ryzen 9 9950X3D with an RTX 4090, Debian 13 and CUDA 12.9.2, the initial
read-then-write first touch increased the median interval from weights ready to engine
ready from 2.05 to 2.18 s. A huge-page hint alone left it at 2.18 s. New mappings now
take a direct zero write on each page. Previously filled pages retain their bytes.

The router switched between Qwen4-35B-A3B UD-IQ4_XS and Swift IQ4_XS (20.2 GiB each),
with an external IQ4_NL table, context 163,840, two sequences, INT8 KV, vision on
and one model loaded. Times include a greedy chat request capped at four tokens.
Both builds used the same RTX 4090 profile. Each row covers four switches in opposite
orders, two per destination. Every response matched.

| Files | Allocation | Median s (range) | To Qwen4 s | To Swift s |
|---|---|---:|---:|---:|
| Cold files | `cudaHostAlloc` | 5.20 (4.94–5.46) | 4.97 | 5.42 |
| Cold files | First write and registration | 4.74 (4.52–4.98) | 4.52 | 4.96 |
| tmpfs | `cudaHostAlloc` | 4.58 (4.47–4.67) | 4.51 | 4.64 |
| tmpfs | First write and registration | 4.20 (4.06–4.85) | 4.14 | 4.52 |

Registration with a direct first write was faster for all four cold switches and three
of four on tmpfs. The other tmpfs switch to Swift took 0.24 s longer. In the cold run
the median interval from weights ready to engine ready fell from 2.05 to 1.74 s.

**Direct reads.** Two Linux hosts with an RTX 3090 at 300 W and CUDA 12.8 loaded one
contiguous 2 GiB BF16 tensor into each destination. Each pair of configurations used
the same file and build settings, with eight host workers and shared directories.
Times cover materialization through device synchronization, with four runs per configuration
in ABBA then BAAB order. Every byte matched the input. Values are medians and ranges in ms.

| Drive and destination | 64 MiB, four reads | 8 MiB, two reads |
|---|---:|---:|
| Samsung 990 PRO, GPU | 411 (410–415) | 325 (324–325) |
| Samsung 990 PRO, pinned RAM | 569 (565–571) | 568 (566–572) |
| Fanxiang S501Q, GPU | 1,249 (1,192–1,252) | 1,000 (999–1,047) |
| Fanxiang S501Q, pinned RAM | 1,234 (1,230–1,240) | 1,238 (1,225–1,266) |

Two host workers reduced the 970 EVO switch to 14.68 s (14.78 s including five switches
under CPU contention), but increased median pinned RAM load time by 14.2% on the 990 PRO
and 28.6% on the S501Q in separate paired tests.

**Tokenizer vocabularies.** The shared frontend keeps the last two inserted vocabularies
and copies of the three JSON assets used as their keys. Reusing an entry avoids parsing
and indexing the vocabulary. The [prompt runs](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#tokenization)
stay with each loaded tokenizer. They leave memory with its last copy.

On Debian 13 with a Ryzen 9 9950X3D, one RTX 4090 and CUDA 12.9.2, the router switched
between Qwen4-35B-A3B UD-IQ4_XS and Swift IQ4_XS. Their three tokenizer assets were
identical. The router kept one model loaded with context 163,840, two sequences, INT8 KV,
vision on and an external IQ4_NL table.

With cold files, reusing the vocabulary reduced median time before weight loading from
334 to 65 ms. Weight loading went from 2.17 to 2.46 s. Median request time increased
from 5.03 to 5.17 s over eight switches per build. On a separate RTX 3090 the contributor
also found no clear gain for the full switch. The benefit depends on the storage path.

With both files on tmpfs, all their pages were resident before each switch. The table
compares builds with the same RTX 4090 profile and four switches each in opposite orders.
Times include the full greedy request with a four-token cap. Every response matched.

| Files | Vocabulary | Median s (range) | To Qwen4 s | To Swift s |
|---|---|---:|---:|---:|
| tmpfs | Rebuild | 4.58 (4.47–4.67) | 4.51 | 4.64 |
| tmpfs | Reuse | 4.53 (4.52–4.55) | 4.54 | 4.53 |

With parallel pinning and direct first writes on the same host, adding vocabulary reuse
reduced the median from 4.74 to 4.67 s with cold files and from 4.20 to 4.08 s on tmpfs.
Seven of eight paired switches were faster. The other tmpfs switch took 14 ms longer.
The process retained two entries at most. With these identical assets it retained one.
After the last model unloaded on tmpfs, process RSS was 1,190–1,222 MiB with both
changes and 1,258–1,266 MiB with parallel pinning alone. These readings include memory
the allocator kept.

**Read-ahead.** With 64 MiB buffers on a Linux host with an RTX PRO 5000 at 300 W and CUDA 13.1, the server loaded
35.8 GiB for Qwen4-35B-A3B Q8_0 with an external IQ4_NL table. With sequential
reads, the weight phase took 8.1–9.3 s. With read-ahead it took 5.8–6.1 s.
Time from launch to server readiness averaged 15.64 → 12.88 s over four pairs
in opposite orders (ABBA then BAAB, 10.2–20.3% less time per pair). The first two
pairs used a prototype. The other two used four 64 MiB buffers (15.45 → 13.07 s).

All 72 paired greedy responses matched with two MTP drafts, INT8 KV and one
client. Device memory after each run was 38,742 MiB. Output rates including
prompt time moved in both directions (313.04–313.95 → 313.10–313.76 tokens/s).
The measurement covers one storage system and does not establish a generation speedup.

## Largest context

The largest `--max-context` (= `--kv-capacity`, one request) the server starts with, bisected in
4,096-token steps, with `--gdn-state-fp16` and `--rope-yarn` past 262,144; 1,048,576 is the
engine's ceiling, which the RTX PRO 6000 reaches in every configuration. On the 8 to 12 GB cards a
step also had to answer one request. Each cell gives the window without a drafter / with MTP 3 /
with DFlash2 5 (Ternary Bonsai 2.5 has no DFlash2 adapter):

| Model | KV | RTX PRO 6000 | RTX 5090 | RTX 4090 | RTX 3090 | Tesla V100 | RTX 3060 | RTX 2080 Ti | RTX 3060 Ti |
|---|---|---|---|---|---|---|---|---|---|
| Ternary Bonsai 2 27B | `rk8v4` | 1,048,576 / 1,048,576 / 1,048,576 | 974,848 / 884,736 / 872,448 | 655,360 / 585,728 / 548,864 | 663,552 / 589,824 / 557,056 | | | | |
| Ternary Bonsai 2 27B | `rk4v4` | 1,048,576 / 1,048,576 / 1,048,576 | 1,048,576 / 1,048,576 / 1,048,576 | 958,464 / 851,968 / 802,816 | 966,656 / 864,256 / 815,104 | 499,712 / 421,888 / 344,064 | 266,240 | 196,608 / 139,264 | 24,576 / does not fit |
| Ternary Bonsai 2 27B | `rk4v4-e8` | 1,048,576 | 1,048,576 | 958,464 | 966,656 | | | | |
| Ternary Bonsai 2 27B | `int8` | | | | | | | 102,400 | |
| Ternary Bonsai 2.5 27B PTQ1_0 | `rk8v4` | 1,048,576 / 1,048,576 | 1,019,904 / 937,984 | 700,416 / 634,880 | 708,608 / 643,072 | | | | |
| Ternary Bonsai 2.5 27B PTQ1_0 | `rk4v4` | 1,048,576 / 1,048,576 | 1,048,576 / 1,048,576 | 1,019,904 / 925,696 | 1,032,192 / 933,888 | | | | |
| Ternary Bonsai 2.5 27B PQ2_0 | `rk8v4` | 1,048,576 / 1,048,576 | 970,752 / 892,928 | 655,360 / 593,920 | 663,552 / 598,016 | | | | |
| Ternary Bonsai 2.5 27B PQ2_0 | `rk4v4` | 1,048,576 / 1,048,576 | 1,048,576 / 1,048,576 | 958,464 / 864,256 | 966,656 / 872,448 | | | | |
| Qwen3.8-27B | `rk8v4` | 1,048,576 / 1,048,576 / 1,048,576 | 598,016 / 524,288 / 454,656 | 278,528 / 221,184 / 131,072 | 286,720 / 249,856 / 176,128 | | | | |
| Qwen3.8-27B | `rk4v4` | 1,048,576 / 1,048,576 / 1,048,576 | 872,448 / 761,856 / 663,552 | 405,504 / 323,584 / 192,512 | 417,792 / 364,544 / 258,048 | | | | |
| Qwen3.8-27B | `rk4v4-e8` | 1,048,576 | 872,448 | 405,504 | 417,792 | | | | |
| Qwen3.8-27B IQ3_S | `rk8v4` | | | 413,696 (MTP 3) | | | | | |
| Qwen3.8-27B IQ3_S | `rk4v4` | | | | | 241,664 / 176,128 / 32,768 | 8,192 / does not fit | | |
| Gemma 4 26B-A4B Q4_0 | `bf16` | | | | | 61,440 / 28,672 (MTP 2) | | | |
| Gemma 4 31B Q4_0 | `bf16` | | | | 101,376 / 87,040 (MTP 2) | | | | |

The cells are the November 2026 build's except the Tesla V100 column, the RTX 3090's Qwen3.8-27B
cells, Qwen3.8-27B's RTX PRO 6000 cells, the drafter cells of the RTX 3060 and RTX 3060 Ti and the
Gemma 4 rows, which earlier builds measured; the rentals for a recheck had ended. Against the
September measurements of the RTX PRO 6000, 5090, 4090 and 3090 a window is 0 to 4,096 tokens
smaller without a drafter and 16,384 to 53,248 smaller with one; the cards measured in October
lose at most 4,096. Three changes since September hold the memory, measured on an RTX 4090 with
`rk8v4`:

- An explicit `--kv-capacity` leaves 64 MiB of each device free for the kernels CUDA loads at their
  first launch ([context and memory](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory)).
- Drafts go through the artifact's proposal head, 0.33 GiB of Qwen3.8-27B's weights and 0.16 GiB of
  Bonsai 2's; `--full-draft-head` omits it.
- N-gram copy drafting beside a drafter has graph sets of its own: the CUDA graph allowance is 236
  MiB instead of 86 with MTP 3 and 960 MiB instead of 480 with DFlash2 5; `--ngram-draft-tokens 0`
  omits it.

With `--full-draft-head --ngram-draft-tokens 0` Qwen3.8-27B starts on the RTX 4090 at September's
241,664 tokens with MTP 3 and 167,936 with DFlash2 5; Bonsai 2 falls 48 MiB (MTP 3) and 38 MiB
(DFlash2 5) short of its September windows, less than the 64 MiB reserve.

The Gemma 4 31B row was bisected in 1,024-token steps ([its section](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#gemma-4-31b)).
Gemma 4's windows at eight sequences on an RTX 3090 are in [its section](https://iamwavecut.github.io/ninfer-all/docs/performance-gemma-flint.html#gemma-4-26b-a4b). An RTX
5070 Ti that also drives a desktop started IQ3_S with `rk4v4-e8` at 122,880 tokens without a
drafter and 98,304 with MTP 3 ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-ti-windows-11)).

Filled to the window of the build that ran it, without a drafter (one request: a document with
three codes at 33, 66 and 90%, asked back in order); Ternary Bonsai 2 and Qwen3.8-27B ran on the
September build, whose windows were up to 4,096 tokens larger, and the RTX 3090's PQ2_0 row on the
November build before the 64 MiB reserve:

| Card | Model | KV | Tokens | Codes found | Prompt time | Decode after it, tok/s |
|---|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | Ternary Bonsai 2 27B | `rk4v4` | 1,048,576 | 2/3 | 910 s | 55.3 |
| RTX PRO 6000 | Ternary Bonsai 2.5 27B PTQ1_0 | `rk4v4` | 1,048,576 | 3/3 | 884 s | 53.7 |
| RTX PRO 6000 | Ternary Bonsai 2.5 27B PQ2_0 | `rk4v4` | 1,048,576 | 3/3 | 844 s | 51.8 |
| RTX PRO 6000 | Qwen3.8-27B | `rk4v4` | 1,048,576 | 2/3 | 999 s | 42.9 |
| RTX 5090 | Ternary Bonsai 2 27B | `rk4v4` | 1,048,576 | 2/3 | 937 s | 56.2 |
| RTX 5090 | Ternary Bonsai 2 27B | `rk8v4` | 978,944 | 3/3 | 772 s | 46.9 |
| RTX 5090 | Ternary Bonsai 2.5 27B PTQ1_0 | `rk4v4` | 1,048,576 | 3/3 | 876 s | 54.1 |
| RTX 5090 | Ternary Bonsai 2.5 27B PQ2_0 | `rk4v4` | 1,048,576 | 3/3 | 829 s | 52.2 |
| RTX 5090 | Qwen3.8-27B | `rk4v4` | 872,448 | 3/3 | 755 s | 47.6 |
| RTX 5090 | Qwen3.8-27B | `rk8v4` | 598,016 | 3/3 | 378 s | 49.1 |
| RTX 4090 | Ternary Bonsai 2 27B | `rk4v4` | 958,464 | 3/3 | 991 s | 30.9 |
| RTX 4090 | Ternary Bonsai 2 27B | `rk8v4` | 659,456 | 3/3 | 484 s | 32.9 |
| RTX 4090 | Ternary Bonsai 2.5 27B PTQ1_0 | `rk4v4` | 1,019,904 | 3/3 | 1,077 s | 30.1 |
| RTX 4090 | Ternary Bonsai 2.5 27B PQ2_0 | `rk4v4` | 958,464 | 3/3 | 914 s | 30.5 |
| RTX 4090 | Qwen3.8-27B | `rk4v4` | 405,504 | 3/3 | 293 s | 35.4 |
| RTX 4090 | Qwen3.8-27B | `rk8v4` | 278,528 | 3/3 | 166 s | 36.8 |
| RTX 3090 | Ternary Bonsai 2 27B | `rk4v4` | 970,752 | 3/3 | 2,359 s | 17.7 |
| RTX 3090 | Ternary Bonsai 2 27B | `rk8v4` | 663,552 | 3/3 | 1,137 s | 24.4 |
| RTX 3090 | Ternary Bonsai 2.5 27B PTQ1_0 | `rk4v4` | 1,032,192 | 3/3 | 2,435 s | 17.9 |
| RTX 3090 | Ternary Bonsai 2.5 27B PQ2_0 | `rk4v4` | 970,752 | 3/3 | 2,067 s | 18.5 |
| RTX 3090 | Qwen3.8-27B | `rk4v4` | 417,792 | 3/3 | 644 s | 23.8 |
| RTX 3090 | Qwen3.8-27B | `rk8v4` | 286,720 | 3/3 | 353 s | 31.0 |

At 1,048,576 tokens Ternary Bonsai 2 and Qwen3.8-27B miss the code at 90% on both cards, with
`--rope-yarn` and with plain RoPE alike; both Bonsai 2.5 artifacts find all three. Up to the
262,144-token window every card and KV format found all three codes
([needles](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html)).

## Measurement pages

| Page | What it measures | Hardware |
|---|---|---|
| [GPU comparison, December 2026](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html) | Time to first token, prefill, decode and draft acceptance on three tasks at two prompt lengths | Tesla P40 and V100, RTX 3090, 3090 Ti, 4090, 5080, 5090 and PRO 6000 Server Edition |
| [Reference measurements, September 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html) | Ternary Bonsai 2 27B and Qwen3.8-27B at full context: decode and prompt time by depth, drafters, largest context per card, needles, several requests at once, what the device profiles change, and the October re-check | RTX 3090, 4090, 5090, PRO 6000 |
| [Tesla V100, October 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/tesla-v100-2026-10.html) | a `70` build on 16 GB: what fits, engine and server rates of Ternary Bonsai 2, the Qwen3.8-27B releases, Flash-Next and Gemma 4, perplexity against other cards, llama.cpp on the same card | Tesla V100-SXM2-16GB |
| [TITAN RTX, October 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/titan-rtx-2026-10.html) | a `75` build on one and two 24 GB cards: every model's prompt and decode rates against an RTX 3090, drafters, KV formats, depth, Flash-Next and the 35B-A3B over two stages, the device profile, where the time goes, perplexity | TITAN RTX, RTX 3090 |
| [8, 11 and 12 GB cards, October 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/small-cards-2026-10.html) | the published image on small cards: which models load, CLI rates, the largest context, Flash-Next with host and disk experts | RTX 3060 Ti, RTX 2080 Ti, RTX 3060 |
| [RTX 4090 FP8 A8 prefill](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-4090-fp8-a8-2026-11.html) | Qwen3.8-27B-FP8 scoring with A16 and A8 on Linux, Windows reference rates and accuracy by domain | RTX 4090, 48 GB |
| [Ternary Bonsai 2.5, November 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html) | both artifacts (PTQ1_0 and PQ2_0) with PrismML's MTP head: decode and prompt time by depth, several requests at once, against Bonsai 2 and PrismML's llama.cpp fork, largest context and needles, perplexity, the PTQ1_0 kernels' timings, older cards | RTX PRO 6000, 5090, 4090, 3090, A100 40 GB, Quadro RTX 6000, Tesla V100-FHHL-16GB |
| [Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#measurements) | every expert placement of the GSQ-RCO releases, MTP, perplexity against llama.cpp, AIME and GPQA | RTX 3090, 3090 Ti, 4090, 5090, PRO 6000, L40S |
| [GGUF block formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#measurements) | the Qwen3.8-27B GSQ-RCO IQ3_S release against the official artifact: perplexity, reasoning benchmarks, speed | RTX 3090, 4090, 5090 |
| [Gemma 4 26B-A4B](https://iamwavecut.github.io/ninfer-all/docs/gemma-results.html#measurements) | against llama.cpp, KV formats, the assistant's drafts, parallel streams | RTX 3090 |
| [Muse Glimmer 1.5 30B](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#measurements) | [DFlash2 widths and cutoffs](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) at 4,097 and 64,000 tokens, [throughput and first-token latency](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#parallel-requests) for 1 to 64 clients | RTX PRO 6000 Workstation, RTX 5090, 4090, 3090, A100 PCIe, V100 SXM2, Quadro RTX 6000, Tesla P40 |
| [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements) | time to first token, prefill, decode and drafts with GPU, RAM and disk experts, a prompt of one million tokens, parallel requests | RTX PRO 6000, 5090, 4090, 3090, A100, Tesla V100, Quadro RTX 6000, Tesla P40 |
| [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#measurements) | against llama.cpp, host and disk experts, context lookup, typed decisions | RTX 3090, 4090, 5090, A40 |
| [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#measurements) | against llama.cpp on twenty-five cards, eight of them with host experts, the DSpark drafter, context lookup, concurrency, host and disk experts with the built-in routing profile, expert parallelism | RTX PRO 6000 Workstation and Server Editions, RTX 5090, 4090, 3090, 2x RTX 3090, PRO 4500 and its Server Edition, 6000 Ada, 4000 Ada, L40S, A6000, A40, A100 80 GB SXM4 and PCIe, A5000, A4500, A4000, RTX 5080, 5070, 5060 Ti, 5060, 4080 Super, 4060 Ti, 3060, Tesla V100-SXM2-32GB |
| [GGUF models across cards, November 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html) | Gemma 4 26B-A4B and 31B, Flint, Flash-Next and DeepSeek-V4.1 from one release build: prompt and decode rates, the `cp.async` MMQ tiles against the compiled loop, perplexity per card | RTX PRO 6000 Server Edition, RTX 5090, 4090, 3090, 5060 Ti, L40S, A100 80 GB and 40 GB |
| [RTX 3090 Ti, December 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-3090-ti-2026-12.html) | Windows field report on Qwen4-35B-A3B IQ3_S with DFlash2, context lookup and int8 KV | RTX 3090 Ti |
| [Field reports](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html) | users' own measurements: Qwen3.8-27B IQ3_S and its Swift 1.5 fine-tune against llama.cpp, long Qwen Code and agent sessions with DFlash2 and MTP, prefix-cache hits and the time to the first token, Qwen3.8-27B NVFP4 with tensor parallelism over two and four cards | RTX 5070 Ti, 4090, 4080, 5060 Ti |
| [Quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html) | what each precision option costs in perplexity and buys in memory or speed | RTX 3090 |
| [Configuration calculator](https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html) | which context, KV format and speculation fit an RTX 3090, from measured sizes | RTX 3090 |

The tools behind them: [`tools/bench/refbench.py`](https://iamwavecut.github.io/ninfer-all/tools/bench/#reference-measurements-refbenchpy)
for the server tables, the [serving corpus runner](https://iamwavecut.github.io/ninfer-all/tools/bench/#serving-corpus-benchmark),
`ninfer_bench` for the Engine without HTTP and the Op benchmarks for single operations
([benchmarks](https://iamwavecut.github.io/ninfer-all/bench/)), and `ninfer-perplexity` for quality ([perplexity](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html)).
An Op benchmark establishes an Op result, not an end-to-end one; a whole request does.

## Determinism

The [three-task test](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#drafting-and-first-token-latency) compares each drafted answer
with plain greedy decoding on the same host. Some text hashes differed. That test used one
run per task and setting, so it cannot establish repeatability.

In the RTX 4090 tests below, each configuration reproduced its own output. Across configurations,
a verification evaluates K+1 columns in one pass where plain decode evaluates one, a batch
evaluates several requests together, and the different reduction orders can flip a near-tied
argmax. MTP and DFlash2 outputs differ from each other and from plain greedy decoding, and DFlash2's
output varies with the draft count, without a measurable perplexity cost
([batch composition](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#batch-composition)). Plain decode and MTP give the same
output with CUDA Graphs and eagerly; DFlash2's eager rounds give another output than its graphed
ones (RTX 4090, the official and GSQ-RCO IQ3_S Qwen3.8-27B artifacts, with and without a loop
adapter).
