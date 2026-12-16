# DeepSeek results

Compare throughput, placement and numerical checks.

[Return to DeepSeek-V4.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html)

## Measurements

### Against Strata on one host

October 25 and 26, 2026, one rented host: an RTX 4090 (450 W, PCIe 4.0 x16), two 32-core AMD EPYC
engineering samples (128 threads) and 409 GiB of RAM, NVIDIA driver 615.71. One sequence, greedy
decoding, thinking off, the same prompt tokens in both engines: a 14-token question and an
8,086-token summary request (32 tokens of answer).

- **NInfer** served the model with `ninfer-serve --max-context 16384 --max-concurrency 1
  --expert-residency host`: the current build on October 26 (61 CPU threads by default) and the
  native release build of `b3402a6fd`, which ran prompts chunk by chunk and copied every miss.
- **Strata** 0.2.6, its latest release (its DeepSeek engine `strata-dsv41` 0.1.51, build
  `562a0c2ed`, from the release's Linux CUDA 13 package), ran the same GGUF shards and Engram GGUF
  through its `pack_gguf.py` index, with the DSpark drafter from Unsloth's
  `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` and Strata's routing profile, as
  `strata-dsv41 --max-context 16384 --eos 1 --temperature 0` over the prompt's token ids. The first
  Strata row has the flags Strata's app starts the engine with; the next four are the settings its
  tuner tries. `--experts 5` keeps 5 of each token's 6 experts, so it computes another model.

| engine and settings | decode, short answer | decode after 8,086 tokens | prefill of 8,086 tokens |
|---|---:|---:|---:|
| NInfer, host experts | 38.9 tok/s | 31.4 tok/s | 938 tok/s |
| NInfer, host experts, `--expert-dma-share 1` | 33.5 tok/s | 26.6 tok/s | 929 tok/s |
| NInfer `b3402a6fd`, host experts | 25.8 tok/s | 22.1 tok/s | 498 tok/s |
| NInfer, host experts, `--spec dspark` | 39.9 tok/s | 33.2 tok/s | 693 tok/s |
| Strata, `--dspark auto --dspark-conf 0.65` | 36.0 tok/s | 38.4 tok/s | 635 tok/s |
| Strata, `--dspark on --dspark-conf 0.65` | 34.3 tok/s | 38.7 tok/s | 690 tok/s |
| Strata, `--dspark on --dspark-conf 0.65 --dspark-block 3` | 39.9 tok/s | 37.1 tok/s | 660 tok/s |
| Strata, `--dspark auto --dspark-conf 0.65 --cpu-threads 64` | 38.0 tok/s | 38.6 tok/s | 659 tok/s |
| Strata, `--dspark auto --dspark-conf 0.65 --mmap-experts off --ssd-cache 0` | 39.4 tok/s | 38.3 tok/s | 658 tok/s |
| Strata, `--dspark auto --dspark-conf 0.65 --experts 5` (5 of 6 experts) | 44.8 tok/s | 42.1 tok/s | 644 tok/s |

- **Decode.** Strata computes the experts its VRAM cache misses on CPU threads beside the GPU:
  12,396 of the 20,400 expert products of its first short answer (61%) and 3,921 of 7,440 after
  the long prompt (53%). With the build `7731f3d30` NInfer's device cache served 62 to 72% of the
  decode routes, its CPU share computed 16 to 22% and the GPU copied the rest
  ([the CPU share](#the-cpu-share-on-one-rtx-4090)). With all six experts and no drafts, Strata's
  settings decode 0.93 to 1.01 times as fast as NInfer after the short prompt and 1.22 to 1.23
  times after the long one; with both engines' drafters, Strata's fastest setting for each prompt
  decodes 1.00 and 1.17 times as fast as `--spec dspark`
  ([the decode step](#the-decode-step-on-one-rtx-4090) shows where NInfer's time goes).
- **Prefill.** Strata prefills in windows of 16,384 tokens; NInfer runs the 8,086 tokens as one
  [prompt span](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans), 1.9 times the release's rate and 1.36 to 1.48 times Strata's. With
  the drafter NInfer's spans shorten to 8,192 tokens and it prefills at 693 tok/s, against Strata's
  635 to 690.
- **Drafts.** With `--dspark on`, Strata accepted 22 of 30 drafts on the short answer and 10 of 12
  on the long one; `--dspark auto` offered none. NInfer's `--spec dspark` accepted 43 of 68 and
  16 of 31 ([the drafter](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter)) and decodes 1.03 and 1.06 times as fast as without
  drafts.
- **After a long prompt.** NInfer's slower decode after the 8,086 tokens follows the answer's
  routes, not the context's length. On another RTX 4090 host (EPYC 7K62, PCIe 4.0 x16) with host
  experts, one server answered in turn a short question (256 tokens), a question about one
  paragraph of the document (a 250-token prompt), the summary request (400 tokens) and the short
  question again: 31.0, 28.7, 28.1 and 31.7 tok/s. In every 5-second window of those answers the GPU
  copied about 78 GB of experts (15.6 GB/s), 516 MB a token for the short answer and 545 to 623 MB
  for the document's: a summary routes to more experts the device cache lacks. On an RTX 5090 host
  (PCIe 5.0 x16, a cache of 15% of the experts) the same four answers decoded at 48.5 to 49.6
  tok/s. Strata copies no missing expert: its CPU threads compute them.
- **Repeatability.** Strata's greedy answers to the short prompt ran 74 to 119 tokens over its six
  runs. NInfer's greedy tokens were the same in every run, in both builds, and so were the current
  build's log probabilities, with and without the CPU share. The current build's short answer is 94
  tokens and the release's 78: the current GPU rounds the IQ1_S, IQ1_M and IQ2_XXS products step by
  step, as the CPU share computes them ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-cpu-share)). The release's log
  probabilities after the long prompt, which followed the short one on each server, differed
  between servers by up to 0.024 at answer tokens 28 and 29: a race in the expert cache that the
  current build fixes ([outputs](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans)).
- **Memory.** Strata peaked at 95.6 to 103.3 GiB of resident host memory, NInfer at 115.6 to 115.7 GiB.

### The CPU share on one RTX 4090

On October 26, the host of the Strata comparison (61 CPU threads in the default pool), the same
two requests and `ninfer-serve --max-context 16384 --max-concurrency 1`; disk experts with the
model file in the page cache:

| experts | `--expert-dma-share` | decode, short answer | decode after 8,086 tokens | prefill of 8,086 tokens |
|---|---|---:|---:|---:|
| host | `auto` | 38.9 tok/s | 31.4 tok/s | 938 tok/s |
| host | `1` (every miss copied) | 33.5 tok/s | 26.6 tok/s | 929 tok/s |
| host | `0` (every miss on the CPU) | 31.6 tok/s | 24.0 tok/s | 936 tok/s |
| disk | `auto` (every miss copied) | 18.3 tok/s | 13.5 tok/s | 598 tok/s |
| disk | `0` | 2.9 tok/s | 1.9 tok/s | 573 tok/s |
| disk | `0`, `--expert-cpu-threads 8` | 6.3 tok/s | | |

- **Host experts.** The split by measured speeds decodes 1.16 and 1.18 times as fast as copying
  every miss; with every miss on the CPU decode is 6% and 10% slower than copying. Prefill does
  not use the CPU.
- **Where the routes go.** With the build `7731f3d30`, two servers with a request log decoded 400
  tokens after each prompt
  (`ignore_eos`), at 32.0 and 25.5 tok/s copying every miss and 36.9 and 31.0 tok/s with `auto`.
  Over the decode intervals the device cache served 72 to 74% of the routes after the short prompt
  and 69 to 75% after the long one, and the GPU copied 0.53 to 0.54 and 0.53 to 0.68 GB per token;
  with `auto` the cache served 69 to 72% and 62 to 69%, the CPU computed 16 to 18% and 19 to 22%,
  and the GPU copied 0.25 to 0.31 and 0.29 to 0.39 GB per token.
- **Disk experts.** A build that split disk experts by measured speeds decoded at 3.4 and 2.3 tok/s
  with 61 threads and 13.0 and 8.5 with 8, against 16.0 and 12.2 when that build copied every miss;
  with every miss on the CPU, more threads were slower too. Prefill, which the CPU share does not
  compute, ran at 573 tok/s beside the 61-thread pool and 598 tok/s without a pool. The cause of
  the larger pool's cost is not established. `auto` therefore copies every miss of disk experts.
- **Outputs.** Every run with a CPU share, host and disk, with and without `--spec dspark`, gave
  the tokens and log probabilities of copying every miss: the 94 tokens of the short answer and the
  32 after the long prompt.
- **Memory.** The server peaked at 115.7 GiB of resident host memory with host experts and 9.1 GiB
  with disk experts, with and without the CPU share.

One run per row; no spread is measured.

### The decode step on one RTX 4090

On October 26, Nsight Systems (`nsys profile --trace=cuda --cuda-graph-trace=node`) traced one
request decoding 200 tokens after the short prompt on the host of the Strata comparison, host
experts, `auto`, with the build `7731f3d30` and with the current one. Medians over 190 decode
steps:

| | `7731f3d30` | current |
|---|---:|---:|
| decode step | 32.6 ms | 27.5 ms |
| waits for missing experts (40 a step) | 13.5 ms | 11.9 ms |
| other kernels | 14.1 ms | 11.8 ms |
| GPU idle | 5.0 ms | 3.8 ms |
| copied to the GPU | 214 MB | 171 MB |
| GGUF vector products | 523 a step, 7.1 ms | 203 a step, 5.1 ms |
| grouped products (routed experts and output projection) | 160 a step, 2.5 ms | 200 a step, 3.6 ms |
| activation guards, quantizations and unscalings a step | 483, 643, 443 | 203, 363, 163 |
| `gemv`, 147 a step | 10.4 µs each | 6.9 µs each |
| `hc_split`, 80 a step | 6.8 µs each | 5.2 µs each |
| `hc_pre_norm`, 81 a step | 5.7 µs each | 3.8 µs each |

- **The grouped output projection is one product.** The attention output's eight head groups each
  go through their own 1,024 rows of `output_a`. A decode or verification call of up to eight
  tokens ran them as eight GGUF vector products, each with its own activation guard, quantization
  and unscaling, which read the weights at about 470 GB/s. The groups now run as the eight experts
  of one grouped vector product, with one guard, quantization and unscaling for every group; each
  token's group computes the arithmetic of that group's own product, so every value keeps its bits.
  Longer calls keep the eight products.
- **Loads ahead.** `gemv` (the hyper-connections' mixes, rows of 20,480 values), `hc_split` and
  `hc_pre_norm` give each row one block. With one load in flight per thread a block read about
  8 GB/s: the 24 rows of a mix took 10.4 µs. Each thread now issues four loads ahead (eight in
  `hc_pre_norm`, which keeps its 5,120 values in registers between the norm and the mix) and adds
  them in the previous order, so every sum keeps its bits.
- **Columns over the card.** `guard_columns` scales each activation column by a power of two before
  the GGUF products with one block of up to 1,024 threads per column, and the hyper-connections'
  4 × 4 Sinkhorn normalization sits on 16 lanes of one warp, each lane adding its row or column in
  the serial loop's order.
- **Outputs.** Greedy tokens and log probabilities equal those of `7731f3d30` with host and disk
  experts, with and without the CPU share and `--spec dspark`; the DeepSeek kernels test compares
  the grouped output projection bit for bit with the groups' own products.
- **Where the rest goes.** The waits for missing experts take 43% of the step: each of the 40 MoE
  layers waits for the copies and the CPU share of its misses. The current build copied 171 MB a
  step against 214 MB; the cause of that difference is not measured.
- **The profiler** slows decode: the two builds decoded at 28.6 and 34.5 tok/s under it.

### Prompt spans

On the same host, two fresh servers of each build (`--max-context 32768`; the span build of October
25, before the CPU share, and the release) took the two requests and a third, a 24,252-token prompt
that resumes from the 8,084-token state of the second and prefills 16,168 new tokens:

| build, host experts | decode, short answer | after 8,086 tokens | prefill of 8,086 tokens | prefill of 16,168 more tokens | decode after them |
|---|---:|---:|---:|---:|---:|
| NInfer span build, spans of 16,384 tokens | 26.0, 25.9 tok/s | 22.2, 22.1 tok/s | 926, 925 tok/s | 1,200, 1,200 tok/s | 22.5, 22.5 tok/s |
| NInfer `b3402a6fd`, chunk by chunk | 26.0, 26.1 tok/s | 22.2, 22.2 tok/s | 499, 499 tok/s | 505, 505 tok/s | 23.0, 22.8 tok/s |

- **Prefill.** One span sweeps the experts once where four or eight chunks swept them four or eight
  times: 1.86 times the rate for 8,086 tokens, 2.4 times for 16,168.
- **Decode.** Equal after the short and the 8,086-token prompts. After the 16,384-token span the
  first 32 tokens decode 2% slower: the span borrowed 1,323 MiB of the cache, which comes back
  empty and refills with the experts decode misses. Spans keep 94 MiB of Engram staging, so the
  cache starts 1.1% smaller (8,094 against 8,188 MiB).
- **Outputs.** Both builds produced the same tokens in every run. In the release, and in the span
  build with a fixed `--expert-cache-mib 8150` (spans of 4,096 tokens), the long prompt's log
  probabilities after the short request differed between servers by up to 0.024 at answer tokens
  28 and 29. A decode call that read an expert from a lent bank slot could move that expert to its
  cache slot while the call was served; a miss of the same call then took the lent slot and
  overwrote it before the call's cached experts had read it. The current build moves such an
  expert only at a later call: four servers with the fixed cache then gave a fresh server's log
  probabilities exactly, and the default cache's spans gave the same log probabilities in every
  run before and after the change.

A second RTX 4090 host (450 W, PCIe 4.0 x16, a 48-core EPYC 7K62, 503 GiB of RAM) ran the span
build too: with host experts it prefilled 8,086 tokens at 906 tok/s, and with disk experts and the
model file in the page cache at 390 tok/s and 16,168 more at 610 tok/s, decoding at 9.1 and 7.2
tok/s. On a host of the same type the release build of `ed8338c52` prefills 8,086 tokens at 915
tok/s with host experts and 341 with disk experts ([per card](#per-card)).

### Per card

October 26, 2026, one rented host per card ran the native release build of `ed8338c52` (the CUDA
13.4 Linux archive) with the same prompts and `ninfer-serve --max-context 16384 --max-concurrency 1`
on one GPU: host experts first, then disk experts with the model file read into the page cache. The
RTX PRO 6000 row is the release build of `b3402a6fd` on October 25, which ran prompts chunk by chunk
and copied every miss. The server sizes the device expert cache to the card; the model has 15,360
routed experts:

| card | host | experts | device cache | decode, short answer | decode after 8,086 tokens | prefill of 8,086 tokens | ready to serve |
|---|---|---|---:|---:|---:|---:|---:|
| RTX 5090 (600 W) | Core Ultra 7 265K, PCIe 5.0 x16 | pinned RAM | 2,236 (15%) | 51.5 tok/s | 42.2 tok/s | 912 tok/s | 25 s |
| | | disk, page cache warm | 2,266 | 16.7 tok/s | 12.0 tok/s | 440 tok/s | 9 s |
| RTX 4090 (450 W) | EPYC 7K62, PCIe 4.0 x16 | pinned RAM | 1,126 (7%) | 33.8 tok/s | 27.5 tok/s | 915 tok/s | 34 s |
| | | disk, page cache warm | 1,156 | 9.5 tok/s | 7.8 tok/s | 341 tok/s | 16 s |
| RTX 3090 (300 W) | two Xeon E5-2690 v4, PCIe 3.0 x16 | pinned RAM | 1,150 (7%) | 19.8 tok/s | 15.2 tok/s | 416 tok/s | 50 s |
| | | disk, page cache warm | 1,181 | 6.0 tok/s | 5.0 tok/s | 157 tok/s | 20 s |
| RTX PRO 6000 (600 W), `b3402a6fd` | EPYC 9B14, PCIe 5.0 x16 | pinned RAM | 11,401 (74%) | 48.0 tok/s | 45.3 tok/s | 1,310 tok/s | 64 s |
| | | disk, page cache warm | 11,431 | 37.4 tok/s | 33.4 tok/s | 431 tok/s | 29 s |

- **The cache and the host link set decode.** The RTX PRO 6000 keeps three quarters of the experts
  on the card; the 24 and 32 GB cards keep 7 to 15%, and their CPU threads compute a share of the
  rest ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-cpu-share)) while the GPU copies the others over the host link: PCIe
  5.0, 4.0 and 3.0 on the RTX 5090, RTX 4090 and RTX 3090 hosts.
- **Placements agree on each card.** Host and disk experts produced the same tokens for both
  prompts on every card. The short answer is 86 tokens on the RTX 5090, 94 on the RTX 4090, 110 on
  the RTX 3090 and 72 on the RTX PRO 6000: each card's device profile selects its own kernel
  routes, which round differently.
- **The RTX 3090 host** has two sockets; the server ran pinned to the CPUs of the GPU's NUMA node
  after the model files' pages were evicted, but the 106.7 GiB of pinned experts exceed that node's
  free memory, so part of them sits on the other node. Unpinned, host experts decoded at 19.4 and
  15.5 tok/s and prefilled at 410 tok/s.
- **Memory.** The server peaked at 115.5 to 115.7 GiB of resident host memory with host experts
  and 9.0 to 9.2 GiB with disk experts, and it fills the card in both placements.
- **Startup.** Host experts are read past the page cache into pinned memory before the server is
  ready; the disk rows' times follow reading the model file into the page cache (4 s on the RTX
  5090 host, whose page cache held it already, 50 s on the RTX 4090 host and 65 s on the RTX 3090
  host).

### RTX 3090 host

October 25, 2026, one host with two RTX 3090s (350 and 390 W, PCIe 4.0 x16), a 24-core
Threadripper 3960X and 251 GB of RAM, CUDA 12.8, a build that ran prompts chunk by chunk: one
sequence, greedy decoding, `ninfer-serve --max-concurrency 1` on one GPU, the same two requests
(an answer of 82 tokens to the short one):

| placement | decode, short answer | decode after 8,086 tokens | prefill of 8,086 tokens | ready to serve |
|---|---:|---:|---:|---:|
| experts in pinned RAM | 21.8 tok/s | 18.9 tok/s | 410 tok/s | 33 s |
| experts in pinned RAM, `--lookup-ngram 4` | 22.1 tok/s | 18.0 tok/s | 416 tok/s | |
| experts on disk, page cache warm | 7.4 tok/s | 7.4 tok/s | 117 tok/s | 13 s |

- **Placements agree.** Host experts, disk experts and host experts with context lookup produced
  the same greedy tokens for both prompts.
- **Context lookup.** On the long prompt 1 of 6 drafts was accepted: a summary repeats little of
  its source.
- **Startup.** The ready times come from a build whose expert cache starts from the built-in
  routing profile. With host experts the weights took 26.0 s (4.3 GiB/s: eight threads
  reading past the page cache into ordinary pages, pinned once read), the server was ready 33 s
  after it started, and stopping it took 15 s; that run produced the host row's tokens for both
  prompts, at 22.2 and 19.3 tok/s of decode and 419 tok/s of prefill. With disk experts the server
  was ready in 13 s and produced the same tokens, at 8.7 and 7.4 tok/s of decode and 120 tok/s of
  prefill. Host and disk experts score the WikiText slice to the same perplexity, 3.067.

### 16 GB

The model runs with 16 GB of free GPU memory. A process held the rest of the RTX 4090 of the
[prompt spans](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans) disk run (16,375 MiB left free) and of a Tesla V100-SXM2-32GB
(16,158 MiB left free; a 32-core Xeon Gold 6130, 376 GiB of RAM, PCIe 3.0 x16, the CUDA 12.9
release archive). Beside the two layer banks (7.1 GiB) the expert cache keeps 38 to 86 of the
15,360 experts, so nearly every routed expert is copied:

| card | build | experts | device cache | decode, short answer | decode after 8,086 tokens | prefill of 8,086 tokens |
|---|---|---|---:|---:|---:|---:|
| RTX 4090 | span build of October 25, spans of 4,096 tokens | pinned RAM | 54 | 21.4 tok/s | 20.0 tok/s | 679 tok/s |
| RTX 4090 | `b3402a6fd` | pinned RAM | 57 | 21.3 tok/s | 20.0 to 20.1 tok/s | 457 tok/s |
| RTX 4090 | `b3402a6fd` | disk, page cache warm | 86 | 5.9 to 6.3 tok/s | 5.9 to 6.0 tok/s | 113 to 119 tok/s |
| Tesla V100 | `b3402a6fd` | pinned RAM | 38 | 10.5 to 10.6 tok/s | 9.3 to 9.4 tok/s | 198 to 199 tok/s |
| Tesla V100 | `b3402a6fd` | disk, page cache warm | 68 | 3.9 to 4.0 tok/s | 3.5 tok/s | 73.5 to 73.6 tok/s |

- **A real 16 GB card** keeps a few hundred MiB less free after its own CUDA context than these
  caps, and that memory comes out of the expert cache and the spans; no 16 GB card was measured.
- **The V100** copies over PCIe 3.0 and decodes at half the RTX 4090's rate.
- **Placements agree.** Host and disk experts produced the same tokens on each card.

Rows give one run, or the range of two; no spread is measured.

### Long prompts

November 4, 2026, one RTX 3090 of a host with a 48-core EPYC 7K62 and the 610.43.03 driver, the
sm_86 build with experts in pinned RAM, `--no-ngram-table` (the Engram table was not on the host),
`--max-context 65536`, one sequence, greedy decoding. The index sources of blocks 21 to 39 scored
every visible position, and now score only the blocks that block 20 keeps; a cell lists each run:

| index sources after block 20 | prefill of 27,264 tokens | decode after them | prefill of 58,117 tokens | decode after them | decode, short answer |
|---|---:|---:|---:|---:|---:|
| every position | 635 tok/s | 22.0 tok/s | 645, 632, 631 tok/s | 21.8, 22.1, 20.7 tok/s | 27.0, 27.8, 26.0 tok/s |
| the kept blocks | 638 tok/s | 22.6 tok/s | 653, 639, 639 tok/s | 22.7, 22.1, 21.2 tok/s | 27.5, 27.5, 26.5 tok/s |

- **Prefill** of the 58,117-token prompt rose by 1.0 to 1.3% and of the 27,264-token prompt by
  0.4%: scoring the whole context was a small part of a prompt chunk's time.
- **Decode** after the long prompts rose by 0.3 to 4.2% per run. The short answer never sees more
  than 2,048 blocks, so its difference of -1.1 to +2.0% between the builds is the spread of runs.
- **Outputs.** Both builds produced the same tokens in every run.

December 12, 2026, one RTX 3090 (RunPod, CUDA 13.4 build), the Coder IQ2_XXS build with experts in
pinned RAM, `--no-ngram-table`, `--max-context 262144`, greedy, a 195,159-token prompt and its
159-token summary; one CTA a row (a lab switch) against the selections in parts, a cold run and two
from the prefix cache:

| selection of a decode row | prefill | decode, cold | decode, cached |
|---|---:|---:|---:|
| one CTA | 1,355.6 tok/s | 29.98 tok/s | 35.42, 36.71 tok/s |
| in parts | 1,355.3 tok/s | 31.23 tok/s | 36.80, 38.36 tok/s |

- **Decode** rose by 3.9 to 4.5%; prefill, whose rows fill the card, did not change.
- **The selections alone** (the same card, one query): block 20's 2,048 candidate blocks of 25,000
  (200,000 positions) 102.3 → 70.7 µs, of 125,000 (1,000,000 positions) 474.1 → 122.9 µs; its 512
  of 200,000 positions 390.1 → 79.9 µs, of 1,000,000 1,640.4 → 132.1 µs; the later blocks' 512 of
  their 16,384 listed positions 42.0 → 35.8 µs. A row that would split into fewer than three parts
  stays one CTA: block 20's candidates at 65,536 positions took 47.1 µs in two parts against
  38.9 µs in one.
- **Outputs.** Both builds produced the same tokens in every run.

### Coder build

November 4, 2026, ISTA-DASLab's Coder build ([converting](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#converting)) on one rented host: an RTX
4090 (450 W, PCIe 4.0 x16), a 64-core EPYC 7B13 in a container of 61 CPUs, 503 GiB of RAM, the
sm_89 build of `379c0d999`. `ninfer-serve --max-context 16384 --max-concurrency 1`, one sequence,
greedy decoding, thinking off: a 25-token code request answered with 256 tokens and a summary of a
7,775-token C++ file in 128 tokens. The disk row ran after the model file was read into the page
cache. The model has 7,680 routed experts:

| experts | device cache | decode, code answer | decode after 7,775 tokens | prefill of 7,775 tokens | ready to serve |
|---|---:|---:|---:|---:|---:|
| pinned RAM | 1,429 | 37.2 tok/s | 39.2 tok/s | 1,040 tok/s | 22 s |
| pinned RAM, `--spec dspark` | 979 | 47.9 tok/s | 44.3 tok/s | 1,020 tok/s | 22 s |
| disk, page cache warm | 1,444 | 15.7 tok/s | 17.8 tok/s | 774 tok/s | 9 s |

- **Placements and drafts agree.** The three servers gave the same answers. The DSpark drafter,
  trained for the unpruned model, accepted 192 of 250 and 75 of 101 drafts.
- **The CPU share.** With the CLI and its default context the code request decoded at 31.7 tok/s
  with every miss copied, 37.5 with half of them on 30 CPU threads and 37.3 with the automatic
  share (11% of the routed experts on the CPU), with the same tokens; disk experts decoded it at
  16.1 tok/s. In these runs the GPU copied every miss of the 10 blocks with an IQ2_XS bank, which
  had no CPU product then; the CPU share of those blocks has not been measured on this model.
- **The cache.** These runs filled it from the first requests: the code request hit 70 to 72% of
  its routed experts. The build now starts it from the Coder build's own routing profile, recorded
  on 48 coding, agent and reasoning requests. On November 4, on another RTX 4090 host (450 W, a
  32-core EPYC 7542 in a container of 31 CPUs), the CLI with host experts answered three held-out
  requests (code, code with reasoning, prose; two runs each) with the same tokens from either
  start. With the profile they hit 75.4, 80.6 and 76.3% of their routed experts against 71.4, 75.5
  and 74.8%, copied 5.4, 7.1 and 1.8% fewer bytes, and decoded within -0.6 to +0.9% of the empty
  start. Disk experts in the page cache hit 76.3% against 72.3% on the code request and decoded at
  11.1 against 10.7 tok/s, one run each. Seeding adds 0.5 s to startup with host experts and 1.6 s
  with disk experts.
- **The profile in `ninfer-serve`.** The server's warmup request fills an empty cache as well
  (1,809 of 1,821 slots), so over ten server starts at 2,048 and 16,384 tokens of context each
  request hit within 0.3 points as often from either start (the short ones 74.0 to 77.3% of their
  routed experts). Decode differed by -3.7 to +3.7% per request, and the profile delayed the first
  answer by 40 to 120 ms.
- **Memory.** The CLI peaked at 62.2 GiB of resident host memory with host experts and 0.8 GiB with
  disk experts.
- **Images.** With `--vision` the model read the title, the red circles and the shapes' order in
  `examples/cli/media/visual_chart.png` and described `natural_scene.png` correctly, with the same
  text from the resident and the streamed tower.

One run per row. These runs share no host, build or prompt with the IQ1_M rows above.

### Prefill tail, IQ1_M experts and Engram reads

November 5, 2026, the Coder build with experts in pinned RAM on two rented hosts:

- an RTX 4090 (450 W of its 480 W default, PCIe 4.0 x16), a 32-core EPYC 7542 (64 threads),
  503 GiB of RAM, driver 595.71.05, the sm_89 builds (CUDA 12.8) of this version and of
  `6d8dc3c1e`, the version before it;
- an RTX 3090 (350 W, PCIe 4.0 x16), a 64-core EPYC 7B12 in a container of 61 CPUs, 503 GB of RAM,
  driver 615.71.09, the sm_86 build of this version.

`ninfer-serve --expert-residency host --max-context 40960 --max-concurrency 1 --vision`, a fresh
server for each configuration and round, started after the Engram table was dropped from the page
cache; two rounds, a nonce in every prompt, 16 tokens of answer. "Options off" is
`--prefill-tail full --iq1m-experts vector --ngram-dedupe off --ngram-read-ahead off`; "IQ1_M
matrix" is the same with `--iq1m-experts matrix`. These builds took IQ1_M gate and up products to
the matrix kernel from 8.5 rows an expert; this version waits for more than 16
([IQ1_M routes per card](#iq1_m-routes-per-card)), which moves those products of the 282- to
356-token prompts and of the 29,009-token prompts' last chunk to the vector kernel. Prefill in
tok/s, the mean of the two rounds:

| prompt | RTX 4090, `6d8dc3c1e` | RTX 4090, options off | RTX 4090, defaults | RTX 3090, options off | RTX 3090, IQ1_M matrix | RTX 3090, defaults |
|---|---:|---:|---:|---:|---:|---:|
| 77 to 80 tokens | 61.3 | 59.1 | 60.0 | 55.0 | 55.6 | 54.6 |
| 352 to 356 tokens | 180.3 | 176.0 | 178.6 | 159.7 | 166.0 | 166.8 |
| an image and its question, 282 to 286 tokens | 119.4 | 116.0 | 116.4 | 113.0 | 114.0 | 114.3 |
| 5,851 to 5,855 tokens of C++ | 1,133 | 1,126 | 1,447 | 598 | 839 | 981 |
| 8,085 to 8,090 tokens of prose | 1,144 | 1,155 | 1,637 | 590 | 828 | 1,054 |
| 29,009 to 29,012 tokens of prose | 1,182 | 1,183 | 2,362 | 573 | 803 | 1,332 |

- **Long prompts.** On the RTX 4090 the defaults prefill 1.28, 1.43 and 2.00 times as fast as
  `6d8dc3c1e`, and with the options off within -0.6 to +1.0% of it. On the RTX 3090 the IQ1_M
  matrix kernel alone prefills 1.40 times as fast as the options off and the defaults 1.64 to 2.32
  times.
- **Short prompts** have fewer than 2,414 rows, so `exact` runs them whole, and the shortest take
  the vector kernel. On the RTX 3090 the 352- to 356-token prompts, which these builds ran on the
  matrix kernel, prefilled 4.0 to 4.5% faster, the two rounds of each configuration within 0.5%. On the RTX 4090
  the configurations' means differ by -3.6 to -1.0% from `6d8dc3c1e`, while two runs of one
  configuration differed by up to 8% (112.1 and 120.7 tok/s): no difference is resolved there.
- **Decode** after each prompt ran at 22.5 to 29.1 tok/s in every configuration on both cards.
- **Outputs.** On the RTX 4090, greedy with log probabilities, `exact` gave `full`'s tokens and log
  probabilities bit for bit, and with `--iq1m-experts vector` `6d8dc3c1e`'s, for prompts of 66,
  342, 1,607 and 6,143 tokens, a second turn after the last of them and two requests that share a
  system prompt of about 4,400 tokens. With the IQ1_M matrix kernel the greedy tokens of four of
  the seven left the vector kernel's at answer tokens 2 to 34; the 66-token prompt, too short for
  the matrix kernel, gave `6d8dc3c1e`'s tokens and log probabilities.
- **Perplexity.** Over 8,903 tokens of WikiText (40 KB, BF16 KV) this version scores 3.7456 with
  host and with disk experts and 3.7503 with `--iq1m-experts vector`, as `6d8dc3c1e` does.

The next measurements ran on the same RTX 4090 with a build of this change whose IQ1_M route
differed only for calls of at most 16 rows an expert:

- **More outputs.** `exact` gave `full`'s tokens and log probabilities bit for bit, and with
  `--iq1m-experts vector` `6d8dc3c1e`'s, for prompts of 6,048 to 31,752 tokens and a request stopped
  inside its prompt and sent again; `exact` also gave `full`'s with DSpark drafts and with two
  concurrent sequences.
- **A stopped prompt.** A 33,725-token request stopped 4 s into its prompt and sent again after
  another request prefilled all 33,725 tokens under `exact`, in 14.0 s (18.6 s with
  `--iq1m-experts vector`). `full` resumed from the state the stopped request left and prefilled
  17,341 tokens in 12.6 s (15.4 s with the vector kernel, 15.6 s with `6d8dc3c1e`).
- **Two sequences.** With `--max-concurrency 2` a 22,474-token prompt prefilled at 2,236 tok/s under
  `exact` against 1,501 under `full`, and at 2,482 against 1,581 beside a 6,147-token prompt,
  whose own rate rose from 645 to 720 tok/s.
- **The lossy tail.** On prompts of 22,470 to 31,752 tokens `--prefill-tail 1024` and `512`
  prefilled 3.1 to 10.2% faster than `exact`, one run each. Their greedy answers to two summary
  requests left `full`'s at answer tokens 15 to 34; three questions about a passphrase hidden at
  10, 50 and 90% of a 25,939-token document gave `full`'s answer tokens in both modes.

With `--ngram-io direct`, which reads the Engram rows past the page cache, the two Engram options
gave these prefill rates and reads from the table per request (two rounds, with a build of this
change that ordered a pass's rows with `std::sort`, 63 ms for a 16,384-token span's 786,432 rows on
this host's CPU against 13 ms for the radix sort that replaced it):

| prompt | both off | `--ngram-read-ahead off` | `--ngram-dedupe off` | defaults |
|---|---:|---:|---:|---:|
| an image and its question | 161.2 tok/s, 55.5 MiB | 161.9 tok/s | 161.1 tok/s | 161.4 tok/s, 5.7 MiB |
| 5,852 tokens of C++ | 1,376 tok/s, 1,132 MiB | 1,452 tok/s | 1,347 tok/s | 1,476 tok/s, 443 MiB |
| 8,085 tokens of prose | 1,632 tok/s, 1,565 MiB | 1,658 tok/s | 1,612 tok/s | 1,638 tok/s, 1,306 MiB |
| 29,010 tokens of prose | 2,172 tok/s, 5,609 MiB | 2,231 tok/s | 2,324 tok/s | 2,342 tok/s, 4,288 MiB |

Reading ahead acts between a prompt's spans of 16,384 tokens, so of the shorter prompts it reads
ahead only the few tokens after the last user turn's checkpoint. Through the page cache (the
default `--ngram-io buffered`), with the table dropped from it before each server started (two
rounds), reading each repeated row once cut the read calls by 87% for the image, 61% for the C++,
17% for the 8,085 tokens of prose and 24% for the 29,009 tokens, and changed the prompt time by
-5.2 to +0.1% (faster for five of the six prompts, where one server of `--ngram-dedupe off` ran
its three shortest prompts 3 to 12% slower than the other).

### IQ1_M routes per card

November 5, 2026, `ninfer_gguf_moe_matrix_bench --formats IQ1_M` on one rented card of each class
at its default power limit (the RTX 4090 at 450 W of its 480 W default): the sm_75, sm_86 and
sm_89 builds with CUDA 12.8 and the 120a build with CUDA 13.1. The benchmark times each projection
of a call alone, its activation's quantization included, over random routes to distinct experts,
one format per process. The table gives the vector kernel's time over the matrix kernel's at
DeepSeek-V4.1's shapes, six experts a token, by the call's routed rows per expert; above 1 the
matrix kernel is faster:

| card | experts | gate and up: 4 rows | 6 | 7 | 7.5 | 8.5 | down: 1 row | 4 | 5.5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 384 | 0.73 | 0.83 | 0.89 | 0.93 | 1.06 | 0.82 | 0.88 | 0.97 | 1.03 |
| | 192 | 0.72 | 0.71 | 0.90 | 0.93 | 1.04 | 0.81 | 0.88 | 0.97 | 1.01 |
| RTX 3090 | 384 | 1.02 | 1.19 | 1.29 | 1.36 | 1.54 | 1.32 | 1.43 | 1.54 | 1.62 |
| | 192 | 1.02 | 1.15 | 1.29 | 1.33 | 1.49 | 1.31 | 1.41 | 1.53 | 1.59 |
| RTX 4090 | 384 | 0.82 | 0.93 | 1.03 | 1.06 | 1.20 | 1.15 | 1.21 | 1.32 | 1.39 |
| | 192 | 0.81 | 0.93 | 1.03 | 1.06 | 1.18 | 1.13 | 1.21 | 1.31 | 1.36 |
| RTX 5090 | 384 | 0.70 | 0.85 | 0.93 | 0.99 | 1.09 | 0.75 | 0.86 | 0.98 | 1.04 |
| | 192 | 0.67 | 0.80 | 0.87 | 0.91 | 1.03 | 0.74 | 0.84 | 0.97 | 1.01 |

In prompt steps the matrix kernel keeps less of that lead. On the RTX 4090 (the Coder build with
host experts, `ninfer` answering two tokens under Nsight Systems, lazy module loading, in a build
that took gate and up products to the matrix kernel from 8.5 rows), the IQ1_M products of a prompt
step took these times per call, the mean of its 16 gate-and-up and 28 down calls, in µs:

| prompt | rows an expert | gate and up: matrix | vector | vector/matrix | down: matrix | vector | vector/matrix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 235 tokens | 7.3 | not run | 2,567 | | 1,443 | 1,880 | 1.30 |
| 278 tokens | 8.6 | 3,230 | 2,880 | 0.89 | 1,579 | 2,119 | 1.34 |
| 326 tokens | 10.1 | 3,499 | 3,246 | 0.93 | 1,712 | 2,388 | 1.39 |
| 388 tokens | 12.0 | 3,849 | 3,701 | 0.96 | 1,877 | 2,729 | 1.45 |
| 451 tokens | 14.0 | 4,204 | 4,203 | 1.00 | 2,067 | 3,083 | 1.49 |
| 514 tokens | 16.0 | 4,558 | 4,655 | 1.02 | 2,239 | 3,433 | 1.53 |
| 635 tokens | 19.7 | 4,048 | 5,553 | 1.37 | 1,997 | 4,098 | 2.05 |

- **The thresholds.** Gate and up products take the matrix kernel past 16 rows an expert, where
  its column tiles are 32 wide instead of 16. Down products take it from 6 rows, the highest
  crossing of the benchmark (the RTX 2080 Ti and 5090, between 5.5 and 6 rows). With one rule for
  every card the RTX 3090 keeps the vector kernel for gate and up products of 4 to 16 rows, where
  the benchmark has the matrix kernel ahead (1.02 at 4 rows to 1.54 at 8.5); the RTX 3090, 5090 and
  2080 Ti were not profiled in prompt steps.
- **The benchmark against prompt steps.** At 256 and 320 tokens the benchmark's vector/matrix
  ratios were 1.13 and 1.35 for gate and up products and 1.65 and 1.96 for down products, where the
  prompt steps of 278 and 326 tokens gave 0.89 and 0.93, 1.34 and 1.39. With 2048-token chunks the
  steps' IQ1_M, IQ2_XXS and IQ2_XS matrix kernels ran within -2 to +4% of the benchmark's times.
- **Module loading.** With `CUDA_MODULE_LOADING=EAGER` the 326-token step's matrix kernel took
  2,683 µs for gate and up and 1,323 µs for down, 23% less than with lazy loading; the 278-token
  step's took 3,197 and 1,561 µs, 1% less. In the benchmark the matrix kernel of a format timed
  after another ran up to 1.24 times as long ([one format per
  process](https://iamwavecut.github.io/ninfer-all/bench/op-benchmarks.html#linear-op-benchmark)). The cause is not established; the thresholds
  follow the default lazy loading.
- **Few rows an expert.** The vector kernel reads each token's activation once for all of its
  experts; the matrix kernel gathers and quantizes a row for every routed pair and fills a tile of
  columns for every expert, most of them empty in a short call.
- **Qwen3.8-Flash-Next's shapes** (2,560 to 640, 512 experts, ten a token): the matrix kernel
  served gate and up faster from 0.3 rows an expert on the RTX 3090 (1.20) and from 0.6 on the
  RTX 4090 (1.01); on the RTX 2080 Ti and 5090 it was slower up to 5 rows (0.73 to 0.90) and
  faster from 7.5 (1.03 to 1.14); 256 experts gave the same crossings. The rule keeps them on the
  vector kernel up to 16 rows as at DeepSeek-V4.1's shapes: no published Flash-Next artifact has
  IQ1_M experts, so none of its prompt steps was profiled. Their down products (640 inputs, not a
  multiple of IQ1_M's 256-value blocks) have no matrix route.

## Numerical checks

- **Kernels.** `ninfer_deepseek_v41_kernels_test` qualifies the executor's own kernels against FP64
  oracles at the release's shapes: the hyper-connections and their Sinkhorn normalization, the
  latent and indexer projections' norms, rotations and roundings, the compressors, the index scores
  and both selections, the sparse attention with its sinks and splits, the output's inverse
  rotation, routing, the clamped SwiGLU, the expert combination, the Engram rows and gate, and the
  activation guard of the integer matrix kernels.
- **Against an FP64 forward.** `tools/reference/deepseek_v41.py` runs the model in FP64 over the
  GGUF's exactly decoded blocks and the Engram GGUF's rows, with the release's attention roundings.
  Over the 1,112 scored tokens of the WikiText slice above, its negative log-likelihood sums to
  1238.7 against 1246.3 for the build that added the model on October 25 (perplexity 3.046 against
  3.067, 0.7% higher in NInfer, whose matrix kernels take BF16 activations rounded to ggml's q8_1
  blocks, as llama.cpp's do). NInfer's
  greedy next token matched the reference's argmax at 21 of 22 positions spread over the slice (the
  exception has a top-two logit gap of 0.32) and at 6 of the 10 positions where the reference's top
  two logits are closest (gaps of 0.01 to 0.04). The FP64 forward took 2 h 53 min on the
  Threadripper 3960X. Since then the GPU's IQ1_S, IQ1_M and IQ2_XXS products round step by step as
  the [CPU share](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-cpu-share) does, which changes the outputs; this check was not rerun.
- **Shared prompt passes.** `ninfer_deepseek_v41_shared_prompt_real_test`
  (`NINFER_DEEPSEEK_ARTIFACT`, and `NINFER_DEEPSEEK_ENGRAM_TABLE` for a separate table; the experts
  from the artifact's files, under the exact prefill tail, with the DSpark drafter when the artifact
  holds one) runs the prompts
  of four sequences in one pass, one past the 128-position window, and again with one cut over two
  passes. A pass repeats bit for bit, and each prompt reads the same bits beside other prompts of
  the same lengths, Engram rows and drafter taps included. The next decode step lies nearer each
  prompt run alone than any other prompt run alone, and so do the passes' last logits, all but one
  in each check. The rows lie up to 3.8 logits from alone (one chunk against two of the same prompt:
  up to 1.2).
- **The STQ product.** `ninfer_linear_stq_test` qualifies the STQ drafter's matrix product against
  an FP64 oracle over its own decode of the trellis words and sign vectors, at the drafter's shapes
  and 1 to 8 rows: `fc` (15,360 to 5,120), `wkv`, `wq_b` with BF16 output, `wo_b`, the shared
  expert's down product, the grouped `wo_a` (8 groups of 4,096 to 1,024) and the routed experts'
  gate and down products through expert ids, within 2·10⁻⁵ of the output's RMS (plus BF16's half
  step where the output is BF16); its decoder reproduces a PAIR1 vector from sushi's tests. The
  converter's tests convert a small STQ pack and compare each stored trellis, sign and vector with
  the pack's bytes.
- **The vision tower's kernels.** `ninfer_deepseek_v41_vision_kernels_test` qualifies them against
  FP64 oracles at the tower's widths: the residual with the next projection's RMS norm, the 2D
  rotation of Q and K (angles past 70 radians), the softmax, SwiGLU, the erf GELU with its bias,
  the aligner's unfold of whole and padded grids and the span's rows.
- **Images.** `ninfer_deepseek_frontend_test` checks the grid plans, the bicubic resize and padding
  of a synthetic picture and the patches and span of `examples/cli/media/natural_scene.png` against
  values the release's `image_processor.py` and Pillow wrote. `ninfer_deepseek_v41_vision_real_test`
  encodes that picture (55 × 37 patches, 13 × 19 aligner cells) with the resident and the streamed
  tower, whose rows are equal bit for bit, and compares them with the FP64 forward of
  `tools/reference/deepseek_v41_vision.py` over the mmproj's weights: on an RTX 4090 the worst
  row's cosine was 0.981 and the relative RMS error 2.6%, within the test's bounds of 0.98 and 3%;
  the tower rounds its matrices' inputs, Q, K, V and the attention probabilities to BF16 and keeps
  the residual in FP32. Served with `--vision`, the model read the CLI examples `image_chart`,
  `image_natural` and `multi_image_compare` correctly with either residency, with the same tokens.
