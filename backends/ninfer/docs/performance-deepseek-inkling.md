# DeepSeek and Inkling results

Compare server and Engine measurements under the stated conditions.

[Compare measurement methods](https://iamwavecut.github.io/ninfer-all/docs/performance.html#measurement-methods) · [GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards)

## DeepSeek-V4.1-Flash

ISTA-DASLab's GSQ-RCO IQ1_M GGUF with its Engram table
([artifact](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-all)), BF16
caches, one request, greedy, thinking off, the same prompt tokens in both engines. One rented host:
an RTX 4090 (450 W, PCIe 4.0 x16), two 32-core AMD EPYC engineering samples and 409 GiB of RAM.
NInfer: `ninfer-serve` with host experts, by default with CPU threads computing a share of each
decode call's missing experts. Strata: 0.2.6, its latest release (`strata-dsv41` 0.1.51), all 6
experts, the flags its app starts the engine with and the four settings its tuner tries:

| Engine and settings | Decode, short answer | after 8,086 tokens | Prefill of 8,086 tokens |
|---|---:|---:|---:|
| NInfer | 38.9 | 31.4 | 938 |
| NInfer, `--expert-dma-share 1` (every miss copied) | 33.5 | 26.6 | 929 |
| NInfer `b3402a6fd` (prompts chunk by chunk, every miss copied) | 25.8 | 22.1 | 498 |
| Strata, `--dspark auto --dspark-conf 0.65` (its app) | 36.0 | 38.4 | 635 |
| Strata, `--dspark on` | 34.3 | 38.7 | 690 |
| Strata, `--dspark on --dspark-block 3` | 39.9 | 37.1 | 660 |
| Strata, `--cpu-threads 64` | 38.0 | 38.6 | 659 |
| Strata, `--mmap-experts off --ssd-cache 0` | 39.4 | 38.3 | 658 |

Strata computes 53 to 61% of the routed experts on its CPU threads beside the GPU. With the build
`7731f3d30` NInfer's device cache served 62 to 72% of the decode routes, its CPU share 16 to 22%,
and the GPU copied the rest
([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#the-cpu-share-on-one-rtx-4090)). With `--experts 5` (5 of the 6
experts, another model's output) Strata decodes 44.8 and 42.1 tok/s.

With Unsloth's DSpark drafter, October 26, the same prompts and host experts, on that host and
on an RTX PRO 6000 host (Threadripper PRO 7965WX), where the build before the CPU share copied every
miss:

| Card | Drafts | Decode, short answer | after 8,086 tokens | Prefill of 8,086 tokens |
|---|---|---:|---:|---:|
| RTX PRO 6000 (600 W) | none | 50.8 | 48.3 | 1,210 |
| RTX PRO 6000 (600 W) | `--spec dspark` | 83.1 | 75.0 | 1,290 |
| RTX 4090 (450 W) | none | 38.9 | 31.4 | 938 |
| RTX 4090 (450 W) | `--spec dspark` | 39.9 | 33.2 | 693 |
| RTX 4090 (450 W), `--expert-dma-share 1` | `--spec dspark` | 25.1 | 20.2 | 688 |

Strata 0.2.6 exited with an error in every configuration tried on the RTX PRO 6000 host
([the drafter](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter)). The published artifact carries the STQ drafter
since October 27, which keeps Unsloth's acceptance with half its device memory
([the STQ drafter](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-stq-drafter)).

NInfer's native release build of `b3402a6fd` on one GPU of a rented host per card, the same prompts:

| Card | Experts | Decode, short answer | after 8,086 tokens | Prefill of 8,086 tokens |
|---|---|---:|---:|---:|
| RTX PRO 6000 (600 W) | host | 48.0 | 45.3 | 1,310 |
| RTX PRO 6000 (600 W) | disk, page cache warm | 37.4 | 33.4 | 431 |
| RTX 5090 (575 W) | host | 29.2 | 22.5 | 499 |
| RTX 5090 (575 W) | disk, page cache warm | 12.5 | 10.5 | 181 |
| RTX 4090 (450 W) | host | 25.9 | 22.2 | 490 |
| RTX 4090 (450 W) | disk, page cache warm | 8.5 | 7.3 | 123 |

That build ran prompts chunk by chunk. [Prompt spans](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans) prefill the
8,086 tokens at 906 tok/s with host experts and 390 with disk experts on an RTX 4090 host of the
same type (EPYC 7K62), with the same decode rates.

ISTA-DASLab's expert-pruned Coder build
([artifact](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-all)),
November 4, the sm_89 build of `379c0d999` on an RTX 4090 host with a 64-core EPYC 7B13 (a container
of 61 CPUs): a 25-token code request answered with 256 tokens and a 7,775-token summary request
([the Coder build](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#coder-build)):

| Experts | Drafts | Decode, code answer | after 7,775 tokens | Prefill of 7,775 tokens |
|---|---|---:|---:|---:|
| host | none | 37.2 | 39.2 | 1,040 |
| host | `--spec dspark` | 47.9 | 44.3 | 1,020 |
| disk, page cache warm | none | 15.7 | 17.8 | 774 |

DeepSeek-V4.1-Flash has no pipeline stages; several GPUs divide only its routed experts
([expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)).
[DeepSeek-V4.1-Flash's measurements](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#measurements) add the hosts, the device
cache each card holds, context lookup, startup and what limits each engine.

### Up to 64 requests with host experts

`ninfer-serve --max-concurrency 64 --kv-dtype bf16 --expert-residency host --no-prefix-reuse --ngram-table <Engram table>`, `serve_load.py --profile chat`: N
short-chat requests of 256 tokens arrive together, EOS ignored; tok/s while all N decode at once
(`steady_tps`).

| Card | `--max-context` | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| A40, IQ1_M | 2,048 | 74.6 | 97.6 | 122.1 | 130.9 | 131.6 |

Rounds of more than eight requests run the routed experts on the vector kernels with the CPU's
share of their misses ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)): a round of 16 takes 164 ms, one of 64
486 ms.

## Looped DeepSeek-V4.1-Flash

Jason Titus's [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41) (two passes over blocks 24-35) on
the IQ1_M artifact, one RTX 4090 (450 W) whose host lets the container use 80 GiB of memory:
56,092 MiB of the experts pinned and 53,156 MiB read from the artifact's files at each step,
December 2, 2026. CLI, 256 greedy tokens after a 33-token code prompt, thinking off, decode in tok/s:

| Configuration | Base model | `r5a-000300`, `T = 2` |
|---|---:|---:|
| Host experts, no drafts | 5.3 | 4.7 |
| Host experts, DSpark | 5.6 | 4.7 |

The disk reads bound both rates; the rates with every expert pinned were not measured. Perplexity,
the tests and memory are in [the guide's measurements](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#deepseek-v41-measurements).

## Inkling 2 Mini

With [INT8 KV and three DSpark drafts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#inkling-2-mini), all eight cards decoded faster
at both prompt lengths. The first token arrived within 1% of the time without drafts.
The following F16 results use a separate Engine workload.

Thinking Machines' looped Inkling 2 Mini from Unsloth's [UD-IQ4_XS
GGUF](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all), F16 KV, one sequence, at
their default power limits, November 21, 2026: seventeen cards with the experts on the GPU and eight
of 8 to 16 GB with them in pinned host memory.

### Engine rates

Prompt of 10,000 tokens and decode of 128 in tok/s, the release packages against `llama-bench`
from Unsloth's llama.cpp prebuilt `b12588-mix-c0c3de8` on the same GGUF with flash attention,
three repetitions each:

| Card | NInfer-all prompt | llama.cpp prompt | NInfer-all decode | llama.cpp decode |
|---|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell Workstation Edition | 7,235 | 2,443 | 178.4 | 97.2 |
| RTX 5090 | 6,664 | 2,318 | 182.1 | 96.9 |
| RTX PRO 6000 Blackwell Server Edition | 6,434 | 2,176 | 158.0 | 84.4 |
| RTX 4090 | 4,537 | 2,307 | 140.1 | 75.0 |
| L40S | 3,985 | 2,201 | 113.8 | 65.2 |
| RTX 6000 Ada | 3,640 | 2,278 | 134.6 | 72.0 |
| RTX PRO 4500 Blackwell | 3,067 | 1,681 | 125.5 | 78.4 |
| RTX PRO 4500 Blackwell Server Edition | 2,568 | 1,512 | 112.4 | 71.1 |
| RTX 3090 | 2,046 | 1,236 | 112.0 | 59.5 |
| RTX A6000 | 1,980 | 1,151 | 99.1 | 55.9 |
| A40 | 1,897 | 1,051 | 85.3 | 50.8 |
| A100-SXM4-80GB | 1,925 | 1,136 | 107.1 | 47.6 |
| A100 80GB PCIe | 1,916 | 1,119 | 106.1 | 47.0 |
| Tesla V100-SXM2-32GB | 1,589 | 471 | 72.8 | 35.3 |
| RTX A5000 | 1,509 | 981 | 94.3 | 54.6 |
| RTX 4000 Ada | 1,450 | 924 | 64.7 | 45.7 |
| RTX A4500 | 1,280 | 843 | 81.5 | 49.5 |

With the experts in pinned host memory, against llama.cpp's own placement for the card
(`--fit-target 1024 --fit-ctx 10240`):

| Card | NInfer-all prompt | llama.cpp prompt | NInfer-all decode | llama.cpp decode |
|---|---:|---:|---:|---:|
| RTX 5080 | 3,238 | 1,377 | 116.5 | 41.3 |
| RTX 4080 Super | 2,953 | 1,379 | 104.4 | 59.2 |
| RTX 5070 | 2,048 | 724 | 83.5 | 35.6 |
| RTX 5060 Ti 16 GB | 1,502 | 793 | 72.1 | 45.6 |
| RTX 4060 Ti 16 GB | 1,308 | 719 | 53.8 | 39.4 |
| RTX A4000 | 1,002 | 486 | 57.2 | 37.7 |
| RTX 3060 12 GB | 759 | 387 | 48.8 | 24.8 |
| RTX 5060 8 GB | 1,074 | 293 | 33.1 | 14.7 |

The release's DSpark drafter, which drafts by default while one request runs, decodes a 384-token
greedy essay 1.06 to 1.33 times as fast as plain decoding on the cards with the experts on the GPU
and 0.97 to 1.11 times with them in host memory; on the RTX 3090 greedy answers decode 1.14 to 1.41
times as fast and sampled ones 0.99 to 1.24 times. With the experts in pinned host memory the 3090's
cache holds every expert and decodes at 100.3 tok/s, 117.8 with DSpark. [Inkling 2 Mini's
measurements](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#measurements) add the prompt of 2,048 tokens, decode after 10,000, the
drafter on each card, context lookup, concurrency, expert residency and expert parallelism over two
cards.

### Up to 64 requests at once

`ninfer-serve --max-concurrency 64 --kv-dtype rk8v4 --no-prefix-reuse`, `serve_load.py --profile chat`: N
short-chat requests of 256 tokens arrive together, EOS ignored; tok/s while all N decode at once
(`steady_tps`).

| Card | `--max-context` | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090, UD-IQ4_XS | 2,048 | 696.8 | 873.4 | 1,364.6 | 1,772.3 | 2,199.8 |
