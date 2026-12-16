# Gemma and Flint results

Compare GPU throughput and context settings.

[Compare measurement methods](https://iamwavecut.github.io/ninfer-all/docs/performance.html#measurement-methods) · [GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards)

## Gemma 4 26B-A4B

Google's [QAT Q4_0 release](https://huggingface.co/WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-all)
with its MTP assistant, F16 KV (`bf16`) unless a row names another. The 26B and the dense 31B on
eight cards from one release build, with and without the `cp.async` MMQ tiles, are in
[GGUF models across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html).

### Engine rates

Prompt and decode in tok/s; llama.cpp on the same GGUF with flash attention:

| Card | Engine | Prompt 2,048 | Prompt 10,000 | Prompt 40,000 | Decode | after 10,000 | after 40,000 |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 (350 W) | NInfer | 6,566 | 6,045 | 4,698 | 215.4 | 190.4 | 162.2 |
| RTX 3090 (350 W) | llama.cpp | 4,925 | 4,697 | 3,767 | 168.6 | 151.7 | 135.7 |

| Card | Engine | Prompt 512 | Prompt 2,048 | Prompt 16,384 | Decode 128 | after 16,384 |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | NInfer | 5,068 | 6,976 | | 222.9 | |
| TITAN RTX | NInfer | 2,532 | 3,571 | 2,660 | 158.8 | 158.5 |
| Tesla V100 | NInfer | 2,631 | 3,005 | 2,572 | 167.7 | 145.3 |
| Tesla V100 | llama.cpp | 1,608 | 1,514 | | 120.0 | 108.7 |

The MTP assistant with 2 drafts decodes 435.2 tok/s on the RTX 3090 and 290.7 on the TITAN RTX
(engine, 512-token prompt; 0.95, 2.91 on both).

### KV formats on Gemma 4

Decode tok/s of 128 tokens on an RTX 3090 held at 300 W, the HauhauCS Balanced artifact, one
request, no drafts; prompts stay within 1.5% of F16 in every format:

| `--kv-dtype` | empty context | after 10,000 | after 40,000 |
|---|---:|---:|---:|
| `bf16` | 199.8 | 176.3 | 150.4 |
| `int8` | 195.0 | 175.2 | 149.2 |
| `rk8v4` | 194.6 | 175.9 | 149.7 |
| `rk4v4` | 193.8 | 175.5 | 150.5 |
| `rk4v4-e8` | 192.6 | 174.8 | 149.7 |
| `rk2v4-e8` | 185.6 | 167.7 | 144.7 |
| `fp8` | 177.9 | 154.7 | 130.5 |
| `k8v4` | 177.0 | 152.6 | 129.1 |
| `nvfp4` | 176.8 | 149.7 | 125.5 |

The FP8 and NVFP4 formats lose 11 to 17% already on an empty context: the RTX 3090 has no E4M3 or
E2M1 conversion instruction (sm_89 adds them), and those decodes run in software.

The longest `--max-context` that `ninfer-serve --max-concurrency 8` starts with on the RTX 3090,
HauhauCS artifact, context cache on, no vision tower:

| `--kv-dtype` | 8 sequences, MTP 2 | 8 sequences, no drafts |
|---|---:|---:|
| `bf16` | 24,576 | 36,864 |
| `int8` | 82,944 | 96,256 |
| `fp8` | 84,992 | 98,304 |
| `rk8v4` | 92,160 | 103,424 |
| `k8v4` | 94,208 | 105,472 |
| `nvfp4` | 163,840 | 179,200 |
| `rk4v4`, `rk4v4-e8` | 164,864 | 180,224 |
| `rk2v4-e8` | 173,056 | 186,368 |

Perplexity by format is in [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#quality-and-speed).

### Server

Ten chat requests one at a time to `ninfer-serve` on the RTX 3090, 384 generated tokens each; every
configuration generates the same tokens:

| Decode tok/s | greedy | after a 13,600-token prompt | sampled (T 1, top-k 64, top-p 0.95) |
|---|---:|---:|---:|
| no drafter | 209.1 | 186.0 | 207.9 |
| MTP 1 (acceptance 0.81) | 280.1 | 240.2 | |
| MTP 2 (0.70; 0.63 sampled) | 290.7 | 241.9 | 270.6 |
| MTP 3 (0.62; 0.55 sampled) | 293.7 | 229.2 | 268.0 |

llama.cpp's server with the same GGUF and drafter decodes the greedy requests at 131.4 tok/s, 186.4
with one draft, 201.6 with two and 195.2 with three. Parallel streams, total tok/s:

| Streams | no drafter | with the assistant |
|---:|---:|---|
| 1 | 208.4 | 295.5 with three drafts, 291.8 with two |
| 2 | 310.1 | 370.0 with one draft each |
| 3 | 354.7 | 365.7 with one draft each |
| 4 | 397.2 | 387.6 with one draft each, so four or more decode plainly |

On the Tesla V100 (window 28,672 tokens), short chat decodes 164.3 tok/s without a drafter and
226.3 with MTP 2 (0.70, 2.40); after 1,024 and 8,192 tokens 155.6 and 149.5, with MTP 2 187.7 and
167.0. Prompt time is 0.36 s at 1,024 tokens and 2.9 s at 8,192.

### Up to 64 requests at once

`ninfer-serve --max-concurrency 64 --kv-dtype rk8v4 --no-prefix-reuse`, `serve_load.py --profile chat`: N
short-chat requests of 256 tokens arrive together, EOS ignored; tok/s while all N decode at once
(`steady_tps`).

| Card | `--max-context` | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090, QAT Q4_0 | 1,024 | 499.7 | 705.1 | 1,079.4 | 1,374.8 | 1,656.0 |
| RTX 5090, QAT Q4_0 | 1,024 | 1,193.0 | 1,790.4 | 2,804.7 | 3,551.4 | 4,273.8 |

### Gemma 4, Flint and Inkling 2 with host experts at up to 64 requests

`ninfer-serve --max-concurrency 64 --kv-dtype rk8v4 --expert-residency host --expert-cache-mib
4096`, `--max-context` 1,024 for Gemma 4 26B and 2,048 for Flint and Inkling 2,
`serve_load.py --profile chat`: N short-chat requests of 256 tokens arrive together, EOS ignored;
tok/s while all N decode at once (`steady_tps`), November 28, one run each. Before, a wide call
(half a layer's experts or more) left the CPU no share of its misses on either kernel; `5d2358f4`
picked the kernel by the route table, and lab builds of that arithmetic forced each kernel on the
A40. Current is the default: the vector kernels with the CPU share
([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)).

| Model | Card | Build | 32 | 48 | 64 |
|---|---|---|---:|---:|---:|
| Gemma 4 26B-A4B, QAT Q4_0 | A40 | before, vector kernels | | 127.49 | 167.81 |
| | | before, matrix kernel | | 135.64 | 181.54 |
| | | current | 360.12 | 452.78 | 528.85 |
| Flint, UD-Q4_K_XL | A40 | before, vector kernels | | 53.62 | 79.40 |
| | | before, matrix kernel | | 55.47 | 81.45 |
| | | current | 149.76 | 179.33 | 238.57 |
| Inkling 2 Mini, UD-IQ4_XS | A40 | before, vector kernels | 41.30 | 56.10 | 78.74 |
| | | before, matrix kernel | 42.12 | 56.20 | 79.76 |
| | | current | 150.61 | 176.55 | 211.46 |
| Gemma 4 26B-A4B, QAT Q4_0 | RTX 3090 | `5d2358f4` | 92.61 | 138.73 | 183.87 |
| | | current | 204.45 | 261.75 | 321.92 |

The A40 and the RTX 3090 are the hosts of the Qwen3.6-35B-A3B table above. The matrix kernel's
first run of Inkling 2 at 64 requests failed one request, whose prompt had waited 120 s for its
turn; with the watchdog measuring only decoding requests, a second run served all 64 (79.76, the
median first token after 45.3 s). The current rows were
measured with the vector kernels forced, which the default now does: it gave 316.35 for Gemma 4
26B at 64 on the RTX 3090. The route table alone picks the matrix kernel for Inkling 2 at 48 and 64
requests and for Gemma 4 26B at 64; with the CPU share on vector calls but those calls on the matrix
kernel, Inkling 2 decoded 61.85 and 79.11 on the A40 and Gemma 4 26B 185.01 on the RTX 3090, and
with a 7,168 MiB cache Gemma 4 26B decoded 387.14 at 64 requests against 571.85 on the vector
kernels. Flint on the RTX 3090 (`--max-context 1024`: 64 sequences of 2,048 tokens do not fit
beside the cache) decoded 120.17 / 125.54 / 153.92 at 32 / 48 / 64 requests with the route table's
kernel and 125.27 / 129.15 / 167.15 on the vector kernels, 167.54 with the default.

### Shared prompt passes

`ninfer-serve --max-concurrency 64 --max-context 2048 --kv-dtype rk8v4` (Gemma 4 31B
`--max-concurrency 16`: 64 sequences of 2,048 tokens do not fit beside its weights; DeepSeek-V4.1
`--kv-dtype bf16 --expert-residency host` with its Engram table; Inkling 2 host rows
`--expert-residency host --expert-cache-mib 4096`), `serve_load.py --profile chat`: N short-chat
requests of 256 tokens arrive together, EOS ignored; the median and the last first token (ms),
tok/s over the whole load (`aggregate_tps`) and while all N decode at once (`steady_tps`). A40, November 28, one run each
(Inkling 2 with host experts: two loads on one server each, both shown). Before is `4d26602349`,
which prefilled the prompts one at a time; current runs their steps in [shared prompt
passes](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior).

| Model | N | Build | First token, median | Last first token | Aggregate | Steady |
|---|---:|---|---:|---:|---:|---:|
| Gemma 4 26B-A4B, QAT Q4_0 | 8 | before | 361.8 | 654.2 | 392.88 | 436.23 |
|  |  | current | 198.8 | 199.9 | 424.06 | 439.30 |
|  | 64 | before | 3,332.4 | 7,853.3 | 938.82 | 1,444.24 |
|  |  | current | 846.1 | 905.6 | 1,377.42 | 1,483.37 |
| Gemma 4 31B, QAT Q4_0 | 8 | before | 832.5 | 1,538.4 | 150.80 | 167.63 |
|  |  | current | 521.6 | 522.4 | 161.77 | 167.72 |
|  | 16 | before | 1,649.4 | 3,209.5 | 264.36 | 328.38 |
|  |  | current | 873.8 | 875.9 | 308.79 | 328.73 |
| Flint, UD-Q4_K_XL | 8 | before | 317.7 | 566.0 | 415.28 | 456.80 |
|  |  | current | 185.9 | 187.2 | 444.86 | 461.00 |
|  | 64 | before | 3,247.8 | 7,849.9 | 819.50 | 1,132.88 |
|  |  | current | 613.7 | 698.9 | 1,175.54 | 1,229.03 |
| Inkling 2 Mini, UD-IQ4_XS | 8 | before | 632.9 | 1,042.4 | 206.33 | 223.64 |
|  |  | current | 347.4 | 348.7 | 216.91 | 223.60 |
|  | 64 | before | 5,692.6 | 13,685.4 | 500.57 | 726.81 |
|  |  | current | 1,358.7 | 1,417.3 | 724.27 | 768.95 |
| Inkling 2 Mini, host experts | 8 | before | 3,297.9 | 5,161.8 | 98.70 | 127.77 |
|  |  | current | 1,371.7 | 1,372.8 | 119.05 | 128.42 |
|  | 64 | before | 25,171.0 / 26,544.2 | 63,474.4 / 64,780.4 | 132.67 / 131.54 | 216.34 / 216.57 |
|  |  | current | 2,587.4 / 2,710.8 | 2,724.3 / 2,851.4 | 207.75 / 198.01 | 213.26 / 203.41 |
| DeepSeek-V4.1-Flash, IQ1_M, host experts | 8 | before | 2,518.5 | 4,519.5 | 72.21 | 83.17 |
|  |  | current | 2,746.9 | 2,747.9 | 76.10 | 84.09 |
|  | 64 | before | 19,640.3 | 54,196.8 | 116.62 | 149.15 |
|  |  | current | 5,813.1 | 6,187.2 | 166.69 | 176.57 |

A shared pass gives all its prompts their first tokens together: DeepSeek-V4.1's eight first
tokens came after one 2.7 s pass, later than the median of eight passes one after another and
1.8 s before the last of them.

Steady decode is the same code in both builds; its window differs. Before, the last prompts
prefilled while the first requests decoded, so the window began late and, at 64 requests, without
the prefill rounds the earlier tok/s figures include. With host experts the device cache then held
the replies' experts when all 64 decoded: 63-68% of the routes hit it. Current starts all 64 replies
within 3 s of a cache that the prompts' routes placed: it decoded 320 tok/s for the first 5 s
(72% hits), fell to 179-192 tok/s while the cache traded the prompts' experts for the replies'
(48-58% hits, 25-60 s into the load) and recovered to 205 tok/s (62%); the whole load took 78.9 and
82.7 s against 123.5 and 124.6 s.

### Prompt spans with host and disk experts

`ninfer-serve --max-concurrency 1 --max-context 16384 --expert-residency host|disk`, with
`--expert-cache-mib 2048` or the automatic cache, `serve_load.py --profile document
--prompt-tokens 12000 --clients 1`: one document prompt of 10,615 to 11,726 tokens with the chat
template, a warm load and a timed one; the timed load's first token (ms) and the server's prefill
rate, and the decode rate of a 96-token greedy answer over a fixed 48,000-character document, whose
text both builds give the same. One RTX 4090 (PCIe 4.0 x16, 450 W, a 96-thread host with 503 GB of
RAM, disk experts read from a warm page cache), November 28, one run each. Before is `fffc5c73b1`,
which ran a prompt chunk by chunk; current runs it in [spans](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency) (the span
column, tokens; none where the cache holds every expert).

| Model | Experts | Build | Span | First token, ms | Prefill tok/s | Decode tok/s |
|---|---|---|---:|---:|---:|---:|
| Gemma 4 26B-A4B, QAT Q4_0 | host, 2 GiB cache | before | | 2,606 | 4,250 | 166.1 |
| | | current | 16,384 | 1,094 | 10,200 | 170.0 |
| | disk, 2 GiB cache | before | | 9,331 | 1,190 | 14.4 |
| | | current | 16,384 | 2,463 | 4,500 | 14.0 |
| | host, automatic cache | before | | 739 | 15,900 | 329.3 |
| | | current | | 737 | 15,900 | 330.1 |
| Inkling 2 Mini, UD-IQ4_XS | host, 2 GiB cache | before | | 6,310 | 1,870 | 64.5 |
| | | current | 16,384 | 2,447 | 4,910 | 62.9 |
| | disk, 2 GiB cache | before | | 22,271 | 548 | 6.0 |
| | | current | 16,384 | 6,037 | 2,260 | 6.3 |
| | host, automatic cache | before | | 1,669 | 7,280 | 173.3 |
| | | current | | 1,673 | 7,270 | 173.3 |
| Flint, UD-Q4_K_XL | host, 2 GiB cache | before | | 4,989 | 2,130 | 86.6 |
| | | current | 16,384 | 1,445 | 7,380 | 90.7 |
| | disk, 2 GiB cache | before | | 15,030 | 707 | 11.7 |
| | | current | 16,384 | 3,248 | 3,280 | 12.1 |
| | host, automatic cache | before | | 1,031 | 10,800 | 175.6 |
| | | current | 16,384 | 857 | 13,300 | 175.1 |

The automatic caches of Gemma 4 26B (3,840 slots) and Inkling 2 (3,072) hold every expert on this
card, so a chunk copies nothing and the current build runs those prompts chunk by chunk; Flint's
(10,471 of 12,032 experts) does not. The costs, measured in the same runs:

- **Memory.** With a fixed cache a span's rows stay in the workspace: 264 MiB more for Gemma 4 26B,
  192 MiB for Flint and 3,600 MiB for Inkling 2 (a whole call's buffers for each of 8 chunks; peak
  12,138 MiB against 8,538). Beside the automatic cache the span borrows them, and the first decode
  steps after it miss the experts it displaced: Flint's first request (4 tokens) decoded at 112.9
  and 117.9 tok/s against 144.4, its later ones at the same rate.
- **Spans beside a cache that holds every expert.** A first version ran spans there too: Gemma 4
  26B's first token came 781 to 830 ms after the prompt against 724 to 749, and its first request
  decoded at 109.3 tok/s against 245.5 (Inkling 2: 1,688 against 1,669 ms).
- **A span is one prompt step.** Other requests decode before and after it, not between its
  chunks. With `--max-concurrency 2` and the 2 GiB cache, a streaming 400-token greedy essay while
  a 48,000-character document prefilled: the essay's longest gap grew from 515, 1,064 and 950 ms
  to 1,085, 2,409 and 1,538 ms (Gemma 4, Inkling 2, Flint), its gaps over 200 ms summed 1.09, 2.41
  and 1.54 s against 1.89, 6.23 and 5.19 s, and the document's first token came after 2.38, 4.59
  and 2.38 s against 4.37, 9.03 and 6.62 s.
- **A message checkpoint moves to a span's end.** Two questions over one message of 4,357 to 4,866
  tokens with host experts and a 2 GiB cache: before, the first question kept a checkpoint at a
  chunk end and the second reused 2,048 (Gemma 4, Flint) or 4,096 (Inkling 2) tokens; current runs
  the message in one span and keeps none. With 8 output tokens the first question took 860, 1,720
  and 1,250 ms against 1,540, 3,370 and 2,720 (Gemma 4, Inkling 2, Flint), the second 730, 1,560
  and 1,090 ms against 1,010, 1,160 and 1,760: Inkling 2's second question is 400 ms slower. A
  lab build that kept the checkpoint at the chunk end, its span ending there, took 1,240, 2,730
  and 2,000 ms for the first question and 720, 1,160 and 1,040 ms for the second, slower over the
  two on all three.

## Flint

Recursive's Flint from Unsloth's
[UD-Q4_K_XL GGUF](https://huggingface.co/WaveCut/Flint-UD-Q4_K_XL-NInfer-all), F16 KV, one sequence.

### Engine rates

Prompt and decode in tok/s; llama.cpp b11804 on the same GGUF with flash attention. The 23.4 GiB of
weights fit only the RTX 5090, where both engines keep every expert on the GPU. On the 24 GB cards
NInfer keeps the experts in pinned host memory with the device cache it sizes itself (19 GiB), and
llama.cpp keeps the experts of its first four blocks on the CPU (`-ncmoe 4`, the fewest that run a
10,000-token prompt):

| Card | Engine | Prompt 2,048 | Prompt 10,000 | Decode | after 10,000 |
|---|---|---:|---:|---:|---:|
| RTX 5090 (575 W) | NInfer | 15,670 | 14,656 | 347.7 | 314.6 |
| RTX 5090 (575 W) | llama.cpp | 8,702 | 8,679 | 222.7 | 209.2 |
| RTX 4090 (500 W) | NInfer, host experts | 12,423 | 11,466 | 210.2 | 188.0 |
| RTX 4090 (500 W) | llama.cpp, `-ncmoe 4` | 4,868 | 4,725 | 165.7 | 149.4 |
| RTX 3090 (370 W) | NInfer, host experts | 6,225 | 5,755 | 161.4 | 140.2 |
| RTX 3090 (370 W) | llama.cpp, `-ncmoe 4` | 2,633 | 2,553 | 79.9 | 77.1 |

[Flint's measurements](https://iamwavecut.github.io/ninfer-all/docs/flint.html#measurements) name the hosts and add disk experts and context
lookup; [GGUF models across cards](https://iamwavecut.github.io/ninfer-all/docs/performance/gguf-cards-2026-11.html) has eight cards from one
release build.

### Up to 64 requests at once

`ninfer-serve --max-concurrency 64 --kv-dtype rk8v4 --no-prefix-reuse`, `serve_load.py --profile chat`: N
short-chat requests of 256 tokens arrive together, EOS ignored; tok/s while all N decode at once
(`steady_tps`).

| Card | `--max-context` | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090, UD-Q4_K_XL | 2,048 | 1,202.0 | 1,527.9 | 2,198.5 | 2,685.2 | 3,194.2 |
