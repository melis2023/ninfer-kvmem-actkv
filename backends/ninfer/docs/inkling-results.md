# Inkling 2 results

[Compare UD-IQ4_XS with and without DSpark](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#inkling-2-mini) on fixed prompts.
Use the tests below for comparisons with llama.cpp, quality and numerical checks.

[Return to Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html)

## Measurements

`ninfer_bench` against `llama-bench` from Unsloth's llama.cpp prebuilt
[`b12588-mix-c0c3de8`](https://github.com/unslothai/llama.cpp/releases/tag/b12588-mix-c0c3de8)
(upstream b12588 with Unsloth's Inkling 2 changes; mainline llama.cpp b12602 does not load the
GGUF, whose looped layers use Unsloth's layout) on the same UD-IQ4_XS GGUF (flash attention on, F16
KV), one sequence, three repetitions each, on an RTX 3090 (350 W, CUDA 12.8, build `86`, experts on
the GPU), November 21, 2026. NInfer-all's prompts are Inkling-tokenized text,
llama-bench's its own tokens. Decode after 10,000 tokens follows a 10,000-token prompt
(`-pg 10000,128` for NInfer-all, `tg128 @ d10000` for llama.cpp).

| Engine | Prefill 2,048 | Prefill 10,000 | Decode 128 | Decode after 10,000 |
|---|---:|---:|---:|---:|
| NInfer-all | 2,659 | 2,031 | 111.4 | 95.9 |
| llama.cpp | 1,301 | 1,228 | 58.6 | 55.9 |

NInfer-all against llama.cpp: 2.04, 1.65, 1.90 and 1.72 times. NInfer-all's spreads stay under 0.2%,
llama.cpp's under 3.9% (its prefill of 2,048 tokens ±50.6 tok/s). Before the split depth mixes,
the batched controllers and the sorted route ([what runs](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs)) NInfer-all decoded 88.9 and
79.0 tok/s and prefilled 2,663 and 2,030; the prefill rates moved by -0.15% and +0.06%.

- **DSpark.** The CLI on the same card, 384 tokens a request, reasoning first, without `--spec`
  (DSpark, 3 drafts adapting, floor 0.5) against `--spec none`, one run each. Greedy: an essay
  prompt 125.3 against 109.7 tok/s (1.14x), a Python task 154.5 against 109.9 (1.41x), a question
  about a 5,748-token document 126.0 against 99.7 (1.26x). At the release's temperature 1.0: the
  essay 108.8 and 115.4 with two seeds against 109.7 (0.99x and 1.05x), the Python task 136.5
  against 109.9 (1.24x). The text equals plain decoding's in every run that has a plain-decoding
  twin (greedy, and seed 1). A round accepts 1.46-1.90 tokens on the essay, 2.34-2.68 on the
  Python task and 2.36 on the document. llama.cpp's server with the same drafter
  (`--spec-type draft-dspark`, 7 drafts) decoded the greedy essay at 37.0 tok/s against its 57.3
  without it, 133 of 850 drafts accepted.
- **Fixed widths.** With the slower decode kernels before the split depth mixes, 3 drafts without
  a floor decoded sampled essays 0.87-0.95 times as fast as plain decoding and 1 draft 1.06-1.12
  times; 7 drafts with floor 0.6 decoded the greedy essay at 94.9 tok/s against 106.3 with 3 at
  the same floor. The floor 0.5 beside the adaptive width added 0.9-5.3% on five of six requests
  and cost 0.6% on the sixth.
- **Context lookup.** `--lookup-ngram 3` decoded the greedy essay at 111.6 tok/s and the Python
  task at 117.9, against 109.7 and 109.9 without drafts, with the same text. Three drafts a round
  are the default: on another RTX 3090 (350 W, CUDA 13.4.3, 2026-12-05; greedy, thinking off, two
  runs) `--lookup-ngram 4` with three decoded the repository's prose and code prompts, a summary of
  2K tokens of WikiText and that text repeated word for word at 123.5-124.3, 119.8-120.7,
  122.3-123.1 and 132.9-133.7 tok/s (without drafts 119.8-120.4, 119.6-120.3, 115.7-116.4 and
  115.6-116.1), with seven at 114.9-115.1, 116.9-117.2, 110.0-110.3 and 132.5, slower than without
  drafts on the first three: every visit verifies each row, and seven drafts proposed more text the
  answer did not repeat. All texts equal decoding without drafts.
- **Concurrency.** `ninfer-serve --max-concurrency 4`, four greedy chat requests of up to 256 tokens
  at once: 970 tokens in 4.9 s, 198.1 tok/s together (53.4-56.5 each); the first request's text
  equals its text alone, which decoded at 111.0 tok/s.
- **Expert parallelism.** Two RTX 3090s (350 W, CUDA 12.8, build `86`) without peer access, so
  the exchange stages through pinned host memory; `--devices 0,1 --tensor-parallel` gives each
  card 64 experts by measured bandwidth (0-63 and 64-127). One request at a time through
  `ninfer-serve`, 384 tokens, two passes alternating with one card. Without drafts the split
  decodes 89.4-91.6 tok/s through the server; in the CLI (`--spec none`) it decodes 86.7-91.6
  against one card's 110.2-111.8 on the same prompts, 0.78-0.82 times as fast, since every MoE
  block crosses the bus twice (86.7 with 32 experts on the first card and 96 on the second). DSpark with the automatic settings
  decodes the greedy essay at 120.0 and 120.7 tok/s against 90.4 and 91.1 (1.33x), the Python
  task at 154.6 and 155.2 against 90.7 and 91.6 (1.70x) and the essay at seed 7 at 105.3 and
  105.9 against 89.4 and 90.2 (1.18x), with plain decoding's text; one card with DSpark decodes
  them at 125.2-125.5, 144.1-144.9 and 114.4-115.0. Four greedy requests of 256 tokens at once
  (`--max-concurrency 4`, no drafts) decode 238.5 tok/s together on the split against 209.4 on
  one card (1.14x), each request's text equal to its text alone. With one request and an
  8,192-token context the server's devices use about 11,100 and 7,600 MiB against one card's
  18,300 MiB. Prompt rates over the split were not measured beyond a 33-token prompt. A
  [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#tesla-t10-two-cards) runs two Tesla T10s without peer
  access the same way, with prompts up to 261,760 tokens.

### Long contexts

`ninfer-serve --max-context 131072` on an RTX 3090 (350 W, PCIe 4.0 x16, CUDA 13.4.3, build
`75;80;86;89;120a`, MXFP8 KV, experts on the GPU), November 22, 2026: one greedy request of 256
tokens after each of three fixed prompts, one run each, with the [long-context
kernels](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs) and the build before them. The server's own prefill and decode rates:

| Prompt tokens | Prefill, before | Prefill | `--spec none` decode, before | `--spec none` decode | DSpark decode, before | DSpark decode |
|---:|---:|---:|---:|---:|---:|---:|
| 7,968 | 1.91k | 2.19k | 96.7 | 100.4 | 101.3 | 111.0 |
| 32,008 | 1.20k | 2.01k | 78.6 | 90.3 | 111.9 | 117.4 |
| 120,103 | 501 | 1.52k | 46.8 | 67.1 | 62.8 | 57.4 |

DSpark's text equals `--spec none`'s in both builds at every length; the text itself changed with
the far field's F16 probabilities and the new splits. DSpark's rate follows the drafts the text
accepts and the widths its rounds adapt to: after 120,103 tokens a round took 27.3 ms and kept 1.6
tokens, so plain decoding at 14.9 ms a token stays faster there; after 32,008 tokens a round took
21.1 ms and kept 2.5 tokens (plain decoding 11.1 ms a token), after 7,968 tokens 16.9 ms and 1.9
(10.0 ms). With 128 splits, grouping the verification rows took a round after 120,103 tokens from
30.1 to 28.8 ms (1.4 and 1.5 drafts a round). The prompt kernels' mean NLL over the first 200,000
bytes of WikiText `00.txt` (49,478 tokens, 16,384-token windows at an 8,192-token stride) is
1.739363 against 1.739591 before (-0.013%), and `ninfer-perplexity` scored them in 102 s against
125 s.

The DSpark columns above decode without the speculation gate. With it ([Adaptive
MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)), on another RTX 3090 (390 W, PCIe 4.0 x16, CUDA 13.4.3, the same
build targets) the same three requests decode, in tok/s:

| Prompt tokens | `--spec none` | DSpark without the gate (mean of 3 runs) | DSpark with the gate |
|---:|---:|---:|---:|
| 7,968 | 102.6 | 115.0 | 114.5 |
| 32,008 | 92.5 | 121.8 | 120.4 |
| 120,103 | 69.6 | 59.8 | 70.4 |

After 120,103 tokens the request decodes plainly most of the time: 70.4 against 59.8 tok/s
(1.18x), 1.2% above `--spec none`. After 7,968 and 32,008 tokens it keeps drafting, and its probes
of plain decoding cost 0.5% and 1.1%; the ungated runs spread by 0.5, 1.0 and 0.7 tok/s at the
three lengths. The text equals `--spec none`'s in every run.

The decode and verification attention on tensor cores, November 23, 2026: `ninfer-serve
--max-context 131072`, MXFP8 KV, one greedy request of 256 tokens after each of three fixed
prompts, one run each, with DSpark gated as above; the build before it (release 2026-11-22.6 on
the RTX 3090, master 3f82067 built alike on the RTX 5090) against the build with it. The server's
own decode rates, in tok/s:

| Card | Prompt tokens | `--spec none`, before | `--spec none` | DSpark, before | DSpark |
|---|---:|---:|---:|---:|---:|
| RTX 3090 (370 W, PCIe 4.0 x16) | 35 | 105.9 | 110.8 | 105.5 | 109.5 |
| | 32,070 | 90.8 | 99.9 | 100.6 | 121.7 |
| | 114,754 | 68.6 | 86.1 | 71.3 | 97.7 |
| RTX 5090 (600 W, PCIe 3.0 x16) | 35 | 168.1 | 179.7 | 186.4 | 192.9 |
| | 32,070 | 152.9 | 164.1 | 205.1 | 243.1 |
| | 114,754 | 129.7 | 144.3 | 165.6 | 190.4 |

Prompt chunks keep their kernels, and prefill stayed within 1% (after 114,754 tokens 1.31k against
1.32k tok/s on the RTX 3090, whose host also ran other tenants' jobs at a load average of about
50). DSpark's text equals `--spec none`'s in both builds after every prompt on both cards, and so
does the CLI's after 32,070 tokens with each KV format (`mxfp8`, `bf16`, `int8`, `rk8v4`, `rk4v4`)
on the RTX 5090; the text itself changed with the kernel's rounding. With `--spec none` after
32,070 tokens the CLI on the RTX 3090 decoded at 99.7 tok/s against 90.6 with `int8`, 101.6
against 90.7 with `rk8v4`, 101.5 against 90.5 with `rk4v4` and 95.6 against 90.1 with `bf16`.

The kernel alone, in µs, against the SIMT kernel at the split each uses: random caches at the
model's 8 KV heads and 24 query heads, 114,754 keys (the F16 window ring: 1,024 keys, 16 splits):

| GPU | Splits | MXFP8 decode | MXFP8, four verification rows | F16 decode | F16 window ring |
|---|---|---:|---:|---:|---:|
| Quadro RTX 6000 | 288 → 18 | 1,083.5 → 572.6 | 3,054 → 1,326 | 1,003 → 916 | 25.1 → 20.3 |
| RTX 3090 | 328 → 20 | 625 → 294 | 1,861 → 689 | 605 → 545 | 21.9 → 12.0 |
| RTX 4090 | 512 → 32 | 324.8 → 271.0 | 873 → 332 | 556.5 → 507.7 | 15.5 → 9.4 |
| RTX 5090 | 512 → 42 | 207.0 → 158.1 | 458 → 236 | 329.7 → 290.5 | 14.4 → 10.3 |

These are the kernel's first form, whose products and sums the compiler could fuse; with every
rounding explicit it took 293.4, 689.4, 544.9 and 12.6 µs on the RTX 3090 and 158.5, 240.0, 289.8
and 10.2 µs on the RTX 5090. Against an FP64 oracle both kernels' outputs have the same error (relative RMS 1.705e-3 with
MXFP8 after 114,754 keys, mostly the BF16 output's rounding). On a Tesla V100, whose tensor-core
products are emulated, the tensor-core kernel took 1,914 µs against the SIMT kernel's 1,235
(MXFP8) and 1,624 against 841 (F16), so Volta keeps the SIMT kernel.

The window visits' splits, December 2, 2026 (CUDA 13.4.3, build `75;80;86;89;120a`): 40 calls on
random F16 rings of 1,024 keys in one CUDA Graph, µs a call with the 16 splits before and the
splits each card takes now:

| GPU | Splits | One row | Four rows | Eight rows |
|---|---|---:|---:|---:|
| RTX 3060 (170 W) | 16 → 10 | 27.8 → 23.1 | 54.3 → 42.3 | 95.3 → 74.0 |
| RTX 3090 (390 W) | 16 → 12 | 13.7 → 13.4 | 25.5 → 21.1 | 39.3 → 30.3 |
| A40 (300 W) | 16 → 12 | 17.0 → 16.7 | 29.0 → 24.5 | 42.3 → 33.6 |
| RTX 4090 (450 W) | 16 → 12 | 11.3 → 11.4 | 16.2 → 12.3 | 20.6 → 17.3 |
| RTX 5090 (575 W) | 16 → 12 | 10.5 → 10.7 | 14.8 → 11.4 | 20.3 → 18.1 |

`ninfer-serve` (host experts, greedy, 512 tokens after a 16,338-token prompt, two requests each) on
the A40 decoded at 78.3 and 78.4 tok/s against 78.1 and 78.2 with `--spec none`, and at 113.7 and
113.7 against 110.5 and 110.9 with DSpark (+2.8%); after prompts of 50-82 tokens, whose windows
are not full, both builds' rates stayed within 0.8%. On an RTX 3060 (PCIe 4.0 x16) a build with
these splits decoded after the same prompt at 46.2, 46.2, 45.5 and 45.6 tok/s against master's
45.3, 45.3, 45.4 and 45.4 with `--spec none`; that build also loaded the relative bias in 16-byte
pieces and issued the combine's loads eight splits ahead, both dropped since: at the splits each
card takes now they changed one row's call by -1.8% (RTX 3060) to +4.8% (RTX 5090) and four or
eight rows' by -3.3% to +4.5%. The text after the 16,338-token prompt changed with the splits'
rounding; DSpark's equals `--spec none`'s in every run.

The near field of prompt chunks on tensor cores, November 23, 2026: the CLI (`--greedy
--max-context 131072 --max-new 4 --spec none`, MXFP8 KV, experts on the GPU, CUDA 13.4, build
`75;80;86;89;120a`) after two fixed prompts, master db39615 against the same tree with the kernel,
the two builds alternating. The CLI's prefill rate, in tok/s:

| Card | Prompt tokens | Prefill, before | Prefill |
|---|---:|---:|---:|
| RTX 3090 (350 W, PCIe 4.0 x16) | 32,070 | 1.98k, 1.96k | 2.76k, 2.75k |
| | 114,754 | 1.44k | 1.83k |
| RTX PRO 4500 Blackwell (200 W, PCIe 4.0 x16) | 32,070 | 3.17k, 3.16k | 3.97k, 3.95k |
| | 114,754 | 2.43k | 2.88k |

Both builds give the same first tokens after both prompts on both cards. On the RTX 3090 the
114,754-token prefill spends 62.8 s in GPU kernels: the far field 29.2 s (46.5%), the near field
6.0 s (9.6%). The mean NLL over the first 200,000 bytes of WikiText `00.txt` (49,478 tokens,
16,384-token windows at an 8,192-token stride) is 1.739533 against 1.739363 on the RTX 3090
(+0.010%) and 1.739307 against 1.739413 on the RTX PRO 4500 (-0.006%); `ninfer-perplexity` scored
them in 68.1 s against 84.5 s and in 46.8 s against 54.3 s.

The far field at two blocks a multiprocessor with a plane's next tile held as its stored bits,
November 23, 2026: the same CLI runs, master 4e1561d against the same tree with both changes, the
two builds alternating. The CLI's prefill rate, in tok/s:

| Card | Prompt tokens | Prefill, before | Prefill |
|---|---:|---:|---:|
| RTX 3090 (350 W, PCIe 4.0 x16) | 32,070 | 2.73k, 2.73k | 2.87k, 2.87k |
| | 114,754 | 1.83k | 2.13k |
| RTX PRO 4500 Blackwell (200 W, PCIe 4.0 x16) | 32,070 | 3.98k, 3.95k | 4.15k, 4.14k |
| | 114,754 | 2.88k | 3.31k |

Both builds give the same first tokens, and the mean NLL above is 1.739533 with both on the RTX
3090: the changes move no bits. On the RTX 3090 the far field of the 114,754-token prefill took
29.2 s of GPU time before, 24.9 s with the staged bits alone and 19.9 s with both (36.9% of 53.8
s); with F16 keys and values (`--kv-dtype bf16`) it takes 16.7 s at one block a multiprocessor and
15.1 s at two. With the staged bits alone the CLI prefilled at 2.78k tok/s (32,070 tokens) and
1.95k (114,754) on the RTX 3090, 4.06k and 3.06k on the RTX PRO 4500. F16 products for MXFP8's
codes times their power-of-two scale, exact against the FP32 path for every pair of codes and every
exponent, moved the far field from 19.9 to 19.2 s on the RTX 3090 and the RTX PRO 4500's prefill
from 4.18k, 4.16k to 4.16k, 4.14k and from 3.34k to 3.29k, so the decode keeps its FP32 products.

Turing and Volta, November 23, 2026: the release image of master 5342f9f (`cuda13.4`, and
`cuda12.9` on the V100) on Vast.ai cards at their default power limits, experts on the GPU, MXFP8
KV; the CLI's prefill of the 32,070-token prompt as above and `ninfer-perplexity` over the same
49,478 WikiText tokens:

| Card | Prefill, 32,070 tokens (tok/s) | Mean NLL |
|---|---:|---:|
| RTX 3090 (420 W, PCIe 3.0 x16) | 3.24k | 1.739533 |
| Quadro RTX 6000 (250 W, PCIe 3.0 x16) | 1.51k | 1.739427 |
| Tesla V100-SXM2-32GB (300 W) | 1.02k | 1.739296 |

The Quadro RTX 6000 runs both fields on tensor cores (the far field at one block a
multiprocessor); the V100 keeps the SIMT kernels for the near field. The RTX 3090's NLL equals its
value above. A 600-token greedy reply (`--max-context 4096`) decoded at 75.2 tok/s with DSpark and
68.7 without drafts on the Quadro RTX 6000, 85.2 and 67.3 on the V100, and 144.4 and 120.5 on the
RTX 3090.

The far field at two groups of 32 rows a block, November 24, 2026: release 2026-11-24.2 (master
6e1937e) against the Native release build of master 03ac425f26 with the change, on rented cards at
their default power limits, experts on the GPU, the two builds alternating, one run each. The CLI
(`--greedy --max-new 32`, DSpark) after the 114,754- and 32,070-token prompts above, and on the RTX
4090 after a 195,073-token prompt; the RTX 4090 ran Unsloth's UD-Q4_K_XL converted by master's
converter, the other cards the published UD-IQ4_XS artifact. The CLI's prefill rate, in tok/s:

| Card | KV | Prompt tokens | Prefill, before | Prefill |
|---|---|---:|---:|---:|
| RTX 4090 (450 W, CUDA 13.4) | `rk8v4` | 195,073 | 4.17k, 4.12k | 4.54k, 4.53k |
| | `mxfp8` | 195,073 | 4.05k | 4.51k |
| | `rk4v4` | 195,073 | 4.09k | 4.49k |
| | `int8` | 114,754 | 5.01k | 5.37k |
| | `bf16` | 114,754 | 5.04k | 5.23k |
| | `mxfp8` | 32,070 | 6.52k | 6.68k |
| | `rk8v4` | 32,070 | 6.56k | 6.70k |
| RTX 3090 (350 W, CUDA 13.4) | `mxfp8` | 114,754 | 2.20k | 2.30k |
| | `rk8v4` | 114,754 | 2.21k | 2.30k |
| | `mxfp8` | 32,070 | 2.97k | 3.03k |
| RTX 5090 (575 W, CUDA 13.4) | `mxfp8` | 114,754 | 6.86k | 7.13k |
| | `rk8v4` | 114,754 | 6.89k | 7.11k |
| | `mxfp8` | 32,070 | 8.86k | 9.00k |
| A100-SXM4-40GB (400 W, CUDA 13.4) | `mxfp8` | 114,754 | 2.27k | 2.45k |
| | `rk8v4` | 114,754 | 2.28k | 2.45k |
| | `mxfp8` | 32,070 | 2.82k | 2.89k |
| Quadro RTX 6000 (250 W, CUDA 13.4) | `mxfp8` | 114,754 | 1.19k | 1.40k |
| | `rk8v4` | 114,754 | 1.18k | 1.39k |
| | `mxfp8` | 32,070 | 1.50k | 1.58k |
| Tesla V100-SXM2-32GB (300 W, CUDA 12.9) | `mxfp8` | 114,754 | 453 | 533 |
| | `rk8v4` | 114,754 | 467 | 532 |
| | `mxfp8` | 32,070 | 1.02k | 1.11k |

Both builds wrote the same text after every prompt, and each card's mean NLL over the first 200,000
bytes of WikiText `00.txt` (49,478 tokens, 16,384-token windows at an 8,192-token stride) and over
one 110,592-token window of the 114,754-token prompt's text is the same with both. `ninfer-perplexity`
scored them at these rates, in tok/s:

| Card | 16,384-token windows, before | 16,384-token windows | 110,592-token window, before | 110,592-token window |
|---|---:|---:|---:|---:|
| RTX 4090 (UD-Q4_K_XL) | 1,608.7 | 1,615.6 | 2,049.0 | 2,079.0 |
| RTX 3090 | 791.5 | 793.8 | 1,124.6 | 1,137.8 |
| RTX 5090 | 2,079.7 | 2,087.9 | 2,553.6 | 2,612.7 |
| A100-SXM4-40GB | 779.0 | 789.1 | 1,095.9 | 1,177.8 |
| Quadro RTX 6000 | 447.8 | 448.9 | 737.4 | 744.9 |
| Tesla V100-SXM2-32GB | 348.6 | 349.6 | 275.3 | 277.6 |

Other tenants' jobs loaded the RTX 3090's host (load average 58 at the start) and the V100's (2 to
78). The RTX 4090's prompts ran with each KV format the family stores. On the V100 two groups in
every block scored at 346.0 tok/s (three runs, against 348.6 three times) and 269.0 and 268.0
(against 275.3 and 275.4): a 256-row call has 32 such blocks for 80 multiprocessors. Its scoring
rates above are the build that runs one group a block there, which wrote the same NLL, prefilled the
two prompts at 536 and 1.11k tok/s and wrote the same texts.

### The mainline drafter

Since November 24 the published artifacts carry the drafter in llama.cpp's mainline layout,
Unsloth's root `dspark-Inkling-2-Mini-Q8_0.gguf`: its feature mixtures stored as softmax rows and
its Markov output folded with the release's BF16 head, where the earlier file left that fold to the
Engine, which used the target's quantized head (Q6_K in UD-IQ4_XS). Every other object of the six
artifacts keeps its bytes. Against release 2026-11-23.11 with the earlier UD-IQ4_XS artifact on one
RTX 3090 (350 W, PCIe 4.0 x16, a CUDA 13.4.3 build), the CLI's 384 tokens a request, DSpark by
default, the two builds alternating, one run each, in tok/s:

| Request | `--spec none` | Earlier drafter | Mainline drafter | Drafts accepted, earlier / mainline |
|---|---:|---:|---:|---:|
| essay, greedy | 119.1 | 128.8 | 127.9 | 155 of 354 / 155 of 350 |
| Python task, greedy | 119.9 | 172.5 | 175.3 | 245 of 358 / 245 of 358 |
| question about a 5,542-token document, greedy | 114.2 | 141.5 | 143.8 | 224 of 392 / 224 of 390 |
| essay, seed 1 | 118.1 | 122.3 | 124.2 | 120 of 265 / 117 of 248 |
| essay, seed 2 | 119.1 | 125.8 | 123.6 | 144 of 311 / 136 of 288 |
| Python task, seed 2 | 118.0 | 159.4 | 160.3 | 229 of 385 / 230 of 381 |

Every DSpark run's text equals its `--spec none` twin's in both builds. With 7 drafts a round over
256 greedy essay tokens the earlier drafter had 137 of 804 drafts accepted (74.8 tok/s), the
mainline one 138 of 797 (75.8 tok/s). The GPU keeps 15.1 GiB of weights with the drafter instead
of 15.0 and plans 16.9 GiB for a 12,288-token sequence in both builds: the folded table is now a
weight rather than workspace the Engine filled at startup. DSpark figures in this section dated
before November 24 come from the earlier drafter.

### DFlash2

incoai's DFlash2 drafter in the UD-IQ4_XS artifact ([converting](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#converting)) against DSpark on one
RTX 3090 (350 W, PCIe 4.0 x16, an EPYC 7R32 host), a CUDA 13.4.3 build, `ninfer-serve
--max-context 40960`, experts on the GPU, MXFP8 KV, 384 tokens a request (the GSM8K question stops
at 94), reasoning first, one run each, in tok/s:

| Request | `--spec none` | DSpark (default) | DFlash2, 3, floor 0.5 | DFlash2, 7, floor 0.5 | DFlash2, 7 adapting, floor 0.5 |
|---|---:|---:|---:|---:|---:|
| essay, greedy | 115.1 | 129.9 | 143.0 | 138.2 | 131.9 |
| Python task, greedy | 114.6 | 159.3 | 150.9 | 165.1 | 165.7 |
| GSM8K question, greedy | 118.4 | 176.1 | 199.1 | 196.3 | 200.2 |
| summary of a 5,753-token document, greedy | 108.8 | 158.8 | 98.7 | 84.3 | 107.9 |
| summary of a 27,145-token document, greedy | 104.2 | 132.2 | 118.4 | 118.8 | 115.4 |
| essay, seed 1 | 113.0 | 117.5 | 101.2 | 101.9 | 107.3 |
| essay, seed 2 | 114.1 | 119.3 | 104.7 | 109.3 | 104.7 |
| Python task, seed 2 | 116.7 | 137.7 | 138.0 | 120.5 | 133.6 |

Every run's text equals `--spec none`'s. DFlash2 is faster than DSpark on the short greedy
requests: by 1.5-10.1% on the essay, -5.3 to +4.0% on the Python task and 11.5-13.7% on the GSM8K
question. It is slower on both documents (0.53-0.68 times DSpark on the 5,753-token one, 0.87-0.90
on the 27,145-token one) and at temperature 1 (0.86-0.92 times on the essays; 0.88-1.00 on the
Python task). Its window is the reason for the documents: with 7 drafts and no floor the CLI's
rounds accepted 4.12 tokens on a 1,593-token slice of the document (DSpark 3.32) and 2.06 on the
whole document (DSpark 3.14), where the summary draws on text more than 2,048 positions back, which
DSpark's full-attention layers see. Essays after 3,111 and 6,045 tokens of unrelated text kept 2.50
and 2.51 (DSpark 1.97 and 2.03), so the ring's wrap costs nothing by itself. At temperature 1 the
target keeps a draft only while it equals its own draw, so acceptance follows the target's
probability of the draft, and DFlash2's 7-draft rounds (about 31 ms against 9 for a plain step)
lose more than they gain. 7 drafts without a floor decoded the greedy essay at 106.6 tok/s and the
5,753-token document at 60.3.

The first pass of the same matrix, beside a one-core compile on the host, gave the same order; the
adapting settings moved by up to 17% between passes (DSpark on the 27,145-token document 112.6
then 132.2, from 165 then 216 accepted drafts), as the controller and the timing gate react to
round times; the fixed settings moved by 7% at most. The drafter adds 0.6 GiB of weights (15.2 GiB
against DSpark's 15.1) and plans 147 MiB for its ring of 2,048 positions and workspace; the server
started with 5.19 GiB free against 5.22 with DSpark.

The six published artifacts carry the drafter. Release `2026-11-24.7` on another RTX 3090 (350 W,
PCIe 4.0 x16, a Threadripper 3960X host), the CLI's 384-token greedy essay at `--max-context
12288`, November 24, one run each, in tok/s (tokens a round in parentheses):

| Artifact | `--spec none` | DSpark (default) | DFlash2, 7, floor 0.5 |
|---|---:|---:|---:|
| UD-IQ1_M | 135.2 | 136.5 (1.87) | 148.2 (2.55) |
| UD-Q2_K_XL | 131.2 | 147.3 (1.98) | 158.8 (2.80) |
| APEX-I MiniPlus V2.1 | 132.6 | 135.8 (1.62) | 141.5 (2.39) |
| UD-Q3_K_XL | 123.7 | 140.6 (1.89) | 134.5 (2.90) |
| UD-IQ4_XS | 119.0 | 130.7 (1.99) | 134.8 (2.82) |
| UD-Q8_K_XL, host experts | 71.3 | 87.4 (2.08) | 95.4 (3.01) |

Every run's text, reasoning included, equals `--spec none`'s. On UD-Q3_K_XL DFlash2 is 4.3% slower
than DSpark despite its longer rounds. UD-IQ4_XS's Python task gave 120.2, 176.6 (2.80) and 178.0
(4.26); its essay at temperature 1.0 (seed 1) 118.8 plain and 116.7 (2.17) with DFlash2; DFlash2
with host and disk experts 127.9 and 126.1 with the device run's text. At this context the ring and
workspace take 107 MiB. Release `2026-11-24.6` runs the new UD-IQ4_XS file with DSpark (129.9 tok/s)
and with `--spec none` (119.7), with the same text.

### APEX-I MiniPlus

IsValorum's APEX-I MiniPlus V2.1 (12.9 GiB with its Q8_0 tower and the DSpark drafter) on a rented
A40 (300 W, PCIe 4.0 x16, CUDA 12.8, build `86`), November 21, 2026:

- **Speed.** `ninfer_bench`, three repetitions: prefill of 2,048 tokens 2,776 tok/s, of 10,000
  tokens 2,128; decode of 128 tokens 104.3 tok/s, 90.2 after 10,000. UD-IQ4_XS on another A40
  host ([below](#across-cards)) gave 2,432, 1,897, 85.3 and 75.5; this was not an A/B on one host.
  The CLI's 384-token greedy essay on a third A40 (300 W, PCIe 4.0 x16, a CUDA 13.4.3 build,
  November 24, the mainline drafter), one run each: 103.0 tok/s with `--spec none`, 110.2 with
  DSpark (1.66 tokens a round), 94.1 with host experts and 93.9 with disk experts, all with the
  same text; UD-IQ4_XS there 89.7 and 107.0 (2.06).
- **Quality.** Perplexity on the first 40,000 bytes of WikiText (`--kv-dtype bf16`, 9,718 scored
  tokens): a mean NLL of 1.870942 (perplexity 6.494411) against UD-IQ4_XS's 1.859871 (6.422907),
  +0.60%.
- **Memory.** With every expert on the GPU: 12.1 GiB of weights, 12.5 GiB with the drafter. One
  sequence plans 13.8 GiB of the GPU at 8,192 tokens and 14.5 GiB at 32,768 without the drafter,
  14.7 and 15.5 GiB with the tower and the drafter; no 16 GB card has run it.
  `--expert-residency host` pins 10.9 GiB of host memory for the routed experts and keeps 1.16 GiB
  of weights and two 1,002 MiB layer banks on the GPU; `host` and `disk` (the A40's cache held
  every expert) gave the device run's 384 greedy tokens byte for byte.
- **Images.** The image prompt of examples/cli/messages/image_natural.json (greedy) names the
  mailbox's 24 and the sun on the right, as UD-IQ4_XS does.

### Smaller quantizations

Unsloth's UD-IQ1_M (8.3 GiB), UD-Q2_K_XL (9.5 GiB) and UD-Q3_K_XL (13.5 GiB), each with the Q8_0
tower and the DSpark drafter, on a rented RTX 3090 (350 W, PCIe 4.0 x16, CUDA 12.8), November 21,
2026, one run each; the essay columns on another RTX 3090 (350 W, PCIe 4.0 x16, a CUDA 13.4.3
build) on November 24 with the mainline drafter:

| Quantization | Unsloth's KLD to UD-Q8_K_XL | Mean NLL, 40 KB WikiText | Essay, `--spec none` | Essay, DSpark | GPU plan: 8K, `--spec none` / 32K, tower and DSpark |
|---|---:|---:|---:|---:|---:|
| UD-IQ1_M | 0.0867 | 1.929600 (+3.75%) | 135.4 tok/s | 139.2 (1.84 a round) | 9.2 / 10.9 GiB |
| UD-Q2_K_XL | 0.0595 | 1.901978 (+2.26%) | 131.3 | 144.5 (1.98) | 10.4 / 12.1 GiB |
| UD-Q3_K_XL | 0.0174 | 1.861615 (+0.09%) | 122.9 | 140.8 (1.95) | 14.4 / 16.1 GiB |

The NLL differences are against UD-IQ4_XS's 1.859871 (`--kv-dtype bf16`, 9,718 scored tokens).
With `--expert-residency host` (6.3, 7.5 and 11.4 GiB pinned) or `disk` each gave the device
run's 384 greedy tokens, reasoning included, byte for byte, as did DSpark, on both dates; the
3090's cache held every expert. Each names the mailbox's 24 and the sun on the right in the image
prompt of examples/cli/messages/image_natural.json. No card under 24 GB has run them.

### GSQ-RCO

ISTA-DASLab's [GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
(revision `fd437345`) choose a ggml type for every tensor by a search under a size budget; the
artifacts carry the smallest, IQ2_S (2.75 bits a weight), and the largest, IQ3_S (3.50). Both keep
the token table and the 24 relative projections in BF16 and the other matrices as ggml blocks:
[gate; up] banks of IQ1_S to IQ2_S (IQ2_S) or IQ1_S to IQ3_S (IQ3_S: IQ3_XXS in 6 layers and IQ3_S
in 4), down banks Q2_0 or IQ4_NL, attention and head Q4_K to Q8_0 and IQ4_XS. With the Q8_0 tower,
Unsloth's DSpark drafter and incoai's DFlash2 drafter they convert like UD-IQ4_XS
([converting](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#converting)) to 10,472,926,720 bytes (9.75 GiB) and 12,922,322,944 bytes
(12.0 GiB), in 19 and 20 seconds on the host below.

The CLI's 384-token greedy essay (`--spec none` unless named) on a rented RTX 3090 (350 W, PCIe 4.0
x16, a Threadripper 3960X host, a CUDA 13.4.3 build), November 26, 2026, against master's build of
that day, which ran every call of these files on BF16 rows ([what runs](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs)), the two
builds alternating, in tok/s:

| Quantization | Master's build | This build | Host experts | Disk experts | DSpark | DFlash2, `--draft-min-p 0.5` | Mean NLL, 40 KB WikiText |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO IQ2_S | 106.4, 106.9 | 141.3, 141.6 | 123.1 | 124.9 | 140.5 (1.50 a round) | 142.3 (2.28) | 1.949484 (+4.87%) |
| GSQ-RCO IQ3_S | 99.7, 100.4 | 129.8, 130.9 | 115.3 | 115.6 | 132.8 (1.57) | 138.7 (2.43) | 1.880629 (+1.16%) |

UD-IQ4_XS decoded the essay at 118.2 tok/s on the same host and scored a mean NLL of 1.858990 there
(`--kv-dtype bf16`, 9,718 scored tokens), the base of the NLL differences. On this text IQ2_S
(9.75 GiB) scores worse than UD-IQ1_M (8.87 GiB, 1.929600) and UD-Q2_K_XL (10.1 GiB, 1.901978), and
IQ3_S (12.0 GiB) between UD-Q2_K_XL and APEX-I MiniPlus (13.5 GiB, 1.870942); those three were
scored by the build of November 21 ([above](#smaller-quantizations)), which gave UD-IQ4_XS
1.859871, 0.05% more. ISTA-DASLab measured task scores instead: 94.3% (IQ2_S) and 99.2% (IQ3_S)
of the release's average over AIME25, GPQA-Diamond and LiveCodeBench v6.

On the 1,150 WikiText tokens that `tools/reference/inkling2.py` scores in FP64
([numerical checks](#numerical-checks)), NInfer-all scores a mean NLL of 1.674014 against 1.671201
(+0.17%) for IQ2_S and 1.599721 against 1.596036 (+0.23%) for IQ3_S. Master's build gives IQ2_S the
same 1.674014, and both builds give UD-IQ4_XS 1.560974 against 1.559721 (+0.08%). What makes the
GSQ-RCO differences larger has not been found.

- **The two builds.** The essays differ from the first tokens on: master's build multiplies BF16
  rows, this one q8_1 rows, and the activations round differently; both texts read alike. Within
  this build the host, disk, DSpark and DFlash2 runs wrote the `--spec none` text byte for byte.
  In the host and disk runs of the table the device cache held all 3,072 experts and the CPU
  computed none.
- **CPU share.** With a 1,024 MiB cache (`--expert-cache-mib 1024`) host experts decoded the essay
  at 67.3 and 57.2 tok/s with `--expert-dma-share 0.5` (11 pinned threads computed 12.5% and 14.7%
  of the routes), 66.5 and 49.5 with `1` (the GPU copies every miss) and 45.8 and 37.1 with `0`
  (the CPU computes every miss, 33.0% and 40.4% of the routes); disk experts 21.0 and 14.8 with
  `0.5`. Every run wrote the device run's text byte for byte.
- **Drafting.** DSpark accepted 1.50 and 1.57 tokens a round, against 1.84 to 1.98 for Unsloth's
  smaller quantizations on November 24, and decoded the essay 0.99 and 1.02 times as fast as
  `--spec none`; DFlash2 1.01 and 1.06 times as fast.
- **Memory.** 8.35 and 10.6 GiB of weights on the GPU, 9.14 and 11.4 GiB with the tower and DSpark.
  One sequence with the tower and DSpark plans 10.9 and 13.2 GiB of the GPU at 12,288 tokens, 11.3
  and 13.6 GiB at 32,768 and 11.9 and 14.2 GiB at 65,536 (`configs/inkling2-mini.ini`); 10.0 and
  12.3 GiB at 12,288 with `--spec none`. `--expert-residency host` pins 6.74 and 8.87 GiB for the
  routed experts and keeps 1.61 and 1.76 GiB of weights and two layer banks of 780 and 921 MiB on
  the GPU.
- **Images.** Both name the mailbox's 24 and the sun on the right in the image prompt of
  examples/cli/messages/image_natural.json (greedy).

### UD-Q8_K_XL

Unsloth's UD-Q8_K_XL, the reference of Unsloth's KL measurements, keeps BF16 attention, token
table, head and layers 20-23's experts, and NVFP4 experts in layers 0-19. Every value of layers
20-23's experts is an MXFP8 value, and the artifact stores them as `mxfp8` rows: 19.1 GiB with the
tower and both drafters, against 22.7 GiB with BF16 banks. The CLI's 384-token greedy essay
(`--spec none`) on a rented RTX 3090 (370 W, PCIe 4.0 x16, a CUDA 13.4.3 build), November 25, 2026,
one run each, against the artifact with BF16 banks under master's build of that day, in tok/s:

| Experts | MXFP8 banks | BF16 banks |
|---|---:|---:|
| on the GPU | 81.7 | 79.7 |
| in pinned host memory | 76.5 | 70.8 |
| read from the file | 76.2 | 62.0 |

All six runs wrote the same text. With host or disk experts the MXFP8 cache held all 3,072
experts (100% hits) and the BF16 cache 2,341 (99.2%), and the 25-token prompt prefilled at 330 to
344 tok/s against 52 to 109: a prompt chunk copies whole layer banks, half as large in MXFP8.

On sm_80 and newer cards, products of 1,024 expert pairs or more run on tensor cores. On a rented
RTX 5070 (250 W, Linux, a CUDA 13.4.3 build), November 30, 2026,
`ninfer_bench -p 4096 -n 32 --expert-residency host` prefilled 4,096 tokens at 1,925.8 and
1,925.5 tok/s against 1,659.1 and 1,663.3 on CUDA cores (+15.9%, runs ordered A B B A), and
decoded at 41.63 tok/s in all four runs.

- **Memory.** 17.7 GiB of weights (21.3 with BF16 banks), 18.4 GiB with the tower and DSpark; one
  sequence plans 19.3 GiB of the GPU at 12,288 tokens with `--spec none`, and 20.2, 20.6 and
  21.2 GiB at 12,288, 32,768 and 65,536 tokens with the tower and DSpark, so
  `configs/inkling2-mini.ini` fits a 24 GB card (1.69 GiB free after startup on the RTX 3090). At
  the CLI's 2,048 tokens 3.90 GiB stay free after startup instead of 809 MiB, and prompts run in
  chunks of 2,048 tokens instead of 1,024. `--expert-residency host` pins 14.6 GiB of host memory
  (18.3 with BF16 banks) and keeps 3.07 GiB of weights and two layer banks of 2,005 MiB together
  (3,888) on the GPU.
- **Drafting, KV formats and two cards.** Another RTX 3090 of the host (420 W, PCIe 3.0 x16) gave
  the BF16 banks' text with DSpark (81.3 tok/s, 1.56 tokens a round; 79.6 with BF16 banks), DFlash2
  (76.9; 76.0), each `--kv-dtype` and both cards dividing the experts (`--tensor-parallel`, 64.7;
  64.1).
- **Quality.** Measured with BF16 banks, whose products the MXFP8 rows reproduce bit for bit, on a
  rented RTX A6000 (300 W, PCIe 4.0 x16, CUDA 12.8), November 21: a mean NLL of 1.857855 on the
  40 KB WikiText slice (`--kv-dtype bf16`, 9,718 scored tokens), against UD-IQ4_XS's 1.859871
  (-0.11%). Host, disk and DSpark runs gave the device run's 384 greedy tokens byte for byte; the
  image prompt gives the mailbox's 24 and the sun on the right.

### Tess 4.5

Migel Tissera's [Tess-4.5-26B-A3B](https://huggingface.co/migtissera/Tess-4.5-26B-A3B) is an
agentic-coding fine-tune of Inkling 2 Mini. Its
[NVFP4 GGUF](https://huggingface.co/migtissera/Tess-4.5-26B-A3B-GGUF) converts like the other
quantizations ([converting](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#converting)). The
[published artifact](https://huggingface.co/WaveCut/Tess-4.5-26B-A3B-NVFP4-NInfer-all) (17.7 GiB)
keeps that GGUF byte for byte, with incoai's DFlash2 drafter of the base model, ggml-org's Q8_0
vision tower, as in the Inkling 2 Mini artifacts (Tess's BF16 tower equals the base's, and the
Q8_0 matrices are its Q8_0 form), and the DSpark drafter re-quantized to IQ4_NL from the
repository's BF16 file (373 MB, 749 in BF16). On a rented RTX 3090 (350 W, PCIe 4.0 x16), November
27, 2026, one run each:

| Prompt, greedy, up to 384 tokens | `--spec none` | DSpark (a round) | DFlash2, `--draft-min-p 0.5` | Host experts, DSpark |
|---|---:|---:|---:|---:|
| agentic task with tools (a tool call, 46 tokens) | 115.4 tok/s | 203.2 (3.54) | 190.7 | 191.8 |
| Python task | 116.1 | 142.8 (2.21) | 137.5 | 135.8 |
| explanation | 116.4 | 139.8 (2.15) | 135.0 | 132.7 |
| question in Russian | 116.2 | 113.1 (1.67) | 112.1 | 107.1 |

- **Text.** Every drafted and host-memory run wrote its `--spec none` twin's text. In Russian both
  drafters decode about 3% slower than `--spec none`. The speeds were measured on a file with a
  4-bit tower, whose objects outside the tower equal the published file's byte for byte; from the
  published file release `2026-11-27.5` wrote the same text with `--spec none`, DSpark and DFlash2.
- **Drafter quantization.** At 7 drafts a round over the four prompts the IQ4_NL drafter had 666 of
  3,637 drafts accepted, the BF16 drafter 667 of 3,628, Q8_0 666 of 3,635 and Q4_K 662 of 3,663.
- **Vision tower.** Against the BF16 tower's output rows on nine images the Q8_0 tower has a mean
  cosine of 0.99965, a first percentile of 0.9970 and a relative RMS error of 2.3%; on the five
  rendered images its greedy answers state the same facts as the BF16 tower's.
- **Memory.** 16.4 GiB of weights on the GPU, 16.8 GiB with DSpark; one sequence of 8,192 tokens
  plans 18.0 and 18.4 GiB of the GPU. With `--vision --max-context 65536` the server leaves
  2.64 GiB of the card free.
- **Not measured.** No perplexity and no task benchmark. The GGUF was compared with the checkpoint
  on two experts of layers 0 and 20 only: layer 0's NVFP4 values are equal, layer 20's Q8_0 differs
  from the checkpoint's MXFP8 by 0.54-0.55% relative RMS.

#### Tess 4.5 Prime heretic

[Tess-4.5-26B-A3B-Prime-heretic](https://huggingface.co/WaveCut/Tess-4.5-26B-A3B-Prime-heretic) is a
decensored version of Duckets'
[Tess-4.5-26B-A3B-Prime](https://huggingface.co/Duckets/Tess-4.5-26B-A3B-Prime), which is Tess 4.5
with nokeep's Prime LoRA merged. It follows harmful instructions and has no safety layer. The
[published artifact](https://huggingface.co/WaveCut/Tess-4.5-26B-A3B-Prime-heretic-NVFP4-NInfer-all)
(17.7 GiB) differs from the Tess 4.5 artifact only in the attention matrices and the expert banks;
the vision tower, both drafters and every other weight are byte-identical. Layers 0-19 keep the
checkpoint's NVFP4 experts, and layers 20-23 hold its MXFP8 experts as Q8_0. On an RTX 3090 Ti
(power limit 375 W of 450 W, CUDA 13.4 build), one run each:

| Prompt, greedy, up to 384 tokens | `--spec none` | DSpark (a round) | DFlash2, `--draft-min-p 0.5` |
|---|---:|---:|---:|
| agentic task with tools | 124.9 tok/s | 216.5 (3.58) | 215.2 |
| Python task | 125.2 | 150.0 (2.20) | 150.0 |
| explanation | 125.5 | 153.8 (2.24) | 153.1 |
| question in Russian | 125.3 | 123.7 (1.69) | 123.5 |

- **Text.** Both drafters wrote the `--spec none` text on all four prompts. In Russian both decode
  about 1% slower than `--spec none`. Neither drafter was retrained for this checkpoint.
- **Refusals.** With thinking on, Heretic's refusal keywords matched 4 of 100
  `mlabonne/harmful_behaviors` answers, as for the checkpoint in Transformers, against 100 of 100
  for Tess-4.5-26B-A3B-Prime, and 1 of 25 `mlabonne/harmless_alpaca` answers (a list of film ideas),
  against none for either checkpoint.
- **Memory.** One sequence of 8,192 tokens plans 17.9 GiB of the GPU with `--spec none`, 18.3 GiB
  with DSpark and 18.6 GiB with DFlash2.
- **Not measured.** No task benchmark.

### Across cards

For server latency use the [three-task comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#inkling-2-mini). It measures 128 decode
steps after the first token. The CLI rates below cover a single essay.

The release packages of master on cards rented from RunPod and Vast.ai, November 21, 2026:
`e64a7089`, and `b0b49ba6` (the same Linux code with an MSVC fix) on the RTX 3090, the A100 80GB
PCIe, the RTX 4000 Ada, the RTX A4500, both Server Editions and the Vast.ai cards; `cuda12.9` before
Blackwell and `cuda13.4` on it. They ran the benchmarks above and the CLI's 384-token greedy essay
with DSpark (the default) and with `--spec none`, one run each. Every card ran at its default power
limit. The cards of 20 GB and more and the Tesla V100-SXM2-32GB kept the experts on the GPU, on x16
links: PCIe 5.0 with pinned host-to-device copies of 56.3 and 56.9 GB/s for the two Server Editions,
PCIe 3.0 with 12.4 GB/s for the V100, PCIe 4.0 with 23.4 to 28.6 GB/s for the rest (the other
Blackwell cards, PCIe 5.0 devices, linked at 4.0 on these hosts). The RTX A4500 had no built-in
device profile; it ran with the one `ninfer-calibrate` measured on it first, which the build now
carries. llama-bench ran with one thread per CPU of the container's quota where the host set one:
with its default of one thread per host CPU, 120 threads on the RTX 5090 host's 17 CPUs prefilled
2,048 tokens at 1,677 tok/s and 128 threads on the A100 host's 13.6 CPUs at 966, against 2,446 and
1,249 with the quota's count.

NInfer-all / llama.cpp, tok/s:

| Card | Power limit | Prefill 2,048 | Prefill 10,000 | Decode 128 | Decode after 10,000 |
|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell Workstation Edition | 600 W | 8,965 / 2,687 | 7,235 / 2,443 | 178.4 / 97.2 | 160.2 / 93.8 |
| RTX 5090 | 575 W | 8,367 / 2,446 | 6,664 / 2,318 | 182.1 / 96.9 | 163.6 / 90.1 |
| RTX PRO 6000 Blackwell Server Edition | 600 W | 7,848 / 2,312 | 6,434 / 2,176 | 158.0 / 84.4 | 143.5 / 81.0 |
| RTX 4090 | 450 W | 5,847 / 2,665 | 4,537 / 2,307 | 140.1 / 75.0 | 125.3 / 71.0 |
| L40S | 350 W | 5,053 / 2,509 | 3,985 / 2,201 | 113.8 / 65.2 | 102.8 / 61.3 |
| RTX 6000 Ada | 300 W | 4,722 / 2,428 | 3,640 / 2,278 | 134.6 / 72.0 | 120.2 / 68.0 |
| RTX PRO 4500 Blackwell | 200 W | 3,872 / 1,939 | 3,067 / 1,681 | 125.5 / 78.4 | 112.1 / 74.1 |
| RTX PRO 4500 Blackwell Server Edition | 165 W | 3,228 / 1,742 | 2,568 / 1,512 | 112.4 / 71.1 | 100.6 / 67.3 |
| RTX 3090 | 350 W | 2,656 / 1,402 | 2,046 / 1,236 | 112.0 / 59.5 | 96.7 / 56.1 |
| RTX A6000 | 300 W | 2,577 / 1,307 | 1,980 / 1,151 | 99.1 / 55.9 | 86.5 / 52.4 |
| A40 | 300 W | 2,432 / 1,224 | 1,897 / 1,051 | 85.3 / 50.8 | 75.5 / 47.4 |
| A100-SXM4-80GB | 400 W | 2,388 / 1,249 | 1,925 / 1,136 | 107.1 / 47.6 | 91.5 / 46.1 |
| A100 80GB PCIe | 300 W | 2,376 / 1,230 | 1,916 / 1,119 | 106.1 / 47.0 | 90.7 / 45.3 |
| Tesla V100-SXM2-32GB | 300 W | 2,124 / 566 | 1,589 / 471 | 72.8 / 35.3 | 64.4 / 34.2 |
| RTX A5000 | 230 W | 2,001 / 1,061 | 1,509 / 981 | 94.3 / 54.6 | 80.7 / 51.0 |
| RTX 4000 Ada | 130 W | 1,907 / 1,139 | 1,450 / 924 | 64.7 / 45.7 | 57.4 / 42.2 |
| RTX A4500 | 200 W | 1,683 / 963 | 1,280 / 843 | 81.5 / 49.5 | 70.1 / 46.4 |

NInfer-all prefills 1.68 to 3.75 times as fast as llama.cpp at 2,048 tokens and 1.52 to 3.38 times
at 10,000, and decodes 1.42 to 2.26 times as fast, 1.36 to 2.00 times after 10,000 tokens. The
prefill gap is widest on the Tesla V100 (3.75 times at 2,048 tokens), then on the RTX 5090 and both
PRO 6000s (3.34 to 3.42 times), where llama.cpp prefills at about the RTX 4090's rate; on the other
cards it is 1.68 to 2.19 times. The decode gap is narrowest on the RTX 4000 Ada (1.42 times). Both
A100s prefill no faster than the A40 in either engine (NInfer-all 2,376 and 2,388 against 2,432
tok/s), while their decode follows their memory bandwidth (106.1 and 107.1 against 85.3).

The essay, tok/s; on every card DSpark's text equals plain decoding's:

| Card | Plain | DSpark | DSpark against plain | Tokens a round |
|---|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell Workstation Edition | 176.0 | 231.3 | 1.31x | 2.08 |
| RTX 5090 | 179.4 | 213.3 | 1.19x | 1.71 |
| RTX PRO 6000 Blackwell Server Edition | 155.8 | 207.0 | 1.33x | 2.08 |
| RTX 4090 | 138.4 | 159.2 | 1.15x | 1.72 |
| L40S | 112.8 | 129.5 | 1.15x | 1.89 |
| RTX 6000 Ada | 132.9 | 151.6 | 1.14x | 1.89 |
| RTX PRO 4500 Blackwell | 124.2 | 132.9 | 1.07x | 1.65 |
| RTX PRO 4500 Blackwell Server Edition | 111.2 | 118.2 | 1.06x | 1.68 |
| RTX 3090 | 110.6 | 125.7 | 1.14x | 1.91 |
| RTX A6000 | 97.6 | 110.1 | 1.13x | 1.70 |
| A40 | 84.4 | 97.3 | 1.15x | 1.70 |
| A100-SXM4-80GB | 105.7 | 123.1 | 1.16x | 1.74 |
| A100 80GB PCIe | 105.0 | 122.1 | 1.16x | 1.73 |
| Tesla V100-SXM2-32GB | 72.1 | 82.6 | 1.15x | 1.70 |
| RTX A5000 | 92.8 | 101.0 | 1.09x | 1.73 |
| RTX 4000 Ada | 64.0 | 69.4 | 1.08x | 1.67 |
| RTX A4500 | 81.3 | 88.7 | 1.09x | 2.10 |

Five cards (A40, A100-SXM4-80GB, L40S, RTX PRO 4500 Blackwell and RTX 3090) ran twice, the first
four on another host of the same type with the quota's thread count, the RTX 3090 against the source
build above. NInfer-all's rates moved by at most 2.9% (the PRO 4500's prefill of 2,048 tokens),
under 0.9% on the 3090, and the tables hold the second runs. llama.cpp on the 3090, with its quota's
31 threads, prefilled 2,048 tokens at 1,402 tok/s against 1,301 in the table above.

#### Experts in host memory

The model's 15.1 GiB of weights do not fit on the cards of 8, 12 and 16 GB. On these NInfer-all kept
the routed experts in pinned host memory (`--expert-residency host`) beside the device cache it
sizes itself, and llama-bench ran with `--fit-target 1024 --fit-ctx 10240`: llama.cpp fits the model
to the card itself, with llama-server's default margin of 1024 MiB, and keeps on the CPU what does
not fit. The cards ran on Vast.ai hosts at their default power limits on PCIe 4.0: x16 links with
pinned host-to-device copies of 24.5 to 28.9 GB/s, the x8 links of the RTX 4060 Ti, RTX 5060 Ti and
RTX 5060 at 13.4, 14.4 and 14.5 GB/s. CPU threads compute part of both engines' expert work;
llama-bench ran one thread per CPU of the container's quota.

NInfer-all / llama.cpp, tok/s:

| Card | Power limit | Host CPU, llama.cpp threads | Prefill 2,048 | Prefill 10,000 | Decode 128 | Decode after 10,000 |
|---|---:|---|---:|---:|---:|---:|
| RTX 5080 | 360 W | Ryzen 9 7900, 23 | 4,044 / 1,607 | 3,238 / 1,377 | 116.5 / 41.3 | 104.1 / 48.2 |
| RTX 4080 Super | 320 W | Ryzen 9 5950X, 30 | 3,788 / 1,708 | 2,953 / 1,379 | 104.4 / 59.2 | 92.1 / 57.5 |
| RTX 5070 | 250 W | Core i5-11600KF, 11 | 2,542 / 778 | 2,048 / 724 | 83.5 / 35.6 | 78.9 / 34.9 |
| RTX 5060 Ti 16 GB | 180 W | Ryzen 5 7500F, 11 | 1,871 / 892 | 1,502 / 793 | 72.1 / 45.6 | 64.4 / 43.8 |
| RTX 4060 Ti 16 GB | 165 W | Ryzen 9 7900X, 11 | 1,689 / 918 | 1,308 / 719 | 53.8 / 39.4 | 47.2 / 31.0 |
| RTX A4000 | 140 W | EPYC 7B13, 30 | 1,363 / 629 | 1,002 / 486 | 57.2 / 37.7 | 49.1 / 34.7 |
| RTX 3060 12 GB | 170 W | Threadripper PRO 3945WX, 5 | 1,002 / 430 | 759 / 387 | 48.8 / 24.8 | 42.3 / 24.0 |
| RTX 5060 8 GB | 145 W | Ryzen 9 5950X, 30 | 1,267 / 305 | 1,074 / 293 | 33.1 / 14.7 | 28.8 / 14.4 |

NInfer-all prefills 1.84 to 4.15 times as fast as llama.cpp at 2,048 tokens and 1.82 to 3.66 times
at 10,000, and decodes 1.37 to 2.82 times as fast, 1.41 to 2.26 times after 10,000 tokens; the
widest gaps are on the RTX 5060, RTX 5070 and RTX 5080, the narrowest on the RTX 4060 Ti, on an x8
link, and on the RTX A4000, whose host ran at a load average of 52 to 69 from other tenants.
NInfer-all's device cache held 9.8 to 10.3 GiB of the 13.1 GiB of experts on the 16 GB cards, 6.2
and 6.4 GiB on the 12 GB ones and 2.2 GiB on the 8 GB one; on the essay it served 98.5 to 99.1%,
94.5 and 94.8%, and 76.7% of the expert routes. NInfer-all's spreads stayed at or under 2.8%.
llama.cpp's decode spread most on the RTX 5080, 34.7 to 46.0 tok/s between repetitions, and there it
decoded faster after 10,000 tokens than without them (48.2 against 41.3).

The essay with the experts in host memory, tok/s; DSpark's text equals plain decoding's on every
card:

| Card | Plain | DSpark | DSpark against plain | Tokens a round |
|---|---:|---:|---:|---:|
| RTX 5080 | 114.1 | 126.1 | 1.11x | 1.64 |
| RTX 4080 Super | 102.1 | 112.9 | 1.11x | 1.72 |
| RTX 5070 | 80.9 | 79.2 | 0.98x | 1.75 |
| RTX 5060 Ti 16 GB | 70.3 | 72.1 | 1.03x | 2.07 |
| RTX 4060 Ti 16 GB | 52.3 | 55.7 | 1.07x | 1.66 |
| RTX A4000 | 59.5 | 63.2 | 1.06x | 1.68 |
| RTX 3060 12 GB | 47.4 | 48.8 | 1.03x | 1.69 |
| RTX 5060 8 GB | 33.6 | 32.5 | 0.97x | 1.71 |

With the experts in host memory DSpark gains 0.97 to 1.11 times, less than on the cards that keep
them on the GPU; the RTX 5070 and RTX 5060 decode 2.1% and 3.3% slower with it. The RTX 4080 Super
ran NInfer-all on two hosts, a Threadripper 3990X and a Ryzen 9 5950X: its benchmark rates moved by
at most 2.9% (decode after 10,000 tokens, 89.5 against 92.1 tok/s), the CLI's plain essay by 4.0%
(98.2 against 102.1), and the tables hold the second host. The first plan put every expert of
llama.cpp on the CPU (`-ot exps=CPU`); so it prefilled 10,000 tokens at 346 tok/s and decoded at
18.1 on the RTX 5070, against 724 and 35.6 with its fit, and at 338 and 7.7 on the first RTX 4080
Super host, against 1,379 and 59.2 with the fit on the second.

The RTX 5060 also ran with the experts on disk (`--expert-residency disk`, the host's NVMe, the
artifact evicted from the page cache before each start, which the runs then refill: 5.1 of its 15.6
GiB were cached during the second essay): it prefilled 2,048 and 10,000 tokens at 617 and 591 tok/s
and decoded at 9.6 tok/s, 8.3 after 10,000 tokens; the essay decoded at 8.8 tok/s, 8.7 with DSpark,
with the same text as with host experts. CPU threads computed 22.1% of the essay's expert routes
from the file, and copies brought 47.8 GiB to the card over its 384 tokens.

## Numerical checks

- **Kernels.** `ninfer_inkling2_kernels_test` qualifies the executor's own kernels against FP64
  oracles at Inkling 2 Mini's shapes: the depth mixes, the controllers, the attention's clips,
  convolutions, relative bias and sinks, the residual updates, routing and SiTU; the split rows,
  the batched controller products and the sorted route against their one-block forms bit for bit;
  verification rows of two to four positions against decode rows bit for bit (FP32 partials of
  every split and the outputs) at every position of two spans, 200 positions with 16 splits and 48
  with one; the CPU's expert products against the GPU's; LoopCD-Hidden's update of the current
  state and the core blocks. `ninfer_inkling2_dspark_kernels_test`
  qualifies the drafter's kernels (its uniform-block attention over window rings and full caches,
  its mixes, rotations, the recurrent head's steps, ties to the lower id).
  `ninfer_inkling2_vision_kernels_test` qualifies the tower's kernels.
- **Against an FP64 forward.** `tools/reference/inkling2.py` runs the model in FP64 over the GGUF's
  exactly decoded blocks. On 1,150 WikiText tokens (past the 1,024-position window) NInfer-all
  scores UD-IQ4_XS a mean NLL of 1.560974 against its 1.559721 (+0.08%) with the build of
  November 26, 1.560199 (+0.03%) with that of November 21; GSQ-RCO's files in [GSQ-RCO](#gsq-rco).
- **Against llama.cpp.** Perplexity on 120 KB of WikiText (`--context 4096 --stride 2048`) over the
  six 4,096-token windows both score alike: a mean NLL of 1.733757 against llama.cpp's 1.734757
  (-0.06%); per window -0.30% to +0.08% (llama.cpp's windows read from its four-digit running
  perplexities). On 40 KB, device, host and disk experts give the same perplexity, 6.415115.
- **Expert parallelism.** With a three-token prompt every call stays within eight tokens, where one
  card also sums the experts in fixed point: the split's 384 greedy tokens equal one card's byte
  for byte, with and without DSpark. A prompt chunk weighs the experts' rows in fixed point on the
  split and in FP32 on one card, so after the 33-token essay prompt the split's greedy text departs
  from one card's after about 150 tokens; 64/64 and 32/96 experts give the same text, with and
  without DSpark, and the same perplexity. On the first 40 KiB of WikiText (`--kv-dtype bf16`)
  the split scores a mean NLL of 1.866484 against one card's 1.866193 (+0.016%).
- **Shared loop KV.** `ninfer_inkling2_loop_kv_real_test` (`NINFER_INKLING_ARTIFACT`; with
  `NINFER_INKLING_EXPERTS=host` or `disk` its experts there) runs `last-full` in every KV format
  and `last-all` in MXFP8 against the per-pass executor, whose state goes out as an image before
  each call and comes back with the earlier passes' caches of the shared layers replaced by the last
  pass's, so the call reads what the shared mode reads through the same kernels. A first prompt
  chunk, a second chunk far enough in for the far field, a decode step, a verification of four
  rows kept up to its second and a decode step after it give the same logits bit for bit; an image
  holds four of the eight full-attention visits' rows a position (`last-all` also 20 of the 40
  rings), and a sequence loaded from one decodes as the sequence it came from.
- **LoopCD-Logits.** `ninfer_loop_test` qualifies the combine against an FP64 oracle of Eq. 3 and
  4 over the 200,058 logits, a narrower sampled vocabulary, ties of the two largest, a largest
  logit outside the vocabulary, per-lane weights with an idle lane and up to 64 columns: within one
  BF16 rounding, a column of weight 0 unchanged, a column alone as in its call.
  `ninfer_inkling2_loop_cd_real_test` (`NINFER_INKLING_ARTIFACT`; with `NINFER_INKLING_EXPERTS=host`
  or `disk` its experts there and its prompts in spans; `NINFER_INKLING_DRAFTER=dspark`, `dflash2`
  or `none` the drafter it binds, by default DSpark) takes the reference's oracle from the
  definition: the artifact's config with one pass, whose executor runs the prelude, the core once
  and the coda with caches of their own. Two prompt chunks, a decode step, a verification of four
  rows kept up to its second, a decode step after it, two branches, a shared prompt pass of two
  sequences and a decode step of both give, bit for bit, the combine of the default executor's
  logits and the one-pass executor's, fixed (omega 0.5) and adaptive (omega 1.0); omega 0 gives
  the default's logits, executors without CUDA Graphs and with the DSpark or DFlash2 drafter give
  the same logits, and a sequence loaded from its image decodes as the sequence it came from.
- **Shared prompt passes.** `ninfer_inkling2_shared_prompt_real_test` (`NINFER_INKLING_ARTIFACT`)
  runs the prompts of four sequences in one pass, one past the 1,024-position window, and again with
  one cut over two passes. A pass repeats bit for bit, and each prompt reads the same bits beside
  other prompts of the same lengths. The next decode step lies nearer each prompt run alone than any
  other prompt run alone, and so do the passes' last logits, all but one in each check. The rows lie
  up to 1.3 logits from alone (one chunk against two of the same prompt: up to 1.25).
- **The vision tower.** `ninfer_inkling2_vision_real_test` (`NINFER_INKLING_VISION_ARTIFACT`,
  `NINFER_INKLING_VISION_IMAGE` and `NINFER_INKLING_VISION_DIR`, with the rows of
  `tools/reference/inkling2_vision.py` there) runs examples/cli/media/natural_scene.png, a
  40 x 26-patch grid, through the device tower against the FP64 reference of the artifact's
  mmproj: worst row cosine 0.999172 and relative RMS error 0.90% with the BF16 tower, 0.999283 and
  0.93% with the Q8_0 tower; the overlay tower gives the same rows bit for bit. Against the BF16
  tower's reference the Q8_0 tower scores 0.998210 and 1.66%, and the two FP64 references differ by
  0.999272 and 1.39%: the Q8_0 matrices' own rounding. ggml-org's and IsValorum's Q8_0 mmprojs hold
  the same tensors byte for byte and give the same rows. The GGUF product, which quantizes each
  input to q8_1 as llama.cpp does, scored 0.974362 and 2.67% against the Q8_0 reference, so the
  tower decodes the blocks to BF16 rows instead. On examples/cli/messages/image_natural.json
  (greedy) both towers name the mailbox's 24 and the sun on the right; the Q8_0 tower's text
  departs from the BF16 tower's 324 characters into the reasoning.
- **DSpark.** With 7 drafts a round over 256 greedy tokens of the essay prompt, NInfer-all's drafter
  had 138 drafts accepted of 797 on November 24 ([the mainline drafter](#the-mainline-drafter)); on
  November 21, with the earlier drafter file, NInfer-all's had 133 of 832 and llama.cpp's
  implementation 133 of 850.
