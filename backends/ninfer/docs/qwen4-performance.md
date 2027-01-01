# Qwen4 performance

For 512 and 32,768 input tokens, use the [UD-IQ4_XS comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b)
with INT8 KV. On the RTX 3090, three MTP drafts raised median decode speed by 66.7% and 51.1%
with IQ4_NL in RAM, but the first token took 23.9% and 4.7% longer.
With [BF16 on disk](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#bf16-on-disk), the decode gains were 69.1% and 63.9%.
The first token took 1.4% and 1.5% longer. [Use BF16 for quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).
The [GeForce sweep](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) includes GSQ-RCO IQ2_S with DFlash2.

The RTX 3090 table below uses BF16 **KV** and an IQ4_NL **n-gram table**.
It measures automatic drafting on shorter prompts.

[Return to Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html)

## Speed on an RTX 3090

One RTX 3090 (24 GB, 350 W, its default limit; driver 620.73.04, CUDA 13.4.3, the build for
`75;80;86;89;120a`, 2026-12-04), the published artifacts with the IQ4_NL table, BF16 KV and a context
of 8,192, 256 tokens with thinking off after the repository's code prompt
(`examples/cli/messages/scenario_code_python.json`, 133 tokens) and its prose prompt
(`scenario_story_en_mystery.json`), greedy unless sampled at the release's settings; one run per
cell, two where a range is given:

| Artifact | Experts | Without drafts, tok/s | Automatic MTP: code | Greedy prose | Sampled prose | Tokens a round: code, prose |
|---|---|---:|---:|---:|---:|---|
| UD-IQ1_S | on the GPU | 176.6-177.1 | 255.9-259.9 | 208.7-211.8 | 198.8-199.2 | 2.31, 1.79 |
| UD-IQ4_XS | on the GPU | 163.4-163.9 | 240.2-241.8 | 201.0-202.2 | 193.8 | 2.33, 1.81 |
| UD-Q4_K_M | in host memory | 122.8 | 173.7 | 152.5 | not run | 2.45, 1.83 |
| Q8_0 | in host memory | 103.0 | 123.9 | 113.4 | not run | 2.37, 1.81 |

With host experts the engine drafted three tokens a round and kept 2.67 GiB (UD-Q4_K_M) or
2.83 GiB (Q8_0) of weights on the GPU beside the expert cache; greedy prose without drafts decoded
at 126.6 and 109.5 tok/s, so drafting gained 20% and 3.6% on prose, 41% and 20% on code. Every run
with drafts wrote the tokens of the same run without them. The automatic rows predate the
[context lookup](#context-lookup) beside the MTP block, which proposes nothing on these two
prompts. The host-expert rows and the five prompts
below were measured before the narrower unrolling of the experts' gate and up rows (the second item
below), which made UD-IQ4_XS's automatic drafting 3.8% faster on code, UD-IQ1_S's row before the
side-stream preparation (the fifth item below), and every row before the router's sorted selection
(the last item below). The first build decoded
UD-IQ4_XS at 147.1 tok/s without drafts and 192.7 with three drafts through the whole head
(`--spec mtp --draft-tokens 3`), UD-IQ1_S at 161.8 and 211.6, on the same card and code prompt.
Five more of the repository's prompts (`scenario_translation_markdown`, `text_code_review`,
`scenario_code_typescript`, `scenario_structured_jsonl`, `text_chat_history`; UD-IQ4_XS, greedy)
decoded at 157.9-161.8 tok/s without drafts and 226.1-242.3 with them, 1.40-1.52 times as fast
(2.39-2.67 tokens a round). UD-IQ4_XS's perplexity over the first 40 KB of `wikitext/00.txt`
(9,450 targets, context 4,096, stride 2,048, INT8 KV) is 6.570766 with the experts in host memory
and on disk alike.

- The GGUF experts' few-launch decode form, which Flash-Next takes at hidden 2560, also runs at
  2048; a call of one token reads the shared expert in one pass beside the routed experts, and the
  router picks its experts with `redux.sync` on sm_80 and newer.
- An expert that serves fewer of a call's tokens than the decode form's column unrolling runs a
  narrower unrolling of its gate and up rows (one to four columns): a verification of three tokens
  no longer computes four columns for its experts of one token, and the four-column form no longer
  spills registers. UD-IQ4_XS's verification round took 8.62 ms instead of 9.09 (its routed gate and
  up 1.55 instead of 1.99), and Qwen3.8-Flash-Next's Coder IQ1_M with host experts decoded 113.9-114.1
  tok/s with DFlash2's drafts and 105.8 with three MTP drafts, against 112.4-112.6 and 103.7-104.3
  before the decode form changed.
- The down kernel of a decode or verification call runs one block a multiprocessor. Its warps share
  the call's experts and rows evenly, load an expert's rows while they compute the one before, and
  decode a row once for all the expert's tokens, over as many columns as it has. IQ4 codes select
  their values in the codes' order, two tables and four byte permutations a word, and the sums of
  several columns share their lane exchanges. [Expert kernels by width](#expert-kernels-by-width)
  has the numbers.
- Without a high floor two drafts a round decoded faster than three at this step cost
  ([with one](#mtp-with-a-confidence-floor-on-one-gpu) six do). Through the whole head with the
  floor 0.5, UD-IQ4_XS decoded 227.8 tok/s with two drafts and 211.8 with three on code, 185.1 and
  176.6 on greedy prose; UD-IQ1_S 245.9 and 239.4 on code, 199.5 and 202.8 on prose. Without the
  floor, three drafts decoded UD-IQ4_XS's prose at 155.5 tok/s, slower than none (161.8). Through the
  proposal head and with the narrower unrolling, two drafts against three (the mean of two runs):
  UD-IQ4_XS 235.6 and 220.6 tok/s on code, 196.7 and 192.1 on greedy prose; UD-IQ1_S 258.6 and 250.1
  on code, 208.6 and 214.1 on prose.
- The proposal head (131,072 rows instead of 248,320) made the automatic drafting of UD-IQ4_XS
  1.4% faster on code (-0.2% and +3.1% in two passes), 5.0% on greedy prose and 6.3% on sampled
  prose; a code round kept 2.33 tokens instead of 2.44. A head of 40,960 rows was 5.7% slower on
  code and 1.4-3.2% faster on prose; the head's rows re-quantized to Q4_K changed the speed by
  -0.7% to +2.1% (+0.8% on average). Neither is used.
- A decode call of GGUF experts prepares its inputs and clears its sum on a side stream beside the
  router instead of after it, a small call's Gated DeltaNet gates are computed in one more block of
  its convolution's launch, and the n-gram table's read-ahead hints for a round's drafts go out from
  a thread of their own instead of the stream's host callback. On UD-IQ4_XS (two passes each)
  decoding without drafts went from 161.1-161.4 tok/s to 163.4-163.9, automatic drafting from
  233.3-235.5 to 240.2-241.8 on code and from 193.4-197.3 to 201.0-202.2 on greedy prose;
  Qwen3.8-Flash-Next's Coder IQ1_M with host experts decoded 75.1-75.2 tok/s instead of 72.1-73.3
  without drafts on code and 78.5-78.6 instead of 77.5-78.1 on prose, and its automatic DFlash2
  drafting kept its speed (109.4-111.3 against 109.6-112.1 on code in five alternating passes,
  103.1-103.5 against 103.0-103.9 on prose). The n-gram table held in RAM (`--ngram-residency ram`)
  still drafts 2.5% faster (247.3-247.5 and 207.1-207.2).
- The router's selection, which a decode call runs in the last CTA of its logits launch, sorts each
  lane's logits once (eight a lane here, sixteen for Qwen3.8-Flash-Next's 512 experts) and takes
  its rounds from the lanes' sorted heads, with the sort's passes and the rounds as loops. On
  another RTX 3090 (its default limit of 420 W, driver 620.70.06, 2026-12-05) a decode step's
  router launch took 7.8 µs instead of 11.9, and UD-IQ4_XS (two passes each) decoded 169.9-170.1
  tok/s without drafts instead of 165.8-166.3, with automatic drafting 251.8-252.5 instead of
  247.1-247.7 on code and 210.7-211.5 instead of 206.2-207.3 on greedy prose. Qwen3.8-Flash-Next's
  Coder IQ1_M with host experts (one pass) decoded 80.4 and 85.5 tok/s without drafts on code and
  prose instead of 78.4 and 83.9, 106.8 and 99.2 with three MTP drafts instead of 105.6 and 97.5,
  and 119.1 and 113.6 with automatic drafting instead of 118.2 and 112.1. Every run wrote the
  tokens of the build before. The same sort with its passes and rounds unrolled made the launch
  9.2 µs and UD-IQ4_XS 168.0-168.7 tok/s without drafts.
- At three columns, the width of a verification of two drafts, a launch of several GGUF vector
  products gives a warp four rows instead of two where that takes in products that two rows a warp
  would leave out and so saves a launch: products that share a launch ran faster than apart, four
  rows a little slower than two. On another RTX 3090 (350 W, its default limit, driver 610.57.04,
  2026-12-05; two passes each) the Q5_K query, key and value products then share a launch with z,
  and UD-IQ4_XS's automatic drafting decoded 248.9-249.1 tok/s on code instead of 243.7-244.0 and
  207.1-207.2 on greedy prose instead of 204.0-204.1, and three requests at once without drafts
  (`ninfer-serve`, 256-token chat requests) 263.7 tok/s in aggregate instead of 257.5.
  Qwen3.8-Flash-Next's Coder IQ1_M, whose products mostly fill a launch at two rows, gives four rows
  to 30 launches of a 256-token run with three MTP drafts (in a node trace 34 fewer launches and
  0.15 ms less of 1,378 ms of kernels); with host experts it decoded 112.0-112.5 and 99.0-99.3
  tok/s with three MTP drafts on code and prose against 111.8-113.3 and 99.0-99.3, and 120.2-120.6
  and 111.0-111.4 with automatic drafting against 120.0-120.2 and 111.5-111.6. The rule without its
  launch count, which chose the same launches on these models, gave four DFlash2 drafts 263.3-263.7
  tok/s on code instead of 262.7-262.8 and 181.9-182.2 on prose instead of 181.2, and on an RTX
  5090 (575 W, driver 595.112.07), whose 170 SMs already took A3B's products in one launch, left
  the automatic drafting, DFlash2 and Qwen3.8-27B IQ3_S's two MTP drafts within 0.2% of the build
  before and three requests without drafts at 485.3 tok/s in aggregate against 479.7. Four rows in
  every launch of three columns had made the RTX 5090's automatic drafting 2.1% slower; from four
  columns four rows took 1.3-2.3 times the registers and half the resident blocks, and Flash-Next's
  Coder IQ1_M with host experts decoded 1.8% slower with three MTP drafts. Four rows for the down
  products from two to eight columns made automatic drafting 3.1% slower, and loading the weights
  with the streaming cache hint (`ld.global.cs`) changed the speed by -0.8% to +1.2%; none of these
  is used. Every run wrote the tokens of the build before.

### Hyper-connection matrices in 12 bits a word

The words of a BF16 hyper-connection matrix fit in 12 bits each without a change, because the
exponents within a block of 256 words span little
([`bf16_c12_g256`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#37-coded-bf16)): the 250 matrices take 509 MiB
instead of 672, and every token reads most of them. The form is an option of NVFP4 checkpoints
(`qwen3_8_flash_next_nvfp4_hc12`) and of any artifact with BF16 matrices:

```bash
python3.11 scripts/pods/requantize_hc.py INPUT.ninfer OUTPUT.ninfer --format bf16_c12
```

The published artifacts do not use it: those converted from a GGUF hold Q8_0 matrices already, and on an RTX 5090 D the
form is slower than BF16 (below).
The NVFP4 Abliterated model on an RTX PRO 4500 Blackwell (200 W), every expert on the card, INT8 KV,
a context of 65,536, one request without drafts, two runs each, 2026-12-15:

| Matrices | Size, MiB | Code | Story | Summary of 9 KB | Summary of 120 KB | Cross-entropy |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 672 | 209.6 | 210.4 | 209.8 | 206.0 | 1.441638 |
| BF16 in 12 bits | 509 | 214.9 | 215.1 | 213.4 | 209.1 | 1.441638 |
| HC8 | 357 | 232.8 | 232.8 | 230.8 | 223.9 | 1.440625 |

The speeds are decode tok/s; the cross-entropy is over 311,258 tokens of enwik8 in windows of 8,192.
The narrow calls of decode steps add a row's FP32 products in another order than the BF16 kernels,
so all four texts differ from theirs. Drafted speed follows the text: with automatic
drafts of two tokens the four requests decoded at 324.2, 264.9, 322.7 and 334.9 tok/s in BF16 and
at 341.5, 256.3, 269.2 and 316.0 in 12 bits, each with its own text.

The gain does not hold on a card with more memory bandwidth. NVIDIA's NVFP4 with the tuned MTP head on an RTX 5090 D (575 W),
the 17 prompts and settings of [NVIDIA's NVFP4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#nvidias-nvfp4), harmonic mean of decode tok/s, greedy / sampled; the
perplexity over 65,304 targets is 6.629401 in both forms:

| Drafts | BF16 | BF16 in 12 bits | HC8 |
|---|---:|---:|---:|
| none | 403.6 / 400.9 | 391.5 / 391.9 | 445.8 / 439.7 |
| automatic | 670.3 / 645.0 | 594.8 / 581.1 | 709.9 / 678.9 |
| MTP, 3 drafts, floor 0.5 | 653.5 / 616.3 | 565.9 / 553.9 | 689.3 / 653.2 |
| DFlash2, 6 drafts, floor 0.6 | 642.8 / 624.0 | 561.9 / 538.1 | 681.8 / 647.4 |

### Expert kernels by width

One layer's routed experts (gate and up + down, µs) at the widths of decode and verification calls,
with the experts each call routes to, before and after the down kernel's even shares and the IQ4
codes' order. A bench of the two launches alone on an RTX 3090 (350 W) and an RTX 4090 (450 W),
2026-12-07; repeats differ by about 1 µs, and every middle, quantized middle and sum keeps its bits.

| Tokens / experts | RTX 3090, before | RTX 3090 | RTX 4090, before | RTX 4090 |
|---|---:|---:|---:|---:|
| 1 / 8 | 19.4 + 12.6 | 17.3 + 11.9 | 7.3 + 6.7 | 6.6 + 5.6 |
| 2 / 14 | 28.7 + 19.0 | 26.6 + 16.5 | 11.8 + 6.5 | 10.5 + 7.6 |
| 4 / 24 | 40.9 + 28.4 | 39.3 + 25.1 | 32.0 + 12.8 | 31.3 + 10.4 |
| 8 / 37 | 64.0 + 65.1 | 59.4 + 36.5 | 48.6 + 32.4 | 48.0 + 24.6 |

The down kernel of two tokens is slower on the RTX 4090. Reading the gate and up rows alone takes
45.6 µs at eight tokens on the RTX 4090 and 49.5 on the RTX 3090. At Qwen3.8-Flash-Next's widths
(hidden 2560, experts of 640, ten a token; IQ4_XS gate and up, IQ4_NL down) the RTX 3090 went from
32.5 + 23.0 to 29.7 + 20.5 µs at one token and from 108.5 + 143.6 to 92.1 + 74.4 at eight.

UD-IQ4_XS with the RadixArk drafter on the same cards and an RTX 5090 (575 W, 2026-12-08): 14
prompts of 400 greedy tokens through `ninfer-serve`, INT8 KV, a context of 65,536, one run a cell;
decode tok/s before and after:

| Drafting | RTX 3090 | RTX 4090 | RTX 5090 |
|---|---:|---:|---:|
| none | 165.0, 166.3 | 243.6, 255.0 | 374.8, 378.9 |
| automatic (MTP and lookup) | 228.9, 237.5 | 324.0, 331.1 | 499.2, 508.0 |
| DFlash2, 6 drafts, floor 0.6 | 228.6, 239.1 | 325.1, 334.1 | 502.5, 513.0 |
| DFlash2, 7 drafts, no floor | 161.8, 181.2 | 243.0, 255.7 | 369.4, 389.9 |

On each card the fourteen answers are the same in both builds and in every row. Tried for the gate
and up kernel and not used, for no gain: rows streamed through shared memory, loads split from the
decoding, and other block shapes (more resident blocks took up to 130 µs at eight tokens).

Qwen3.8-Flash-Next's Coder IQ1_M with host experts on the RTX 4090 (14 prompts of 200 greedy tokens,
the same answers in both builds, alternating passes, 2026-12-08) went from 136.3-136.7 to 139.0-139.2
tok/s with automatic drafting and every missed expert copied to the GPU (`--expert-dma-share 1`),
from 143.9-145.9 to 147.0-148.7 with the measured share, and from 90.8-95.4 to 96.7-96.9 without
drafts. Two earlier passes with the measured share, while other tenants loaded the host's CPU, gave
135.3 and 136.4 after the change against 144.1 and 145.9 before; later passes did not repeat them.

#### MTP with a confidence floor on one GPU

To choose between floors of 0.65 and 0.9 at six drafts, see the [UD-IQ4_XS sweep](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-ud-iq4_xs-draft-settings).
The experiment below isolates a change to the graph.

With device experts, a captured MTP chain can stop on the GPU after the first draft at or below
`--draft-min-p`. On the 14-prompt, 400-token workload above, UD-IQ4_XS, INT8 KV and a 65,536-token
context, the following are rates before and after the conditional graph nodes, in tokens per
second. The sampled runs used temperature 0.75, Gumbel sampling and seed 72341.

| Drafts and floor | RTX 4090 | RTX 5090 |
|---|---:|---:|
| 6, 0.65, greedy | 287.7 → 332.1 | 432.3 → 498.4 |
| 6, 1, greedy | 237.6 → 305.7 | 359.1 → 467.0 |
| 6, 0, greedy | 250.3 → 250.2 | 376.6 → 377.0 |
| 6, 0.65, sampled | 271.6 → 308.2 | 415.7 → 474.8 |
| 3, 1, sampled | 275.3 → 301.4 | 418.3 → 463.7 |

For all five settings, each build returned the same reasoning and answer for each prompt. The
two-draft, 0.5-floor setting, then the automatic one, on the 4090 measured 331.9 and 334.0 tokens
per second.

Without `--spec` a round drafts up to six tokens and ends at the first draft at or below 0.9, with
device and with host experts. The floor lets the chain run on through code, lists and copies, where
the block is sure of every token, and ends it after one or two drafts in prose. The table gives the
decode speed (the mean time a token, as tok/s) over ten requests of up to 512 tokens by drafts and
floor, through `ninfer-serve` without the context lookup, 2026-12-15: code rewritten and written, a
summary and a critique of 9,000-byte texts, an explanation and two stories in Russian, a word problem
and a JSON list, greedy or at temperatures 0.7 and 1, two runs each. UD-IQ4_XS, the IQ4_NL table in
RAM, INT8 KV, a context of 32,768; the host-expert runs left 11,600 MiB of device memory free. Each
card gave the same texts in every row.

| Drafts, floor | RTX 3090 (370 W) | RTX PRO 4500 Blackwell (200 W) | RTX 3090, host experts | RTX PRO 4500, host experts |
|---|---:|---:|---:|---:|
| 2, 0.8 | 286.3 | 342.8 | | |
| 3, 0.5 | | | 204.0 | 211.4 |
| 3, 0.8 | 302.8 | 355.5 | 207.4 | 192.5 |
| 4, 0.8 | 306.3 | 365.3 | 209.9 | 215.3 |
| 6, 0.8 | 314.0 | 372.9 | 213.8 | 220.0 |
| 6, 0.9 (automatic) | 315.4 | 375.0 | 214.0 | 223.7 |
| 7, 0.9 | 316.1 | 374.9 | | |
| 8, 0.8 | 295.8 | | | |
| 12, 0.8 | 292.1 | | | |

With device experts six drafts at 0.9 gained most on code and JSON (333.1 to 416.1 tok/s on the RTX
3090, 391.1 to 493.5 on the RTX PRO 4500) and nothing on the stories (222.4 and 221.9 to 221.8 and
220.8; 277.1 and 274.7 to 277.4 and 270.6). Past seven drafts a verification has more than eight
columns, which take other kernels, and a round costs more than its extra drafts bring.

### Context lookup

Without `--spec`, a request on one device drafts with the MTP block and a context lookup
(`--lookup-ngram 8`), with device experts up to `--max-concurrency 32` and with host experts at
`--max-concurrency 1`: where its last eight tokens appeared earlier in the sequence, the round
verifies up to 31 tokens of what followed them with device-resident GGUF experts and up to seven
elsewhere (`--lookup-draft-tokens`, which sets the width explicitly) in place of the MTP block's
drafts. The first lookup proposes seven tokens, and each one that the target keeps whole doubles the
next. Copying text from the prompt then commits several tokens a round; elsewhere the lookup rarely
proposes. Beside other requests, whose steps every column of a round delays, only a request that is
copying looks up: one whose last 48 tokens are those before the place it proposes from. `--spec mtp`
drafts without the lookup unless `--lookup-ngram` is given.

Another RTX 3090 (350 W, its default limit, PCIe 4.0 x16, driver 595.91.07, EPYC 7502, CUDA 13.4.3,
the build for `75;80;86;89;120a`, 2026-12-05), UD-IQ4_XS with the IQ4_NL table held in RAM
(`--ngram-residency ram`: read from this host's disk a row at a time, the table made decode speeds
vary by up to 40%), a context of 16,384, greedy, thinking off, one request at a time: the
repository's prose and code prompts (256 tokens), summaries of 2K and 8K tokens of WikiText (400),
the 2K text with "Repeat the text above word for word" (400), and six short prompts of
512 tokens each past the end of turn (the mean). Decode tok/s; two runs where a range is given:

| Drafting | Prose | Code | Summary 2K | Summary 8K | Copy 2K | Six prompts |
|---|---:|---:|---:|---:|---:|---:|
| none | 166.4 | 166.7 | 163.6 | 161.8 | 163.3 | 165.1 |
| MTP, 2 drafts | 198.5-199.6 | 245.2-246.8 | 231.0-231.8 | 237.7-238.6 | 266.5-267.5 | 238.9-239.8 |
| MTP and lookup 8, 7 drafts (then automatic) | 199.0 | 245.3-245.5 | 230.1-230.3 | 237.7-237.8 | 497.2 | 246.6-246.8 |
| MTP and lookup 12, 7 drafts | 198.9 | 245.4 | 228.5 | 237.9 | 493.7 | 246.5 |
| MTP and lookup 6, 7 drafts | 199.0 | 245.5 | 231.6 | 234.0 | 502.5 | 246.3 |
| MTP and lookup 4, 7 drafts | 199.2 | 238.9 | 224.3 | 225.7 | 502.6 | 244.5 |
| MTP and lookup 3, 7 drafts | 197.7 | 232.2 | 211.7 | 208.0 | 500.9 | 239.5 |
| MTP and lookup 4, 4 drafts | 199.0 | 239.9 | 225.3 | 229.9 | 411.7 | 243.1 |
| MTP and lookup 4, 15 drafts | 199.2 | 243.5 | 205.6 | 217.1 | 501.5 | 216.9 |

The lookup of eight tokens copied 1.86 times as fast as MTP alone and decoded the other prompts
within 0.8% of it (MTP alone varied by up to 0.7% between its two runs). Shorter matches proposed
more text the answer did not repeat, which cost up to 13% on the 8K summary. Every text with seven
lookup drafts or fewer equals decoding without drafts. These runs predate the wide verifications
below: a verification of more than eight tokens ran other GGUF kernels than plain decoding's (the
decode kernels take at most eight columns), whose sums can round differently, and fifteen lookup
drafts changed the text on 9 of 11 prompts and decoded no faster, as MTP chains of eight and
fifteen drafts without a floor changed the text where seven did not. That still holds with host
experts, several requests at once, several devices or a loop adapter, where
`--lookup-draft-tokens` takes up to 15. With a DFlash2 drafter, the target can verify one anchor
and 15 lookup tokens while the drafter proposes at most seven.

After an edit the lookup returns to the copy it was making: for 64 tokens past its last match it
looks for its last four tokens within 64 positions of where that copy stood before it searches the
whole sequence for the last eight. On an RTX 3090 (350 W, CUDA 13.4, 2026-12-12) with UD-IQ4_XS, an
int8 KV cache, a context of 32,768 and the automatic drafts, a source file of about 3,200 tokens
written back with three renames decoded at 596.5 and 596.9 tok/s against 577.7 and 575.5
without the nearby search (3,045 of 3,479 drafts accepted against 3,023 of 3,494); the same file
copied unchanged (698.3 and 707.2 against 696.4 and 685.3), with one word replaced throughout
(703.2 and 705.8 against 700.6 and 649.8) and a 400-word story (231.9 and 231.3 against 226.2 and
231.1) drafted as before. Every text was the same.

#### Wide verifications

On one device with device-resident GGUF experts and no loop adapter, a round verifies up to 64
columns, of one request or of several, with decoding's bits: the mixture of experts, its router, the
hyper-connections and the sparse attention take the columns in groups of eight on the kernels a
decode step runs, and the GGUF projections run every column with the vector kernel's arithmetic, so
each column of a round equals the decode step at its position. The lookup there proposes up to 31
tokens by default, and the requests of a round share its 64 columns.
With `--lookup-draft-tokens 32` through `63`, it starts at 31. After it accepts at least
31 drafts without a rejection, it proposes the requested width if the entire match fits
inside the original prompt. A miss or rejection resets the limit to 31. The wider verifier
needs extra memory for its graphs and state even on prompts that never produce a copy.

On one RTX 4090 (450 W, CUDA 12.9.2), UD-IQ4_XS with the BF16 table on disk, INT8 KV,
a context of 106,496, MTP with two drafts, lookup 8 and greedy decoding, these are the
decode times in ms for one request each after warmup. The output IDs matched at both
widths. Free memory at startup fell from 991 to 923 MiB. The wider window helps copies
but can cost time on new text, so the default stays at 31.

| Prompt | Output tokens | 31 drafts | Up to 63 drafts |
|---|---:|---:|---:|
| Copy code | 768 | 631 | 581 |
| Copy code and rename a function | 768 | 646 | 598 |
| Write new text | 768 | 2592 | 2640 |
| Copy a passage and continue | 640 | 739 | 728 |
| Copy code after 17,001 extra tokens | 640 | 596 | 555 |
| Rename after the same length of added context, both outputs kept the old name | 640 | 596 | 557 |
| Write after the same length of added context | 640 | 2227 | 2225 |

An RTX 3090 (350 W, its default limit, PCIe 4.0 x16, driver 595.112.13, EPYC 7763, CUDA 13.4,
2026-12-12), UD-IQ4_XS with the IQ4_NL table in RAM, INT8 KV, a context of 32,768, greedy, thinking
off, log-probabilities on: a copy of 2,019 tokens of WikiText ("Repeat the text above word for
word", 400 tokens), a 3,218-token Python script repeated exactly (1,500) and repeated with every
"request" replaced by "query" (1,500), a 400-word story (400) and a five-sentence summary of 7,767
tokens of WikiText (206). Decode tok/s, the range of two or three runs where given:

| Drafting | Copy 2K | Copy script | Edit script | Story | Summary 8K |
|---|---:|---:|---:|---:|---:|
| none | 166.0-169.0 | 155.7-168.3 | 166.5-166.7 | 166.7-170.6 | 157.5-167.1 |
| MTP, 2 drafts, and lookup 8, 7 drafts | 583.3-586.6 | 602.1-604.2 | 600.6-603.8 | 208.1-222.4 | 227.8-266.1 |
| MTP, 2 drafts, and lookup 8, 15 drafts | 624.4 | 646.7 | 647.2 | 223.7 | 266.8 |
| MTP, 2 drafts, and lookup 8, 31 drafts (then automatic) | 642.5-647.1 | 669.8-673.3 | 669.0-673.5 | 222.9-224.3 | 266.3-268.0 |
| the same with the KV of 4,096 positions resident | 645.7-648.2 | 670.0-671.5 | 673.0-673.2 | 224.2 | 267.5-267.6 |
| MTP, 12 drafts | 415.4 | 393.1 | 378.0 | 77.8 | 122.9 |

Every text and every token's log-probability equal decoding without drafts, twelve MTP drafts and
the streamed KV included. Thirty-one lookup drafts copied 1.10-1.12 times as fast as seven, and
decoded the story and the summary within 0.5% of seven in the same run. One run of seven drafts
decoded the story and the summary 7% and 14% slower than the other (208.1 and 227.8), for a reason
not established; the release build measured 224.1 and 265.0 on the same host. The width takes 21 MiB
more workspace, 20 MiB more CUDA graphs and 0.8 s more graph capture at startup (1.7 s against
0.9 s).

An RTX 5090 (575 W, its default limit, driver 595.112.13, CUDA 13.4, 2026-12-12) ran the same
prompts and settings once each:

| Drafting | Copy 2K | Copy script | Edit script | Story | Summary 8K |
|---|---:|---:|---:|---:|---:|
| none | 363.3 | 360.8 | 362.3 | 372.4 | 360.6 |
| MTP, 2 drafts, and lookup 8, 7 drafts | 1,162.2 | 1,237.3 | 1,234.1 | 449.1 | 520.0 |
| MTP, 2 drafts, and lookup 8, 31 drafts (then automatic) | 1,450.1 | 1,589.7 | 1,587.9 | 448.8 | 521.6 |

There 31 lookup drafts copied 1.25-1.29 times as fast as seven, the story and the summary within
0.3%, and every text and log-probability equaled decoding without drafts.

On the script copy a round of 32 columns took 3.4 times the GPU time of a round of 8 and committed
3.7 times the tokens (nsys on this card, 1,500 tokens: 51 rounds of 46.9 ms of kernels against 191
rounds of 13.9 ms). Every kernel's time grows with the columns: the routed experts' products take
22.5 ms of the wide round, the hyper-connections 7.3 ms, the GGUF projections and the output head
most of the rest.

With host experts (`--expert-residency host`, the CPU computing a share of the cache's misses) on
the same card and prompts, the automatic three-draft MTP decoded the copy at 243.3-245.4 tok/s and
with the lookup at 452.7-453.3 (1.85x); the other prompts stayed within the spread of MTP alone,
which the CPU share widens to 3.3% (prose 170.3-176.0 against 171.2-171.7 with the lookup, the six
prompts 220.6-222.5 against 224.7-224.9). Without drafts the prompts decode at 136.6-146.5. Every
text equals decoding without drafts; the lookup's verify graphs take 56 MiB more. A lookup with
several requests at once, over several devices or with disk experts (which run without drafts by
default) is not measured, so the default adds none there.

### Prompt length

For code review, Python tests and a guide with no repeated 32-token spans, see
[the paired prompts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#reproduce-the-comparison). This section varies WikiText length.

The same card and artifact, 256 greedy tokens without thinking after the code prompt and after the
first 4, 17, 69, 138 and 276 KB of `eval/corpora/perplexity-1m/data/wikitext/00.txt` and `01.txt`
with a request to summarize them; a context of 36,864 with BF16 KV, 66,560 with INT8 KV; prompt
chunks of 1,024 tokens; one run per cell. Tok/s, with the tokens a round kept; the last column is
[RadixArk's drafter](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting) with Q8_0 projections, four drafts and the floor 0.7:

| Prompt tokens | KV | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | BF16 | 2.03k | 163.5 | 239.8 (2.33) | 261.5 (3.02) |
| 1,009 | BF16 | 5.41k | 161.6 | 232.5 (2.24) | 247.3 (2.74) |
| 3,965 | BF16 | 6.17k | 159.6 | 233.6 (2.33) | 219.5 (2.44) |
| 17,254 | BF16 | 6.19k | 156.4 | 219.9 (2.27) | 208.8 (2.31) |
| 33,225 | BF16 | 6.12k | 151.6 | 230.9 (2.37) | 214.7 (2.42) |
| 33,225 | INT8 | 5.21k | 151.7 | 233.5 (2.38) | 217.3 (2.37) |
| 65,130 | INT8 | 5.11k | 149.0 | 213.5 (2.24) | 197.8 (2.18) |

Decoding without drafts slows by 7.3% from 133 to 33,225 tokens and by 8.9% at 65,130: the Gated
DeltaNet layers keep a fixed state and each QSA layer attends at most 2,048 selected positions, so
only the indexer's scan of the pooled keys grows with the context. The prompt runs at 6.1-6.2k tok/s
from four to 33 thousand tokens; INT8 KV costs it 15% and decoding nothing. With the MTP block the
prompt ran 3-11% slower from 3,965 tokens on (the block runs over the prompt too), with DFlash2
within 3% of the run without drafts.
The DFlash2 drafter sees the last 2,048 positions: on these prose prompts it kept 2.74 tokens a
round at 1,009 tokens and 2.18 at 65,130, and drafted slower than MTP from 3,965 tokens on. Every run
wrote the tokens of the same prompt without drafts.

Up to the native context of 1,048,576 positions, on an RTX PRO 6000 Blackwell Workstation Edition
(96 GB, 600 W, its default limit; driver 595.91.07, the same build) with INT8 KV throughout: a
context of 66,560 up to 65,130 tokens, then 262,144, 524,288 and 1,048,576 for prompts that fill
them, made of the `wikitext`, `pg19`, `ninfer` and `zhwiki` texts of `eval/corpora/perplexity-1m`
and then `eval/corpora/perplexity-heldout-2026-09`, one after another, with the same request. The
Prompt column is the run without drafts:

| Prompt tokens | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---:|---:|---:|---:|
| 133 (code) | 3.77k | 288.7 | 442.9 (2.30) | 500.5 (3.00) |
| 1,009 | 15.1k | 287.0 | 445.6 (2.31) | 510.9 (2.97) |
| 3,965 | 16.5k | 280.9 | 441.3 (2.34) | 393.9 (2.29) |
| 17,254 | 16.4k | 273.4 | 440.6 (2.40) | 403.6 (2.34) |
| 33,225 | 16.3k | 271.8 | 390.4 (2.15) | 381.4 (2.21) |
| 65,130 | 16.0k | 268.7 | 391.0 (2.14) | 362.6 (2.11) |
| 261,666 | 14.4k | 242.2 | 352.0 (2.17) | 317.0 (2.01) |
| 523,810 | 12.3k | 215.0 | 296.5 (2.08) | 259.5 (1.81) |
| 1,048,098 | 9.62k | 177.4 | 238.5 (2.09) | 255.4 (2.19) |

Decoding without drafts slows by 6.9% to 65,130 tokens, 16% at 261,666, 26% at 523,810 and 39% at
1,048,098: the indexer's scan of the pooled keys grows with the context, and it takes a larger
share of this card's shorter step than of the RTX 3090's. The prompt runs at 16.0-16.5k tok/s from
four to 65 thousand tokens and slows to 9.62k at a million (109 seconds); with the MTP block it ran
8-12.5% slower from 33,225 tokens on, with DFlash2 within 2.1% from 1,009 tokens on. DFlash2
drafted faster than MTP up to 1,009 tokens and at 1,048,098, slower in between. The engine planned
23.9-24.9 GiB on the device at the context of 262,144, 26.8-28.1 GiB at 524,288 and 33.1-33.7 GiB
at 1,048,576 (10.3 GiB of INT8 KV). Every run wrote the tokens of the same prompt without drafts.

The same runs went on an RTX 5090 (32 GB, 575 W), an RTX 4090 (24 GB, 450 W) and an RTX 3090
(24 GB, 350 W; another host than the first table's), each at its default limit with the same
build. A context that leaves no room beside the experts on the device ran with them in host memory
(`--expert-residency host`, "host" in the Experts column), which also keeps the sparse-attention KV
in pinned host memory with 330 MiB of its blocks on the device; the 65,130-token prompt ran both
ways. Device experts kept every position's KV on the device (`--kv-resident all`; by default it
streams where it would crowd the device, [below](#long-contexts-with-device-experts)): the RTX 5090
held the contexts up to 524,288 and ran out of memory at startup at 1,048,576; the RTX 4090 and the
RTX 3090 held 262,144 without drafts only, with the workspace shrunk to 928 and 925 MiB (the MTP
block's weights then ran out of memory at startup).

On the RTX 5090 (EPYC 9B14, PCIe 5.0):

| Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 3.45k | 279.5 | 426.4 (2.34) | 494.7 (3.15) |
| 1,009 | GPU | 13.1k | 280.0 | 426.0 (2.33) | 483.7 (3.04) |
| 3,965 | GPU | 14.9k | 269.8 | 419.3 (2.38) | 387.9 (2.32) |
| 17,254 | GPU | 14.7k | 268.9 | 415.2 (2.38) | 375.8 (2.33) |
| 33,225 | GPU | 14.7k | 266.7 | 405.4 (2.32) | 378.8 (2.34) |
| 65,130 | GPU | 14.5k | 260.5 | 377.1 (2.22) | 334.6 (2.06) |
| 65,130 | host | 13.1k | 222.7 | 321.1 (2.28) | 313.4 (2.06) |
| 261,666 | GPU | 13.1k | 235.3 | 310.9 (2.04) | 285.3 (1.89) |
| 523,810 | GPU | 11.4k | 210.0 | 285.8 (2.08) | 257.3 (1.90) |
| 1,048,098 | host | 8.86k | 157.6 | 207.1 (2.57) | 236.3 (2.51) |

On the RTX 4090 (EPYC 7R13, PCIe 4.0):

| Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 3.55k | 208.7 | 307.8 (2.28) | 342.5 (2.99) |
| 1,009 | GPU | 9.68k | 207.1 | 313.2 (2.27) | 350.1 (2.92) |
| 3,965 | GPU | 10.6k | 203.5 | 314.8 (2.36) | 286.3 (2.37) |
| 17,254 | GPU | 10.7k | 199.8 | 299.5 (2.28) | 280.4 (2.35) |
| 33,225 | GPU | 10.6k | 198.0 | 278.8 (2.11) | 275.9 (2.23) |
| 65,130 | GPU | 10.4k | 195.8 | 277.3 (2.12) | 256.8 (2.12) |
| 65,130 | host | 8.96k | 161.5 | 236.8 (2.30) | 229.4 (2.12) |
| 261,666 | GPU | 8.20k | 177.7 | out of memory | not run |
| 261,666 | host | not run | not run | 184.7 (2.24) | 187.0 (1.90) |
| 523,810 | host | 7.21k | 133.6 | 164.2 (1.98) | 164.8 (1.82) |
| 1,048,098 | host | 5.69k | 111.4 | 124.0 (2.22) | 123.2 (1.84) |

On the RTX 3090 (EPYC 7502, PCIe 4.0):

| Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 2.09k | 164.0 | 237.8 (2.40) | 241.7 (2.95) |
| 1,009 | GPU | 5.10k | 160.4 | 232.7 (2.34) | 247.0 (2.85) |
| 3,965 | GPU | 5.12k | 158.7 | 227.1 (2.35) | 219.6 (2.55) |
| 17,254 | GPU | 5.03k | 155.5 | 215.2 (2.26) | 194.8 (2.36) |
| 33,225 | GPU | 4.96k | 154.1 | 225.4 (2.38) | 206.8 (2.37) |
| 65,130 | GPU | 4.83k | 151.1 | 206.3 (2.24) | 190.0 (2.18) |
| 65,130 | host | 4.53k | 129.1 | 174.7 (2.34) | 175.1 (2.18) |
| 261,666 | GPU | 3.68k | 137.3 | out of memory | not run |
| 261,666 | host | not run | not run | 151.7 (2.30) | 146.8 (2.06) |
| 523,810 | host | 3.58k | 107.2 | 128.2 (2.23) | 118.7 (1.85) |
| 1,048,098 | host | 2.90k | 91.0 | 107.4 (2.28) | 102.5 (1.95) |

Decoding without drafts slows from 133 to 65,130 tokens by 6.8% on the RTX 5090, 6.2% on the RTX
4090 and 7.9% on the RTX 3090, and by 25% to 523,810 tokens on the RTX 5090 (26% on the RTX PRO
6000).
At 65,130 tokens host experts decode 15%, 18% and 15% slower than device experts. With them the
1,048,098-token prompt took 118 seconds on the RTX 5090, 184 on the RTX 4090 and 362 on the RTX
3090, and decoding ran at 157.6, 111.4 and 91.0 tok/s without drafts; MTP, which drafts three
tokens a round with host experts (two with device experts), gained 31%, 11% and 18%, DFlash2 50%,
11% and 13%. Each card's device profile chooses its own kernel routes, so the cards wrote different
tokens after the same prompt and kept different numbers of tokens a round. On every card each run
with drafts wrote the tokens of the same run without them, and host experts wrote the tokens of
device experts at 65,130.

### Long prompts with disk experts

A prompt that fits one span reads each layer's missing experts once. One request at a time with the
automatic cache gets spans of up to 65,536 tokens
([Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#long-prompts-with-disk-experts)). With `--expert-cache-mib`,
where a span holds sixteen chunks, try `--prefill-chunk 2048` if a prompt needs two. The engine's
startup line names the span.

For example, the Q8_0 artifact has 31.875 GiB of routed experts in its text layers.
This Linux host had 31.26 GiB of RAM and a 21.22 GiB container limit. A single
RTX 3090 (350 W limit, 420 W stock), a Ryzen 5 3600 and a Lexar NM710 NVMe drive
ran the CUDA 12.9 build of 2026-12-13.5 with the IQ4_NL table on disk.
These measurements used an earlier replacement order (CLOCK).
The settings were `--expert-residency disk --expert-direct off --expert-dma-share 1`,
`--max-context 32768 --kv-dtype int8 --spec none --no-prefix-reuse`.
Each cache size ran the same 18,432-token prompt and eight greedy output tokens
with chunks of 1,024, 2,048, 2,048 and 1,024 tokens, each in a fresh server.
All eight answers had the same token IDs.

| Expert cache, MiB | Chunk | Span | Request time, s | Mean reads, GiB | Decode, tok/s | GPU used, MiB |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 1024 | 16384 | 35.03 / 34.97 | 52.65 | 4.04 | 9336 |
| 4096 | 2048 | 32768 | 20.56 / 20.81 | 27.54 | 3.92 | 10110 |
| auto | 1024 | 16384 | 33.97 / 33.62 | 51.21 | 5.80 | 23762 |
| auto | 2048 | 32768 | 19.86 / 19.76 | 27.05 | 5.91 | 23760 |

Reads are the change in the server process's `read_bytes` during the request,
including the table. The test requested eviction of both files from the OS page
cache before each launch. GPU use was sampled after each request. The larger chunk
used 774 MiB more with the fixed cache and slowed decode in both runs. With
`auto`, the engine reduced the expert cache from 18,518 to 17,743 MiB.
The gain came from prompt processing. A prompt that already fits in one span
cannot save a pass this way. This test covers one input and one KV format.

### Disk expert reuse

The [expert stream](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#slots-of-the-expert-stream) evicts the experts with the
smallest share of their layers' routes, first those of the layers a prompt span has passed.
The measurements below are from 2026-12-14, with the order before that one: CLOCK, and a frequency
policy that first took slots of the preceding layer's least frequent experts.
For wide prompts the engine builds the list of experts in a single
array of marks. With 256 experts, a 1,024-token chunk uses 1 KiB for the list instead of
32 KiB. The engine keeps the stored weights and visits the experts in the same order.

On Linux with CUDA 12.9.1, an RTX 3090 at 300 W (350 W stock), a Ryzen 9 5950X,
23 GiB of RAM available to the container and a Samsung 990 PRO NVMe drive, each
server ran three greedy requests in order. The counts below are input and output tokens.
The Q8_0 artifact and separate table were on disk. The settings were
`--expert-residency disk --expert-direct off --expert-cache-mib auto --expert-dma-share auto`,
`--max-context 32768 --max-concurrency 1 --kv-dtype int8 --spec none --no-prefix-reuse`.
The disk path in this test computed all expert products on the GPU, including those
missing from the device cache. These runs did not measure a CPU share.
The host requested eviction of both files from the OS page cache before each server start.
The expert cache held its contents between requests within a process.

| Chunk | 18,432 + 16, s | 512 + 48, s | 28,672 + 16, s | Total, s | Reads, GiB | Decode, tok/s | Peak GPU sample, MiB |
|---|---|---|---|---|---|---|---|
| 1024 | 22.45 → 14.76 | 7.61 → 4.06 | 21.82 → 15.68 | 51.89 → 34.50 | 103.82 → 48.05 | 21.87 → 28.18 | 23758 → 23758 |
| 2048 | 14.14 → 12.53 | 7.04 → 4.36 | 14.77 → 13.07 | 35.95 → 29.95 | 59.22 → 44.69 | 18.15 → 24.46 | 23760 → 23760 |

Times are means over two runs in reverse order, excluding startup. The first column of
each pair used sorting and CLOCK, the second used compaction and the frequency policy.
Read volume is the mean change in the server's `read_bytes` over the three requests.
Decode rates exclude the first token. All token IDs matched. With 1,024-token chunks the total
time fell by 33.59% and 33.45% in the two pairs. With 2,048-token chunks it fell by 16.63%
and 16.71%. On the 512-token input, decode slowed from 31.39 to 23.53 tok/s and from
28.50 to 21.50 tok/s respectively. The longest gap between streamed fragments on this
request grew from 79 to 102 ms at 1,024. The earlier first token saved more time than
the slower decode cost for these 48-token answers.

With 1,024-token chunks and `--expert-dma-share 1`, a second comparison used
18,432 + 8, 512 + 256 and 38 + 256 tokens in order. Total time fell from 39.38
to 27.74 s. The second request took 13.17 and 9.30 s despite slower decode
(39.02 to 35.41 tok/s). The last took longer in both pairs, by 0.67% and 1.16%.
Its decode rate fell from 73.34 to 71.53 tok/s. All answers matched by token ID.
These results cover this workload on one Linux host.

On a second RTX 3090 at 350 W with 1,024-token chunks, repeated greedy runs of
the second workload produced different tokens with both CLOCK and frequency-based
reuse. The cause is unresolved. The 2,048-token runs on this host matched across
repeats. This comparison does not establish equivalence between chunk sizes.

### Long contexts with device experts

With device experts on one GPU, the sparse-attention KV streams from pinned host memory, as with
host experts, where every position's KV would leave less than 320 MiB of device memory beside the
sequences' snapshots once the rest of the engine is allocated (`--kv-resident auto`, the default):
each layer keeps as many positions' blocks on the device as leave that room beside a layer's staging
copy and the prompt span, at least 32,768. With a drafter, the minimum falls to 16,384 when
the indexer needs over half the free memory or the [streamed prompt budget](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv)
exceeds it. With device experts, the [indexer](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv)
scores large calls in spans even with explicit `--kv-resident` or fully resident KV.

With several sequences, the engine shares what does not fit beside the rest, loads again and logs a
warning. Outputs are unchanged.

- On one GPU, one streamed pool a layer that the sequences share, each with its own table of the blocks it
  holds there, where every sequence's own pool does not fit beside the snapshots. The startup line
  then reads `(N positions a layer, shared by the sequences)`, and a single busy sequence may keep
  up to N positions resident.
- One store of sparse-attention KV that the sequences share, where every sequence's own
  `--max-context` positions do not fit the device or the pinned host memory. The store holds one
  sequence's `--max-context` fewer at a time until it fits, and the warning names its positions. A
  request then holds the pages of its prompt, output and drafts while it runs, and waits in the
  queue while they are not free; idle sequences give theirs back, their state going to the context
  cache first. Over several GPUs each one keeps its part of every page. On two RTX 3060 12 GB with
  GSQ-RCO IQ2_S, INT8 KV, `--tensor-parallel` and `--spec mtp`, two sequences of 262,144 positions
  start this way.

Drafts the engine chose itself (no `--spec`) are dropped first where they do not fit, and the
context store is shared only where the sequences' own positions do not fit without them; with
`--spec mtp` the drafts stay and the store is shared instead. With `--max-concurrency auto` the
engine picks the sequences that fit. On a 24 GB RTX 3090 with UD-IQ4_XS, INT8 KV, Vision in overlay
and `--kv-resident 16384`, three sequences of 524,288 positions start without drafts (110 tok/s
decoding alone after 120K tokens), or with `--spec mtp --draft-tokens 2` sharing 524,288 positions
(169 tok/s).

On an RTX 3090 with MTP,
204,800 positions of UD-IQ4_XS stay on the device (2,608 MiB of state, 233 MiB left free) and a
summary after 190,322 tokens decoded at 230.6 tok/s (234.5 and 235.9 from the context cache), the
same text as streamed KV; with the indexer's selection reading its keys from global memory at each
pass, 226.8 (231.8 and 232.6), and with one query a
block of threads in the indexer's scoring, 216.2 resident and 204.7 streamed (194.4 from the context
cache). 215,040 positions and longer stream.
At 262,144 positions the RTX 3090 with MTP keeps 141,208 positions' blocks a layer (1,564 MiB; 227
MiB free after startup). After a prompt of 252,351 tokens a summary of 256 tokens decoded at 219.5
and 223.4 tok/s in two runs, then 235.3 to 239.9 from the context cache, against 219.7, 229.8 and
230.3 with a pool of 32,768 positions; pools set by hand decoded 219.1, 233.1 and 233.8 at 65,536
and 221.3, 238.6 and 239.2 at 131,072, and 196,608 ran out of memory at startup. The prompt ran at
3.39k and 3.50k tok/s (3.40k with 32,768), and every run wrote the same tokens. Without drafts at
524,288 positions the fixed pool also leaves room for the prompt span, which the pool keeps: it
grows only to 37,944 positions (382 MiB, 949 MiB free), and four cold prompts of 252,351 tokens ran
at 3.82k to 4.19k tok/s against 3.54k to 4.21k in three with 32,768, the decode 142.2 to 151.2 tok/s
against 137.8 to 151.2.
The longer contexts then run with every expert on the device. Another RTX 3090 (350 W; Ryzen 9 7945HX,
PCIe 4.0 x16, driver 610.57.04) and another RTX 5090 (575 W; Ryzen 9 9950X3D, PCIe 5.0 x16, driver
595.112.07) ran the prompts above, at 1,048,098 tokens also with host experts on the same host:

| Card | Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---|---:|---|---:|---:|---:|---:|
| RTX 3090 | 261,666 | GPU | 4.64k | 135.9 | 179.6 (2.18) | 164.7 (2.06) |
| RTX 3090 | 523,810 | GPU | 3.79k | 123.6 | 153.2 (2.12) | 135.4 (1.87) |
| RTX 3090 | 1,048,098 | GPU | 1.97k | 107.6 | see below | see below |
| RTX 3090 | 1,048,098 | host | 3.35k | 95.5 | not run | not run |
| RTX 5090 | 1,048,098 | GPU | 8.16k | 174.0 | 229.0 (2.35) | not run |
| RTX 5090 | 1,048,098 | host | 8.59k | 160.9 | not run | not run |

At 261,666 and 523,810 tokens the RTX 3090 drafts with every expert on the device, with MTP 18% and
19.5% faster than host experts on the RTX 3090 above (EPYC 7502; 151.7 and 128.2 tok/s). At
1,048,098 tokens device experts decoded 12.7% faster than host experts on the RTX 3090 and 8.1% on
the RTX 5090, but ran the prompt slower: 1.97k tok/s instead of 3.35k on the RTX 3090 (532 seconds
instead of 313) and 8.16k instead of 8.59k on the RTX 5090. On the RTX 3090 that prompt ran without
a span: every 1,024-token chunk copied each layer's whole history to the device again, where host
experts copy it once per 16 chunks. Every run wrote the tokens of the run without drafts, and device
experts wrote those of host experts.

Where the memory left after startup holds it, device experts now take
[a span for streamed KV](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution) of up to eight chunks here,
which copies the history once (304 MiB here). Another RTX 3090 (350 W; Ryzen 9 5900, PCIe 4.0 x16,
driver 610.57.04) at 1,048,576 positions, INT8 KV, no drafts, 64 greedy tokens, prompt tok/s:

| Prompt tokens | One chunk a step | Span of eight chunks | Host experts |
|---:|---:|---:|---:|
| 523,810 | 2.64k, 2.65k | 3.28k | 3.87k |
| 1,048,098 | not run | 2.66k | not run |

Decode kept its speed (128.4 against 128.5 and 128.7 tok/s at 523,810 tokens), and the three
configurations wrote the same tokens there. A prompt of 1,048,098 tokens still finishes sooner with
host experts.

The span's chunks now also share expert calls, in groups of all of them or of a half or a quarter
where the memory left holds those, and where the KV streams the indexer scores a chunk's queries in
spans, as beside a drafter short of memory, which leaves that memory to the groups. A fourth RTX 3090
(350 W; 2× EPYC 7763, PCIe 4.0 x16, driver 595.112.13), UD-IQ4_XS with the BF16 table in RAM, INT8
KV, greedy, one cold prompt and two cached repeats of the decode, tok/s against the build before:

| Prompt tokens | Positions | Drafts | Span before | Span now | Prompt | Decode, cold and cached |
|---:|---:|---|---|---|---:|---|
| 992,028 | 1,048,576 | none | 8 chunks, no groups (297 MiB) | 8 chunks, groups of 4 (709 MiB) | 2.52k → 2.91k | 116.8, 118.3, 115.5 → 118.8, 119.3, 119.3 |
| 252,351 | 262,144 | MTP | 8 chunks, no groups (297 MiB) | 8 chunks, one group (1,120 MiB) | 3.38k → 3.92k | 221.8, 239.0, 239.1 → 217.9, 233.9, 234.3 |

Both builds wrote the same tokens. At 262,144 positions with MTP the group takes memory the KV pool
held, 67,276 positions on the device instead of 141,208, so decode ran 1.8-2.1% slower beside a
prompt 15.8% faster. At 1,048,576 positions MTP's block still leaves no room for a span (1.64k tok/s
prompt, 178.0 decode, 179.5 and 184.3 cached), and host experts still finish the 1M prompt sooner
than device experts without drafts (3.18k tok/s on this card).

The MTP block and the DFlash2 drafter ran out of memory at startup with device experts at 917,504
and 1,048,576 positions on an RTX 3090 until the 16,384-position pool and the indexer's spans. A
third RTX 3090 (380 W; Core i5-12400F, PCIe 4.0 x16, driver 595.91.07) ran them there (INT8 KV,
256 greedy tokens, one run each):

| Prompt tokens | Positions | Drafts | Prompt | Decode | Tokens a round |
|---:|---:|---|---:|---:|---:|
| 916,992 | 917,504 | MTP | 1.75k | 122.0 | 1.92 |
| 1,048,098 | 1,048,576 | none | 1.92k | 107.8 | |
| 1,048,098 | 1,048,576 | MTP | 1.62k | 128.6 | 2.18 |
| 1,048,098 | 1,048,576 | DFlash2, 4 drafts, floor 0.7 | 1.88k | 113.6 | 1.90 |
| 1,048,098 | 1,048,576 | MTP, host experts | 2.87k | 113.8 | 2.28 |

MTP decoded 19% faster than without drafts and 13% faster than with host experts, but the prompt
ran at 1.62k tok/s with its block, which leaves 79 MiB free and so no room for a span, so host
experts still finish a 1,048,098-token prompt with 256 tokens sooner (368 seconds instead of
649). At 917,504 positions the 32,768-position pool also fits beside MTP and decoded 120.8 tok/s
with the same tokens; at 786,432 positions MTP starts without the smaller pool. The indexer's spans
now apply wherever the KV streams, with or without drafts. Every run at 1,048,098 tokens wrote the
tokens of the run without drafts.

## Speed on an RTX 5090

For a 575 W card with thinking off, see the [GeForce results](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks).
The following test measures a two-turn conversation with thinking on.

One RTX 5090 (32 GB, 600 W, its default limit; driver 595.99.02, Ryzen 9 9950X3D, PCIe 5.0 x16,
CUDA 13.4.3, the build for `75;80;86;89;120a`, 2026-12-06), `ninfer-serve --max-context 16384`, a
two-turn coding chat over streamed `/v1/chat/completions`: a C function that reverses a singly
linked list with an explanation and tests, then its doubly linked form; the template's defaults
(thinking on), greedy, 256 tokens a turn, the second turn after the first's reasoning and answer.
One measured pass after a warm-up pass, tok/s of the first and the second turn by the client's
clock from the first streamed token. UD-IQ4_XS with the IQ4_NL table, against master before the
changes below:

| Experts | Drafts | Before | Now |
|---|---|---:|---:|
| on the GPU | none | 288.2 / 287.5 | 319.0 / 318.2 |
|  | automatic MTP | 460.3 / 461.2 | 487.4 / 487.9 |
| in host memory | none | 247.6 / 248.9 | 264.5 / 265.9 |
|  | automatic MTP | 418.4 / 404.9 | 439.5 / 425.7 |
| on disk | none | 235.3 / 236.5 | 239.8 / 238.9 |

Every run wrote the tokens of the build before and kept the same drafts (148 of 209 and 147 of 206
with device experts, 156 of 249 and 149 of 251 with host experts). A server started without `--spec`
drafted nothing with disk experts in either build (236.6 / 235.4 before, 239.8 / 239.0 now).
[An NVFP4 conversion](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#an-nvfp4-checkpoint) decoded the same chat at 319.2 tok/s without drafts and
509.0 with them, or 337.9 and 524.4 with HC8. What changed, each measured on this card and chat:

- **Dependent launches.** The Flash-Next executor captures its decode graphs inside a
  `pdl::ArchScope`, so on an sm_90+ card a kernel of the step starts under the kernel before it and
  loads its first weights while that one computes
  ([kernel facilities](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html#43-kernel-and-common-facilities)); other cards
  compile nothing of it. UD-IQ4_XS went from 292.9 to 315.9 tok/s without drafts and from 471.9 to
  487.5 with automatic MTP, UD-Q4_K_M from 272.1 to 288.5, an NVFP4 conversion from 267.8 to 293.3.
  The router and the hyper-connection normalisation take the dependency by the call: always in a
  call of several tokens; at one token the router only before the fused GGUF expert kernels (314.6
  against 311.0 tok/s there, 334.3 against 338.3 before the tensor-core kernels) and the
  normalisation only before Q8_0 down rows.
- **Side-stream chains.** Where a layer's projections are Q8 or BF16 matrices of one piece (the
  safetensors and NVFP4 conversions, not the GGUF ones), a decode column's convolution and
  recurrence run on the side stream beside the z projection, and the attention's key, value and
  output-gate projections beside the query's. The NVFP4 conversions decode 3.7% (BF16
  hyper-connection matrices) and 3.5% (HC8) faster with them, 2.2% on an RTX A6000. Cards that run
  the sm_80 to sm_89 and the 120a code take them without tensor parallelism; Turing and Volta
  cards, where they were not measured, keep the stream's order.
- **Q8 blocks of eight rows.** A Q8 projection without a route of its own takes blocks of eight
  rows up to four tokens on Blackwell cards, whose grid then fits the card at once: 0.6% a token
  at one column on an NVFP4 conversion (299.0 to 300.8 tok/s, 302.1 to 304.0 beside the side
  chains) and 0.9-1.5% of a drafted round; outside a dependent chain the two routes measured
  equal. The sums' order differs from the four-row blocks'.
- **Attention tiles.** The sparse attention's BF16 tile staging loads a tile's pieces into
  registers before it stores them (the same shared layout and outputs): its kernel takes 10.2 µs a
  step instead of 20.0 at a short context, 2.8% of a token (267.8 to 275.2 tok/s). The INT8 and
  RK8V4 stagings gained nothing from the same change (306.6 and 306.2, 306.0 and 306.0) and BF16P
  lost 0.6%, so they keep their order.
- **NVFP4 experts on tensor cores** ([Running](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#running)): 266.6 tok/s against 255.3 on the integer
  kernels before the chain, 337.9 against 312.0 now (HC8).
- **RMSNorm's release.** The RMSNorm kernels let the kernel after them become resident before they
  wait: 320.0 against 317.4-317.7 tok/s on an NVFP4 conversion.

Tried and not used: an `ArchScope` around the Qwen3.5-core decode capture (Qwen3.8-27B in IQ3_S
decoded at 107.4 tok/s instead of 112.5); the routed down kernel resident early in narrow blocks
(-2.1%); a kernel of its own for the Q8_0 shared expert (the whole expert is 0.8% of a token); the
weights before the wait through the read-only path (`ld.global.nc`, 2.4% slower under the chain
than `ld.global.cg`).

On an RTX A6000 (48 GB, 300 W of 300 W, driver 595.99.02, `--no-ngram-table`, two passes) UD-IQ4_XS
decoded the chat at 150.7-151.1 and 150.0-151.0 tok/s without drafts against 148.6 and 148.0-148.5
before, and at 281.2-282.3 and 173.1-173.7 with automatic MTP against 278.2-279.1 and 170.9-171.1,
the same tokens and drafts (167 of 226, 99 of 259). The multipliers of an NVFP4 bank compile only
into the NVFP4 instances of the decode kernels: compiled into every instance they had cost this
card 1.6% with drafts (274.6-275.3 against 278.7-280.6).

Other models on the RTX 5090, the same chat, before and now, the same tokens and drafts in every
pair:

| Model | Experts | Drafts | Before | Now |
|---|---|---|---:|---:|
| Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M, `--no-ngram-table` | in host memory | none | 159.9 / 161.4 | 164.8 / 166.5 |
|  |  | automatic MTP | 281.0 / 250.6 | 288.3 / 257.8 |
| Edge0-120B with Q3_K experts, `--no-ngram-table` | in host memory | none | 111.9 / 111.7 | 115.7 / 115.6 |
|  |  | automatic MTP | 176.5 / 179.9 | 179.5 / 183.0 |
| Dense Qwen4, 64 layers of 5120, seeded random weights | — | none | 74.1 / 74.0 | 77.6 / 77.4 |
|  |  | `--spec mtp --draft-tokens 2`, no draft accepted | 55.2 / 55.2 | 57.3 / 57.2 |
| Gemma 4 26B-A4B | on the GPU | automatic | 448.8 / 439.3 | 449.0 / 439.4 |
| Qwen3.8-27B in GSQ-RCO IQ3_S | — | automatic | 112.5 / 112.4 | 112.5 / 112.4 |

Dense Qwen4 has no public checkpoint: its rows are the synthetic checkpoint of the 27B geometry
([checks](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html#checks-on-a-synthetic-checkpoint)), whose random weights accept no draft,
so they time the step and the round and say nothing of a trained model's drafts. Gemma 4, Flint and
Inkling 2 call none of the changed kernels (their executors run their own and the GGUF products);
the Qwen3.5-core executor runs the RMSNorm, convolution and recurrence kernels outside a scope,
where their launches are as before.

Not measured: the eight-row Q8 blocks on shapes other than this model's; an `ArchScope` for
DeepSeek-V4.1 and Hy4-Flash; the tensor-core form for the NVFP4 experts of Inkling 2 and Edge0;
side-stream chains on an RTX 40 series card; tensor parallelism and pipeline stages with these
defaults.

## Speed on a Tesla V100

At the default 300 W limit, the [V100-SXM2 comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b)
used INT8 KV and either plain decoding or three MTP drafts. At 32,768 tokens, MTP raised
median decode speed by 73.2% with IQ4_NL in RAM and 55.6% with BF16 on disk.
The following test changes the power limit, KV format and drafting policy.
It cannot isolate the effect of the power limit.

One Tesla V100-SXM2 (32 GB, limited to 250 W of its default 300 W, ECC on, 877 MHz memory; driver
580.159.03, Xeon Gold 6130, PCIe 3.0 x16), the CUDA 12.9 package, every expert on the GPU, BF16 KV,
the IQ4_NL table, greedy, 128 tokens (256 after the shortest prompt) through `ninfer-serve`, one
request at a time, 2026-12-16. Prompt and decode, tok/s; two runs where a range is given:

| Artifact, drafts | 137 tokens | 1,259 tokens | 8,633 tokens | 32,211 tokens |
|---|---:|---:|---:|---:|
| UD-IQ4_XS, none | 738-739; 104 | 2,563-2,576; 103-104 | 3,270-3,278; 100-101 | 3,223-3,233; 97 |
| UD-IQ4_XS, automatic (MTP and context lookup) | 724; 166 | 2,526; 191 | 3,104; 164 | 3,061; 157 |
| NVFP4 Abliterated, none | 953; 71 | 2,687; 71 | 3,222; 69 | 3,154; 67 |

UD-IQ4_XS takes 29,084 MiB at a context of 131,072 without drafts and 30,336 MiB with them. The
NVFP4 experts decode slower because Volta has no tensor cores for their integer products. The
engine's default prompt step of 4,096 tokens is the fastest here: steps of 1,024 and 2,048 tokens
ran the 8,633-token prompt at 91% and 97% of its speed.

The [hyper-connections and routers](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#tesla-v100-sm_70) of a prompt chunk multiply
on this card's tensor cores in FP16. In BF16, which cuBLAS computes without them here, the four
UD-IQ4_XS prompts ran at 444, 1,792-1,799, 2,685-2,703 and 2,659-2,678 tok/s. The rounding changes the
text of a run; perplexity over `wikitext/00.txt` (65,304 targets, context 4,096, stride 2,048) is
6.5486, and 6.5542 with BF16 products.

Turing's tensor cores have no BF16 mode either. On one Quadro RTX 6000 (24 GB, limited to 200 W of
its default 260 W, ECC on; driver 595.99.02, Ryzen 9 7900X, PCIe 3.0 x16) GSQ-RCO IQ2_S ran the
same prompts without drafts at 913-932, 1,829-1,859, 2,368-2,415 and 2,354-2,395 tok/s, against
584-594, 1,449-1,489, 1,999-2,062 and 1,995-2,056 with BF16 products, and decoded at 106-113; with
automatic drafts it decoded at 176-215. Its perplexity over the same text is 6.7856, and 6.7844 with
BF16 products.
