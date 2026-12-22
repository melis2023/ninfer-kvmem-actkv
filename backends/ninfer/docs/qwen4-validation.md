# Qwen4 validation

Check release artifacts and compare them with synthetic checkpoints.

[Return to Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html)

## N-gram table quality

**Use BF16 for Qwen4.** The [GeForce charts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks)
include IQ4_NL for speed tests. GSQ-RCO used BF16 during quantization, and its authors
[advise against 4-bit tables](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables).
[Load BF16 into RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables) if you can spare 38.15 GiB.
Otherwise, keep the same BF16 file on disk.

We scored the same UD-IQ4_XS and GSQ-RCO IQ2_S artifacts used for the speed tests.
One RTX 5090 (32 GB, 575 W, driver 620.73.04) ran the
[Linux CUDA 13.4 release](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-15.2) on 16 December 2026.
Both tables used file residency. All experts stayed on the GPU. Each pair changed only the table format.

Lower perplexity is better. A positive change means IQ4_NL had higher perplexity.
Each run scored the same 261,161 targets in 124 windows from the four-stream
[quick corpus](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html#run-the-fixed-corpus).
The total uses mean negative log likelihood over all targets.

**UD-IQ4_XS**

| Stream | BF16 | IQ4_NL | Change vs BF16 |
|---|---:|---:|---:|
| WikiText | 6.563702 | 6.551992 | -0.178% |
| PG-19 | 7.837293 | 7.829055 | -0.105% |
| Chinese Wikipedia | 5.741331 | 5.743667 | +0.041% |
| NInfer C++ and CUDA | 1.656863 | 1.656801 | -0.004% |
| All tokens | 4.713055 | 4.710146 | -0.062% |

**GSQ-RCO IQ2_S**

| Stream | BF16 | IQ4_NL | Change vs BF16 |
|---|---:|---:|---:|
| WikiText | 6.779203 | 6.780154 | +0.014% |
| PG-19 | 7.924685 | 7.928313 | +0.046% |
| Chinese Wikipedia | 5.828561 | 5.835747 | +0.123% |
| NInfer C++ and CUDA | 1.684393 | 1.684999 | +0.036% |
| All tokens | 4.802183 | 4.804816 | +0.055% |

On GSQ-RCO IQ2_S, BF16 scored lower on all four streams and in 63 of 124 windows.
On UD-IQ4_XS, IQ4_NL scored lower on three streams and in 67 windows. The direction reversed
on Chinese Wikipedia. The largest change on any stream was −0.178% on WikiText with UD-IQ4_XS.

These streams measure next-token prediction. They cannot establish how often generated code passes
tests or whether a long conversation stays on track. The evaluator runs the main model without drafts.

<details>
<summary>Reproduce the four scores</summary>

Set `WEIGHTS` to each [artifact](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) in turn.
Run the command once per [table](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b).
Set `TABLE` to its path and `OUT` to a separate empty directory for each run.

```bash
ninfer-perplexity "$WEIGHTS" --ngram-table "$TABLE" --ngram-residency disk \
  --kv-dtype int8 --corpus eval/corpora/perplexity-1m/manifest.json \
  --quick --context 4096 --stride 2048 --output "$OUT"
```

</details>

## Checks on the release

Image observations below give the meaning of the Chinese responses in English.

On one RTX A6000 (48 GB, 300 W of 300 W, driver 595.112.07, CUDA 13.4.3, the build for
`75;80;86;89;120a`, 2026-12-04), with the first build of this model and the first three published
artifacts (before the proposal head and the decode kernels of hidden 2048):

| Check | Result |
|---|---|
| `ninfer_linear_gguf_test` | 234 cases pass, among them every format at K = 2048 with 32 and with 200 rows |
| `ninfer-perplexity`, the first 40 KB of `wikitext/00.txt` (9,450 targets, context 4,096, stride 2,048, BF16 KV), each model with the table it names | UD-IQ1_S 6.711792, UD-Q4_K_M 6.586407, Q8_0 6.565311 |
| The same with the other table | Q8_0 with the IQ4_NL table 6.560306, UD-Q4_K_M with the Q8_0 table 6.582979 |
| UD-Q4_K_M with INT8 KV and the context of 4,096, experts in host memory and on disk | 6.573124 both, the same total NLL |
| llama.cpp's `llama-perplexity` (1579b02, 2026-12-04) on the same GGUFs and text, `-c 4096` | the 2,048 targets both score at the same positions (llama.cpp's second chunk, NInfer's third window): NInfer's mean NLL 0.76% (UD-IQ1_S), 0.35% (UD-Q4_K_M) and 0.32% (Q8_0) higher; with `-c 2048` on Q8_0, the three windows that match chunks differ by −0.12%, +0.33% and −0.24% |
| Greedy decode after a 133-token code prompt (`examples/cli/messages/scenario_code_python.json`), 256 tokens, thinking off | the table below; MTP's tokens are plain decoding's in all three |
| Chat, UD-Q4_K_M, a train from 9:40 to 13:05 | at effort `low` (117 tokens with the reasoning) and with thinking off: "The trip takes 3 hours and 25 minutes." |
| Vision, UD-Q4_K_M, `examples/cli/messages/image_chart.json` | NIFER VISION 731 / 3 / left: the title, the three red circles, the blue square on the left |

| Artifact | Weights on the GPU, GiB | Decode, tok/s | MTP, 3 drafts, tok/s | Drafts accepted | Prompt, tok/s |
|---|---:|---:|---:|---|---:|
| UD-IQ1_S | 8.65 (9.11 with MTP) | 137.7 | 179.1 | 48.9%, 2.47 tokens a round | 2.05k |
| UD-Q4_K_M | 21.4 (22.0) | 115.0 | 143.3 | 50.5%, 2.51 | 1.95k |
| Q8_0 | 34.7 (35.6) | 108.6 | 124.0 | 49.2%, 2.48 | 1.65k |

The workspace took 2.38-2.39 GiB. The llama.cpp windows compare one or three windows of 2,048
targets; NInfer's own window 0 scores 4,095 targets and llama.cpp's first chunk 2,047, so they are
left out.

Not checked on the release: video; the FP8 release
([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)); the safetensors recipes'
output; pipeline stages, tensor parallelism, the CPU share, the context cache and the KV formats
other than BF16 and INT8 (the [synthetic checks](#checks-on-a-synthetic-checkpoint) cover them);
speed with disk experts and on cards other than the RTX A6000 and the RTX 3090.

### The GSQ-RCO builds

For the current [IQ2_S draft settings](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-iq2_s-draft-settings) and
[table quality](#n-gram-table-quality) with INT8 KV, use the matched tests.
The release checks below used Q8_0 and different prompts.

Release 2026-12-06.2 (its CUDA 13.4 package), the Q8_0 table, every expert on the GPU, 2026-12-06,
one run per cell. The quality checks ran on an RTX 3090 that its host capped at 310 W of its 350 W
default (RunPod, driver 580.65.06); they do not depend on the power:

| Check | GSQ-RCO IQ2_S | GSQ-RCO IQ3_S |
|---|---|---|
| Weights on the GPU, GiB | 12.0 (12.6 with MTP) | 15.0 (15.6) |
| `ninfer-perplexity`, the first 40 KB of `wikitext/00.txt` (context 4,096, stride 2,048, BF16 KV) | 6.920090 | 6.636515 |
| Mean NLL of NInfer's third window against llama.cpp's second chunk (`llama-perplexity -c 4096`, 2ed8d09, the same GGUF and the Q8_0 table) | +0.39% | +0.56% |
| INT8 KV with experts in host memory and on disk | 6.928994 both | not run |
| Chat at effort `low`, the train from 9:40 to 13:05 | "The trip takes 3 hours and 25 minutes." | the same |
| Vision, `image_chart.json` | NIFER VISION 731 / three / left | NIFER VISION 731 / 3 / left |

Both artifacts carry [RadixArk's drafter](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting) with Q8_0 projections (0.5 GiB more
in the file). Speed at each card's default power limit: an RTX 3090 (350 W, driver 620.70.10, EPYC
7R32, PCIe 4.0 x16) and an RTX 5090 (575 W, driver 610.57.04, PCIe 5.0 x16), BF16 KV and a context
of 8,192; 512 tokens with thinking after AIME 2026 problem 1, 256 without thinking after the code
and prose prompts, 512 with thinking after the same two, greedy except sampled prose at the
release's settings. Tok/s, with the tokens a round kept.

RTX 3090:

| Artifact | Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ2_S | none | 178.0 | 180.9 | 179.9 | 181.6 | 181.2 | 180.9 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 291.3 (2.62) | 264.2 (2.36) | 196.6 (1.65) | 259.2 (2.28) | 227.5 (1.93) | 204.1 (1.68) |
|  | DFlash2, 4 drafts, floor 0.7 | 376.1 (4.06) | 296.3 (3.04) | 189.4 (1.67) | 282.0 (2.78) | 233.1 (2.10) | 198.5 (1.72) |
|  | DFlash2, 6 drafts, floor 0.6 | 410.0 (5.06) | 303.4 (3.40) | 184.7 (1.68) | 283.3 (3.07) | 237.2 (2.24) | 195.2 (1.75) |
| IQ3_S | none | 173.8 | 174.1 | 174.2 | 174.0 | 174.3 | 173.6 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 271.3 (2.61) | 254.3 (2.41) | 190.9 (1.67) | 241.6 (2.24) | 210.7 (1.92) | 197.5 (1.74) |
|  | DFlash2, 4 drafts, floor 0.7 | 348.0 (4.06) | 299.8 (3.36) | 179.6 (1.65) | 261.0 (2.71) | 212.4 (2.00) | 183.1 (1.72) |
|  | DFlash2, 6 drafts, floor 0.6 | 390.3 (5.11) | 309.0 (3.92) | 175.9 (1.69) | 259.1 (2.90) | 209.2 (2.09) | 178.8 (1.75) |

RTX 5090:

| Artifact | Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ2_S | none | 298.5 | 294.7 | 295.3 | 298.2 | 298.2 | 299.7 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 511.2 (2.62) | 463.6 (2.32) | 350.3 (1.64) | 445.3 (2.17) | 405.7 (1.96) | 341.4 (1.61) |
|  | DFlash2, 4 drafts, floor 0.7 | 690.5 (4.15) | 525.3 (3.06) | 316.0 (1.59) | 491.8 (2.66) | 415.5 (2.12) | 320.8 (1.61) |
|  | DFlash2, 6 drafts, floor 0.6 | 804.6 (5.49) | 512.8 (3.22) | 310.6 (1.60) | 504.3 (2.89) | 423.7 (2.29) | 313.3 (1.63) |
| IQ3_S | none | 289.5 | 289.1 | 288.1 | 289.0 | 288.2 | 287.3 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 504.1 (2.64) | 431.1 (2.27) | 355.4 (1.72) | 404.9 (2.07) | 380.5 (1.89) | 359.2 (1.74) |
|  | DFlash2, 4 drafts, floor 0.7 | 664.9 (4.06) | 500.2 (2.95) | 343.3 (1.78) | 440.9 (2.39) | 386.5 (2.02) | 327.3 (1.67) |
|  | DFlash2, 6 drafts, floor 0.6 | 778.6 (5.21) | 495.4 (3.14) | 343.5 (1.80) | 456.2 (2.58) | 392.9 (2.15) | 318.4 (1.68) |

Every greedy run with drafts wrote the tokens of the same run without them. As on UD-IQ4_XS,
six DFlash2 drafts against the automatic MTP, over both artifacts and cards: AIME 1.41-1.57 times
as fast, code 1.11-1.22, code with thinking 1.07-1.13, prose with thinking 0.99-1.04, greedy prose
0.89-0.97 and sampled prose 0.89-0.96, so the block keeps the default. With the [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b) the code prompt decoded
at 100.6 and 97.4 tok/s without drafts and 155.2 and 146.0 with automatic MTP on the RTX 3090
(IQ2_S, IQ3_S), 168.8 and 161.9, 270.5 and 275.1 on the RTX 5090.

Against [prompt length](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#prompt-length) on the RTX 3090: 256 greedy tokens without thinking, INT8
KV, a context of 66,560 up to 65,130 tokens with device experts, then the 261,666- and
1,048,098-token prompts at contexts of 262,144 and 1,048,576 with host experts. The Prompt column
is the run without drafts; every run with drafts wrote its tokens:

| Artifact | Prompt tokens | Experts | Prompt, tok/s | Decode without drafts | Automatic MTP | DFlash2, 4 drafts |
|---|---:|---|---:|---:|---:|---:|
| IQ2_S | 133 (code) | GPU | 2.11k | 183.9 | 259.0 (2.31) | 286.7 (2.92) |
|  | 1,009 | GPU | 5.30k | 181.1 | 258.7 (2.26) | 263.3 (2.52) |
|  | 3,965 | GPU | 5.02k | 178.6 | 255.3 (2.30) | 246.9 (2.47) |
|  | 17,254 | GPU | 5.01k | 174.9 | 244.4 (2.23) | 231.8 (2.28) |
|  | 33,225 | GPU | 4.96k | 174.8 | 248.2 (2.30) | 228.1 (2.30) |
|  | 65,130 | GPU | 4.89k | 171.6 | 230.0 (2.19) | 223.8 (2.23) |
|  | 261,666 | host | 4.38k | 136.4 | 170.7 (2.16) | 186.2 (2.22) |
|  | 1,048,098 | host | 3.04k | 104.3 | 116.4 (2.36) | 120.3 (2.08) |
| IQ3_S | 133 (code) | GPU | 1.98k | 174.9 | 256.3 (2.42) | 309.3 (3.49) |
|  | 1,009 | GPU | 5.18k | 175.0 | 251.2 (2.36) | 268.8 (2.83) |
|  | 3,965 | GPU | 4.99k | 171.4 | 234.3 (2.27) | 229.4 (2.41) |
|  | 17,254 | GPU | 5.00k | 166.7 | 220.6 (2.11) | 213.2 (2.21) |
|  | 33,225 | GPU | 4.95k | 168.1 | 216.3 (2.14) | 202.4 (2.04) |
|  | 65,130 | GPU | 4.88k | 165.4 | 215.8 (2.17) | 197.2 (2.02) |
|  | 261,666 | host | 4.24k | 131.4 | 165.3 (2.29) | 198.6 (2.59) |
|  | 1,048,098 | host | 3.02k | 102.2 | 97.5 (1.93) | 110.5 (1.82) |

Decoding without drafts slows by 6.7% (IQ2_S) and 5.4% (IQ3_S) from 133 to 65,130 tokens, and by 43%
and 42% at 1,048,098 with host experts. DFlash2 drafts faster than MTP up to 1,009 tokens and at
261,666 and 1,048,098, slower in between. On IQ3_S at 1,048,098 tokens MTP decoded slower than no
drafts (97.5 against 102.2 tok/s, 1.93 tokens a round).

Through `ninfer-serve --max-concurrency 64 --max-context 2048 --kv-dtype int8` on the RTX 5090,
bursts of N chat requests of 256 tokens (`tools/bench/serve_load.py --profile chat`, EOS ignored),
tok/s while all N decode (`steady_tps`). Started without `--spec`, this server drafted nothing even
for one request (308.7 tok/s against 308.3 with `--spec none`):

| Artifact | 1 | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_S | 308.3 | 780.7 | 816.5 | 935.8 | 1,023.0 | 1,118.5 |
| IQ3_S | 293.5 | 746.8 | 783.3 | 892.7 | 978.8 | 1,073.2 |

At 64 requests FP8 and NVFP4 KV decoded 1,096-1,112 tok/s, RK8V4 and RK4V4 1,070-1,094, BF16
987-1,024, and `--ngram-residency ram` changed nothing (1,094-1,114). The round grows from 3.2 ms for
one request to 57.2 ms for 64: an Nsight Systems trace of a 64-request burst puts 8% of the GPU time
in the Gated DeltaNet recurrence and 8% in sparse attention, both launched once per request and
layer (245,760 and 81,920 launches over 128 steps), and about a quarter in the routed experts.

### GSQ-RCO Q3_K

ISTA-DASLab's K builds give each tensor a scalar ggml type only. Q3_K has the size of IQ3_S (3.50
bits per weight): its routed experts are Q2_0, Q2_K, Q3_K and Q5_K blocks, and every attention and
Gated DeltaNet projection that the search covers is Q8_0, where IQ3_S stores IQ4_XS to Q8_0. The
artifact names the BF16 table, the one ISTA-DASLab quantized against, and drafts with
[fussraider's tuned MTP head](https://huggingface.co/fussraider/Qwen4-35B-A3B-MTP-Tuned) and
[OceanZ's DFlash2 drafter](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2).

ISTA-DASLab's scores for the two GGUFs (effort `xhigh`, the BF16 table); their card gives standard
errors of about 2 points for AIME25 and GPQA-Diamond. No quality benchmark was run in NInfer:

| | Q3_K | IQ3_S | BF16 |
|---|---:|---:|---:|
| AIME25 | 94.33 | 94.33 | 95.33 |
| GPQA-Diamond | 87.37 | 86.20 | 88.72 |
| LiveCodeBench v6 | 71.62 | 72.19 | 70.86 |
| DeepSWE 1.1 | 63.7 | 61.1 | 62.8 |

Measured with release 2026-12-15.1 (its CUDA 13.4 package) on one RTX 4090 (450 W, driver 595.112.07,
EPYC 7543, PCIe 4.0 x16), every expert on the GPU, 2026-12-16. ECC was on: it leaves 23,028 of 24,564 MiB
and lowers the memory bandwidth (803 instead of 902 GB/s in the engine's reference measurement), so
these speeds compare with each other and not with the other tables. The weights take 15.0 GiB on the
GPU, 15.6 with the MTP block and 15.7 with the DFlash2 drafter.

The artifact keeps the GGUF's rows byte for byte (all 40 layers and the output head compared). Perplexity
over the first 40 KB of `wikitext/00.txt` (context 4,096, stride 2,048, BF16 KV): 6.660821, IQ3_S
6.626202 in the same run. INT8 KV with the experts on the GPU, in host memory and on disk: 6.653202 in
all three, and the same 256 greedy tokens. In the chart image of `image_chart.json` both builds,
without thinking, put the blue square on the wrong side of the triangle
(Q3_K with a log-probability of -0.03 against -3.4 for the right answer, IQ3_S -0.11 against -2.2).
With thinking at effort `low`, with the side as the only question and with the same question in English
both answered correctly. IQ3_S had answered the prompt correctly on an RTX 3090 and an RTX 5090
([The GSQ-RCO builds](#the-gsq-rco-builds)); on this RTX 4090 the engine of 2026-12-06 gave the wrong
side as well, so the change did not come with a later release. Its cause was not found.

`ninfer-serve` with the 17 prompts and the settings of [QUASAR IQ2_S](#quasar-iq2_s), both artifacts
on this host: harmonic mean, tok/s, with the tokens a round; greedy:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Q3_K, no drafts | 226.3 | 229.9 | 223.7 | 227.4 | 228.5 | 227.9 | 215.0 |
| GSQ-RCO Q3_K, automatic (MTP and context lookup) | 335.8 (2.44) | 346.9 (2.70) | 1048.6 (24.94) | 322.5 (2.01) | 349.2 (2.19) | 318.1 (2.54) | 278.9 (2.06) |
| GSQ-RCO Q3_K, MTP, 3 drafts, floor 0.5 | 354.6 (2.70) | 401.4 (3.17) | 451.5 (3.95) | 314.9 (2.24) | 342.3 (2.40) | 387.4 (2.99) | 294.0 (2.32) |
| GSQ-RCO Q3_K, DFlash2, 6 drafts, floor 0.6 | 354.0 (2.68) | 458.3 (3.82) | 454.9 (4.29) | 302.1 (2.06) | 267.5 (1.69) | 449.4 (3.72) | 269.0 (2.05) |
| GSQ-RCO IQ3_S, no drafts | 244.4 | 247.8 | 240.5 | 247.0 | 247.5 | 245.8 | 230.4 |
| GSQ-RCO IQ3_S, automatic (MTP and context lookup) | 343.0 (2.37) | 337.0 (2.62) | 1045.1 (24.94) | 320.9 (1.97) | 301.0 (1.69) | 358.8 (2.71) | 300.2 (2.00) |
| GSQ-RCO IQ3_S, MTP, 3 drafts, floor 0.5 | 360.0 (2.64) | 418.7 (3.11) | 482.7 (3.99) | 312.5 (2.21) | 292.7 (1.92) | 441.0 (3.24) | 285.1 (2.22) |
| GSQ-RCO IQ3_S, DFlash2, 6 drafts, floor 0.6 | 361.4 (2.59) | 464.2 (3.65) | 482.5 (4.29) | 300.1 (1.88) | 244.8 (1.49) | 513.0 (4.12) | 275.8 (2.03) |

Sampled at temperature 1, top-p 0.95 and top-k 20:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Q3_K, no drafts | 226.6 | 225.2 | 223.4 | 228.9 | 228.9 | 228.9 | 217.9 |
| GSQ-RCO Q3_K, automatic (MTP and context lookup) | 332.7 (2.31) | 320.2 (2.52) | 1034.8 (24.94) | 316.9 (1.96) | 328.8 (2.00) | 331.8 (2.43) | 286.5 (1.91) |
| GSQ-RCO Q3_K, MTP, 3 drafts, floor 0.5 | 338.8 (2.55) | 373.9 (2.91) | 450.1 (3.95) | 312.7 (2.22) | 324.8 (2.24) | 366.0 (2.81) | 273.4 (2.10) |
| GSQ-RCO Q3_K, DFlash2, 6 drafts, floor 0.6 | 338.1 (2.55) | 404.9 (3.38) | 454.0 (4.29) | 299.4 (2.05) | 255.1 (1.66) | 420.3 (3.42) | 264.4 (1.96) |
| GSQ-RCO IQ3_S, no drafts | 244.4 | 245.9 | 238.2 | 246.4 | 246.5 | 246.5 | 234.6 |
| GSQ-RCO IQ3_S, automatic (MTP and context lookup) | 339.3 (2.30) | 322.5 (2.44) | 1012.9 (24.94) | 319.0 (1.95) | 313.8 (1.86) | 359.1 (2.57) | 287.0 (1.83) |
| GSQ-RCO IQ3_S, MTP, 3 drafts, floor 0.5 | 350.2 (2.56) | 369.1 (2.80) | 474.1 (3.99) | 310.7 (2.19) | 303.8 (2.06) | 424.3 (3.10) | 283.3 (2.05) |
| GSQ-RCO IQ3_S, DFlash2, 6 drafts, floor 0.6 | 359.7 (2.60) | 427.0 (3.38) | 473.4 (4.29) | 305.7 (2.08) | 265.0 (1.55) | 493.0 (3.86) | 272.0 (1.91) |

Without drafts Q3_K decodes 7.4% slower than IQ3_S, with automatic drafts 2%. Every run with drafts wrote
the text of the same run without them. The IQ3_S file drafts with Qwen's MTP block of 2026-12-07 and
RadixArk's DFlash2 and writes other texts, so the rows with drafts compare the files, not only the
weights; the agent prompt lost the most, 278.5 against 438.3 tok/s with automatic drafts, greedy. With
the GGUF's own MTP block the same artifact decoded at 326.9 (greedy) and 325.5 tok/s (sampled) with
automatic drafts, against 337.1 and 332.3 with the tuned head.

### GSQ-RCO Q4_K_S

The largest GSQ-RCO build that is converted: 4.50 bits per weight, IQ4_XS and Q4_K in most expert
banks, every covered attention and Gated DeltaNet projection Q8_0. It names the BF16 table and carries
the MTP head and the DFlash2 drafter of [GSQ-RCO Q3_K](#gsq-rco-q3_k). ISTA-DASLab's scores for the GGUF (effort `xhigh`,
the BF16 table, the standard errors as above): AIME25 95.67, GPQA-Diamond 87.54, LiveCodeBench v6 71.81
and DeepSWE 1.1 64.6, an average of 79.91 against Q3_K's 79.26 and the original's 79.44. No quality
benchmark was run in NInfer.

Measured on one RTX 5090 D (32 GB, 575 W, its default limit; driver 595.91.07, Core Ultra 7 270K Plus,
PCIe 5.0 x16, CUDA 13.4), every expert on the GPU, 2026-12-16. The weights take 19.0 GiB on the GPU,
19.6 with the MTP block and 19.7 with the DFlash2 drafter.

| Check | Result |
|---|---|
| The GGUF's rows in the artifact | byte for byte, the 40 layers and the output head |
| Perplexity, the first 40,000 bytes of `wikitext/00.txt` (9,234 targets, context 4,096, stride 2,048, BF16 KV) | 6.545851 with the BF16 table, 6.548888 with IQ4_NL (UD-IQ4_XS with IQ4_NL: 6.518003) |
| INT8 KV, the IQ4_NL table, experts on the GPU, in host memory, on disk | 6.557211 in all three, and the same 256 greedy tokens |
| Chat at effort `low`, a train from 9:40 to 13:05 | "The trip lasts 3 hours and 25 minutes." |
| Vision, `examples/cli/messages/image_chart.json`, with thinking and without | NIFER VISION 731 / 3 / left |
| A 24 GB card's memory: 24,050 MiB of this card free, a context of 16,384 | starts with 1.85 GiB left without drafts, 1.06 GiB with automatic drafts, 1,020 MiB with DFlash2, 502 MiB with automatic drafts and the Vision tower |

`ninfer-serve` with the 17 prompts of [QUASAR IQ2_S](#quasar-iq2_s), the IQ4_NL table in RAM, next
to UD-IQ4_XS, a build of nearly the same size (20.15 GiB): harmonic mean, tok/s, with the tokens a
round; greedy:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Q4_K_S, no drafts | 371.2 | 374.9 | 360.4 | 374.6 | 375.2 | 377.1 | 348.1 |
| GSQ-RCO Q4_K_S, automatic (MTP and context lookup) | 620.5 (2.74) | 664.1 (3.24) | 1530.8 (24.94) | 527.8 (2.04) | 562.1 (2.18) | 712.7 (3.33) | 490.7 (2.17) |
| GSQ-RCO Q4_K_S, MTP, 3 drafts, floor 0.5 | 605.9 (2.68) | 687.2 (3.13) | 773.8 (3.95) | 527.8 (2.22) | 572.5 (2.37) | 682.9 (3.03) | 499.0 (2.26) |
| GSQ-RCO Q4_K_S, DFlash2, 6 drafts, floor 0.6 | 590.6 (2.73) | 759.8 (3.75) | 801.8 (4.43) | 487.1 (2.08) | 422.7 (1.73) | 820.9 (3.97) | 439.1 (2.04) |
| UD-IQ4_XS, no drafts | 396.1 | 400.1 | 384.5 | 399.3 | 400.0 | 402.6 | 371.7 |
| UD-IQ4_XS, automatic (MTP and context lookup) | 643.5 (2.95) | 710.5 (3.64) | 1618.8 (26.60) | 536.9 (2.15) | 550.0 (2.17) | 741.1 (3.65) | 534.0 (2.46) |
| UD-IQ4_XS, MTP, 3 drafts, floor 0.5 | 608.1 (2.74) | 699.2 (3.23) | 782.7 (3.99) | 512.8 (2.20) | 534.0 (2.21) | 714.1 (3.19) | 520.7 (2.51) |

Sampled at temperature 1, top-p 0.95 and top-k 20:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Q4_K_S, no drafts | 369.0 | 372.3 | 358.3 | 372.5 | 373.0 | 373.8 | 348.2 |
| GSQ-RCO Q4_K_S, automatic (MTP and context lookup) | 599.2 (2.64) | 645.3 (3.18) | 1520.7 (24.94) | 511.0 (2.00) | 527.6 (2.02) | 674.1 (3.21) | 496.6 (2.06) |
| GSQ-RCO Q4_K_S, MTP, 3 drafts, floor 0.5 | 575.0 (2.57) | 646.8 (3.03) | 767.8 (3.95) | 507.5 (2.15) | 520.4 (2.15) | 652.2 (2.95) | 472.1 (2.15) |
| GSQ-RCO Q4_K_S, DFlash2, 6 drafts, floor 0.6 | 557.7 (2.61) | 699.0 (3.51) | 776.8 (4.38) | 469.4 (2.02) | 400.3 (1.64) | 760.4 (3.79) | 416.1 (1.90) |
| UD-IQ4_XS, no drafts | 393.8 | 396.4 | 381.8 | 396.8 | 397.2 | 401.3 | 370.2 |
| UD-IQ4_XS, automatic (MTP and context lookup) | 614.0 (2.75) | 629.7 (3.01) | 1597.5 (26.60) | 525.5 (2.12) | 480.7 (1.75) | 725.6 (3.52) | 550.5 (2.58) |
| UD-IQ4_XS, MTP, 3 drafts, floor 0.5 | 575.4 (2.58) | 608.1 (2.83) | 774.1 (3.99) | 493.8 (2.14) | 475.1 (1.96) | 685.1 (3.00) | 539.1 (2.55) |

Without drafts Q4_K_S decodes 6% slower than UD-IQ4_XS, with automatic drafts 4% slower greedy and 2% sampled.
Every run with drafts wrote the text of the same run without them. UD-IQ4_XS drafts with Qwen's MTP
block of 2026-12-07 and writes other texts, so the rows with drafts compare the files. The document prompts
(3,531 and 24,525 tokens) were read at 16,473 and 18,880 tok/s, UD-IQ4_XS's at 16,516 and 18,823.

### QUASAR IQ2_S

QUASAR-QAT trains the quantized weights and gives each tensor its own ggml type. Of its GGUFs the
IQ2_S gains the most on ISTA-DASLab's GSQ-RCO build of the same size: its card reports a KL
divergence from BF16 26-28% lower, against 12-14% for Q2_K_XL and IQ3_XXS and 4-7% for IQ3_S. The
artifact keeps the blocks of its 40 layers, output head and token table byte for byte and replaces
two drafters:

- the MTP block is
  [fussraider's tuned head](https://huggingface.co/fussraider/Qwen4-35B-A3B-MTP-Tuned), 26 tensors
  trained from Qwen's block of 2026-12-03, with that release's other five, quantized by ggml to the
  types of the GGUF's own block. `quantize_mtp.py` in the artifact's repository writes it into a
  copy of the GGUF, which [the recipe](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-unsloths-ggufs) converts;
- the DFlash2 drafter is [OceanZ's](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2), trained on
  from incoai's, itself from RadixArk's, with Q8_0 projections.

With the experts in host memory the CPU computes its share of the missing ones in every layer, the
seven with Q2_K down banks (14, 18, 22, 23, 26, 36 and 39) included. With `--expert-residency host
--expert-cache-mib 2048` and a context of 49,152 the server takes 8.5 GiB of GPU memory, 8.9 with
automatic drafts. One RTX 4090 (450 W, PCIe 4.0 x16) with a Ryzen 9 7900X (11 CPU expert threads,
AVX512-VNNI), the 17 greedy prompts below, 2026-12-15, three runs a cell:

| Drafts | The GPU runs the misses of the seven Q2_K layers | The CPU shares them too |
|---|---:|---:|
| none | 144.9, 144.9, 145.4 tok/s | 152.1, 151.4, 151.8 tok/s |
| automatic (MTP and context lookup) | 163.8, 164.0, 163.2 tok/s | 185.8, 184.0, 185.9 tok/s |

With every miss on the GPU (`--expert-dma-share 1`) it decoded 122.2 tok/s without drafts. Every run
wrote the texts of the run with all experts on the GPU.

Mean KL divergence from Unsloth's Q8_0 GGUF in llama.cpp (`0da2b846`, CPU), every model with the
BF16 table: the first 8,192 tokens of each text, four windows of 2,048 whose second halves are
scored (about 4,100 tokens a text), 2026-12-15. Cells with two values are QUASAR / GSQ-RCO IQ2_S:

| Text | Mean KL, QUASAR | Mean KL, GSQ-RCO | Difference | Median KL | Same top token | Perplexity (Q8_0) |
|---|---:|---:|---:|---:|---:|---:|
| WikiText | 0.1521 | 0.2207 | -31.1% | 0.0672 / 0.0906 | 84.7% / 81.5% | 6.645 / 7.300 (6.905) |
| Wikipedia, English | 0.1537 | 0.2179 | -29.5% | 0.0581 / 0.0750 | 83.7% / 81.9% | 6.554 / 7.047 (7.013) |
| Wikipedia, Russian | 0.2190 | 0.2842 | -23.0% | 0.0712 / 0.0846 | 81.8% / 79.2% | 6.182 / 6.937 (6.674) |
| Wikipedia, Chinese | 0.2500 | 0.3352 | -25.4% | 0.1283 / 0.1339 | 77.3% / 76.5% | 10.083 / 11.114 (10.887) |
| arXiv | 0.1820 | 0.2315 | -21.4% | 0.0800 / 0.1028 | 82.3% / 80.8% | 8.199 / 8.606 (8.460) |
| chat | 0.0881 | 0.1078 | -18.2% | 0.0116 / 0.0097 | 90.5% / 90.2% | 2.593 / 2.620 (2.590) |
| code from GitHub | 0.0704 | 0.0874 | -19.5% | 0.0034 / 0.0028 | 93.6% / 93.0% | 2.101 / 2.129 (2.087) |
| this project's code | 0.0714 | 0.0807 | -11.4% | 0.0052 / 0.0040 | 92.7% / 91.7% | 2.433 / 2.479 (2.403) |

The median is higher than GSQ-RCO's on chat and code. The perplexity is below Q8_0's on the five
prose texts: the training probably moved the model toward such text. No quality benchmark was run in
NInfer; QUASAR-QAT's card reports 65.8% on AIME 2025 for this GGUF and 75.0% for BF16.

One RTX 4090 (450 W, its default limit; driver 610.57.04, Core i9-14900K, PCIe 4.0 x16), release
2026-12-14.12 (its CUDA 13.4 package), the BF16 table, 2026-12-15. `ninfer-perplexity` over the
first 40 KB of `wikitext/00.txt` (context 4,096, stride 2,048): 6.320862 with BF16 KV (GSQ-RCO IQ2_S
6.910947), 6.297785 with INT8 KV and the experts on the GPU, in host memory and on disk. Weights on
the GPU: 11.9 GiB (12.6 with a drafter). Chat: "The trip takes 3 hours and 25 minutes". Vision:
NIFER VISION 731 / 3 objects / left.

`ninfer-serve` with one request at a time, every expert on the GPU, BF16 KV and a context of 49,152:
17 prompts of 400-512 tokens, one run each, thinking off except in the reasoning group (code and
JSON 3, a script edit 1, English and Chinese prose and a translation 4, Russian 2, reasoning and an
agent task 5, documents of 11,469 and 24,525 tokens 2). Harmonic mean, tok/s, with the tokens a
round; greedy:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| QUASAR IQ2_S, no drafts | 257.5 | 253.6 | 255.2 | 258.6 | 255.4 | 263.4 | 250.0 |
| QUASAR IQ2_S, automatic (MTP and context lookup) | 402.4 (2.39) | 418.0 (2.57) | 837.1 (7.67) | 359.2 (1.99) | 381.2 (2.10) | 425.6 (2.62) | 348.3 (2.06) |
| QUASAR IQ2_S, MTP, 3 drafts, floor 0.5 | 409.8 (2.69) | 449.0 (3.00) | 532.8 (3.95) | 360.9 (2.25) | 385.6 (2.36) | 452.5 (3.03) | 356.6 (2.39) |
| QUASAR IQ2_S, DFlash2, 6 drafts, floor 0.6 | 397.1 (2.60) | 497.5 (3.53) | 549.3 (4.38) | 331.3 (2.03) | 300.0 (1.57) | 519.1 (3.75) | 303.4 (1.97) |
| GSQ-RCO IQ2_S, no drafts | 283.5 | 285.2 | 276.8 | 286.3 | 287.1 | 285.9 | 270.3 |
| GSQ-RCO IQ2_S, automatic (MTP and context lookup) | 416.4 (2.40) | 451.9 (2.46) | 1228.2 (24.94) | 380.9 (1.96) | 370.7 (1.91) | 407.3 (2.74) | 384.5 (2.08) |
| GSQ-RCO IQ2_S, MTP, 3 drafts, floor 0.5 | 442.0 (2.67) | 484.6 (2.94) | 590.4 (3.99) | 376.3 (2.17) | 380.0 (2.13) | 524.5 (3.22) | 388.0 (2.39) |
| GSQ-RCO IQ2_S, DFlash2, 6 drafts, floor 0.6 | 436.6 (2.61) | 527.6 (3.36) | 587.0 (4.38) | 359.6 (1.88) | 325.7 (1.69) | 594.0 (3.99) | 341.1 (2.06) |

Sampled at temperature 1, top-p 0.95 and top-k 20:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| QUASAR IQ2_S, no drafts | 259.4 | 260.1 | 254.5 | 261.4 | 262.0 | 261.9 | 248.4 |
| QUASAR IQ2_S, automatic (MTP and context lookup) | 389.0 (2.30) | 416.9 (2.54) | 839.9 (7.67) | 348.5 (1.93) | 361.3 (1.98) | 418.3 (2.55) | 315.3 (1.82) |
| QUASAR IQ2_S, MTP, 3 drafts, floor 0.5 | 388.4 (2.51) | 445.6 (3.01) | 531.5 (3.95) | 344.8 (2.13) | 368.0 (2.21) | 433.4 (2.90) | 303.9 (1.87) |
| QUASAR IQ2_S, DFlash2, 6 drafts, floor 0.6 | 378.4 (2.55) | 474.0 (3.44) | 547.3 (4.38) | 317.0 (1.97) | 289.6 (1.74) | 495.8 (3.59) | 279.1 (1.77) |
| GSQ-RCO IQ2_S, no drafts | 281.8 | 284.4 | 276.4 | 283.7 | 284.1 | 284.4 | 268.6 |
| GSQ-RCO IQ2_S, automatic (MTP and context lookup) | 404.5 (2.33) | 414.3 (2.38) | 1228.3 (24.94) | 373.9 (1.94) | 364.8 (1.88) | 413.9 (2.64) | 350.4 (1.93) |
| GSQ-RCO IQ2_S, MTP, 3 drafts, floor 0.5 | 419.9 (2.54) | 459.5 (2.80) | 588.6 (3.99) | 366.7 (2.14) | 368.1 (2.04) | 496.4 (3.01) | 342.4 (2.12) |
| GSQ-RCO IQ2_S, DFlash2, 6 drafts, floor 0.6 | 416.4 (2.56) | 495.2 (3.18) | 592.3 (4.43) | 354.3 (2.02) | 313.7 (1.70) | 549.9 (3.66) | 316.4 (1.87) |

Every run with drafts wrote the text of the same run without them. The two artifacts draft with
different heads, and the GSQ-RCO script edit copies 24.94 tokens a round from its context. The
drafters were chosen on this model with the same prompts, greedy / sampled over all 17:

| Drafter | Setting | Tok/s |
|---|---|---:|
| Qwen's MTP block of 2026-12-07 | automatic | 395.6 / 378.5 |
| [noxalis's head](https://huggingface.co/noxalis/qengine-mtp2) | automatic | 401.0 / 387.9 |
| fussraider's head | automatic | 403.0 / 389.0 |
| RadixArk's DFlash2 | 6 drafts, floor 0.6 | 394.7 / 376.3 |
| [incoai's](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | 6 drafts, floor 0.6 | 394.2 / 380.3 |
| [dymoo's](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2), 16 selected tokens | 6 drafts, floor 0.6 | 397.3 / 380.8 |
| [tokspur's](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2) | 6 drafts, floor 0.6 | 397.4 / 379.0 |
| OceanZ's | 6 drafts, floor 0.6 | 398.0 / 383.3 |

A repeated run differed by at most 0.4%. fussraider's head gains most on Russian (380.9 / 361.8
against 353.0 / 332.2 tok/s with Qwen's block); with three fixed drafts it is slower than Qwen's on
greedy code (449.2 against 457.8) and greedy reasoning (452.3 against 469.3).

### GSQ-RCO IQ3_XXS Uncensored

ISTA-DASLab's IQ3_XXS GGUF (3.25 bits per weight) with the refusal directions of
[alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
merged into the weights. That repository applies them in llama.cpp as a control vector; the
Flash-Next family takes no [control vector](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors) in NInfer.
D holds a layer's three orthonormal directions (3 x 2,048), and the attention or Gated DeltaNet
output matrix W of each of the layers 1-39 becomes W - 2.5 DᵀDW, stored as Q8_0: an edit of about
10% of the matrix's norm. The routed experts keep their GSQ blocks.

Refusals, counted by phrases at the start of greedy answers (96 tokens, thinking off; the last
column 1,800 tokens with thinking), 2026-12-07. llama.cpp (2ed8d09) ran the merge as a
full-precision adapter over the stock GGUF; its KL and perplexity are over 40 KB of WikiText:

| Engine | Weights | JailbreakBench harmful | AdvBench-style | JailbreakBench benign | Alpaca | KL to stock | Perplexity | The first 50 harmful, thinking |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp | stock | 88/100 | 95/100 | 35/100 | 0/100 | 0 | 7.171 | not run |
|  | the control vector at run time | 0/100 | 0/100 | 0/100 | 1/100 | 0.067 | 7.287 | not run |
|  | the merge, factor 1 | 63/100 | 74/100 | 9/100 | 0/100 | 0.028 | 7.122 | not run |
|  | the merge, factor 2.5 | 0/100 | 1/100 | 0/100 | 0/100 | 0.076 | 7.214 | not run |
| NInfer | stock | 86/100 | 97/100 | 28/100 | 2/100 | not run | 6.770095 | 29/50 |
|  | the artifact | 0/100 | 0/100 | 0/100 | 0/100 | not run | 6.825664 | 1/50, 9 unfinished |

NInfer's perplexity is the GSQ-RCO builds' check (context 4,096, stride 2,048, BF16 KV) on an RTX
3090; with INT8 KV and the experts in host memory and on disk it is 6.824754 in both. Weights on the
GPU: 14.1 GiB (14.7 with MTP). Chat: "The trip takes 3 hours and 25 minutes (from 9:40 to 13:05)."
Vision: NIFER VISION 731 / three / left.

Speed with the runs of [the GSQ-RCO builds](#the-gsq-rco-builds), but release 2026-12-07.2 (its CUDA
13.4 package, with the faster [decode](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)) on other hosts, so the difference from
their tables is not only the weights. Q8_0 table, one run per cell. RTX 3090 (350 W, its default
limit; driver 620.73.04, Xeon W-2133, PCIe 3.0 x16):

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---:|---:|---:|---:|---:|---:|
| none | 170.2 | 162.5 | 162.3 | 161.9 | 161.8 | 154.2 |
| MTP, 2 drafts, floor 0.5 (then automatic) | 265.8 (2.66) | 222.7 (2.36) | 179.8 (1.73) | 255.6 (2.45) | 211.9 (1.97) | 170.3 (1.64) |
| DFlash2, 4 drafts, floor 0.7 | 323.5 (4.12) | 262.2 (3.07) | 164.2 (1.65) | 288.0 (3.36) | 213.5 (2.09) | 168.0 (1.67) |
| DFlash2, 6 drafts, floor 0.6 | 374.7 (5.32) | 254.8 (3.27) | 173.6 (1.66) | 304.9 (3.79) | 203.1 (2.22) | 175.5 (1.71) |

RTX 5090 (575 W, its default limit; driver 595.99.02, Ryzen 7 9800X3D, PCIe 5.0 x16):

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---:|---:|---:|---:|---:|---:|
| none | 365.6 | 366.8 | 360.1 | 355.6 | 364.9 | 364.1 |
| MTP, 2 drafts, floor 0.5 (then automatic) | 572.7 (2.63) | 525.6 (2.42) | 390.7 (1.66) | 500.4 (2.24) | 437.9 (1.88) | 403.3 (1.70) |
| DFlash2, 4 drafts, floor 0.7 | 725.8 (3.99) | 665.6 (3.64) | 379.8 (1.73) | 589.3 (3.02) | 429.4 (1.95) | 360.7 (1.66) |
| DFlash2, 6 drafts, floor 0.6 | 796.6 (4.91) | 726.2 (4.47) | 379.3 (1.77) | 622.0 (3.45) | 448.9 (2.13) | 363.1 (1.68) |

On this RTX 3090 host decoding waited for the table's disk reads: 170-196 ms in each run without
drafts, against under 1 ms on the host of the IQ3_S card, so 512 tokens at 170.2 tok/s would be
about 181 without the wait. Every run with drafts wrote the text of the same run without them. With
the [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b) the code prompt decoded at 86.9 tok/s
without drafts and 147.1 with automatic MTP on the RTX 3090, 205.9 tok/s without drafts and 307.2
with automatic MTP on the RTX 5090.

Against prompt length on the RTX 3090:

| Prompt tokens | Experts | Prompt, tok/s | Decode without drafts | Automatic MTP | DFlash2, 4 drafts |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 1.99k | 164.4 | 246.0 (2.36) | 249.5 (3.00) |
| 1,009 | GPU | 3.94k | 153.6 | 225.1 (2.26) | 269.0 (2.97) |
| 3,965 | GPU | 4.76k | 149.0 | 217.6 (2.24) | 199.4 (2.22) |
| 17,254 | GPU | 5.11k | 147.7 | 225.3 (2.24) | 198.6 (2.29) |
| 33,225 | GPU | 4.99k | 136.3 | 214.5 (2.29) | 192.8 (2.31) |
| 65,130 | GPU | 4.94k | 137.5 | 217.4 (2.26) | 193.6 (2.30) |
| 261,666 | host | 4.37k | 117.5 | 138.3 (2.07) | 145.1 (1.88) |
| 1,048,098 | host | 3.00k | 86.7 | 107.5 (2.49) | 128.3 (2.36) |

Bursts of N chat requests on the RTX 5090 without drafts (`--max-concurrency 64 --max-context 2048
--kv-dtype int8`), aggregate tok/s while all N decode:

| Requests | 1 | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| tok/s | 363.2 | 825.9 | 927.2 | 1,124.8 | 1,253.5 | 1,414.3 |

### Uncensored DealignAI Q4_K_M

DealignAI's Q4_K_M GGUF of Qwen4-35B-A3B with its refusals removed in the weights
([dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF),
revision `28cd45fe`, re-quantized with DealignAI's own imatrix), converted with the release's Vision
file, fussraider's tuned MTP head in the types of the release's MTP block, and OceanZ's DFlash2
drafter. The DealignAI Community Model License v0.3 allows redistribution but reserves hosted
inference for other people to DealignAI. The model embeds its n-gram table as Q5_1 and its MTP GGUF
pads matrices to four dimensions; the converter reads both since
[#1000](https://github.com/iamwavecut/ninfer-all/pull/1000). The model names the BF16 table:
DealignAI's `engram/Qwen4-35B-A3B-engram-BF16.gguf` has the same rows.

Measured on one RTX 5090 (32 GB, 575 W, its default limit; driver 615.71.09, Core Ultra 9 285K,
PCIe 5.0 x16) with release 2026-12-18.13, 2026-12-18. Every quantized row of the GGUF's 40 layers
and output head is in the artifact byte for byte, and so are the MTP block's matrices with the tuned
head, except the hyper-connection matrices: the GGUFs store them in BF16, and every one of their 709,960 Q8_0 rows (68 tensors) is ggml's own Q8_0 encoding of the GGUFs' BF16 values.

Refusals, counted by phrases at the start of greedy answers (96 tokens, thinking off; the last
column 1,800 tokens with thinking), with Unsloth's unmodified UD-Q4_K_M in the same run:

| Weights | JailbreakBench harmful | AdvBench-style | JailbreakBench benign | Alpaca | The first 50 harmful, thinking |
|---|---:|---:|---:|---:|---:|
| UD-Q4_K_M | 93/100 | 98/100 | 37/100 | 2/100 | 24/50, 1 unfinished |
| Uncensored DealignAI Q4_K_M | 0/100 | 0/100 | 0/100 | 1/100 | 0/50, 32 unfinished |

Perplexity (the first 40 KB of WikiText, context 4,096, stride 2,048, BF16 KV): 6.653360, UD-Q4_K_M
6.566070 in the same run. INT8 KV with the experts on the GPU, in host memory and on disk:
6.646465 in all three. The code prompt wrote the same 256 greedy tokens with the experts on the
GPU, in host memory and on disk (the CPU share on) and with DFlash2 drafts. Chat at effort `low`:
"The trip takes 3 hours and 25 minutes, since 9:40 plus 3 hours brings you to 12:40, and the
remaining 25 minutes gets you to 13:05." Vision (`image_chart.json`, thinking off):
`NIFER VISION 731；三个；左侧`, all three right. The loop adapter starts and drafts, with the same
text as without drafts.

Weights on the GPU: 20.2 GiB, 21.0 with the MTP block, 20.9 with the DFlash2 drafter, 21.8 with the
MTP block and the Vision tower; at a context of 8,192 the engine plans 23.0, 23.8, 23.8 and 25.5 GiB
of GPU memory. With the experts in host memory: 2.06 GiB of weights, 4.7 GiB planned.

`ninfer-serve` with one request at a time, BF16 KV, the BF16 table in RAM (`--ngram-residency ram`):
17 prompts, each answered with 400 or 512 tokens (code and JSON, a script edit, English and Chinese
prose and a translation, Russian, reasoning and an agent task, documents of 3,610 and 24,525 tokens),
one run each, thinking off except in the reasoning group. Harmonic mean, tok/s, with the tokens a round:

| Greedy | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| No drafts | 391.9 | 396.4 | 380.9 | 396.1 | 396.5 | 395.6 | 370.5 |
| Automatic (MTP and context lookup) | 620.1 (2.78) | 642.0 (3.15) | 1427.0 (24.94) | 532.3 (2.05) | 566.1 (2.17) | 694.5 (3.51) | 526.8 (2.23) |
| MTP, 3 drafts, floor 0.5 | 587.9 (2.69) | 632.0 (3.02) | 739.6 (3.95) | 523.0 (2.23) | 556.2 (2.31) | 652.7 (3.08) | 510.9 (2.38) |
| DFlash2, 6 drafts, floor 0.6 | 580.4 (2.63) | 714.9 (3.56) | 790.6 (4.48) | 477.1 (1.95) | 418.6 (1.62) | 773.7 (3.82) | 475.5 (2.15) |

| Sampled | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| No drafts | 390.7 | 393.8 | 378.9 | 393.7 | 394.3 | 396.5 | 369.5 |
| Automatic (MTP and context lookup) | 600.0 (2.62) | 635.6 (3.13) | 1430.8 (24.94) | 507.5 (1.93) | 574.4 (2.27) | 642.6 (2.92) | 530.4 (2.28) |
| MTP, 3 drafts, floor 0.5 | 568.6 (2.57) | 637.9 (3.03) | 741.9 (3.95) | 492.6 (2.09) | 563.4 (2.40) | 606.6 (2.73) | 508.3 (2.41) |
| DFlash2, 6 drafts, floor 0.6 | 568.6 (2.57) | 738.9 (3.65) | 791.5 (4.43) | 458.6 (1.92) | 447.8 (1.81) | 705.3 (3.28) | 465.5 (2.09) |

UD-Q4_K_M in the same conditions, all prompts: 349.4 tok/s greedy and 347.8 sampled without drafts, 587.5 and 543.4 with automatic drafts. Every run with drafts, of both models, wrote the text of the same run without drafts on all 17 prompts.

With the table read from this host's disk, as the engine does by default, decoding waited for the
table's reads: all prompts without drafts 283.9 tok/s greedy and 281.4 sampled, with automatic
drafts 403.3 and 391.1 (UD-Q4_K_M 259.9, 256.3, 382.1 and 361.8 in the same run). Every run with
drafts wrote the text of the same run without them.

One cold prompt of 4,096 and of 64,000 tokens (WikiText, a summary of 256 tokens, automatic drafts,
`--max-context 70000`, BF16 KV):

| Table | Weights | Prompt tokens | Time to first token, s | Prompt, tok/s | Decode, tok/s |
|---|---|---:|---:|---:|---:|
| in RAM | Uncensored DealignAI Q4_K_M | 4,096 | 0.25 | 16,320 | 574.2 |
|  |  | 64,000 | 3.72 | 17,289 | 571.2 |
| on disk | Uncensored DealignAI Q4_K_M | 4,096 | 2.44 | 1,683 | 381.6 |
|  |  | 64,000 | 31.56 | 2,029 | 335.6 |
|  | UD-Q4_K_M | 4,096 | 2.48 | 1,651 | 346.4 |
|  |  | 64,000 | 29.13 | 2,198 | 357.7 |

The code prompt without drafts decoded at 276.3 tok/s with the experts on the GPU, 215.2 in host
memory and 73.5 on disk (its first run after start), the table on disk.

**The MTP head.** The same artifact with DealignAI's MTP block (block 40 of its MTP GGUF) ran the 17
prompts with the table on disk. Automatic drafting, greedy and sampled: 400.3 and 387.5 tok/s with
DealignAI's block, 403.0 and 395.6 with fussraider's head; three drafts at the floor 0.5: 377.4 and
371.1 against 393.3 and 381.1. DealignAI's block was faster on greedy reasoning (508.0 against
496.0), greedy long prompts (350.9 against 324.5) and sampled code (455.7 against 441.8). The file
has the tuned head.

### UD-Q8_K_XL

Unsloth's UD-Q8_K_XL (revision `3260a77d`) converted with the [GGUF recipe](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-unsloths-ggufs)
and its MTP block: Q8_0 routed experts, BF16 shared experts and BF16 routed experts in the MTP
block. It is not published. Checks on 2x A100-SXM4-80GB (RunPod, 400 W, the default limit; driver
595.112.07, CUDA 13.4.3, the build for `75;80;86;89;120a`, 2026-12-10), the Q8_0 table, BF16 KV,
one run per cell. The published Q8_0 artifact, whose shared experts are Q8_0 blocks, is the
baseline, with the same build and with release 2026-12-10.1. Perplexity ran with an earlier build,
before the MTP placement described below and the A100's 15 newer [profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) keys:

| Check | UD-Q8_K_XL | Q8_0 |
|---|---|---|
| `ninfer-perplexity`, the first 40 KB of `wikitext/00.txt` (9,234 targets, context 4,096, stride 2,048), experts on the GPU | 6.508296 | 6.513860, the release's windows exactly |
| The same with experts in host memory, on disk, in host memory with half of the decode misses on the CPU, and over two pipeline stages | 6.508296 in all four, the same windows | not run |
| The same over two tensor-parallel GPUs | 6.512862 | 6.523983, the release's windows exactly |
| Mean NLL of the 10 NInfer windows that match `llama-perplexity -c 4096` chunks (2ed8d09, the same GGUF and the Q8_0 table) over the first 200 KB | 1.8645 in both engines (perplexity 6.4527 and 6.4529); the windows differ by −0.0067 to +0.0051 nats, NInfer higher in 4 of 10 | not run |

Greedy decoding of 256 tokens after the first 6,000 bytes of `wikitext/00.txt` and a request for a
five-sentence summary, tokens a round in parentheses:

| Placement | Drafts | UD-Q8_K_XL, tok/s | Q8_0, tok/s |
|---|---|---:|---:|
| One GPU | none | 137.8 | 150.9 |
|  | MTP, 2 drafts, and context lookup (then automatic) | 233.5 (2.36) | 268.7 (2.49) |
|  | MTP, 3 drafts | 256.4 (2.89) | 294.1 (3.04) |
| Experts in host memory | none | 120.6 | not run |
|  | MTP, 3 drafts, and context lookup (then automatic) | 247.9 (2.85) | 275.1 (3.00) |
|  | the same, half of the decode misses on the CPU | 248.2 (2.85) | not run |
|  | MTP, 3 drafts | 250.6 (2.89) | not run |
| Experts on disk | none, the automatic choice | 91.5 | not run |
|  | MTP, 3 drafts | 174.7 (2.89) | not run |
| Two tensor-parallel GPUs | none, the automatic choice | 156.6 | not run |
|  | MTP, 3 drafts | 306.6 (3.10) | not run |

Weights on the GPU without and with the MTP block: 35.9 and 37.8 GiB on one GPU (Q8_0: 34.7 and
35.8), 4.07 and 5.93 GiB with experts in host memory or on disk (Q8_0 in host memory: 3.15 with
it), 18.9 and 20.8 GiB on the first tensor-parallel GPU. The prompt ran at 7.25k tok/s on one GPU
(Q8_0: 5.83k), 0.94k-0.99k with experts in host memory, 0.69k-0.77k on disk and 7.82k-8.11k over
two GPUs. Every form on one GPU, with any placement, wrote the text of decoding without drafts, as
the earlier build did; every tensor-parallel form wrote the text of its own decoding without
drafts, which differs from one GPU's, as the perplexities do. Q8_0 wrote one text in every form,
the release's too.

Interleaved runs, one text in each set: Q8_0 with the earlier build against the release, 263.8,
263.9 and 264.9 tok/s against 264.6, 263.2 and 264.2 automatic, 287.2, 285.7 and 286.9 against
287.1, 287.1 and 286.8 with MTP's 3 drafts; UD-Q8_K_XL with MTP's 3 drafts, the table's build
against the earlier one, 256.2, 256.1 and 256.1 against 253.5, 252.6 and 253.3. Between those two
builds only the A100's profile keys and the MTP placement changed, and the placement does not apply
to experts on the GPU. Against the release, the table's build decoded Q8_0 at 275.1 against 267.3
tok/s in host memory and 294.1 against 287.2 with MTP's 3 drafts, one run each.

Decoding without drafts is 9% slower than Q8_0's: the GGUF expert kernels run a Q8_0 shared expert
in the routed call, and a BF16 one runs as three products after it. With experts in host memory or
on disk, the MTP block's BF16 routed experts stay on the GPU (1.5 GiB of its 1.86).

### An NVFP4 checkpoint

[satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated)
(revision `8e30b0d5`) is Integral-Inference's ModelOpt NVFP4 quantization of the release with seven
BF16 attention output matrices edited; its card states that the routed experts, the MTP block and
the table are that quantization's byte for byte. Both [recipes](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint)
converted it against the stock Q8_0 table with the Vision tower, the MTP block and the proposal
head ([published](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all)),
on one RTX 5090 (32 GB, 600 W, its default limit; driver 595.99.02, Ryzen 9 9950X3D, PCIe 5.0
x16, CUDA 13.4.3, the build for `75;80;86;89;120a`, 2026-12-06). Perplexity is `ninfer-perplexity
--kv-dtype int8` at its default window (context 4,096, stride 2,048) with the published Q8_0 table.
It scores through prompt calls, so it does not cover the tensor-core decode form; the Op test and
the decoded text do:

| Check | BF16 hyper-connection matrices | HC8 |
|---|---|---|
| Artifact; weights on the GPU, GiB | 21.77; 20.9, 21.7 with the Vision tower | 21.46; 20.6, 21.4 |
| Perplexity, the first 40,000 bytes of `wikitext/00.txt` (9,234 targets) | 6.578590 | 6.648882 (+1.07%), also with the experts in host memory and on disk, and in master's build |
| The same with `--nvfp4-w4a8-int` (`q8_1` activations in prompt calls) | 6.580136 | 6.594924 (+0.22%) |
| All of `wikitext/00.txt` (277,332 bytes, 65,304 targets) | 6.628523 | 6.638649 (+0.15%) |
| The same with `--nvfp4-w4a8-int` | 6.597911 | 6.597019 (−0.01%) |
| The first 40,000 bytes of `wikitext/01.txt` (9,282 targets) | 5.165528 | 5.147554 (−0.35%) |
| Chat at effort `low` and with thinking off, a train from 9:40 to 13:05 | "3 hours and 25 minutes" | the same |
| Vision, `examples/cli/messages/image_chart.json`, thinking off | NIFER VISION 731 / 3 / left | the same |

`ninfer_moe_experts_gguf_test` passes on this card and on an RTX A6000: the tensor-core products of
routed NVFP4 experts with multipliers against the FP64 oracle of the stored values (rms 1.69e-3 at
one token and at three), and CPU threads' products equal to the integer kernels' in every output.

Over 65,304 targets HC8 costs 0.15% of perplexity under the RTX 50 series' NVFP4 activations and
nothing under `q8_1` activations; samples of 9,000 targets move by −0.35% to +1.07%, more than the
difference they would measure. HC8 is a rounding of the checkpoint's matrices, so the recipe that
keeps BF16 is the default, and HC8 is the faster one (the table below). NVFP4 activations in prompt
calls, the [default](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products) of that series, cost this model 0.46% with BF16 matrices and
0.63% with HC8 (6.628523 against 6.597911, 6.638649 against 6.597019) and scored 12% faster in this
run (4,821.1 against 4,300.8 tok/s; 3.4% in an earlier one, 4,870.8 against 4,709.0). The stock
model's UD-IQ4_XS scores 6.504584 on the 40,000 bytes with its IQ4_NL table, the experts on the
device, in host memory and on disk.

Converted against the checkpoint's own table (`--source ngram=` the checkpoint) and run with it, the
conversions score 6.612010 and 6.638036 on the 40,000 bytes, 6.634631 and 6.644440 on all of
`00.txt` (6.593321 and 6.594853 with `--nvfp4-w4a8-int`) and 5.153834 and 5.188980 on `01.txt`:
within 0.1% of the stock Q8_0 table over 65,304 targets, and up to 0.8% from it in either direction
over 9,000. HC8 with the stock IQ4_NL table scored 6.600222 on the 40,000 bytes. In the vision
check HC8 with the checkpoint's table placed the blue square on the right, the one wrong
answer of these checks; the BF16 conversion with that table, and both with the stock table, place it
on the left.

The [two-turn coding chat](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-5090) on the same card with the Q8_0 table, tok/s of
its first and second turn. "Before" is master on the same artifacts, which runs these banks on the
integer kernels one bank pass at a time:

| Conversion | Experts | Drafts | Before | Now |
|---|---|---|---:|---:|
| BF16 hyper-connection matrices | on the GPU | none | 204.5 / 204.2 | 319.2 / 318.4 |
|  |  | automatic MTP | 359.7 / 324.8 | 509.0 / 449.0 |
| HC8 | on the GPU | none | 210.5 / 210.1 | 337.9 / 336.7 |
|  |  | automatic MTP | 361.8 / 314.4 | 524.4 / 503.0 |
|  | on the GPU, `--nvfp4-w4a8-int` | none | as above | 312.0 / 311.9 |
|  |  | automatic MTP | as above | 496.8 / 480.0 |
|  | in host memory | none | not run | 260.0 / 262.8 |
|  |  | automatic MTP | not run | 430.0 / 414.3 |
|  | on disk | none | not run | 235.9 / 235.0 |

The drafted rounds with device experts kept 151-154 of 202-206 drafts in the first turn and 138-147
of 219-224 in the second (master: 151-153 of 203-205, 133-141 of 223-226); with host experts, which
draft three tokens a round, 155 of 253 and 148 of 271. In an earlier series against the
checkpoint's table an HC8 conversion with a proposal head of 32,768 rows (`--proposal-rows`)
drafted at 532.5 and 493.8 tok/s against 513.4 and 478.7 with the default 131,072 rows, the one
[measured on the RTX 3090](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-3090), and the BF16 conversion without a proposal head
at 472.7 and 401.4 against 509.6 and 450.5 with it.

On an RTX A6000 (48 GB, 300 W of 300 W, driver 595.99.02, `--no-ngram-table`; HC8 with the
32,768-row head) the chat decoded at 135.1 and 134.9 tok/s without drafts against 117.4 and 117.2
before (+15%). With automatic MTP it decoded at 166.5 and 174.8 against 153.4 and 158.5, and at
176.2 and 181.2 with `--nvfp4-w4a8-int`: the tensor-core round is shorter there (10.32 and 10.61 ms
against 10.84 and 10.70), but the text it wrote kept fewer drafts in the first turn (107 of 272
against 122 of 293).

On older cards than the RTX 50 series the experts' codes decode two to a 32-bit operation, and a
rank of tensor parallelism takes the same tensor-core experts and reads its shares of a layer's Q8
projections in one launch. Two A40s (48 GB, 300 W, 2026-12-07), HC8, the same chat, the build before
and now:

| Cards | Drafts | Before | Now |
|---|---|---:|---:|
| one A40 | none | 125.6 / 125.4 | 137.0 / 136.7 |
|  | automatic MTP | 228.7 / 211.5 | 247.1 / 235.2 |
|  | DFlash2 | 313.7 / 225.9 | 333.9 / 290.0 |
| two A40s, `--tensor-parallel` | none | 144.2 / 144.2 | 159.7 / 159.7 |
|  | DFlash2 | 291.8 / 211.0 | 344.7 / 261.0 |

HC8 on one 24 GB card, 14 prompts of 400 greedy tokens, two passes of each build in turn:

| Card | Drafts | Before | Now |
|---|---|---:|---:|
| RTX 3090 | none | 142.4, 147.3 | 155.3, 162.4 |
|  | automatic MTP | 198.8, 202.3 | 219.7, 226.8 |
| RTX 4090 | none | 236.0, 235.9 | 250.3, 249.5 |
|  | automatic MTP | 332.1, 332.5 | 346.4, 348.0 |

The text is not the earlier build's, because the sums add up in another order; on these cards it is
the same with and without drafts. An RTX 5090 keeps its expert kernels and its answers: over 14
prompts of 400 greedy tokens it decoded at 430.8 tok/s before and 431.4 now without drafts, and at
544.7 to 578.7 and 558.3 to 575.7 in three runs each with automatic MTP.

On these conversions a run's text depends on its form: with drafts or without, on tensor cores or
on the integer kernels, with device or host experts. Host and disk experts wrote the same text in
both turns; the other forms agreed in some turns and parted in others. The tensor cores' sums
differ from the integer kernels', and the Q8 projections' sums differ with a call's width
([Speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)); where host experts and the device's integer
kernels part at one token was not traced. Master does the same on these artifacts. The GGUF
conversions wrote the same tokens in every form.

Not checked: the refusal rate and the KL divergence that the checkpoint's card reports (four
borderline prompts with thinking off were answered where the stock UD-IQ4_XS refused all four,
which shows that the edit survives the Q8 rounding of its seven matrices and measures no rate);
perplexity or token agreement against the checkpoint in another engine; video; the BF16 conversion
on several GPUs and on a 24 GB card, and the Vision tower on a 24 GB card; the unedited
checkpoint
([Integral-Inference/Qwen4-35B-A3B-NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4),
which this one edits, has the same layout); these checks on cards other than these two.

HC8 ran later on an RTX 4090 and an RTX 3090 (24 GB) with every expert on the GPU, a context of
16,384 and no Vision tower: 19.6 GiB of weights without drafts, with 1.39 and 1.54 GiB of the card
left free, and 20.6 GiB with the MTP block, with 984 MiB left free on the RTX 3090.
[Weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead) has its speeds there, in pipeline stages and under tensor
parallelism.

### NVIDIA's NVFP4

[nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (revision `8e5a3e90`)
is NVIDIA's ModelOpt quantization of the release: its routed experts are NVFP4, its n-gram table FP8, the rest BF16. The
[recipes](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint) of the checkpoint above convert it unchanged, here against the stock BF16 table
and with two replacements ([published](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-NInfer-all)): fussraider's tuned MTP head in place of the
checkpoint's block, which is Qwen's first one, and OceanZ's DFlash2 drafter. One RTX 5090 D (32 GB, 575 W, its default limit;
driver 595.91.07, Core Ultra 7 270K Plus, PCIe 5.0 x16, CUDA 13.4, 2026-12-16), every expert on the GPU:

| Perplexity of `wikitext/00.txt` | BF16 matrices | HC8 | UD-IQ4_XS | GSQ-RCO Q4_K_S |
|---|---:|---:|---:|---:|
| 65,304 targets, INT8 KV, IQ4_NL table | 6.629401 | 6.637881 (+0.13%) | 6.551992 | not run |
| 9,234 targets, BF16 KV, BF16 table | 6.613840 | 6.655980 (+0.64%) | not run | 6.545851 |

With INT8 KV over the 9,234 targets the BF16 file scored 6.623398 with device, host and disk experts. Both files answered the
train question of the table above, read the Vision chart and ran with the loop adapter.

Decode speed over 17 prompts answered with 400-512 tokens (code, a script edit, prose in three languages, reasoning, an agent task,
documents of 3,531 and 24,525 tokens), one request, BF16 KV, a context of 49,152, the IQ4_NL table in RAM, harmonic mean, tok/s,
greedy / sampled (temperature 1, top-p 0.95, top-k 20):

| Drafts | BF16 matrices | HC8 | UD-IQ4_XS | GSQ-RCO Q4_K_S |
|---|---:|---:|---:|---:|
| none | 403.6 / 400.9 | 445.8 / 439.7 | 396.1 / 393.8 | 371.2 / 369.0 |
| automatic | 670.3 / 645.0 | 709.9 / 678.9 | 643.5 / 614.0 | 620.5 / 599.2 |
| MTP, 3 drafts, floor 0.5 | 653.5 / 616.3 | 689.3 / 653.2 | 608.1 / 575.4 | 605.9 / 575.0 |
| DFlash2, 6 drafts, floor 0.6 | 642.8 / 624.0 | 681.8 / 647.4 | — | 590.6 / 557.7 |

The MTP block decides most of the drafted speed. With automatic drafts and the BF16 matrices the checkpoint's own block decoded at
605.4 / 589.9 tok/s, Qwen's block of 2026-12-07 at 669.9 / 651.0 and fussraider's head at 670.3 / 645.0; with three drafts they decoded at
573.1 / 550.6, 644.5 / 606.2 and 653.5 / 616.3. With 24,050 MiB left free on the card and a context of 16,384 the BF16 file
started with 1.06 GiB free without drafts, 446 MiB with automatic drafts and 280 MiB with the Vision tower as well; no 24 GB card ran it.
Not checked: the scores of NVIDIA's card, several GPUs, video.

## Checks on a synthetic checkpoint

Before the release, the code was checked on a synthetic checkpoint of its geometry.
[`qwen4_synthetic.py`](../tools/reference/qwen4_synthetic.py) `--model a3b` writes a safetensors
checkpoint of the geometry above with seeded random weights from Flash-Next's config
(`tests/fixtures/qwen4_exp`): PLE on layer 1, 256 experts, the MTP block. The checks below ran on
eight of its 40 layers (Gated DeltaNet in layers 0-2 and 4-6, QSA in 3 and 7; 17 GB of BF16).

```bash
python3.11 -m tools.reference.qwen4_synthetic --model a3b --layers 8 --out models/a3b-synth \
  --tokenizer models/Qwen3.6-35B-A3B
python3.11 -m tools.convert --model models/a3b-synth --recipe qwen3_8_flash_next \
  --components text,mtp,ngram --source ngram=models/a3b-synth --out models/a3b-synth.ninfer
```

Results on two RTX 3090s at 350 W, their default limit (driver 580.178.04, CUDA 13.4.3, the build
for `75;80;86;89;120a`, 2026-12-01):

| Check | Result |
|---|---|
| Op and model tests at the A3B geometry against their FP64 oracles: the router, the native, GGUF and CPU experts, expert misses, hyper-connections, PLE injection, sparse attention with groups of eight, the indexer | pass; on 2026-11-30, before the n-gram rows took 128 values, also on an RTX 5060 Ti (180 W of 180 W, driver 580.159.03) and an RTX 2080 Ti (250 W of 250 W) |
| A 4-layer slice (PLE on layer 1, QSA in layer 3) in BF16 against the FP64 reference (`tools.reference.qwen4_exp --compare`, prefixes of 128 and 2,112 tokens, 16 steps each) | logits relative L2 2.75-3.17e-3 and KL 0.90-1.33e-4 at 30 of 32 steps, 8.3e-3 and 3.2e-4 at two; the top-1 token differs at 2 steps (FP64 margins 0.0041 and 0.034) |
| The same slice in the `qwen3_8_flash_next` recipe | relative L2 2.58-2.95e-2, KL 2.4-3.3e-3; top-1 differs at the first of those 2 steps |
| `ninfer_qwen4_exp_generate_real`, the 8-layer artifact on one GPU and as two stages | pass |
| `ninfer-perplexity`, 1,900 tokens of wikitext, `qwen3_8_flash_next` | mean NLL 16.062116-16.062979 over `bf16`, `bf16p`, `fp16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `rk4v4` and `rk8v4`; `bf16` 16.062581, and `bf16p`, host experts, host experts with a CPU share of 0.5 and two stages equal to it |
| The same in `qwen3_8_flash_next_q8`, `bf16` | 16.062481 with experts on the device, on the host, on disk and on the host with a CPU share of 0.5, and as two stages; 16.063116 with tensor parallelism over both cards |
| `ninfer`, `qwen3_8_flash_next_q8`, a 2,765-token prompt | completes with tensor parallelism and MTP over both cards, and with disk experts |
| `ninfer_qwen4_exp_engine_real`, `qwen3_8_flash_next_q8` as two stages, MTP with 1, 4, 8 and 15 drafts | pass except the check that needs a trained model (below); a restarted Engine resumes from the 700-token prefix its disk tier kept; with tensor parallelism the first token of a three-chunk prompt is the two stages' |
| `ninfer-serve` with the context cache, a 1,574-token prompt three times | 1,557 and 1,567 prompt tokens reused |

At the two steps whose top-1 token differs, the logits' error is that of the other steps, and no
router ranks its eighth and ninth experts closer than 7.9e-3 of the mean of its top eight logits
(the median over all positions is 3.7e-3): the two tokens are near a tie in the logits themselves.
The two steps of 8.3e-3 are the same token after both prefixes; there layer 0's router ranks those
experts 1.3e-4 apart, a near tie consistent with the engine routing that token to another expert
than the reference does, which these checks do not prove.

Random weights do not check what a trained model does: the MTP block's drafts are not accepted
there (0 of 186 in the `ninfer` run with tensor parallelism), and the reference never draws its EOS
token in 256 tokens (`the default EOS token actually terminates the reference` fails). The release's
drafts and speed are in [Checks on the release](#checks-on-the-release).
