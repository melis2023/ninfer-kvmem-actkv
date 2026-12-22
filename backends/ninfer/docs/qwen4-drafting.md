# Qwen4 drafting

For one request on RTX 4090 and 5090, compare [MTP on UD-IQ4_XS](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-ud-iq4_xs-draft-settings)
and [MTP and DFlash2 on GSQ-RCO IQ2_S](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-iq2_s-draft-settings).
Each sweep lists the draft limit and confidence floor for IQ4_NL in RAM and BF16 on disk.
With either table, six DFlash2 drafts led the IQ2_S median at 512 tokens and six MTP drafts
led at 32,768. Use [BF16 for quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).
The tests below also cover DMTP and automatic drafting.

[Return to Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html)

## Drafted rounds

A round with drafts verifies two to eight tokens at once, and its kernels, its waits and its drafter
decide how much of the drafts' gain is left. For one request on one GPU that holds every expert:

- **The next drafts follow the verification on the device.** The round's acceptance writes the run
  of tokens it licenses to device memory, and the next round's drafts start from it there, so the
  host waits once a round instead of after the verification and again after the drafts. The MTP
  block runs the cells of the run and then its steps as one CUDA Graph; the DFlash2 and DSpine
  drafters take the run's features into their ring and draft one block (the DSpine form has not
  run). What the host then keeps can be shorter (a stop string, a budget): the drafts are then made
  again from the last kept token. `--adaptive-mtp`, which chooses a width between the rounds,
  several requests ([DFlash2 drafting](#dflash2-drafting)), host or disk experts, several devices
  and the rounds of a context lookup wider than the drafter's keep the separate steps.
- **Text tokens beside the proposal head.** A proposal head lists frequent tokens, so it could never
  draft the rare ones that a text repeats (names, identifiers). The drafts now also score the last
  512 tokens of the running requests' texts that the head does not list, each with its row of the
  whole head in BF16. DFlash2 therefore drafts through the stored proposal head too
  ([DFlash2 drafting](#dflash2-drafting)). Tensor parallelism has no such rows.
- **N-gram rows beside the first layers.** A call of up to eight tokens embeds and projects its
  n-gram rows on the side stream while the layers before the PLE layer run. At startup a thread
  reads the table into the OS page cache ([the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)):
  with a cold cache the chat below decoded 6-7% slower.
- **Verification kernels.** The sparse attention of up to eight queries splits each query's blocks
  over several thread blocks and merges their softmaxes, which also apply the output gate; its
  query and key norms, rotation and KV append are one launch; the indexer's chain runs beside the
  projections. The hyper-connection read is two launches of clusters of four blocks on Blackwell
  cards, except at the widths where a card's [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated)
  names the three launches of older cards, and reads Q8_0 rows directly elsewhere. The recurrence's four row sums take six shuffles
  instead of twenty, and a verification's records are written from the staged inputs. Q8 projections
  that read the same input run as one launch; from five columns on Blackwell cards take them on
  tensor cores.

The sums' order changes in the attention, the hyper-connections and the Q8 projections, so greedy
text can differ from the build before, GGUF conversions included, and on Blackwell cards a Q8
projection's last bits depend on whether a call has more than four columns. The kernels pass their
FP64 oracles on an RTX 5090, an RTX 4090 and an RTX 3090. `ninfer-perplexity --context 8 --disjoint`
sends the first 40,000 bytes of `wikitext/00.txt` through these narrow calls (8,078 targets); mean
NLL before and now on the RTX 5090: 5.547730 and 5.546523 for NVFP4 HC8 with INT8 KV, 5.547035 and
5.548030 with BF16 KV, 5.504427 and 5.503541 for GSQ-RCO IQ2_S. With the default windows the whole
file (65,304 targets, INT8 KV) gives 1.892538 and 1.892761 for HC8 and 1.880716 and 1.880153 for
UD-IQ4_XS.

The chat and server of [the RTX 5090 section](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-5090), every card at its default
power limit, one request, master's package before this change and the build with it (CUDA 13.4,
2026-12-07), tok/s of the first and the second turn:

| Card | Model | Experts | Drafts | Before | Now |
|---|---|---|---|---:|---:|
| RTX 5090 | NVFP4 conversion, HC8 | on the GPU | none | 382.8 / 382.1 | 438.5 / 437.8 |
|  |  |  | automatic MTP | 550.0 / 497.6 | 645.9 / 611.7 |
| RTX 5090 (second host) | NVFP4 conversion, BF16 hyper-connections | on the GPU | none | 373.4 / 373.3 | 409.4 / 409.0 |
|  |  |  | automatic MTP | 500.6 / 456.9 | 660.2 / 613.5 |
|  | UD-IQ4_XS | on the GPU | none | 365.3 / 364.6 | 397.5 / 397.2 |
|  |  |  | automatic MTP | 481.2 / 483.8 | 595.0 / 591.7 |
|  |  | in host memory | none | 289.0 / 290.8 | 310.7 / 311.5 |
|  |  |  | automatic MTP | 421.7 / 417.1 | 464.0 / 471.2 |
|  | GSQ-RCO IQ2_S | on the GPU | none | 381.2 / 379.1 | 414.5 / 413.9 |
|  |  |  | automatic MTP | 542.2 / 541.9 | 605.2 / 608.5 |
| RTX 4090 | NVFP4 conversion, HC8 | on the GPU | none | 229.2 / 228.6 | 240.3 / 238.7 |
|  |  |  | automatic MTP | 327.5 / 327.6 | 397.5 / 332.7 |
|  | GSQ-RCO IQ2_S | on the GPU | none | 276.4 / 275.7 | 291.0 / 290.2 |
|  |  |  | automatic MTP | 376.5 / 357.1 | 421.9 / 358.6 |
|  |  |  | DFlash2, 7, floor 0.5 | 511.3 / 384.7 | 608.5 / 398.3 |
| RTX 3090 | NVFP4 conversion, HC8 | on the GPU | none | 161.1 / 161.0 | 169.3 / 169.1 |
|  |  |  | automatic MTP | 255.1 / 239.1 | 274.7 / 255.3 |
|  | GSQ-RCO IQ2_S | on the GPU | none | 183.6 / 183.4 | 188.8 / 189.2 |
|  |  |  | automatic MTP | 269.7 / 237.5 | 304.8 / 291.8 |
|  |  |  | DFlash2, 7, floor 0.5 | 396.8 / 282.3 | 445.4 / 379.4 |

The cards: RTX 5090s at 600 W (driver 580.178.04, Ryzen 7 9800X3D; the second host driver
610.57.04, Core i9-14900K), an RTX 4090 at 450 W (driver 595.71.05, Threadripper PRO 3955WX) and an
RTX 3090 at 390 W (driver 595.99.02, Ryzen 9 3900X). The texts differ between the builds, and with
drafts a turn's speed follows how many of them its text keeps: on the RTX 4090 the second turns kept
136 of 250 drafts against 149 of 218 (HC8) and 121 of 215 against 139 of 213 (IQ2_S), which hides
most of the shorter rounds there.

After prompts of 6,420 and 58,932 tokens (`--max-context 131072`) HC8 decoded on the first RTX 5090
at 364.0 and 346.6 tok/s without drafts before and at 418.9 and 395.0 now, and with automatic MTP at
518.9 and 501.9 before and 647.2 and 620.5 now. On the RTX 4090 GSQ-RCO IQ2_S went from 263.0 and
251.5 to 278.2 and 264.8 without drafts and from 361.7 and 344.5 to 424.3 and 406.6 with them.

Parallel chat requests of 256 tokens on the second RTX 5090 (`--max-concurrency 8 --max-context
4096`), the steady tok/s of all requests together, one pass:

| Requests | HC8, no drafts | HC8, `--spec mtp --draft-tokens 2` | GSQ-RCO IQ2_S, the same drafts |
|---:|---:|---:|---:|
| 1 | 394.5 → 451.1 | 410.2 → not measured | 434.4 → 506.5 |
| 2 | 509.1 → 564.6 | 537.6 → 633.1 | 559.6 → 580.0 |
| 4 | 677.4 → 764.9 | 519.3 → 566.1 | 566.2 → 605.3 |
| 8 | 878.0 → 1,041.9 | 660.7 → 739.1 | 718.7 → 761.4 |

The other models of the changed kernels on the same cards:
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#drafted-rounds) with host experts; Qwen3.8-27B in GSQ-RCO
IQ3_S, whose recurrence kernels changed, writes the tokens of the build before, without drafts at
120.6 tok/s in both builds and with `--spec mtp --draft-tokens 3` at 253.7 / 256.4 before and 255.1 /
258.0 now on the RTX 5090.

Tried and not used: choosing MTP or DFlash2 round by round (4.6% over MTP at best, before the 3-4%
that keeping both drafters' states costs); a proposal head of 32,768 rows without the text tokens
(590 tok/s over 14 prompts against 591 with the whole head and 605 with them, DFlash2); tensor cores
for Q8 projections of every width (4-5% slower without drafts); one launch for the Gated DeltaNet
convolution, gates and recurrence; one split of L1 and shared memory for every kernel of the step
(2.5-9% slower).

Not measured: Blackwell cards other than the RTX 5090, Turing and Volta cards, tensor parallelism
and pipeline stages, dense Qwen4, Edge0, and disk experts with this build.

## DMTP drafting

Use the [BF16 DMTP overlay](https://huggingface.co/WaveCut/Qwen4-35B-A3B-DMTP-NInfer-all)
with a target that includes its MTP block. Keep the target and its n-gram table as they are.
To convert the [original checkpoint](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)
yourself, use the [DMTP recipe](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#qwen4-dmtp-companion).

```sh
hf download WaveCut/Qwen4-35B-A3B-DMTP-NInfer-all \
  Qwen4-35B-A3B-DMTP-BF16-ninfer-v3.ninfer --local-dir models

ninfer-serve models/qwen4.ninfer --ngram-table models/table.ninfer \
  --spec dmtp --draft-model models/Qwen4-35B-A3B-DMTP-BF16-ninfer-v3.ninfer \
  --max-context 8192 --max-concurrency 1
```

The same options work with the CLI. The target's MTP block proposes the first token. DMTP
uses its hidden vector, the anchor and the first proposal to predict up to six more tokens.
The target verifies the chain with the request's sampling rules. Only committed tokens enter
the drafter's history. A rejected proposal never becomes context. `--draft-tokens` counts
the first proposal and the continuation together. It accepts 2 through 7 and defaults to 7.
For concurrent requests the verifier keeps anchors and proposals within eight columns.
Two active requests get up to three drafts each, three or four get the MTP token alone,
and five or more decode normally until fewer remain. A short chain with a continuation
still runs the eight-column block. It scores fewer columns and reduces target verification
work. For a single draft use `--spec mtp --draft-tokens 1`.

This companion requires the four-stream 40-layer target with the full 248,320-token
vocabulary, device embeddings, the full output head and one GPU. Use text input, up to eight
requests and at most 262,144 context positions. Omit Vision, loop adapters, copy drafting,
adaptive widths and draft confidence thresholds. The engine never selects DMTP automatically.

The companion adds 717,714,432 bytes of BF16 weights. Each sequence keeps four sliding
layers with 2,048 previous positions each and one full-history layer. Each position per
layer takes 2,048 bytes. At 32,768 positions the companion KV uses 80 MiB per sequence
before snapshots and workspace. Prefix images include the companion's identity. Different
companions cannot reuse one another's images.

Start with one request. Compare against `--spec mtp --draft-tokens 2` on your own prompts.
A long run of accepted proposals can pay for the extra block. When the target regularly
rejects its early proposals, MTP alone can be faster. The server reports accepted and
proposed tokens per request. Include prompt time in the comparison, especially for short
answers. The batch gate can choose an ordinary step when it measures higher throughput.

## DFlash2 drafting

RadixArk's [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), an
SGLang release of BF16 safetensors (790 MB), drafts a block of tokens from the features of five of
the model's layers ([the drafter](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html#qwen4-35b-a3b)). The GSQ-RCO artifacts carry
it, and QUASAR IQ2_S [a drafter trained on from it](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#quasar-iq2_s); `attach_dflash2.py` appends it
to the others:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
python3.11 -m scripts.pods.attach_dflash2 \
  --base models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
  --safetensors models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --config models/Qwen4-35B-A3B-Dflash2/config.json \
  --source repo=RadixArk/Qwen4-35B-A3B-Dflash2 \
  --output models/Qwen4-35B-A3B-UD-IQ4_XS-dflash2-ninfer-v3.ninfer
```

The drafter keeps its BF16 words; `--matrix-format q8_0` stores its projections as Q8_0 blocks,
251 MB less in the artifact and on the GPU. Its two selector codebooks (0.24 GiB in BF16) stay
in mapped host memory with either format. Without `--spec`
the engine still drafts with the MTP block; `--spec dflash2 --draft-tokens 4 --draft-min-p 0.7`
drafts with RadixArk's drafter (up to seven tokens a round), which pays on math and code; on greedy
prose it ran from 0.89 to 1.09 times as fast as the block, depending on the prompt, the card and the
artifact, and it loses on sampled prose and, with device experts, on prompts of 3,965 to 65,130
tokens ([prompt length](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#prompt-length)), so the block keeps the default.

`--matrix-format q4_0` stores the projections as Q4_0 blocks, 134 MB less than Q8_0, for cards
short of memory. On an RTX 3060 12 GB (170 W, driver 580.95.05, 2026-12-12) with UD-IQ1_S, the
IQ4_NL table read from its file, BF16 KV and a context of 8,192, `--spec dflash2 --draft-tokens 4
--draft-min-p 0.7`, 384 tokens of the code, explanation and story prompts greedy and the story at
temperature 0.7 (seed 5), twice each, Q4_0 left 881 MiB free after startup against Q8_0's 753 and
decoded 200.5, 143.0, 104.7 and 120.3 tok/s against 195.9, 145.3, 102.0 and 118.6 (+1.2% in sum;
the explanation 1.6% slower, its rounds keeping 196 of 748 drafts against 204 of 716), with the same
tokens.

One RTX 3090 (350 W, CUDA 13.4.3, 2026-12-04), UD-IQ4_XS with the IQ4_NL table, BF16 KV and a
context of 8,192, one run per cell: AIME 2026 problem 1
(`examples/cli/messages/long_decode_aime26_01.json`) with thinking, the repository's code and prose
prompts without thinking (256 tokens) and with thinking (512 tokens), greedy except sampled prose
at the release's settings. Tok/s, with the tokens a round kept:

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---:|---:|---:|---:|---:|---:|
| none | 165.1 | 165.2 | 164.4 | 162.7 | 162.3 | 161.6 |
| MTP, 2, floor 0.5 | 271.0 (2.66) | 241.8 (2.33) | 198.7 (1.81) | 235.3 (2.19) | 209.9 (1.92) | 193.8 (1.76) |
| DFlash2 BF16, 4, floor 0.7 | 326.8 (4.09) | 257.3 (3.00) | 175.2 (1.75) | 217.2 (2.33) | 199.1 (2.08) | 178.4 (1.80) |
| DFlash2 Q8_0, 4, floor 0.7 | 332.7 (4.12) | 258.6 (3.02) | 176.7 (1.72) | 225.0 (2.38) | 205.9 (2.09) | 182.6 (1.80) |
| DFlash2 Q8_0, 6, floor 0.6 | 372.2 (5.21) | 254.3 (3.30) | 171.0 (1.73) | 226.0 (2.57) | 210.7 (2.29) | 179.2 (1.83) |
| DFlash2 Q8_0, 7, floor 0.5 | 372.2 (5.68) | 247.8 (3.43) | 167.9 (1.78) | not run | not run | not run |
| DFlash2 BF16, 7, floor 0.5 | 352.4 (5.62) | 239.2 (3.43) | 161.0 (1.81) | not run | not run | not run |

With the experts in host memory (`--expert-residency host`; the AIME and greedy prompts):

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking |
|---|---:|---:|---:|---:|
| none | 142.6 | 135.7 | 139.2 | 141.4 |
| MTP, 3, floor 0.5 (automatic) | 246.3 (2.95) | 193.9 (2.37) | 174.2 (1.86) | 205.4 (2.24) |
| DFlash2 BF16, 4, floor 0.7 | 302.2 (4.09) | 224.8 (3.00) | 159.7 (1.75) | 201.3 (2.33) |
| DFlash2 Q8_0, 4, floor 0.7 | 310.2 (4.12) | 225.9 (3.02) | 163.4 (1.72) | 208.5 (2.38) |

Every greedy run wrote the tokens of the same prompt without drafts. Drafting one token less, five
drafts at floors 0.5 and 0.6 decoded AIME at 353.9-356.1 tok/s, code at 246.4-252.3 and prose at
171.7-174.5. Seven drafts without a floor were slower than with the floor 0.5 on every prompt
(greedy prose 113.2-116.1 tok/s). The n-gram lookup (`--lookup-ngram 3`, proposing as many tokens as
the drafter: `--lookup-draft-tokens 2` or `4`) beside the MTP block or four DFlash2 drafts was
2-11% slower on AIME and code and within 1.6% on prose.

The release of 2026-12-05 on an RTX 5090 (575 W) and an RTX 3090 (390 W, PCIe 3.0 x16), driver
615.71.09 with the [P0 memory profile](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#geforce-memory-clocks), Q8_0 projections, BF16 KV and
a context of 16,384, `ninfer-serve` with one request at a time, one run per cell, 2026-12-06: the
code and prose prompts of `scripts/pods/serve_ab.py` without and with thinking, an AIME 2006 problem
(ordered pairs summing to 1,000 without a zero digit) with thinking, greedy, and the prose prompt at
the release's sampling (seed 7), up to 512 tokens. Prose ended at 340, 323 and 302 tokens, sampled
prose at 317, 364 and 254. Automatic drafting was then the MTP block's two drafts at the floor 0.5 beside
the context lookup. Tok/s:

| Card, artifact | Drafts | Code | Prose | Code, thinking | Prose, thinking | AIME, thinking | Sampled prose |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 5090, UD-Q4_K_M | automatic (MTP) | 414.9 | 358.2 | 384.0 | 369.1 | 419.9 | 355.7 |
| | DFlash2, 4, floor 0.7 | 511.9 | 373.1 | 426.6 | 397.2 | 531.6 | 350.9 |
| | DFlash2, 6, floor 0.6 | 557.1 | 371.0 | 436.2 | 394.5 | 573.2 | 351.4 |
| | DFlash2, 7, floor 0.5 | 532.8 | 362.3 | 435.2 | 386.9 | 589.3 | 343.8 |
| RTX 3090, UD-IQ4_XS | automatic (MTP) | 261.0 | 227.1 | 243.6 | 225.3 | 255.1 | 230.4 |
| | DFlash2, 4, floor 0.7 | 291.0 | 228.6 | 276.6 | 231.6 | 301.5 | 220.4 |
| | DFlash2, 6, floor 0.6 | 301.7 | 226.8 | 272.7 | 228.2 | 307.0 | 213.5 |
| RTX 3090, UD-IQ1_S | automatic (MTP) | 244.0 | 228.4 | 246.2 | 227.4 | 250.7 | 219.1 |
| | DFlash2, 4, floor 0.7 | 293.6 | 242.7 | 293.0 | 248.5 | 309.2 | 226.1 |
| | DFlash2, 6, floor 0.6 | 322.8 | 248.5 | 298.4 | 243.9 | 323.1 | 220.3 |

On these short prompts six drafts at the floor 0.6 decoded the greedy workloads 1.04-1.37 times as
fast as the block on the RTX 5090 and 0.999-1.20 times on the RTX 3090 with UD-IQ4_XS, sampled prose
0.99 and 0.93 times. The [prompt-length](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#prompt-length) runs put four DFlash2 drafts behind the
block from 3,965 to 65,130 tokens with device experts on all four cards, so the engine keeps the
block without `--spec`.

With the MTP block of 2026-12-07 the comparison holds on agent-like and long prompts. GSQ-RCO IQ3_S
(which carries the Q8_0 drafter), the BF16 table in RAM, INT8 KV and a context of 262,144 on an RTX
4090 (450 W, driver 595.112.07) and an RTX 5090 (575 W, driver 595.112.13), 2026-12-12, greedy,
thinking off: a code prompt, an explanation and a short Russian story (384 tokens, two runs), the
edit of a 3,248-token script that renames three identifiers (3,205 tokens) and a five-sentence
summary of 126,811 tokens of WikiText, cold and then from the context cache. Tok/s:

| Card | Drafts | Code | Explanation | Story | Script edit | Summary 127K |
|---|---|---:|---:|---:|---:|---:|
| RTX 4090 | none | 267.3, 268.2 | 268.5, 268.5 | 268.4, 268.4 | 262.4 | 239.7, 239.6 |
| | MTP, 2 drafts, and lookup (then automatic) | 391.0, 384.4 | 363.0, 366.8 | 322.2, 323.8 | 1,059.8 | 323.9, 325.0 |
| | DFlash2, 4, floor 0.7 | 492.8, 508.3 | 372.9, 373.1 | 256.5, 257.5 | 526.9 | 290.4, 284.4 |
| | DFlash2, 4, floor 0.7, and lookup 8 | 417.7, 365.4 | 371.4, 373.1 | 257.0, 255.7 | 884.4 | 287.6, 288.2 |
| RTX 5090 | none | 337.4, 381.1 | 330.8, 381.6 | 339.8, 381.0 | 370.5 | 331.0, 336.9 |
| | MTP, 2 drafts, and lookup (then automatic) | 519.6, 503.0 | 519.2, 523.1 | 471.6, 468.9 | 1,353.8 | 493.3, 490.1 |
| | DFlash2, 4, floor 0.7 | 723.2, 530.8 | 545.9, 554.3 | 362.0, 362.9 | 790.3 | 406.4, 414.1 |
| | DFlash2, 4, floor 0.7, and lookup 8 | 545.0, 492.5 | 541.8, 553.8 | 359.6, 356.6 | 1,377.1 | 398.2, 397.9 |

Against the automatic drafting, DFlash2 decoded code 1.29 (RTX 4090) and 1.23 (RTX 5090) times as
fast on average and explanations 1.02 and 1.06 times, but the story 0.80 and 0.77 times, the script
edit 0.50 and 0.58 times and the long summary 0.89 and 0.83 times. Its lookup brought the edit back
to 0.83 and 1.02 times and took code down to 0.78 and 0.83 of DFlash2 alone. Every run wrote the
tokens of decoding without drafts on its card. The first three runs without drafts on the RTX 5090,
the first requests after its start, decoded 11-13% slower than the second three, for a reason not
established.

A drafter layer's projections that read the same input run as one call, the GGUF ones in shared
launches of the vector kernel, and the candidate selector keeps each column's best tokens in
registers. With four drafts at the floor 0.7 (Q8_0 projections, device experts; another RTX 3090 at
350 W, its default limit, driver 610.57.04, Ryzen 9 7945HX, PCIe 4.0 x16, 2026-12-05; two
alternating passes) DFlash2 decoded 270.7-271.3 tok/s on code instead of 262.6-263.1 and 188.1 on
greedy prose instead of 181.1-181.4, and each run wrote the tokens of the build before.

`attach_dflash2.py` also gives the drafter a Use of the base artifact's proposal head, and `--spec
dflash2` then projects the drafts through its 131,072 rows and those of the text's own rare tokens
([Drafted rounds](#drafted-rounds)) instead of the whole head; `--full-draft-head` keeps the whole
head. GSQ-RCO IQ2_S on an RTX 5090 (600 W, driver 610.57.04, Core i9-14900K, 2026-12-07), seven
drafts at the floor 0.5, 14 prompts of 400 tokens, one greedy and one sampled pass, tok/s:

| Build and drafts | Greedy, all | Code | Prose | Russian | Math | Other | Sampled, all |
|---|---:|---:|---:|---:|---:|---:|---:|
| before, DFlash2 | 456.3 | 480.7 | 395.2 | 425.8 | 804.2 | 382.0 | 431.0 |
| now, DFlash2, whole head | 537.8 | 574.1 | 471.7 | 511.2 | 827.7 | 452.8 | 512.3 |
| now, DFlash2, proposal head | 546.8 | 586.0 | 480.4 | 520.9 | 839.8 | 455.6 | 520.5 |
| before, automatic MTP | 450.2 | 459.9 | 417.6 | 444.4 | 545.8 | 416.4 | 446.7 |
| now, automatic MTP | 535.7 | 552.7 | 500.4 | 522.4 | 619.5 | 508.7 | 528.3 |

The proposal head took 178 MiB more device memory; the drafts now read its rows from the output
head, whose GGUF rows they are, and the copy stays in the file. Under tensor parallelism, which has no rows of
the text's tokens, the drafts keep the whole head unless `--lm-head-draft` asks for the proposal
head: without those rows it had been 2.6% slower on code and 1.7-2.2% faster on prose. A drafter
attached without that Use keeps the whole head and refuses `--lm-head-draft` until it is attached
again.

On 2026-12-08, `ninfer-serve` ran UD-IQ4_XS with the updated MTP block, Q8_0 DFlash2,
the IQ4_NL n-gram table, INT8 KV and one request at a time. The table gives aggregate decode
tokens/s for 14 greedy prompts of up to 400 tokens. The baseline is revision `758baa4`.
Runs without drafts alternated candidate, baseline, baseline, candidate. MTP uses the engine
defaults. DFlash2 uses six drafts and a confidence floor of 0.6.

| GPU | No drafts, baseline | No drafts, candidate | MTP, baseline → candidate | DFlash2, baseline → candidate |
|---|---:|---:|---:|---:|
| RTX 4090, 450 W | 255.38 / 255.76 | 254.64 / 253.32 | 328.92 → 332.12 | 332.91 → 339.05 |
| RTX 5090, 575 W | 378.29 / 378.68 | 378.34 / 378.51 | 508.28 → 515.70 | 513.71 → 528.26 |

Within each GPU, every mode and build produced the same 14 answers. On a separate
58,932-token prompt, the first token without drafts took 5.58–5.74 s on the 4090
baseline and 5.61–5.73 s on the candidate. On the 5090 the ranges were 4.10–4.16 s and
4.18–4.19 s. With MTP the times were 6.13 → 6.16 s and 4.31 → 4.38 s respectively.

On a 350 W RTX 3090, a single pass in each mode gave 175.71 → 175.60 tokens/s without
drafts, 256.27 → 257.13 with MTP and 262.22 → 267.29 with DFlash2. The first token for
58,932 input tokens took 11.09 → 11.19 s without drafts. A second 450 W RTX 4090 gave
255.32 → 252.00, 329.83 → 331.51 and 335.63 → 339.75 tokens/s respectively, and
5.95 → 5.80 s for the long prompt. A native build shared the 4090 host's CPU for part
of this second comparison. All 14 outputs matched in each mode on both cards.

For a whole Q8_0 shared expert, the RTX 3090 and 4090 profiles quantize the BF16 SwiGLU
output once for two to eight columns. The down projection reuses its codes and scales.
Eight columns use 4,608 bytes for these values and 512 bytes for completion counters.
On the same 14 greedy DFlash2 prompts, this change alone took the 350 W 3090 from
268.43 to 273.59 tokens/s and the 450 W 4090 from 343.25 to 345.03. All answers matched.
Each prompt ran faster on the 3090. On the 4090, 13 ran faster and one slowed by 0.57%.

With device experts on one GPU or over pipeline stages, a round of two to eight DFlash2 requests
drafts every token and verifies one width for all of them, which the engine picks each round: the
width with the most expected tokens a second. It expects a draft to survive with the drafter's
probabilities up to it, scaled by what the request's last rounds (about 16) kept of such drafts, and
divides by the width's round time, measured at startup and followed since. It offers one draft a
request, the widths that fill eight and sixteen columns, and every draft. `--draft-min-p` applies to
a lone request's rounds, not to these. Each width runs from CUDA Graphs captured at startup, and a
verification of 9 to 64 columns runs its experts through the decode kernels in groups of up to
eight columns. The graphs of one to four requests take 276 MiB and of one to eight 534 MiB, against
74 MiB for a lone request's; a width stays eager once less than 128 MiB of device memory is free.

`ninfer-serve` on an RTX 4090 (450 W, Linux) with the GSQ-RCO IQ3_S release, `--spec dflash2
--draft-tokens 6 --draft-min-p 0.6 --kv-dtype int8 --max-concurrency 8 --no-prefix-reuse`, in
aggregate tok/s, the mean of three bursts (math: competition problems with thinking on, temperature
0.7, 384 tokens; chat: greedy, thinking off, 256 tokens). Before, two to four requests verified at
most eight tokens a round and five or more every draft up to the floor, all eagerly:

| Requests | Math, before | Math, now | Chat, before | Chat, now |
|---:|---:|---:|---:|---:|
| 1 | 544.7 | 545.8 | 290.7 | 287.5 |
| 2 | 522.2 | 573.3 | 359.0 | 360.4 |
| 3 | 473.4 | 646.8 | 400.5 | 414.8 |
| 4 | 536.5 | 703.5 | 446.9 | 463.7 |
| 6 | 725.6 | 745.8 | 469.1 | 476.5 |
| 8 | 793.7 | 764.8 | 493.9 | 532.1 |

A verification past eight columns computes its other layers with the wide kernels, whose rounding
differs, so a greedy answer beside other requests can differ from the same prompt's alone: within
eight columns the answers of three and four requests had matched each other, and the one compared
with its prompt alone matched it. Not measured: an RTX 3090 or 5090, WSL2, pipeline stages, and
DSpine, whose rounds of several requests take the same path. A round with a context lookup, and two
to four requests where no widths are offered (tensor parallelism, streamed KV), keep to eight tokens
a round. On an RTX 3090 the drafter ran out of memory at `--max-concurrency 8`, measured before the
graphs. Host and disk experts keep every draft at any count: Qwen3.8-Flash-Next's Coder IQ1_M
release with host experts (`--spec dflash2`, RTX 3090) decoded slower within eight tokens, 122.0 and
124.0 tok/s at two and four requests against 127.4 and 156.5.

### Tensor-parallel draft heads

With the full vocabulary head, each GPU projects its own rows. For DFlash2 it returns
16 (score, token ID) pairs per position to rank zero, which selects the global top 16.
Rank zero runs the masked drafter layers. For MTP, a rank returns its best token for
greedy decoding or up to 64 candidates for sampling. A request that also needs full
probabilities uses the existing logits exchange.

Two 350 W RTX 3090s, UD-IQ4_XS, INT8 KV, one request, 14 prompts of up to 192 tokens
with fixed seeds. The table gives aggregate decode tokens/s. The two middle runs use
the new head exchange. MTP uses three drafts. DFlash2 uses six and a confidence floor
of 0.6. Sampled runs use Gumbel sampling at temperature 0.75, top-k 20, top-p 0.95
and min-p 0.02.

| Backend and sampling | Control | Sharded | Sharded | Control |
|---|---:|---:|---:|---:|
| MTP, greedy | 250.85 | 242.48 | 242.14 | 238.63 |
| MTP, sampled | 229.35 | 242.64 | 235.82 | 235.24 |
| DFlash2, greedy | 261.01 | 264.67 | 261.59 | 256.40 |
| DFlash2, sampled | 245.46 | 251.46 | 253.10 | 240.74 |

The answer and reasoning matched on every prompt within each mode. The two MTP greedy
controls bracket both sharded runs. With CUDA Graphs disabled, DFlash2 on four prompts
gave 189.57 → 194.62 tokens/s. With one GPU and graphs enabled it gave 280.24 → 280.30.
