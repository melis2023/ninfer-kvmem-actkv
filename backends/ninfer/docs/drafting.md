# Speculative decoding options

Select a drafter and control the number of proposed tokens.

[Return to NInfer CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html)

## Speculative decoding

The [default drafter](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec) depends on the model and concurrency.
Use `--spec none` for a baseline without drafts. For the Qwen3.5 family, select MTP, the 35B-A3B DFlash or the Qwen3.8-27B
DFlash2 backend with one to fifteen draft positions. Only one backend can be enabled per Engine.
Drafts go through the artifact's optimized proposal head when it stores one: a vocabulary shortlist
(131,072 rows of the 27B's 248,320) that is cheaper to project at every draft step. Where those rows
are the output head's own GGUF rows (any block type but PTQ1_0, as in the 27B GSQ-RCO IQ3_S and
Qwen4-35B-A3B's GGUF conversions), the drafts read them from the output head and the copy stays in
the file (0.3 GiB of the 27B's); otherwise the copy takes the memory of that matrix (Bonsai 2's
PTQ1_0 rows, and on a Qwen3.5-core model `--lm-head-q4`, `--lm-head-q6` or `--tensor-parallel`). The
converter takes the most frequent tokens of its ranking and 1,024 Russian ones that ranking holds
too few of (`tools/freq_corpus/fixtures/ranking/proposal.include.ru.json`): the shortlist then holds
99.61% of the tokens of held-out Russian answers (98.42% without them) and 99.70% of English chat
(99.72%). Artifacts converted before this change keep the shortlist without them. `--lm-head-draft`
requires the proposal head and `--full-draft-head` keeps the full output head; both need a selected
backend.
Both masked-draft backends may be combined with `--vision`:

```bash
./build/apps/ninfer models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 \
  --max-new 512 \
  --kv-dtype int8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

For DFlash:

```bash
./build/apps/ninfer models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 \
  --kv-dtype int8 \
  --spec dflash --draft-tokens 7 --lm-head-draft
```

For Qwen3.8-27B artifacts containing the DFlash2 companion weights, select
`--spec dflash2 --draft-tokens 7`, optionally with `--lm-head-draft` and `--vision`; this is what
the launchers pass. DFlash2 accepts every draft count from 1 through 15. Both `groupwise-int` and
`nvfp4` artifacts use the same Engine route, including CUDA Graph, concurrent requests, sampling
penalties, and prefix reuse. An artifact without the companion weights reports a missing DFlash2
component when selected. Vision, MTP and DFlash follow the same rule: their weights are required
only when that component is enabled at startup. In every family, DFlash2's two selector codebooks
stay in mapped host memory, from which a round reads a few of their rows: with Qwen3.8-27B's
248,320 tokens they would take 0.24 GiB of device memory in BF16. With `GLIMMER_DFLASH_SHORTLIST=1`,
Muse Glimmer's drafter also keeps a draft-vocabulary shortlist of listed rows and conversation
context rows on the device for its head, with the listed tokens' selector rows copied there too
(64 MiB of codebook rows, [details](muse-glimmer.md#drafting)); it is off by default.

A Qwen3.6-35B-A3B artifact converted with
[incoai's DFlash2 drafter](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2)
(`--components ...,dflash2 --source dflash2=PATH`) takes the same `--spec dflash2`. That drafter was
trained on blocks of eight positions, so `--draft-tokens` past 7 asks it for positions it never saw.
On an RTX 5090 with the NVFP4 artifact resident (400 greedy tokens, 2026-11-10) a code answer
decoded 403 tokens per second without drafts, 829 with three MTP drafts and 805, 919 and 892 with
three, five and seven DFlash2 drafts; a prose answer 403, 548 and 465, 420 and 385; the benchmark
corpus (`ninfer_bench`, 128 tokens) 403, 497 and 427, 350 and 455. Draft with it where the output is
code; MTP stays ahead elsewhere.

For [Qwen4-35B-A3B DMTP](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dmtp-drafting), pass
`--spec dmtp --draft-model models/qwen4-dmtp.ninfer`. The target must include MTP.
Use `--draft-tokens 2` through `7` (default 7). Only this explicit mode loads the companion.

A [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter is an artifact of its own, which `--spec dspine
--draft-model PATH --draft-tokens N` loads beside the model it was trained for; startup refuses a
model of another hidden width, vocabulary or layer count. A Qwen3.5-core model converted from a GGUF
with a [condensed vocabulary](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#a-condensed-vocabulary) refuses DFlash, DFlash2
and DSpine, whose drafters predict the official token ids, and drafts with MTP or context lookup. Tencent's drafter for Qwen3.8-27B is
published converted as
[Qwen3.8-27B-DSpine-b16-NInfer-all](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all),
and `python -m tools.convert --model CHECKPOINT --recipe dspine_q8 --out drafter.ninfer` converts
another DSpine checkpoint (`dspine_bf16` keeps every weight in BF16). A DSpine drafter runs with
Qwen3.5-core models and Qwen3.8-Flash-Next with up to 15 drafts a round (its block of 16
less the anchor), Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 with up to 7. On Qwen3.5-core models
`--lm-head-draft` takes the drafter's candidates from the artifact's proposal head, as DFlash2's.
On Qwen3.5-core models a sampled request verifies DSpine's
sampled proposal by rejection sampling, as DFlash2's; the other families verify its greedy drafts
with coupled draws, and `--draft-min-p P` verifies a round through its first draft whose confidence
is at or below P. On an RTX 5090 with the official Qwen3.8-27B artifact, 15 DSpine drafts decoded a
1,024-token Python answer at 473.4 tokens per second against 405.1 with 15 DFlash2 drafts and 90.7
without drafts; on shorter code and on prose seven DFlash2 drafts stayed 4-9% faster than DSpine's
best count, whose round costs more ([measurements](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#dspine-on-qwen38-27b)). The best
count depends on the answer and on how many requests share a round; `ninfer-serve --adaptive-mtp`
picks 15 or 7 drafts each round from measured survival and round time
([Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)).

```bash
./build/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 \
  --spec dspine --draft-model models/Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer --draft-tokens 7
```

A request that samples (temperature above zero) verifies MTP and DFlash drafts with coupled
draws: the model draws each verified position with the request's seed and that position as the key,
exactly as plain decoding does, and keeps a draft only while it equals that draw. Every emitted
token is the model's own sample; the drafts decide only how many tokens one pass emits, not which.
What can still separate a speculative answer from a plain one with the same seed is the
floating-point effect of the verification width, as for greedy decoding. DFlash2 verifies its
retained proposal distribution by rejection sampling.

`--gumbel-sampling` draws each sampled token by Gumbel-max instead: the token whose logit plus keyed
Gumbel noise (keyed by the seed, the position and the token) is largest. The tokens follow the same
distribution, but a seed gives other tokens than the default draw, so the option is off by default.
Drafts from an MTP block (Qwen3.5-core models, Qwen3.8-Flash-Next), from Gemma 4's assistant and
from the DSpark drafters of Inkling 2 and DeepSeek-V4.1 then are the drafter's own draws under the
same noise (Inkling 2's among each draft row's 16,384 candidates), so a draft and the target's draw
agree wherever the two distributions agree. So are the drafts of the DFlash2 drafters of Muse
Glimmer, Inkling 2 and Qwen3.8-Flash-Next and of the Gemma 4 31B's DSpark drafter: each is drawn
among its 16 candidates after the request's top-k, min-p and top-p cut them as they cut the target's
own candidates, since a draw outside the target's cut is never kept. Whether the target keeps more
of these drafts than of greedy ones depends on the drafter and the temperature: Qwen3.6-35B-A3B's
MTP block kept fewer at 0.7 and more at 1.0. Lookup drafts, DFlash drafts without a Markov head (the
Gemma 4 31B's `dflash`) and DSpine's outside the Qwen3.5 core stay greedy; DFlash2 and DSpine on
Qwen3.5-core models keep their rejection sampling for the tokens they verify. A greedy request
drafts and decodes as without the option (on Qwen3.6-35B-A3B, 3 of 3 answers with the same bytes and
log probabilities). One request, three prompts, seeds 1 to 3, 256 tokens a response, on an A40
(2026-11-11) and, for Qwen3.6-35B-A3B, an RTX 5090 (2026-11-12):

| Model and drafter | Temperature | Acceptance, default | Acceptance, `--gumbel-sampling` | tok/s, default | tok/s, `--gumbel-sampling` |
|---|---|---|---|---|---|
| Qwen3.8-27B IQ3_S, MTP | 0.7 | 0.396 | 0.424 | 66.8 | 69.0 |
| Qwen3.8-27B IQ3_S, MTP | 1.0 | 0.396 | 0.407 | 66.6 | 67.4 |
| Gemma 4 26B-A4B, assistant | 0.7 | 0.460 | 0.472 | 204.3 | 205.1 |
| Gemma 4 26B-A4B, assistant | 1.0 | 0.443 | 0.485 | 200.0 | 207.5 |
| Qwen3.8-Flash-Next Q2_0, MTP | 0.7 | 0.404 | 0.418 | 93.6 | 95.5 |
| Qwen3.8-Flash-Next Q2_0, MTP | 1.0 | 0.362 | 0.403 | 88.8 | 93.7 |
| Qwen3.6-35B-A3B NVFP4, MTP (RTX 5090) | 0.7 | 0.459 | 0.443 | 563.7 | 547.4 |
| Qwen3.6-35B-A3B NVFP4, MTP (RTX 5090) | 1.0 | 0.414 | 0.424 | 530.2 | 533.3 |

With the option, Gemma 4's and Flash-Next's speculative answers were the bytes of their plain answers
with the same seed (21 of 21 each); Qwen3.8-27B's and Qwen3.6-35B-A3B's differed as their greedy
ones do, by the verification width's floating-point effect.

Inkling 2 Mini UD-IQ4_XS with its experts in host memory, drawn DSpark drafts against the greedy
drafts they replace, both with the option (the same prompts and seeds, RTX 4080, 2026-11-27):

| Drafter | Temperature | Acceptance, greedy drafts | Acceptance, drawn drafts | tok/s, greedy drafts | tok/s, drawn drafts | Runs faster |
|---|---|---|---|---|---|---|
| DSpark, default draft count | 1.0 | 0.452 | 0.505 | 126.1 | 129.9 | 7 of 9 (-1.0% to +10.3%) |
| `--spec dspark` | 1.0 | 0.166 | 0.183 | 94.1 | 98.2 | 7 of 9 (-2.8% to +12.1%) |
| `--spec dspark` | 0.7 | 0.189 | 0.197 | 100.7 | 101.8 | 6 of 9 (-5.3% to +4.9%) |

The answers were the same bytes in all 27 pairs. DeepSeek-V4.1's DSpark drafts take the same path
and have no end-to-end measurement.

### Choosing a draft count

With `--lookup-ngram`, two complete misses on a history with at least 16,384 earlier
positions enable an index for that request. For n-grams of eight tokens or more, one
four-byte link covers four consecutive start positions. Shorter n-grams use four bytes per
start. Both layouts also use 64 KiB for the buckets and spare vector capacity.
A continuing copy and a nearby match after an edit still take precedence. Otherwise the most recent exact match wins. An allocation failure falls
back to the backward scan.

With a fixed count of K drafts, each round verifies K+1 columns. A larger K helps when the
drafter predicts enough of the continuation to cover that cost.

- On [Qwen4 GSQ-RCO IQ2_S](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-iq2_s-draft-settings) with the recommended BF16 table,
  six DFlash2 drafts led the three-task median at 512 tokens on both GeForce cards.
  At 32,768 tokens six MTP drafts led instead.
- **MTP** on the official Qwen3.8-27B weights favored three drafts for stories on the RTX 3090.
  Seven drafts led for new code. Fifteen made a code edit 1.85 times as fast as three but cut
  story throughput by 38% in the [content test](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#mtp-draft-count-by-content).
- **DFlash2** with seven drafts led on short chat for the official weights on the RTX 3090,
  4090 and 5090. At 131,072 tokens the [best count](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#best-draft-count)
  fell to four on the RTX 3090 and 5090. On [IQ3_S with INT8 KV](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen38-iq3_s-draft-settings),
  compare MTP as well. MTP 3 led the RTX 4090 median at 32,768 tokens.
  The optimized proposal head is within noise of the full head for DFlash2 in the count sweep,
  so `--full-draft-head` can save its memory there.
- **DFlash:** seven forms the measured block length eight; fifteen uses the maximum supported block
  length sixteen.

The [reference measurements](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html#draft-length) sweep one to fifteen drafts
of both MTP and DFlash2 on four cards.
