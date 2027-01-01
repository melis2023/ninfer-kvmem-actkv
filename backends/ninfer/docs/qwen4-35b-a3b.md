# Qwen4-35B-A3B

NInfer runs Qwen4-35B-A3B ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
released on 2026-12-03 under Apache-2.0) as a form of [Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)
(`Qwen4ExpForCausalLM`): the same blocks of Gated DeltaNet and Qwen Sparse Attention behind a
four-stream hyper-connection residual, a hashed n-gram embedding (PLE), a routed MoE with a shared
expert in every block and an MTP block, at hidden 2048 instead of 2560, with the release's Vision
tower. It uses the family's load, executor, Engine core, frontend, n-gram table, context cache,
expert placements, CPU share, MTP drafting, pipeline stages and tensor parallelism, and drafts
with RadixArk's DFlash2 drafter too ([DFlash2 drafting](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting)). `--loop-adapter`
attaches Jason Titus's loop adapter, which runs layers 12-27 three times a token
([Looped Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b)).

| Reference | Use this page to |
|---|---|
| [Qwen4 conversion](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html) | Convert GGUF or safetensors weights and attach the correct table. |
| [Qwen4 validation](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html) | Check release artifacts and compare them with synthetic checkpoints. |
| [GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b) | Compare short and long prompts with and without MTP. |
| [Qwen4 performance](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html) | Compare context depths on the RTX 3090, RTX 5090 and Tesla V100. |
| [Qwen4 execution](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html) | Trace weight transfers, attention kernels and streamed KV across GPUs. |
| [Qwen4 drafting](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html) | Compare MTP, DMTP and DFlash2 at the same workload. |

[Agnes-3.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#agnes-31-flash) is the same architecture in 48 blocks. It converts
with the same recipe and runs with the options on this page.

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Qwen4-35B-A3B-OpenUncensored-LoRA-NInfer-all) with an unedited Qwen4-35B-A3B base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

## Published artifacts

UkisAI trained [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) to use fewer reasoning
tokens. Both [Swift builds](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#swift-qwen4-35b-a3b)
include Vision, Swift’s own MTP block and a 131,072-row proposal head. They name the IQ4_NL
table from UkisAI’s GGUFs. The launcher selects the recommended BF16 table for both builds.

Four of Unsloth's GGUFs ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))
and the IQ2_S, IQ3_S, Q3_K and Q4_K_S builds of IST Austria DASLab's GSQ-RCO GGUFs
([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
one ggml type per tensor chosen under a size budget) are converted with the Vision tower, the MTP
block and a proposal head: 131,072 rows of the output head in its own blocks, through which the MTP
block drafts ([Running](#running)); the drafts read those rows from the output head, so the copy
takes no device memory. So is the IQ2_S of QUASAR-QAT's quantization-aware-trained GGUFs
([QUASAR-QAT/Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF)), with a
tuned MTP head ([QUASAR IQ2_S](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#quasar-iq2_s)). One repository holds two conversions of NVIDIA's
ModelOpt checkpoint
([nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4),
[NVIDIA's NVFP4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#nvidias-nvfp4)). Three more repositories hold models with their
refusals removed: [GSQ-RCO IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#gsq-rco-iq3_xxs-uncensored), the two
[conversions](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#an-nvfp4-checkpoint) of satellitedown's abliterated ModelOpt NVFP4 checkpoint, and
DealignAI's Q4_K_M ([Uncensored DealignAI Q4_K_M](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#uncensored-dealignai-q4_k_m)), whose license reserves
hosted inference to DealignAI. The
models are stored without the n-gram table, which is published once, in three row formats
([the n-gram tables](#the-n-gram-tables)):

| Artifact | Size, GiB | Routed experts | Other matrices | Table it names |
|---|---:|---|---|---|
| [UD-IQ1_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-all) | 10.10 | gate and up IQ1_S in 24 layers, IQ1_M in 8, IQ2_XXS in 8; down IQ2_XXS in 32, IQ2_XS in 8 | attention and shared expert Q5_K; Gated DeltaNet Q4_K except its a and b projections, Q8_0; head Q4_K; token table IQ4_NL; MTP block Q4_K | IQ4_NL |
| [GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-all) | 13.94 | gate and up IQ1_S in 3 layers, IQ1_M in 3, IQ2_XXS in 15, IQ2_XS in 9, IQ2_S in 3, IQ3_S in 7; down IQ2_XXS in 3, IQ2_XS in 10, IQ2_S in 9, IQ3_XXS in 2, IQ3_S in 16 | attention query and output, Gated DeltaNet query-key-value-gate and output IQ4_XS to Q6_K by tensor; sparse-attention key and value, Gated DeltaNet a and b projections and PLE projections BF16; shared expert Q8_0; head Q5_K; token table BF16; MTP block Q4_K; RadixArk's DFlash2 drafter, Q8_0 projections | Q8_0 |
| [QUASAR IQ2_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-QUASAR-IQ2_S-NInfer-all) | 13.93 | gate IQ2_XS in 18 layers, IQ2_S in 13, IQ3_XXS in 9; up IQ2_XS in 9, IQ2_S in 21, IQ3_XXS in 10; down IQ2_S in 20, Q2_K in 7, IQ3_XXS in 13 | attention query IQ4_XS or Q5_K, its output Q5_K to Q8_0; Gated DeltaNet query-key-value-gate IQ4_XS to Q8_0 and output Q5_K to Q8_0 by tensor; sparse-attention key and value, Gated DeltaNet a and b projections and PLE projections BF16; shared expert Q8_0; head Q5_K; token table IQ4_NL; MTP block Q4_K, fussraider's tuned head; OceanZ's DFlash2 drafter, Q8_0 projections | BF16 |
| [GSQ-RCO IQ3_XXS Uncensored](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-all) | 16.10 | gate and up IQ1_M in 1 layer, IQ2_XXS in 5, IQ2_XS in 4, IQ2_S in 9, IQ3_XXS in 3, IQ3_S in 18; down IQ2_XXS in 1, IQ2_XS in 1, IQ2_S in 4, IQ3_XXS in 4, IQ3_S in 30 | the same layout, IQ4_XS to Q5_K by tensor; the attention and Gated DeltaNet output matrices of layers 1-39 edited, Q8_0; head Q6_K; the DFlash2 drafter | Q8_0 |
| [Swift IQ3_XXS](https://huggingface.co/WaveCut/Swift-Qwen4-35B-A3B-IQ3_XXS-NInfer-all) | 17.04 | gate and up IQ3_XXS in 24 layers, IQ3_S in 8 and IQ4_XS in 8. Down IQ3_S in 24 layers, IQ4_XS in 8 and Q4_K in 8 | Q8_0 shared experts, Q6_K output head, Q4_K MTP block with Q8_0 mixers | IQ4_NL |
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-all) | 16.98 | gate and up IQ1_M in 1 layer, IQ2_XXS in 2, IQ2_XS in 1, IQ2_S in 2, IQ3_XXS in 7, IQ3_S in 27; down IQ2_S in 1, IQ3_XXS in 2, IQ3_S in 37 | the same layout, IQ4_XS to Q8_0 by tensor; head Q6_K; the DFlash2 drafter | Q8_0 |
| [GSQ-RCO Q3_K](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q3_K-NInfer-all) | 16.98 | gate and up Q2_0 in 2 layers, Q2_K in 17, Q3_K in 20, Q5_K in 1; down Q2_0 in 1, Q2_K in 8, Q3_K in 31 | attention query and output, Gated DeltaNet query-key-value-gate and output Q8_0; sparse-attention key and value, Gated DeltaNet a and b projections and PLE projections BF16; shared expert Q8_0; head Q6_K; token table BF16; MTP block Q4_K, fussraider's tuned head; OceanZ's DFlash2 drafter, Q8_0 projections | BF16 |
| [UD-IQ4_XS](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all) | 20.15 | gate and up IQ4_XS, down Q4_K | attention and shared expert Q8_0; Gated DeltaNet Q5_K except its output, a and b projections, Q8_0; head Q6_K; token table Q5_K; MTP block Q5_K | IQ4_NL |
| [Swift IQ4_XS](https://huggingface.co/WaveCut/Swift-Qwen4-35B-A3B-IQ4_XS-NInfer-all) | 20.15 | gate and up IQ4_XS, down Q4_K | Q8_0 shared experts, Q6_K output head, Q5_K MTP block with Q8_0 mixers | IQ4_NL |
| [GSQ-RCO Q4_K_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-NInfer-all) | 20.99 | gate and up Q2_K in 1 layer, Q3_K in 4, IQ4_XS in 32, Q4_K in 3; down IQ4_XS in 27, Q4_K in 13 | the layout, MTP head and drafter of GSQ-RCO Q3_K | BF16 |
| [NVFP4 Abliterated](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all) | 21.77 | NVFP4 codes and block scales as the checkpoint stores them, an FP32 multiplier per matrix | attention, Gated DeltaNet and token table Q8; head Q6; shared expert and the MTP block's experts Q8_0; hyper-connection matrices and routers BF16 | Q8_0 |
| [NVFP4 Abliterated HC8](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all) | 21.46 | the same | the same, the hyper-connection matrices as Q8_0 rows; a second file of the same repository | Q8_0 |
| [NVFP4](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-NInfer-all) | 22.27 | NVFP4 codes and block scales as NVIDIA's checkpoint stores them, an FP32 multiplier per matrix | the layout of NVFP4 Abliterated; fussraider's tuned MTP head; OceanZ's DFlash2 drafter, Q8_0 projections | BF16 |
| [NVFP4 HC8](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-NInfer-all) | 21.96 | the same | the same, the hyper-connection matrices as Q8_0 rows; a second file of the same repository | BF16 |
| [Uncensored DealignAI Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Uncensored-DealignAI-Q4_K_M-NInfer-all) | 22.31 | gate and up Q4_K; down Q6_K in 20 layers, Q4_K in 20 | attention query, key and output Q4_K, value Q6_K in 6 layers and Q4_K in 4; Gated DeltaNet query-key-value-gate Q6_K in 14 layers and Q4_K in 16, output Q4_K; shared expert as the routed ones; head and token table Q6_K; MTP block Q4_K and Q6_K, fussraider's tuned head; OceanZ's DFlash2 drafter, Q8_0 projections | BF16 |
| [UD-Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all) | 23.11 | gate and up Q4_K in 24 layers, Q5_K in 8, IQ4_XS in 8; down Q5_K in 32, Q6_K in 8 | attention, Gated DeltaNet, shared expert and head Q8_0; token table Q5_K; MTP block Q5_K | IQ4_NL |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-all) | 36.67 | Q8_0 | Q8_0 | Q8_0 |
| [n-gram tables](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all) | 38.15, 20.27 and 10.73 | — | BF16 rows (256 bytes a row), the recommended table: ISTA-DASLab's `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` byte for byte; Q8_0 rows (136 bytes a row) and IQ4_NL rows (72 bytes a row), only when disk space is short: the table shards of Unsloth's releases byte for byte; the Q8_0 table is also ISTA-DASLab's `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` byte for byte | — |

Every matrix of the GGUF conversions keeps its GGUF blocks byte for byte except the 39 edited
output matrices of GSQ-RCO IQ3_XXS Uncensored, the MTP blocks of QUASAR IQ2_S, GSQ-RCO Q3_K and
Q4_K_S and Uncensored DealignAI Q4_K_M, and the hyper-connection matrices, which the engine reads as Q8_0 rows. Where Unsloth stores one in another
format (UD-IQ1_S's text up matrices
and its MTP block's mixers, Q4_K; UD-IQ4_XS's text up matrices, Q6_K, and its MTP block's mixers,
Q5_K; UD-Q4_K_M's MTP block's mixers, Q5_K; the GSQ-RCO builds' final mixer, BF16, and MTP block's
mixers, Q4_K; the DealignAI build's mixers, BF16), the converter decodes it
and quantizes the values to Q8_0 by ggml's reference rounding. The GGUFs' F32 matrices (the routers
and the Gated DeltaNet convolutions, 22,478,848 values) hold BF16 values exactly and are stored as
BF16. The GSQ-RCO builds' BF16 matrices stay BF16. The Vision tower is Unsloth's `mmproj-BF16.gguf`,
or for QUASAR IQ2_S, GSQ-RCO Q3_K and Q4_K_S and Uncensored DealignAI Q4_K_M the BF16 mmproj of their own release, kept in BF16. Each
repository's `NOTICE` lists the sources and these changes.

Qwen replaced the weights of the MTP block on 2026-12-07
(commit `e45bb952` of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)); the rest of the model
is unchanged. QUASAR IQ2_S, GSQ-RCO Q3_K and Q4_K_S, Uncensored DealignAI Q4_K_M and the two NVFP4 files carry a
tuned head.
Swift uses its own block. The other nine files use block 40 of the updated GGUFs
(Unsloth's revision `400b9113`, ISTA-DASLab's `cd2fc3d8`), or, for the NVFP4 Abliterated
files, the MTP tensors of [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) at
`aeea6b31`, whose earlier revision their checkpoint had copied. Only the bytes of the MTP block and
the artifact id differ from the files published before, so a run without drafts writes the same
text; a file downloaded earlier has to be downloaded again for the new block. The MTP speeds and
acceptance rates in this document were measured with the old block.

### The n-gram tables

**Use the BF16 table.** Choose where to keep its rows based on available system RAM.
Both modes use the same BF16 values. Each token reads 16 rows (4 KiB).

- **RAM.** Prefer `--ngram-residency ram` if you can spare 38.15 GiB after allowing for the OS,
  the server and any experts in host memory. The server loads the full table before it accepts requests.
  This avoids waiting for [cold file reads](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows) during the first prompt.
- **Disk.** Otherwise, keep the default `--ngram-residency disk`. The OS caches pages as memory permits.
  You can use BF16 even when the file is larger than available RAM.

If disk space is short, use Q8_0. Consider IQ4_NL only if Q8_0 does not fit either.
Do not use IQ4_NL with GSQ-RCO builds. ISTA-DASLab quantized them against the BF16 table. It
[warns](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/discussions/14) that
Q8_0 may degrade the output and does not recommend 4-bit tables under any circumstances.

The [GeForce speed tests](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) include IQ4_NL in RAM for comparison only.
For the same UD-IQ4_XS and GSQ-RCO IQ2_S weights, see the [four-domain quality results](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality)
with INT8 KV. The following test uses different weights, BF16 KV and the full corpus.

GSQ-RCO IQ3_S on one RTX 3090 (335 W), release 2026-12-07.2, BF16 KV, every expert on the GPU, the
table read from its file, 2026-12-07:

| | BF16 | Q8_0 | IQ4_NL |
|---|---:|---:|---:|
| Perplexity, the repository's `perplexity-1m` corpus (1,044,551 tokens) | 5.044166 | 5.044284 | 5.044783 |
| Difference from BF16, 95% interval over 496 windows | | +0.002% ± 0.042% | +0.012% ± 0.049% |
| Decode without drafts, tok/s, the table's pages evicted first, two runs | 169.0, 171.0 | 169.3, 169.6 | 169.3, 169.3 |
| The same with the pages cached | 173.7, 173.7 | 173.1, 173.1 | 173.2, 173.0 |
| Peak GPU memory, MiB | 18,029 | 18,013 | 18,003 |

On this IQ3_S test the intervals overlap zero, and BF16 kept pace with both smaller tables. Perplexity
averages single-token predictions over plain text and says little about long coding or agentic runs, so
the recommendation rests on how the authors quantized the models.
[Unsloth measured](https://unsloth.ai/docs/models/qwen4#engram-table-swaps) a mean KL divergence of
0.0352 with BF16 and with Q8_0 and 0.0375 with IQ4_NL on UD-Q4_K_XL, and 33% more with IQ4_NL on
UD-Q8_K_XL.

With the file already in the OS page cache, file reads came within 1.7% of RAM in this RTX 3090 test.
The [multi-card measurements](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b) compare IQ4_NL in RAM with BF16 rows read on demand. The latter has no
requirement that the full file stay in memory. On the [RTX 3090 Ti](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#file-cache-and-run-order-on-the-rtx-3090-ti),
launch order changed storage reads and the time to first token even after warmup.
UD-IQ4_XS on an RTX 3090 (350 W, driver 595.112.13, EPYC 7763, 2026-12-12), every expert on the GPU,
INT8 KV, a context of 32,768, the automatic drafting, greedy, one run each: a five-sentence summary
of 7,767 tokens of WikiText, then a code prompt and a short Russian story (384 tokens). Tok/s:

| BF16 table | Prompt 8K | Its summary | Code | Story |
|---|---:|---:|---:|---:|
| in RAM (`--ngram-residency ram`) | 5,028.7 | 253.8 | 290.8 | 231.5 |
| its file through the page cache (the default; the startup read had filled it) | 4,987.5 | 249.6 | 286.3 | 228.6 |
| its file, direct I/O (`--ngram-io direct`) | 4,608.2 | 247.2 | 285.6 | 226.9 |
| its file, direct I/O and an 8 GiB row cache (`--ngram-ram-mib 8192`) | 3,450.0 | 242.3 | 281.0 | 221.2 |

Every configuration wrote the same tokens. The row cache started empty and took the cold prompt 25%
below direct reads alone; repeated prompts, which it serves, were not measured.

Each model reads any of the three tables
([another table of the same shape](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#another-table-of-the-same-shape)) and warns at
startup when it is not the one it names, as with the BF16 table, which only QUASAR IQ2_S, GSQ-RCO
Q3_K and Q4_K_S and the NVFP4 files name. The
IQ4_NL table is the second shard of Unsloth's UD-IQ1_S to UD-Q4_K_XL releases, and the Q8_0 table that
of its Q8_0 and UD-Q6_K to UD-Q8_K_XL releases. The BF16 table
holds the 128 table shards of Qwen's checkpoint byte for byte (all 40,960,917,504 bytes compared). The
tables of Flash-Next and Edge0 have 160 values a row and do not fit.

The NVFP4 and NVFP4 Abliterated files come from ModelOpt safetensors checkpoints
([the recipe](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint), [the checks](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#an-nvfp4-checkpoint)). Seven edited attention output
matrices of the Abliterated files remove refusals. Both pairs differ from the GGUF conversions in three ways: the
routed experts stay NVFP4 as stored, in every layer; a run's text depends on its form (drafts,
tensor cores or integer kernels, device or host experts), where a GGUF conversion writes the same
tokens in every form; and the speed order depends on the card. Without drafts HC8 decodes at 377.8
tok/s on an RTX 5090 against UD-IQ4_XS's 348.5, and at 228.0 on an RTX 4090 against UD-IQ4_XS's
240.1 and GSQ-RCO IQ2_S's 274.6 ([Weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)).

## The release

The release's `config.json` (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`, text
`qwen4_moe_text`) describes 40 layers (30 Gated DeltaNet, 10 QSA), hidden 2048, 16 query heads of
256 over 2 KV heads, Gated DeltaNet 16 key heads and 32 value heads of 128, 256 routed experts of
width 512 with eight a token beside a shared expert of the same width, hyper-connections of 4
streams and rank 256, Flash-Next's indexer (4 heads of 128, compression 4, budget 2048), a PLE
embedding of 2048 before the second layer (`ple_layer_ids` [2], one-indexed) from 16 n-gram heads
of 128 over a table of 160,003,584 rows (`ngram_vocab_size_base` 10,000,000), the sigmoid output
gate, a rotary base of 1e7 over 64 of 256 dimensions (interleaved M-RoPE sections 11, 11 and 10), a
native context of 1,048,576 positions, one MTP layer and a vocabulary of 248,320. Its Vision tower
has 27 blocks of 1152 and patches of 16, merged into 2048-wide tokens. The weights are BF16; the
n-gram table alone holds 20.5 billion values (40.96 GB).

Repeated images and videos reuse the tower's
[output from RAM](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache) across prompts.

The tokenizer at the release's root is a tiktoken vocabulary that a remote-code `Qwen4Tokenizer`
renders in Python. The release's `tokenizer-compat` folder holds a regular tokenizer and its chat
template; where the root has no `tokenizer.json`, the converter takes the tokenizer, its config and
the chat template from that folder.

### Chat template

The release's compatibility template (`tokenizer-compat/chat_template.jinja`; llama.cpp ships the
same rendering as `models/templates/Qwen4-35B-A3B.jinja`; the frontend tests pin it in
`tests/fixtures/qwen4`) opens every prompt with the system message
`Reasoning effort is set to xhigh|high|low|off.`, puts a caller's system message in a second
system turn, writes a closed turn as `<think>R</think>C` with tool calls right after `C` and no
line breaks, and opens the answer with `<think>` (`<think></think>` with thinking off). The native
Qwen4 renderer of vLLM's draft [pull request 71659](https://github.com/vllm-project/vllm/pull/71659)
writes the same layout and keeps `<think>`, `</think>`, `<tool_call>` and `</tool_call>` as special
tokens. The frontend reads this compact layout from the template at startup (the thinking-off
generation prompt ends with `<think></think>`):

- the model's `</think>` token closes its reasoning whatever follows it, the same text spelled by
  other tokens stays reasoning;
- a thinking budget or the reasoning-loop guard's `conclude` closes the reasoning with the
  early-close guidance and that token;
- a request's effort renders as the nearest one the template accepts: `minimal` as `low`, `medium`
  as `high`, `max` as `xhigh`, `none` and disabled thinking as `off`.

## What the engine accepts

`tools/convert/qwen4_exp.py` reads the checkpoint's `config.json` under Flash-Next's architectures
or `Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM`, with the text `model_type`
`qwen4_exp_text`, `qwen4_moe_text` or `qwen4_moe` (transformers' names), and writes Flash-Next's
text config; `src/models/qwen4_exp/config.cpp` checks it. A MoE text config at hidden
2048 must have:

| Field | Accepted |
|---|---|
| `hidden_size`, `hc_lowrank`, `hc_count` | 2048, 256, 4 |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | 16 query heads of 256 over 2 KV heads |
| `linear_*` | Gated DeltaNet with 16 key heads and 32 value heads of 128, a convolution of 4 |
| `indexer_*` | Flash-Next's: 4 indexer heads of 128, one key head, compression 4, budget 2048 |
| `num_experts`, `num_experts_per_tok` | 8 to 512 routed experts (the release: 256), eight a token |
| `moe_intermediate_size`, `shared_expert_intermediate_size` | 512 and 512 |
| `ple_layer_ids` and the PLE fields | none (an empty or absent list: the converter leaves the PLE and n-gram fields out, and the model has no table), or one Gated DeltaNet layer (the release: the second) with an embedding of 2048 from 16 n-gram heads of 128 (eight of each order, n-grams of 3) and a convolution of 4 |
| `output_gate_type` | `"sigmoid"` (the release) or `"silu"`; absent or null is `hidden_act` (SiLU), as in transformers |
| `latent_moe` | refused (Edge0's latent experts exist at 2560 only) |

transformers implements the model as Qwen4 MoE since its pull request 51678 (`Qwen4MoeConfig`,
`Qwen4MoeForConditionalGeneration`), and the FP64 reference matches it
([checks](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html#checks-against-transformers)). transformers' config defaults (512 experts,
ten a token, hyper-connection rank 320 and 4 indexer heads of 256 at hidden 2048) are not the
release's, and the engine does not implement them.

## Running

With host or disk GGUF experts, `--expert-cache-mib N` limits the
[expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)
including the slots it borrows between prompts. On Windows a process affinity mask also limits the
CPU worker count. Set the mask before startup.

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
hf download WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --local-dir models
hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all \
  Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer --local-dir models

./build/apps/ninfer-serve models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --ngram-table models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer \
  --vision --max-context 32768
```

The smaller tables are for machines short of disk space, and IQ4_NL is not for the GSQ-RCO builds
([the n-gram tables](#the-n-gram-tables)).

Serving one to 32 requests at once on one GPU with every expert, the engine drafts with the MTP
block, up to six tokens a round, each round ending at the first draft at or below probability 0.9
([MTP with a confidence floor on one GPU](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#mtp-with-a-confidence-floor-on-one-gpu)); a step of
several requests runs plain while plain steps of that many requests decode faster, which the engine
measures as it serves ([Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)). Where a request's last eight tokens
appeared earlier in its sequence, it verifies up to 31 tokens of what followed them instead, seven
at first, then twice as many after each round that kept them all; beside other requests it does so
once its last 48 tokens are a copy ([Context lookup](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#context-lookup)). On an RTX 3090 (UD-IQ4_XS,
INT8 KV, greedy 300-word stories, medians of five waves) 1, 2, 4 and 8 requests at once decoded
214.2, 269.6, 359.8 and 472.5 tok/s, and 170.8, 250.9, 363.5 and 481.6 without drafts: at four and
eight requests 1.0% and 1.9% slower than plain steps throughout. At eight, an nsys profile showed
1.5% more GPU time a token, in the block's catch-up and prompt passes and in the rounds that verify
drafts once fewer requests remain. With host experts it looks up at `--max-concurrency 1` only, up
to seven tokens, and drafts as with device experts, also where the artifact carries RadixArk's
DFlash2 drafter, which `--spec dflash2` selects ([DFlash2 drafting](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting)). The drafts
go through the artifact's proposal head when it stores one, beside the rare tokens of the text
itself ([Drafted rounds](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#drafted-rounds)); `--full-draft-head` drafts through the whole head, and
`--spec none` decodes without drafts. Compare [explicit MTP and DFlash2 settings](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-iq2_s-draft-settings)
on GSQ-RCO IQ2_S. The [RTX 3090 test](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-3090) measures automatic drafting.
Where the MTP block and its rounds' buffers leave the requests' state, KV and workspace too little
device memory, the engine warns and loads again without drafts: two requests of 524,288 positions
with INT8 KV, the IQ4_NL table in RAM and Vision in overlay on an RTX 3090 started that way (the
block takes 0.7 GiB of UD-IQ4_XS).

In `ninfer-serve`, use [`--peer-prefill-span-chunks N`](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior)
to limit how long a short prompt waits behind a long prefill. The default is off.
A cap of one chunk gives the shortest scheduling interval.

The [Flash-Next guide](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#run) applies: one GPU with every expert, the experts
in pinned host memory with a device cache (`--expert-residency host`) or in the artifact's files
(`--expert-residency disk`), a CPU share of misses for host experts (`--expert-dma-share`), MTP
drafting (`--spec mtp`), pipeline stages (`--devices`) and tensor parallelism (`--tensor-parallel`:
Gated DeltaNet key heads, sparse-attention KV heads and routed experts), every Flash-Next
`--kv-dtype`, one to 64 concurrent requests, the context cache, and images through the Vision
tower (`--vision`, resident on the device or, with host or disk experts or a context that needs its
device memory ([Vision residency](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#vision-residency)), streamed from pinned
host memory as [Flash-Next's](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#sequences-kv-and-the-context-cache) is; `cpu` is
refused for this family; video is not checked on this model). Tensor parallelism needs GGUF expert banks.
The [expert map](https://iamwavecut.github.io/ninfer-all/docs/expert-map.html) counts what Flash-Next's
does.

The routed experts of an [NVFP4 conversion](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint) on the device, or
divided over the devices of `--tensor-parallel`, run a decode or verification call of up to eight
tokens on the BF16 tensor cores of sm_80 and newer cards: the stored weights times the BF16 inputs,
no activation quantized ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)). `--nvfp4-w4a8-int` runs those calls on
the integer vector kernels with `q8_1` activations, as host and disk experts always run them, since
CPU threads reproduce the integer products and not the tensor cores' sums. Prompts take the matrix
kernel: NVFP4 activations on the RTX 50 series, `q8_1` elsewhere and with `--nvfp4-w4a8-int`.

What differs at hidden 2048:

- The Gated DeltaNet a and b projections have 32 rows (one a value head), no whole 128-row tile of
  the GGUF matrix kernel. Up to 64 columns they take the vector kernel in groups of eight columns,
  above that the BF16 dequantization with cuBLAS ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)).
- A KV head of the sparse attention serves eight query heads. Prompt calls of more than eight
  tokens attend on tensor cores where that measured faster than the SIMT kernel
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#prompt-attention-on-tensor-cores)).

### FP8 experts

Device, host and disk placements keep the original E4M3 codes and BF16 row scales.
With A16 activations, the GPU widens the codes exactly to BF16 and applies the row
scale in FP32. Both CUDA release variants include the Ada FP8 kernels. Set
`--ada-fp8` to allow A8 activations on an RTX 40 series card. Older ranks keep A16.
Blackwell runs the native route without the flag. Leave `--expert-dma-share`
unset or set it to 1. The GPU computes all FP8 products. Host
placement pins the stored rows up to the host limit and reads the rest from disk.
The MTP experts stay on the GPU under both placements.

Prompts and scored windows longer than a chunk run layer by layer in
[spans](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution), so a layer's uncached experts cross the bus
once a span. One run each, host placement, `--spec none`, BF16 KV:

| card, expert cache | prompt, tokens | by chunks, tok/s | in spans, tok/s |
|---|---:|---:|---:|
| RTX 3090 (350 W), automatic | 3,219 | 616 | 1,829 |
| | 14,850 | 991 | 2,343 |
| | 24,209 | 788 | 2,489 |
| RTX PRO 4500 Blackwell (200 W), 11,249 MiB | 3,219 | 717 | 2,058 |
| | 14,850, three requests | 923-933 | 4,475-4,713 |
| RTX PRO 4500 Blackwell, automatic | 3,219 | 3,340 | 4,765 |
| | 14,850 | 4,754 | 4,707 |
| | 24,209 | 6,246 | 6,324 |

The RTX PRO 4500 ran an earlier replacement order. With the automatic cache nearly all experts fit
in its 32 GB, and a span has little left to save. `ninfer-perplexity` scored 29,030 tokens (context 4,096, stride 2,048) with an
11,249 MiB cache at 240 tok/s by chunks and 839 in spans on the RTX 3090, at 297 and 1,500 on the
RTX PRO 4500, with equal perplexities; with the automatic cache the RTX 3090 scores 985 tok/s.

Decoding keeps its speed, because the stream borrows the span's stack for cached experts between
prompts and [keeps the experts with the largest share of their layers'
routes](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#slots-of-the-expert-stream). On the RTX 3090 (automatic cache, equal
tokens, one run each):

| tokens after the prompt | by chunks, tok/s | in spans, tok/s |
|---|---:|---:|
| 256 after 3,219 | 76.6 | 76.7 |
| 256 after 14,850 | 72.7 | 73.7 |
| 256 after 24,209 | 73.4 | 75.6 |
| 1,024 after 14,850 | 77.8 | 78.1 |

### Concurrent decoding

For greedy comparisons across different groups of requests, use
[`ninfer-serve --stable-prefill`](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#stable-prefill). It keeps the text prompt
chunk boundaries fixed when peers share a prefix. A partial chunk runs again for each reader.

With GGUF experts on one GPU, a plain decode step holds up to 64 requests where passes of up to 64
columns keep the arithmetic of a single decode step ([Wide verifications](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#wide-verifications)), and
up to eight elsewhere. Each request still gets one step per scheduler round.
This also applies to plain steps between speculative rounds. It does not change prompt
chunking or the configured concurrency limit.

On Blackwell a hyper-connection read of up to eight tokens can use a pair of cluster
launches or three separate kernels. They sum in different orders. For target decoding and
verification, each such group uses the [one-token schedule](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html).
This keeps the same summation order as requests join or leave and as the number of
drafts changes. The engine still processes the group in parallel.
For each group of four FP32 values in stream normalization, the kernel rounds the
square of the second value first. It adds the other squares with fused multiply-adds
in the order first, third, fourth. This fixes which product rounds before the first
addition across CUDA compiler versions.

On the [profiled RTX 4090](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#plain-decode-graphs-on-qwen4-35b-a3b),
the engine can replay full groups from CUDA graphs prepared at startup. The profile uses
the configured concurrency. For [grouped attention](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#grouped-attention-on-qwen4-35b-a3b),
a single launch computes partial sums for the group. Each request reads its own resident INT8
cache and the blocks its indexer selected. When only some slots are occupied, a batch must still match
a captured group in size and order to use its graph.

For independent requests that never reuse a prefix, `--no-prefix-reuse` can save
device memory. When structured output is also off, each slot needs only one state
snapshot. With prefix reuse on, the engine allocates a second snapshot at startup
even if every request sets `cache_prompt` to `false`. A 16-slot UD-IQ4_XS server
with INT8 KV, 2048 positions per slot and no drafter on an RTX 4090 used 987 MiB
for snapshots with prefix reuse off and 1974 MiB with it on.

When the device lacks the room for every slot's snapshots beside the slots' state, the
engine keeps them in pinned host memory instead and logs it; the startup line then reads
`snapshots N MiB in pinned host memory`. A snapshot or a restore then crosses the bus
(about 62 MiB for UD-IQ4_XS with MTP, a few milliseconds), and outputs and decode speed
are unchanged. On a 24 GB RTX 3090 with Vision in overlay and INT8 KV streamed at
16,384 resident positions, this is what lets four slots of 262,144 positions start:
their device snapshots would take 493 MiB beside 56 MiB free. The engine stops at
startup only when the host lacks that memory too.

`--gdn-state-fp16` stores the recurrent states and their snapshots in FP16, half the bytes,
and the recurrence still computes in FP32. On an RTX 4090 with UD-IQ4_XS, INT8 KV, no drafter
and 32 slots of 4,096 positions:

| Requests at once | FP32 state | FP16 state |
|---:|---:|---:|
| 1 | 260 tok/s | 264 tok/s |
| 8 | 667 tok/s | 695 tok/s |
| 16 | 755 tok/s | 797 tok/s |
| 32 | 973 tok/s | 1,018 tok/s |
| State of the 32 sequences | 3,454 MiB | 2,494 MiB |
| Their snapshots, in host memory here | 3,949 MiB | 2,029 MiB |

It is off by default because the rounding changes the output: over 24,573 tokens of enwik8 the
negative log-likelihood is 1.556365 with the FP32 state and 1.552501 with the FP16 state rounded
after every token. Decoding rounds it after every token whether or not the round drafted, so
speculative rounds give the text of decoding without drafts. A prompt rounds it where each of its
steps ends, so a prompt that resumes a stored prefix may continue differently from the same
prompt computed whole.
