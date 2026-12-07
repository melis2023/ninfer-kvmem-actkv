# Qwen4-35B-A3B

NInfer runs Qwen4-35B-A3B ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
released on 2026-12-03 under Apache-2.0) as a form of [Qwen3.8-Flash-Next](qwen3-8-flash-next.md)
(`Qwen4ExpForCausalLM`): the same blocks of Gated DeltaNet and Qwen Sparse Attention behind a
four-stream hyper-connection residual, a hashed n-gram embedding (PLE), a routed MoE with a shared
expert in every block and an MTP block, at hidden 2048 instead of 2560, with the release's Vision
tower. It uses the family's load, executor, Engine core, frontend, n-gram table, context cache,
expert placements, CPU share, MTP drafting, pipeline stages and tensor parallelism, and drafts
with RadixArk's DFlash2 drafter too ([DFlash2 drafting](#dflash2-drafting)).

## Published artifacts

Four of Unsloth's GGUFs ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))
are converted with the Vision tower, the MTP block and a proposal head: 131,072 rows of the output
head in its own blocks, through which the MTP block drafts ([Running](#running)). The models are
stored without the n-gram table, which is published once, in two row formats:

| Artifact | Size, GiB | Routed experts | Other matrices | Table it names |
|---|---:|---|---|---|
| [UD-IQ1_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-v3) | 10.10 | gate and up IQ1_S in 24 layers, IQ1_M in 8, IQ2_XXS in 8; down IQ2_XXS in 32, IQ2_XS in 8 | attention and shared expert Q5_K; Gated DeltaNet Q4_K except its a and b projections, Q8_0; head Q4_K; token table IQ4_NL; MTP block Q4_K | IQ4_NL |
| [UD-IQ4_XS](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3) | 20.15 | gate and up IQ4_XS, down Q4_K | attention and shared expert Q8_0; Gated DeltaNet Q5_K except its output, a and b projections, Q8_0; head Q6_K; token table Q5_K; MTP block Q5_K | IQ4_NL |
| [UD-Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-v3) | 23.11 | gate and up Q4_K in 24 layers, Q5_K in 8, IQ4_XS in 8; down Q5_K in 32, Q6_K in 8 | attention, Gated DeltaNet, shared expert and head Q8_0; token table Q5_K; MTP block Q5_K | IQ4_NL |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-v3) | 36.67 | Q8_0 | Q8_0 | Q8_0 |
| [n-gram tables](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3) | 10.73 and 20.27 | 闁?| IQ4_NL rows (72 bytes a row) and Q8_0 rows (136 bytes a row): the table shards of Unsloth's releases byte for byte | 闁?|

Every matrix keeps its GGUF blocks byte for byte except the hyper-connection matrices, which the
engine reads as Q8_0 rows. Where Unsloth stores one in another format (UD-IQ1_S's text up matrices
and its MTP block's mixers, Q4_K; UD-IQ4_XS's text up matrices, Q6_K, and its MTP block's mixers,
Q5_K; UD-Q4_K_M's MTP block's mixers, Q5_K), the converter decodes it
and quantizes the values to Q8_0 by ggml's reference rounding. The GGUFs' F32 matrices (the routers
and the Gated DeltaNet convolutions, 22,478,848 values) hold BF16 values exactly and are stored as
BF16. The Vision tower is Unsloth's `mmproj-BF16.gguf`, kept in BF16. Each repository's `NOTICE`
lists the sources and these changes.

The IQ4_NL table is the second shard of Unsloth's UD-IQ1_S to UD-Q4_K_XL releases, and the Q8_0
table that of its Q8_0 and UD-Q6_K to UD-Q8_K_XL releases. Each model reads either table
([another table of the same shape](qwen3-8-flash-next.md#another-table-of-the-same-shape)); the
tables of Flash-Next and Edge0 have 160 values a row and do not fit.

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
([checks](qwen4-dense.md#checks-against-transformers)). transformers' config defaults (512 experts,
ten a token, hyper-connection rank 320 and 4 indexer heads of 256 at hidden 2048) are not the
release's, and the engine does not implement them.

## Converting

### From Unsloth's GGUFs

`qwen3_8_flash_next_gguf` reads Unsloth's GGUFs as it reads Flash-Next's: every matrix in its block
format ([Published artifacts](#published-artifacts)). `--model` needs only the release's
configuration and tokenizer files, not its safetensors. Each of Unsloth's quantized releases is
two shards: the model, and the n-gram table (`--source ngram`). The model's shard stores the MTP
block after the 40 layers (block 40, `nextn_predict_layers` 1), and `mtp` among the components
reads it from there; `--source mtp` takes an MTP GGUF instead. llama.cpp's exporter writes
matrices that read the same input as one tensor (`attn_qkv_gate`, `ssm_beta_alpha`,
`hc_{attn,ffn}_down_inject`); the converter splits them by rows. Where the GGUF stores n-gram hash
constants, they must equal those the config derives.

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B \
  --include '*.json' 'tokenizer-compat/*'
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir models/Qwen4-35B-A3B-GGUF \
  --include 'UD-Q4_K_M/*' mmproj-BF16.gguf

# The model without its table, with the Vision tower and the MTP block.
python3 -m tools.convert --model models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
  --source gguf=models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --source ngram=models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --source vision=models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name qwen4-35b-a3b --proposal --out models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer

# The table, as an artifact of its own.
python3 -m tools.convert --model models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components ngram \
  --source ngram=models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --device cpu --rows-per-chunk 65536 \
  --out models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
```

`--proposal` adds the proposal head: the rows of the output head for the tokens that the
repository's frequency ranking lists first ([Speculative decoding](cli.md#speculative-decoding)),
in the GGUF's blocks. Unsloth's other sizes were not converted.

### From the safetensors checkpoint

Two recipes read the release's safetensors. Both write the attention, Gated DeltaNet and embedding
Q8, the head Q6 and the n-gram table as FP8 rows; they differ in the experts:

| Recipe | Routed and shared experts | Routed experts of the 40 layers | Placements |
|---|---|---|---|
| `qwen3_8_flash_next` | gate and up Q4, down Q5, the shared expert Q8 (native rows) | about 18.5 GB | the device or pinned host memory, with the CPU share |
| `qwen3_8_flash_next_q8` | GGUF Q8_0 banks (8.5 bits a weight), the MTP block's too | about 34.2 GB | every placement: the device, pinned host memory or the artifact's files (`--expert-residency disk`), the CPU share, tensor parallelism |

The sizes are computed from the geometry (32.2 billion routed-expert weights). Disk residency and
tensor parallelism run GGUF block banks only, so the first recipe's experts take neither. The
n-gram table's 160,003,584 rows hold 128 values each (130 bytes as FP8 rows, 20.8 GB).

```bash
# Text, MTP block and the n-gram table in one file, experts as GGUF Q8_0 banks:
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_q8 \
  --components text,mtp,ngram --source ngram=models/Qwen4-35B-A3B \
  --out models/qwen4-35b-a3b-q8-ninfer-v3.ninfer
```

```bash
# The same with the release's Vision tower; the file is self-contained.
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_q8 \
  --components text,mtp,ngram,vision --source ngram=models/Qwen4-35B-A3B \
  --out models/qwen4-35b-a3b-q8-vision-ninfer-v3.ninfer
```

`--components text` writes the model without its table, and `--components ngram` the table
artifact, as for Flash-Next. A model without PLE converts with `--components text,mtp` and has no
table. Both recipes bind every one of the release's 32,931 parameters (text, MTP, n-gram table and
Vision tower) from its safetensors headers.

`qwen3_8_flash_next_q8` converts the release's weights: `--components text,mtp,ngram` writes 842
objects and 59.2 GB, and adding `vision` 1177 objects and 60.1 GB, in about eight and a half minutes
on 20 CPU cores (`torch 2.15.0+cpu`, `--rows-per-chunk 65536`). The n-gram table is 20.5 GB of that
file; leave `ngram` out to write the model without it. The Vision tower is the release's own
(`model.visual.*`, 335 BF16 tensors): `out_hidden_size` 2048 equals the text `hidden_size`, so
`--components vision` passes the converter's check, and Flash-Next's 2560-wide mmproj is not
needed.

## Running

```bash
hf download WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-v3 Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --local-dir models
hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3 \
  Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer --local-dir models

./build/apps/ninfer-serve models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --ngram-table models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
  --vision --max-context 32768
```

Serving one request at a time on one GPU with every expert, the engine drafts with the MTP block,
two tokens a round, each round ending at the first draft at or below probability 0.5; with host
experts it drafts three tokens a round, as Flash-Next does
([MTP](qwen3-8-flash-next.md#mtp-speculative-decoding)), also where the artifact carries RadixArk's
DFlash2 drafter, which `--spec dflash2` selects ([DFlash2 drafting](#dflash2-drafting)). The MTP
block's drafts go through the artifact's proposal head when it stores one; `--spec mtp
--full-draft-head` drafts through the whole head, as DFlash2's drafts do unless `--lm-head-draft`
asks for the proposal head, and `--spec none` decodes without drafts. [Speed on an RTX
3090](#speed-on-an-rtx-3090) compares them.

The [Flash-Next guide](qwen3-8-flash-next.md#run) applies: one GPU with every expert, the experts
in pinned host memory with a device cache (`--expert-residency host`) or in the artifact's files
(`--expert-residency disk`), the CPU share of a decode call's misses (`--expert-dma-share`), MTP
drafting (`--spec mtp`), pipeline stages (`--devices`) and tensor parallelism (`--tensor-parallel`:
Gated DeltaNet key heads, sparse-attention KV heads and routed experts), every Flash-Next
`--kv-dtype`, one to 64 concurrent requests, the context cache, and images through the Vision
tower (`--vision`, either resident on the device with `--vision-residency resident` or streamed from
pinned host memory on demand with `--vision-residency overlay`; `cpu` is refused for this family;
video is not checked on this model). Disk residency and
tensor parallelism need GGUF expert banks: the published artifacts, or the
`qwen3_8_flash_next_q8` recipe.

What differs at hidden 2048:

- The Gated DeltaNet a and b projections have 32 rows (one a value head), no whole 128-row tile of
  the GGUF matrix kernel. Up to 64 columns they take the vector kernel in groups of eight columns,
  above that the BF16 dequantization with cuBLAS ([GGUF products](gguf.md#products)).
- A KV head of the sparse attention serves eight query heads. Prompt calls of more than eight
  tokens attend on tensor cores where that measured faster than the SIMT kernel
  ([measurements](#prompt-attention-on-tensor-cores)).

## Checks on the release

On one RTX A6000 (48 GB, 300 W of 300 W, driver 595.112.07, CUDA 13.4.3, the build for
`75;80;86;89;120a`, 2026-12-04), with the first build of this model and the first three published
artifacts (before the proposal head and the decode kernels of hidden 2048):

| Check | Result |
|---|---|
| `ninfer_linear_gguf_test` | 234 cases pass, among them every format at K = 2048 with 32 and with 200 rows |
| `ninfer-perplexity`, the first 40 KB of `wikitext/00.txt` (9,450 targets, context 4,096, stride 2,048, BF16 KV), each model with the table it names | UD-IQ1_S 6.711792, UD-Q4_K_M 6.586407, Q8_0 6.565311 |
| The same with the other table | Q8_0 with the IQ4_NL table 6.560306, UD-Q4_K_M with the Q8_0 table 6.582979 |
| UD-Q4_K_M with INT8 KV and the context of 4,096, experts in host memory and on disk | 6.573124 both, the same total NLL |
| llama.cpp's `llama-perplexity` (1579b02, 2026-12-04) on the same GGUFs and text, `-c 4096` | the 2,048 targets both score at the same positions (llama.cpp's second chunk, NInfer's third window): NInfer's mean NLL 0.76% (UD-IQ1_S), 0.35% (UD-Q4_K_M) and 0.32% (Q8_0) higher; with `-c 2048` on Q8_0, the three windows that match chunks differ by 闁?.12%, +0.33% and 闁?.24% |
| Greedy decode after a 133-token code prompt (`examples/cli/messages/scenario_code_python.json`), 256 tokens, thinking off | the table below; MTP's tokens are plain decoding's in all three |
| Chat, UD-Q4_K_M, a train from 9:40 to 13:05 | at effort `low` (117 tokens with the reasoning) and with thinking off: "The trip takes 3 hours and 25 minutes." |
| Vision, UD-Q4_K_M, `examples/cli/messages/image_chart.json` | `NIFER VISION 731闁?闁挎稒绋戞稊蹇旂瑹椤? the title, the three red circles, the blue square on the left |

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

With host experts the engine drafts three tokens a round and keeps 2.67 GiB (UD-Q4_K_M) or
2.83 GiB (Q8_0) of weights on the GPU beside the expert cache; greedy prose without drafts decoded
at 126.6 and 109.5 tok/s, so drafting gained 20% and 3.6% on prose, 41% and 20% on code. Every run
with drafts wrote the tokens of the same run without them. The host-expert rows and the five prompts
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
  before the decode form changed. The down rows keep the call's unrolling: the narrower ones made
  them slower.
- Two drafts a round decode faster than three at this step cost. Through the whole head with the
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
  router launch took 7.8 绾板 instead of 11.9, and UD-IQ4_XS (two passes each) decoded 169.9-170.1
  tok/s without drafts instead of 165.8-166.3, with automatic drafting 251.8-252.5 instead of
  247.1-247.7 on code and 210.7-211.5 instead of 206.2-207.3 on greedy prose. Qwen3.8-Flash-Next's
  Coder IQ1_M with host experts (one pass) decoded 80.4 and 85.5 tok/s without drafts on code and
  prose instead of 78.4 and 83.9, 106.8 and 99.2 with three MTP drafts instead of 105.6 and 97.5,
  and 119.1 and 113.6 with automatic drafting instead of 118.2 and 112.1. Every run wrote the
  tokens of the build before. The same sort with its passes and rounds unrolled made the launch
  9.2 纰宻 and UD-IQ4_XS 168.0-168.7 tok/s without drafts.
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

### Prompt length

The same card and artifact, 256 greedy tokens without thinking after the code prompt and after the
first 4, 17, 69, 138 and 276 KB of `eval/corpora/perplexity-1m/data/wikitext/00.txt` and `01.txt`
with a request to summarize them; a context of 36,864 with BF16 KV, 66,560 with INT8 KV; prompt
chunks of 1,024 tokens; one run per cell. Tok/s, with the tokens a round kept; the last column is
[RadixArk's drafter](#dflash2-drafting) with Q8_0 projections, four drafts and the floor 0.7:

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

### Long contexts with device experts

With device experts on one GPU, the sparse-attention KV streams from pinned host memory, as with
host experts, where every position's KV would take more than half the device memory free after the
weights (`--kv-resident auto`, the default): 32,768 positions' blocks stay on the device, 16,384
where a drafter runs and the indexer would take more than half that memory, which then also scores
a prompt chunk's queries in spans ([streamed KV](qwen3-8-flash-next.md#streamed-sparse-attention-kv)).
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
instead of 313, with the same prompt chunks and KV blocks on the device and 2.5 GiB of workspace
instead of 2.9; not profiled) and 8.16k instead of 8.59k on the RTX 5090. For a prompt that long the
RTX 3090 finishes sooner with host experts. Every run wrote the tokens of the run without drafts,
and device experts wrote those of host experts.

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
ran at 1.62k tok/s with its block (its prompt pass and the memory it takes; not profiled), so host
experts still finish a 1,048,098-token prompt with 256 tokens sooner (368 seconds instead of
649). At 917,504 positions the 32,768-position pool also fits beside MTP and decoded 120.8 tok/s
with the same tokens; at 786,432 positions MTP starts without either measure, and runs without
drafts take neither. Every run at 1,048,098 tokens wrote the tokens of the run without drafts.

## DFlash2 drafting

RadixArk's [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), an
SGLang release of BF16 safetensors (790 MB), drafts a block of tokens from the features of five of
the model's layers ([the drafter](maintainer/dflash.md#qwen4-35b-a3b)). The published artifacts do
not carry it; `attach_dflash2.py` appends it to one:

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
251 MB less in the artifact and on the GPU (0.5 GiB of weights instead of 0.8). Without `--spec`
the engine still drafts with the MTP block; `--spec dflash2 --draft-tokens 4 --draft-min-p 0.7`
drafts with RadixArk's drafter (up to seven tokens a round), which pays on math and code without
thinking and loses on prose.

One RTX 3090 (350 W, CUDA 13.4.3, 2026-12-04), UD-IQ4_XS with the IQ4_NL table, BF16 KV and a
context of 8,192, one run per cell: AIME 2026 problem 1
(`examples/cli/messages/long_decode_aime26_01.json`) with thinking, the repository's code and prose
prompts without thinking (256 tokens) and with thinking (512 tokens), greedy except sampled prose
at the release's settings. Tok/s, with the tokens a round kept:

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---:|---:|---:|---:|---:|---:|
| none | 165.1 | 165.2 | 164.4 | 162.7 | 162.3 | 161.6 |
| MTP, 2, floor 0.5 (automatic) | 271.0 (2.66) | 241.8 (2.33) | 198.7 (1.81) | 235.3 (2.19) | 209.9 (1.92) | 193.8 (1.76) |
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
(greedy prose 113.2-116.1 tok/s). The n-gram lookup (`--lookup-ngram 3`) beside the MTP block or
four DFlash2 drafts was 2-11% slower on AIME and code and within 1.6% on prose.

A drafter layer's projections that read the same input run as one call, the GGUF ones in shared
launches of the vector kernel, and the candidate selector keeps each column's best tokens in
registers. With four drafts at the floor 0.7 (Q8_0 projections, device experts; another RTX 3090 at
350 W, its default limit, driver 610.57.04, Ryzen 9 7945HX, PCIe 4.0 x16, 2026-12-05; two
alternating passes) DFlash2 decoded 270.7-271.3 tok/s on code instead of 262.6-263.1 and 188.1 on
greedy prose instead of 181.1-181.4, and each run wrote the tokens of the build before.

`attach_dflash2.py` also gives the drafter a Use of the base artifact's proposal head, and `--spec
dflash2 --lm-head-draft` then projects the drafts through its 131,072 rows instead of the whole
head. On the same card (four passes) that was 2.6% slower on code, 2.82 tokens a round instead of
3.02 (three runs; the first ran 18% slower, 222.9 tok/s, for no cause found), and 2.2% and 1.7%
faster on greedy and sampled prose, so DFlash2 drafts through the whole head unless
`--lm-head-draft` asks for the proposal head. A drafter attached without that Use refuses
`--lm-head-draft` until it is attached again.

With device experts a round of two to four DFlash2 requests verifies at most eight tokens, the
widest call of the GGUF vector kernels: three drafts a request for two requests, one for three or
four. Five or more requests verify every draft, and host or disk experts keep every draft at any
count. `ninfer-serve` with `--max-concurrency 4`, four drafts at the floor 0.7 and bursts of
256-token chat requests, one run a cell, in aggregate tok/s (a lone request's runs of the same code
differed by up to 8.5%, its prompts carrying a nonce of their own each run):

| Card | Requests | Every draft | At most eight tokens a round |
|---|---:|---:|---:|
| RTX 3090 | 2 | 246.0 | 250.9 |
| RTX 3090 | 3 | 263.3 | 282.9 |
| RTX 3090 | 4 | 270.5 | 315.5 |
| RTX 5090 | 2 | 453.7 | 487.6 |
| RTX 5090 | 3 | 469.5 | 538.8 |
| RTX 5090 | 4 | 539.8 | 580.4 |

At six and eight requests on the RTX 5090 (`--max-concurrency 8`) no drafts decoded 590.0-600.0
and 648.4-662.5 tok/s in aggregate against every draft's 590.9 and 606.6, but slower in the steady
part of the burst (618.3-632.7 and 679.8-694.3 against 683.9 and 697.5), so five or more requests
keep every draft. On the RTX 3090 the drafter ran out of memory at `--max-concurrency 8`, before
this limit too. Qwen3.8-Flash-Next's Coder IQ1_M release with host experts (`--spec dflash2`,
RTX 3090) decoded slower within eight tokens, 122.0 and 124.0 tok/s at two and four requests
against 127.4 and 156.5.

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

## Prompt attention on tensor cores

A prompt call of more than eight tokens attends on tensor cores or on the SIMT kernel by the
cache's storage and the card's generation, as the sparse-attention kernel measured both at eight
query heads per KV head (two KV heads, 1,024 queries over 2,051 positions, the median of 20 runs
each). SIMT time over tensor-core time, above 1 where tensor cores are faster:

| Storage | RTX 3090 | RTX 5080 | RTX 2080 Ti |
|---|---|---|---|
| `bf16` | 2.26 | 2.59 | 0.28 |
| `fp16` | 1.37 | 1.51 | 1.34 |
| `bf16p` | 1.12 | 1.03 | 0.23 |
| `int8`, `rk8v4`, `fp8`, `k8v4`, `nvfp4` | 0.84-0.89 | 0.78-0.86 | 1.21-1.36 |
| `rk4v4`, `rk4v4-e8`, `rk2v4-e8` | 0.82-0.84 | 0.74-0.78 | 1.17-1.24 |

Ampere and Blackwell cards take tensor cores for `bf16`, `fp16` and `bf16p`; Turing cards for every
storage that the kernel decodes to FP16 tiles (all but `bf16` and `bf16p`, whose BF16 MMAs Turing
emulates). Volta emulates every MMA and keeps the SIMT kernel. The RTX 5080's `bf16p` margin is 3%.
