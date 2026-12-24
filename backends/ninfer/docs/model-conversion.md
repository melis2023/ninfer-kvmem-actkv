# Conversion recipes by model

Select compatible input files and companion weights for a specific family.

[Return to Weight conversion](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html)

## Ternary Bonsai 2 and 2.5 27B

`bonsai2_27b_ternary` ([`ternary.py`](../tools/convert/ternary.py)) builds a Qwen3.8-27B artifact
whose text tower comes from PrismML's `Ternary-Bonsai-2-27B-PQ2_0.gguf`, or from a Bonsai 2.5
release in either of its two ternary forms. Every text projection except the GDN A/B controls, the
output head and the token-embedding table are stored without rounding: PQ2_0 rows as
`t2_g128_fp16` (the ternary codes and their per-128 scales), PTQ1_0 rows as `gguf_ptq1_0`, their
28-byte blocks byte for byte ([GGUF block formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats)). Those
matrices are Hadamard-rotated in the checkpoint, so each projection's Uses carry the
`hadamard_signs` auxiliary of its input width (three shared vectors in total), and the runtime
rotates the matching activations. The token table has no Use of its own: the runtime restores each
gathered row to the primal basis with the hidden-width signs that the output head carries. The
recipe also undoes llama.cpp's exporter conventions: GDN value heads return from the tiled to the
grouped order, norms from `1 + w` to `w`, and `ssm_a` to `A_log`; Bonsai 2.5 stores its GDN
controls as F32 words, which the recipe takes only when BF16 holds every one exactly. Vision and the
frontend resources come from the Qwen3.8-27B checkpoint, which shares the geometry, or Vision from
the release's `mmproj` GGUF with `--source vision=` (in the official Vision formats). The published
Bonsai 2 artifact
takes its MTP head and DFlash2 adapter from ProCreations' heads trained on Bonsai 2 itself
([MTP](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-MTP),
[DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2)), which accept more drafts
than the vanilla ones. The recipe stores the adapter's feature, output and MLP projections in Q4,
since against a 2.125-bit target the drafter is a large share of every draft step's bytes; the
fused query/key/value projection stays Q8, which its three-output op requires.

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe bonsai2_27b_ternary \
  --source ternary=/path/to/Ternary-Bonsai-2-27B-PQ2_0.gguf \
  --source mtp=/path/to/Ternary-Bonsai-2-27B-MTP/model_mtp.safetensors \
  --source dflash2=/path/to/Ternary-Bonsai-2-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name bonsai2-27b \
  --out models/bonsai2_27b.ninfer
```

Without `--source mtp` the MTP head comes from the checkpoint, and `--source
dflash2=/path/to/Qwen3.8-27B-DFlash2` selects z-lab's adapter. `--proposal` takes the proposal
head's rows from the ternary output head itself: PrismML's rows of the 131,072 most frequent
tokens, in their own encoding (T2 or PTQ1_0 blocks) and with the head's rotation, so a draft through
the proposal head scores those tokens exactly as the full head does. It adds 170 MiB to the Bonsai 2
file; a drafter loads it unless `--full-draft-head` keeps the drafts on the full head.

Bonsai 2.5's `-mtp` GGUFs carry PrismML's MTP head as block 64: one layer in Q4_0 blocks, which
PrismML fine-tuned from Bonsai 2's head (itself started from Qwen3.8-27B's). With `--components
...,mtp` and no `--source mtp`, the recipe stores its blocks byte for byte as `gguf_q4_0`; the head
reads the Engine's ordinary, unrotated activations. Bonsai 2.5 has no DFlash2 adapter. The two
published artifacts:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe bonsai2_27b_ternary \
  --source ternary=/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --source vision=/path/to/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name bonsai2.5-27b \
  --out models/Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer
```

`--source ternary=.../Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` gives the PQ2_0 artifact. `--model`
needs only the checkpoint's configuration and tokenizer files here. PQ2_0 and PTQ1_0 hold the same
ternary values and scales; PTQ1_0 packs them in 1.75 bits per weight instead of 2.125.

A named source whose path ends in `.gguf` opens as a GGUF file; the recipe validates its header,
tensor set and Hadamard metadata before reading anything. Both Bonsai releases also take the
looped Qwen3.8-27B adapter ([a loop adapter](#a-loop-adapter)).

## A loop adapter

A Qwen3.5-core dense model, Qwen3.8-Flash-Next, Qwen4-35B-A3B and DeepSeek-V4.1 take a
recurrent-depth loop adapter ([loop adapters](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)) as an overlay, an artifact of its
own that the engine attaches to the model's artifact (`--loop-adapter`): `--recipe loop_adapter
--components loop --source loop=ADAPTER.safetensors` stores the adapter's tensors as published
(FP32), with its metadata from the `.json` of the same name beside it; `--model` names the base
checkpoint, whose config gives the widths, and none of its weights is written. `--components
loop,mtp` adds an MTP head (`--source mtp=HEAD.safetensors`, its projections Q8), which then
replaces the model's own. An overlay's metadata says `overlay: true`; its components target the
base artifact's `text`, and the loader checks the adapter against that artifact's geometry.
`--components ...,loop` beside `text` bakes the adapter into the model's artifact instead.
`--mtp-hidden pre_norm` marks an MTP head that reads the last layer's residual before the final
norm, as the Looped-Qwen3.8-27B release's calibrated head does (`--source
mtp=model-mtp.safetensors`); the default, `final_norm`, is the base releases'. Commands and the
published adapter: [Looped Qwen3.8-27B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#converting).

A DeepSeek-V4.1 adapter, kforge's sushi export (`sushi-dsv41-loop-v1`), converts the same way from
the export's directory (`--source loop=DIR`), with `--model` naming a directory with
DeepSeek-V4.1's `config.json`. The export records no run settings: `--loop-passes`,
`--loop-cd-omega` and `--loop-cd-ref` set the overlay's defaults. Commands and the published
overlays: [Looped DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#converting-the-deepseek-v41-adapter).

## A mixed-precision Qwen3.8-27B GGUF

`qwen3_8_27b_gguf` ([`gguf_blocks.py`](../tools/convert/gguf_blocks.py)) imports a Qwen3.8-27B GGUF
that assigns its own ggml block type to every tensor, such as ISTA-DASLab's [GSQ-RCO
releases](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF). The text projections, token
table, output head and, in an `-mtp` file, the MTP head keep their blocks: each is stored as the
matching `gguf_*` format in the `gguf_blocks_v1` layout, so a row of the artifact is a row of the
GGUF, byte for byte, and nothing is requantized. The one exception is the GDN controls
(`ssm_alpha`, `ssm_beta`), which the Engine takes in BF16: an export that stores them as Q8_0
blocks, as Underdog-Saluki's releases do, has their values rounded to BF16.
`--source mtp=HEAD.safetensors` replaces the file's MTP head with another one, such as the looped
release's calibrated head, whose projections take the official recipe's Q8 rows. An untied BF16
output head, which some community builds keep beside their blocks, is stored as `bf16` with the same
words; no other unquantized type is accepted. Every block type that llama.cpp multiplies is supported
([GGUF block formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats)). The recipe undoes llama.cpp's Qwen3.5 exporter
conventions the same way `bonsai2_27b_ternary` does, by row gathers and exact small-tensor
transforms. The one convention a row copy cannot undo is the tiled value-head order of the GDN
output projection's (`ssm_out`) input columns. Its stored blocks keep that order, and importing
them gives the Use an `input_columns` auxiliary: the runtime reads the activation through that
permutation when it quantizes it. The source's values, like every source's, are in the grouped
order of the logical parameter. Only the GGUF linears read a gather, so the converter refuses an
`input_columns` auxiliary on any other format and the loader refuses an artifact that has one.
Vision comes from the release's `mmproj` file in the official Vision formats, DFlash2 from
`--source dflash2`, and `--proposal` gathers the proposal head's rows from the output head in its
own block format.

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_gguf \
  --source gguf=/path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  --source vision=/path/to/mmproj-Qwen3.8-27B-BF16.gguf \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_gsq_rco_iq3_s.ninfer
```

`--model` needs only the base checkpoint's configuration and tokenizer files. The products that
serve these formats are described in [GGUF block formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html).

A recipe file can start from `qwen3_8_27b_gguf` and give some parameters native formats. A
value-reading method (`grouped_absmax`, `grouped_search`, `cast_direct`) quantizes the GGUF's
represented values, a second rounding, in the grouped column order, and the native matrix needs no
gather. `grouped_search` can weight them with an imatrix from `tools.convert.imatrix`, whose
`ssm_out` vectors are in the same grouped order:

```python
from tools.convert.gguf_blocks import qwen3_8_27b_gguf


def configure(model, recipe, sources):
    qwen3_8_27b_gguf(model, recipe, sources)
    recipe.assign("text/layers/*/gdn/output", format="q6_g64_fp16", method="grouped_absmax")
```

### A condensed vocabulary

A GGUF can have its vocabulary condensed: pruned to fewer token rows and numbered anew, as
[bsaleh03's ASCII-Condensed prune tools](https://github.com/bsaleh03/ASCII-Condensed-prune-tools)
do. fakezeta's
[Qwen3.8-27B-UD-Q3_K_XL-Condensed-P2](https://huggingface.co/fakezeta/Qwen3.8-27B-UD-Q3_K_XL-Condensed-P2)
keeps 141,141 of the 248,320 rows (140,898 tokens and 243 unused rows) and moves `<|endoftext|>`
from 248044 to 140865. `qwen3_8_27b_gguf` takes the token table's row count from the GGUF and
holds the output head to it. The GGUF products multiply whole 128-row tiles, so the recipe appends
zero rows to the token table and the head up to the next multiple of 128 (141,184 rows). A zero
block has a zero scale, so these rows decode to zeros. The tokenizer's domain ends below them and
below the GGUF's unused rows, so sampling, log probabilities and draft acceptance never reach them,
as with the official model's 243 rows past its 248,077 tokens.

The token ids in the frontend resources must change with the rows.
`python -m tools.convert.condense_vocabulary` writes the `--model` directory from the GGUF and the
original checkpoint's files:

- `tokenizer.json` with the GGUF's tokens at their GGUF ids and the GGUF's merges, in the original
  file's structure, and `tokenizer_config.json` with its added tokens at the new ids;
- `config.json` and `generation_config.json`, with each `*_token_id` moved to the new id of the
  same token text and `vocab_size` set to the padded row count;
- copies of the chat template and the Vision processor configurations;
- with `--ranking-out PATH`, the proposal head's token-frequency ranking at the new ids, for
  `--proposal --ranking PATH`.

The tool stops if the GGUF lacks an added token or a configured id. The recipe refuses a `--model`
directory whose `vocab_size` is not the padded row count or whose tokenizer puts a token at a
different id than the GGUF:

```bash
python3 -m tools.convert.condense_vocabulary \
  --gguf /path/to/Qwen3.8-27B-UD-Q3_K_XL-Condensed-P2-mtpQ4.gguf \
  --original /path/to/Qwen3.8-27B \
  --out /path/to/Qwen3.8-27B-condensed \
  --ranking-out /path/to/ranking.condensed.i64
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B-condensed \
  --recipe qwen3_8_27b_gguf \
  --source gguf=/path/to/Qwen3.8-27B-UD-Q3_K_XL-Condensed-P2-mtpQ4.gguf \
  --source vision=/path/to/mmproj-BF16.gguf \
  --components text,vision,mtp \
  --proposal --ranking /path/to/ranking.condensed.i64 \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_condensed.ninfer
```

Such a model drafts with MTP and context lookup only (`--spec mtp`, with or without
`--lookup-ngram`). The DFlash, DFlash2 and DSpine drafters were trained to predict the official
ids: DFlash2's candidate codebooks and DSpine's sender table have the official 248,320 rows, and
the sparse draft acceptance of both takes the official 248,077 tokens. The recipe refuses the
`dflash` and `dflash2` components with a condensed vocabulary, and the runtime refuses
`--spec dflash`, `dflash2` and `dspine`.

The Qwen3.8-Flash-Next and Edge0 recipes (`qwen3_8_flash_next_gguf`, `edge0_pack`) require the
official 248,320 rows: their per-layer embedding reads n-gram table rows at hashes of the official
token ids, so a condensed vocabulary would also need a table hashed over the new ids.

## Qwen3.8-Flash-Next GGUF releases

`qwen3_8_flash_next_gguf` ([`qwen4_exp_gguf.py`](../tools/convert/qwen4_exp_gguf.py)) imports the
model shard of a Qwen3.8-Flash-Next GSQ-RCO release the same way: every matrix keeps its block type,
the 512-expert banks stay expert-major (one expert is one contiguous byte range), and the exporter's
conventions are undone by row gathers and exact small-tensor transforms. The release's second
shard, the n-gram table, is the `ngram` component: the model always records the table's hash
constants, row format and SHA-256. BF16, IQ4_NL and Q8_0 (Q8PLE) table rows keep their
stored bytes; the larger formats are the recommended ones
([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)). `--components` decides where the
rows go -- `text,ngram` (the default) into the model's artifact, `text` nowhere (the model reads a
table artifact at run time), `ngram` into a table artifact without a model. The runtime reads only
the rows each token addresses. `mtp` beside `text` adds the MTP block from one of Unsloth's MTP
GGUFs (`--source mtp=...shared-Q8_0.gguf`, block 48 with `nextn.*` tensors): its fused input projection
`eh_proj` splits between blocks into `fc_embedding` and `fc_hidden`, its norms drop their `1 + w`,
and its hyper-connection matrices keep their Q8_0 blocks. The text model's hyper-connection
matrices, BF16 in the GSQ-RCO GGUFs, are the one thing the recipe re-quantises: to ggml Q8_0 by its
reference rounding, which halves the largest share of a decoded token's weight reads. Commands,
runtime options and measurements:
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html).

## Qwen4-35B-A3B GGUF releases

`qwen3_8_flash_next_gguf` reads Unsloth's Qwen4-35B-A3B GGUFs with the release's `config.json` and
`tokenizer-compat` files as `--model`. Each quantized release is two shards, the model and the
n-gram table (IQ4_NL, Q5_1 or Q8_0 rows of 128 values, all of which the runtime decodes). A BF16 table GGUF, as ISTA-DASLab and Unsloth publish it, converts with `--components ngram`
and is the recommended table ([the n-gram tables](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)). The model
shard holds the MTP block after the 40 layers (`nextn_predict_layers` 1), which the `mtp` component
reads without `--source mtp`, and llama.cpp's concatenated matrices (`attn_qkv_gate`,
`ssm_beta_alpha`, `hc_{attn,ffn}_down_inject`), which the converter splits by rows. Hyper-connection
matrices that a release stores in Q4_K or Q5_K become Q8_0 rows, as Flash-Next's BF16 ones do.
Commands, the published conversions and their checks: [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html).

## Qwen4 DMTP companion

`dmtp_bf16` converts the [Qwen4-35B-A3B drafter](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dmtp-drafting) into a
standalone `dmtp` component. It keeps all 121 tensors in BF16. The target supplies its own
embedding, MTP block and output head at startup. Do not pass a target or other component
with this recipe.

```sh
python3.11 -m tools.convert --model checkpoints/Qwen4-35B-A3B-dmtp \
  --recipe dmtp_bf16 --device cpu --out models/Qwen4-35B-A3B-DMTP-BF16-ninfer-v3.ninfer
```

## Edge0 release folders

`edge0_pack` ([`edge0.py`](../tools/convert/edge0.py)) imports an Edge0 release folder
(`--source pack=FOLDER`) with `--model` holding the base Qwen3.8-Flash-Next's configuration and
tokenizer files: the skeleton GGUF as the Flash-Next recipe imports it, and the latent MoE beside it,
its expert, encoder and decoder rows byte for byte. The text configuration gains `latent_moe` (the
latent width, the 8 groups and which scales the artifact stores). The FP8 n-gram table becomes
`fp8_e4m3fn_row_fp16` rows with the release's one scale in each row, and `--components` places it as
for Flash-Next. Commands, runtime options and the mathematics: [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html).

## Dense Qwen4 checkpoints

`qwen4_dense` reads a dense Qwen4 (`Qwen4ForCausalLM`) safetensors checkpoint through the
Flash-Next converter ([`qwen4_exp.py`](../tools/convert/qwen4_exp.py)): the same hyper-connection,
Gated DeltaNet and sparse-attention tensors, a SwiGLU MLP in every layer and in the MTP block, and
no PLE, so no n-gram table. No GGUF layout of dense Qwen4 exists, so `--source gguf` and `--source
pack` are refused for it.
Commands, the accepted geometry and the checks: [Dense Qwen4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html).

## Qwen4-35B-A3B checkpoints

`qwen3_8_flash_next` and `qwen3_8_flash_next_q8` read a Qwen4-35B-A3B safetensors checkpoint through
the Flash-Next converter, which takes its config's hidden width of 2048 and 256 experts of width
512. The second writes the experts as GGUF Q8_0 banks, so its artifact takes disk residency and
tensor parallelism. A checkpoint whose regular tokenizer files are in `tokenizer-compat/` (the root
holding a tiktoken vocabulary, as in the release) is read from there. Both recipes bind every
parameter of the release from its safetensors headers; neither has converted its weights.
`qwen3_8_flash_next_nvfp4` and its `_hc8` and `_hc12` forms read a ModelOpt NVFP4 checkpoint of the
model ([`qwen4_exp_nvfp4.py`](../tools/convert/qwen4_exp_nvfp4.py)): a routed expert's E2M1 codes
and E4M3 block scales go into a ggml NVFP4 bank without requantization, its matrices' multipliers
into the layer's FP32 expert scales, and `--source ngram` names a table GGUF of the stock model or
the checkpoint's own FP8 table. Commands, the accepted geometry and the checks:
[Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html).

## Gemma 4 GGUF releases

`gemma4_gguf` ([`gemma4.py`](../tools/convert/gemma4.py)) imports the text model of
`google/gemma-4-26B-A4B-it-qat-q4_0-gguf` with `--model` holding the Hugging Face release's
`config.json`, tokenizer, `chat_template.jinja` and `generation_config.json` and `--source
gguf=...` the GGUF. The expert banks stay expert-major, the router's input scale and the per-expert
output scales stay vectors the runtime applies, and the norm weights are stored as Gemma applies
them (`w`, not `1 + w`). `--components text,mtp --source mtp=...` adds the multi-token-prediction
assistant from a llama.cpp `gemma4-assistant` GGUF as the `mtp` component, checked against the
target's head geometry and width. Commands, runtime defaults and measurements: [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html).

## Flint GGUF releases

`flint_gguf` ([`flint.py`](../tools/convert/flint.py)) imports Flint from a llama.cpp GGUF of
`RecursiveSI/flint` with `--model` holding the Hugging Face release's `config.json`, tokenizer,
`chat_template.jinja` and `generation_config.json` and `--source gguf=...` the GGUF. It checks the
GGUF's metadata against the config (the block geometry, the sliding-window and rotation patterns,
the RoPE base, sigmoid gating with normalized weights, the expert widths) and imports every row as
stored: llama.cpp keeps the experts' gate and up projections as two banks, which the artifact
interleaves per expert ([gate rows; up rows] of expert 0, then expert 1), moving whole rows only.
Where the two have different block types, as in many of bartowski's files, they stay two banks; so do
Hy4-Flash's and DeepSeek-V4.1's.
Commands, runtime defaults and measurements: [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html).

## DeepSeek-V4.1-Flash GGUF releases

`deepseek_v41_gguf` ([`deepseek_v41.py`](../tools/convert/deepseek_v41.py)) imports
DeepSeek-V4.1-Flash from ISTA-DASLab's split GGUF with `--model` holding the base release's
`config.json` and tokenizer, `--source gguf=` the first shard (the others are found beside it) and
`--source engram=` the Engram GGUF. It reads both layouts of these GGUFs and converts either to the
same artifact: llama.cpp's own (b11870 and newer, ISTA-DASLab's files since 2026-10-27), whose
split ends with the Engram GGUF as its last shard (a link beside the others, or absent), and the
earlier layout of ISTA-DASLab's llama.cpp branch. It checks the GGUF's metadata against the config
(the block geometry, the compression ratios, the hyper-connections, the expert widths and scale,
the Engram blocks and the ranges of their hash constants) and imports every row as stored. A build
with fewer routed experts per block than the release, such as the Coder, converts with its GGUF's
expert count. The release ships no Jinja chat
template: the recipe stores its own transcription of the release's encoder and generation defaults
([`templates/deepseek_v41`](../tools/convert/templates/deepseek_v41)) unless `--model` or
`--resource` provides them. `--components text` stores the model alone, naming its table by the
SHA-256 of its rows, and `engram` that table artifact, the layout the published conversions use;
`text,engram` (the default) stores both in one file. `--resource engram.hot=PATH` stores a hot-row
profile made by `ninfer-ngram-profile` beside the stored Engram table as
`engram.resources.hot_profile`, after checking its row IDs and the Engram hash and token map it was
counted for against `--source gguf`, which a table alone then also needs; the table's bytes and
digest stay the same. Commands, runtime defaults and measurements: [DeepSeek-V4.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html).

## Inkling 2 GGUF releases

`inkling2_gguf` ([`inkling2.py`](../tools/convert/inkling2.py)) imports Inkling 2 Mini from a
llama.cpp GGUF of `thinkingmachines/Inkling-2-Mini` with `--model` holding the release's
`config.json`, tokenizer, `chat_template.jinja` and `generation_config.json` and `--source gguf=`
the GGUF. It reads both layouts of Unsloth's repository: llama.cpp's `inkling2_loop` of its root
files (24 blocks, the loop's message queries and controllers per block) and the earlier `inkling2`
in `Old_Support/` (48 unrolled blocks in the metadata, the queries global). Both convert to the same
payload byte for byte. It checks the GGUF's metadata against the config (the stored and visited
layers, the sliding-window pattern, the attention and expert geometry, the softcap) and imports
every row as stored. `--components text,vision,dspark` adds the vision tower from `--source vision=`
(the release's mmproj, projector `inkling2v`) and the DSpark drafter from `--source dspark=`
(llama.cpp's mainline architecture `dflash`, Unsloth's root `dspark-Inkling-2-Mini-Q8_0.gguf`, its
Markov output folded with the head; the earlier `dspark-Inkling-2-Mini-Q8_0_Old.gguf` is refused). Commands, runtime defaults and measurements: [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html).
