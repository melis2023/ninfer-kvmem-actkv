# Weight conversion

NInfer's converter creates `.ninfer` artifacts from local weights and a Python recipe. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Run the commands below from the repository root.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts,
and Qwen3.6-35B-A3B groupwise-int. Update your checkout to the current `master` and
[rebuild NInfer](../README.md#building), then run with Python 3.11:

```bash
python3 tools/upgrade_ninfer_v2_to_v3.py \
  models/qwen3_8_27b_nvfp4.ninfer \
  models/qwen3_8_27b_nvfp4.v3.ninfer
```

The output must use a new path. After upgrading, use it directly or rename it to replace the
original file. Stored weight values and formats are preserved. The upgrade also installs the
matching template from `tools/chat_templates/`. Published SHA-256 checksums apply only to
downloaded files.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default; `--device cpu` selects CPU conversion. PyTorch runs one thread per CPU the process may
use, capped by a container's CPU quota; `OMP_NUM_THREADS` overrides that. The input paths below are
placeholders for your local checkpoint directories.

For Qwen3.6-27B floating-point source weights:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --proposal \
  --name qwen3.6-27b \
  --out models/qwen3_6_27b.ninfer
```

`--components` defaults to `text` (`text,ngram` for Qwen3.8-Flash-Next). Include only the optional
components you want to distribute.
Flash-Next also accepts `--layers A..B` for a zero-based, half-open source layer slice with its
embedding and head. Source indices survive in provenance; runtime blocks are renumbered from
zero. A slice without PLE needs no n-gram table. These are qualification models, not full-model
quality candidates; see [Flash-Next conversion](qwen3-8-flash-next.md#convert).
Flash-Next conversions storing the n-gram table also embed `ngram.hot` from the checkpoint
directory when present. `--resource ngram.hot=PATH` selects a different profile made by
`ninfer-ngram-profile`. The converter checks its hash constants and row IDs before writing it
as `ngram.resources.hot_profile`; standalone table artifacts need no frontend resources.
The profile changes residency selection, not table bytes or the table digest.
`--proposal` adds the indexed proposal head used by speculative decoding; it uses the repository's
token ranking and defaults to 131,072 rows. The ordinary full-vocabulary output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `qwen3_6_27b` | Q4/Q5 projections, Q6 vocabulary weights | None |
| `qwen3_8_27b` | Q4/Q5 projections, Q8 vocabulary weights | None |
| `qwen3_8_27b_q6` | Q4/Q5 projections, Q6 MLP gate/up, Q8 vocabulary weights | None |
| `qwen3_8_27b_imatrix` | `grouped_search` with signed scales; Q4/Q5 projections, Q4 mixer outputs and MLP down in layers 36-63, Q4 embedding, Q6 head | `imatrix` |
| `qwen3_6_35b_a3b` | Q4 experts, Q5/Q6 expert down, Q8 shared/projection weights | None |
| `qwen3_6_35b_a3b_nvfp4` | Imported NVFP4 routed and shared experts, Q8 projection weights, Q8/Q6 vocabulary weights | `quantized` |
| `qwen3_6_27b_nvfp4` | Imported NVFP4, selected BF16 projections, Q8 vocabulary weights | `quantized` |
| `qwen3_8_27b_nvfp4` | Imported NVFP4/FP8, FP8 embedding generated from BF16 | `quantized` |
| `qwen3_8_27b_nvfp4_nvidia` | nvidia/Qwen3.8-27B-NVFP4 (ModelOpt AutoQuant): imported NVFP4 MLP projections and per-row FP8 attention and GDN projections; FP8 embedding, and the NVFP4 output head re-quantized to FP8 | `quantized` |
| `qwen3_8_27b_nvfp4_orcarouter` | orcarouter/Qwen3.8-27B-Uncensored-NVFP4 (GPTQ compressed-tensors): imported NVFP4 MLP projections in layers 0-55, per-row FP8 everywhere else; FP8 embedding and output head from BF16 | `quantized` |
| `bonsai2_27b_ternary` | Ternary Bonsai 2 or 2.5: the Hadamard-rotated ternary text tower, token table and output head kept as stored (PQ2_0 as `t2_g128_fp16`, PTQ1_0 as `gguf_ptq1_0`) with the signs on their Uses; an `-mtp` GGUF's MTP head in its Q4_0 blocks | `ternary` (GGUF), `vision` (mmproj GGUF) |
| `qwen3_8_27b_gguf` | Every text, embedding, head and MTP tensor in its GGUF block format, byte for byte; an untied BF16 output head as BF16 words | `gguf` (GGUF), `vision` (mmproj GGUF) |
| `qwen3_8_flash_next_gguf` | Qwen3.8-Flash-Next or [Qwen4-35B-A3B](qwen4-35b-a3b.md): every text tensor in its GGUF block format, byte for byte, expert banks expert-major, and the n-gram table's IQ4_NL or Q8_0 rows in the same artifact or in a table artifact of their own; every hyper-connection matrix as ggml Q8_0 rows (the release's BF16, Q4_K or Q5_K ones re-quantised); the MTP block from an MTP GGUF or from the model's GGUF, its matrices in their blocks | `gguf` (the release's first shard), `ngram` (its second shard), `vision` (mmproj GGUF), `mtp` (an MTP GGUF; Qwen4-35B-A3B's model GGUF holds its own) |
| `qwen3_8_flash_next_gguf_preserve` | [Native-source preservation](flash-next-native-dflash2.md): encoded expert grids, FP32 norm gamma and decay, Basalt HC8 rounding and BF16 prefill injection; explicit `--compat-bf16` for the source recipe's compatibility casts | `gguf`, `ngram` (GGUF or NVIDIA FP8 PLE safetensors), optional `vision` and `mtp` |
| `qwen3_8_flash_next` | Qwen3.8-Flash-Next or [Qwen4-35B-A3B](qwen4-35b-a3b.md) from its safetensors checkpoint: routed experts' gate and up Q4 and down Q5, the shared expert, attention and Gated DeltaNet Q8, embedding Q8, head Q6, the MTP block's routed experts Q4 and its other projections BF16; the n-gram table as FP8 rows or IQ4_NL rows | `ngram` (the checkpoint's BF16 table shards or an IQ4_NL table GGUF), `mtp` (safetensors) |
| `qwen3_8_flash_next_q8` | The same with every routed and shared expert, the MTP block's too, as GGUF Q8_0 banks, which disk residency and tensor parallelism need | as `qwen3_8_flash_next` |
| `edge0_pack`, `edge0_pack_q8`, `edge0_pack_q4` | Edge0-145B and Edge0-120B from an Edge0 release folder: the Flash-Next skeleton GGUF as `qwen3_8_flash_next_gguf` reads it, every latent expert row (NVFP4, Q3_K, IQ4_NL) and encoder and decoder row (Q8_0 or Q4_0: the release's choice, or the one the recipe names) byte for byte, the labels, the NVFP4 experts' FP32 multipliers or the reciprocals of the Q3_K builds' column scales; the FP8 n-gram table's codes in the artifact or in a table artifact of their own; the release's MTP block | `pack` (the release folder); `gguf`, `ngram`, `mtp` override its files |
| `qwen4_dense` | [Dense Qwen4](qwen4-dense.md) from its safetensors checkpoint: Q4 MLP gate and up and mixer query and key, Q5 MLP down and the other mixer projections, HC8 (`gguf_q8_0`) hyper-connection matrices, Q8 embedding and MTP block, Q6 head | none |
| `gemma4_gguf` | Gemma 4 26B-A4B or the dense 31B from Google's QAT GGUF (or a mixed-format GGUF of it): every matrix in its block format (Q4_0, the tied token table Q6_K), byte for byte, a block's Q, K and V grouped into one parent when they share a format and the [gate; up] MLP projections always, the vectors and expert scales as FP32; with `--components text,mtp` the assistant from its own GGUF the same way, with `vision` the tower from the release's mmproj | `gguf`, `mtp`, `vision` (mmproj GGUF) |
| `flint_gguf` | Flint from a llama.cpp GGUF (Unsloth's UD-Q4_K_XL or another quantization): every matrix in its block format, byte for byte, the routed experts' gate and up banks interleaved per expert by whole rows, a block's Q, K and V grouped into one parent when they share a format and the [gate; up] rows of the dense MLP and the shared expert always, the router (BF16 in the GGUF), norms and sinks as FP32 | `gguf` |
| `deepseek_v41_gguf` | DeepSeek-V4.1-Flash from ISTA-DASLab's split GSQ-RCO GGUF, in llama.cpp's layout or the earlier one: every matrix in its block format, byte for byte, the routed experts' gate and up banks interleaved per expert by whole rows, the BF16 and F32 tensors (router, compressors, indexers, hyper-connection matrices, norms, sinks) as FP32, the Engram gate as the FP32 product of its BF16 factors; the Engram GGUF's IQ4_NL rows in the same artifact or in a table artifact of their own | `gguf` (the first shard), `engram` (the Engram GGUF), `dspark`, `vision`, `bias_vl` (the earlier layout's image routing bias) |
| `inkling2_gguf` | Inkling 2 Mini from a llama.cpp GGUF (Unsloth's UD-IQ4_XS to UD-IQ1_M, IsValorum's APEX-I MiniPlus or another quantization), in llama.cpp's 24-block layout or the earlier 48-block one: every matrix in its block format, row for row, byte for byte (an MXFP4 expert bank as the same values in Q8_0 blocks), the BF16, F32 and Q8_0 vectors and small matrices (router, convolutions, clips, distance tables, mixing queries, controllers, norms, expert scales, sink and tap projections) as FP32; with `vision` the tower from the release's mmproj (BF16 matrices, or a Q8_0 mmproj's blocks), with `dspark` the release's drafter from its GGUF | `gguf`, `vision` (mmproj GGUF), `dspark` (the drafter's GGUF) |

The QUASAR Qwen3.8-27B NVFP4 checkpoint, which quantizes every Linear layer to NVFP4, has a driver
of its own, `python3 -m tools.convert.quasar_nvfp4 --model DIR --dflash2 REFERENCE.ninfer --out
PATH`: it imports the NVFP4 codes verbatim, keeps the BF16 parameters, and takes the DFlash2 draft
from a reference v3 artifact.

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

`qwen3_8_27b_q6` differs from `qwen3_8_27b` in one place: the MLP gate and up projections carry Q6
instead of Q4. Those two parameters are 43% of the text weights, and at 4.25 bits per weight Q4
leaves precision unused there (11.5% relative weight error against 2.6% for Q6 at 6.25 bits per
weight). The vocabulary endpoints deliberately stay Q8, which at 8.5 bits per weight already
outranks Q6.

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_q6 \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b-q6 \
  --out models/qwen3_8_27b_q6.ninfer
```

Measured with `ninfer-perplexity` over a 47,917-token corpus at `--context 4096 --stride 2048`
with `--kv-dtype int8`, this artifact scores 1.520765 against 1.524538 for `qwen3_8_27b` and
1.530857 for `qwen3_8_27b_nvfp4`.

The FFN evaluates a Q6 gate/up pair through its existing materialized decomposition (the generic
`linear` op followed by `silu_mul`) rather than the fused `linear_swiglu` op, which has no Q6
variant. That decomposition costs nothing measurable: forcing the fused Q4 route through the same
decomposition moves the corpus perplexity from 1.524538 to 1.524618.

`qwen3_8_27b_imatrix` spends fewer bytes per decoded token than `qwen3_8_27b` and recovers the
quality with the importance-weighted `grouped_search` (described under
[Formats, methods and activation precision](#formats-methods-and-activation-precision)). It needs an
importance matrix from llama.cpp's `llama-imatrix`; Unsloth publishes one for Qwen3.8-27B
(`imatrix_unsloth.gguf`). Import it, then convert:

```bash
python3 -m tools.convert.imatrix --gguf imatrix_unsloth.gguf \
  --config /path/to/Qwen3.8-27B/config.json --out qwen3_8_27b.imatrix.safetensors
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_imatrix \
  --source imatrix=qwen3_8_27b.imatrix.safetensors \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_imatrix.ninfer
```

The artifact is 17.7 GiB against 19.0 GiB for upstream's `qwen3_8_27b` artifact. On the source
fork's RTX 3090 it measured a mean KLD of 0.0318 against 0.0376 for that artifact, relative to a
Q8_0 reference over the [held-out corpus](perplexity.md#held-out-corpus), and a 0.9% lower
`ninfer-ppl-1m` perplexity; those numbers mix the layout change with the encoder change. Loading it
needs the Q4 `linear_add` route at 5120x17408 for the MLP down projection.

For a Qwen3.8-27B NVFP4/FP8 artifact with DFlash2:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4 \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4.ninfer
```

Vision uses the main source, and so does MTP unless `--source mtp=PATH` supplies a separately trained
head under the checkpoint's `mtp.*` tensor names. DFlash and DFlash2 use the corresponding named
source, supplied as `--source dflash=PATH` or `--source dflash2=PATH` (for Qwen3.6-35B-A3B,
[incoai's drafter](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2) with `--components
text,vision,mtp,dflash2`). An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

### Ternary Bonsai 2 and 2.5 27B

`bonsai2_27b_ternary` ([`ternary.py`](../tools/convert/ternary.py)) builds a Qwen3.8-27B artifact
whose text tower comes from PrismML's `Ternary-Bonsai-2-27B-PQ2_0.gguf`, or from a Bonsai 2.5
release in either of its two ternary forms. Every text projection except the GDN A/B controls, the
output head and the token-embedding table are stored without rounding: PQ2_0 rows as
`t2_g128_fp16` (the ternary codes and their per-128 scales), PTQ1_0 rows as `gguf_ptq1_0`, their
28-byte blocks byte for byte ([GGUF block formats](gguf.md#formats)). Those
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

### A loop adapter

A Qwen3.5-core dense model takes a recurrent-depth loop adapter as an overlay, an artifact of its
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
published adapter: [Looped Qwen3.8-27B](looped-qwen.md#converting).

A DeepSeek-V4.1 adapter, kforge's sushi export (`sushi-dsv41-loop-v1`), converts the same way from
the export's directory (`--source loop=DIR`), with `--model` naming a directory with
DeepSeek-V4.1's `config.json`. The export records no run settings: `--loop-passes`,
`--loop-cd-omega` and `--loop-cd-ref` set the overlay's defaults. Commands and the published
overlays: [Looped DeepSeek-V4.1](looped-qwen.md#converting-the-deepseek-v41-adapter).

### A mixed-precision Qwen3.8-27B GGUF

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
words; no other unquantized type is accepted. All eighteen `gguf_*` block types are supported:
Q8_0, Q2_0, Q4_0, Q5_0, Q2_K to Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL
and IQ4_XS ([GGUF block formats](gguf.md)). The recipe undoes llama.cpp's Qwen3.5 exporter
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
serve these formats are described in [GGUF block formats](gguf.md).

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

#### A condensed vocabulary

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

### Qwen3.8-Flash-Next GGUF releases

`qwen3_8_flash_next_gguf` ([`qwen4_exp_gguf.py`](../tools/convert/qwen4_exp_gguf.py)) imports the
model shard of a Qwen3.8-Flash-Next GSQ-RCO release the same way: every matrix keeps its block type,
the 512-expert banks stay expert-major (one expert is one contiguous byte range), and the exporter's
conventions are undone by row gathers and exact small-tensor transforms. The release's second
shard, the n-gram table, is the `ngram` component: the model always records the table's hash
constants, row format and SHA-256. Both IQ4_NL and Q8_0 (Q8PLE) table rows keep their
stored bytes. `--components` decides where the rows go -- `text,ngram`
(the default) into the model's artifact, `text` nowhere (the model reads a table artifact at run
time), `ngram` into a table artifact without a model. The runtime reads only the rows each token
addresses. `mtp` beside `text` adds the MTP block from one of Unsloth's MTP GGUFs
(`--source mtp=...shared-Q8_0.gguf`, block 48 with `nextn.*` tensors): its fused input projection
`eh_proj` splits between blocks into `fc_embedding` and `fc_hidden`, its norms drop their `1 + w`,
and its hyper-connection matrices keep their Q8_0 blocks. The text model's hyper-connection
matrices, BF16 in the GSQ-RCO GGUFs, are the one thing the recipe re-quantises: to ggml Q8_0 by its
reference rounding, which halves the largest share of a decoded token's weight reads. Commands,
runtime options and measurements:
[Qwen3.8-Flash-Next](qwen3-8-flash-next.md).

### Qwen4-35B-A3B GGUF releases

`qwen3_8_flash_next_gguf` reads Unsloth's Qwen4-35B-A3B GGUFs with the release's `config.json` and
`tokenizer-compat` files as `--model`. Each quantized release is two shards, the model and the
n-gram table (IQ4_NL, Q5_1 or Q8_0 rows of 128 values; the runtime decodes IQ4_NL and Q8_0 rows,
not Q5_1). The model shard holds the MTP block after the 40 layers (`nextn_predict_layers` 1),
which the `mtp` component reads without `--source mtp`, and llama.cpp's concatenated matrices
(`attn_qkv_gate`, `ssm_beta_alpha`, `hc_{attn,ffn}_down_inject`), which the converter splits by
rows. Hyper-connection matrices that a release stores in Q4_K or Q5_K become Q8_0 rows, as
Flash-Next's BF16 ones do.
Commands, the published conversions and their checks: [Qwen4-35B-A3B](qwen4-35b-a3b.md).

### Edge0 release folders

`edge0_pack` ([`edge0.py`](../tools/convert/edge0.py)) imports an Edge0 release folder
(`--source pack=FOLDER`) with `--model` holding the base Qwen3.8-Flash-Next's configuration and
tokenizer files: the skeleton GGUF as the Flash-Next recipe imports it, and the latent MoE beside it,
its expert, encoder and decoder rows byte for byte. The text configuration gains `latent_moe` (the
latent width, the 8 groups and which scales the artifact stores). The FP8 n-gram table becomes
`fp8_e4m3fn_row_fp16` rows with the release's one scale in each row, and `--components` places it as
for Flash-Next. Commands, runtime options and the mathematics: [Edge0](edge0.md).

### Dense Qwen4 checkpoints

`qwen4_dense` reads a dense Qwen4 (`Qwen4ForCausalLM`) safetensors checkpoint through the
Flash-Next converter ([`qwen4_exp.py`](../tools/convert/qwen4_exp.py)): the same hyper-connection,
Gated DeltaNet and sparse-attention tensors, a SwiGLU MLP in every layer and in the MTP block, and
no PLE, so no n-gram table. No GGUF layout of dense Qwen4 exists, so `--source gguf` and `--source
pack` are refused for it.
Commands, the accepted geometry and the checks: [Dense Qwen4](qwen4-dense.md).

### Qwen4-35B-A3B checkpoints

`qwen3_8_flash_next` and `qwen3_8_flash_next_q8` read a Qwen4-35B-A3B safetensors checkpoint
through the Flash-Next converter, which takes its config's hidden width of 2048 and 256 experts of
width 512. The second writes the experts as GGUF Q8_0 banks, so its artifact takes disk residency
and tensor parallelism. A checkpoint whose regular tokenizer files are in `tokenizer-compat/` (the
root holding a tiktoken vocabulary, as in the release) is read from there. Both recipes bind every
parameter of the release from its safetensors headers; neither has converted its weights. Commands,
the accepted geometry and the checks:
[Qwen4-35B-A3B](qwen4-35b-a3b.md).

### Gemma 4 GGUF releases

`gemma4_gguf` ([`gemma4.py`](../tools/convert/gemma4.py)) imports the text model of
`google/gemma-4-26B-A4B-it-qat-q4_0-gguf` with `--model` holding the Hugging Face release's
`config.json`, tokenizer, `chat_template.jinja` and `generation_config.json` and `--source
gguf=...` the GGUF. The expert banks stay expert-major, the router's input scale and the per-expert
output scales stay vectors the runtime applies, and the norm weights are stored as Gemma applies
them (`w`, not `1 + w`). `--components text,mtp --source mtp=...` adds the multi-token-prediction
assistant from a llama.cpp `gemma4-assistant` GGUF as the `mtp` component, checked against the
target's head geometry and width. Commands, runtime defaults and measurements: [Gemma 4](gemma4.md).

### Flint GGUF releases

`flint_gguf` ([`flint.py`](../tools/convert/flint.py)) imports Flint from a llama.cpp GGUF of
`RecursiveSI/flint` with `--model` holding the Hugging Face release's `config.json`, tokenizer,
`chat_template.jinja` and `generation_config.json` and `--source gguf=...` the GGUF. It checks the
GGUF's metadata against the config (the block geometry, the sliding-window and rotation patterns,
the RoPE base, sigmoid gating with normalized weights, the expert widths) and imports every row as
stored: llama.cpp keeps the experts' gate and up projections as two banks, which the artifact
interleaves per expert ([gate rows; up rows] of expert 0, then expert 1), moving whole rows only.
Commands, runtime defaults and measurements: [Flint](flint.md).

### DeepSeek-V4.1-Flash GGUF releases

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
digest stay the same. Commands, runtime defaults and measurements: [DeepSeek-V4.1-Flash](deepseek-v41.md).

### Inkling 2 GGUF releases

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
Markov output folded with the head; the earlier `dspark-Inkling-2-Mini-Q8_0_Old.gguf` is refused). Commands, runtime defaults and measurements: [Inkling 2 Mini](inkling2.md).

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_6_27b


def configure(model, recipe, sources):
    qwen3_6_27b(model, recipe, sources)
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method="grouped_absmax",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.ninfer
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32`, `fp16`, `uint16` | `cast_direct` (`fp16` only from values it represents exactly, `uint16` only from unsigned 16-bit words) | Direct words through the source reader |
| `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `grouped_absmax`, `grouped_search` | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `nvfp4` | Supply a custom quantizer | `import_encoded` |
| `mxfp8` | None: it stores exact values only | `import_encoded` (Inkling 2's exact BF16 expert banks) |

`grouped_absmax` stores one FP16 scale per group and signed integer codes. `grouped_search` stores
the same words but picks each group's scale from about seventy candidates by the rounding error
weighted with an activation importance matrix, and never does worse than `grouped_absmax` under
that error. Its parameters are `imatrix` (a file written by `tools.convert.imatrix`) and
`negative_scales` (default false), which admits signed scales that map a group's largest positive
value onto the most negative code:

```bash
python3 -m tools.convert.imatrix --gguf imatrix.gguf \
  --config /path/to/Qwen3.8-27B/config.json --out qwen3_8_27b.imatrix.safetensors
```

```python
recipe.assign(name, format="q4_g64_fp16", method="grouped_search",
              parameters={"imatrix": "qwen3_8_27b.imatrix.safetensors", "negative_scales": True})
```

The importance file comes from a llama.cpp `llama-imatrix` run over calibration text. Parameters it
does not cover (the embedding, the output head, MTP and draft components) are searched with equal
channel weights. The search runs on `--device`; a CUDA device is much faster than the CPU.

`fp8_row_maxabs` first rounds input values to BF16, then produces E4M3FN codes and one BF16
multiplier per row.
`import_encoded` preserves compatible code and scale words, including NVFP4's matrix weight divisor.
It does not dequantize and requantize them.

The exact numeric and packing rules are in [numeric formats](maintainer/tensor-formats.md) and
[storage layouts](maintainer/storage-layouts.md). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An NVFP4 A4 input requires a positive finite activation divisor. `import_encoded` obtains it from
the selected source, or a recipe supplies it through
`recipe.use(..., auxiliaries={"activation_input_divisor": value})`. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For the Dense groupwise recipe, attention Q/K form one Q4 parent and gate/V form one Q5 parent.
The native fused Op receives two weights. To use the supported single-parent FP8 form, an override
can assign all four projections together:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after `qwen3_6_27b` or `qwen3_8_27b`. It leaves the other parameters
under that recipe. The adapter handles source Q/gate row order; the override works with logical
projections. Changing their representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common weight divisor. Automatic grouping is
limited to built-in methods; custom methods can request explicit groups.

Grouping chooses storage. Model execution code chooses the supported fused implementation. The
loader uploads the stored representation, without repacking an inconvenient arrangement.

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_absmax",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_absmax")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `read_encoded` returning
`EncodedRows`, and the format's required divisor accessors. Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

## Convert from a GGUF quant instead of the full checkpoint

The base `--model` checkpoint only needs to supply `config.json` and the frontend
resources (tokenizer, chat template, generation config); it does not need every
weight tensor present. If you already have a GGUF export of the model -- F16, or a
ggml quant level such as `Q8_0` or `Q4_K_M` -- an override recipe can read the actual
tensor values from that file instead of downloading the multi-gigabyte Safetensors
checkpoint again. Keep only the checkpoint's small config/tokenizer files locally, and
pass the GGUF file as a named `--source`:

```bash
python3 -m tools.convert \
  --model /path/to/checkpoint-config-only \
  --recipe qwen3_6_27b \
  --source quantized=/path/to/model-Q4_K_M.gguf \
  --override use_gguf_source.py \
  --out models/my_qwen.ninfer
```

`tools/convert/sources/gguf_source.py` reads the GGUF file (via the `gguf` package --
`pip install gguf`; it performs the actual block dequantization, since GGUF's quant
byte layouts are intricate enough that reusing the maintained ggml-org reader beats
reimplementing them) and exposes its tensors as FP32 values. Because GGUF tensor
names never match the HF Safetensors names a recipe's `source_name`s are written
against (`model.layers.0.self_attn.q_proj.weight` vs. `blk.0.attn_q.weight`), and
some architectures reorder tensors on export, `HFAliasSource` wraps a `GGUFSource`
with an explicit `{hf_name: gguf_name}` map (plus optional per-tensor transforms)
so it satisfies the same interface a recipe already expects from `sources["..."]`.

`use_gguf_source.py`:

```python
from tools.convert.sources.gguf_source import HFAliasSource, standard_dense_name_map


def configure(model, recipe, sources):
    gguf_source = sources["quantized"]  # opened as a GGUFSource because the path ends in .gguf
    name_map, transforms, shapes = standard_dense_name_map(
        model.config["num_hidden_layers"],
        tie_word_embeddings=model.config["tie_word_embeddings"],
        text_prefix="model.language_model.",  # "model." for a text-only (non-vision) checkpoint
    )
    quantized = HFAliasSource(gguf_source, name_map, transforms=transforms, shapes=shapes)
    for name, parameter in model.parameters.items():
        if parameter.source_factory is None:
            continue
        recipe.assign(name, source=model.source(name, quantized))
```

Parameters whose HF source name isn't in `name_map` (mixture-of-experts routing,
MTP, vision, ...) fail with a clear "no GGUF tensor mapped for ..." error rather
than silently reading the wrong bytes; extend `name_map`/`transforms` for those
before assigning them too, or leave them assigned to the base recipe's original
source by only looping over the names you've actually mapped.

### MTP, vision, and DFlash2 from GGUF

`--components text,vision,mtp,dflash2` works with GGUF sources too, matching a
normal multi-component conversion, though each component needs its own wiring:

- **MTP** is usually exported as a *separate* GGUF file (llama.cpp names these
  `mtp-*.gguf`), not fused into the main model's file. It appears as one more
  transformer layer appended after the base model's real layers (layer 64 for a
  64-layer model), reusing the same attention/MLP/norm tensor roles
  `standard_dense_name_map` already covers, plus four MTP-specific tensors.
  `qwen35_mtp_name_map(gguf_layer_index, hf_prefix=...)` builds that map --
  `hf_prefix="mtp."` when the MTP tensors are fused into the main checkpoint's
  state dict, or `hf_prefix=""` for a standalone MTP-only checkpoint whose
  tensors have no prefix. Pass it its own `--source mtp_quantized=mtp-*.gguf`
  and wrap that in its own `HFAliasSource`.

- **Vision** is exported as a separate `mmproj-*.gguf` file (GGUF architecture
  `clip`, not the text model's `qwen35`/`qwen35moe`) covering the ViT tower and
  the projector MLP. `qwen35_vision_name_map(depth, hidden_size=..., patch_size=...,
  temporal_patch_size=..., ...)` builds its name map from the checkpoint's own
  `vision_config`. It also needs a `--source vision_quantized=mmproj-*.gguf`.
  One tensor needs more than a name/value transform: the patch-embed Conv3d
  kernel's temporal dimension is split across two separate GGUF tensors
  (`v.patch_embd.weight` / `.weight.1`), which `HFAliasSource`'s `composites`
  argument reassembles by reading both from the underlying `GGUFSource` and
  stacking them -- see its docstring if you need the same pattern elsewhere.

- **DFlash2** needs no GGUF-specific code at all in the cases seen so far: it's
  a small enough draft head that a plain Safetensors checkpoint for it is the
  normal way to get one, and `tools.convert` already reads that natively via
  `--source dflash2=PATH` plus `--components ...,dflash2` -- the same mechanism
  `qwen3_8_27b_nvfp4`'s example in this doc already uses. An override recipe
  only needs to touch `dflash2/*` parameters if you actually have a GGUF export
  of the draft head to source them from instead.

All three name maps above were checked against a real checkpoint/GGUF pair on
this machine the same way `qwen35_linear_attention_name_map` was (see its
docstring): every tensor's dequantized GGUF value was compared back to the
original Safetensors value. MTP's own norm tensors turned out to need **no**
+1 shift (unlike the base model's layers -- verified, not assumed), vision
needs no shift at all (it's LayerNorm, not RMSNorm), and the patch-embed
temporal split reassembles to the exact original kernel. None of the three
cover mixture-of-experts tensors, and the vision map doesn't cover deepstack
layers (no checkpoint with those to verify against was available).

This keeps every format/method choice the base recipe already made (`qwen3_6_27b`
here); only the byte source for each parameter's values changes. Formats needing
higher source fidelity than the GGUF file provides will simply re-quantize its
already-lossy values -- e.g. re-deriving `q4_g64_fp16` from a `Q4_K_M` source
compounds two rounds of quantization error. Prefer the highest-fidelity GGUF you
have (F16 or `Q8_0`/`Q6_K`) as the source when the target format is more precise
than the GGUF's own quant level.

`standard_dense_name_map` only covers ordinary attention/MLP/norm tensors. Run
`python3 -m tools.convert.sources.gguf_source /path/to/model.gguf` to list every tensor
name, shape and ggml type in your file, and extend the map for anything it doesn't
cover -- mixture-of-experts routing/shared-expert tensors, MTP/nextn tensors, or
(for Qwen3.5's hybrid linear-attention layers) the GDN tensors handled by
`qwen35_linear_attention_name_map` and `reorder_linear_attention_v_heads` in the
same module. Verify a full conversion's outputs (`tools.artifact.inspect`, then the
normal CLI/serving smoke test) before relying on it -- name-mapping mistakes for a
component this map doesn't cover fail as a missing-tensor error, but a wrong
element ordering for a component it does claim to cover would not.

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0 or request.rows_per_chunk <= 0:
        raise ValueError("clip and rows_per_chunk must be positive")
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.

## Resources, files and inspection

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds its image and video processor configs. Resources come from
`--model`; `--resource ROLE=PATH` replaces a selected resource:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.6 Dense/MoE | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |
| Qwen3.8 | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |

[froggeric_v22_5.jinja](../tools/chat_templates/froggeric_v22_5.jinja) is an unmodified copy of
the v22.5 universal Qwen3.5/3.6/3.8 template from
[froggeric/Qwen-Fixed-Chat-Templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)
(Apache-2.0), offered for `--chat-template`: it maps the whole effort vocabulary itself and renders
identically in NInfer's Jinja engine and in Python Jinja2. It is not one of the maintained
templates above, whose behavior the frontend tests pin.

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets remain determined by the architecture
and explicit application/request settings.

An artifact is one file, whatever its size: the runtime reads what each placement needs from it.
`--max-file-bytes N` splits it, where a file system or a transfer limits file sizes, into an entry
such as `models/my_qwen.ninfer` plus `my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`, and so on
in the same directory, each at most N bytes including framing. Pass only the entry path to NInfer and
keep all its recorded parts together.

Conversion reads its Safetensors and GGUF sources in bounded pieces and never maps them, so its
memory use does not grow with the size of a source, on Windows too. On Linux each piece leaves the
page cache once read, and the output is synced and dropped from it every 64 MiB. On Windows the
output is synced every 512 MiB, which bounds the written data that the cache still holds; on macOS
it is synced once, when the artifact is complete.

Windows file systems fill the range between a file's written data and a later write with zeros
before that write. On Windows conversion therefore writes each object in file order: the later
planes of a row-split, FP8 row or NVFP4 object, its high bits and scales, wait in memory until its
first plane is written. They take up to 36% of a Q6 object, 358 MB for the Q6 vocabulary of
Qwen3.6-27B.

Before it writes, conversion checks that the output directory's file system has room for every
file of the artifact and stops if it has not. Each file is written under a hidden temporary name,
such as `.my_qwen.ninfer.k3x9q0zb.tmp`, and gets its own name when the whole artifact is complete.
A conversion that was killed leaves these files behind; the next conversion of the same artifact
deletes them, and refuses to start while another conversion is still writing them.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. Existing output files are not overwritten.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference. Conversion rejects missing logical
coverage, invalid source geometry, unsupported encodings and invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.
