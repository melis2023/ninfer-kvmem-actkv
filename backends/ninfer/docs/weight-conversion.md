# Weight conversion

NInfer's converter creates `.ninfer` artifacts from local weights and a Python recipe. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

| Reference | Use this page to |
|---|---|
| [Conversion recipes by model](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html) | Select compatible input files and companion weights for a specific family. |
| [Custom recipes](https://iamwavecut.github.io/ninfer-all/docs/custom-conversion.html) | Replace a source or format, merge a LoRA adapter or implement a method. |
| [Conversion from GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf-conversion.html) | Import a quantized checkpoint with its vision or draft components. |

Run the commands below from the repository root.

## Write and repack v4

The converter, the Basalt and QUASAR drivers, and the Python writer default to v4 with
linear storage. Current engines read both versions. Existing v3 models need no conversion.
For an older engine, pass `--artifact-version 3` to a converter or `--version 3` to the repacker.
In Python, pass `artifact_version=3` to `convert()` or `version=3` to `ArtifactWriter`.
Use the following CPU-only commands with distinct input and output paths. Allow space for
a second copy. The repacker streams the stored encodings and verifies input v4 object hashes.

```bash
python3.11 -m tools.artifact.pack repack model.ninfer model-v4.ninfer
python3.11 -m tools.artifact.inspect model-v4.ninfer --json
python3.11 -m tools.artifact.pack verify model-v4.ninfer
python3.11 -m tools.artifact.pack repack model-v4.ninfer dense-v3.ninfer --version 3
```

By default the output has linear storage. `--max-file-bytes` limits each output file.
Downgrade restores the logical objects and bindings. It refuses to discard embedded expert
counts. An older engine still needs to support the model and its numeric formats.

- Use `--group-experts` for individually bound GGUF or row-scaled FP8 gate, up and down projections.
  Each expert starts on a 4 KiB boundary. Each projection starts on a 256-byte boundary.
  The logical banks, scales and expert numbers stay intact. Flash-Next can
  [read adjacent projections in parallel](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#physical-expert-order-in-v4).
  Other bank formats require their original storage.
- Use `--page-rows` on an artifact containing a fixed-width `ngram/table` or `engram/table`.
  Run it on the separate table when the model only names the table. Padding keeps each row
  on one 4 KiB page. It increases disk use and can increase the working set.
- Record counts with `--expert-profile-out counts.json` on the source artifact. Add
  `--profile counts.json` to the repack command. Each profile must identify its source.
  To change the embedded counts, write a new package. The runtime never edits the file.
- Use `--resource ROLE=PATH` to replace a resource with a file's bytes, for example
  `--resource chat_template.jinja=tools/chat_templates/mistral5.jinja`. A bare role names the
  `text` component; write `COMPONENT/ROLE` for another one. Every other object, including
  embedded expert counts, is copied as stored. The output gets a new artifact ID, so the engine
  refuses an `--expert-profile` file recorded on the old one.
- To test physical order, use a trace with one JSON object per line. Each record supplies
  `artifact_id`, `layer` (for example `text/layers/0/moe`), `phase` (`prefill`, `decode` or
  `verify`), and the list `experts` or `misses`. Aggregate profile counts alone cannot
  describe pairs. Use a separate workload to evaluate the order.

```bash
python3.11 -m tools.artifact.order model.ninfer trace.jsonl --phase decode --strategy misses > order.json
python3.11 -m tools.artifact.pack repack model.ninfer ordered.ninfer --order order.json
```

The planner accepts `popularity`, `affinity` (co-activation) and `misses` (joint cache misses).
It emits a permutation per layer. Supplying an order enables grouping.
See the [container format](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html)
for section records and logical addressing.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts,
and Qwen3.6-35B-A3B groupwise-int. Update your checkout to the current `master` and
[rebuild NInfer](https://iamwavecut.github.io/ninfer-all/#building), then run with Python 3.11:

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
quality candidates; see [Flash-Next conversion](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#convert).
Flash-Next conversions storing the n-gram table also embed `ngram.hot` from the checkpoint
directory when present. `--resource ngram.hot=PATH` selects a different profile made by
`ninfer-ngram-profile`. The converter checks its hash constants and row IDs before writing it
as `ngram.resources.hot_profile`; standalone table artifacts need no frontend resources.
The profile changes residency selection, not table bytes or the table digest.
`--proposal` adds the indexed proposal head used by speculative decoding; it uses the repository's
token ranking and defaults to 131,072 rows. The ordinary full-vocabulary output head is retained;
a proposal head in that head's own GGUF blocks is read from it at run time and its copy stays in the
file.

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
| `qwen3_8_flash_next_gguf` | Qwen3.8-Flash-Next or [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html): every text tensor in its GGUF block format, byte for byte, expert banks expert-major, and the n-gram table's BF16, IQ4_NL or Q8_0 rows in the same artifact or in a table artifact of their own; every hyper-connection matrix as ggml Q8_0 rows (the release's BF16, Q4_K or Q5_K ones re-quantised); the MTP block from an MTP GGUF or from the model's GGUF, its matrices in their blocks | `gguf` (the release's first shard), `ngram` (its second shard), `vision` (mmproj GGUF), `mtp` (an MTP GGUF; Qwen4-35B-A3B's model GGUF holds its own) |
| `qwen3_8_flash_next_gguf_preserve` | [Native-source preservation](https://iamwavecut.github.io/ninfer-all/docs/flash-next-native-dflash2.html): encoded expert grids, FP32 norm gamma and decay, Basalt HC8 rounding and BF16 prefill injection; explicit `--compat-bf16` for the source recipe's compatibility casts | `gguf`, `ngram` (GGUF or NVIDIA FP8 PLE safetensors), optional `vision` and `mtp` |
| `qwen3_8_flash_next` | Qwen3.8-Flash-Next or [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html) from its safetensors checkpoint: routed experts' gate and up Q4 and down Q5, the shared expert, attention and Gated DeltaNet Q8, embedding Q8, head Q6, the MTP block's routed experts Q4 and its other projections BF16; the n-gram table as FP8 rows or IQ4_NL rows | `ngram` (the checkpoint's BF16 table shards or an IQ4_NL table GGUF), `mtp` (safetensors) |
| `qwen3_8_flash_next_q8` | The same with every routed and shared expert, the MTP block's too, as GGUF Q8_0 banks, which disk residency and tensor parallelism need | as `qwen3_8_flash_next` |
| `qwen3_8_flash_next_nvfp4` | A ModelOpt NVFP4 checkpoint of [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint): every routed expert's E2M1 codes and E4M3 block scales as ggml NVFP4 banks, its three matrix multipliers as FP32 expert scales, the shared experts and the MTP block's experts (per-block FP8 in the checkpoint) as GGUF Q8_0 banks, the rest as `qwen3_8_flash_next`; the n-gram table as a stock table GGUF holds it, or the checkpoint's FP8 table as Q8_0 rows | `ngram` (a Q8_0 or IQ4_NL table GGUF, or the checkpoint) |
| `qwen3_8_flash_next_nvfp4_hc8` | The same with the hyper-connection matrices as HC8 (`gguf_q8_0`) instead of the checkpoint's BF16 | as `qwen3_8_flash_next_nvfp4` |
| `qwen3_8_flash_next_nvfp4_hc12` | The same with the hyper-connection matrices' BF16 words in 12 bits each, bit for bit ([`bf16_c12_g256`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#37-coded-bf16)) | as `qwen3_8_flash_next_nvfp4` |
| `edge0_pack`, `edge0_pack_q8`, `edge0_pack_q4` | Edge0-145B and Edge0-120B from an Edge0 release folder: the Flash-Next skeleton GGUF as `qwen3_8_flash_next_gguf` reads it, every latent expert row (NVFP4, Q3_K, IQ4_NL) and encoder and decoder row (Q8_0 or Q4_0: the release's choice, or the one the recipe names) byte for byte, the labels, the NVFP4 experts' FP32 multipliers or the reciprocals of the Q3_K builds' column scales; the FP8 n-gram table's codes in the artifact or in a table artifact of their own; the release's MTP block | `pack` (the release folder); `gguf`, `ngram`, `mtp` override its files |
| `qwen4_dense` | [Dense Qwen4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html) from its safetensors checkpoint: Q4 MLP gate and up and mixer query and key, Q5 MLP down and the other mixer projections, HC8 (`gguf_q8_0`) hyper-connection matrices, Q8 embedding and MTP block, Q6 head | none |
| `gemma4_gguf` | Gemma 4 26B-A4B or the dense 31B from Google's QAT GGUF (or a mixed-format GGUF of it): every matrix in its block format (Q4_0, the tied token table Q6_K), byte for byte, a block's Q, K and V grouped into one parent when they share a format and the [gate; up] MLP projections always, the vectors and expert scales as FP32; with `--components text,mtp` the assistant from its own GGUF the same way, with `vision` the tower from the release's mmproj | `gguf`, `mtp`, `vision` (mmproj GGUF) |
| `dexter_bf16`, `dexter_int8` | Dexter-1 from its release folder: the towers' matrices in BF16, or in INT8 with an FP16 scale per 64 columns, balanced and rounded from the second moments of their inputs (`--source moments=FILE`) ([Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#convert)) |
| `mistral5_mxfp4` | [Mistral 5 Nano Preview](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html) from Mistral’s consolidated safetensors, params.json and Tekken v15. Keeps the MXFP4 codes and scales, BF16 and FP32 tensors, Pixtral encoder and MTP block; the head, mixer, shared-expert and MLP matrices take their BF16 words in 12 bits each, bit for bit ([`bf16_c12_g256`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#37-coded-bf16)). |
| `flint_gguf` | Flint from a llama.cpp GGUF (Unsloth's UD-Q4_K_XL or another quantization): every matrix in its block format, byte for byte, the routed experts' gate and up banks interleaved per expert by whole rows, a block's Q, K and V grouped into one parent when they share a format and the [gate; up] rows of the dense MLP and the shared expert always, the router (BF16 in the GGUF), norms and sinks as FP32 | `gguf` |
| `deepseek_v41_gguf` | DeepSeek-V4.1-Flash from ISTA-DASLab's split GSQ-RCO GGUF, in llama.cpp's layout or the earlier one: every matrix in its block format, byte for byte, the routed experts' gate and up banks interleaved per expert by whole rows, the BF16 and F32 tensors (router, compressors, indexers, hyper-connection matrices, norms, sinks) as FP32, the Engram gate as the FP32 product of its BF16 factors; the Engram GGUF's IQ4_NL rows in the same artifact or in a table artifact of their own | `gguf` (the first shard), `engram` (the Engram GGUF), `dspark`, `vision`, `bias_vl` (the earlier layout's image routing bias) |
| `inkling2_gguf` | Inkling 2 Mini from a llama.cpp GGUF (Unsloth's UD-IQ4_XS to UD-IQ1_M, IsValorum's APEX-I MiniPlus or another quantization), in llama.cpp's 24-block layout or the earlier 48-block one: every matrix in its block format, row for row, byte for byte (an MXFP4 expert bank as the same values in Q8_0 blocks), the BF16, F32 and Q8_0 vectors and small matrices (router, convolutions, clips, distance tables, mixing queries, controllers, norms, expert scales, sink and tap projections) as FP32; with `vision` the tower from the release's mmproj (BF16 matrices, or a Q8_0 mmproj's blocks), with `dspark` the release's drafter from its GGUF | `gguf`, `vision` (mmproj GGUF), `dspark` (the drafter's GGUF) |

ModelOpt NVFP4 matrices can use ordinary E4M3 scales or the five CSF32 planes under
`weight_scale.csf32_*`. The converter restores the original scale bytes in strips of up to
128 rows. It multiplies decoded weights by the checkpoint's FP32 `weight_scale_2` before
a recipe converts them to another format. This applies to the FP8 output head in
`qwen3_8_27b_nvfp4_nvidia`. Reconvert from the checkpoint to update a previously rounded head.

The target determines how the converter stores a matrix factor. Qwen4 routed experts keep
the original FP32 multipliers. The [divisor-based NVFP4 format](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#33-nvfp4)
in both V3 and V4 requires an FP32 reciprocal for ModelOpt weights. This can round the factor.
A compressed-tensors checkpoint with `weight_global_scale` already supplies a divisor.

The QUASAR Qwen3.8-27B NVFP4 checkpoint, which quantizes every Linear layer to NVFP4, has a driver
of its own, `python3 -m tools.convert.quasar_nvfp4 --model DIR --dflash2 REFERENCE.ninfer --out
PATH`: it imports the NVFP4 codes verbatim, keeps the BF16 parameters, and takes the DFlash2 draft
from a reference v3 or v4 artifact.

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
[Formats, methods and activation precision](https://iamwavecut.github.io/ninfer-all/docs/custom-conversion.html#formats-methods-and-activation-precision)). It needs an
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
Q8_0 reference over the [held-out corpus](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html#held-out-corpus), and a 0.9% lower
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
[`--chat-template FILE`](https://iamwavecut.github.io/ninfer-all/docs/cli.html#text-input) overrides the stored template.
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

For every tensor that the recipe rounds, the report also records `relative_error`, the root mean
square of the difference between the stored values and the source's over the source's own.
`quantization_error` sums it up for each format and lists the ten tensors that lost the most, and the
command prints a line for each. The text and Vision components of Qwen3.5-0.8B with `qwen3_6_27b`:

```text
wrote models/qwen35-08b.ninfer: 450 objects, 1 files, 11.4s
  q4_g64_fp16: 72 tensors, relative error 11.3%, largest 13.4% in vision/layers/0/attention/query and 2 more
  q5_g64_fp16: 96 tensors, relative error 5.34%, largest 6.94% in vision/layers/0/mlp/fc2
  q6_g64_fp16: 3 tensors, relative error 2.55%, largest 2.55% in text/token_embedding
  bf16: 18 tensors, relative error 0.184%, largest 0.228% in text/layers/22/gdn/norm
  q8_g32_fp16: 2 tensors, relative error 0.54%, largest 0.541% in vision/merger/fc2
```

Tensors that a recipe imports as they are stored (GGUF blocks, FP8, NVFP4) or that the format holds
exactly have no error to report. A tensor far above the others of its format, such as a layer that a
fine-tune gave a few very large values, is the one to keep in a wider format
([changing part of a recipe](https://iamwavecut.github.io/ninfer-all/docs/custom-conversion.html#change-part-of-a-recipe)). The error of a tensor is not the error of
the answers: to see that, score a text with the converted model and with a conversion of the same
checkpoint in a wider format ([perplexity](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html)).

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference. Conversion rejects missing logical
coverage, invalid source geometry, unsupported encodings and invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html) or
[serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html) route.
