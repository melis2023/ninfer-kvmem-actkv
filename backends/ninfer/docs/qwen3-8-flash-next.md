# Qwen3.8-Flash-Next

| Reference | Use this page to |
|---|---|
| [Flash-Next expert storage](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html) | Choose a cache size and divide work between the CPU and GPU. |
| [Flash-Next n-gram tables](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html) | Select a table, change its row format or run without it. |
| [Flash-Next memory](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html) | Budget KV space and reuse prompts across sequences. |
| [Flash-Next drafting](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html) | Configure MTP or DFlash2 for a specific batch size. |
| [Flash-Next execution](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html) | Trace the model and its buffers through a forward pass. |
| [Flash-Next performance](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html) | Compare GPU, RAM and disk placement under measured conditions. |

NInfer runs Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`, 125B text parameters, about 6B
active per token) from ISTA-DASLab's GSQ-RCO GGUF releases and Unsloth's Dynamic v3.1 ones, converted
without requantization:

- [Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF):
  Q2_0 (37.6 GB), IQ2_XS (39.2 GB), IQ3_XXS (47.0 GB), IQ3_S (54.8 GB);
- [Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF);
- [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF): UD-IQ2_XS
  (47.0 GB) and UD-IQ3_XXS (54.8 GB) were converted and run. Of its other sizes, UD-IQ1_M was not
  converted; UD-Q4_K_XL and the larger ones, some with Q5_1 tensors, were not run.

[Agnes-3.1-Pro](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#agnes-31-pro) is the same architecture in 56 blocks.
It converts from its checkpoint and runs with the options on this page.

Each GSQ-RCO release is two GGUF shards: the model, and the 28.8 GB n-gram table of the model's
per-layer embedding (PLE), byte for byte the same in every release, the Coder build's included. The
table shard of Unsloth's UD-IQ2_XS release holds the same rows (the same SHA-256 of the rows). A NInfer
model artifact describes the table it reads in its `ngram` component (the hash constants, the row
format and the SHA-256 of the rows) and either stores the rows too, as one self-contained file, or
leaves them to a table artifact of their own that every Flash-Next model can share. Nothing reads
the table at load; each token reads the 16 rows it addresses from the file, unless the table, or the
part of it a profile ranks most used, is loaded into RAM ([the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)). A
model stored without its rows takes them from `--ngram-table PATH`: the table the model names, or
any other table of its shape ([another table of the same shape](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#another-table-of-the-same-shape));
without a table the engine refuses to start
([running without it](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#without-the-n-gram-table) is an experiment, not a mode).

The published conversions store the models without the table, which is published once in each row format:

| Artifact | Size | |
|---|---:|---|
| [FP8 n-gram table](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all) | 48.38 GiB | the recommended table ([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)): Edge0's FP8 rows and the same hot-row profile |
| [IQ4_NL n-gram table](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) | 26.92 GiB | the releases' rows and an optional broad hot-row profile; only when disk space is short |
| [Q2_0](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-NInfer-all) | 38.23 GiB | Vision and shared-Q8_0 MTP |
| [IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-NInfer-all) | 54.24 GiB | Vision and shared-Q8_0 MTP |
| [Coder IQ1_M](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-NInfer-all) | 30.76 GiB | 256 text experts per layer, Vision and shared-Q8_0 MTP |
| [Unsloth UD-IQ2_XS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ2_XS-NInfer-all) | 47.43 GiB | Unsloth Dynamic v3.1, Vision, shared-Q8_0 MTP and the DFlash2 drafter |
| [Unsloth UD-IQ3_XXS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-all) | 54.66 GiB | Unsloth Dynamic v3.1, Vision, shared-Q8_0 MTP and the DFlash2 drafter |

The model runs with up to 64 concurrent requests, a context cache of prompt prefixes, structured
output, images and video through its Vision tower (`--vision`, from an artifact converted with the
tower), and MTP speculative decoding (`--spec mtp`). The three published NInfer models above now
include Unsloth's shared-Q8_0 MTP block. The upstream GSQ-RCO GGUF sources omit it, so new
conversions must supply it separately; see [MTP](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-speculative-decoding). `--loop-adapter`
attaches Jason Titus's loop adapter, which runs layers 16-31 a second time a token
([Looped Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#looped-qwen38-flash-next)).

Prompt chunks stage the matrix kernel's tiles through `cp.async` (`gguf_matrix/<format>` and
`gguf_moe_matrix/<format>`, [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated)) at every
column tile, 16 to 128 columns, for Q2_0, IQ4_XS, IQ4_NL, Q4_0, Q5_0, Q8_0, Q4_K and Q5_K matrices
and expert banks and for IQ1_M expert banks, where the card's profile takes them. Expert banks need
16-byte aligned expert pointers (`MoeTable::aligned16`): device banks, a rank's share under tensor
parallelism, and the slot pools and caches that host and disk experts fill. IQ3_S, IQ2_* and Q6_K
keep the synchronous loop. The values are those of the synchronous loop. On an RTX 3090 (350 W)
with the Q2_0 release's experts in host memory a 3,740-token prompt prefills at 2.38-2.39k instead
of 2.28-2.29k tokens/s with the synchronous loop, and 16-token windows score at 283 instead of
267 tokens/s, with the same perplexity.

## Convert

For native GGUF text weights plus NVIDIA's original FP8 PLE source, use the
[preservation and DFlash2 recipe](https://iamwavecut.github.io/ninfer-all/docs/flash-next-native-dflash2.html). It builds Q8PLE directly,
keeps the specified Basalt operand conventions and attaches DFlash2 without a `.basalt` input.

For an existing Flash-Next `.basalt` pack, use the [Basalt converter](https://iamwavecut.github.io/ninfer-all/docs/basalt-conversion.html).
It preserves the pack's Q8PLE, dense overrides, experts, MTP and Vision components instead of
assembling the published donor combination below.

`--model` needs only the HF checkpoint's configuration and tokenizer files (`config.json`,
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`) from
[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).

```bash
# The model with its n-gram table, one self-contained file (--components text,ngram, the default).
python3 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe qwen3_8_flash_next_gguf \
  --source gguf=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  --source ngram=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name qwen3.8-flash-next --out models/flash-next-q2_0.ninfer

# Or the table once, as an artifact of its own, and each release without it.
python3 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe qwen3_8_flash_next_gguf --components ngram \
  --source ngram=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf \
  --device cpu --rows-per-chunk 65536 --out models/flash-next-ngram-table.ninfer
python3 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe qwen3_8_flash_next_gguf --components text \
  --source gguf=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  --source ngram=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name qwen3.8-flash-next --out models/flash-next-q2_0.ninfer
```

Every conversion containing PLE reads the table shard once more to hash it (a minute or so for 28.8 GB), since
the model records the digest of the table it reads whether or not it stores the rows.

A release split by llama.cpp (`llama-gguf-split`) converts the same way. Unsloth's Dynamic v3.1
files of [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
have this layout: the first shard holds the metadata and no tensor, the next one or two hold the
model, and the last holds the table. `--source gguf=` names the first shard; the converter opens
the shards beside it that the name counts (`-00001-of-0000N.gguf`) and reads each tensor from the
shard that stores it. An absent shard is left out, so the table shard may lie elsewhere; a model
tensor that no present shard stores, a cut shard, a tensor stored twice and a `split.count` that
differs from the name are refused. The table shard is still the `ngram` source, and any release's
table shard serves: the rows are the same.

```bash
# Unsloth UD-IQ2_XS without the table, with the Vision tower and the shared-Q8_0 MTP block.
python3 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
  --source gguf=/path/to/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf \
  --source ngram=/path/to/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf \
  --source vision=/path/to/mmproj-BF16.gguf \
  --source mtp=/path/to/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name qwen3.8-flash-next --out models/flash-next-ud-iq2_xs.ninfer
```

`--layers A..B` makes a qualification artifact from source layers A through B-1, using zero-based,
half-open bounds. It supports the HF, GGUF and native-Q2 recipes. The embedding, final mixer and
head remain; selected blocks and their activation uses are renumbered from zero, while source
lookups keep the original indices. `provenance.source_layers` records those indices. PLE moves
with its block and keeps the same table constants. If the range contains no PLE, the artifact
omits the `ngram` component and no table source or runtime override is needed. The Engine refuses
unused table options for that slice.

```bash
# Source blocks 3 (QSA) and 4 (GDN), with no PLE or table scan.
python3.11 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe qwen3_8_flash_next_gsq_q2 --layers 3..5 --components text \
  --source gguf=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  --device cpu --rows-per-chunk 65536 --out models/flash-next-layers-3-5.ninfer
```

A sliced model runs its shortened stack through the public Engine. Its outputs are for binding,
state and numerical qualification; they do not represent full-model quality or logits at the
same layers of a complete forward, whose input residual also includes the preceding layers.

`qwen3_8_flash_next_gsq_q2` imports the trained Q2_0 routed experts into `q2_g64_fp16` planes
with exact code and signed-scale words. Q2_0/Q8_0 shared projections retain their codes/scales as
native Q2/Q8; other shared block formats decode and round to BF16. Other projections and the MTP
block keep their GGUF representations. Native banks support device residency and host residency at
concurrency one; native disk residency is not implemented. A8 uses grouped integer MMA from 16
columns, decoding the stored native codes in registers without repacking the weights.

The native recipe is an explicit artifact choice; the GGUF artifacts stay the published
representation. On the held-out quick corpus (391,000 targets, context 32,768, BF16 KV, one RTX
A6000) the native-Q2 artifact scored 5.004501 against 4.991555 for the GGUF one (+0.26%, worst
window +4.3%), and scoring took 15% longer. Its expert Op is within a few percent of the GGUF Op at
decode widths with A8 activations, between 28% faster and 34% slower at prompt widths, and slower
everywhere with A16 activations.

`qwen3_8_flash_next` supports HF-source conversion: text routed experts Q4 gate/up and
Q5 down, shared experts and GDN/QSA projections Q8, embedding Q8 and head Q6. HC, router,
indexer, PLE, vision and small GDN gates stay in their direct formats. MTP routed experts use
Q4 and its other projections BF16. No sensitive-layer Q6 mask is selected without quality
measurements. Both text recipes accept the IQ4_NL GGUF table or HF BF16 n-gram shards via
`--source ngram=PATH`. HF rows become `fp8_e4m3fn_row_fp16`: 160 E4M3FN bytes and an FP16
scale per row. Full-model quality and memory requirements of this recipe are unmeasured;
full HF-to-Q4/Q5 artifacts and their model campaign are outside the current delivery scope.
The official FP8 checkpoint's individual expert matrices are supported alongside BF16 fused
banks. E4M3FN codes are multiplied by their stored BF16 or FP32 `weight_scale_inv` values in
128×128 blocks, then rounded to FP32 before the selected artifact quantizer runs. Despite
its name, `weight_scale_inv` is the dequantization multiplier. Source overrides resolve the
selected checkpoint's layout, including MTP. Unscaled FP8 banks are refused.
An FP8 text checkpoint still needs a separate supported table source: IQ4_NL GGUF or HF BF16
shards. Import of the FP8 checkpoint's own n-gram encoding is not implemented.
`qwen3_8_flash_next_q8` writes every routed and shared expert, the MTP block's too, as GGUF Q8_0
banks instead (8.5 bits a weight), which disk residency and tensor parallelism take; the other
recipe's native expert rows take the device and host placements only.

```bash
python3.11 -m tools.convert --model /path/to/HF-BF16-checkpoint \
  --recipe qwen3_8_flash_next --components text,ngram,mtp \
  --source ngram=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf \
  --device cpu --out models/flash-next-q4-q5.ninfer

# Write just the FP8 table from an already downloaded HF checkpoint.
python3.11 -m tools.convert --model /path/to/HF-BF16-checkpoint \
  --recipe qwen3_8_flash_next --components ngram \
  --source ngram=/path/to/HF-BF16-checkpoint --device cpu \
  --out models/flash-next-ngram-fp8.ninfer

# Fetch only the HF MTP tensors into a new directory, with bounded 8 MiB weight reads.
python3.11 -m tools.reference.fetch_slice --repo Qwen/Qwen3.8-Flash-Next \
  --revision de4b8e4d43b917e7706784d8bb445c9af86a3540 --mtp --out /path/to/mtp-subset
```

The subset includes a config, safetensors index and SHA-256 manifest for files and individual
tensors. Pass `--source mtp=/path/to/mtp-subset` to the native or GGUF recipe to use it; the HF
MTP block then uses Q4 routed experts and BF16 elsewhere. A server that ignores byte ranges is
refused before a full shard is read. Failed copies retain a `.partial` file, never a published
safetensors file; use a fresh output directory after resolving a failed transfer.

An FP8 table (`fp8_e4m3fn_row_fp16`, 51.8 GB) from the HF BF16 shards is supported but not
published: it improved held-out perplexity by 1.25% (worse on both code domains) for 80% more
table storage than IQ4_NL, which stays the release representation.

`--components text,vision` (with or without `ngram`) adds the Vision tower from the release's
`mmproj-Qwen3.8-Flash-Next-BF16.gguf` (`--source vision=PATH`): the same tower as Qwen3.5/3.6
(27 blocks of width 1152, merging 2×2 patches onto the text model's 2,560), kept in BF16, 0.9 GB.
`--model` then also needs `preprocessor_config.json` and `video_preprocessor_config.json`.

`--components text,mtp` (with or without `ngram` and `vision`) adds the MTP block from one of
Unsloth's MTP GGUFs (`--source mtp=PATH`; [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF),
folder `MTP/`, a `shared-` file, which borrows the model's token embedding and head):

```bash
python3 -m tools.convert --model /path/to/Qwen3.8-Flash-Next \
  --recipe qwen3_8_flash_next_gguf --components text,ngram,mtp \
  --source gguf=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  --source ngram=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf \
  --source mtp=/path/to/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name qwen3.8-flash-next --out models/flash-next-q2_0-mtp.ninfer
```

The block keeps its matrices in the GGUF's blocks and its 512 experts, also beside the Coder
build's 256; its norms drop their stored `1 + w`, and its hyper-connection matrices keep the
`shared-Q8_0` file's Q8_0 blocks, which their kernels read. The `shared-Q8_0` block adds 2.8 GB to
the model.

The DFlash2 drafter ([DFlash2 speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#dflash2-speculative-decoding)) is appended to
a converted artifact as its `dflash2` component, from [nazeshinjite's Q4_0 GGUF](https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF)
of [incoai's drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) and incoai's
`config.json`. The artifact's other objects keep their bytes; the drafter keeps its Q4_0 blocks
and adds 339 MB:

```bash
python3.11 scripts/pods/attach_dflash2.py --base models/flash-next-q2_0.ninfer \
  --gguf /path/to/Qwen3.8-Flash-Next-DFlash2-Q4_0.gguf \
  --config /path/to/Qwen3.8-Flash-Next-DFlash2/config.json \
  --output models/flash-next-q2_0-dflash2.ninfer
```

nazeshinjite's Q8_0 GGUF of the same drafter stores its two selector codebooks as Q8_0 too, which
the selector does not read (it takes Q4_0 rows or BF16); `--codebooks-gguf` takes them from the
Q4_0 GGUF beside the Q8_0 matrices, and the drafter adds 605 MB. On an RTX 3090 with the Coder
IQ1_M release and host experts (256 greedy tokens, two runs of each form, alternating) the Q8_0
matrices kept 2.84 tokens a round on the code prompt instead of 2.62 and decoded 124.4 tok/s
instead of 119.2, but 109.5 instead of 113.3 on the prose prompt, where both kept 2.12-2.13 tokens
a round. Every answer matched. The published artifacts keep the Q4_0 drafter.

Every matrix keeps the block type the release chose (see [GGUF block formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html)); the expert
banks keep the exporter's expert-major layout, so one expert is one contiguous range of bytes. The
recipe undoes llama.cpp's exporter conventions as the Qwen3.8-27B GGUF recipe does (grouped GDN
value heads, `1 + w` norms, `A_log`, the head-interleaved query and gate). The n-gram table keeps
the release's IQ4_NL rows, and its component carries the hash constants they were written for; the
runtime derives them again from the model's configuration and refuses a table that disagrees
([another table of the same shape](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#another-table-of-the-same-shape)).

## Run

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
# One GPU with room for every expert (48 GB for Q2_0, the 96 GB RTX PRO 6000 for IQ3_S).
./build/apps/ninfer-serve models/flash-next-q2_0.ninfer --ngram-table models/flash-next-ngram-table.ninfer \
  --max-context 32768

# Two 24 GB GPUs (two 32 GB for IQ3_S): every expert in device memory, one pipeline stage per GPU (Linux).
./build/apps/ninfer-serve models/flash-next-q2_0.ninfer --ngram-table models/flash-next-ngram-table.ninfer \
  --devices 0,1 --max-context 32768

# The same GPUs dividing every layer instead: GDN key heads, attention KV heads, routed experts (Linux).
./build/apps/ninfer-serve models/flash-next-q2_0.ninfer --ngram-table models/flash-next-ngram-table.ninfer \
  --devices 0,1 --tensor-parallel --max-context 32768

# One GPU: the experts in pinned host memory, the most used of them cached on the GPU.
./build/apps/ninfer-serve models/flash-next-q2_0.ninfer --ngram-table models/flash-next-ngram-table.ninfer \
  --expert-residency host --max-context 32768

# One GPU and little RAM: the experts stay in the artifact's files and stream into a GPU cache.
./build/apps/ninfer-serve models/flash-next-q2_0.ninfer --ngram-table models/flash-next-ngram-table.ninfer \
  --expert-residency disk --max-context 32768
```

A model converted with its table needs no `--ngram-table`. `ninfer` and `ninfer-perplexity` take
the same options, and the Docker image's `serve` command takes them with the files under `/models`
([launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen38-flash-next)).

| Option | Meaning |
|---|---|
| `--expert-residency device\|host\|disk` | expert banks in the stage devices' memory (default); in page-locked host memory that the expert kernels read across the bus; or left in the artifact's files, each layer's routed experts read into a device cache before they run |
| `--expert-cache-mib N\|auto` | With GGUF host or disk experts, `auto` sizes the cache after warm-up. `N` limits the [expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) across devices, including workspace loans and elastic pages. `0` requires all host experts pinned. Disk mode requires room for a full layer call. |
| `--expert-misses staged\|mapped` | GGUF host experts: a decode or verification call copies each routed expert its device cache lacks into device memory by the copy engine while the cached ones run, into a cache slot when one is free or when the expert's routes beat the coldest cached expert the call does not route ([the expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)), else into staging (`staged`, the default); or its expert kernels read the missing experts across the bus (`mapped`) |
| `--expert-dma-share F\|auto` | fraction of missing host experts that the GPU runs, `0..1`; the CPU computes the rest from RAM while the GPU runs the cached ones. `auto` (the default) gives each call of GGUF experts the split whose copies and CPU products end soonest by the times measured on earlier calls, and copies every miss of native experts. Calls of up to eight tokens (decode steps, one request's verification) give the CPU any missing expert, calls of 9 to 64 tokens (several requests' verifications, short prompt chunks) those with at most eight pairs; wider calls run every expert on the GPU. GGUF CPU products are the GPU's bit for bit ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share)) |
| `--expert-tail-skip N` | GGUF host experts with staged misses: a decode or verification call leaves out each routed expert its device cache lacks when every token of the call ranks it past place `N` (`1..9`) of its top ten, instead of copying it; the remaining experts keep their router weights (no renormalization). Lossy, off by default; prefill always runs every routed expert. On an RTX 3090 with Q2_0 and four short chat prompts, `7` decoded 9.0-17.6% and `6` 11.9-24.4% faster, copying 22-43% and 29-52% fewer expert bytes; perplexity over 5,115 tokens scored one token per call went from 4.667 to 4.710 with `7` and 4.688 with `6`, an order opposite to how much each leaves out, so that sample does not resolve the cost |
| `--expert-route-bias B` | GGUF host experts with staged misses: `0..1` added to the softmax probability of each expert the GPU holds when a decode or verification call picks a text layer's ten experts, which keep the weights of their unbiased probabilities. Lossy, off by default; prompts and the MTP block route as trained; also Edge0 ([route bias](https://iamwavecut.github.io/ninfer-all/docs/options.html#route-bias-toward-held-experts)) |
| `--expert-prefill-buffers 1\|2` | GGUF host experts: device buffers a wide prefill call copies its layer's uncached experts into; `2` alternates two, so the next layer's copies run while this layer's experts do, when half the free memory holds both. When half the free memory holds not even one, prompt chunks and verifications copy their missing experts through the staging in rounds instead. Default: `2` with the automatic cache, where both buffers hold cache slots between prompts, else `1`; the cache can borrow space in the buffers up to its limit. On an RTX 4090 with IQ3_S host experts the second buffer prefilled a 31,865-token prompt at 3,430 instead of 2,683 tokens/s and decoded within 2.4% of the one-buffer speed (one run each); on an RTX 3090 with Q2_0, before the buffers became cache slots, 8.5-10.5% faster at 5,462 tokens and 1.9-2.3% at 31,860 |
| `--iq1m-experts matrix\|vector` | GGUF IQ1_M experts of calls past eight tokens: ggml's integer matrix kernel once a call routes more than 16 rows to each expert on average for gate and up products and 6 for down products, the vector kernel below (default), or always the vector kernel in groups of eight columns; the two round the sums differently ([IQ1_M experts](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#iq1_m-experts-in-prompt-chunks)) |
| `--expert-cpu-threads N` | host experts with a CPU share: `1..256` CPU threads, the calling one included; default is one per physical core the process may use (its affinity mask, under a container CPU quota its share of them), and one usable CPU in eight stays with the threads that drive the GPU and serve requests ([the CPU share on one RTX 4090](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#the-cpu-share-on-one-rtx-4090)). On Windows the process affinity mask in the calling group limits even an explicit count to one thread per allowed physical core. |
| `--expert-cache-adaptive` | replace cold cached native experts between calls; off by default because it changes the CPU/GPU arithmetic partition |
| `--expert-profile PATH` | fill the expert cache at startup from counts recorded for the same artifact (`--expert-profile-out`); The default uses embedded v4 counts, then the built-in profile that matches the family and bank widths. Without the MTP block (no drafts, DFlash2, perplexity) the text layers' counts of a profile recorded with it |
| `--expert-profile-out PATH` | record every layer's expert routes after requests, for a later `--expert-profile` |
| `--expert-map FILE` | host or disk experts: count every expert's routes in `FILE` for a viewer ([expert map](https://iamwavecut.github.io/ninfer-all/docs/expert-map.html)); GGUF host experts refuse it with `--expert-cache-mib 0` |
| `--expert-mirror DIR` | disk experts: copies of the artifact's files on a second drive; reads alternate between the drives by 1 MiB stripe of the file offset ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)) |
| `--expert-direct auto\|on\|off` | disk experts on Linux: the NVMe drive writes the experts straight into device memory through NInfer's kernel modules; `auto` (default) when they are loaded and a self-test read passes, `on` fails startup otherwise ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)) |
| `--ngram-table PATH` | the table artifact to read the n-gram rows from; required for a model stored without its table. Any table of the model's hash constants, row count and row width, in any row format ([another table of the same shape](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#another-table-of-the-same-shape)); the smaller tables only when disk space is short ([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)) |
| `--ngram-residency disk\|ram\|ram-hot` | where the n-gram rows come from: the table's file, 16 rows a token (default); the whole 28.8 GB table in RAM; or the rows a hot-row profile ranks first in RAM and the rest from the file ([the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)) |
| `--ngram-io buffered\|direct\|mmap` | how rows are read from the file: positioned reads through the OS page cache (default), reads past it (`O_DIRECT`, `FILE_FLAG_NO_BUFFERING`), or copies out of a mapping |
| `--ngram-io-depth N` | row reads in flight (1 to 1024, default 64) |
| `--ngram-dedupe on\|off` | read a row that a pass addresses several times (a repeated n-gram) once and copy it to its other places (default `on`); the rows are the same either way |
| `--ngram-hot-profile PATH` | `ram-hot`: override the selected table's embedded profile with a `ninfer-ngram-profile` file |
| `--ngram-ram-mib N` | `disk`: cached rows and their index (default `0`, off); `ram-hot`: resident profile rows and their index (default 4096 MiB) |
| `--ngram-lock` | `ram`, `ram-hot`: lock the resident rows in physical memory (`mlock`, `VirtualLock`; needs the memlock limit or the privilege) |
| `--no-ngram-table` | run without the n-gram table: see [below](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#without-the-n-gram-table) |
| `--kv-resident N\|all\|auto` | positions of each sparse-attention layer's KV a sequence keeps in device memory; a longer `--max-context` streams those layers ([streamed KV](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv)). `auto` (default): 32,768 with host or disk experts; with device experts all, or on one GPU, where every position's KV would leave less than 320 MiB beside the sequences' snapshots once the rest is allocated, as many as leave that room beside a layer's staging copy and the prompt span, at least 32,768 (16,384 for a drafter when the indexer needs over half the free memory or the streamed prompt budget exceeds it) |
| `--gdn-state-fp16` | the Gated DeltaNet recurrent states and their snapshots in FP16, half the bytes of each ([measured on Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#concurrent-decoding)); FP32 by default |
| `--embedding-residency device\|host` | the input token embedding in the GPU's weight arena (default) or in pinned host memory mapped into the GPU, which each step's gather reads over the bus; one device or pipeline stages, not `--tensor-parallel`. On an RTX 3090 Qwen4-35B-A3B UD-IQ4_XS kept 19.0 GiB of weights on the GPU instead of 19.3 and wrote the same tokens at 166.3-166.5 tok/s without drafts against 166.2-166.6, and 248.3-249.0 and 206.6-207.0 with automatic drafting on code and prose against 248.5-248.7 and 206.9-207.1; startup took 8.5 s instead of 7.2 |
| `--rope-yarn`, `--rope-yarn-factor F` | YaRN past the native 262,144 positions, as for the Qwen3.5 family: at `--max-context` / 262,144 once the window passes it, or at a fixed factor `F` (`1..4`) for every position. It reaches every rotation the model makes, the sparse-attention layers', their indexer's and the MTP block's, and changes every answer, short ones too. Without it positions past 262,144 rotate unscaled. `--rope-scaling-factor` is not available for this model. The startup log names the factor, and the request log's `server_start` record reports the resolved rotation (`engine.rope`) |
| `--devices A,B,...` | one pipeline stage per GPU; layers are split so that every stage holds about the same stored bytes (`--stage-layers` overrides); with host or disk experts each GPU copies and caches the experts of its own stage's layers ([measured](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#host-and-disk-experts-over-two-rtx-4090s)) |
| `--tensor-parallel`, `--tensor-split A,B,...` | with `--devices`: every layer divided over the GPUs, its GDN key heads, its sparse-attention KV heads and its routed experts (GGUF banks on the devices), each GPU keeping the hyper-connection stack, running a run of the shared expert and projecting its rows of the head; MTP and Vision on the first ([tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-qwen38-flash-next)) |

With device experts every expert runs on the GPU. With GGUF host and disk experts, by default the
CPU computes a share of the missing experts of each call of up to eight tokens, and with host
experts of those with at most eight pairs in calls of up to 64 ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share));
host experts draft with the artifact's DFlash2 drafter, four tokens a round, or without one (or on
Qwen4-35B-A3B) with its MTP block, three ([DFlash2](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#dflash2-speculative-decoding), [MTP](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-speculative-decoding)); and
the sparse-attention KV past 32,768 positions streams from host memory ([streamed
KV](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv)), which leaves the device memory to the expert cache.
Native-format experiments are retained for reference. The existing GGUF artifacts support both host
and disk residency; disk residency reads into a device cache. Disk residency relies on the OS page
cache for repeated file reads; the engine keeps no RAM cache of experts of its own, only the device
cache and bounded transfer buffers.

With disk experts the engine loads each missing expert once per call, in ascending expert order.
When a call has at least as many route entries as the layer has experts, the CPU marks the local
expert IDs and compacts the marks in place. The temporary list then takes one 32-bit word per
expert, even for a long prompt chunk. Shorter lists use a sort. Both paths skip masked routes.
