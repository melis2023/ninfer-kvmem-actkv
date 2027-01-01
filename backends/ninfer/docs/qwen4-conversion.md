# Qwen4 conversion

Convert GGUF or safetensors weights and attach the correct table.

[Return to Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html)

## Converting

### From Unsloth's GGUFs

`qwen3_8_flash_next_gguf` reads Unsloth's GGUFs as it reads Flash-Next's: every matrix in its block
format ([Published artifacts](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#published-artifacts)). `--model` needs only the release's
configuration and tokenizer files, not its safetensors. Each of Unsloth's quantized releases is
two shards: the model, and the n-gram table (`--source ngram`). The model's shard stores the MTP
block after the 40 layers (block 40, `nextn_predict_layers` 1), and `mtp` among the components
reads it from there; `--source mtp` takes an MTP GGUF instead. llama.cpp's exporter writes
matrices that read the same input as one tensor (`attn_qkv_gate`, `ssm_beta_alpha`,
`hc_{attn,ffn}_down_inject`); the converter splits them by rows. Where the GGUF stores n-gram hash
constants, they must equal those the config derives.

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B \
  --include '*.json' --include 'tokenizer-compat/*'
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir models/Qwen4-35B-A3B-GGUF \
  --include 'UD-Q4_K_M/*' --include mmproj-BF16.gguf
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --local-dir models/Qwen4-35B-A3B-GSQ-RCO-GGUF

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
  --source ngram=models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --device cpu --rows-per-chunk 65536 \
  --out models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer
```

A release's own table shard (`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`) in its place
writes the IQ4_NL or Q8_0 table.

`--proposal` adds the proposal head: the rows of the output head for the tokens that the
repository's frequency ranking lists first ([Speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)),
in the GGUF's blocks.

UD-Q8_K_XL stores Q8_0 routed experts beside BF16 shared experts, and the MTP block's routed
experts in BF16. The converter keeps them as stored. The GGUF expert kernels read only GGUF blocks,
so the engine runs a BF16 shared expert as its own gate, up and down products after each routed
call. This works on one GPU, with host or disk experts and on every tensor-parallel rank
([checks](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#ud-q8_k_xl)). Unsloth's other sizes were not converted.

ISTA-DASLab's GSQ-RCO GGUFs convert with the same command: `--source gguf=` names the build's
`Qwen4-35B-A3B-GSQ-RCO-<ID>-00001-of-00002.gguf`, `--source ngram=` the repository's
`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` or `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, the table the model
then names, and `--source vision=` Unsloth's `mmproj-BF16.gguf` or the repository's
`mmproj-Qwen4-35B-A3B-BF16.gguf`. The Q2_K_XL, Q3_K_XXS and Q3_K_XL builds were not converted,
and IQ3_XXS only as [IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#gsq-rco-iq3_xxs-uncensored).

A fine-tune without PLE converts the same way and needs no table: wolledotai's
[Qwen4-35B-A3B-TableFree](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree) with `--model` its
release files, `--components text,mtp --proposal` and `--source gguf=` the
`wolle-one-checkpoint-Q3_K_XL.gguf` of its
[GGUF repository](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree-GGUF) (a 15,060 MiB artifact; the startup line reads `n-gram table
not used (no PLE layers)`). On an RTX 4090 (450 W, driver 595.112.07, 2026-12-12), INT8 KV, a
context of 262,144, greedy, 384 tokens, two runs each, the automatic drafting decoded a code prompt
at 346.3 and 351.1 tok/s, an explanation at 345.9 and 345.7 and a short story at 295.5 and 294.0,
and the edit of a 3,248-token script ([DFlash2 drafting](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting)) at 1,054.7, against
249.7-255.3 without drafts, with the same tokens. A 126,811-token prompt ran at
9.59k tok/s (10.07k without drafts) and its summary decoded at 296.0 (226.6). Its perplexity
(`ninfer-perplexity`, BF16 KV, windows of 4,096 positions at a stride of 2,048; RTX 3090, 350 W,
driver 595.112.13) was 4.861 on `ninfer-ppl-1m-v1` with `--quick` (261,161 targets) against 4.710
for UD-IQ4_XS with the BF16 table: 6.273 against 5.735 on the Chinese reference, 7.874 against
7.842 on the English long form, 6.666 against 6.553 on the English reference and 1.681 against
1.656 on code. The weights' formats differ (Q3_K_XL against IQ4_XS), so these numbers mix the
fine-tune with its quantization.

### Agnes-3.1-Flash

[Agnes-3.1-Flash](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash) (Apache-2.0) has the architecture
of Qwen4-35B-A3B in 48 blocks instead of 40, with the same Vision tower and MTP block. The converter
takes its configuration names (`AgnesMoeForConditionalGeneration`), and the commands on this page
apply with its files. Its GGUFs hold the model and the n-gram table in one file:

```bash
hf download Agnes-AI/Agnes-3.1-Flash --local-dir models/Agnes-3.1-Flash \
  --include '*.json' --include 'tokenizer-compat/*'
hf download Preyazz/Agnes-3.1-Flash-GGUF --local-dir models/Agnes-3.1-Flash-GGUF \
  --include Agnes-3.1-Flash-IQ4_XS.gguf --include mmproj-Agnes-3.1-Flash-BF16.gguf

python3 -m tools.convert --model models/Agnes-3.1-Flash \
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
  --source gguf=models/Agnes-3.1-Flash-GGUF/Agnes-3.1-Flash-IQ4_XS.gguf \
  --source ngram=models/Agnes-3.1-Flash-GGUF/Agnes-3.1-Flash-IQ4_XS.gguf \
  --source vision=models/Agnes-3.1-Flash-GGUF/mmproj-Agnes-3.1-Flash-BF16.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name agnes-3.1-flash --proposal --out models/Agnes-3.1-Flash-IQ4_XS-ninfer-v3.ninfer
```

- The artifact takes 23.6 GiB. A 24 GB card needs `--expert-residency host`.
- The release's n-gram table is Qwen4-35B-A3B's, so its [published tables](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)
  serve as `--ngram-table`.
- Blocks 16 to 27 are one group of four blocks stored three times. The artifact stores and loads
  each copy.
- The chat template puts Agnes's own system message before the request's. Reasoning efforts are
  `low`, `medium` and `xhigh`, the default.

The artifact answered questions in English and Russian, called a tool, described an image and found
a phrase in a 24,510-token prompt on an RTX 3090 with host experts. Its perplexity and its decoded
text have not been compared with the release's own code.

### Agnes-3.1-Pro

[Agnes-3.1-Pro](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) (Qwen Community License 1.0) has the
architecture of [Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)
in 56 blocks instead of 48. The converter takes its configuration names
(`AgnesProForConditionalGeneration`), and Flash-Next's guide applies to its artifacts.

```bash
hf download Agnes-AI/Agnes-3.1-Pro --local-dir models/Agnes-3.1-Pro \
  --include '*.json' --include '*.jinja' --include '*.safetensors'

python3 -m tools.convert --model models/Agnes-3.1-Pro \
  --recipe qwen3_8_flash_next --components text,ngram,vision \
  --source ngram=models/Agnes-3.1-Pro --device cpu --rows-per-chunk 65536 \
  --name agnes-3.1-pro --proposal --out models/Agnes-3.1-Pro-Q4-ninfer-v3.ninfer
```

- The checkpoint is 396 GB and the artifact 140.2 GB, 51.8 GB of it the n-gram table in FP8. The
  conversion took 58 minutes on 30 CPU threads of an EPYC 7J13.
- The release has no weights for the MTP block that its configuration names, so the artifact has no
  `mtp` component. `--lookup-ngram` drafts by context lookup.
- The configuration sets YaRN at factor 4, and the engine runs it at every position without an
  option. `--rope-yarn-factor` sets another factor above 1.
- Blocks 20 to 31 are one group of four blocks stored three times. The artifact stores and loads
  each copy.
- With `--expert-residency host` the engine serves one request at a time with this recipe's experts.
  `qwen3_8_flash_next_q8` stores them in 8 bits for disk residency and tensor parallelism. It was not
  run on this checkpoint.
- The n-gram table is Flash-Next's: 31 of the 33 files that hold it have the same SHA-256. Flash-Next's
  [published tables](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html) therefore serve as `--ngram-table`, and `--components text,vision`
  leaves the rows out of the artifact.
- The chat template puts Agnes's own system message before the request's. Reasoning efforts are
  `low`, `medium` and `xhigh`, the default.

On an RTX 5000 Ada (32 GB, 250 W) with `--expert-residency host` the artifact answered questions in
English and Russian, called a tool and used its result, described an image, and found a phrase in
prompts of 58,223 and 294,295 tokens, the second one past the original window. It also answered with
Flash-Next's published IQ4_NL table. It decoded
13.8 tokens per second and read those prompts at 447 and 395 (1 January 2027, one run each). The
routed experts take 81 GB of pinned RAM. Its perplexity and its decoded text have not been
compared with the release's own code.

### From TernaryNet's GGUFs

[TernaryNet/T-Qwen4-35B-A3B-GGUF](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF) stores the routed experts
in ternary blocks, and its more frequent ones in blocks of five levels
([formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats)), of matrices rotated on their input side as
[Gyro's](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#gyro-ggufs) are, here each 512 consecutive values
together. The same recipe converts them:

```bash
hf download TernaryNet/T-Qwen4-35B-A3B-GGUF --local-dir models/T-Qwen4-35B-A3B-GGUF \
  --include 'T-Qwen4-35B-A3B-8.9GB-*' --include mmproj-T-Qwen4-35B-A3B-BF16.gguf

python3 -m tools.convert --model models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
  --source gguf=models/T-Qwen4-35B-A3B-GGUF/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf \
  --source ngram=models/T-Qwen4-35B-A3B-GGUF/T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf \
  --source vision=models/T-Qwen4-35B-A3B-GGUF/mmproj-T-Qwen4-35B-A3B-BF16.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name t-qwen4-35b-a3b --proposal --out models/T-Qwen4-35B-A3B-8.9GB-ninfer-v3.ninfer
```

That artifact is 11.8 GB. Its n-gram table is the repository's second shard: the table command above
with `--source ngram=` that shard writes it, 21.8 GB in Q8_0.

- The routed experts keep their blocks. A layer's two stacks (`_exps` and `_exps_hi`, which its maps
  place) become one bank of `gguf_t3_2` and `gguf_p5_1` matrices in the order of the expert numbers.
- The matrices of 27 and 81 levels become Q5_0 and Q8_0 with the same values: a block repeats its one
  scale for each 32 values. The output head's two tiers become one Q8_0 matrix in the order of the
  tokens.
- The rotated hyper-connection matrices return to the plain basis and are quantized to Q8_0 by
  ggml's reference rounding.
- The other rotated matrices (attention, Gated DeltaNet and the shared expert) keep their basis. The
  engine rotates their inputs, 1,024 values together for the mixers and 512 for the shared expert.

These files run on one GPU, or in pipeline stages over several (`--devices`). With
`--expert-residency host` the experts go to pinned host memory (6.7 GB of the 8.9 GB file), and with
`disk` they stay in the artifact's file. Those whose gate and up matrices are in blocks of five
levels, 753 of 10,240, live in device memory in both cases (0.7 GB): a slot of the device cache holds
a ternary gate and up beside a down matrix of either kind. The engine refuses the files with
`--tensor-parallel` or a loop adapter.

One request, greedy, 256 tokens after prompts of 4,068 and 64,019 tokens, `--max-context 70000`, the
IQ4_NL n-gram table (2026-12-25); beside it TernaryNet's llama.cpp (tag `t-qwen4-v1.1-7e92780`,
`llama-bench` with flash attention, prompts of 4,096 and 64,000 tokens) on the same cards and file:

| Card | Program | Prompt, tok/s | Decode, tok/s |
|---|---|---:|---:|
| RTX 3090, 350 W | NInfer, the default drafts | 6,680 / 6,290 | 261.5 / 265.8 |
| | NInfer, `--spec none` | 6,770 / 6,490 | 170.0 / 177.3 |
| | TernaryNet's llama.cpp | 3,725 / 3,439 | 188.3 / 166.4 |
| RTX 5070 Ti, 300 W | NInfer, the default drafts | 8,660 / 8,050 | 280.6 / 272.2 |
| | NInfer, `--spec none` | 8,690 / 8,610 | 208.0 / 213.0 |
| RTX 3060, 170 W | NInfer | 2,410 / 2,150 | 88.8 / 91.4 |
| | NInfer, `--expert-residency host` | 2,220 / 2,050 | 115.2 / 112.5 |
| | NInfer, `--expert-residency disk` | 2,280 / 2,420 | 77.2 / 76.3 |
| | TernaryNet's llama.cpp | 1,727 / 1,474 | 106.1 / 93.3 |

Without drafts NInfer decodes this file slower than TernaryNet's program after 4,068 tokens, by 10%
on the RTX 3090 and by 16% on the RTX 3060. After 64,019 tokens it is 7% faster on the first and 2%
slower on the second. NInfer's own UD-IQ1_S artifact, which has no rotations, decodes 202.4 tok/s
without drafts on the RTX 3090. On the RTX 3060 this context leaves no room for the drafting state
beside the experts, so the default runs without drafts there. With the experts in host memory it
drafts (80.6 and 82.4 tok/s with `--spec none`).

Perplexity over the first 40 KB of WikiText in windows of 4,096 tokens agrees with that program: a mean
window NLL of 1.9011 against its 1.8987. Two RTX 3060 as pipeline stages gave the same text as one.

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
  --out models/qwen4-35b-a3b-q8-ninferall-v4.ninfer
```

```bash
# The same with the release's Vision tower; the file is self-contained.
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_q8 \
  --components text,mtp,ngram,vision --source ngram=models/Qwen4-35B-A3B \
  --out models/qwen4-35b-a3b-q8-vision-ninferall-v4.ninfer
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

### From OrbitQuant

The matrices of an [OrbitQuant](https://github.com/iamwavecut/OrbitQuant) calibration take the place of the recipe's
([names and layout of the folder](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#stq-matrices-from-an-orbitquant-calibration)).
`qwen3_8_flash_next_hc8` keeps the hyper-connection matrices in Q8_0 and other small matrices in BF16. The published files took their
MTP block from [fussraider's tuned head](https://huggingface.co/fussraider/Qwen4-35B-A3B-MTP-Tuned), and `attach_dflash2.py` added the drafter.
`--proposal` gives the drafts [131,072 rows of the head in 3 bits](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#start-with-an-official-recipe):

```bash
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_hc8 --device cuda \
  --source orbitquant=/path/to/Qwen4-35B-A3B-orbitquant --source mtp=/path/to/tuned-mtp.safetensors \
  --source ngram=models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --components text,vision,mtp --proposal --name Qwen4-35B-A3B-OrbitQuant-STQ-3bit --out base.ninfer
python3.11 -m scripts.pods.attach_dflash2 --base base.ninfer --matrix-format q4_0 \
  --safetensors models/Qwen4-35B-A3B-NVFP4-DFlash2/model.safetensors --config models/Qwen4-35B-A3B-NVFP4-DFlash2/config.json \
  --source repo=prexon-ai/Qwen4-35B-A3B-NVFP4-DFlash2 --output models/Qwen4-35B-A3B-OrbitQuant-STQ-3bit-ninferall-v4.ninfer
```

### From a ModelOpt NVFP4 checkpoint

`qwen3_8_flash_next_nvfp4` reads a checkpoint that NVIDIA ModelOpt quantized to NVFP4, in the
layout of [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) and
[satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated),
the two checkpoints it was checked on: each routed expert matrix as packed E2M1 codes (`weight`), an
E4M3 scale for each 16 values (`weight_scale`) and one FP32 multiplier (`weight_scale_2`), the MTP
block's experts as per-block FP8, the n-gram table as FP8 codes with one scale, and the rest BF16.
The recipe keeps the routed experts as stored:

| Part | Stored as |
|---|---|
| Routed experts of the 40 layers | ggml NVFP4 banks: the checkpoint's codes and block scales, in ggml's block order; an expert's three multipliers as FP32 in its layer's `moe/expert_scales`, which the expert kernels apply in FP32 (gate and up before SwiGLU, down after its product) |
| Shared experts and the MTP block's experts | GGUF Q8_0 banks, as `qwen3_8_flash_next_q8` writes them |
| The rest of the model | as `qwen3_8_flash_next`: attention, Gated DeltaNet and embedding Q8, the head Q6, routers, norms and hyper-connection matrices BF16 |
| n-gram table | a stock table GGUF's rows byte for byte, or the checkpoint's FP8 table: its values (code times scale) as Q8_0 rows, 136 bytes a row, by ggml's reference rounding |

The converter accepts ordinary E4M3 block scales and ModelOpt CSF32 scales in the same
checkpoint. For CSF32, it reconstructs the scale bytes from the row bases, packed deltas
and exceptions during conversion. Both inputs produce standard ggml NVFP4 banks. The engine
reads the same bank layout in both cases. The converter copies each FP32 matrix multiplier
directly to `moe/expert_scales`.

The checkpoint's `input_scale` values, the calibrated multipliers of NVFP4 activations, are not
stored: the expert kernels take BF16 activations or choose their scales from each call's values
([Running](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#running)). `qwen3_8_flash_next_nvfp4_hc8` writes the same model with the
hyper-connection matrices as Q8_0 rows (HC8), as the GGUF conversions hold them: a token then reads
half the bytes of those matrices, at the cost of their rounding
([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#an-nvfp4-checkpoint)). `qwen3_8_flash_next_nvfp4_hc12` keeps the checkpoint's BF16
words and stores them in [12 bits each](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#hyper-connection-matrices-in-12-bits-a-word).

`--source ngram=` names the table whose digest the model records. It is a table GGUF of the stock
model (BF16, Q8_0 or IQ4_NL rows), or the checkpoint, whose own table is ModelOpt's FP8 rounding of the
release's table: codes under one scale, which the recipe stores as Q8_0 rows. Over 65,304 targets
the two score within 0.1% of each other ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#an-nvfp4-checkpoint)), and a model runs
with either (`--ngram-table`). The commands below name the stock Q8_0 table, which is
[published](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#published-artifacts):

```bash
hf download satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated \
  --local-dir models/Qwen4-35B-A3B-NVFP4-Abliterated
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --local-dir models/Qwen4-35B-A3B-GSQ-RCO-GGUF

# The model without its table, with the Vision tower, the MTP block and the proposal head.
python3.11 -m tools.convert --model models/Qwen4-35B-A3B-NVFP4-Abliterated \
  --recipe qwen3_8_flash_next_nvfp4 --components text,vision,mtp \
  --source ngram=models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --device cpu --rows-per-chunk 65536 --name qwen4-35b-a3b-nvfp4-abliterated --proposal \
  --out models/Qwen4-35B-A3B-NVFP4-Abliterated-ninfer-v3.ninfer
```

On 32 CPU threads (`torch 2.15.0+cpu`) this takes 2 minutes 15 seconds, about 15 seconds of it the
hash of the table: 1,218 objects and 21.77 GiB, or 21.46 GiB with HC8. With
`--source ngram=models/Qwen4-35B-A3B-NVFP4-Abliterated` the model names the checkpoint's table
instead (four minutes, two of them the table's rounding and hash), and `--components ngram` with
the same source writes that table as an artifact of its own, 20.27 GiB in two minutes. The NVFP4
banks run on the device, in pinned host memory and from the artifact's files, with the CPU share
and tensor parallelism of the other GGUF banks.
