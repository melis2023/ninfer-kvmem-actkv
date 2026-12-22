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
  --include '*.json' 'tokenizer-compat/*'
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir models/Qwen4-35B-A3B-GGUF \
  --include 'UD-Q4_K_M/*' mmproj-BF16.gguf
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

A fine-tune without PLE converts the same way and needs no table: gr0010's
[Qwen4-35B-A3B-TableFree](https://huggingface.co/gr0010/Qwen4-35B-A3B-TableFree) with `--model` its
release files, `--components text,mtp --proposal` and `--source gguf=` its
`wolle-one-checkpoint-Q3_K_XL.gguf` (a 15,060 MiB artifact; the startup line reads `n-gram table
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
