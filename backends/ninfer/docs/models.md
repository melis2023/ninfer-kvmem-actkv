# Model downloads

Find the file size, components and dependencies for each published model.
Use the [model selector](https://iamwavecut.github.io/ninfer-all/docs/choose.html) to compare GPU, RAM and disk requirements.
Use [launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) for the corresponding commands.

## Download a model

Choose a key with `--list`. The launcher downloads dependencies, including a separate table or base model.
In a Linux checkout, start in the repository root.

```bash
export NINFER_MODEL_DIR="$PWD/models"
./scripts/download-model.sh --list
./scripts/download-model.sh bonsai2.5-27b-pq2_0
./scripts/run.sh bonsai2.5-27b-pq2_0
```

Inside a [Linux package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html), use `./download-model.sh` and `./run.sh`.
In a [Windows package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html), use `.\download-model.bat` and `.\run.bat`.

## Read the catalog

Each name links to its Hugging Face card. `hf download REPO FILE.ninfer --local-dir models` fetches a file, and the
programs also take the repository itself in place of a path ([artifacts from the Hub](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#artifacts-from-the-hugging-face-hub)).
The Bonsai, GSQ-RCO, looped, Flash-Next, Edge0, Qwen4-35B-A3B, Gemma 4, Flint, Mistral 5, DeepSeek-V4.1-Flash, Inkling 2 and Muse Glimmer artifacts use formats that only this engine reads.
Rows go from the fewest bits per weight to the most.
✓ means the artifact carries the component, — that it does not.
Drafting lists the drafters the artifact carries; a linked one is an artifact of its own.
Flash-Next, Edge0, Qwen4-35B-A3B and DeepSeek-V4.1-Flash models also need an n-gram table, an artifact of its own:
their Notes link it, and [N-gram tables](#n-gram-tables) lists them all. Take the recommended table;
the smaller ones are for machines short of disk space.

## Ternary Bonsai 2 27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Ternary Bonsai 2 27B](https://huggingface.co/WaveCut/Ternary-Bonsai-2-27B-NInfer-all) | 8.87 | ternary, 2.125 bits | ✓ | MTP<br>DFlash2<br>Proposal head | Bonsai-trained MTP head and DFlash2 adapter |

## Ternary Bonsai 2.5 27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [PTQ1_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-all) | 6.17 | ternary PTQ1_0, 1.75 bits | ✓ | MTP<br>Proposal head | PrismML's MTP head; the longest windows |
| [PQ2_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-all) | 7.37 | ternary, 2.125 bits | ✓ | MTP<br>Proposal head | PrismML's MTP head, [faster prefill in the two-format test](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#prompt-time-by-depth-1) |

## Qwen3.8-27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all) | 13.99 | GGUF blocks, 3.5 bits | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all) | ISTA-DASLab's GGUF blocks byte for byte with a Q6_K MTP head |
| [Official](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all) | The official artifact, which the reference tables use |
| [Abliterated](https://huggingface.co/WaveCut/Huihui-Qwen3.8-27B-abliterated-NInfer-all) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all) | The official recipe |
| [Uncensored, HauhauCS Aggressive](https://huggingface.co/WaveCut/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-DFlash2-NInfer-all) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all) | The tune's MTP head |
| [MXFP8-CRACK](https://huggingface.co/WaveCut/Qwen3.8-27B-MXFP8-CRACK-NInfer-all) | 16.96 | groupwise-int | ✓ | MTP<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all) | Without bundled DFlash2 adapter |
| [DSpine Drafter (Tencent)](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all) | 2.27 | Q8 layers and a BF16 code bridge | — | — | Drafter artifact loaded with `--spec dspine --draft-model` beside any Qwen3.8-27B artifact |

## Looped Qwen3.8-27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Loop adapter v3.1.2](https://huggingface.co/WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-all) | 0.23 | FP32, as published | — | — | An overlay: `--loop-adapter` attaches it to the official, GSQ-RCO IQ3_S, Ternary Bonsai 2 or 2.5 artifact above; with the official, a mean of 24.75 of 30 on AIME 2025 over four seeds under the release's protocol and grader, against 23.75 for the release's vLLM plugin on the BF16 weights (the base model: 21.75) |

The v3.1 loop adapter runs three passes over layers 24-39 with LoopCD-Hidden on the last; the base
artifact keeps its own drafters, and without `--loop-adapter` it runs as before
([looped Qwen3.8-27B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)).

## Qwen3.6-35B-A3B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [NVFP4](https://huggingface.co/WaveCut/Qwen3.6-35B-A3B-NVFP4-NInfer-all) | 21.04 | NVFP4 experts, Q8 projections | ✓ | MTP<br>DFlash2<br>Proposal head | RedHatAI's NVFP4 experts code for code, incoai's DFlash2 drafter; `sm_120a` GPUs only |

## Qwen3.8-Flash-Next

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Coder GSQ-RCO IQ1_M](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-NInfer-all) | 30.76 | GGUF blocks | ✓ | MTP<br>DFlash2 | Expert-pruned coding build, 256 experts per layer; shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |
| [GSQ-RCO Q2_0](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-NInfer-all) | 38.23 | GGUF blocks: ISTA-DASLab's GSQ-RCO 2.4 bits | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |
| [UD-IQ2_XS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ2_XS-NInfer-all) | 47.43 | GGUF blocks: Unsloth Dynamic v3.1 | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-NInfer-all) | 54.24 | GGUF blocks: ISTA-DASLab's GSQ-RCO 3.5 bits | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |
| [UD-IQ3_XXS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-all) | 54.66 | GGUF blocks: Unsloth Dynamic v3.1 | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |

## Looped Qwen3.8-Flash-Next

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Loop adapter](https://huggingface.co/WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-all) | 0.26 | FP32, as published | — | — | An overlay: `--loop-adapter` attaches it to the Q2_0, IQ3_S, UD-IQ2_XS or UD-IQ3_XXS artifact above; the Coder IQ1_M build, with 256 experts a layer, refuses it |

The merged loop adapter (`ckpt_final`) runs two passes over layers 16-31; the base artifact keeps
its drafters, and without `--loop-adapter` it runs as before
([Looped Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#looped-qwen38-flash-next)).

## Qwen4-35B-A3B

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Qwen4-35B-A3B-OpenUncensored-LoRA-NInfer-all) with an unedited Qwen4-35B-A3B base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [UD-IQ1_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-all) | 10.10 | GGUF blocks, IQ1_S to IQ2_XS experts | ✓ | MTP | Unsloth's UD-IQ1_S GGUF byte for byte, its Q4_K hyper-connection matrices in Q8_0; requires an n-gram table ([BF16; Q8_0 or IQ4_NL only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-all) | 13.94 | GGUF blocks, IQ1_S to IQ3_S experts | ✓ | MTP<br>DFlash2 | ISTA-DASLab's GSQ-RCO IQ2_S GGUF byte for byte, its BF16 and Q4_K hyper-connection matrices in Q8_0; requires an n-gram table ([BF16; Q8_0 only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [QUASAR IQ2_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-QUASAR-IQ2_S-NInfer-all) | 13.93 | GGUF blocks, IQ2_XS to IQ3_XXS and Q2_K experts | ✓ | MTP<br>DFlash2 | QUASAR-QAT's quantization-aware-trained IQ2_S GGUF byte for byte, with fussraider's tuned MTP head and OceanZ's DFlash2 drafter; requires an n-gram table ([BF16; Q8_0 only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [GSQ-RCO IQ3_XXS Uncensored](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-all) | 16.10 | GGUF blocks, IQ1_M to IQ3_S experts | ✓ | MTP<br>DFlash2 | ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF with alesha-pro's refusal directions merged into 39 output matrices (Q8_0): refusals removed; the other matrices as in IQ3_S; requires an n-gram table ([BF16; Q8_0 only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [Swift IQ3_XXS](https://huggingface.co/WaveCut/Swift-Qwen4-35B-A3B-IQ3_XXS-NInfer-all) | 17.04 | GGUF blocks, IQ3_XXS to Q4_K experts | ✓ | MTP | UkisAI’s fine-tune for shorter reasoning. The launcher downloads the shared [BF16 table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all). |
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-all) | 16.98 | GGUF blocks, IQ1_M to IQ3_S experts | ✓ | MTP<br>DFlash2 | ISTA-DASLab's GSQ-RCO IQ3_S GGUF byte for byte, its BF16 and Q4_K hyper-connection matrices in Q8_0; requires an n-gram table ([BF16; Q8_0 only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [GSQ-RCO Q3_K](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q3_K-NInfer-all) | 16.98 | GGUF blocks, Q2_0 to Q5_K experts | ✓ | MTP<br>DFlash2 | ISTA-DASLab's GSQ-RCO Q3_K GGUF byte for byte, its BF16 and Q4_K hyper-connection matrices in Q8_0: scalar types only, the attention in Q8_0, the size of IQ3_S; fussraider's tuned MTP head and OceanZ's DFlash2 drafter; requires an n-gram table ([BF16; Q8_0 only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [UD-IQ4_XS](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all) | 20.15 | GGUF blocks, IQ4_XS and Q4_K experts | ✓ | MTP | Unsloth's UD-IQ4_XS GGUF byte for byte, its Q6_K and Q5_K hyper-connection matrices in Q8_0; requires an n-gram table ([BF16; Q8_0 or IQ4_NL only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [Swift IQ4_XS](https://huggingface.co/WaveCut/Swift-Qwen4-35B-A3B-IQ4_XS-NInfer-all) | 20.15 | GGUF blocks, IQ4_XS and Q4_K experts | ✓ | MTP | UkisAI’s fine-tune for shorter reasoning. The launcher downloads the shared [BF16 table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all). |
| [GSQ-RCO Q4_K_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-NInfer-all) | 20.99 | GGUF blocks, Q2_K to Q4_K experts | ✓ | MTP<br>DFlash2 | ISTA-DASLab's GSQ-RCO Q4_K_S GGUF byte for byte, its BF16 and Q4_K hyper-connection matrices in Q8_0: the attention in Q8_0; fussraider's tuned MTP head and OceanZ's DFlash2 drafter; requires an n-gram table ([BF16; Q8_0 only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [NVFP4 Abliterated](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all) | 21.77 | NVFP4 experts, Q8 projections | ✓ | MTP | satellitedown's abliteration of Integral-Inference's ModelOpt NVFP4 quantization: refusals removed; the experts' NVFP4 codes as stored; requires an n-gram table ([BF16; Q8_0 or IQ4_NL only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [NVFP4 Abliterated HC8](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all) | 21.46 | NVFP4 experts, Q8 projections | ✓ | MTP | The same model with its hyper-connection matrices rounded to Q8_0 rows: faster, 0.15% more perplexity; the same repository |
| [NVFP4](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-NInfer-all) | 22.27 | NVFP4 experts, Q8 projections | ✓ | MTP<br>DFlash2 | NVIDIA's ModelOpt NVFP4 quantization, the experts' codes as stored; fussraider's tuned MTP head and OceanZ's DFlash2 drafter; requires an n-gram table ([BF16; Q8_0 or IQ4_NL only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [NVFP4 HC8](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-NInfer-all) | 21.96 | NVFP4 experts, Q8 projections | ✓ | MTP<br>DFlash2 | The same model with its hyper-connection matrices rounded to Q8_0 rows: faster, 0.13% more perplexity; the same repository |
| [Uncensored DealignAI Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Uncensored-DealignAI-Q4_K_M-NInfer-all) | 22.31 | GGUF blocks, Q4_K and Q6_K experts | ✓ | MTP<br>DFlash2 | DealignAI's uncensored Q4_K_M GGUF byte for byte (refusals removed in the weights), its BF16 hyper-connection matrices in Q8_0; fussraider's tuned MTP head and OceanZ's DFlash2 drafter; DealignAI's license reserves hosted inference; requires an n-gram table ([BF16; Q8_0 only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [UD-Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all) | 23.11 | GGUF blocks, IQ4_XS to Q6_K experts | ✓ | MTP | Unsloth's UD-Q4_K_M GGUF byte for byte, its MTP block's Q5_K hyper-connection matrices in Q8_0; requires an n-gram table ([BF16; Q8_0 or IQ4_NL only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-all) | 36.67 | GGUF Q8_0 blocks | ✓ | MTP | Unsloth's Q8_0 GGUF byte for byte; requires an n-gram table ([BF16; Q8_0 or IQ4_NL only when disk space is short](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)) |
| [DMTP drafter](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dmtp-drafting) | 0.67 | BF16 | — | — | [BF16 overlay](https://huggingface.co/WaveCut/Qwen4-35B-A3B-DMTP-NInfer-all). Requires the four-stream target with MTP. |

## Looped Qwen4-35B-A3B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Loop adapter](https://huggingface.co/WaveCut/Looped-Qwen4-35B-A3B-Adapter-NInfer-all) | 0.05 | FP32, as published | — | — | An overlay: `--loop-adapter` attaches it to any Qwen4-35B-A3B artifact above |

The loop adapter (`ckpt_best`) runs three passes over layers 12-27; the base artifact keeps its
MTP block and Vision tower, and without `--loop-adapter` it runs as before
([Looped Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b)).

## Edge0

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Edge0-120B q3k](https://huggingface.co/WaveCut/Edge0-120B-q3k-NInfer-all) | 34.60 | Q3_K/IQ4_NL latent experts, Q4_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; every expert on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |
| [Edge0-145B q3k](https://huggingface.co/WaveCut/Edge0-145B-q3k-NInfer-all) | 47.43 | Q3_K/IQ4_NL latent experts, Q8_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; experts in host memory or on disk on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |
| [Edge0-120B NVFP4](https://huggingface.co/WaveCut/Edge0-120B-NVFP4-NInfer-all) | 39.58 | NVFP4 latent experts, Q4_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; every expert on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |
| [Edge0-145B NVFP4](https://huggingface.co/WaveCut/Edge0-145B-NVFP4-NInfer-all) | 54.41 | NVFP4 latent experts, Q8_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; experts in host memory or on disk on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all); [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all) only when disk space is short) |

## Gemma 4

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Gemma 4 31B it heretic i1-IQ4_XS](https://huggingface.co/WaveCut/gemma-4-31B-it-heretic-i1-IQ4_XS-DFlash-DSpark-NInfer-all) | 18.89 | GGUF IQ4_XS blocks | — | DFlash<br>DSpark | coder3101's heretic (decensored) tune in mradermacher's imatrix GGUF byte for byte; manateelazycat's DFlash drafter for the tune, Hikari07jp's DSpark drafter for the original 31B |
| [Gemma 4 26B-A4B it QAT](https://huggingface.co/WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-all) | 14.75 | GGUF Q4_0 blocks | ✓ | MTP | Google's QAT GGUF byte for byte; MTP is Google's QAT assistant |
| [Gemma 4 31B it QAT](https://huggingface.co/WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-all) | 17.77 | GGUF Q4_0 blocks | ✓ | MTP | Google's QAT GGUF byte for byte, the dense model; MTP is Google's QAT assistant for it |

## Mistral 5

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OpenUncensored-LoRA-NInfer-all) with an unedited Mistral 5 Nano base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all) | 57.79 | MXFP4 routed experts, BF16 in 12 bits and FP32, Q4_0 draft head | ✓ | MTP | [One GPU](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), optional host or disk experts, [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism), Tekken v15 |
| [NemoChonk Nano 95B-A7B Uncensored](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all) | 57.79 | as the Preview | ✓ | MTP | OpenUncensored's v2 weights: 72 BF16 matrices of 28 layers differ from the Preview, the rest byte for byte |
| [NemoChonk Flash 422B-A24B Uncensored](https://huggingface.co/WaveCut/NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-NInfer-all) | 236.01 | as the Nano Preview | ✓ | MTP | Work in progress: mrfakename's abliterated Flash Preview, [host experts on one GPU](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#flash-422b-a24b) |

## Flint

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Flint UD-Q4_K_XL](https://huggingface.co/WaveCut/Flint-UD-Q4_K_XL-NInfer-all) | 23.38 | GGUF blocks, Q8_0 to IQ3_S | — | — | Unsloth's UD-Q4_K_XL GGUF byte for byte; drafts by context lookup |

## DeepSeek-V4.1-Flash

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-OpenUncensored-LoRA-NInfer-all) with an unedited DeepSeek-V4.1-Flash 1214 base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [1214 GSQ-RCO IQ2_XXS](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all) | 137.34 | GGUF blocks, IQ1_M to IQ2_XS experts | ✓ | DSpark | Atomic Chat's GGUF of the 1214 release byte for byte; experts in host memory or on disk; vision tower (images); DSpark drafter (`--spec dspark`) or context lookup; requires the [1214 Engram table](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all) |
| [1214 Uncensored GSQ-RCO IQ2_XXS](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-NInfer-all) | 137.93 | GGUF blocks, IQ1_M to IQ2_XS experts; Q8_0 edited matrices | ✓ | DSpark | the 1214 GSQ-RCO IQ2_XXS build with [OpenUncensored's edit](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#uncensored) of 62 matrices; experts in host memory or on disk; vision tower (images); DSpark drafter (`--spec dspark`) or context lookup; requires the [1214 Engram table](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all) |
| [GSQ-RCO IQ1_M](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-all) | 117.18 | GGUF blocks, IQ1_S to IQ2_S experts | ✓ | DSpark | ISTA-DASLab's GGUF byte for byte; experts in host memory or on disk; vision tower (images); DSpark drafter (`--spec dspark`) or context lookup; requires the [Engram table](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all) |
| [GSQ-RCO Coder IQ2_XXS](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-all) | 71.85 | GGUF blocks, IQ1_M to IQ2_XS experts | ✓ | DSpark | ISTA-DASLab's expert-pruned coding build byte for byte, 192 of 384 experts per block; otherwise as the IQ1_M artifact; requires the [Engram table](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all) |

## Looped DeepSeek-V4.1-Flash

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Loop adapters](https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all) | 0.13 each | FP32, as published | — | — | Two overlays, checkpoints `r5a-000300` and `r5a-000250`: `--loop-adapter` attaches either to the IQ1_M or Coder IQ2_XXS artifact above |

Either checkpoint runs two passes over blocks 24-35, `r5a-000250` with LoopCD 0.3; the base
artifact keeps its drafter and vision tower, and without `--loop-adapter` it runs as before
([Looped DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41)).

## Inkling 2 Mini

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Inkling-2-Mini-OpenUncensored-LoRA-NInfer-all) with an unedited Inkling 2 Mini base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Inkling 2 Mini UD-IQ1_M](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ1_M-NInfer-all) | 8.87 | GGUF blocks, IQ1_S to IQ2_S [gate; up], Q2_0 down banks | ✓ | DSpark<br>DFlash2 | Unsloth's UD-IQ1_M GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Inkling-2-Mini-GSQ-RCO-IQ2_S-NInfer-all) | 9.75 | GGUF blocks, IQ1_S to IQ2_S [gate; up], Q2_0 and IQ4_NL down banks; BF16 token table and relative projections | ✓ | DSpark<br>DFlash2 | ISTA-DASLab's GSQ-RCO IQ2_S GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini UD-Q2_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q2_K_XL-NInfer-all) | 10.07 | GGUF blocks, IQ1_S to IQ2_S [gate; up], Q2_0 and NVFP4 down banks | ✓ | DSpark<br>DFlash2 | Unsloth's UD-Q2_K_XL GGUF byte for byte, its one MXFP4 bank as the same values in Q8_0; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Inkling-2-Mini-GSQ-RCO-IQ3_S-NInfer-all) | 12.03 | GGUF blocks, IQ1_S to IQ3_S [gate; up], IQ4_NL and Q2_0 down banks; BF16 token table and relative projections | ✓ | DSpark<br>DFlash2 | ISTA-DASLab's GSQ-RCO IQ3_S GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini APEX-I MiniPlus V2.1](https://huggingface.co/WaveCut/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-NInfer-all) | 13.48 | GGUF blocks, IQ3_XXS and IQ3_S experts | ✓ | DSpark<br>DFlash2 | IsValorum's APEX-I MiniPlus GGUF byte for byte with its Q8_0 vision tower; Unsloth's DSpark drafter; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini UD-Q3_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-all) | 14.09 | GGUF blocks, NVFP4 and IQ3 experts | ✓ | DSpark<br>DFlash2 | Unsloth's UD-Q3_K_XL GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini UD-IQ4_XS](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all) | 16.05 | GGUF blocks, NVFP4 experts in 20 of 24 layers | ✓ | DSpark<br>DFlash2 | Unsloth's UD-IQ4_XS GGUF byte for byte; Q8_0 vision tower (images); DSpark drafter, by default for one request at a time, incoai's DFlash2 drafter (`--spec dflash2`) or context lookup |
| [Tess-4.5-26B-A3B NVFP4](https://huggingface.co/WaveCut/Tess-4.5-26B-A3B-NVFP4-NInfer-all) | 17.69 | GGUF blocks, NVFP4 experts in 20 of 24 layers | ✓ | DSpark<br>DFlash2 | Migel Tissera's [agentic-coding fine-tune](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#tess-45) of Inkling 2 Mini, the author's NVFP4 GGUF byte for byte; Q8_0 vision tower; IQ4_NL DSpark drafter |
| [Tess-4.5-26B-A3B-Prime-heretic NVFP4](https://huggingface.co/WaveCut/Tess-4.5-26B-A3B-Prime-heretic-NVFP4-NInfer-all) | 17.69 | GGUF blocks, NVFP4 experts in 20 of 24 layers | ✓ | DSpark<br>DFlash2 | [Decensored](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#tess-45-prime-heretic) Tess 4.5 with nokeep's Prime LoRA merged; Q8_0 vision tower; IQ4_NL DSpark drafter |
| [Inkling 2 Mini UD-Q8_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q8_K_XL-NInfer-all) | 19.07 | BF16 attention, head and token table; MXFP8 experts in layers 20-23, NVFP4 in the other 20 | ✓ | DSpark<br>DFlash2 | Unsloth's UD-Q8_K_XL GGUF byte for byte except layers 20-23's BF16 experts, the same values in MXFP8; a card of 24 GB, or host experts; otherwise as UD-IQ4_XS |

Tencent's [DSpine drafter for Qwen3.8-27B](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all)
(2.27 GiB, Q8 layers and a BF16 code bridge) is an artifact of its own, which
`--spec dspine --draft-model` loads beside any Qwen3.8-27B artifact.

## Muse Glimmer 1.5

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all) | 17.98 | NVFP4, MXFP8 and BF16 vision tower | ✓ | DFlash2 | Meta's [NVFP4 checkpoint](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) as stored with its vision tower and Meta's DFlash2 drafter. Fits one 24 GB GPU and supports tensor parallelism |
| [Muse Glimmer 1.5 30B Uncensored NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all) | 17.98 | as the NVFP4 artifact | ✓ | DFlash2 | The same weights with OpenUncensored's [runtime ablation](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#uncensored) |
| [Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all) | 15.13 | mixed GGUF blocks, 3.00 bits a weight on average, BF16 token table, MXFP8, NVFP4 and BF16 vision tower | ✓ | DFlash2 | ISTA-DASLab's [IQ3_XXS GGUF](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs) with Meta's vision tower and DFlash2 drafter. 12.4 GiB of the GPU with the tower and drafter, and 2.5 GiB of host memory; 131,072 tokens with images fit a 16 GB card under Linux. |
| [Muse Glimmer 1.5 30B GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S-NInfer-all) | 14.37 | mixed GGUF blocks, 2.75 bits a weight on average, BF16 token table, MXFP8, NVFP4 and BF16 vision tower | ✓ | DFlash2 | ISTA-DASLab's [IQ2_S GGUF](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s) with Meta's vision tower and DFlash2 drafter. 8.5 GiB of text weights on the GPU and 2.5 GiB of host memory; 32,768 tokens with drafts fit a 12 GB card under Linux. |
| [Muse Glimmer 1.5 30B GSQ-RCO IQ2_XS](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-NInfer-all) | 13.61 | mixed GGUF blocks, 2.50 bits a weight on average, BF16 token table, MXFP8, NVFP4 and BF16 vision tower | ✓ | DFlash2 | ISTA-DASLab's [IQ2_XS GGUF](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s) with Meta's vision tower and DFlash2 drafter. 7.7 GiB of text weights on the GPU and 2.5 GiB of host memory; 65,536 tokens with drafts fit a 12 GB card under Linux. |

For a switchable edit, use the [OpenUncensored LoRA](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all) (7.79 MB)
with the base model or a compatible fine-tune. The [adapter guide](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer)
shows how to set a server default and override it for one request.

## Dexter-1

| Model | Size, GiB | Weights | Notes |
|---|---:|---|---|
| [Dexter-1 0.8B](https://huggingface.co/WaveCut/Dexter-1-0.8B-NInfer-all) | 1.08 / 1.61 | INT8 (recommended) / BF16 | Steelman Labs' mouse-control model behind the release's own client protocol ([Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html)) |

## N-gram tables

A model names the table it was converted with by digest; pass the table with `--ngram-table`. Its rows
are read from the file, so a larger table takes disk space, not GPU memory. **The smaller tables are not
recommended: use one only when disk space is short**
([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)).

Every Qwen3.8-Flash-Next and Edge0 model reads either of these two tables. The engine accepts any
table of the model's shape, in any row format
([another table of the same shape](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#another-table-of-the-same-shape)).
Perplexity: the first 40 KB of WikiText, INT8 KV, one A40.

| Table | Size, GiB | Rows | Hot-row profile | Named by | Perplexity: Flash-Next Q2_0 · Edge0-120B-q3k |
|---|---:|---|:-:|---|---|
| [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-all), recommended | 48.38 | FP8 E4M3 codes and an FP16 scale, 162 bytes a row: Edge0's `ple-fp8.gguf` codes byte for byte, its one scale in every row | ✓ | Edge0 builds | 2.531971 · 4.964565 |
| [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all), only when disk space is short | 26.92 | IQ4_NL blocks, 90 bytes a row: the GSQ-RCO and Unsloth releases' table byte for byte | ✓ | Flash-Next builds, Coder | 2.542153 · 5.017691 |

Qwen4-35B-A3B models read any of its three tables, 128 values a row; Flash-Next's and Edge0's
tables do not fit them. The [Qwen4 speed tests](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b) compare IQ4_NL in RAM with BF16 on disk.
Use BF16 for quality. [Load it into RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables) if you can spare 38.15 GiB.
Otherwise, let the OS cache pages from the BF16 file.
See [perplexity by domain](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality) for UD-IQ4_XS and GSQ-RCO IQ2_S with INT8 KV.

The perplexity column uses GSQ-RCO IQ3_S over the `perplexity-1m` corpus (1,044,551 tokens),
BF16 KV, one RTX 3090; the differences are within its ±0.05% uncertainty
([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)).

| Table | Size, GiB | Rows | Hot-row profile | Named by | Perplexity |
|---|---:|---|:-:|---|---:|
| [BF16](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all), recommended | 38.15 | BF16, 256 bytes a row: the release's rows bit for bit, from ISTA-DASLab's BF16 table | — | QUASAR IQ2_S, GSQ-RCO Q3_K and Q4_K_S, NVFP4, Uncensored DealignAI Q4_K_M | 5.044166 |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all), only when disk space is short | 20.27 | Q8_0 blocks, 136 bytes a row: the table shard of Unsloth's Q8_0 and UD-Q6_K to UD-Q8_K_XL and ISTA-DASLab's Q8_0 table byte for byte | — | Q8_0, GSQ-RCO IQ2_S, IQ3_XXS Uncensored and IQ3_S, NVFP4 Abliterated | 5.044284 |
| [IQ4_NL](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all), only when Q8_0 does not fit either, never with GSQ-RCO | 10.73 | IQ4_NL blocks, 72 bytes a row: the table shard of Unsloth's UD-IQ1_S to UD-Q4_K_XL byte for byte | — | UD-IQ1_S, UD-IQ4_XS, UD-Q4_K_M | 5.044783 |

DeepSeek-V4.1-Flash models read the Engram table, the release's IQ4_NL rows with a hot-row profile
(`--ngram-residency ram-hot`). IQ4_NL is the only row format the engine reads for them, so there is no
larger table to prefer.

| Table | Size, GiB | Rows | Hot-row profile | Named by |
|---|---:|---|:-:|---|
| [Engram](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all) | 103.32 | IQ4_NL blocks: the release's rows | ✓ | GSQ-RCO IQ1_M, Coder IQ2_XXS |
| [1214 Engram](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all) | 103.32 | IQ4_NL blocks: the 1214 release's rows | ✓ | 1214 GSQ-RCO IQ2_XXS, 1214 Uncensored GSQ-RCO IQ2_XXS |

See [Bonsai conversion](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#ternary-bonsai-2-and-25-27b) and
[GSQ-RCO conversion](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#a-mixed-precision-qwen38-27b-gguf) to build your own artifacts.

## Upstream weights

NInfer-all also loads the upstream artifacts below. Their Hugging Face cards list upstream's requirements and
measurements on one RTX 5090. The `groupwise-int` artifacts run on every supported card. The
`nvfp4` ones run on the FP4 tensor cores of a `120a` build and, on cards without them, through
W4A16 routes or, with `--nvfp4-w4a8-int`, the int8 tensor cores.

Use the key with the download script. For a manual download, open the model card and save the
`.ninfer` file to your models directory. Pass its path to `ninfer` or `ninfer-serve`.

| Model | Weights | Download | Launcher key |
|---|---|---|---|
| Qwen3.6-27B | `groupwise-int` | [neroued/Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) | `qwen36-27b` |
| Qwen3.6-27B | `nvfp4` | [neroued/Qwen3.6-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) | Manual download |
| Qwen3.8-27B | `groupwise-int` | [neroued/Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | `qwen38-27b` |
| Qwen3.8-27B | `nvfp4` | [neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | Manual download |
| Qwen3.6-35B-A3B | `groupwise-int` | [neroued/Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | `qwen36-35b-a3b` |
