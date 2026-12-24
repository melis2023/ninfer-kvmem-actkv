# NInfer-all

Run language models on your NVIDIA GPU, from Pascal to consumer Blackwell.
**NInfer-all** is a C++/CUDA inference engine with OpenAI, Anthropic and llama.cpp APIs.
Start with [8 GB of GPU memory](#supported-gpus) by keeping experts in RAM or on disk.
On Linux and Windows, you can split supported models across up to eight GPUs.

[Documentation](https://iamwavecut.github.io/ninfer-all/docs/) · [Quick start](#quick-start) · [Choose a model](https://iamwavecut.github.io/ninfer-all/docs/choose.html) · [HTTP API](https://iamwavecut.github.io/ninfer-all/docs/serving.html) · [Troubleshooting](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html)

**Qwen4-35B-A3B reached 921.6 tokens/s on one RTX 5090 and 672.7 on one RTX 4090.**\*
Both peaks came from writing Python tests after a 512-token prompt with GSQ-RCO IQ2_S weights,
INT8 KV and six DFlash2 drafts. The best [three-task medians](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks)
were **873.6** and **589.6 tokens/s**, respectively.

\* The RTX 4090 used IQ4_NL in RAM for this speed test. The RTX 5090 used BF16 on disk.
**Use the BF16 n-gram table for quality.** [Load it into system RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)
if you can spare 38.15 GiB. Otherwise, keep the default disk mode. See the [quality results](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).

<details>
<summary><b>Qwen4 and Qwen3.8 on RTX 4090 and 5090</b> — peak and median decode speed with drafting on</summary>

![Drafter on. Best medians and single-request peaks after 512 and 32,768 prompt tokens on RTX 4090 and 5090.](docs/assets/geforce-peaks.svg)

[Compare settings and tasks](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) · [Compare GPUs from Pascal to Blackwell](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts)

</details>

## What's New

- **2026-12-23** · [Muse Glimmer 1.5 30B for 12 GB cards](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s) in GSQ-RCO IQ2_XS and IQ2_S; [Muse Glimmer INT4](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4) reads prompts up to 1.5 times as fast, and up to 3 times with `--int4-w4a8`; [`--gguf-shared-scales`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#shared-activation-scales) for faster GGUF prompts; [NVFP4 conversion of BF16 Muse fine-tunes](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#bf16-checkpoints).
- **2026-12-22** · [Muse Glimmer 1.5 30B in 3 bits](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs): ISTA-DASLab's GSQ-RCO IQ3_XXS with image input on a 16 GB card under Linux. Faster [NVFP4 on Turing and Volta](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#engine-and-cli-rates-1), [Muse Glimmer on Turing](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries), [packed INT4 models](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4), [2- and 3-bit GGUF matrices](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products) and [paired INT8 verification](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#paired-int8-verification) on every card. [Loop adapters for DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41) with a [halting head](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#the-halting-head) and an optional [early exit](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#the-1214-adapters) or [loops inside the reasoning only](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#loops-inside-the-reasoning-only).
- **2026-12-21** · [OpenUncensored adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters) let each request scale the edit on Mistral 5 Nano, Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash 1214. [Linux weight uploads](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html#device-uploads-from-the-file-cache) reuse blocks in the file cache. [Muse Glimmer LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer) lets each request scale the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all). [Generation headers](https://iamwavecut.github.io/ninfer-all/docs/serving.html#active-lora-adapters) list active adapters and their scales. [Batched Muse Glimmer projections](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#batched-nvfp4-projections) reuse activations at 17 to 64 tokens on the RTX 3090, 4090 and 5090. [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#expert-workspace) saves 92 MiB of workspace at a 2,048-token prompt chunk. [Muse on the RTX 5090](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#batched-nvfp4-projections) uses smaller tiles for partially filled batches.
- **2026-12-20** · [Single-token projection order for Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#single-token-projection-order), [Optional Muse Glimmer proposal trees](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#proposal-trees), [Faster RAM reads for PLE and Engram](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#reads-from-ram), [Cumulative Muse Glimmer draft confidence](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#cumulative-confidence), [Expert prefetch after decode](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), [Fixed Muse Glimmer draft rounds](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fixed-draft-rounds), [Longer Muse Glimmer copies](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#longer-copies), [Muse Glimmer INT4 with DFlash2](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4), [AnyJev decisions, choice calibration and shared reasoning limits](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#anyjev-compatibility), [Mistral 5 LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-mistral-5), [up to 255 choices](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions) on more tokenizers and [AVX expert computation](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share). Faster [Muse Glimmer verification](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-projections), [paired INT8 attention](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#paired-int8-verification) on RTX 3090 and 5090 and [PTQ1_0 matrix products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#ptq1_0-matrix-products).
- **2026-12-19** · [Muse Glimmer 1.5 30B](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) in NVFP4 with image and video input and its [DFlash2 drafter](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting) (7 drafts for one request on a single Ampere or newer GPU), and its [Uncensored build](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#uncensored); faster NVFP4 on [Volta and Turing](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#measurements); host experts that do not all pin [stay in RAM](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit) instead of the artifact's files; Qwen3.8-27B, Qwen3.6-35B-A3B and DeepSeek-V4.1 [draft by default](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec) when they serve one request, Mistral 5 Nano with RAM experts [also for two](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation); faster image encoding for [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs) and [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#images); opt-in [fast prefill](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill) for Qwen3.5-core models, Mistral 5 Nano and Muse Glimmer on Ada; Muse Glimmer's [token table in RAM](https://iamwavecut.github.io/ninfer-all/docs/options.html#--embedding-residency); six more [KV formats](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#kv-cache) for Muse Glimmer, Flint and Inkling 2; faster [Mistral 5 Nano long prompts on Volta](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements); the sequences of Mistral 5 Nano, Flint, Gemma 4, DeepSeek-V4.1 and Inkling 2 [share their attention caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches) where whole contexts do not fit; [prompt log probabilities](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--prompt-logprobs) for `/v1/completions` with `echo`. Pipeline stages keep reading a lone prompt with free request slots. [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) supports two GPUs and streamed vision weights. [Flash-Next disk experts](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#long-prompts-with-disk-experts) can share prompt calls and replay decode graphs.
- **2026-12-18** · Mistral 5 Nano [12-bit matrices](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [tool calls](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [KV formats](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism) and [Uncensored v2](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#convert) in MXFP4. Qwen4-35B-A3B [Uncensored DealignAI Q4_K_M](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#uncensored-dealignai-q4_k_m); [Mistral 5 Flash Uncensored](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#flash-422b-a24b) as a work in progress.
- **2026-12-17** · [Mistral 5 Nano Preview](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html) in MXFP4, [Version 4 artifacts](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#write-and-repack-v4), [Swift Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#swift-qwen4-35b-a3b) in IQ3_XXS and IQ4_XS, [smaller Qwen4 index keys](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys), faster [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), faster [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read), faster [model switches](https://iamwavecut.github.io/ninfer-all/docs/performance.html#weight-loading), faster [tokenizer loading and encoding](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#tokenization) for Gemma 4 and Qwen, and faster [Dexter INT8](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#int8-on-the-rtx-3060) on the RTX 3060 when the screen or cursor changes.
- **2026-12-16** · [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/models.html#qwen4-35b-a3b) is available in NVIDIA’s NVFP4 and ISTA-DASLab’s GSQ-RCO Q3_K and Q4_K_S; the [KV cache](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) can take 2 bits a value.
- **2026-12-15** · [Chat setup](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) suggests models that fit your GPU.
- **2026-12-14** · [DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#deepseek-v41-flash-1214) is available with its own Engram table.
- [Full changelog](./CHANGELOG)

> [!IMPORTANT]
> ### Looking for long-term sponsors
> I pay for this project's GPU rentals out of my own pocket: several hundred dollars a month
> for prototyping, checks, tests, fixes, and everything else. I can't keep that up indefinitely.
> If you or your company can provide steady funding or compute,
> [get in touch](https://selit.ski/#contact) and we'll work out individual terms.

> [!NOTE]
> **Like NInfer-all? Help it grow.**
>
> Help keep local AI open, accessible, and independent of proprietary platforms.
>
> - ⭐ Star this repository on GitHub.
> - Recommend NInfer-all to friends and your local AI community.
> - Share your setup or benchmarks on X, Reddit, or Discord.
> - **Content creator?** Feature NInfer-all in your next video, article, or review.
> - Help cover GPU costs through [GitHub Sponsors](https://github.com/sponsors/iamwavecut), crypto, or GPU cloud credits ([contact me](https://selit.ski/#contact)).
>
> Every star, mention, and recommendation helps. Thank you!

## Quick start

Run **Ternary Bonsai 2.5 27B PQ2_0** on a 24 GB GPU with [Docker](https://iamwavecut.github.io/ninfer-all/docs/docker.html).
For a smaller card, [choose a model by GPU memory](#supported-gpus).
Use `cuda12.9` for Pascal or Volta.

```bash
image=ghcr.io/iamwavecut/ninfer-all:cuda13.4
docker run --rm -v "$PWD/models:/models" "$image" download bonsai2.5-27b-pq2_0
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" -v ninfer-cache:/cache "$image" run bonsai2.5-27b-pq2_0
```

When the server is ready, send a chat request from a second terminal.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai2.5-27b","messages":[{"role":"user","content":"Hello"}]}'
```

[Linux package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html) · [Windows package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html) · [Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html)

## Supported GPUs

NInfer-all runs on [NVIDIA GPUs](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) from Pascal to consumer Blackwell.
On an 8 GB GPU, [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#inkling-2-mini) and
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#cards-of-8-to-12-gb) can keep their experts in RAM or on disk.

<details>
<summary><b>Which CUDA build fits my GPU?</b> — Pascal to Blackwell</summary>

![CUDA 12.9 covers Pascal through Ada. CUDA 13.4 covers Turing through consumer Blackwell.](docs/assets/cuda-architectures.svg)

[Build targets and tested cards](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) · [Docker images](https://iamwavecut.github.io/ninfer-all/docs/docker.html)

The native release pipeline also assembles a portable Windows or Linux package with **both** CUDA
backends: `ninfer-<os>-x64-cuda12.9-13.4-<commit12>`. Its small command executables share one
runtime per CUDA family. The launcher selects CUDA 12 for Pascal and Volta, CUDA 13 for consumer Blackwell,
and prefers CUDA 13 on overlapping targets when the driver supports it. All selected `--devices`
must fit one backend. Use `--cuda-backend auto|12|13` to select it explicitly. No CUDA Toolkit
installation is needed. Keep `backends/` and `help/` beside the executables. Linux also needs the
recorded Debian system libraries. `--help` and `--version` do not load CUDA.

</details>

<details>
<summary><b>Which model fits my GPU?</b> — GPU, RAM and disk options</summary>

![GPU memory examples for dense and MoE models. All seven MoE models shown support experts in RAM or on disk. The 8 GB Qwen4 example is an estimate.](docs/assets/gpu-memory.svg)

For a smaller GPU, [keep routed experts in RAM or on disk](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts).
The GPU still needs space for the other weights, the context and working memory.
The [examples by card](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#what-fits-by-memory) show specific configurations.

- [Qwen4-35B-A3B IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen4-35b-a3b) has an estimated
  8 GB option for one chat with experts in RAM or on disk. The host can keep all the
  experts in 11.3 GiB of RAM.
- [Ternary Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#ternary-bonsai-25-27b) is dense. On a 16 GB V100,
  start with PTQ1_0 and a 32,768-token context.
- [DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#deepseek-v41-flash) has 123 GiB of routed experts.
  Use the disk recipe if you cannot spare that much RAM.

</details>

## Supported Models

NInfer-all supports the Qwen3.5 family, including Qwen3.6, Qwen3.8 and Ternary Bonsai,
as well as Flash-Next, Qwen4, Edge0, Gemma 4, Flint, [Mistral 5 Nano and Flash](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), DeepSeek-V4.1-Flash, Hy4-Flash,
Inkling 2 Mini and [Muse Glimmer 1.5](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html). It also serves [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) for mouse control.

[Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) · [Download catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html) · [Model guides](https://iamwavecut.github.io/ninfer-all/docs/#model-artifacts)

<details>
<summary><b>How much will I download?</b> — model files and required tables</summary>

![Download sizes in GiB for the selected models, their separate n-gram or Engram tables and the combined files.](docs/assets/model-downloads.svg)

The [download script](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) fetches the [n-gram table](https://iamwavecut.github.io/ninfer-all/docs/models.html#n-gram-tables)
with the model. The server reads table rows from disk by default.

</details>

## Highlights

Compare [eight GPUs on the same prompts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html). The tables separate time to first token from decode speed at 512 and 32,768 tokens.

<details>
<summary>Decode speed by GPU and prompt length</summary>

![Short and long prompt decode rates for Qwen4, Inkling 2, Qwen3.8 and Ternary Bonsai 2.5 with weights on the GPU and drafting off.](docs/assets/gpu-comparison.svg)

</details>

- For Ternary Bonsai 2.5, compare [PTQ1_0 at 512 and 32,768 tokens](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#ternary-bonsai-25-27b) or [larger windows and other KV formats](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-25-27b).
- [Expert storage](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts). Keep routed weights on the GPU, in system memory or on disk.
- [Multiple GPUs](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html). Split layers or divide work inside each layer.

## Features

Use the [CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html) for one request or [start a server](https://iamwavecut.github.io/ninfer-all/docs/serving.html) for applications.
The server supports [chat](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html), [Responses](https://iamwavecut.github.io/ninfer-all/docs/responses.html),
[Anthropic Messages](https://iamwavecut.github.io/ninfer-all/docs/messages.html), [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html) and [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html).

## Docker

[Choose a container tag](https://iamwavecut.github.io/ninfer-all/docs/docker.html) for your GPU. Use a persistent volume for models and the device profile.

## Building

Use the [Linux](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html) or [Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html) instructions for a source build.
See [contributing](https://iamwavecut.github.io/ninfer-all/CONTRIBUTING.html) to change the engine or documentation.

## License

NInfer-all continues [NInfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line and
carries the work of several forks; [CONTRIBUTORS.md](https://iamwavecut.github.io/ninfer-all/CONTRIBUTORS.html) credits each of them.

Apache-2.0, as upstream. The Bonsai artifacts' weights come from PrismML, ProCreations and Qwen,
all Apache-2.0; their cards list the notices. The Qwen3.8-Flash-Next artifacts carry the Qwen
Community License 1.0 of their model.
