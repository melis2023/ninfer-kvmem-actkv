# Supported GPUs

Check the GPU architecture before you select a package. Then [choose weights](https://iamwavecut.github.io/ninfer-all/docs/choose.html) for your memory budget.
Use the [GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html) for fixed workloads. See [card tests](#cards) for other configurations.

![CUDA 12.9 covers Pascal through Ada. CUDA 13.4 covers Turing through consumer Blackwell.](assets/cuda-architectures.svg)

See [calibration reports for the RTX 3090 and RTX 4060 Laptop GPU](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#gpu-calibration-under-load)
for clock and power readings under load.

## Architectures

A build targets one architecture (`CMAKE_CUDA_ARCHITECTURES`), or several for a layer pipeline across
cards of different architectures ([several architectures](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#cards-of-several-architectures-in-one-pipeline));
configure refuses any other target.
The Docker pipeline packages two multiarch images: `cuda12.9` contains `60;61;70;75;80;86;89`, and
`cuda13.4` contains `75;80;86;89;120a`. Each uses one shared backend for all included architectures,
including a pipeline across different GPU families. See [Docker](https://iamwavecut.github.io/ninfer-all/docs/docker.html) for tags
and verification status.

| Architecture | Compute capability | Build | CUDA | Docker tags | Status |
|---|---|---|---|---|---|
| Blackwell: GeForce RTX 50, RTX PRO Blackwell | 12.0 | `120a` | 13.1 or newer, not 13.2.0 or 13.2.1 | `cuda13.4` | measured; built-in device profiles |
| Ada Lovelace | 8.9 | `89`, or the `86` build | 12.8 or newer | both, native `89` | measured; built-in device profiles |
| Ampere | 8.6 | `86` (the default) | 12.8 or newer | both | measured (the reference card); built-in device profiles |
| Ampere, A100 class | 8.0 | `80` | 12.8 or newer | both | measured; built-in device profiles |
| Turing | 7.5 | `75` | 12.8 or newer | both | measured; built-in device profiles |
| Volta | 7.0 | `70` | 12.8 or 12.9 | `cuda12.9` | measured; built-in device profiles |
| Pascal | 6.0, 6.1 | `60`, `61` | 12.8 or 12.9 | `cuda12.9` | `sm_61` measured (built-in device profiles); `sm_60` compile-verified |
| Hopper; data-center Blackwell; GB10 | 9.0; 10.x; 12.1 | none | | | no build |
| Maxwell and older | 5.x and older | none | | | no build |

- **Device profiles.** A profile picks the kernel route of every operation and width. The binary
  carries a profile measured on every card the Profile column of the [card tables](#cards) marks; a
  built-in profile applies to the same GPU name, compute capability and SM count. Any other card of
  these architectures calibrates once at first start and stores the result
  ([device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)).
- **Architecture limits.** NVFP4 expert weights (the Qwen3.6-35B-A3B NVFP4 artifact) need a `120a`
  build. The Pascal, Turing and Volta builds replace the instructions their GPUs lack and shape kernels to
  their shared memory ([Pascal](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#pascal-sm_60-sm_61),
  [Turing](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#turing-sm_75),
  [Tesla V100](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#tesla-v100-sm_70)).
- **Ada's FP8 A8 route.** Every build that lists `89` includes the E4M3 tensor-core kernels.
  Ada uses A16 activations by default. Set `--ada-fp8` to use stored A8 permissions.
  An `86`-only build lacks the Ada instructions. Token widths below each shape's measured
  boundary still run the dequantizing A16 route, and the TMA A8 route stays `120a`-only.

## What fits by memory

These examples show what ran on particular cards. For MoE models, a smaller card can
[keep experts in RAM or on disk](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts).
Context figures give the largest `--max-context` at startup for one request in the
[measurements](https://iamwavecut.github.io/ninfer-all/docs/performance.html#largest-context).

| GPU memory | Runs | Measured on |
|---|---|---|
| 8 GB | Ternary Bonsai 2 27B (24,576 tokens with `rk4v4`, no MTP); Qwen3.8-Flash-Next and Inkling 2 Mini with their experts in host memory or on disk | RTX 3060 Ti; for Inkling 2 Mini the RTX 5060 and the RTX 3070 Ti ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-3070-ti-windows-11)) |
| 11 GB | Ternary Bonsai 2 27B (196,608 tokens with `rk4v4`; 139,264 with MTP) | RTX 2080 Ti |
| 12 GB | Ternary Bonsai 2 27B (266,240 tokens); Qwen3.8-27B GSQ-RCO IQ3_S (8,192 tokens, no MTP); [Muse Glimmer 1.5 30B](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s) IQ2_XS (65,536 tokens with drafts) and IQ2_S (32,768); Inkling 2 Mini and Qwen4-35B-A3B with experts in host memory | RTX 3060 and RTX 5070 for Inkling 2 Mini; for Qwen4, [RTX 3060 with UD-IQ4_XS](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-3060-qwen4-35b-a3b-under-windows) and [RTX 5070 with GSQ-RCO IQ3_S](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-qwen4-35b-a3b-with-host-experts); RTX 3060 for the other models |
| 16 GB | Ternary Bonsai 2.5 27B PQ2_0 with MTP and Vision (200,000 tokens with `rk8v4` in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-ti-ternary-bonsai-25)); Gemma 4 26B-A4B Q4_0 (61,440 tokens); Qwen3.8-27B IQ3_S (241,664 tokens; 122,880 with `rk4v4-e8` and 98,304 with MTP on a card that also drives a desktop); the official Qwen3.8-27B with `--embedding-q4 --lm-head-q4`; DeepSeek-V4.1-Flash with its experts in host memory or on disk ([16 GB](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#16-gb)); Inkling 2 Mini with its experts in host memory | Tesla V100-SXM2-16GB, RTX 5070 Ti ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-ti-windows-11)), RTX 5080 ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5080-wsl2)); for DeepSeek-V4.1-Flash an RTX 4090 and a Tesla V100-SXM2-32GB held to 16 GB free; for Inkling 2 Mini the RTX 5080, RTX 5060 Ti, RTX 4080 Super, RTX 4060 Ti and RTX A4000 |
| 24 GB | Ternary Bonsai 2.5 27B PTQ1_0 (1,032,192 tokens with `rk4v4`); Gemma 4 31B Q4_0 (101,376 tokens; 87,040 with MTP); the official Qwen3.8-27B (20 GiB) and its MXFP8 tune (17 GiB); Qwen3.6-35B-A3B `groupwise-int` (19.6 GiB of weights) on an RTX 3090, over two cards on the TITAN RTX; Flash-Next with every expert on the GPU over two cards; DeepSeek-V4.1-Flash (6.0 GiB of dense weights) with its 106.7 GiB of experts (61.5 GiB in the Coder build) in host memory or on disk | RTX 3090, RTX 4090, TITAN RTX |
| 32 GB | Qwen3.6-35B-A3B NVFP4 (Blackwell only) | RTX 5090 |
| 48 GB | Flash-Next Q2_0 with every expert on one card | L40S, RTX PRO 6000 |

On 12 GB, [Gemma 4 26B-A4B](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency) runs with experts in RAM or on disk.
Keeping all its weights on the GPU takes more than 12 GB. The dense Gemma 4 31B weights exceed
16 GB, and Qwen3.8-27B IQ3_S exceeds 11 GB.

## GeForce memory clocks

The Linux driver keeps a CUDA process on a GeForce card at its P2 memory clock unless an
application profile sets `0x166c5e` (CudaNoStablePerfLimit) to 0 for it. The Docker images install
that profile for NInfer's executables as `/etc/nvidia/nvidia-application-profiles-rc.d/50-ninfer`;
the driver reads it from the container's file system. For a native installation, copy
`nvidia-application-profile.json` (`scripts/` in the source tree, the top directory of a release
archive) to the same place, or for one user to `~/.nv/nvidia-application-profiles-rc.d/50-ninfer`.
The driver reads the file when a process starts; nothing else changes.

```bash
sudo install -D -m 644 nvidia-application-profile.json /etc/nvidia/nvidia-application-profiles-rc.d/50-ninfer
```

With driver 615.71.09 the profile moved an RTX 5090 (575 W) from 13,801 to 14,001 MHz (P0) and an
RTX 3090 (390 W) from 9,501 to 9,751 MHz. Decoding Qwen4-35B-A3B UD-Q4_K_M on the RTX 5090, one run
each with and without: 264.3 instead of 262.1 tok/s without drafts, 408.9 instead of 407.7 with
MTP, 545.7 instead of 538.8 with DFlash2 (+0.3% to +1.7% over six runs of a two-turn chat). On the
RTX 3090, UD-IQ1_S without drafts, 2,048 tokens, three alternating pairs: 185.5 instead of
184.1 tok/s on average, from -0.6% to +1.6% a pair. The written tokens do not change.

## Cards

Desktop, workstation and data-center cards with 8 GB or more; a laptop GPU is listed only when the
binary carries its device profile.
✅ ran the models listed: measured by the project, or reported by a user in a
[field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html) · ⬜ no result yet. **Profile:** ✓ the binary carries a
[device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) measured on this card (or on the variant named); an empty cell
means the card calibrates once at its first start.

### Blackwell (12.0, build `120a`)

| | GPU | Memory | Line | Profile | Models run |
|:-:|---|---:|---|---|---|
| ✅ | RTX 5090 | 32 GB | GeForce | ✓ | [Qwen drafting](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks), Bonsai 2 and 2.5, Qwen3.8-27B, IQ3_S, Flash-Next, 35B-A3B NVFP4, Flint, DeepSeek-V4.1-Flash (experts in host memory, on disk), Edge0 (three-layer slices; the 145B NVFP4 under Windows in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-d-and-rtx-5090-edge0-under-windows)), [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#inkling-2-on-rtx-3090-and-rtx-5090), [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#latency), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements) (experts in host memory with four 262K sequences in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5090-mistral-5-nano-with-host-experts)), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| ✅ | RTX 5090 D | 32 GB | GeForce | ✓ | [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html) in GSQ-RCO Q4_K_S, UD-IQ4_XS and NVIDIA's NVFP4 |
| ⬜ | RTX 5090 D V2 | 24 GB | GeForce | ✓ | |
| ✅ | RTX 5080 | 16 GB | GeForce | ✓ | [Four models on Linux](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), IQ3_S under WSL2 ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5080-wsl2)), Inkling 2 Mini (experts in host memory, also under WSL2 in that report) |
| ✅ | RTX 5070 Ti | 16 GB | GeForce | ✓ | IQ3_S, Swift 1.5 IQ3_S ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-ti-windows-11)), Bonsai 2.5 ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-ti-ternary-bonsai-25)) |
| ✅ | RTX 5070 | 12 GB | GeForce | ✓ | Inkling 2 Mini (experts in host memory; under Windows in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-and-rtx-5060-ti-windows)); Qwen4-35B-A3B GSQ-RCO IQ3_S (experts in host memory, [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-qwen4-35b-a3b-with-host-experts)) |
| ✅ | RTX 5060 Ti | 16 / 8 GB | GeForce | ✓ | Qwen3.8-27B NVFP4 with tensor parallelism over two and four cards ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5060-ti-two-and-four-cards)); Qwen4-35B-A3B UD-Q4_K_XL over two cards ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5060-ti-qwen4-35b-a3b-on-two-cards)); Inkling 2 Mini on the 16 GB card (experts in host memory; under Windows in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-and-rtx-5060-ti-windows)) |
| ✅ | RTX 5060 | 8 GB | GeForce | ✓ | Inkling 2 Mini (experts in host memory, on disk) |
| ⬜ | RTX 5050 | 8 GB | GeForce | | |
| ✅ | RTX PRO 6000 Blackwell Workstation Edition | 96 GB | Workstation | ✓ | Bonsai 2 and 2.5, Qwen3.8-27B, Flash-Next, DeepSeek-V4.1-Flash (experts in host memory, on disk; DSpark drafts), Inkling 2 Mini, [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements) ([paired CUDA graphs under WSL2](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#mistral-5-nano-on-rtx-pro-6000)), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| ⬜ | RTX PRO 6000 Blackwell Max-Q | 96 GB | Workstation | ✓ | |
| ✅ | RTX PRO 5000 Blackwell | 72 / 48 GB | Workstation | 48 GB | Qwen4-35B-A3B Q8_0 on the 48 GB card |
| ✅ | RTX PRO 4500 Blackwell | 32 GB | Workstation | ✓ | Inkling 2 Mini |
| ✅ | RTX PRO 4000 Blackwell | 24 GB | Workstation | ✓ | Qwen3.8-27B NVFP4 and a 27B with FP8 layers, on one card and with tensor parallelism over two |
| ⬜ | RTX PRO 4000 Blackwell SFF | 24 GB | Workstation | | |
| ⬜ | RTX PRO 2000 Blackwell | 16 GB | Workstation | | |
| ✅ | RTX PRO 6000 Blackwell Server Edition | 96 GB | Data center | ✓ | [Four models on Linux](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), Inkling 2 Mini, [Muse Glimmer IQ3_XXS](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs) |
| ✅ | RTX PRO 4500 Blackwell Server Edition | 32 GB | Data center | ✓ | Inkling 2 Mini |

### Ada Lovelace (8.9, the image's `86` build or `89`)

| | GPU | Memory | Line | Profile | Models run |
|:-:|---|---:|---|---|---|
| ✅ | RTX 4090 | 24 GB | GeForce | ✓ | [Qwen drafting](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks), Bonsai 2 and 2.5, Qwen3.8-27B, IQ3_S, Flash-Next, Flint (experts in host memory), DeepSeek-V4.1-Flash (experts in host memory, on disk) and its loop adapter, Inkling 2 Mini; Swift 1.5 IQ3_S ([field reports](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-qwen-code-with-dflash2)); Qwen3.8-27B UD-Q3_K_XL ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-llmprobe-hard-suite)); Inkling 2 Mini under WSL2 ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-wsl2)), [Qwen4 Heretic V2 on a modified card](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-qwen4-heretic-v2), [Qwen4-35B-A3B FP8 with `--ada-fp8` on a modified 48 GB card](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-48-gb-qwen4-35b-a3b-fp8-with-ada-fp8), [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#latency), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| ✅ | RTX 4090 D | 24 GB | GeForce | | Edge0-145B NVFP4 under Windows on a 48 GB board (experts in host memory; [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4090-d-and-rtx-5090-edge0-under-windows)) |
| ✅ | RTX 4080 Super | 16 GB | GeForce | ✓ | Inkling 2 Mini (experts in host memory); UD-Q3_K_XL with DSpark and DFlash2 ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4080-super-inkling-2-speculation)), [Muse Glimmer IQ3_XXS](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs) |
| ✅ | RTX 4080 | 16 GB | GeForce | ✓ | IQ3_S ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4080-and-rtx-4090-windows-11)) |
| ⬜ | RTX 4070 Ti Super | 16 GB | GeForce | ✓ | |
| ⬜ | RTX 4070 Ti | 12 GB | GeForce | ✓ | |
| ⬜ | RTX 4070 Super | 12 GB | GeForce | ✓ | |
| ⬜ | RTX 4070 | 12 GB | GeForce | ✓ | |
| ✅ | RTX 4060 Ti | 16 / 8 GB | GeForce | ✓ | Inkling 2 Mini on the 16 GB card (experts in host memory) |
| ⬜ | RTX 4060 | 8 GB | GeForce | ✓ | Gemma 4 26B with a GTX 1080 Ti in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4060-and-gtx-1080-ti-gemma-4) |
| ⬜ | RTX 4080 Laptop GPU | 12 GB | GeForce laptop | ✓ | |
| ✅ | RTX 6000 Ada | 48 GB | Workstation | ✓ | Inkling 2 Mini |
| ⬜ | RTX 5880 Ada | 48 GB | Workstation | ✓ | |
| ✅ | RTX 5000 Ada | 32 GB | Workstation | ✓ | [Agnes-3.1-Pro](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#agnes-31-pro) (experts in host memory) |
| ⬜ | RTX 4500 Ada | 24 GB | Workstation | ✓ | |
| ✅ | RTX 4000 Ada | 20 GB | Workstation | ✓ | Inkling 2 Mini |
| ⬜ | RTX 4000 SFF Ada | 20 GB | Workstation | | |
| ⬜ | RTX 2000 Ada | 16 GB | Workstation | | |
| ✅ | L40S | 48 GB | Data center | ✓ | Flash-Next, Inkling 2 Mini |
| ⬜ | L40 | 48 GB | Data center | ✓ | |
| ⬜ | L20 | 48 GB | Data center | | |
| ⬜ | L4 | 24 GB | Data center | ✓ | |

The [FP8 A8 measurements](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-4090-fp8-a8-2026-11.html) use a modified
48 GB RTX 4090. They do not establish throughput on a standard 24 GB card.

### Ampere (8.6, build `86`)

| | GPU | Memory | Line | Profile | Models run |
|:-:|---|---:|---|---|---|
| ✅ | RTX 3090 Ti | 24 GB | GeForce | ✓ | [Four models on Linux](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), Flash-Next over two cards |
| ✅ | RTX 3090 | 24 GB | GeForce | ✓ | [Four models](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts), Bonsai 2 and 2.5, Qwen3.8-27B, IQ3_S, 35B-A3B, Flash-Next, Gemma 4, Flint, DeepSeek-V4.1-Flash (experts in host memory, on disk; the reference card), [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#inkling-2-on-rtx-3090-and-rtx-5090) (experts on the GPU, in host memory, on disk), [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#latency), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| ⬜ | RTX 3080 Ti | 12 GB | GeForce | ✓ | |
| ⬜ | RTX 3080 | 12 / 10 GB | GeForce | 10 GB (68 SMs) | |
| ✅ | RTX 3070 Ti | 8 GB | GeForce | ✓ | Inkling 2 Mini under Windows 11 (experts in host memory; [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-3070-ti-windows-11)) |
| ⬜ | RTX 3070 | 8 GB | GeForce | ✓ | |
| ✅ | RTX 3060 Ti | 8 GB | GeForce | ✓ | Bonsai 2, Flash-Next (experts in host memory, on disk) |
| ✅ | RTX 3060 | 12 GB | GeForce | ✓ | Bonsai 2, IQ3_S, [Muse Glimmer IQ2_XS and IQ2_S](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s), Flash-Next (experts in host memory, on disk), Inkling 2 Mini (experts in host memory; under WSL2 in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-3060-wsl2)), Qwen4-35B-A3B (experts in host memory under Windows [alone](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-3060-qwen4-35b-a3b-under-windows) and [with an RTX A2000](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-3060-and-rtx-a2000-with-prefix-reuse)) |
| ⬜ | RTX 3060 | 8 GB | GeForce | the 12 GB card's (28 SMs) | |
| ⬜ | RTX 3050 | 8 GB | GeForce | ✓ | |
| ✅ | RTX A6000 | 48 GB | Workstation | ✓ | Flash-Next (experts on the GPU, in host memory, on disk), Inkling 2 Mini, [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#checks-on-the-release) |
| ⬜ | RTX A5500 | 24 GB | Workstation | | |
| ✅ | RTX A5000 | 24 GB | Workstation | ✓ | Inkling 2 Mini |
| ✅ | RTX A4500 | 20 GB | Workstation | ✓ | Inkling 2 Mini |
| ✅ | RTX A4000 | 16 GB | Workstation | ✓ | Qwen3.8-27B NVFP4 and groupwise, with tensor parallelism over two and four cards; Inkling 2 Mini (experts in host memory) |
| ⬜ | RTX A2000 | 12 GB | Workstation | ✓ | |
| ⬜ | RTX A1000 | 8 GB | Workstation | | |
| ✅ | A40 | 48 GB | Data center | ✓ | Flint; Edge0-145B and Edge0-120B (experts on the GPU, in host memory, on disk; two tensor-parallel ranks on one card); Inkling 2 Mini; Qwen3.8-Flash-Next UD-IQ2_XS with its loop adapter (experts in host memory, on disk, on the GPU over two cards) |
| ⬜ | A10 | 24 GB | Data center | ✓ | |
| ⬜ | A10G | 24 GB | Data center | | |
| ⬜ | A16 | 16 GB per GPU | Data center | | |
| ⬜ | A2 | 16 GB | Data center | | |

### Ampere, A100 class (8.0, build `80`)

| | GPU | Memory | Line | Profile | Models run |
|:-:|---|---:|---|---|---|
| ✅ | A100 (PCIe, SXM4) | 80 / 40 GB | Data center | ✓ | Bonsai 2.5, Inkling 2 Mini, Mistral 5 Nano, [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) (PCIe) |
| ⬜ | A800 | 80 / 40 GB | Data center | | |
| ⬜ | A30 | 24 GB | Data center | | |
| ⬜ | CMP 170HX | 8 GB | CMP | ✓ | |

### Turing (7.5, build `75`)

| | GPU | Memory | Line | Profile | Models run |
|:-:|---|---:|---|---|---|
| ✅ | TITAN RTX | 24 GB | GeForce | ✓ | Bonsai 2, Qwen3.8-27B, IQ3_S, MXFP8, Gemma 4, Flash-Next; 35B-A3B over two cards |
| ✅ | RTX 2080 Ti | 11 GB | GeForce | ✓ | Bonsai 2, Edge0 (three-layer slices) |
| ⬜ | RTX 2080 Super | 8 GB | GeForce | | |
| ⬜ | RTX 2080 | 8 GB | GeForce | | |
| ⬜ | RTX 2070 Super | 8 GB | GeForce | ✓ | |
| ⬜ | RTX 2070 | 8 GB | GeForce | ✓ | |
| ⬜ | RTX 2060 | 12 GB | GeForce | ✓ | |
| ⬜ | RTX 2060 Super | 8 GB | GeForce | ✓ | |
| ✅ | Quadro RTX 8000 | 48 GB | Workstation | ✓ | Bonsai 2, Gemma 4, Flash-Next |
| ✅ | Quadro RTX 6000 | 24 GB | Workstation | ✓ | Bonsai 2.5, Inkling 2 Mini, Qwen4-35B-A3B ([speed](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-a-tesla-v100)), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| ⬜ | Quadro RTX 5000 | 16 GB | Workstation | | |
| ⬜ | Quadro RTX 4000 | 8 GB | Workstation | ✓ | |
| ⬜ | T1000 | 8 GB | Workstation | | no tensor cores; whether the `75` build runs on it is unknown |
| ⬜ | Tesla T4 | 16 GB | Data center | ✓ | no model; the grouped BF16 GEMV of #602 ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#tesla-t4-grouped-bf16-gemv)) |
| ✅ | Tesla T10 | 16 GB | Data center | | Inkling 2 Mini over two cards without peer access ([field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#tesla-t10-two-cards)) |

### Volta (7.0, build `70` with CUDA 12.8 or 12.9)

| | GPU | Memory | Line | Profile | Models run |
|:-:|---|---:|---|---|---|
| ⬜ | TITAN V CEO Edition | 32 GB | GeForce | | |
| ⬜ | TITAN V | 12 GB | GeForce | | |
| ⬜ | Quadro GV100 | 32 GB | Workstation | | |
| ✅ | Tesla V100-SXM2 | 16 GB | Data center | ✓ | Bonsai 2, IQ3_S, Qwen3.8-27B (Q4 embedding and head), Flash-Next (experts in host memory, on disk), Gemma 4 |
| ✅ | Tesla V100-SXM2 | 32 GB | Data center | ✓ | [Four models at 300 W](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), DeepSeek-V4.1-Flash (experts in host memory, on disk; 16 GB of the card), Edge0 (three-layer slices), Inkling 2 Mini, Qwen4-35B-A3B ([250 W test](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-a-tesla-v100)), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| ⬜ | Tesla V100 PCIe | 32 GB | Data center | ✓ | |
| ✅ | Tesla V100-FHHL | 16 GB | Data center | ✓ | Bonsai 2.5 |
| ✅ | Tesla V100 PCIe | 16 GB | Data center | ✓ | [Muse Glimmer IQ3_XXS](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs) |
| ⬜ | Tesla V100S PCIe | 32 GB | Data center | | |

### Pascal (6.0 / 6.1, build `60` or `61` with CUDA 12.8 or 12.9)

| | GPU | Memory | Line | Profile | Models run |
|:-:|---|---:|---|---|---|
| ✅ | GTX 1080 Ti | 11 GB | GeForce | ✓ | Ternary Bonsai 2 27B (`rk4v4` and `int8`, with and without MTP). Gemma 4 26B with an RTX 4060 in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-4060-and-gtx-1080-ti-gemma-4) |
| ⬜ | GTX 1080 | 8 GB | GeForce | | |
| ⬜ | GTX 1070 Ti | 8 GB | GeForce | | |
| ✅ | GTX 1070 | 8 GB | GeForce | ✓ | [Qwen3.5 4B](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#qwen35-9b-4b-2b-and-08b) UD-Q4_K_XL |
| ✅ | P102-100 | 5 or 10 GB | Mining | | Qwen4-35B-A3B GSQ-RCO IQ3_XXS Uncensored on Linux in a [field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#p102-100-qwen4-35b-a3b) |
| ⬜ | TITAN Xp / TITAN X (Pascal) | 12 GB | GeForce | | |
| ⬜ | Quadro P6000 | 24 GB | Workstation | | |
| ⬜ | Quadro P5000 | 16 GB | Workstation | | |
| ⬜ | Quadro P4000 | 8 GB | Workstation | | |
| ✅ | Tesla P40 | 24 GB | Data center | ✓ | [Four models on Linux](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), Ternary Bonsai 2 27B (single GPU, 2x pipeline stages, 2x tensor parallel and position-split attention without P2P), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries) |
| ⬜ | Tesla P100 (`sm_60`) | 16 / 12 GB | Data center | | compile-verified only (no CUDA 12.8+ `sm_60` test host) |

The RTX 3060 also ran the Windows test suite for a contributor
([Windows build](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html)).
