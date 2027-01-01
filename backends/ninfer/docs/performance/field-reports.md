# Field reports

Measurements that users took on their own machines and sent as GitHub issues or in a model's
Hugging Face discussions, or published in a repository of their own. Each report keeps its reporter's setup, method and caveats. The methods differ from the
[project's methods](https://iamwavecut.github.io/ninfer-all/docs/performance.html), so these numbers are not read against the project's tables
or against each other as a benchmark. [Send a report](#send-a-report) to add a card or a workload.

| Card | OS | Model | Workload | Report |
|---|---|---|---|---|
| RTX 3090 and RTX 4060 Laptop GPU | see report | full calibration | clock and power readings during failed runs | [GPU calibration](#gpu-calibration-under-load) |
| RTX 5070 Ti, 16 GB | Windows 11 | Qwen3.8-27B GSQ-RCO IQ3_S, Swift 1.5 IQ3_S | single requests to 104K tokens, against llama.cpp | [RTX 5070 Ti](#rtx-5070-ti-windows-11) |
| RTX 5070 Ti, 16 GB | Windows | Ternary Bonsai 2.5 27B PQ2_0 | a 9,329-token prompt and a 9,962-token answer with MTP 3 in a 200,000-token window | [RTX 5070 Ti: Bonsai 2.5](#rtx-5070-ti-ternary-bonsai-25) |
| RTX 5070 Ti and RTX 5060 Ti, 16 GB each | Windows 11 | Mistral 5 Nano MXFP4 | Server startup and generation with host experts and tensor parallelism | [Mistral 5 Nano](#mistral-5-nano-on-an-rtx-5070-ti-and-an-rtx-5060-ti) |
| RTX 5070 Ti, 16 GB and RTX 3060, 12 GB | Windows | Qwen4-35B-A3B GSQ-RCO Q3_K | a 10,709-token prompt with the layers split 25 and 15, drafts off | [RTX 5070 Ti and RTX 3060](#qwen4-on-an-rtx-5070-ti-and-an-rtx-3060) |
| RTX 5080, 16 GB | Windows 11, WSL2 | Qwen3.8-27B GSQ-RCO IQ3_S | single requests to 160K tokens, largest windows | [RTX 5080](#rtx-5080-wsl2) |
| RTX 4090, 24 GB | Windows | Qwen4 Heretic V2 | draft heads in three coding tasks and two power limits | [RTX 4090 Qwen4](#rtx-4090-qwen4-heretic-v2) |
| RTX 4090, 48 GB (modified) | Windows 11 | Qwen4-35B-A3B FP8 | `--ada-fp8` against exact A16 with experts on disk, ~116K-token prompts; disk, host and device experts | [RTX 4090: Qwen4 FP8](#rtx-4090-48-gb-qwen4-35b-a3b-fp8-with-ada-fp8) |
| RTX 4090, 24 GB | Windows | Qwen3.8-27B GSQ-RCO IQ3_S, Swift 1.5 IQ3_S | Qwen Code sessions with DFlash2 5 and 7 | [RTX 4090: DFlash2](#rtx-4090-qwen-code-with-dflash2) |
| RTX 4090, 24 GB | Windows | Swift Qwen3.8 GSQ-RCO IQ3_S | agent traffic with MTP 3, four lanes and the hybrid prefix cache | [RTX 4090: MTP 3](#rtx-4090-agent-traffic-with-mtp-3-and-the-hybrid-prefix-cache) |
| RTX 4080 and RTX 4090 | Windows 11 | Qwen3.8-27B GSQ-RCO IQ3_S | Hermes Desktop | [RTX 4080 and 4090](#rtx-4080-and-rtx-4090-windows-11) |
| RTX 4090, 24 GB | not given | Qwen3.8-27B UD-Q3_K_XL, GSQ-RCO IQ3_S | llmprobe's hard suite, 50 questions | [RTX 4090: llmprobe](#rtx-4090-llmprobe-hard-suite) |
| RTX 5060 Ti, 16 GB, two and four | Linux | Qwen3.8-27B NVFP4 | `--tensor-parallel` prompts to 28.8K tokens, KV capacity | [RTX 5060 Ti](#rtx-5060-ti-two-and-four-cards) |
| RTX 5060 Ti, 16 GB, two | Linux | Qwen4-35B-A3B UD-Q4_K_XL | `--tensor-parallel` without peer access, DFlash2: decode over restarts and releases | [RTX 5060 Ti: Qwen4-35B-A3B](#rtx-5060-ti-qwen4-35b-a3b-on-two-cards) |
| RTX 5060 Ti, 16 GB, two | Linux | Muse Glimmer 1.5 30B NVFP4 | `--tensor-parallel` without peer access: the default DFlash2 drafts for one, two and four clients, a restart with `--prefix-cache-file` | [RTX 5060 Ti: Muse Glimmer](#rtx-5060-ti-muse-glimmer-on-two-cards) |
| Tesla T10, 16 GB, two | Linux | Inkling 2 Mini UD-IQ4_XS | `--tensor-parallel` without peer access, retrieval prompts to 261,760 tokens, against llama.cpp | [Tesla T10](#tesla-t10-two-cards) |
| RTX 3070 Ti, 8 GB | Windows 11 | Inkling 2 Mini UD-IQ4_XS | experts in host memory, the largest context with `rk4v4`, a 168K-token retrieval prompt | [RTX 3070 Ti](#rtx-3070-ti-windows-11) |
| RTX 3060, 12 GB | Windows 11, WSL2 | Inkling 2 Mini GSQ-RCO IQ2_S | a 3,038-token prompt with experts in host memory, two releases | [RTX 3060](#rtx-3060-wsl2) |
| RTX 5070, 12 GB; RTX 5060 Ti, 16 GB | Windows | Inkling 2 Mini UD-IQ4_XS, UD-Q4_K_XL | experts in host memory: CUDA Graphs, eager rates over two releases, the window | [RTX 5070 and RTX 5060 Ti](#rtx-5070-and-rtx-5060-ti-windows) |
| RTX 4090, 24 GB | Windows 11, WSL2 | Inkling 2 Mini GSQ-RCO IQ3_S | an 8,192-token prompt with experts on the GPU, across restarts | [RTX 4090: WSL2](#rtx-4090-wsl2) |
| RTX 4080 SUPER, 16 GB | Linux | Inkling 2 Mini UD-Q3_K_XL | no speculation, DSpark and DFlash2 with 512- and 4,096-token prompts | [RTX 4080 SUPER](#rtx-4080-super-inkling-2-speculation) |
| RTX 4090 D, 48 GB; RTX 5090, 32 GB | Windows | Edge0-145B NVFP4 | experts in host memory with and without CUDA Graphs, two expert-cache sizes | [RTX 4090 D and RTX 5090](#rtx-4090-d-and-rtx-5090-edge0-under-windows) |
| Tesla T4, 16 GB | not given | none (synthetic BF16 inputs) | the grouped BF16 GEMV of #602 before and after: 576 cases against an FP64 dot, kernel times | [Tesla T4](#tesla-t4-grouped-bf16-gemv) |
| RTX 3060, 12 GB | Windows 11 | Qwen4-35B-A3B UD-Q4_K_M, UD-IQ4_XS | host experts, CUDA Graphs and a second card with prefix reuse | [RTX 3060: Qwen4-35B-A3B](#rtx-3060-qwen4-35b-a3b-under-windows) |
| RTX 5070, 12 GB | Linux | Qwen4-35B-A3B GSQ-RCO IQ3_S | experts in host memory without drafts, with DFlash2 and with MTP, two releases | [RTX 5070: Qwen4-35B-A3B](#rtx-5070-qwen4-35b-a3b-with-host-experts) |
| RTX 4060, 8 GB and GTX 1080 Ti, 11 GB | Linux | Gemma 4 26B-A4B-it UD-IQ4_XS | 64K INT8 KV, with expert compute on both GPUs in the reporter's build | [RTX 4060 and GTX 1080 Ti](#rtx-4060-and-gtx-1080-ti-gemma-4) |
| Tesla V100-SXM2, 16 GB | Windows 11, WDDM | Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS | one 169-token request with and without DFlash2, F16 KV, a 16,384-token window | [Tesla V100: Muse Glimmer](#tesla-v100-muse-glimmer-under-windows) |
| RTX 3090, 24 GB, two; RTX 3060, 12 GB, one and two | Linux | Qwen4-35B-A3B, Mistral 5 Nano, Edge0-120B, Muse Glimmer, DeepSeek-V4.1-Flash, Hy4.1-flash | prompts to 48K tokens with experts in host memory or on two cards, against Strata and llama.cpp | [Two home servers](#two-home-servers-with-rtx-3090-and-rtx-3060) |
| RTX 3090 and RTX 5090 | not given | Inkling 2 Mini UD-IQ4_XS | admission and shared KV at 131,072 tokens | [Inkling 2](#inkling-2-on-rtx-3090-and-rtx-5090) |
| RTX 2080 Ti, 22 GB (modified) | not given | Mistral 5 Nano Preview MXFP4 | experts in host memory, MTP 2: a projection patch and a shortened draft head | [RTX 2080 Ti: Mistral 5 Nano](#rtx-2080-ti-mistral-5-nano) |
| RTX 5090, 32 GB | Linux | Mistral 5 Nano Preview MXFP4 | experts in host memory, four 262,144-token sequences: prompts to 128K with and without MTP 2, concurrent sessions, a coding eval | [RTX 5090: Mistral 5 Nano](#rtx-5090-mistral-5-nano-with-host-experts) |
| RTX PRO 6000 Blackwell Workstation Edition, 96 GB | Windows 11, WSL2 | Mistral 5 Nano Uncensored MXFP4 | per-slot and paired CUDA graphs, two concurrent requests and a million-token prompt | [Mistral 5 Nano on RTX PRO 6000](#mistral-5-nano-on-rtx-pro-6000) |
| RTX 3090, 24 GB | not given | DeepSeek-V4.1-Flash 1214 Q2_K-Fast | host experts and DSpark: no loop adapter, 0xMagnus's, early exit, Jason Titus's | [RTX 3090: DeepSeek-V4.1 loop adapters](#rtx-3090-deepseek-v41-loop-adapters) |
| GTX 1080, 8 GB | Linux | Neutrino-2 | code, tool calls and an image at 130 W with DSpark | [GTX 1080](#neutrino-2-on-a-gtx-1080) |
| P102-100 | Ubuntu 24.04 | Qwen4-35B-A3B GSQ-RCO IQ3_XXS Uncensored | decode on a Xeon E5-2680 v2 host | [P102-100](#p102-100-qwen4-35b-a3b) |
| RTX 3090, 24 GB, two | not given | Mistral 5 Flash 422B-A24B | IQ3_XXS with host experts and MXFP4 with disk experts | [Two RTX 3090 cards](#mistral-5-flash-on-two-rtx-3090-cards) |
| RTX 4090, 24 GB | Windows 11 | Mistral 5 Nano OrbitQuant STQ 3-bit | 1,598 messages with and without images, a 32-item suite and retrieval at 480K | [RTX 4090 with DDR4](#mistral-5-nano-on-an-rtx-4090-with-ddr4) |

## GPU calibration under load

The [RTX 3090 report](https://github.com/iamwavecut/ninfer-all/issues/1712#issuecomment-8222745913)
used build `a477908ed` with a fixed 280 W limit. Three runs measured 390 keys each.
The final check rejected all three after 302 to 311 seconds.
The user observed 270 to 705 MHz before the runs and about 1725 MHz under load.
The log did not identify which rate or power reading triggered the rejection.
With the GPU warmup, the same author's RTX 3090 at 280 W
[completed two runs](https://github.com/iamwavecut/ninfer-all/pull/1803), one cold and one warm. Each stored 88 keys.
The largest drift was 2.86% and 2.33%.

The [RTX 4060 Laptop GPU report](https://github.com/iamwavecut/ninfer-all/issues/1712#issuecomment-8249678213)
used build `03e243946` on AC power. Three server starts with `--device-profile calibrate` failed in 17.8 to 17.9 seconds.
The SM clock reached 2655 MHz within two seconds. The effective limit rose from 115 W to 138.3 W.
That change alone exceeded the previous 12% tolerance.
See [GPU warmup and stability](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#gpu-warmup-and-stability) for the current checks.

## RTX 5070 Ti, Windows 11

Reported by @NickWalters in
[iamwavecut/ninfer-all#111](https://github.com/iamwavecut/ninfer-all/issues/111), 20 October 2026.

- RTX 5070 Ti 16 GB at its default 300 W limit, driver 610.47. The card also drives one 3440x1440
  desktop, which held about 1.3 GB of its memory at idle.
- Windows 11 Pro (build 26200), Ryzen 7 9800X3D, 32 GB of RAM.
- `master` at `c04ea31`, a `120a` build with CUDA 13.4 and Visual Studio 2026 Build Tools from
  `scripts\build-native.bat`.
- ISTA-DASLab `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, converted with
  `--recipe qwen3_8_27b_gguf --components text,mtp`.

The MTP rows:

```powershell
ninfer-serve.exe qwen3_8_27b_gsq_rco_iq3_s.noprop.ninfer `
  --model-id qwen3.8-27b --max-concurrency 1 `
  --gdn-state-fp16 --kv-dtype rk4v4-e8 --host-cache-mib 0 `
  --max-context 98304 --kv-capacity auto --kv-headroom-mib 192 `
  --spec mtp --draft-tokens 3
```

The rows without a drafter replace the last two lines with
`--max-context 122880 --kv-capacity 122880 --spec none`. llama.cpp is the b10930 CUDA 13.3 release
build with the same GGUF, `-np 1`, a 120K window, a `q4_0` KV cache and no MTP.

One request at a time, 512 output tokens, temperature 0. The prompt is source code from this
repository followed by "Summarize what this code does in detail." Prompt rate is prompt tokens over
the time to the first token; decode excludes the first token. Each cell is one run, prompt / decode
in tok/s:

| Prompt tokens | NInfer, MTP 3, 96K window | NInfer, no drafter, 120K window | llama.cpp, no MTP, 120K window |
|---:|---:|---:|---:|
| 1.2K | 1,908 / 133.1 | 1,977 / 57.7 | 1,288 / 51.3 |
| 16.8K | 2,037 / 113.9 | 2,058 / 56.4 | 1,581 / 46.1 |
| 33.4K | 1,924 / 112.6 | 1,945 / 55.2 | 1,387 / 42.2 |
| 56.1K | 1,798 / 110.7 | 1,805 / 53.3 | 1,172 / 38.2 |
| 86.0K | 1,650 / 102.8 | | |
| 104.2K | | 1,584 / 50.7 | 899 / 31.0 |

**Memory.** Peak use in `nvidia-smi`, desktop included, was 15,600 MiB with MTP and 15,443 to
15,463 MiB without. With `rk4v4-e8` the largest windows that started were 98,304 tokens with MTP 3
and 122,880 without a drafter.

**Swift 1.5.** UkisAI's `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` is a Qwen3.8-27B fine-tune
whose config, tokenizer and chat template are byte-identical to Qwen's. It converts with the same
recipe and the Qwen base folder as `--model` (846 objects, 39 s on the CPU) and serves with the same
flags. In the reporter's eval of 10 API tasks and 2 agent tasks, 3 runs each, both models passed 34
of 36. Swift used 17% fewer tokens, and on the API tasks it averaged 125 output tok/s against 114
for the stock model (completion tokens over wall time).

**Conversion without CUDA.** A PyTorch without CUDA converts with `--device cpu`; the converter's
error message names the option.

## Mistral 5 Nano on an RTX 5070 Ti and an RTX 5060 Ti

kiennl [confirmed](https://github.com/iamwavecut/ninfer-all/issues/968#issuecomment-7957772064)
that NInfer-all `2026-12-22.6` started on both GPUs and answered prompts with
[NemoChonk Nano 95B A7B Preview MXFP4](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all).
The server selected the expert cache size and the amount of host memory to pin automatically.

The [Windows 11 machine](https://github.com/iamwavecut/ninfer-all/issues/968) had a Ryzen 9 9950X
and 128 GB of RAM. Both cards had 16 GB of VRAM and ran under WDDM. They had no peer access,
so transfers between them went through host memory.

[Run A](https://github.com/iamwavecut/ninfer-all/issues/968#issuecomment-7943292462) used these memory and device settings with the default Vision placement.

```bat
ninfer-serve.exe NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer ^
  --devices 0,1 --tensor-parallel --expert-residency host ^
  --embedding-residency host --max-context 262144 --max-concurrency 1 ^
  --vision --host-cache-mib 4096
```

The configured context limit was 262,144 tokens. The report gives no prompt length for this run.

## Qwen4 on an RTX 5070 Ti and an RTX 3060

[Mecki77](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q3_K-NInfer-all/discussions/1)
ran Qwen4-35B-A3B GSQ-RCO Q3_K on Windows with NInfer-all
[2026-12-26.9](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-26.9).
The configuration assigned 25 layers to the RTX 5070 Ti (16 GB) and 15 to the RTX 3060 (12 GB).
It set a 500,000-token window, INT8 KV, 2,048-token prompt chunks and one request at a time.
The reporter disabled drafting to leave more memory for long prompts.

In one Open WebUI request with no cached tokens, the server read 10,709 tokens in 2.05 s
(5,236.55 tok/s) and generated 8,006 tokens in 76.90 s (104.10 tok/s). At model load,
WDDM reported 13,896 MiB in use on the first card and 9,526 MiB on the second.
The report gives no matching run with MTP on.

## RTX 5070 Ti: Ternary Bonsai 2.5

Reported by Mecki77 in the
[artifact's Hugging Face discussion](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-all/discussions/2),
6 December 2026.

- NInfer-all `2026-12-06.2+bd95713` on an RTX 5070 Ti 16 GB under Windows. Mecki77 did not
  report the driver version, the power limit or other workloads on the card.
- [WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-all](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-all),
  with the Vision tower resident.

The settings that decide memory and speed, from the reporter's configuration file:

```ini
max-context          = 200000
kv-capacity          = 200000
kv-dtype             = rk8v4
max-concurrency      = 1
gdn-state-fp16       = true
host-cache-mib       = 0
prefill-chunk        = 2048
spec                 = mtp
draft-tokens         = 3
mtp-attention-window = 60000
vision               = true
vision-residency     = resident
vision-max-merged    = 4096
```

One run of an IT forensics task with temperature 1.0, top-k 20 and top-p 0.95, without prefix
reuse:

| Prompt tokens | Output tokens | Prompt | Decode | Accepted drafts | VRAM in Task Manager |
|---:|---:|---:|---:|---:|---:|
| 9,329 | 9,962 | 3,780.13 tok/s (2.47 s) | 169.72 tok/s (58.69 s) | 5,906 of 12,168 (48.54%) | 14.8 GB |

## RTX 5080, WSL2

The project also measured the RTX 5080 on Linux with [IQ3_S](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen38-27b)
and [Inkling with host experts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#inkling-2-mini). This WSL2 report uses a different host and workload.

Reported by @dzaurov in [iamwavecut/ninfer-all#270](https://github.com/iamwavecut/ninfer-all/issues/270),
7 November 2026. The server runs daily as a Claude Code backend (`ANTHROPIC_BASE_URL`).

- RTX 5080 16 GB at its default 360 W limit, driver 617.42. The card also drives one 2560x1440
  desktop, which held 0.3 to 0.8 GB of its memory.
- Windows 11 Pro (build 26300), Core i7-14700, 32 GB of RAM; WSL2 (kernel 6.18) with Ubuntu 24.04,
  given 24 GB and 24 threads.
- `master` at `bdb141f4`, a `120a` build with CUDA 13.3 and GCC 13 from
  [the Linux instructions](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html).
- ISTA-DASLab `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, converted with
  `--recipe qwen3_8_27b_gguf --components text,vision,mtp,dflash2 --proposal`.

The MTP rows:

```bash
ninfer-serve qwen3_8_27b_gsq_rco_iq3_s.ninfer --model-id qwen3.8-27b \
  --max-context 106496 --kv-capacity 106496 --kv-dtype rk4v4 --gdn-state-fp16 \
  --spec mtp --draft-tokens 3
```

The rows without a drafter use `--max-context 163840 --kv-capacity 163840` and no `--spec`. The
method is that of the [RTX 5070 Ti report](#rtx-5070-ti-windows-11), with thinking off and a unique
nonce at the start of each prompt. The host ran unrelated CPU-heavy test suites during the runs
(load average 3 to 20). Prompt / decode in tok/s, one cell per run:

| Prompt tokens | MTP 3, 104K window | no drafter, 160K window |
|---:|---:|---:|
| 1.3K | 2,708 / 159.3 | 2,687 / 71.5 · 2,677 / 71.4 |
| 16.9K | 2,789 / 77.1 | 2,799 / 49.7 · 2,791 / 49.6 |
| 33.5K | 2,655 / 130.0 | 2,666 / 67.8 · 2,662 / 67.9 |
| 56.2K | 2,202 / 134.1 | 2,195 / 65.9 · 2,207 / 65.7 |
| 86.1K | 2,120 / 132.1 | |
| 104.1K | 1,938 / 127.3 | 1,962 / 61.7 · 1,948 / 61.7 |
| 160.1K | | 1,789 / 42.9 · 1,781 / 42.8 · 1,801 / 56.9 · 1,748 / 57.3 |

**Decode in two groups.** Six more runs at 160K, alternating `master`, `master` with
`--host-cache-mib 0` and an October build, each decoded at 43 to 44 or at 57 to 59 tok/s for the
whole answer, every variant in both groups. At 16.9K the groups are about 50 and 70 tok/s. The
server's `throughput` lines show the slower rate steady after the first window. The reporter
attributes it to WDDM residency on a nearly full card. MTP acceptance varies with the summary: the
77.1 at 16.9K is one such run, against 148.9 for the October build at the same length.

**Largest windows**, bisected in 4,096-token steps with `rk4v4`, `--gdn-state-fp16` and the
desktop attached:

| | `master` at `bdb141f4` | with `--device-snapshot-slots 1` | October build (`d1a0e070`) |
|---|---:|---:|---:|
| MTP 3 | 122,880 | 131,072 | 131,072 |
| no drafter | 184,320 | 192,512 | 196,608 |

The gap is the hybrid prefix cache's default device snapshot slots
([#266](https://github.com/iamwavecut/ninfer-all/issues/266)); since
[PR #285](https://github.com/iamwavecut/ninfer-all/pull/285) the default slots give way to a window
that would not fit beside them. DFlash2 5 fits an 8,192-token window with this artifact.

**WSL.** After `kill -9` of a running server, about 235 MiB of device memory stayed allocated
inside WSL until `wsl --shutdown`, and later startups failed by that margin. A SIGTERM stop returned
it.

**Inkling 2 with host experts**, 29 November 2026
([#357](https://github.com/iamwavecut/ninfer-all/issues/357)): build `2026-11-04.3-382-ga7a33151`,
WSL2 kernel 6.18.33.2, Inkling 2 Mini UD-IQ4_XS with CUDA Graphs. Graphs were ready in 4.4 to 4.6 s
over three starts, with 65,536 and with 131,072 tokens; a 9,338-token prompt prefilled at 2.39K tok/s
and decoded at 116.5 tok/s. In the same report the model pinned 13,385 MiB of experts, and the
default 8,192 MiB host context cache then failed the start with `cudaHostRegister failed: out of
memory` while 26.8 GB of RAM were free; 2,048 MiB failed too, and only `--host-cache-mib 0`
started. The reporter puts WSL2's pinned-memory ceiling at about 13 to 14 GiB, which neither
`ulimit -l` nor `LimitMEMLOCK=infinity` moves. Since
[PR #559](https://github.com/iamwavecut/ninfer-all/pull/559) a part the host refuses gives up to
4 GiB of the experts' pins back, and the context cache keeps what it could pin
([Windows build](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)).

## RTX 4090 Qwen4 Heretic V2

Reported by @spk-c in [#675](https://github.com/iamwavecut/ninfer-all/issues/675), December 2026.
The reporter used an unlocked RTX 4090 and experimental SM89 kernels on Windows. The results
describe that fork and hardware configuration. They do not isolate a change in a stock build.

With UD-IQ4_XS, INT8 KV, CUDA 13.4, a Ryzen 9 9950X3D, 64 GB DDR5-6000 and a 450 W limit,
all four variants passed the same three coding tasks at xhigh reasoning effort.

| Drafter | Decode (tok/s) | Time (s) |
|---|---:|---:|
| Original MTP Q5_K | 235.1 | 43.47 |
| MTP1207 Q5_K | 259.3 | 40.25 |
| MTP1207 Q8_0 | 255.3 | 40.50 |
| DFlash2 K6 | 306.8 | 34.38 |

In a separate context sweep with two MTP drafts and min-p 0.9, the new Q5_K head decoded
2.3% slower at 16K and 0.4% to 3.6% faster at 64K, 128K and 200K. With device experts and
DFlash2 the two MTP versions gave 488.9 and 488.7 tok/s.

For GSQ-RCO IQ3_S, DFlash2 Q8_0 K6, a Q8_0 table, INT8 KV and device experts, the reporter
compared 450 W and 500 W in separate sessions. Across 10K, 50K, 100K, 150K and 200K, mean
prefill rose from 9,171.9 to 9,385.4 tok/s and mean decode from 606.0 to 616.6 tok/s. Decode
fell from 676.4 to 673.6 tok/s at 100K. An append to a cached 200K context took 641 and
578 ms. All 15 pairs matched output tokens and acceptance. Sampled power averaged 425.2 and
453.8 W with different sampling intervals.

## RTX 4090 48 GB: Qwen4-35B-A3B FP8 with Ada FP8

Reported by @lededev in [#949](https://github.com/iamwavecut/ninfer-all/issues/949),
17 December 2026, after [#830](https://github.com/iamwavecut/ninfer-all/pull/830). The card is a
modified RTX 4090 with 48 GB and the E4M3 rate unlocked, so these numbers do not describe a stock
24 GB card. Windows 11 (WDDM, the card also drives the desktop), 128 GB of RAM, release
`2026-12-17.3` (`2fe8401`, CUDA 13.4), yyrgzn's
[Qwen4-35B-A3B FP8](https://huggingface.co/yyrgzn/Qwen4-35B-A3B-FP8-ninfer-v3) conversion with the
BF16 [n-gram table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all), and the
release's disk recipe:

```bash
ninfer-serve Qwen4-35B-A3B-FP8-bf16src-ninfer-v3.ninfer --expert-residency disk \
  --expert-cache-mib 30720 --kv-dtype fp8 --max-context 524288 --prefill-chunk 4096 \
  --max-concurrency 2 --concurrent-prefill --spec mtp --draft-tokens 3 --draft-min-p 0.5 \
  --no-cuda-graph --vision --default-reasoning-effort xhigh [--ada-fp8]
```

Each launch ran ten greedy probes at xhigh effort first (five MATH-500 and five C-Eval), then eight
prompts of about 116K tokens built from nonce-unique chunks, so nothing was reused. The rates are
the engine's own request lines.

| Experts on disk | `--ada-fp8` (A8) | no flag (stored E4M3, exact A16) |
|---|---:|---:|
| Prompt, mean of 8 | 5,697 tok/s | 4,264 tok/s |
| First token, mean | 20.5 s | 27.3 s |
| Decode, mean of 10 probes | 144.3 tok/s | 144.4 tok/s |
| MTP acceptance | 72.5% | 70.7% |

The activation-policy line confirmed both routes (A8 kept for 322 uses with the flag, 322 demoted
to A16 without it). Both gave the same final answer on 10 of 10 probes. The first prompt of a cold
launch ran at 2,110 tok/s; the decode probes first warm the expert and OS caches.

An earlier run read the prompts first, so its disk arm was measured cold. With `--ada-fp8` it gave
4,110, 5,843 and 7,843 tok/s of prompt and 171.5, 172.8 and 174.4 tok/s of decode with the experts
on disk, in host memory and on the GPU.

## RTX 4090: Qwen Code with DFlash2

Reported by @spk-c in [iamwavecut/ninfer-all#96](https://github.com/iamwavecut/ninfer-all/issues/96)
and its [follow-up](https://github.com/iamwavecut/ninfer-all/issues/96#issuecomment-6297428000),
17 to 20 October 2026: Qwen Code sessions with tool calls on an RTX 4090 (24 GB) under Windows.
These sessions used the checkpoint catalog and automatic message checkpoints. The commands
below use current options. The tree now handles the same traffic.

### DFlash2 5, Qwen3.8-27B IQ3_S

The first session served Qwen3.8-27B GSQ-RCO IQ3_S with:

```powershell
.\build-ninja\apps\ninfer-serve.exe `
  ".\models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer" `
  --model-id qwen3.8-27b --host 127.0.0.1 --port 8080 `
  --max-context 131072 --kv-capacity 131072 --kv-dtype rk8v4 `
  --gdn-state-fp16 --max-concurrency 1 `
  --spec dflash2 --draft-tokens 5 `
  --kv-lease-growth --derive-session-keys `
  --vision --vision-residency overlay
```

The server log of 221 completed requests (prompts up to 101,389 tokens) gives:

| Measure | Value |
|---|---:|
| decode, median of the requests | 168 tok/s |
| decode, mean of the requests | 180.9 tok/s |
| decode, highest request (very high draft acceptance) | 484.4 tok/s |
| prompt rate, median | about 2,070 tok/s |
| prompt-cache hits, median | 94.6% |
| time to the first token, median | about 1.9 s |

Requests with more than 95% of the prompt in the cache began to answer in about a second; long
prompts with almost nothing reused sometimes waited more than 30 s, about what a cold prefill of
that length takes at these rates. The log held no `WARN`, `ERROR` or `FATAL` entry.

Against llama.cpp with a Q4_K_M quant, in separate tests: a short decode ran at 70.57 tok/s on
llama.cpp and 193.77 on NInfer, and a prompt at 2,347 and 2,828 tok/s. In long sessions llama.cpp
decoded about 40 tok/s, at most about 100, by the reporter's recollection. The quants, windows and
speculation differ, so this is no controlled comparison.

### DFlash2 7, Swift 1.5 IQ3_S

The later sessions used build `5ed86dff` (`89`, CUDA 13.4) with a locally calibrated RTX 4090
profile, Huihui's Qwen3.8-27B Swift 1.5 GSQ-RCO IQ3_S artifact with its DFlash2 drafter, Qwen
Code 0.25.3, a 176,128-token window, `rk4v4` with `--kv-capacity auto`, `--host-cache-mib 16384`,
`--max-concurrency 2`, `--derive-session-keys`, `--kv-lease-growth`,
`--gdn-state-fp16` and Vision overlay. Each column is one long session with its own task mix:

| Measure | DFlash2 5 | DFlash2 7 | DFlash2 7, cuBLAS prefill 2,048 |
|---|---:|---:|---:|
| coding requests | 387 | 309 | 226 |
| decode, median | 154.3 tok/s | 162.1 tok/s | 156.2 tok/s |
| decode, weighted by output | 146.6 tok/s | 174.8 tok/s | 148.4 tok/s |
| time to the first token, median | 1.50 s | 2.17 s | 1.37 s |
| prompt-cache hits, weighted | 93.78% | 91.96% | 93.39% |
| Engine recoveries | 0 | 0 | 0 |

- **Draft count.** In the reporter's long-output decode tests DFlash2 7 led DFlash2 5 throughout,
  210.3 against 184.3 tok/s at a 160K context.
- **cuBLAS prefill.** `--prefill-cublas --no-prefill-cublas-projections --prefill-chunk 2048`
  raised a synthetic 160K cold prefill with DFlash2 5 from 2,391.7 to 2,470.2 tok/s (+3.3%). The
  session with it showed no overall gain: its compaction prompts ran at about 2,320 tok/s against
  2,398 without it, on different prompts. The reporter keeps cuBLAS prefill off.
- **Compaction.** The DFlash2 7 session without cuBLAS ran 14 context compactions, about 23.7
  minutes in total, with a median time to the first token of about 54.4 s. Qwen Code's compaction
  rewrites most of the conversation, so the earlier prefix checkpoints no longer match it. Cache
  reuse otherwise stayed high above 100K prompt tokens.
- **MTP 3 with the hybrid prefix cache.** On the same card, a synthetic 100K test gave about 2,759
  tok/s cold prefill, 140.4 tok/s decode and a 0.088 s time to the first token on an exact repeat
  (99.99% cache hits). One real session gave a median decode of about 135.5 tok/s and 49.5%
  weighted cache reuse, with drops on growing or rewritten conversations. The drafter, model
  variant, settings and workloads differed from the DFlash2 sessions, so this does not isolate the
  cache.
- **Reasoning effort.** Qwen Code 0.25.3 with `"model": {"reasoningEffort": "medium"}` sent no
  effort: `requested_reasoning_effort` was `null` on all 561 requests of the two DFlash2 7
  sessions, and the server ran without `--default-reasoning-effort`. Such a request renders with
  the template's default effort, `xhigh` for the Qwen3.8 template. In one session of 4 h 42 min,
  1,416,104 of 1,712,734 output tokens (82.7%) were thinking, with 23 compactions.
  `--default-reasoning-effort medium` sets the effort of every request that names none
  ([reasoning effort](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)).

## RTX 4090: agent traffic with MTP 3 and the hybrid prefix cache

Reported by @foxhoundhcm in
[iamwavecut/ninfer-all#96](https://github.com/iamwavecut/ninfer-all/issues/96#issuecomment-6251383234),
18 October 2026: an RTX 4090 (24 GB) under Windows, an `89` build of `4027aa63` with CUDA 13.4.3
(the cold-prefix table below ran on `bda41158`), a Swift Qwen3.8-27B GSQ-RCO IQ3_S artifact:

```powershell
ninfer-serve.exe swift-qwen38-rco-iq3s.ninfer `
  --host 127.0.0.1 --port 18006 --model-id qwen3.8-27b `
  --kv-dtype rk4v4 --spec mtp --draft-tokens 3 --mtp-attention-window 4096 --lm-head-draft `
  --max-context 262144 --default-max-tokens 32768 --kv-capacity auto --max-concurrency 4 `
  --host-cache-mib 6144 --concurrent-prefill --structured-output `
  --gdn-state-fp16 --vision --vision-residency overlay `
  --model-suspend --sleep-idle-seconds 900 --recover-invariant-failures --stats-port 18007 `
  --request-log-jsonl req.jsonl --request-log-max-mib 200 --request-log-keep 3
```

Cold prefixes, 256 output tokens, 3 runs per depth:

| Depth | Prompt tokens | Decode, tok/s | Prompt, tok/s | MTP acceptance |
|---|---:|---:|---:|---:|
| short | 145 | 187.5 | 1,423 | 0.724 |
| middle | 44,006 | 151.9 | 3,194 | 0.646 |
| deep | 133,007 | 135.8 | 2,533 | 0.603 |

From the request log of 7,127 agent requests (median prompt 87K tokens, largest 231K):

| Measure | Median | 90th percentile | Highest |
|---|---:|---:|---:|
| decode, tok/s | 123.6 | 176.0 | 482.9 |
| prompt rate of requests that computed 1K tokens or more, tok/s | 2,314 | 3,532 | 3,738 |
| time to the first token, s | 0.56 | 11.1 | 226.7 |

Time to the first token of the prompts longer than 40K tokens, by the share served from the cache:

| Cache hits | Requests | Median | 90th percentile |
|---:|---:|---:|---:|
| 0 to 50% | 225 | 24.1 s | 72.6 s |
| 50 to 90% | 216 | 9.3 s | 33.3 s |
| 90 to 99% | 1,618 | 1.38 s | 4.3 s |
| above 99% | 2,932 | 0.38 s | 0.8 s |

A prefix the cache has never seen costs a full prefill, about 2.9K tok/s on this card: about 35 s
for 100K tokens. Against the checkpoint catalog on the same card:

- three concurrent requests that share a new 73K-token prefix computed 73,085 prompt tokens with the
  hybrid prefix cache and 218,877 with the catalog; the burst took 24.7 s against 75.6 s;
- the same prompt sent again started in 0.10 s instead of 25.6 s, reusing `shared_stable_prefix`
  instead of starting from `root`;
- in real traffic, `shared_stable_prefix` reuse rose from 612 of 6,575 requests on the catalog
  (before 11 October) to 1,756 of 7,127 on the hybrid prefix cache, and requests below 50% cache
  hits fell from 362 to 225.

A single cold prefill takes the same time with either cache.

- **KV format.** `rk4v4` instead of `rk8v4` took the runtime's memory from 9.66 to 7.54 GiB, which
  pays for the Host prefix cache.
- **Host cache.** `--host-cache-mib 6144` runs on this card and 12288 did not start.
- **Draft count.** MTP 5 committed 17 to 22% more tokens per round than MTP 3, while its
  acceptance at 120K fell from 0.607 to 0.482.
- **Concurrency.** Four lanes keep the same window and KV pool as one, and 2 to 4 of them were in
  use. Without `--default-max-tokens`, a request's output limit follows its lane's share of the
  pool ([default output limit](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#default-output-limit)): a 60K prompt received 5,983
  tokens at four lanes and 71,519 at two, and long agent turns ended with
  `finish_reason=length`.
- **Slow turns.** The request log attributes a slow turn: `prefix_reuse_path`,
  `prefix_cache_hit_tokens`, `computed_prefill_tokens` and the prefill, decode and first-token
  times ([request log](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html#structured-request-log)). `root` on an otherwise unchanged
  long conversation marks a rewritten prefix: a compaction or summary, a changed system prompt or
  tool schema, or a client that serializes the history differently.

## RTX 4080 and RTX 4090, Windows 11

Reported by @jabbor in [iamwavecut/ninfer-all#70](https://github.com/iamwavecut/ninfer-all/issues/70),
13 October 2026: `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` on an RTX 4080 and on an RTX 4090,
each machine with 64 GB of RAM, served to Hermes Desktop. The reporter found it much faster than
llama.cpp, with larger contexts. The report gives no rates.

## RTX 4090: llmprobe hard suite

Reported by @lin16303 in
[iamwavecut/ninfer-all#471](https://github.com/iamwavecut/ninfer-all/issues/471), 25 November
2026: [llmprobe](https://github.com/ddalcu/llmprobe) `--eval --eval-suite hard` on an RTX 4090, 50
questions from GPQA Diamond, SuperGPQA, AIME 2025 and COMPSEC subsets, against two Qwen3.8-27B
artifacts. llmprobe reports the decode rate and the time to the first token for information only.

| Artifact | Decode | First token | Correct | Out of tokens | Tokens in / out | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| Unsloth's UD-Q3_K_XL, converted by the reporter with `tools.convert` | 143.6 tok/s | 85 ms | 41 / 50 | 2 | 129,258 / 590,283 | 70 min 51 s |
| `Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all` | 153.8 tok/s | 81 ms | 38 / 50 | 7 | 129,296 / 785,371 | 86 min 7 s |

Three questions (6 points) separate the two scores; the standard error of the difference between
two independent 50-question scores at these rates is about 8 points, and the report has no
per-question results for a paired comparison. The OS, build, command, drafter, sampling settings and
power limit are not in the report.

## RTX 5060 Ti, two and four cards

Reported by @sean640112 and @mmknet2025 in
[iamwavecut/ninfer-all#170](https://github.com/iamwavecut/ninfer-all/issues/170), 28 and 29 October
2026. Both run `master` at `33163f05`, a `120a` build, with tensor parallelism over RTX 5060 Ti 16 GB
cards.

| | sean640112 | mmknet2025 |
|---|---|---|
| Cards | four, PCIe Gen4 x8 each | two, PCIe Gen5 x8 + x8 |
| Peer access | every pair, community P2P driver 610.57.04; NCCL all-reduce about 12.2 GB/s | both directions, community P2P patch, driver 615.71.09 |
| Toolchain | CUDA 13.3.73, GCC 13.4.0, Ubuntu 26.04.1 | CUDA 13.4.92, GCC 13.4 |
| Artifact | `neroued/Qwen3.8-27B-nvfp4-NInfer` (23,719,715,844 bytes) | an NVFP4 conversion of Qwen3.8-27B with 19.8 GiB of weights (named in the issue) |

sean640112's command; the two-card arm uses `--devices 0,1` and `--max-context 32768`:

```bash
ninfer-serve qwen3_8_27b_nvfp4.ninfer --devices 0,1,2,3 --tensor-parallel \
  --max-context 262144 --kv-capacity auto --kv-dtype int8 \
  --spec mtp --draft-tokens 3 --lm-head-draft --max-concurrency 1
```

mmknet2025 runs `--devices 0,1 --tensor-parallel --max-context 131072 --kv-capacity 131072` with
the same KV and drafter flags. Greedy requests, a cold prefix for the time to the first token;
prompt rate is prompt tokens over that time. sean640112 starts one server per arm, mmknet2025
reports the median of three runs. Prompt / decode in tok/s:

| Prompt tokens | four cards, Gen4 x8 | two cards, Gen4 x8 | two cards, Gen5 x8 |
|---:|---:|---:|---:|
| 742 | | | 1,103 / 72.1 |
| 940 | 418 / | 631 / | |
| 5,777 | | | 1,283 / 77.5 |
| 7,012 | 544 / 82.1 | 975 / 75.3 | |
| 28,852 | 542 / 78.3 | 958 / 67.9 | |

The 940-token rows give no decode rate: the second request of the pair hit the prefix cache. On the
same box four cards prefill the 7,012- and 28,852-token prompts 1.77 to 1.79 times slower than two
and decode 9% to 15% faster. A groupwise-int conversion of the same model on the four cards
(`master` at `adf969f`) prefilled 28.8K tokens at 531 tok/s and decoded at 74.3. On the two-card
box another engine, a fork of the upstream project with its own NVFP4 artifact,
`--prefill-chunk 3072` and an exchange that overlaps the prompt's compute, prefilled 5,775 tokens
at 6,441 tok/s; engine and artifact differ, so the reporter does not read it as an A/B.

**Capacity.** On two cards an int8 KV cache of 262,144 tokens does not fit: device 0 needs
5,656,908,608 bytes for the runtime reservation and has 4,232,773,632. An explicit
`--kv-capacity 131072` starts, with 11.4 and 8.33 GiB of weights on the two cards. With
`--kv-capacity auto` the same 131,072-token window stops on device 0, 34 MB short: the reservation of
3,165,475,648 bytes plus 1 GiB of automatic headroom against 4,204,920,832 bytes left after the
weights. Four cards hold 262,144 tokens with `--kv-capacity auto`, with 7.16, 4.04, 4.33 and
4.33 GiB of weights; the startup report lists 5.25 GiB free.

## RTX 5060 Ti: Qwen4-35B-A3B on two cards

Reported by @Vidub2001 in [iamwavecut/ninfer-all#829](https://github.com/iamwavecut/ninfer-all/issues/829),
14 and 15 December 2026: two RTX 5060 Ti 16 GB without peer access, a Ryzen 9 9900X, 64 GB of RAM,
Linux, driver 620.73.04, the `cuda13.4` images. The model is a conversion of Unsloth's UD-Q4_K_XL
with a Q8_0 n-gram table and RadixArk's DFlash2 drafter (Q8_0 projections).

```bash
ninfer-serve MODEL.ninfer --devices 0,1 --tensor-parallel --max-context 262144 --kv-dtype int8 \
  --spec dflash2 --draft-tokens 4 --draft-min-p 0.7
```

| Release | Decode |
|---|---:|
| 2026-12-08.1 (`758baa4`) | 195.7 and 195.8 tok/s |
| 2026-12-13.5 (`beb43bf`) | 206 or 193.5 tok/s by start, the lower in 7 of 8 starts on 15 December |
| 2026-12-14.3 (`8b736a7`) | 188.7 and 188.8 tok/s, the exchange route not logged |
| 2026-12-15.1 (`f657014`) | 204.8, 204.9 and 205.1 tok/s over three starts |

Before `f657014` the startup measurement could keep either of two exchange routes, so the rate on
`8b736a7` may be the slower route's;
[#845](https://github.com/iamwavecut/ninfer-all/pull/845) made the choice repeat. Prompts about
things that do not exist got a made-up answer in 23 of 197 samples on `758baa4`, 29 of 198 on
`8b736a7` and, on 15 December, 29 of 198 on `beb43bf` and 30 of 200 on `f657014`: no difference
between the releases (Fisher p = 0.46 and 1.0). The reporter's agent benchmark passed 44 of 44 public
and 42 of 44 sealed tasks on `f657014`, 43 and 42 before.

In [#1246](https://github.com/iamwavecut/ninfer-all/issues/1246), @Vidub2001 repeated the same
French writing request at temperature zero on the same `f657014` image. Six later starts gave
186.9–189.3 tok/s with 989 of 4,020 drafts accepted (24.6%). The three faster starts above used
host scatter up to 16 MiB. The reporter did not record acceptance on those starts.

[Two requests per split](https://github.com/iamwavecut/ninfer-all/issues/1246#issuecomment-8150771531)
gave the following results on `f657014`.

| `--tensor-split` | Host scatter limit | Decode (tok/s) | Drafts accepted |
|---|---:|---:|---:|
| automatic | 8 MiB | 188.7, 188.8 | 24.6% |
| `120,136` | 16 MiB | 188.1, 189.5 | 24.9–25.0% |
| `121,135` | 8 MiB | 188.6, 188.7 | 24.6% |

The 16 MiB route alone did not restore the earlier rate. The cause remains open.

## RTX 5060 Ti: Muse Glimmer on two cards

Reported by @franckmahia in
[iamwavecut/ninfer-all#1249](https://github.com/iamwavecut/ninfer-all/issues/1249#issuecomment-8070166102),
25 December 2026: two RTX 5060 Ti 16 GB on PCIe 3.0 x8 without peer access, a Ryzen 7 3700X, 45 GiB of
RAM, Ubuntu 26.04, driver 595.112.07, the CUDA 13.4 package of `2026-12-25.8`.

```bash
ninfer-serve Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --devices 0,1 --tensor-parallel \
  --max-context 524288 --max-concurrency 4 --spec dflash2 --draft-tokens 7
```

Tokens per second of all clients together, prompt time included, 300 tokens an answer, temperature 1,
the average of two runs:

| Clients, text | `--spec none` | Default draft counts | With `--gumbel-sampling` | And `--batch-draft-tokens 3,2,2` |
|---|---:|---:|---:|---:|
| 1, chat | 47.2 | 61.5 | 62.5 | 62.8 |
| 1, code | 46.5 | 122.7 | 140.9 | 141.4 |
| 2, chat | 86.7 | 110.8 | 111.5 | 112.2 |
| 2, code | 86.6 | 172.4 | 186.2 | 174.7 |
| 4, chat | 157.8 | 173.1 | 181.8 | 179.8 |
| 4, code | 158.2 | 251.3 | 249.1 | 230.3 |

Two runs of one cell differed by up to about 12%. Images, tool calls and a direction LoRA worked. The
reporter wrote the prompt exchange in pieces and the fixed draft caps, which this release carries;
their build of `2026-12-23.4` with those patches read an 11,846-token prompt at 3,629 tok/s with
`--tensor-parallel-prompt-partials int8`, against 967 before them.

### A restart with the prefix cache in a file

The same machine and package with `--prefix-cache-file` and a direction LoRA,
[26 December 2026](https://github.com/iamwavecut/ninfer-all/issues/1249#issuecomment-8089343477). Time
to the first token of a chat's second turn after the server restarted:

| Prompt tokens | Without the file | With it | Tokens reused |
|---:|---:|---:|---:|
| 6,071 | 1.91 s | 0.13 s | 6,040 |
| 47,317 | 15.2 s | 0.21 s | 47,286 |
| 79,805 | about 28 s | 0.26 s | 79,774 |

A stop with SIGTERM took 2.2 to 3.0 s with the save of 2.8 to 6.1 GiB, a start 13.5 s without a file
and about 21 s with 6.1 GiB. A restart without the LoRA reused nothing of the file and kept it for the
next start with the LoRA. After a SIGKILL during the save the previous file was whole and worked.
Image prompts were not tested.

## Tesla T10, two cards

Reported by @uos1231234 in
[iamwavecut/ninfer-all#436](https://github.com/iamwavecut/ninfer-all/issues/436), 23 November 2026.

- Two Tesla T10 16 GB (`sm_75`) on PCIe Gen3 x16 under one host bridge, one NUMA node, without peer
  access (`cudaDeviceCanAccessPeer` returns 0 both ways). Driver 615.71.09.
- Ubuntu 22.04, Xeon E5-2686 v4 (36 threads), 31,924 MiB of RAM.
- Release 2026-11-23.5 (`64dec86e`), the Linux x64 CUDA 13.4 package.
- [WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all),
  `Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer` (16,494,910,976 bytes).

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  ninfer-serve Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --cuda-backend 13 \
    --model-id inkling-2-mini --max-context 262144 --max-concurrency 1 --structured-output \
    --devices 1,0 --tensor-parallel --tensor-split 1,3 \
    --kv-dtype mxfp8 --prefill-chunk 2048 --default-max-tokens 32768 \
    --spec dspark --draft-tokens 3 --adaptive-mtp --draft-min-p 0.5
```

`--tensor-parallel` divides the routed experts: the startup log gives the first device of `--devices`
experts 0-31 and the second 32-127. The rows without drafts replace the last line with `--spec none`.

Each row is one request to a loaded server through the native `/completion` stream: a filler corpus
with one ledger ID at its start and one at its end, a grammar for the two IDs, greedy sampling, a
256-token output budget and `cache_prompt: false`. First content is the time from the request to
the first non-empty `content` event. Prefill and decode are the engine's `timings`; decode counts
the model's thinking tokens (136 of 151 at 32K, 86 of 101 at the longer prompts). Every run
evaluated the whole prompt with no cached tokens, stopped at EOS and returned both IDs. The runner
script is in the issue.

| Prompt tokens | Drafts | First content (s) | Prefill (tok/s) | Decode (tok/s) | Drafts accepted |
|---:|---|---:|---:|---:|---:|
| 32,768 | none | 35.60 | 1,017 | 44.1 | |
| 32,768 | DSpark, adaptive | 34.52 | 1,013 | 71.6 | 100 / 138 |
| 131,072 | none | 166.77 | 799 | 36.7 | |
| 261,760 | none | 426.57 | 618 | 29.5 | |

On the same host with the same 32,768 token IDs, llama.cpp with Unsloth's UD-Q4_K_M split by
layers and an F16 KV cache reached first content in 98.21 s (prefill 334 tok/s), and a banded
tensor-parallel llama.cpp configuration with IQ4_NL and an F16 KV cache in 111.87 s (293 tok/s).
Their weights and KV formats differ from NInfer's. Visible-text throughput, latency percentiles and
DSpark at 131K and 261K tokens were not measured.

## RTX 3070 Ti, Windows 11

Reported by @cedrik-fuoco in
[iamwavecut/ninfer-all#451](https://github.com/iamwavecut/ninfer-all/issues/451) and
[#467](https://github.com/iamwavecut/ninfer-all/pull/467), 24 November 2026.

- RTX 3070 Ti 8 GB (`sm_86`), Windows 11 with the WDDM driver.
- The change of #467 (`83e37de`), an `86` build with CUDA 12.9 and Visual Studio 2022 Build Tools
  17.14 (MSVC 14.44.35207): `cmake -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86` in vcpkg manifest mode.
- `Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer`.

```bat
ninfer-serve Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --model-id inkling-2-mini ^
  --host 127.0.0.1 --port 8094 --max-context 243200 --kv-dtype rk4v4 --expert-residency host
```

The build measured here ran Inkling 2's passes with host experts eagerly under WDDM, without CUDA
Graphs, and kept no memory free beside them. Inkling 2 now keeps its CUDA Graphs there
([Windows build](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)) and the 320 MiB it keeps free for them, about 37,400
tokens of `rk4v4` context (8.75 KiB a token) below the ceiling measured here.

- **Largest context.** On the 128-token grid the largest `--max-context` that started was 243,200
  tokens; 243,712 was refused. At 243,200 the server took 6.99 GiB and left 81 MiB of the card free.
- **Decode.** 52.4 tok/s on a 512-token answer.
- **Long prompt.** A 168,201-token prompt with a needle at half its depth: the answer named the
  needle; prefill ran at 409 tok/s and decode at 20 to 33 tok/s.
- **Same text.** A fixed prompt at temperature 0 (seed 1234, 512 tokens) gave the same text at
  212,992 and 243,200 tokens of context, and the same text as a build without #467.

The CPU, host memory, driver version and power limit are not in the report. Prefill and decode at
other prompt lengths and the other KV formats were not measured.

## RTX 3060, WSL2

Reported by @NeuroCloud-Activate in
[iamwavecut/ninfer-all#500](https://github.com/iamwavecut/ninfer-all/issues/500), 27 November 2026.

- RTX 3060 12 GB (`sm_86`), Windows 11, Docker Desktop with WSL2; the published CUDA 13.4 images
  and source builds with `ARCHS=86`.
- Inkling 2 Mini converted from ISTA-DASLab's GSQ-RCO IQ2_S GGUF, its perplexity checked against the
  published artifact's.

```bash
ninfer-serve Inkling-2-Mini-GSQ-RCO-IQ2_S-ninfer.ninfer --max-context 32768 --kv-dtype rk4v4 \
  --loop-kv last-full --expert-residency host --expert-cache-mib 4480 \
  --spec dflash2 --draft-tokens 6 --lookup-ngram 3
```

One 3,038-token prompt, nothing reused, one request at a time:

| Build | Prefill (tok/s) | TTFT (s) | Decode (tok/s) |
|---|---:|---:|---:|
| `9ba127602246` image | 1,153.0 | 2.63 | 117.7 |
| `2a981ff602aa`, source build, three flag variants | 780.3 to 877.7 | 3.46 to 3.89 | 109.2 to 137.4 |
| `9ba127602246` + the reporter's serve patch, `--loop-kv per-pass` | 1,178 | 2.58 | 107 |
| `2a981ff602aa` + the same patch | 883 | 3.44 | 112 |

The newer build delivers host experts with CUDA Graphs under WSL2, its copies running as a kernel
([Windows build](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)); the older one ran those passes eagerly with the copy
engine. The runs were short and not interleaved, so the reporter treats the percentages as
approximate.

## RTX 5070 and RTX 5060 Ti, Windows

Reported by @Vikrant-Aleph and @AbdulrahmanHashem in
[iamwavecut/ninfer-all#444](https://github.com/iamwavecut/ninfer-all/issues/444), 27 and
28 November 2026. Both run the published Windows CUDA 13.4 packages with Inkling 2 Mini's experts in
host memory.

| | Vikrant-Aleph | AbdulrahmanHashem |
|---|---|---|
| Card | RTX 5070 12 GB | two RTX 5060 Ti 16 GB, one used unless noted |
| Host | Core i5-14600K, 32 GB DDR5-6000 | Ryzen 5 3600, B450 |
| Release | 2026-11-27.5 (`4a714474d527`), against 2026-11-22.5 | 2026-11-27.4 (`8d38e4f`) |
| Artifact | `Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer` | `Inkling-2-Mini-UD-Q4_K_XL-ninfer-v3.ninfer` |

**CUDA Graphs.** Vikrant-Aleph's `ninfer_bench` run with graphs (`-p 2048,10000 -n 128
-pg 10000,128 -r 3 --warmup 1 --max-ctx 10240 --kv-dtype bf16 --expert-residency host
--expert-cache-mib auto --expert-dma-share auto --expert-cpu-threads 10`) ended after 120 s, its
worker waiting on a CUDA Graph launch with no host service answering; with `--no-cuda-graph` the
same command completed. AbdulrahmanHashem's `ninfer-serve` started with graphs and served
(`--devices 1 --max-context 100000 --kv-dtype mxfp8 --host-cache-mib 4096 --wddm-evictable-budget
--expert-residency host`). The cause of the difference is not known.

**Eager rates over two releases**, Vikrant-Aleph's command with `--no-cuda-graph`, tok/s, the
newer release over three runs:

| | 2026-11-22.5 | 2026-11-27.5 |
|---|---:|---:|
| pp2048 | 1,518.9 | 1,101.4 ± 66.8 |
| pp10000 | 1,416.0 | 1,109.3 ± 33.1 |
| tg128 | 30.66 | 28.61 ± 0.68 |
| tg128 after a 10,000-token prompt | 30.63 | 24.27 ± 3.56 |

The artifact was downloaded again between the runs (16,494,910,976 bytes, then 17,230,821,888 with
the added drafter), and the device expert cache differed (5,378 and 5,694 MiB), so the reporter
does not read it as a controlled comparison. 2026-11-27.5 copied host experts with a kernel under
WDDM also without graphs; since [PR #557](https://github.com/iamwavecut/ninfer-all/pull/557) the
eager path copies with the copy engine again ([Windows build](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)).

**The window and the prompt chunk.** AbdulrahmanHashem's 13.2K-token agent prompts with DSpark 3
(the default), mxfp8 KV, one sequence:

| `--max-context` | Prompt chunk | Expert cache | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 100,000 | 2,048 | 7,528 MiB | 669.7 | 25.6 |
| 300,000 | 2,048 | 7,570 MiB | 639.1 | 21.9 |
| 500,000 | 512 | 8,486 MiB | 102 to 205 in the `throughput` lines | |

At 500,000 tokens the 2,048-token chunk's workspace did not fit beside the KV the window may grow
to, so the Engine took 512-token chunks (`workspace 418 MiB`); 2026-11-27.4 predates the prompt
spans of [PR #533](https://github.com/iamwavecut/ninfer-all/pull/533). Without `--spec`, at
100,000 tokens, the `throughput` lines show 819 tok/s of prefill. Device experts on one card failed
with `cudaMalloc failed: out of memory` (16.4 GiB of weights); since
[PR #556](https://github.com/iamwavecut/ninfer-all/pull/556) that refusal names the memory and
`--expert-residency host|disk`. Both cards with `--devices 1,0 --tensor-parallel` started without
peer access, the routed experts split 0-63 and 64-127.

## RTX 4090, WSL2

Reported by @Zishuo in
[iamwavecut/ninfer-all#500](https://github.com/iamwavecut/ninfer-all/issues/500), 28 and
29 November 2026.

- RTX 4090 24 GB, Windows 11 with WSL2 (Ubuntu 24.04); the official Linux CUDA 12.9 packages.
- `MODEL.ninfer`: a local Inkling 2 Mini GSQ-RCO IQ3_S artifact; CUDA Graphs and Vision on.

```bash
ninfer-serve MODEL.ninfer --expert-residency device \
  --loop-kv last-full --kv-dtype rk8v4 --max-context 262144 --kv-capacity 262144 \
  --max-concurrency 3 --spec dspark --draft-tokens 3
```

Each run sends the same 8,192 prompt token IDs with nothing reused and 384 output tokens
(temperature 0.7, top-k 20, seed 42); the rates are the server's request timings. Startup reported
1,024-token prompt chunks. Prefill / decode in tok/s, groups of runs on one server:

| Build | Group | Prefill | Decode |
|---|---|---|---|
| 2026-11-27.1 (`cbb6b02`) | first run | 5,302 | 182 |
| 2026-11-27.1 | later runs on the same server | 1,694 · 1,707 · 1,723 | 164 · 165 · 166 |
| 2026-11-28.4 (`fffc5c7`) | fresh server | 6,248 | 190 |
| 2026-11-28.4 | after switching production to it | 5,243 | 192 |
| 2026-11-28.4 | an earlier session | 1,253 · 1,575 · 1,651 | 169 · 185 · 181 |
| 2026-11-28.4 | after a restart | 2,599 · 2,707 · 2,655 | 177 · 179 · 177 |
| 2026-11-28.4 | after a later restart | 970 · 1,023 · 991 | 94 · 111 · 99 |

The experts stay on the GPU, so the host-expert copies of
[#506](https://github.com/iamwavecut/ninfer-all/pull/506) are not involved. Restarting WSL did not
bring the faster rate back. The runs were not interleaved, and the cause is not established; the
[RTX 5080 report](#rtx-5080-wsl2) saw decode settle in two groups on a nearly full card under WSL2
as well.

## RTX 4090 D and RTX 5090: Edge0 under Windows

Reported by @hshamilt in
[iamwavecut/ninfer-all#357](https://github.com/iamwavecut/ninfer-all/issues/357), 1 December 2026.

- [Release 2026-11-30.3](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-11-30.3)
  (`a7de00e`), the Windows x64 CUDA 13.4 package; driver 621.40, WDDM, hardware-accelerated GPU
  scheduling unset on both hosts.
- Box 1: RTX 4090 D with 48 GB, 384 GB of RAM, 48 pinned expert threads, AVX-512 VNNI. Box 2:
  RTX 5090 32 GB, 96 GB of RAM, 16 pinned expert threads, AVX-VNNI.
- `Edge0-145B-NVFP4-ninfer-v3.ninfer` (58,416,934,144 bytes) and
  `Edge0-ngram-table-FP8-ninfer-v3.ninfer` (51,945,146,104 bytes).

Common flags: `--expert-residency host --spec mtp --draft-tokens 3 --draft-min-p 0.5 --vision
--max-context 32768 --device-profile off`, one sequence. Four requests a boot, non-streaming with
`max_tokens` 96: a cold 94-token prompt, the same prompt again (7 tokens past the prefix cache), a
unique 3,662-token prompt, and the short prompt once more. The first token's time is the engine's
`prompt_ms`; decode is `predicted_n / predicted_ms`. One boot per row.

| Card | Graphs | Expert cache | First request | Short after the long one | 3,662-token prefill | Decode |
|---|---|---:|---:|---:|---:|---:|
| RTX 4090 D | `--cuda-graph` | 33,698 MiB | 644 ms | 330 ms | 1.77k tok/s | 102 tok/s |
| RTX 4090 D | `--no-cuda-graph` | 33,698 MiB | 648 ms | 342 ms | 1.94k tok/s | 60 tok/s |
| RTX 4090 D | `--cuda-graph` | 15,040 MiB | 1,474 ms | 895 ms | 960 tok/s | 72 tok/s |
| RTX 4090 D | `--no-cuda-graph` | 15,040 MiB | 1,515 ms | 868 ms | 964 tok/s | 50 tok/s |
| RTX 5090 | `--cuda-graph` | 16,586 MiB | 819 ms | 494 ms | 2.72k tok/s | 142 / 142 tok/s |
| RTX 5090 | `--no-cuda-graph` | 16,674 MiB | 900 ms | 489 ms | 2.73k tok/s | 81 / 84 tok/s |
| RTX 5090 | `--cuda-graph` | 14,877 MiB | 847 ms | 474 ms | 2.20k tok/s | 96 / 169 tok/s |
| RTX 5090 | `--no-cuda-graph` | 14,877 MiB | 883 ms | 470 ms | 2.19k tok/s | 71 / 91 tok/s |

The RTX 5090's decode is that of the first request and of the last. With `NINFER_CUDA_SYNC=blocking`
the RTX 5090 decoded at 142 / 154 tok/s with graphs and the automatic cache, 103 / 146 with graphs
and a 14,877 MiB cache, and 68 / 68 without graphs at that cache. No run hung or reported a device
wait; `CUDA graphs ready` took 0.6 to 3.1 s. Edge0 keeps CUDA Graphs on Windows without
`--cuda-graph` ([Windows build](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)), so the rows with `--cuda-graph` are the
default.

## RTX 4080 SUPER: Inkling 2 speculation

Reported by @phyrexia in
[iamwavecut/ninfer-all#562](https://github.com/iamwavecut/ninfer-all/issues/562), 29 November 2026.

- RTX 4080 SUPER 16 GB on a PCIe Gen3 x4 link, Linux, driver 580.196.07.
- [Release 2026-11-29.6](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-11-29.6)
  (`427692bbc0f0`), the Linux CUDA 12.9 package.
- [WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-all](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-all),
  the same target weights in every run.

```bash
ninfer-serve Inkling-2-Mini-UD-Q3_K_XL-ninfer-v3.ninfer \
  --host 127.0.0.1 --port 8080 --max-context 8192 \
  --max-concurrency 1 --kv-dtype mxfp8 --spec dflash2 --draft-tokens 5
```

with `--spec none`, `--spec dspark --draft-tokens 5` or `--spec dflash2 --draft-tokens 5`, one server
for each. Tintero v0.2.1's `ik2_bench.py` (request `top_k` 64) sent 512 and 4,096 prompt tokens and
asked for 129 output tokens, three repeats after the server reported ready; the same token IDs
(synthetic code-review notes) in every run. Medians of the three repeats, tok/s of each phase:

| Speculation | 512: prefill / decode | 4,096: prefill / decode | Peak sampled VRAM |
|---|---:|---:|---:|
| none | 4,038.96 / 120.76 | 4,476.08 / 116.58 | 15,563 MiB |
| DSpark, 5 drafts | 4,046.35 / 293.96 | 3,964.62 / 289.70 | 15,579 MiB |
| DFlash2, 5 drafts | 4,019.62 / 312.78 | 3,949.25 / 304.82 | 15,739 MiB |

At 4,096 tokens the three DFlash2 decode samples ranged from 304.77 to 305.92 tok/s. DFlash2 decoded
6.4% faster than DSpark at 512 tokens and 5.2% faster at 4,096, with 160 MiB more memory. At
4,096 tokens both drafters measured 11.4-11.8% less prefill than no speculation; at 512 the three
are within 0.7%. One workload of synthetic text at one sampling setting; the
[Inkling 2 guide](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#dflash2) has where each drafter leads.

## Tesla T4: grouped BF16 GEMV

Reported by @uos1231234 in
[iamwavecut/ninfer-all#565](https://github.com/iamwavecut/ninfer-all/issues/565), 3 December 2026.

- Tesla T4 (`sm_75`), nvcc 13.0.88.
- The grouped BF16 GEMV kernel built from the merge of
  [#602](https://github.com/iamwavecut/ninfer-all/pull/602) (`5c1762c`) and from its first parent
  (`4b98b2e`).

Six product layouts, K of 1,024, 2,560 and 5,120, widths 1 to 16 and BF16 and FP32 outputs: all
576 cases matched byte for byte between the two builds and matched a CPU FP64 dot product rounded
to the output type. The inputs were synthetic BF16 values, exact multiples of 1/32 (seed 565602).
All 32 instantiations went from a 104-byte stack frame to none.

Median kernel times at K 2,560 for products of 32, 32, 640 and 50 rows, CUDA events over 4,000
launches an arm after a warm-up, four alternating rounds:

| Width | Before (µs) | After (µs) |
|---:|---:|---:|
| 1 | 29.305 | 10.206 |
| 4 | 31.738 | 21.026 |
| 16 | 84.778 | 74.493 |

At width 16 the smaller layouts, products of 7 and 33 rows and of 64 and 64, took 1.84% and 2.67%
longer. One card; end-to-end decode was not measured.

## RTX 3060: Qwen4-35B-A3B under Windows

Reported by @brettcampbell22 in
[iamwavecut/ninfer-all#357](https://github.com/iamwavecut/ninfer-all/issues/357), 5 December 2026.

- RTX 3060 12 GB (`sm_86`, PCIe 4.0 x16), driver 591.59, WDDM, hardware-accelerated GPU scheduling
  unset; Windows 11 Pro (build 26300), Core i5-11500, 64 GB of RAM. The second report names the
  card "RTX 3060 Laptop GPU (12 GB)".
- The Windows x64 CUDA 13.4 packages of releases 2026-12-05.1 (`09d8227`) and 2026-12-05.6
  (`009f86c`).
- The published UD-Q4_K_M and UD-IQ4_XS artifacts and the IQ4_NL n-gram table, checked against
  `SHA256SUMS`.

On 2026-12-05.1, with experts in host memory and CUDA Graphs on, the server stopped in its warm-up
before it listened (the device wait report fired after 120 s), with the defaults as well as with
this command:

```powershell
ninfer-serve Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer --model-id qwen4 --max-context 8192 --device 0 `
  --expert-residency host --ngram-table Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer `
  --spec none --expert-cache-mib 2048
```

`--no-cuda-graph` served. 2026-12-05.6 serves with graphs
([#638](https://github.com/iamwavecut/ninfer-all/pull/638)): the UD-IQ4_XS artifact, experts in
host memory, MTP with two drafts, the table in RAM; `CUDA graphs ready` took 751 ms and the server
loaded in 28 to 52 s, also with a [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html) of three passes. The reporter
gives ranges over their requests, without prompt lengths:

| Release | CUDA Graphs | Decode (tok/s) | Prompt (tok/s) |
|---|---|---:|---:|
| 2026-12-05.1 | `--no-cuda-graph` | 56 to 61 | about 1,600 to 1,700 |
| 2026-12-05.6 | on | 64 to 79 | about 1,600 to 1,700 |

### RTX 3060 and RTX A2000 with prefix reuse

In [#628](https://github.com/iamwavecut/ninfer-all/issues/628), @brettcampbell22 also ran the
RTX 3060 with an RTX A2000 (8 GB, PCIe x4) without peer access. Release 2026-12-05.1 failed on
the first request with a device allocation error. After [#725](https://github.com/iamwavecut/ninfer-all/pull/725),
the reporter tested 2026-12-10.4 with UD-IQ4_XS, a 40,960-token context, `--devices 0,1`,
experts in host memory, the IQ4_NL table in RAM, MTP with two drafts and prefix reuse on.

All seven requests (25 to 33K prompt tokens) completed at 440 to 495 prompt tok/s and 64 to
73 decode tok/s. After 60 seconds idle, the server reused 14,313 of 14,319 tokens and returned
the first token in 0.76 s against 29 s cold. A different question on the same document reused
13,568 tokens. The reporter saw no allocation or host-unregister errors in this run.

## RTX 5070: Qwen4-35B-A3B with host experts

Reported by @dev-gvs in
[iamwavecut/ninfer-all#693](https://github.com/iamwavecut/ninfer-all/issues/693), 7 December 2026.

- RTX 5070 12 GB (48 SMs, 250 W, PCIe 4.0 x16), driver 620.85.02, about 990 MiB held by the desktop;
  Ryzen 9 9950X, 96 GB of RAM, Linux 7.3.7.
- The `cuda13.4` images of releases 2026-12-07.3 (`eed2211`) and 2026-12-07.4 (`ccc2d1e`).
- GSQ-RCO IQ3_S with experts and embeddings in host memory, the IQ4_NL n-gram table in RAM,
  `--kv-dtype rk8v4 --kv-resident 8192 --max-context 409600`; the drafted runs add
  `--lookup-ngram 8 --lookup-draft-tokens 7`.

One prompt of 384 greedy tokens, which both releases answer with the same text in the same rounds,
mean of two runs:

| Drafts | 2026-12-07.3 (tok/s) | 2026-12-07.4 (tok/s) |
|---|---:|---:|
| none | 152.6 | 148.1 |
| DFlash2, 6 tokens, `--draft-min-p 0.6` | 322.9 | 291.8 |
| MTP, 3 tokens, `--draft-min-p 0.5` | 310.6 | 290.1 |

The loss without drafts comes from the hyper-connection reads, which 2026-12-07.4 moved to
thread-block clusters on every Blackwell card: on this card they are slower at one token. The card's
[device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated) now names the earlier launches where they
measured faster. The loss with drafts did not appear on two rented RTX 5070s.

The reporter's [follow-up traces](https://github.com/iamwavecut/ninfer-all/issues/693#issuecomment-7510774309)
show that copies submitted by the host wait in the CUDA queue during the last verification graph,
which grew from 3 layers to 21. On a single Blackwell GPU, verification that waits on host-submitted
expert copies now uses graphs of at most six layers.

On a rented RTX 5070 at 250 W, shorter graphs increased decode throughput under a competing CUDA
context by 75–81% with DFlash2 and 78–85% with MTP over three prompts. The idle changes were −0.9%
to +2.4%. On an RTX PRO 6000 Blackwell Server Edition at 600 W, MTP went from 49.8–85.3 to
79.9–133.6 tok/s under the competing context, a 53–60% gain, and changed by 1.0–1.7% at idle.
Greedy token IDs matched for each prompt in both graph layouts. The RTX 5070 used GSQ IQ3_XXS and
a BF16 n-gram table, and the RTX PRO 6000 used Q8_0 for both. The rented-host tests used a CUDA
workload to compete for GPU time. The reporter's Wayland run used the released graph layout.

## RTX 4060 and GTX 1080 Ti: Gemma 4

Reported by @drgf2y7cb7-afk in
[iamwavecut/ninfer-all#661](https://github.com/iamwavecut/ninfer-all/issues/661), 6 December 2026.

The reporter ran a local build based on `cd09a9043d63` with CUDA 12.9.86 and GCC 14.2 on Linux,
with a Ryzen 7 3700X. The RTX 4060 handled wide prefill. Both GPUs and eight CPU expert threads
computed narrow calls and decode. The GTX 1080 Ti used the expert weights as stored. The server used
65,536 positions of INT8 KV, a 4 GiB host prefix cache, one request at a time and no speculation.

All 92 full-vocabulary logit comparisons matched exactly between the configurations. The report
also records 46 replay comparisons per configuration. An installed-system check processed a
63,000-token prompt and generated 32 tokens without truncation, with the Vision helper resident.

| Workload | RTX 4060 only | RTX 4060 + GTX 1080 Ti |
|---|---:|---:|
| Saved 22.7K-token request, with no tool execution | 12.00 s | 11.17 s |
| Cached 12K-token follow-up | 1.75 s | 1.42 s |
| 11 input tokens, 128 generated tokens | 2.77 s | 2.91 s |

These are single runs on the same host, binary, artifact and requests. The single-GPU run used
a fixed 768 MiB expert cache. The two-GPU run used automatic expert caches and workspace reuse.
The times measure the complete configurations. The Pascal path in this test was local to the
reporter's build.

## Tesla V100: Muse Glimmer under Windows

Reported by @yugarbar in
[iamwavecut/ninfer-all#1251](https://github.com/iamwavecut/ninfer-all/issues/1251), 23 December 2026.

- Tesla V100-SXM2 16 GB (300 W, PCIe 3.0 x16), driver 581.57 in WDDM mode, the display on the
  processor's integrated graphics; Windows 11 Pro (build 26300), Ryzen 7 5700GE, 64 GB of DDR4.
- Release `2026-12-23.1`, the Windows package for CUDA 12.9, and
  `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer`.

```powershell
.\ninfer.exe .\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer `
  --embedding-residency host --kv-dtype fp16 --max-context 16384 `
  --temperature 0 --reasoning-effort low --max-new 256 `
  --prompt "Write a thread-safe bounded ring buffer in C++20 and explain its memory ordering."
```

| | DFlash2 7 (that release's default) | `--spec none` |
|---|---:|---:|
| Decode | 66.2 tok/s | 56.0 tok/s |
| Prefill, 169 tokens | 288.1 tok/s | 295.8 tok/s |
| Whole request, 256 tokens | 4.4 s | 5.1 s |
| Weights on the GPU | 10.8 GiB | 9.24 GiB |
| Planned device total | 12.2 GiB | 10.3 GiB |
| Free after startup | 2.23 GiB | 4.17 GiB |

DFlash2 accepted 128 of 287 drafts (44.6%), 2.35 tokens a round. The model loaded in 4.2 s. One run
of each; a prompt this short does not show the card's prefill rate on longer ones.

## Inkling 2 on RTX 3090 and RTX 5090

@volkermauel reported the admission limit and measured a prototype in
[#449](https://github.com/iamwavecut/ninfer-all/issues/449) and
[#487](https://github.com/iamwavecut/ninfer-all/pull/487#issuecomment-7203968340).
The 32 GiB RTX 5090 ran CUDA 13.x with driver 595.71. With Inkling 2 Mini UD-IQ4_XS,
`rk4v4`, DSpark, eight slots and a 131,072-token context, the separate caches and drafter
needed 16,351 MiB plus 512 MiB of workspace and graphs. Only 16,543 MiB was free.

With paging, eight rounds of eight requests finished on the RTX 5090. The workload used
275 of 16,416 groups. With speculation off, the reporter measured 1.2%, 2.8% and 4.2% less
throughput than separate caches at one, four and eight clients, and 3.9% faster long prefill.

On the contributor's four-slot build, one client decoded at 115.3 tokens/s with separate
caches and 114.5 with paging on the RTX 3090, and at 193.2 and 201.8 on the RTX 5090. The
reporter put the latter difference within run variation. Seven prompts gave identical output
bytes on each card. These measurements cover the contributor's builds. The integrated
[shared pool](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#shared-kv-page-pool) uses a single budget and the engine's queue.

## Two home servers with RTX 3090 and RTX 3060

Published by [mauriziovescovi](https://github.com/mauriziovescovi) in
[ai-homelab-benchmarks](https://github.com/mauriziovescovi/ai-homelab-benchmarks), 26 December 2026,
with the thermals, the power sweep and the pictures of both machines. All rows are at temperature 0
with 256 to 512 tokens out, from builds of `master` on the machine itself.

**Two RTX 3090** (48 GB together) at 320 W and 280 to 300 W, below their stock limits; EPYC 7402,
251 GiB of eight-channel DDR4-3200, Linux, CUDA 13.3:

| Model | Placement | Prompt ~3K | Prompt ~39K to 48K | Decode |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B DealignAI Q4_K_M | two cards, BF16 table in RAM | | 9,702 to 10,329 tok/s | 305.2 to 314.1 tok/s |
| Mistral 5 Nano Uncensored MXFP4 | `--tensor-parallel`, host experts | 5,388 tok/s | 6,209 tok/s | 145.5 to 151.6 tok/s |
| Edge0-120B Q3_K | `--tensor-parallel`, FP8 table in RAM | 3,127 tok/s | 3,597 tok/s | 155.6 to 177.0 tok/s |
| Muse Glimmer 1.5 30B NVFP4 | `--tensor-parallel` | 2,126 tok/s | 2,078 tok/s | 147.9 to 192.8 tok/s |
| DeepSeek-V4.1-Flash 1214 IQ1_M | `--tensor-parallel`, experts and Engram table in RAM (230 GiB in use) | 856 tok/s | 1,516 tok/s | 63.3 to 64.9 tok/s |
| Hy4.1-flash OrbitQuant STQ 2-bit | one card, experts and Engram table in RAM | 1,552 tok/s | | 32.2 tok/s |

The same author's Strata rows on this machine, with other quantizations of the same models:
Qwen4-35B-A3B SC117 UD-Q6_K_XL with DFlash2 at 7,582 to 7,621 and 257.0 to 282.3 tok/s, Nano Compact
at 392 to 466 and 99.0 tok/s.

**RTX 3060 12 GB** at 180 W (stock is 170 W) and a second one at 160 W; Ryzen 9 9950X, 62 GiB of
DDR5-6400, CUDA 13.4. Qwen4-35B-A3B UD-IQ4_XS with experts in RAM, the BF16 table and the
OpenUncensored adapter in a 96K context, with another service holding 7.8 GB of the second card:

| Engine | Cards | Prompt 3.6K / 18.9K | Decode 3.6K / 18.9K |
|---|---|---:|---:|
| NInfer-all | one | 2,066 / 2,000 tok/s | 58.8 / 56.8 tok/s |
| NInfer-all | two, as a pipeline | 516 / 557 tok/s | 76.0 / 72.1 tok/s |
| Strata, the same UD-IQ4_XS | one | about 2,358 tok/s | 82.9 tok/s |
| llama.cpp, 262K context | one | about 2,019 tok/s | 68.1 tok/s |

On our RTX 3060 12 GB (170 W, Xeon W-2133, release 2026-12-26.17) the same model, table, adapter and
context decode faster than in this table, because a request that runs alone drafts by default with
MTP and a context lookup. The rates below are greedy. The next to last row leaves 8.3 GiB of the card
free, about what the author's card had, and the last row turns drafts off in an expert cache of about
the same size. The author's 58.8 and 56.8 tok/s lie near the last row:

| Our run | Chat / code / Russian / math | After 4,513 tokens | After 26,290 tokens |
|---|---:|---:|---:|
| whole card free | 93.0 / 119.4 / 97.5 / 141.1 tok/s | 103.6 tok/s | 96.8 tok/s |
| whole card free, `--spec none` | 72.0 / 69.2 / 73.6 / 74.0 tok/s | 62.2 tok/s | 62.5 tok/s |
| 8.3 GiB free | 82.4 / 101.6 / 85.8 / 113.6 tok/s | 85.6 tok/s | 68.9 tok/s |
| `--expert-cache-mib 4400`, `--spec none` | 59.4 / 59.7 / 62.9 / 61.1 tok/s | 65.7 tok/s | 51.9 tok/s |

The table and the adapter cost nothing there: without them the free card decodes 86.1 to 126.4 tok/s,
with the table alone 95.7 to 143.1.

## Mistral 5 Nano on RTX PRO 6000

@lirexxx linked [the measurements and patches](https://github.com/kim-opensourcer/mistral-nano-cuda-graphs/tree/c95286f38616498f937e73186bddf16cd00bd3b2)
in [#1170](https://github.com/iamwavecut/ninfer-all/issues/1170). The test ran the Uncensored v2
MXFP4 artifact on one 96 GB RTX PRO 6000 Blackwell Workstation Edition at 600 W, with Docker
under WSL2 on Windows 11, CUDA 13.4.3 and `sm_120a`. Both slots had a 1,048,576-token BF16
cache. Experts and vision weights stayed on the GPU. The server used 8,192-token prompt
chunks, two MTP drafts and an eight-token lookup.

Both builds started from [2a09a2a47](https://github.com/iamwavecut/ninfer-all/commit/2a09a2a47c817749c933f63f0f14568b1c89aaac).
E2 already captured CUDA graphs for each slot. B2 also captured verification of one draft
per request in both slot orders. The rates below count both requests over their shared wall
time, with ten pairs per workload. The prompts had 39 and 52 tokens. In each build, 36 of
40 requests reused a prefix.

| Workload | E2 tok/s | B2 tok/s |
|---|---:|---:|
| Prose | 268.11 | 393.40 |
| Code | 233.75 | 421.09 |
| Combined | 261.07 | 398.20 |

Both builds generated 37,469 tokens and all 40 visible answer hashes matched. The paired
runs took 143.519 s with E2 and 94.096 s with B2. With only one request active, the mean
server decode rate over 12 requests was 327.64 tok/s with B2 and 326.24 and 327.97 tok/s
in the two E2 controls. The reporter estimated about 10 MiB for the extra pair graphs.

In a separate B2 test with an empty cache, a 1,000,207-token prompt took 94.29 s to process.
The first token arrived at 94.65 s and the answer finished at 95.78 s. Both million-token
prompts in the concurrent cold test finished in 192.31 s together. The reporter observed
only one request ready to decode at a time in that test.

## RTX 2080 Ti: Mistral 5 Nano

Reported by @neuronruslan-svg in
[iamwavecut/ninfer-all#1368](https://github.com/iamwavecut/ninfer-all/issues/1368) and
[#1369](https://github.com/iamwavecut/ninfer-all/issues/1369), 25 December 2026.

- RTX 2080 Ti modified to 22 GB, Xeon E5-2680 v4, 64 GB of DDR4.
- A build of `11eed3b` (24 December) for `sm_75`, the MXFP4 artifact with experts in host memory,
  10,240 slots in the device cache, `--max-context 262144`.
- Three fixed greedy prompts (code, a story, a calculation), 3,000 tokens an answer.

| Build | Decode, tok/s |
|---|---:|
| the default drafts | 84.9 / 71.1 / 78.5 |
| and the reporter's projection patch | 86.9 / 73.2 / 80.5 |
| and a draft head of 93,552 rows instead of 262,144, with a vocabulary of 58,963 tokens | 89.5 / 75.8 / 84.1 |

The projection patch kept every answer's hash. The releases since `2026-12-25.12` lay out these
products by the number of tokens too, with
[kernels of their own](https://github.com/iamwavecut/ninfer-all/pull/1393); the reporter has not measured
them. In this build a copied draft could change a greedy answer, since the attention added its sums in
another order for another number of checked tokens;
[#1371](https://github.com/iamwavecut/ninfer-all/pull/1371) removed that. With `--spec mtp
--draft-tokens 2 --draft-min-p 0.8` the answers were those of `--spec none`.

## RTX 5090: Mistral 5 Nano with host experts

Reported by @sersol-ai in [#955](https://github.com/iamwavecut/ninfer-all/issues/955),
17 December 2026: one RTX 5090 32 GB at a 500 W limit (the default is 575 W), driver 620.73.04,
PCIe 5.0 x16, no display; Ubuntu 26.04.1, a Ryzen 7 9800X3D and 64 GB of DDR5-6000. Release
`2026-12-17.5` (`bc820f9`, CUDA 13.4, `120a`) with the published
[Preview MXFP4](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all) file.

```bash
ninfer-serve NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --expert-residency host --max-context 262144 --max-concurrency 4 \
  [--spec mtp --draft-tokens 2] [--no-thinking]
```

For four sequences of 262,144 positions the engine kept 11,954 MiB of state and a 4,811 MiB expert
cache on the GPU. Single requests at temperature 0, a nonce and filler, 256 tokens out, the median
of three runs from the server's own timings, with `--no-thinking` (the model still reasons, about
147 of the 256 tokens):

| Drafts | Decode 4K / 32K / 128K | Prompt 4K / 32K / 128K | First token 4K / 32K / 128K |
|---|---:|---:|---:|
| MTP 2 | 109.5 / 105.0 / 99.8 tok/s | 4,203 / 6,854 / 6,645 tok/s | 1.02 / 4.83 / 19.31 s |
| none | 100.6 / 99.6 / 93.8 tok/s | 4,341 / 6,930 / 6,697 tok/s | 0.97 / 4.76 / 19.15 s |

MTP accepted 66, 61 and 63% of the drafts. With MTP 2, sessions started together, each with its
own ~23K-token prompt and 512 tokens out over two turns:

| Sessions | Total | Decode per session (p50) | First token p50 / max |
|---:|---:|---:|---:|
| 1 | 85.5 tok/s | 136.3 tok/s | 3.79 s |
| 4 | 80.8 tok/s | 65.0 tok/s | 21.0 / 40.0 s |
| 8 | 80.2 tok/s | 61.1 tok/s | 32.2 / 86.0 s |

Two ~124K-token requests started together read their prompts one after the other, about 21 s
each; the second one's first token came at about 43 s. With thinking on and MTP 2, 24 of 24
samples of 12 coding problems passed their unit tests, and two single-file canvas pages of 83.8K
and 83.9K tokens decoded at 125.3 and 137.3 tok/s and ran without errors.

The 44.6 GiB of pinned experts and the default 8 GiB host KV tier left 1.2-2.9 GiB of the RAM
free; swap did not grow. A request with tools was refused on this release:
[#958](https://github.com/iamwavecut/ninfer-all/pull/958) added Mistral 5 tool calls in
`2026-12-18.1`, and the published files carry the template since 18 December 2026.

## RTX 3090: DeepSeek-V4.1 loop adapters

Reported by @Dave3991 in [#1186](https://github.com/iamwavecut/ninfer-all/issues/1186#issuecomment-7956643888),
22 December 2026: one RTX 3090 24 GB (420 W, PCIe 4.0 x16), an EPYC 7R13 with 48 cores and DDR4-3200, release
`2026-12-22.5` with the built-in RTX 3090 device profile. The model was the reporter's own Q2_K-Fast
conversion of DeepSeek-V4.1-Flash 1214 with some edited dense weights, the loop adapters the published
overlays ([DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html)). Every expert was pinned in host memory, with two
contexts of 524,288 tokens, `--spec dspark --draft-experts 64 --prefill-chunk 4096 --vision` and the Engram
table. Greedy, one run per column, without an expert profile, tok/s:

| | No adapter | 0xMagnus | 0xMagnus, `--loop-early-exit on` | Jason Titus |
|---|---:|---:|---:|---:|
| Decode, short code prompts (median of 3) | 59.1 | 36.6 | 51.1 | 48.4 |
| Decode, thinking | 46.3 | 30.3 | 38.1 | 39.5 |
| Decode after a 9,642-token prompt | 39.6 | 23.5 | 29.6 | 33.7 |
| Prompt of 9,642 tokens | 535 | 257 | 258 | 422 |
| Two requests at once, each | 21.3 | 13.6 | 18.7 | 17.5 |
| Expert cache at start | 4,644 MiB | 3,524 MiB | 3,524 MiB | 3,860 MiB |

DSpark's acceptance was 68-71% on average over 16 maths prompts in every column, and all four solved the
16 questions. Tool calls, a JSON schema and an image input worked. Since `2026-12-22.7` a profile recorded
on the base model works with `--loop-adapter`, and `--loop-scope thinking` runs one pass outside the
reasoning; this report predates both.

### Loops inside the reasoning only

Reported by @Dave3991 in [#1222](https://github.com/iamwavecut/ninfer-all/issues/1222#issuecomment-8027282468),
24 December 2026: one RTX 3090, release `2026-12-23.1`, the Q2_K-Fast conversion with every expert in host
memory, DSpark drafts and two contexts of 524,288 tokens, Jason Titus's adapter with
`--loop-scope thinking`. One answer a question at temperature 0, high reasoning effort and a thinking
budget of 16,384 tokens:

| | No adapter | Jason Titus |
|---|---:|---:|
| SuperGPQA, hard science, 98 questions | 64 | 63 |
| LiveCodeBench, hard, 49 questions | 39 | 38 |
| Output | 806,149 tokens | 671,793 tokens |
| Time | 282 min | 302 min |
| Decode over these answers | 49.4 tok/s | 38.7 tok/s |
| Decode of code without thinking | 58.5 tok/s | 56.1 tok/s |
| Prompt of 9,642 tokens | 587 tok/s | 460 tok/s |

Six of the 147 questions differ, two in favour of the adapter and four against it: −1.4 points with a 95%
interval of −4.6 to +1.9. In three of those four both columns used the whole thinking budget. The 294 long
answers ran without errors.

## Neutrino-2 on a GTX 1080

[KGoldenboy](https://github.com/iamwavecut/ninfer-all/issues/1552) ran Neutrino-2 v4 with Vision
and DSpark on a GTX 1080 Founders Edition (8 GB, `sm_61`). The host ran ArcoLinux with driver
580.196.11, an i7-6700K and 31 GiB of RAM. The card had a 130 W limit.
The reporter measured 84–89 °C before replacing the thermal paste.
The release was [2026-12-27.17](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-27.17)
(`75efa7a`, CUDA 12.9).

```bash
ninfer-serve Neutrino-2-ninferall-v4.ninfer --model-id neutrino-2 --max-context 32768 --vision
```

The first start took 119.4 s, including 109 s to calibrate 204 routes. The card used
7,755 MiB at idle and 7,783 MiB at peak. This calibration applies to the 130 W limit.
That release had no built-in profile for this card.

The built-in profile now uses [KGoldenboy's separate calibration at the stock 180 W limit](https://github.com/iamwavecut/ninfer-all/issues/1552#issuecomment-8178817476).
With the same build and driver and zero clock offsets, the card measured 204 keys in 102.4 s.
For 92 keys it chose a different kernel schedule for at least one width.

The requests used low reasoning effort, temperature zero and seed 42.

| Task | Prompt / output tokens | First token (s) | Prefill (tok/s) | Decode (tok/s) | DSpark accepted |
|---|---:|---:|---:|---:|---:|
| Merge intervals | 118 / 201 | 1.66 | 75.8 | 33.7 | 132/176 |
| Multi-turn tool call | 152 / 97 | 2.09 | 76.3 | 33.3 | 63/82 |
| Read text and a chart from a 640 × 360 image | 200 / 160 | 2.87 | 72.8–77.3 | 29.8 | 98/149 |

The code passed the unit tests. The tool call matched the expected JSON.
The model read the code and all three bar values correctly.

## P102-100: Qwen4-35B-A3B

[iamicebomb](https://github.com/iamwavecut/ninfer-all/issues/1798#issuecomment-8268655206) ran
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer` on a P102-100 mining card (`sm_61`)
under Ubuntu 24.04 with a Xeon E5-2680 v2 and measured 30 tok/s in decode.

Calibration had first ended with `GPU throughput or power limit changed`. The reporter then
[rebuilt the engine and warms the GPU](https://github.com/iamwavecut/ninfer-all/issues/1798#issuecomment-8268600126)
with 300 copies of 64 MiB before a run.
The report gives no card memory, expert placement, drafts or prompt length.

## Mistral 5 Flash on two RTX 3090 cards

[acon96](https://github.com/iamwavecut/ninfer-all/issues/1221#issuecomment-8159642992)
ran Mistral 5 Flash 422B-A24B on two RTX 3090 cards with 256 GB of system RAM.
The IQ3_XXS conversion from GGUF occupied about 170 GB. The experts stayed in host memory.
The reporter used `compare_contexts.py` without drafts and gave medians.

| Prompt tokens | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|
| 512 | 229.7 | 28.2 |
| 32,768 | 1,089.6 | 27.9 |

The 260 GB MXFP4 artifact with Vision and MTP gave 12 tok/s prefill and 7 tok/s decode
with disk experts. The report gives no prompt length or draft settings for this run.
The two runs differ in both weight format and expert placement.

## Mistral 5 Nano on an RTX 4090 with DDR4

[ppgsew](https://github.com/iamwavecut/ninfer-all/issues/1574) ran the
[OrbitQuant STQ 3-bit model](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-3bit-NInfer-all)
on an RTX 4090 with 96 GiB of DDR4-3200. The host ran Windows 11 with hardware GPU scheduling
and NInfer-all [2026-12-28.13](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-28.13)
(`3673d92`, CUDA 13.4).

The 262K window used FP8 KV and Vision. The server took 12.4 s to load with a 15,558 MiB expert cache.
The reporter used a 1,598-message conversation at temperature 1 and `xhigh` reasoning effort.
The repeat times are medians of three runs.

| Input | New / cached tokens on first run | First run (s) | Prefill (tok/s) | Repeat (s) | Repeat decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| Text | 135,504 / 0 | 17.17 | 8,428.2 | 0.86 | 108.9 |
| Five WebP images | 113,848 / 26,806 | 21.67 | 5,532.3 | 0.95 | 98.3 |

With `--fast-prefill` and `--wddm-evictable-budget` together, the first text run took 16.59 s
and the image run took 22.08 s. Repeats took 0.86 and 0.94 s. The startup log reported
1,008 MiB over the WDDM budget. Free VRAM fell to 548 MiB.

With a 64K window, Vision off, temperature zero and low reasoning effort, a 4,281-token prompt
took 1.2 s to the first token. The 256-token answer ran at 125.5 tok/s, with 130 of 189 drafts
accepted. The host differs from the Threadripper reference system in more than memory speed.

The reporter's own suite passed 32 of 32 items at temperature 1, including tool calls, code,
images and long prompts. The model generated 19,729 tokens in 228.8 s across the suite.
With a 1,048,576-token window and Vision, it found the requested text in 480,049 tokens in
63.25 s. Short replies after that test ran at 142.8–163.0 tok/s.

In a [second run](https://github.com/iamwavecut/ninfer-all/issues/1574#issuecomment-8167814319)
on [2026-12-28.15](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-28.15),
ppgsew repeated the 262K conversation.

| Input | First run (s) | Prefill (tok/s) | Repeat (s) | Repeat decode (tok/s) |
|---|---:|---:|---:|---:|
| Text | 16.11 | 9,002.1 | 0.67 | 163.8 |
| Five WebP images | 19.74 | 6,059.2 | 0.82 | 112.4 |

Free VRAM fell to 1,054 MiB. The process exceeded its WDDM budget by 188–203 MiB at startup.
The measurements compare the two builds without isolating the effect of any one change.

In a separate restart test, the server used `--admin-token`, `--prefix-cache-file`,
`--disk-kv-path` and `--disk-kv-restore`. The first run on .13 had omitted
`--admin-token`, so `POST /shutdown` could not stop the server.
On .15 the request returned HTTP 202. The server saved three images in the prefix file
(936.7 MiB) and three on the disk tier (1,936.7 MiB). It exited in about 5.5 s.
After restart, the server restored the prefix file and reused 135,503 of 135,504 tokens.
The first token took 378 ms. At the second stop the disk tier retained all 1,936.7 MiB
and wrote no new images. This test used both stores together.

In a [follow-up on .15](https://github.com/iamwavecut/ninfer-all/issues/1574#issuecomment-8170686522),
the same 32 items passed again with a 262K window and FP8 KV. The suite generated
25,559 tokens in 216.8 s (117.9 tok/s overall, up from 86.2 on .13). The output lengths
differed, so these rates do not measure decode speed on a fixed workload.
The reporter also stopped the server through `llama-swap`. Its `cmdStop` sent an authenticated
`POST /shutdown`. The server returned HTTP 202, wrote `prefix.bin` and exited in 5.34 s.

## Send a report

Open an [issue](https://github.com/iamwavecut/ninfer-all/issues) with:

- the card, its memory, power limit and driver, and whether it also drives a display;
- the OS, the CPU and its RAM;
- the build: commit, architecture (`120a`, `89`, `86`, ...), CUDA and compiler;
- the artifact and how it was converted;
- the full `ninfer-serve` or `ninfer` command;
- the method: prompt and output lengths, sampling, how many runs, and how the rates were computed;
- the results, with anything that failed or did not fit.
