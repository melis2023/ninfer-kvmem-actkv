# Qwen results

Compare Qwen3.8 dense weights, loop adapters and Qwen3.6 MoE.
For the current release in its default settings, see [Qwen3.8-27B on each GPU](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen38-27b).

[Compare measurement methods](https://iamwavecut.github.io/ninfer-all/docs/performance.html#measurement-methods) · [GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards)

## Qwen3.8-27B

The official [`groupwise-int` artifact](https://huggingface.co/neroued/Qwen3.8-27B-NInfer).

### Decode by depth

Server, one request. On the 24 GB cards each KV format runs at the largest window DFlash2 fits
beside it, for every drafter; `rk4v4-e8` without a drafter runs the full window. A dash: past the
window.

| Card | KV | Drafter | Window | VRAM | short chat | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | `rk4v4` | none | 262,144 | 21.8 GiB | 89.6 | 89.5 | 88.0 | 85.9 | 83.2 | 78.0 | 73.7 | 69.9 |
| RTX PRO 6000 | `rk4v4` | DFlash2 5 | 262,144 | 24.0 GiB | 219.9 | 189.4 | 179.6 | 183.7 | 154.0 | 142.4 | 166.4 | 116.1 |
| RTX PRO 6000 | `rk4v4` | MTP 3 | 262,144 | 22.5 GiB | 186.4 | 164.5 | 169.6 | 149.0 | 161.0 | 143.4 | 142.9 | 128.7 |
| RTX PRO 6000 | `rk4v4-e8` | none | 262,144 | 21.8 GiB | 89.7 | 89.5 | 88.0 | 85.9 | 83.2 | 78.1 | 73.8 | 70.0 |
| RTX PRO 6000 | `rk4v4-e8` | DFlash2 5 | 262,144 | 24.0 GiB | 222.7 | 184.6 | 171.7 | 214.9 | 148.5 | 142.2 | 150.3 | 121.6 |
| RTX PRO 6000 | `rk8v4` | none | 262,144 | 23.8 GiB | 89.6 | 89.4 | 88.0 | 84.9 | 81.1 | 74.5 | 69.1 | 64.4 |
| RTX PRO 6000 | `rk8v4` | DFlash2 5 | 262,144 | 26.0 GiB | 219.1 | 195.9 | 186.0 | 217.2 | 156.9 | 160.2 | 164.5 | 120.9 |
| RTX PRO 6000 | `rk8v4` | MTP 3 | 262,144 | 24.6 GiB | 187.5 | 154.3 | 172.4 | 176.4 | 164.2 | 135.8 | 129.6 | 120.4 |
| RTX 5090 | `rk4v4` | none | 262,144 | 21.6 GiB | 91.9 | 91.7 | 90.2 | 88.1 | 85.3 | 80.0 | 75.4 | 71.6 |
| RTX 5090 | `rk4v4` | DFlash2 5 | 262,144 | 23.8 GiB | 214.9 | 193.9 | 197.2 | 204.7 | 151.8 | 129.7 | 136.0 | 116.1 |
| RTX 5090 | `rk4v4` | MTP 3 | 262,144 | 22.3 GiB | 182.7 | 153.4 | 158.9 | 171.8 | 165.7 | 140.8 | 132.6 | 129.0 |
| RTX 5090 | `rk4v4-e8` | none | 262,144 | 21.6 GiB | 91.5 | 91.3 | 90.2 | 87.8 | 84.9 | 79.7 | 75.2 | 71.3 |
| RTX 5090 | `rk4v4-e8` | DFlash2 5 | 262,144 | 23.8 GiB | 220.3 | 165.0 | 176.0 | 202.2 | 147.0 | 147.9 | 128.7 | 128.8 |
| RTX 5090 | `rk8v4` | none | 262,144 | 23.6 GiB | 92.0 | 91.7 | 90.2 | 87.1 | 83.3 | 76.5 | 71.0 | 66.2 |
| RTX 5090 | `rk8v4` | DFlash2 5 | 262,144 | 25.8 GiB | 221.0 | 186.7 | 204.6 | 205.9 | 157.8 | 152.7 | 134.0 | 129.8 |
| RTX 5090 | `rk8v4` | MTP 3 | 262,144 | 24.4 GiB | 184.7 | 153.7 | 169.8 | 180.1 | 140.5 | 130.3 | 130.5 | 114.0 |
| RTX 4090 | `rk4v4` | none | 245,760 | 21.3 GiB | 54.7 | 54.6 | 53.9 | 52.4 | 50.7 | 47.5 | 44.8 | — |
| RTX 4090 | `rk4v4` | DFlash2 5 | 245,760 | 23.5 GiB | 137.8 | 108.4 | 115.3 | 142.7 | 93.8 | 86.4 | 80.4 | — |
| RTX 4090 | `rk4v4` | MTP 3 | 245,760 | 21.9 GiB | 108.9 | 93.5 | 102.0 | 105.3 | 92.8 | 85.0 | 83.3 | — |
| RTX 4090 | `rk4v4-e8` | none | 262,144 | 21.5 GiB | 54.7 | 54.6 | 54.0 | 52.4 | 50.7 | 47.5 | 44.8 | 40.6 |
| RTX 4090 | `rk8v4` | none | 167,936 | 21.2 GiB | 54.8 | 54.7 | 54.0 | 52.0 | 49.7 | 45.6 | — | — |
| RTX 4090 | `rk8v4` | DFlash2 5 | 167,936 | 23.5 GiB | 138.1 | 127.1 | 129.8 | 140.3 | 102.2 | 90.9 | — | — |
| RTX 4090 | `rk8v4` | MTP 3 | 167,936 | 21.9 GiB | 109.0 | 102.6 | 101.7 | 108.5 | 94.9 | 77.3 | — | — |
| RTX 3090 | `rk4v4` | none | 258,048 | 21.3 GiB | 48.0 | 47.9 | 47.1 | 45.0 | 42.3 | 38.0 | 34.4 | — |
| RTX 3090 | `rk4v4` | DFlash2 5 | 258,048 | 23.6 GiB | 115.9 | 88.5 | 86.1 | 93.2 | 70.6 | 60.5 | 54.1 | — |
| RTX 3090 | `rk4v4` | MTP 3 | 258,048 | 22.0 GiB | 95.9 | 79.0 | 88.1 | 89.4 | 77.5 | 66.3 | 61.5 | — |
| RTX 3090 | `rk4v4-e8` | none | 262,144 | 21.4 GiB | 48.0 | 47.9 | 47.1 | 45.2 | 42.5 | 38.3 | 34.7 | 32.0 |
| RTX 3090 | `rk8v4` | none | 176,128 | 21.3 GiB | 48.2 | 48.0 | 47.2 | 45.1 | 42.6 | 38.4 | — | — |
| RTX 3090 | `rk8v4` | DFlash2 5 | 176,128 | 23.5 GiB | 117.1 | 101.4 | 101.3 | 110.8 | 78.7 | 72.6 | — | — |
| RTX 3090 | `rk8v4` | MTP 3 | 176,128 | 22.0 GiB | 97.2 | 90.6 | 90.5 | 83.6 | 83.9 | 60.9 | — | — |

### Prompt time by depth

| Card | KV | Drafter | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | `rk4v4` | none | 0.30 | 1.87 | 7.9 | 17.2 | 40.5 | 70.0 | 104.9 |
| RTX PRO 6000 | `rk4v4` | DFlash2 5 | 0.31 | 1.88 | 7.9 | 17.3 | 40.9 | 70.5 | 105.6 |
| RTX PRO 6000 | `rk4v4` | MTP 3 | 0.31 | 1.87 | 7.8 | 17.2 | 40.6 | 70.1 | 105.0 |
| RTX PRO 6000 | `rk4v4-e8` | none | 0.30 | 1.87 | 7.8 | 17.1 | 40.3 | 69.4 | 104.0 |
| RTX PRO 6000 | `rk4v4-e8` | DFlash2 5 | 0.31 | 1.88 | 7.9 | 17.2 | 40.6 | 69.9 | 104.5 |
| RTX PRO 6000 | `rk8v4` | none | 0.30 | 1.86 | 7.7 | 16.9 | 39.4 | 67.7 | 100.8 |
| RTX PRO 6000 | `rk8v4` | DFlash2 5 | 0.31 | 1.87 | 7.8 | 17.0 | 39.7 | 68.3 | 101.7 |
| RTX PRO 6000 | `rk8v4` | MTP 3 | 0.30 | 1.86 | 7.8 | 16.9 | 39.6 | 68.1 | 101.5 |
| RTX 5090 | `rk4v4` | none | 0.34 | 2.04 | 8.5 | 18.4 | 43.0 | 73.8 | 110.4 |
| RTX 5090 | `rk4v4` | DFlash2 5 | 0.34 | 2.06 | 8.6 | 18.6 | 43.4 | 74.4 | 111.6 |
| RTX 5090 | `rk4v4` | MTP 3 | 0.34 | 2.07 | 8.6 | 18.7 | 43.6 | 74.8 | 111.7 |
| RTX 5090 | `rk4v4-e8` | none | 0.34 | 2.05 | 8.5 | 18.5 | 43.0 | 73.7 | 109.8 |
| RTX 5090 | `rk4v4-e8` | DFlash2 5 | 0.34 | 2.07 | 8.6 | 18.7 | 43.4 | 74.1 | 110.4 |
| RTX 5090 | `rk8v4` | none | 0.33 | 2.03 | 8.4 | 18.2 | 42.1 | 71.9 | 107.0 |
| RTX 5090 | `rk8v4` | DFlash2 5 | 0.34 | 2.05 | 8.5 | 18.3 | 42.4 | 72.4 | 107.7 |
| RTX 5090 | `rk8v4` | MTP 3 | 0.33 | 2.03 | 8.4 | 18.2 | 42.2 | 72.0 | 107.1 |
| RTX 4090 | `rk4v4` | none | 0.56 | 3.24 | 13.1 | 27.8 | 63.0 | 106.0 | — |
| RTX 4090 | `rk4v4` | DFlash2 5 | 0.57 | 3.27 | 13.2 | 28.1 | 63.5 | 106.7 | — |
| RTX 4090 | `rk4v4` | MTP 3 | 0.57 | 3.25 | 13.1 | 27.9 | 63.2 | 106.2 | — |
| RTX 4090 | `rk4v4-e8` | none | 0.56 | 3.23 | 13.1 | 27.7 | 62.6 | 105.0 | 154.1 |
| RTX 4090 | `rk8v4` | none | 0.56 | 3.23 | 13.0 | 27.6 | 62.2 | — | — |
| RTX 4090 | `rk8v4` | DFlash2 5 | 0.57 | 3.26 | 13.2 | 27.8 | 62.7 | — | — |
| RTX 4090 | `rk8v4` | MTP 3 | 0.57 | 3.24 | 13.1 | 27.6 | 62.3 | — | — |
| RTX 3090 | `rk4v4` | none | 1.15 | 5.63 | 23.2 | 50.2 | 118.3 | 203.4 | — |
| RTX 3090 | `rk4v4` | DFlash2 5 | 1.17 | 5.73 | 23.6 | 51.0 | 119.4 | 205.2 | — |
| RTX 3090 | `rk4v4` | MTP 3 | 1.17 | 5.68 | 23.3 | 50.3 | 118.6 | 203.9 | — |
| RTX 3090 | `rk4v4-e8` | none | 1.15 | 5.62 | 23.1 | 50.0 | 117.3 | 201.4 | 300.9 |
| RTX 3090 | `rk8v4` | none | 1.14 | 5.61 | 23.1 | 49.9 | 116.4 | — | — |
| RTX 3090 | `rk8v4` | DFlash2 5 | 1.17 | 5.73 | 23.4 | 50.6 | 117.7 | — | — |
| RTX 3090 | `rk8v4` | MTP 3 | 1.16 | 5.65 | 23.1 | 49.9 | 117.0 | — | — |

### Draft acceptance

| Card | KV | Drafter | short chat | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | `rk4v4` | DFlash2 5 | 0.44 (3.18) | 0.36 (2.75) | 0.33 (2.66) | 0.37 (2.85) | 0.30 (2.47) | 0.30 (2.48) | 0.42 (3.11) | 0.26 (2.31) |
| RTX PRO 6000 | `rk4v4` | MTP 3 | 0.60 (2.78) | 0.49 (2.46) | 0.54 (2.62) | 0.45 (2.34) | 0.54 (2.62) | 0.50 (2.49) | 0.54 (2.61) | 0.50 (2.48) |
| RTX PRO 6000 | `rk4v4-e8` | DFlash2 5 | 0.45 (3.21) | 0.34 (2.70) | 0.31 (2.54) | 0.47 (3.33) | 0.28 (2.38) | 0.29 (2.47) | 0.36 (2.78) | 0.28 (2.40) |
| RTX PRO 6000 | `rk8v4` | DFlash2 5 | 0.44 (3.16) | 0.37 (2.84) | 0.35 (2.77) | 0.47 (3.37) | 0.30 (2.51) | 0.35 (2.75) | 0.41 (3.04) | 0.28 (2.38) |
| RTX PRO 6000 | `rk8v4` | MTP 3 | 0.60 (2.80) | 0.44 (2.31) | 0.54 (2.62) | 0.60 (2.85) | 0.57 (2.74) | 0.48 (2.45) | 0.49 (2.46) | 0.48 (2.44) |
| RTX 5090 | `rk4v4` | DFlash2 5 | 0.42 (3.10) | 0.37 (2.81) | 0.38 (2.91) | 0.43 (3.17) | 0.29 (2.44) | 0.25 (2.26) | 0.31 (2.55) | 0.27 (2.34) |
| RTX 5090 | `rk4v4` | MTP 3 | 0.58 (2.71) | 0.44 (2.31) | 0.48 (2.43) | 0.57 (2.69) | 0.57 (2.68) | 0.48 (2.44) | 0.48 (2.44) | 0.51 (2.51) |
| RTX 5090 | `rk4v4-e8` | DFlash2 5 | 0.44 (3.19) | 0.28 (2.40) | 0.32 (2.61) | 0.43 (3.15) | 0.28 (2.37) | 0.32 (2.58) | 0.29 (2.42) | 0.32 (2.58) |
| RTX 5090 | `rk8v4` | DFlash2 5 | 0.44 (3.19) | 0.34 (2.71) | 0.41 (3.05) | 0.43 (3.15) | 0.31 (2.53) | 0.33 (2.63) | 0.30 (2.46) | 0.31 (2.56) |
| RTX 5090 | `rk8v4` | MTP 3 | 0.59 (2.75) | 0.44 (2.32) | 0.53 (2.57) | 0.61 (2.81) | 0.44 (2.30) | 0.44 (2.30) | 0.49 (2.46) | 0.44 (2.32) |
| RTX 4090 | `rk4v4` | DFlash2 5 | 0.44 (3.15) | 0.30 (2.51) | 0.34 (2.71) | 0.49 (3.47) | 0.27 (2.36) | 0.28 (2.37) | 0.28 (2.37) | — |
| RTX 4090 | `rk4v4` | MTP 3 | 0.57 (2.69) | 0.45 (2.36) | 0.53 (2.62) | 0.59 (2.79) | 0.50 (2.48) | 0.48 (2.45) | 0.52 (2.56) | — |
| RTX 4090 | `rk8v4` | DFlash2 5 | 0.44 (3.16) | 0.39 (2.95) | 0.41 (3.05) | 0.48 (3.40) | 0.32 (2.56) | 0.30 (2.48) | — | — |
| RTX 4090 | `rk8v4` | MTP 3 | 0.57 (2.68) | 0.52 (2.57) | 0.52 (2.55) | 0.61 (2.80) | 0.53 (2.56) | 0.42 (2.29) | — | — |
| RTX 3090 | `rk4v4` | DFlash2 5 | 0.45 (3.24) | 0.30 (2.51) | 0.30 (2.51) | 0.38 (2.86) | 0.27 (2.35) | 0.26 (2.31) | 0.27 (2.35) | — |
| RTX 3090 | `rk4v4` | MTP 3 | 0.58 (2.73) | 0.42 (2.26) | 0.53 (2.60) | 0.59 (2.75) | 0.53 (2.57) | 0.50 (2.50) | 0.54 (2.61) | — |
| RTX 3090 | `rk8v4` | DFlash2 5 | 0.46 (3.27) | 0.38 (2.86) | 0.39 (2.92) | 0.48 (3.39) | 0.32 (2.57) | 0.34 (2.68) | — | — |
| RTX 3090 | `rk8v4` | MTP 3 | 0.59 (2.76) | 0.53 (2.59) | 0.55 (2.65) | 0.52 (2.55) | 0.58 (2.74) | 0.42 (2.25) | — | — |

### Best draft count

This sweep uses the official weights and the Bonsai 2 method, with a 262,144-token window on the RTX 5090 and 139,264 on the 24 GB cards. For IQ3_S, see the [separate results](#qwen38-27b-gsq-rco-iq3_s).

| Card | No drafter: short chat / 32,768 / 131,072 | Drafter | Short chat | 32,768 | 131,072 |
|---|---|---|---|---|---|
| RTX 5090 | 91.6 / 86.7 / 76.3 | MTP | 3: 184.2 (0.59) | 5: 183.3 (0.50) | 4: 134.2 (0.40) |
| RTX 5090 | 91.6 / 86.7 / 76.3 | DFlash2 | 7: 236.2 (0.36) | 6: 226.0 (0.43) | 4: 164.0 (0.44) |
| RTX 4090 | 54.8 / 52.0 / 45.6 | MTP | 4: 113.5 (0.52) | 3: 114.7 (0.66) | 3: 80.3 (0.45) |
| RTX 4090 | 54.8 / 52.0 / 45.6 | DFlash2 | 7: 148.8 (0.35) | 7: 151.9 (0.39) | 7: 102.3 (0.27) |
| RTX 3090 | 47.9 / 44.8 / 38.1 | MTP | 3: 95.9 (0.58) | 3: 93.2 (0.63) | 3: 68.5 (0.51) |
| RTX 3090 | 47.9 / 44.8 / 38.1 | DFlash2 | 7: 117.5 (0.37) | 6: 109.3 (0.41) | 4: 79.0 (0.45) |

### Engine and CLI rates

Engine, `rk8v4`, the mean of three runs after one warm-up; tok/s:

| Card | Prompt 512 | Prompt 2,048 | Decode 128 | MTP 3, 512-token prompt |
|---|---:|---:|---:|---:|
| RTX 3090 | 1,807 | 1,771 | 48.8 | 78.6 (0.32, 1.95) |
| TITAN RTX | 775 | 793 | 29.8 | 35.3 (0.34, 2.02) |

On the Tesla V100 the weights fit only with `--embedding-q4 --lm-head-q4` (14.7 GiB) or
`--lm-head-q6` (15.0 GiB); the CLI then decodes 30.4 tok/s.

### KV formats on Qwen3.8-27B

One RTX 3090. Perplexity is `ninfer-perplexity --quick` on `ninfer-ppl-1m-v1` (context 4,096, stride 2,048,
261,167 scored tokens). Decode is 128 steps after a prompt of that depth without a drafter, the
mean of two runs, on a card capped at 315 W of its 350 W default:

| KV format | Bytes per token | Perplexity | Change against `bf16` | Decode at 4,096 | at 16,384 | at 32,768 |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` | 65,536 | 4.342517 | — | 36.58 | 34.34 | 31.93 |
| `int8` | 33,792 | 4.342425 | −0.002% | 35.31 | 34.34 | 33.63 |
| `fp8` | 33,024 | 4.344724 | +0.051% | 35.05 | 33.09 | 30.34 |
| `rk8v4` | 26,112 | 4.346413 | +0.090% | 35.65 | 34.73 | 33.17 |
| `k8v4` | 25,728 | 4.347258 | +0.109% | 34.22 | 31.83 | 28.90 |
| `nvfp4` | 18,432 | 4.352201 | +0.223% | 35.37 | 32.78 | 29.86 |
| `rk4v4` | 17,920 | +0.214% against `int8` | | within 1% of `rk8v4` | | |

The `rk4v4` row was measured in a later session (`int8` 4.343155 there) and is stated against that
session's `int8`. A simulation of `rk2v4-e8`'s keys on Qwen3.8-27B cost +3.08%.
[Context and memory](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory) turns these into recommendations.

### Drafters by concurrency

One RTX 3090, INT8 KV, thinking off, greedy; aggregate decode tok/s through the server, decode
time from the request log:

| Requests at once | MTP 3 | DFlash2 7 | Tokens per round, MTP / DFlash2 |
|---:|---:|---:|---|
| 1 | 135.0 | 187.1 | 3.51 / 5.57 |
| 2 | 238.2 | 313.5 | 3.51 / 5.82 |
| 4 | 387.4 | 406.2 | 3.54 / 5.63 |
| 8 | 522.8 | does not fit | 3.53 / — |

Speculation pays because a multi-column round costs about one sweep of the weights; batching
amortizes that sweep already, so the lead shrinks as requests are added while acceptance holds.
DFlash2's draft weights and its refusal of `--lm-head-q6` stop it at eight lanes and cost it about
65K tokens of context against MTP on a 24 GB card. Over a reasoning, a code and a summarization
prompt seven drafts were best on average, but the reasoning prompt kept improving to twelve while
summarization fell off there.

### DSpine on Qwen3.8-27B

Tencent's DSpine drafter ([converted](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all),
Q8) beside the official artifact on one RTX 5090 at its 575 W default: the CLI with a 16,384-token
window and `bf16` KV, thinking off, one greedy request per configuration; decode tok/s, with the
tokens a round in parentheses. The Python answer continues a 1,024-token Python prompt, the English
one an English prose prompt.

| Answer | No drafts | MTP 3 | DFlash2 7 | DFlash2 15 | DSpine 7 | DSpine 11 | DSpine 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python, 1,024 tokens | 90.7 | 251.8 (3.37) | 322.0 (4.55) | 405.1 (6.72) | 325.7 (4.92) | 421.5 (7.31) | 473.4 (8.38) |
| English, 1,024 tokens | 90.4 | 182.7 (2.45) | 187.8 (2.67) | 163.4 (2.73) | 172.9 (2.62) | 149.3 (2.60) | 156.0 (2.76) |
| code, 400 tokens | 90.3 | 232.3 (3.12) | 297.8 (4.20) | 292.7 (4.81) | 278.1 (4.20) | 251.1 (4.37) | 284.7 (4.99) |
| prose, 269 tokens | 90.3 | 185.2 (2.49) | 184.9 (2.61) | 150.4 (2.47) | 167.7 (2.54) | 151.8 (2.61) | 146.7 (2.56) |

On the long Python answer DSpine with 15 drafts keeps 8.38 tokens a round against DFlash2's 6.72 and
decodes 1.17 times as fast as DFlash2's best count. On the short code answer and on prose DSpine's
best count stays 4% and 9% behind DFlash2 7, at nearly the same tokens a round: a round of seven
drafts takes 15.2 ms of kernel time against DFlash2's 14.2 ms (Nsight Systems, the difference
between 608- and 96-token runs of the Python answer). The Q8 projection kernels account for the gap,
2.92 ms a round against 1.96 ms: DSpine's five layers with 17,408-wide MLPs, and its candidates from
the full 248,320-row head where DFlash2 reads its 131,072-row proposal head. Past eight drafts the
target's verification costs about 2 ms more a round with either drafter, so 15 drafts pay only where
most of them are kept. The BF16 drafter (`dspine_bf16`) keeps the same tokens a round as the Q8 one
and decoded 254.1 and 155.3 tok/s on the code and prose answers at seven drafts. A sampled prose
answer (temperature 0.7, seed 1) decoded 90.5 tok/s without drafts, 210.2 with DFlash2 7 and 171.7
with DSpine 7. After startup the Q8 drafter leaves 2.7 GiB less free than no drafter (DFlash2 2.5
GiB, MTP 0.8 GiB), and the full 262,144-token window still fits with `rk4v4` and `rk8v4`. A
verification's width changes floating-point results, as [the CLI guide](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)
describes; DSpine and DFlash2 rounds of the same width gave the same tokens on the Python, code and
prose answers, and on the English one at seven drafts.

### DSpine under the model card's conditions

The same drafter and artifact through `ninfer-serve` on one RTX 5090 at its 600 W default
(2026-11-13), as Tencent's model card measures it: reasoning effort `xhigh`, at most 2,048 new
tokens, prompts from GSM8K, MATH-500, HumanEval, MBPP and MT-Bench (two a dataset for one request
at a time, eight for eight at once), `bf16` KV, no copy rounds (`--ngram-draft-tokens 0`), the
full head unless a row names the proposal head (`--lm-head-draft`). Aggregate tok/s over the
client's wall time, round time from the request log, and tokens a round (τ) overall and per
dataset:

| Requests, temperature | Drafter | tok/s | Round | τ | GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, 0 | DFlash2 7 | 298.3 | 14.06 ms | 4.36 | 5.27 | 5.29 | 3.84 | 4.15 | 4.35 |
| 1, 0 | DFlash2 15 | 299.2 | 16.40 ms | 5.10 | 6.30 | 6.11 | 4.36 | 4.97 | 5.22 |
| 1, 0 | DSpine 7, proposal head | 294.8 | 14.24 ms | 4.36 | 5.52 | 5.04 | 3.87 | 4.13 | 4.47 |
| 1, 0 | DSpine 15 | 303.3 | 17.21 ms | 5.43 | 7.20 | 5.96 | 4.64 | 5.80 | 5.67 |
| 1, 0 | DSpine 15, proposal head | 296.7 | 16.65 ms | 5.14 | 6.54 | 5.88 | 4.31 | 5.51 | 5.36 |
| 8, 0 | none | 457.8 | | | | | | | |
| 8, 0 | DFlash2 7 | 629.1 | 45.14 ms | 4.46 | 4.93 | 5.14 | 4.42 | 4.37 | 3.94 |
| 8, 0 | DFlash2 15 | 520.1 | 57.63 ms | 4.93 | 5.75 | 6.32 | 4.85 | 4.70 | 4.15 |
| 8, 0 | DSpine 7 | 604.9 | 46.97 ms | 4.47 | 5.22 | 5.01 | 4.42 | 4.48 | 3.81 |
| 8, 0 | DSpine 7, proposal head | 597.2 | 46.12 ms | 4.38 | 5.07 | 4.94 | 4.33 | 4.39 | 3.78 |
| 8, 0 | DSpine 15 | 480.1 | 59.42 ms | 4.86 | 6.45 | 6.25 | 5.05 | 4.63 | 3.86 |
| 8, 0 | DSpine 15, proposal head | 486.9 | 59.07 ms | 4.78 | 6.32 | 6.24 | 4.96 | 4.41 | 3.76 |
| 8, 1 | none | 459.8 | | | | | | | |
| 8, 1 | DFlash2 7 | 575.0 | 44.34 ms | 4.05 | 4.86 | 5.22 | 4.09 | 3.85 | 3.52 |
| 8, 1 | DSpine 7, proposal head | 556.8 | 44.43 ms | 4.02 | 4.82 | 4.67 | 4.13 | 3.82 | 3.25 |
| 8, 1 | DSpine 15, proposal head | 466.7 | 59.23 ms | 4.43 | 5.60 | 5.41 | 4.66 | 4.03 | 3.72 |

DSpine 15 keeps 7.20 tokens a round on GSM8K at temperature 0, the card's figure; the card's
MATH-500, HumanEval, MBPP and MT-Bench figures (6.49, 5.71, 6.14, 4.48) come from its full
datasets on the BF16 model under SGLang, these from two to eight prompts each on the groupwise-int
artifact. The card compares DSpine's block of 16 with DFlash2's of 8, and most of its gain is that
width: at 15 drafts each, DSpine keeps 5.43 tokens a round against DFlash2's 5.10 for one request
(DFlash2 through the proposal head; 5.14 for DSpine there) and 4.86 against 4.93 for eight. On the
RTX 5090 a round of 15 drafts costs 2.3 ms more than one of seven for one request and 12.5 ms more
for eight, whose verification of 128 columns is bound by compute (a Q4 [34816, 5120] projection
takes 65.5 µs at 8 columns and 81.9 µs at 16 in graph replay), so seven drafts decode 1.26 times as
fast as 15 at eight requests. At temperature 1 the drafters keep 0.91-0.93 times their greedy
tokens a round, the ratio the card reports. A run of eight requests ends on its slowest answers,
so its aggregate tok/s varies with the longest one; the round times compare the drafters more
closely. The fused layer routes and the one-pass candidate head ([DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html)) cut
the 15-draft round from 17.44 to 17.21 ms for one request and from 61.17 to 59.42 ms for eight.
The proposal head keeps fewer tokens a round for DSpine (5.43 against 5.14 for one request), which
its 3% shorter round does not repay, so the automatic head stays the full one for DSpine.
With [`--adaptive-mtp`](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp) each round drafts 15 or seven: eight requests at
temperature 0 decode 561.0 tok/s for DSpine and 601.1 for DFlash2, between the two fixed widths.

### MTP draft count by content

One RTX 3090, `rk4v4` KV with `--lm-head-q6 --embedding-q4 --gdn-state-fp16`, greedy, 512
generated tokens, one stream; decode tok/s with tokens per round in brackets:

| `--draft-tokens` | edit code (copies the prompt) | write new code | explain a concept | short story |
|---:|---:|---:|---:|---:|
| none | 47.3 | 47.5 | 47.5 | 47.6 |
| 3 | 141.9 (3.9) | 118.2 (3.3) | 102.1 (2.8) | 77.1 (2.1) |
| 5 | 177.7 (5.7) | 124.8 (4.0) | 95.6 (3.1) | 75.1 (2.4) |
| 7 | 226.0 (7.4) | 130.6 (4.3) | 103.9 (3.4) | 67.7 (2.2) |
| 9 | 226.4 (8.8) | 129.9 (5.0) | 91.3 (3.5) | 56.3 (2.2) |
| 15 | 262.6 (12.5) | 114.7 (5.4) | 75.1 (3.5) | 47.6 (2.2) |

Each round verifies K+1 columns and runs K draft steps whether or not the drafts survive, so a
larger K pays only where the head keeps guessing right ([choosing a draft
count](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#choosing-a-draft-count)).

### Several requests at once

The same server runs as for Bonsai 2, total generated tok/s:

| Card | Drafter | 1 | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | none | 88.8 | 172.6 | 327.9 | 569.8 |
| RTX PRO 6000 | MTP 3 | 154.4 | 300.9 | 515.8 | 739.3 |
| RTX PRO 6000 | DFlash2 5 | 176.1 | 319.4 | 473.7 | 534.6 |
| RTX 5090 | none | 91.0 | 172.0 | 324.7 | 569.1 |
| RTX 5090 | MTP 3 | 160.6 | 299.0 | 490.0 | 690.0 |
| RTX 5090 | DFlash2 5 | 171.6 | 311.1 | 430.9 | 469.4 |
| RTX 4090 | none | 54.3 | 105.6 | 198.4 | 356.7 |
| RTX 4090 | MTP 3 | 92.8 | 174.9 | 300.3 | 442.2 |
| RTX 4090 | DFlash2 5 | 107.7 | 185.1 | 295.2 | |
| RTX 3090 | none | 48.1 | 91.9 | 172.2 | 290.2 |
| RTX 3090 | MTP 3 | 88.2 | 154.8 | 238.4 | 328.9 |
| RTX 3090 | DFlash2 5 | 89.1 | 155.4 | 206.0 | |

### Drafts with several slots

With `--max-concurrency` 2 to 8 on Volta or newer cards the 27B drafts with its MTP block without
`--spec`: one to three drafts a request, chosen each round by measured times, and copies of up to 15
tokens. Total generated tok/s under a steady load with eight slots, answers of 300 tokens at
temperature 1 and an 8,192-token context, December 24, 2026; `--spec none` → the default:

| Card | Text | 1 client | 2 | 4 | 6 | 8 |
|---|---|---:|---:|---:|---:|---:|
| RTX 5090 | chat | 91.0 → 172.7 | 170.8 → 325.2 | 326.6 → 555.1 | 460.4 → 636.4 | 578.6 → 750.9 |
| | code | 91.1 → 238.3 | 170.8 → 431.7 | 326.7 → 737.5 | 460.4 → 837.1 | 578.6 → 969.8 |
| | file edits | 86.9 → 663.7 | 169.2 → 945.4 | 327.2 → 1,114.8 | 462.8 → 1,123.1 | 572.2 → 1,407.3 |
| RTX 4090 | chat | 54.1 → 104.8 | 105.1 → 205.0 | 198.4 → 321.5 | 281.5 → 431.4 | 356.0 → 467.2 |
| | code | 54.2 → 144.1 | 105.1 → 267.5 | 198.1 → 431.6 | 281.5 → 570.1 | 356.0 → 614.6 |
| | file edits | 52.6 → 392.4 | 98.8 → 603.2 | 198.4 → 736.0 | 280.6 → 778.7 | 357.1 → 894.4 |
| RTX 3090, 350 W | chat | 47.4 → 90.7 | 89.6 → 158.2 | 168.2 → 247.2 | 233.2 → 288.6 | 284.2 → 340.4 |
| | code | 47.4 → 122.3 | 89.3 → 211.3 | 168.5 → 332.4 | 233.1 → 392.2 | 284.2 → 441.4 |
| | file edits | 43.2 → 285.5 | 81.9 → 439.7 | 165.1 → 445.4 | 234.4 → 487.6 | 285.8 → 593.8 |
| RTX A5000, 230 W | chat | 38.2 → 65.5 | 66.4 → 119.7 | 125.1 → 177.9 | 173.2 → 216.4 | 215.5 → 249.5 |
| | code | 37.2 → 91.1 | 66.1 → 160.1 | 125.3 → 246.4 | 173.2 → 287.9 | 215.5 → 326.6 |
| | file edits | 33.3 → 192.0 | 58.1 → 335.9 | 120.2 → 346.2 | 168.8 → 372.4 | 211.2 → 418.5 |
| Quadro RTX 6000, thermally throttled | chat | 26.2 → 28.5 | 44.2 → 43.5 | 55.7 → 66.1 | 65.9 → 75.3 | 84.2 → 97.9 |
| | code | 26.0 → 34.2 | 39.7 → 56.9 | 51.7 → 73.1 | 63.5 → 88.6 | 81.5 → 101.4 |
| | file edits | 24.8 → 74.9 | 33.8 → 89.7 | 53.3 → 98.9 | 64.3 → 136.3 | 81.5 → 181.1 |

A Tesla V100 32 GB with four slots, bursts of equal requests, chat / code: one client 16.2 / 16.2 →
31.9 / 43.5, two 31.6 / 31.6 → 58.7 / 77.1, four 61.8 / 61.8 → 92.8 / 122.8.

What it costs with eight slots: the CUDA graphs are ready 1.0 s later on the RTX 5090, 1.2 s on the
RTX 4090, 2.2 s on the RTX 3090, 2.3 s on the A5000 and 7.6 s on the Quadro, and the automatic KV pool
holds 171,328 tokens instead of 201,856, 50,496 instead of 76,224, 53,120 instead of 79,040, 52,608
instead of 78,464 and 27,712 instead of 52,928. Those builds kept 10 MiB for a class of graphs on
Ampere and Ada. The 16 MiB that newer drivers need take about 2,600 tokens more: Qwen3.8-27B
GSQ-RCO IQ3_S on an RTX 3090 holds 118,400 tokens with drafts and 144,128 without. `--spec none`
gives both back.

### Drafts over several GPUs

Layers divided over the cards (`--devices 0,1`) and heads and rows divided within every layer
(`--devices 0,1 --tensor-parallel`) draft without `--spec` as the oldest of the cards does alone. Two
RTX PRO 4000 Blackwell (24 GB, 145 W, PCIe 4.0 x16, peer access), the 2026-12-26.3 package, four
greedy requests of up to 256 tokens in turn, decode tok/s without drafts → with the drafts that run by
default, December 26, 2026:

| Model | Division | chat | code | file edit | table |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B GSQ-RCO IQ3_S | `--tensor-parallel` | 86.8 → 147.4 | 86.7 → 159.4 | 78.6 → 189.2 | 86.5 → 213.3 |
| | layers | 47.2 → 103.6 | 51.7 → 112.2 | 46.8 → 128.0 | 51.4 → 161.0 |
| Qwen3.6-35B-A3B NVFP4 | layers | 211.6 → 329.4 | 211.5 → 337.1 | 211.1 → 402.2 | 211.5 → 358.9 |
| | layers, `--expert-residency host` | 194.3 → 278.9 | 195.3 → 306.2 | 191.3 → 375.5 | 191.3 → 336.8 |
| | layers, `--expert-residency disk` | 194.4 → 218.9 | 195.6 → 273.6 | 194.8 → 365.6 | 193.2 → 330.7 |

One card of the pair decodes the 27B at 92.8, 102.7, 147.7 and 123.0 with its default drafts. The 27B
takes five DFlash2 drafts, which led three MTP drafts by 1 to 16% with `--tensor-parallel` and by 12 to
27% over layers; the 35B-A3B takes three MTP drafts. With `--tensor-parallel --max-concurrency 8
--kv-dtype int8`, one, two, four and eight clients that each send three prompts got 145.6, 222.4,
373.9 and 462.6 tokens a second together, prompts included, against 78.0, 137.6, 234.0 and 329.0;
over layers 98.8, 141.5, 246.7 and 327.8 against 47.0, 88.3, 150.8 and 206.4.
As on one card, a drafted answer of these two models can part from the plain one where two tokens
nearly tie. The expert banks of the NVFP4 35B-A3B have no tensor-parallel division.

In the two rows with experts in host memory or on disk the caches of the two cards, 8.8 GiB each, hold
every expert. With `--expert-cache-mib 3000`, 1.5 GiB a card or about a sixth of the experts, the
drafts still pay: 101.3, 103.6, 87.0 and 96.1 → 113.3, 119.0, 100.0 and 110.3 tok/s from host memory,
and 61.0, 61.9, 53.4 and 58.9 → 72.0, 75.8, 63.4 and 68.9 from disk with the file in the page cache.

### Up to 64 requests at once

Server with `--max-concurrency 64 --kv-dtype rk8v4` and the hybrid cache's automatic KV capacity,
`tools/bench/serve_load.py --profile chat`: N short-chat requests of 256 tokens arrive together,
EOS ignored. tok/s while all N decode at once (`steady_tps`); without drafts unless the Drafter
column names one. Rounds of more than eight requests run without a CUDA graph. The RTX 3090
pair has no peer access ([tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism)).

| Card | Model | Drafter | `--max-context` | 8 | 16 | 32 | 48 | 64 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | Qwen3.8-27B | none | 2,048 | 607.3 | 980.3 | 1,233.5 | 1,276.0 | 1,401.4 |
| RTX 5090 | Qwen3.8-27B | MTP 3 | 2,048 | 898.5 | 986.7 | 1,229.1 | 1,264.5 | 1,388.6 |
| RTX 5090 | Ternary Bonsai 2 27B | none | 4,096 | 1,080.3 | 1,646.2 | 1,780.6 | 1,839.9 | 1,982.9 |
| RTX 3090 | Ternary Bonsai 2 27B | none | 2,048 | 549.9 | 753.2 | 862.2 | 891.8 | 903.5 |
| 2x RTX 3090, `--tensor-parallel` | Ternary Bonsai 2 27B | none | 2,048 | 597.3 | 795.4 | 915.1 | 954.4 | 1,055.8 |

With MTP 3 the same server decodes 207.7 tok/s for one request and 697.7 for four (92.0 and 335.6
without drafts, 207.6 and 712.8 with MTP 3 at `--max-concurrency 8`). Past eight requests a round
runs without drafts plus the MTP layer over each request's token: 46.1 ms at 64 requests against
45.6 ms without drafts, 0.9% fewer tok/s at 64 and at 48. That start, with the token table on
the device, held 54,272 tokens of KV against 173,760 without drafts: the table's 1.3 GiB, MTP's
0.8 GiB of weights and the CUDA graphs and workspace of its rounds of up to eight requests. With MTP
the server now keeps the table in host memory past eight requests (`--embedding-residency auto`):
on another RTX 5090 (575 W) such a start held 106,368 tokens against 57,728 with the table on the
device, and decoded 210.8, 883.9 and 1,369.7 tok/s for 1, 8 and 64 requests against 200.1, 877.9
and 1,374.2 (November 28, one run each).

Qwen3.8-27B's Q4 gate and up projection runs its small-T kernel up to 64 columns: 186 µs against 319
µs for the 64-by-128 tile at 64 columns on the RTX 5090, 432 µs against 782 µs on the RTX 3090. On
the RTX 3090 single launches of 64 columns lose to two launches of 32 columns and the rest; its
profile routes 33 to 56 columns to schedules of 40, 48 and 56 columns, which read the weights once
for a round of up to that many requests and split K as the 32-column schedule does. Bonsai 2 then
decodes 878.4 tok/s at 40 requests, 891.8 at 48 and 923.8 at 56 against 780.4, 840.1 and 849.3 on
two launches (November 28, one run each; 64 requests keep the two launches, 903.5). The other cards'
profiles choose among these schedules, the 64-column ones and the two launches by calibration, at
each card's default power limit. On an RTX 5090 (575 W) whose profile had routed 33 to 64 columns to
64-column schedules, Bonsai 2 at `--max-context 4096` decoded 1,774.4, 1,800.1, 1,857.0 and 1,935.0
tok/s at 40, 48, 56 and 64 requests with the calibrated routes against 1,707.6, 1,789.2, 1,858.9 and
1,933.8 with the 64-column ones (November 28, one run each; two more runs with the calibrated routes
stayed within 0.4%). At 64 requests a Qwen3.8-27B round on the RTX 5090 takes 45.7 ms: recurrent
state 11.5 ms, gate and up 11.3 ms, down 11.1 ms. `--max-concurrency auto --max-context 4096` admits
29 Qwen3.8-27B requests on the RTX 3090 (552.1 tok/s with 29 streams) and 60 on the RTX 5090
(1,111.1 tok/s with 60), 63 Bonsai 2 requests on the RTX 3090 (891.4 tok/s): each request holds
146.8 MiB of recurrent state and 102.0 MiB of KV.

### RTX PRO 6000 against RTX 5090, October 2026

The PRO 6000's server rows measured again next to an RTX 5090 (600 W boards), build `796f98500`,
CUDA 13.1; decode tok/s, prompt time in seconds, acceptance in brackets:

| Model, KV, drafter, request | RTX PRO 6000, September | RTX PRO 6000, October | RTX 5090, October |
|---|---:|---:|---:|
| Bonsai 2, `rk8v4`, none, short chat | 167.5 | 167.7 | 170.4 |
| Bonsai 2, `rk8v4`, DFlash2 7, short chat | 381 | 378.8 | 372.1 |
| Bonsai 2, `rk8v4`, MTP 3, short chat | 314.7 | 313.9 | 321.2 |
| Bonsai 2, `rk8v4`, none, prompt of 261,120 tokens | 78.3 s | 75.0 s | 76.7 s |
| Bonsai 2, `rk8v4`, none, decode after it | 96.4 | 96.7 | 99.0 |
| Bonsai 2, `rk4v4`, MTP 3, decode after it | 217.9 (0.56) | 220.9 (0.56) | 194.8 (0.46) |
| Bonsai 2, `rk8v4`, MTP 3, decode after it | 210.5 (0.60) | 186.4 (0.49) | 207.6 (0.57) |
| Bonsai 2, `rk8v4`, MTP 3, eight requests at once | 1,155.3 | 1,159.6 | 1,081.5 |
| Qwen3.8, `rk8v4`, none, short chat | 89.6 | 90.0 | 92.1 |
| Qwen3.8, `rk8v4`, DFlash2 7, short chat | 237 | 238.5 | 233.5 |
| Qwen3.8, `rk8v4`, MTP 3, eight requests at once | 739.3 | 749.5 | 709.9 |

The single-request ranking in October varied by KV format and draft acceptance. Both cards
have 1.79 TB/s of memory bandwidth. The PRO 6000 led on the 261K prompt and at eight requests.
The [December tests](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#compare-gpus-without-drafts) use the Server Edition, INT8 KV and one request.

## Qwen3.8-27B GSQ-RCO IQ3_S

[Compare IQ3_S with INT8 KV at each GPU’s default power limit](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#qwen38-27b) at 512 and 32,768 prompt tokens.
In the [GeForce sweep](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#qwen38-iq3_s-draft-settings), the fastest setting for an individual
Python answer was DFlash2 7 in all four cases. It led the three-task median only on the RTX 5090
at 512 tokens.

The [3.5-bit GGUF release](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all),
10.9 GiB of weights.

### Server

The earlier test used `rk8v4` and one request. Each pair shows IQ3_S / the official artifact on the same card in the same sitting (RTX 3090
at 420 W and RTX 4090 at 450 W with a 176,128-token window, RTX 5090 at 450 W with 262,144).
The official DFlash2 run on the RTX 4090 used 167,936 tokens.
The Tesla V100 ran IQ3_S alone with a 65,536-token window (16,384 for DFlash2).

| Measure | RTX 5090 | RTX 4090 | RTX 3090 | Tesla V100 |
|---|---:|---:|---:|---:|
| short chat, no drafter, tok/s | 107.5 / 88.1 | 70.6 / 55.0 | 59.9 / 40.3 | 45.5 |
| short chat, MTP 3, tok/s | 221.4 / 178.1 | 146.4 / 109.3 | 108.7 / 82.7 | 77.0 (0.58, 2.72) |
| short chat, DFlash2 5, tok/s | 226.5 / 222.5 | 169.4 / 141.3 | 115.6 / 109.2 | 65.3 (0.46, 3.28) |
| decode after 32,768 tokens, no drafter, tok/s | 100.3 / 83.2 | 66.0 / 52.2 | 50.4 / 38.4 | 42.5 |
| prompt time, 32,768 tokens, s | 8.6 / 9.3 | 9.3 / 12.8 | 20.5 / 22.2 | 38.9 |

On the V100, decode after 1,024 and 8,192 tokens is 45.4 and 44.9 tok/s without a drafter, 65.0
and 64.3 with MTP 3 (64.2 after 32,768) and 53.4 and 53.1 with DFlash2 5; prompt time is 1.18 s at
1,024 tokens and 8.3 s at 8,192.

Users' measurements are in the [field reports](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html): an RTX 5070 Ti
from 1.2K to 104K prompt tokens against llama.cpp, RTX 4090s serving long Qwen Code and agent
sessions with DFlash2 and MTP, and Qwen3.8-27B NVFP4 with tensor parallelism over two and four
RTX 5060 Ti.

### Drafter choice

Without `--spec`, one request on Ampere or newer cards drafts with DFlash2 5 beside the copy
proposals `--spec dflash2` gives, on Volta with DFlash2 7 ([rates](#drafts-on-volta)). Turing, and a GGUF such as IQ3_S on Volta
([above](#server)), draft with MTP 3 ([engine rates](#engine-and-cli-rates-1)). One RTX 3090 at its stock 350 W,
`ninfer-serve`, a 16,384-token window, 512 tokens each of code, prose, arithmetic and a file edit
with thinking off, December 18, 2026; tok/s, greedy and at the model's sampling (seed 7):

| `--spec` | greedy: code / prose / math / edit | sampled: code / prose / math / edit |
|---|---|---|
| `none` | 59.8 / 59.8 / 59.8 / 59.6 | 60.2 / 60.2 / 60.1 / 60.0 |
| `mtp --draft-tokens 3` | 128.3 / 103.0 / 138.8 / 162.2 | 124.4 / 104.5 / 139.0 / 160.7 |
| `mtp --draft-tokens 4` | 130.5 / 101.1 / 144.7 / 176.1 | 124.0 / 95.6 / 146.8 / 172.3 |
| `dflash2 --draft-tokens 4` | 136.8 / 104.4 / 159.1 / 141.0 | 141.5 / 107.1 / 159.7 / 135.5 |
| `dflash2 --draft-tokens 5` | 139.0 / 134.8 / 165.7 / 171.4 | 137.8 / 101.8 / 158.9 / 128.9 |
| `dflash2 --draft-tokens 6` | 133.1 / 123.5 / 169.8 / 140.2 | 143.5 / 93.9 / 167.9 / 126.5 |
| `dflash2 --draft-tokens 7` | 122.4 / 79.7 / 161.7 / 125.6 | 123.6 / 79.4 / 181.1 / 162.6 |
| `dflash2 --draft-tokens 7 --ngram-draft-tokens 0` | 122.6 / 79.9 / 170.6 / 145.3 | 123.6 / 79.4 / 170.5 / 114.9 |
| `dflash2 --draft-tokens 4 --adaptive-mtp` | 135.6 / 103.6 / 158.1 / 168.0 | 140.3 / 99.5 / 157.2 / 137.1 |
| `dflash2 --draft-tokens 7 --adaptive-mtp` | 121.8 / 103.4 / 158.4 / 140.3 | 136.7 / 100.9 / 179.4 / 160.5 |

Repeated runs gave every greedy row and every fixed-width sampled row within 0.5%.
A sampled text changes with the drafts a round keeps, so its rows compare different texts: summed
over the four prompts, the seeds 7, 11 and 23 gave 530.0, 543.3 and 515.5 tok/s with five drafts,
541.9, 569.2 and 562.7 with `--draft-tokens 6 --adaptive-mtp` (greedy 585.1 against 609.5) and
521.7, 534.8 and 509.4 with `--draft-tokens 5 --adaptive-mtp` (greedy 599.7). An adaptive round's
width follows its timing, so its sampled text also changes from run to run: the seed 7 summed
577.5, 511.7 and 505.8 in three runs of `--draft-tokens 7 --adaptive-mtp` (513.7 and 521.3 with
the seeds 11 and 23).

On Turing DFlash2 wins on code and reasoning and loses on prose, 2% less in the geometric mean. One Quadro RTX 6000 at its stock
260 W with the
[HauhauCS DFlash2 artifact](https://huggingface.co/WaveCut/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-DFlash2-NInfer-all),
CUDA 13.4, the CLI at an 8,192-token window with greedy decoding and thinking off, 256 tokens a reply
(64 after a 4,115-token document), December 22, 2026; decode tok/s, both rows with the same text
except for the code:

| `--spec` | code | reasoning | story | document |
|---|---:|---:|---:|---:|
| `mtp --draft-tokens 3` | 59.3 | 65.8 | 39.4 | 41.5 |
| `dflash2 --draft-tokens 5` | 67.4 | 76.6 | 30.8 | 37.0 |

#### Drafts on Volta

One Tesla V100-SXM2 32 GB at its stock 300 W, the same artifact, texts and settings, CUDA 12.9,
December 22, 2026; decode tok/s of one run (second runs of three texts were within 1%):

| `--spec` | code | reasoning | story | document | arithmetic | list |
|---|---:|---:|---:|---:|---:|---:|
| `none` | 16.2 | 16.3 | 16.3 | — | — | — |
| `mtp --draft-tokens 3` | 43.8 | 51.8 | 29.8 | 30.1 | 43.0 | 35.1 |
| `dflash2 --draft-tokens 5` | 51.4 | 69.6 | 26.4 | 27.5 | 55.9 | 41.2 |
| `dflash2 --draft-tokens 6` | 56.5 | 74.7 | 29.0 | 26.8 | 58.4 | 40.1 |
| `dflash2 --draft-tokens 7` | 62.0 | 86.4 | 29.2 | 28.1 | 60.7 | 39.8 |

Seven drafts are 23% faster than MTP 3 in the geometric mean and 2 to 7% slower on the story and the
document. A round of the story takes 82 ms with seven drafts, 80 with four and 75 with MTP 3. The replies to reasoning, the document and the list are the same text in every row.

DFlash2's 2.5 GiB of weights leave the KV less memory: on the RTX 3090 the artifact kept 124,928
tokens of BF16 KV beside DFlash2, 149,120 beside the MTP block and 178,368 without drafts. A
`--max-context` window that does not fit beside DFlash2 loads with MTP 3, and one that does not
fit beside the block loads without drafts.

### Engine and CLI rates

Prompt and decode in tok/s:

| Card | Method, KV | Prompt 512 | Prompt 2,048 | Long prompt | Decode | Decode after the long prompt |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | engine, `rk8v4` | 1,826 | 1,877 | | 59.2 | |
| TITAN RTX | engine, `rk8v4` | 757 | 772 | 701 (16,384); 598 (65,536) | 34.8 | 33.1; 33.4 |
| Tesla V100 | engine, `bf16` | 944 | 1,044 | 914 (16,384) | 45.3 | 42.6 |
| Tesla V100 | llama.cpp, F16 KV | 768 | 792 | | 36.6 | 31.2 |
| RTX 3060 | CLI, `int8` | | | 567 (2,273) | 25.8 | |

With MTP 3 the engine decodes 79.1 tok/s on the RTX 3090 and 41.6 on the TITAN RTX (both 0.29,
1.87); with DFlash2 3 the TITAN RTX decodes 32.5 (0.18, 1.52).

A Quadro RTX 6000 at 260 W reads a 4,115-token document through the CLI at 861 tok/s from Q4 and Q5
weights (1,180 with `--prefill-cublas`) and at 812 from the
[NVFP4 artifact](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer), and decodes 29.5 and 18.4
tok/s without drafts. A Tesla V100 at 300 W reads it at 917 to 925 tok/s from the NVFP4 artifact and
decodes 13.4 tok/s without drafts and 40.4 (code), 24.3 (a story) and 27.3 (the document) with MTP 3
(December 22, 2026).

### Quality

WikiText-2 test, disjoint 2,048-token windows, BF16 KV: 7.071 ([GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#measurements)),
7.0703 on the Tesla V100; the official artifact 7.286.

## Qwen3.8-27B MXFP8

The [MXFP8 tune](https://huggingface.co/WaveCut/Qwen3.8-27B-MXFP8-CRACK-NInfer-all), 17 GiB: too
large for 16 GB. On the TITAN RTX (engine, `rk8v4`) it prompts at 810 tok/s (512 tokens) and 832
(2,048) and decodes at 30.9.

## Qwen3.5 9B, 4B, 2B and 0.8B

Unsloth's UD-Q4_K_XL files with their MTP blocks, [converted](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#qwen35-9b-4b-2b-and-08b)
with `qwen3_8_27b_gguf`. One RTX 3060 (12 GB, 170 W), CLI, BF16 KV, a 70,000-token context, 256 greedy
tokens after a document of 4,066 or 64,020 tokens, tok/s, December 25, 2026:

| Model | File, GiB | Prompt, 4K / 64K | Decode, 4K / 64K | With three MTP drafts, 4K / 64K | GPU memory left |
|---|---:|---:|---:|---:|---:|
| 9B | 5.97 | 2,240 / 1,640 | 55.5 / 41.9 | 109.8 / 73.2 | 3.1 GiB |
| 4B | 2.98 | 3,820 / 2,340 | 95.1 / 61.0 | 163.4 / 95.4 | 6.1 GiB |
| 2B | 1.48 | 8,640 / 6,070 | 198.0 / 137.8 | 283.6 / 200.3 | 9.1 GiB |
| 0.8B | 0.60 | 15,200 / 8,680 | 369.5 / 204.3 | 414.1 / 257.8 | 9.9 GiB |

The last column is what the runs with drafts left free. Drafting speed depends on the text: another
build's answers to the same prompts gave 0.8B 459 / 272 tok/s and 2B 268 / 181. Without `--spec` these
models draft with three MTP drafts too.

Over six windows of 1,023 tokens of an English article, NInfer and llama.cpp b13710 give the same
GGUFs these nats a token: 1.9471 and 1.9533 (9B), 2.1305 and 2.1261 (4B), 2.2895 and 2.2897 (2B),
2.6015 and 2.6042 (0.8B). The largest difference of one window is 0.030, 0.010, 0.006 and 0.007.
Each size named the shape and the colors of a test picture.

Unsloth's IQ4_NL and IQ4_XS files of the 9B (5.24 and 5.08 GiB converted) on the RTX 3060 of 8 GB,
whose memory bus is a third narrower (128 bits, 170 W), with an 8,192-token context, tok/s, December
26, 2026. One request reads 4,066 tokens first; four and eight requests answer short questions, and
their columns count all of them together:

| File | No drafts | Three MTP drafts | Four requests, no drafts | Eight requests, no drafts |
|---|---:|---:|---:|---:|
| IQ4_NL | 44.5 | 89.2 | 156.6 | 259.3 |
| IQ4_XS | 48.1 | 85.9 | 148.0 | 245.5 |

A GTX 1070 (8 GB, 151 W, PCIe 3.0 x16) runs the 4B UD-Q4_K_XL file without its MTP block. The server reads a
1,600-token prompt at 861 tok/s and writes 41.5 tok/s for one request without drafts, with BF16 KV and an
8,192-token context, December 31, 2026.

## Looped Qwen3.8-27B

Jason Titus's [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html) (three passes over layers 24-39 with LoopCD) on each base,
one RTX 4090 (450 W), November 30, 2026. CLI, the code prompt of [the guide](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#drafting),
384 tokens, decode in tok/s:

| Base with the overlay | `T = 1` | `T = 3` | MTP 3, `T = 3` | DFlash2 7, `T = 3` |
|---|---:|---:|---:|---:|
| Official Qwen3.8-27B | 54.2 | 35.0 | 100.2 | 167.2 |
| Qwen3.8-27B GSQ-RCO IQ3_S | 70.3 | 44.5 | 121.4 | 171.4 |
| Ternary Bonsai 2.5 PTQ1_0 | 123.6 | 73.1 | 152.1 | |
| Ternary Bonsai 2.5 PQ2_0 | 105.6 | 64.3 | 162.7 | |
| Ternary Bonsai 2 | 105.6 | 64.3 | 169.6 | 252.7 |

Prompts through `ninfer-serve` after a warm-up request: the official artifact reads 2,278 tokens at
2,706 tok/s at `T = 1` and 1,672 at `T = 3`, Bonsai 2.5 PTQ1_0 at 4,709 and 2,840. Draft counts,
two cards, the RTX PRO 6000 and AIME 2025 are in [the guide's measurements](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#measurements).

## Qwen3.6-35B-A3B

- **One RTX 3090** (capped at 315 W, the official `groupwise-int` artifact, 19.6 GiB of weights),
  decode tok/s without a drafter at 4,096 / 16,384 / 32,768 tokens of context, the mean of two
  runs: `rk8v4` 175.15 / 168.50 / 158.47, `int8` 171.76 / 165.02 / 154.88, `bf16` 166.16 / 156.00 /
  142.99, `fp8` 166.01 / 148.82 / 132.00, `nvfp4` 169.04 / 151.81 / 131.75, `k8v4` 165.66 / 143.58 /
  122.78 ([configuration calculator](https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html)).
- **Two TITAN RTX as pipeline stages**: 146.6 tok/s, 146.2 with MTP 3 (2.70 tokens a round), CLI,
  a 144-token prompt and 128 tokens. The artifact does not fit one TITAN RTX beside the runtime.
- **NVFP4 on an RTX 5090**: the
  [NVFP4 artifact](https://huggingface.co/WaveCut/Qwen3.6-35B-A3B-NVFP4-NInfer-all) starts in 17 s
  and leaves 7.4 GiB of the card free.

### MTP on one RTX 3090

Without `--spec`, one slot on Volta or newer cards drafts with MTP 3 and two to eight slots with one
to three MTP drafts adapting ([below](#moe-drafts-with-several-slots)). One RTX 3090 at its
stock 350 W, the official
[`groupwise-int` artifact](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) (with MTP and DFlash), `ninfer-serve`, a
16,384-token window, 512 tokens each of code, prose, arithmetic and a file edit with thinking off,
December 18, 2026; tok/s, greedy and at the model's sampling (seed 7):

| experts | `--spec` | greedy: code / prose / math / edit | sampled: code / prose / math / edit |
|---|---|---|---|
| device | `none` | 220.3 / 219.5 / 219.5 / 219.1 | 219.5 / 219.0 / 218.6 / 219.3 |
| | `mtp --draft-tokens 2` | 368.0 / 386.8 / 390.6 / 453.6 | 355.8 / 408.8 / 384.9 / 452.2 |
| | `mtp --draft-tokens 3` | 377.2 / 363.3 / 398.0 / 473.6 | 380.7 / 378.8 / 413.5 / 452.5 |
| | `dflash --draft-tokens 7` | 327.4 / 265.4 / 443.4 / 439.3 | 342.2 / 281.1 / 404.5 / 439.7 |
| host | `none` | 192.7 / 192.5 / 192.6 / 192.5 | 192.0 / 191.7 / 191.6 / 191.9 |
| | `mtp --draft-tokens 3` | 265.4 / 313.0 / 345.5 / 418.1 | 266.9 / 327.2 / 358.6 / 399.1 |
| disk, file in the page cache | `none` | 190.7 / 190.1 / 190.4 / 190.4 | 192.0 / 191.5 / 191.2 / 191.4 |
| | `mtp --draft-tokens 3` | 184.2 / 294.1 / 334.6 / 401.7 | 182.2 / 305.2 / 346.0 / 386.4 |

With disk experts the first prompt, code, decoded 3-5% slower with drafts than without them.

### MoE drafts with several slots

One RTX 3090 at 350 W with every expert on the card, total generated tok/s under the steady load of the
[27B's table](#drafts-with-several-slots), chat / code / file edits, December 24, 2026:

| Slots | Drafts | 1 client | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| 4 | `--spec none` | 213.0 / 212.7 / 212.3 | 336.5 / 337.2 / 341.3 | 491.7 / 494.3 / 502.0 | | |
| | the default | 273.2 / 354.1 / 607.4 | 396.0 / 459.4 / 676.0 | 524.3 / 565.1 / 1,017.6 | | |
| 8 | `--spec none` | 214.1 / 213.0 / 212.8 | 336.7 / 336.8 / 341.9 | 493.5 / 493.3 / 502.7 | 576.6 / 577.3 / 587.7 | 625.1 / 625.6 / 638.8 |
| | the same drafts by name | 269.4 / 342.6 / 593.3 | 397.8 / 455.9 / 675.8 | 523.3 / 565.9 / 1,018.0 | 558.4 / 572.0 / 1,189.9 | 617.2 / 633.5 / 1,391.7 |

With eight slots on this 24 GB card the drafts would leave 22,400 KV tokens of 49,600, so the default
start gives them up; `--spec mtp --draft-tokens 3 --adaptive-mtp --ngram-draft-tokens 15` keeps them.
With them six chat clients lose 3.2% and eight 1.3%.

### Host experts on one RTX 4090

`ninfer-serve` with the official `groupwise-int` artifact, `--expert-residency host`, a
131,072-token context, three MTP drafts and the automatic expert cache, on one RTX 4090 (PCIe 4.0
x16, a container with a 30-CPU quota, pinned to the GPU's NUMA node), 2026-10-20; 256 greedy
tokens after a 42-token code prompt and a 43-token prose prompt (twice each) and after a
31,865-token document (once). `c04ea310` lends neither the layer banks nor free KV pages to the
expert cache and copies every miss; the current build does both and, by default, has the CPU compute
a share of each narrow call's misses ([routed expert
residency](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#routed-expert-residency)). Decode in tok/s; after the
document and its prefill: `c04ea310` / current / current with `--expert-dma-share 1` (no CPU share):

| `--kv-dtype` | Decode, short prompts: `c04ea310` | current | no CPU share | Decode after the document | Prefill of the document |
|---|---|---|---|---|---|
| `bf16` | 183-189 | 211-245 | 200-230 | 162 / 186 / 178 | 7,700 / 8,405 / 8,386 |
| `int8` | 195-210 | 213-254 | 200-233 | 168 / 203 / 191 | 7,621 / 7,999 / 7,942 |
| `fp8` | 189-215 | 205-249 | 198-227 | 176 / 181 / 174 | 6,012 / 6,326 / 6,303 |
| `k8v4` | 198-210 | 219-241 | 206-220 | 165 / 188 / 180 | 5,551 / 5,731 / 5,713 |
| `nvfp4` | 191-210 | 221-242 | 212-227 | 174 / 191 / 184 | 5,306 / 5,425 / 5,405 |
| `rk8v4` | 202-216 | 220-238 | 215-226 | 182 / 197 / 190 | 7,747 / 8,098 / 8,091 |
| `rk4v4` | 201-218 | 219-246 | 209-232 | 172 / 192 / 181 | 7,755 / 8,100 / 7,835 |
| `rk4v4-e8` | 191-223 | 212-225 | 197-217 | 180 / 179 / 173 | 7,741 / 7,934 / 7,945 |
| `rk2v4-e8` | 180-227 | 203-241 | 195-228 | 180 / 184 / 177 | 7,714 / 7,858 / 7,945 |

Over all 45 decode measurements the current build decoded 0.997-1.329 times as fast as
`c04ea310` (geometric mean 1.109) and 0.960-1.260 times without the CPU share (1.063); the slowest
pairs were after the document with `rk4v4-e8` (0.997, and 0.960 without the CPU share). The lent
banks and pages raised the cache from 4,156-4,756 to 5,415-5,539 expert slots and cut the expert
bytes copied over the run from 169-197 GB to 122-125 GB (146-151 GB without the CPU share). The
CPU share changes no output: with and without it, all 45 answers were equal with equal log
probabilities. Every answer differs from `c04ea310`'s, whose GPU computed SiLU with CUDA's
`expf` (an approximate hardware exponential); the current kernels compute it from correctly rounded
operations, as the CPU does. Startup took 1.2-1.7 s longer and device memory was unchanged (22,860 MiB).

### Prompt chunks with host and disk experts

With experts in host memory or files a prompt step brings every expert that its tokens route to onto
the GPU once, so the same transfer serves more tokens in a wider step. One request on one GPU takes
steps of up to 16,384 tokens, which each layer runs in pieces of 4,096 (`--prefill-chunk`, [how it
works](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#routed-expert-residency)).
Qwen3.6-35B-A3B, `ninfer-serve --max-concurrency 1 --max-context 70000`, the default MTP drafts,
greedy answers of 128 tokens after prompts of 4,519 and 69,931 tokens, December 26, 2026; the engine
before with its steps of 4,096 → the default, first token in seconds and decode in tok/s after each
prompt:

| GPU, artifact, experts, expert cache | First token, 4,519 | First token, 69,931 | Decode, 4,519 | Decode, 69,931 |
|---|---:|---:|---:|---:|
| RTX 3060 12 GB, `groupwise-int`, host, automatic (2) | 1.68 → 1.55 s | 40.48 → 40.39 s | 102.2 → 101.3 | 81.2 → 81.5 |
| RTX 3060 12 GB, `groupwise-int`, disk, automatic | 2.10 → 1.70 s | 40.89 → 41.01 s | 46.9 → 46.9 | 31.1 → 30.1 |
| RTX 5080 16 GB, `groupwise-int`, host, automatic (2) | 0.39 → 0.34 s | 8.79 → 8.71 s | 336.8 → 333.1 | 239.7 → 238.1 |
| RTX 5080 16 GB, `groupwise-int`, host, 3 GiB (2) | 0.53 → 0.35 s | 9.46 → 8.68 s | 194.8 → 190.9 | 145.2 → 164.7 |
| RTX 5080 16 GB, `groupwise-int`, disk, 3 GiB (2) | 0.85 → 0.52 s | 11.89 → 8.91 s | 94.7 → 95.1 | 71.6 → 85.5 |
| RTX 5080 16 GB, NVFP4, host, automatic (2) | 0.34 → 0.26 s | 7.90 → 7.37 s | 293.6 → 295.5 | 209.2 → 212.2 |
| RTX 5080 16 GB, NVFP4, host, 3 GiB (2) | 0.53 → 0.33 s | 9.04 → 7.33 s | 147.2 → 149.1 | 111.5 → 136.1 |
| RTX 5080 16 GB, NVFP4, disk, 3 GiB (2) | 0.85 → 0.53 s | 11.82 → 7.66 s | 81.6 → 82.9 | 57.3 → 72.3 |

Rows marked (2) are the mean of two runs, the others one run. Without drafts and with the automatic
cache, two runs each: 0.36 → 0.32 s and 8.24 → 8.18 s on the RTX 5080, 1.60 → 1.49 s and
38.00 → 37.90 s on the RTX 3060, decode within 1%. An RTX 3070 with 8 GB, limited to 210 of its 220 W
and therefore not in the table, two runs each: 1.88 → 1.49 s and 35.11 → 29.04 s with host experts,
3.29 → 2.34 s and 50.26 → 36.28 s with a drive's, decode 0 to 1% slower. Every answer has the same
token ids with both steps; so do, on the RTX 5080, the log probabilities of prompts of 9,000 to 40,000
tokens, of a chat's second turn and of prompts with three images.

The gain is that of the transfer: it is largest where the expert cache is small, the bus is slow or
the experts come from a drive, and small where the GPU's own arithmetic takes most of the step (the
RTX 3060) or most experts are on the card already. The longer rows of a wide step take 96 MiB; between
prompts the automatic expert cache holds them, and decode with it stays within 1.5%. With 3 GiB of
cache the 128 tokens after a prompt of 4,501 came at 178.2 tok/s against 184.9 (`groupwise-int`, host),
27 ms more after a first token that came 180 ms earlier.

An explicit cache size kept less than it said during long prompts: the memory that free KV pages had
lent came back out of the expert cache, although it lay free. The cache now stays whole, which is the
decode gain after 69,931 tokens in the rows with 3 GiB: with steps of 4,096 it alone gives 167.8 and
135.7 tok/s with host experts.

A prompt that ends fewer than 32 tokens behind a whole piece reads them in a step of its own, as
before. An edited turn resumes from the same snapshots of the history. Where the longer rows would
cost the expert cache a bank of a whole layer, or push the context asked for off the card, the engine
keeps 4,096. A cancelled request waits for the end of a step. The engine aims at six seconds a step
from the times of the steps before; on the RTX 3060, whose steps grow slower along a prompt, the
longest of the 69,931 tokens took 9.9 s; its steps of 4,096 take 2.2 s on average.

### Short prompts with host experts

A prompt step of up to 64 tokens runs as a decode call of that many requests where the CPU computes a
share of the misses. Before, it did so up to 46 tokens, and a longer one copied every miss.
Qwen3.6-35B-A3B (`groupwise-int`) on an RTX 3090 (370 W, PCIe 4.0 x16) with a Threadripper PRO 3955WX,
`--expert-residency host --expert-cache-mib 3072`, one request, medians of four texts, December 27,
2026; first token in ms, release 2026-12-26.21 → now:

| New tokens | 16 | 32 | 48 | 64 | 96 |
|---|---:|---:|---:|---:|---:|
| Alone | 82 → 77 | 119 → 114 | 263 → 155 | 288 → 186 | 361 → 369 |
| After 3,000 cached | 71 → 68 | 128 → 127 | 280 → 160 | 340 → 348 | 335 → 338 |

With disk experts a step of 47 to 64 tokens keeps copying every miss: shared, 48 tokens took 484 ms
instead of 437 there and 64 took 561 instead of 476.

### Up to 64 requests with host experts

`ninfer-serve --max-concurrency 64 --max-context 2048 --kv-dtype rk8v4 --expert-residency host
--expert-cache-mib 3072` with the official `groupwise-int` artifact, `serve_load.py --profile
chat`: N short-chat requests of 256 tokens arrive together, EOS ignored; tok/s while all N decode
at once (`steady_tps`), November 28, one run each. In `5d2358f4` a decode call that routed half a
layer's experts or more (from about 32 requests) left the CPU no share of its misses, copied every
one into the layer's bank and then brought in the next layer's whole bank; the current build gives
such a call the CPU's share and does not bring in the next layer, and runs calls of 47 to 64
tokens on the Small-T arithmetic.

| Card | Build | 8 | 16 | 32 | 48 | 64 |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 (390 W, PCIe 4.0 x16, Ryzen 9 3900X) | `5d2358f4` | 124.95 | 149.84 | 121.50 | 92.86 | 101.15 |
| | current | 127.38 | 149.06 | 161.58 | 192.75 | 206.57 |
| A40 (300 W, PCIe 4.0 x16, 61 of 2x EPYC 7662's threads) | `5d2358f4` | 168.47 | 203.66 | 143.06 | 85.89 | 97.28 |
| | current | 200.54 | 247.77 | 266.37 | 289.61 | 320.12 |

A round of 64 requests takes 310 ms on the RTX 3090 (633 ms before) and 200 ms on the A40
(658 ms). A second `5d2358f4` run at 8 requests on the A40 gave 185.76. On the RTX 3090 the
slowest 1% of token gaps grew from 456 to 551 ms at 32 requests and from 748 to 844 ms at 64; on
the A40 they went from 485 to 492 ms and from 842 to 700 ms. The median time to the first token at
64 requests grew from 3.9 to 5.0 s on the RTX 3090 and from 5.4 to 6.7 s on the A40; at 8 to 48
requests it moved both ways.
