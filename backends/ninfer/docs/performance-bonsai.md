# Ternary Bonsai results

Compare generations 2 and 2.5 by card, context and drafter.

[Compare measurement methods](https://iamwavecut.github.io/ninfer-all/docs/performance.html#measurement-methods) · [GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards)

## Ternary Bonsai 2 27B

### Decode by depth

Server, one request, window 262,144 tokens; decode tok/s after a cold document of that many tokens.
VRAM is what the server holds when idle (the KV cache, workspaces and graphs are planned at
startup):

| Card | KV | Drafter | VRAM | short chat | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | `rk4v4` | none | 12.6 GiB | 167.2 | 166.6 | 161.3 | 155.1 | 146.4 | 131.3 | 119.5 | 109.8 |
| RTX PRO 6000 | `rk4v4` | DFlash2 5 | 14.0 GiB | 360.9 | 401.3 | 317.4 | 284.2 | 242.7 | 197.9 | 179.4 | 193.0 |
| RTX PRO 6000 | `rk4v4` | MTP 3 | 13.3 GiB | 330.4 | 266.0 | 306.9 | 229.8 | 226.2 | 208.6 | 198.3 | 217.9 |
| RTX PRO 6000 | `rk4v4-e8` | none | 12.6 GiB | 167.3 | 166.9 | 161.8 | 155.2 | 146.6 | 131.3 | 119.7 | 110.0 |
| RTX PRO 6000 | `rk4v4-e8` | DFlash2 5 | 14.0 GiB | 367.4 | 285.1 | 307.0 | 319.9 | 222.8 | 203.7 | 180.8 | 189.7 |
| RTX PRO 6000 | `rk8v4` | none | 14.6 GiB | 167.5 | 166.8 | 162.2 | 151.5 | 139.8 | 121.2 | 107.3 | 96.4 |
| RTX PRO 6000 | `rk8v4` | DFlash2 5 | 16.0 GiB | 361.7 | 304.6 | 318.1 | 309.6 | 250.7 | 204.6 | 233.5 | 200.9 |
| RTX PRO 6000 | `rk8v4` | MTP 3 | 15.4 GiB | 314.7 | 313.0 | 293.3 | 258.1 | 229.7 | 191.4 | 192.0 | 210.5 |
| RTX 5090 | `rk4v4` | none | 12.4 GiB | 171.4 | 170.8 | 165.9 | 159.0 | 150.2 | 134.6 | 122.3 | 112.4 |
| RTX 5090 | `rk4v4` | DFlash2 5 | 13.8 GiB | 366.2 | 408.8 | 292.7 | 325.6 | 259.2 | 203.3 | 179.4 | 168.4 |
| RTX 5090 | `rk4v4` | MTP 3 | 13.1 GiB | 321.1 | 268.3 | 279.3 | 291.5 | 228.9 | 217.2 | 203.0 | 217.6 |
| RTX 5090 | `rk4v4-e8` | none | 12.4 GiB | 170.4 | 169.9 | 166.4 | 158.2 | 149.4 | 134.1 | 122.1 | 112.1 |
| RTX 5090 | `rk4v4-e8` | DFlash2 5 | 13.8 GiB | 387.9 | 315.1 | 332.1 | 301.1 | 241.6 | 219.2 | 219.9 | 197.8 |
| RTX 5090 | `rk8v4` | none | 14.4 GiB | 171.5 | 171.0 | 165.8 | 155.4 | 143.8 | 124.7 | 110.7 | 99.4 |
| RTX 5090 | `rk8v4` | DFlash2 5 | 15.8 GiB | 368.2 | 336.1 | 305.9 | 343.2 | 248.9 | 215.2 | 238.9 | 189.4 |
| RTX 5090 | `rk8v4` | MTP 3 | 15.2 GiB | 329.0 | 336.5 | 299.9 | 306.0 | 244.5 | 207.1 | 198.7 | 207.4 |
| RTX 4090 | `rk4v4` | none | 12.3 GiB | 107.9 | 107.6 | 105.1 | 99.3 | 93.3 | 83.0 | 75.1 | 63.8 |
| RTX 4090 | `rk4v4` | DFlash2 5 | 13.8 GiB | 242.8 | 179.5 | 181.8 | 236.3 | 156.9 | 134.9 | 140.4 | 115.3 |
| RTX 4090 | `rk4v4` | MTP 3 | 13.0 GiB | 206.9 | 158.6 | 179.9 | 180.7 | 142.6 | 134.7 | 131.6 | 116.3 |
| RTX 4090 | `rk4v4-e8` | none | 12.3 GiB | 107.9 | 107.6 | 105.3 | 99.3 | 93.3 | 83.0 | 75.1 | 63.8 |
| RTX 4090 | `rk4v4-e8` | DFlash2 5 | 13.8 GiB | 251.5 | 198.5 | 212.9 | 197.2 | 146.2 | 129.0 | 155.6 | 116.4 |
| RTX 4090 | `rk8v4` | none | 14.3 GiB | 108.4 | 107.8 | 105.2 | 97.8 | 89.9 | 77.3 | 67.9 | 56.4 |
| RTX 4090 | `rk8v4` | DFlash2 5 | 15.8 GiB | 244.8 | 243.6 | 206.7 | 180.0 | 160.9 | 125.8 | 118.7 | 122.9 |
| RTX 4090 | `rk8v4` | MTP 3 | 15.1 GiB | 203.4 | 191.4 | 184.0 | 164.8 | 153.7 | 127.7 | 121.8 | 111.0 |
| RTX 3090 | `rk4v4` | none | 12.2 GiB | 93.8 | 93.2 | 90.3 | 83.7 | 76.1 | 64.4 | 55.5 | 49.2 |
| RTX 3090 | `rk4v4` | DFlash2 5 | 13.7 GiB | 200.8 | 172.3 | 180.3 | 174.7 | 116.5 | 97.5 | 73.5 | 78.6 |
| RTX 3090 | `rk4v4` | MTP 3 | 12.9 GiB | 173.4 | 145.1 | 138.3 | 149.7 | 116.9 | 96.5 | 89.4 | 83.7 |
| RTX 3090 | `rk4v4-e8` | none | 12.2 GiB | 93.6 | 93.2 | 90.4 | 84.0 | 76.5 | 64.9 | 56.0 | 49.8 |
| RTX 3090 | `rk4v4-e8` | DFlash2 5 | 13.7 GiB | 202.8 | 157.2 | 173.3 | 140.0 | 119.4 | 109.2 | 113.9 | 76.3 |
| RTX 3090 | `rk8v4` | none | 14.2 GiB | 94.1 | 93.5 | 90.8 | 84.3 | 76.8 | 65.3 | 56.3 | 50.0 |
| RTX 3090 | `rk8v4` | DFlash2 5 | 15.7 GiB | 201.4 | 198.4 | 161.1 | 135.4 | 124.9 | 92.6 | 85.3 | 89.7 |
| RTX 3090 | `rk8v4` | MTP 3 | 15.0 GiB | 172.2 | 143.6 | 184.8 | 150.4 | 109.4 | 93.7 | 94.7 | 89.3 |
| Tesla V100 | `rk4v4` | none | 11.8 GiB | 73.2 | 73.0 | 71.8 | 67.2 | — | 54.6 | — | — |
| Tesla V100 | `rk4v4` | DFlash2 5 | 13.5 GiB | 116.1 | 100.9 | 88.0 | 91.1 | — | 45.0 | — | — |
| Tesla V100 | `rk4v4` | MTP 3 | 12.7 GiB | 123.1 | 100.1 | 118.7 | 87.4 | — | 60.0 | — | — |

### Prompt time by depth

Server, the same runs; seconds to the first token after a cold document of that many tokens:

| Card | KV | Drafter | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | `rk4v4` | none | 0.16 | 1.11 | 4.9 | 11.4 | 28.9 | 52.7 | 82.0 |
| RTX PRO 6000 | `rk4v4` | DFlash2 5 | 0.17 | 1.12 | 4.9 | 11.5 | 29.2 | 53.1 | 82.5 |
| RTX PRO 6000 | `rk4v4` | MTP 3 | 0.17 | 1.11 | 4.9 | 11.4 | 29.0 | 52.9 | 82.1 |
| RTX PRO 6000 | `rk4v4-e8` | none | 0.16 | 1.10 | 4.9 | 11.3 | 28.7 | 52.1 | 81.1 |
| RTX PRO 6000 | `rk4v4-e8` | DFlash2 5 | 0.17 | 1.12 | 4.9 | 11.4 | 28.9 | 52.5 | 81.6 |
| RTX PRO 6000 | `rk8v4` | none | 0.16 | 1.07 | 4.7 | 10.8 | 27.4 | 50.1 | 78.3 |
| RTX PRO 6000 | `rk8v4` | DFlash2 5 | 0.17 | 1.12 | 4.9 | 11.2 | 28.3 | 51.2 | 79.0 |
| RTX PRO 6000 | `rk8v4` | MTP 3 | 0.16 | 1.11 | 4.8 | 11.1 | 28.0 | 50.8 | 78.5 |
| RTX 5090 | `rk4v4` | none | 0.17 | 1.17 | 5.2 | 12.0 | 30.2 | 54.9 | 85.2 |
| RTX 5090 | `rk4v4` | DFlash2 5 | 0.18 | 1.20 | 5.3 | 12.1 | 30.6 | 55.4 | 85.9 |
| RTX 5090 | `rk4v4` | MTP 3 | 0.18 | 1.18 | 5.2 | 12.0 | 30.4 | 55.0 | 85.5 |
| RTX 5090 | `rk4v4-e8` | none | 0.17 | 1.17 | 5.1 | 11.9 | 30.1 | 54.3 | 84.2 |
| RTX 5090 | `rk4v4-e8` | DFlash2 5 | 0.18 | 1.19 | 5.2 | 12.1 | 30.4 | 54.9 | 85.0 |
| RTX 5090 | `rk8v4` | none | 0.17 | 1.14 | 5.0 | 11.5 | 29.0 | 52.7 | 81.9 |
| RTX 5090 | `rk8v4` | DFlash2 5 | 0.18 | 1.19 | 5.2 | 11.9 | 29.8 | 53.5 | 82.7 |
| RTX 5090 | `rk8v4` | MTP 3 | 0.18 | 1.18 | 5.1 | 11.8 | 29.6 | 53.2 | 82.2 |
| RTX 4090 | `rk4v4` | none | 0.21 | 1.44 | 6.4 | 14.7 | 37.2 | 67.6 | 105.2 |
| RTX 4090 | `rk4v4` | DFlash2 5 | 0.21 | 1.47 | 6.5 | 15.0 | 37.7 | 68.4 | 106.2 |
| RTX 4090 | `rk4v4` | MTP 3 | 0.21 | 1.45 | 6.4 | 14.8 | 37.4 | 67.9 | 105.5 |
| RTX 4090 | `rk4v4-e8` | none | 0.21 | 1.44 | 6.3 | 14.6 | 36.8 | 66.7 | 103.5 |
| RTX 4090 | `rk4v4-e8` | DFlash2 5 | 0.22 | 1.47 | 6.5 | 14.8 | 37.3 | 67.6 | 104.6 |
| RTX 4090 | `rk8v4` | none | 0.20 | 1.42 | 6.3 | 14.4 | 36.2 | 65.8 | 102.1 |
| RTX 4090 | `rk8v4` | DFlash2 5 | 0.22 | 1.47 | 6.4 | 14.7 | 36.9 | 66.8 | 103.3 |
| RTX 4090 | `rk8v4` | MTP 3 | 0.21 | 1.44 | 6.3 | 14.5 | 36.6 | 66.3 | 102.6 |
| RTX 3090 | `rk4v4` | none | 0.42 | 2.99 | 13.3 | 30.7 | 77.9 | 142.0 | 221.1 |
| RTX 3090 | `rk4v4` | DFlash2 5 | 0.43 | 3.06 | 13.5 | 31.2 | 79.2 | 143.8 | 223.7 |
| RTX 3090 | `rk4v4` | MTP 3 | 0.42 | 3.00 | 13.3 | 30.8 | 78.3 | 142.7 | 222.0 |
| RTX 3090 | `rk4v4-e8` | none | 0.42 | 2.98 | 13.2 | 30.4 | 77.1 | 140.2 | 218.2 |
| RTX 3090 | `rk4v4-e8` | DFlash2 5 | 0.43 | 3.06 | 13.5 | 31.0 | 78.3 | 141.8 | 220.5 |
| RTX 3090 | `rk8v4` | none | 0.42 | 2.97 | 13.1 | 30.2 | 76.2 | 138.3 | 214.5 |
| RTX 3090 | `rk8v4` | DFlash2 5 | 0.43 | 3.05 | 13.4 | 30.8 | 77.4 | 139.8 | 216.9 |
| RTX 3090 | `rk8v4` | MTP 3 | 0.42 | 2.99 | 13.2 | 30.3 | 76.5 | 138.8 | 215.4 |
| Tesla V100 | `rk4v4` | none | 1.09 | 8.2 | 38.6 | — | 261.2 | — | — |
| Tesla V100 | `rk4v4` | DFlash2 5 | 1.13 | 8.4 | 40.2 | — | 265.9 | — | — |
| Tesla V100 | `rk4v4` | MTP 3 | 1.10 | 8.3 | 39.3 | — | 262.8 | — | — |

### Draft acceptance

| Card | KV | Drafter | short chat | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | `rk4v4` | DFlash2 5 | 0.39 (2.91) | 0.46 (3.26) | 0.33 (2.62) | 0.31 (2.54) | 0.26 (2.31) | 0.23 (2.14) | 0.24 (2.17) | 0.32 (2.57) |
| RTX PRO 6000 | `rk4v4` | MTP 3 | 0.54 (2.61) | 0.38 (2.13) | 0.52 (2.60) | 0.33 (1.99) | 0.36 (2.06) | 0.38 (2.14) | 0.41 (2.25) | 0.56 (2.67) |
| RTX PRO 6000 | `rk4v4-e8` | DFlash2 5 | 0.40 (2.96) | 0.26 (2.31) | 0.31 (2.53) | 0.37 (2.84) | 0.23 (2.12) | 0.24 (2.19) | 0.24 (2.18) | 0.30 (2.51) |
| RTX PRO 6000 | `rk8v4` | DFlash2 5 | 0.39 (2.91) | 0.30 (2.47) | 0.33 (2.65) | 0.35 (2.75) | 0.28 (2.38) | 0.24 (2.19) | 0.36 (2.81) | 0.33 (2.63) |
| RTX PRO 6000 | `rk8v4` | MTP 3 | 0.50 (2.48) | 0.50 (2.48) | 0.48 (2.46) | 0.42 (2.24) | 0.39 (2.15) | 0.35 (2.05) | 0.44 (2.30) | 0.60 (2.78) |
| RTX 5090 | `rk4v4` | DFlash2 5 | 0.39 (2.92) | 0.46 (3.28) | 0.28 (2.40) | 0.38 (2.89) | 0.29 (2.46) | 0.24 (2.20) | 0.24 (2.19) | 0.26 (2.28) |
| RTX 5090 | `rk4v4` | MTP 3 | 0.50 (2.49) | 0.37 (2.12) | 0.43 (2.29) | 0.50 (2.48) | 0.36 (2.06) | 0.40 (2.19) | 0.43 (2.27) | 0.56 (2.67) |
| RTX 5090 | `rk4v4-e8` | DFlash2 5 | 0.43 (3.10) | 0.31 (2.53) | 0.35 (2.73) | 0.34 (2.67) | 0.26 (2.29) | 0.28 (2.38) | 0.34 (2.67) | 0.34 (2.67) |
| RTX 5090 | `rk8v4` | DFlash2 5 | 0.39 (2.93) | 0.34 (2.69) | 0.31 (2.54) | 0.41 (3.02) | 0.27 (2.35) | 0.26 (2.27) | 0.36 (2.81) | 0.29 (2.46) |
| RTX 5090 | `rk8v4` | MTP 3 | 0.52 (2.55) | 0.55 (2.63) | 0.47 (2.40) | 0.55 (2.65) | 0.43 (2.29) | 0.40 (2.21) | 0.45 (2.36) | 0.57 (2.71) |
| RTX 4090 | `rk4v4` | DFlash2 5 | 0.39 (2.91) | 0.24 (2.17) | 0.25 (2.26) | 0.43 (3.11) | 0.25 (2.23) | 0.25 (2.22) | 0.32 (2.60) | 0.30 (2.51) |
| RTX 4090 | `rk4v4` | MTP 3 | 0.53 (2.57) | 0.34 (2.01) | 0.44 (2.31) | 0.49 (2.49) | 0.36 (2.09) | 0.41 (2.21) | 0.47 (2.40) | 0.53 (2.59) |
| RTX 4090 | `rk4v4-e8` | DFlash2 5 | 0.41 (3.01) | 0.28 (2.40) | 0.33 (2.63) | 0.32 (2.58) | 0.21 (2.07) | 0.23 (2.12) | 0.37 (2.85) | 0.30 (2.51) |
| RTX 4090 | `rk8v4` | DFlash2 5 | 0.39 (2.93) | 0.39 (2.94) | 0.31 (2.56) | 0.27 (2.36) | 0.26 (2.27) | 0.21 (2.06) | 0.24 (2.19) | 0.33 (2.63) |
| RTX 4090 | `rk8v4` | MTP 3 | 0.51 (2.51) | 0.46 (2.38) | 0.45 (2.34) | 0.42 (2.24) | 0.43 (2.28) | 0.39 (2.18) | 0.44 (2.32) | 0.55 (2.64) |
| RTX 3090 | `rk4v4` | DFlash2 5 | 0.39 (2.91) | 0.31 (2.52) | 0.36 (2.78) | 0.40 (3.03) | 0.25 (2.26) | 0.27 (2.34) | 0.23 (2.13) | 0.33 (2.63) |
| RTX 3090 | `rk4v4` | MTP 3 | 0.52 (2.54) | 0.39 (2.17) | 0.38 (2.15) | 0.51 (2.53) | 0.41 (2.22) | 0.41 (2.23) | 0.50 (2.47) | 0.56 (2.65) |
| RTX 3090 | `rk4v4-e8` | DFlash2 5 | 0.39 (2.94) | 0.26 (2.30) | 0.34 (2.67) | 0.27 (2.34) | 0.25 (2.22) | 0.29 (2.44) | 0.41 (3.07) | 0.27 (2.33) |
| RTX 3090 | `rk8v4` | DFlash2 5 | 0.39 (2.92) | 0.39 (2.91) | 0.30 (2.46) | 0.26 (2.27) | 0.27 (2.35) | 0.22 (2.12) | 0.27 (2.33) | 0.36 (2.80) |
| RTX 3090 | `rk8v4` | MTP 3 | 0.51 (2.51) | 0.37 (2.12) | 0.62 (2.90) | 0.50 (2.49) | 0.34 (2.04) | 0.37 (2.10) | 0.50 (2.51) | 0.55 (2.65) |
| Tesla V100 | `rk4v4` | DFlash2 5 | 0.39 (2.91) | — | 0.28 (2.36) | — | — | 0.24 (2.17) | — | — |
| Tesla V100 | `rk4v4` | MTP 3 | 0.49 (2.45) | — | 0.52 (2.53) | — | — | 0.39 (2.17) | — | — |

### Best draft count

Server, `rk8v4`, one request; `--draft-tokens` from 1 to 15 at short chat and after 32,768 and
131,072 tokens. The best count with its decode tok/s and acceptance, one run each (acceptance
moves with the answer, so neighbouring counts within a few percent are ties;
[full sweeps](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html#draft-length)):

| Card | No drafter: short chat / 32,768 / 131,072 | Drafter | Short chat | 32,768 | 131,072 |
|---|---|---|---|---|---|
| RTX 5090 | 171.6 / 155.2 / 124.5 | MTP | 5: 321.5 (0.38) | 3: 295.6 (0.52) | 3: 207.3 (0.40) |
| RTX 5090 | 171.6 / 155.2 / 124.5 | DFlash2 | 7: 396.7 (0.33) | 4: 338.9 (0.48) | 6: 216.8 (0.23) |
| RTX 4090 | 108.3 / 97.9 / 77.3 | MTP | 3: 201.2 (0.50) | 3: 175.2 (0.47) | 3: 130.9 (0.41) |
| RTX 4090 | 108.3 / 97.9 / 77.3 | DFlash2 | 7: 256.4 (0.31) | 4: 220.4 (0.47) | 6: 144.9 (0.24) |
| RTX 3090 | 92.5 / 82.5 / 63.4 | MTP | 3: 171.4 (0.52) | 3: 128.6 (0.40) | 1: 96.9 (0.73) |
| RTX 3090 | 92.5 / 82.5 / 63.4 | DFlash2 | 7: 202.0 (0.31) | 5: 176.2 (0.41) | 3: 97.2 (0.36) |

### Engine and CLI rates

Prompt and decode in tok/s:

| Card | Method, KV | Prompt 512 | Prompt 2,048 | Long prompt | Decode | Decode after the long prompt |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | engine, `rk8v4` | 3,026 | 3,108 | 2,292 (65,536) | 93.9 | 93.7 |
| TITAN RTX | engine, `rk8v4` | 1,304 | 1,375 | 951 (65,536) | 63.4 | 61.8 |
| Tesla V100 | engine, `bf16` | 984 | 1,072 | 929 (16,384) | 73.6 | 66.7 |
| RTX 3060 Ti | CLI, `int8` | | | 1,160 (2,273) | 50.1 | |
| RTX 2080 Ti | CLI, `int8` | | | 1,080 (2,273) | 58.5 | |
| RTX 3060 | CLI, `int8` | | | 937 (2,273) | 40.5 | |

Engine rows decode 128 tokens from the start, CLI rows 256. With a drafter, decode tok/s
(acceptance):

| Card | Method | MTP 3 | DFlash2 5 |
|---|---|---:|---:|
| RTX 3090 | engine, 512-token prompt, 128 tokens | 174.1 (0.49, 2.46) | 149.1 (0.23, 2.15) |
| TITAN RTX | engine, 512-token prompt, 128 tokens | 106.8 (0.47, 2.40) | 92.1 (0.24, 2.19) |
| RTX 2080 Ti | CLI, 2,273-token prompt, 256 tokens | 95.9 (2.33) | |
| RTX 3060 | CLI, 2,273-token prompt, 256 tokens | 69.2 (2.31) | |

### KV formats

Engine, a 16,384-token prompt, then 64 decoded tokens, one run each; prompt / decode tok/s:

| KV | Bytes per token | Tesla V100 | TITAN RTX | RTX 3090 |
|---|---:|---:|---:|---:|
| `bf16` | 65,536 | 920 / 66.8 | 1,065 / 62.8 | 2,687 / 92.0 |
| `int8` | 33,792 | 947 / 69.3 | 1,199 / 62.6 | |
| `fp8` | 33,024 | 914 / 67.8 | 601 / 59.7 | |
| `rk8v4` | 26,112 | 934 / 69.0 | 1,251 / 62.1 | 2,875 / 93.9 |
| `k8v4` | 25,728 | 907 / 66.6 | 634 / 59.6 | |
| `nvfp4` | 18,432 | 903 / 66.1 | 628 / 62.0 | |
| `rk4v4` | 17,920 | 937 / 68.5 | 1,234 / 62.0 | |
| `rk4v4-e8` | 17,920 | 935 / 68.7 | 1,231 / 61.6 | |
| `rk2v4-e8` | 13,824 | 926 / 67.1 | 1,217 / 61.6 | |

After a 65,536-token prompt the TITAN RTX prompts at 951 (`rk8v4`), 826 (`int8`) and 607 (`bf16`)
tok/s and decodes at 61.8, 62.8 and 62.4. On Turing the FP8, NVFP4 and K8V4 prompt kernels run at
about half the rate of the INT8 family ([TITAN RTX](https://iamwavecut.github.io/ninfer-all/docs/performance/titan-rtx-2026-10.html#kv-formats)).
On the V100 `--prefill-chunk 4096` raises `rk4v4` prompts from 965 to 1,033 tok/s at 4,096 tokens
and from 860 to 914 at 16,384, for 628 MiB of workspace instead of 229
([prompt chunks](https://iamwavecut.github.io/ninfer-all/docs/performance/tesla-v100-2026-10.html#prompt-chunks)).

### Several requests at once

Server, total generated tok/s when N requests arrive together: the short-chat prompts in turn, 512
tokens each, `rk8v4`, `--max-concurrency 8 --max-context 16384 --kv-capacity 131072`. An empty
cell at 8: eight lanes of 16,384 tokens do not fit beside that drafter, and the row ran with four.

| Card | Drafter | 1 | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | none | 165.5 | 321.4 | 599.1 | 1,043.5 |
| RTX PRO 6000 | MTP 3 | 274.4 | 516.0 | 805.0 | 1,155.3 |
| RTX PRO 6000 | DFlash2 5 | 270.6 | 523.9 | 735.5 | 890.4 |
| RTX 5090 | none | 169.8 | 327.4 | 608.6 | 1,053.3 |
| RTX 5090 | MTP 3 | 263.3 | 511.3 | 771.1 | 1,063.0 |
| RTX 5090 | DFlash2 5 | 278.1 | 511.7 | 631.9 | 799.1 |
| RTX 4090 | none | 107.4 | 206.9 | 383.5 | 670.6 |
| RTX 4090 | MTP 3 | 182.1 | 318.3 | 533.8 | 824.1 |
| RTX 4090 | DFlash2 5 | 197.1 | 354.2 | 504.9 | 673.5 |
| RTX 3090 | none | 93.1 | 176.9 | 324.0 | 546.4 |
| RTX 3090 | MTP 3 | 141.7 | 267.3 | 413.7 | 550.8 |
| RTX 3090 | DFlash2 5 | 154.7 | 256.0 | 334.1 | 386.2 |
| Tesla V100 | none | 71.6 | 129.1 | 214.4 | 283.5 |
| Tesla V100 | MTP 3 | 101.5 | 157.2 | 182.6 | 204.9 |
| Tesla V100 | DFlash2 5 | 89.4 | 104.7 | 116.4 | |

The same with 256-token answers, `--max-context 8192 --kv-capacity 65536`, one run each:

| Card | Drafter | 1 | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|
| TITAN RTX | none | 54.8 | 119.3 | 211.9 | 327.1 |
| TITAN RTX | MTP 3 | 94.9 | 161.1 | 247.5 | 308.0 |
| RTX 3090 | none | 73.2 | 172.2 | 308.2 | 498.0 |
| RTX 3090 | MTP 3 | 133.3 | 255.6 | 404.6 | 521.3 |

### Quality

`ninfer-perplexity --quick` on `ninfer-ppl-1m-v1`:

| Card | `rk8v4` | `bf16` | `rk2v4-e8` |
|---|---:|---:|---:|
| RTX 3090 | 5.631 | | |
| Tesla V100 | 5.6305 | | |
| TITAN RTX | 5.6314 | 5.6272 | 5.8189 |

Against `rk8v4`'s 5.631 the reference measurement gives 5.650 for `rk4v4-e8` and 5.820 for
`rk2v4-e8`.

## Ternary Bonsai 2.5 27B

With INT8 KV, [PTQ1_0 decoded more slowly after the longer prompt](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#ternary-bonsai-25-27b)
on all eight cards. On GeForce, [MTP 3](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#bonsai-ptq1_0-draft-settings) raised the median at
both lengths. The comparison below also includes PQ2_0.

PrismML's second ternary release in its two artifacts, PTQ1_0 (1.75 bits per weight) and PQ2_0
(2.125), each with PrismML's MTP head. The setup, the analysis and the PTQ1_0 kernels' timings are
on [Ternary Bonsai 2.5, November 2026](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html); the windows are in
[Largest context](https://iamwavecut.github.io/ninfer-all/docs/performance.html#largest-context).

### Decode by depth

Server, one request, `rk8v4`, window 262,144 tokens; decode tok/s after a cold document of that many
tokens, and VRAM held by the idle server:

| Card | Artifact | Drafter | VRAM | short chat | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | PTQ1_0 | none | 13.6 GiB | 187.9 | 186.9 | 179.2 | 159.4 | 146.2 | 125.9 | 111.0 | 99.6 |
| RTX PRO 6000 | PTQ1_0 | MTP 3 | 14.4 GiB | 320.4 | 306.6 | 254.2 | 256.4 | 274.1 | 192.2 | 188.1 | 173.6 |
| RTX PRO 6000 | PQ2_0 | none | 14.7 GiB | 167.2 | 166.2 | 160.0 | 143.9 | 133.4 | 116.3 | 103.7 | 93.6 |
| RTX PRO 6000 | PQ2_0 | MTP 3 | 15.6 GiB | 348.6 | 326.8 | 274.2 | 270.7 | 265.0 | 198.6 | 203.4 | 169.8 |
| RTX 5090 | PTQ1_0 | none | 13.4 GiB | 188.9 | 187.7 | 181.2 | 167.8 | 146.7 | 127.0 | 112.3 | 100.8 |
| RTX 5090 | PTQ1_0 | MTP 3 | 14.2 GiB | 324.0 | 304.6 | 255.9 | 261.3 | 266.7 | 188.8 | 201.3 | 168.0 |
| RTX 5090 | PQ2_0 | none | 14.5 GiB | 166.1 | 165.2 | 160.2 | 150.0 | 132.6 | 116.2 | 104.0 | 94.0 |
| RTX 5090 | PQ2_0 | MTP 3 | 15.4 GiB | 344.9 | 314.7 | 272.4 | 288.6 | 278.6 | 200.4 | 195.4 | 170.0 |
| RTX 4090 | PTQ1_0 | none | 13.4 GiB | 125.6 | 124.5 | 120.9 | 111.7 | 101.4 | 85.8 | 74.3 | 62.8 |
| RTX 4090 | PTQ1_0 | MTP 3 | 14.2 GiB | 202.8 | 188.0 | 157.4 | 170.3 | 161.9 | 120.2 | 120.7 | 99.8 |
| RTX 4090 | PQ2_0 | none | 14.4 GiB | 109.2 | 108.6 | 106.1 | 98.6 | 90.6 | 77.9 | 68.4 | 58.5 |
| RTX 4090 | PQ2_0 | MTP 3 | 15.3 GiB | 232.1 | 217.3 | 213.1 | 187.8 | 181.6 | 140.7 | 127.9 | 110.0 |
| RTX 3090 | PTQ1_0 | none | 13.2 GiB | 94.1 | 93.5 | 90.8 | 84.7 | 77.8 | 67.1 | 58.5 | 52.4 |
| RTX 3090 | PTQ1_0 | MTP 3 | 14.0 GiB | 149.8 | 139.5 | 125.9 | 132.2 | 123.0 | 89.7 | 91.8 | 76.3 |
| RTX 3090 | PQ2_0 | none | 14.3 GiB | 92.8 | 92.3 | 89.8 | 83.7 | 77.1 | 66.5 | 58.0 | 52.0 |
| RTX 3090 | PQ2_0 | MTP 3 | 15.1 GiB | 189.4 | 174.2 | 147.9 | 151.7 | 146.1 | 111.6 | 100.9 | 94.9 |

### Prompt time by depth

Seconds to the first token after the same documents:

| Card | Artifact | Drafter | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | PTQ1_0 | none | 0.16 | 1.29 | 5.7 | 12.8 | 31.0 | 54.9 | 83.6 |
| RTX PRO 6000 | PTQ1_0 | MTP 3 | 0.17 | 1.36 | 6.0 | 13.4 | 32.6 | 57.1 | 87.0 |
| RTX PRO 6000 | PQ2_0 | none | 0.13 | 1.02 | 4.6 | 10.5 | 26.5 | 47.5 | 73.4 |
| RTX PRO 6000 | PQ2_0 | MTP 3 | 0.13 | 1.04 | 4.7 | 10.8 | 27.4 | 49.5 | 76.7 |
| RTX 5090 | PTQ1_0 | none | 0.16 | 1.30 | 5.7 | 12.7 | 30.7 | 54.3 | 82.7 |
| RTX 5090 | PTQ1_0 | MTP 3 | 0.17 | 1.35 | 5.9 | 13.2 | 32.2 | 56.7 | 86.2 |
| RTX 5090 | PQ2_0 | none | 0.13 | 1.01 | 4.5 | 10.5 | 26.5 | 47.7 | 73.5 |
| RTX 5090 | PQ2_0 | MTP 3 | 0.13 | 1.01 | 4.5 | 10.4 | 26.6 | 48.4 | 75.4 |
| RTX 4090 | PTQ1_0 | none | 0.20 | 1.68 | 7.4 | 16.4 | 39.5 | 69.3 | 104.9 |
| RTX 4090 | PTQ1_0 | MTP 3 | 0.21 | 1.72 | 7.5 | 16.9 | 40.8 | 71.8 | 109.2 |
| RTX 4090 | PQ2_0 | none | 0.15 | 1.25 | 5.6 | 13.0 | 32.6 | 58.9 | 91.3 |
| RTX 4090 | PQ2_0 | MTP 3 | 0.15 | 1.28 | 5.8 | 13.3 | 33.8 | 61.4 | 95.4 |
| RTX 3090 | PTQ1_0 | none | 0.47 | 3.8 | 16.5 | 36.7 | 88.2 | 154.1 | 233.2 |
| RTX 3090 | PTQ1_0 | MTP 3 | 0.47 | 3.8 | 16.9 | 37.6 | 90.7 | 158.7 | 240.6 |
| RTX 3090 | PQ2_0 | none | 0.33 | 2.7 | 12.1 | 28.0 | 70.8 | 128.2 | 198.9 |
| RTX 3090 | PQ2_0 | MTP 3 | 0.33 | 2.7 | 12.4 | 28.9 | 73.4 | 133.6 | 208.0 |

### Draft acceptance

MTP 3 with the rows above:

| Card | Artifact | short chat | 1,024 | 8,192 | 32,768 | 65,536 | 131,072 | 196,608 | 261,120 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | PTQ1_0 | 0.47 (2.42) | 0.47 (2.40) | 0.35 (2.04) | 0.41 (2.22) | 0.55 (2.64) | 0.38 (2.14) | 0.44 (2.33) | 0.45 (2.35) |
| RTX PRO 6000 | PQ2_0 | 0.49 (2.48) | 0.47 (2.41) | 0.36 (2.06) | 0.40 (2.19) | 0.48 (2.42) | 0.36 (2.07) | 0.47 (2.41) | 0.41 (2.22) |
| RTX 5090 | PTQ1_0 | 0.50 (2.49) | 0.47 (2.41) | 0.36 (2.07) | 0.43 (2.28) | 0.54 (2.60) | 0.37 (2.10) | 0.49 (2.47) | 0.42 (2.27) |
| RTX 5090 | PQ2_0 | 0.49 (2.46) | 0.44 (2.31) | 0.36 (2.06) | 0.45 (2.35) | 0.49 (2.46) | 0.37 (2.12) | 0.43 (2.29) | 0.40 (2.21) |
| RTX 4090 | PTQ1_0 | 0.49 (2.46) | 0.45 (2.37) | 0.34 (2.02) | 0.45 (2.35) | 0.47 (2.40) | 0.35 (2.05) | 0.44 (2.32) | 0.42 (2.25) |
| RTX 4090 | PQ2_0 | 0.51 (2.52) | 0.49 (2.47) | 0.48 (2.46) | 0.45 (2.35) | 0.50 (2.47) | 0.41 (2.24) | 0.44 (2.32) | 0.45 (2.35) |
| RTX 3090 | PTQ1_0 | 0.49 (2.46) | 0.45 (2.35) | 0.40 (2.18) | 0.49 (2.45) | 0.49 (2.46) | 0.36 (2.09) | 0.47 (2.40) | 0.41 (2.24) |
| RTX 3090 | PQ2_0 | 0.50 (2.50) | 0.46 (2.38) | 0.37 (2.09) | 0.44 (2.31) | 0.49 (2.45) | 0.41 (2.23) | 0.44 (2.32) | 0.49 (2.46) |

### Several requests at once

Server, total generated tok/s when N short-chat requests of 512 tokens arrive together, `rk8v4`,
`--max-concurrency 8 --max-context 16384 --kv-capacity 131072`:

| Card | Artifact | Drafter | 1 | 2 | 4 | 8 |
|---|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | PTQ1_0 | none | 186.3 | 304.6 | 567.9 | 986.8 |
| RTX PRO 6000 | PTQ1_0 | MTP 3 | 277.0 | 500.5 | 809.0 | 1,139.3 |
| RTX PRO 6000 | PQ2_0 | none | 166.3 | 323.1 | 616.8 | 1,079.8 |
| RTX PRO 6000 | PQ2_0 | MTP 3 | 306.5 | 578.8 | 975.5 | 1,237.1 |
| RTX 5090 | PTQ1_0 | none | 187.4 | 300.1 | 553.0 | 917.0 |
| RTX 5090 | PTQ1_0 | MTP 3 | 279.9 | 503.8 | 704.2 | 1,106.8 |
| RTX 5090 | PQ2_0 | none | 165.2 | 322.1 | 609.4 | 1,050.8 |
| RTX 5090 | PQ2_0 | MTP 3 | 295.4 | 566.1 | 915.2 | 1,156.5 |
| RTX 4090 | PTQ1_0 | none | 124.9 | 185.6 | 349.1 | 588.1 |
| RTX 4090 | PTQ1_0 | MTP 3 | 177.1 | 322.0 | 530.1 | 850.6 |
| RTX 4090 | PQ2_0 | none | 108.6 | 211.4 | 394.1 | 670.6 |
| RTX 4090 | PQ2_0 | MTP 3 | 203.6 | 384.6 | 645.0 | 943.4 |
| RTX 3090 | PTQ1_0 | none | 93.6 | 141.8 | 258.0 | 411.6 |
| RTX 3090 | PTQ1_0 | MTP 3 | 131.5 | 221.9 | 359.4 | 461.9 |
| RTX 3090 | PQ2_0 | none | 92.0 | 176.8 | 326.3 | 551.9 |
| RTX 3090 | PQ2_0 | MTP 3 | 159.8 | 301.5 | 454.1 | 575.5 |

### Against Bonsai 2 and PrismML's runtime

Short chat on the same host and build, decode tok/s; with MTP, the acceptance and the tokens per
verify round in brackets. Bonsai 2 runs its own artifact with ProCreations' MTP head:

| Card | Bonsai 2: none | MTP 3 | PQ2_0: none | MTP 3 | PTQ1_0: none | MTP 3 |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | 167.1 | 324.8 (0.47, 2.41) | 167.2 | 348.6 (0.49, 2.48) | 187.9 | 320.4 (0.47, 2.42) |
| RTX 5090 | 166.5 | 329.2 (0.48, 2.45) | 166.1 | 344.9 (0.49, 2.46) | 188.9 | 324.0 (0.50, 2.49) |
| RTX 4090 | 109.2 | 206.7 (0.45, 2.35) | 109.2 | 232.1 (0.51, 2.52) | 125.6 | 202.8 (0.49, 2.46) |
| RTX 3090 | 92.8 | 175.5 (0.48, 2.43) | 92.8 | 189.4 (0.50, 2.50) | 94.1 | 149.8 (0.49, 2.46) |

PrismML's llama.cpp fork (`prism-b12178-03ec600`) on the release's `-mtp` GGUFs with the settings of
PrismML's CUDA preset for each card, F16 KV, a 16,384-token window, against NInfer at that window
(on the RTX PRO 6000 and RTX 5090) and at the 262,144 of the rows above:

Without a drafter:

| Card | Artifact | PrismML, 16,384 | NInfer, 16,384 | NInfer, 262,144 |
|---|---|---:|---:|---:|
| RTX PRO 6000 | PTQ1_0 | 174.3 | 187.9 | 187.9 |
| RTX PRO 6000 | PQ2_0 | 150.2 | 167.3 | 167.2 |
| RTX 5090 | PTQ1_0 | 170.7 | 189.3 | 188.9 |
| RTX 5090 | PQ2_0 | 149.3 | 166.7 | 166.1 |
| RTX 4090 | PTQ1_0 | 114.0 | — | 125.6 |
| RTX 4090 | PQ2_0 | 99.0 | — | 109.2 |
| RTX 3090 | PTQ1_0 | 95.3 | — | 94.1 |
| RTX 3090 | PQ2_0 | 82.0 | — | 92.8 |

With MTP 3:

| Card | Artifact | PrismML, 16,384 | NInfer, 16,384 | NInfer, 262,144 |
|---|---|---:|---:|---:|
| RTX PRO 6000 | PTQ1_0 | 293.4 (0.54, 2.60) | 334.6 (0.51, 2.52) | 320.4 (0.47, 2.42) |
| RTX PRO 6000 | PQ2_0 | 266.2 (0.55, 2.63) | 355.1 (0.51, 2.54) | 348.6 (0.49, 2.48) |
| RTX 5090 | PTQ1_0 | 268.5 (0.56, 2.66) | 334.4 (0.52, 2.55) | 324.0 (0.50, 2.49) |
| RTX 5090 | PQ2_0 | 232.7 (0.54, 2.61) | 350.4 (0.50, 2.49) | 344.9 (0.49, 2.46) |
| RTX 4090 | PTQ1_0 | 188.2 (0.55, 2.64) | — | 202.8 (0.49, 2.46) |
| RTX 4090 | PQ2_0 | 183.5 (0.57, 2.70) | — | 232.1 (0.51, 2.52) |
| RTX 3090 | PTQ1_0 | 157.7 (0.58, 2.71) | — | 149.8 (0.49, 2.46) |
| RTX 3090 | PQ2_0 | 110.3 (0.56, 2.66) | — | 189.4 (0.50, 2.50) |

### Older cards

For Pascal and Volta at 250 and 300 W, see the [P40 and V100-SXM2 results](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#ternary-bonsai-25-27b).
The 150 W V100 below has half the memory of the 32 GB SXM2.

Short chat with `rk8v4` over a 32,768-token window, each card on its built-in device profile:

| Card | Build | Power limit | PTQ1_0: none | MTP 3 | PQ2_0: none | MTP 3 | PTQ1_0 perplexity |
|---|---|---:|---:|---:|---:|---:|---:|
| Tesla V100-FHHL-16GB | `70`, CUDA 12.9 | 150 W | 64.0 | 62.0 | 25.6 | 41.0 | — |
| Quadro RTX 6000 | `75`, CUDA 13.4 | 250 W | 68.1 | 84.7 (0.48, 2.43) | 54.9 | 115.5 (0.51, 2.52) | 6.6700 |
| A100-SXM4-40GB | `80`, CUDA 13.4 | 400 W | 114.1 | 149.6 (0.50, 2.49) | 106.5 | 219.7 (0.51, 2.51) | 6.6658 |

The Tesla V100's acceptance and perplexity were not pulled before its rental stopped, and its PQ2_0
rate, a third of Bonsai 2's on a Tesla V100-SXM2-16GB, is not diagnosed
([older cards](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html#older-cards)).

### Quality

`ninfer-perplexity --quick` on `ninfer-ppl-1m-v1`, `rk8v4`, RTX 5090: 6.6668 for PTQ1_0, 6.6647 for
PQ2_0, against Bonsai 2's 5.6308 on the same host
([by corpus](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html#quality)).
