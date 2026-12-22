# GPU comparison

How long does the first token take, and how fast does the rest of the answer arrive?
We tested four models on [eight GPUs](#hardware) from Pascal to Blackwell, one GPU at a time.
We tested Qwen4 with two n-gram tables, IQ4_NL in RAM and BF16 on disk.
All tests used INT8 KV and the board’s default power limit.
Each task used a 512-token excerpt and a 32,768-token excerpt of the same source.
No prompt contains the same 32-token sequence twice.

- **Guide** — explain how to use NInfer from its documentation.
- **C++** — review engine code and propose tests for state transitions.
- **Python** — write unit tests for a function in a benchmark tool.

These are technical reading and coding tasks. They sample how drafting behaves on different answers.
They do not estimate the mix of requests in a production service.

[GeForce peaks](#geforce-peaks) · [Qwen4](#qwen4-35b-a3b) · [Inkling 2 Mini](#inkling-2-mini) · [Qwen3.8](#qwen38-27b) · [Ternary Bonsai](#ternary-bonsai-25-27b) · [Qwen4 quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality) · [Reproduce](#reproduce-the-comparison)

## GeForce peaks

**Qwen4-35B-A3B reached 921.6 tokens/s on the RTX 5090 and 672.7 on the RTX 4090.**
Both peaks came from writing Python tests after a 512-token prompt with GSQ-RCO IQ2_S and six DFlash2 drafts.
The RTX 5090 used BF16 on disk and a 0.5 floor. On the RTX 4090, IQ4_NL in RAM\* gave the highest
peak at 0.6 and the best three-task median at 0.5.

![Drafter on. Best three-task medians and fastest individual decode rates on the RTX 4090 and 5090 at 512 and 32,768 tokens.](assets/geforce-peaks.svg)

\* **Use the BF16 n-gram table for quality.** Prefer RAM if the table fits. Otherwise, use disk.
We measured BF16 on disk and included IQ4_NL in RAM for the speed demonstration.
The GSQ-RCO authors advise against 4-bit tables. See the [quality measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality)
and [table guidance](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables).

With the recommended BF16 table on the RTX 4090, DFlash2 at 0.5 reached 640.2 tokens/s on Python
and 471.0 across the three tasks by median. On the RTX 5090 at the same setting, the C++ review
ran at 621.1 tokens/s against 921.6 for Python. The two tables ran on [different hosts](#hardware) for both cards.

At 32,768 tokens, MTP with six drafts and a 0.65 floor led the IQ2_S median on both cards with IQ4_NL.
With BF16 the best floor was 0.65 on the RTX 4090 and 0.9 on the RTX 5090.
On UD-IQ4_XS, MTP with six drafts and a 0.9 floor led all four medians with either table.
On Qwen3.8, the short-prompt winner on each GPU lost to a different setting at 32,768 tokens.

For each card, artifact and length, **best median** is the highest three-task median among the tested settings.
**Peak** is the fastest individual request across all settings. Both use tokens per second.
A high peak can depend on one easy-to-predict answer. Use the median to compare settings.

A setting gives the drafter and its token limit. A slash gives the confidence floor.
Each setting was tested after the no-draft baseline for its artifact. File pages can stay cached between settings.
Both Qwen4 artifacts kept all experts on the GPU. Each ran with [both tables](#qwen4-35b-a3b).
The [GSQ-RCO IQ2_S artifact](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-all) includes MTP and DFlash2.
The [UD-IQ4_XS artifact](#qwen4-35b-a3b) includes MTP. The [Qwen3.8 artifact](#qwen38-27b) includes both.
Changing the weight format can change the answers. These measurements do not rank model quality.

<details>
<summary>Winning settings and tasks by prompt length</summary>

| Model | GPU | Prompt | Best median | Setting | Peak | Task | Peak setting |
|---|---|---:|---:|---|---:|---|---|
| Qwen4-35B-A3B · UD-IQ4_XS | RTX 4090 | 512 | 403.6 | MTP 6 / 0.9 · IQ4_NL* | 417.7 | Python | MTP 6 / 0.9 · IQ4_NL* |
| Qwen4-35B-A3B · UD-IQ4_XS | RTX 4090 | 32,768 | 370.5 | MTP 6 / 0.9 · BF16 | 417.5 | Python | MTP 6 / 0.9 · IQ4_NL* |
| Qwen4-35B-A3B · UD-IQ4_XS | RTX 5090 | 512 | 606.2 | MTP 6 / 0.9 · BF16 | 790.8 | Python | MTP 6 / 0.9 · IQ4_NL* |
| Qwen4-35B-A3B · UD-IQ4_XS | RTX 5090 | 32,768 | 571.2 | MTP 6 / 0.9 · BF16 | 659.7 | Python | MTP 6 / 0.9 · IQ4_NL* |
| Qwen4-35B-A3B · GSQ-RCO IQ2_S | RTX 4090 | 512 | 589.6 | DFlash2 6 / 0.5 · IQ4_NL* | 672.7 | Python | DFlash2 6 / 0.6 · IQ4_NL* |
| Qwen4-35B-A3B · GSQ-RCO IQ2_S | RTX 4090 | 32,768 | 453.8 | MTP 6 / 0.65 · IQ4_NL* | 539.0 | Python | MTP 6 / 0.65 · BF16 |
| Qwen4-35B-A3B · GSQ-RCO IQ2_S | RTX 5090 | 512 | 873.6 | DFlash2 6 / 0.5 · BF16 | 921.6 | Python | DFlash2 6 / 0.5 · BF16 |
| Qwen4-35B-A3B · GSQ-RCO IQ2_S | RTX 5090 | 32,768 | 651.4 | MTP 6 / 0.65 · IQ4_NL* | 796.8 | Python | MTP 6 / 0.65 · BF16 |
| Qwen3.8-27B · GSQ-RCO IQ3_S | RTX 4090 | 512 | 158.9 | DFlash2 5 | 220.9 | Python | DFlash2 7 |
| Qwen3.8-27B · GSQ-RCO IQ3_S | RTX 4090 | 32,768 | 136.2 | MTP 3 | 223.2 | Python | DFlash2 7 |
| Qwen3.8-27B · GSQ-RCO IQ3_S | RTX 5090 | 512 | 265.5 | DFlash2 7 | 341.4 | Python | DFlash2 7 |
| Qwen3.8-27B · GSQ-RCO IQ3_S | RTX 5090 | 32,768 | 233.8 | DFlash2 5 | 309.3 | Python | DFlash2 7 |

</details>

### Qwen4 UD-IQ4_XS draft settings

<details>
<summary>Qwen4-35B-A3B · UD-IQ4_XS on RTX 4090 and 5090 · IQ4_NL in RAM*</summary>

**512 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 254.9 | 254.7 | 254.9 | 254.9 | 1.00× | 62.1 | — |
| RTX 4090 | MTP 3 | 361.5 | 351.1 | 415.3 | 361.5 | 1.42× | 62.7 | 251/399 |
| RTX 4090 | MTP 6 / 0.9 | 403.6 | 375.2 | 417.7 | 403.6 | 1.58× | 62.7 | 242/321 |
| RTX 4090 | MTP 6 / 0.65 | 395.2 | 376.7 | 409.0 | 395.2 | 1.55× | 62.5 | 261/418 |
| RTX 5090 | No drafts | 355.4 | 354.6 | 355.4 | 355.4 | 1.00× | 53.2 | — |
| RTX 5090 | MTP 3 | 577.0 | 497.3 | 704.5 | 577.0 | 1.62× | 53.7 | 254/384 |
| RTX 5090 | MTP 6 / 0.9 | 590.6 | 522.4 | 790.8 | 590.6 | 1.66× | 53.8 | 254/333 |
| RTX 5090 | MTP 6 / 0.65 | 582.0 | 507.7 | 784.7 | 582.0 | 1.64× | 53.8 | 268/413 |

**32,768 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 242.3 | 242.1 | 243.5 | 242.3 | 1.00× | 2,283.7 | — |
| RTX 4090 | MTP 3 | 334.4 | 272.2 | 396.5 | 334.4 | 1.38× | 2,357.5 | 235/426 |
| RTX 4090 | MTP 6 / 0.9 | 364.7 | 298.7 | 417.5 | 364.7 | 1.51× | 2,367.8 | 230/335 |
| RTX 4090 | MTP 6 / 0.65 | 341.1 | 271.3 | 410.3 | 341.1 | 1.41× | 2,363.2 | 245/468 |
| RTX 5090 | No drafts | 331.8 | 330.3 | 334.4 | 331.8 | 1.00× | 1,740.5 | — |
| RTX 5090 | MTP 3 | 488.5 | 425.4 | 629.7 | 488.5 | 1.47× | 1,789.8 | 241/423 |
| RTX 5090 | MTP 6 / 0.9 | 505.9 | 457.0 | 659.7 | 505.9 | 1.52× | 1,803.4 | 236/343 |
| RTX 5090 | MTP 6 / 0.65 | 465.0 | 428.6 | 612.5 | 465.0 | 1.40× | 1,805.2 | 245/459 |

</details>

<details>
<summary>Qwen4-35B-A3B · UD-IQ4_XS on RTX 4090 and 5090 · BF16 on disk</summary>

**512 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 255.7 | 255.5 | 255.5 | 255.5 | 1.00× | 62.6 | — |
| RTX 4090 | MTP 3 | 358.7 | 286.7 | 384.9 | 358.7 | 1.40× | 62.3 | 235/429 |
| RTX 4090 | MTP 6 / 0.9 | 401.8 | 312.3 | 414.8 | 401.8 | 1.57× | 62.9 | 232/347 |
| RTX 4090 | MTP 6 / 0.65 | 395.3 | 313.1 | 383.4 | 383.4 | 1.50× | 63.3 | 249/441 |
| RTX 5090 | No drafts | 379.5 | 379.5 | 377.8 | 379.5 | 1.00× | 51.3 | — |
| RTX 5090 | MTP 3 | 583.4 | 491.3 | 623.9 | 583.4 | 1.54× | 52.0 | 244/414 |
| RTX 5090 | MTP 6 / 0.9 | 606.2 | 538.4 | 639.2 | 606.2 | 1.60× | 51.2 | 237/342 |
| RTX 5090 | MTP 6 / 0.65 | 552.3 | 523.5 | 607.4 | 552.3 | 1.46× | 51.5 | 249/444 |

**32,768 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 242.7 | 242.7 | 244.1 | 242.7 | 1.00× | 2,311.7 | — |
| RTX 4090 | MTP 3 | 366.3 | 282.3 | 358.2 | 358.2 | 1.48× | 2,371.4 | 241/426 |
| RTX 4090 | MTP 6 / 0.9 | 370.5 | 320.4 | 379.2 | 370.5 | 1.53× | 2,384.4 | 231/333 |
| RTX 4090 | MTP 6 / 0.65 | 372.5 | 310.6 | 364.4 | 364.4 | 1.50× | 2,383.0 | 249/430 |
| RTX 5090 | No drafts | 351.2 | 351.6 | 354.6 | 351.6 | 1.00× | 1,721.3 | — |
| RTX 5090 | MTP 3 | 593.2 | 451.3 | 544.6 | 544.6 | 1.55× | 1,791.9 | 244/420 |
| RTX 5090 | MTP 6 / 0.9 | 583.4 | 507.7 | 571.2 | 571.2 | 1.62× | 1,776.5 | 233/329 |
| RTX 5090 | MTP 6 / 0.65 | 577.0 | 516.7 | 547.4 | 547.4 | 1.56× | 1,790.7 | 253/420 |

</details>

### Qwen4 IQ2_S draft settings

<details>
<summary>Qwen4-35B-A3B · GSQ-RCO IQ2_S on RTX 4090 and 5090 · IQ4_NL in RAM*</summary>

**512 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 280.1 | 279.9 | 280.2 | 280.1 | 1.00× | 62.2 | — |
| RTX 4090 | MTP 6 / 0.9 | 516.1 | 403.2 | 443.0 | 443.0 | 1.58× | 62.9 | 252/332 |
| RTX 4090 | MTP 6 / 0.65 | 511.5 | 405.1 | 586.7 | 511.5 | 1.83× | 62.4 | 266/387 |
| RTX 4090 | DFlash2 6 / 0.6 | 580.4 | 408.2 | 672.7 | 580.4 | 2.07× | 63.1 | 269/684 |
| RTX 4090 | DFlash2 6 / 0.5 | 589.6 | 404.4 | 670.9 | 589.6 | 2.11× | 63.0 | 270/678 |
| RTX 5090 | No drafts | 371.8 | 374.1 | 373.9 | 373.9 | 1.00× | 63.4 | — |
| RTX 5090 | MTP 6 / 0.9 | 571.1 | 566.3 | 700.1 | 571.1 | 1.53× | 63.6 | 231/337 |
| RTX 5090 | MTP 6 / 0.65 | 562.6 | 598.7 | 728.5 | 598.7 | 1.60× | 63.9 | 252/414 |
| RTX 5090 | DFlash2 6 / 0.6 | 617.9 | 574.7 | 744.1 | 617.9 | 1.65× | 64.3 | 251/792 |
| RTX 5090 | DFlash2 6 / 0.5 | 618.9 | 577.5 | 753.2 | 618.9 | 1.66× | 64.3 | 254/774 |

**32,768 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 264.8 | 265.0 | 267.0 | 265.0 | 1.00× | 2,358.1 | — |
| RTX 4090 | MTP 6 / 0.9 | 449.9 | 383.8 | 517.0 | 449.9 | 1.70× | 2,440.5 | 241/314 |
| RTX 4090 | MTP 6 / 0.65 | 453.8 | 376.8 | 510.8 | 453.8 | 1.71× | 2,434.9 | 260/407 |
| RTX 4090 | DFlash2 6 / 0.6 | 382.2 | 319.1 | 496.9 | 382.2 | 1.44× | 2,374.1 | 224/948 |
| RTX 4090 | DFlash2 6 / 0.5 | 386.7 | 316.7 | 485.9 | 386.7 | 1.46× | 2,373.4 | 227/930 |
| RTX 5090 | No drafts | 347.5 | 348.7 | 351.1 | 348.7 | 1.00× | 1,812.6 | — |
| RTX 5090 | MTP 6 / 0.9 | 604.7 | 453.0 | 709.8 | 604.7 | 1.73× | 1,865.9 | 232/338 |
| RTX 5090 | MTP 6 / 0.65 | 651.4 | 453.8 | 693.3 | 651.4 | 1.87× | 1,868.8 | 252/420 |
| RTX 5090 | DFlash2 6 / 0.6 | 495.4 | 407.8 | 696.8 | 495.4 | 1.42× | 1,821.0 | 223/966 |
| RTX 5090 | DFlash2 6 / 0.5 | 495.5 | 408.6 | 689.7 | 495.5 | 1.42× | 1,821.9 | 225/954 |

</details>

<details>
<summary>Qwen4-35B-A3B · GSQ-RCO IQ2_S on RTX 4090 and 5090 · BF16 on disk</summary>

**512 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 279.7 | 279.2 | 278.4 | 279.2 | 1.00× | 61.9 | — |
| RTX 4090 | MTP 6 / 0.9 | 417.7 | 415.9 | 526.9 | 417.7 | 1.50× | 62.2 | 237/328 |
| RTX 4090 | MTP 6 / 0.65 | 416.1 | 427.4 | 507.8 | 427.4 | 1.53× | 62.4 | 252/402 |
| RTX 4090 | DFlash2 6 / 0.6 | 460.2 | 420.9 | 628.5 | 460.2 | 1.65× | 64.2 | 259/744 |
| RTX 4090 | DFlash2 6 / 0.5 | 471.0 | 420.6 | 640.2 | 471.0 | 1.69× | 64.2 | 262/726 |
| RTX 5090 | No drafts | 405.5 | 405.3 | 404.5 | 405.3 | 1.00× | 60.1 | — |
| RTX 5090 | MTP 6 / 0.9 | 802.9 | 627.0 | 853.0 | 802.9 | 1.98× | 60.7 | 264/329 |
| RTX 5090 | MTP 6 / 0.65 | 770.7 | 624.4 | 812.7 | 770.7 | 1.90× | 60.4 | 273/396 |
| RTX 5090 | DFlash2 6 / 0.6 | 856.3 | 639.6 | 907.7 | 856.3 | 2.11× | 61.5 | 274/654 |
| RTX 5090 | DFlash2 6 / 0.5 | 873.6 | 621.1 | 921.6 | 873.6 | 2.16× | 61.3 | 276/642 |

**32,768 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 264.6 | 265.0 | 266.8 | 265.0 | 1.00× | 2,402.0 | — |
| RTX 4090 | MTP 6 / 0.9 | 437.0 | 371.5 | 509.2 | 437.0 | 1.65× | 2,467.6 | 240/326 |
| RTX 4090 | MTP 6 / 0.65 | 440.9 | 360.6 | 539.0 | 440.9 | 1.66× | 2,464.7 | 259/400 |
| RTX 4090 | DFlash2 6 / 0.6 | 361.5 | 327.3 | 517.6 | 361.5 | 1.36× | 2,408.0 | 226/942 |
| RTX 4090 | DFlash2 6 / 0.5 | 358.8 | 332.5 | 506.1 | 358.8 | 1.35× | 2,389.6 | 231/912 |
| RTX 5090 | No drafts | 373.3 | 374.0 | 378.0 | 374.0 | 1.00× | 1,804.9 | — |
| RTX 5090 | MTP 6 / 0.9 | 618.7 | 567.0 | 789.5 | 618.7 | 1.65× | 1,860.8 | 245/320 |
| RTX 5090 | MTP 6 / 0.65 | 595.7 | 555.3 | 796.8 | 595.7 | 1.59× | 1,854.7 | 261/409 |
| RTX 5090 | DFlash2 6 / 0.6 | 560.1 | 514.7 | 751.7 | 560.1 | 1.50× | 1,830.1 | 238/870 |
| RTX 5090 | DFlash2 6 / 0.5 | 559.3 | 500.7 | 740.4 | 559.3 | 1.50× | 1,822.2 | 242/846 |

</details>

### Qwen3.8 IQ3_S draft settings

<details>
<summary>Qwen3.8-27B · GSQ-RCO IQ3_S on RTX 4090 and 5090</summary>

**512 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 71.5 | 71.6 | 71.1 | 71.5 | 1.00× | 133.2 | — |
| RTX 4090 | MTP 3 | 153.0 | 141.1 | 160.0 | 153.0 | 2.14× | 133.5 | 244/414 |
| RTX 4090 | DFlash2 5 | 158.9 | 135.7 | 216.8 | 158.9 | 2.22× | 134.6 | 265/581 |
| RTX 4090 | DFlash2 7 | 157.2 | 130.0 | 220.9 | 157.2 | 2.20× | 134.5 | 273/749 |
| RTX 5090 | No drafts | 118.4 | 118.7 | 118.4 | 118.4 | 1.00× | 102.6 | — |
| RTX 5090 | MTP 3 | 233.4 | 207.4 | 262.2 | 233.4 | 1.97× | 103.4 | 245/406 |
| RTX 5090 | DFlash2 5 | 243.5 | 203.7 | 306.0 | 243.5 | 2.06× | 105.0 | 262/597 |
| RTX 5090 | DFlash2 7 | 265.5 | 184.3 | 341.4 | 265.5 | 2.24× | 104.6 | 275/744 |

**32,768 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 64.0 | 63.9 | 64.0 | 64.0 | 1.00× | 9,171.7 | — |
| RTX 4090 | MTP 3 | 136.2 | 108.9 | 159.4 | 136.2 | 2.13× | 9,334.8 | 235/441 |
| RTX 4090 | DFlash2 5 | 124.7 | 132.5 | 190.2 | 132.5 | 2.07× | 9,187.6 | 258/639 |
| RTX 4090 | DFlash2 7 | 113.0 | 121.7 | 223.2 | 121.7 | 1.90× | 9,195.0 | 264/834 |
| RTX 5090 | No drafts | 101.5 | 101.2 | 101.4 | 101.4 | 1.00× | 7,081.2 | — |
| RTX 5090 | MTP 3 | 200.4 | 157.5 | 234.1 | 200.4 | 1.98× | 7,239.9 | 234/442 |
| RTX 5090 | DFlash2 5 | 233.8 | 190.8 | 296.2 | 233.8 | 2.30× | 7,119.3 | 264/590 |
| RTX 5090 | DFlash2 7 | 207.3 | 173.4 | 309.3 | 207.3 | 2.04× | 7,131.6 | 267/803 |

</details>

### Bonsai PTQ1_0 draft settings

<details>
<summary>Ternary Bonsai 2.5 27B · PTQ1_0 on RTX 4090 and 5090</summary>

**512 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 140.6 | 141.0 | 140.5 | 140.6 | 1.00× | 112.1 | — |
| RTX 4090 | MTP 3 | 223.6 | 206.3 | 214.3 | 214.3 | 1.52× | 114.6 | 243/415 |
| RTX 5090 | No drafts | 229.8 | 230.9 | 229.5 | 229.8 | 1.00× | 82.8 | — |
| RTX 5090 | MTP 3 | 402.5 | 370.4 | 385.4 | 385.4 | 1.68× | 83.6 | 243/415 |

**32,768 prompt tokens** · Decode in tokens/s. TTFT is the median in milliseconds.

| GPU | Setting | Guide | C++ | Python | Median | vs no drafts | TTFT | Accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | No drafts | 110.6 | 110.3 | 110.5 | 110.5 | 1.00× | 7,672.6 | — |
| RTX 4090 | MTP 3 | 179.7 | 153.5 | 201.6 | 179.7 | 1.63× | 7,942.1 | 230/466 |
| RTX 5090 | No drafts | 169.2 | 168.6 | 169.2 | 169.2 | 1.00× | 5,807.3 | — |
| RTX 5090 | MTP 3 | 296.3 | 250.0 | 303.7 | 296.3 | 1.75× | 6,132.4 | 228/480 |

</details>

For a different mix of tasks, see the [14-prompt Qwen4 test with an attached DFlash2 drafter](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting).
That test reports aggregate throughput over answers of up to 400 tokens. Its rates use a different denominator.

## Compare GPUs without drafts

In the chart below, the RTX 5090 led all eight comparisons of median decode speed with GPU weights and drafting off.
It did not always give the fastest first token. For the long Qwen3.8 prompt, the RTX PRO 6000 started the answer
in 6.7 seconds and the RTX 5090 in 7.1 seconds. The RTX 5090 then delivered 101.4 tokens/s against 94.1 on the RTX PRO 6000.

The RTX 5090 decoded 1.78–2.39 times as fast as the RTX 3090 across the four models and two prompt lengths.
All 32 card and model pairs decoded more slowly after the long prompt. The drop ranged from 1.6% on Qwen4
to 28.1% on Ternary Bonsai, both on the Tesla P40. These pairs include the two host placements on the RTX 5080.

\* The chart uses IQ4_NL in RAM for Qwen4. **Use BF16 for quality.** The [Qwen4 tables](#qwen4-35b-a3b) give both sets of rates.

![Median decode rates after short and long prompts on Tesla P40, Tesla V100 and six RTX cards. See the host tables for Qwen4 and Inkling on the RTX 5080.](assets/gpu-comparison.svg)

The tables below use plain decoding or three drafts per round. Each rate and latency is the median across the three tasks after warmup. **Min–max** shows how decode rates varied by task.
**TTFT** is server time from admission to the first token. **Prefill** divides the prompt length by this time in seconds.
**Decode** covers the next 128 tokens. **Accepted** counts accepted drafts over all proposals across the three tasks.

**vs 3090** is the decode rate divided by the RTX 3090 rate for the same model, length, table and draft mode.
This 24 GB card fits all four models and serves as a common baseline.
The 16 GB RTX 5080 uses system RAM for the two models with routed experts, so those rows have no GPU-only ratio.
Results describe whole hosts. Driver, CPU, memory bandwidth and the generated tokens can differ.
The server ran each draft mode separately. Small differences between runs do not establish a speedup.
See [model reports](https://iamwavecut.github.io/ninfer-all/docs/performance.html) for other context lengths, formats and concurrency levels.

## Qwen4-35B-A3B

[UD-IQ4_XS](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all) weights and INT8 KV. All eight GPUs ran both configurations.
Changing the table can change the answer. These runs also differ in residency and, in some cases, [host](#hardware).
They do not isolate the cost of the row format.

### IQ4_NL in RAM

The chart uses the [IQ4_NL table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all) in RAM. For normal use, choose [BF16](#bf16-on-disk).
On the RTX 5080 with host experts,
MTP raised median decode speed by 41.6% at 512 tokens and 44.2% at 32,768.
The first token took 4.5% and 4.3% longer, respectively.

<details>
<summary>GPU weights without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 24.2 | 24.2–24.4 | 633.9 | 808 | 0.14× |
| Tesla V100 | 103.3 | 103.3–103.4 | 381.2 | 1,343 | 0.59× |
| RTX 3090 | 175.4 | 175.2–175.6 | 121.8 | 4,202 | 1.00× |
| RTX 3090 Ti | 187.0 | 187.0–187.1 | 110.5 | 4,635 | 1.07× |
| RTX 4090 | 254.9 | 254.7–254.9 | 62.1 | 8,247 | 1.45× |
| RTX 5090 | 355.4 | 354.6–355.4 | 53.2 | 9,624 | 2.03× |
| RTX PRO 6000 | 310.0 | 308.1–316.0 | 58.6 | 8,740 | 1.77× |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 23.8 | 23.7–23.9 | 34,114.6 | 961 | 0.14× |
| Tesla V100 | 98.1 | 98.0–98.7 | 14,285.7 | 2,294 | 0.59× |
| RTX 3090 | 167.4 | 167.3–168.7 | 4,759.0 | 6,885 | 1.00× |
| RTX 3090 Ti | 178.2 | 177.8–179.3 | 4,152.5 | 7,891 | 1.06× |
| RTX 4090 | 242.3 | 242.1–243.5 | 2,283.7 | 14,349 | 1.45× |
| RTX 5090 | 331.8 | 330.3–334.4 | 1,740.5 | 18,827 | 1.98× |
| RTX PRO 6000 | 289.9 | 289.0–291.2 | 1,829.8 | 17,908 | 1.73× |

</details>

<details>
<summary>GPU weights with MTP</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 45.0 | 40.5–52.5 | 647.9 | 790 | 0.15× | 248/408 |
| Tesla V100 | 179.6 | 164.7–187.9 | 384.1 | 1,333 | 0.61× | 250/399 |
| RTX 3090 | 292.3 | 246.6–334.3 | 151.0 | 3,391 | 1.00× | 245/414 |
| RTX 3090 Ti | 309.7 | 272.8–346.3 | 111.2 | 4,604 | 1.06× | 245/417 |
| RTX 4090 | 361.5 | 351.1–415.3 | 62.7 | 8,167 | 1.24× | 251/399 |
| RTX 5090 | 577.0 | 497.3–704.5 | 53.7 | 9,533 | 1.97× | 254/384 |
| RTX PRO 6000 | 504.2 | 377.2–542.2 | 59.1 | 8,667 | 1.72× | 237/438 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 45.0 | 37.9–49.9 | 37,757.9 | 868 | 0.18× | 246/411 |
| Tesla V100 | 169.9 | 136.3–207.1 | 14,682.5 | 2,232 | 0.67× | 249/402 |
| RTX 3090 | 253.0 | 247.9–287.7 | 4,981.3 | 6,578 | 1.00× | 241/429 |
| RTX 3090 Ti | 297.6 | 243.4–344.4 | 4,272.8 | 7,669 | 1.18× | 245/417 |
| RTX 4090 | 334.4 | 272.2–396.5 | 2,357.5 | 13,900 | 1.32× | 235/426 |
| RTX 5090 | 488.5 | 425.4–629.7 | 1,789.8 | 18,308 | 1.93× | 241/423 |
| RTX PRO 6000 | 446.1 | 374.5–487.7 | 1,896.7 | 17,276 | 1.76× | 235/441 |

</details>

<details>
<summary>Host experts without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| RTX 5080 | 194.2 | 193.3–205.8 | 284.5 | 1,800 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| RTX 5080 | 181.3 | 155.8–193.9 | 3,137.2 | 10,445 |

</details>

<details>
<summary>Host experts with MTP</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | Accepted |
|---|---:|---:|---:|---:|---:|
| RTX 5080 | 274.9 | 234.2–297.8 | 297.3 | 1,722 | 241/429 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | Accepted |
|---|---:|---:|---:|---:|---:|
| RTX 5080 | 261.5 | 217.0–264.9 | 3,271.3 | 10,017 | 251/393 |

</details>


### BF16 on disk

Use the [BF16 table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all) for [quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).
For regular use, [load BF16 into RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables) if you can spare 38.15 GiB.
The results below use the default disk mode. The OS can cache pages without keeping the whole file in RAM.

On the RTX 5080 with host experts, MTP changed median decode speed by +36.9% at 512 tokens and +39.9% at 32,768. Median time to first token changed by +4.7% and +3.0%.

On the RTX 3090 Ti the first server had a large [run order effect](#file-cache-and-run-order-on-the-rtx-3090-ti). Read the control before comparing its rows.

<details>
<summary>GPU weights without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 24.3 | 24.3–24.3 | 633.5 | 808 | 0.14× |
| Tesla V100 | 103.3 | 103.3–103.3 | 382.2 | 1,340 | 0.59× |
| RTX 3090 | 176.1 | 175.8–176.2 | 119.6 | 4,280 | 1.00× |
| RTX 3090 Ti | 155.7 | 148.8–181.4 | 110.9 | 4,616 | 0.88× |
| RTX 4090 | 255.5 | 255.5–255.7 | 62.6 | 8,177 | 1.45× |
| RTX 5090 | 379.5 | 377.8–379.5 | 51.3 | 9,989 | 2.15× |
| RTX PRO 6000 | 310.3 | 310.1–310.3 | 66.4 | 7,705 | 1.76× |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 23.8 | 23.8–23.8 | 34,102.2 | 961 | 0.14× |
| Tesla V100 | 98.2 | 98.2–98.7 | 14,402.0 | 2,275 | 0.59× |
| RTX 3090 | 167.8 | 167.5–168.8 | 4,823.1 | 6,794 | 1.00× |
| RTX 3090 Ti | 154.2 | 143.3–158.1 | 25,039.8 | 1,309 | 0.92× |
| RTX 4090 | 242.7 | 242.7–244.1 | 2,311.7 | 14,175 | 1.45× |
| RTX 5090 | 351.6 | 351.2–354.6 | 1,721.3 | 19,037 | 2.10× |
| RTX PRO 6000 | 289.6 | 288.8–291.7 | 1,956.3 | 16,750 | 1.73× |

</details>

<details>
<summary>GPU weights with MTP</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 43.0 | 34.4–46.8 | 643.7 | 795 | 0.14× | 232/453 |
| Tesla V100 | 172.7 | 140.9–189.1 | 384.7 | 1,331 | 0.58× | 240/429 |
| RTX 3090 | 297.9 | 252.7–318.6 | 121.2 | 4,223 | 1.00× | 244/417 |
| RTX 3090 Ti | 255.9 | 201.7–384.7 | 112.4 | 4,556 | 0.86× | 243/420 |
| RTX 4090 | 358.7 | 286.7–384.9 | 62.3 | 8,214 | 1.20× | 235/429 |
| RTX 5090 | 583.4 | 491.3–623.9 | 52.0 | 9,853 | 1.96× | 244/414 |
| RTX PRO 6000 | 512.8 | 374.4–578.1 | 67.4 | 7,599 | 1.72× | 241/429 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 43.6 | 36.5–55.5 | 37,838.7 | 866 | 0.16× | 247/408 |
| Tesla V100 | 152.8 | 143.2–202.8 | 14,820.0 | 2,211 | 0.56× | 246/408 |
| RTX 3090 | 275.1 | 222.1–287.5 | 4,897.3 | 6,691 | 1.00× | 237/438 |
| RTX 3090 Ti | 262.6 | 210.4–338.1 | 4,352.6 | 7,528 | 0.95× | 247/405 |
| RTX 4090 | 358.2 | 282.3–366.3 | 2,371.4 | 13,818 | 1.30× | 241/426 |
| RTX 5090 | 544.6 | 451.3–593.2 | 1,791.9 | 18,287 | 1.98× | 244/420 |
| RTX PRO 6000 | 503.5 | 372.6–582.2 | 1,937.8 | 16,910 | 1.83× | 248/405 |

</details>

<details>
<summary>Host experts without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| RTX 5080 | 196.0 | 191.9–205.4 | 281.6 | 1,818 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| RTX 5080 | 156.1 | 89.5–180.4 | 3,222.2 | 10,169 |

</details>

<details>
<summary>Host experts with MTP</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | Accepted |
|---|---:|---:|---:|---:|---:|
| RTX 5080 | 268.3 | 239.0–271.5 | 294.9 | 1,736 | 238/429 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | Accepted |
|---|---:|---:|---:|---:|---:|
| RTX 5080 | 218.4 | 207.6–266.3 | 3,317.8 | 9,876 | 241/426 |

</details>

## Inkling 2 Mini

[UD-IQ4_XS](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all). The server normally enables DSpark for one request with this artifact.

On the long prompt, DSpark raised the median from 130.4 to 197.7 tokens/s on the RTX 4090. On the RTX 3090 Ti the gain was smaller at 13.8%.

<details>
<summary>GPU weights without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 14.4 | 14.4–14.5 | 873.2 | 586 | 0.12× |
| Tesla V100 | 68.5 | 68.5–68.5 | 269.5 | 1,900 | 0.57× |
| RTX 3090 | 120.7 | 120.6–120.7 | 189.3 | 2,704 | 1.00× |
| RTX 3090 Ti | 129.2 | 129.1–129.2 | 164.6 | 3,111 | 1.07× |
| RTX 4090 | 149.9 | 149.8–150.3 | 84.2 | 6,079 | 1.24× |
| RTX 5090 | 225.6 | 225.1–225.8 | 65.2 | 7,857 | 1.87× |
| RTX PRO 6000 | 198.5 | 197.9–198.6 | 71.6 | 7,152 | 1.64× |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 13.6 | 13.5–13.6 | 90,494.5 | 362 | 0.12× |
| Tesla V100 | 60.9 | 60.9–61.0 | 26,812.0 | 1,222 | 0.56× |
| RTX 3090 | 108.9 | 108.9–109.0 | 10,180.5 | 3,219 | 1.00× |
| RTX 3090 Ti | 116.6 | 116.6–116.7 | 8,966.4 | 3,655 | 1.07× |
| RTX 4090 | 130.4 | 130.2–130.5 | 4,611.3 | 7,106 | 1.20× |
| RTX 5090 | 193.6 | 193.0–193.6 | 3,196.8 | 10,250 | 1.78× |
| RTX PRO 6000 | 171.5 | 171.0–171.8 | 3,275.8 | 10,003 | 1.57× |

</details>

<details>
<summary>GPU weights with DSpark</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 18.1 | 18.1–26.5 | 879.5 | 582 | 0.12× | 223/468 |
| Tesla V100 | 80.5 | 78.5–113.0 | 270.6 | 1,892 | 0.52× | 219/485 |
| RTX 3090 | 155.3 | 154.6–188.0 | 189.4 | 2,703 | 1.00× | 229/457 |
| RTX 3090 Ti | 173.1 | 136.5–185.0 | 165.9 | 3,086 | 1.11× | 233/448 |
| RTX 4090 | 213.2 | 184.9–241.0 | 84.4 | 6,069 | 1.37× | 226/467 |
| RTX 5090 | 268.3 | 250.7–348.1 | 65.7 | 7,789 | 1.73× | 227/463 |
| RTX PRO 6000 | 236.7 | 224.1–276.2 | 72.1 | 7,103 | 1.52× | 221/465 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 18.4 | 14.9–24.8 | 90,275.7 | 363 | 0.15× | 228/456 |
| Tesla V100 | 80.6 | 67.0–89.7 | 26,833.5 | 1,221 | 0.64× | 225/451 |
| RTX 3090 | 126.5 | 114.9–190.8 | 10,270.0 | 3,191 | 1.00× | 224/460 |
| RTX 3090 Ti | 132.8 | 124.5–156.8 | 9,014.6 | 3,635 | 1.05× | 224/459 |
| RTX 4090 | 197.7 | 185.8–238.6 | 4,643.2 | 7,057 | 1.56× | 237/435 |
| RTX 5090 | 241.8 | 237.6–352.1 | 3,216.4 | 10,188 | 1.91× | 233/447 |
| RTX PRO 6000 | 211.0 | 208.3–278.4 | 3,287.6 | 9,967 | 1.67× | 228/445 |

</details>

<details>
<summary>Host experts without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| RTX 5080 | 117.0 | 116.3–124.1 | 228.8 | 2,238 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) |
|---|---:|---:|---:|---:|
| RTX 5080 | 101.7 | 100.7–106.9 | 6,214.5 | 5,273 |

</details>

<details>
<summary>Host experts with DSpark</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | Accepted |
|---|---:|---:|---:|---:|---:|
| RTX 5080 | 153.5 | 148.1–177.4 | 229.3 | 2,233 | 222/486 |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | Accepted |
|---|---:|---:|---:|---:|---:|
| RTX 5080 | 142.2 | 114.3–160.3 | 6,255.3 | 5,238 | 225/455 |

</details>

## Qwen3.8-27B

[GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all) with INT8 KV on all eight GPUs.

<details>
<summary>GPU weights without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 7.5 | 7.5–7.5 | 1,934.9 | 265 | 0.12× |
| Tesla V100 | 43.0 | 43.0–43.0 | 663.9 | 771 | 0.71× |
| RTX 3090 | 60.6 | 60.5–60.6 | 299.9 | 1,707 | 1.00× |
| RTX 3090 Ti | 66.6 | 66.6–66.7 | 261.8 | 1,956 | 1.10× |
| RTX 4090 | 71.5 | 71.1–71.6 | 133.2 | 3,843 | 1.18× |
| RTX 5080 | 67.5 | 67.4–67.5 | 185.5 | 2,759 | 1.11× |
| RTX 5090 | 118.4 | 118.4–118.7 | 102.6 | 4,991 | 1.95× |
| RTX PRO 6000 | 110.7 | 110.5–110.9 | 103.0 | 4,973 | 1.83× |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 6.8 | 6.8–6.8 | 216,627.0 | 151 | 0.12× |
| Tesla V100 | 40.0 | 40.0–40.0 | 41,374.8 | 792 | 0.71× |
| RTX 3090 | 56.1 | 56.1–56.2 | 20,218.4 | 1,621 | 1.00× |
| RTX 3090 Ti | 61.6 | 61.6–61.7 | 17,719.7 | 1,849 | 1.10× |
| RTX 4090 | 64.0 | 63.9–64.0 | 9,171.7 | 3,573 | 1.14× |
| RTX 5080 | 60.4 | 60.4–60.4 | 12,493.0 | 2,623 | 1.08× |
| RTX 5090 | 101.4 | 101.2–101.5 | 7,081.2 | 4,627 | 1.81× |
| RTX PRO 6000 | 94.1 | 93.9–94.1 | 6,723.0 | 4,874 | 1.68× |

</details>

## Ternary Bonsai 2.5 27B

[PTQ1_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-all) with INT8 KV on all eight GPUs.

<details>
<summary>GPU weights without drafts</summary>

**512 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 27.8 | 27.8–27.8 | 1,924.7 | 266 | 0.29× |
| Tesla V100 | 67.3 | 67.3–67.4 | 611.8 | 837 | 0.70× |
| RTX 3090 | 96.2 | 96.0–96.3 | 251.7 | 2,035 | 1.00× |
| RTX 3090 Ti | 104.0 | 103.8–104.0 | 213.8 | 2,395 | 1.08× |
| RTX 4090 | 140.6 | 140.5–141.0 | 112.1 | 4,569 | 1.46× |
| RTX 5080 | 135.1 | 135.1–135.1 | 142.1 | 3,603 | 1.40× |
| RTX 5090 | 229.8 | 229.5–230.9 | 82.8 | 6,182 | 2.39× |
| RTX PRO 6000 | 209.2 | 208.3–212.7 | 85.4 | 5,999 | 2.18× |

**32,768 prompt tokens**

| GPU | Decode (tok/s) | Min–max | TTFT (ms) | Prefill (tok/s) | vs 3090 |
|---|---:|---:|---:|---:|---:|
| Tesla P40 | 20.0 | 20.0–20.0 | 216,523.9 | 151 | 0.23× |
| Tesla V100 | 60.2 | 60.1–60.2 | 40,633.8 | 806 | 0.71× |
| RTX 3090 | 85.2 | 85.1–85.4 | 17,434.2 | 1,880 | 1.00× |
| RTX 3090 Ti | 92.3 | 92.2–92.3 | 14,954.0 | 2,191 | 1.08× |
| RTX 4090 | 110.5 | 110.3–110.6 | 7,672.6 | 4,271 | 1.30× |
| RTX 5080 | 105.8 | 105.8–105.9 | 10,064.4 | 3,256 | 1.24× |
| RTX 5090 | 169.2 | 168.6–169.2 | 5,807.3 | 5,643 | 1.99× |
| RTX PRO 6000 | 155.6 | 155.5–158.3 | 5,651.6 | 5,798 | 1.83× |

</details>

## Drafting and first-token latency

We compared each draft setting with plain decoding on the same host, weights, table and prompt length.
Each row below covers eight GPUs and two lengths. Positive TTFT changes mean a longer wait.

| Model and drafts | Median decode change | Median TTFT change | Accepted at 32,768 tokens |
|---|---:|---:|---:|
| Qwen4 UD-IQ4_XS, IQ4_NL in RAM\*, MTP 3 | +38.0% to +88.8% | +0.7% to +23.9% | 1,943 / 3,342 |
| Qwen4 UD-IQ4_XS, BF16 on disk, MTP 3 | +36.9% to +83.4% | −82.6% to +11.0% | 1,951 / 3,336 |
| Inkling 2 Mini, DSpark 3 | +13.8% to +51.7% | −0.2% to +0.9% | 1,824 / 3,608 |

\* [BF16 is recommended for quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).
The largest TTFT decrease followed [server order](#file-cache-and-run-order-on-the-rtx-3090-ti) on the RTX 3090 Ti.
On the other seven GPUs the BF16 change ranged from −0.9% to +11.0%.

Including the GeForce sweep, all 112 comparisons had higher median decode rates with drafts.
In 106 of them the first token took longer. We counted shared baselines once, for a total of
600 measured requests. The order check below adds 12 requests.

Of 336 drafted answers, 12 differed from plain decoding by text hash. Seven were Qwen3.8 on
the RTX 4090, three were Qwen3.8 on the RTX 5090 and two were Ternary Bonsai on the RTX 5090.
The timings include these answers.

Across the two Qwen4 table configurations, 172 of 180 matched requests produced different text
(112 of 120 for UD-IQ4_XS and all 60 for IQ2_S). Each pair used the same GPU model, weights, prompt and draft settings.
Several pairs reuse a prompt with another setting. A different continuation can change the work per token. The hashes do not measure quality.

### File cache and run order on the RTX 3090 Ti

With the BF16 table on disk, the first server on this host took much longer to return a token after a long prompt.
We rented the same host again and reversed the order. The delay moved with the first server.
Each server had a separate warmup at both lengths. The main tables keep the original
order for all GPUs. **Do not attribute the RTX 3090 Ti latency difference to MTP.**

| Prompt | Run | First server | TTFT (ms) | Decode (tok/s) | Second server | TTFT (ms) | Decode (tok/s) |
|---:|---|---|---:|---:|---|---:|---:|
| 512 | Original | Off | 110.9 | 155.7 | MTP 3 | 112.4 | 255.9 |
| 512 | Reversed | MTP 3 | 111.7 | 208.9 | Off | 111.5 | 186.4 |
| 32,768 | Original | Off | 25,039.8 | 154.2 | MTP 3 | 4,352.6 | 262.6 |
| 32,768 | Reversed | MTP 3 | 24,382.2 | 216.0 | Off | 4,221.6 | 177.5 |

In the reversed run, Linux charged 617–799 MiB of storage reads per measured long request to
the first server and 2–8 MiB to the second (`read_bytes` in `/proc/<pid>/io`).
These counts include all files the process read. They do not identify individual table rows.
For each draft setting, decode was faster when it ran second. All 12 answers matched their
counterparts in the original order.
For a comparison on your host, test both orders and record the time to first token separately.

## Hardware

The Tesla P40 uses Pascal (sm_61) and has 22.5 GiB available with ECC enabled. The Tesla V100 is the 32 GB SXM2 (Volta, sm_70).
The RTX PRO 6000 is the Blackwell Server Edition. Each host ran one GPU.
The configured and enforced limits matched the default reported by the board.
We sampled power, temperature and thermal slowdown flags every 500 ms.
No sample in these runs flagged a hardware or software thermal slowdown.

The P40 host for the BF16 run had enough system RAM for the entire BF16 table. File residency allows the OS to keep pages in memory. This run does not measure a host with less RAM than the file size.

The columns identify the CPU and NVIDIA driver for each workload. Some cards ran the BF16 test on a second host.

| GPU | VRAM (GB) | Limit (W) | BF16 run CPU · driver | IQ4_NL and other runs CPU · driver |
|---|---:|---:|---|---|
| Tesla P40 | 24 | 250 | Xeon E5-2680 v4 @ 2.40GHz · 580.196.07 | Ryzen 7 5700G · 580.196.07 |
| Tesla V100 | 32 | 300 | Xeon Gold 6130 · 580.126.09 | Xeon Gold 6130 · 580.126.09 |
| RTX 3090 | 24 | 350 | EPYC 7543 · 595.99.02 | EPYC 7642 · 620.73.04 |
| RTX 3090 Ti | 24 | 450 | Core i7-9700K · 580.178.04 | Ryzen 5 3600 · 620.73.04 |
| RTX 4090 | 24 | 450 | EPYC 7713 · 595.99.02 | AMD engineering sample · 610.57.04 |
| RTX 5080 | 16 | 360 | Core Ultra 5 250KF Plus · 595.99.02 | Core Ultra 5 250KF Plus · 595.99.02 |
| RTX 5090 | 32 | 575 | EPYC 9755 · 620.70.06 | EPYC 7B13 · 580.178.04 |
| RTX PRO 6000 | 96 | 600 | Xeon 6767P · 580.95.05 | EPYC 9754 · 580.126.09 |

The RTX 5080 kept Qwen4 and Inkling experts in pinned system RAM with a device cache.
On Qwen4, the cache held 7,656 MiB without drafts and 7,354 MiB with MTP in the IQ4_NL run.
The corresponding sizes were 7,851 and 7,549 MiB in the BF16 run. Inkling used 8,189 MiB in both modes.
These rows depend on the CPU, PCIe link and cache contents.

## Reproduce the comparison

On 16 December 2026 we used the [Linux release](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-15.2)
from [97e2c59](https://github.com/iamwavecut/ninfer-all/tree/97e2c59172ec1da6862768ac376572e7b580be21).
Pascal and Volta used CUDA 12.9. The RTX cards used CUDA 13.4.
The [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) include additional measurements
for the RTX 3090 Ti, RTX 5080 and RTX PRO 6000 Server Edition.
We loaded those keys over the built-in profiles at startup. The release alone lacks the added keys.
To build the same routes, use the [profile table](https://github.com/iamwavecut/ninfer-all/blob/master/src/runtime/engine/device_profiles.json)
as `src/runtime/engine/device_profiles.json` in the release source before [building on Linux](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html).

1. Download the linked artifact for the model. For both Qwen4 artifacts, also download the [table for the selected run](#qwen4-35b-a3b).
2. Start a fresh server for each configuration. Set `WEIGHTS` to the artifact path.
   Apply the model and placement options below before you start the server.

   ```bash
   ninfer-serve "$WEIGHTS" --host 127.0.0.1 --port 18431 --max-context 33792 \
     --max-concurrency 1 --prefill-chunk 1024 --kv-dtype int8 --no-prefix-reuse --spec none
   ```

   - For Qwen4, append `--ngram-table "$TABLE" --ngram-residency disk`. Set `TABLE` to the BF16 file.
     To reproduce the IQ4_NL speed tests, select that file and change `disk` to `ram`.
   - For host experts, append `--expert-residency host --expert-cache-mib 8192`.
   - For the cross-card drafting tables, replace `--spec none` with `--spec mtp --draft-tokens 3` or `--spec dspark --draft-tokens 3`.
   - For the [GeForce settings](#geforce-peaks), use `--spec mtp` or `--spec dflash2` with the indicated `--draft-tokens`.
     Add `--draft-min-p` only where the table gives a floor.

3. Run the [client](https://github.com/iamwavecut/ninfer-all/blob/master/tools/bench/compare_contexts.py) from a checkout
   that includes [the source revision](https://github.com/iamwavecut/ninfer-all/tree/7c39f7749efdf3a0ea5ab4181e3912ec9a0fb409).

   ```bash
   python3.11 tools/bench/compare_contexts.py > samples.jsonl
   ```

The client renders a user message with the model’s chat template and requests thinking off.
It tokenizes the source as ordinary text and omits paragraphs that repeat a 32-token span.
It checks all overlapping windows in the final prompt, including the template and instruction.
The short prompt uses the start of the same source and retains the task at the end.
Token boundaries can differ between models. Each GPU receives the same IDs for a given artifact, task and length.

The first pair uses a separate maintainer guide to warm both lengths. Exclude it from the results.
The three measured pairs alternate which length runs first. The client sends one
[completion](https://iamwavecut.github.io/ninfer-all/docs/completion.html) at a time with greedy decoding and
`ignore_eos` to keep the output at 129 tokens. Each request starts with zero cached prompt tokens.
The server and any expert cache stay warm. For Qwen4 we loaded all 10.73 GiB of IQ4_NL into RAM or read BF16 rows on demand.
The 40.96 GB (38.15 GiB) BF16 file need not fit in RAM. We used the default buffered reads and
no application row cache. We verified each download and did not flush the OS page cache.
These timings include any page misses during inference. They do not measure cold disk access.
The explicit draft settings omit automatic context lookup and adaptive draft selection.
For each artifact and table, start without drafts. Then run the draft settings in table order.
The [run order control](#file-cache-and-run-order-on-the-rtx-3090-ti) adds a separate pass with MTP first. The timings exclude startup, tokenization and HTTP transport.
Inkling uses 2,048-token prompt chunks internally. With host experts and no drafts it processes spans of 4,096 tokens.
