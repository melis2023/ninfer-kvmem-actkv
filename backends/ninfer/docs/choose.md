# Choose a model

Start with the free memory on your GPU. Check available system RAM and disk space before downloading.
The [GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) distinguishes tested cards from build targets.

## Choose a starting point

| Your goal | Try this first | Check before launch |
|---|---|---|
| Run on an 8–12 GB card | [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#inkling-2-mini) or [a small-card recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#cards-of-8-to-12-gb) | Leave space for the desktop and KV cache. |
| Use Qwen4 on a small GPU | [Qwen4-35B-A3B IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen4-35b-a3b) with host or disk experts | The 8 GB case is an estimate. Pinning the experts needs about 11.3 GiB of RAM. |
| Generate code on an RTX 4090 or 5090 | [Qwen4 or Qwen3.8](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) | Compare the three-task median at your prompt length. For Qwen4, [use BF16 for quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality). |
| Run a dense model | [Ternary Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#ternary-bonsai-25-27b) | Compare [prompt speed and capacity](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-25-27b) for PQ2_0 and PTQ1_0. |
| Run a large MoE | [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen38-flash-next) or [DeepSeek-V4.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#deepseek-v41-flash) | Include the separate table in the download budget. Check the release variant. |
| Process images | [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#images-and-video) or [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html) | Verify the artifact includes the vision tower and reserve its working memory. |
| Control a cursor | [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) | Use the step API. A step returns actions. |

![GPU memory examples. Dense weights stay resident. Routed experts can use GPU memory, system RAM or disk.](assets/gpu-memory.svg)

## Budget the three kinds of storage

1. **Disk.** Add every file in the [download catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html). Include the matching [table](https://iamwavecut.github.io/ninfer-all/docs/models.html#n-gram-tables) and any separate adapter.
2. **System RAM.** With `--expert-residency host`, reserve pinned memory for routed experts. Use `disk` if this allocation fails.
3. **GPU memory.** Reserve space for resident weights, the expert cache, KV, temporary buffers and the selected draft or vision components.

A mixture of experts (MoE) routes each token to a subset of its experts.
[Changing their placement](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts) can reduce GPU memory use.
Dense models have no routed experts. For these models, reduce context length or choose smaller weights.

## Check the result

Choose [one recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html). Start with one request. Check the [startup memory report](https://iamwavecut.github.io/ninfer-all/docs/cli.html#startup-memory-profile).
Then increase context or concurrency one at a time. Check [what fits in memory](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#what-fits-by-memory) and [compare prompt and decode speeds](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html).

![Download totals in GiB, including separate table files.](assets/model-downloads.svg)
