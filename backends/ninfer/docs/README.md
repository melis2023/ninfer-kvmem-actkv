# NInfer-all documentation

Run a model on an NVIDIA GPU. Use the same `.ninfer` artifact for a single command, an HTTP service or a benchmark.

## User guides

1. [Check your GPU](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) and [choose a model](https://iamwavecut.github.io/ninfer-all/docs/choose.html). Check available GPU memory, system RAM and disk space separately.
2. Install a [Linux package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html) or a [Windows package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html), or [run with Docker](https://iamwavecut.github.io/ninfer-all/docs/docker.html).
3. [Download the weights](https://iamwavecut.github.io/ninfer-all/docs/models.html) and [select a launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html).
4. [Send a chat request](https://iamwavecut.github.io/ninfer-all/#quick-start) or [run a prompt in the terminal](https://iamwavecut.github.io/ninfer-all/docs/cli.html).
5. [Compare eight GPUs](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html), [choose a Qwen drafter on GeForce](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks), [compare Qwen4 table quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality) or [find a model benchmark](https://iamwavecut.github.io/ninfer-all/docs/performance.html).
6. If the request fails, [check the symptoms](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html).

| Task | Guide |
|---|---|
| Build from source | [Linux](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html) · [Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html) · [Build options](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html) |
| Use your own client | [HTTP server](https://iamwavecut.github.io/ninfer-all/docs/serving.html) · [Chat Completions](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html) · [Responses](https://iamwavecut.github.io/ninfer-all/docs/responses.html) · [Messages](https://iamwavecut.github.io/ninfer-all/docs/messages.html) |
| Control generation | [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html) · [Typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html) · [Images and video](https://iamwavecut.github.io/ninfer-all/docs/media.html) |
| Choose flags | [Launch files](https://iamwavecut.github.io/ninfer-all/docs/configuration.html) · [CLI options](https://iamwavecut.github.io/ninfer-all/docs/options.html) · [Server options](https://iamwavecut.github.io/ninfer-all/docs/server-options.html) |
| Run a service | [Readiness and metrics](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html) · [Router](https://iamwavecut.github.io/ninfer-all/docs/routing.html) · [Request logs](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html) · [Queues](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html) |
| Fit a longer prompt | [KV memory](https://iamwavecut.github.io/ninfer-all/docs/memory.html) · [Prefix reuse](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html) · [Disk reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html) · [RTX 3090 calculator](https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html) |
| Improve throughput | [Device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) · [Drafting](https://iamwavecut.github.io/ninfer-all/docs/drafting.html) · [N-gram proposals](https://iamwavecut.github.io/ninfer-all/docs/ngram.html) · [Multiple GPUs](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html) |

## Model artifacts

Check the [download catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html) for exact file sizes and companion tables.
Use the [conversion guide](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html) if you have a checkpoint instead of a `.ninfer` file.

| Family | Start here | Further reading |
|---|---|---|
| Ternary Bonsai | [2.5](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#ternary-bonsai-25-27b) · [2](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#ternary-bonsai-2-27b) | [Long contexts](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html) |
| Qwen3.6 and Qwen3.8 | [Qwen3.6 MoE](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen36-35b-a3b-nvfp4) · [Qwen3.8 dense](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen38-27b) | [Loop adapters](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html) |
| Qwen4 | [35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html) · [Dense architecture](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html) | [Drafting](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html) · [Validation](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html) |
| Flash-Next and Edge0 | [Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html) · [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html) | [Tables](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html) · [Expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html) |
| DeepSeek | [V4.1-Flash and Coder](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html) · [1214](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#deepseek-v41-flash-1214) | [Engram](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table) · [Results](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html) |
| Other language models | [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html) · [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html) · [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html) · [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html) · [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html) · [Muse Glimmer 1.5](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) | [GGUF formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html) |
| Cursor actions | [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) | [WebSocket and HTTP](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#endpoints) |

## Development tools

- [Run tests](https://iamwavecut.github.io/ninfer-all/tests/) or [use the development tools](https://iamwavecut.github.io/ninfer-all/tools/).
- [Reproduce a benchmark](https://iamwavecut.github.io/ninfer-all/bench/) and compare it with [published results](https://iamwavecut.github.io/ninfer-all/docs/performance.html).
- [Measure perplexity](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html), [evaluate capabilities](https://iamwavecut.github.io/ninfer-all/eval/) or [use a rented host](https://iamwavecut.github.io/ninfer-all/scripts/pods/).

## Maintainer references

[Start with the architecture map](https://iamwavecut.github.io/ninfer-all/docs/maintainer/) to find execution, storage, cache and release contracts.
See [Contributing](https://iamwavecut.github.io/ninfer-all/CONTRIBUTING.html) for change requirements and [Contributors](https://iamwavecut.github.io/ninfer-all/CONTRIBUTORS.html) for credits.
