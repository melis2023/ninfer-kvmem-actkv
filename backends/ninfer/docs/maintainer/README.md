# Maintainer guide

Choose the boundary that owns the change. Start with [Engine architecture](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html)
for request flow and ownership. Follow the [engineering rules](https://iamwavecut.github.io/ninfer-all/CONTRIBUTING.html#engineering-rules) for all changes.

## Execution

| Question | Reference |
|---|---|
| Which layers and weights belong to a model? | [Qwen3.5](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html) · [Flash-Next and Qwen4](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen4-exp-model.html) |
| How can a model use multiple GPUs? | [Layer pipelines](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html) · [Tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html) |
| How does the engine draft and verify tokens? | [DFlash and DFlash2](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html) · [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) · [ReplaySSM](https://iamwavecut.github.io/ninfer-all/docs/maintainer/replayssm-gdn.html) |
| How do I qualify a kernel? | [Op development](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html) · [Precision options](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html) |

## Storage and memory

- The [artifact specification](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html) defines the file set, object references and binding rules.
  [Numeric formats](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html) define values. [Storage layouts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/storage-layouts.html) define byte positions.
- The [scheduler and resource manager](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html) decide which checkpoints to retain.
  The [paged KV store](https://iamwavecut.github.io/ninfer-all/docs/maintainer/paged-kv-cache.html) manages physical pages.
- The [hybrid cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html) uses shared prefix blocks and state snapshots.
  See [server configuration](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html) for user settings.

## Development and release

[Build system](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html) · [Tests](https://iamwavecut.github.io/ninfer-all/tests/) · [Logging](https://iamwavecut.github.io/ninfer-all/docs/maintainer/logging.html) ·
[Launcher profiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) · [Release process](https://iamwavecut.github.io/ninfer-all/docs/maintainer/release-process.html)
