# SoloSpec draft pass (exp/solospec)

SoloSpec turns a frozen target model into its own diffusion drafter: a LoRA
adapter makes the target propose a block of masked tokens with bidirectional
attention, then the adapter is turned off and the unchanged target verifies the
block causally, keeping the accepted prefix. The output distribution is the
target's.

## What this branch ports

The reference is NVIDIA's `nvidia/Qwen3.8-27B-SoloSpec` adapter and the vLLM
integration (`vllm-project/vllm#71379`, closed, unmerged).

| Piece | Here | State |
| --- | --- | --- |
| PEFT adapter read and module mapping | `tools/convert/solospec.py` | done, tested |
| LoRA applied only inside a draft pass | runtime LoRA path | not started |
| Non-causal draft block over the target's layers | DFlash2's block machinery | not started |
| Recurrent (GDN) state read without storing | GDN kernels | not started |
| Carry from the verifier's top-k into the next block | sampling path | not started |
| LiteTree draft tree head | new Op | not started |
| Adapter training | outside this repository | not in scope |

## Why the runtime path is the hard part

Our DFlash2 drafter is a separate model with its own layers; SoloSpec drafts
with the target's own layers. It therefore needs:

1. a LoRA product beside a layer's own weight, switched per pass, without a copy
   of the target weight (`adapter.py` in the vLLM PR);
2. a bidirectional mask for the draft block while the verification stays causal;
3. Gated DeltaNet and Mamba layers that read the committed state and store
   nothing (`MambaBase.supports_read_only_pass`);
4. the carry, which seeds each draft row from the verifier's top-k.

## Limits of the current work

- The released adapter is trained for `Qwen3.8-27B`, a dense model this host no
  longer holds. Another target needs its own trained adapter, so no end-to-end
  check is possible here yet.
- The first stage is therefore validated on its own: the adapter reader is
  tested against synthetic PEFT files (`tests/convert/test_solospec.py`).

## First stage

`tools/convert/solospec.py` reads `adapter_config.json` and
`adapter_model.safetensors`, pairs each module's `lora_A`/`lora_B`, drops PEFT's
`base_model.model.` prefix, transposes a `fan_in_fan_out` target's A, and reports
`scale = lora_alpha / r`. The draft-pass product of one entry is
`y += scale * B (A x)`.
