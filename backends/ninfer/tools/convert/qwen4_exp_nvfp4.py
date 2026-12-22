"""ModelOpt NVFP4 routed experts of a Qwen4 MoE checkpoint as ggml NVFP4 block banks.

ModelOpt stores an NVFP4 matrix as packed E2M1 codes (`weight`, U8 ``[n, k / 2]``), an E4M3 scale
for each 16 values (`weight_scale`) and one FP32 multiplier for the whole matrix
(`weight_scale_2`): a weight is ``code * scale * weight_scale_2``. A ggml NVFP4 block holds the
same code and scale bytes in another order (gguf_blocks.nvfp4_blocks), so a bank keeps the
checkpoint's words, and the three multipliers of an expert go to its layer's `moe/expert_scales`,
which the expert kernels apply in FP32: gate and up before SwiGLU, down after its product.

`input_scale`, the calibrated multiplier of a matrix's NVFP4 activations, is not stored: the
engine's expert kernels choose their activation scales from each call's values.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from .gguf_blocks import dequantize_nvfp4, nvfp4_blocks
from .sources.logical import EncodedRows, LogicalSource
from .sources.nvfp4 import Nvfp4Matrix
from .sources.safetensors import SafetensorsSource

ROLES = ("gate", "up", "down")


def with_expert_scales(config: dict) -> dict:
    """The HF config with `expert_output_scales` set: the model declares `moe/expert_scales`."""
    out = deepcopy(config)
    out.get("text_config", out)["expert_output_scales"] = True
    return out


def expert_prefix(store: SafetensorsSource, layer: int, expert: int, role: str) -> str:
    """The checkpoint's name of one routed expert matrix of source layer `layer`."""
    leaf = f"layers.{layer}.mlp.experts.{expert}.{role}_proj"
    for root in ("model.language_model.", "model."):
        if store.has(root + leaf + ".weight"):
            return root + leaf
    raise ValueError(f"{store.path}: no routed expert matrix {leaf}")


def nvfp4_expert_source(store: SafetensorsSource, prefix: str,
                        shape: tuple[int, int]) -> LogicalSource:
    """The matrix's stored codes and block scales as ggml NVFP4 rows; its values are those words'
    (``code * scale``), without the matrix's multiplier."""
    k = shape[1]
    if k % 64:
        raise ValueError(f"{prefix}: ggml NVFP4 rows need whole 64-value blocks")
    matrix = Nvfp4Matrix(store, prefix, shape)
    if not matrix.multiply:
        raise ValueError(f"{prefix}: expected ModelOpt NVFP4 with a matrix multiplier")

    def blocks(first: int, last: int) -> np.ndarray:
        codes, scales = matrix.words(first, last)
        return nvfp4_blocks(codes.numpy(), scales.numpy())

    def encoded(first: int, last: int) -> EncodedRows:
        return EncodedRows("gguf_nvfp4", torch.from_numpy(blocks(first, last)),
                           torch.empty(0, dtype=torch.float16))

    def values(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, -(-end // k)
        decoded = dequantize_nvfp4(blocks(first, last)).reshape(-1)
        return torch.from_numpy(decoded[begin - first * k:end - first * k].copy())

    return LogicalSource(shape, f"{store.path}:{prefix} (NVFP4 blocks)", values, encoded)


def expert_scales_source(store: SafetensorsSource, layer: int, experts: int) -> LogicalSource:
    """FP32 ``[experts, 3]``: each routed expert's `weight_scale_2` of gate, up and down."""
    cache: list[torch.Tensor] = []

    def read(begin: int, end: int) -> torch.Tensor:
        if not cache:
            out = torch.empty((experts, 3), dtype=torch.float32)
            for expert in range(experts):
                for column, role in enumerate(ROLES):
                    name = expert_prefix(store, layer, expert, role) + ".weight_scale_2"
                    info = store.describe(name)
                    if info.dtype != "F32" or info.shape not in ((), (1,)):
                        raise ValueError(f"{name}: expected one FP32 multiplier")
                    out[expert, column] = store.read_flat(name)[0]
            if not bool(torch.isfinite(out).all()) or bool((out <= 0).any()):
                raise ValueError(f"layer {layer}: expert multipliers must be finite and positive")
            cache.append(out.reshape(-1))
        return cache[0][begin:end]

    return LogicalSource((experts, 3), f"{store.path}:layer {layer} weight_scale_2", read)
