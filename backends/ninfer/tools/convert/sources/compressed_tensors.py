"""Interpret the current compressed-tensors FP8/NVFP4 fields and scale semantics, and OrbitQuant's.

The matrix resolver also accepts direct tensors. Resolution remains lazy so a
recipe can replace an unused checkpoint source before its weights are inspected.
"""

from __future__ import annotations

from math import prod

import torch

from tools.artifact.codecs.fp8_row import validate_fp8_row_words

from .logical import EncodedRows, LogicalSource
from .nvfp4 import Nvfp4Matrix
from .orbitquant import TILES, stq_format, stq_matrix_source
from .safetensors import SafetensorsSource, tensor_source


def compressed_matrix_source(
    store: SafetensorsSource, prefix: str, shape: tuple[int, int], format: str
) -> LogicalSource:
    """Interpret the current compressed-tensors NVFP4 or per-row FP8 representation."""
    if format == "nvfp4":
        return Nvfp4Matrix(store, prefix, shape).source()
    if format != "fp8_e4m3fn_row_bf16":
        raise ValueError(f"unsupported encoded source format {format}")
    n, k = shape

    def signature(name: str, expected: tuple[int, ...], dtype: str) -> None:
        info = store.describe(name)
        if info.shape != expected or info.dtype != dtype:
            raise ValueError(
                f"{name}: expected {dtype}{expected}, got {info.dtype}{info.shape}"
            )

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= n:
            raise ValueError(f"{prefix}: invalid encoded rows [{begin},{end})")
        weight, scale = f"{prefix}.weight", f"{prefix}.weight_scale"
        signature(weight, shape, "F8_E4M3")
        info = store.describe(scale)
        if info.dtype not in ("BF16", "F32"):
            raise ValueError(f"{scale}: expected BF16 or F32 scales")
        if prod(info.shape) not in (1, n):
            raise ValueError(
                f"{scale}: expected one scale per row or one global scale"
            )
        codes = (
            store.read_flat(weight, begin * k, end * k)
            .view(torch.uint8)
            .reshape(end - begin, k)
        )
        if prod(info.shape) == n:
            scales = store.read_flat(scale, begin, end)
        else:
            # Per-tensor FP8 (ModelOpt): replicate the global scale to every
            # requested row, the only row-scaled FP8 representation in the v3
            # container.
            scales = store.read_flat(scale).repeat(end - begin)
        if scales.dtype == torch.float32:
            # The v3 row format stores BF16 scale words; ModelOpt checkpoints
            # keep FP32 scales, so round them once at this boundary.
            scales = scales.to(torch.bfloat16)
        validate_fp8_row_words(codes, scales)
        return EncodedRows(format, codes, scales)

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, (end + k - 1) // k
        words = encoded(first, last)
        values = words.codes.view(torch.float8_e4m3fn).float() * words.scales.float()[:, None]
        return values.reshape(-1)[begin - first * k : end - first * k]

    return LogicalSource(shape, f"{store.path}:{prefix} ({format})", read, encoded)


def matrix_source(
    store: SafetensorsSource,
    name: str,
    shape: tuple[int, int],
    format: str | None = None,
) -> LogicalSource:
    """Resolve the selected matrix's encoding lazily, after recipe source overrides."""
    prefix = name.removesuffix(".weight")
    resolved: LogicalSource | None = None

    def resolve() -> LogicalSource:
        nonlocal resolved
        if resolved is None:
            if store.has(prefix + TILES):
                resolved = stq_matrix_source(
                    store, prefix, shape, format or stq_format(store, prefix, shape)
                )
                return resolved
            if store.has(prefix + ".weight_scale_inv"):
                if format is not None:
                    raise ValueError(f"{name}: block FP8 supports decoded values, not encoded row import")
                from .block_fp8 import block_fp8_matrix_source

                resolved = block_fp8_matrix_source(store, name, shape)
                return resolved
            actual = format
            if actual is None and store.has(prefix + ".weight_packed"):
                actual = "nvfp4"
            if actual is None and store.describe(name).dtype == "U8":
                actual = "nvfp4"
            if actual is None and store.describe(name).dtype == "F8_E4M3":
                actual = "fp8_e4m3fn_row_bf16"
            resolved = (
                tensor_source(store, name, shape)
                if actual is None
                else compressed_matrix_source(store, prefix, shape, actual)
            )
        return resolved

    def encoded(begin: int, end: int) -> EncodedRows:
        reader = resolve().read_encoded
        if reader is None:
            raise ValueError(f"{name}: selected source does not provide encoded rows")
        return reader(begin, end)

    def divisor(which: str) -> bytes:
        read = getattr(resolve(), which)
        if read is None:
            raise ValueError(f"{name}: selected source does not provide {which}")
        return read()

    return LogicalSource(
        shape,
        f"{store.path}:{name}",
        lambda begin, end: resolve().values(begin, end),
        encoded,
        lambda: divisor("weight_divisor"),
        lambda: divisor("input_divisor"),
    )
