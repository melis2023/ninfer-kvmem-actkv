"""BF16 matrices in 12 bits a value, exactly (the bf16_c12 formats of tools/artifact/formats.py)."""

from __future__ import annotations

from math import prod

import numpy as np
import torch

from tools.artifact.formats import BF16_C12_G256, BF16_C12_G320, CodedBf16Format

from .sources.logical import EncodedRows, LogicalSource

EXCEPTIONS = 7  # a block's tail holds


def coded_format(columns: int) -> CodedBf16Format | None:
    """The format of a matrix of `columns` columns; None when no block divides its rows."""
    for spec in (BF16_C12_G320, BF16_C12_G256):
        if columns % spec.block_elements == 0:
            return spec
    return None


def encode(words: np.ndarray, spec: CodedBf16Format) -> np.ndarray | None:
    """`words` (uint16 [rows, columns]) as uint8 [rows, row bytes]; None when a block has more
    values below its base's range than its tail holds."""
    size = spec.block_elements
    blocks = words.reshape(-1, size)
    high = (blocks >> 8 & 0x7F).astype(np.int16)
    base = np.maximum(high.max(axis=1) - 7, 0)
    below = high < base[:, None]
    count = below.sum(axis=1)
    if count.max(initial=0) > EXCEPTIONS:
        return None
    code = np.where(below, 0, high - base[:, None]).astype(np.uint8) | (blocks >> 12 & 8).astype(
        np.uint8)
    out = np.zeros((len(blocks), spec.block_bytes), np.uint8)
    out[:, :size] = blocks & 0xFF
    eights = code.reshape(len(blocks), -1, 8)
    out[:, size:size // 2 * 3] = (eights[..., :4] | eights[..., 4:] << 4).reshape(len(blocks), -1)
    tail = np.zeros((len(blocks), 8), "<u2")
    tail[:, 0] = base | count << 8
    block, index = np.nonzero(below)
    slot = np.arange(len(block)) - np.repeat(np.cumsum(count) - count, count)
    tail[block, 1 + slot] = index | high[block, index].astype(np.uint16) << 9
    out[:, size // 2 * 3:] = tail.view(np.uint8)
    return out.reshape(len(words), -1)


def decode(rows: np.ndarray, spec: CodedBf16Format) -> np.ndarray:
    """The BF16 words (uint16 [rows, columns]) of encoded rows."""
    size = spec.block_elements
    blocks = np.ascontiguousarray(rows).reshape(-1, spec.block_bytes)
    packed = blocks[:, size:size // 2 * 3].reshape(len(blocks), -1, 4)
    code = np.concatenate([packed & 15, packed >> 4], axis=2).reshape(len(blocks), size)
    tail = np.ascontiguousarray(blocks[:, size // 2 * 3:]).view("<u2")
    high = (code & 7) + (tail[:, :1] & 0xFF)
    for slot in range(EXCEPTIONS):
        block = np.nonzero(tail[:, 0] >> 8 > slot)[0]
        word = tail[block, 1 + slot]
        high[block, word & 511] = word >> 9
    words = blocks[:, :size] | high.astype(np.uint16) << 8 | (code & 8).astype(np.uint16) << 12
    return words.astype(np.uint16).reshape(len(rows), -1)


def coded_bf16_source(source: LogicalSource) -> LogicalSource | None:
    """A BF16 matrix with its rows in the 12-bit form, or None when it has none: its values are no
    BF16 words, no block divides its rows, or a block's values span too many exponents."""
    spec = coded_format(source.shape[1]) if len(source.shape) == 2 else None
    if spec is None:
        return None
    values = source.values(0, prod(source.shape))
    if values.dtype != torch.bfloat16:
        return None
    words = values.contiguous().view(torch.int16).numpy().view(np.uint16)
    rows = encode(words.reshape(source.shape), spec)
    if rows is None:
        return None
    codes = torch.from_numpy(rows)
    return LogicalSource(
        source.shape, source.label + "[12-bit]", source.values,
        lambda first, last: EncodedRows(spec.name, codes[first:last],
                                        torch.empty(0, dtype=torch.float16)))
