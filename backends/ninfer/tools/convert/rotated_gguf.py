"""Matrices a GGUF stores over Hadamard-rotated inputs (PrismML's `prism.hadamard.*` metadata).

Such a matrix W is stored as W', and its product rotates the activation by H, the normalized
Sylvester Walsh-Hadamard transform of each block of consecutive inputs, with a sign per input width:

| `sign_mode` | stored W' | product |
|---|---|---|
| `identity` | W H | W' (H x) |
| `explicit` | W diag(s) H | W' (H diag(s) x) |
| `explicit-post` | W H diag(s) | W' (diag(s) H x) |

The Engine multiplies by H diag(s) x, so a Use carries the first two as they are, `identity` with
signs of one. The signs of the third move into the matrix, W' diag(s) = W H, whose Use has signs of
one too: a ternary value changes its sign exactly.

A token table named by `inverse_weight_names` holds H diag(s) e for each embedding e, which the Engine
restores as diag(s) H z after the gather. Under `tied_output` (metadata version 2) it is the output head
too: e x = z (H diag(s) x), the product of an `explicit` matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .sources.gguf import (TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_TQ1_0, TYPE_TQ2_0, GGUFFile,
                           TernaryBlocks, decode_ptq1_0, encode_ptq1_0)

# The values of one transform block the Engine has kernels for.
HADAMARD_BLOCKS = (512, 1024, 4096)
VERSIONS = (1, 2)
TOKEN_TABLE = "token_embd.weight"
HEADER = {
    "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
    "prism.hadamard.axis": "input-last-dimension",
}
SIGN_MODES = ("identity", "explicit", "explicit-post")
# The ternary types whose rows are stored as PTQ1_0 blocks: 128 values a scale, 1.75 bits a value.
TERNARY_TYPES = frozenset((TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_TQ1_0, TYPE_TQ2_0))


@dataclass(frozen=True)
class Rotation:
    """The matrices a GGUF stores rotated in blocks of `block` inputs, and the signs of every input
    width: `signs` go to the Uses, `folded` (`explicit-post`) into the stored columns. `table`: the
    token table is stored rotated too, and with `tied` it is the output head."""

    names: frozenset[str]
    signs: dict[int, torch.Tensor]
    folded: dict[int, np.ndarray]
    block: int = 1024
    table: bool = False
    tied: bool = False

    def covers(self, tensor: str) -> bool:
        return tensor in self.names or (self.table and tensor == TOKEN_TABLE)


def is_rotated(gguf: GGUFFile) -> bool:
    return any(key.startswith("prism.hadamard.") for key in gguf.kv)


def read_rotation(gguf: GGUFFile) -> Rotation:
    """The rotation the metadata describes, or an error where it is none the Engine multiplies."""

    kv = gguf.kv
    for key, expected in HEADER.items():
        if kv.get(key) != expected:
            raise ValueError(f"{gguf.path}: {key} = {kv.get(key)!r}, expected {expected!r}")
    if kv.get("prism.hadamard.version") not in VERSIONS:
        raise ValueError(f"{gguf.path}: prism.hadamard.version = "
                         f"{kv.get('prism.hadamard.version')!r}, expected 1 or 2")
    block = kv.get("prism.hadamard.block_size")
    if block not in HADAMARD_BLOCKS:
        raise ValueError(f"{gguf.path}: prism.hadamard.block_size = {block!r}, expected one of "
                         f"{', '.join(map(str, HADAMARD_BLOCKS))}")
    mode = kv.get("prism.hadamard.sign_mode")
    if mode not in SIGN_MODES:
        raise ValueError(f"{gguf.path}: prism.hadamard.sign_mode = {mode!r}, expected one of "
                         f"{', '.join(SIGN_MODES)}")
    names = frozenset(kv.get("prism.hadamard.weight_names") or ())
    missing = sorted(names - set(gguf.tensors))
    if not names or missing:
        raise ValueError(f"{gguf.path}: prism.hadamard.weight_names "
                         + (f"names absent tensors {missing[:3]}" if names else "is empty"))
    widths = {int(gguf.info(name).shape[-1]) for name in names}
    inverse = tuple(kv.get("prism.hadamard.inverse_weight_names") or ())
    if inverse not in ((), (TOKEN_TABLE,)):
        raise ValueError(f"{gguf.path}: prism.hadamard.inverse_weight_names = {list(inverse)}; only "
                         f"{TOKEN_TABLE} may be stored inverse-rotated")
    table, tied = bool(inverse), kv.get("prism.hadamard.tied_output") is True
    if tied and (not table or "output.weight" in gguf.tensors):
        raise ValueError(f"{gguf.path}: prism.hadamard.tied_output needs an inverse-rotated "
                         f"{TOKEN_TABLE} and no output.weight")
    if table:
        if mode == "explicit-post":
            raise ValueError(f"{gguf.path}: an inverse-rotated {TOKEN_TABLE} needs the signs before "
                             "the transform")
        widths.add(int(gguf.info(TOKEN_TABLE).shape[-1]))
    if any(width % block for width in widths):
        raise ValueError(f"{gguf.path}: rotated input widths {sorted(widths)} are not whole "
                         f"{block}-value blocks")
    ones = {width: torch.ones(width) for width in widths}
    if mode == "identity":
        return Rotation(names, ones, {}, block, table, tied)
    stored = [int(width) for width in kv.get("prism.hadamard.sign_widths") or ()]
    values = np.asarray(kv.get("prism.hadamard.sign_values") or (), dtype=np.int64)
    if (len(set(stored)) != len(stored) or not widths <= set(stored)
            or values.size != sum(stored) or not np.all(np.abs(values) == 1)):
        raise ValueError(f"{gguf.path}: prism.hadamard.sign_values must hold one +-1 value for "
                         f"every input of the widths {sorted(widths)}")
    ends = np.cumsum(stored)
    signs = {width: values[end - width:end].astype(np.int8)
             for width, end in zip(stored, ends.tolist()) if width in widths}
    if mode == "explicit-post":
        plain = sorted(name for name in names if gguf.stored_type(name) not in TERNARY_TYPES)
        if plain:
            raise ValueError(f"{gguf.path}: {plain[0]}: signs behind the transform move into "
                             "ternary matrices only")
        return Rotation(names, ones, signs, block)
    return Rotation(names, {width: torch.from_numpy(value.astype(np.float32))
                            for width, value in signs.items()}, {}, block, table, tied)


def ternary_rows(gguf: GGUFFile, tensor: str, index: np.ndarray,
                 columns: np.ndarray | None = None) -> np.ndarray:
    """Rows `index` of a ternary matrix as PTQ1_0 blocks, `uint8 [rows, row bytes]`, column c times
    `columns[c]` (+-1). PTQ1_0 rows without `columns` are the stored bytes."""

    type_id = gguf.stored_type(tensor)
    if type_id == TYPE_PQ2_0:
        first = int(index.min())
        span = gguf.read_ternary(tensor, first, int(index.max()) + 1)
        blocks = TernaryBlocks(span.values[index - first], span.scales[index - first])
    elif type_id == TYPE_PTQ1_0:
        raw = gguf.read_rows(tensor, index)
        if columns is None:
            return raw
        blocks = decode_ptq1_0(raw.reshape(raw.shape[0], -1, 28))
    else:
        # The reader hands TQ1_0 and TQ2_0 out as Q2_0 blocks, the scale of 256 values in four.
        raw = gguf.read_rows(tensor, index)
        pairs = raw.reshape(raw.shape[0], -1, 2, 18)
        codes = pairs[..., 2:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8) & 3
        blocks = TernaryBlocks(codes.reshape(*pairs.shape[:2], 128).astype(np.int8) - 1,
                               np.ascontiguousarray(pairs[..., 0, :2]).view("<f2")[..., 0])
    values = blocks.values
    if columns is not None:
        values = values * columns.reshape(1, -1, 128)
    return encode_ptq1_0(values, blocks.scales).reshape(len(index), -1)


__all__ = ["HADAMARD_BLOCKS", "Rotation", "TERNARY_TYPES", "is_rotated", "read_rotation",
           "ternary_rows"]
