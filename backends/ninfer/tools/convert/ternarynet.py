"""TernaryNet's layout of a Qwen4 MoE GGUF, on top of llama.cpp's (qwen4_exp_gguf).

Its T-* releases store most matrices over a rotated input: the matrix multiplies H (s * x) / sqrt(B),
H the Walsh-Hadamard matrix of each B consecutive values and s signs of +-1, one vector for each input
width. The metadata ``prism.hadamard.*`` names the rotated matrices, with a block size B for each
(``block_sizes``, 0 for the default). The engine rotates the inputs of the mixers' projections, of the
routed experts and of the shared expert; a rotated hyper-connection ``up`` matrix returns to the plain
basis when it is converted (unrotated).

Two more parts are stored in two tensors of different precision:

- the routed experts of a layer: ``ffn_{gate,up,down}_exps`` and ``_exps_hi``. Row e of
  ``ffn_gu_map_{lo,hi}`` (gate and up) and ``ffn_down_map_{lo,hi}`` is expert e's place in the stack,
  negative in the one that does not hold it;
- the output head: ``output_hi`` and ``output_lo``, ``output_inv_perm[t]`` the row of token t in the
  rows of ``output_hi`` followed by those of ``output_lo``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import prod

import numpy as np
import torch

from .rotated_gguf import HEADER
from .sources.gguf import GGUFFile
from .sources.logical import EncodedRows, LogicalSource

EXPERT_ROLES = ("gate", "up", "down")
HEAD_TENSORS = ("output_hi.weight", "output_lo.weight", "output_inv_perm")
# The transform blocks of a mixer's input, as the engine's hadamard_transform takes them.
MIXER_BLOCKS = (512, 1024, 4096)
EXPERT_BLOCKS = (128, 512)

@dataclass(frozen=True)
class Rotations:
    """The block size of every rotated matrix and the signs of every input width."""

    blocks: dict[str, int] = field(default_factory=dict)
    signs: dict[int, np.ndarray] = field(default_factory=dict)


# The rotated matrices the engine reads: the text layers' mixers, experts and shared experts, and the
# hyper-connections' `up`, which the converter returns to the plain basis.
_BANK = re.compile(r"blk\.(\d+)\.ffn_(?:gate|up|down)_exps(?:_hi)?\.weight")
_SHARED = re.compile(r"blk\.(\d+)\.ffn_(?:gate|up|down)_shexp\.weight")
_MIXER = re.compile(r"blk\.(\d+)\.(?:attn_(?:q|q_gate|k|v|output|qkv|gate|qkv_gate)"
                    r"|indexer\.[qk]_proj|ssm_(?:alpha|beta|beta_alpha|out))\.weight")
_CONNECTION = re.compile(r"(?:blk\.(\d+)\.hc_(?:attn|ffn)_up|output_hc_up)\.weight")


def rotated(gguf: GGUFFile) -> bool:
    return any(key.startswith("prism.hadamard.") for key in gguf.kv)


def read_rotations(gguf: GGUFFile) -> Rotations:
    """The GGUF's rotations: metadata version 1, one block size for all, or 3, one for each. Reads the
    metadata alone, which a split GGUF keeps in its first shard."""

    kv = gguf.kv
    if not rotated(gguf):
        return Rotations()
    version = kv.get("prism.hadamard.version")
    if version not in (1, 3):
        raise ValueError(f"{gguf.path}: prism.hadamard.version = {version!r}, expected 1 or 3")
    for key, expected in (HEADER | {"prism.hadamard.sign_mode": "explicit"}).items():
        if kv.get(key) != expected:
            raise ValueError(f"{gguf.path}: {key} = {kv.get(key)!r}, expected {expected!r}")
    if kv.get("prism.hadamard.inverse_weight_names") or kv.get("prism.hadamard.gdn_v_grouped"):
        raise ValueError(f"{gguf.path}: a rotated token table or a grouped ssm_out is not this layout")
    names = list(kv.get("prism.hadamard.weight_names") or ())
    default = kv.get("prism.hadamard.block_size")
    sizes = kv.get("prism.hadamard.block_sizes")
    if (sizes is not None) != (version == 3) or (sizes is not None and len(sizes) != len(names)):
        raise ValueError(f"{gguf.path}: prism.hadamard.block_sizes must give each rotated matrix its "
                         "block (version 3)")
    blocks = {name: int(size) or default
              for name, size in zip(names, sizes if sizes is not None else [0] * len(names))}
    if not names or len(blocks) != len(names):
        raise ValueError(f"{gguf.path}: prism.hadamard.weight_names must name each matrix once")
    widths = [int(width) for width in kv.get("prism.hadamard.sign_widths") or ()]
    values = np.asarray(kv.get("prism.hadamard.sign_values") or (), dtype=np.float32)
    if len(set(widths)) != len(widths) or values.size != sum(widths) or not np.all(
            np.abs(values) == 1):
        raise ValueError(f"{gguf.path}: the rotation needs signs of +-1 for each width once")
    signs = dict(zip(widths, np.split(values, np.cumsum(widths)[:-1]))) if widths else {}
    for name, block in blocks.items():
        if type(block) is not int or block <= 0 or block & (block - 1):
            raise ValueError(f"{gguf.path}: rotation blocks of {block!r} values in {name}")
    return Rotations(blocks, signs)


@dataclass(frozen=True)
class ExpertRotation:
    """The rotation of the routed experts' inputs and middles: its block, and whether the shared
    expert reads the same rotated input and rotates its middle too."""

    block: int
    shared: bool


def expert_rotation(rotations: Rotations) -> ExpertRotation | None:
    """The routed experts' rotation, or None without one."""

    banks = {block for name, block in rotations.blocks.items() if _BANK.fullmatch(name)}
    shared = {block for name, block in rotations.blocks.items() if _SHARED.fullmatch(name)}
    if not banks and not shared:
        return None
    if len(banks) != 1 or not banks <= set(EXPERT_BLOCKS) or shared not in (set(), banks):
        raise ValueError(f"routed experts rotated in blocks of {sorted(banks)} beside shared experts "
                         f"in blocks of {sorted(shared)}: the engine takes one block size, 128 or 512")
    return ExpertRotation(next(iter(banks)), bool(shared))


def check_rotations(gguf: GGUFFile, rotations: Rotations, layers: int) -> None:
    """Refuse a rotated matrix this layout does not have, one whose width its blocks or signs do not
    cover, and routed (or shared) experts that rotate in some of the `layers` text layers only."""

    for name, block in rotations.blocks.items():
        match = next(filter(None, (pattern.fullmatch(name) for pattern in
                                   (_BANK, _SHARED, _MIXER, _CONNECTION))), None)
        if match is None or int(match.group(1) or 0) >= layers:
            raise ValueError(f"{gguf.path}: {name} is stored over a rotated input, which this recipe "
                             "does not read")
        if _MIXER.fullmatch(name) and block not in MIXER_BLOCKS:
            raise ValueError(f"{gguf.path}: {name} rotates in blocks of {block}; the engine takes "
                             f"{MIXER_BLOCKS}")
        width = gguf.info(name).shape[-1] if name in gguf.tensors else block
        if width % block or (name in gguf.tensors and width not in rotations.signs):
            raise ValueError(f"{gguf.path}: the {width} input values of {name} need signs and whole "
                             f"blocks of {block}")
    for pattern, kind in ((_BANK, "exps"), (_SHARED, "shexp")):
        if not any(map(pattern.fullmatch, rotations.blocks)):
            continue
        names = {f"blk.{layer}.ffn_{role}_{kind}.weight" for layer in range(layers)
                 for role in EXPERT_ROLES}
        names |= {name for name in gguf.tensors
                  if (match := pattern.fullmatch(name)) and int(match.group(1)) < layers}
        if plain := sorted(names - rotations.blocks.keys()):
            raise ValueError(f"{gguf.path}: the experts rotate in every text layer or in none "
                             f"({plain[:3]})")


def _held(gguf: GGUFFile, name: str, rows: int) -> int:
    """The experts of `rows` rows a stack holds. ggml writes a stack of one without its leading 1."""

    return prod(gguf.info(name).shape[:-1]) // rows


def tiers(gguf: GGUFFile, prefix: str, role: str,
          rows: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Each expert's place in `prefix`ffn_{role}_exps and in its _hi stack, -1 where it is in the
    other, or None for one stack that holds every expert in order. An expert has `rows` rows."""

    if f"{prefix}ffn_{role}_exps_hi.weight" not in gguf.tensors:
        return None
    half = "down" if role == "down" else "gu"
    places = []
    for tier, suffix in (("lo", ""), ("hi", "_hi")):
        words = gguf.read_direct(f"{prefix}ffn_{half}_map_{tier}.weight").reshape(-1)
        place = np.where(words >= 0, words, -1).astype(np.int64)
        count = _held(gguf, f"{prefix}ffn_{role}_exps{suffix}.weight", rows)
        if not np.array_equal(np.where(words >= 0, words, -1), place) or not np.array_equal(
                np.sort(place[place >= 0]), np.arange(count)):
            raise ValueError(f"{gguf.path}: {prefix}ffn_{half}_map_{tier} must place {count} experts")
        places.append(place)
    if not np.array_equal(places[0] >= 0, places[1] < 0):
        raise ValueError(f"{gguf.path}: {prefix}ffn_{half}_map must place each expert once")
    return places[0], places[1]


def expert_place(prefix: str, role: str, stacks: tuple[np.ndarray, np.ndarray] | None,
                 expert: int) -> tuple[str, int]:
    """The stack that holds expert `expert` and its place there."""

    if stacks is None:
        return f"{prefix}ffn_{role}_exps.weight", expert
    low, high = stacks
    suffix, place = ("", low[expert]) if low[expert] >= 0 else ("_hi", high[expert])
    return f"{prefix}ffn_{role}_exps{suffix}.weight", int(place)


def expected_layout(gguf: GGUFFile, expected: dict, layers: int) -> dict:
    """`expected` (qwen4_exp_gguf.expected_tensors) with the stacks and the head as the GGUF divides
    them."""

    out = dict(expected)
    for layer in range(layers):
        p = f"blk.{layer}."
        for role in EXPERT_ROLES:
            name, high = f"{p}ffn_{role}_exps.weight", f"{p}ffn_{role}_exps_hi.weight"
            if high not in gguf.tensors or name not in expected:
                continue
            (experts, *shape), kind = expected[name]
            count = _held(gguf, high, shape[0])
            if not 0 < count < experts:
                raise ValueError(f"{gguf.path}: {high} holds {count} of {experts} experts")
            for stack, held in ((name, experts - count), (high, count)):
                single = held == 1 and gguf.info(stack).shape == tuple(shape)
                out[stack] = tuple(shape) if single else (held, *shape), kind
            half = "down" if role == "down" else "gu"
            for tier in ("lo", "hi"):
                out[f"{p}ffn_{half}_map_{tier}.weight"] = (experts, 1), "direct"
    if "output_hi.weight" in gguf.tensors:
        (vocabulary, hidden), kind = out.pop("output.weight")
        count = gguf.info("output_hi.weight").shape[0]
        if not 0 < count < vocabulary:
            raise ValueError(f"{gguf.path}: output_hi holds {count} of {vocabulary} rows")
        out["output_hi.weight"] = (count, hidden), kind
        out["output_lo.weight"] = (vocabulary - count, hidden), kind
        out["output_inv_perm"] = (vocabulary,), "words"
    return out


def widened_q8_0(format: str, rows: np.ndarray) -> np.ndarray | None:
    """ggml Q4_0, Q5_0 or Q8_0 rows as Q8_0 rows of the same values: each block's binary16 scale and
    the code less 8 or 16. None for another format."""

    if format == "gguf_q8_0":
        return rows
    if format not in ("gguf_q4_0", "gguf_q5_0"):
        return None
    five = format == "gguf_q5_0"
    count = rows.shape[0]
    blocks = np.ascontiguousarray(rows).reshape(count, -1, 22 if five else 18)
    nibbles = blocks[..., -16:]
    codes = np.concatenate([nibbles & 15, nibbles >> 4], axis=-1).astype(np.int16)
    if five:
        codes |= np.unpackbits(blocks[..., 2:6], axis=-1, bitorder="little").astype(np.int16) << 4
    out = np.empty((count, blocks.shape[1], 34), dtype=np.uint8)
    out[..., :2] = blocks[..., :2]
    out[..., 2:] = (codes - (16 if five else 8)).astype(np.int8).view(np.uint8)
    return out.reshape(count, -1)


def split_head(gguf: GGUFFile, shape: tuple[int, int]) -> LogicalSource:
    """The head in the vocabulary's order as Q8_0 rows of the stored values."""

    from .gguf_blocks import block_format, dequantize_q8_0

    high, low, order_name = HEAD_TENSORS
    order = np.frombuffer(gguf.tensor_bytes(order_name), dtype="<i4").astype(np.int64)
    count = gguf.info(high).shape[0]
    if not np.array_equal(np.sort(order), np.arange(shape[0])):
        raise ValueError(f"{gguf.path}: output_inv_perm must order the {shape[0]} rows of the head")
    formats = {name: block_format(gguf, name) for name in (high, low)}
    if any(format not in ("gguf_q8_0", "gguf_q5_0", "gguf_q4_0") for format in formats.values()):
        raise ValueError(f"{gguf.path}: a divided head takes U27_1, U81_1, Q4_0, Q5_0 or Q8_0 rows")
    empty = torch.empty(0, dtype=torch.float16)

    def encoded(begin: int, end: int) -> EncodedRows:
        index = order[begin:end]
        out = np.empty((index.size, shape[1] // 32 * 34), dtype=np.uint8)
        for name, chosen, base in ((high, index < count, 0), (low, index >= count, count)):
            if chosen.any():
                out[chosen] = widened_q8_0(formats[name], gguf.read_rows(name, index[chosen] - base))
        return EncodedRows("gguf_q8_0", torch.from_numpy(out), empty)

    def values(begin: int, end: int) -> torch.Tensor:
        first, last = begin // shape[1], -(-end // shape[1])
        matrix = dequantize_q8_0(encoded(first, last).codes.numpy()).reshape(-1)
        return torch.from_numpy(matrix[begin - first * shape[1]:end - first * shape[1]].copy())

    return LogicalSource(shape, f"output_hi and output_lo as Q8_0{list(shape)}", values, encoded)


def walsh_hadamard(values: np.ndarray, block: int) -> np.ndarray:
    """H v / sqrt(block) of each `block` consecutive values of the last axis, in FP64."""

    out = np.asarray(values, dtype=np.float64).reshape(-1, block)
    distance = 1
    while distance < block:
        pairs = out.reshape(-1, 2, distance)
        out = np.stack((pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]), axis=1).reshape(
            -1, block)
        distance *= 2
    return (out / np.sqrt(block)).reshape(np.shape(values))


def unrotated(rotations: Rotations, tensor: str, rows: np.ndarray) -> np.ndarray:
    """Rows W_r of `tensor`, which multiply H (s * x) / sqrt(B), as the rows s * (H W_r) / sqrt(B)
    that multiply x."""

    return walsh_hadamard(rows, rotations.blocks[tensor]) * rotations.signs[rows.shape[-1]]


__all__ = [
    "EXPERT_ROLES",
    "MIXER_BLOCKS",
    "ExpertRotation",
    "Rotations",
    "check_rotations",
    "expected_layout",
    "expert_place",
    "expert_rotation",
    "read_rotations",
    "rotated",
    "split_head",
    "tiers",
    "unrotated",
    "walsh_hadamard",
    "widened_q8_0",
]
