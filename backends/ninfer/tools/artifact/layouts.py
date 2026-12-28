"""Persistent tensor layouts shared by NInfer converters and reference models.

This module maps already-selected numeric words to their registered byte layout.
It deliberately does not quantize floating-point source weights or assign model
roles to tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd, prod
import operator
from types import MappingProxyType
from typing import Sequence


from .formats import (
    CODE_ROW_FORMATS,
    ROW_BLOCK_FORMATS,
    GGUF_FORMATS,
    TCQ_COLUMNS,
    TRELLIS_FORMATS,
    CodeRowFormat,
    RowBlockFormat,
    DirectFormat,
    Fp8RowFormat,
    GgufFormat,
    Nvfp4Format,
    NumericFormat,
    QuantFormat,
    TrellisFormat,
    get_format,
)

PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128
COLUMN_TILE_ROWS = 64
TRELLIS_TILE_ROWS = 16


@dataclass(frozen=True, slots=True)
class Layout:
    name: str
    alignment: int
    formats: frozenset[str]


@dataclass(frozen=True, slots=True)
class RowSplitGeometry:
    n: int
    k: int
    k_pad: int
    groups_per_row: int
    base_bytes_per_group: int
    high_bytes_per_group: int
    base_row_bytes: int
    high_row_bytes: int
    scale_row_bytes: int
    base_offset: int
    base_bytes: int
    high_offset: int
    high_bytes: int
    scale_offset: int
    scale_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class BlockScaleGeometry:
    n: int
    k: int
    groups_per_row: int
    k_tiles: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    weight_divisor_offset: int
    weight_divisor_count: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowBlocksGeometry:
    n: int
    k: int
    blocks_per_row: int
    row_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowScaleGeometry:
    n: int
    k: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowInterleavedGeometry:
    n: int
    k: int
    row_bytes: int
    payload_bytes: int


CONTIGUOUS_LE_V1 = Layout(
    "contiguous_le_v1", 256, frozenset(("bf16", "fp32", "int32", "fp16", "uint16", "int8"))
)
ROW_SPLIT_K128_V1 = Layout(
    "row_split_k128_v1",
    256,
    frozenset(("q2_g64_fp16", "q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16", "q8_g32_fp16", "mxfp8", "t2_g128_fp16")),
)
BLOCK_SCALE_K16_M128X4_V1 = Layout(
    "block_scale_k16_m128x4_v1",
    256,
    frozenset(("nvfp4",)),
)
ROW_SCALE_V1 = Layout(
    "row_scale_v1",
    256,
    frozenset(("fp8_e4m3fn_row_bf16",)),
)
ROW_INTERLEAVED_V1 = Layout(
    "row_interleaved_v1", 256, frozenset(("fp8_e4m3fn_row_fp16",))
)
GGUF_BLOCKS_V1 = Layout("gguf_blocks_v1", 256, frozenset(GGUF_FORMATS))
ROW_BLOCKS_V1 = Layout("row_blocks_v1", 256, frozenset(ROW_BLOCK_FORMATS))
COLUMN_TILES_M64_V1 = Layout("column_tiles_m64_v1", 256, frozenset(("gguf_mxfp4",)))
TRELLIS_TILES_M16_V1 = Layout("trellis_tiles_m16_v1", 256, frozenset(TRELLIS_FORMATS))

CODE_ROWS_V1 = Layout("code_rows_v1", 256, frozenset(CODE_ROW_FORMATS))

LAYOUTS = MappingProxyType(
    {
        layout.name: layout
        for layout in (
            CONTIGUOUS_LE_V1,
            ROW_SPLIT_K128_V1,
            BLOCK_SCALE_K16_M128X4_V1,
            ROW_SCALE_V1,
            ROW_INTERLEAVED_V1,
            GGUF_BLOCKS_V1,
            ROW_BLOCKS_V1,
            COLUMN_TILES_M64_V1,
            TRELLIS_TILES_M16_V1,
            CODE_ROWS_V1,
        )
    }
)


def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0:
        raise ValueError("align_up requires a nonnegative value and positive alignment")
    return (value + alignment - 1) // alignment * alignment


def get_layout(name: str) -> Layout:
    try:
        return LAYOUTS[name]
    except KeyError:
        raise ValueError(f"unknown tensor layout: {name!r}") from None


def _format(value: str | NumericFormat) -> NumericFormat:
    if isinstance(value, str):
        return get_format(value)
    registered = get_format(value.name)
    if value != registered:
        raise ValueError(f"numeric format does not match registered {value.name!r}")
    return registered


def _layout(value: str | Layout) -> Layout:
    if isinstance(value, str):
        return get_layout(value)
    registered = get_layout(value.name)
    if value != registered:
        raise ValueError(f"layout does not match registered {value.name!r}")
    return registered


def _shape(value: Sequence[int], *, rank: int | None = None) -> tuple[int, ...]:
    dims = []
    for dim in value:
        if isinstance(dim, bool):
            raise ValueError("shape dimensions must be positive integers")
        try:
            item = operator.index(dim)
        except TypeError:
            raise ValueError("shape dimensions must be positive integers") from None
        if item <= 0:
            raise ValueError("shape dimensions must be positive integers")
        dims.append(item)
    result = tuple(dims)
    if rank is not None and len(result) != rank:
        raise ValueError(f"layout requires rank {rank}, got rank {len(result)}")
    return result


def row_split_geometry(
    format: str | QuantFormat, shape: Sequence[int]
) -> RowSplitGeometry:
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row_split_k128_v1 requires a grouped quantized format")
    n, k = _shape(shape, rank=2)
    k_pad = align_up(k, K_ALIGNMENT)
    groups_per_row = k_pad // spec.group_size
    # 2- and 8-bit codes pack whole; 4/5/6-bit codes keep a 4-bit base plane plus a high plane.
    base_bytes_per_group = (
        spec.group_size * spec.bits // 8 if spec.bits in (2, 8) else spec.group_size // 2
    )
    high_bytes_per_group = (
        0 if spec.bits in (2, 4, 8) else spec.group_size * (spec.bits - 4) // 8
    )
    base_row_bytes = groups_per_row * base_bytes_per_group
    high_row_bytes = groups_per_row * high_bytes_per_group
    scale_row_bytes = groups_per_row * spec.scale_bytes
    base_bytes = n * base_row_bytes
    high_bytes = n * high_row_bytes
    scale_bytes = n * scale_row_bytes
    high_offset = align_up(base_bytes, PLANE_ALIGNMENT)
    scale_offset = high_offset + align_up(high_bytes, PLANE_ALIGNMENT)
    return RowSplitGeometry(
        n=n,
        k=k,
        k_pad=k_pad,
        groups_per_row=groups_per_row,
        base_bytes_per_group=base_bytes_per_group,
        high_bytes_per_group=high_bytes_per_group,
        base_row_bytes=base_row_bytes,
        high_row_bytes=high_row_bytes,
        scale_row_bytes=scale_row_bytes,
        base_offset=0,
        base_bytes=base_bytes,
        high_offset=high_offset,
        high_bytes=high_bytes,
        scale_offset=scale_offset,
        scale_bytes=scale_bytes,
        payload_bytes=scale_offset + scale_bytes,
    )


def block_scale_geometry(
    format: str | Nvfp4Format, shape: Sequence[int], divisors: int = 1
) -> BlockScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Nvfp4Format):
        raise ValueError("block_scale_k16_m128x4_v1 requires NVFP4")
    n, k = _shape(shape, rank=2)
    if n % 128 != 0 or k % 64 != 0:
        raise ValueError(
            "block_scale_k16_m128x4_v1 requires N divisible by 128 "
            "and K divisible by 64"
        )
    if divisors < 1 or n % divisors:
        raise ValueError("NVFP4 divisor count must divide the plane's rows")
    # Each divisor covers one source matrix, and a 128-row scale tile may not span two of them:
    # the swizzled scale plane is addressed in whole tiles and the engine takes the divisor from
    # the row.
    if divisors > 1 and (n // divisors) % 128:
        raise ValueError(
            "each NVFP4 divisor must cover a whole number of 128-row scale tiles"
        )
    code_plane_bytes = n * k // 2
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * k // spec.group_size
    weight_divisor_offset = scale_plane_offset + scale_plane_bytes
    return BlockScaleGeometry(
        n=n,
        k=k,
        groups_per_row=k // spec.group_size,
        k_tiles=k // 64,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        weight_divisor_offset=weight_divisor_offset,
        weight_divisor_count=divisors,
        payload_bytes=weight_divisor_offset + 4 * divisors,
    )


def row_scale_geometry(
    format: str | Fp8RowFormat, shape: Sequence[int]
) -> RowScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Fp8RowFormat) or spec.scale_dtype != "bf16":
        raise ValueError("row_scale_v1 requires FP8 with BF16 row scales")
    n, k = _shape(shape, rank=2)
    code_plane_bytes = n * k
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * 2
    return RowScaleGeometry(
        n=n,
        k=k,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        payload_bytes=scale_plane_offset + scale_plane_bytes,
    )


def row_interleaved_geometry(
    format: str | Fp8RowFormat, shape: Sequence[int]
) -> RowInterleavedGeometry:
    spec = _format(format)
    if not isinstance(spec, Fp8RowFormat) or spec.scale_dtype != "fp16":
        raise ValueError("row_interleaved_v1 requires FP8 with FP16 row scales")
    n, k = _shape(shape, rank=2)
    return RowInterleavedGeometry(n, k, k + 2, n * (k + 2))


def gguf_blocks_geometry(
    format: str | GgufFormat, shape: Sequence[int]
) -> RowBlocksGeometry:
    spec = _format(format)
    if not isinstance(spec, GgufFormat):
        raise ValueError("gguf_blocks_v1 requires a ggml block format")
    return _row_blocks_geometry("gguf_blocks_v1", spec, shape)


def row_blocks_geometry(
    format: str | RowBlockFormat, shape: Sequence[int]
) -> RowBlocksGeometry:
    spec = _format(format)
    if not isinstance(spec, RowBlockFormat):
        raise ValueError("row_blocks_v1 requires a row block format")
    return _row_blocks_geometry("row_blocks_v1", spec, shape)


def column_tiles_geometry(
    format: str | GgufFormat, shape: Sequence[int]
) -> RowBlocksGeometry:
    """A tile of 64 rows takes its rows' bytes; no row of its own lies together."""
    spec = _format(format)
    if spec.name not in COLUMN_TILES_M64_V1.formats:
        raise ValueError("column_tiles_m64_v1 requires gguf_mxfp4")
    geometry = _row_blocks_geometry("column_tiles_m64_v1", spec, shape)
    if geometry.n % COLUMN_TILE_ROWS:
        raise ValueError(
            f"column_tiles_m64_v1 requires N divisible by {COLUMN_TILE_ROWS}, got {geometry.n}"
        )
    return geometry


def trellis_tiles_geometry(
    format: str | TrellisFormat, shape: Sequence[int]
) -> RowScaleGeometry:
    """The tiles of 16 rows together, first column to last, then one BF16 norm per row."""
    spec = _format(format)
    if not isinstance(spec, TrellisFormat):
        raise ValueError("trellis_tiles_m16_v1 requires an STQ format")
    n, k = _shape(shape, rank=2)
    # A row's share of its tiles is whole bytes: at 1.75 bits of two tiles, at 1.125 of four.
    columns = max(TRELLIS_TILE_ROWS, 128 // gcd(128, spec.rate))
    if n % TRELLIS_TILE_ROWS or k % columns:
        raise ValueError(
            f"trellis_tiles_m16_v1 requires N divisible by {TRELLIS_TILE_ROWS} and K by "
            f"{columns} in {spec.name}, got {(n, k)}"
        )
    code_plane_bytes = n * spec.row_bytes(k)
    scale_plane_offset = align_up(code_plane_bytes, 256)
    return RowScaleGeometry(
        n=n,
        k=k,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=n * 2,
        payload_bytes=scale_plane_offset + n * 2,
    )


def code_rows_geometry(
    format: str | CodeRowFormat, shape: Sequence[int]
) -> RowScaleGeometry:
    """Every row's codes, then every row's FP16 scales."""
    spec = _format(format)
    if not isinstance(spec, CodeRowFormat):
        raise ValueError("code_rows_v1 requires an nf or tcq format")
    n, k = _shape(shape, rank=2)
    columns = spec.group_size or TCQ_COLUMNS
    # Rows of whole 32-bit words: at 1.25 and 1.75 bits, of two trellises.
    if k % columns or k * spec.rate % 128:
        raise ValueError(f"code_rows_v1 requires K divisible by {columns} and rows of whole 32-bit "
                         f"words in {spec.name}, got K={k}")
    code_plane_bytes = n * spec.row_bytes(k)
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * spec.scales(k) * 2
    return RowScaleGeometry(
        n=n,
        k=k,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        payload_bytes=scale_plane_offset + scale_plane_bytes,
    )


def _row_blocks_geometry(
    layout: str, spec: GgufFormat | RowBlockFormat, shape: Sequence[int]
) -> RowBlocksGeometry:
    n, k = _shape(shape, rank=2)
    if k % spec.block_elements:
        raise ValueError(f"{layout} requires K divisible by {spec.block_elements}, got {k}")
    blocks_per_row = k // spec.block_elements
    row_bytes = blocks_per_row * spec.block_bytes
    return RowBlocksGeometry(
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        row_bytes=row_bytes,
        payload_bytes=n * row_bytes,
    )


def encoded_size(
    layout: str | Layout,
    format: str | NumericFormat,
    shape: Sequence[int],
    divisors: int = 1,
) -> int:
    layout_spec = _layout(layout)
    numeric_spec = _format(format)
    if divisors != 1 and layout_spec is not BLOCK_SCALE_K16_M128X4_V1:
        raise ValueError(
            f"layout {layout_spec.name!r} stores one divisor, not {divisors}"
        )
    if numeric_spec.name not in layout_spec.formats:
        raise ValueError(
            f"layout {layout_spec.name!r} does not accept format {numeric_spec.name!r}"
        )
    if layout_spec is CONTIGUOUS_LE_V1:
        if not isinstance(numeric_spec, DirectFormat):
            raise ValueError("contiguous_le_v1 requires a direct format")
        dims = _shape(shape)
        if len(dims) > 16:
            raise ValueError("contiguous_le_v1 supports rank 0 through 16")
        return prod(dims) * numeric_spec.word_bytes
    if layout_spec is ROW_SPLIT_K128_V1:
        if not isinstance(numeric_spec, QuantFormat):
            raise ValueError("row_split_k128_v1 requires a grouped quantized format")
        return row_split_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is BLOCK_SCALE_K16_M128X4_V1:
        if not isinstance(numeric_spec, Nvfp4Format):
            raise ValueError("block_scale_k16_m128x4_v1 requires NVFP4")
        return block_scale_geometry(numeric_spec, shape, divisors).payload_bytes
    if layout_spec is ROW_SCALE_V1:
        if not isinstance(numeric_spec, Fp8RowFormat):
            raise ValueError("row_scale_v1 requires a row-scaled FP8 format")
        return row_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_INTERLEAVED_V1:
        return row_interleaved_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is GGUF_BLOCKS_V1:
        if not isinstance(numeric_spec, GgufFormat):
            raise ValueError("gguf_blocks_v1 requires a ggml block format")
        return gguf_blocks_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_BLOCKS_V1:
        return row_blocks_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is COLUMN_TILES_M64_V1:
        return column_tiles_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is TRELLIS_TILES_M16_V1:
        return trellis_tiles_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is CODE_ROWS_V1:
        return code_rows_geometry(numeric_spec, shape).payload_bytes
    raise ValueError(f"unsupported tensor layout: {layout_spec.name!r}")
