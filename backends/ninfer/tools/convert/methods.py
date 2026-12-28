"""Method requests/results and the built-in adapters to quantization or encoded import.

Methods own input traversal, chunking, and auxiliary values. Numerical algorithms
return codes/scales; artifact.tensor_output owns their physical byte placement.
User methods accept the same PrepareRequest and return a PreparedMethod.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from math import prod
import struct
from typing import Callable, Mapping

import torch

from tools.artifact.formats import (
    CODE_ROW_FORMATS,
    ROW_BLOCK_FORMATS,
    GGUF_FORMATS,
    TRELLIS_FORMATS,
    DirectFormat,
    QuantFormat,
    get_format,
    valid_positive_fp32_word,
)
from tools.artifact.layouts import COLUMN_TILE_ROWS, COLUMN_TILES_M64_V1, TRELLIS_TILE_ROWS
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput

from .quantization.fp8_row import quantize_bf16_rows
from . import imatrix
from .quantization.groupwise import QuantizedMatrix, quantize_matrix, search_quantize_matrix
from .sources.logical import EncodedRows, LogicalSource

UseKey = tuple[str, str]
AuxiliaryKey = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class MethodInput:
    parameter: str
    source: LogicalSource
    uses: tuple[UseKey, ...]


@dataclass(frozen=True, slots=True)
class AuxiliaryValue:
    format: str
    shape: tuple[int, ...]
    data: bytes

    @classmethod
    def activation_divisor(cls, value: bytes | float) -> AuxiliaryValue:
        raw = value if isinstance(value, bytes) else struct.pack("<f", value)
        if len(raw) != 4 or not valid_positive_fp32_word(struct.unpack("<I", raw)[0]):
            raise ValueError("activation input divisor must be positive finite FP32")
        return cls("fp32", (), raw)


@dataclass(frozen=True, slots=True)
class PreparedMethod:
    produce: Callable[[TensorOutput], None]
    auxiliaries: Mapping[AuxiliaryKey, AuxiliaryValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PrepareRequest:
    target: TensorSpec
    inputs: tuple[MethodInput, ...]
    policies: Mapping[UseKey, str]
    parameters: Mapping[str, object]
    device: str = "cuda"
    rows_per_chunk: int = 512
    auxiliary_overrides: Mapping[AuxiliaryKey, AuxiliaryValue] = field(
        default_factory=dict
    )
    source_offsets: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        values = [0]
        for item in self.inputs:
            values.append(values[-1] + prod(item.source.shape))
        object.__setattr__(self, "source_offsets", tuple(values))

    @property
    def source(self) -> LogicalSource:
        if len(self.inputs) != 1:
            raise ValueError("this method has multiple inputs; use request.inputs")
        return self.inputs[0].source

    def require_input_shape(self, shape: tuple[int, ...]) -> None:
        if self.source.shape != tuple(shape):
            raise ValueError(f"source shape {self.source.shape} differs from {shape}")

    def job(self, *, produce, auxiliaries=None) -> PreparedMethod:
        return PreparedMethod(produce, {} if auxiliaries is None else dict(auxiliaries))

    def values(self, begin: int, end: int) -> torch.Tensor:
        """Read the ordered logical inputs as one C-order parent element sequence."""
        pieces = []
        if not 0 <= begin <= end <= self.source_offsets[-1]:
            raise ValueError(f"{self.target.id}: requested values exceed method inputs")
        index = bisect_right(self.source_offsets, begin) - 1
        while begin < end:
            high = min(end, self.source_offsets[index + 1])
            pieces.append(
                self.inputs[index].source.values(
                    begin - self.source_offsets[index],
                    high - self.source_offsets[index],
                )
            )
            begin = high
            index += 1
        if not pieces:
            return torch.empty(0)
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def encoded_rows(self, begin: int, end: int) -> EncodedRows:
        pieces = []
        cursor = 0
        for item in self.inputs:
            source = item.source
            if len(source.shape) != 2 or source.shape[1] != self.target.shape[1]:
                raise ValueError(
                    f"{item.parameter}: encoded grouping requires complete rows"
                )
            low, high = max(begin, cursor), min(end, cursor + source.shape[0])
            if low < high:
                if source.read_encoded is None:
                    raise ValueError(f"{item.parameter}: encoded rows are unavailable")
                pieces.append(source.read_encoded(low - cursor, high - cursor))
            cursor += source.shape[0]
        if not pieces or end > cursor:
            raise ValueError("encoded method input range is invalid")
        first = pieces[0]
        if any(
            (p.format, p.weight_divisor, p.packed, p.input_columns) !=
            (first.format, first.weight_divisor, first.packed, first.input_columns)
            for p in pieces
        ):
            raise ValueError(
                "encoded inputs cannot share one parent format/divisor/input order"
            )
        if len(pieces) == 1:
            return first
        return EncodedRows(
            first.format,
            torch.cat([p.codes for p in pieces]),
            torch.cat([p.scales for p in pieces]),
            first.weight_divisor,
            first.packed,
            first.input_columns,
        )


Method = Callable[[PrepareRequest], PreparedMethod]
_DIRECT_DTYPES = {
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "int32": torch.int32,
    "fp16": torch.float16,
    "uint16": torch.uint16,
    "int8": torch.int8,
}


def _preflight(request: PrepareRequest, *, values: bool = True) -> None:
    if request.parameters:
        raise ValueError(
            f"{request.target.id}: this method accepts no numerical parameters"
        )
    if prod(request.target.shape) != sum(
        prod(item.source.shape) for item in request.inputs
    ):
        raise ValueError(
            f"{request.target.id}: parent and logical source counts differ"
        )
    if type(request.rows_per_chunk) is not int or request.rows_per_chunk <= 0:
        raise ValueError("rows_per_chunk must be positive")
    if values:
        for item in request.inputs:
            item.source.values(0, 1)


def cast_direct(request: PrepareRequest) -> PreparedMethod:
    """Convert values at the explicit target direct-format boundary (UINT16 words pass unchanged)."""
    if not isinstance(get_format(request.target.format), DirectFormat):
        raise ValueError("cast_direct requires a direct target format")
    _preflight(request)
    dtype = _DIRECT_DTYPES[request.target.format]
    chunk = request.rows_per_chunk * (
        request.target.shape[-1] if len(request.target.shape) > 1 else 1
    )
    elements = prod(request.target.shape)

    def produce(output):
        for begin in range(0, elements, chunk):
            values = request.values(begin, min(elements, begin + chunk))
            if dtype == torch.int32 and (
                bool((values < -(1 << 31)).any())
                or bool((values > (1 << 31) - 1).any())
            ):
                raise ValueError(
                    "int32 conversion source is outside the representable range"
                )
            # Stored words, not numbers: a UINT16 target takes UINT16 source words only, and an
            # FP16 target only values it represents exactly.
            if dtype == torch.uint16 and values.dtype != torch.uint16:
                raise ValueError("uint16 targets take unsigned 16-bit source words")
            if dtype == torch.float16 and values.dtype != torch.float16 and not bool(
                    (values.to(torch.float16).to(values.dtype) == values).all()):
                raise ValueError("fp16 conversion source is not exactly representable")
            stored = values.to(dtype=dtype)
            if values.dtype.is_floating_point and values.dtype != dtype:
                output.note_error(values, stored)
            output.write_values(begin, stored)

    return request.job(produce=produce)


def _grouped_values(encoded: QuantizedMatrix, k: int) -> torch.Tensor:
    """The values `encoded` stores for the K logical columns."""
    values = encoded.codes.to(torch.float32) * encoded.scales.to(torch.float32).unsqueeze(-1)
    return values.reshape(values.shape[0], -1)[:, :k]


def grouped_absmax(request: PrepareRequest) -> PreparedMethod:
    """Use the existing grouped max-abs, FP16-scale and code-rounding algorithm."""
    if (
        not isinstance(get_format(request.target.format), QuantFormat)
        or len(request.target.shape) != 2
    ):
        raise ValueError("grouped_absmax requires a grouped-integer matrix target")
    if request.target.format == "q2_g64_fp16":
        raise ValueError("q2_g64_fp16 requires import_encoded from trained GSQ Q2_0 codes")
    _preflight(request)
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not values.dtype.is_floating_point:
                raise TypeError(
                    "grouped_absmax source must provide floating-point values"
                )
            encoded = quantize_matrix(
                values, request.target.format, device=request.device
            )
            output.note_error(values, _grouped_values(encoded, k))
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


# The value of each E2M1 code; bit 3 is the sign.
_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
                     dtype=torch.float32)
# The largest scaled value whose group scale, a sixth of it, E4M3 can hold (448).
_NVFP4_PEAK = 2688.0


def nvfp4_absmax(request: PrepareRequest) -> PreparedMethod:
    """NVFP4 words of real values: the matrix times 2688 / max|w|, the stored weight divisor, in
    groups of 16 with an E4M3 scale of a sixth of the group's largest magnitude and the nearest
    E2M1 codes."""
    if request.target.format != "nvfp4" or len(request.target.shape) != 2:
        raise ValueError("nvfp4_absmax requires an nvfp4 matrix target")
    _preflight(request)
    n, k = request.target.shape

    def rows(begin, end):
        values = request.values(begin * k, end * k)
        if not values.dtype.is_floating_point:
            raise TypeError("nvfp4_absmax source must provide floating-point values")
        return values.to(torch.float32).reshape(end - begin, k)

    def produce(output):
        step = max(128, request.rows_per_chunk // 128 * 128)  # whole tiles of the layout
        chunks = [(begin, min(n, begin + step)) for begin in range(0, n, step)]
        peak = max(float(rows(begin, end).abs().amax()) for begin, end in chunks)
        divisor = struct.pack("<f", _NVFP4_PEAK / peak if peak > 0 else 1.0)
        factor = struct.unpack("<f", divisor)[0]
        for begin, end in chunks:
            values = rows(begin, end)
            groups = (values * factor).reshape(end - begin, k // 16, 16)
            scales = (groups.abs().amax(dim=-1) / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
            real = scales.to(torch.float32).unsqueeze(-1)
            scaled = torch.where(real > 0, groups / real.clamp(min=2.0**-10), 0.0)
            codes = (scaled.unsqueeze(-1) - _E2M1).abs().argmin(dim=-1)
            output.note_error(values, (_E2M1[codes] * real / factor).reshape(end - begin, k))
            codes = codes.to(torch.uint8)
            output.write_codes(
                begin, (codes[..., ::2] | (codes[..., 1::2] << 4)).reshape(end - begin, k // 2),
                scales.view(torch.uint8), divisor)

    return request.job(produce=produce)


def mxfp8_absmax(request: PrepareRequest) -> PreparedMethod:
    """MXFP8 words of real values: groups of 32 with the smallest power-of-two scale (E8M0) that
    keeps the group's largest magnitude within E4M3's 448, and the nearest E4M3 codes."""
    if request.target.format != "mxfp8" or len(request.target.shape) != 2:
        raise ValueError("mxfp8_absmax requires an mxfp8 matrix target")
    _preflight(request)
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k)
            if not values.dtype.is_floating_point:
                raise TypeError("mxfp8_absmax source must provide floating-point values")
            values = values.to(torch.float32).reshape(end - begin, k)
            groups = values.reshape(end - begin, k // 32, 32)
            # amax / 448 = mantissa 2^exponent with the mantissa in [0.5, 1).
            mantissa, exponent = torch.frexp(groups.abs().amax(dim=-1) / 448.0)
            exponent = (exponent - (mantissa == 0.5).to(exponent.dtype)).clamp(-126, 127)
            scale = torch.ldexp(torch.ones(exponent.shape), exponent).unsqueeze(-1)
            codes = (groups / scale).to(torch.float8_e4m3fn)
            output.note_error(values,
                              (codes.to(torch.float32) * scale).reshape(end - begin, k))
            output.write_codes(begin, codes.view(torch.uint8).reshape(end - begin, k),
                               (exponent + 127).to(torch.uint8), packed=True)

    return request.job(produce=produce)


def grouped_search(request: PrepareRequest) -> PreparedMethod:
    """Grouped integer codes whose FP16 scales minimize importance-weighted rounding error.

    Parameters: ``imatrix`` (optional path written by ``tools.convert.imatrix``; the vectors of
    the target's logical parameters weight each input channel) and ``negative_scales`` (optional
    bool, default false; admits full-range scales that map a group's largest value onto the most
    negative code). See ``search_quantize_matrix``.
    """
    if (
        not isinstance(get_format(request.target.format), QuantFormat)
        or len(request.target.shape) != 2
    ):
        raise ValueError("grouped_search requires a grouped-integer matrix target")
    if request.target.format == "q2_g64_fp16":
        raise ValueError("q2_g64_fp16 requires import_encoded from trained GSQ Q2_0 codes")
    unknown = set(request.parameters) - {"imatrix", "negative_scales"}
    if unknown:
        raise ValueError(
            f"{request.target.id}: unknown grouped_search parameters {sorted(unknown)}"
        )
    negative = request.parameters.get("negative_scales", False)
    if not isinstance(negative, bool):
        raise ValueError("grouped_search negative_scales must be a bool")
    _preflight(replace(request, parameters={}))
    n, k = request.target.shape
    importance = None
    if request.parameters.get("imatrix"):
        vectors = imatrix.load(str(request.parameters["imatrix"]))
        found = [
            vectors[item.parameter] for item in request.inputs if item.parameter in vectors
        ]
        if found:
            if any(tuple(vector.shape) != (k,) for vector in found):
                raise ValueError(
                    f"{request.target.id}: imatrix vector length differs from K={k}"
                )
            # Packed inputs read one activation, so their vectors agree up to calibration noise.
            importance = torch.stack(found).mean(dim=0)

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not values.dtype.is_floating_point:
                raise TypeError(
                    "grouped_search source must provide floating-point values"
                )
            encoded = search_quantize_matrix(
                values,
                request.target.format,
                importance=importance,
                negative_scales=negative,
                device=request.device,
            )
            output.note_error(values, _grouped_values(encoded, k))
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def fp8_row_maxabs(request: PrepareRequest) -> PreparedMethod:
    """Round inputs to BF16, then quantize to FP8 codes with the target's row scales."""
    if request.target.format not in ("fp8_e4m3fn_row_bf16", "fp8_e4m3fn_row_fp16") or len(request.target.shape) != 2:
        raise ValueError("fp8_row_maxabs requires the row-scaled FP8 matrix format")
    _preflight(request)
    n, k = request.target.shape
    scale_dtype = torch.float16 if request.target.format.endswith("_fp16") else torch.bfloat16
    # Rows quantize independently, so the chunk only sets the cost per call: narrow matrices such
    # as the 160M-row n-gram table of width 128 read at least 2M values a chunk.
    chunk = max(request.rows_per_chunk, (1 << 21) // k)

    def produce(output):
        for begin in range(0, n, chunk):
            end = min(n, begin + chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            encoded = quantize_bf16_rows(values.to(torch.bfloat16), scale_dtype=scale_dtype)
            output.note_error(values, encoded.codes.view(torch.float8_e4m3fn).to(torch.float32) *
                              encoded.scales.to(torch.float32).unsqueeze(1))
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def import_encoded(request: PrepareRequest) -> PreparedMethod:
    """Preserve compatible FP8/NVFP4/T2/Q2/Q8/MXFP8/STQ/NF/TCQ/GGUF/row block source codes, scales,
    weight divisor and stored input order."""
    if (
        request.target.format not in ("nvfp4", "fp8_e4m3fn_row_bf16", "fp8_e4m3fn_row_fp16",
                                      "t2_g128_fp16", "q2_g64_fp16", "q8_g32_fp16", "mxfp8")
        and request.target.format not in GGUF_FORMATS
        and request.target.format not in ROW_BLOCK_FORMATS
        and request.target.format not in TRELLIS_FORMATS
        and request.target.format not in CODE_ROW_FORMATS
    ) or len(request.target.shape) != 2:
        raise ValueError("import_encoded requires a known encoded matrix target")
    _preflight(request, values=False)
    auxiliaries = {}
    # Rows are read and written in whole tiles where the layout has them.
    tile = (
        128
        if request.target.format == "nvfp4"
        else COLUMN_TILE_ROWS
        if request.target.layout == COLUMN_TILES_M64_V1.name
        else TRELLIS_TILE_ROWS
        if request.target.format in TRELLIS_FORMATS
        else 1
    )
    # The sources of one parent read one activation tensor, which is quantised once, and the
    # consumer holds one `input_scale_divisor` for the whole plane - so exactly one of their
    # calibrated divisors can survive. It cancels in the GEMM's alpha, so the choice only decides
    # where a block scale lands on the e4m3 grid; the smallest is taken, the one direction that
    # cannot saturate another source's blocks upward.
    #
    # This is decided by the number of sources, not by `divisors`: the two are calibrated apart, so
    # sources that agree on their weight divisor - which collapses `divisors` to one - can still
    # disagree here, and keeping both words has the bank refused at bind.
    activation_divisor = None
    if request.target.format == "nvfp4" and len(request.inputs) > 1:
        words = [
            item.source.input_divisor()
            for item in request.inputs
            if item.source.input_divisor is not None
        ]
        if words:
            activation_divisor = min(
                words, key=lambda word: struct.unpack("<f", word)[0]
            )
    for item in request.inputs:
        source = item.source
        if source.read_encoded is None:
            raise ValueError(f"{item.parameter}: encoded rows are unavailable")
        # A tile of a source's rows is readable only whole in the trellis layout.
        first = source.read_encoded(
            0, TRELLIS_TILE_ROWS if request.target.format in TRELLIS_FORMATS else 1
        )
        if first.format != request.target.format:
            raise ValueError(
                f"{item.parameter}: source {first.format} differs from target {request.target.format}"
            )
        if first.format == "nvfp4":
            for parameter, input_name in item.uses:
                key = (parameter, input_name, "activation_input_divisor")
                if key in request.auxiliary_overrides:
                    auxiliaries[key] = request.auxiliary_overrides[key]
                elif request.policies[(parameter, input_name)] == "AllowA4":
                    if source.input_divisor is None:
                        raise ValueError(
                            f"{parameter}: supply an activation divisor for AllowA4"
                        )
                    auxiliaries[key] = AuxiliaryValue.activation_divisor(
                        activation_divisor
                        if activation_divisor is not None
                        else source.input_divisor()
                    )
        # Rows stored over permuted input columns keep that order, so every Use of the parameter
        # reads its input through it (see EncodedRows.input_columns).
        if first.input_columns is not None:
            gather = AuxiliaryValue(
                "int32", (request.target.shape[1],), first.input_columns
            )
            for parameter, input_name in item.uses:
                auxiliaries[(parameter, input_name, "input_columns")] = gather
    n = request.target.shape[0]
    chunk = max(tile, request.rows_per_chunk // tile * tile)

    def produce(output):
        # A stacked plane starts a new run of chunks at every source boundary, because a chunk that
        # straddled two sources would carry two divisors and a row block carries one. A plane of one
        # source keeps the single run it always had, so its chunking is untouched.
        bounds = [n]
        if request.target.divisors > 1:
            bounds = []
            edge = 0
            for item in request.inputs:
                edge += item.source.shape[0]
                bounds.append(edge)
        cursor = 0
        for edge in bounds:
            for begin in range(cursor, edge, chunk):
                words = request.encoded_rows(begin, min(edge, begin + chunk))
                output.write_codes(begin, words.codes, words.scales, words.weight_divisor,
                                   packed=words.packed)
            cursor = edge

    return request.job(produce=produce, auxiliaries=auxiliaries)


METHODS: dict[str, Method] = {
    "cast_direct": cast_direct,
    "grouped_absmax": grouped_absmax,
    "grouped_search": grouped_search,
    "fp8_row_maxabs": fp8_row_maxabs,
    "import_encoded": import_encoded,
}
