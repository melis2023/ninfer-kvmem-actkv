"""Minimal GGUF v3 reader and the PrismML ternary block decoders.

Only what the GGUF converters need: the key/value header, the tensor
directory, bounded reads of tensor bytes, exact decoders for the ``PQ2_0`` and
``PTQ1_0`` ternary block formats, and the direct F32/F16/BF16 words. The reader
has no gguf-py dependency and tolerates a truncated data section, so the saved
header sample of a large file can be inspected without the whole file. It reads
and never maps the file (``tools/artifact/file_io.py``).

Ternary blocks are 128 weights wide with one binary16 scale ``d``. ``PQ2_0``
stores two bits per weight (``00=-1, 01=0, 10=+1``; ``11`` is not ternary);
``PTQ1_0`` stores five base-3 trits per byte in staged chunks plus four trits
per byte for the tail, as in ``ggml-quants.c`` ``dequantize_row_ptq1_0``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
import re
import struct
from typing import Any, Sequence

import numpy as np

from tools.artifact.file_io import discard_cached_pages, pread_into
from tools.artifact.formats import GGUF_FORMATS_BY_TYPE, GGUF_TQ1_G, GGUF_TQ2_T


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32
# read_rows reads through a gap of at most this many bytes between two selected rows.
ROW_GAP_BYTES = 1024 * 1024

TYPE_F32 = 0
TYPE_F16 = 1
TYPE_BF16 = 30
# Integer tensors (llama.cpp's metadata carried as tensors, such as a hash's constants, or raw
# bytes such as Strata's FP8 n-gram table).
TYPE_I8 = 24
TYPE_I32 = 26
TYPE_I64 = 27
TYPE_PQ2_0 = 142
TYPE_PTQ1_0 = 143
TYPE_TQ1_G = GGUF_TQ1_G.ggml_type
# llama.cpp weight types that every recipe reads as another type with the same values
# (STORED_AS): the ternary types with 256-value blocks and one binary16 scale, and one E4M3 byte a
# value.
TYPE_TQ1_0 = 34
TYPE_TQ2_0 = 35
TYPE_F8_E4M3 = 43
TYPE_Q2_0 = 42
# TernaryNet's types of 27 and 81 levels (its llama.cpp fork): 128 values of one binary16 scale.
TYPE_U27_1 = 66
TYPE_U81_1 = 68
TYPE_Q5_0 = 6
TYPE_Q8_0 = 8

# ggml block types stored unchanged in a `gguf_blocks_v1` object, keyed by GGUF type id.
BLOCK_FORMATS = {
    fmt.ggml_type: fmt for fmt in GGUF_FORMATS_BY_TYPE.values()
}

TYPE_NAMES = {
    TYPE_F32: "F32",
    TYPE_F16: "F16",
    TYPE_BF16: "BF16",
    TYPE_I8: "I8",
    TYPE_I32: "I32",
    TYPE_I64: "I64",
    TYPE_PQ2_0: "PQ2_0",
    TYPE_PTQ1_0: "PTQ1_0",
    TYPE_TQ1_0: "TQ1_0",
    TYPE_TQ2_0: "TQ2_0",
    TYPE_F8_E4M3: "F8_E4M3",
    TYPE_U27_1: "U27_1",
    TYPE_U81_1: "U81_1",
    **{
        type_id: fmt.name.removeprefix("gguf_").upper()
        for type_id, fmt in BLOCK_FORMATS.items()
    },
}
TYPE_IDS = {name: type_id for type_id, name in TYPE_NAMES.items()}

# (elements per block, bytes per block)
BLOCK_GEOMETRY = {
    TYPE_F32: (1, 4),
    TYPE_F16: (1, 2),
    TYPE_BF16: (1, 2),
    TYPE_I8: (1, 1),
    TYPE_I32: (1, 4),
    TYPE_I64: (1, 8),
    TYPE_PQ2_0: (128, 34),
    TYPE_PTQ1_0: (128, 28),
    TYPE_TQ1_0: (256, 54),
    TYPE_TQ2_0: (256, 66),
    TYPE_F8_E4M3: (1, 1),
    TYPE_U27_1: (128, 80),
    TYPE_U81_1: (128, 108),
    **{
        type_id: (fmt.block_elements, fmt.block_bytes)
        for type_id, fmt in BLOCK_FORMATS.items()
    },
}
# Types whose tensors GGUFFile presents as another type, converted as they are read without changing
# a value: TQ1_0 and TQ2_0 as Q2_0 (each 256-value scale repeated for its four 64-value blocks),
# F8_E4M3 as BF16, U27_1 (codes -13 .. 13) as Q5_0 and U81_1 (-40 .. 40) as Q8_0, whose four 32-value
# blocks repeat the scale. PTQ1_0 has dense products of its own; a routed-expert bank
# (`*_exps.weight`) of it becomes Q2_0.
STORED_AS = {TYPE_TQ1_0: TYPE_Q2_0, TYPE_TQ2_0: TYPE_Q2_0, TYPE_F8_E4M3: TYPE_BF16,
             TYPE_U27_1: TYPE_Q5_0, TYPE_U81_1: TYPE_Q8_0}
# Types of a GGUF that no product of llama.cpp reads as a weight.
NOT_WEIGHTS = {9: "Q8_1", 15: "Q8_K", 25: "I16", 28: "F64"}
TERNARY_GROUP = 128
TERNARY_TYPES = frozenset((TYPE_PQ2_0, TYPE_PTQ1_0))

_SCALAR_FORMATS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True, slots=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.type_id, str(self.type_id))

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        if self.type_id not in BLOCK_GEOMETRY:
            name = NOT_WEIGHTS.get(self.type_id)
            raise ValueError(
                f"{self.name}: ggml type {self.type_id} ({name}) holds no weights in llama.cpp"
                if name else f"{self.name}: unknown ggml type {self.type_id}"
            )
        block_elements, block_bytes = BLOCK_GEOMETRY[self.type_id]
        if self.elements % block_elements:
            raise ValueError(
                f"{self.name}: {self.elements} elements are not whole blocks"
            )
        return self.elements // block_elements * block_bytes


@dataclass(frozen=True, slots=True)
class TernaryBlocks:
    """Decoded ternary rows: ``values`` in ``{-1, 0, +1}`` and one scale per 128."""

    values: np.ndarray  # int8 [rows, groups, 128]
    scales: np.ndarray  # float16 [rows, groups]

    @property
    def rows(self) -> int:
        return int(self.values.shape[0])

    @property
    def k(self) -> int:
        return int(self.values.shape[1]) * TERNARY_GROUP


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.position = 0

    def unpack(self, format: str) -> tuple[Any, ...]:
        size = struct.calcsize(format)
        values = struct.unpack_from("<" + format, self.data, self.position)
        self.position += size
        return values

    def string(self) -> str:
        (length,) = self.unpack("Q")
        value = self.data[self.position : self.position + length]
        if len(value) != length:
            raise ValueError("GGUF string runs past the header")
        self.position += length
        return value.decode("utf-8")

    def value(self, type_id: int) -> Any:
        if type_id == _TYPE_STRING:
            return self.string()
        if type_id == _TYPE_ARRAY:
            (element_type,) = self.unpack("I")
            (count,) = self.unpack("Q")
            if element_type in _SCALAR_FORMATS:
                format = _SCALAR_FORMATS[element_type]
                values = self.unpack(format * count)
                return list(values)
            return [self.value(element_type) for _ in range(count)]
        if type_id not in _SCALAR_FORMATS:
            raise ValueError(f"unsupported GGUF value type {type_id}")
        return self.unpack(_SCALAR_FORMATS[type_id])[0]


def _block_type(kv: dict[str, Any], wire: int) -> int:
    # Loyal's Muse Glimmer dialect assigns 144 to TQ1_G. Agention uses that
    # number for TQ2_T expert banks, with a different block length.
    if wire == GGUF_TQ2_T.ggml_type and kv.get("general.architecture") == "muse-glimmer":
        return TYPE_TQ1_G
    return wire


class GGUFFile:
    """Parse the header of a GGUF v3 file and read its tensor bytes on request.

    Every read returns a fresh array of exactly the requested bytes and then drops them from the
    page cache, so a pass over a file larger than RAM holds one request at a time. A tensor of a
    type in STORED_AS appears as that type, and its reads return the converted bytes; `stored`
    keeps the file's own directory entries.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.file_bytes = self.path.stat().st_size
        with self.path.open("rb") as handle:
            head = handle.read(64 * 1024 * 1024)
        cursor = _Cursor(head)
        magic = head[:4]
        cursor.position = 4
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path}: not a GGUF file")
        (version,) = cursor.unpack("I")
        if version != GGUF_VERSION:
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")
        (tensor_count,) = cursor.unpack("Q")
        (kv_count,) = cursor.unpack("Q")
        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = cursor.string()
            (type_id,) = cursor.unpack("I")
            kv[key] = cursor.value(type_id)
        tensors: dict[str, TensorInfo] = {}
        for _ in range(tensor_count):
            name = cursor.string()
            (rank,) = cursor.unpack("I")
            dims = cursor.unpack("Q" * rank)
            (type_id,) = cursor.unpack("I")
            (offset,) = cursor.unpack("Q")
            if name in tensors:
                raise ValueError(f"{self.path}: duplicate tensor {name}")
            # GGUF lists the fastest dimension first; NInfer shapes are row-major. A writer may pad
            # a matrix or vector to ggml's four dimensions (DealignAI's Qwen4 MTP GGUFs store
            # hc_attn_up as 8192 x 256 x 1 x 1); llama.cpp ignores outer dimensions of 1, and so
            # does this reader past two. A two-dimensional one-row matrix stays as stored.
            shape = tuple(reversed(dims))
            if len(shape) > 2:
                outer = next((i for i, d in enumerate(shape[:-1]) if d != 1), len(shape) - 1)
                shape = shape[outer:]
            type_id = _block_type(kv, type_id)
            tensors[name] = TensorInfo(name, shape, type_id, offset)
        self.kv = kv
        self.stored = tensors
        self.tensors = {name: _presented(info) for name, info in tensors.items()}
        self.alignment = int(kv.get("general.alignment", DEFAULT_ALIGNMENT))
        self.header_bytes = cursor.position
        self.data_offset = align_up(self.header_bytes, self.alignment)
        self._file = open(self.path, "rb", buffering=0)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> GGUFFile:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @property
    def data_bytes_available(self) -> int:
        return max(0, self.file_bytes - self.data_offset)

    def truncated(self) -> bool:
        """Whether the file ends before the last byte its tensor directory names."""

        end = max((info.offset + info.nbytes for info in self.stored.values()), default=0)
        return self.data_bytes_available < end

    def info(self, name: str) -> TensorInfo:
        try:
            return self.tensors[name]
        except KeyError as error:
            raise KeyError(f"{self.path}: tensor {name} is absent") from error

    def tensor_bytes(
        self, name: str, byte_begin: int = 0, byte_end: int | None = None
    ) -> np.ndarray:
        info = self.info(name)
        end = info.nbytes if byte_end is None else byte_end
        if not 0 <= byte_begin <= end <= info.nbytes:
            raise ValueError(
                f"{name}: byte range [{byte_begin},{end}) is outside {info.nbytes}"
            )
        stored = self.stored[name]
        if stored.type_id != info.type_id:
            # Whole stored blocks around the range, converted, then the range within them.
            elements, stored_bytes = BLOCK_GEOMETRY[stored.type_id]
            bytes_out = info.nbytes // (stored.nbytes // stored_bytes)
            first, last = byte_begin // bytes_out, -(-end // bytes_out)
            raw = self._file_bytes(stored, first * stored_bytes, last * stored_bytes)
            converted = _CONVERSIONS[stored.type_id](raw.reshape(-1, stored_bytes), name)
            return converted.reshape(-1)[byte_begin - first * bytes_out:end - first * bytes_out]
        return self._file_bytes(info, byte_begin, end)

    def stored_type(self, name: str) -> int:
        """The type the file itself gives a tensor, a type in STORED_AS included."""

        self.info(name)
        return self.stored[name].type_id

    def stored_bytes(self, name: str, byte_begin: int, byte_end: int) -> np.ndarray:
        """The file's own bytes of a tensor, a type in STORED_AS included."""

        return self._file_bytes(self.stored[name], byte_begin, byte_end)

    def _file_bytes(self, info: TensorInfo, byte_begin: int, end: int) -> np.ndarray:
        """Bytes ``[byte_begin, end)`` of a tensor as the file stores it."""

        name = info.name
        start = self.data_offset + info.offset + byte_begin
        stop = self.data_offset + info.offset + end
        if stop > self.file_bytes:
            raise ValueError(
                f"{name}: bytes [{byte_begin},{end}) are past the end of the file "
                f"({self.file_bytes} bytes; the data section may be truncated)"
            )
        if self._file is None:
            raise ValueError(f"{self.path}: the file is closed")
        out = np.empty(stop - start, dtype=np.uint8)
        fd = self._file.fileno()
        pread_into(fd, out, start)
        discard_cached_pages(fd, start, stop - start)
        return out

    def _row_bytes(self, info: TensorInfo) -> int:
        if len(info.shape) < 2:
            raise ValueError(
                f"{info.name}: row access requires rank 2 or more, got {info.shape}"
            )
        columns = info.shape[-1]
        block_elements, block_bytes = BLOCK_GEOMETRY[info.type_id]
        if columns % block_elements:
            raise ValueError(f"{info.name}: {columns} columns are not whole blocks")
        return columns // block_elements * block_bytes

    def read_direct(self, name: str) -> np.ndarray:
        """Return F32/F16/BF16 words as float32 in the tensor's row-major shape."""

        info = self.info(name)
        raw = self.tensor_bytes(name)
        if info.type_id == TYPE_F32:
            values = np.frombuffer(raw, dtype="<f4")
        elif info.type_id == TYPE_F16:
            values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif info.type_id == TYPE_BF16:
            words = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            values = words.view(np.float32)
        else:
            raise ValueError(f"{name}: {info.type_name} is not a direct format")
        return np.ascontiguousarray(values.reshape(info.shape))

    def read_bf16_words(
        self, name: str, row_begin: int = 0, row_end: int | None = None
    ) -> np.ndarray:
        """BF16 words of rows ``[row_begin, row_end)``, the leading dimension's rows: the whole
        tensor in its shape by default."""

        info = self.info(name)
        if info.type_id != TYPE_BF16:
            raise ValueError(f"{name}: expected BF16, got {info.type_name}")
        rows = info.shape[0] if info.shape else 1
        end = rows if row_end is None else row_end
        if not 0 <= row_begin <= end <= rows:
            raise ValueError(f"{name}: row range [{row_begin},{end}) is outside {rows}")
        row_bytes = info.nbytes // rows
        raw = self.tensor_bytes(name, row_begin * row_bytes, end * row_bytes)
        shape = info.shape if info.shape else ()
        if row_begin != 0 or end != rows:
            shape = (end - row_begin, *info.shape[1:])
        return np.frombuffer(raw, dtype="<u2").reshape(shape)

    def read_blocks(
        self, name: str, row_begin: int = 0, row_end: int | None = None
    ) -> np.ndarray:
        """Rows ``[row_begin, row_end)`` of a ggml block matrix as ``uint8 [rows, row_bytes]``.

        A stack of matrices (an expert bank ``[experts, rows, k]``) is addressed by its flattened
        rows, matrix-major, as the file stores them.
        """

        info = self.info(name)
        if info.type_id not in BLOCK_FORMATS:
            raise ValueError(f"{name}: {info.type_name} is not a stored block format")
        rows = prod(info.shape[:-1])
        end = rows if row_end is None else row_end
        if not 0 <= row_begin <= end <= rows:
            raise ValueError(f"{name}: row range [{row_begin},{end}) is outside {rows}")
        row_bytes = self._row_bytes(info)
        raw = self.tensor_bytes(name, row_begin * row_bytes, end * row_bytes)
        return raw.reshape(end - row_begin, row_bytes)

    def read_rows(self, name: str, index: np.ndarray) -> np.ndarray:
        """Rows ``index`` (flattened as in read_blocks; any order, repeats allowed) of a ggml
        block matrix as ``uint8 [len(index), row_bytes]``.

        Selected rows are read in runs, through gaps of at most ROW_GAP_BYTES, so a sparse
        selection reads about its own size instead of the whole span between its first and
        last row.
        """

        info = self.info(name)
        if info.type_id not in BLOCK_FORMATS:
            raise ValueError(f"{name}: {info.type_name} is not a stored block format")
        rows = prod(info.shape[:-1])
        row_bytes = self._row_bytes(info)
        index = np.asarray(index, dtype=np.int64).reshape(-1)
        if index.size == 0:
            return np.empty((0, row_bytes), dtype=np.uint8)
        if int(index.min()) < 0 or int(index.max()) >= rows:
            raise ValueError(f"{name}: selected rows are outside [0, {rows})")
        unique, inverse = np.unique(index, return_inverse=True)
        # Two selected rows share a read when the rows between them span at most ROW_GAP_BYTES.
        splits = np.flatnonzero(np.diff(unique) > ROW_GAP_BYTES // row_bytes + 1) + 1
        out = np.empty((unique.size, row_bytes), dtype=np.uint8)
        for begin, end in zip((0, *splits.tolist()), (*splits.tolist(), unique.size)):
            first, last = int(unique[begin]), int(unique[end - 1]) + 1
            out[begin:end] = self.read_blocks(name, first, last)[unique[begin:end] - first]
        if unique.size == index.size and np.array_equal(unique, index):
            return out
        return out[inverse.reshape(-1)]

    def read_ternary(
        self, name: str, row_begin: int = 0, row_end: int | None = None
    ) -> TernaryBlocks:
        """Decode rows ``[row_begin, row_end)`` of a PQ2_0 or PTQ1_0 matrix."""

        info = self.info(name)
        if info.type_id not in TERNARY_TYPES:
            raise ValueError(f"{name}: {info.type_name} is not a ternary format")
        rows, columns = info.shape
        end = rows if row_end is None else row_end
        if not 0 <= row_begin <= end <= rows:
            raise ValueError(f"{name}: row range [{row_begin},{end}) is outside {rows}")
        row_bytes = self._row_bytes(info)
        raw = self.tensor_bytes(name, row_begin * row_bytes, end * row_bytes)
        blocks = raw.reshape(end - row_begin, columns // TERNARY_GROUP, -1)
        if info.type_id == TYPE_PQ2_0:
            return decode_pq2_0(blocks)
        return decode_ptq1_0(blocks)


def _presented(info: TensorInfo) -> TensorInfo:
    """The directory entry readers see: the tensor in the type its bytes are converted to."""

    if info.type_id == TYPE_PTQ1_0 and info.name.endswith("_exps.weight"):
        return replace(info, type_id=TYPE_Q2_0)
    return replace(info, type_id=STORED_AS.get(info.type_id, info.type_id))


def tq2_0_as_q2_0(blocks: np.ndarray, name: str) -> np.ndarray:
    """``[blocks, 66]`` TQ2_0 blocks as ``[blocks, 72]``, four Q2_0 blocks each. Value v of a
    block's 128-value half h is bits 2 (v // 32) of byte 32 h + v % 32; the scale follows the 64
    code bytes. Both types' codes c stand for (c - 1) d."""

    codes = blocks[:, :64].reshape(-1, 2, 1, 32)
    values = (codes >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & 3
    return _q2_0_blocks(values.reshape(-1, 256), blocks[:, 64:66])


def tq1_0_as_q2_0(blocks: np.ndarray, name: str) -> np.ndarray:
    """``[blocks, 54]`` TQ1_0 blocks as ``[blocks, 72]``, four Q2_0 blocks each: 48 bytes of five
    base-3 digits (32 bytes, then 16, a digit's values together), 4 bytes of four digits, then the
    scale. Digit t of byte q is ((q 3^t mod 256) 3) >> 8."""

    parts = []
    for begin, width, digits in ((0, 32, 5), (32, 16, 5), (48, 4, 4)):
        chunk = blocks[:, begin:begin + width].astype(np.uint16)
        for digit in range(digits):
            parts.append((((chunk * _POW3[digit]) & 0xFF) * 3) >> 8)
    return _q2_0_blocks(np.concatenate(parts, axis=1).astype(np.uint8), blocks[:, 52:54])


def ptq1_0_as_q2_0(blocks: np.ndarray, name: str) -> np.ndarray:
    """``[blocks, 28]`` PTQ1_0 blocks as ``[blocks, 36]``, two Q2_0 blocks each."""

    ternary = decode_ptq1_0(blocks.reshape(1, -1, 28))
    return _q2_0_blocks((ternary.values[0] + 1).astype(np.uint8), blocks[:, 26:28])


def lane_trits(qs: np.ndarray, qh: np.ndarray) -> np.ndarray:
    """The 128 digits 0 .. 2 of each group of TernaryNet's ternary layout: 24 bytes of five base-3
    digits and two of four, ``[..., 24]`` and ``[..., 2]`` to ``uint8 [..., 128]``.

    Each 32 values read six bytes and two digits of their own: values 4 i + k are digit i of byte
    4 c + k (i < 5), 20 + k and 24 + k digit k of bytes 16 + 2 c and 17 + 2 c, 28 and 29 those
    bytes' digit 4, 30 and 31 digits 2 (c % 2) and 2 (c % 2) + 1 of byte c / 2 of `qh`. Digit t of
    byte q is ((q 3^t mod 256) 3) >> 8."""

    def digits(bytes_: np.ndarray) -> np.ndarray:
        scaled = (bytes_[..., None].astype(np.uint16) * _POW3[:5]) & 0xFF
        return ((scaled * 3) >> 8).astype(np.uint8)

    five, four = digits(qs), digits(qh)
    out = np.empty((*qs.shape[:-1], 128), dtype=np.uint8)
    for c in range(4):
        chunk = out[..., 32 * c:32 * c + 32]
        chunk[..., :20] = np.moveaxis(five[..., 4 * c:4 * c + 4, :], -1, -2).reshape(
            *qs.shape[:-1], 20)
        for half in (0, 1):
            pair = five[..., 16 + 2 * c + half, :]
            chunk[..., 20 + 4 * half:24 + 4 * half] = pair[..., :4]
            chunk[..., 28 + half] = pair[..., 4]
        chunk[..., 30:] = four[..., c // 2, 2 * (c % 2):2 * (c % 2) + 2]
    return out


def _u_codes(blocks: np.ndarray, parts: int) -> np.ndarray:
    """The codes of U27_1 (three parts) and U81_1 (four) blocks, ``int16 [blocks, 128]``: a binary16
    scale, then each part's digits, the most significant part first. Part a stores its four-digit
    bytes before its five-digit ones, b after, c before, e after."""

    code = np.zeros((blocks.shape[0], 128), dtype=np.int16)
    for begin, four_first in ((2, True), (28, False), (54, True), (80, False))[:parts]:
        part = blocks[:, begin:begin + 26]
        trits = lane_trits(part[:, 2:], part[:, :2]) if four_first else lane_trits(
            part[:, :24], part[:, 24:])
        code = code * 3 + trits
    return code - (3**parts - 1) // 2


def u27_1_as_q5_0(blocks: np.ndarray, name: str) -> np.ndarray:
    """``[blocks, 80]`` U27_1 blocks as ``[blocks, 88]``, four Q5_0 blocks each: the binary16 scale,
    a word whose bit j is value j's fifth bit, and the low nibbles of value + 16, value j < 16 in
    the low half of byte j and value j + 16 in its high half."""

    codes = (_u_codes(blocks, 3) + 16).astype(np.uint8).reshape(-1, 4, 32)
    out = np.empty((blocks.shape[0], 4, 22), dtype=np.uint8)
    out[..., :2] = blocks[:, None, :2]
    out[..., 2:6] = np.packbits(codes >> 4, axis=-1, bitorder="little")
    out[..., 6:] = (codes[..., :16] & 15) | (codes[..., 16:] & 15) << 4
    return out


def u81_1_as_q8_0(blocks: np.ndarray, name: str) -> np.ndarray:
    """``[blocks, 108]`` U81_1 blocks as ``[blocks, 136]``, four Q8_0 blocks each."""

    out = np.empty((blocks.shape[0], 4, 34), dtype=np.uint8)
    out[..., :2] = blocks[:, None, :2]
    out[..., 2:] = _u_codes(blocks, 4).astype(np.int8).view(np.uint8).reshape(-1, 4, 32)
    return out


def _q2_0_blocks(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Rows of 64 g two-bit codes and a binary16 scale as g Q2_0 blocks of that scale each."""

    groups = codes.reshape(codes.shape[0], -1, 16, 4)
    out = np.empty((codes.shape[0], groups.shape[1], 18), dtype=np.uint8)
    out[..., :2] = scales[:, None, :]
    out[..., 2:] = (groups[..., 0] | groups[..., 1] << 2 | groups[..., 2] << 4
                    | groups[..., 3] << 6)
    return out


def f8_e4m3_as_bf16(codes: np.ndarray, name: str) -> np.ndarray:
    """E4M3 bytes (bias 7, no infinities) as BF16 words, which hold every one of their values."""

    codes = np.ascontiguousarray(codes).reshape(-1)
    if ((codes & 0x7F) == 0x7F).any():
        raise ValueError(f"{name}: F8_E4M3 values must be finite")
    return _E4M3_BF16[codes].astype("<u2").view(np.uint8)


def _e4m3_bf16_words() -> np.ndarray:
    word = np.arange(256)
    exponent, mantissa = (word >> 3) & 15, (word & 7).astype(np.float64)
    value = np.where(exponent == 0, np.ldexp(mantissa, -9),
                     np.ldexp(1.0 + mantissa / 8.0, exponent - 7)).astype("<f4")
    return ((value.view("<u4") >> 16) | ((word & 0x80) << 8)).astype("<u2")


_POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint16)
_E4M3_BF16 = _e4m3_bf16_words()
_CONVERSIONS = {TYPE_TQ1_0: tq1_0_as_q2_0, TYPE_TQ2_0: tq2_0_as_q2_0, TYPE_PTQ1_0: ptq1_0_as_q2_0,
                TYPE_F8_E4M3: f8_e4m3_as_bf16, TYPE_U27_1: u27_1_as_q5_0,
                TYPE_U81_1: u81_1_as_q8_0}


# llama.cpp's name for one shard of a split GGUF (`gguf-split`).
SPLIT_NAME = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf")


class GGUFSplit(GGUFFile):
    """The shards of one llama.cpp split GGUF (`NAME-0000k-of-0000n.gguf`) as one file: the first
    shard's metadata describes the model, and every tensor is read from the shard that holds it.

    A shard missing from the directory is left out, so a release whose last shard is a table that
    another source names opens without it; the recipe's own tensor check reports what a missing
    shard held."""

    def __init__(self, first: str | Path) -> None:
        first = Path(first)
        match = SPLIT_NAME.fullmatch(first.name)
        if match is None or int(match[2]) != 1:
            raise ValueError(f"{first}: name the first shard of the split GGUF")
        count = int(match[3])
        self.path = first
        self._parts: list[GGUFFile] = []
        self._owner: dict[str, GGUFFile] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self.stored: dict[str, TensorInfo] = {}
        try:
            for index in range(1, count + 1):
                path = first.with_name(f"{match[1]}-{index:05d}-of-{count:05d}.gguf")
                if index != 1 and not path.exists():
                    continue
                part = GGUFFile(path)
                self._parts.append(part)
                for name, info in part.tensors.items():
                    if name in self._owner:
                        raise ValueError(f"{path}: tensor {name} repeats another shard's")
                    self._owner[name] = part
                    self.tensors[name] = info
                    self.stored[name] = part.stored[name]
        except BaseException:
            self.close()
            raise
        self.kv = self._parts[0].kv
        if int(self.kv.get("split.count", count)) != count:
            raise ValueError(
                f"{first}: split.count is {self.kv.get('split.count')}, the name says {count}"
            )
        self.alignment = self._parts[0].alignment

    def close(self) -> None:
        for part in self._parts:
            part.close()

    def __enter__(self) -> GGUFSplit:
        return self

    def truncated(self) -> bool:
        return any(part.truncated() for part in self._parts)

    def tensor_bytes(
        self, name: str, byte_begin: int = 0, byte_end: int | None = None
    ) -> np.ndarray:
        self.info(name)
        return self._owner[name].tensor_bytes(name, byte_begin, byte_end)

    def stored_bytes(self, name: str, byte_begin: int, byte_end: int) -> np.ndarray:
        self.info(name)
        return self._owner[name].stored_bytes(name, byte_begin, byte_end)


def open_gguf(path: str | Path) -> GGUFFile:
    """A GGUF file, or the whole split when `path` names the first shard of one."""

    path = Path(path)
    match = SPLIT_NAME.fullmatch(path.name)
    if match is not None and int(match[2]) == 1:
        return GGUFSplit(path)
    return GGUFFile(path)



def decode_pq2_0(blocks: np.ndarray) -> TernaryBlocks:
    """Decode ``[rows, groups, 34]`` PQ2_0 blocks: binary16 ``d`` then 32 code bytes."""

    if blocks.ndim != 3 or blocks.shape[-1] != 34:
        raise ValueError(f"PQ2_0 blocks must be [rows, groups, 34], got {blocks.shape}")
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8)
    scales = (
        blocks[:, :, :2].copy().view("<f2").reshape(blocks.shape[0], blocks.shape[1])
    )
    packed = blocks[:, :, 2:]
    # element j lives in byte j // 4 at bits 2 * (j % 4)
    codes = np.stack([(packed >> (2 * bit)) & 3 for bit in range(4)], axis=-1)
    codes = codes.reshape(blocks.shape[0], blocks.shape[1], TERNARY_GROUP)
    if codes.max(initial=0) > 2:
        raise ValueError("PQ2_0 block holds code 3 (+2), which is not ternary")
    values = (codes.astype(np.int16) - 1).astype(np.int8)
    return TernaryBlocks(values, np.ascontiguousarray(scales))


_PTQ1_0_STAGES = (32, 16, 8)
_PTQ1_0_QS_BYTES = 24
_PTQ1_0_QH_BYTES = 2


def _ptq1_0_chunks() -> list[tuple[int, int]]:
    """(byte offset, chunk width) pairs of the staged 5-trit bytes, in decode order."""

    chunks: list[tuple[int, int]] = []
    offset = 0
    for width in _PTQ1_0_STAGES:
        while offset + width <= _PTQ1_0_QS_BYTES:
            chunks.append((offset, width))
            offset += width
    return chunks


def decode_ptq1_0(blocks: np.ndarray) -> TernaryBlocks:
    """Decode ``[rows, groups, 28]`` PTQ1_0 blocks: 24 ``qs``, 2 ``qh``, binary16 ``d``."""

    if blocks.ndim != 3 or blocks.shape[-1] != 28:
        raise ValueError(
            f"PTQ1_0 blocks must be [rows, groups, 28], got {blocks.shape}"
        )
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8)
    rows, groups = blocks.shape[0], blocks.shape[1]
    qs = blocks[:, :, :_PTQ1_0_QS_BYTES].astype(np.uint16)
    qh = blocks[:, :, _PTQ1_0_QS_BYTES : _PTQ1_0_QS_BYTES + _PTQ1_0_QH_BYTES].astype(
        np.uint16
    )
    scales = blocks[:, :, 26:28].copy().view("<f2").reshape(rows, groups)
    parts: list[np.ndarray] = []
    for offset, width in _ptq1_0_chunks():
        chunk = qs[:, :, offset : offset + width]
        for trit in range(5):
            q = (chunk * _POW3[trit]) & 0xFF
            parts.append(((q * 3) >> 8).astype(np.int16))
    for trit in range(4):
        q = (qh * _POW3[trit]) & 0xFF
        parts.append(((q * 3) >> 8).astype(np.int16))
    codes = np.concatenate(parts, axis=-1)
    if codes.shape[-1] != TERNARY_GROUP:
        raise AssertionError("PTQ1_0 decode produced a wrong group width")
    values = (codes - 1).astype(np.int8)
    return TernaryBlocks(values, np.ascontiguousarray(scales))


def encode_pq2_0(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pack ``{-1,0,+1}`` values ``[rows, groups, 128]`` and binary16 scales into PQ2_0 blocks."""

    values = np.asarray(values, dtype=np.int16)
    if values.ndim != 3 or values.shape[-1] != TERNARY_GROUP:
        raise ValueError("PQ2_0 values must be [rows, groups, 128]")
    if values.min(initial=0) < -1 or values.max(initial=0) > 1:
        raise ValueError("PQ2_0 values must be ternary")
    codes = (
        (values + 1).astype(np.uint8).reshape(*values.shape[:2], TERNARY_GROUP // 4, 4)
    )
    packed = np.zeros(codes.shape[:3], dtype=np.uint8)
    for bit in range(4):
        packed |= codes[..., bit] << (2 * bit)
    scale_bytes = (
        np.ascontiguousarray(scales, dtype="<f2")
        .view(np.uint8)
        .reshape(*values.shape[:2], 2)
    )
    return np.concatenate([scale_bytes, packed], axis=-1)


def encode_ptq1_0(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pack ternary values into PTQ1_0 blocks, following ``quantize_row_ptq1_0_ref``."""

    values = np.asarray(values, dtype=np.int16)
    if values.ndim != 3 or values.shape[-1] != TERNARY_GROUP:
        raise ValueError("PTQ1_0 values must be [rows, groups, 128]")
    if values.min(initial=0) < -1 or values.max(initial=0) > 1:
        raise ValueError("PTQ1_0 values must be ternary")
    xi = (values + 1).astype(np.uint16)
    rows, groups = values.shape[:2]
    qs = np.zeros((rows, groups, _PTQ1_0_QS_BYTES), dtype=np.uint16)
    position = 0
    for offset, width in _ptq1_0_chunks():
        chunk = xi[:, :, position : position + 5 * width]
        q = np.zeros((rows, groups, width), dtype=np.uint16)
        for trit in range(5):
            q = q * 3 + chunk[:, :, trit * width : (trit + 1) * width]
        qs[:, :, offset : offset + width] = (q * 256 + 242) // 243
        position += 5 * width
    tail = xi[:, :, position:]
    qh = np.zeros((rows, groups, _PTQ1_0_QH_BYTES), dtype=np.uint16)
    for trit in range(4):
        qh = (
            qh * 3 + tail[:, :, trit * _PTQ1_0_QH_BYTES : (trit + 1) * _PTQ1_0_QH_BYTES]
        )
    qh = ((qh * 3) * 256 + 242) // 243
    scale_bytes = (
        np.ascontiguousarray(scales, dtype="<f2")
        .view(np.uint8)
        .reshape(rows, groups, 2)
    )
    return np.concatenate(
        [qs.astype(np.uint8), qh.astype(np.uint8), scale_bytes], axis=-1
    )


def write_gguf(
    path: str | Path,
    kv: dict[str, Any],
    tensors: Sequence[tuple[str, Sequence[int], int, bytes]],
    alignment: int = DEFAULT_ALIGNMENT,
) -> None:
    """Write a small GGUF v3 file (test fixtures and probes, not a general exporter).

    ``tensors`` holds ``(name, row-major shape, type id, raw block bytes)``. Scalar
    values are typed by Python type: ``bool``, ``int`` (int32 unless it does not fit,
    then uint64), ``float`` (float32), ``str``; lists must be homogeneous.
    """

    def encode_value(value: Any) -> bytes:
        if isinstance(value, bool):
            return struct.pack("<I?", _TYPE_BOOL, value)
        if isinstance(value, int):
            if -(2**31) <= value < 2**31:
                return struct.pack("<Ii", _TYPE_INT32, value)
            return struct.pack("<IQ", 10, value)
        if isinstance(value, float):
            return struct.pack("<If", _TYPE_FLOAT32, value)
        if isinstance(value, str):
            data = value.encode("utf-8")
            return struct.pack("<IQ", _TYPE_STRING, len(data)) + data
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError("empty GGUF arrays are not written by this helper")
            first = value[0]
            if isinstance(first, bool):
                element = _TYPE_BOOL
                body = struct.pack("<" + "?" * len(value), *value)
            elif isinstance(first, int):
                element = _TYPE_INT32
                body = struct.pack("<" + "i" * len(value), *value)
            elif isinstance(first, float):
                element = _TYPE_FLOAT32
                body = struct.pack("<" + "f" * len(value), *value)
            elif isinstance(first, str):
                element = _TYPE_STRING
                body = b"".join(
                    struct.pack("<Q", len(item.encode("utf-8"))) + item.encode("utf-8")
                    for item in value
                )
            else:
                raise TypeError(f"unsupported GGUF array element {type(first)!r}")
            return struct.pack("<IIQ", _TYPE_ARRAY, element, len(value)) + body
        raise TypeError(f"unsupported GGUF value {type(value)!r}")

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv))
    for key, value in kv.items():
        key_bytes = key.encode("utf-8")
        header += struct.pack("<Q", len(key_bytes)) + key_bytes
        header += encode_value(value)
    offset = 0
    payloads: list[bytes] = []
    for name, shape, type_id, raw in tensors:
        info = TensorInfo(name, tuple(shape), _block_type(kv, type_id), offset)
        if len(raw) != info.nbytes:
            raise ValueError(f"{name}: {len(raw)} bytes, expected {info.nbytes}")
        name_bytes = name.encode("utf-8")
        header += struct.pack("<Q", len(name_bytes)) + name_bytes
        header += struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        header += struct.pack("<IQ", type_id, offset)
        payloads.append(raw)
        offset = align_up(offset + len(raw), alignment)
    data_offset = align_up(len(header), alignment)
    with Path(path).open("wb") as handle:
        handle.write(header)
        handle.write(b"\x00" * (data_offset - len(header)))
        cursor = 0
        for raw in payloads:
            handle.write(raw)
            cursor += len(raw)
            padded = align_up(cursor, alignment)
            handle.write(b"\x00" * (padded - cursor))
            cursor = padded


__all__ = [
    "BLOCK_GEOMETRY",
    "DEFAULT_ALIGNMENT",
    "GGUFFile",
    "NOT_WEIGHTS",
    "ROW_GAP_BYTES",
    "STORED_AS",
    "TERNARY_GROUP",
    "TERNARY_TYPES",
    "TYPE_BF16",
    "TYPE_F16",
    "TYPE_F32",
    "TYPE_F8_E4M3",
    "TYPE_IDS",
    "TYPE_NAMES",
    "TYPE_PQ2_0",
    "TYPE_PTQ1_0",
    "TYPE_TQ1_G",
    "TYPE_TQ1_0",
    "TYPE_TQ2_0",
    "TYPE_U27_1",
    "TYPE_U81_1",
    "TensorInfo",
    "TernaryBlocks",
    "align_up",
    "decode_pq2_0",
    "decode_ptq1_0",
    "encode_pq2_0",
    "encode_ptq1_0",
    "lane_trits",
    "write_gguf",
]
