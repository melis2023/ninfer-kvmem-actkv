"""The server weights of Fermion Research's Neutrino-2 and of its draft head: codes and scales as the
files store them.

The server file is ``FERMV510``, a zlib-compressed JSON list of entries and the entries' bytes one after the
other, each with a SHA-256. Its matrices are of two kinds (``code_rows_v1`` in the artifact):

* centroid codes of 3, 4 and 5 bits with an FP16 scale per group (``v51_nf``): the attention's
  projections, some of which add a low-rank product ``eora_A`` x ``eora_B`` in the plain basis;
* trellises of 1 to 2 bits a weight with an FP16 scale per row (``v51_hyb_l16_tb``): the routed experts,
  each of its own width, over the code table ``exp_lut_i8``.

Both lie in a rotated basis of their input: W x = W' R x, where ``rotation`` gives R's tables. The
token table and the head mix both kinds and a few BF16 rows, a kind per token. Smaller tensors are
BF16, FP32 or 8-bit codes with an FP16 scale per 64. The draft head's file (``FermionDraftSource``) holds
4-bit centroid codes in the plain basis.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import struct
from zlib import crc32
import zlib

import numpy as np
import torch

from tools.artifact.codecs.code_rows import TCQ_TABLE, decode_nf, trellis_states
from tools.artifact.formats import CODE_ROW_FORMATS, CodeRowFormat

from .logical import EncodedRows, LogicalSource, array_source
from .orbitquant import ExpertRows

MAGIC = b"FERMV510"
WIRE = "fermion_v51_wire_v1"
NF = {(item.rate // 4, item.group_size): item for item in CODE_ROW_FORMATS.values()
      if item.group_size is not None}
TCQ = {item.rate: item for item in CODE_ROW_FORMATS.values() if item.group_size is None}
# The smallest scale that the vendor's decoder keeps; it raises smaller ones to it.
SMALLEST_NF_SCALE = 1e-6
# A row's codes keep its sum over 15-bit inputs within INT32 (ops/moe_experts/tcq_rows.h).
LARGEST_ROW_SUM = 1 << 17


@dataclass(frozen=True, slots=True)
class Entry:
    kind: str
    dtype: str | dict
    value: object  # an array's shape, a constant's value
    offset: int
    size: int
    digest: str


@dataclass(frozen=True, slots=True)
class VocabularyPart:
    """Rows of the token table or the head of one format, ``tokens`` naming them in turn."""

    name: str
    format: str
    source: LogicalSource
    tokens: torch.Tensor


class FermionSource:
    """An open server file; reads are by entry, so nothing holds the whole file in memory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as stream:
            head = stream.read(44)
            if len(head) != 44 or head[:8] != MAGIC:
                raise ValueError(f"{self.path}: not a Fermion server file ({MAGIC.decode()})")
            header = zlib.decompress(stream.read(struct.unpack("<I", head[8:12])[0]))
        self.header = json.loads(header)
        if self.header.get("format") != WIRE:
            raise ValueError(f"{self.path}: format {self.header.get('format')!r}, not {WIRE!r}")
        self.entries: dict[tuple[str, str], Entry] = {}
        offset = int(self.header["header_bytes"])
        for (scope, name, kind, *rest), size, digest in self.header["entries"]:
            dtype, value = rest if len(rest) == 2 else (rest[0], None)
            self.entries[(scope, name)] = Entry(kind, dtype, value, offset, size, digest)
            offset += size
        if offset != self.header["total_bytes"] or offset != self.path.stat().st_size:
            raise ValueError(f"{self.path}: its entries end at {offset}, the file at "
                             f"{self.path.stat().st_size}")
        self._file = self.path.open("rb")
        self._read: set[tuple[str, str]] = set()

    def __enter__(self) -> FermionSource:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self._file.close()

    def unread(self) -> list[str]:
        """The stored entries that no reader has asked for."""
        return ["|".join(key) for key, item in self.entries.items()
                if item.kind != "const" and key not in self._read]

    def verify(self) -> None:
        """Refuses a file with a byte other than the entries' digests say."""
        for key, item in self.entries.items():
            if item.size and sha256(self._bytes(item, 0, item.size)).hexdigest() != item.digest:
                raise ValueError(f"{self.path}: {'|'.join(key)} is damaged")

    def file_digest(self) -> str:
        """The SHA-256 of the whole file, by which a draft head names its target."""
        with self.path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def _entry(self, scope: str, name: str, kind: str) -> Entry:
        item = self.entries.get((scope, name))
        if item is None or item.kind != kind:
            raise ValueError(f"{self.path}: no {kind} entry {scope}|{name}")
        self._read.add((scope, name))
        return item

    def _bytes(self, item: Entry, begin: int, end: int) -> bytes:
        self._file.seek(item.offset + begin)
        data = self._file.read(end - begin)
        if len(data) != end - begin:
            raise ValueError(f"{self.path}: the file ends inside an entry")
        return data

    def constant(self, scope: str, name: str):
        return self._entry(scope, name, "const").value

    def _constants(self, scope: str, expected: dict) -> None:
        for name, value in expected.items():
            if (stored := self.constant(scope, name)) != value:
                raise ValueError(f"{self.path}: {scope}|{name} is {stored!r}, not {value!r}")

    def _array(self, scope: str, name: str, dtype: str, shape: tuple[int, ...]) -> Entry:
        item = self._entry(scope, name, "array")
        if np.dtype(item.dtype) != np.dtype(dtype) or tuple(item.value) != tuple(shape):
            raise ValueError(f"{self.path}: {scope}|{name} is {item.dtype}{item.value}, expected "
                             f"{dtype}{list(shape)}")
        return item

    def array(self, scope: str, name: str, dtype: str, shape: tuple[int, ...],
              begin: int = 0, end: int | None = None) -> torch.Tensor:
        """Rows [begin, end) of a stored array."""
        item = self._array(scope, name, dtype, shape)
        end = shape[0] if end is None else end
        row = prod(shape[1:]) * np.dtype(dtype).itemsize
        words = np.frombuffer(self._bytes(item, begin * row, end * row), dtype=dtype)
        return torch.from_numpy(words.reshape(end - begin, *shape[1:]).copy())

    def side(self, name: str, shape: tuple[int, ...]) -> LogicalSource:
        """A smaller tensor's FP32 values; 8-bit codes times their scales are exact in it."""
        item = self._entry("side", name, "side_v51")
        meta = item.dtype
        if prod(meta["shape"]) != prod(shape):
            raise ValueError(f"{self.path}: {name} is {meta['shape']}, expected {list(shape)}")
        data = self._bytes(item, 0, item.size)
        if meta["mode"] == "native":
            dtype = {"torch.bfloat16": torch.bfloat16, "torch.float32": torch.float32}[meta["dtype"]]
            values = torch.frombuffer(bytearray(data), dtype=dtype).to(torch.float32)
        elif meta["mode"] == "q8_g64" and meta["bits"] == 8 and meta["gsize"] == 64:
            codes = torch.frombuffer(bytearray(data[: meta["q_len"]]), dtype=torch.uint8)
            scales = torch.frombuffer(bytearray(data[meta["q_len"]:]), dtype=torch.float16)
            values = ((codes.to(torch.float32) - 127.0).reshape(-1, 64)
                      * scales.to(torch.float32).unsqueeze(-1)).reshape(-1)
        else:
            raise ValueError(f"{self.path}: {name} is stored as {meta}")
        if values.numel() != prod(shape) or not bool(torch.isfinite(values).all()):
            raise ValueError(f"{self.path}: {name} holds {values.numel()} values for {list(shape)}")
        return array_source(values.reshape(meta["shape"]), f"{self.path.name}:{name}")

    def matrix(self, scope: str, shape: tuple[int, int]) -> LogicalSource:
        """A matrix of centroid codes, as stored."""
        n, k = shape
        self._constants(scope, {"kind": "v51_nf", "quant_kind": "nf", "rot_mode": "r51",
                                "shape": [n, k]})
        bits, group = self.constant(scope, "bits"), self.constant(scope, "gsize")
        if (bits, group) not in NF:
            raise ValueError(f"{self.path}: {scope}: {bits}-bit codes with a scale per {group}")
        spec = NF[(bits, group)]
        row = spec.row_bytes(k)
        scales = self.array(scope, "sc", "<f2", (n, spec.scales(k)))
        self._check_scales(scope, scales)
        self._array(scope, "q", "|u1", (n * row,))

        def encoded(begin: int, end: int) -> EncodedRows:
            codes = self.array(scope, "q", "|u1", (n * row,), begin * row, end * row)
            return EncodedRows(spec.name, codes.reshape(end - begin, row), scales[begin:end])

        return self._stored(shape, scope, encoded)

    def _check_scales(self, scope: str, scales: torch.Tensor) -> None:
        values = scales.to(torch.float32)
        if not bool((torch.isfinite(values) & (values >= SMALLEST_NF_SCALE)).all()):
            raise ValueError(f"{self.path}: {scope}: scales below {SMALLEST_NF_SCALE} have no form "
                             "here")

    def _stored(self, shape, label: str, encoded=None) -> LogicalSource:
        def values(begin: int, end: int) -> torch.Tensor:
            raise ValueError(f"{self.path}: {label} lies in a rotated basis; import it as stored")

        return LogicalSource(tuple(shape), f"{self.path.name}:{label}", values, encoded)

    def low_rank(self, scope: str, shape: tuple[int, int]) -> tuple[LogicalSource, LogicalSource] | None:
        """The factors ``[n, rank]`` and ``[rank, k]`` of the product that adds to a matrix."""
        left = self.entries.get((scope, "eora_A"))
        if left is None:
            return None
        n, k = shape
        rank = int(left.value[1])
        return tuple(array_source(self.array(scope, name, "<f2", dims).to(torch.float32),
                                  f"{self.path.name}:{scope}|{name}")
                     for name, dims in (("eora_A", (n, rank)), ("eora_B", (rank, k))))

    def table(self, name: str) -> torch.Tensor:
        """An INT8 code table; -128 has no negative and is refused."""
        values = self.array("lut", name, "|i1", (TCQ_TABLE, 4))
        if int(values.min()) == -128:
            raise ValueError(f"{self.path}: {name} holds -128")
        return values

    def bank(self, layer: int, name: str, experts: int, rows: int, k: int) -> list[ExpertRows]:
        """A layer's expert matrices ``gu`` ([gate; up]) or ``dn``, an entry a width."""
        scope = f"L{layer:02d}|{name}::"
        first, prefix = scope.split("|")
        self._constants_of_bank(first, prefix, [experts, rows, k])
        table = self.table("exp_lut_i8")
        alpha = self.array(first, prefix + "alpha", "<f2", (experts, rows))
        rates = self.array(first, prefix + "rates", "|i1", (experts,)).tolist()
        out = []
        for rate in sorted(set(rates)):
            if rate not in TCQ:
                raise ValueError(f"{self.path}: {scope}: {rate} bits per four weights")
            spec = TCQ[rate]
            held = tuple(i for i, value in enumerate(rates) if value == rate)
            out.append(ExpertRows(spec.name, self._trellises(
                first, f"{prefix}p_r{rate}", spec, (len(held) * rows, k),
                alpha[list(held)].reshape(-1, 1), table), held))
        return out

    def _constants_of_bank(self, scope: str, prefix: str, shape: list[int]) -> None:
        self._constants(scope, {prefix + "kind": "v51_hyb_l16_tb", prefix + "cb_kind": "hyb_l16_tb",
                                prefix + "rot_mode": "r51", prefix + "shape": shape})

    def _trellises(self, scope: str, name: str, spec: CodeRowFormat, shape: tuple[int, int],
                   scales: torch.Tensor, table: torch.Tensor) -> LogicalSource:
        n, k = shape
        tiles, size = k // 576, 18 * spec.rate
        self._array(scope, name, "|u1", (n * tiles, size))

        def encoded(begin: int, end: int) -> EncodedRows:
            codes = self.array(scope, name, "|u1", (n * tiles, size), begin * tiles, end * tiles)
            codes = codes.reshape(end - begin, tiles * size)
            self._check_row_sums(f"{scope}|{name}", codes, spec, table)
            return EncodedRows(spec.name, codes, scales[begin:end])

        return self._stored(shape, f"{scope}|{name}", encoded)

    def _check_row_sums(self, label: str, codes: torch.Tensor, spec: CodeRowFormat,
                        table: torch.Tensor) -> None:
        """Refuses a row whose sum of |code| could overflow the engine's INT32 sums."""
        sizes = table.to(torch.int32).abs().sum(1)
        for part in codes.split(4096):
            sums = sizes[trellis_states(part, spec.name) & (TCQ_TABLE - 1)].sum((1, 2))
            if int(sums.max()) > LARGEST_ROW_SUM:
                raise ValueError(f"{self.path}: {label}: a row's codes sum to {int(sums.max())}, above "
                                 f"{LARGEST_ROW_SUM}")

    def bank_matrix(self, layer: int, name: str, experts: int, rows: int, k: int) -> LogicalSource:
        """The bank as a logical matrix, whose rows a recipe takes from ``bank``."""
        self.bank(layer, name, experts, rows, k)
        return self._stored((experts * rows, k), f"L{layer:02d}|{name}")

    def vocabulary(self, name: str, vocab: int, k: int, table: torch.Tensor) -> list[VocabularyPart]:
        """The rows of ``embed`` or ``head`` by kind, each kind's in token order."""
        item = self._entry(name, "vocab_v51", "vocab")
        meta = item.dtype
        expected = {"NV": vocab, "C": k, "q4_g": 128, "q3_g": 128, "cb_kind": "hyb_l16_tb",
                    "quant_kind": "nf", "rot_mode": "r51"}
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{self.path}: {name} is stored as {meta}")
        coded = int(meta["vb_start"])
        kinds = np.frombuffer(self._bytes(item, 0, coded // 4), np.uint8)
        kinds = np.stack([(kinds >> shift) & 3 for shift in (0, 2, 4, 6)], 1).reshape(-1)
        parts, offset = [], coded // 4
        for index, (label, spec, rows) in enumerate((
                ("nf4", NF[(4, 128)], meta["n_q4"]), ("nf3", NF[(3, 128)], meta["n_q3"]),
                ("tcq", TCQ.get(meta["tail_r"]), meta["n_tail"]))):
            tokens = torch.from_numpy(np.flatnonzero(kinds == index))
            if spec is None or len(tokens) != rows:
                raise ValueError(f"{self.path}: {name}: {len(tokens)} {label} rows, not {rows}")
            row, per_row = spec.row_bytes(k), spec.scales(k)
            codes, offset = offset, offset + rows * row
            scales, offset = offset, offset + rows * per_row * 2
            words = torch.frombuffer(bytearray(self._bytes(item, scales, offset)),
                                     dtype=torch.float16).reshape(rows, per_row)
            if spec.group_size is not None:
                self._check_scales(f"{name}|{label}", words)

            def encoded(begin: int, end: int, spec=spec, codes=codes, row=row, words=words):
                data = bytearray(self._bytes(item, codes + begin * row, codes + end * row))
                stored = torch.frombuffer(data, dtype=torch.uint8).reshape(end - begin, row)
                if spec.group_size is None:
                    self._check_row_sums(f"{name}|tcq", stored, spec, table)
                return EncodedRows(spec.name, stored, words[begin:end])

            parts.append(VocabularyPart(label, spec.name, self._stored(
                (rows, k), f"{name}|{label}", encoded), tokens))
        rows = vocab - coded
        plain = torch.frombuffer(bytearray(self._bytes(item, offset, offset + rows * k * 2)),
                                 dtype=torch.bfloat16).to(torch.float32).reshape(rows, k)
        if offset + rows * k * 2 != item.size or not bool(torch.isfinite(plain).all()):
            raise ValueError(f"{self.path}: {name} holds {item.size} bytes")
        parts.append(VocabularyPart("bf16", "bf16", array_source(
            plain, f"{self.path.name}:{name}|bf16"), torch.arange(coded, vocab)))
        return parts


@dataclass(frozen=True, slots=True)
class Rotation:
    """x' = R x for rows of K = len(mix) * block values: the values times ``signs``, in blocks of
    ``block`` through the normalized Hadamard matrix (Sylvester's order), then the blocks mixed by
    ``mix``: x'[i][b] = sum_j mix[i][j] h[j][b]."""

    signs: torch.Tensor  # FP32 +-1, [K]
    mix: torch.Tensor  # FP32, [blocks, blocks], orthogonal

    @property
    def block(self) -> int:
        return len(self.signs) // len(self.mix)

    def _hadamard(self, x: torch.Tensor) -> torch.Tensor:
        width = 1
        while width < self.block:
            pairs = x.reshape(*x.shape[:-1], -1, 2, width)
            x = torch.stack((pairs[..., 0, :] + pairs[..., 1, :], pairs[..., 0, :] - pairs[..., 1, :]),
                            -2).reshape(x.shape)
            width *= 2
        return x * self.block**-0.5

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        blocks = self._hadamard((x.to(torch.float64) * self.signs).reshape(
            len(x), len(self.mix), self.block))
        return torch.einsum("ij,njb->nib", self.mix.to(torch.float64), blocks).reshape(x.shape)

    def plain(self, x: torch.Tensor) -> torch.Tensor:
        blocks = x.to(torch.float64).reshape(len(x), len(self.mix), self.block)
        mixed = torch.einsum("ij,nib->njb", self.mix.to(torch.float64), blocks)
        return self._hadamard(mixed).reshape(x.shape) * self.signs


# The blocks of a rotation by its values.
ROTATION_BLOCKS = {2304: 9, 1152: 9, 3072: 3}


def check_rotation() -> None:
    """The file holds no rotation, only torch's seeded generator and QR give them: refuse a build of
    torch whose tables are not the ones the release was quantized with."""
    known = rotation(0, "attn_in", 2304)
    signs = sum(1 << (63 - i) for i in range(64) if known.signs[i] < 0)
    mix = [known.mix[0, 0], known.mix[0, 6], known.mix[8, 8]]
    if signs != 0xEB09E5CB538EA263 or any(
            abs(float(a) - b) > 1e-5 for a, b in zip(mix, (0.156066045, 0.734778583, -0.375320762))):
        raise ValueError(f"torch {torch.__version__} does not reproduce the release's rotations")


def rotation(layer: int, name: str, k: int) -> Rotation:
    """The rotation of an input: its tables follow from the layer and the input's name alone."""
    blocks = ROTATION_BLOCKS[k]
    signs = torch.rand(k, generator=torch.Generator().manual_seed(crc32(f"{layer}:{name}".encode())))
    seeds = torch.Generator().manual_seed(crc32(f"v51_Q:{layer}:{name}:{blocks}".encode()))
    q, r = torch.linalg.qr(torch.randn(blocks, blocks, generator=seeds, dtype=torch.float64))
    return Rotation(torch.where(signs < 0.5, -1.0, 1.0),
                    (q * torch.sign(torch.diagonal(r))).to(torch.float32))


DRAFT_MAGIC = b"FERMSPC1"
DRAFT_WIRE = "fermion_fspec_v1"


class FermionDraftSource:
    """The draft head of Neutrino-2 (Neutrino-2-Draft's ``neutrino-2-draft-server.weights``): a
    zlib-compressed JSON header with the head's config and the SHA-256 of the server file it was
    trained for, then the tensors, each with a SHA-256. Its matrices are centroid codes of 4 bits
    with an FP16 scale per 128 weights in the plain basis, its other tensors BF16 or FP32."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        data = self.path.read_bytes()
        if len(data) < 44 or data[:8] != DRAFT_MAGIC:
            raise ValueError(f"{self.path}: not a Fermion draft file ({DRAFT_MAGIC.decode()})")
        offset = 44 + struct.unpack("<I", data[8:12])[0]
        header = json.loads(zlib.decompress(data[44:offset]))
        if header.get("format") != DRAFT_WIRE:
            raise ValueError(f"{self.path}: format {header.get('format')!r}, not {DRAFT_WIRE!r}")
        self.config: dict = header["config"]
        self.target: str = header["target_fv51_sha256"]
        self._tensors: dict[str, tuple[dict, bytes]] = {}
        for entry in header["entries"]:
            stored = data[offset: offset + entry["size"]]
            offset += entry["size"]
            if sha256(stored).hexdigest() != entry["sha256"]:
                raise ValueError(f"{self.path}: {entry['name']} is damaged")
            self._tensors[entry["name"]] = (entry["meta"], stored)
        if offset != len(data):
            raise ValueError(f"{self.path}: its tensors end at {offset}, the file at {len(data)}")
        self._read: set[str] = set()

    def __enter__(self) -> FermionDraftSource:
        return self

    def __exit__(self, *_) -> None:
        pass

    def unread(self) -> list[str]:
        """The stored tensors that no reader has asked for."""
        return [name for name in self._tensors if name not in self._read]

    def _stored(self, name: str, shape: tuple[int, ...]) -> tuple[dict, bytes]:
        if name not in self._tensors:
            raise ValueError(f"{self.path}: no tensor {name}")
        self._read.add(name)
        meta, data = self._tensors[name]
        if tuple(meta["shape"]) != tuple(shape):
            raise ValueError(f"{self.path}: {name} is {meta['shape']}, expected {list(shape)}")
        return meta, data

    def values(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        """A BF16 or FP32 tensor's values in FP32."""
        meta, data = self._stored(name, shape)
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(meta["scheme"])
        if dtype is None or len(data) != prod(shape) * dtype.itemsize:
            raise ValueError(f"{self.path}: {name} is stored as {meta}")
        out = torch.frombuffer(bytearray(data), dtype=dtype).to(torch.float32).reshape(shape)
        if not bool(torch.isfinite(out).all()):
            raise ValueError(f"{self.path}: {name} holds values that are not finite")
        return out

    def matrix(self, name: str, shape: tuple[int, int]) -> LogicalSource:
        """A matrix of centroid codes, as stored."""
        meta, data = self._stored(name, shape)
        n, k = shape
        spec = NF.get((meta.get("bits"), meta.get("gsize")))
        if (spec is None or meta["scheme"] != f"nf{meta['bits']}_g{meta['gsize']}"
                or meta.get("rot_mode") != "none" or meta["q_len"] != n * spec.row_bytes(k)
                or tuple(meta["sc_shape"]) != (n, spec.scales(k))
                or len(data) != meta["q_len"] + 2 * n * spec.scales(k)):
            raise ValueError(f"{self.path}: {name} is stored as {meta}")
        codes = torch.frombuffer(bytearray(data[: meta["q_len"]]), dtype=torch.uint8).reshape(n, -1)
        scales = torch.frombuffer(bytearray(data[meta["q_len"]:]), dtype=torch.float16).reshape(n, -1)
        values = scales.to(torch.float32)
        if not bool((torch.isfinite(values) & (values >= SMALLEST_NF_SCALE)).all()):
            raise ValueError(f"{self.path}: {name}: scales below {SMALLEST_NF_SCALE} have no form here")

        def decoded(begin: int, end: int) -> torch.Tensor:
            first, last = begin // k, -(-end // k)
            rows = decode_nf(codes[first:last], scales[first:last], spec.name).reshape(-1)
            return rows[begin - first * k: end - first * k]

        def encoded(begin: int, end: int) -> EncodedRows:
            return EncodedRows(spec.name, codes[begin:end], scales[begin:end])

        return LogicalSource(tuple(shape), f"{self.path.name}:{name}", decoded, encoded)
