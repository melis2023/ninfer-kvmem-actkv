"""STQ matrices of an OrbitQuant package: their tiles and row norms as the package stores them."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import struct
from types import SimpleNamespace

import numpy as np
import torch

from tools.artifact.formats import TRELLIS_FORMATS
from tools.artifact.layouts import TRELLIS_TILE_ROWS

from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource

TILES = ".packed_weight_indices"
NORMS = ".row_norms"


def stq_format(store: SafetensorsSource, prefix: str, shape: tuple[int, int]) -> str:
    """The format of a packed matrix, whose width the size of its tiles tells."""
    size = prod(store.describe(prefix + TILES).shape)
    for item in TRELLIS_FORMATS.values():
        if size == shape[0] * item.row_bytes(shape[1]):
            return item.name
    raise ValueError(
        f"{prefix}{TILES}: {size} bytes for {shape} weights are none of the STQ widths"
    )


def stq_matrix_source(
    store: SafetensorsSource, prefix: str, shape: tuple[int, int], format: str
) -> LogicalSource:
    """Rows of an STQ matrix, 16 at a time: a row takes its share of its 16 rows' tiles."""
    n, k = shape
    stored = stq_format(store, prefix, shape)
    if stored != format:
        raise ValueError(f"{prefix}: the package holds {stored}, not {format}")
    if store.has(prefix + ".outlier_channels"):
        raise ValueError(
            f"{prefix}: channels kept out of the quantizer (outlier_channels) have no form here"
        )
    return stq_rows(store, prefix, prefix + TILES, prefix + NORMS, shape, format)


def stq_rows(
    store: SafetensorsSource,
    prefix: str,
    tiles_name: str,
    norms_name: str,
    shape: tuple[int, int],
    format: str,
    norm_rows: torch.Tensor | None = None,
) -> LogicalSource:
    """``norm_rows``: where the norm of each row lies among the stored ones, if not in its place."""
    n, k = shape
    tiles, norms = store.describe(tiles_name), store.describe(norms_name)
    if tiles.dtype != "U8" or norms.dtype != "BF16" or (
        norm_rows is None and prod(norms.shape) != n
    ):
        raise ValueError(
            f"{prefix}: expected U8 tiles and {n} BF16 row norms, got {tiles.dtype} and "
            f"{norms.dtype}{norms.shape}"
        )
    row_bytes = TRELLIS_FORMATS[format].row_bytes(k)

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= n or begin % TRELLIS_TILE_ROWS or end % TRELLIS_TILE_ROWS:
            raise ValueError(
                f"{prefix}: rows [{begin},{end}) are not whole {TRELLIS_TILE_ROWS}-row tiles"
            )
        codes = store.read_flat(tiles_name, begin * row_bytes, end * row_bytes)
        return EncodedRows(
            format,
            codes.reshape(end - begin, row_bytes),
            store.read_flat(norms_name, begin, end)
            if norm_rows is None
            else store.read_flat(norms_name)[norm_rows[begin:end]],
        )

    def values(begin: int, end: int) -> torch.Tensor:
        raise ValueError(
            f"{prefix}: an OrbitQuant matrix lies in a rotated basis; import it as it is stored"
        )

    return LogicalSource(shape, f"{store.path}:{prefix} ({format})", values, encoded)


def stq_weights(source: LogicalSource) -> torch.Tensor:
    """The weights of `stq_rows`, FP64, in the basis of their stored rows."""
    from orbitquant.codebooks import stq

    n, k = source.shape
    rows = source.read_encoded(0, n)
    bits = TRELLIS_FORMATS[rows.format].rate / 16
    if bits in stq.STQ_BITS:
        units = stq.decode_stq(rows.codes, bits=bits, out_features=n, in_features=k)
    else:  # 5 bits, which the package's Python lacks: the constants of orbitquant_stq
        if bits != 5:
            raise ValueError(f"{source.label}: the orbitquant package decodes {stq.STQ_BITS} bits")
        hashes = np.arange(1 << 15, dtype=np.uint32) * np.uint32(0x8000387B) & np.uint32(0x8FE08FF7)
        low, high = (part.astype(np.uint16).view(np.float16) for part in (hashes & 0xFFFF, hashes >> 16))
        table = torch.from_numpy((low + high).astype(np.float32) * np.float32(4096 * 1.02))
        words = torch.from_numpy(np.ascontiguousarray(rows.codes.numpy()).reshape(-1).view("<u4")
                                 .astype(np.int64)).reshape(-1, 40)
        start = (5 * torch.arange(1, 257) - 16) % 1280
        first, offset = start >> 5, start & 31
        pair = (words[:, first] & (0xFFFFFFFF >> offset)) << 32 | words[:, (first + 1) % 40]
        slots = table[(pair >> (48 - offset)) & 0x7FFF]
        tiles = torch.empty_like(slots)
        tiles[:, stq.tile_slot_positions()] = slots
        units = tiles.reshape(-1, k // 16, 16, 16).transpose(1, 2).reshape(n, k)
    return units.to(torch.float64) * (rows.scales.to(torch.float64) * k ** -0.5)[:, None]


@dataclass(frozen=True, slots=True)
class ExpertRows:
    """The rows of a bank's experts of one width: ``source`` holds those of ``experts`` in turn."""

    format: str
    source: LogicalSource
    experts: tuple[int, ...]

    def runs(self) -> tuple[tuple[int, int], ...]:
        """The bank's rows that the source's are, a run of consecutive experts at a time."""
        rows = self.source.shape[0] // len(self.experts)
        out: list[list[int]] = []
        for expert in self.experts:
            if out and out[-1][1] == expert * rows:
                out[-1][1] += rows
            else:
                out.append([expert * rows, (expert + 1) * rows])
        return tuple((first, last) for first, last in out)


class StqFolder:
    """Matrices of any model under the names the artifact gives them: every ``*.safetensors`` of a
    folder, which holds ``NAME.codes_nR`` (output-major STQ tiles of R bits per 16 weights,
    ``[N / 16, bytes]``) and ``NAME.norms`` (a BF16 norm a row) for each of its matrices. The routed
    experts of a layer are the banks ``NAME.BANK_codes_nR``, ``NAME.BANK_norms`` and the lists
    ``NAME.experts_nR`` of ``expert_rows``, ``NAME/BANK`` the artifact's bank. The metadata of every
    file names the one rotation of all inputs."""

    FIXED = {"format": "orbitquant-stq", "rotation": "rpbh", "tile_order": "output_major",
             "activation": "absmax_int8"}
    BASIS = ("rotation_seed", "block_size", "rotation_rounds")
    BANK = re.compile(r"(\w+)_(?:codes_n\d+|norms)|experts_n\d+")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.metadata: dict[str, str] = {}
        self._stores: list[SafetensorsSource] = []
        self._banks: dict[tuple[str, str], SafetensorsSource] = {}
        self._matrices: dict[str, SafetensorsSource] = {}
        for file in sorted(self.path.glob("*.safetensors")):
            metadata = safetensors_metadata(file)
            for key, value in self.FIXED.items():
                if metadata.get(key) != value:
                    raise ValueError(f"{file}: {key} is {metadata.get(key)!r}, not {value!r}")
            basis = {key: metadata.get(key) for key in self.BASIS}
            if None in basis.values() or self.metadata not in ({}, basis):
                raise ValueError(f"{file}: rotates its inputs by {basis}, other files by "
                                 f"{self.metadata}")
            self.metadata = basis
            store = SafetensorsSource(file)
            self._stores.append(store)
            for name in store.weight_map:
                key, _, role = name.rpartition(".")
                if role == "norms":
                    if key in self._matrices:
                        raise ValueError(f"{file}: {key} repeats another file's")
                    self._matrices[key] = store
                elif bank := self.BANK.fullmatch(role):
                    if bank[1] and self._banks.setdefault((key, bank[1]), store) is not store:
                        raise ValueError(f"{file}: {key} repeats another file's experts")
                elif not role.startswith("codes_n"):
                    raise ValueError(f"{file}: {name} has no form here")
        if not self._matrices and not self._banks:
            raise ValueError(f"{self.path}: no STQ matrices")
        for store in self._stores:
            for name in store.weight_map:
                key, _, role = name.rpartition(".")
                held = any(layer == key for layer, _ in self._banks) if self.BANK.fullmatch(role) \
                    else key in self._matrices
                if not held:
                    raise ValueError(f"{store.path}: {name} has no norms")
        self._left = set(self._matrices) | {f"{key}.{bank}" for key, bank in self._banks}

    def __enter__(self) -> StqFolder:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        for store in self._stores:
            store.close()

    def __contains__(self, key: str) -> bool:
        return key in self._matrices

    def left(self) -> list[str]:
        """The matrices and banks that no ``source`` or ``bank`` call has taken."""
        return sorted(self._left)

    def matrices(self) -> list[str]:
        return sorted(self._matrices)

    def skip(self, key: str) -> None:
        """Leaves out a matrix or a layer's bank (``NAME.BANK``) of a component not converted."""
        self._left.discard(key)

    def expert_layers(self) -> list[str]:
        """The layers whose routed experts the folder holds."""
        return sorted({key for key, _ in self._banks})

    def banks(self, layer: str) -> list[str]:
        """The banks of a layer of ``expert_layers``."""
        return sorted(name for key, name in self._banks if key == layer)

    def bank(self, layer: str, name: str, shape: tuple[int, int]) -> list[ExpertRows]:
        """The rows of the ``shape`` bank ``name`` of ``layer``, an entry a width."""
        out = expert_rows(self._banks[layer, name], layer + ".", name, shape)
        self._left.discard(f"{layer}.{name}")
        return out

    def basis_config(self) -> SimpleNamespace:
        """What tools.convert.orbitquant.input_basis draws the rotation from."""
        return rotation_config(self.metadata)

    def source(self, key: str, shape: tuple[int, int]) -> LogicalSource:
        """Matrix ``key`` as it is stored, in whole tiles, for a parameter of ``shape``: a vocabulary
        padded further than the stored tiles takes rows of zeros after them."""
        store = self._matrices[key]
        held = [item for item in TRELLIS_FORMATS.values() if store.has(f"{key}.codes_n{item.rate}")]
        if len(held) != 1:
            raise ValueError(f"{store.path}: {key} needs codes of one known width, it has {len(held)}")
        codes, row_bytes = f"{key}.codes_n{held[0].rate}", held[0].row_bytes(shape[1])
        rows, count = shape[0], prod(store.describe(key + ".norms").shape)
        if (count % TRELLIS_TILE_ROWS or rows % TRELLIS_TILE_ROWS or not 0 <= rows - count < 256
                or prod(store.describe(codes).shape) != count * row_bytes):
            raise ValueError(f"{store.path}: {key} does not hold the {rows} x {shape[1]} weights of the "
                             f"model in tiles of {TRELLIS_TILE_ROWS} rows")
        self._left.discard(key)
        stored = stq_rows(store, key, codes, key + ".norms", (count, shape[1]), held[0].name)
        if rows == count:
            return stored

        def encoded(begin: int, end: int) -> EncodedRows:
            own = max(begin, min(end, count))
            pad = end - own
            parts = [stored.read_encoded(begin, own)] if own > begin else []
            tiles = [part.codes for part in parts]
            norms = [part.scales for part in parts]
            if pad:
                tiles.append(torch.zeros((pad, row_bytes), dtype=torch.uint8))
                norms.append(torch.zeros(pad, dtype=torch.bfloat16))
            return EncodedRows(held[0].name, torch.cat(tiles), torch.cat(norms))

        return LogicalSource((rows, shape[1]), f"{stored.label} padded to {rows} rows",
                             stored.read_values, encoded)


RATES = {item.rate: item for item in TRELLIS_FORMATS.values()}


def expert_rows(store: SafetensorsSource, root: str, name: str,
                shape: tuple[int, int]) -> list[ExpertRows]:
    """The rows of the ``shape`` bank ``name`` of the layer ``root``, an entry a width: the experts
    with R bits per 16 weights are numbered in ``experts_nR`` and have their tiles, in that order,
    in ``NAME_codes_nR``; ``NAME_norms`` ``[E, rows]`` are every expert's in turn."""
    n, k = shape
    norms = f"{root}{name}_norms"
    stored = store.describe(norms).shape
    experts, rows = stored[0], n // stored[0]
    if tuple(stored) != (experts, rows) or experts * rows != n:
        raise ValueError(f"{store.path}:{norms}: {stored} are not the norms of {n} rows")
    out = []
    for rate, item in RATES.items():
        if not store.has(f"{root}experts_n{rate}"):
            continue
        held = store.read_flat(f"{root}experts_n{rate}").to(torch.int64)
        tiles = f"{root}{name}_codes_n{rate}"
        size = prod(store.describe(tiles).shape)
        if size != len(held) * rows * item.row_bytes(k):
            raise ValueError(f"{store.path}:{tiles}: {size} bytes are not {len(held)} experts of "
                             f"{rows}x{k} weights of {rate} bits per 16")
        if len(held):
            order = (held[:, None] * rows + torch.arange(rows)).reshape(-1)
            out.append(ExpertRows(item.name, stq_rows(store, tiles, tiles, norms,
                                                       (len(held) * rows, k), item.name, order),
                                  tuple(held.tolist())))
    if sorted(expert for part in out for expert in part.experts) != list(range(experts)):
        raise ValueError(f"{store.path}: its lists of experts do not hold each of the {experts} once")
    return out


class ExpertPack:
    """The routed experts of a MoE model as OrbitQuant's calibration writes them: a folder with a
    file a layer, ``experts-layer-NN.safetensors``. Its tensors ``layers.N.gate_up_codes`` ``[E,
    bands, bytes]`` and ``layers.N.gate_up_norms`` ``[E, 2 * width]`` hold every expert's gate rows
    and then its up rows as output-major STQ tiles with a BF16 norm a row, ``down_codes`` and
    ``down_norms`` its down rows. A layer whose experts differ in width has the numbers of those with
    R bits per 16 weights in ``experts_nR`` and their tiles, in that order, in ``gate_up_codes_nR``
    and ``down_codes_nR``; the norms are every expert's. Every file's metadata names the rotation of
    the inputs, the rounds and Hadamard block that OrbitQuant's rules gave it, and the digests of its
    permutation (INT32, little-endian) and signs (INT8), the rounds one after the other as they are
    applied."""

    # What the engine runs, whatever the values of the other keys.
    FIXED = {"format": "orbitquant-stq", "rotation": "rpbh", "tile_order": "output_major",
             "activation_bits": "8", "activation": "absmax_int8"}
    BANKS = ("gate_up", "down")
    BASIS = ("rotation_seed", "block_size", "rotation_rounds", "rounds", "hadamard_block",
             "permutation_sha256", "signs_sha256")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.root = self.path
        self.config: dict = {}
        self._layers: dict[int, SafetensorsSource] = {}
        self.metadata: dict[str, str] = {}
        for file in sorted(self.path.glob("experts-layer-*.safetensors")):
            metadata = safetensors_metadata(file)
            for key, value in self.FIXED.items():
                if metadata.get(key) != value:
                    raise ValueError(f"{file}: {key} is {metadata.get(key)!r}, not {value!r}")
            if missing := [key for key in self.BASIS if key not in metadata]:
                raise ValueError(f"{file}: its metadata has no {', '.join(missing)}")
            basis = {key: metadata[key] for key in self.BASIS}
            if self.metadata and basis != self.metadata:
                raise ValueError(f"{file}: rotates its inputs by {basis}, other layers by "
                                 f"{self.metadata}")
            self.metadata = basis
            self._layers[int(file.stem.rsplit("-", 1)[1])] = SafetensorsSource(file)
        if not self._layers:
            raise ValueError(f"{self.path}: no experts-layer-NN.safetensors")

    def __enter__(self) -> ExpertPack:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        for store in self._layers.values():
            store.close()

    def bank(self, layer: int, name: str, shape: tuple[int, int]) -> list[ExpertRows]:
        """The rows of the ``shape`` bank ``name``, ``gate_up`` or ``down``, an entry a width."""
        store = self._layers.get(layer)
        if store is None:
            raise ValueError(f"{self.path}: no experts of layer {layer}")
        root = f"layers.{layer}."
        rates = [rate for rate in RATES if store.has(f"{root}experts_n{rate}")]
        known = {f"{root}{bank}_norms" for bank in self.BANKS}
        known |= {f"{root}{part}_n{rate}" for rate in rates
                  for part in ("experts", *(f"{bank}_codes" for bank in self.BANKS))}
        if not rates:
            known |= {f"{root}{bank}_codes" for bank in self.BANKS}
        if other := sorted(set(store.weight_map) - known):
            raise ValueError(f"{store.path}: {', '.join(other)} have no form here")
        if rates:
            return expert_rows(store, root, name, shape)
        n, k = shape
        prefix, norms = root + name, f"{root}{name}_norms"
        stored = store.describe(norms).shape
        experts, rows = stored[0], n // stored[0]
        if tuple(stored) != (experts, rows) or experts * rows != n:
            raise ValueError(f"{store.path}:{norms}: {stored} are not the norms of {n} rows")
        size = prod(store.describe(prefix + "_codes").shape)
        for item in RATES.values():
            if size == n * item.row_bytes(k):
                return [ExpertRows(item.name, stq_rows(store, prefix, prefix + "_codes", norms,
                                                        shape, item.name), tuple(range(experts)))]
        raise ValueError(f"{store.path}:{prefix}_codes: {size} bytes are not {n}x{k} weights of "
                         "one STQ width")

    def matrix(self, layer: int, name: str, shape: tuple[int, int]) -> LogicalSource:
        """The bank as a logical matrix, whose rows a recipe takes from ``bank``."""
        self.bank(layer, name, shape)

        def values(begin: int, end: int) -> torch.Tensor:
            raise ValueError(f"{self.path}: STQ experts lie in a rotated basis; import them as they "
                             "are stored")

        return LogicalSource(shape, f"{self.path}:layers.{layer}.{name}", values)

    def check_basis(self, rounds: int, block: int, permutation: bytes, signs: bytes) -> None:
        """Refuses a basis other than the calibration's, whose tables the files name by digest."""
        stored = (int(self.metadata["rounds"]), int(self.metadata["hadamard_block"]))
        if stored != (rounds, block):
            raise ValueError(
                f"{self.path}: calibrated with {stored[0]} rounds of Hadamard blocks of {stored[1]}, "
                f"but the installed orbitquant makes {rounds} of {block}"
            )
        for name, table in (("permutation", permutation), ("signs", signs)):
            if sha256(table).hexdigest() != self.metadata[name + "_sha256"].lower():
                raise ValueError(
                    f"{self.path}: the {name} table that the installed orbitquant and torch draw from "
                    f"rotation seed {self.metadata['rotation_seed']} is not the calibration's"
                )

    def basis_config(self) -> SimpleNamespace:
        return rotation_config(self.metadata)


def rotation_config(metadata: dict[str, str]) -> SimpleNamespace:
    """What ``orbitquant.input_basis`` reads of an OrbitQuantConfig, from a file's metadata."""
    def whole(text: str) -> int | str:
        return int(text) if text.isdigit() else text

    return SimpleNamespace(
        rotation_seed=int(metadata["rotation_seed"]),
        block_size=whole(metadata["block_size"]),
        rotation_rounds=whole(metadata["rotation_rounds"]),
        activation_quantizer="absmax_int8",
    )


def safetensors_metadata(file: Path) -> dict[str, str]:
    with file.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        return json.loads(stream.read(length)).get("__metadata__", {})
