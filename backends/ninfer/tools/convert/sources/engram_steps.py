"""The n-gram table of OrbitQuant's `engram-steps-1` files: rows of unequal length, one file a layer.

A file holds a layer's `rows` (one after another, 8 zero bytes behind the last), an `index` entry of
69 bytes for each 64 rows, the canonical Huffman `code_lengths` and `values` of its eight code
tables, the shortest row of each (`base`) and the first row of each head (`head_offsets`). The
artifact keeps their bytes, each tensor's layers one after another: rows of the format
`engram_steps_1` (docs/hy4-flash.md)."""

from __future__ import annotations

import hashlib
from itertools import accumulate
from math import prod
from pathlib import Path

import torch

from .logical import LogicalSource
from .orbitquant import safetensors_metadata
from .safetensors import SafetensorsSource

FORMAT = "engram_steps_1"
GROUP, ENTRY, WIDTH, TABLES, SYMBOLS = 64, 69, 96, 8, 256
PIECE = 1 << 26


class EngramSteps:
    """The files `engram-layer-N.safetensors` of `layers`, whose heads have `primes` rows each."""

    # The artifact's tensors: the file's name of each, its dtype there and its format here.
    TENSORS = {"table": ("rows", "U8", "int8"), "index": ("index", "U8", "int8"),
               "code_lengths": ("code_lengths", "U8", "int8"), "values": ("values", "F32", "fp32"),
               "base": ("base", "U8", "int8")}

    def __init__(self, path: str | Path, layers: list[int], primes: list[list[int]]) -> None:
        self.path = Path(path)
        self.layers = list(layers)
        self.layer_rows = [sum(row) for row in primes]
        self.stores: list[SafetensorsSource] = []
        for layer, sizes in zip(layers, primes, strict=True):
            file = self.path / f"engram-layer-{layer}.safetensors"
            metadata = safetensors_metadata(file)
            if metadata.get("format") != "engram-steps-1" or metadata.get("layer") != str(layer):
                raise ValueError(f"{file}: not the engram-steps-1 table of layer {layer}")
            store = SafetensorsSource(file)
            self.stores.append(store)
            groups = (sum(sizes) + GROUP - 1) // GROUP
            shapes = {"index": (groups, ENTRY), "code_lengths": (TABLES, SYMBOLS),
                      "values": (TABLES, SYMBOLS), "base": (TABLES,), "head_offsets": (len(sizes),)}
            for name, shape in shapes.items():
                if tuple(store.describe(name).shape) != shape:
                    raise ValueError(f"{file}:{name} is {store.describe(name).shape}, not {shape}")
            if store.read_flat("head_offsets").tolist() != [0, *accumulate(sizes)][:-1]:
                raise ValueError(f"{file}: its heads begin at other rows than config.json's")
        self.layer_bytes = [prod(store.describe("rows").shape) for store in self.stores]

    def __enter__(self) -> EngramSteps:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        for store in self.stores:
            store.close()

    @property
    def first_rows(self) -> list[int]:
        """The table row where each layer begins: a whole group of the index."""
        starts = [0]
        for rows in self.layer_rows:
            starts.append((starts[-1] + rows + GROUP - 1) // GROUP * GROUP)
        return starts[:-1]

    @property
    def rows(self) -> int:
        return self.first_rows[-1] + self.layer_rows[-1]

    def source(self, name: str) -> LogicalSource:
        """The tensor `name` of the artifact: the files' own words, layer after layer."""
        stored, dtype, _ = self.TENSORS[name]
        shapes = [tuple(store.describe(stored).shape) for store in self.stores]
        if any(store.describe(stored).dtype != dtype for store in self.stores):
            raise ValueError(f"{self.path}: {stored} is not {dtype}")
        starts = [0, *accumulate(prod(shape) for shape in shapes)]

        def values(begin: int, end: int) -> torch.Tensor:
            parts = [store.read_flat(stored, max(begin, first) - first, min(end, last) - first)
                     for store, first, last in zip(self.stores, starts, starts[1:])
                     if begin < last and first < end]
            words = parts[0] if len(parts) == 1 else torch.cat(parts)
            return words.view(torch.int8) if dtype == "U8" else words

        shape = (sum(shape[0] for shape in shapes), *shapes[0][1:])
        return LogicalSource(shape, f"{self.path}:{stored}[{len(self.stores)} layers]", values)

    def config(self) -> dict:
        """What the table component says of its rows."""
        return {"layers": self.layers, "layer_rows": self.layer_rows, "rows": self.rows,
                "row_width": WIDTH, "format": FORMAT, "layer_bytes": self.layer_bytes,
                "table_sha256": self.digest()}

    def digest(self) -> str:
        """SHA-256 of the bytes the artifact stores, in the order of `TENSORS`."""
        digest = hashlib.sha256()
        for name in self.TENSORS:
            source = self.source(name)
            size = prod(source.shape)
            for begin in range(0, size, PIECE):
                digest.update(source.values(begin, min(size, begin + PIECE)).numpy().tobytes())
        return digest.hexdigest()


def stored_words(request):
    """Writes a direct tensor's own words in pieces whose size does not follow its shape."""
    size = prod(request.target.shape)

    def produce(output):
        for begin in range(0, size, PIECE):
            output.write_values(begin, request.values(begin, min(size, begin + PIECE)))

    return request.job(produce=produce)
