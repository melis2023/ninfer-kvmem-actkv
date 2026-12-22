"""ModelOpt CSF32 scale planes. See Neroued/ninfer 06013e643f, tools/artifact/codecs/csf32.py."""

from math import prod

import numpy as np
import torch

from .safetensors import SafetensorsSource


class Csf32Scales:
    """Read whole 128-row tiles that intersect a row range. Keep all offsets local to a matrix."""

    def __init__(self, store: SafetensorsSource, name: str, rows: int, columns: int):
        if rows % 32 or rows <= 0 or columns <= 0:
            raise ValueError(
                f"{name}: CSF32 requires complete 32-row blocks and positive width"
            )
        self.store = store
        self.prefix = name + ".csf32_"
        self.rows = rows
        self.columns = columns
        self.pairs = (columns + 1) // 2
        self.tiles_per_strip = (columns + 3) // 4
        blocks = (rows // 32) * self.pairs
        pages = (((rows + 127) // 128) * self.tiles_per_strip + 31) // 32
        self.exceptions = prod(store.describe(self.prefix + "exceptions").shape)
        if self.exceptions > rows * columns or self.exceptions >= 1 << 31:
            raise ValueError(f"{name}: invalid CSF32 exception count")
        for field, dtype, size in (
            ("bases", "U8", rows),
            ("codes", "U8", rows * columns // 2),
            ("offsets", "U16", blocks + pages),
            ("page_bases", "U32", pages),
            ("exceptions", "U16", self.exceptions),
        ):
            info = store.describe(self.prefix + field)
            if info.dtype != dtype or prod(info.shape) != size:
                raise ValueError(f"{name}: expected {size} {dtype} CSF32 {field}")

    def _read(self, field, begin, end):
        return self.store.read_flat(self.prefix + field, int(begin), int(end)).numpy()

    def _ranges(self, row, groups):
        # A page spans 32 tiles of 128 rows by four scale columns. Each page has
        # its own zero offset and a terminal offset. Page bases count bytes.
        tile = row // 128 * self.tiles_per_strip
        pair = np.repeat(np.arange(self.pairs), groups)
        pages = (tile + pair // 2) // 32
        block = row // 32 * self.pairs
        index = block + np.arange(pair.size) + pages
        boundary = tile % 32 == 0 and row > 0
        first = index[0] - int(boundary)
        offsets = self._read("offsets", first, index[-1] + 2)
        base_page = pages[0] - int(boundary)
        bases = self._read("page_bases", base_page, pages[-1] + 1).astype(np.int64)
        starts, ends = offsets[index - first], offsets[index - first + 1]
        absolute = bases[pages - base_page] // 2
        begin, end = absolute + starts, absolute + ends
        new_page = np.r_[tile % 32 == 0, np.diff(pages) != 0]
        if (
            np.any(bases % 2)
            or np.any(starts[new_page])
            or np.any(end < begin)
            or np.any(end - begin > 32 * np.minimum(2, self.columns - 2 * pair))
            or np.any(begin[1:] != end[:-1])
            or end[-1] > self.exceptions
            or (row == 0 and begin[0] != 0)
            or (boundary and bases[0] // 2 + offsets[0] != begin[0])
            or (row + groups * 32 == self.rows and end[-1] != self.exceptions)
        ):
            raise ValueError(f"{self.prefix}: invalid CSF32 exception ranges")
        return begin, end

    def _strip(self, row):
        height = min(128, self.rows - row)
        groups, columns = height // 32, self.columns
        begin, end = self._ranges(row, groups)
        packed = self._read("codes", row * columns // 2, (row + height) * columns // 2)
        # Each pair of columns visits all 32-row blocks before the next pair.
        # A final single column packs consecutive rows into the two nibbles.
        deltas = np.empty((height, columns), dtype=np.uint8)
        even = columns // 2 * 2
        pairs = packed[: height * (even // 2)].reshape(even // 2, height).T
        deltas[:, :even:2] = pairs & 15
        deltas[:, 1:even:2] = pairs >> 4
        if columns % 2:
            tail = packed[-height // 2 :]
            deltas[::2, -1], deltas[1::2, -1] = tail & 15, tail >> 4
        scales = (
            self._read("bases", row, row + height).astype(np.uint16)[:, None] + deltas
        )
        if end[-1] > begin[0]:
            records = self._read("exceptions", begin[0], end[-1])
            block = np.repeat(np.arange(begin.size), end - begin)
            pos = records & 255
            r = (block % groups) * 32 + pos // 2
            c = (block // groups) * 2 + pos % 2
            if (
                np.any(pos >= 64)
                or np.any(c >= columns)
                or np.unique(block * 64 + pos).size != records.size
            ):
                raise ValueError(f"{self.prefix}: invalid CSF32 exception positions")
            scales[r, c] = records >> 8
        if np.any(scales > 126):
            raise ValueError(f"{self.prefix}: invalid CSF32 E4M3 scale")
        return scales.astype(np.uint8)

    def read(self, begin: int, end: int) -> torch.Tensor:
        out = np.empty((end - begin, self.columns), dtype=np.uint8)
        for row in range(begin // 128 * 128, end, 128):
            first, last = max(row, begin), min(row + 128, end)
            out[first - begin : last - begin] = self._strip(row)[
                first - row : last - row
            ]
        return torch.from_numpy(out)
