"""Read NVFP4 matrix words and apply each checkpoint's own scale operation."""

import struct
from math import prod

import torch

from tools.artifact.formats import valid_positive_fp32_word

from .csf32 import Csf32Scales
from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource


def _scale_word(store: SafetensorsSource, name: str) -> bytes:
    info = store.describe(name)
    if info.dtype != "F32" or prod(info.shape) != 1:
        raise ValueError(f"{name}: expected a source FP32 scalar")
    tensor = store.read_flat(name)
    raw = tensor.view(torch.uint8).numpy().tobytes()
    if not valid_positive_fp32_word(struct.unpack("<I", raw)[0]):
        raise ValueError(f"{name}: scale must be finite and positive")
    return raw


def _reciprocal_f32_word(raw: bytes) -> bytes:
    """Only divisor-based targets need this rounded reciprocal."""
    try:
        return struct.pack("<f", 1.0 / struct.unpack("<f", raw)[0])
    except OverflowError as error:
        raise ValueError("NVFP4 reciprocal exceeds the FP32 divisor range") from error


class Nvfp4Matrix:
    def __init__(self, store: SafetensorsSource, prefix: str, shape: tuple[int, int]):
        self.store, self.prefix = store, prefix
        self.n, self.k = shape
        if self.k % 16:
            raise ValueError(f"{prefix}: NVFP4 source K must be divisible by 16")
        self.multiply = not store.has(prefix + ".weight_packed")
        self.packed = prefix + (".weight" if self.multiply else ".weight_packed")
        self.scale = prefix + ".weight_scale"
        self.weight = prefix + (
            ".weight_scale_2" if self.multiply else ".weight_global_scale"
        )
        self.activation = prefix + (
            ".input_scale" if self.multiply else ".input_global_scale"
        )

    def words(self, begin: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read codes and natural scale words independently of the matrix factor."""
        if not 0 <= begin < end <= self.n:
            raise ValueError(f"{self.prefix}: invalid encoded rows [{begin},{end})")
        info = self.store.describe(self.packed)
        if info.dtype != "U8" or info.shape != (self.n, self.k // 2):
            raise ValueError(f"{self.packed}: expected packed NVFP4 U8 codes")
        cols = self.k // 16
        if self.store.has(self.scale + ".csf32_bases"):
            if not self.multiply or self.store.has(self.scale):
                raise ValueError(f"{self.scale}: expected one ModelOpt scale layout")
            scales = Csf32Scales(self.store, self.scale, self.n, cols).read(begin, end)
        else:
            info = self.store.describe(self.scale)
            if info.dtype != "F8_E4M3" or info.shape != (self.n, cols):
                raise ValueError(f"{self.scale}: expected F8_E4M3[{self.n},{cols}]")
            raw = self.store.read_flat(self.scale, begin * cols, end * cols)
            scales = raw.view(torch.uint8).reshape(end - begin, cols)
            if bool((scales > 126).any()):
                raise ValueError(
                    f"{self.scale}: expected nonnegative finite E4M3FN scales"
                )
        codes = self.store.read_flat(
            self.packed, begin * (self.k // 2), end * (self.k // 2)
        )
        return codes.reshape(end - begin, self.k // 2), scales

    def _divisor(self, name: str) -> bytes:
        raw = _scale_word(self.store, name)
        return _reciprocal_f32_word(raw) if self.multiply else raw

    def _encoded(self, begin: int, end: int) -> EncodedRows:
        codes, scales = self.words(begin, end)
        return EncodedRows("nvfp4", codes, scales, self._divisor(self.weight))

    def _values(self, begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // self.k, -(-end // self.k)
        codes, scales = self.words(first, last)
        indices = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(
            last - first, self.k
        )
        e2m1 = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            dtype=torch.float32,
        )
        values = e2m1[indices.long()] * scales.view(
            torch.float8_e4m3fn
        ).float().repeat_interleave(16, 1)
        (factor,) = struct.unpack("<f", _scale_word(self.store, self.weight))
        values = values * factor if self.multiply else values / factor
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"{self.prefix}: decoded NVFP4 values overflow FP32")
        return values.reshape(-1)[begin - first * self.k : end - first * self.k]

    def source(self) -> LogicalSource:
        return LogicalSource(
            (self.n, self.k),
            f"{self.store.path}:{self.prefix} (nvfp4)",
            self._values,
            self._encoded,
            lambda: self._divisor(self.weight),
            lambda: self._divisor(self.activation),
        )
