"""Convert a paged Qwen4 PLE table into a v4 table for a matching NInfer-all model."""

import argparse
import hashlib
import math
import struct
from fractions import Fraction

import numpy as np

from .reader import Artifact
from .schema import ArtifactError, TensorSpec, binding_parts, plan_objects
from .v4 import Extent, Storage
from .writer import ArtifactWriter

# NF4 codebook words and page geometry from Neroued/ninfer 06013e643f, src/core/nf4.h.
_WORDS = (
    0xBF800000,
    0xBF3239B1,
    0xBF066B30,
    0xBECA32A0,
    0xBE91A24D,
    0xBE3D353F,
    0xBDBA7871,
    0,
    0x3DA2FAFF,
    0x3E24CAE3,
    0x3E7C04DD,
    0x3EAD033A,
    0x3EE1A4B8,
    0x3F1007AB,
    0x3F3913B3,
    0x3F800000,
)


def _bf16(value):
    """Round a nonnegative rational once, including subnormal and tie cases."""
    if not value:
        return 0
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    exponent = max(-126, exponent)
    word = ((exponent + 126) << 7) + round(value * Fraction(2) ** (7 - exponent))
    if word >= 0x7F80:
        raise ArtifactError("NF4 divisor overflows BF16")
    return word


def _lut(divisor):
    if not math.isfinite(divisor) or divisor <= 0:
        raise ArtifactError("invalid NF4 divisor")
    table = np.empty((127, 16), dtype="<u2")
    for code, bits in enumerate(_WORDS):
        (value,) = struct.unpack("<f", struct.pack("<I", bits))
        factor = Fraction(abs(value)) / Fraction(divisor)
        for s in range(127):
            e, m = divmod(s, 8)
            scale = (m + (8 if e else 0)) * Fraction(2) ** (max(1, e) - 10)
            table[s, code] = ((bits >> 16) & 0x8000) | _bf16(factor * scale)
    return table


def _rows(source, obj, width, compact):
    n = obj.shape[0]
    if (obj.format, obj.layout) == ("bf16", "contiguous_le_v1"):
        yield from source.iter_object(obj.id)
        return
    nf4 = (obj.format, obj.layout) == ("nf4_g16_e4m3fn", "row_paged_g16_4k_v1")
    if not nf4 and (obj.format, obj.layout) != ("q8_g32_fp16", "row_paged_g32_4k_v1"):
        raise ArtifactError("unsupported PLE format or layout")
    size = width * 9 // 16 if nf4 else width * 34 // 32
    per = 4096 // size
    pages = (n + per - 1) // per
    if obj.offset % 4096 or obj.bytes != pages * 4096 + (4 if nf4 else 0):
        raise ArtifactError("invalid paged table extent")
    if nf4 and not compact:
        (divisor,) = struct.unpack(
            "<f", source.read_range(obj.offset + pages * 4096, 4)
        )
        # Decode a byte at a time. Each packed pair indexes a little-endian
        # pair of BF16 words at (scale, packed byte).
        words = _lut(divisor).astype(np.uint32)
        codes = np.arange(256)
        lookup = (words[:, codes & 15] | (words[:, codes >> 4] << 16)).astype("<u4")
    for first in range(0, pages, 256):
        count = min(pages - first, 256)
        raw = source.read_range(obj.offset + first * 4096, count * 4096)
        rows = np.frombuffer(raw, np.uint8).reshape(count, 4096)[:, : per * size]
        rows = rows.reshape(-1, size)[: n - first * per]
        if nf4:
            scales = rows[:, width // 2 :]
            if np.any(scales >= 127):
                raise ArtifactError("invalid NF4 scale")
            if compact:
                yield rows.tobytes()
                continue
            packed = rows[:, : width // 2].reshape(-1, width // 16, 8)
            out = lookup[scales[:, :, None], packed]
        else:
            # One GGUF Q8_0 block stores its little-endian FP16 scale before 32 codes.
            out = np.empty((len(rows), width // 32, 34), dtype=np.uint8)
            out[:, :, :2] = rows[:, width:].reshape(-1, width // 32, 2)
            out[:, :, 2:] = rows[:, :width].reshape(-1, width // 32, 32)
        yield out.tobytes()


def convert(source, model, output, *, expand_nf4=False):
    with Artifact(source) as a, Artifact(model) as target:
        config = dict(target.directory.components["ngram"]["config"])
        text = a.directory.components["text"]
        controls = a.read_object(text["resources"]["ple_hash_controls"])
        expected = b"".join(
            struct.pack("<Q", n)
            for field in ("multipliers", "head_vocab", "head_offset")
            for n in config[field]
        )
        if controls != expected:
            raise ArtifactError("PLE hash controls differ from target")
        names = [name for name in a.directory.bindings if name.endswith("/ple/table")]
        if len(names) != 1:
            raise ArtifactError("expected exactly one PLE layer")
        parts = binding_parts(a.directory.bindings[names[0]], a.by_id)
        rows, width = config["rows"], config["row_width"]
        if width not in range(32, 257, 32):
            raise ArtifactError("unsupported row width")
        shards = []
        for oid, start, end in parts:
            obj = a.by_id[oid]
            if (
                len(obj.shape) != 2
                or obj.shape[1] != width
                or start
                or end != math.prod(obj.shape)
            ):
                raise ArtifactError("expected whole PLE shards")
            shards.append(obj)
        if (
            sum(o.shape[0] for o in shards) != rows
            or len({o.format for o in shards}) != 1
        ):
            raise ArtifactError("mismatched PLE row count or mixed precision")
        q8 = shards[0].format == "q8_g32_fp16"
        fmt, layout, rb = (
            ("gguf_q8_0", "gguf_blocks_v1", width * 34 // 32)
            if q8
            else ("bf16", "contiguous_le_v1", width * 2)
        )

        compact = not expand_nf4 and shards[0].format == "nf4_g16_e4m3fn"
        tables = b""
        if compact:
            if len({s.shape[0] for s in shards}) != 1:
                raise ArtifactError("compact NF4 requires equal row counts per shard")
            fmt, rb = "nf4_g16_e4m3fn", width * 9 // 16
            tables = b"".join(
                _lut(
                    struct.unpack("<f", a.read_range(s.offset + s.bytes - 4, 4))[0]
                ).tobytes()
                for s in shards
            )

        digest = hashlib.sha256()

        def chunks():
            for obj in shards:
                for data in _rows(a, obj, width, compact):
                    digest.update(data)
                    yield data

        # V4 finalizes the directory after streaming the objects. Reserve the
        # fixed-width digest here so even expanded NF4 needs only one pass.
        config.update(format=fmt, table_sha256="0" * 64)
        bindings = {"ngram/table": {"object": "table"}}
        extents = [Extent(0, 0, rows * rb, 4096 // rb * rb, 4096)]
        if compact:
            # The table binding carries packed 16-bit words. Its companion
            # contains exact BF16 results for each shard, scale and code.
            specs = [
                TensorSpec("table", (rows, rb // 2), "uint16", layout),
                TensorSpec("lut", (len(shards), 127, 16), "bf16", layout),
            ]
            bindings["ngram/nf4_lut"] = {"object": "lut"}
            end = plan_objects(specs)[1].offset + len(tables)
            extents.append(Extent(rows * rb, extents[0].stored, end - rows * rb))
        else:
            specs = [TensorSpec("table", (rows, width), fmt, layout)]
        with ArtifactWriter(
            output,
            specs,
            components={"ngram": {"config": config}},
            bindings=bindings,
            version=4,
            storage=Storage(extents),
        ) as writer:
            writer.write_object("table", chunks())
            if compact:
                writer.write_object("lut", tables)
                digest.update(tables)
            writer.directory.components["ngram"]["config"]["table_sha256"] = (
                digest.hexdigest()
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--model", required=True)
    parser.add_argument("output")
    parser.add_argument(
        "--expand-nf4", action="store_true", help="store the decoded BF16 rows"
    )
    args = parser.parse_args()
    convert(args.source, args.model, args.output, expand_nf4=args.expand_nf4)
