"""Lossless package operations on the same weights across storage layouts."""

import hashlib
import struct
import zlib

import pytest

from tools.artifact import v4
from tools.artifact.pack import repack, verify
from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, TensorSpec
from tools.artifact.writer import ArtifactWriter

from .test_container import _small


def test_round_trip(tmp_path):
    a, b, c = [tmp_path / name for name in ("v3", "v4", "restored")]
    expected = _small(a)
    repack(a, b)
    repack(b, c, version=3)
    with Artifact(a) as old, Artifact(b) as package, Artifact(c) as restored:
        assert [old.version, package.version, restored.version] == [3, 4, 3]
        assert package.directory.to_json() == restored.directory.to_json() == expected
        assert not package.storage.extents
        verify(package)
        for obj in old.objects:
            assert (
                old.read_object(obj.id)
                == package.read_object(obj.id)
                == restored.read_object(obj.id)
            )
    data = bytearray(b.read_bytes())
    data[-1] ^= 1
    b.write_bytes(data)
    with Artifact(b) as corrupt, pytest.raises(ArtifactError, match="SHA-256"):
        verify(corrupt)
    with pytest.raises(ArtifactError, match="SHA-256"):
        repack(b, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
    data[60] ^= 1
    b.write_bytes(data)
    with pytest.raises(ArtifactError, match="checksum"):
        Artifact(b)


def test_replace_resource(tmp_path):
    a, b, c = [tmp_path / name for name in ("v3", "v4", "new")]
    expected = _small(a)
    repack(a, b)
    template = "{{- 'новый' -}}\n".encode()
    repack(b, c, resources={"chat_template.jinja": template})
    with Artifact(b) as old, Artifact(c) as new:
        verify(new)
        assert new.read_object("template") == template
        for obj in old.objects:
            if obj.id != "template":
                assert new.read_object(obj.id) == old.read_object(obj.id)
        directory = new.directory.to_json()
        assert directory["components"] == expected["components"]
        assert directory["bindings"] == expected["bindings"]
        assert directory["uses"] == expected["uses"]
    for name, match in (
        ("text/tokenizer.json", "no resource"),
        ("vision/chat_template.jinja", "no resource"),
    ):
        with pytest.raises(ArtifactError, match=match):
            repack(b, tmp_path / "bad", resources={name: b"x"})
        assert not (tmp_path / "bad").exists()


def test_paged_and_grouped(tmp_path):
    specs = [
        TensorSpec(k, (32, 256), "gguf_q4_0", "gguf_blocks_v1")
        for k in ("gate", "up", "down")
    ]
    specs.append(TensorSpec("rows", (513, 45), "bf16", "contiguous_le_v1"))
    bindings = {"ngram/table": {"object": "rows"}}
    for i in range(2):
        for k in ("gate", "up", "down"):
            bindings[f"text/layers/0/moe/experts/{i}/{k}"] = {
                "parts": [{"object": k, "range": [4096 * i, 4096 * (i + 1)]}]
            }
    src, dst = tmp_path / "old", tmp_path / "grouped"
    with ArtifactWriter(
        src, specs, components={"text": {"config": {}}}, bindings=bindings
    ) as w:
        for i, o in enumerate(w.objects):
            w.write_object(o.id, bytes((i + j // 129) % 256 for j in range(o.bytes)))
    profile = {"version": 1, "artifact_id": w.artifact_id.hex(), "counts": [[20, 6]]}
    repack(
        src,
        dst,
        pages=True,
        group=True,
        profile=profile,
        max_file_bytes=16384,
        order={"text/layers/0/moe": [1, 0]},
    )
    with Artifact(src) as old, Artifact(dst) as new:
        assert old.version == 4 and not old.storage.extents
        verify(old)
        verify(new)
        assert new.profile == [[20, 6]]
        assert new.storage.extents[1].physical == 0
        assert new.storage.extents[-1].block == 4050
        for o in old.objects:
            assert old.read_object(o.id) == new.read_object(o.id)
        assert new.read_range(13824 + 4049, 203) == old.read_range(13824 + 4049, 203)
    with pytest.raises(ArtifactError, match="profile"):
        repack(dst, tmp_path / "lossy", version=3)
    part = tmp_path / "grouped.part-0001"
    part.write_bytes(part.read_bytes()[:7] + b"\3" + part.read_bytes()[8:])
    with Artifact(dst) as bad, pytest.raises(ArtifactError, match="continuation"):
        verify(bad)


def test_extension_flags(tmp_path):
    a, b = tmp_path / "old", tmp_path / "new"
    _small(a)
    repack(a, b)
    raw = b.read_bytes()
    size = struct.unpack_from("<Q", raw, 8)[0]
    directory = bytearray(raw[32 : 32 + size])
    count = v4.U32.unpack_from(directory)[0]
    for i in range(count):
        off = 16 + i * 24
        tag, flags, start, n = v4.SECTION.unpack_from(directory, off)
        v4.SECTION.pack_into(directory, off, tag, flags, start + 24, n)
    end = 16 + count * 24
    for required in (0, 1):
        extra = v4.SECTION.pack(99, required, size + 24, 0)
        body = directory[16:end] + extra + directory[end:]
        test = v4.HEADER.pack(count + 1, 0, zlib.crc32(body), 0) + body
        if required:
            with pytest.raises(ArtifactError):
                v4.decode(test, "new")
        else:
            assert v4.decode(test, "new")[0].components["text"]


def test_ordering():
    from tools.artifact.order import plan

    layers = {"x": [0, 1, 2, 3]}
    trace = [
        {"layer": "x", "experts": [0, 1, 2], "misses": [1, 2]},
        {"layer": "x", "experts": [0, 2, 3], "misses": [2, 3]},
        {"layer": "x", "experts": [0, 1], "misses": [1]},
        {"layer": "x", "experts": [0, 2], "misses": [2]},
    ]
    assert plan(layers, trace, "popularity")["x"][0] == 0
    assert plan(layers, trace, "affinity")["x"][:2] == [0, 2]
    assert plan(layers, trace, "misses")["x"][:2] == [2, 1]


@pytest.mark.parametrize("width,nf4", [(128, True), (160, False)])
def test_upstream_pages(tmp_path, width, nf4):
    from tools.artifact.framing import HEADER, MAGIC
    from tools.artifact.import_table import convert
    from tools.artifact.schema import encode_directory

    source, model, output = (tmp_path / k for k in ("source", "model", "table"))
    if nf4:
        raw = b"\xf0" * (width // 2) + b"\x38" * (width // 16)
        decoded = struct.pack("<HH", 0xBF00, 0x3F00) * (width // 2)
        fmt, layout = "nf4_g16_e4m3fn", "row_paged_g16_4k_v1"
    else:
        codes = bytes(range(width))
        scales = [struct.pack("<e", i + 1) for i in range(width // 32)]
        raw = codes + b"".join(scales)
        decoded = b"".join(
            s + codes[i * 32 : (i + 1) * 32] for i, s in enumerate(scales)
        )
        fmt, layout = "q8_g32_fp16", "row_paged_g32_4k_v1"
    per = 4096 // len(raw)
    n = per + 1
    data = (raw * per).ljust(4096, b"\xff") + raw.ljust(4096, b"\xff")
    if nf4:
        data += struct.pack("<f", 2)
    controls = struct.pack("<QQQ", 1, n, 0)
    directory = {
        "components": {
            "text": {"config": {}, "resources": {"ple_hash_controls": "ctrl"}}
        },
        "objects": [
            {
                "id": "w",
                "kind": "tensor",
                "offset": 0,
                "bytes": len(data),
                "shape": [n, width],
                "format": fmt,
                "layout": layout,
            },
            {
                "id": "ctrl",
                "kind": "resource",
                "encoding": "raw_bytes_v1",
                "offset": len(data),
                "bytes": len(controls),
            },
        ],
        "files": [{"path": None, "payload_bytes": len(data) + len(controls)}],
        "bindings": {"text/layers/0/ple/table": {"object": "w"}},
        "uses": [],
        "metadata": {},
        "provenance": {},
    }
    meta = encode_directory(directory)
    source.write_bytes(
        (HEADER.pack(MAGIC, len(meta), bytes(16)) + meta).ljust(4096, b"\0")
        + data
        + controls
    )
    config = {
        "rows": n,
        "row_width": width,
        "multipliers": [1],
        "head_vocab": [n],
        "head_offset": [0],
    }
    with ArtifactWriter(
        model,
        [TensorSpec("x", (1,), "bf16", "contiguous_le_v1")],
        components={"ngram": {"config": config}},
        bindings={},
    ) as writer:
        writer.write_object("x", b"xx")
    if nf4:
        compact = tmp_path / "compact"
        convert(source, model, compact)
        with Artifact(compact) as a:
            verify(a)
            assert a.read_object("table") == raw * n
            lut = a.read_object("lut")
            assert (
                a.directory.components["ngram"]["config"]["table_sha256"]
                == hashlib.sha256(raw * n + lut).hexdigest()
            )
            assert struct.unpack_from("<16H", lut, 56 * 32)[::15] == (0xBF00, 0x3F00)
    convert(source, model, output, expand_nf4=True)
    with Artifact(output) as a:
        verify(a)
        assert a.read_object("table") == decoded * n
        assert (
            a.directory.components["ngram"]["config"]["table_sha256"]
            == hashlib.sha256(decoded * n).hexdigest()
        )
    if nf4:
        bad = bytearray(source.read_bytes())
        bad[4096 + width // 2] = 127
        source.write_bytes(bad)
        with pytest.raises(ArtifactError, match="scale"):
            convert(source, model, tmp_path / "bad")


def test_profile_reference(tmp_path):
    from tools.artifact.schema import ResourceSpec

    src = tmp_path / "table"
    components = {"ngram": {"resources": {"hot_profile": "rows"}, "config": {}}}
    with ArtifactWriter(
        src, [ResourceSpec("rows", 8)], components=components, bindings={}, version=4
    ) as w:
        w.write_object("rows", b"NFNGHOT1")
    with Artifact(src) as a:
        assert a.directory.components == components
        assert a.read_object("rows") == b"NFNGHOT1"
        verify(a)


def test_group_fp8_planes(tmp_path):
    names = ("gate", "up", "down")
    specs = [
        TensorSpec(k, (6, 32), "fp8_e4m3fn_row_bf16", "row_scale_v1") for k in names
    ]
    bindings = {
        f"text/layers/0/moe/experts/{i}/{k}": {
            "parts": [{"object": k, "range": [96 * i, 96 * (i + 1)]}]
        }
        for i in range(2)
        for k in names
    }
    src, dst = tmp_path / "source", tmp_path / "package"
    with ArtifactWriter(
        src, specs, components={"text": {"config": {}}}, bindings=bindings
    ) as w:
        for i, obj in enumerate(w.objects):
            w.write_object(obj.id, bytes((i + j) % 256 for j in range(obj.bytes)))
    repack(src, dst, group=True)
    with Artifact(src) as old, Artifact(dst) as new:
        verify(new)
        for k in names:
            assert new.read_object(k) == old.read_object(k)
        wrong = {"version": 1, "artifact_id": old.artifact_id.hex(), "counts": [[1]]}
        with pytest.raises(ArtifactError, match="width"):
            repack(src, tmp_path / "bad", profile=wrong)
