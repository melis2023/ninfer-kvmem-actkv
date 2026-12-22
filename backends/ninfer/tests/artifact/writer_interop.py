"""Exercise the production Python writer through the C++ reader and materializer."""

from pathlib import Path
import subprocess
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.schema import ResourceSpec, TensorSpec, plan_objects
from tools.artifact.v4 import Extent, Storage
from tools.artifact.writer import ArtifactWriter


def main() -> int:
    executable = sys.argv[1]
    data = bytes((index * 37 + 11) % 251 for index in range(130 * 130 * 2))
    q2 = bytearray(264)
    q2[:64] = b"\x55" * 64
    for row in range(2):
        q2[row * 32 : row * 32 + 16] = b"\xe4" * 16
        q2[row * 32 + 16] = 0x54  # lane 64 is -1; padding lanes are integer zero
    q2[256:] = struct.pack("<4H", 0x3800, 0xBC00, 0x0001, 0x8000)
    with tempfile.TemporaryDirectory(prefix="ninfer-writer-interop-") as temporary:
        for label, limit, version in (
            ("single", 1_000_000, 3),
            ("sharded", 12288, 3),
            ("binary", 1_000_000, 4),
            ("parts", 12288, 4),
        ):
            path = Path(temporary) / f"{label}.ninfer"
            with ArtifactWriter(
                path,
                [
                    TensorSpec("matrix", (130, 130), "bf16", "contiguous_le_v1"),
                    TensorSpec(
                        "native_q2", (2, 65), "q2_g64_fp16", "row_split_k128_v1"
                    ),
                ],
                components={"text": {"config": {}}},
                bindings={
                    "whole": {"object": "matrix"},
                    "native_q2": {"object": "native_q2"},
                    "reordered_rows": {
                        "parts": [
                            {"object": "matrix", "range": [16770, 16900]},
                            {"object": "matrix", "range": [130, 260]},
                        ]
                    },
                },
                max_file_bytes=limit,
                version=version,
            ) as writer:
                writer.write_object("matrix", data)
                writer.write_object("native_q2", q2)
            result = subprocess.run([executable, "--writer-fixture", str(path)])
            if result.returncode:
                return result.returncode
        for version in (3, 4):
            path = Path(temporary) / f"base{version}"
            layer = Path(temporary) / f"overlay{7 - version}"
            specs = [
                TensorSpec("matrix", (130, 130), "bf16", "contiguous_le_v1"),
                ResourceSpec("hot", 8),
            ]
            last = plan_objects(specs)[-1]
            pages = Extent(0, 0, len(data), 3900, 4096)
            tail = Extent(len(data), pages.stored, last.offset + last.bytes - len(data))
            with ArtifactWriter(
                path,
                specs,
                components={
                    "text": {"config": {}, "resources": {"hot_profile": "hot"}}
                },
                bindings={"text/w": {"object": "matrix"}},
                uses=[
                    {
                        "parameter": "text/w",
                        "input": "a",
                        "activation_policy": "AllowA8",
                    }
                ],
                version=version,
                max_file_bytes=12288,
                profile=[[3, 8]] if version == 4 else None,
                storage=Storage([pages, tail]) if version == 4 else None,
            ) as w:
                w.write_object("matrix", data)
                w.write_object("hot", b"NFNGHOT1")
            with ArtifactWriter(
                layer,
                [TensorSpec("matrix", (2,), "bf16", "contiguous_le_v1")],
                components={"loop": {"config": {}, "target": "text"}},
                bindings={"loop/w": {"object": "matrix"}},
                metadata={"overlay": True},
                version=7 - version,
            ) as w:
                w.write_object("matrix", b"loop")
            result = subprocess.run(
                [executable, "--overlay-fixture", str(path), str(layer)]
            )
            if result.returncode:
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
