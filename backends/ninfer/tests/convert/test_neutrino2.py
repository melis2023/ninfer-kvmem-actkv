"""Fermion Research's server file and its code rows (tools/convert/sources/fermion.py).

The file is written here entry by entry with the vendor's layout at small sizes; every value it holds
is decoded a second time by loops over single bits that follow the format's definition."""

from __future__ import annotations

from hashlib import sha256
import json
import math
import struct
import zlib

import numpy as np
import pytest
import torch

from tools.artifact.codecs import code_rows
from tools.artifact.formats import CODE_ROW_FORMATS, NF_CENTROIDS
from tools.convert.sources import fermion
from tools.convert.sources.fermion import FermionSource, rotation

K = 1152  # two trellises, nine groups of 128


def _bits(data: np.ndarray, first_high: bool) -> list[int]:
    order = range(7, -1, -1) if first_high else range(8)
    return [(int(byte) >> bit) & 1 for byte in data for bit in order]


def _nf_row(codes, scales, bits, group):
    stream, out = _bits(codes, False), []
    for j in range(len(stream) // bits):
        code = sum(stream[j * bits + b] << b for b in range(bits))
        half = 1 << (bits - 1)
        size = NF_CENTROIDS[bits][code - half if code >= half else half - 1 - code]
        out.append(np.float32(size if code >= half else -size) * np.float32(scales[j // group]))
    return out


def _tcq_row(codes, scale, rate, table):
    out = []
    for tile in np.split(codes, len(codes) // (18 * rate)):
        stream = _bits(tile, True)
        for step in range(144):
            x = 0
            for back in range(15, -1, -1):  # the 16 bits that end with the step's last one
                x = 2 * x + stream[((step + 1) * rate - 1 - back) % len(stream)]
            x ^= x >> 8
            x = x * 34997 & 0xFFFF
            x ^= x >> 7
            x = x * 56109 & 0xFFFF
            x ^= x >> 9
            for j in range(4):
                value = int(table[x & 1023][(j + (x >> 14)) & 3])
                out.append(np.float32((-value if (x >> (10 + j)) & 1 else value) / 36) * scale)
    return out


class _File:
    def __init__(self):
        self.entries, self.data = [], []

    def add(self, scope, name, kind, meta, *value, data=b""):
        self.entries.append([[scope, name, kind, meta, *value], len(data), sha256(data).hexdigest()])
        self.data.append(data)

    def array(self, scope, name, values):
        self.add(scope, name, "array", values.dtype.str, list(values.shape), data=values.tobytes())

    def constants(self, scope, **values):
        for name, value in values.items():
            self.add(scope, name, "const", "x", value)

    def write(self, path):
        size = sum(len(data) for data in self.data)
        header = {"format": "fermion_v51_wire_v1", "entries": self.entries, "header_bytes": 4096,
                  "total_bytes": 4096 + size}
        packed = zlib.compress(json.dumps(header).encode())
        head = b"FERMV510" + struct.pack("<I", len(packed)) + bytes(32) + packed
        assert len(head) <= 4096
        path.write_bytes(head.ljust(4096, b"\0") + b"".join(self.data))
        return path


def _table(rng):
    return rng.integers(-90, 91, (1024, 4), dtype=np.int8)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.mark.parametrize("name", CODE_ROW_FORMATS)
def test_decoders_follow_the_formats_bit_by_bit(rng, name):
    spec, table = CODE_ROW_FORMATS[name], _table(rng)
    codes = rng.integers(0, 256, (2, spec.row_bytes(K)), dtype=np.uint8)
    scales = rng.uniform(0.01, 1.0, (2, spec.scales(K))).astype("<f2")
    if spec.group_size is None:
        got = code_rows.decode_tcq(torch.from_numpy(codes), torch.from_numpy(scales), name,
                                   torch.from_numpy(table))
        expected = [_tcq_row(codes[i], np.float32(scales[i, 0]), spec.rate, table) for i in range(2)]
    else:
        got = code_rows.decode_nf(torch.from_numpy(codes), torch.from_numpy(scales), name)
        expected = [_nf_row(codes[i], scales[i], spec.rate // 4, spec.group_size) for i in range(2)]
    assert got.shape == (2, K)
    np.testing.assert_allclose(got.numpy(), np.array(expected), rtol=3e-7, atol=0)


@pytest.mark.parametrize("k,blocks", [(1152, 9), (2304, 9), (3072, 3)])
def test_a_rotation_is_orthogonal_and_undone_by_its_transpose(k, blocks):
    turn = rotation(3, "attn_in", k)
    assert turn.mix.shape == (blocks, blocks) and set(turn.signs.tolist()) == {-1.0, 1.0}
    x = torch.randn(2, k, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    turned = turn.rotate(x)
    assert torch.allclose(turn.plain(turned), x, atol=1e-5)
    # The matrix by its definition: signs, Hadamard signs by the parity of common bits, block mix.
    size, row = k // blocks, 5 * (k // blocks) // 4 + 3
    i, b = divmod(row, size)
    naive = sum(float(turn.mix[i, j // size]) * (-1) ** ((j % size) & b).bit_count()
                / math.sqrt(size) * float(turn.signs[j]) * float(x[0, j]) for j in range(k))
    assert abs(naive - float(turned[0, row])) < 1e-6
    # Its tables depend on the layer and the input's name.
    assert not torch.equal(turn.signs, rotation(4, "attn_in", k).signs)
    assert not torch.equal(turn.mix, rotation(3, "gu", k).mix)


def test_a_server_file_gives_its_rows_as_stored(tmp_path, rng):
    out, table, k = _File(), _table(rng), K
    out.array("lut", "exp_lut_i8", table)
    # A matrix of 3-bit codes with a low-rank term.
    q = rng.integers(0, 256, (4 * k * 3 // 8,), dtype=np.uint8)
    sc = rng.uniform(0.01, 1.0, (4, 9)).astype("<f2")
    out.constants("L6.m", kind="v51_nf", quant_kind="nf", rot_mode="r51", shape=[4, k], bits=3,
                  gsize=128)
    out.array("L6.m", "q", q)
    out.array("L6.m", "sc", sc)
    left, right = (rng.normal(size=s).astype("<f2") for s in ((4, 8), (8, k)))
    out.array("L6.m", "eora_A", left)
    out.array("L6.m", "eora_B", right)
    # A bank of three experts of two rows: 1.25, 2 and again 1.25 bits a weight.
    out.constants("L02", **{"gu::kind": "v51_hyb_l16_tb", "gu::cb_kind": "hyb_l16_tb",
                            "gu::rot_mode": "r51", "gu::shape": [3, 2, k]})
    alpha = rng.uniform(0.01, 1.0, (3, 2)).astype("<f2")
    out.array("L02", "gu::alpha", alpha)
    out.array("L02", "gu::rates", np.array([5, 8, 5], dtype=np.int8))
    five = rng.integers(0, 256, (4 * 2, 90), dtype=np.uint8)
    eight = rng.integers(0, 256, (2 * 2, 144), dtype=np.uint8)
    out.array("L02", "gu::p_r5", five)
    out.array("L02", "gu::p_r8", eight)
    # A token table of seven coded rows and one BF16 row: kinds nf4, nf3, tcq, tcq, nf4, nf3, nf3, -.
    kinds = [0, 1, 2, 2, 0, 1, 1, 0]
    packed = bytes(sum(kinds[4 * i + j] << (2 * j) for j in range(4)) for i in range(2))
    sizes = {"nf4": (2, k // 2, 9), "nf3": (3, k * 3 // 8, 9), "tcq": (2, 2 * 126, 1)}
    parts = {name: (rng.integers(0, 256, (n, row), dtype=np.uint8),
                    rng.uniform(0.01, 1.0, (n, groups)).astype("<f2"))
             for name, (n, row, groups) in sizes.items()}
    plain = torch.randn(1, k, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    meta = {"NV": 9, "C": k, "q4_g": 128, "q3_g": 128, "cb_kind": "hyb_l16_tb", "quant_kind": "nf",
            "rot_mode": "r51", "vb_start": 8, "n_q4": 3, "n_q3": 3, "n_tail": 2, "tail_r": 7}
    # The last coded row (kind 0) is an nf4 row as well.
    codes, scales = parts["nf4"]
    parts["nf4"] = (np.concatenate((codes, codes[:1])), np.concatenate((scales, scales[1:])))
    data = packed + b"".join(c.tobytes() + s.tobytes() for c, s in parts.values()) + plain.view(
        torch.uint8).numpy().tobytes()
    out.add("embed", "vocab_v51", "vocab", meta, data=data)
    # Smaller tensors: BF16 words and 8-bit codes with a scale per 64.
    out.add("side", "norm", "side_v51", {"shape": [k], "mode": "native", "dtype": "torch.bfloat16"},
            data=plain.view(torch.uint8).numpy().tobytes())
    small, steps = rng.integers(0, 256, 128, dtype=np.uint8), np.array([0.5, 0.25], dtype="<f2")
    out.add("side", "router", "side_v51", {"shape": [2, 64], "mode": "q8_g64", "bits": 8, "gsize": 64,
                                           "q_len": 128}, data=small.tobytes() + steps.tobytes())
    path = out.write(tmp_path / "server.weights")

    with FermionSource(path) as source:
        source.verify()
        matrix = source.matrix("L6.m", (4, k)).read_encoded(1, 3)
        assert matrix.format == "nf3_g128_fp16"
        assert matrix.codes.numpy().tobytes() == q.reshape(4, -1)[1:3].tobytes()
        assert matrix.scales.numpy().tobytes() == sc[1:3].tobytes()
        factors = source.low_rank("L6.m", (4, k))
        assert torch.equal(factors[0].values(0, 32), torch.from_numpy(left).float().reshape(-1))
        assert torch.equal(factors[1].values(0, 8 * k), torch.from_numpy(right).float().reshape(-1))
        assert source.low_rank("L7.m", (4, k)) is None

        bank = source.bank(2, "gu", 3, 2, k)
        assert [(part.format, part.experts) for part in bank] == [
            ("tcq1_25_row_fp16", (0, 2)), ("tcq2_row_fp16", (1,))]
        rows = bank[0].source.read_encoded(2, 4)  # expert 2
        assert rows.codes.numpy().tobytes() == five[4:].tobytes()
        assert rows.scales.numpy().tobytes() == alpha[2].tobytes()

        vocabulary = source.vocabulary("embed", 9, k, torch.from_numpy(table))
        assert [(part.name, part.format, part.tokens.tolist()) for part in vocabulary] == [
            ("nf4", "nf4_g128_fp16", [0, 4, 7]), ("nf3", "nf3_g128_fp16", [1, 5, 6]),
            ("tcq", "tcq1_75_row_fp16", [2, 3]), ("bf16", "bf16", [8])]
        for part in vocabulary[:3]:
            stored = part.source.read_encoded(0, len(part.tokens))
            assert stored.codes.numpy().tobytes() == parts[part.name][0].tobytes()
            assert stored.scales.numpy().tobytes() == parts[part.name][1].tobytes()
        assert torch.equal(vocabulary[3].source.values(0, k), plain.float()[0])

        assert torch.equal(source.side("norm", (k,)).values(0, k), plain.float()[0])
        router = source.side("router", (2, 64)).values(0, 128)
        assert router[67] == (float(small[67]) - 127) * 0.25
        assert source.unread() == []
        # Rows in a rotated basis have no plain values to requantize.
        with pytest.raises(ValueError, match="rotated basis"):
            source.matrix("L6.m", (4, k)).values(0, 1)
        with pytest.raises(ValueError, match="no array entry"):
            source.array("L6.m", "absent", "<f2", (1,))

    damaged = bytearray(path.read_bytes())
    damaged[-1] ^= 1
    path.write_bytes(damaged)
    with FermionSource(path) as source, pytest.raises(ValueError, match="router is damaged"):
        source.verify()
    path.write_bytes(damaged[:-1])
    with pytest.raises(ValueError, match="entries end at"):
        FermionSource(path)


def test_a_row_that_could_overflow_the_sums_is_refused(tmp_path, rng):
    out, k = _File(), K
    out.array("lut", "exp_lut_i8", np.full((1024, 4), 127, dtype=np.int8))
    out.constants("L00", **{"dn::kind": "v51_hyb_l16_tb", "dn::cb_kind": "hyb_l16_tb",
                            "dn::rot_mode": "r51", "dn::shape": [1, 1, k]})
    out.array("L00", "dn::alpha", np.ones((1, 1), dtype="<f2"))
    out.array("L00", "dn::rates", np.array([4], dtype=np.int8))
    out.array("L00", "dn::p_r4", rng.integers(0, 256, (2, 72), dtype=np.uint8))
    with FermionSource(out.write(tmp_path / "server.weights")) as source:
        with pytest.raises(ValueError, match="codes sum to 146304"):
            source.bank(0, "dn", 1, 1, k)[0].source.read_encoded(0, 1)


def test_the_known_rotation_is_reproduced_and_another_generator_is_refused(monkeypatch):
    fermion.check_rotation()
    monkeypatch.setattr(fermion, "rotation", lambda layer, name, k: rotation(layer + 1, name, k))
    with pytest.raises(ValueError, match="does not reproduce"):
        fermion.check_rotation()
