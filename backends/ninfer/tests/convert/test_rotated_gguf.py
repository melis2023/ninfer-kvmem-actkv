"""Matrices stored over Hadamard-rotated inputs: the signs' three places, against naive products."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tools.convert import gguf_blocks, rotated_gguf
from tools.convert.sources.gguf import (TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_TQ1_0, TYPE_TQ2_0, GGUFFile,
                                        encode_pq2_0, encode_ptq1_0, write_gguf)

TYPE_Q8_0 = 8
ROWS, COLUMNS = 6, 4096


def _hadamard(size: int) -> np.ndarray:
    i = np.arange(size)
    ones = np.bitwise_count(i[:, None] & i[None, :]).astype(np.int64)
    return np.where(ones % 2 == 0, 1.0, -1.0) / np.sqrt(size)


def _rotate(x: np.ndarray, signs: np.ndarray, block: int = 1024) -> np.ndarray:
    """What the Engine does to an activation: H diag(signs) x in every block of `block` values."""

    return ((x * signs).reshape(-1, block) @ _hadamard(block)).reshape(-1)


def _tq1_0(values: np.ndarray, scales: np.ndarray) -> bytes:
    """ggml's quantize_row_tq1_0 blocks of `[blocks, 256]` ternary values."""

    out = []
    for digits, scale in zip(values + 1, scales):
        at, block = 0, []
        for width, count in ((32, 5), (16, 5), (4, 4)):
            stage = digits[at:at + width * count].reshape(count, width)
            weights = 3 ** np.arange(4, 4 - count, -1)
            block += (((stage * weights[:, None]).sum(axis=0) * 256 + 242) // 243).tolist()
            at += width * count
        out.append(bytes(block) + scale.astype("<f2").tobytes())
    return b"".join(out)


def _tq2_0(values: np.ndarray, scales: np.ndarray) -> bytes:
    out = []
    for codes, scale in zip((values + 1).reshape(-1, 2, 4, 32), scales):
        packed = codes[:, 0] | codes[:, 1] << 2 | codes[:, 2] << 4 | codes[:, 3] << 6
        out.append(packed.astype(np.uint8).tobytes() + scale.astype("<f2").tobytes())
    return b"".join(out)


def _ptq1_0(values: np.ndarray, scales: np.ndarray) -> bytes:
    pairs = np.repeat(scales, 2).reshape(ROWS, -1)
    return encode_ptq1_0(values.reshape(ROWS, -1, 128), pairs).tobytes()


def _pq2_0(values: np.ndarray, scales: np.ndarray) -> bytes:
    pairs = np.repeat(scales, 2).reshape(ROWS, -1)
    return encode_pq2_0(values.reshape(ROWS, -1, 128), pairs).tobytes()


ENCODERS = {TYPE_TQ1_0: _tq1_0, TYPE_TQ2_0: _tq2_0, TYPE_PTQ1_0: _ptq1_0, TYPE_PQ2_0: _pq2_0}


def _kv(mode: str, signs: np.ndarray, names=("w",), block: int = 1024) -> dict:
    kv = {"general.architecture": "qwen35", **rotated_gguf.HEADER,
          "prism.hadamard.version": 1, "prism.hadamard.block_size": block,
          "prism.hadamard.sign_mode": mode, "prism.hadamard.weight_names": list(names)}
    if mode != "identity":
        # A second width, which no matrix of the file has, stands first.
        kv |= {"prism.hadamard.sign_widths": [1024, COLUMNS],
               "prism.hadamard.sign_values": [1] * 1024 + signs.tolist()}
    return kv


@pytest.mark.parametrize("type_id", sorted(ENCODERS))
@pytest.mark.parametrize("mode", rotated_gguf.SIGN_MODES)
@pytest.mark.parametrize("block", rotated_gguf.HADAMARD_BLOCKS)
def test_the_engine_s_product_is_the_file_s(tmp_path, block, mode, type_id):
    rng = np.random.default_rng(type_id)
    values = rng.integers(-1, 2, size=(ROWS * COLUMNS // 256, 256))
    scales = rng.uniform(0.005, 0.02, size=len(values)).astype(np.float16)
    signs = rng.choice([-1, 1], size=COLUMNS)
    path = tmp_path / "w.gguf"
    write_gguf(path, _kv(mode, signs, block=block),
               [("w", (ROWS, COLUMNS), type_id, ENCODERS[type_id](values, scales))])
    stored = (values * scales.astype(np.float64)[:, None]).reshape(ROWS, COLUMNS)
    x = rng.normal(size=COLUMNS)
    ones = np.ones(COLUMNS)
    activation = {"identity": lambda: _rotate(x, ones, block),
                  "explicit": lambda: _rotate(x, signs, block),
                  "explicit-post": lambda: _rotate(x, ones, block) * signs}[mode]()
    order = np.array([4, 0, 5, 2, 2])
    with GGUFFile(path) as gguf:
        rotation = rotated_gguf.read_rotation(gguf)
        assert rotation.block == block
        source = gguf_blocks.text_reader(rotation)(gguf, "w", (len(order), COLUMNS),
                                                   lambda b, e: order[b:e])
        encoded = source.read_encoded(0, len(order))
        rows = source.rows(0, len(order)).double().numpy()
        assert encoded.format == "gguf_ptq1_0" and encoded.input_columns is None
        assert encoded.codes.shape == (len(order), COLUMNS // 128 * 28)
        assert torch.equal(source.read_encoded(1, 3).codes, encoded.codes[1:3])
        if type_id == TYPE_PTQ1_0 and mode != "explicit-post":
            raw = gguf.read_blocks("w", 0, ROWS)
            assert np.array_equal(encoded.codes.numpy(), raw[order]), "the stored bytes"
    engine = rows @ _rotate(x, rotation.signs[COLUMNS].numpy().astype(np.float64), block)
    assert np.allclose(engine, stored[order] @ activation, rtol=0, atol=1e-12)
    # Only signs change: every magnitude is the file's.
    assert np.array_equal(np.abs(rows), np.abs(stored[order]))


@pytest.mark.parametrize(("change", "message"), [
    ({"prism.hadamard.version": 3}, "version"),
    ({"prism.hadamard.block_size": 256}, "block_size"),
    ({"prism.hadamard.inverse_weight_names": ["w"]}, "only token_embd.weight"),
    ({"prism.hadamard.tied_output": True}, "tied_output"),
    ({"prism.hadamard.sign_mode": "other"}, "sign_mode"),
    ({"prism.hadamard.weight_names": []}, "empty"),
    ({"prism.hadamard.weight_names": ["absent"]}, "absent"),
    ({"prism.hadamard.sign_widths": [1024]}, "sign_values"),
    ({"prism.hadamard.sign_values": [2] * (1024 + COLUMNS)}, "sign_values"),
])
def test_other_rotations_are_refused(tmp_path, change, message):
    path = tmp_path / "w.gguf"
    blocks = _ptq1_0(np.zeros((ROWS * COLUMNS // 256, 256), dtype=np.int64),
                     np.ones(ROWS * COLUMNS // 256, dtype=np.float16))
    write_gguf(path, _kv("explicit", np.ones(COLUMNS, dtype=np.int64)),
               [("w", (ROWS, COLUMNS), TYPE_PTQ1_0, blocks)])
    with GGUFFile(path) as gguf:
        rotated_gguf.read_rotation(gguf)
        gguf.kv.update(change)
        with pytest.raises(ValueError, match=message):
            rotated_gguf.read_rotation(gguf)


def test_signs_behind_the_transform_need_ternary_values(tmp_path):
    path = tmp_path / "w.gguf"
    write_gguf(path, _kv("explicit-post", np.ones(COLUMNS, dtype=np.int64)),
               [("w", (1, COLUMNS), TYPE_Q8_0, bytes(COLUMNS // 32 * 34))])
    with GGUFFile(path) as gguf:
        with pytest.raises(ValueError, match="ternary matrices only"):
            rotated_gguf.read_rotation(gguf)


@pytest.mark.parametrize("type_id", [TYPE_PTQ1_0, TYPE_PQ2_0])
def test_a_tied_rotated_table_is_the_embedding_and_the_head(tmp_path, type_id):
    # Ternary Bonsai 2 4B and 2B: the table stores H diag(s) e for each embedding e. The Engine
    # restores a gathered row as diag(s) H z and multiplies the head's rows by H diag(s) x.
    rng = np.random.default_rng(5)
    values = rng.integers(-1, 2, size=(ROWS * COLUMNS // 256, 256))
    scales = rng.uniform(0.005, 0.02, size=len(values)).astype(np.float16)
    signs = rng.choice([-1, 1], size=COLUMNS)
    data = ENCODERS[type_id](values, scales)
    path = tmp_path / "w.gguf"
    table = "token_embd.weight"
    write_gguf(path, _kv("explicit", signs, block=512)
               | {"prism.hadamard.version": 2, "prism.hadamard.tied_output": True,
                  "prism.hadamard.inverse_weight_names": [table]},
               [("w", (ROWS, COLUMNS), type_id, data), (table, (ROWS, COLUMNS), type_id, data)])
    with GGUFFile(path) as gguf:
        rotation = rotated_gguf.read_rotation(gguf)
        assert rotation.tied and rotation.table and rotation.covers(table)
        source = gguf_blocks.text_reader(rotation)(gguf, table, (ROWS, COLUMNS), gguf_blocks.rows(),
                                                   stored_rows=ROWS)
        assert source.read_encoded(0, 1).format == "gguf_ptq1_0"
        stored = source.rows(0, ROWS).double().numpy()
        gguf.kv["prism.hadamard.sign_mode"] = "explicit-post"
        with pytest.raises(ValueError, match="signs before"):
            rotated_gguf.read_rotation(gguf)
    assert np.array_equal(stored, (values * scales.astype(np.float64)[:, None]).reshape(ROWS, -1))
    ones = np.ones(COLUMNS)
    embeddings = np.stack([_rotate(row, ones, 512) * signs for row in stored])
    x = rng.normal(size=COLUMNS)
    assert np.allclose(stored @ _rotate(x, signs, 512), embeddings @ x, rtol=0, atol=1e-12)
