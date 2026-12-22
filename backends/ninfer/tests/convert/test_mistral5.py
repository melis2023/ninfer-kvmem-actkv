"""Exact conversion of Mistral's adjacent-channel MXFP4 blocks, including expert boundaries."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.convert.coded_bf16 import decode
from tools.artifact.formats import BF16_C12_G256
from tools.convert.mistral5 import (configure, draft_head, expert_bank, mxfp8_rows,
                                    mxfp8_source, pack_mxfp4)
from tools.convert.model import Model, Parameter
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source
from tools.convert.sources.safetensors import SafetensorsSource


def test_stored_experts(tmp_path):
    count, rows, cols = 3, 5, 768
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, (count * rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(108, 132, (count * rows, cols // 32), dtype=np.uint8)
    path = tmp_path / "test.safetensors"
    fields = {}
    for expert in range(count):
        prefix = f"layers.5.experts.{expert}.w1"
        part = slice(expert * rows, (expert + 1) * rows)
        fields[prefix + ".weight"] = torch.from_numpy(raw[part])
        fields[prefix + ".weight_scale"] = torch.from_numpy(scales[part])
    save_file(fields, path)
    codes = np.stack((raw % 16, raw // 16), axis=-1).reshape(len(raw), cols)
    magnitude = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    reference = np.ldexp(np.where(codes < 8, 1, -1) * magnitude[codes % 8],
                         scales.astype(np.int32).repeat(32, axis=1) - 127)
    consumed = set()
    with SafetensorsSource(path) as store:
        source = expert_bank(store, "layers.5", "w1", count, rows, cols, consumed)
        assert consumed == set(fields)
        np.testing.assert_array_equal(source.values(19, 13 * cols + 1), reference.ravel()[19:13 * cols + 1])
        blocks = source.read_encoded(2, 13).codes.numpy().reshape(11, -1, 17)
        np.testing.assert_array_equal(blocks[..., 0], scales[2:13])
        unpacked = np.concatenate((blocks[..., 1:] % 16, blocks[..., 1:] // 16), axis=-1)
        np.testing.assert_array_equal(unpacked.reshape(11, cols), codes[2:13])


def test_draft_head():
    rng = np.random.default_rng(7)
    head = rng.normal(0, .02, (6, 96)).astype(np.float32)
    head[2, 32:64] = 0
    source = draft_head(array_source(torch.from_numpy(head).to(torch.bfloat16), "head"))
    stored = torch.from_numpy(head).to(torch.bfloat16).to(torch.float32).numpy().reshape(6, 3, 32)
    blocks = source.read_encoded(1, 6).codes.numpy().reshape(5, 3, 18)
    for row in range(5):
        for group in range(3):
            x = stored[row + 1, group].astype(np.float64)
            scale = np.frombuffer(blocks[row, group, :2].tobytes(), "<f2")[0].astype(np.float64)
            codes = np.concatenate((blocks[row, group, 2:] % 16, blocks[row, group, 2:] // 16))
            assert abs(scale) == abs(np.float16(np.abs(x).max() / 8))
            decoded = scale * (codes.astype(np.float64) - 8)
            # The value opposite the largest one saturates at seven steps.
            assert np.all(np.abs(decoded - x) <= abs(scale) * 1.001)
            np.testing.assert_array_equal(
                source.values((row + 1) * 96 + group * 32, (row + 1) * 96 + group * 32 + 32),
                decoded.astype(np.float32))


def test_invalid_blocks():
    codes = np.zeros((2, 48), dtype=np.uint8)
    with pytest.raises(ValueError, match="exponent"):
        pack_mxfp4(codes, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="reserved"):
        pack_mxfp4(codes, np.full((2, 3), 255, dtype=np.uint8))


def test_matrices_in_12_bits():
    rng = np.random.default_rng(3)
    def matrix(shape):
        return torch.from_numpy(rng.normal(0, .02, shape).astype(np.float32)).to(torch.bfloat16)
    wide = matrix((4, 512))
    wide[1, :9] = 0  # nine values below a block's range: no 12-bit form
    parameters = {"text/output/weight": matrix((6, 768)),
                  "mtp/layers/0/attention/wq/weight": matrix((3, 256)),
                  "text/layers/3/shared_experts/w2/weight": wide,
                  "text/layers/3/gate/weight": matrix((5, 256)),
                  "text/layers/3/routed_expert_down_proj/weight": matrix((2, 256)),
                  "text/tok_embeddings/weight": matrix((6, 256))}
    model = Model({"text": {"config": {}, "resources": {}}})
    for name, values in parameters.items():
        model.add(Parameter(name, tuple(values.shape), array_source(values, name)))
    recipe = Recipe(model)
    configure(model, recipe)
    coded = {name for name, (selection,) in recipe.selections.items()
             if selection.format == BF16_C12_G256.name}
    assert coded == {"text/output/weight", "mtp/layers/0/attention/wq/weight"}
    for name in coded:
        (selection,) = recipe.selections[name]
        rows = selection.source.read_encoded(1, 3).codes.numpy()
        words = parameters[name].view(torch.int16).numpy().view(np.uint16)[1:3]
        np.testing.assert_array_equal(decode(rows, BF16_C12_G256), words)


def e4m3_nearest(v: float) -> int:
    """The finite E4M3 code nearest to v (clamped to +-448), ties to the even code: a search over
    every code, independent of torch's conversion."""
    v = min(max(v, -448.0), 448.0)
    best = None
    for code in range(256):
        if code & 0x7F == 0x7F:
            continue
        e, m = code >> 3 & 15, code & 7
        x = (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)) * (-1 if code & 128 else 1)
        key = (abs(x - v), code & 1, code & 128 if v >= 0 else 128 - (code & 128))
        if best is None or key < best[0]:
            best = (key, code)
    return best[1]


def test_mxfp8_rows(tmp_path):
    rng = np.random.default_rng(11)
    rows, cols = 3, 256
    weight = torch.from_numpy(rng.normal(0, .02, (rows, cols)).astype(np.float32)).to(torch.bfloat16)
    amax = weight.float().abs().reshape(rows, -1, 32).amax(-1)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448)))
    scale[0, 1] *= 2.0 ** -3  # a group past E4M3's range clamps to +-448
    ties = torch.tensor([2.5 * 2 ** -9, -1.5 * 2 ** -9, 1.0625, -1.1875, 0.0, 2.0 ** -11])
    weight[1, 32:38] = (ties * scale[1, 1]).to(torch.bfloat16)
    codes, exponents = mxfp8_rows(weight, scale)
    expected = [[e4m3_nearest(float(weight[r, c]) / float(scale[r, c // 32])) for c in range(cols)]
                for r in range(rows)]
    np.testing.assert_array_equal(codes.numpy(), np.array(expected, dtype=np.uint8))
    np.testing.assert_array_equal(codes[1, 32:38].numpy(), [2, 0x82, 0x38, 0xBA, 0, 0])
    np.testing.assert_array_equal(exponents.numpy(), torch.log2(scale).numpy().astype(np.int32) + 127)
    path = tmp_path / "scaled.safetensors"
    save_file({"layers.5.attention.wq.weight": weight,
               "layers.5.attention.wq.qscale_weight": scale}, path)
    with SafetensorsSource(path) as store:
        source = mxfp8_source(store, "layers.5.attention.wq.weight", (rows, cols))
        rows_read = source.read_encoded(1, 3)
        assert rows_read.format == "mxfp8" and rows_read.packed
        np.testing.assert_array_equal(rows_read.codes.numpy(), codes[1:].numpy())
        np.testing.assert_array_equal(rows_read.scales.numpy(), exponents[1:].numpy())
        decoded = (codes.view(torch.float8_e4m3fn).to(torch.float64).reshape(rows, -1, 32) *
                   scale.to(torch.float64).unsqueeze(-1)).reshape(-1)
        np.testing.assert_array_equal(source.values(37, 300).numpy(), decoded[37:300].numpy())
    model = Model({"text": {"config": {}, "resources": {}}})
    model.add(Parameter("text/layers/5/attention/wq/weight", (rows, cols), source,
                        direct_format="mxfp8"))
    recipe = Recipe(model)
    configure(model, recipe)
    ((name, (selection,)),) = recipe.selections.items()
    assert selection.format == "mxfp8"
    with pytest.raises(ValueError, match="powers of two"):
        mxfp8_rows(weight, scale * 1.5)
