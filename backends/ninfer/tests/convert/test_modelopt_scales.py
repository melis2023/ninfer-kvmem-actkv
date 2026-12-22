"""ModelOpt source arithmetic and CSF32 scale planes."""

import struct

import pytest
import torch
from safetensors.torch import save_file

from tools.convert.sources.compressed_tensors import matrix_source
from tools.convert.sources.safetensors import SafetensorsSource


def test_modelopt_values_use_the_source_multiplier(tmp_path):
    # All E2M1 codes and all nonnegative finite E4M3 scales. Multiplying by
    # FP32 0.725 puts several results exactly on BF16 rounding boundaries.
    codes = torch.tensor(
        [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]] * 127, dtype=torch.uint8
    )
    scales = torch.arange(127, dtype=torch.uint8).reshape(-1, 1)
    factor = torch.tensor(0.725)
    save_file(
        {
            "m.weight": codes,
            "m.weight_scale": scales.view(torch.float8_e4m3fn),
            "m.weight_scale_2": factor,
        },
        tmp_path / "model.safetensors",
    )
    values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    table = torch.tensor(values + [-v for v in values], dtype=torch.float64)
    words = torch.tensor(
        [
            (s % 8 + (8 if s >= 8 else 0)) * 2.0 ** (max(1, s // 8) - 10)
            for s in range(127)
        ],
        dtype=torch.float64,
    )
    expected = (table * words[:, None] * factor.item()).float().flatten()
    with SafetensorsSource(tmp_path) as store:
        source = matrix_source(store, "m.weight", (127, 16))
        actual = source.values()
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(source.values(5, 36), expected[5:36])
        assert actual[15 * 16 + 3].bfloat16().view(torch.int16).item() == 0x3D02
        assert source.read_encoded(0, 1).weight_divisor == struct.pack(
            "<f", 1.0 / factor.item()
        )


def _planes():
    # 128 rows by 128 scales fill one page. Another 32 rows start a short page.
    # An exception at the last position of each page replaces the original word.
    offsets = torch.zeros(256 + 1 + 64 + 1, dtype=torch.int32)
    offsets[256] = offsets[-1] = 1
    return {
        "m.weight": torch.zeros((160, 1024), dtype=torch.uint8),
        "m.weight_scale_2": torch.tensor(0.725),
        "m.weight_scale.csf32_bases": torch.full((160,), 10, dtype=torch.uint8),
        "m.weight_scale.csf32_codes": torch.full((160 * 64,), 0x21, dtype=torch.uint8),
        "m.weight_scale.csf32_offsets": offsets.to(torch.uint16),
        "m.weight_scale.csf32_page_bases": torch.tensor([0, 2], dtype=torch.uint32),
        "m.weight_scale.csf32_exceptions": torch.tensor(
            [0x7E3F, 0x003F], dtype=torch.uint16
        ),
    }


def test_csf32_page_crossing_and_partial_reads(tmp_path):
    save_file(_planes(), tmp_path / "model.safetensors")
    with SafetensorsSource(tmp_path) as store:
        source = matrix_source(store, "m.weight", (160, 2048))
        expected = torch.tensor([[11, 12] * 64] * 160, dtype=torch.uint8)
        expected[127, -1], expected[159, -1] = 126, 0
        assert torch.equal(source.read_encoded(127, 160).scales, expected[127:])
        before = store.bytes_read
        assert torch.equal(source.read_encoded(159, 160).scales, expected[-1:])
        assert store.bytes_read - before < 160 * 64


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("page_bases", 1, 1),
        ("page_bases", 1, 0),
        ("offsets", 257, 1),
        ("offsets", -1, 0),
        ("exceptions", 0, 0x0040),
        ("exceptions", 1, 0x7F00),
        ("bases", 0, 255),
    ],
)
def test_invalid_csf32(tmp_path, field, index, value):
    data = _planes()
    data["m.weight_scale.csf32_" + field][index] = value
    save_file(data, tmp_path / "model.safetensors")
    with SafetensorsSource(tmp_path) as store, pytest.raises(ValueError, match="CSF32"):
        matrix_source(store, "m.weight", (160, 2048)).read_encoded(0, 160)


def test_csf32_odd_column_and_duplicate_exception(tmp_path):
    # The last column uses two rows per byte. Exception positions still use
    # a stride of two, so position 62 selects row 31 of that column.
    data = {
        "m.weight": torch.zeros((32, 24), dtype=torch.uint8),
        "m.weight_scale_2": torch.tensor(1.0),
        "m.weight_scale.csf32_bases": torch.arange(32, dtype=torch.uint8),
        "m.weight_scale.csf32_codes": torch.tensor(
            [0x21] * 32 + [0x43] * 16, dtype=torch.uint8
        ),
        "m.weight_scale.csf32_offsets": torch.tensor([0, 0, 2], dtype=torch.uint16),
        "m.weight_scale.csf32_page_bases": torch.zeros(1, dtype=torch.uint32),
        "m.weight_scale.csf32_exceptions": torch.tensor(
            [0x4200, 0x073E], dtype=torch.uint16
        ),
    }
    save_file(data, tmp_path / "model.safetensors")
    with SafetensorsSource(tmp_path) as store:
        selected = matrix_source(store, "m.weight", (32, 48)).read_encoded(0, 32)
        assert selected.scales[[0, 1, 2, 31]].tolist() == [
            [1, 2, 66],
            [2, 3, 5],
            [3, 4, 5],
            [32, 33, 7],
        ]
    data["m.weight_scale.csf32_exceptions"][1] = 0x0700
    save_file(data, tmp_path / "model.safetensors")
    with (
        SafetensorsSource(tmp_path) as store,
        pytest.raises(ValueError, match="positions"),
    ):
        matrix_source(store, "m.weight", (32, 48)).read_encoded(0, 32)


def test_modelopt_overflow_depends_on_the_requested_representation(tmp_path):
    data = {
        "m.weight": torch.full((1, 8), 0x77, dtype=torch.uint8),
        "m.weight_scale": torch.ones((1, 1)).to(torch.float8_e4m3fn),
        "m.weight_scale_2": torch.tensor(torch.finfo(torch.float32).max),
    }
    save_file(data, tmp_path / "model.safetensors")
    with (
        SafetensorsSource(tmp_path) as store,
        pytest.raises(ValueError, match="overflow FP32"),
    ):
        matrix_source(store, "m.weight", (1, 16)).values()
    data["m.weight_scale_2"] = torch.tensor(2.0**-149)
    save_file(data, tmp_path / "model.safetensors")
    with SafetensorsSource(tmp_path) as store:
        source = matrix_source(store, "m.weight", (1, 16))
        assert source.values().view(torch.int32).tolist() == [6] * 16
        with pytest.raises(ValueError, match="divisor range"):
            source.read_encoded(0, 1)
