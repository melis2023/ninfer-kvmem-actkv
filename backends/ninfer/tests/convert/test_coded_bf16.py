import numpy as np
import pytest
import torch

from tools.artifact.formats import BF16_C12_G256, BF16_C12_G320
from tools.artifact.layouts import encoded_size
from tools.convert.coded_bf16 import coded_bf16_source, coded_format, decode, encode
from tools.convert.sources.logical import array_source


def bf16_words(shape, seed, spread):
    """Words of both signs whose magnitudes span `spread` binades below one."""
    rng = np.random.default_rng(seed)
    exponent = 126 - rng.integers(0, spread, shape)
    return (rng.integers(0, 2, shape) << 15 | exponent << 7 | rng.integers(0, 128, shape)).astype(
        np.uint16)


@pytest.mark.parametrize("columns,name", [(256, "bf16_c12_g256"), (8192, "bf16_c12_g256"),
                                          (320, "bf16_c12_g320"), (640, "bf16_c12_g320"),
                                          (10240, "bf16_c12_g320"), (20480, "bf16_c12_g320")])
def test_the_hyper_connections_rows_take_one_block_size_a_hidden_width(columns, name):
    assert coded_format(columns).name == name


def test_rows_without_whole_blocks_have_no_12_bit_form():
    assert coded_format(128) is None
    assert coded_bf16_source(array_source(torch.zeros(2, 128, dtype=torch.bfloat16), "x")) is None
    assert coded_bf16_source(array_source(torch.zeros(2, 256), "FP32")) is None


@pytest.mark.parametrize("spec", [BF16_C12_G256, BF16_C12_G320])
def test_every_word_returns_exactly(spec):
    k = 3 * spec.block_elements
    words = bf16_words((5, k), 7, 14)
    words[0, :4] = (0x0000, 0x8000, 0x0001, 0x807F)  # zeros and subnormals, below the range
    words[1, 5] = 0x7F80                             # an infinity lifts its block's base alone
    words[1, 6:spec.block_elements] = words[1, 6:spec.block_elements] & 0x80FF | 0x7C00
    words[1, :5] = 0x7E01
    words[2] = 0
    words[3, spec.block_elements:][:7] = 0x8123      # as many exceptions as a block holds
    rows = encode(words, spec)
    assert rows.shape == (5, 3 * spec.block_bytes)
    assert rows.size == encoded_size("row_blocks_v1", spec, words.shape)
    assert np.array_equal(decode(rows, spec), words)


def test_a_block_of_eight_exceptions_has_no_12_bit_form():
    words = bf16_words((2, 256), 3, 4)
    words[1, 10:18] = 0x0123
    assert encode(words[:1], BF16_C12_G256) is not None
    assert encode(words, BF16_C12_G256) is None


def test_the_block_is_the_documented_one():
    words = np.full((1, 256), 0x3F80, np.uint16)  # 1.0, the upper exponent bits 0x3F
    words[0, 9] = 0xBC12                          # e = 1 of the second eight
    words[0, 12] = 0x3B34                         # e = 4 of it
    words[0, 200] = 0x8156                        # below the base 0x38
    row = encode(words, BF16_C12_G256)[0]
    assert row[9] == 0x12 and row[12] == 0x34 and row[200] == 0x56
    codes = row[256:384].reshape(32, 4)
    assert codes[1].tolist() == [7 | 3 << 4, 8 | 4 | 7 << 4, 0x77, 0x77]
    tail = row[384:].view("<u2")
    assert tail[0] == 0x38 | 1 << 8 and tail[1] == 200 | 1 << 9 and not tail[2:].any()


def test_the_source_yields_its_rows_and_its_values():
    words = bf16_words((6, 512), 11, 10)
    values = torch.from_numpy(words.astype(np.int16)).view(torch.bfloat16)
    source = coded_bf16_source(array_source(values, "matrix"))
    rows = source.read_encoded(2, 5)
    assert rows.format == "bf16_c12_g256"
    assert np.array_equal(decode(rows.codes.numpy(), BF16_C12_G256), words[2:5])
    assert torch.equal(source.values(3, 900), values.reshape(-1)[3:900])
