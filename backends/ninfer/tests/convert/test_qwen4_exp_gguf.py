from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.convert import gguf_blocks, qwen4_exp, qwen4_exp_gguf
from tools.convert.sources.gguf import TYPE_BF16, GGUFFile, write_gguf

TYPE_Q2_0 = 42
TYPE_IQ4_NL = 20

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "qwen4_exp"


def _checkpoint():
    return json.loads((_FIXTURES / "config.json").read_text())


def _q2_0_blocks(generator, rows: int, columns: int) -> np.ndarray:
    blocks = generator.integers(0, 256, size=(rows, columns // 64, 18), dtype=np.uint8)
    scales = generator.uniform(0.01, 0.02, size=(rows, columns // 64)).astype(np.float16)
    blocks[:, :, :2] = scales.view(np.uint8).reshape(rows, columns // 64, 2)
    return blocks


def test_q2_0_rows_decode_as_ggml_defines_them():
    generator = np.random.default_rng(5)
    blocks = _q2_0_blocks(generator, 3, 128)
    values = gguf_blocks.dequantize_q2_0(blocks.reshape(3, -1))
    for row in range(3):
        for block in range(2):
            b = blocks[row, block]
            d = float(b[:2].copy().view(np.float16)[0])
            for j in (0, 1, 2, 3, 4, 31, 63):
                code = (int(b[2 + j // 4]) >> (2 * (j % 4))) & 3
                assert values[row, block * 64 + j] == np.float32(d * (code - 1))


def test_expert_bank_rows_are_addressed_matrix_major(tmp_path):
    # A [experts, rows, k] bank: expert e's row r is flattened row e * rows + r.
    generator = np.random.default_rng(6)
    experts, rows, columns = 3, 4, 128
    blocks = _q2_0_blocks(generator, experts * rows, columns)
    path = tmp_path / "bank.gguf"
    write_gguf(path, {"general.architecture": "qwen4exp"},
               [("bank", (experts, rows, columns), TYPE_Q2_0, blocks.tobytes())])
    with GGUFFile(path) as gguf:
        assert gguf.info("bank").shape == (experts, rows, columns)
        source = gguf_blocks.block_source(gguf, "bank", (rows, columns), qwen4_exp_gguf.rows(2 * rows))
        encoded = source.read_encoded(0, rows)
        assert encoded.format == "gguf_q2_0"
        assert torch.equal(encoded.codes, torch.from_numpy(blocks.reshape(experts * rows, -1)[2 * rows:]))
        assert torch.equal(source.rows(1, 3),
                           torch.from_numpy(gguf_blocks.dequantize_q2_0(blocks[2 * rows + 1:2 * rows + 3])))


def test_gdn_gate_rows_return_to_the_grouped_head_order():
    select = qwen4_exp_gguf.untiled_heads()
    order = select(0, 48)
    assert sorted(order.tolist()) == list(range(48))
    for grouped in (0, 1, 2, 3, 46, 47):
        key_head, repeat = grouped // 3, grouped % 3
        assert order[grouped] == repeat * 16 + key_head


def test_expected_tensors_cover_the_release_layout():
    tensors = qwen4_exp_gguf.expected_tensors()
    # Global 5, 48 layers of HC (8) and MoE (8), 36 GDN layers (9), 12 QSA layers (10), PLE (6).
    assert len(tensors) == 5 + 48 * 16 + 36 * 9 + 12 * 10 + 6
    assert tensors["blk.0.ffn_down_exps.weight"] == ((512, 2560, 640), "matrix")
    assert tensors["blk.3.indexer.k_proj.weight"] == ((128, 2560), "matrix")
    assert "blk.1.ple_key.weight" in tensors and "blk.5.ple_key.weight" not in tensors


def test_ngram_config_has_the_reference_constants():
    config = qwen4_exp.ngram_config(_checkpoint())
    # The constants the checkpoint stores (plan section 1.4.1), derived here from the config.
    assert config["multipliers"] == [23703573157769, 20109073645365, 8052911324071]
    assert config["head_vocab"][:3] == [20000003, 20000023, 20000033]
    assert config["head_vocab"][-1] == 20000171
    assert config["head_offset"][1] == 20000003 and config["head_offset"][15] == 300001275
    assert config["rows"] == 320001536 and config["row_width"] == 160
    assert config["architectures"] == ["Qwen4ExpNgramTable"]


def test_flash_next_converts_a_model_a_table_or_both(tmp_path):
    # Vision and the MTP block convert only beside the text model.
    class Base:
        config = _checkpoint()
        root = tmp_path

    for components in (("mtp",), ("vision",), ("ngram", "mtp"), (), ("text", "dflash")):
        with pytest.raises(ValueError, match="--components text,ngram"):
            qwen4_exp.build_model(Base(), components=components)
    # The table alone: its descriptor and its rows, no text component.
    table = qwen4_exp.build_model(Base(), components=("ngram",))
    assert set(table.components) == {"ngram"} and set(table.parameters) == {"ngram/table"}
    assert table.parameters["ngram/table"].shape == (320001536, 160)


def _tiny_table_config():
    # Four hash heads of 101, 103, 107 and 109 rows (padded to 424), 160 values per row as in the
    # release.
    config = deepcopy(_checkpoint())
    text = config["text_config"]
    text.update(ngram_vocab_size_base=100, make_ngram_vocab_size_divisible_by=8,
                heads_per_ngram=2, ple_embed_dim=640)
    return config


@pytest.mark.parametrize("type_id,format_name,block_bytes", [
    (TYPE_IQ4_NL, "gguf_iq4_nl", 18), (8, "gguf_q8_0", 34), (2, "gguf_q4_0", 18),
    (3, "gguf_q4_1", 20), (6, "gguf_q5_0", 22), (7, "gguf_q5_1", 24),
])
def test_the_table_artifact_stores_the_rows_and_their_digest(
    tmp_path, type_id, format_name, block_bytes,
):
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe

    class Base:
        config = _tiny_table_config()
        root = tmp_path

    generator = np.random.default_rng(8)
    rows = 424
    blocks = generator.integers(0, 256, size=(rows, 5, block_bytes), dtype=np.uint8)
    blocks[:, :, :2] = generator.uniform(0.01, 0.02, size=(rows, 5)).astype(np.float16).view(
        np.uint8).reshape(rows, 5, 2)
    shard = tmp_path / "shard2.gguf"
    write_gguf(shard, {"general.architecture": "qwen4exp"},
               [(qwen4_exp_gguf.NGRAM_TENSOR, (rows, 160), type_id, blocks.tobytes())])
    expected = hashlib.sha256(blocks.tobytes()).hexdigest()
    with GGUFFile(shard) as table:
        assert qwen4_exp_gguf.table_digest(table, qwen4_exp_gguf.NGRAM_TENSOR) == expected
        model = qwen4_exp.build_model(Base(), components=("ngram",))
        recipe = Recipe(model)
        qwen4_exp_gguf.qwen3_8_flash_next_gguf(model, recipe, {"ngram": table})
        output = tmp_path / "table.ninfer"
        convert(model, recipe, output, device="cpu")
    with Artifact(output) as artifact:
        directory = artifact.directory
        descriptor = directory.components["ngram"]["config"]
        assert set(directory.components) == {"ngram"}
        assert descriptor["format"] == format_name and descriptor["table_sha256"] == expected
        assert descriptor["rows"] == rows and descriptor["row_width"] == 160
        stored = directory.bindings["ngram/table"]["object"]
        assert hashlib.sha256(artifact.read_object(stored)).hexdigest() == expected


@pytest.mark.parametrize("type_name", ["F8_E4M3", "F16", "F32"])
def test_a_table_of_other_floating_words_stores_the_bf16_words_of_its_values(tmp_path, type_name):
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe

    class Base:
        config = _tiny_table_config()
        root = tmp_path

    rows = 424
    codes = np.resize(np.array([c for c in range(256) if c & 0x7f != 0x7f], dtype=np.uint8),
                      rows * 160)
    exponent, mantissa = (codes >> 3 & 15).astype(int), (codes & 7).astype(int)
    values = np.where(exponent == 0, np.ldexp(mantissa / 8, -6),
                      np.ldexp(1 + mantissa / 8, exponent - 7)).astype(np.float32)
    values = np.where(codes & 0x80, -values, values).astype(np.float32)
    stored = {"F8_E4M3": (43, codes), "F16": (1, values.astype(np.float16)), "F32": (0, values)}
    type_id, words = stored[type_name]
    shard = tmp_path / "table.gguf"
    write_gguf(shard, {"general.architecture": "qwen4exp"},
               [(qwen4_exp_gguf.NGRAM_TENSOR, (rows, 160), type_id, words.tobytes())])
    expected = (values.view("<u4") >> 16).astype("<u2").tobytes()
    with GGUFFile(shard) as table:
        model = qwen4_exp.build_model(Base(), components=("ngram",))
        recipe = Recipe(model)
        qwen4_exp_gguf.qwen3_8_flash_next_gguf(model, recipe, {"ngram": table})
        output = tmp_path / "table.ninfer"
        convert(model, recipe, output, device="cpu")
    with Artifact(output) as artifact:
        descriptor = artifact.directory.components["ngram"]["config"]
        assert descriptor["format"] == "bf16"
        assert descriptor["table_sha256"] == hashlib.sha256(expected).hexdigest()
        assert artifact.read_object(artifact.directory.bindings["ngram/table"]["object"]) == expected


def test_a_bf16_table_keeps_every_word_whatever_the_chunk(tmp_path):
    # Every 16-bit word, NaN payloads, infinities, subnormals and -0 included, at row counts per
    # chunk that do and do not divide the table.
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe

    class Base:
        config = _tiny_table_config()
        root = tmp_path

    rows = 424
    words = np.random.default_rng(9).permutation(
        np.resize(np.arange(1 << 16, dtype="<u2"), rows * 160)).tobytes()
    shard = tmp_path / "bf16.gguf"
    write_gguf(shard, {"general.architecture": "qwen4exp"},
               [(qwen4_exp_gguf.NGRAM_TENSOR, (rows, 160), TYPE_BF16, words)])
    expected = hashlib.sha256(words).hexdigest()
    for chunk in (7, 106, 65536):
        with GGUFFile(shard) as table:
            model = qwen4_exp.build_model(Base(), components=("ngram",))
            recipe = Recipe(model)
            qwen4_exp_gguf.qwen3_8_flash_next_gguf(model, recipe, {"ngram": table})
            output = tmp_path / f"table-{chunk}.ninfer"
            convert(model, recipe, output, device="cpu", rows_per_chunk=chunk)
        with Artifact(output) as artifact:
            descriptor = artifact.directory.components["ngram"]["config"]
            assert descriptor["format"] == "bf16" and descriptor["table_sha256"] == expected
            stored = artifact.directory.bindings["ngram/table"]["object"]
            assert artifact.read_object(stored) == words
    # Another row count is refused.
    with GGUFFile(shard) as table, pytest.raises(ValueError, match="rows x columns"):
        qwen4_exp_gguf.stored_matrix(table, qwen4_exp_gguf.NGRAM_TENSOR, (rows + 8, 160))


def test_an_expert_pruned_release_takes_its_own_expert_count(tmp_path):
    # The Coder release keeps 256 of the 512 experts per layer, and one router row for each.
    path = tmp_path / "pruned.gguf"
    write_gguf(path, {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256}, [])
    checkpoint = _checkpoint()
    pruned = qwen4_exp_gguf.with_gguf_expert_count(checkpoint, path)
    assert qwen4_exp.text_config(pruned)["num_experts"] == 256
    assert qwen4_exp.text_config(checkpoint)["num_experts"] == 512
    tensors = qwen4_exp_gguf.expected_tensors((1,), 256)
    assert tensors["blk.0.ffn_gate_inp.weight"] == ((256, 2560), "matrix")
    assert tensors["blk.0.ffn_gate_exps.weight"] == ((256, 640, 2560), "matrix")
    write_gguf(path, {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 600}, [])
    with pytest.raises(ValueError):
        qwen4_exp_gguf.with_gguf_expert_count(checkpoint, path)


TYPE_Q8_0 = 8


def _q8_0_blocks(generator, rows: int, columns: int) -> np.ndarray:
    blocks = generator.integers(-127, 128, size=(rows, columns // 32, 34)).astype(np.int8).view(
        np.uint8)
    scales = generator.uniform(0.001, 0.002, size=(rows, columns // 32)).astype(np.float16)
    blocks[:, :, :2] = scales.view(np.uint8).reshape(rows, columns // 32, 2)
    return blocks


def test_expected_mtp_tensors_are_one_qsa_block_with_its_input_and_mixer():
    tensors = qwen4_exp_gguf.expected_mtp_tensors()
    # HC (8), attention and indexer (10), MoE (8), eh_proj, two input norms, the mixer (3).
    assert len(tensors) == 8 + 10 + 8 + 6
    assert tensors["blk.48.nextn.eh_proj.weight"] == ((2560, 5120), "matrix")
    assert tensors["blk.48.nextn.hnorm.weight"] == ((10240,), "direct")
    assert tensors["blk.48.ffn_down_exps.weight"] == ((512, 2560, 640), "matrix")
    assert not any(".ssm_" in name or ".ple_" in name for name in tensors)
    assert qwen4_exp_gguf.expected_mtp_tensors(256)["blk.48.ffn_gate_inp.weight"] == (
        (256, 2560), "matrix")


def test_eh_proj_splits_into_its_two_projections_between_blocks(tmp_path):
    # [fc_embedding | fc_hidden]: the embedding's columns first, cut between Q8_0 blocks.
    generator = np.random.default_rng(9)
    rows, columns = 3, 128
    blocks = _q8_0_blocks(generator, rows, columns)
    path = tmp_path / "eh.gguf"
    write_gguf(path, {"general.architecture": "qwen4exp"},
               [("eh", (rows, columns), TYPE_Q8_0, blocks.tobytes())])
    with GGUFFile(path) as gguf:
        first, encoded = qwen4_exp_gguf.column_source(gguf, "eh", 0, 64)
        second, _ = qwen4_exp_gguf.column_source(gguf, "eh", 64, 128)
        assert encoded and first.shape == (3, 64)
        assert torch.equal(first.read_encoded(1, 3).codes,
                           torch.from_numpy(blocks.reshape(rows, -1)[1:3, :68]))
        assert torch.equal(second.read_encoded(0, 3).codes,
                           torch.from_numpy(blocks.reshape(rows, -1)[:, 68:]))
        assert first.read_encoded(0, 1).format == "gguf_q8_0"
        with pytest.raises(ValueError, match="between"):
            qwen4_exp_gguf.column_source(gguf, "eh", 0, 48)
        pytest.importorskip("gguf")
        scales = blocks[..., :2].copy().view(np.float16).astype(np.float32)
        codes = blocks[..., 2:].view(np.int8).astype(np.float32)
        values = (codes * scales).reshape(rows, columns)
        assert torch.equal(second.rows(0, 3), torch.from_numpy(values[:, 64:]))


def test_mtp_gguf_must_be_a_flash_next_mtp_block(tmp_path):
    path = tmp_path / "mtp.gguf"
    header = dict(qwen4_exp_gguf.MTP_HEADER) | {"qwen4exp.expert_count": 512}
    write_gguf(path, header | {"qwen4exp.nextn_shared_target_tensors": False}, [])
    with GGUFFile(path) as gguf, pytest.raises(ValueError, match="nextn_shared_target_tensors"):
        qwen4_exp_gguf.validate_mtp(gguf, 512)
    write_gguf(path, header, [])
    with GGUFFile(path) as gguf:
        with pytest.raises(ValueError, match="512 experts in the MTP block"):
            qwen4_exp_gguf.validate_mtp(gguf, 256)
        with pytest.raises(ValueError, match="tensor set mismatch"):
            qwen4_exp_gguf.validate_mtp(gguf, 512)
    # The MTP block keeps its GGUF's experts whatever the converted model kept.
    pruned = qwen4_exp_gguf.with_gguf_expert_count(_checkpoint(), _pruned(tmp_path))
    with_mtp = qwen4_exp_gguf.with_mtp_expert_count(pruned, path)
    assert qwen4_exp.text_config(with_mtp)["num_experts"] == 256
    assert qwen4_exp.mtp_config(with_mtp)["num_experts"] == 512


def _pruned(tmp_path):
    path = tmp_path / "pruned.gguf"
    write_gguf(path, {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256}, [])
    return path


def _q8_0_reference(row: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref, one block at a time in FP32 scalars."""

    out = bytearray()
    for block in row.astype(np.float32).reshape(-1, 32):
        d = np.float32(max(abs(float(x)) for x in block)) / np.float32(127)
        inverse = np.float32(1) / d if d else np.float32(0)
        out += np.float16(d).tobytes()
        for x in block:
            scaled = float(np.float32(x) * inverse)
            code = int(np.sign(scaled) * np.floor(abs(scaled) + 0.5))
            out += code.to_bytes(1, "little", signed=True)
    return bytes(out)


def test_hyper_connection_matrices_become_ggml_q8_0_rows(tmp_path):
    # A BF16 matrix is quantized by ggml's reference rounding; a Q8_0 one keeps its blocks.
    generator = np.random.default_rng(10)
    rows, columns = 5, 96
    values = (generator.standard_normal((rows, columns)) * 0.05).astype(np.float32)
    values[1, :32] = 0.0
    words = (values.view(np.uint32) >> 16).astype(np.uint16)
    blocks = _q8_0_blocks(generator, rows, columns)
    path = tmp_path / "hc.gguf"
    write_gguf(path, {"general.architecture": "qwen4exp"},
               [("bf16", (rows, columns), TYPE_BF16, words.tobytes()),
                ("q8", (rows, columns), TYPE_Q8_0, blocks.tobytes())])
    represented = (words.astype(np.uint32) << 16).view(np.float32)
    with GGUFFile(path) as gguf:
        quantized = qwen4_exp_gguf.hc_matrix_source(gguf, "bf16", (rows, columns))
        encoded = quantized.read_encoded(1, 4)
        assert encoded.format == "gguf_q8_0"
        assert encoded.codes.numpy().tobytes() == b"".join(
            _q8_0_reference(represented[r]) for r in range(1, 4))
        assert torch.equal(quantized.rows(1, 4),
                           torch.from_numpy(gguf_blocks.dequantize_q8_0(encoded.codes.numpy())))
        kept = qwen4_exp_gguf.hc_matrix_source(gguf, "q8", (rows, columns))
        assert torch.equal(kept.read_encoded(0, rows).codes,
                           torch.from_numpy(blocks.reshape(rows, -1)))


def test_bf16_ssm_out_rows_take_the_grouped_column_order(tmp_path):
    # BF16 rows are re-stored as BF16 from their values, so they carry no gather: each stored
    # column moves to the grouped element it multiplies, its word unchanged.
    k = gguf_blocks.GDN_VALUE_DIM
    words = np.random.default_rng(11).integers(0, 0x7F80, size=(3, k), dtype=np.uint16)
    path = tmp_path / "ssm_out.gguf"
    write_gguf(path, {"general.architecture": "qwen4exp"},
               [("blk.0.ssm_out.weight", (3, k), TYPE_BF16, words.tobytes())])
    with GGUFFile(path) as gguf:
        source, encoded = qwen4_exp_gguf.matrix_source(
            gguf, "blk.0.ssm_out.weight", (3, k), qwen4_exp_gguf.rows(),
            gguf_blocks.tiled_input_columns())
        grouped = source.rows(0, 3).view(torch.int16).numpy().view(np.uint16)
    assert not encoded and source.read_encoded is None
    assert np.array_equal(grouped[:, gguf_blocks.tiled_input_columns()], words)


def _a3b_like_config():
    # A Qwen4 MoE text config small enough to write: GDN value heads tiled over two key heads.
    return {
        "architectures": ["Qwen4ExpForCausalLM"], "hidden_size": 32, "vocab_size": 16,
        "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 8,
        "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_num_value_heads": 4,
        "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4, "num_experts": 4,
        "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32, "hc_count": 2, "hc_lowrank": 32,
        "indexer_n_heads": 2, "indexer_head_dim": 8, "indexer_budget": 16, "ple_layers": [],
        "gdn_gate_silu": False, "eos_token_id": 15,
    }


def _a3b_like_gguf(path, config, fused: bool, row_vectors: bool = False):
    """The model's two layers and its MTP block (block 2) in one GGUF, as Unsloth's Qwen4 releases
    store them; `fused` writes llama.cpp's concatenated matrices from the same values, and
    `row_vectors` the shared-expert gate vectors as one-row matrices (as UD-Q8_K_XL stores them)."""

    kv = {
        "general.architecture": "qwen4exp", "qwen4exp.block_count": 3,
        "qwen4exp.nextn_predict_layers": 1, "qwen4exp.embedding_length": 32,
        "qwen4exp.expert_count": 4, "qwen4exp.expert_used_count": 2,
        "qwen4exp.expert_feed_forward_length": 32, "qwen4exp.expert_shared_feed_forward_length": 32,
        "qwen4exp.attention.head_count": 4, "qwen4exp.attention.head_count_kv": 1,
        "qwen4exp.attention.key_length": 8, "qwen4exp.attention.value_length": 8,
        "qwen4exp.ssm.conv_kernel": 4, "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.group_count": 2,
        "qwen4exp.ssm.time_step_rank": 4, "qwen4exp.ssm.inner_size": 16,
        "qwen4exp.full_attention_interval": 2, "qwen4exp.hyper_connection.count": 2,
        "qwen4exp.hyper_connection.low_rank": 32, "qwen4exp.attention.indexer.head_count": 2,
        "qwen4exp.attention.indexer.key_length": 8, "qwen4exp.attention.indexer.top_k": 16,
    }
    generator = np.random.default_rng(31)
    expected = (qwen4_exp_gguf.expected_tensors((), 4, config=config)
                | qwen4_exp_gguf.expected_mtp_tensors(4, config=config, block=2))
    values = {}
    for name, (shape, kind) in expected.items():
        if name.endswith("ssm_a"):
            values[name] = -generator.uniform(0.5, 2.0, size=shape).astype("<f4")
        elif kind == "direct":
            values[name] = generator.uniform(0.5, 1.5, size=shape).astype("<f4")
        else:
            # BF16 words of values that BF16 represents exactly.
            values[name] = (np.round(generator.normal(size=shape) * 64) / 64).astype("<f4")
    if fused:
        for first, second, merged in (("attn_qkv", "attn_gate", "attn_qkv_gate"),
                                      ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
                                      ("hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"),
                                      ("hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject")):
            for block in range(3):
                a, b = f"blk.{block}.{first}.weight", f"blk.{block}.{second}.weight"
                if a in values:
                    values[f"blk.{block}.{merged}.weight"] = np.concatenate(
                        [values.pop(a), values.pop(b)])
    if row_vectors:
        for name in values:
            if name.endswith("ffn_gate_inp_shexp.weight"):
                values[name] = values[name].reshape(1, -1)
    tensors = []
    for name, array in values.items():
        if name.endswith("ssm_a") or expected.get(name, (None, "matrix"))[1] == "direct":
            tensors.append((name, array.shape, qwen4_exp_gguf.TYPE_F32, array.tobytes()))
        else:
            words = (array.view("<u4") >> 16).astype("<u2")
            tensors.append((name, array.shape, TYPE_BF16, words.tobytes()))
    write_gguf(path, kv, tensors)


def _logical_values(found):
    out = {}
    for name, (source, encoded) in found.items():
        numel = int(np.prod(source.shape))
        out[name] = (source.read_encoded(0, source.shape[0]).codes if encoded
                     else source.values(0, numel))
    return out


def test_shared_gate_vectors_stored_as_one_row_matrices(tmp_path):
    # Unsloth's UD-Q8_K_XL stores ffn_gate_inp_shexp as a (1, hidden) matrix, the MTP block's too:
    # both validators accept it, and every parameter reads as from the GGUF that stores vectors.
    config = _a3b_like_config()
    found = {}
    for rows in (False, True):
        path = tmp_path / f"rows-{rows}.gguf"
        _a3b_like_gguf(path, config, False, row_vectors=rows)
        with GGUFFile(path) as gguf:
            assert gguf.tensors["blk.2.ffn_gate_inp_shexp.weight"].shape == ((1, 32) if rows else (32,))
            qwen4_exp_gguf.validate(gguf, config)
            qwen4_exp_gguf.validate_mtp(gguf, 4, config)
            found[rows] = _logical_values(
                qwen4_exp_gguf.text_sources(gguf, config)
                | qwen4_exp_gguf.mtp_sources(gguf, 4, config=config))
    assert set(found[True]) == set(found[False])
    for name, expected in found[False].items():
        assert torch.equal(found[True][name], expected), name


def test_llama_cpp_concatenated_matrices_read_as_their_parts(tmp_path):
    # A model GGUF with llama.cpp's [attn_qkv; attn_gate], [ssm_beta; ssm_alpha] and
    # [hc_*_down; hc_*_inject] and its MTP block after the last layer gives every parameter the
    # values of the GGUF that keeps them apart.
    config = _a3b_like_config()
    found = {}
    for fused in (False, True):
        path = tmp_path / f"fused-{fused}.gguf"
        _a3b_like_gguf(path, config, fused)
        with GGUFFile(path) as gguf:
            assert qwen4_exp_gguf.nextn_block(gguf) == 2
            assert bool(qwen4_exp_gguf.fused_layout(gguf)) == fused
            qwen4_exp_gguf.validate(gguf, config)
            qwen4_exp_gguf.validate_mtp(gguf, 4, config)
            with pytest.raises(ValueError, match="experts in the MTP block"):
                qwen4_exp_gguf.validate_mtp(gguf, 8, config)
            found[fused] = _logical_values(
                qwen4_exp_gguf.text_sources(gguf, config)
                | qwen4_exp_gguf.mtp_sources(gguf, 4, config=config))
    assert set(found[True]) == set(found[False])
    assert "mtp/layer/mlp_hc/inject" in found[True] and "text/layers/0/gdn/z" in found[True]
    for name, expected in found[False].items():
        assert torch.equal(found[True][name], expected), name
    # The tiled value heads return to the grouped order in both layouts: gate rows of grouped head
    # h = k * 2 + r come from tiled head r * 2 + k.
    with GGUFFile(tmp_path / "fused-False.gguf") as gguf:
        gate = torch.from_numpy(gguf.read_direct("blk.0.attn_gate.weight").reshape(16, 32))
    z = found[True]["text/layers/0/gdn/z"].float().reshape(16, 32)
    for grouped, tiled in ((0, 0), (1, 2), (2, 1), (3, 3)):
        assert torch.equal(z[grouped * 4:grouped * 4 + 4], gate[tiled * 4:tiled * 4 + 4])


def test_gguf_hash_constants_must_be_the_configs():
    class Stub:
        path = "stub.gguf"
        kv = {"general.architecture": "qwen4exp",
              "qwen4exp.ple.layer_multipliers": [3, 5, 7],
              "qwen4exp.ple.head_vocab_sizes": [11, 13]}

    descriptor = {"multipliers": [3, 5, 7], "head_vocab": [11, 13], "head_offset": [0, 11]}
    qwen4_exp_gguf.check_hash_constants(Stub, descriptor)
    with pytest.raises(ValueError, match="head_vocab_sizes"):
        qwen4_exp_gguf.check_hash_constants(Stub, descriptor | {"head_vocab": [11, 17]})
