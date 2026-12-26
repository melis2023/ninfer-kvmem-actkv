from __future__ import annotations

import numpy as np
import pytest
import torch

from tools.artifact.formats import GGUF_FORMATS, GGUF_FORMATS_BY_TYPE
from tools.artifact.layouts import encoded_size, gguf_blocks_geometry
from tools.convert import gguf_blocks
from tools.convert.sources.gguf import GGUFFile, write_gguf

TYPE_Q8_0 = 8

# ggml-common.h: block values and bytes of every type the importer keeps.
GGML_BLOCKS = {
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    29: (256, 56),
    39: (32, 17),
    40: (64, 36),
    41: (128, 18),
    42: (64, 18),
    143: (128, 28),
    144: (128, 34),
    -144: (256, 58),
    145: (128, 26),
    146: (128, 30),
    147: (128, 42),
    148: (128, 50),
    149: (128, 58),
    64: (128, 40),
    67: (512, 108),
}


def _q8_0_file(tmp_path, rows: int, columns: int, seed: int, name: str = "w"):
    generator = np.random.default_rng(seed)
    blocks = generator.integers(0, 256, size=(rows, columns // 32, 34), dtype=np.uint8)
    scales = generator.uniform(0.01, 0.02, size=(rows, columns // 32)).astype(np.float16)
    blocks[:, :, :2] = scales.view(np.uint8).reshape(rows, columns // 32, 2)
    path = tmp_path / "blocks.gguf"
    write_gguf(
        path,
        {"general.architecture": "qwen35"},
        [(name, (rows, columns), TYPE_Q8_0, blocks.tobytes())],
    )
    return path, blocks


def _q8_0_values(blocks: np.ndarray) -> np.ndarray:
    """Independent ggml Q8_0 dequantization: binary16 d times each signed code byte."""

    scales = blocks[..., :2].copy().view(np.float16).astype(np.float32)
    codes = blocks[..., 2:].copy().view(np.int8).astype(np.float32)
    return (codes * scales).reshape(blocks.shape[0], -1)


def test_formats_are_ggml_blocks():
    assert {spec.ggml_type for spec in GGUF_FORMATS.values()} == set(GGML_BLOCKS)
    for type_id, (elements, size) in GGML_BLOCKS.items():
        spec = GGUF_FORMATS_BY_TYPE[type_id]
        assert (spec.block_elements, spec.block_bytes) == (elements, size)
        geometry = gguf_blocks_geometry(spec, (3, 4 * elements))
        assert geometry.row_bytes == 4 * size
        assert encoded_size("gguf_blocks_v1", spec, (3, 4 * elements)) == 12 * size
    with pytest.raises(ValueError):
        gguf_blocks_geometry("gguf_q4_k", (2, 128))


def test_rows_are_copied_byte_for_byte_through_the_row_map(tmp_path):
    path, blocks = _q8_0_file(tmp_path, 12, 64, 1)
    order = np.array([7, 2, 11, 2], dtype=np.int64)
    with GGUFFile(path) as gguf:
        source = gguf_blocks.block_source(gguf, "w", (4, 64), lambda b, e: order[b:e])
        words = source.read_encoded(0, 4)
        assert words.format == "gguf_q8_0"
        assert torch.equal(words.codes, torch.from_numpy(blocks.reshape(12, -1)[order]))
        assert torch.equal(
            source.read_encoded(1, 3).codes, torch.from_numpy(blocks.reshape(12, -1)[order[1:3]])
        )


def test_row_values_are_ggml_dequantization(tmp_path):
    path, blocks = _q8_0_file(tmp_path, 6, 64, 2)
    with GGUFFile(path) as gguf:
        source = gguf_blocks.block_source(gguf, "w", (6, 64), lambda b, e: np.arange(b, e))
        assert torch.equal(source.rows(3, 5), torch.from_numpy(_q8_0_values(blocks[3:5])))


def test_output_projection_columns_read_the_grouped_value_heads():
    columns = gguf_blocks.tiled_input_columns()
    assert sorted(columns.tolist()) == list(range(6144))
    for tiled_head in (0, 1, 15, 16, 31, 47):
        key_head, repeat = tiled_head % 16, tiled_head // 16
        assert columns[tiled_head * 128 + 5] == (key_head * 3 + repeat) * 128 + 5


def test_q8_0_gdn_controls_round_to_bf16_in_grouped_head_order(tmp_path):
    # Underdog-Saluki-style exports store ssm_alpha/ssm_beta as Q8_0 blocks: their values reach the
    # Engine's BF16 operand, the exporter's tiled value heads back in the grouped order.
    heads = gguf_blocks.QWEN3_8_27B.gdn_value_heads
    path, blocks = _q8_0_file(tmp_path, heads, 64, 5, "blk.0.ssm_alpha.weight")
    with GGUFFile(path) as gguf:
        values = gguf_blocks.gdn_control_source(gguf, "blk.0.ssm_alpha.weight").rows(0, heads)
    tiled = _q8_0_values(blocks)
    # Grouped head k * 3 + r is the exporter's tiled head r * 16 + k.
    grouped = [r * 16 + k for k in range(16) for r in range(3)]
    assert values.dtype == torch.bfloat16
    assert torch.equal(values, torch.from_numpy(tiled[grouped]).to(torch.bfloat16))


SSM_OUT = "blk.0.ssm_out.weight"
OUTPUT = "text/layers/0/gdn/output"
GROUPED = "text/layers/0/gdn/core_output"


def _ssm_out(gguf, rows: int):
    """The stored rows of a tiled ssm_out, values in the grouped order, as block_source reads it."""

    return gguf_blocks.block_source(
        gguf,
        SSM_OUT,
        (rows, gguf_blocks.QWEN3_8_27B.gdn_value_dim),
        lambda b, e: np.arange(b, e),
        gguf_blocks.tiled_input_columns(),
    )


def _convert(tmp_path, source, configure):
    from tools.artifact.reader import Artifact
    from tools.convert.model import Model, Parameter
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe

    model = Model({"text": {"config": {}}})
    model.add(Parameter(OUTPUT, source.shape, source, inputs=(GROUPED,)))
    recipe = Recipe(model)
    configure(recipe)
    path = tmp_path / "gathered.ninfer"
    convert(model, recipe, path, device="cpu", rows_per_chunk=3)
    return Artifact(path)


def _matrix(artifact, name: str) -> tuple[str, np.ndarray | bytes]:
    from tools.artifact.codecs.direct import decode_direct
    from tools.artifact.codecs.row_split import dequantize_row_split

    obj = artifact.object(artifact.directory.bindings[name]["object"])
    raw = artifact.read_object(obj.id)
    if obj.format.startswith("gguf_"):
        return obj.format, raw
    if obj.format == "fp32":
        return obj.format, decode_direct(raw, obj.format, obj.shape).numpy()
    return obj.format, dequantize_row_split(raw, obj.format, obj.shape, dtype=torch.float32).numpy()


def _gather(artifact, name: str) -> np.ndarray | None:
    (use,) = [u for u in artifact.directory.uses if u["parameter"] == name]
    reference = use.get("auxiliaries", {}).get("input_columns")
    if reference is None:
        return None
    return np.frombuffer(artifact.read_object(reference["object"]), dtype="<i4")


def test_requantised_ssm_out_reads_the_grouped_activation_without_a_gather(tmp_path):
    # A value method writes ssm_out over grouped columns, so the native matrix times the grouped
    # activation x is the stored (tiled) matrix times x gathered through the stored order.
    from tools.convert.methods import cast_direct, grouped_absmax

    rows = 8
    path, blocks = _q8_0_file(tmp_path, rows, gguf_blocks.QWEN3_8_27B.gdn_value_dim, 6, SSM_OUT)
    tiled = _q8_0_values(blocks).astype(np.float64)
    x = np.random.default_rng(7).standard_normal(gguf_blocks.QWEN3_8_27B.gdn_value_dim)
    reference = tiled @ x[gguf_blocks.tiled_input_columns()]
    for format, method in (("fp32", cast_direct), ("q8_g32_fp16", grouped_absmax)):
        with GGUFFile(path) as gguf:
            source = _ssm_out(gguf, rows)
            with _convert(tmp_path / format, source, lambda recipe: recipe.assign(
                    OUTPUT, format=format, method=method, source=source)) as artifact:
                stored, native = _matrix(artifact, OUTPUT)
                assert stored == format
                assert _gather(artifact, OUTPUT) is None
        product = native.astype(np.float64) @ x
        if format == "fp32":
            # The exact values, each stored column moved to the grouped element it multiplies.
            assert np.array_equal(native[:, gguf_blocks.tiled_input_columns()], tiled)
            assert np.allclose(product, reference, rtol=1e-12, atol=1e-12)
        else:
            # Q8 rounding only; the stored column order would miss by the size of the product.
            assert np.linalg.norm(product - reference) < 1e-2 * np.linalg.norm(reference)


def test_imported_ssm_out_keeps_its_blocks_and_carries_the_gather(tmp_path):
    from tools.convert.methods import import_encoded

    rows = 4
    path, blocks = _q8_0_file(tmp_path, rows, gguf_blocks.QWEN3_8_27B.gdn_value_dim, 8, SSM_OUT)
    with GGUFFile(path) as gguf:
        source = _ssm_out(gguf, rows)
        with _convert(tmp_path, source, lambda recipe: recipe.assign(
                OUTPUT, format="gguf_q8_0", method=import_encoded, source=source,
                activation_policy="AllowA8")) as artifact:
            stored, raw = _matrix(artifact, OUTPUT)
            gather = _gather(artifact, OUTPUT)
    assert stored == "gguf_q8_0" and raw == blocks.tobytes()
    assert np.array_equal(gather, gguf_blocks.tiled_input_columns())


def test_a_parameter_sharing_gathered_rows_reads_through_their_gather(tmp_path):
    from tools.artifact.reader import Artifact
    from tools.convert.methods import import_encoded
    from tools.convert.model import Model, Parameter
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe

    rows = 4
    path, _ = _q8_0_file(tmp_path, rows, gguf_blocks.QWEN3_8_27B.gdn_value_dim, 9, SSM_OUT)
    shared = "text/layers/1/gdn/output"
    with GGUFFile(path) as gguf:
        source = _ssm_out(gguf, rows)
        model = Model({"text": {"config": {}}})
        model.add(Parameter(OUTPUT, source.shape, source, inputs=(GROUPED,)))
        model.add(Parameter(shared, source.shape, source, inputs=("text/layers/1/gdn/core",)))
        recipe = Recipe(model)
        recipe.assign(OUTPUT, format="gguf_q8_0", method=import_encoded, source=source)
        recipe.share(shared, OUTPUT)
        convert(model, recipe, tmp_path / "shared.ninfer", device="cpu")
    with Artifact(tmp_path / "shared.ninfer") as artifact:
        assert np.array_equal(_gather(artifact, shared), gguf_blocks.tiled_input_columns())


def test_a_gather_on_any_other_format_is_refused(tmp_path):
    from tools.convert.methods import AuxiliaryValue, grouped_absmax, import_encoded
    from tools.convert.model import Model, Parameter
    from tools.convert.recipe import Recipe

    rows = 4
    path, _ = _q8_0_file(tmp_path, rows, gguf_blocks.QWEN3_8_27B.gdn_value_dim, 10, SSM_OUT)
    columns = AuxiliaryValue(
        "int32",
        (gguf_blocks.QWEN3_8_27B.gdn_value_dim,),
        gguf_blocks.tiled_input_columns().astype("<i4").tobytes(),
    )
    with GGUFFile(path) as gguf:
        source = _ssm_out(gguf, rows)

        def recipe() -> Recipe:
            model = Model({"text": {"config": {}}})
            model.add(Parameter(OUTPUT, source.shape, source, inputs=(GROUPED,)))
            return Recipe(model)

        explicit = recipe()
        explicit.assign(OUTPUT, format="q8_g32_fp16", method=grouped_absmax, source=source)
        explicit.use(OUTPUT, GROUPED, auxiliaries={"input_columns": columns})
        with pytest.raises(ValueError, match=f"{OUTPUT}@{GROUPED}: an input gather"):
            explicit.prepare(device="cpu")
        # Rows split between the imported blocks and a native format share the one Use.
        mixed = recipe()
        mixed.assign(OUTPUT, format="gguf_q8_0", method=import_encoded, source=source)
        mixed.assign(OUTPUT, rows=(0, 2), format="q8_g32_fp16", method=grouped_absmax)
        with pytest.raises(ValueError, match="needs GGUF block rows, not gguf_q8_0, q8_g32_fp16"):
            mixed.prepare(device="cpu")


def test_ssm_out_values_and_imatrix_importance_name_the_same_grouped_column(tmp_path):
    # grouped_search weights logical column g of the values by importance element g: both must
    # come from the same stored column. Stored column c holds codes (c % 128 - 64, c // 128).
    from tools.convert import imatrix

    pytest.importorskip("gguf")
    from tests.convert.test_grouped_search import _write_imatrix

    k = gguf_blocks.QWEN3_8_27B.gdn_value_dim
    stored = np.arange(k)
    blocks = np.zeros((2, k // 32, 34), dtype=np.uint8)
    blocks[:, :, :2] = np.float16(1.0).reshape(1).view(np.uint8)
    codes = np.stack([stored % 128 - 64, stored // 128]).astype(np.int8)
    blocks[:, :, 2:] = codes.reshape(2, k // 32, 32).view(np.uint8)
    path = tmp_path / "ssm_out.gguf"
    write_gguf(path, {"general.architecture": "qwen35"},
               [(SSM_OUT, (2, k), TYPE_Q8_0, blocks.tobytes())])
    with GGUFFile(path) as gguf:
        values = _ssm_out(gguf, 2).rows(0, 2).numpy()
    column = (values[1] * 128 + values[0] + 64).astype(np.int64)
    _write_imatrix(tmp_path / "imatrix.gguf", {SSM_OUT: stored.astype(np.float64)}, count=1.0)
    config = {"layer_types": ["linear_attention"], "linear_num_key_heads": 16,
              "linear_num_value_heads": 48, "linear_value_head_dim": 128}
    importance = imatrix.from_gguf(tmp_path / "imatrix.gguf", config)[OUTPUT].numpy()
    assert not np.array_equal(column, stored)
    assert np.array_equal(importance.astype(np.int64), column)


def _header(head_type: int, vocabulary: int = gguf_blocks.VOCABULARY):
    """A dense Qwen3.8-27B GGUF's header and tensor table, stored blocks as Q8_0; no data."""

    from types import SimpleNamespace

    from tools.convert.sources.gguf import TYPE_IDS, TensorInfo

    tensors, offset = {}, 0
    for name, (shape, kind) in gguf_blocks.expected_tensors(False, vocabulary).items():
        kinds = (kind,) if isinstance(kind, str) else kind
        type_id = (head_type if name == "output.weight"
                   else TYPE_Q8_0 if "blocks" in kinds else TYPE_IDS[kinds[0]])
        tensors[name] = TensorInfo(name, shape, type_id, offset)
        offset += tensors[name].nbytes
    kv = gguf_blocks.QWEN3_8_27B.header() | {"qwen35.block_count": gguf_blocks.QWEN3_8_27B.layers}
    return SimpleNamespace(path="header.gguf", kv=kv, tensors=tensors, truncated=lambda: False)


def test_every_matrix_may_be_stored_blocks_or_floating_words():
    from tools.convert.sources.gguf import TYPE_BF16, TYPE_F16, TYPE_F32

    for stored in (TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32):
        gguf_blocks.validate(_header(stored))
    table = _header(TYPE_BF16)
    for name in ("token_embd.weight", "blk.0.ssm_out.weight", "blk.3.attn_q.weight",
                 "blk.0.ssm_alpha.weight"):
        info = table.tensors[name]
        table.tensors[name] = type(info)(info.name, info.shape, TYPE_BF16, info.offset)
    gguf_blocks.validate(table)
    info = table.tensors["output_norm.weight"]
    table.tensors["output_norm.weight"] = type(info)(info.name, info.shape, TYPE_BF16, info.offset)
    with pytest.raises(ValueError, match="output_norm.weight is BF16"):
        gguf_blocks.validate(table)


def test_a_bf16_gdn_output_returns_to_the_logical_input_order(tmp_path):
    # ssm_out stores its columns tiled over the value heads; blocks carry that order to their Use,
    # BF16 values are stored in the logical order.
    from tools.convert.sources.gguf import TYPE_BF16

    order = gguf_blocks.tiled_input_columns()
    words = np.random.default_rng(3).integers(0, 0x7F80, size=(2, order.size), dtype=np.uint16)
    path = tmp_path / "output.gguf"
    write_gguf(path, {"general.architecture": "qwen35"},
               [("blk.0.ssm_out.weight", words.shape, TYPE_BF16, words.tobytes())])
    with GGUFFile(path) as gguf:
        source = gguf_blocks.block_source(gguf, "blk.0.ssm_out.weight", words.shape,
                                          gguf_blocks.rows(), order)
        assert source.read_encoded is None
        got = source.rows(0, 2).view(torch.int16).numpy().view(np.uint16)
    logical = np.empty_like(words)
    logical[:, order] = words
    assert np.array_equal(got, logical)


def test_a_condensed_token_table_is_read_at_its_own_rows():
    # A pruned vocabulary keeps fewer token rows; the head must have the same rows as the table.
    from tools.convert.sources.gguf import TYPE_BF16

    condensed = _header(TYPE_Q8_0, 141141)
    assert gguf_blocks.stored_vocabulary(condensed) == 141141
    gguf_blocks.validate(condensed)
    gguf_blocks.validate(_header(TYPE_BF16, 141141))
    info = condensed.tensors["output.weight"]
    condensed.tensors["output.weight"] = type(info)(
        info.name, (gguf_blocks.VOCABULARY, info.shape[1]), info.type_id, info.offset
    )
    wrong_rows = r"output.weight is Q8_0 \(248320, 5120\), expected \(141141"
    with pytest.raises(ValueError, match=wrong_rows):
        gguf_blocks.validate(condensed)
    assert [gguf_blocks.padded_rows(n) for n in (1, 128, 129, 141141, 248320)] == [
        128, 128, 256, 141184, 248320
    ]


def test_rows_past_the_stored_ones_are_zero_blocks(tmp_path):
    # A table padded to whole 128-row tiles: stored rows byte for byte, then all-zero blocks, whose
    # zero scale decodes every value to zero, in reads that start before, at or after the boundary.
    path, blocks = _q8_0_file(tmp_path, 6, 64, 14)
    stored = blocks.reshape(6, -1)
    with GGUFFile(path) as gguf:
        source = gguf_blocks.block_source(
            gguf, "w", (128, 64), lambda b, e: np.arange(b, e), stored_rows=6
        )
        assert source.shape == (128, 64)
        across = source.read_encoded(4, 10).codes.numpy()
        assert np.array_equal(across[:2], stored[4:6]) and not across[2:].any()
        assert not source.read_encoded(100, 128).codes.numpy().any()
        assert np.array_equal(source.read_encoded(0, 6).codes.numpy(), stored)
        padding = source.read_encoded(6, 8).codes.numpy().reshape(2, 2, 34)
        assert not _q8_0_values(padding).any()
        values = source.rows(4, 10).numpy()
        assert np.array_equal(values[:2], _q8_0_values(blocks[4:6])) and not values[2:].any()
        assert not source.rows(120, 128).numpy().any()
        with pytest.raises(ValueError, match="7 stored rows do not fit 6 logical rows"):
            gguf_blocks.block_source(
                gguf, "w", (6, 64), lambda b, e: np.arange(b, e), stored_rows=7
            )


def _vocabulary_model(vocab_size: int, tokens: list[str], components=("text",)):
    """What check_vocabulary reads of a Model: its config, components, token count and tokenizer."""

    import json
    from types import SimpleNamespace

    tokenizer = {"model": {"vocab": {t: i for i, t in enumerate(tokens[:-1])}},
                 "added_tokens": [{"id": len(tokens) - 1, "content": tokens[-1], "special": True}]}
    return SimpleNamespace(
        config={"vocab_size": vocab_size},
        components={name: {} for name in components},
        token_count=len(tokens),
        resources={"resource/text/tokenizer.json": json.dumps(tokenizer).encode()},
    )


def test_the_model_resources_must_describe_the_token_table():
    from types import SimpleNamespace

    stored = ["a", "b", "ab", "<|im_end|>", "[PAD4]", "[PAD5]"]
    gguf = SimpleNamespace(path="condensed.gguf", kv={"tokenizer.ggml.tokens": stored})
    tokens = stored[:4]
    # The official table needs the official vocab_size, and nothing else of the tokenizer.
    gguf_blocks.check_vocabulary(_vocabulary_model(248320, tokens), gguf, 248320)
    with pytest.raises(ValueError, match="declares vocab_size 128$"):
        gguf_blocks.check_vocabulary(_vocabulary_model(128, tokens), gguf, 248320)
    # A condensed one: the padded row count, a tokenizer within the rows and in the GGUF's order.
    gguf_blocks.check_vocabulary(_vocabulary_model(128, tokens), gguf, 6)
    gguf_blocks.check_vocabulary(_vocabulary_model(128, tokens, ("text", "mtp")), gguf, 6)
    with pytest.raises(ValueError, match="declares vocab_size 6; write the --model directory"):
        gguf_blocks.check_vocabulary(_vocabulary_model(6, tokens), gguf, 6)
    with pytest.raises(ValueError, match="the dflash2 drafter predicts the official 248320-row"):
        gguf_blocks.check_vocabulary(
            _vocabulary_model(128, tokens, ("text", "mtp", "dflash2")), gguf, 6
        )
    with pytest.raises(ValueError, match="the tokenizer has 7 tokens, the GGUF 6 rows"):
        gguf_blocks.check_vocabulary(_vocabulary_model(128, stored + ["x"]), gguf, 6)
    with pytest.raises(ValueError, match=r"2 tokenizer tokens differ .* first id 1: 'ab' in "
                                         r"tokenizer.json, 'b' in the GGUF"):
        reordered = _vocabulary_model(128, ["a", "ab", "b", "<|im_end|>"])
        gguf_blocks.check_vocabulary(reordered, gguf, 6)


def test_a_bf16_output_head_keeps_its_exact_words(tmp_path):
    from tools.artifact.reader import Artifact
    from tools.convert.model import Model, Parameter
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.gguf import TYPE_BF16

    rows, columns = 6, 64
    words = np.random.default_rng(12).integers(0, 1 << 16, size=(rows, columns), dtype=np.uint16)
    words[0, :3] = (0x7F80, 0xFFC1, 0x8000)  # inf, a NaN payload and -0 pass unchanged
    path = tmp_path / "head.gguf"
    write_gguf(path, {"general.architecture": "qwen35"},
               [("output.weight", (rows, columns), TYPE_BF16, words.tobytes())])
    inputs = ("text/final_hidden", "mtp/final_hidden")
    # The head gains zero rows up to a whole 128-row tile, as a condensed vocabulary's does.
    padded = gguf_blocks.padded_rows(rows)
    with GGUFFile(path) as gguf:
        source = gguf_blocks.head_source(gguf)
        assert source.read_encoded is None
        assert source.shape == (padded, columns)
        assert np.array_equal(source.rows(2, 4).view(torch.int16).numpy().view(np.uint16),
                              words[2:4])
        across = source.rows(4, 9).view(torch.int16).numpy().view(np.uint16)
        assert np.array_equal(across[:2], words[4:6]) and not across[2:].any()
        model = Model({"text": {"config": {}}})
        model.add(Parameter("text/output_head", (padded, columns), source, inputs=inputs))
        recipe = Recipe(model)
        assert gguf_blocks.assign_matrix(recipe, "text/output_head", source, "AllowA8") == "bf16"
        convert(model, recipe, tmp_path / "head.ninfer", device="cpu", rows_per_chunk=4)
    with Artifact(tmp_path / "head.ninfer") as artifact:
        obj = artifact.object(artifact.directory.bindings["text/output_head"]["object"])
        assert obj.format == "bf16"
        zero_rows = bytes(2 * (padded - rows) * columns)
        assert artifact.read_object(obj.id) == words.tobytes() + zero_rows
        uses = [u for u in artifact.directory.uses if u["parameter"] == "text/output_head"]
        assert sorted(u["input"] for u in uses) == sorted(inputs)
        assert all(u["activation_policy"] == "A16Only" and "auxiliaries" not in u for u in uses)


def test_a_bf16_expert_bank_is_read_by_its_flattened_rows(tmp_path):
    from tools.convert.sources.gguf import TYPE_BF16

    experts, rows, columns = 3, 4, 16
    words = np.random.default_rng(7).integers(0, 1 << 16, size=(experts, rows, columns),
                                              dtype=np.uint16)
    path = tmp_path / "bank.gguf"
    write_gguf(path, {"general.architecture": "inkling2"},
               [("blk.0.ffn_gate_up_exps.weight", (experts, rows, columns), TYPE_BF16,
                 words.tobytes())])
    flat = words.reshape(experts * rows, columns)
    with GGUFFile(path) as gguf:
        source = gguf_blocks.matrix_source(gguf, "blk.0.ffn_gate_up_exps.weight",
                                           (experts * rows, columns))
        assert source.read_encoded is None
        # A run across two experts' matrices, then the last expert's rows.
        for first, last in ((2, 7), (8, 12)):
            got = source.rows(first, last).view(torch.int16).numpy().view(np.uint16)
            assert np.array_equal(got, flat[first:last])
        with pytest.raises(ValueError, match="rows x columns"):
            gguf_blocks.matrix_source(gguf, "blk.0.ffn_gate_up_exps.weight", (experts, columns))


def test_a_block_output_head_stays_stored_blocks(tmp_path):
    path, blocks = _q8_0_file(tmp_path, 4, 64, 13, "output.weight")
    with GGUFFile(path) as gguf:
        rows = gguf_blocks.head_source(gguf).read_encoded(0, 4)
    assert rows.format == "gguf_q8_0" and rows.input_columns is None
    assert torch.equal(rows.codes, torch.from_numpy(blocks.reshape(4, -1)))


def _mxfp4_values(blocks: np.ndarray) -> np.ndarray:
    """Independent ggml MXFP4 dequantization (ggml-quants.c): an E8M0 byte e, then value j is
    kvalues_mxfp4[code] * 2^(e - 128), the code the low nibble of byte j for j < 16, else the high
    nibble of byte j - 16."""

    kvalues = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
    out = np.empty((blocks.shape[0], blocks.shape[1] * 32), dtype=np.float64)
    for r, row in enumerate(blocks):
        for b, block in enumerate(row):
            scale = 2.0 ** (int(block[0]) - 128)
            for j in range(16):
                out[r, b * 32 + j] = kvalues[block[1 + j] & 15] * scale
                out[r, b * 32 + 16 + j] = kvalues[block[1 + j] >> 4] * scale
    return out


def test_mxfp4_blocks_become_q8_0_blocks_of_the_same_values():
    generator = np.random.default_rng(39)
    blocks = generator.integers(0, 256, size=(3, 4, 17), dtype=np.uint8)
    blocks[..., 0] = generator.integers(104, 144, size=(3, 4))
    blocks[0, 0, 0], blocks[0, 1, 0] = 104, 143  # 2^-24 and 2^15, the binary16 ends
    q8 = gguf_blocks.mxfp4_as_q8_0(blocks.reshape(3, -1))
    assert q8.shape == (3, 4 * 34)
    np.testing.assert_array_equal(_q8_0_values(q8.reshape(3, 4, 34)), _mxfp4_values(blocks))
    np.testing.assert_array_equal(gguf_blocks.dequantize_mxfp4(blocks.reshape(3, -1)), _mxfp4_values(blocks))


def test_q8_0_codes_round_halves_away_from_zero_and_nothing_below_them():
    # amax 127 makes d = 1, so the codes are the rounded values.
    below = np.nextafter(np.float32(0.5), np.float32(0))
    values = np.zeros((1, 32), dtype=np.float32)
    values[0, :8] = [127, below, -below, 0.5, -0.5, 2.5, -2.5, 126.49999]
    codes = gguf_blocks.quantize_q8_0(values)[0, 2:].view(np.int8)
    assert codes[:8].tolist() == [127, 0, 0, 1, -1, 3, -3, 126]
    assert not codes[8:].any()


@pytest.mark.parametrize("exponent", [103, 144])
def test_an_mxfp4_scale_outside_binary16_is_refused(exponent):
    blocks = np.zeros((1, 17), dtype=np.uint8)
    blocks[0, 0] = exponent
    with pytest.raises(ValueError, match="leave binary16"):
        gguf_blocks.mxfp4_as_q8_0(blocks)


def test_a_rotated_token_table_names_its_recipe():
    # Ternary Bonsai also rotates the token table, whose rows bonsai2_27b_ternary restores.
    gguf = _header(TYPE_Q8_0)
    gguf.kv |= {"prism.hadamard.inverse_weight_names": ["token_embd.weight"]}
    with pytest.raises(ValueError, match="bonsai2_27b_ternary"):
        gguf_blocks.validate(gguf)


def test_a_rotated_text_tower_rotates_every_projection():
    # Loyal 6GB: 400 TQ1_0 matrices, the head and the token table in plain k-quant blocks, and a
    # block count that includes an MTP block the file does not hold.
    from dataclasses import replace

    from tools.convert.rotated_gguf import HEADER
    from tools.convert.sources.gguf import TYPE_BF16, TYPE_TQ1_0

    gguf = _header(TYPE_Q8_0)
    names = [name for name in gguf.tensors if name.startswith("blk.") and name.endswith((
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "attn_q.weight", "attn_k.weight",
        "attn_v.weight", "attn_output.weight", "attn_qkv.weight", "attn_gate.weight",
        "ssm_out.weight"))]
    assert len(names) == 400
    for name in names:
        gguf.tensors[name] = replace(gguf.tensors[name], type_id=TYPE_TQ1_0)
    gguf.info = gguf.tensors.__getitem__
    gguf.stored_type = lambda name: gguf.tensors[name].type_id
    widths = [5120, 6144, 17408]
    gguf.kv |= HEADER | {
        "prism.hadamard.version": 1, "prism.hadamard.block_size": 1024,
        "qwen35.block_count": gguf_blocks.QWEN3_8_27B.layers + 1, "qwen35.nextn_predict_layers": 1,
        "prism.hadamard.sign_mode": "explicit-post", "prism.hadamard.weight_names": names,
        "prism.hadamard.sign_widths": widths, "prism.hadamard.gdn_v_grouped": True,
        "prism.hadamard.sign_values": [-1] * sum(widths)}
    rotation = gguf_blocks.text_rotation(gguf)
    assert sorted(rotation.signs) == sorted(rotation.folded) == widths
    assert all(bool((signs == 1).all()) for signs in rotation.signs.values())
    for change in ({"prism.hadamard.weight_names": names[1:]},
                   {"prism.hadamard.weight_names": names + ["blk.0.ssm_alpha.weight"]},
                   {"prism.hadamard.gdn_v_grouped": False}):
        gguf.kv |= change
        with pytest.raises(ValueError):
            gguf_blocks.text_rotation(gguf)
        gguf.kv |= {"prism.hadamard.weight_names": names, "prism.hadamard.gdn_v_grouped": True}
    gguf.kv |= {"prism.hadamard.weight_names": names + ["output.weight"],
                "prism.hadamard.sign_mode": "identity"}
    assert "output.weight" in gguf_blocks.text_rotation(gguf).names
    gate = gguf.tensors["blk.3.ffn_gate.weight"]
    gguf.tensors["blk.3.ffn_gate.weight"] = replace(gate, type_id=TYPE_BF16)
    with pytest.raises(ValueError, match="blk.3.ffn_up.weight of one type"):
        gguf_blocks.text_rotation(gguf)
    gguf.tensors["blk.3.ffn_gate.weight"] = gate
    # With one value head a key head the tiled order is the grouped one (the 2B).
    del gguf.kv["prism.hadamard.gdn_v_grouped"]
    gguf_blocks.text_rotation(gguf, replace(gguf_blocks.QWEN3_8_27B, gdn_value_heads=16))


def test_a_block_count_may_include_the_absent_mtp_block():
    gguf = _header(TYPE_Q8_0)
    gguf_blocks.validate(gguf)
    gguf.kv |= {"qwen35.block_count": gguf_blocks.QWEN3_8_27B.layers + 1}
    with pytest.raises(ValueError, match="65 blocks"):
        gguf_blocks.validate(gguf)
    gguf.kv |= {"qwen35.nextn_predict_layers": 1}
    gguf_blocks.validate(gguf)


def test_rotated_and_trellis_matrices_stay_with_the_recipes_that_read_them(tmp_path):
    # Every family's recipe reads its matrices here; only a recipe that stores the signs may read a
    # rotated one, and only routed experts have products of trellis blocks.
    path = tmp_path / "gyro.gguf"
    kv = {"general.architecture": "x", "prism.hadamard.weight_names": ["blk.0.ffn_up_exps.weight"]}
    write_gguf(path, kv, [("blk.0.ffn_up_exps.weight", (2, 128), 144, bytes(68)),
                          ("blk.0.ffn_down_exps.weight", (2, 128), 144, bytes(68)),
                          ("blk.0.ffn_up.weight", (2, 128), 144, bytes(68))])
    with GGUFFile(path) as gguf:
        gguf_blocks.matrix_source(gguf, "blk.0.ffn_down_exps.weight", (2, 128))
        gguf_blocks.block_source(gguf, "blk.0.ffn_up_exps.weight", (2, 128), gguf_blocks.rows(),
                                 rotated=True)
        with pytest.raises(ValueError, match="Hadamard"):
            gguf_blocks.matrix_source(gguf, "blk.0.ffn_up_exps.weight", (2, 128))
        with pytest.raises(ValueError, match="outside the routed experts"):
            gguf_blocks.matrix_source(gguf, "blk.0.ffn_up.weight", (2, 128))


def test_nvfp4_blocks_keep_the_values_of_pair_packed_rows():
    """ModelOpt and compressed-tensors pack value 2 i and 2 i + 1 into byte i; a ggml block packs
    value j and j + 8 of each 16. The re-laid rows decode to the same code times scale."""
    from tools.convert.gguf_blocks import dequantize_nvfp4, nvfp4_blocks

    rng = np.random.default_rng(5)
    rows, k = 3, 192
    codes = rng.integers(0, 256, (rows, k // 2), dtype=np.uint8)
    scales = rng.integers(0, 0x7F, (rows, k // 16), dtype=np.uint8)
    blocks = nvfp4_blocks(codes, scales)
    assert blocks.shape == (rows, k // 64 * 36) and blocks.dtype == np.uint8
    e2m1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)
    exponent, mantissa = (scales >> 3) & 15, (scales & 7).astype(np.float64)
    e4m3 = np.where(exponent == 0, mantissa * 2.0 ** -9,
                    (1 + mantissa / 8) * 2.0 ** (exponent.astype(np.float64) - 7))
    nibbles = np.stack((codes & 15, codes >> 4), axis=-1).reshape(rows, k)
    expected = e2m1[nibbles] * np.repeat(e4m3, 16, axis=1)
    assert np.array_equal(dequantize_nvfp4(blocks).astype(np.float64), expected)
    # The block keeps the source's bytes: four scales, then value j | value j + 8 << 4.
    assert np.array_equal(blocks[:, :4], scales[:, :4])
    assert blocks[0, 4] == nibbles[0, 0] | nibbles[0, 8] << 4
    for bad in (0x80, 0x7F):
        refused = scales.copy()
        refused[1, 2] = bad
        with pytest.raises(ValueError, match="nonnegative finite E4M3"):
            nvfp4_blocks(codes, refused)
    with pytest.raises(ValueError, match="multiple of 64"):
        nvfp4_blocks(codes[:, :8], scales[:, :1])


def _q4_0_reference(values: np.ndarray) -> bytes:
    """ggml quantize_row_q4_0_ref, value by value in FP32."""

    out = bytearray()
    for block in np.asarray(values, dtype=np.float32).reshape(-1, 32):
        amax, m = np.float32(0.0), np.float32(0.0)
        for v in block:
            if amax < abs(v):
                amax, m = abs(v), v
        d = np.float32(m / np.float32(-8.0))
        inverse = np.float32(1.0) / d if d != 0 else np.float32(0.0)
        out += np.float16(d).tobytes()
        for j in range(16):
            low = min(15, int(np.float32(block[j] * inverse) + np.float32(8.5)))
            high = min(15, int(np.float32(block[j + 16] * inverse) + np.float32(8.5)))
            out.append(low | (high << 4))
    return bytes(out)


def test_q4_0_blocks_are_ggml_reference_quantization():
    rng = np.random.default_rng(7)
    values = rng.standard_normal((3, 96)).astype(np.float32) * np.float32(0.02)
    values[1, :32] = 0.0
    values[2, 32:64] = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    values[2, 64:96] = 0.5
    values[2, 70] = -0.75
    values[2, 80] = 0.75
    encoded = gguf_blocks.quantize_q4_0(values)
    assert encoded.shape == (3, 3 * 18)
    for row in range(3):
        assert encoded[row].tobytes() == _q4_0_reference(values[row])
    decoded = gguf_blocks.dequantize_q4_0(encoded)
    d = np.abs(encoded.reshape(3, 3, 18)[..., :2].copy().view("<f2").astype(np.float32))[..., 0]
    error = np.abs(decoded - values).reshape(3, 3, 32).max(axis=-1)
    # Within half a step, or one step for a value of the other sign that the top code clips, plus
    # the binary16 rounding of d over up to eight steps.
    assert np.all(error <= d * np.float32(1.0 + 1.0 / 128))
    assert decoded[2, 70] == np.float32(-0.75) and decoded[2, 80] == np.float32(0.65625)


def test_padded_shapes_are_read(tmp_path):
    # DealignAI's Qwen4 GGUFs pad MTP matrices and norms to four dimensions and embed a Q5_1 table:
    # the reader drops outer dimensions of 1 past two, reads Q4_1/Q5_1 tensors, and keeps a
    # two-dimensional one-row matrix as stored.
    rng = np.random.default_rng(5)
    matrix = rng.integers(0, 2**16, size=(3, 64), dtype=np.uint16)
    vector = rng.standard_normal(64).astype(np.float32)
    row = rng.standard_normal((1, 64)).astype(np.float32)
    q5_1 = rng.integers(0, 256, size=(2, 2 * 24), dtype=np.uint8)
    q4_1 = rng.integers(0, 256, size=(2, 2 * 20), dtype=np.uint8)
    path = tmp_path / "padded.gguf"
    write_gguf(path, {"general.architecture": "test"}, [
        ("matrix", (1, 1, 3, 64), 30, matrix.tobytes()),
        ("vector", (1, 1, 1, 64), 0, vector.tobytes()),
        ("row", (1, 64), 0, row.tobytes()),
        ("q5_1", (2, 64), 7, q5_1.tobytes()),
        ("q4_1", (1, 2, 64), 3, q4_1.tobytes()),
    ])
    with GGUFFile(path) as source:
        shapes = {name: info.shape for name, info in source.tensors.items()}
        assert shapes == {"matrix": (3, 64), "vector": (64,), "row": (1, 64),
                          "q5_1": (2, 64), "q4_1": (2, 64)}
        assert source.tensors["q5_1"].type_name == "Q5_1"
        assert source.tensors["q5_1"].nbytes == q5_1.nbytes
        assert not source.truncated()
        assert np.array_equal(source.read_bf16_words("matrix"), matrix)
        assert np.array_equal(source.read_bf16_words("matrix", 1, 3), matrix[1:3])
        assert np.array_equal(source.read_direct("vector"), vector)
        assert np.array_equal(source.read_direct("row"), row)
        assert bytes(source.tensor_bytes("q5_1")) == q5_1.tobytes()


def test_q1_0_values_are_ggml_dequantization():
    # dequantize_row_q1_0: d where bit j % 8 of byte j / 8 is set, -d where it is clear.
    rng = np.random.default_rng(41)
    blocks = rng.integers(0, 256, size=(3, 2, 18), dtype=np.uint8)
    blocks[..., :2] = rng.uniform(-0.1, 0.1, size=(3, 2, 1)).astype("<f2").view(np.uint8)
    want = [[(1 if block[2 + j // 8] >> (j % 8) & 1 else -1) * np.float32(block[:2].copy().view("<f2")[0])
             for block in row for j in range(128)] for row in blocks]
    got = gguf_blocks.dequantize_blocks(41, blocks.reshape(3, -1)).numpy()
    assert np.array_equal(got, np.array(want, dtype=np.float32))


def _small_model(root, *, value_heads: int, tied: bool, own_head: bool):
    """A four-layer dense Qwen3.5 checkpoint's configuration and tokenizer, and a GGUF of it with an
    MTP block, in llama.cpp's tensor order; returns the GGUF's matrices by name."""

    import json

    from safetensors.torch import save_file

    hidden, inner, rows, heads, dim, keys, lanes = 256, 512, 128, 4, 64, 2, 32
    config = {
        "architectures": ["Qwen3_5ForCausalLM"], "hidden_size": hidden, "vocab_size": rows,
        "num_hidden_layers": 4, "max_position_embeddings": 128, "num_attention_heads": heads,
        "num_key_value_heads": 2, "head_dim": dim, "intermediate_size": inner,
        "tie_word_embeddings": tied, "rope_parameters": {"mrope_section": [3, 3, 2]},
        "linear_num_key_heads": keys, "linear_key_head_dim": lanes,
        "linear_num_value_heads": value_heads, "linear_value_head_dim": lanes,
        "linear_conv_kernel_dim": 4,
    }
    root.mkdir()
    save_file({"unused": torch.zeros(1)}, root / "model.safetensors")
    for name, value in {"config.json": config, "tokenizer_config.json": {}, "generation_config.json": {},
                        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(100)}}}}.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")

    values, channels = value_heads * lanes, (2 * keys + value_heads) * lanes
    matrices = {"token_embd.weight": (rows, hidden)}
    vectors = {"output_norm.weight": (hidden,)}
    if own_head:
        matrices["output.weight"] = (rows, hidden)
    for block in range(5):
        p = f"blk.{block}."
        vectors |= {p + "attn_norm.weight": (hidden,), p + "post_attention_norm.weight": (hidden,)}
        matrices |= {p + "ffn_gate.weight": (inner, hidden), p + "ffn_up.weight": (inner, hidden),
                     p + "ffn_down.weight": (hidden, inner)}
        if block >= 3:
            matrices |= {p + "attn_q.weight": (2 * heads * dim, hidden), p + "attn_k.weight": (2 * dim, hidden),
                         p + "attn_v.weight": (2 * dim, hidden), p + "attn_output.weight": (hidden, heads * dim)}
            vectors |= {p + "attn_q_norm.weight": (dim,), p + "attn_k_norm.weight": (dim,)}
        else:
            matrices |= {p + "attn_qkv.weight": (channels, hidden), p + "attn_gate.weight": (values, hidden),
                         p + "ssm_out.weight": (hidden, values), p + "ssm_alpha.weight": (value_heads, hidden),
                         p + "ssm_beta.weight": (value_heads, hidden)}
            vectors |= {p + "ssm_a": (value_heads,), p + "ssm_dt.bias": (value_heads,),
                        p + "ssm_conv1d.weight": (channels, 4), p + "ssm_norm.weight": (lanes,)}
    matrices["blk.4.nextn.eh_proj.weight"] = (hidden, 2 * hidden)
    vectors |= {f"blk.4.nextn.{name}.weight": (hidden,) for name in ("enorm", "hnorm", "shared_head_norm")}

    rng, stored, tensors = np.random.default_rng(17), {}, []
    for name, (n, k) in matrices.items():
        blocks = rng.integers(0, 256, size=(n, k // 32, 34), dtype=np.uint8)
        blocks[..., :2] = rng.uniform(0.01, 0.02, size=(n, k // 32, 1)).astype("<f2").view(np.uint8)
        stored[name] = blocks.reshape(n, -1)
        tensors.append((name, (n, k), TYPE_Q8_0, blocks.tobytes()))
    for name, shape in vectors.items():
        stored[name] = -rng.uniform(1, 2, size=shape).astype("<f4")
        tensors.append((name, shape, 0, stored[name].tobytes()))
    p = "qwen35."
    write_gguf(root / "model.gguf", {
        "general.architecture": "qwen35", p + "embedding_length": hidden, p + "feed_forward_length": inner,
        p + "attention.head_count": heads, p + "attention.head_count_kv": 2, p + "attention.key_length": dim,
        p + "attention.value_length": dim, p + "ssm.conv_kernel": 4, p + "ssm.state_size": lanes,
        p + "ssm.group_count": keys, p + "ssm.time_step_rank": value_heads, p + "ssm.inner_size": values,
        p + "full_attention_interval": 4, p + "block_count": 5, p + "nextn_predict_layers": 1,
        "tokenizer.ggml.tokens": [str(i) for i in range(rows)]}, tensors)
    return stored


def _convert_small(root):
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.qwen3_5 import build_model
    from tools.convert.recipe import Recipe
    from tools.convert.sources.safetensors import SafetensorsSource

    with SafetensorsSource(root) as base, GGUFFile(root / "model.gguf") as gguf:
        model = build_model(base, components=("text", "mtp"))
        recipe = Recipe(model)
        gguf_blocks.qwen3_8_27b_gguf(model, recipe, {"base": base, "gguf": gguf})
        convert(model, recipe, root / "model.ninfer", device="cpu")
    return Artifact(root / "model.ninfer")


@pytest.mark.parametrize("value_heads, tied, own_head",
                         [(4, False, True), (4, True, False), (2, True, False), (6, True, True)])
def test_the_block_recipe_takes_its_sizes_from_the_model(tmp_path, value_heads, tied, own_head):
    from tools.artifact.schema import binding_parts

    stored = _small_model(tmp_path / "small", value_heads=value_heads, tied=tied, own_head=own_head)
    with _convert_small(tmp_path / "small") as artifact:
        def parts(name):
            return binding_parts(artifact.directory.bindings[name], artifact.by_id)

        def blocks(name):
            rows = []
            for part in parts(name):
                obj = artifact.object(part[0])
                assert obj.format == "gguf_q8_0"
                raw = np.frombuffer(artifact.read_object(obj.id), np.uint8).reshape(obj.shape[0], -1)
                rows.append(raw[part[1] // obj.shape[1]:part[2] // obj.shape[1]])
            return np.concatenate(rows)

        def direct(name):
            obj = artifact.object(parts(name)[0][0])
            return np.frombuffer(artifact.read_object(obj.id), "<f4" if obj.format == "fp32" else "<u2")

        # llama.cpp stores the value heads as (r, k) for value head r of key head k.
        order = [r * 2 + k for k in range(2) for r in range(value_heads // 2)]
        rows = np.concatenate([np.arange(32) + 32 * head for head in order])
        table, head = parts("text/token_embedding"), parts("text/output_head")
        assert (table[0][0] == head[0][0]) == (not own_head)
        assert np.array_equal(blocks("text/output_head"),
                              stored["output.weight" if own_head else "token_embd.weight"])
        assert np.array_equal(blocks("text/token_embedding"), stored["token_embd.weight"])
        for layer in range(3):
            g, n = f"blk.{layer}.", f"text/layers/{layer}/gdn/"
            qkv = stored[g + "attn_qkv.weight"]
            assert np.array_equal(blocks(n + "query"), qkv[:64])
            assert np.array_equal(blocks(n + "key"), qkv[64:128])
            assert np.array_equal(blocks(n + "value"), qkv[128:][rows])
            assert np.array_equal(blocks(n + "z"), stored[g + "attn_gate.weight"][rows])
            assert np.array_equal(blocks(n + "output"), stored[g + "ssm_out.weight"])
            gather = _gather(artifact, n + "output")
            if value_heads == 2:
                assert gather is None
            else:
                assert np.array_equal(gather[rows], np.arange(len(rows)))
            assert np.allclose(np.exp(direct(n + "a_log")), -stored[g + "ssm_a"][order])
            assert np.array_equal(direct(n + "dt_bias"), stored[g + "ssm_dt.bias"][order])
        for g, a in (("blk.3.", "text/layers/3/attention/"), ("blk.4.", "mtp/layers/0/attention/")):
            joined = stored[g + "attn_q.weight"].reshape(4, 2, 64, -1)
            assert np.array_equal(blocks(a + "query"), joined[:, 0].reshape(256, -1))
            assert np.array_equal(blocks(a + "gate"), joined[:, 1].reshape(256, -1))
            assert np.array_equal(blocks(a + "key"), stored[g + "attn_k.weight"])
        assert np.array_equal(blocks("mtp/input_projection"), stored["blk.4.nextn.eh_proj.weight"])
        uses = {(u["parameter"], u["input"]): u["activation_policy"] for u in artifact.directory.uses}
        assert uses["text/output_head", "text/final_hidden"] == "AllowA8"
        assert uses["text/output_head", "mtp/final_hidden"] == "AllowA8"


def test_the_block_recipe_names_what_differs_from_the_model(tmp_path):
    import json

    _small_model(tmp_path / "small", value_heads=4, tied=False, own_head=False)
    with pytest.raises(ValueError, match="output.weight is missing"):
        _convert_small(tmp_path / "small")
    path = tmp_path / "small/config.json"
    config = json.loads(path.read_text())
    for change, message in (({"intermediate_size": 768}, "feed_forward_length = 512, but the --model"),
                            ({"num_hidden_layers": 8}, "5 blocks, expected 8"),
                            ({"layer_types": ["full_attention"] * 4}, "every three"),
                            ({"linear_key_head_dim": 16}, "equal GDN key and value")):
        path.write_text(json.dumps(config | {"tie_word_embeddings": True} | change))
        with pytest.raises(ValueError, match=message):
            _convert_small(tmp_path / "small")


def test_muse_trits_preserve_two_log_scales_and_all_subgroup_gains(tmp_path):
    from tools.convert.sources.gguf import TYPE_TQ1_G

    # Encode ordinary base-three integers. The first 48 bytes carry five
    # digits each, the final four carry four, all most significant first.
    rng = np.random.default_rng(413)
    trits = rng.integers(0, 3, (6, 256), dtype=np.int32)
    parts = []
    for lo, hi, count in ((0, 160, 5), (160, 240, 5), (240, 256, 4)):
        words = trits[:, lo:hi].reshape(6, count, -1)
        code = sum(words[:, i] * 3 ** (count - i - 1) for i in range(count))
        parts.append((code * 256 + 3**count - 1) // 3**count)
    parts += [np.full((6, 4), 0xe4), np.array([[0, 255], [128, 104], [23, 45]] * 2)]
    raw = np.concatenate(parts, axis=1).astype(np.uint8).reshape(3, 116)
    path = tmp_path / "blocks.gguf"
    write_gguf(path, {"general.architecture": "muse-glimmer"}, [("w", (3, 512), 144, raw.tobytes())])
    with GGUFFile(path) as gguf:
        assert gguf.info("w").type_id == TYPE_TQ1_G
        rows = gguf_blocks.block_source(gguf, "w", (3, 512), lambda b, e: np.arange(b, e))
        assert rows.read_encoded(0, 3).format == "gguf_tq1_g"
        assert gguf.tensor_bytes("w").tobytes() == raw.tobytes()
        expected = (trits - 1).astype(np.float32)
        for i in range(256):
            gain = np.float32((.62, .86, 1.12, 1.48)[i // 16 % 4])
            scale = np.float32(2. ** ((parts[-1][:, i // 128] - 128) / 24))
            expected[:, i] *= gain * scale
        np.testing.assert_array_equal(rows.values().numpy(), expected.ravel())
    write_gguf(path, {"general.architecture": "qwen35moe"}, [("w", (3, 512), 144, bytes(408))])
    with GGUFFile(path) as gguf:
        assert gguf.info("w").type_name == "TQ2_T"


def _digit(byte: int, base: int, place: int, fraction: int = 0) -> int:
    """Digit `place` of a byte that holds a fraction of 256 in base `base`."""

    return (byte * base**place % 256) * base // 256


def _trit(part_qs, part_qh, value: int) -> int:
    """Digit 0 .. 2 of one value of a 128-value group, as the fork's ggml-common.h describes it."""

    c, i, k = value // 32, value % 32 // 4, value % 4
    if i <= 4:
        return _digit(int(part_qs[4 * c + k]), 3, i)
    if i <= 6:
        return _digit(int(part_qs[16 + 2 * c + i - 5]), 3, k)
    if k < 2:
        return _digit(int(part_qs[16 + 2 * c + k]), 3, 4)
    return _digit(int(part_qh[c // 2]), 3, 2 * (c % 2) + k - 2)


def _trit_bytes(rng, shape: tuple[int, ...], digits: int) -> np.ndarray:
    """Bytes a writer makes of `digits` base-3 digits: ceil(256 q / 3^digits)."""

    q = rng.integers(0, 3**digits, size=shape)
    return ((q * 256 + 3**digits - 1) // 3**digits).astype(np.uint8)


def test_t3_2_and_p5_1_values_follow_the_fork_s_layout():
    rng = np.random.default_rng(41)
    t3 = np.concatenate([rng.integers(0, 256, size=(3, 4), dtype=np.uint8),
                         _trit_bytes(rng, (3, 8), 4), _trit_bytes(rng, (3, 96), 5)], axis=1)
    t3[0, 1] = 0
    values = gguf_blocks.dequantize_t3_2(t3.reshape(1, -1)).reshape(3, 512)
    for block in range(3):
        for value in range(512):
            s = value // 128
            trit = _trit(t3[block, 12 + 24 * s:], t3[block, 4 + 2 * s:], value % 128)
            code = int(t3[block, s])
            scale = np.float32(2.0 ** ((code - 328) / 32)) if code else np.float32(0)
            assert values[block, value] == np.float32(trit - 1) * scale

    p5 = np.empty((3, 40), dtype=np.uint8)
    codes = rng.integers(0, 5, size=(3, 4, 8, 4))  # chunk, digit row, lane
    for block in range(3):
        word = 0
        for c in range(4):
            for j in range(4):
                u = [int(x) for x in codes[block, c, :, j]]
                a, b = (-(-(25 * x + 5 * y + z) * 128 // 125) for x, y, z in (u[:3], u[3:6]))
                pair = -(-(5 * u[6] + u[7]) * 32 // 25)
                p5[block, 8 * c + j] = a << 1 | pair & 1
                p5[block, 8 * c + 4 + j] = b << 1 | pair >> 1 & 1
                word |= (pair >> 2) << (12 * c + 3 * j)
        p5[block, 32:38] = np.frombuffer(word.to_bytes(6, "little"), dtype=np.uint8)
    scales = np.array([0.5, -0.0123, 3.0], dtype="<f2")
    p5[:, 38:] = scales.view(np.uint8).reshape(3, 2)
    values = gguf_blocks.dequantize_p5_1(p5.reshape(1, -1)).reshape(3, 128)
    want = (codes.reshape(3, 128) - 2).astype(np.float32) * scales.astype(np.float32)[:, None]
    assert np.array_equal(values, want)


@pytest.mark.parametrize("type_id,parts,size,presented", [(66, 3, 80, 6), (68, 4, 108, 8)])
def test_types_of_27_and_81_levels_keep_their_values(tmp_path, type_id, parts, size, presented):
    rng = np.random.default_rng(43)
    rows, columns = 4, 256
    blocks = np.zeros((rows * columns // 128, size), dtype=np.uint8)
    scales = rng.uniform(-0.1, 0.1, size=len(blocks)).astype("<f2")
    blocks[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    # (five-digit bytes, four-digit bytes) of each part, the most significant first.
    layout = [(4, 2), (28, 52), (56, 54), (80, 104)][:parts]
    want = np.zeros((len(blocks), 128), dtype=np.int64)
    for qs, qh in layout:
        blocks[:, qs:qs + 24] = _trit_bytes(rng, (len(blocks), 24), 5)
        blocks[:, qh:qh + 2] = _trit_bytes(rng, (len(blocks), 2), 4)
        want = want * 3 + np.array([[_trit(block[qs:], block[qh:], value) - 1 for value in range(128)]
                                    for block in blocks])
    path = tmp_path / "levels.gguf"
    write_gguf(path, {"general.architecture": "qwen4moe"},
               [("w", (rows, columns), type_id, blocks.tobytes())])
    with GGUFFile(path) as gguf:
        assert gguf.info("w").type_id == presented and gguf.stored_type("w") == type_id
        stored = gguf.read_blocks("w")
        values = gguf_blocks.dequantize_blocks(presented, stored).numpy().reshape(-1, 128)
        assert np.array_equal(values, want.astype(np.float32) * scales.astype(np.float32)[:, None])
        # A range inside a stored block reads as the same bytes of the whole.
        assert np.array_equal(gguf.read_blocks("w", 1, 3), stored[1:3])
