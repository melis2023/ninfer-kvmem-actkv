"""Dense Qwen4 (Qwen4ForCausalLM) through the Qwen4 adapter: its text and MTP configs and the
parameters of its SwiGLU MLP in the text layers and the MTP block. transformers' Qwen4 has no
PLE. The fixture's geometry is the 27B's as inferred from public code: no checkpoint is
published."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from tools.convert.qwen4_exp import has_ple, is_dense, mtp_config, text_config

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "qwen4"


def _checkpoint():
    return json.loads((_FIXTURES / "config.json").read_text())


def test_text_config_matches_the_artifact_fixture():
    # The C++ parser's test reads the same fixture, so the two stay in step.
    expected = json.loads((_FIXTURES / "text_config.json").read_text())
    assert text_config(_checkpoint()) == expected
    assert is_dense(_checkpoint()) and not has_ple(_checkpoint())
    assert expected["ple_layers"] == [] and "ngram_seed" not in expected


@pytest.mark.parametrize("gate, silu", [("sigmoid", False), ("silu", True), (None, True),
                                         ("absent", True)])
def test_the_gated_deltanet_gate_defaults_to_hidden_act(gate, silu):
    # transformers' Qwen4 gates with output_gate_type or, where it is absent or null, hidden_act.
    source = _checkpoint()
    if gate == "absent":
        del source["text_config"]["output_gate_type"]
    else:
        source["text_config"]["output_gate_type"] = gate
    assert text_config(source)["gdn_gate_silu"] is silu


def test_a_text_only_config_rotates_one_axis():
    source = _checkpoint()
    del source["text_config"]["rope_parameters"]["mrope_section"]
    # 256 * 0.25 / 2 pairs, all on the first section.
    assert text_config(source)["rope_parameters"]["mrope_section"] == [32, 0, 0]


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda t: t.update(num_experts=512), "no MoE"),
        (lambda t: t.update(moe_intermediate_size=640), "no MoE"),
        (lambda t: t.update(output_gate_type="gelu"), "output_gate_type"),
        (lambda t: t.update(mlp_layer_types=["sparse"] * 64), "dense MLPs only"),
        (lambda t: t.update(model_type="qwen4_exp_text"), "model_type"),
        (lambda t: t.pop("intermediate_size"), "intermediate_size"),
        (lambda t: t.update(ple_layer_ids=[1]), "has no PLE"),
        (lambda t: t.update(ple_embed_dim=1024), "has no PLE"),
        (lambda t: t.update(ngram_size=3), "has no PLE"),
        (lambda t: t.update(seed=1234), "has no PLE"),
        (lambda t: t.update(attn_output_gate=False), "attn_output_gate"),
    ],
)
def test_text_config_refuses(edit, message):
    source = deepcopy(_checkpoint())
    edit(source["text_config"])
    with pytest.raises(ValueError, match=message):
        text_config(source)


def test_mtp_config():
    assert mtp_config(_checkpoint()) == {
        "architectures": ["Qwen4MTP"],
        "rope_theta": 10000000.0,
        "intermediate_size": 14336,
    }
    source = _checkpoint()
    source["text_config"]["mtp"]["intermediate_size"] = 7168
    assert mtp_config(source)["intermediate_size"] == 7168
    source["text_config"]["mtp"]["num_experts"] = 8
    with pytest.raises(ValueError, match="has no MoE"):
        mtp_config(source)


def _tiny_config():
    text = {
        "model_type": "qwen4_text",
        "hidden_size": 8,
        "vocab_size": 12,
        "num_hidden_layers": 2,
        "max_position_embeddings": 64,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.5,
                            "mrope_section": [1, 0, 0], "mrope_interleaved": True},
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 2,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 4,
        "intermediate_size": 6,
        "hc_count": 2,
        "hc_lowrank": 3,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 4,
        "indexer_compress_ratio": 4,
        "indexer_budget": 8,
        "eos_token_id": 11,
        "output_gate_type": "sigmoid",
        "mamba_ssm_dtype": "float32",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "mtp": {"num_hidden_layers": 1, "hybrid": True, "layer_types": ["full_attention"],
                "rope_theta": 10000000, "intermediate_size": 10},
    }
    return {"architectures": ["Qwen4ForConditionalGeneration"], "text_config": text}


def _write_source(root: Path, config: dict) -> None:
    from safetensors.torch import save_file

    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    save_file({"model.language_model.layers.0.mlp.up_proj.weight":
               torch.arange(48).float().reshape(6, 8)}, root / "model.safetensors")
    for name, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
    }.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")


def test_build_model_maps_the_dense_mlp(tmp_path):
    from tools.convert.qwen4_exp import build_model
    from tools.convert.sources.safetensors import SafetensorsSource

    root = tmp_path / "source"
    _write_source(root, _tiny_config())
    with SafetensorsSource(root) as source:
        model = build_model(source, components=("text", "mtp"))
        names = set(model.parameters)
        for p in ("text/layers/0/", "text/layers/1/"):
            assert model.parameters[p + "mlp/gate"].shape == (6, 8)
            assert model.parameters[p + "mlp/gate"].inputs == (p + "ffn_input",)
            assert model.parameters[p + "mlp/down"].shape == (8, 6)
            assert model.parameters[p + "mlp/down"].inputs == (p + "mlp/product",)
            assert (p + "mlp/gate", p + "mlp/up") in model.packing_groups
        assert not any("/moe/" in name for name in names)
        up = model.parameters["text/layers/0/mlp/up"]
        assert torch.equal(up.source.values().reshape(6, 8),
                           torch.arange(48).float().reshape(6, 8))
        # The MTP block's MLP, ten rows wide here.
        assert model.parameters["mtp/layer/mlp/up"].shape == (10, 8)
        assert model.parameters["mtp/layer/mlp/down"].inputs == ("mtp/layer/mlp/product",)
        assert model.components["mtp"]["config"] == {
            "architectures": ["Qwen4MTP"], "rope_theta": 10000000.0, "intermediate_size": 10}
        # No PLE, so no n-gram table.
        assert not any("/ple/" in name or name.startswith("ngram/") for name in names)
        assert set(model.components) == {"text", "mtp"}
        assert model.config["architectures"] == ["Qwen4ForCausalLM"]
        with pytest.raises(ValueError, match="no n-gram table"):
            build_model(source, components=("text", "ngram"))
        # The loop adapters update a router and a shared expert; a dense model has neither.
        with pytest.raises(ValueError, match="takes no loop adapter"):
            build_model(source, components=("text", "loop"))


def test_dense_recipe_formats(tmp_path):
    from tools.convert.official_recipes import RECIPES
    from tools.convert.qwen4_exp import build_model
    from tools.convert.recipe import Recipe
    from tools.convert.sources.safetensors import SafetensorsSource

    root = tmp_path / "source"
    config = _tiny_config()
    # HC8 blocks need whole 32-value rows of the hyper-connection matrices.
    config["text_config"].update(hidden_size=32, hc_lowrank=32)
    _write_source(root, config)
    with SafetensorsSource(root) as source:
        model = build_model(source, components=("text", "mtp"))
        recipe = Recipe(model)
        RECIPES["qwen4_dense"](model, recipe, {})
    formats = {name: {s.format for s in selections}
               for name, selections in recipe.selections.items()}
    expected = {
        "text/token_embedding": "q8_g32_fp16", "text/output_head": "q6_g64_fp16",
        "text/layers/0/mlp/gate": "q4_g64_fp16", "text/layers/0/mlp/up": "q4_g64_fp16",
        "text/layers/0/mlp/down": "q5_g64_fp16", "text/layers/0/gdn/query": "q4_g64_fp16",
        "text/layers/0/gdn/output": "q5_g64_fp16", "text/layers/1/attention/key": "q4_g64_fp16",
        "text/layers/1/attention/output": "q5_g64_fp16",
        "text/layers/0/attn_hc/down": "gguf_q8_0", "text/layers/1/mlp_hc/inject": "gguf_q8_0",
        "text/final_mixer/up": "gguf_q8_0", "mtp/layer/attn_hc/up": "gguf_q8_0",
        "mtp/layer/mlp/down": "q8_g32_fp16", "mtp/layer/attention/query": "q8_g32_fp16",
    }
    for name, format in expected.items():
        assert formats[name] == {format}, name
    # Kept as stored.
    for name in ("text/layers/0/attn_hc/norm", "text/layers/1/indexer/query",
                 "text/layers/0/gdn/a_projection", "mtp/fc_hidden"):
        assert formats[name] == {"bf16"}, name
    flash = Recipe(model)
    with pytest.raises(ValueError, match="Flash-Next mathematics"):
        RECIPES["qwen3_8_flash_next"](model, flash, {})


def test_hc8_blocks_decode_within_half_a_step():
    from tools.convert.gguf_blocks import dequantize_q8_0
    from tools.convert.model import Parameter
    from tools.convert.official_recipes import _q8_0_source
    from tools.convert.sources.logical import array_source

    values = (torch.arange(4 * 64).float() * 0.37).sin().reshape(4, 64).bfloat16()
    parameter = Parameter("text/layers/0/attn_hc/down", (4, 64), array_source(values, "hc"),
                          inputs=("text/layers/0/attn_hc/normalized",))
    source = _q8_0_source(parameter)
    rows = source.read_encoded(1, 3)
    assert rows.format == "gguf_q8_0" and tuple(rows.codes.shape) == (2, 2 * 34)
    decoded = torch.from_numpy(dequantize_q8_0(rows.codes.numpy()).reshape(2, 64))
    blocks = values[1:3].float().reshape(2, 2, 32)
    step = blocks.abs().amax(-1, keepdim=True) / 127
    assert ((decoded.reshape(2, 2, 32) - blocks).abs() <= step * 0.5 + 1e-3 * step).all()
    assert torch.equal(source.values(64, 192).reshape(2, 64), decoded)


def test_qwen4_gguf_validates_and_binds_dense_and_35b_a3b(tmp_path):
    import struct
    import numpy as np
    from tools.convert import qwen4_exp_gguf as qg
    from tools.convert.sources.gguf import GGUFFile, TYPE_BF16, TYPE_F32

    def write_gguf(path: Path, kv: dict, tensors: list[tuple[str, tuple[int, ...], int, bytes]]):
        # Minimal GGUF v3 writer supporting string, uint32, bool, and uint32 array metadata.
        def pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
        for k, v in kv.items():
            buf += pack_str(k)
            if isinstance(v, bool):
                buf += struct.pack("<I?", 7, v)
            elif isinstance(v, int):
                buf += struct.pack("<II", 4, v)
            elif isinstance(v, str):
                buf += struct.pack("<I", 8) + pack_str(v)
            elif isinstance(v, list):
                buf += struct.pack("<IIQ", 9, 4, len(v))
                for item in v:
                    buf += struct.pack("<I", item)
            else:
                raise TypeError(v)
        data = bytearray()
        for name, shape, tid, raw in tensors:
            if len(data) % 32:
                data += b"\x00" * (32 - len(data) % 32)
            offset = len(data)
            data += raw
            buf += pack_str(name)
            buf += struct.pack("<I", len(shape))
            for dim in reversed(shape):
                buf += struct.pack("<Q", dim)
            buf += struct.pack("<IQ", tid, offset)
        if len(buf) % 32:
            buf += b"\x00" * (32 - len(buf) % 32)
        buf += data
        path.write_bytes(bytes(buf))

    # 1) Dense Qwen4 GGUF (no PLE, expert_count=0, sigmoid GDN gate, separate attn_q_gate).
    dense_cfg = {
        "architectures": ["Qwen4ForCausalLM"],
        "hidden_size": 32,
        "vocab_size": 16,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "intermediate_size": 64,
        "hc_count": 2,
        "hc_lowrank": 32,
        "indexer_n_heads": 2,
        "indexer_head_dim": 8,
        "indexer_budget": 16,
        "ple_layers": [],
        "gdn_gate_silu": False,
        "eos_token_id": 15,
    }
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 2,
        "qwen4exp.embedding_length": 32,
        "qwen4exp.feed_forward_length": 64,
        "qwen4exp.expert_count": 0,
        "qwen4exp.attention.head_count": 4,
        "qwen4exp.attention.head_count_kv": 1,
        "qwen4exp.attention.key_length": 8,
        "qwen4exp.attention.value_length": 8,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.state_size": 4,
        "qwen4exp.ssm.group_count": 2,
        "qwen4exp.ssm.time_step_rank": 4,
        "qwen4exp.ssm.inner_size": 16,
        "qwen4exp.ssm.output_gate": "sigmoid",
        "qwen4exp.full_attention_interval": 2,
        "qwen4exp.hyper_connection.count": 2,
        "qwen4exp.hyper_connection.low_rank": 32,
        "qwen4exp.attention.indexer.head_count": 2,
        "qwen4exp.attention.indexer.key_length": 8,
        "qwen4exp.attention.indexer.top_k": 16,
    }
    expected = qg.expected_tensors((), 0, config=dense_cfg, separate_q_gate=True)
    tensors = []
    for name, (shape, kind) in expected.items():
        if name.endswith("ssm_a"):
            arr = np.full(shape, -1.0, dtype="<f4")
            tensors.append((name, shape, TYPE_F32, arr.tobytes()))
        elif kind == "direct":
            arr = np.ones(shape, dtype="<f4")
            tensors.append((name, shape, TYPE_F32, arr.tobytes()))
        else:
            arr = np.zeros(shape, dtype="<u2")
            tensors.append((name, shape, TYPE_BF16, arr.tobytes()))
    path = tmp_path / "dense.gguf"
    write_gguf(path, kv, tensors)
    with GGUFFile(path) as gguf:
        qg.validate(gguf, dense_cfg)
        sources = qg.text_sources(gguf, dense_cfg)
        assert "text/layers/0/mlp/gate" in sources
        assert "text/layers/1/attention/gate" in sources
        assert not any("/moe/" in k or "/ple/" in k for k in sources)
        # Wrong output_gate must be refused.
        bad_cfg = deepcopy(dense_cfg)
        bad_cfg["gdn_gate_silu"] = True
        with pytest.raises(ValueError, match="ssm.output_gate"):
            qg.validate(gguf, bad_cfg)


def test_nvidia_q8_ngram_accepts_scalar_scale(tmp_path):
    from safetensors.torch import save_file
    from tools.convert.qwen4_exp_ngram import nvidia_q8_ngram_source
    from tools.convert.sources.safetensors import SafetensorsSource

    root = tmp_path / "fp8_ple"
    root.mkdir()
    cfg = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "vocab_size": 248320,
            "num_hidden_layers": 4,
            "max_position_embeddings": 262144,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [11, 11, 10], "mrope_interleaved": True},
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "eos_token_id": 248044,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 100,
            "make_ngram_vocab_size_divisible_by": 1,
            "seed": 1234,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg))
    from tools.convert.qwen4_exp import ngram_config
    desc = ngram_config(cfg)
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    save_file({
        prefix + "shard_0.weight": torch.ones((desc["rows"], desc["row_width"]), dtype=torch.float8_e4m3fn),
        prefix + "weight_scale": torch.tensor(0.5, dtype=torch.bfloat16),  # 0-D scalar!
    }, root / "model.safetensors")
    with SafetensorsSource(root) as store:
        src = nvidia_q8_ngram_source(store, desc)
        enc = src.read_encoded(0, 2)
        assert enc.format == "gguf_q8_0" and enc.codes.shape == (2, desc["row_width"] // 32 * 34)
