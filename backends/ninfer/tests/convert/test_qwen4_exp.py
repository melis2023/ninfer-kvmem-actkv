from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from tools.convert.qwen4_exp import mtp_config, text_config

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "qwen4_exp"


def _checkpoint():
    return json.loads((_FIXTURES / "config.json").read_text())


def test_text_config_matches_the_artifact_fixture():
    # The C++ parser's test reads the same fixture, so the two stay in step.
    expected = json.loads((_FIXTURES / "text_config.json").read_text())
    assert text_config(_checkpoint()) == expected


def test_ple_layers_are_zero_based_gdn_blocks():
    config = text_config(_checkpoint())
    assert config["ple_layers"] == [1]
    assert config["layer_types"][1] == "linear_attention"
    assert config["ngram_seed"] == 1234


def test_layer_types_as_transformers_saves_or_derives_them():
    expected = text_config(_checkpoint())
    # transformers' config renames full_attention to indexed_attention and saves that name.
    source = deepcopy(_checkpoint())
    text = source["text_config"]
    text["layer_types"] = ["indexed_attention" if k == "full_attention" else k
                           for k in text["layer_types"]]
    assert text_config(source) == expected
    # Agnes-3.1-Flash renames both mixers, the MTP block's too.
    source["architectures"] = ["AgnesMoeForConditionalGeneration"]
    names = {"indexed_attention": "agnes_global_attention",
             "linear_attention": "agnes_delta_attention"}
    text["model_type"] = "agnes_moe_text"
    text["layer_types"] = [names[k] for k in text["layer_types"]]
    assert text_config(source) == expected
    text["mtp"]["layer_types"] = ["agnes_global_attention"]
    assert mtp_config(source) == mtp_config(_checkpoint())
    text["mtp"]["layer_types"] = ["agnes_delta_attention"]
    with pytest.raises(ValueError, match="text.mtp.layer_types"):
        mtp_config(source)
    # Agnes-3.1-Pro is Flash-Next under the same mixers' names.
    source["architectures"] = ["AgnesProForConditionalGeneration"]
    text["model_type"] = "agnes_pro_text"
    assert text_config(source) == expected
    # Without the list, it derives the blocks from full_attention_interval.
    del text["layer_types"]
    text["full_attention_interval"] = 4
    assert text_config(source) == expected


def test_the_checkpoints_own_yarn_scales_the_rotation():
    # Agnes-3.1-Pro: 1,000,000 positions by YaRN at factor 4 over a native window of 262,144.
    expected = text_config(_checkpoint())
    assert "yarn_factor" not in expected["rope_parameters"]
    source = _checkpoint()
    text = source["text_config"]
    text["max_position_embeddings"] = 1_000_000
    text["rope_parameters"] |= {"rope_type": "yarn", "factor": 4.0,
                                "original_max_position_embeddings": 262_144}
    expected["max_position_embeddings"] = 262_144
    expected["rope_parameters"]["yarn_factor"] = 4.0
    assert text_config(source) == expected
    # The Engine's YaRN has fixed betas, its own attention factor and at most factor 4.
    for field in ({"beta_fast": 16}, {"attention_factor": 1.0}, {"factor": 8.0}, {"factor": 1.0},
                  {"rope_type": "longrope"}):
        refused = deepcopy(source)
        refused["text_config"]["rope_parameters"] |= field
        with pytest.raises(ValueError, match="text.rope_parameters"):
            text_config(refused)


@pytest.mark.parametrize("gate, silu", [("sigmoid", False), ("silu", True), (None, True),
                                         ("absent", True)])
def test_the_gated_deltanet_gate_defaults_to_hidden_act(gate, silu):
    # Flash-Next declares sigmoid; transformers' Qwen4 MoE reads an absent or null
    # output_gate_type as hidden_act (SiLU).
    source = _checkpoint()
    if gate == "absent":
        del source["text_config"]["output_gate_type"]
    else:
        source["text_config"]["output_gate_type"] = gate
    assert text_config(source)["gdn_gate_silu"] is silu


@pytest.mark.parametrize("ids", [[], None, "absent"])
def test_a_moe_without_ple_has_no_ple_fields(ids):
    # transformers saves the PLE fields' defaults beside an empty ple_layer_ids; they mean nothing
    # there and stay out of the artifact.
    source = _checkpoint()
    text = source["text_config"]
    if ids == "absent":
        del text["ple_layer_ids"]
    else:
        text["ple_layer_ids"] = ids
    config = text_config(source)
    assert config["ple_layers"] == []
    assert not {"ngram_seed", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size",
                "heads_per_ngram", "ngram_vocab_size_base",
                "make_ngram_vocab_size_divisible_by"} & set(config)
    expected = json.loads((_FIXTURES / "text_config.json").read_text())
    assert {k: v for k, v in config.items() if k != "ple_layers"} == {
        k: v for k, v in expected.items()
        if k not in ("ple_layers", "ngram_seed", "ple_embed_dim", "ple_conv_kernel_size",
                     "ngram_size", "heads_per_ngram", "ngram_vocab_size_base",
                     "make_ngram_vocab_size_divisible_by")}


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda t: t.update(output_gate_type="gelu"), "output_gate_type"),
        (lambda t: t.update(ple_layer_ids=[4]), "Gated DeltaNet"),
        (lambda t: t.update(ple_layer_ids=[3, 2]), "increasing"),
        (lambda t: t.update(indexer_kv_heads=2), "indexer_kv_heads"),
        (lambda t: t.update(indexer_budget=2047), "compressed blocks"),
        (lambda t: t.update(eos_token_id=248320), "vocabulary"),
        (lambda t: t.update(num_experts_per_tok=513), "expert count"),
        (lambda t: t["layer_types"].pop(), "every block"),
    ],
)
def test_text_config_refuses(edit, message):
    source = deepcopy(_checkpoint())
    edit(source["text_config"])
    with pytest.raises(ValueError, match=message):
        text_config(source)


def test_mtp_config():
    assert mtp_config(_checkpoint()) == {
        "architectures": ["Qwen4ExpMTP"],
        "rope_theta": 10000000.0,
        "num_experts": 512,
    }
    # An expert-pruned model drafts with the full model's MTP block, whose GGUF names its count.
    source = deepcopy(_checkpoint())
    source["text_config"]["num_experts"] = 256
    source["text_config"]["mtp"]["num_experts"] = 512
    assert mtp_config(source)["num_experts"] == 512
    source["text_config"]["mtp"]["num_experts"] = 8
    with pytest.raises(ValueError, match="experts each token selects"):
        mtp_config(source)


def _tiny_config():
    text = {
        "model_type": "qwen4_exp_text",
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
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 4,
        "shared_expert_intermediate_size": 4,
        "hc_count": 2,
        "hc_lowrank": 3,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 4,
        "indexer_compress_ratio": 4,
        "indexer_budget": 8,
        "ple_layer_ids": [1],
        "ple_embed_dim": 8,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 100,
        "make_ngram_vocab_size_divisible_by": 8,
        "eos_token_id": 11,
        "output_gate_type": "sigmoid",
        "mamba_ssm_dtype": "float32",
    }
    return {"architectures": ["Qwen4ExpForConditionalGeneration"], "text_config": text}


def test_build_model_maps_the_text_component(tmp_path):
    from safetensors.torch import save_file

    from tools.convert.qwen4_exp import build_model
    from tools.convert.sources.safetensors import SafetensorsSource

    root = tmp_path / "source"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_tiny_config()))
    index_qk = torch.arange(12 * 8).float().reshape(12, 8)
    conv = torch.arange(16 * 4).float().reshape(16, 1, 4)
    save_file({
        "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight": index_qk,
        "model.language_model.layers.0.ple.conv1d.weight": conv,
    }, root / "model.safetensors")
    for name, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
    }.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")
    with SafetensorsSource(root) as source:
        model = build_model(source)
        names = set(model.parameters)
        assert {"text/final_mixer/norm", "text/final_mixer/up"} <= names
        assert "text/final_mixer/inject" not in names
        assert {"text/layers/0/attn_hc/inject", "text/layers/1/mlp_hc/down"} <= names
        assert {"text/layers/0/gdn/query", "text/layers/1/attention/gate",
                "text/layers/1/indexer/key", "text/layers/0/ple/convolution",
                "text/layers/1/moe/experts/2/down"} <= names
        assert not any(n.startswith("text/layers/1/ple/") for n in names)
        query = model.parameters["text/layers/1/indexer/query"]
        key = model.parameters["text/layers/1/indexer/key"]
        assert query.shape == (8, 8) and key.shape == (4, 8)
        assert torch.equal(query.source.values().reshape(8, 8), index_qk[:8])
        assert torch.equal(key.source.values().reshape(4, 8), index_qk[8:])
        convolution = model.parameters["text/layers/0/ple/convolution"]
        assert convolution.shape == (16, 4)
        assert torch.equal(convolution.source.values().reshape(16, 4), conv[:, 0, :])
        # The n-gram table is the artifact's `ngram` component: four heads (two per n-gram order
        # above one) of 101, 103, 107 and 109 rows, padded to a multiple of eight, each row
        # ple_embed_dim / 4 = 2 values wide.
        assert set(model.components) == {"text", "ngram"}
        assert model.components["ngram"]["config"]["head_vocab"] == [101, 103, 107, 109]
        assert model.parameters["ngram/table"].shape == (424, 2)
        with pytest.raises(ValueError, match="--source ngram"):
            model.parameters["ngram/table"].source.rows(0, 1)
        # Without `ngram` the model still describes its table, whose rows live elsewhere.
        bare = build_model(source, components=("text",))
        assert set(bare.components) == {"text", "ngram"}
        assert set(bare.parameters) == names - {"ngram/table"}


def test_build_model_without_ple_has_no_table(tmp_path):
    # A Qwen4 MoE that names no PLE block, as transformers saves it (the PLE fields' defaults
    # beside an empty ple_layer_ids), converts without PLE weights or an n-gram table.
    from safetensors.torch import save_file

    from tools.convert.qwen4_exp import build_model
    from tools.convert.sources.safetensors import SafetensorsSource

    config = _tiny_config()
    config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    config["text_config"].update(model_type="qwen4_moe_text", ple_layer_ids=[],
                                 split_ngram_parts=4)
    root = tmp_path / "source"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    save_file({"unused": torch.zeros(1)}, root / "model.safetensors")
    for name, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
    }.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")
    with SafetensorsSource(root) as source:
        model = build_model(source, components=("text",))
        assert set(model.components) == {"text"}
        assert model.config["ple_layers"] == [] and "ple_embed_dim" not in model.config
        assert not any("/ple/" in name for name in model.parameters)
        assert "text/layers/1/moe/experts/2/down" in model.parameters
        with pytest.raises(ValueError, match="no n-gram table"):
            build_model(source)


@pytest.mark.parametrize("template_file", [True, False])
def test_build_model_reads_the_tokenizer_compat_folder(tmp_path, template_file):
    # The original Qwen4 MoE checkpoints: a tiktoken vocabulary and remote-code tokenizer config at
    # the root, the regular tokenizer and chat template in tokenizer-compat.
    from safetensors.torch import save_file

    from tools.convert.qwen4_exp import build_model
    from tools.convert.sources.safetensors import SafetensorsSource

    config = _tiny_config()
    config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    config["text_config"].update(model_type="qwen4_moe_text", ple_layer_ids=[])
    root = tmp_path / "source"
    compat = root / "tokenizer-compat"
    compat.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config))
    save_file({"unused": torch.zeros(1)}, root / "model.safetensors")
    (root / "qwen.tiktoken").write_text("unused")
    (root / "tokenizer_config.json").write_text(json.dumps(
        {"auto_map": {"AutoTokenizer": ["tokenization_qwen.QwenTokenizer", None]}}))
    (root / "generation_config.json").write_text("{}")
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    (compat / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {str(i): i for i in range(6)}}}))
    compat_config = {"tokenizer_class": "Qwen2Tokenizer"}
    if template_file:
        (compat / "chat_template.jinja").write_text(template)
    else:
        compat_config["chat_template"] = template
    (compat / "tokenizer_config.json").write_text(json.dumps(compat_config))
    with SafetensorsSource(root) as source:
        model = build_model(source, components=("text",))
    assert model.resources["resource/text/chat_template.jinja"] == template.encode()
    stored = json.loads(model.resources["resource/text/tokenizer_config.json"])
    assert stored["tokenizer_class"] == "Qwen2Tokenizer" and "auto_map" not in stored
    # Without either, the converter names the missing template.
    (compat / "chat_template.jinja").unlink(missing_ok=True)
    (compat / "tokenizer_config.json").write_text("{}")
    with SafetensorsSource(root) as source, pytest.raises(ValueError, match="no chat_template"):
        build_model(source, components=("text",))


def test_build_model_adds_the_qwen3_5_vision_tower(tmp_path):
    from safetensors.torch import save_file

    from tools.convert.qwen4_exp import build_model
    from tools.convert.sources.safetensors import SafetensorsSource

    root = tmp_path / "source"
    root.mkdir()
    config = _tiny_config()
    config["vision_config"] = {
        "depth": 2, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
        "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
        "num_position_embeddings": 16, "in_channels": 3, "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [], "out_hidden_size": 8, "model_type": "qwen4_exp",
    }
    (root / "config.json").write_text(json.dumps(config))
    save_file({"model.language_model.layers.0.ple.conv1d.weight": torch.zeros(16, 1, 4)},
              root / "model.safetensors")
    for name, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
        "preprocessor_config.json": {"patch_size": 2, "temporal_patch_size": 2,
                                     "merge_size": 2},
        "video_preprocessor_config.json": {"patch_size": 2, "temporal_patch_size": 2,
                                           "merge_size": 2},
    }.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")
    with SafetensorsSource(root) as source:
        model = build_model(source, components=("text", "vision", "ngram"))
        vision = model.components["vision"]
        # The Qwen3.5 tower, projecting onto the text model's width.
        assert vision["target"] == "text"
        assert vision["config"]["model_type"] == "qwen3_5_moe_vision"
        assert set(vision["resources"]) == {"preprocessor_config.json",
                                            "video_preprocessor_config.json"}
        assert model.parameters["vision/merger/fc2"].shape == (8, 64)
        assert model.parameters["vision/layers/1/attention/query"].shape == (16, 16)
        with pytest.raises(ValueError, match="vision, mtp and loop optional beside text"):
            build_model(source, components=("ngram", "vision"))
        # Agnes-3.1-Pro keeps the video processor's settings in processor_config.json alone.
        settings = root / "video_preprocessor_config.json"
        video = json.loads(settings.read_text()) | {"fps": 2}
        settings.unlink()
        with pytest.raises(FileNotFoundError, match="video_preprocessor_config.json is missing"):
            build_model(source, components=("text", "vision", "ngram"))
        (root / "processor_config.json").write_text(json.dumps({"video_processor": video}))
        model = build_model(source, components=("text", "vision", "ngram"))
        stored = model.components["vision"]["resources"]["video_preprocessor_config.json"]
        assert json.loads(model.resources[stored]) == video


def test_build_model_adds_the_mtp_block(tmp_path):
    from tools.convert.qwen4_exp import build_model
    from tools.convert.sources.safetensors import SafetensorsSource

    root = tmp_path / "source"
    root.mkdir()
    config = _tiny_config()
    config["text_config"].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
                                 mtp={"num_hidden_layers": 1, "hybrid": True,
                                      "layer_types": ["full_attention"],
                                      "rope_theta": 10000000, "num_experts": 5})
    (root / "config.json").write_text(json.dumps(config))
    from safetensors.torch import save_file

    save_file({"model.language_model.layers.0.ple.conv1d.weight": torch.zeros(16, 1, 4)},
              root / "model.safetensors")
    for name, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
    }.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")
    with SafetensorsSource(root) as source:
        model = build_model(source, components=("text", "mtp"))
        assert model.components["mtp"] == {
            "config": {"architectures": ["Qwen4ExpMTP"], "rope_theta": 10000000.0,
                       "num_experts": 5},
            "target": "text",
        }
        names = set(model.parameters)
        # The input norms and projections, one sparse-attention layer with its own MoE (five
        # experts here, three in the text layers) and a final mixer without inject rows.
        assert model.parameters["mtp/hidden_norm"].shape == (16,)
        assert model.parameters["mtp/embedding_norm"].shape == (8,)
        assert model.parameters["mtp/fc_hidden"].shape == (8, 8)
        assert model.parameters["mtp/fc_embedding"].inputs == ("mtp/embedding_normalized",)
        assert {"mtp/layer/attn_hc/inject", "mtp/layer/mlp_hc/up", "mtp/layer/attention/gate",
                "mtp/layer/indexer/key", "mtp/layer/moe/experts/4/down",
                "mtp/layer/moe/shared/down", "mtp/final_mixer/norm"} <= names
        assert "mtp/final_mixer/inject" not in names
        assert "text/layers/1/moe/experts/3/down" not in names
        assert model.parameters["mtp/layer/moe/router"].shape == (5, 8)
        assert not any(n.startswith("mtp/layer/gdn/") or n.startswith("mtp/layer/ple/")
                       for n in names)
        # The head serves the MTP block's final mixer too.
        assert model.parameters["text/output_head"].inputs == ("text/final_hidden",
                                                               "mtp/final_hidden")

    # A range-fetched companion supplies actual MTP bytes; the base has no MTP weights.
    companion = tmp_path / "mtp"
    companion.mkdir()
    (companion / "config.json").write_text(json.dumps(config))
    hidden = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    norm = torch.arange(8, dtype=torch.bfloat16)
    save_file({"mtp.fc_hidden.weight": hidden, "mtp.pre_fc_norm_embedding.weight": norm},
              companion / "model.safetensors")
    with SafetensorsSource(root) as source, SafetensorsSource(companion) as mtp:
        model = build_model(source, components=("text", "mtp"), companions={"mtp": mtp})
        assert torch.equal(model.parameters["mtp/fc_hidden"].source.rows(2, 5), hidden[2:5])
        assert torch.equal(model.parameters["mtp/embedding_norm"].source.values(), norm)
        assert model.components["mtp"]["config"]["num_experts"] == 5
        mtp.config["text_config"]["hc_lowrank"] += 1
        with pytest.raises(ValueError, match="MTP companion hc_lowrank"):
            build_model(source, components=("text", "mtp"), companions={"mtp": mtp})


@pytest.mark.parametrize(
    "latent, message",
    [
        ({"width": 1792, "groups": 8, "expert_scales": True}, "exactly"),
        ({"width": 1790, "groups": 8, "expert_scales": True, "column_scale": False}, "32-value"),
        ({"width": 1792, "groups": 0, "expert_scales": True, "column_scale": False}, "groups"),
        ({"width": 1792, "groups": 8, "expert_scales": 1, "column_scale": False}, "boolean"),
        ({"width": 1792, "groups": 513, "expert_scales": True, "column_scale": False},
         "exceeds the expert count"),
    ],
)
def test_text_config_refuses_a_malformed_latent_moe(latent, message):
    source = deepcopy(_checkpoint())
    source["text_config"]["latent_moe"] = latent
    with pytest.raises(ValueError, match=message):
        text_config(source)


def test_build_model_declares_a_latent_moe(tmp_path):
    # Edge0: the router and shared expert stay; the routed experts read and write the latent width,
    # beside the encoder D, the decoder U, the expert groups and the release's multipliers.
    from tools.convert.qwen4_exp import build_model
    from tools.convert.sources.safetensors import SafetensorsSource
    from safetensors.torch import save_file

    config = _tiny_config()
    config["text_config"]["latent_moe"] = {"width": 32, "groups": 2, "expert_scales": True,
                                           "column_scale": True}
    root = tmp_path / "source"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    save_file({"unused": torch.zeros(1)}, root / "model.safetensors")
    for name, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
    }.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")
    with SafetensorsSource(root) as source:
        model = build_model(source, components=("text",))
    assert model.config["latent_moe"]["width"] == 32
    p = "text/layers/1/moe/"
    shapes = {name[len(p):]: parameter.shape for name, parameter in model.parameters.items()
              if name.startswith(p)}
    assert shapes == {
        "router": (3, 8), "shared_score": (1, 8),
        "shared/gate": (4, 8), "shared/up": (4, 8), "shared/down": (8, 4),
        "latent/encode": (64, 8), "latent/decode": (16, 32), "latent/labels": (3,),
        "latent/expert_scales": (3, 3), "latent/column_scale": (32,),
        **{f"experts/{e}/{role}": shape for e in range(3)
           for role, shape in (("gate", (4, 32)), ("up", (4, 32)), ("down", (32, 4)))},
    }
    assert model.parameters[p + "latent/labels"].direct_format == "int32"
    assert model.parameters[p + "latent/column_scale"].direct_format == "fp32"
    assert model.parameters[p + "experts/0/gate"].inputs == (p + "latent/input",)
    with pytest.raises(ValueError, match="no checkpoint source"):
        model.parameters[p + "latent/encode"].source.rows(0, 1)
