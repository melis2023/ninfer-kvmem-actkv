from __future__ import annotations

from copy import deepcopy
import json

import pytest
from safetensors.torch import save_file
import torch

from tools.convert.qwen3_5 import build_model, draft_config, text_config, vision_config
from tools.convert.sources.safetensors import SafetensorsSource


def _config(*, moe=False):
    text = {
        "hidden_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 2,
        "max_position_embeddings": 128,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "rope_parameters": {"partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]},
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 3,
    }
    if moe:
        text.update(
            num_experts=3,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=4,
        )
    else:
        text["intermediate_size"] = 24
    return {
        "architectures": [
            (
                "Qwen3_5MoeForConditionalGeneration"
                if moe
                else "Qwen3_5ForConditionalGeneration"
            )
        ],
        "text_config": text,
        "vision_config": {
            "depth": 1,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 1,
            "spatial_merge_size": 2,
            "num_position_embeddings": 4,
        },
    }


def _checkpoint(path, config, tensors):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    save_file(tensors, path / "model.safetensors")
    for role, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
        "preprocessor_config.json": {
            "patch_size": config.get("vision_config", {}).get("patch_size", 16),
            "temporal_patch_size": config.get("vision_config", {}).get(
                "temporal_patch_size", 2
            ),
            "merge_size": config.get("vision_config", {}).get("spatial_merge_size", 2),
        },
        "video_preprocessor_config.json": {
            "patch_size": config.get("vision_config", {}).get("patch_size", 16),
            "temporal_patch_size": config.get("vision_config", {}).get(
                "temporal_patch_size", 2
            ),
            "merge_size": config.get("vision_config", {}).get("spatial_merge_size", 2),
        },
    }.items():
        (path / role).write_text(json.dumps(value))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    return SafetensorsSource(path)


def test_vision_direct_format_preserves_fp32_metadata():
    config = _config()
    text = text_config(config, mtp=False)
    assert "direct_format" not in vision_config(config, text)
    for format in ("bf16", "fp32"):
        config["vision_config"]["direct_format"] = format
        assert vision_config(config, text)["direct_format"] == format
    config["vision_config"]["direct_format"] = "fp16"
    with pytest.raises(ValueError, match="direct_format"):
        vision_config(config, text)


def _values(model, name):
    parameter = model.parameters[name]
    return parameter.source.values().reshape(parameter.shape)


def test_model_mapping_preserves_query_gate_gdn_mtp_and_vision_axes(tmp_path):
    q_gate = torch.arange(32 * 16).float().reshape(32, 16)
    qkv = torch.arange(16 * 16).float().reshape(16, 16)
    conv = torch.arange(16 * 3).float().reshape(16, 1, 3)
    patch = torch.arange(8 * 3 * 4).float().reshape(8, 3, 1, 2, 2)
    vision_bias = torch.arange(24).float()
    tensors = {
        "model.language_model.layers.1.self_attn.q_proj.weight": q_gate,
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": qkv,
        "model.language_model.layers.0.linear_attn.conv1d.weight": conv,
        "mtp.layers.0.self_attn.q_proj.weight": q_gate + 1000,
        "model.visual.patch_embed.proj.weight": patch,
        "model.visual.blocks.0.attn.qkv.bias": vision_bias,
    }
    with _checkpoint(tmp_path / "source", _config(), tensors) as source:
        model = build_model(source, components=("text", "mtp", "vision"))
        expected_query = q_gate.reshape(2, 2, 8, 16)[:, 0].reshape(16, 16)
        expected_gate = q_gate.reshape(2, 2, 8, 16)[:, 1].reshape(16, 16)
        assert torch.equal(
            _values(model, "text/layers/1/attention/query"), expected_query
        )
        assert torch.equal(
            _values(model, "text/layers/1/attention/gate"), expected_gate
        )
        assert torch.equal(
            _values(model, "mtp/layers/0/attention/query"), expected_query + 1000
        )
        for role, indices in (
            ("query", slice(0, 4)),
            ("key", slice(4, 8)),
            ("value", slice(8, 16)),
        ):
            assert torch.equal(
                _values(model, f"text/layers/0/gdn/{role}"), qkv[indices]
            )
        assert torch.equal(
            _values(model, "text/layers/0/gdn/convolution"), conv[:, 0, :].T
        )
        assert torch.equal(
            _values(model, "vision/patch_embedding"), patch.reshape(8, 12)
        )
        assert torch.equal(
            _values(model, "vision/layers/0/attention/key_bias"), vision_bias[8:16]
        )
        assert model.parameters["text/output_head"].inputs == (
            "text/final_hidden",
            "mtp/final_hidden",
        )
        other_config = _config()
        other_config["vision_config"]["spatial_merge_size"] = 1
        with _checkpoint(tmp_path / "patch-source", other_config, tensors) as other:
            selected = model.source("vision/patch_embedding", other).values()
            assert torch.equal(selected.reshape(8, 12), patch.reshape(8, 12))


def test_mtp_companion_replaces_the_checkpoint_head(tmp_path):
    q_gate = torch.arange(32 * 16).float().reshape(32, 16)
    tensors = {
        "model.language_model.layers.1.self_attn.q_proj.weight": q_gate,
        "mtp.layers.0.self_attn.q_proj.weight": q_gate + 1000,
    }
    head = tmp_path / "head.safetensors"
    save_file({"mtp.layers.0.self_attn.q_proj.weight": q_gate + 2000}, head)
    with _checkpoint(tmp_path / "source", _config(), tensors) as source:
        with SafetensorsSource(head) as companion:
            model = build_model(
                source, components=("text", "mtp"), companions={"mtp": companion}
            )
            query = q_gate.reshape(2, 2, 8, 16)[:, 0].reshape(16, 16)
            assert torch.equal(
                _values(model, "mtp/layers/0/attention/query"), query + 2000
            )
            assert torch.equal(_values(model, "text/layers/1/attention/query"), query)


def test_mtp_companion_gain_norms_become_offsets(tmp_path):
    # The looped release's calibrated head stores its norms as gains (1 + w); an HF head stores w.
    def head(path, values):
        names = ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm",
                 "layers.0.input_layernorm", "layers.0.post_attention_layernorm")
        tensors = {f"mtp.{name}.weight": values(16) for name in names}
        tensors |= {f"mtp.layers.0.self_attn.{name}.weight": values(8)
                    for name in ("q_norm", "k_norm")}
        save_file(tensors, path)
        return tensors

    gains = head(tmp_path / "gains.safetensors", lambda n: torch.linspace(0.6, 2.0, n))
    offsets = head(tmp_path / "offsets.safetensors", lambda n: torch.linspace(-0.4, 1.0, n))
    with _checkpoint(tmp_path / "source", _config(), {}) as source:
        for path, stored, shift in (("gains", gains, 1.0), ("offsets", offsets, 0.0)):
            with SafetensorsSource(tmp_path / f"{path}.safetensors") as companion:
                model = build_model(
                    source, components=("text", "mtp"), companions={"mtp": companion}
                )
                for name, role in (("mtp.norm.weight", "mtp/final_norm"),
                                   ("mtp.pre_fc_norm_hidden.weight", "mtp/hidden_norm"),
                                   ("mtp.layers.0.self_attn.k_norm.weight",
                                    "mtp/layers/0/attention/key_norm")):
                    assert torch.allclose(_values(model, role).float(),
                                          stored[name] - shift, atol=1e-2), (path, role)


def test_expert_bank_uses_expert_major_gate_up_and_down_ranges(tmp_path):
    gate_up = torch.arange(3 * 16 * 16).float().reshape(3, 16, 16)
    down = torch.arange(3 * 16 * 8).float().reshape(3, 16, 8)
    with _checkpoint(
        tmp_path / "moe",
        _config(moe=True),
        {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up,
            "model.language_model.layers.0.mlp.experts.down_proj": down,
        },
    ) as source:
        model = build_model(source)
        for expert in range(3):
            prefix = f"text/layers/0/moe/experts/{expert}/"
            assert torch.equal(_values(model, prefix + "gate"), gate_up[expert, :8])
            assert torch.equal(_values(model, prefix + "up"), gate_up[expert, 8:])
            assert torch.equal(_values(model, prefix + "down"), down[expert])
        other_config = _config(moe=True)
        other_config["text_config"]["num_experts_per_tok"] = 1
        with _checkpoint(
            tmp_path / "expert-source",
            other_config,
            {"model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up},
        ) as other:
            selected = model.source("text/layers/0/moe/experts/2/gate", other).values()
            assert torch.equal(selected.reshape(8, 16), gate_up[2, :8])


def test_optional_components_are_selected_before_sources_are_required(tmp_path):
    config = _config()
    config["vision_config"] = {"in_channels": 99}
    config["text_config"]["mtp_num_hidden_layers"] = 3
    with _checkpoint(tmp_path / "text", config, {"unused": torch.ones(1)}) as source:
        model = build_model(source)
        assert set(model.components) == {"text"}
        assert all(name.startswith("text/") for name in model.parameters)
        with pytest.raises(ValueError, match="in_channels"):
            build_model(source, components=("text", "vision"))
        with pytest.raises(ValueError, match="mtp_num_hidden_layers"):
            build_model(source, components=("text", "mtp"))
        with pytest.raises(ValueError, match="requires its source"):
            build_model(source, components=("text", "dflash2"))


@pytest.mark.parametrize("architecture", ["DFlashDraftModel", "DFlash2DraftModel"])
def test_draft_query_context_and_dynamic_weights_keep_their_uses(
    tmp_path, architecture
):
    backend = "dflash2" if architecture == "DFlash2DraftModel" else "dflash"
    draft = {
        "architectures": [architecture],
        "hidden_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "intermediate_size": 24,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "layer_types": ["sliding_attention"],
        "sliding_window": 32,
        "dflash_config": {
            "target_layer_ids": [1, 0],
            "mask_token_id": 7,
            "conv_kernel_size": 2,
            "conv_group_size": 4,
            "selector_rank": 4,
            "selector_top_k": 2,
        },
    }
    key = torch.arange(8 * 16).float().reshape(8, 16)
    kernel = torch.arange(2 * 2 * 16).float().reshape(2, 2, 16)
    with (
        _checkpoint(tmp_path / "text", _config(), {"unused": torch.ones(1)}) as base,
        _checkpoint(
            tmp_path / "draft",
            draft,
            {
                "layers.0.self_attn.k_proj.weight": key,
                "layers.0.attention_conv.base_kernel": kernel,
            },
        ) as companion,
    ):
        model = build_model(
            base, components=("text", backend), companions={backend: companion}
        )
        prefix = f"{backend}/layers/0/attention/"
        assert torch.equal(_values(model, prefix + "key"), key)
        assert torch.equal(_values(model, prefix + "context_key"), key)
        assert model.parameters[prefix + "key"].inputs == (
            f"{backend}/layers/0/query_projection_input",
        )
        assert model.parameters[prefix + "context_key"].inputs == (
            f"{backend}/context_input",
        )
        assert model.components[backend]["config"]["dflash_config"][
            "target_layer_ids"
        ] == [1, 0]
        if backend == "dflash2":
            assert torch.equal(
                _values(model, f"{backend}/layers/0/attention_conv/base_kernel"), kernel
            )
        other_config = deepcopy(draft)
        other_config["dflash_config"].update(mask_token_id=6, selector_top_k=3)
        features = torch.arange(16 * 32).float().reshape(16, 32)
        selector = torch.arange(4 * 16).float().reshape(4, 16)
        with _checkpoint(
            tmp_path / "other-draft",
            other_config,
            {
                "fc.weight": features,
                "layers.0.attention_conv.base_kernel": kernel,
                "candidate_selector.hidden_projection.weight": selector,
            },
        ) as other:
            selected = model.source(f"{backend}/feature_projection", other).values()
            assert torch.equal(selected.reshape(16, 32), features)
            if backend == "dflash2":
                for name, expected in (
                    ("layers/0/attention_conv/base_kernel", kernel),
                    ("candidate_selector/hidden_projection", selector),
                ):
                    selected = model.source(f"{backend}/{name}", other).values()
                    assert torch.equal(selected.reshape(expected.shape), expected)
            other.config["dflash_config"]["target_layer_ids"] = [0, 1]
            with pytest.raises(ValueError, match="target_layer_ids differs"):
                model.source(f"{backend}/feature_projection", other)


def test_config_normalization_keeps_dimensions_and_checks_fixed_mathematics():
    raw = _config()
    raw["_name_or_path"] = "my-training-run"
    config = text_config(raw, mtp=False)
    assert config["architectures"] == ["Qwen3_5ForCausalLM"]
    assert config["hidden_size"] == 16 and "_name_or_path" not in config
    assert "hidden_act" not in config and "vision_config" not in config
    for key, invalid in (
        ("hidden_act", "relu"),
        ("attention_bias", True),
        ("attn_output_gate", False),
    ):
        changed = deepcopy(raw)
        changed["text_config"][key] = invalid
        with pytest.raises(ValueError, match=key):
            text_config(changed, mtp=False)
    changed = deepcopy(raw)
    changed["architectures"] = ["AnotherForCausalLM"]
    with pytest.raises(ValueError, match="architecture"):
        text_config(changed, mtp=False)


def test_additional_source_checks_mapping_geometry_without_release_pinning(tmp_path):
    q_gate = torch.arange(32 * 16).float().reshape(32, 16)
    compatible = _config()
    compatible["_name_or_path"] = "another-training-run"
    compatible["text_config"]["max_position_embeddings"] = 256
    compatible["text_config"]["rope_parameters"]["rope_theta"] = 500_000
    # The same logical source may use the flat CausalLM checkpoint prefix.
    compatible = {**compatible["text_config"], "architectures": ["Qwen3_5ForCausalLM"]}
    changed_heads = _config()
    changed_heads["text_config"].update(num_attention_heads=4, head_dim=4)
    changed_heads["text_config"]["rope_parameters"]["partial_rotary_factor"] = 1.0
    with (
        _checkpoint(tmp_path / "base", _config(), {"unused": torch.ones(1)}) as base,
        _checkpoint(
            tmp_path / "compatible",
            compatible,
            {"model.layers.1.self_attn.q_proj.weight": q_gate},
        ) as other,
        _checkpoint(
            tmp_path / "changed-heads",
            changed_heads,
            {"model.language_model.layers.1.self_attn.q_proj.weight": q_gate},
        ) as incompatible,
        _checkpoint(
            tmp_path / "tensor-only",
            {"quantization_config": {}},
            {"model.language_model.layers.1.self_attn.q_proj.weight": q_gate},
        ) as tensor_only,
    ):
        model = build_model(base)
        query = "text/layers/1/attention/query"
        selected = model.source(query, other).values().reshape(16, 16)
        assert torch.equal(selected, torch.cat((q_gate[:8], q_gate[16:24])))
        assert torch.equal(
            model.source(query, tensor_only).values().reshape(16, 16), selected
        )
        # Shape alone cannot distinguish [2 heads, 2 projections, 8 rows]
        # from [4 heads, 2 projections, 4 rows]. Never silently reuse row ranges.
        with pytest.raises(ValueError, match="additional source head_dim differs"):
            model.source(query, incompatible)


def test_rope_aliases_preserve_supported_parameters_and_reject_changed_mathematics():
    raw = _config()
    rope = raw["text_config"].pop("rope_parameters")
    raw["text_config"]["rope_scaling"] = {
        **rope,
        "type": "default",
        "rope_theta": 500_000,
    }
    assert text_config(raw, mtp=False)["rope_parameters"]["rope_theta"] == 500_000
    for field in ("rope_scaling", "rope_parameters"):
        for alias in ("type", "rope_type"):
            changed = _config()
            changed["text_config"][field] = {**rope, alias: "linear", "factor": 2}
            with pytest.raises(ValueError, match=alias):
                text_config(changed, mtp=False)
    draft = {
        "intermediate_size": 24,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "num_hidden_layers": 6,
        "max_position_embeddings": 128,
        "use_sliding_window": True,
        "max_window_layers": 5,
        "sliding_window": 32,
        "rope_scaling": {"type": "default", "rope_theta": 500_000},
        "dflash_config": {"target_layer_ids": [1], "mask_token_id": 7},
    }
    target = text_config(_config(), mtp=False)
    result = draft_config(draft, target, "dflash")
    assert result["rope_parameters"] == {"rope_theta": 500_000}
    assert result["layer_types"] == ["full_attention"] * 5 + ["sliding_attention"]
    del draft["max_window_layers"]
    assert (
        draft_config(draft, target, "dflash")["layer_types"] == ["full_attention"] * 6
    )
    draft["layer_types"] = ["sliding_attention"] * 6
    assert draft_config(draft, target, "dflash")["layer_types"] == draft["layer_types"]
    draft["rope_scaling"] = {"rope_type": "linear", "factor": 2, "rope_theta": 500_000}
    with pytest.raises(ValueError, match="rope_type"):
        draft_config(draft, target, "dflash")
    del draft["rope_scaling"]
    # A Qwen3.5 target has no hyper-connection streams for a drafter to read at its taps, and a
    # DFlash drafter reads the residual only.
    draft["dflash_config"]["target_feature"] = "attention_read"
    with pytest.raises(ValueError, match="target_feature"):
        draft_config(draft, target, "dflash")


def test_selected_vision_processor_geometry_is_checked_before_conversion(tmp_path):
    bad = tmp_path / "custom-processor.json"
    bad.write_text(
        json.dumps({"patch_size": 99, "temporal_patch_size": 1, "merge_size": 2})
    )
    with _checkpoint(
        tmp_path / "source", _config(), {"unused": torch.ones(1)}
    ) as source:
        for role in ("preprocessor_config.json", "video_preprocessor_config.json"):
            with pytest.raises(
                ValueError, match="patch_size differs from Vision config"
            ):
                build_model(
                    source,
                    components=("text", "vision"),
                    resource_overrides={role: bad},
                )


def _loop_config():
    config = _config()
    config["text_config"].update(
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    )
    return config


def _loop_metadata(**changes):
    loop = {
        "core_start": 1,
        "core_end": 3,
        "mode": "gated_workspace",
        "mixer_rank": 8,
        "entry_rank": 8,
        "lora_rank": 4,
        "lora_alpha": 4.0,
        "lora_targets": "routing_and_out",
        "coda_lora_rank": 4,
        "coda_lora_layers": 1,
        "per_pass_conditioning": True,
        "enable_dflash_bridges": False,
        "max_passes": 4,
    }
    loop.update(changes)
    return {"version": 2, "loop_config": loop, "step": 1, "T_max": 3}


def _loop_tensors():
    """A loop adapter over _loop_config(): core layers 1 (attention) and 2 (GDN), coda layer 3."""
    h, slots = 16, 3
    shapes = {
        "workspace_entry.norm_s.weight": (h,),
        "workspace_entry.norm_a.weight": (h,),
        "workspace_entry.entry_a": (8, 2 * h),
        "workspace_entry.entry_b": (h, 8),
    }
    for field in ("g_state", "g_mix"):
        shapes[f"workspace_entry.{field}_base"] = (h,)
        shapes[f"workspace_entry.{field}_pass"] = (slots, h)
        shapes[f"workspace_entry.{field}_rem"] = (slots, h)
    attention = {"self_attn.q_proj": (h, 32), "self_attn.k_proj": (h, 8),
                 "self_attn.v_proj": (h, 8), "self_attn.o_proj": (16, h)}
    gdn = {"linear_attn.in_proj_qkv": (h, 16), "linear_attn.in_proj_a": (h, 2),
           "linear_attn.in_proj_b": (h, 2), "linear_attn.out_proj": (8, h)}
    mlp = {"mlp.up_proj": (h, 24), "mlp.down_proj": (24, h)}
    for step, modules in ((0, attention), (1, gdn)):
        m = f"core_steps.{step}.mixer."
        shapes[m + "norm.weight"] = (h,)
        shapes[m + "mix_a"] = (8, h)
        shapes[m + "mix_b"] = (h, 8)
        for base, field in (("delta_kappa", "dkappa"), ("gamma", "gamma")):
            shapes[m + base] = (h,)
            shapes[m + field + "_pass"] = (slots, h)
            shapes[m + field + "_rem"] = (slots, h)
        for module, (inputs, outputs) in {**modules, **mlp}.items():
            p = f"core_steps.{step}.layer.{module}."
            shapes[p + "lora_a"] = (4, inputs)
            shapes[p + "lora_b"] = (outputs, 4)
            shapes[p + "pass_delta"] = (slots, 4)
            shapes[p + "rem_delta"] = (slots, 4)
    for module, (inputs, outputs) in {**attention, **mlp}.items():
        shapes[f"coda.0.{module}.lora_a"] = (4, inputs)
        shapes[f"coda.0.{module}.lora_b"] = (outputs, 4)
    return {
        name: torch.arange(index * 1000, index * 1000 + torch.Size(shape).numel(),
                           dtype=torch.float32).reshape(shape)
        for index, (name, shape) in enumerate(sorted(shapes.items()))
    }


def test_loop_adapter_maps_every_tensor_as_stored(tmp_path):
    tensors = _loop_tensors()
    adapter = tmp_path / "adapter.safetensors"
    save_file(tensors, adapter)
    with _checkpoint(tmp_path / "source", _loop_config(), {}) as source:
        with SafetensorsSource(adapter) as companion:
            model = build_model(source, components=("text", "mtp", "loop"),
                                companions={"loop": companion}, loop_metadata=_loop_metadata(),
                                mtp_hidden="pre_norm")
            loop = model.components["loop"]
            assert loop["target"] == "text"
            assert loop["config"] == {
                "architectures": ["LoopedQwen3_5Adapter"], "core_layers": [1, 3],
                "coda_lora_layers": 1, "lora_rank": 4, "lora_alpha": 4.0, "mixer_rank": 8,
                "entry_rank": 8, "gate_slots": 3, "trained_passes": 3, "max_passes": 4,
                "passes": 3,
                "loop_cd": {"omega": 0.15, "reference": "previous", "rms_match": True},
            }
            assert model.components["mtp"]["config"]["hidden_input"] == "pre_norm"
            names = [name for name in model.parameters if name.startswith("loop/")]
            assert all(model.parameters[name].direct_format == "fp32" for name in names)
            assert all(not model.parameters[name].inputs for name in names)
            # 4 entry tensors + 6 gates; per core layer 3 + 6 mixer tensors and 4 per LoRA target
            # (the query's up split in two); the coda layer 2 per target (query 3).
            assert len(names) == 10 + 2 * 9 + (6 * 4 + 1) + 6 * 4 + (6 * 2 + 1)
            b = tensors["core_steps.0.layer.self_attn.q_proj.lora_b"]
            split = b.reshape(2, 2, 8, 4)
            assert torch.equal(_values(model, "loop/layers/1/attention/query_lora/up_query"),
                               split[:, 0].reshape(16, 4))
            assert torch.equal(_values(model, "loop/layers/1/attention/query_lora/up_gate"),
                               split[:, 1].reshape(16, 4))
            for name, source in (
                ("loop/entry/down", "workspace_entry.entry_a"),
                ("loop/entry/state_gate_remaining", "workspace_entry.g_state_rem"),
                ("loop/layers/2/mixer/kappa_pass", "core_steps.1.mixer.dkappa_pass"),
                ("loop/layers/2/gdn/qkv_lora/up", "core_steps.1.layer.linear_attn.in_proj_qkv.lora_b"),
                ("loop/layers/2/mlp/down_lora/remaining_gate", "core_steps.1.layer.mlp.down_proj.rem_delta"),
                ("loop/layers/3/attention/output_lora/down", "coda.0.self_attn.o_proj.lora_a"),
            ):
                assert torch.equal(_values(model, name), tensors[source])
            assert "loop/layers/3/mlp/up_lora/pass_gate" not in model.parameters


def test_loop_adapter_refuses_foreign_tensors_and_metadata(tmp_path):
    tensors = _loop_tensors()
    extra = tmp_path / "extra.safetensors"
    save_file({**tensors, "coda.1.mlp.up_proj.lora_a": torch.zeros(4, 16)}, extra)
    with _checkpoint(tmp_path / "source", _loop_config(), {}) as source:
        with SafetensorsSource(extra) as companion:
            with pytest.raises(ValueError, match="without a parameter"):
                build_model(source, components=("text", "loop"),
                            companions={"loop": companion}, loop_metadata=_loop_metadata())
            for change in ({"mode": "plain"}, {"core_end": 5}, {"coda_lora_rank": 8},
                           {"per_pass_conditioning": False}, {"mixer_rank": 6}):
                with pytest.raises(ValueError):
                    build_model(source, components=("text", "loop"),
                                companions={"loop": companion},
                                loop_metadata=_loop_metadata(**change))
        with pytest.raises(ValueError, match="pre_norm requires mtp"):
            build_model(source, mtp_hidden="pre_norm")


def _mtp_head():
    """A full-attention MTP head over _loop_config()'s text widths."""
    h, q, kv, inter = 16, 2 * 2 * 8, 8, 24
    shapes = {"mtp.fc.weight": (h, 2 * h), "mtp.pre_fc_norm_embedding.weight": (h,),
              "mtp.pre_fc_norm_hidden.weight": (h,), "mtp.norm.weight": (h,),
              "mtp.layers.0.input_layernorm.weight": (h,),
              "mtp.layers.0.post_attention_layernorm.weight": (h,),
              "mtp.layers.0.self_attn.q_proj.weight": (q, h),
              "mtp.layers.0.self_attn.k_proj.weight": (kv, h),
              "mtp.layers.0.self_attn.v_proj.weight": (kv, h),
              "mtp.layers.0.self_attn.o_proj.weight": (h, 16),
              "mtp.layers.0.self_attn.q_norm.weight": (8,),
              "mtp.layers.0.self_attn.k_norm.weight": (8,),
              "mtp.layers.0.mlp.gate_proj.weight": (inter, h),
              "mtp.layers.0.mlp.up_proj.weight": (inter, h),
              "mtp.layers.0.mlp.down_proj.weight": (h, inter)}
    return {name: (torch.arange(torch.Size(shape).numel()).float() * 0.37 + index).sin()
            .reshape(shape) for index, (name, shape) in enumerate(sorted(shapes.items()))}


def test_loop_adapter_overlay_holds_only_its_components(tmp_path):
    from tools.artifact.codecs.direct import decode_direct
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ArtifactError, binding_parts, parse_directory
    from tools.convert.official_recipes import RECIPES
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe

    tensors = _loop_tensors()
    save_file(tensors, tmp_path / "adapter.safetensors")
    save_file(_mtp_head(), tmp_path / "head.safetensors")
    output = tmp_path / "adapter.ninfer"
    with (_checkpoint(tmp_path / "source", _loop_config(), {}) as source,
          SafetensorsSource(tmp_path / "adapter.safetensors") as loop,
          SafetensorsSource(tmp_path / "head.safetensors") as head):
        model = build_model(source, components=("loop", "mtp"),
                            companions={"loop": loop, "mtp": head},
                            loop_metadata=_loop_metadata(), mtp_hidden="pre_norm")
        assert model.overlay and set(model.components) == {"loop", "mtp"}
        assert all(c["target"] == "text" for c in model.components.values())
        assert all(name.startswith(("loop/", "mtp/")) for name in model.parameters)
        assert not model.resources
        recipe = Recipe(model)
        RECIPES["loop_adapter"](model, recipe, {})
        convert(model, recipe, output, device="cpu", rows_per_chunk=4)
        with pytest.raises(ValueError, match="selects loop"):
            build_model(source, components=("mtp",))
        with pytest.raises(ValueError, match="no frontend resources"):
            build_model(source, components=("loop",), companions={"loop": loop},
                        loop_metadata=_loop_metadata(), resource_overrides={"tokenizer.json": "x"})
        text = build_model(source)
        with pytest.raises(ValueError, match="loop_adapter converts"):
            RECIPES["loop_adapter"](text, Recipe(text), {})
    with Artifact(output) as artifact:
        directory = artifact.directory
        assert directory.metadata["overlay"] is True and len(directory.files) == 1
        assert set(directory.components) == {"loop", "mtp"}
        assert directory.components["mtp"]["config"]["hidden_input"] == "pre_norm"
        assert all(name.startswith(("loop/", "mtp/")) for name in directory.bindings)

        def stored(name):
            (parent, begin, end), = binding_parts(directory.bindings[name], artifact.by_id)
            return artifact.object(parent), begin, end

        assert stored("mtp/input_projection")[0].format == "q8_g32_fp16"
        obj, begin, end = stored("loop/entry/down")
        assert obj.format == "fp32"
        value = decode_direct(artifact.read_object(obj.id), "fp32", obj.shape).flatten()
        assert torch.equal(value[begin:end].reshape(8, 32), tensors["workspace_entry.entry_a"])
        raw = directory.to_json()
    for change, message in (
        (lambda d: d["components"]["loop"].update(target="mtp"), "targets a base component"),
        (lambda d: d["components"]["loop"].pop("target"), "needs a target"),
        (lambda d: d["bindings"].update({"text/extra": d["bindings"]["loop/entry/down"]}),
         "outside the overlay"),
        (lambda d: d["metadata"].update(overlay="yes"), "must be a boolean"),
    ):
        bad = deepcopy(raw)
        change(bad)
        with pytest.raises(ArtifactError, match=message):
            parse_directory(bad, entry_name=output.name)
