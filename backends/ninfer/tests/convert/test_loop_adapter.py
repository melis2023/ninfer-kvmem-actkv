"""Loop adapters for Qwen3.8-Flash-Next in the published layouts (tools/convert/loop_adapter.py)."""

from __future__ import annotations

from copy import deepcopy
import json

import pytest
import torch
from safetensors.torch import save_file

from tests.convert.test_qwen4_exp import _tiny_config
from tools.convert.loop_adapter import V1, V3, read_adapter
from tools.convert.qwen4_exp import build_model, loop_config
from tools.convert.sources.safetensors import SafetensorsSource

# The tiny model: hidden 8 over two streams (stack width 16), layers GDN, GDN, GDN, attention; an
# adapter with core layers 1-2 and the attention layer as its coda, max_passes 4 (three gate rows).
H, STREAMS, SLOTS, RANK = 8, 2, 3, 4
WIDTH = H * STREAMS
GDN = {"linear_attn.in_proj_qkv": (H, 8), "linear_attn.in_proj_z": (H, 4),
       "linear_attn.in_proj_a": (H, 2), "linear_attn.in_proj_b": (H, 2),
       "linear_attn.out_proj": (4, H)}
ATTENTION = {"self_attn.q_proj": (H, 16), "self_attn.k_proj": (H, 4),
             "self_attn.v_proj": (H, 4), "self_attn.o_proj": (8, H)}
FFN = {"mlp.gate": (H, 3), "mlp.shared_expert.gate_proj": (H, 4),
       "mlp.shared_expert.up_proj": (H, 4), "mlp.shared_expert.down_proj": (4, H)}


def _config():
    config = _tiny_config()
    config["text_config"].update(
        num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
        ple_layer_ids=[2])
    return config


def _values(shape, seed):
    count = torch.Size(shape).numel()
    return ((torch.arange(count, dtype=torch.float32) * 0.37 + seed).sin() / 8).reshape(shape)


def _gains():
    """Zero-centred norm weights w and their gains fl32(1 + w), as both layouts store them."""
    w = {name: _values((STREAMS, H), seed) for seed, name in enumerate(
        ("workspace_entry.norm_s.weight", "workspace_entry.norm_a.weight",
         "mixer.1", "mixer.2"), start=100)}
    return w, {name: value + 1.0 for name, value in w.items()}


def _tensors(layout, *, modules=None, mixers=(1, 2), router_experts=3, bridges=True):
    """One adapter in `layout`: the same values in either layout."""
    w, gains = _gains()
    v1 = layout == V1
    out = {}

    def vector(name, value):
        out[name] = value if v1 else value.reshape(-1)

    def table(name, value):
        out[name] = value.reshape(SLOTS, STREAMS, H) if v1 else value.reshape(SLOTS, WIDTH)

    seed = 0

    def next_values(shape):
        nonlocal seed
        seed += 1
        return _values(shape, seed)

    for field in ("norm_s", "norm_a"):
        name = f"workspace_entry.{field}.weight"
        vector(name, w[name] if v1 else gains[name])
    out["workspace_entry.entry_a"] = next_values((RANK, 2 * WIDTH))
    out["workspace_entry.entry_b"] = next_values((WIDTH, RANK))
    for field in ("g_state", "g_mix"):
        vector(f"workspace_entry.{field}_base", next_values((STREAMS, H)))
        table(f"workspace_entry.{field}_pass", next_values((SLOTS, WIDTH)))
        table(f"workspace_entry.{field}_rem", next_values((SLOTS, WIDTH)))
    for layer in mixers:
        prefix = f"cross_pass_mixers.{layer}." if v1 else f"core_steps.{layer - 1}.mixer."
        vector(prefix + "norm.weight", w[f"mixer.{layer}"] if v1 else gains[f"mixer.{layer}"])
        out[prefix + "mix_a"] = next_values((RANK, WIDTH))
        out[prefix + "mix_b"] = next_values((WIDTH, RANK))
        for base, field in (("delta_kappa", "dkappa"), ("gamma", "gamma")):
            vector(prefix + base, next_values((STREAMS, H)))
            table(prefix + field + "_pass", next_values((SLOTS, WIDTH)))
            table(prefix + field + "_rem", next_values((SLOTS, WIDTH)))
    if modules is None:
        modules = {1: {**GDN, **FFN}, 2: {**GDN, **FFN}, 3: {**ATTENTION, **FFN}}
    for layer, updates in modules.items():
        for module, (inputs, outputs) in updates.items():
            if module == "mlp.gate":
                outputs = router_experts
            if v1:
                prefix = f"layers.{layer}.{module}" + (".lora_proj." if module == "mlp.gate"
                                                        else ".")
            elif layer < 3:
                prefix = f"core_steps.{layer - 1}.layer.{module}."
            else:
                prefix = f"coda.{layer - 3}.{module}."
            out[prefix + "lora_a"] = next_values((RANK, inputs))
            out[prefix + "lora_b"] = next_values((outputs, RANK))
            if layer < 3:
                out[prefix + "pass_delta"] = next_values((SLOTS, RANK))
                out[prefix + "rem_delta"] = next_values((SLOTS, RANK))
    if bridges and not v1:
        out["dflash_bridges.layer_2.norm.weight"] = torch.ones(H)
        out["dflash_bridges.layer_2.proj_a"] = torch.zeros(4, H)
        out["dflash_bridges.layer_2.proj_b"] = torch.zeros(H, 4)
    return out


def _metadata(layout, **changes):
    loop = {"core_start": 1, "core_end": 3, "num_passes": 2, "max_passes": 4,
            "max_trained_passes": 3, "hc_count": STREAMS, "hidden_size": H, "entry_rank": RANK,
            "mixer_rank": RANK, "lora_rank": RANK, "lora_alpha": 8.0, "coda_lora_rank": RANK,
            "coda_lora_layers": 1, "per_pass_conditioning": True, "loop_cd_omega": 0.0,
            "loop_cd_ref": "prev"}
    if layout == V1:
        loop.update(mixer_layers=[1, 2], gate_lora_rank=RANK, coda_gate_lora_rank=RANK,
                    s_hat_mode="mul_ref_rms", mixer_source="core_exit",
                    loop_cd_rms_mode="global", loop_cd_rms_match=True)
        metadata = {"format": V1, "version": 1, "loop_config": loop}
    else:
        loop.update(mode="gated_workspace", lora_moe_router=True, router_lora_rank=RANK,
                    coda_router_lora_rank=RANK)
        metadata = {"version": 3, "loop_config": loop}
    for key, value in changes.items():
        if value is None:
            loop.pop(key, None)
        else:
            loop[key] = value
    return metadata


def _base(tmp_path, config=None):
    root = tmp_path / "base"
    root.mkdir(exist_ok=True)
    (root / "config.json").write_text(json.dumps(config or _config()))
    return SafetensorsSource(root)


def _overlay(tmp_path, layout, tensors=None, metadata=None, *, layers=None, name="adapter"):
    path = tmp_path / f"{name}-{layout}.safetensors"
    save_file(_tensors(layout) if tensors is None else tensors, path)
    with _base(tmp_path) as base, SafetensorsSource(path) as store:
        model = build_model(base, components=("loop",), companions={"loop": store},
                            loop_metadata=metadata or _metadata(layout), layers=layers)
        values = {name: p.source.values().clone() for name, p in model.parameters.items()}
        return model, values


def test_both_flash_next_layouts_give_the_same_parameters(tmp_path):
    v3, v3_values = _overlay(tmp_path, V3)
    v1, v1_values = _overlay(tmp_path, V1)
    assert v3.overlay and set(v3.components) == {"loop"}
    assert v3.components["loop"] == v1.components["loop"]
    assert v3.components["loop"]["config"] == {
        "architectures": ["LoopedQwen4ExpAdapter"], "core_layers": [1, 3],
        "coda_lora_layers": 1, "lora_rank": 4, "coda_lora_rank": 4, "router_rank": 4,
        "coda_router_rank": 4, "lora_alpha": 8.0, "mixer_rank": 4, "entry_rank": 4,
        "mixer_layers": [1, 2], "mixer_source": "core_exit", "entry_scale": "reference_rms",
        "gate_slots": 3, "trained_passes": 3, "max_passes": 4, "passes": 2,
        "loop_cd": {"omega": 0.0, "reference": "previous", "rms_match": True, "scope": "stack"}}
    assert set(v3_values) == set(v1_values)
    for name in v3_values:
        assert torch.equal(v3_values[name], v1_values[name]), name
    assert all(p.direct_format == "fp32" and not p.inputs for p in v3.parameters.values())
    # A version-1 norm holds w; the parameter is the gain fl32(1 + w) the reference multiplies by.
    w, gains = _gains()
    assert torch.equal(v1_values["loop/entry/state_norm"],
                       gains["workspace_entry.norm_s.weight"].reshape(-1))
    assert torch.equal(v1_values["loop/layers/2/mixer/norm"], gains["mixer.2"].reshape(-1))
    # The entry and both mixers: 10 + 2 * 9. A core GDN layer: 9 updates of 4 tensors; the coda
    # attention layer: 8 updates of 2, the query's up split in two.
    assert len(v3_values) == 10 + 2 * 9 + 2 * 9 * 4 + 8 * 2 + 1
    raw = _tensors(V3)
    split = raw["coda.0.self_attn.q_proj.lora_b"].reshape(2, 2, 4, RANK)
    assert torch.equal(v3_values["loop/layers/3/attention/query_lora/up_query"],
                       split[:, 0].reshape(-1))
    assert torch.equal(v3_values["loop/layers/3/attention/query_lora/up_gate"],
                       split[:, 1].reshape(-1))
    for name, source in (
        ("loop/layers/1/gdn/z_lora/up", "core_steps.0.layer.linear_attn.in_proj_z.lora_b"),
        ("loop/layers/2/moe/router_lora/pass_gate", "core_steps.1.layer.mlp.gate.pass_delta"),
        ("loop/layers/3/moe/router_lora/down", "coda.0.mlp.gate.lora_a"),
        ("loop/layers/1/moe/shared/down_lora/remaining_gate",
         "core_steps.0.layer.mlp.shared_expert.down_proj.rem_delta"),
        ("loop/entry/mix_gate_pass", "workspace_entry.g_mix_pass"),
        ("loop/layers/1/mixer/kappa_remaining", "core_steps.0.mixer.dkappa_rem"),
    ):
        assert torch.equal(v3_values[name], raw[source].reshape(-1)), name
    assert "loop/layers/3/moe/router_lora/pass_gate" not in v3_values
    assert "loop/layers/3/mixer/norm" not in v3_values


def test_version_one_defaults_and_a_layer_slice(tmp_path):
    modules = {1: {**GDN, "mlp.gate": FFN["mlp.gate"]}, 2: GDN, 3: ATTENTION}
    tensors = _tensors(V1, modules=modules, mixers=(2,))
    # LoopNextConfig's defaults for metadata it does not read as version 3.
    metadata = _metadata(V1, mixer_layers=[2], gate_lora_rank=RANK, coda_gate_lora_rank=None,
                         s_hat_mode=None, mixer_source=None, loop_cd_rms_mode=None,
                         loop_cd_ref=None, loop_cd_omega=None, max_trained_passes=None,
                         num_passes=None)
    model, values = _overlay(tmp_path, V1, tensors, metadata)
    config = model.components["loop"]["config"]
    assert (config["mixer_layers"], config["mixer_source"], config["entry_scale"]) == (
        [2], "layer_tap", "rms_match")
    assert (config["router_rank"], config["coda_router_rank"]) == (4, 0)
    assert (config["trained_passes"], config["passes"]) == (4, 3)
    assert config["loop_cd"] == {"omega": 0.15, "reference": "first", "rms_match": True,
                                 "scope": "stream"}
    assert "loop/layers/1/mixer/norm" not in values and "loop/layers/2/mixer/up" in values
    assert "loop/layers/2/moe/router_lora/down" not in values
    # A slice of source layers 1-3 numbers them 0-2.
    sliced, sliced_values = _overlay(tmp_path, V1, tensors, metadata, layers=(1, 4))
    assert sliced.overlay_target["num_hidden_layers"] == 3
    assert sliced.components["loop"]["config"]["core_layers"] == [0, 2]
    assert sliced.components["loop"]["config"]["mixer_layers"] == [1]
    assert torch.equal(sliced_values["loop/layers/0/gdn/qkv_lora/up"],
                       values["loop/layers/1/gdn/qkv_lora/up"])
    with pytest.raises(ValueError, match="outside the target's layers"):
        _overlay(tmp_path, V1, tensors, metadata, layers=(2, 4))


def test_the_adapter_joins_a_model_and_an_overlay_artifact(tmp_path):
    from tools.artifact.codecs.direct import decode_direct
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import binding_parts
    from tools.convert.official_recipes import RECIPES
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe

    save_file(_tensors(V1), tmp_path / "adapter.safetensors")
    output = tmp_path / "adapter.ninfer"
    with _base(tmp_path) as base, SafetensorsSource(tmp_path / "adapter.safetensors") as store:
        for root in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            (base.root / root).write_text(json.dumps(
                {"model": {"vocab": {str(i): i for i in range(6)}}} if root == "tokenizer.json"
                else {}))
        (base.root / "chat_template.jinja").write_text("{{ messages }}")
        model = build_model(base, components=("text", "loop"), companions={"loop": store},
                            loop_metadata=_metadata(V1))
        assert {"text", "ngram", "loop"} == set(model.components)
        assert model.components["loop"]["target"] == "text"
        assert "loop/layers/3/attention/key_lora/up" in model.parameters
        overlay = build_model(base, components=("loop",), companions={"loop": store},
                              loop_metadata=_metadata(V1))
        recipe = Recipe(overlay)
        RECIPES["loop_adapter"](overlay, recipe, {})
        convert(overlay, recipe, output, device="cpu", rows_per_chunk=4)
        with pytest.raises(ValueError, match="no frontend resources"):
            build_model(base, components=("loop",), companions={"loop": store},
                        loop_metadata=_metadata(V1), resource_overrides={"tokenizer.json": "x"})
        with pytest.raises(ValueError, match="requires its adapter source"):
            build_model(base, components=("loop",))
    _, gains = _gains()
    with Artifact(output) as artifact:
        directory = artifact.directory
        assert directory.metadata["overlay"] is True and set(directory.components) == {"loop"}
        (parent, begin, end), = binding_parts(directory.bindings["loop/entry/anchor_norm"],
                                              artifact.by_id)
        obj = artifact.object(parent)
        assert obj.format == "fp32"
        value = decode_direct(artifact.read_object(obj.id), "fp32", obj.shape).flatten()
        assert torch.equal(value[begin:end], gains["workspace_entry.norm_a.weight"].reshape(-1))


def test_matched_deltas_and_zero_updates(tmp_path):
    """Looped Qwen4-35B-A3B's forms: `delta_rms_match`, a core router's rank beside a coda without
    one, and low-rank updates whose lora_b is zero everywhere (its v1.0 trained none of them)."""
    def zeroed(layout, keep=()):
        return {name: value if not name.endswith("lora_b") or any(k in name for k in keep)
                else torch.zeros_like(value) for name, value in _tensors(layout).items()}

    # Every update zero: the entry and the mixers alone, the same from both layouts.
    v1, v1_values = _overlay(tmp_path, V1, zeroed(V1),
                             _metadata(V1, delta_rms_match=True, coda_gate_lora_rank=0))
    v3, v3_values = _overlay(tmp_path, V3, zeroed(V3),
                             _metadata(V3, delta_rms_match=True, coda_router_lora_rank=0))
    config = v1.components["loop"]["config"]
    assert config == v3.components["loop"]["config"]
    assert config["delta_scale"] == "rms_match"
    assert [config[key] for key in ("lora_rank", "coda_lora_rank", "router_rank",
                                    "coda_router_rank")] == [0, 0, 0, 0]
    assert (config["coda_lora_layers"], config["entry_rank"], config["mixer_rank"]) == (1, 4, 4)
    assert set(v1_values) == set(v3_values) and len(v1_values) == 10 + 2 * 9
    assert not any("_lora/" in name for name in v1_values)
    for name in v1_values:
        assert torch.equal(v1_values[name], v3_values[name]), name
    # One update with values: it alone is stored, its region's rank with it.
    kept = "core_steps.1.layer.mlp.gate."
    partial, values = _overlay(tmp_path, V3, zeroed(V3, keep=(kept,)), _metadata(V3))
    config = partial.components["loop"]["config"]
    assert "delta_scale" not in config
    assert (config["router_rank"], config["lora_rank"], config["coda_router_rank"]) == (4, 0, 0)
    assert {name for name in values if "_lora/" in name} == {
        "loop/layers/2/moe/router_lora/" + part
        for part in ("down", "up", "pass_gate", "remaining_gate")}
    with SafetensorsSource(tmp_path / f"adapter-{V3}.safetensors") as store:
        adapter = read_adapter(_metadata(V3), store)
        assert adapter.modules == {2: ("mlp.gate",)}
        assert {layer: len(found) for layer, found in adapter.zero_modules.items()} == {
            1: 9, 2: 8, 3: 8}
        assert len(adapter.dropped) == (9 + 8) * 4 + 8 * 2
        assert kept + "lora_b" not in adapter.dropped
    _refused(tmp_path, V1, "delta_rms_match must be a boolean",
             metadata=_metadata(V1, delta_rms_match="yes"))


def _refused(tmp_path, layout, message, *, tensors=None, metadata=None):
    with pytest.raises(ValueError, match=message):
        _overlay(tmp_path, layout, tensors, metadata, name="refused")


def test_adapters_the_engine_cannot_run_or_name_are_refused(tmp_path):
    extra = _tensors(V3)
    extra["core_steps.0.layer.self_attn.q_proj.lora_a"] = torch.zeros(RANK, H)
    extra["core_steps.0.layer.self_attn.q_proj.lora_b"] = torch.zeros(16, RANK)
    _refused(tmp_path, V3, "which a linear_attention layer lacks", tensors=extra)
    stray = _tensors(V3)
    stray["workspace_entry.extra"] = torch.zeros(2)
    _refused(tmp_path, V3, "without a parameter", tensors=stray)
    _refused(tmp_path, V3, "covers 5 experts, the target 3",
             tensors=_tensors(V3, router_experts=5))
    _refused(tmp_path, V3, "multiple of four",
             tensors={**_tensors(V3), "coda.0.mlp.gate.lora_a": torch.zeros(6, H),
                      "coda.0.mlp.gate.lora_b": torch.ones(3, 6)},
             metadata=_metadata(V3, coda_router_lora_rank=None))
    _refused(tmp_path, V3, "per_pass_conditioning",
             metadata=_metadata(V3, per_pass_conditioning=False))
    _refused(tmp_path, V3, "max_passes - 1 rows", metadata=_metadata(V3, max_passes=5))
    _refused(tmp_path, V3, "router_lora_rank 8 differs",
             metadata=_metadata(V3, router_lora_rank=8))
    _refused(tmp_path, V1, "mixer_layers differs", metadata=_metadata(V1, mixer_layers=[1]))
    _refused(tmp_path, V1, "names another format",
             metadata={**_metadata(V1), "format": "something-else"})
    _refused(tmp_path, V3, "num_passes exceeds", metadata=_metadata(V3, num_passes=5))
    # A version-3 bridge is a training loss: no parameter, no refusal.
    model, _ = _overlay(tmp_path, V3, _tensors(V3, bridges=True))
    assert not any("bridge" in name for name in model.parameters)
    path = tmp_path / "plain.safetensors"
    save_file(_tensors(V3), path)
    with SafetensorsSource(path) as store:
        adapter = read_adapter(_metadata(V3), store)
        assert adapter.layout == V3 and adapter.bridges
        latent = deepcopy(_config())["text_config"]
        latent.update(model_type="qwen4_exp_text")
        from tools.convert.qwen4_exp import text_config
        config = text_config({"architectures": ["Qwen4ExpForCausalLM"], "text_config": latent})
        config["latent_moe"] = {"width": 4, "groups": 1}
        with pytest.raises(ValueError, match="latent MoE has none"):
            loop_config(adapter, config)
