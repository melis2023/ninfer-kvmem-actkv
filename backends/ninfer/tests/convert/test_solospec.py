"""The SoloSpec draft adapter: PEFT files to per-module LoRA factors."""

import json

import numpy as np
import pytest

from tools.convert.solospec import read_config, read_factors


def write_adapter(directory, tensors, **config):
    from safetensors.numpy import save_file

    base = {"r": 4, "lora_alpha": 8, "peft_type": "LORA", "fan_in_fan_out": False}
    base.update(config)
    (directory / "adapter_config.json").write_text(json.dumps(base), encoding="utf-8")
    save_file(tensors, str(directory / "adapter_model.safetensors"))


def test_factors_map_to_modules_and_scale(tmp_path):
    rng = np.random.default_rng(7)
    a = rng.normal(size=(4, 16)).astype(np.float32)
    b = rng.normal(size=(8, 4)).astype(np.float32)
    write_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b,
        },
        r=4,
        lora_alpha=8,
    )
    config = read_config(tmp_path)
    factors = read_factors(tmp_path, config)
    assert [f.module for f in factors] == ["model.layers.0.self_attn.q_proj"]
    one = factors[0]
    assert one.scale == pytest.approx(2.0)
    assert one.rank == 4 and one.input_size == 16 and one.output_size == 8
    np.testing.assert_allclose(one.a, a)
    np.testing.assert_allclose(one.b, b)
    # The adapter's product is what the draft pass adds to the layer's own output.
    x = rng.normal(size=(16, 3)).astype(np.float32)
    np.testing.assert_allclose(one.scale * one.b @ (one.a @ x), 2.0 * b @ (a @ x), rtol=1e-5)


def test_modules_are_sorted_and_each_needs_both_halves(tmp_path):
    a = np.ones((4, 4), dtype=np.float32)
    b = np.ones((4, 4), dtype=np.float32)
    write_adapter(
        tmp_path,
        {
            "base_model.model.z.lora_A.weight": a,
            "base_model.model.z.lora_B.weight": b,
            "base_model.model.a.lora_A.weight": a,
            "base_model.model.a.lora_B.weight": b,
        },
    )
    assert [f.module for f in read_factors(tmp_path)] == ["a", "z"]

    write_adapter(tmp_path, {"base_model.model.only_a.lora_A.weight": a})
    with pytest.raises(ValueError, match="only one of A and B"):
        read_factors(tmp_path)


def test_fan_in_fan_out_transposes_a(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)  # stored [in, rank] for conv1d
    b = np.ones((5, 4), dtype=np.float32)
    write_adapter(
        tmp_path,
        {
            "base_model.model.conv.lora_A.weight": a,
            "base_model.model.conv.lora_B.weight": b,
        },
        r=4,
        fan_in_fan_out=True,
    )
    one = read_factors(tmp_path)[0]
    assert one.a.shape == (4, 3)
    np.testing.assert_allclose(one.a, a.T)


def test_without_config_the_rank_is_inferred(tmp_path):
    from safetensors.numpy import save_file

    a = np.ones((8, 6), dtype=np.float32)
    b = np.ones((5, 8), dtype=np.float32)
    save_file(
        {
            "base_model.model.m.lora_A.weight": a,
            "base_model.model.m.lora_B.weight": b,
        },
        str(tmp_path / "adapter_model.safetensors"),
    )
    inferred = read_factors(tmp_path)
    assert inferred[0].rank == 8 and inferred[0].scale == pytest.approx(1.0)
    scaled = read_factors(tmp_path, alpha=16.0)
    assert scaled[0].scale == pytest.approx(2.0)


def test_rank_mismatch_is_refused(tmp_path):
    write_adapter(
        tmp_path,
        {
            "base_model.model.x.lora_A.weight": np.ones((3, 4), dtype=np.float32),
            "base_model.model.x.lora_B.weight": np.ones((4, 3), dtype=np.float32),
        },
        r=4,
    )
    with pytest.raises(ValueError, match="does not match rank"):
        read_factors(tmp_path)
