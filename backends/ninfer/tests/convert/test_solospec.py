"""The SoloSpec draft adapter: PEFT files to per-module LoRA factors."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools.convert.solospec import read_config, read_factors, read_solospec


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


def test_full_adapter_reads_tree_and_verifies_manifest(tmp_path):
    from safetensors.numpy import save_file

    a = np.ones((4, 8), dtype=np.float32)
    b = np.ones((6, 4), dtype=np.float32)
    write_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": a,
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": b,
        },
        r=4,
        lora_alpha=8,
    )
    (tmp_path / "litetree").mkdir()
    (tmp_path / "litetree" / "config.json").write_text(
        json.dumps({"K": 20, "d_embed": 8, "hid": 4}), encoding="utf-8")
    save_file({"M.weight": np.zeros((4, 4), dtype=np.float32)},
              str(tmp_path / "litetree" / "head.safetensors"))
    hashes = {}
    for name in ("adapter_config.json", "adapter_model.safetensors",
                 "litetree/config.json", "litetree/head.safetensors"):
        hashes[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"files_sha256": hashes}),
                                            encoding="utf-8")

    adapter = read_solospec(tmp_path)
    assert len(adapter.factors) == 1
    assert adapter.scale == pytest.approx(2.0)
    assert adapter.litetree is not None and adapter.litetree.key_count == 20
    assert adapter.litetree.tensors["M.weight"].shape == (4, 4)
    assert sorted(adapter.verified_files) == sorted(hashes)

    # A changed byte under a manifest breaks the read.
    with (tmp_path / "litetree" / "config.json").open("a", encoding="utf-8") as fh:
        fh.write(" ")
    with pytest.raises(ValueError, match="does not match the manifest"):
        read_solospec(tmp_path)


RELEASED = Path(r"I:\model\loras\solospec")


@pytest.mark.skipif(not (RELEASED / "manifest.json").exists(),
                    reason="the released SoloSpec adapter is not downloaded")
def test_released_adapter():
    adapter = read_solospec(RELEASED)
    assert len(adapter.factors) == 64
    assert adapter.factors[0].rank == 128
    assert adapter.scale == pytest.approx(2.0)
    assert adapter.litetree is not None and adapter.litetree.key_count == 20
    assert len(adapter.litetree.tensors) == 17
    assert sorted(adapter.verified_files) == sorted(
        ["adapter_config.json", "adapter_model.safetensors", "litetree/config.json",
         "litetree/head.safetensors"])

def test_lora_bin_round_trip(tmp_path):
    from tools.convert.solospec import read_lora_bin, write_lora_bin

    write_adapter(
        tmp_path,
        {
            "base_model.model.model.layers.1.linear_attn.out_proj.lora_A.weight":
                np.arange(12, dtype=np.float32).reshape(4, 3),
            "base_model.model.model.layers.1.linear_attn.out_proj.lora_B.weight":
                np.ones((5, 4), dtype=np.float32),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight":
                np.ones((4, 3), dtype=np.float32),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight":
                np.ones((5, 4), dtype=np.float32),
        },
        r=4,
        lora_alpha=8,
    )
    adapter = read_solospec(tmp_path, verify=False)
    path = tmp_path / "adapter.lora"
    write_lora_bin(adapter, path)
    entries = read_lora_bin(path)
    assert [(layer, kind) for layer, kind, _ in entries] == [(0, 0), (1, 1)]
    assert entries[1][2].scale == pytest.approx(2.0)
    np.testing.assert_allclose(entries[1][2].a, np.arange(12, dtype=np.float32).reshape(4, 3))

def test_tree_bin_round_trip(tmp_path):
    from tools.convert.solospec import read_tree_bin, write_tree_bin

    head = read_solospec(RELEASED).litetree if (RELEASED / "manifest.json").exists() else None
    if head is None:
        pytest.skip("the released LiteTree head is not downloaded")
    path = tmp_path / "head.tree"
    write_tree_bin(head, path)
    back = read_tree_bin(path)
    assert sorted(back) == sorted(head.tensors)
    for name, value in head.tensors.items():
        np.testing.assert_array_equal(back[name], value)