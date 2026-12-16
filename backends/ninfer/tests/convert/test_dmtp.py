"""Configuration boundaries of the Qwen4 DMTP companion."""

import json
import os
from pathlib import Path

import pytest

from tools.convert.dmtp import build_model, dmtp_config, is_dmtp
from tools.convert.sources.safetensors import SafetensorsSource


def test_distinguish_mtp_prefix():
    assert not is_dmtp({"architectures": ["DFlash2DraftModel"], "dflash_config": {}})
    assert not is_dmtp({"dflash_config": {"mtp": True}})
    assert is_dmtp({"dflash_config": {"mtp_prefix": True}})


@pytest.fixture
def checkpoint():
    path = os.getenv("NINFER_DMTP_CHECKPOINT")
    if not path:
        pytest.skip("set NINFER_DMTP_CHECKPOINT to the Qwen4-35B-A3B DMTP directory")
    return Path(path)


def test_dmtp_payload(checkpoint):
    with SafetensorsSource(checkpoint) as store:
        model = build_model(store)
        names = {name.removeprefix("dmtp/").replace("/", ".") for name in model.parameters}
        assert names == set(store.weight_map)
        assert not model.resources
        assert model.parameters["dmtp/fc/weight"].shape == (2048, 10240)
        assert model.parameters["dmtp/mtp_prefix_conditioner/proj/weight"].shape == (2048, 256)


@pytest.mark.parametrize("key,value", [
    ("target_layer_ids", [0, 10, 20, 30, 38]),
    ("scored_query_slots", [2, 3, 4, 5, 6, 7]),
    ("mtp_t1_residual_norm_zero_centered_gamma", True),
    ("mtp_prefix", False),
    ("swa_window_size", 2049),
    ("mask_token_id", 248281),
    ("selector_top_k", 32),
    ("feature_source", "mean"),
])
def test_reject_incompatible_companion(checkpoint, key, value):
    raw = json.loads((checkpoint / "config.json").read_text())
    raw["dflash_config"][key] = value
    with pytest.raises(ValueError, match=key):
        dmtp_config(raw)
