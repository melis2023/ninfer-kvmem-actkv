"""The looped FP64 reference of DeepSeek-V4.1 (tools/reference/deepseek_v41_loop.py) over the tiny
release of tests/convert/test_deepseek_v41.py: its passes and runs against the base reference."""

from __future__ import annotations

import json

import numpy as np
from safetensors.numpy import load_file, save_file

from tests.convert.test_deepseek_v41 import _gguf_kv, _loop_export, _release
from tools.convert.deepseek_v41 import GGUFShards
from tools.reference import deepseek_v41, deepseek_v41_loop

# Five blocks: kv sources 1 and 2 (the candidate source), index sources 1-3; the core is block 3,
# the coda block 4.
RATIOS = [0, 2, 1, 1, 1]
KV = dict(**{"deepseek41.block_count": 5, "deepseek41.attention.compress_ratios": RATIOS + [0],
             "deepseek41.index_source_layer_ids": [1, 2, 3],
             "deepseek41.swiglu_clamp_exp": [10.0] * 5,
             "deepseek41.swiglu_clamp_shexp": [10.0] * 5})
IDS = [0, 7, 19, 3, 44, 101, 12, 9, 88, 17, 230, 5]


def _logits(first, export, runs, threads=1):
    # Without the Engram: the tiny release's hash constants are not the release's derivation.
    with GGUFShards(first) as gguf:
        ctx = deepseek_v41.Context(gguf, None, IDS, threads)
        return deepseek_v41_loop.looped(ctx, deepseek_v41_loop.LoopExport(export), runs)


def _zeroed(export):
    """The export with its gates and every update's B zero: each pass gives pass 0's streams."""
    entry = load_file(str(export / "entry.safetensors"))
    for name in entry:
        if name.endswith((".gs", ".gm")):
            entry[name] = np.zeros_like(entry[name])
    save_file(entry, str(export / "entry.safetensors"))
    for region in ("core", "coda"):
        tensors = load_file(str(export / region / "adapter.safetensors"))
        for name in tensors:
            if name.endswith(".lora_b"):
                tensors[name] = np.zeros_like(tensors[name])
        save_file(tensors, str(export / region / "adapter.safetensors"))
    return export


def test_one_pass_is_the_base_model_and_a_zero_adapter_changes_nothing(tmp_path):
    _, first, _, _ = _release(tmp_path, _gguf_kv(**KV), ratios=RATIOS)
    export = _loop_export(tmp_path / "export", sha=False)
    with GGUFShards(first) as gguf:
        base = deepseek_v41.forward(gguf, None, IDS)["logits"]
    runs = [(1, 0.0, "prev"), (2, 0.0, "prev"), (3, 0.3, "first")]
    looped = _logits(first, export, runs)
    assert np.array_equal(looped[runs[0]], base)
    assert not np.allclose(looped[runs[1]], base)
    assert not np.allclose(looped[runs[2]], looped[runs[1]])
    zero = _logits(first, _zeroed(export), runs)
    for run in runs:
        assert np.array_equal(zero[run], base), run


def test_loopcd_extrapolates_from_its_reference_pass(tmp_path):
    _, first, _, _ = _release(tmp_path, _gguf_kv(**KV), ratios=RATIOS)
    export = _loop_export(tmp_path / "export", sha=False)
    runs = [(2, 0.0, "prev"), (2, 0.5, "prev"), (2, 0.5, "first"), (3, 0.5, "prev"),
            (3, 0.5, "first")]
    looped = _logits(first, export, runs)
    # Two passes: the pass before the last is the first.
    assert np.array_equal(looped[runs[1]], looped[runs[2]])
    assert not np.allclose(looped[runs[1]], looped[runs[0]])
    assert not np.allclose(looped[runs[3]], looped[runs[4]])
