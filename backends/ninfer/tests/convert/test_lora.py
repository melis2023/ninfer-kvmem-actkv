"""A PEFT LoRA adapter merged into a checkpoint while the converter reads it."""

from __future__ import annotations

import json
from math import sqrt

import pytest
import torch
from safetensors.torch import save_file

from tools.convert.sources.lora import LoraSource
from tools.convert.sources.safetensors import SafetensorsSource, tensor_source

EXPERTS, INNER, HIDDEN, RANK = 3, 6, 8, 2
TEXT = "model.language_model.layers.0."


def _random(*shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / "base"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"text_config": {}}))
    tensors = {
        "model.language_model.embed_tokens.weight": _random(10, HIDDEN, seed=1),
        "lm_head.weight": _random(10, HIDDEN, seed=2),
        TEXT + "self_attn.q_proj.weight": _random(HIDDEN, HIDDEN, seed=3),
        TEXT + "input_layernorm.weight": _random(HIDDEN, seed=4),
        TEXT + "mlp.experts.gate_up_proj": _random(EXPERTS, 2 * INNER, HIDDEN, seed=5),
        TEXT + "mlp.experts.down_proj": _random(EXPERTS, HIDDEN, INNER, seed=6),
    }
    tensors = {name: value.to(torch.bfloat16) for name, value in tensors.items()}
    save_file(tensors, str(root / "model.safetensors"))
    return root, tensors


def _adapter(tmp_path, tensors, **config):
    root = tmp_path / "adapter"
    root.mkdir()
    (root / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": RANK, "lora_alpha": 6, "bias": "none", **config}))
    save_file({"base_model.model." + name: value.contiguous() for name, value in tensors.items()},
              str(root / "adapter_model.safetensors"))
    return root


def _pair(module, outputs, inputs, rank=RANK, seed=11):
    return {module + ".lora_A.weight": _random(rank, inputs, seed=seed),
            module + ".lora_B.weight": _random(outputs, rank, seed=seed + 1)}


def _values(source, name, shape):
    return tensor_source(source, name, shape).values().reshape(shape)


def test_a_linear_update_is_added_in_fp32_in_any_range(checkpoint, tmp_path):
    root, tensors = checkpoint
    # The adapter names the text model as its own class, without the checkpoint's `language_model`.
    factors = _pair("model.layers.0.self_attn.q_proj", HIDDEN, HIDDEN)
    a, b = factors.values()
    adapter = _adapter(tmp_path, factors)
    name = TEXT + "self_attn.q_proj.weight"
    expected = tensors[name].float() + 6 / RANK * torch.einsum("or,ri->oi", b, a)
    with SafetensorsSource(root) as base, LoraSource(base, adapter) as source:
        assert source.updated == (name,)
        assert source.describe(name).dtype == "F32"
        torch.testing.assert_close(_values(source, name, (HIDDEN, HIDDEN)), expected)
        whole = source.read_flat(name)
        # Ranges that start and end inside a row read the same sums.
        for begin, end in ((0, 5), (3, 8), (7, 30), (HIDDEN * HIDDEN - 1, HIDDEN * HIDDEN), (4, 4)):
            assert torch.equal(source.read_flat(name, begin, end), whole[begin:end])
        other = TEXT + "input_layernorm.weight"
        assert torch.equal(source.read_flat(other), tensors[other])


def test_the_scale_follows_the_adapter(checkpoint, tmp_path):
    root, tensors = checkpoint
    factors = _pair("model.layers.0.self_attn.q_proj", HIDDEN, HIDDEN, rank=4)
    a, b = factors.values()
    # Rank 4 of these tensors, not the configuration's default 2 (PEFT's rank_pattern).
    adapter = _adapter(tmp_path, factors, use_rslora=True, rank_pattern={"q_proj": 4},
                       alpha_pattern={"k_proj": 3, r"layers\.0\.self_attn\.q_proj": 10})
    name = TEXT + "self_attn.q_proj.weight"
    with SafetensorsSource(root) as base, LoraSource(base, adapter) as source:
        torch.testing.assert_close(_values(source, name, (HIDDEN, HIDDEN)),
                                   tensors[name].float() + 10 / sqrt(4) * b @ a)


@pytest.mark.parametrize("role,outputs,inputs", [("gate_up_proj", 2 * INNER, HIDDEN),
                                                 ("down_proj", HIDDEN, INNER)])
def test_a_stacked_expert_update(checkpoint, tmp_path, role, outputs, inputs):
    root, tensors = checkpoint
    # PEFT names only the module: the factors' shapes choose between its two parameters.
    factors = _pair("model.layers.0.mlp.experts", outputs, inputs, rank=RANK * EXPERTS)
    a, b = factors.values()
    # PEFT's patterns name a targeted parameter itself.
    adapter = _adapter(tmp_path, factors, target_parameters=["mlp.experts." + role],
                       alpha_pattern={"experts": 100, role: 9})
    name = TEXT + "mlp.experts." + role
    delta = torch.einsum("ore,eri->eoi", b.reshape(outputs, RANK, EXPERTS),
                         a.reshape(EXPERTS, RANK, inputs))
    expected = tensors[name].float() + 9 / RANK * delta
    with SafetensorsSource(root) as base, LoraSource(base, adapter) as source:
        assert source.updated == (name,)
        shape = (EXPERTS, outputs, inputs)
        torch.testing.assert_close(_values(source, name, shape), expected)
        # One expert's matrix, as the converter reads it.
        one = tensor_source(source, name, (outputs, inputs), offset=outputs * inputs,
                            source_shape=shape)
        torch.testing.assert_close(one.rows(1, outputs), expected[1, 1:])


def test_both_expert_parameters_of_one_module(checkpoint, tmp_path):
    root, _ = checkpoint
    adapter = _adapter(tmp_path, {
        **_pair("model.layers.0.mlp.experts", HIDDEN, INNER, rank=RANK * EXPERTS),
        **_pair("model.layers.0.mlp.experts.base_layer", 2 * INNER, HIDDEN, rank=RANK * EXPERTS)})
    with SafetensorsSource(root) as base, LoraSource(base, adapter) as source:
        assert source.updated == (TEXT + "mlp.experts.down_proj", TEXT + "mlp.experts.gate_up_proj")


def test_embeddings_and_replaced_tensors(checkpoint, tmp_path):
    root, tensors = checkpoint
    head = _random(10, HIDDEN, seed=21)
    norm = _random(HIDDEN, seed=22)
    a, b = _random(RANK, 10, seed=23), _random(HIDDEN, RANK, seed=24)
    adapter = _adapter(tmp_path, {
        "model.embed_tokens.lora_embedding_A": a, "model.embed_tokens.lora_embedding_B": b,
        "lm_head.modules_to_save.weight": head,
        "model.layers.0.input_layernorm.weight": norm})
    name = "model.language_model.embed_tokens.weight"
    with SafetensorsSource(root) as base, LoraSource(base, adapter) as source:
        torch.testing.assert_close(_values(source, name, (10, HIDDEN)),
                                   tensors[name].float() + 3 * (b @ a).T)
        assert torch.equal(_values(source, "lm_head.weight", (10, HIDDEN)), head)
        assert torch.equal(source.read_flat(TEXT + "input_layernorm.weight"), norm)


def test_an_unread_update_is_an_error(checkpoint, tmp_path):
    root, _ = checkpoint
    adapter = _adapter(tmp_path, {**_pair("model.layers.0.self_attn.q_proj", HIDDEN, HIDDEN),
                                  **_pair("lm_head", 10, HIDDEN)})
    with SafetensorsSource(root) as base, LoraSource(base, adapter) as source:
        source.read_flat("lm_head.weight", 0, 3)
        with pytest.raises(ValueError, match="does not read 1 tensors.*q_proj"):
            source.require_read()
        source.read_flat(TEXT + "self_attn.q_proj.weight")
        source.require_read()


@pytest.mark.parametrize("tensors,config,message", [
    (_pair("model.layers.0.self_attn.q_proj", HIDDEN, HIDDEN), {"use_dora": True}, "use_dora"),
    (_pair("model.layers.0.self_attn.q_proj", HIDDEN, HIDDEN), {"bias": "all"}, "bias"),
    (_pair("model.layers.0.self_attn.q_proj", HIDDEN, HIDDEN), {"init_lora_weights": "pissa"},
     "changed the base weights"),
    (_pair("model.layers.0.self_attn.q_proj", HIDDEN, HIDDEN), {"peft_type": "LOHA"}, "LOHA"),
    (_pair("model.layers.7.self_attn.q_proj", HIDDEN, HIDDEN), {}, "no unquantized tensor"),
    (_pair("model.layers.0.self_attn.q_proj", HIDDEN, INNER), {}, "needs the checkpoint"),
    ({"model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(RANK, HIDDEN)}, {},
     "holds only"),
    ({"model.layers.0.self_attn.q_proj.lora_magnitude_vector": torch.zeros(HIDDEN)}, {},
     "unsupported adapter tensor"),
])
def test_refused_adapters(checkpoint, tmp_path, tensors, config, message):
    root, _ = checkpoint
    adapter = _adapter(tmp_path, tensors, **config)
    with SafetensorsSource(root) as base, pytest.raises(ValueError, match=message):
        LoraSource(base, adapter)


def test_a_tied_embedding_takes_no_update(checkpoint, tmp_path):
    root, _ = checkpoint
    (root / "config.json").write_text(json.dumps({"text_config": {"tie_word_embeddings": True}}))
    adapter = _adapter(tmp_path, {
        "model.embed_tokens.lora_embedding_A": torch.zeros(RANK, 10),
        "model.embed_tokens.lora_embedding_B": torch.zeros(HIDDEN, RANK)})
    with SafetensorsSource(root) as base, pytest.raises(ValueError, match="ties its output head"):
        LoraSource(base, adapter)
