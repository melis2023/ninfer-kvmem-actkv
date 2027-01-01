import hashlib

import numpy as np
import pytest

import json

from scripts.pods.attach_dflash2 import (Encoded, SafetensorsEncoded, attach, plan,
                                         safetensors_name)
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.sources.gguf import TYPE_F32, TYPE_IDS, GGUFFile, write_gguf

TYPE_Q4_0 = TYPE_IDS["Q4_0"]
TYPE_Q8_0 = TYPE_IDS["Q8_0"]
H, Q, K, I, RANK, VOCAB, PROJ = 64, 32, 16, 32, 32, 64, 16

RAW = {
    "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_act": "silu",
    "attention_bias": False, "is_causal": False, "hidden_size": H, "vocab_size": VOCAB,
    "num_target_layers": 4, "intermediate_size": I, "num_attention_heads": 2,
    "num_key_value_heads": 1, "head_dim": 16, "num_hidden_layers": 1,
    "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "layer_types": ["sliding_attention"],
    "sliding_window": 16, "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
    "dflash_config": {"block_size": 8, "target_layer_ids": [1, 3], "mask_token_id": 63,
                      "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": RANK,
                      "selector_top_k": 4},
}


def q4_0(rows, columns, seed):
    return np.random.default_rng(seed).integers(0, 256, rows * columns // 32 * 18,
                                                dtype=np.uint8).tobytes()


def f32(shape, value=1.5):
    return np.full(shape, value, dtype="<f4").tobytes()


def tensors(norm=1.5, extra=False):
    out = [("fc.weight", (H, 2 * H), TYPE_Q4_0, q4_0(H, 2 * H, 1)),
           ("enc.output_norm.weight", (H,), TYPE_F32, f32((H,), norm)),
           ("output_norm.weight", (H,), TYPE_F32, f32((H,))),
           ("selector_hidden.weight", (RANK, H), TYPE_Q4_0, q4_0(RANK, H, 2)),
           ("selector_predecessor.weight", (VOCAB, RANK), TYPE_Q4_0, q4_0(VOCAB, RANK, 3)),
           ("selector_successor.weight", (VOCAB, RANK), TYPE_Q4_0, q4_0(VOCAB, RANK, 4))]
    b = "blk.0."
    out += [(b + "attn_norm.weight", (H,), TYPE_F32, f32((H,))),
            (b + "ffn_norm.weight", (H,), TYPE_F32, f32((H,))),
            (b + "attn_q.weight", (Q, H), TYPE_Q4_0, q4_0(Q, H, 5)),
            (b + "attn_k.weight", (K, H), TYPE_Q4_0, q4_0(K, H, 6)),
            (b + "attn_v.weight", (K, H), TYPE_Q4_0, q4_0(K, H, 7)),
            (b + "attn_output.weight", (H, Q), TYPE_Q4_0, q4_0(H, Q, 8)),
            (b + "attn_q_norm.weight", (16,), TYPE_F32, f32((16,))),
            (b + "attn_k_norm.weight", (16,), TYPE_F32, f32((16,))),
            (b + "ffn_gate.weight", (I, H), TYPE_Q4_0, q4_0(I, H, 9)),
            (b + "ffn_up.weight", (I, H), TYPE_Q4_0, q4_0(I, H, 10)),
            (b + "ffn_down.weight", (H, I), TYPE_Q4_0, q4_0(H, I, 11)),
            (b + "attn_conv_base", (2, 2, H), TYPE_F32, f32((2, 2, H), -0.25)),
            (b + "attn_conv_proj.weight", (PROJ, H), TYPE_Q4_0, q4_0(PROJ, H, 12)),
            (b + "ffn_conv_base", (2, 2, H), TYPE_F32, f32((2, 2, H), 0.75)),
            (b + "ffn_conv_proj.weight", (PROJ, H), TYPE_Q4_0, q4_0(PROJ, H, 13))]
    if extra:
        out.append(("blk.1.attn_norm.weight", (H,), TYPE_F32, f32((H,))))
    return out


def inputs(root, proposal=False, metadata=None, **kwargs):
    gguf_path, base_path = root / "drafter.gguf", root / "base.ninfer"
    write_gguf(gguf_path, {"general.architecture": "dflash2", **(metadata or {})}, tensors(**kwargs))
    config = {"architectures": ["Qwen4ExpForCausalLM"], "hidden_size": H, "vocab_size": VOCAB,
              "num_hidden_layers": 4, "hc_count": 4}
    specs = [TensorSpec("head", (VOCAB, H), "bf16", "contiguous_le_v1")]
    bindings = {"text/output_head": {"object": "head"}}
    uses = [{"parameter": "text/output_head", "input": "text/final_hidden",
             "activation_policy": "AllowA8"}]
    if proposal:
        # The rows of a proposal head (--proposal) and the MTP block's Use of it.
        specs.append(TensorSpec("proposal", (VOCAB // 2, H), "bf16", "contiguous_le_v1"))
        bindings["proposal/head"] = {"object": "proposal"}
        uses.append({"parameter": "proposal/head", "input": "mtp/final_hidden",
                     "activation_policy": "A16Only"})
    with ArtifactWriter(base_path, specs, components={"text": {"config": config}},
                        bindings=bindings, uses=uses) as w:
        w.write_object("head", bytes(range(256)) * (VOCAB * H * 2 // 256))
        if proposal:
            w.write_object("proposal", bytes(range(256)) * (VOCAB * H // 256))
    return gguf_path, base_path


@pytest.mark.parametrize("proposal", [False, True])
def test_proposal_head_use(tmp_path, proposal):
    # A target's proposal head serves the drafter's final hidden under the MTP block's contract.
    gguf_path, base_path = inputs(tmp_path, proposal=proposal)
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        _, _, _, uses = plan(base.directory, Encoded(gguf), RAW)
    found = {(u["parameter"], u["input"]): u.get("activation_policy") for u in uses}
    if proposal:
        assert found[("proposal/head", "dflash2/final_hidden")] == "A16Only"
        assert found[("proposal/head", "mtp/final_hidden")] == "A16Only"
    else:
        assert not any(p == "proposal/head" for p, _ in found)


def test_attachment_keeps_blocks_and_target_bytes(tmp_path):
    gguf_path, base_path = inputs(tmp_path)
    out = tmp_path / "result.ninfer"
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        report = attach(base, Encoded(gguf), RAW, out)
        assert report["file_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
        with Artifact(out) as result:
            d = result.directory
            assert result.read_object("head") == base.read_object("head")
            assert d.components["text"] == base.directory.components["text"]
            assert d.components["dflash2"]["target"] == "text"
            assert d.components["dflash2"]["config"]["dflash_config"]["target_layer_ids"] == [1, 3]
            q = d.bindings["dflash2/layers/0/attention/query"]["object"]
            assert result.read_object(q) == bytes(gguf.tensor_bytes("blk.0.attn_q.weight"))
            assert result.by_id[q].format == "gguf_q4_0"
            assert result.by_id[q].layout == "gguf_blocks_v1"
            for role in ("key", "value"):
                assert (d.bindings[f"dflash2/layers/0/attention/context_{role}"] ==
                        d.bindings[f"dflash2/layers/0/attention/{role}"])
            norm = d.bindings["dflash2/context_norm"]["object"]
            assert result.by_id[norm].format == "bf16"
            assert result.read_object(norm) == np.full(H, 0x3FC0, "<u2").tobytes()
            base_kernel = d.bindings["dflash2/layers/0/attention_conv/base_kernel"]["object"]
            assert result.by_id[base_kernel].shape == (2, 2, H)
            assert result.read_object(base_kernel) == np.full(4 * H, 0xBE80, "<u2").tobytes()
            uses = {(u["parameter"], u["input"]): u.get("activation_policy") for u in d.uses}
            assert uses[("text/output_head", "dflash2/final_hidden")] == "AllowA8"
            assert uses[("dflash2/layers/0/attention/context_key", "dflash2/context_input")] == "AllowA8"
            assert uses[("dflash2/layers/0/mlp/down", "dflash2/layers/0/mlp_product")] == "AllowA8"
            assert not any(p.endswith("codebook") for p, _ in uses)
            assert report["dflash2_bindings"] == 23
            assert report["dflash2_objects_verified"] == 21
            with pytest.raises(ValueError, match="already contains"):
                plan(d, Encoded(gguf), RAW)


def as_q8_0(entries):
    # The same tensors with each Q4_0 matrix as Q8_0 blocks (34 bytes a block of 32 values).
    out = []
    for name, shape, type_id, data in entries:
        if type_id == TYPE_Q4_0:
            data = np.random.default_rng(len(name)).integers(
                0, 256, int(np.prod(shape)) // 32 * 34, dtype=np.uint8).tobytes()
            type_id = TYPE_Q8_0
        out.append((name, shape, type_id, data))
    return out


def test_codebooks_from_another_gguf(tmp_path):
    # The selector reads Q4_0 or BF16 codebooks: a Q8_0 release's codebooks are dequantized to
    # BF16 (RadixArk's Qwen4 Q8_0 export), and a Q4_0 release of the same drafter can still
    # supply its Q4_0 codebooks beside the Q8_0 matrices.
    q4_path, base_path = inputs(tmp_path)
    q8_path, out = tmp_path / "drafter-q8_0.gguf", tmp_path / "mixed.ninfer"
    write_gguf(q8_path, {"general.architecture": "dflash2"}, as_q8_0(tensors()))
    with Artifact(base_path) as base, GGUFFile(q8_path) as q8, GGUFFile(q4_path) as q4:
        only_out = tmp_path / "q8_0.ninfer"
        attach(base, Encoded(q8), RAW, only_out)
        with Artifact(only_out) as result:
            d = result.directory
            for role in ("predecessor", "successor"):
                codebook = d.bindings[f"dflash2/candidate_selector/{role}_codebook"]["object"]
                assert result.by_id[codebook].format == "bf16"
        report = attach(base, Encoded(q8, q4), RAW, out)
        with Artifact(out) as result:
            d = result.directory
            for role in ("predecessor", "successor"):
                codebook = d.bindings[f"dflash2/candidate_selector/{role}_codebook"]["object"]
                assert result.by_id[codebook].format == "gguf_q4_0"
                assert result.read_object(codebook) == bytes(
                    q4.tensor_bytes(f"selector_{role}.weight"))
            q = d.bindings["dflash2/layers/0/attention/query"]["object"]
            assert result.by_id[q].format == "gguf_q8_0"
            assert result.read_object(q) == bytes(q8.tensor_bytes("blk.0.attn_q.weight"))
    assert report["dflash2_objects_verified"] == 21


@pytest.mark.parametrize("kwargs, message", [({"norm": 1.0000001}, "not BF16"),
                                             ({"extra": True}, "unexpected source tensors")])
def test_refused_before_output(tmp_path, kwargs, message):
    gguf_path, base_path = inputs(tmp_path, **kwargs)
    out = tmp_path / "refused.ninfer"
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        with pytest.raises(ValueError, match=message):
            attach(base, Encoded(gguf), RAW, out)
    assert not out.exists()


def test_geometry_mismatch_refused(tmp_path):
    gguf_path, base_path = inputs(tmp_path)
    raw = {**RAW, "intermediate_size": 64}
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        with pytest.raises(ValueError, match="shape"):
            attach(base, Encoded(gguf), raw, tmp_path / "refused.ninfer")


# RadixArk's SGLang release of Qwen4-35B-A3B's drafter: BF16 safetensors, causal inside the block.
RADIX = {**RAW, "is_causal": True, "num_target_layers": None, "use_gemma_norm": False,
         "attention_sink_bias": False, "partial_rotary_factor": 1.0, "rope_is_neox_style": True,
         "rope_parameters": {"rope_theta": 10000, "rope_type": "default", "use_fope": False,
                             "partial_rotary_factor": 1.0},
         "dflash_config": {**RAW["dflash_config"], "num_target_layers": None,
                           "attention_mode": "gqa", "attention_sink_bias": False,
                           "attention_value_scale": None, "projector_type": None}}


def write_safetensors(path, arrays):
    header, blobs, offset = {}, [], 0
    for name, array in arrays.items():
        data = array.astype("<u2").tobytes()
        header[name] = {"dtype": "BF16", "shape": list(array.shape),
                        "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + b"".join(blobs))


def radix_inputs(root):
    _, base_path = inputs(root)
    geometry = {t: shape for t, shape, _, _ in tensors()}
    rng = np.random.default_rng(7)
    arrays = {}
    gguf_names = {"fc.weight": "feature_projection", "enc.output_norm.weight": "context_norm",
                  "output_norm.weight": "final_norm",
                  "selector_hidden.weight": "candidate_selector/hidden_projection",
                  "selector_predecessor.weight": "candidate_selector/predecessor_codebook",
                  "selector_successor.weight": "candidate_selector/successor_codebook"}
    from scripts.pods.attach_dflash2 import LAYER
    gguf_names.update({"blk.0." + v: "layers/0/" + k for k, v in LAYER.items()})
    for tensor, shape in geometry.items():
        values = rng.standard_normal(shape).astype(np.float32)
        arrays[safetensors_name("dflash2/" + gguf_names[tensor])] = (
            values.view("<u4") >> 16).astype("<u2")
    path = root / "model.safetensors"
    write_safetensors(path, arrays)
    return path, base_path, arrays


@pytest.mark.parametrize("matrix_format", ["bf16", "q8_0"])
def test_safetensors_attachment(tmp_path, matrix_format):
    path, base_path, arrays = radix_inputs(tmp_path)
    out = tmp_path / "result.ninfer"
    with Artifact(base_path) as base:
        report = attach(base, SafetensorsEncoded(path, matrix_format), RADIX, out)
    assert report["transformation"]["type"] == "append_dflash2_safetensors"
    with Artifact(out) as result:
        d = result.directory
        assert d.components["dflash2"]["config"]["dflash_config"]["causal"] is True
        # An SGLang release's drafter reads the next layer's attention input at its taps.
        assert d.components["dflash2"]["config"]["dflash_config"]["target_feature"] == (
            "attention_read")
        q = d.bindings["dflash2/layers/0/attention/query"]["object"]
        words = arrays["layers.0.self_attn.q_proj.weight"]
        if matrix_format == "bf16":
            assert result.by_id[q].format == "bf16"
            assert result.read_object(q) == words.tobytes()
        else:
            assert result.by_id[q].format == "gguf_q8_0"
            blocks = np.frombuffer(result.read_object(q), np.uint8).reshape(Q, -1, 34)
            scale = blocks[..., :2].copy().view("<f2").astype(np.float32)
            codes = blocks[..., 2:].copy().view(np.int8).astype(np.float32)
            values = (words.astype("<u4") << 16).view("<f4").reshape(Q, -1, 32)
            # Codes round x / d at d = amax / 127 in FP32; the block stores d as binary16.
            exact = np.abs(values).max(axis=-1, keepdims=True) / np.float32(127)
            bound = exact * 0.5 + 127 * np.abs(scale - exact) + 1e-7
            assert np.all(np.abs(codes) <= 127)
            assert np.all(np.abs(codes * scale - values) <= bound)
        for name in ("predecessor_codebook", "successor_codebook"):
            book = d.bindings[f"dflash2/candidate_selector/{name}"]["object"]
            assert result.by_id[book].format == "bf16"
            assert result.read_object(book) == arrays[f"candidate_selector.{name}"].tobytes()
        uses = {(u["parameter"], u["input"]): u.get("activation_policy") for u in d.uses}
        expected = "A16Only" if matrix_format == "bf16" else "AllowA8"
        assert uses[("dflash2/layers/0/mlp/down", "dflash2/layers/0/mlp_product")] == expected
        assert uses[("dflash2/layers/0/attention/context_key",
                      "dflash2/context_input")] == expected


@pytest.mark.parametrize("change, message", [
    ({"use_gemma_norm": True}, "use_gemma_norm"),
    ({"num_target_layers": 3}, "num_target_layers"),
    ({"is_causal": "yes"}, "is_causal"),
])
def test_safetensors_config_refused(tmp_path, change, message):
    path, base_path, _ = radix_inputs(tmp_path)
    with Artifact(base_path) as base:
        with pytest.raises(ValueError, match=message):
            attach(base, SafetensorsEncoded(path), {**RADIX, **change}, tmp_path / "no.ninfer")


@pytest.mark.parametrize("feature", [None, "stream_mean", "attention_read"])
def test_target_feature(tmp_path, feature):
    gguf_path, base_path = inputs(tmp_path)
    out = tmp_path / "result.ninfer"
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        attach(base, Encoded(gguf), RAW, out, target_feature=feature)
    with Artifact(out) as result:
        draft = result.directory.components["dflash2"]["config"]["dflash_config"]
        # A GGUF release's drafter reads the mean of a tapped layer's streams, the default the
        # config leaves unstated.
        assert draft.get("target_feature") == (None if feature in (None, "stream_mean")
                                               else feature)


def test_target_feature_refused(tmp_path):
    gguf_path, base_path = inputs(tmp_path)
    raw = {**RAW, "dflash_config": {**RAW["dflash_config"], "target_feature": "final"}}
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        with pytest.raises(ValueError, match="target_feature"):
            attach(base, Encoded(gguf), raw, tmp_path / "no.ninfer")


@pytest.mark.parametrize("tap, expected",
                         [("attn_input", "attention_read"), ("layer_input", "stream_mean")])
def test_gguf_target_feature_tap(tmp_path, tap, expected):
    gguf_path, base_path = inputs(tmp_path, metadata={"dflash.target_feature_tap": tap})
    out = tmp_path / "result.ninfer"
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        attach(base, Encoded(gguf), RAW, out)
    with Artifact(out) as result:
        draft = result.directory.components["dflash2"]["config"]["dflash_config"]
        assert draft.get("target_feature") == (None if expected == "stream_mean" else expected)


def test_gguf_target_feature_tap_refused(tmp_path):
    gguf_path, base_path = inputs(tmp_path, metadata={"dflash.target_feature_tap": "other"})
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        with pytest.raises(ValueError, match="dflash.target_feature_tap"):
            attach(base, Encoded(gguf), RAW, tmp_path / "no.ninfer")


@pytest.mark.parametrize("mode, expected",
                         [("attn_mix", "attention_read"), ("hc_mean", "stream_mean")])
def test_feature_tap_mode(tmp_path, mode, expected):
    gguf_path, base_path = inputs(tmp_path)
    raw = {**RAW, "dflash_config": {**RAW["dflash_config"], "feature_tap_mode": mode}}
    out = tmp_path / "result.ninfer"
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        attach(base, Encoded(gguf), raw, out)
    with Artifact(out) as result:
        draft = result.directory.components["dflash2"]["config"]["dflash_config"]
        assert draft.get("target_feature") == (None if expected == "stream_mean" else expected)
        assert "feature_tap_mode" not in draft


def test_feature_tap_mode_refused(tmp_path):
    gguf_path, base_path = inputs(tmp_path)
    raw = {**RAW, "dflash_config": {**RAW["dflash_config"], "feature_tap_mode": "other"}}
    with Artifact(base_path) as base, GGUFFile(gguf_path) as gguf:
        with pytest.raises(ValueError, match="feature_tap_mode"):
            attach(base, Encoded(gguf), raw, tmp_path / "no.ninfer")


def test_target_feature_defaults_by_target():
    from types import SimpleNamespace
    from scripts.pods.attach_dflash2 import target_feature_for
    dummy = Encoded(SimpleNamespace(tensors=set(), kv={}))
    qwen4_35b = {"hidden_size": 2048, "num_experts": 256}
    qwen38 = {"hidden_size": 2560, "num_experts": 512}
    assert target_feature_for(dummy, RAW, qwen4_35b) == "attention_read"
    assert target_feature_for(dummy, RAW, qwen38) == "stream_mean"
    assert target_feature_for(dummy, RAW, {"hidden_size": 2048}) == "stream_mean"
    tap = Encoded(SimpleNamespace(tensors=set(), kv={"dflash.target_feature_tap": "layer_input"}))
    assert target_feature_for(tap, RAW, qwen4_35b) == "stream_mean"
    mode = {**RAW, "dflash_config": {**RAW["dflash_config"], "feature_tap_mode": "hc_mean"}}
    assert target_feature_for(dummy, mode, qwen4_35b) == "stream_mean"
    assert target_feature_for(dummy, RAW, qwen4_35b, "stream_mean") == "stream_mean"
