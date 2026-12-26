from __future__ import annotations

import json
import struct

import numpy as np
import pytest
import torch

from tools.convert import muse_glimmer

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
H, HEADS, KV_HEADS, D, WIDTH, VOCAB, LAYERS = 128, 4, 2, 64, 128, 200, 2
VH, VHEADS, VINNER, VLAYERS, PATCH, TEMPORAL, MERGE, PROJ = 256, 4, 256, 2, 2, 2, 2, 128
DRAFT_LAYERS, DRAFT_KV, RANK, GROUP = 1, 2, 32, 16


def _config() -> dict:
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
        "image_token_id": 190, "video_token_id": 191, "out_hidden_size": VH * MERGE ** 2,
        "projector_hidden_act": "gelu", "projector_hidden_size": PROJ,
        "text_config": {
            "model_type": "muse_glimmer_text", "hidden_size": H, "vocab_size": VOCAB,
            "num_hidden_layers": LAYERS, "max_position_embeddings": 4096,
            "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": D,
            "sliding_window": 64, "intermediate_size": WIDTH, "hidden_activation": "silu",
            "attention_bias": False, "tie_word_embeddings": False,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0.0],
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
            "bos_token_id": 180, "eos_token_id": 181, "pad_token_id": 182},
        "vision_config": {
            "model_type": "muse_glimmer_vision", "hidden_size": VH, "intermediate_size": VINNER,
            "num_hidden_layers": VLAYERS, "num_attention_heads": VHEADS, "patch_size": PATCH,
            "patch_temporal": TEMPORAL, "merge_size": MERGE, "pos_emb_height": 4,
            "pos_emb_width": 4, "video_compression_ratio": 4, "hidden_act": "gelu",
            "use_ij_pos_encoding": True, "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}}


def _drafter_config() -> dict:
    return {
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": H,
        "intermediate_size": WIDTH, "num_hidden_layers": DRAFT_LAYERS, "num_attention_heads": 2,
        "num_key_value_heads": DRAFT_KV, "head_dim": D, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": VOCAB, "hidden_act": "silu", "attention_bias": False, "is_causal": False,
        "num_target_layers": LAYERS, "sliding_window": 64,
        "layer_types": ["sliding_attention"] * DRAFT_LAYERS,
        "dflash_config": {"block_size": 4, "mask_token_id": 199, "target_layer_ids": [0, 1],
                          "conv_kernel_size": 2, "conv_group_size": GROUP,
                          "selector_rank": RANK, "selector_top_k": 4}}


class Checkpoint:
    """A ModelOpt checkpoint in the release's layout and the values each matrix decodes to."""

    def __init__(self, seed: int):
        self.generator = torch.Generator().manual_seed(seed)
        self.tensors: dict[str, torch.Tensor] = {}
        self.values: dict[str, torch.Tensor] = {}

    def nvfp4(self, prefix, n, k, multiplier=None, input_scale=None):
        codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=self.generator)
        scales = torch.randint(1, 0x7F, (n, k // 16), dtype=torch.uint8, generator=self.generator)
        if multiplier is None:
            multiplier = float(torch.rand((), generator=self.generator)) * 0.01 + 0.001
        self.tensors[prefix + ".weight"] = codes
        self.tensors[prefix + ".weight_scale"] = scales.view(torch.float8_e4m3fn)
        self.tensors[prefix + ".weight_scale_2"] = torch.tensor(multiplier, dtype=torch.float32)
        if input_scale is not None:
            self.tensors[prefix + ".input_scale"] = torch.tensor(input_scale, dtype=torch.float32)
        nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(n, k)
        self.values[prefix] = (E2M1[nibbles.long()] * scales.view(torch.float8_e4m3fn).float()
                               .repeat_interleave(16, 1))
        return multiplier

    def mxfp8(self, prefix, n, k):
        codes = torch.randint(0, 0x7F, (n, k), dtype=torch.uint8, generator=self.generator)
        codes |= torch.randint(0, 2, (n, k), dtype=torch.uint8, generator=self.generator) << 7
        exponents = torch.randint(110, 130, (n, k // 32), dtype=torch.uint8,
                                  generator=self.generator)
        self.tensors[prefix + ".weight"] = codes.view(torch.float8_e4m3fn)
        self.tensors[prefix + ".weight_scale_inv"] = exponents
        self.values[prefix] = (codes.view(torch.float8_e4m3fn).float()
                               * torch.ldexp(torch.ones(exponents.shape), exponents.int() - 127)
                               .repeat_interleave(32, 1))

    def bf16(self, name, *shape):
        value = (torch.randn(shape, generator=self.generator) * 0.1).bfloat16()
        self.tensors[name] = value
        return value

    def save(self, root, config):
        from safetensors.torch import save_file

        root.mkdir()
        (root / "config.json").write_text(json.dumps(config))
        save_file(self.tensors, root / "model.safetensors")


def _write_release(root) -> Checkpoint:
    ck = Checkpoint(1)
    t = "model.language_model."
    ck.nvfp4(t + "embed_tokens", VOCAB, H)
    ck.nvfp4("lm_head", VOCAB, H)
    ck.bf16(t + "norm.weight", H)
    for i in range(LAYERS):
        g = f"{t}layers.{i}."
        attention = ck.nvfp4(g + "self_attn.q_proj", HEADS * D, H)
        ck.nvfp4(g + "self_attn.k_proj", KV_HEADS * D, H, attention)
        ck.nvfp4(g + "self_attn.v_proj", KV_HEADS * D, H, attention)
        ck.nvfp4(g + "self_attn.gate_proj", HEADS * D, H, attention)
        ck.nvfp4(g + "self_attn.o_proj", H, HEADS * D)
        mlp = ck.nvfp4(g + "mlp.gate_proj", WIDTH, H, input_scale=0.25)
        ck.nvfp4(g + "mlp.up_proj", WIDTH, H, mlp, input_scale=0.25)
        ck.nvfp4(g + "mlp.down_proj", H, WIDTH, input_scale=0.5)
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "post_feedforward_layernorm"):
            ck.bf16(g + norm + ".weight", H)
    v = "model.vision_tower."
    ck.bf16(v + "patch_embedder.patch_embedding.weight", VH, 3 * TEMPORAL * PATCH * PATCH)
    ck.bf16(v + "patch_embedder.position_embedding_table.weight", 16, VH)
    for norm in ("ln_pre", "ln_post"):
        ck.bf16(f"{v}{norm}.weight", VH)
        ck.bf16(f"{v}{norm}.bias", VH)
    for i in range(VLAYERS):
        g = f"{v}layers.{i}."
        for norm in ("norm1", "norm2"):
            ck.bf16(f"{g}{norm}.weight", VH)
            ck.bf16(f"{g}{norm}.bias", VH)
        for role in ("q_proj", "k_proj", "v_proj", "proj"):
            ck.mxfp8(g + "attn." + role, VH, VH)
            ck.bf16(g + "attn." + role + ".bias", VH)
        ck.nvfp4(g + "mlp.fc1", VINNER, VH)
        ck.bf16(g + "mlp.fc1.bias", VINNER)
        ck.mxfp8(g + "mlp.fc2", VH, VINNER)
        ck.bf16(g + "mlp.fc2.bias", VH)
    ck.bf16("model.vision_adapter.fc1.weight", PROJ, VH * MERGE ** 2)
    ck.bf16("model.vision_adapter.fc2.weight", PROJ, PROJ)
    ck.bf16("model.vision_projection.weight", H, PROJ)
    ck.save(root, _config())
    tokens = {f"t{i}": i for i in range(VOCAB)}
    (root / "tokenizer.json").write_text(json.dumps(
        {"model": {"type": "BPE", "vocab": tokens, "merges": []}, "added_tokens": []}))
    (root / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {}}))
    (root / "chat_template.jinja").write_text("{{ bos_token }}")
    (root / "generation_config.json").write_text(json.dumps({"eos_token_id": [181, 183]}))
    (root / "processor_config.json").write_text(json.dumps({"image_processor": {}}))
    return ck


def _write_drafter(root) -> Checkpoint:
    ck = Checkpoint(2)
    taps = 2
    ck.nvfp4("fc", H, taps * H)
    ck.bf16("hidden_norm.weight", H)
    ck.bf16("norm.weight", H)
    ck.bf16("candidate_selector.hidden_projection.weight", RANK, H)
    ck.bf16("candidate_selector.predecessor_codebook", VOCAB, RANK)
    ck.bf16("candidate_selector.successor_codebook", VOCAB, RANK)
    for i in range(DRAFT_LAYERS):
        g = f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            ck.bf16(g + norm + ".weight", H)
        for norm in ("q_norm", "k_norm"):
            ck.bf16(g + "self_attn." + norm + ".weight", D)
        qkv = ck.nvfp4(g + "self_attn.q_proj", 2 * D, H)
        ck.nvfp4(g + "self_attn.k_proj", DRAFT_KV * D, H, qkv)
        ck.nvfp4(g + "self_attn.v_proj", DRAFT_KV * D, H, qkv)
        ck.nvfp4(g + "self_attn.o_proj", H, 2 * D)
        mlp = ck.nvfp4(g + "mlp.gate_proj", WIDTH, H)
        ck.nvfp4(g + "mlp.up_proj", WIDTH, H, mlp)
        ck.nvfp4(g + "mlp.down_proj", H, WIDTH)
        for branch in ("attention_conv", "mlp_conv"):
            ck.bf16(g + branch + ".base_kernel", 2, 2, H)
            ck.bf16(g + branch + ".kernel_projection.weight", 2 * 2 * (H // GROUP), H)
    ck.save(root, _drafter_config())
    return ck


def _write_edit(path) -> dict:
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(3)
    tensors = {}
    for i in range(LAYERS):
        for key in ("attn", "mlp"):
            v = torch.randn((H, 1), generator=generator)
            tensors[f"V.layers.{i}.{key}.V"] = v / v.norm()
            tensors[f"V.layers.{i}.{key}.s"] = torch.tensor([1.0 if key == "attn" else 0.5])
    tensors["direction"] = torch.randn(H, generator=generator)
    save_file(tensors, path, metadata={"recipe": "rmean28_s1.0", "format": "pt"})
    return tensors


def _convert(tmp_path):
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.safetensors import SafetensorsSource

    release, drafter = _write_release(tmp_path / "release"), _write_drafter(tmp_path / "drafter")
    edit = _write_edit(tmp_path / "edit.safetensors")
    out = tmp_path / "muse.ninfer"
    with (SafetensorsSource(tmp_path / "release") as base,
          SafetensorsSource(tmp_path / "drafter") as dflash2,
          SafetensorsSource(tmp_path / "edit.safetensors") as ablation):
        model = muse_glimmer.build_model(base, vision=True, dflash2=dflash2, ablation=ablation)
        recipe = Recipe(model)
        muse_glimmer.RECIPES["muse_glimmer_nvfp4"](model, recipe, {"base": base})
        convert(model, recipe, out, device="cpu", rows_per_chunk=64)
    return out, release, drafter, edit


def _parts(artifact, name):
    from tools.artifact.schema import binding_parts

    (parent, begin, end), = binding_parts(artifact.directory.bindings[name], artifact.by_id)
    return parent, begin, end


def _nvfp4_rows(artifact, name, k):
    """The rows `name` binds in its NVFP4 parent, decoded with the parent's divisor."""

    from tools.artifact.codecs.nvfp4 import decode_nvfp4_words

    parent, begin, end = _parts(artifact, name)
    shape = artifact.object(parent).shape
    codes, scales, divisor = decode_nvfp4_words(artifact.read_object(parent), shape)
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(shape[0], shape[1])
    values = E2M1[nibbles.long()] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(
        16, 1)
    return values[begin // k:end // k], float(divisor)


def test_the_release_converts_with_its_words_and_padded_vocabulary_tiles(tmp_path):
    from tools.artifact.reader import Artifact

    out, release, drafter, edit = _convert(tmp_path)
    t = "model.language_model."
    with Artifact(out) as artifact:
        components = artifact.directory.components
        text = components["text"]["config"]
        assert (text["vocab_size"], text["padded_vocab_size"]) == (VOCAB, 256)
        assert text["rope_layers"] == [True, False]
        # The token table and the head: the release's rows, then zero rows to a whole tile.
        for name, prefix in (("text/token_embedding", t + "embed_tokens"),
                             ("text/output_head", "lm_head")):
            parent = _parts(artifact, name)[0]
            assert artifact.object(parent).format == "nvfp4"
            rows, divisor = _nvfp4_rows(artifact, name, H)
            multiplier = float(release.tensors[prefix + ".weight_scale_2"])
            assert rows.shape == (256, H)
            assert torch.equal(rows[:VOCAB], release.values[prefix])
            assert not rows[VOCAB:].any()
            assert divisor == struct.unpack("<f", struct.pack("<f", 1.0 / multiplier))[0]
        # One parent for Q, K, V and the gate, one for the MLP's gate and up rows, and every
        # matrix's codes and block scales as the release stores them.
        for i in range(LAYERS):
            g, p = f"{t}layers.{i}.", f"text/layers/{i}/"
            attention = [p + "attention/" + r for r in ("query", "key", "value", "gate")]
            assert len({_parts(artifact, name)[0] for name in attention}) == 1
            assert _parts(artifact, p + "mlp/gate")[0] == _parts(artifact, p + "mlp/up")[0]
            for name, prefix, k in (
                    (p + "attention/query", g + "self_attn.q_proj", H),
                    (p + "attention/key", g + "self_attn.k_proj", H),
                    (p + "attention/gate", g + "self_attn.gate_proj", H),
                    (p + "attention/output", g + "self_attn.o_proj", HEADS * D),
                    (p + "mlp/up", g + "mlp.up_proj", H),
                    (p + "mlp/down", g + "mlp.down_proj", WIDTH)):
                assert torch.equal(_nvfp4_rows(artifact, name, k)[0], release.values[prefix])
            # Centered norms keep (1 + w), computed in FP32 as the release does.
            for name, tensor in (("input_norm", "input_layernorm"),
                                 ("ffn_norm", "pre_feedforward_layernorm"),
                                 ("post_ffn_norm", "post_feedforward_layernorm")):
                parent, begin, end = _parts(artifact, p + name)
                assert artifact.object(parent).format == "fp32"
                stored = np.frombuffer(artifact.read_object(parent), "<f4")[begin:end]
                expected = 1.0 + release.tensors[g + tensor + ".weight"].float()
                assert np.array_equal(stored, expected.numpy())
        parent, begin, end = _parts(artifact, "text/final_norm")
        assert np.array_equal(np.frombuffer(artifact.read_object(parent), "<f4")[begin:end],
                              release.tensors[t + "norm.weight"].float().numpy())
        uses = {(u["parameter"], u["input"]): u for u in artifact.directory.uses}
        assert uses[("text/layers/0/mlp/gate", "text/layers/0/mlp_input")][
            "activation_policy"] == "AllowA4"
        assert uses[("text/layers/0/attention/query", "text/layers/0/attention_input")][
            "activation_policy"] == "A16Only"
        assert uses[("text/output_head", "text/final_hidden")]["activation_policy"] == "A16Only"
        # The MLPs' NVFP4 activations take the reciprocal of the release's input_scale.
        for name, divisor in (("mlp/gate", 4.0), ("mlp/down", 2.0)):
            use = next(u for u in artifact.directory.uses
                       if u["parameter"] == "text/layers/1/" + name)
            word = artifact.read_object(use["auxiliaries"]["activation_input_divisor"]["object"])
            assert struct.unpack("<f", word) == (divisor,)

        # The tower: MXFP8 codes and exponents as stored, fc1 NVFP4.
        assert components["vision"]["config"]["out_hidden_size"] == VH * MERGE ** 2
        for name, prefix in (("vision/layers/1/attention/key", "model.vision_tower.layers.1.attn"
                              ".k_proj"),
                             ("vision/layers/0/mlp/fc2", "model.vision_tower.layers.0.mlp.fc2")):
            parent, begin, end = _parts(artifact, name)
            assert artifact.object(parent).format == "mxfp8"
        assert torch.equal(_nvfp4_rows(artifact, "vision/layers/1/mlp/fc1", VH)[0],
                           release.values["model.vision_tower.layers.1.mlp.fc1"])

        # The drafter: the release's taps are layer outputs, the engine's layer inputs.
        draft = components["dflash2"]["config"]
        assert draft["target_layer_ids"] == [1, 2] and draft["num_target_layers"] == LAYERS + 1
        assert draft["mask_token_id"] == 199 and draft["selector_softcap"] == 0.0
        assert torch.equal(_nvfp4_rows(artifact, "dflash2/feature_projection", 2 * H)[0],
                           drafter.values["fc"])
        assert torch.equal(_nvfp4_rows(artifact, "dflash2/layers/0/attention/value", H)[0],
                           drafter.values["layers.0.self_attn.v_proj"])

        # The ablation: each sublayer's unit vector in FP32 and its strength.
        ablation = components["ablation"]["config"]
        assert ablation["attention_strength"] == [1.0] * LAYERS
        assert ablation["mlp_strength"] == [0.5] * LAYERS
        assert ablation["recipe"] == "rmean28_s1.0"
        parent, begin, end = _parts(artifact, "ablation/layers/1/mlp")
        assert np.array_equal(np.frombuffer(artifact.read_object(parent), "<f4")[begin:end],
                              edit["V.layers.1.mlp.V"].reshape(-1).numpy())


def test_the_config_refuses_rotated_full_attention_layers():
    config = _config()
    config["text_config"]["layer_rope_theta"] = [500000.0, 500000.0]
    with pytest.raises(ValueError, match="sliding-window layers"):
        muse_glimmer.text_config(config)


def test_the_drafter_config_refuses_another_target():
    config = muse_glimmer.text_config(_config())
    drafter = _drafter_config()
    drafter["num_target_layers"] = LAYERS + 1
    with pytest.raises(ValueError, match="num_target_layers"):
        muse_glimmer.dflash2_config(drafter, config)


def test_fractional_q4_preserves_group_words_and_pads_rows(tmp_path, monkeypatch):
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.safetensors import SafetensorsSource

    def packed(self, prefix, n, k, multiplier=None, input_scale=None):
        assert k % 256 == 0
        q = torch.randint(0, 16, (n, k), generator=self.generator, dtype=torch.uint8)
        scale = torch.rand((n, k // 256), generator=self.generator).half()
        offset = (-8 + torch.rand(scale.shape, generator=self.generator)).half()
        self.tensors[prefix + ".weight_packed"] = q[:, ::2] | (q[:, 1::2] << 4)
        self.tensors[prefix + ".weight_scale"] = scale
        self.tensors[prefix + ".weight_offset"] = offset
        self.values[prefix] = ((q.float() + offset.float().repeat_interleave(256, 1))
                               * scale.float().repeat_interleave(256, 1)).bfloat16()

    for name, value in (("H", 256), ("WIDTH", 512), ("D", 128)):
        monkeypatch.setitem(globals(), name, value)
    monkeypatch.setattr(Checkpoint, "nvfp4", packed)
    release = _write_release(tmp_path / "base")
    draft = _write_drafter(tmp_path / "draft")
    for directory in ("base", "draft"):
        p = tmp_path / directory / "config.json"
        config = json.loads(p.read_text())
        config["quantization_config"] = dict(quant_method="fractional_q4", format="packed",
                                             bits=4, group_size=256)
        p.write_text(json.dumps(config))
    out = tmp_path / "int4.ninfer"
    with (SafetensorsSource(tmp_path / "base") as base,
          SafetensorsSource(tmp_path / "draft") as assistant):
        quant = assistant.config["quantization_config"]
        with monkeypatch.context() as override:
            override.setitem(quant, "group_size", 128)
            with pytest.raises(ValueError, match="256 weights"):
                muse_glimmer.build_model(base, dflash2=assistant)
        with monkeypatch.context() as override:
            override.delitem(assistant.config, "quantization_config")
            with pytest.raises(ValueError, match="same release format"):
                muse_glimmer.build_model(base, dflash2=assistant)
        with pytest.raises(ValueError, match="vision tower"):
            muse_glimmer.build_model(base, vision=True)
        model = muse_glimmer.build_model(base, dflash2=assistant)
        with pytest.raises(ValueError, match="nvfp4"):
            muse_glimmer.muse_glimmer_nvfp4(model, Recipe(model), {})
        recipe = Recipe(model)
        muse_glimmer.muse_glimmer_int4(model, recipe, {})
        convert(model, recipe, out, device="cpu", rows_per_chunk=37)
        source = model.parameters["text/token_embedding"].source
        assert torch.equal(source.values(5, 517),
                           release.values["model.language_model.embed_tokens"].flatten()[5:517])
    with Artifact(out) as artifact:
        for name, ref in (
            ("text/token_embedding", release.values["model.language_model.embed_tokens"]),
            ("text/output_head", release.values["lm_head"]),
            ("text/layers/0/attention/key", release.values["model.language_model.layers.0.self_attn.k_proj"]),
            ("text/layers/1/mlp/down", release.values["model.language_model.layers.1.mlp.down_proj"]),
            ("dflash2/feature_projection", draft.values["fc"]),
        ):
            parent, begin, end = _parts(artifact, name)
            mma = name != "text/token_embedding"
            fmt = "fractional_q4_g256_mma" if mma else "fractional_q4_g256"
            assert artifact.object(parent).format == fmt
            raw = bytearray(artifact.read_object(parent))
            blocks = torch.frombuffer(raw, dtype=torch.uint8).view(-1, 132)[begin // 256:end // 256]
            params = blocks[:, 128:].view(torch.float16).float()
            columns = torch.arange(256)
            byte = columns // 2
            if mma:
                byte = 16 * (byte // 16) + 4 * (byte % 4) + (byte // 4) % 4
            q = (blocks[:, byte] >> (4 * (columns % 2))) & 15
            values = ((q + params[:, 1:]) * params[:, :1]).bfloat16().view(-1, ref.size(1))
            assert torch.equal(values[:len(ref)].view(torch.int16), ref.view(torch.int16))
            assert not values[len(ref):].count_nonzero()


def test_direction_gguf_preserves_each_projection(tmp_path):
    from tools.artifact.reader import Artifact
    from tools.convert.muse_glimmer_lora import convert
    from tools.convert.sources.gguf import GGUFFile

    base, _, _, edit = _convert(tmp_path)
    out = tmp_path / "edit.gguf"
    convert(base, tmp_path / "edit.safetensors", out)
    with Artifact(base) as artifact, GGUFFile(out) as gguf:
        for i in range(LAYERS):
            for key, site, name, width in (
                ("attn", "attn_output", "attention/output", HEADS * D),
                ("mlp", "ffn_down", "mlp/down", WIDTH),
            ):
                prefix = f"blk.{i}.{site}.weight.lora_"
                a = gguf.read_direct(prefix + "a")
                b = gguf.read_direct(prefix + "b")
                v = edit[f"V.layers.{i}.{key}.V"].numpy()
                strength = edit[f"V.layers.{i}.{key}.s"].item()
                if strength == 1:
                    np.testing.assert_array_equal(b, v)
                rows, divisor = _nvfp4_rows(artifact, f"text/layers/{i}/{name}", width)
                w = rows.double().numpy() / divisor
                np.testing.assert_allclose(b @ a, -strength * v @ (v.T @ w), atol=2e-6, rtol=2e-6)


class Recorder:
    """What a method writes: codes, scales and the divisor of the whole matrix, and its error."""

    def __init__(self):
        self.codes, self.scales, self.divisor, self.error = [], [], None, 0.0

    def note_error(self, source, stored):
        self.error += float((stored.double() - source.double()).square().sum())

    def write_codes(self, begin, codes, scales, weight_divisor=None, packed=False):
        assert codes.dtype == torch.uint8 and scales.dtype == torch.uint8
        self.codes.append(codes)
        self.scales.append(scales)
        self.divisor = weight_divisor


def _quantize(method, format, values):
    from tools.artifact.schema import TensorSpec
    from tools.convert.methods import MethodInput, PrepareRequest
    from tools.convert.sources.logical import array_source

    recorder = Recorder()
    method(PrepareRequest(
        target=TensorSpec(id="t", shape=tuple(values.shape), format=format,
                          layout="row_split_k128_v1"),
        inputs=(MethodInput("t", array_source(values, "t"), ()),), policies={}, parameters={},
        rows_per_chunk=48)).produce(recorder)
    return torch.cat(recorder.codes), torch.cat(recorder.scales), recorder


def _spread_values(n, k, group):
    """BF16 values whose groups' largest magnitudes cover every place between powers of two."""
    generator = torch.Generator().manual_seed(4)
    values = torch.rand((n, k), generator=generator) * 2 - 1
    values *= torch.exp2(torch.rand((n, k // group), generator=generator) * 8 - 10
                         ).repeat_interleave(group, 1)
    values[0, :group] = 0
    return values.bfloat16()


def test_mxfp8_absmax_rounds_to_the_finest_scale_that_holds_the_group():
    from tools.convert.methods import mxfp8_absmax

    values = _spread_values(128, 256, 32)
    values[1, 0], values[1, 32] = 448.0, -449.0  # the largest E4M3 magnitude and one above it
    codes, exponents, recorder = _quantize(mxfp8_absmax, "mxfp8", values)
    assert not ((codes & 0x7F) == 0x7F).any()
    scale = torch.exp2(exponents.double() - 127).repeat_interleave(32, 1)
    decoded = codes.view(torch.float8_e4m3fn).double() * scale
    error = (decoded - values.double()).abs()
    # Half a step of a 4-bit significand, or of the subnormals.
    assert bool((error <= torch.maximum(values.double().abs() / 16, scale * 2.0**-10)).all())
    largest = values.double().abs().reshape(128, -1, 32).amax(-1) / scale[:, ::32]
    assert bool((largest <= 448).all()) and bool((largest[largest > 0] > 224).all())
    assert recorder.error == pytest.approx(float(error.square().sum()), rel=1e-6)


def test_nvfp4_absmax_takes_the_nearest_codes_under_the_peak_divisor():
    from tools.convert.methods import nvfp4_absmax

    values = _spread_values(128, 256, 16)
    codes, scales, recorder = _quantize(nvfp4_absmax, "nvfp4", values)
    divisor = struct.unpack("<f", recorder.divisor)[0]
    assert divisor == pytest.approx(2688.0 / float(values.abs().max()), rel=1e-6)
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(128, 256)
    real = scales.view(torch.float8_e4m3fn).double().repeat_interleave(16, 1) / divisor
    exact = values.double()
    error = (E2M1.double()[nibbles.long()] * real - exact).abs()
    best = (exact.unsqueeze(-1) - E2M1.double() * real.unsqueeze(-1)).abs().amin(-1)
    assert bool((error <= best * (1 + 1e-6)).all())
    # The scale is a sixth of the group's peak, rounded to E4M3 (1/16 of it at most).
    peak = exact.abs().reshape(128, -1, 16).amax(-1) / 6
    stored = real[:, ::16]
    assert bool(((stored - peak).abs() <= peak / 16 + 2.0**-10 / divisor).all())
    assert recorder.error == pytest.approx(float(error.square().sum()), rel=1e-6)


def _write_drafter_gguf(path) -> dict:
    """The fixture drafter as a llama.cpp dflash GGUF: Q8_0 matrices and codebooks, FP32 norms."""
    import gguf

    rng = np.random.default_rng(6)
    writer = gguf.GGUFWriter(str(path), "dflash")
    for key, value in {
            "embedding_length": H, "feed_forward_length": WIDTH, "block_count": DRAFT_LAYERS,
            "attention.head_count": 2, "attention.head_count_kv": DRAFT_KV,
            "attention.key_length": D, "attention.sliding_window": 64, "block_size": 4,
            "conv_kernel_size": 2, "conv_group_size": GROUP, "selector_rank": RANK,
            "selector_top_k": 4, "attention.layer_norm_rms_epsilon": 1e-5,
            "rope.freq_base": 500000.0}.items():
        (writer.add_float32 if isinstance(value, float) else writer.add_uint32)(
            "dflash." + key, value)
    writer.add_array("dflash.target_layers", [1, 2])
    writer.add_uint32("tokenizer.ggml.mask_token_id", 199)
    tensors = {}

    def matrix(name, n, k):
        value = rng.normal(size=(n, k)).astype(np.float32)
        tensors[name] = gguf.quants.quantize(value, gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(name, tensors[name], raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    def direct(name, *shape):
        tensors[name] = rng.normal(size=shape).astype(np.float32)
        writer.add_tensor(name, tensors[name])

    matrix("fc.weight", H, 2 * H)
    matrix("selector_hidden.weight", RANK, H)
    matrix("selector_predecessor.weight", VOCAB, RANK)
    matrix("selector_successor.weight", VOCAB, RANK)
    direct("enc.output_norm.weight", H)
    direct("output_norm.weight", H)
    for i in range(DRAFT_LAYERS):
        g = f"blk.{i}."
        for name, n, k in (("attn_q", 2 * D, H), ("attn_k", DRAFT_KV * D, H),
                           ("attn_v", DRAFT_KV * D, H), ("attn_output", H, 2 * D),
                           ("ffn_gate", WIDTH, H), ("ffn_up", WIDTH, H), ("ffn_down", H, WIDTH),
                           ("attn_conv_proj", 4 * (H // GROUP), H),
                           ("ffn_conv_proj", 4 * (H // GROUP), H)):
            matrix(f"{g}{name}.weight", n, k)
        direct(g + "attn_norm.weight", H)
        direct(g + "ffn_norm.weight", H)
        direct(g + "attn_q_norm.weight", D)
        direct(g + "attn_k_norm.weight", D)
        direct(g + "attn_conv_base", 2, 2, H)
        direct(g + "ffn_conv_base", 2, 2, H)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return tensors


@pytest.mark.parametrize("recipe_name", ["muse_glimmer_nvfp4", "muse_glimmer_nvfp4_bf16"])
def test_a_gguf_drafter_keeps_its_blocks_beside_stored_or_quantised_weights(tmp_path, recipe_name):
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.gguf import GGUFFile
    from tools.convert.sources.safetensors import SafetensorsSource

    pytest.importorskip("gguf")
    from safetensors.torch import save_file

    release = _write_release(tmp_path / "release")
    plain = recipe_name.endswith("_bf16")
    if plain:
        # The same checkpoint before quantisation: every matrix as BF16 values.
        for prefix in release.values:
            for suffix in (".weight_scale", ".weight_scale_2", ".weight_scale_inv", ".input_scale"):
                release.tensors.pop(prefix + suffix, None)
            release.tensors[prefix + ".weight"] = release.bf16(
                prefix + ".weight", *release.values[prefix].shape)
        save_file(release.tensors, tmp_path / "release" / "model.safetensors")
    drafter = _write_drafter_gguf(tmp_path / "drafter.gguf")
    out = tmp_path / "muse.ninfer"
    with (SafetensorsSource(tmp_path / "release") as base,
          GGUFFile(tmp_path / "drafter.gguf") as dflash2):
        model = muse_glimmer.build_model(base, vision=True, dflash2=dflash2)
        other = "muse_glimmer_nvfp4" if plain else "muse_glimmer_nvfp4_bf16"
        with pytest.raises(ValueError, match="text weights"):
            muse_glimmer.RECIPES[other](model, Recipe(model), {})
        recipe = Recipe(model)
        muse_glimmer.RECIPES[recipe_name](model, recipe, {"base": base, "dflash2": dflash2})
        convert(model, recipe, out, device="cpu", rows_per_chunk=64)
    with Artifact(out) as artifact:
        draft = artifact.directory.components["dflash2"]["config"]
        assert draft["target_layer_ids"] == [1, 2] and draft["num_target_layers"] == LAYERS + 1
        for name, tensor in (("feature_projection", "fc.weight"),
                             ("candidate_selector/hidden_projection", "selector_hidden.weight"),
                             ("layers/0/attention/key", "blk.0.attn_k.weight"),
                             ("layers/0/mlp_conv/kernel_projection", "blk.0.ffn_conv_proj.weight")):
            assert artifact.object(_parts(artifact, "dflash2/" + name)[0]).format == "gguf_q8_0"
        for name, tensor in (("layers/0/attention_conv/base_kernel", "blk.0.attn_conv_base"),
                             ("context_norm", "enc.output_norm.weight")):
            parent, begin, end = _parts(artifact, "dflash2/" + name)
            assert artifact.object(parent).format == "bf16"
            words = np.frombuffer(artifact.read_object(parent), "<i2")[begin:end].copy()
            assert torch.equal(torch.from_numpy(words).view(torch.bfloat16),
                               torch.from_numpy(drafter[tensor]).bfloat16().reshape(-1))
        # NVFP4 activations need the release's input scale, which a BF16 checkpoint lacks.
        for use in artifact.directory.uses:
            if use["parameter"].startswith("text/layers/") and "/mlp/" in use["parameter"]:
                assert use["activation_policy"] == ("A16Only" if plain else "AllowA4")
                assert ("activation_input_divisor" in use.get("auxiliaries", {})) != plain
        if not plain:
            return
        # Every matrix close to its BF16 values, the padding rows zero.
        for name, prefix, k in (
                ("text/token_embedding", "model.language_model.embed_tokens", H),
                ("text/layers/1/attention/gate",
                 "model.language_model.layers.1.self_attn.gate_proj", H),
                ("text/layers/0/mlp/down", "model.language_model.layers.0.mlp.down_proj", WIDTH),
                ("vision/layers/1/mlp/fc1", "model.vision_tower.layers.1.mlp.fc1", VH)):
            rows, divisor = _nvfp4_rows(artifact, name, k)
            exact = release.tensors[prefix + ".weight"].float()
            error = (rows[:exact.shape[0]] / divisor - exact).norm() / exact.norm()
            assert float(error) < 0.15
            assert not rows[exact.shape[0]:].any()
        for name in ("attention/key", "mlp/fc2"):
            parent = _parts(artifact, "vision/layers/0/" + name)[0]
            assert artifact.object(parent).format == "mxfp8"


def _write_gguf(path, blocks: dict, norms: dict, **overrides) -> None:
    """A llama.cpp muse-glimmer GGUF: `blocks` its matrices as (type name, encoded rows)."""

    import gguf

    writer = gguf.GGUFWriter(str(path), "muse-glimmer")
    values = {"block_count": LAYERS, "embedding_length": H, "feed_forward_length": WIDTH,
              "attention.head_count": HEADS, "attention.head_count_kv": KV_HEADS,
              "attention.key_length": D, "attention.value_length": D,
              "attention.sliding_window": 64, "rope.freq_base": 500000.0,
              "attention.layer_norm_rms_epsilon": 1e-5, "logit_scale": 0.19611613513818404,
              "final_logit_softcapping": 20.0} | overrides
    for key, value in values.items():
        (writer.add_float32 if isinstance(value, float) else writer.add_uint32)(
            "muse-glimmer." + key, value)
    writer.add_array("muse-glimmer.attention.sliding_window_pattern", [True, False])
    for name, (kind, rows) in blocks.items():
        writer.add_tensor(name, rows, raw_dtype=gguf.GGMLQuantizationType[kind])
    for name, value in norms.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _gguf_release(monkeypatch, tmp_path, hidden=256):
    for name, value in (("H", hidden), ("WIDTH", 512), ("D", 128)):
        monkeypatch.setitem(globals(), name, value)
    _write_release(tmp_path / "base")
    rng = np.random.default_rng(5)
    row_bytes = {"IQ3_XXS": 98, "IQ1_M": 56, "IQ4_XS": 136, "Q8_0": 8 * 34, "Q2_K": 84}
    blocks, norms = {}, {}

    def matrix(name, n, k, kind):
        shape = (n, 2 * k) if kind == "BF16" else (n, k // 256 * row_bytes[kind])
        blocks[name] = (kind, rng.integers(0, 120, shape, dtype=np.uint8))

    def norm(name, n, value=None):
        norms[name] = (np.full(n, value, np.float32) if value is not None
                       else rng.random(n, np.float32) + 1)

    matrix("token_embd.weight", VOCAB, H, "BF16")
    matrix("output.weight", VOCAB, H, "IQ4_XS")
    norm("output_norm.weight", H)
    for i in range(LAYERS):
        g = f"blk.{i}."
        for name, n, k, kind in (
                ("attn_q", HEADS * D, H, "IQ1_M"), ("attn_k", KV_HEADS * D, H, "Q8_0"),
                ("attn_v", KV_HEADS * D, H, "Q8_0"), ("attn_gate", HEADS * D, H, "Q2_K"),
                ("attn_output", H, HEADS * D, "IQ3_XXS"), ("ffn_gate", WIDTH, H, "IQ3_XXS"),
                ("ffn_up", WIDTH, H, "IQ1_M"), ("ffn_down", H, WIDTH, "IQ4_XS")):
            matrix(f"{g}{name}.weight", n, k, kind)
        for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            norm(f"{g}{name}.weight", H)
        norm(g + "attn_q_norm.weight", D, 3.87)
        norm(g + "attn_k_norm.weight", D, 1.0)
    return blocks, norms


def test_a_gguf_keeps_its_blocks_with_the_release_order_of_rotated_rows(tmp_path, monkeypatch):
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.gguf import GGUFFile
    from tools.convert.sources.safetensors import SafetensorsSource

    pytest.importorskip("gguf")
    blocks, norms = _gguf_release(monkeypatch, tmp_path)
    _write_gguf(tmp_path / "text.gguf", blocks, norms)
    out = tmp_path / "gguf.ninfer"
    with (SafetensorsSource(tmp_path / "base") as base,
          GGUFFile(tmp_path / "text.gguf") as stored):
        model = muse_glimmer.build_model(base, vision=True, gguf=stored)
        with pytest.raises(ValueError, match="nvfp4"):
            muse_glimmer.muse_glimmer_nvfp4(model, Recipe(model), {})
        recipe = Recipe(model)
        muse_glimmer.muse_glimmer_gguf(model, recipe, {})
        convert(model, recipe, out, device="cpu", rows_per_chunk=37)
    # llama.cpp stores the pair (j, j + D/2) of a head at rows 2j and 2j + 1.
    pairs = np.arange(D).reshape(D // 2, 2)
    release_order = np.concatenate((pairs[:, 0], pairs[:, 1]))
    with Artifact(out) as artifact:
        def rows(name):
            parent, _, _ = _parts(artifact, name)
            info = artifact.object(parent)
            return info.format, np.frombuffer(artifact.read_object(parent), np.uint8).reshape(
                info.shape[0], -1)

        for i in range(LAYERS):
            p, g = f"text/layers/{i}/", f"blk.{i}."
            for name, tensor, heads in (
                    ("attention/query", "attn_q", HEADS), ("attention/key", "attn_k", KV_HEADS),
                    ("attention/value", "attn_v", 0), ("attention/gate", "attn_gate", 0),
                    ("attention/output", "attn_output", 0), ("mlp/gate", "ffn_gate", 0),
                    ("mlp/up", "ffn_up", 0), ("mlp/down", "ffn_down", 0)):
                kind, expected = blocks[f"{g}{tensor}.weight"]
                if heads:
                    expected = expected.reshape(heads, D, -1)[:, release_order].reshape(
                        heads * D, -1)
                fmt, found = rows(p + name)
                assert fmt == "gguf_" + kind.lower()
                assert np.array_equal(found, expected)
            for name, tensor in (("input_norm", "attn_norm"), ("ffn_norm", "ffn_norm"),
                                 ("post_attention_norm", "post_attention_norm"),
                                 ("post_ffn_norm", "post_ffw_norm")):
                parent, begin, end = _parts(artifact, p + name)
                assert np.array_equal(np.frombuffer(artifact.read_object(parent), "<f4")[begin:end],
                                      norms[f"{g}{tensor}.weight"])
        for name, tensor, fmt in (("text/token_embedding", "token_embd", "bf16"),
                                  ("text/output_head", "output", "gguf_iq4_xs")):
            stored_format, found = rows(name)
            assert stored_format == fmt and len(found) == 256
            assert np.array_equal(found[:VOCAB], blocks[tensor + ".weight"][1])
            assert not found[VOCAB:].any()
        # The tower still comes from the release's directory.
        parent, _, _ = _parts(artifact, "vision/layers/0/mlp/fc1")
        assert artifact.object(parent).format == "nvfp4"


def test_a_gguf_of_scaled_nvfp4_matrices_takes_the_release_words(tmp_path, monkeypatch):
    """llama.cpp multiplies an NVFP4 matrix's products by its `.scale` and calibrates its
    activations by `.input_scale`: the artifact's divisors are their reciprocals. The token table
    beside them may be in blocks."""

    from tools.artifact.reader import Artifact
    from tools.convert.gguf_blocks import dequantize_nvfp4, matrix_source
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.gguf import GGUFFile
    from tools.convert.sources.safetensors import SafetensorsSource

    gguf = pytest.importorskip("gguf")
    if "NVFP4" not in gguf.GGMLQuantizationType.__members__:
        pytest.skip("this gguf package has no NVFP4 type")
    blocks, norms = _gguf_release(monkeypatch, tmp_path)
    rng = np.random.default_rng(9)
    shapes = {"attn_q": (HEADS * D, H), "attn_k": (KV_HEADS * D, H), "attn_v": (KV_HEADS * D, H),
              "attn_gate": (HEADS * D, H), "attn_output": (H, HEADS * D), "ffn_gate": (WIDTH, H),
              "ffn_up": (WIDTH, H), "ffn_down": (H, WIDTH)}
    matrices = {f"blk.{i}.{name}": shape for i in range(LAYERS) for name, shape in shapes.items()}
    factors = {}
    for name, (n, k) in (matrices | {"output": (VOCAB, H)}).items():
        blocks[name + ".weight"] = ("NVFP4", rng.integers(0, 127, (n, k // 64 * 36), np.uint8))
        # The release shares one factor between the matrices it stores as one parent.
        shared = name.replace("ffn_gate", "ffn_up")
        if name.endswith(("attn_q", "attn_k", "attn_v", "attn_gate")):
            shared = name.split(".attn_")[0]
        factor = factors.setdefault(shared, np.float32(2e-5 * (1 + len(factors))))
        norms[name + ".scale"] = np.array([factor], np.float32)
        if ".ffn_" in name:
            norms[name + ".input_scale"] = np.array([factor * 50], np.float32)
    blocks["token_embd.weight"] = ("Q8_0", rng.integers(0, 120, (VOCAB, H // 32 * 34), np.uint8))
    _write_gguf(tmp_path / "text.gguf", blocks, norms)
    out = tmp_path / "gguf.ninfer"
    with (SafetensorsSource(tmp_path / "base") as base,
          GGUFFile(tmp_path / "text.gguf") as stored):
        with pytest.raises(ValueError, match="does not store"):
            matrix_source(stored, "blk.0.ffn_up.weight", (WIDTH, H))
        model = muse_glimmer.build_model(base, gguf=stored)
        recipe = Recipe(model)
        muse_glimmer.muse_glimmer_gguf(model, recipe, {})
        convert(model, recipe, out, device="cpu", rows_per_chunk=37)
    with Artifact(out) as artifact:
        table, _, _ = _parts(artifact, "text/token_embedding")
        assert artifact.object(table).format == "gguf_q8_0"
        for name, tensor, (n, k) in (("text/output_head", "output", (VOCAB, H)),
                                     ("text/layers/1/mlp/up", "blk.1.ffn_up", (WIDTH, H)),
                                     ("text/layers/1/mlp/down", "blk.1.ffn_down", (H, WIDTH)),
                                     ("text/layers/1/attention/value", "blk.1.attn_v",
                                      (KV_HEADS * D, H))):
            rows, divisor = _nvfp4_rows(artifact, name, k)
            factor = float(norms[tensor + ".scale"][0])
            assert divisor == pytest.approx(1.0 / factor, rel=1e-6)
            expected = dequantize_nvfp4(blocks[tensor + ".weight"][1])
            assert np.array_equal(rows[:n].numpy(), expected)
        for role in ("gate", "up"):
            assert (_parts(artifact, f"text/layers/0/mlp/{role}")[0]
                    == _parts(artifact, "text/layers/0/mlp/gate")[0])


@pytest.mark.parametrize("change, message", [
    ({"attention.sliding_window": 128}, "sliding_window"),
    ({"logit_scale": 0.5}, "output_multiplier"),
])
def test_a_gguf_of_another_geometry_is_refused(tmp_path, monkeypatch, change, message):
    from tools.convert.sources.gguf import GGUFFile

    pytest.importorskip("gguf")
    blocks, norms = _gguf_release(monkeypatch, tmp_path)
    _write_gguf(tmp_path / "text.gguf", blocks, norms, **change)
    with GGUFFile(tmp_path / "text.gguf") as stored, pytest.raises(ValueError, match=message):
        muse_glimmer.validate_gguf(stored, muse_glimmer.text_config(_config()))


def test_a_gguf_with_learned_query_norms_is_refused(tmp_path, monkeypatch):
    from tools.convert.sources.gguf import GGUFFile

    pytest.importorskip("gguf")
    blocks, norms = _gguf_release(monkeypatch, tmp_path)
    norms["blk.1.attn_q_norm.weight"][3] = 2.0
    _write_gguf(tmp_path / "text.gguf", blocks, norms)
    with GGUFFile(tmp_path / "text.gguf") as stored, pytest.raises(ValueError, match="learned"):
        muse_glimmer.validate_gguf(stored, muse_glimmer.text_config(_config()))


def test_scaled_hadamard_text_round_trip(tmp_path, monkeypatch):
    from tools.artifact.reader import Artifact
    from tools.convert.pipeline import convert
    from tools.convert.recipe import Recipe
    from tools.convert.sources.gguf import GGUFFile, write_gguf
    from tools.convert.sources.safetensors import SafetensorsSource

    pytest.importorskip("gguf")
    _, norms = _gguf_release(monkeypatch, tmp_path, hidden=512)
    path = tmp_path / "rotated.gguf"
    _write_gguf(path, {}, norms)
    with GGUFFile(path) as source:
        kv = source.kv
    rng = np.random.default_rng(515)
    h = np.array([[1]])
    for _ in range(9):
        h = np.kron(h, [[1, 1], [1, -1]])
    h = (h / np.sqrt(512)).astype("<f2")
    fixed = {name: (v.shape, 0, v.tobytes()) for name, v in norms.items()}
    for key in ["token_embd", "output", "blk.0.attn_q", "blk.1.attn_q"]:
        fixed[key + ".hadamard"] = (h.shape, 1, h.tobytes())
    for key in ["token_embd", "output"]:
        fixed[key + ".weight"] = ((VOCAB, H), 3, rng.bytes(VOCAB * H // 32 * 20))
        fixed[key + ".in_scale"] = ((H,), 0, rng.random(H, np.float32).tobytes())
    for i in range(LAYERS):
        for name in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
                     "ffn_gate", "ffn_up", "ffn_down"):
            key = f"blk.{i}.{name}"
            fixed[key + ".in_scale"] = ((H,), 0, rng.random(H, np.float32).tobytes())
            if name in ("attn_k", "attn_v"):
                fixed[key + ".weight"] = ((KV_HEADS * D, H), 8, rng.bytes(KV_HEADS * D * H // 32 * 34))
            else:
                fixed[key + ".weight"] = ((H, H), 144, rng.bytes(H * H // 256 * 58))
                fixed[key + ".out_scale"] = ((H,), 0, rng.random(H, np.float32).tobytes())

    def write():
        write_gguf(path, kv, [(key, *v) for key, v in fixed.items()])

    write()
    out = tmp_path / "ternary.ninfer"
    with SafetensorsSource(tmp_path / "base") as base, GGUFFile(path) as stored:
        model = muse_glimmer.build_model(base, gguf=stored)
        assert model.config["scaled_hadamard_block"] == 512
        recipe = Recipe(model)
        muse_glimmer.muse_glimmer_gguf(model, recipe, {})
        convert(model, recipe, out, device="cpu", rows_per_chunk=37)
    order = np.arange(H).reshape(HEADS, D // 2, 2).transpose(0, 2, 1).reshape(-1)
    with Artifact(out) as artifact:
        for suffix, fmt in (("weight", "gguf_tq1_g"), ("in_scale", "fp32"), ("out_scale", "fp32")):
            key = "text/layers/1/attention/query" + ("" if suffix == "weight" else "/" + suffix)
            parent, _, _ = _parts(artifact, key)
            assert artifact.object(parent).format == fmt
            raw = np.frombuffer(fixed["blk.1.attn_q." + suffix][2], np.uint8).reshape(H, -1)
            assert artifact.read_object(parent) == (raw if suffix == "in_scale" else raw[order]).tobytes()

    def reject(message):
        write()
        with (SafetensorsSource(tmp_path / "base") as base, GGUFFile(path) as stored,
              pytest.raises(ValueError, match=message)):
            muse_glimmer.build_model(base, gguf=stored)

    key = "blk.1.attn_q.hadamard"
    original = fixed[key]
    h[-1, -1] *= -1
    fixed[key] = (h.shape, 1, h.tobytes())
    reject("attn_q.hadamard")
    fixed[key] = original
    fixed["blk.0.ffn_gate.in_scale"] = ((H,), 0, np.full(H, np.nan, np.float32).tobytes())
    reject("nonfinite")
