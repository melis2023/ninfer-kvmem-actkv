from __future__ import annotations

import json

import pytest
import torch

from tools.artifact.reader import Artifact
from tools.convert import dexter
from tools.convert.__main__ import main
from tools.convert.sources.logical import LogicalSource

HIDDEN, VOCAB, WIDTH, HEADS, KV_HEADS, HEAD_DIM = 64, 64, 128, 2, 1, 32
KEYS, VALUES, GDN_DIM, VISION, VISION_WIDTH, PATCH, SIDE = 2, 2, 128, 64, 128, 4, 4
TYPES = ["linear_attention", "full_attention"]


def _backbone():
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "vision_start_token_id": 60, "vision_end_token_id": 61,
        "text_config": {
            "attention_bias": False, "attn_output_gate": True, "hidden_act": "silu",
            "mlp_only_layers": [], "hidden_size": HIDDEN, "intermediate_size": WIDTH,
            "vocab_size": VOCAB, "num_hidden_layers": 2, "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "linear_num_key_heads": KEYS,
            "linear_num_value_heads": VALUES, "linear_key_head_dim": GDN_DIM,
            "linear_value_head_dim": GDN_DIM, "linear_conv_kernel_dim": 4, "layer_types": TYPES,
            "rms_norm_eps": 1e-6, "eos_token_id": 59, "rope_parameters": {
                "rope_type": "default", "mrope_interleaved": True, "rope_theta": 1e7,
                "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1]}},
        "vision_config": {
            "deepstack_visual_indexes": [], "hidden_act": "gelu_pytorch_tanh", "in_channels": 3,
            "depth": 1, "hidden_size": VISION, "intermediate_size": VISION_WIDTH, "num_heads": 2,
            "num_position_embeddings": SIDE * SIDE, "out_hidden_size": HIDDEN,
            "patch_size": PATCH, "spatial_merge_size": 2, "temporal_patch_size": 2}}


def _policy():
    return {
        "resize_imgs_with_padding": None, "max_lm_image_tokens": None, "enable_pointer_head": True,
        "pointer_global_first": True, "enable_intent_token": True, "history_stride": 1,
        "coordinate_space": "pixels", "action_expert": "step", "prefix_layout": 2,
        "history_pos_embed": True, "include_instruction_age": False, "action_dim": 5,
        "vlm_backbone": "qwen3_5", "enable_task_status_head": True, "chunk_size": 4,
        "fovea_crop_px": 224, "fovea_render_px": 672, "pointer_head_hidden_size": 8,
        "status_token_count": 2, "shared_action_token_count": 2, "action_offset": 2,
        "control_hz": 30, "click_hold_ms": 50, "n_history_cursor_states": 60,
        "input_frame_stride_ms": 200, "max_image_pixels": 518400, "tokenizer_max_length": 512,
        "pixel_mean_xy": [650.0, 382.0], "pixel_scale_px": 296.0}


def _tensors():
    text, visual = dexter._VLM + "language_model.", dexter._VLM + "visual."
    shapes = {
        text + "embed_tokens.weight": (VOCAB, HIDDEN), text + "norm.weight": (HIDDEN,),
        visual + "patch_embed.proj.weight": (VISION, 3, 2, PATCH, PATCH),
        visual + "patch_embed.proj.bias": (VISION,),
        visual + "pos_embed.weight": (SIDE * SIDE, VISION),
        visual + "merger.norm.weight": (VISION,), visual + "merger.norm.bias": (VISION,),
        "model.head_tokens.weight": (4, HIDDEN),
    }
    qkv = (2 * KEYS + VALUES) * GDN_DIM
    for i, kind in enumerate(TYPES):
        p = f"{text}layers.{i}."
        shapes |= {p + "input_layernorm.weight": (HIDDEN,),
                   p + "post_attention_layernorm.weight": (HIDDEN,),
                   p + "mlp.gate_proj.weight": (WIDTH, HIDDEN),
                   p + "mlp.up_proj.weight": (WIDTH, HIDDEN),
                   p + "mlp.down_proj.weight": (HIDDEN, WIDTH)}
        if kind == "linear_attention":
            a = p + "linear_attn."
            shapes |= {a + "in_proj_qkv.weight": (qkv, HIDDEN),
                       a + "in_proj_z.weight": (VALUES * GDN_DIM, HIDDEN),
                       a + "in_proj_a.weight": (VALUES, HIDDEN),
                       a + "in_proj_b.weight": (VALUES, HIDDEN), a + "A_log": (VALUES,),
                       a + "dt_bias": (VALUES,), a + "conv1d.weight": (qkv, 1, 4),
                       a + "norm.weight": (GDN_DIM,),
                       a + "out_proj.weight": (HIDDEN, VALUES * GDN_DIM)}
        else:
            a = p + "self_attn."
            shapes |= {a + "q_proj.weight": (2 * HEADS * HEAD_DIM, HIDDEN),
                       a + "k_proj.weight": (KV_HEADS * HEAD_DIM, HIDDEN),
                       a + "v_proj.weight": (KV_HEADS * HEAD_DIM, HIDDEN),
                       a + "q_norm.weight": (HEAD_DIM,), a + "k_norm.weight": (HEAD_DIM,),
                       a + "o_proj.weight": (HIDDEN, HEADS * HEAD_DIM)}

    def affine(name, rows, columns):
        shapes[name + ".weight"], shapes[name + ".bias"] = (rows, columns), (rows,)

    block = visual + "blocks.0."
    for norm in ("norm1", "norm2"):
        shapes[block + norm + ".weight"] = shapes[block + norm + ".bias"] = (VISION,)
    affine(block + "attn.qkv", 3 * VISION, VISION)
    affine(block + "attn.proj", VISION, VISION)
    affine(block + "mlp.linear_fc1", VISION_WIDTH, VISION)
    affine(block + "mlp.linear_fc2", VISION, VISION_WIDTH)
    affine(visual + "merger.linear_fc1", 4 * VISION, 4 * VISION)
    affine(visual + "merger.linear_fc2", HIDDEN, 4 * VISION)
    affine("model.state_proj", HIDDEN, 5)
    affine("model.pointer_head.query", 8, 2 * HIDDEN)
    affine("model.pointer_head.key", 8, HIDDEN + 2)
    affine("model.pointer_head.prompt_query", 8, HIDDEN)
    affine("model.step_expert.projection", 7, 2 * HIDDEN)
    affine("model.task_status_head.projection", 3, 2 * HIDDEN)
    generator = torch.Generator().manual_seed(7)
    return {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}


@pytest.fixture
def release(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    root = tmp_path / "dexter"
    (root / "pretrained_model").mkdir(parents=True)
    (root / "processor").mkdir()
    tensors = _tensors()
    safetensors.save_file(tensors, root / "pretrained_model/model.safetensors")
    half = torch.full((5,), 0.5)
    safetensors.save_file(
        {f"{group}.{name}": half.clone() for group in ("observation.state", "action")
         for name in ("mean", "std")},
        root / "pretrained_model/policy_preprocessor_step_5_normalizer_processor.safetensors")

    def dump(path, value):
        (root / path).write_text(json.dumps(value))

    dump("pretrained_model/config.json", _policy())
    dump("processor/config.json", _backbone())
    dump("processor/preprocessor_config.json", {
        "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "size": {"shortest_edge": 65536}})
    dump("processor/tokenizer.json", {
        "model": {"type": "BPE", "vocab": {f"t{i}": i for i in range(VOCAB)}, "merges": []},
        "added_tokens": []})
    dump("processor/tokenizer_config.json", {})
    dump("model_settings.json", {
        "name": "dexter-test", "play": {"button_threshold": 0.5, "cursor_deadzone": 0.0,
                                        "scroll_threshold": 0.5, "scroll_gain": 1.0},
        "combine": {"name": "play_to_end", "numbers": {}},
        "step_status": {"complete_threshold": 0.9, "impossible_threshold": 0.9}})
    return root, tensors


def _placed(artifact, name):
    """The object that holds a parameter and its range of values there."""

    binding = artifact.directory.bindings[name]
    if "object" in binding:
        return binding["object"], (0, None)
    part, = binding["parts"]
    return part["object"], part["range"]


def _stored(artifact, name):
    """The logical values of one parameter, read through its binding."""

    key, (begin, end) = _placed(artifact, name)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[artifact.object(key).format]
    values = torch.frombuffer(bytearray(artifact.read_object(key)), dtype=dtype)
    return values[begin:end].float()


def test_release_folder_converts_to_one_artifact(release, tmp_path):
    root, tensors = release
    out = tmp_path / "dexter.ninfer"
    main(["--model", str(root), "--recipe", "dexter_bf16", "--out", str(out), "--device", "cpu"])
    text = dexter._VLM + "language_model.layers."

    def bf16(value):
        return value.to(torch.bfloat16).float().reshape(-1)

    with Artifact(out) as artifact:
        config = artifact.directory.components["text"]["config"]
        assert config["architectures"] == ["DexterPolicy"]
        assert config["policy"]["action_offset"] == 2
        assert artifact.directory.components["vision"]["target"] == "text"
        # One 16-row tile of gate_up holds 8 gate rows and the same 8 up rows.
        gate, up = (tensors[f"{text}0.mlp.{name}_proj.weight"] for name in ("gate", "up"))
        paired = torch.cat([torch.cat([gate[r:r + 8], up[r:r + 8]]) for r in range(0, WIDTH, 8)])
        assert torch.equal(_stored(artifact, "text/layers/0/mlp/gate_up"), bf16(paired))
        # Each head's q_proj rows are its query, then its output gate.
        a = f"{text}1.self_attn."
        both = tensors[a + "q_proj.weight"].reshape(HEADS, 2, HEAD_DIM, HIDDEN)
        assert torch.equal(_stored(artifact, "text/layers/1/attention/input"), bf16(torch.cat([
            both[:, 0].reshape(-1, HIDDEN), both[:, 1].reshape(-1, HIDDEN),
            tensors[a + "k_proj.weight"], tensors[a + "v_proj.weight"]])))
        taps = tensors[f"{text}0.linear_attn.conv1d.weight"][:, 0].T
        assert torch.equal(_stored(artifact, "text/layers/0/gdn/convolution"), bf16(taps))
        # A recurrent layer's projections are one matrix of whole 128-row tiles.
        rows = torch.cat([tensors[f"{text}0.linear_attn.in_proj_{role}.weight"]
                          for role in ("qkv", "z", "a", "b")])
        stored = _stored(artifact, "text/layers/0/gdn/input")
        assert len(stored) == (len(rows) + 127) // 128 * 128 * HIDDEN
        assert torch.equal(stored[:rows.numel()], bf16(rows)) and not stored[rows.numel():].any()
        # The release keeps these norms zero-centred; the gated one it multiplies by as stored.
        for name, tensor in (("0/input_norm", "0.input_layernorm"),
                             ("1/attention/key_norm", "1.self_attn.k_norm")):
            assert torch.equal(_stored(artifact, f"text/layers/{name}"),
                               1 + tensors[f"{text}{tensor}.weight"])
        assert torch.equal(_stored(artifact, "text/layers/0/gdn/norm"),
                           tensors[f"{text}0.linear_attn.norm.weight"])


def _moments(tensors):
    """What tests/models/dexter/reference.py measures, of random inputs with unequal columns."""

    generator = torch.Generator().manual_seed(11)

    def outer(columns):
        rows = torch.randn(400, 8, generator=generator) @ torch.randn(8, columns, generator=generator)
        rows += 0.3 * torch.randn(400, columns, generator=generator)
        rows *= torch.logspace(-1, 1, columns)[torch.randperm(columns, generator=generator)]
        return rows.T @ rows / len(rows)

    text, block = "text/layers/", "vision/blocks/0/"
    widths = {block + "attention/qkv": VISION, block + "attention/output": VISION,
              block + "mlp/up": VISION, block + "mlp/down": VISION_WIDTH,
              text + "0/gdn/input": HIDDEN, text + "0/gdn/output": VALUES * GDN_DIM,
              text + "1/attention/input": HIDDEN, text + "1/attention/output": HEADS * HEAD_DIM}
    for layer in "01":
        widths |= {f"{text}{layer}/mlp/gate_up": HIDDEN, f"{text}{layer}/mlp/down": WIDTH}
    moments = {name: outer(columns) for name, columns in widths.items()}
    for role in ("query", "key", "value"):
        moments[f"{text}1/attention/{role}"] = torch.rand(HEAD_DIM, generator=generator) + 0.1
    return moments


def test_the_int8_recipe_leaves_every_product_as_it_was(release, tmp_path):
    from safetensors.torch import save_file

    root, tensors = release
    paths = {kind: tmp_path / f"{kind}.ninfer" for kind in ("bf16", "int8")}
    moments = _moments(tensors)
    save_file(moments, tmp_path / "moments.safetensors")
    for kind, out in paths.items():
        extra = ["--source", f"moments={tmp_path / 'moments.safetensors'}"] if kind == "int8" else []
        main(["--model", str(root), "--recipe", f"dexter_{kind}", "--out", str(out), "--device",
              "cpu", *extra])
    with Artifact(paths["bf16"]) as plain, Artifact(paths["int8"]) as coded:

        def old(name, *shape):
            return _stored(plain, name).reshape(*shape)

        def new(name, *shape):
            return _stored(coded, name).reshape(*shape)

        def matrix(name, columns):
            key, _ = _placed(coded, name + "/codes")
            codes = torch.frombuffer(bytearray(coded.read_object(key)), dtype=torch.int8)
            key, _ = _placed(coded, name + "/scales")
            scales = torch.frombuffer(bytearray(coded.read_object(key)), dtype=torch.float16)
            assert codes.abs().max() <= 127
            return (codes.float().reshape(-1, columns // 64, 64) *
                    scales.float().reshape(-1, columns // 64, 1)).reshape(-1, columns)

        def same(name, columns, inputs, outputs=1.0):
            """`inputs` and `outputs`: what the neighbours now multiply this matrix's by."""
            was = old(name, -1, columns)
            now = matrix(name, columns) * inputs * outputs
            error = (now - was) @ moments[name] * (now - was)
            assert error.sum() < 2e-4 * (was @ moments[name] * was).sum(), name

        def ratio(name):
            return new(name, -1) / old(name, -1)

        text, block = "text/layers/", "vision/blocks/0/"
        for layer, mixer in ((0, "gdn/"), (1, "attention/")):
            p = f"{text}{layer}/"
            up = torch.ones(2 * WIDTH)
            places = torch.arange(2 * WIDTH).reshape(-1, 2, 8)[:, 1].reshape(-1)
            same(p + "mlp/gate_up", HIDDEN, ratio(p + "mlp_norm"), _filled(
                up, places, taken := _taken(matrix(p + "mlp/down", WIDTH),
                                            old(p + "mlp/down", -1, WIDTH)))[:, None])
            same(p + "mlp/down", WIDTH, 1 / taken)
        same(text + "0/gdn/input", HIDDEN, ratio(text + "0/input_norm"))
        same(text + "0/gdn/output", VALUES * GDN_DIM, new(text + "0/gdn/output/balance", -1))
        # The keys' factor leaves the queries; the values' comes off behind the attention.
        a = text + "1/attention/"
        assert torch.allclose(ratio(a + "query_norm") * ratio(a + "key_norm"),
                              torch.ones(HEAD_DIM), atol=1e-5)
        turned = ratio(a + "key_norm")[:HEAD_DIM // 4].reshape(2, -1)
        assert torch.allclose(turned[0], turned[1]) and ratio(a + "key_norm").std() > 0.01
        weight = old(a + "output", HIDDEN, KV_HEADS, -1, HEAD_DIM)
        values = (weight.square().sum((0, 2)) / moments[a + "value"]).pow(0.25)
        values = (values / values.log().mean().exp()).reshape(-1)
        rows = torch.ones(2 * (HEADS + KV_HEADS) * HEAD_DIM)
        rows[-KV_HEADS * HEAD_DIM:] = 1 / values
        same(a + "input", HIDDEN, ratio(text + "1/input_norm"), rows[:, None])
        same(a + "output", HEADS * HEAD_DIM,
             new(a + "output/balance", -1) * values.repeat(HEADS // KV_HEADS))

        taken = _taken(matrix(block + "attention/output", VISION),
                       old(block + "attention/output", -1, VISION))
        assert torch.allclose(ratio(block + "attention/qkv_bias")[2 * VISION:], 1 / taken, rtol=0.02)
        same(block + "attention/output", VISION, 1 / taken)
        same(block + "attention/qkv", VISION, ratio(block + "norm1"),
             _filled(torch.ones(3 * VISION), torch.arange(2 * VISION, 3 * VISION), taken)[:, None])
        assert torch.allclose(ratio(block + "norm1"), ratio(block + "norm1_bias"))
        same(block + "mlp/up", VISION, ratio(block + "norm2"))
        same(block + "mlp/down", VISION_WIDTH, new(block + "mlp/down/balance", -1))


def _filled(rows, places, values):
    rows[places] = values
    return rows


def _taken(now, was):
    """The factor each column of `was` got, from the codes of both."""
    return (now * was).sum(0) / was.square().sum(0)


def test_joint_rounding_lowers_the_error_over_the_inputs():
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(32, 128, generator=generator)
    rows = torch.randn(512, 12, generator=generator) @ torch.randn(12, 128, generator=generator)
    rows += 0.05 * torch.randn(512, 128, generator=generator)
    moments = rows.T @ rows / len(rows)

    def error(codes, scales):
        stored = (codes.float().reshape(32, 2, 64) * scales.float()[..., None]).reshape(32, 128)
        assert (stored - weight).abs().max() < 4 * scales.max()
        return ((stored - weight) @ moments * (stored - weight)).sum()

    # Uncorrelated inputs leave each value its own rounding.
    codes, scales = plain = dexter.int8_matrix(weight, torch.eye(128))
    peaks = weight.reshape(32, 2, 64).abs().amax(-1)
    assert torch.all(scales.double() * 127 >= peaks) and codes.abs().amax() == 127
    assert torch.equal(codes, torch.round(
        weight.reshape(32, 2, 64) / scales.float()[..., None]).to(torch.int8).reshape(32, 128))
    assert error(*dexter.int8_matrix(weight, moments)) < 0.2 * error(*plain)


def test_interleaved_rows_read_any_range():
    first, second = torch.arange(48.0).reshape(16, 3), -torch.arange(48.0).reshape(16, 3)

    def source(value):
        return LogicalSource((16, 3), "m", lambda begin, end: value.reshape(-1)[begin:end])

    rows = dexter.interleaved_rows(source(first), source(second), 8)
    whole = torch.cat([first[:8], second[:8], first[8:], second[8:]]).reshape(-1)
    for begin, end in ((0, 96), (5, 7), (20, 80), (23, 25), (95, 96)):
        assert torch.equal(rows.values(begin, end), whole[begin:end])


@pytest.mark.parametrize("change", [
    {"prefix_layout": 1}, {"action_expert": "chunk"}, {"history_stride": 2}])
def test_other_policies_are_refused(release, tmp_path, change):
    root, _ = release
    path = root / "pretrained_model/config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError, match=next(iter(change))):
        main(["--model", str(root), "--recipe", "dexter_bf16", "--out",
              str(tmp_path / "out.ninfer"), "--device", "cpu"])


def test_each_recipe_names_the_sources_it_reads(release, tmp_path):
    root, _ = release
    with pytest.raises(ValueError, match="moments=FILE"):
        main(["--model", str(root), "--recipe", "dexter_int8", "--out", str(tmp_path / "o.ninfer"),
              "--device", "cpu"])
