"""Dexter-1 (Steelman Labs' cursor-control policy) from its release folder.

Dexter-1 is a Qwen3.5 0.8B vision-language backbone whose prefix is one forward pass: the task
prompt, the screen, a magnified crop around the cursor, the cursor history and four head tokens.
Small heads read the final hidden states as a pointer position, a gesture and a task status; the
model generates no tokens. Norms, biases, the position table and the heads are FP32, the patch
embedding, the merger and the token table BF16. The towers' matrices depend on the recipe:

  * `dexter_bf16`: BF16, as the release runs them;
  * `dexter_int8`: INT8 codes with a binary16 scale per 64 columns. The engine rounds the rows they
    multiply to INT8 as well, a scale per 64 values, so each column is divided beforehand by a
    factor that gives its inputs and its weights the same relative size. A norm or a linear matrix
    before the product absorbs the factors; where neither does, `<matrix>/balance` stores them for
    the engine. The text attention's keys and values take such factors too. A row's codes are chosen
    together, each column's rounding error made up for by the columns after it (GPTQ). Both follow
    from the second moments of every matrix's inputs, which `--source moments=FILE` names
    (tests/models/dexter/reference.py writes the file).

Three matrices are stored in the row order the engine's fused kernels read:

  * `attention/input`: the first halves of each head's `q_proj` rows (the query), the second halves
    (the output gate), `k_proj`, `v_proj`;
  * `gdn/input`: `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, zeros up to 128 rows;
  * `mlp/gate_up` alternates 8 rows of `gate_proj` with the same 8 rows of `up_proj`, so one
    16-row tensor-core tile holds both factors of its SwiGLU products.

    python -m tools.convert --model dexter-1-0.8b --recipe dexter_bf16 --out dexter-1-0.8b.ninfer

The folder is the release's: `pretrained_model/` (the policy's config and weights), `processor/`
(the backbone's config and tokenizer) and `model_settings.json`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .model import Model, Parameter
from .resources import token_domain
from .sources.logical import LogicalSource, select_rows
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURES = ("DexterPolicy",)
BACKBONE = "Qwen3_5ForConditionalGeneration"
_VLM = "model.vlm_with_expert.vlm.model."
# Rows of each factor in one m16 tensor-core tile of mlp/gate_up.
GATE_UP_ROWS = 8
# Rows of a tile of the engine's products.
TILE_ROWS = 128
# Columns that share a scale in an INT8 matrix.
INT8_GROUP = 64
# What the rounding adds to the inputs' second moments, a share of their mean.
GPTQ_DAMPING = 0.01


def is_dexter(root: Path) -> bool:
    root = Path(root)
    return all((root / name).is_file() for name in (
        "pretrained_model/config.json", "processor/config.json", "model_settings.json"))


def _read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _require(source: dict, label: str, expected: dict) -> None:
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f"{label}: {key} is {source.get(key)!r}; Dexter-1 uses {value!r}")


def _positive(source: dict, label: str, *keys: str) -> dict:
    result = {}
    for key in keys:
        value = source.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label}: {key} must be a positive integer")
        result[key] = value
    return result


def text_config(backbone: dict) -> dict:
    """The language model's geometry, normalised for src/models/dexter."""

    if backbone.get("architectures") != [BACKBONE]:
        raise ValueError(f"Dexter-1's backbone is {BACKBONE}")
    text = backbone["text_config"]
    _require(text, "text_config", {
        "attention_bias": False, "attn_output_gate": True, "hidden_act": "silu",
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "mlp_only_layers": []})
    rope = text["rope_parameters"]
    _require(rope, "rope_parameters", {"rope_type": "default", "mrope_interleaved": True})
    out = {"architectures": list(ARCHITECTURES), "model_type": "dexter"}
    out |= _positive(text, "text_config", "hidden_size", "intermediate_size", "vocab_size",
                     "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
                     "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                     "linear_value_head_dim", "linear_conv_kernel_dim")
    layers = text["layer_types"]
    if len(layers) != out["num_hidden_layers"] or any(
            kind not in ("linear_attention", "full_attention") for kind in layers):
        raise ValueError("layer_types must name every layer")
    out["layer_types"] = list(layers)
    if out["num_attention_heads"] % out["num_key_value_heads"]:
        raise ValueError("query heads must be a multiple of the key/value heads")
    if out["intermediate_size"] % GATE_UP_ROWS:
        raise ValueError(f"intermediate_size must be a multiple of {GATE_UP_ROWS}")
    out["rms_norm_eps"] = float(text["rms_norm_eps"])
    out["rope_theta"] = float(rope["rope_theta"])
    out["partial_rotary_factor"] = float(rope["partial_rotary_factor"])
    out["mrope_section"] = [int(v) for v in rope["mrope_section"]]
    for key in ("vision_start_token_id", "vision_end_token_id"):
        out |= _positive(backbone, "processor/config.json", key)
    return out


def vision_config(backbone: dict, processor: dict) -> dict:
    vision = backbone["vision_config"]
    _require(vision, "vision_config", {
        "deepstack_visual_indexes": [], "hidden_act": "gelu_pytorch_tanh", "in_channels": 3})
    out = _positive(vision, "vision_config", "depth", "hidden_size", "intermediate_size",
                    "num_heads", "num_position_embeddings", "out_hidden_size", "patch_size",
                    "spatial_merge_size", "temporal_patch_size")
    out["in_channels"] = 3
    out["image_mean"] = [float(v) for v in processor["image_mean"]]
    out["image_std"] = [float(v) for v in processor["image_std"]]
    out["min_pixels"] = int(processor["size"]["shortest_edge"])
    side = int(round(out["num_position_embeddings"] ** 0.5))
    if side * side != out["num_position_embeddings"]:
        raise ValueError("vision_config: the position table must be square")
    return out


def policy_config(policy: dict, settings: dict, statistics: dict) -> dict:
    """The fields of the policy the engine executes; the rest must have Dexter-1's values."""

    label = "pretrained_model/config.json"
    _require(policy, label, {
        "resize_imgs_with_padding": None, "max_lm_image_tokens": None, "enable_pointer_head": True,
        "pointer_global_first": True, "enable_intent_token": True, "history_stride": 1,
        "coordinate_space": "pixels", "action_expert": "step", "prefix_layout": 2,
        "history_pos_embed": True, "include_instruction_age": False, "action_dim": 5,
        "vlm_backbone": "qwen3_5", "enable_task_status_head": True})
    out = _positive(policy, label, "chunk_size", "fovea_crop_px", "fovea_render_px",
                    "pointer_head_hidden_size", "status_token_count", "shared_action_token_count",
                    "action_offset", "control_hz", "click_hold_ms", "n_history_cursor_states",
                    "input_frame_stride_ms", "action_dim", "max_image_pixels",
                    "tokenizer_max_length")
    out["pixel_mean_xy"] = [float(v) for v in policy["pixel_mean_xy"]]
    out["pixel_scale_px"] = float(policy["pixel_scale_px"])
    for name, values in statistics.items():
        if any(value != 0.5 for value in values):
            raise ValueError(f"{name}: Dexter-1 normalizes states and actions by mean and std 0.5")
    play, status = settings["play"], settings["step_status"]
    out["name"] = str(settings["name"])
    out["play"] = {key: float(play[key]) for key in (
        "button_threshold", "cursor_deadzone", "scroll_threshold", "scroll_gain")}
    out["combine"] = settings["combine"]
    out["step_status"] = {key: float(status[key]) for key in (
        "complete_threshold", "impossible_threshold")}
    return out


def interleaved_rows(first: LogicalSource, second: LogicalSource, block: int) -> LogicalSource:
    """`block` rows of `first`, the same rows of `second`, then the next `block` rows of each."""

    if len(first.shape) != 2 or first.shape != second.shape or first.shape[0] % block:
        raise ValueError("interleaving needs two equal matrices of whole row blocks")
    n, k = first.shape

    def read(begin: int, end: int) -> torch.Tensor:
        parts, cursor = [], begin
        while cursor < end:
            row = cursor // k
            group, within = divmod(row, block)
            stop = min(end, (group + 1) * block * k)
            base = (group // 2 * block + within) * k + cursor % k
            parts.append((first if group % 2 == 0 else second).values(base, base + stop - cursor))
            cursor = stop
        return torch.cat(parts) if parts else first.values(0, 0)

    return LogicalSource((2 * n, k), f"interleave{block}({first.label}, {second.label})", read)


def filled_rows(sources: tuple[LogicalSource, ...], rows: int) -> LogicalSource:
    """The rows of every source in turn, then zeros up to `rows`."""

    k = sources[0].shape[1]
    if any(source.shape[1] != k for source in sources) or sum(s.shape[0] for s in sources) > rows:
        raise ValueError("these matrices do not fit the rows asked for")

    def read(begin: int, end: int) -> torch.Tensor:
        whole = torch.cat([source.values() for source in sources])
        return torch.nn.functional.pad(whole, (0, rows * k - whole.numel()))[begin:end]

    return LogicalSource((rows, k), f"fill{rows}({', '.join(s.label for s in sources)})", read)


def columns_of(source: LogicalSource, first: int, last: int) -> LogicalSource:
    rows, columns = source.shape
    return LogicalSource(
        (rows, last - first), f"columns[{first}:{last}]({source.label})",
        lambda begin, end: source.values().reshape(rows, columns)[:, first:last]
        .reshape(-1)[begin:end])


def _resources(root: Path, backbone: dict, vocab: int):
    folder = root / "processor"
    payloads = {
        "tokenizer.json": (folder / "tokenizer.json").read_bytes(),
        "tokenizer_config.json": (folder / "tokenizer_config.json").read_bytes(),
        # The engine's tokenizer takes its stop tokens from this file; Dexter generates none.
        "generation_config.json": json.dumps(
            {"eos_token_id": backbone["text_config"]["eos_token_id"]}).encode() + b"\n",
    }
    count, special = token_domain(json.loads(payloads["tokenizer.json"]),
                                  json.loads(payloads["tokenizer_config.json"]), vocab)
    references = {role: f"resource/text/{role}" for role in payloads}
    return references, {references[role]: data for role, data in payloads.items()}, count, special


def build_model(root: Path, store: SafetensorsSource, statistics: SafetensorsSource,
                moments: SafetensorsSource | None = None) -> Model:
    """The release's parameters; with `moments`, the towers' matrices in INT8."""

    root = Path(root)
    backbone = _read(root / "processor/config.json")
    text = text_config(backbone)
    vision = vision_config(backbone, _read(root / "processor/preprocessor_config.json"))
    values = {name: statistics.read_flat(name, 0, statistics.describe(name).shape[0]).tolist()
              for name in ("observation.state.mean", "observation.state.std",
                           "action.mean", "action.std")}
    text["policy"] = policy = policy_config(
        _read(root / "pretrained_model/config.json"), _read(root / "model_settings.json"), values)
    if vision["out_hidden_size"] != text["hidden_size"]:
        raise ValueError("the vision tower's output width differs from the language model's")
    references, payloads, count, special = _resources(root, backbone, text["vocab_size"])
    model = Model({"text": {"config": text, "resources": references},
                   "vision": {"config": vision, "target": "text"}},
                  resources=payloads, token_count=count, special_token_ids=special)

    def add(name, tensor, shape, fmt="bf16", source_shape=None):
        source = tensor if isinstance(tensor, LogicalSource) else tensor_source(
            store, tensor, shape, source_shape=source_shape)
        model.add(Parameter(name, shape, source, direct_format=fmt))

    def affine(name, tensor, rows, columns, fmt="bf16", source_shape=None):
        add(name, tensor + ".weight", (rows, columns), fmt, source_shape)
        add(name + "_bias", tensor + ".bias", (rows,), "fp32")

    def scale(name, tensor, width):
        """The factor a zero-centred norm multiplies by: 1 + w, in FP32 as the release adds it."""
        source = tensor_source(store, tensor, (width,))
        add(name, LogicalSource(
            (width,), f"1 + {source.label}",
            lambda begin, end: 1.0 + source.values(begin, end).float()), (width,), "fp32")

    h, inner = text["hidden_size"], text["intermediate_size"]
    language = _VLM + "language_model."
    add("text/token_embedding", language + "embed_tokens.weight", (text["vocab_size"], h))
    scale("text/final_norm", language + "norm.weight", h)
    heads, kv_heads, d = (text["num_attention_heads"], text["num_key_value_heads"],
                          text["head_dim"])
    keys, gdn_values, gd = (text["linear_num_key_heads"], text["linear_num_value_heads"],
                            text["linear_key_head_dim"])
    qkv = (2 * keys + gdn_values) * gd
    for i, kind in enumerate(text["layer_types"]):
        s, p = f"{language}layers.{i}.", f"text/layers/{i}/"
        scale(p + "input_norm", s + "input_layernorm.weight", h)
        scale(p + "mlp_norm", s + "post_attention_layernorm.weight", h)
        if kind == "linear_attention":
            g, a = p + "gdn/", s + "linear_attn."
            rows = {"qkv": qkv, "z": gdn_values * gd, "a": gdn_values, "b": gdn_values}
            filled = (sum(rows.values()) + TILE_ROWS - 1) // TILE_ROWS * TILE_ROWS
            add(g + "input", filled_rows(tuple(
                tensor_source(store, a + f"in_proj_{role}.weight", (count, h))
                for role, count in rows.items()), filled), (filled, h))
            add(g + "a_log", a + "A_log", (gdn_values,), "fp32")
            add(g + "dt_bias", a + "dt_bias", (gdn_values,), "fp32")
            taps = text["linear_conv_kernel_dim"]
            kernel = tensor_source(store, a + "conv1d.weight", (qkv, taps),
                                   source_shape=(qkv, 1, taps))
            add(g + "convolution", LogicalSource(
                (taps, qkv), f"taps({kernel.label})",
                lambda begin, end, kernel=kernel, taps=taps:
                    kernel.values().reshape(-1, taps).T.reshape(-1)[begin:end]), (taps, qkv))
            add(g + "norm", a + "norm.weight", (gd,), "fp32")
            add(g + "output", a + "out_proj.weight", (h, gdn_values * gd))
        else:
            g, a = p + "attention/", s + "self_attn."
            both = tensor_source(store, a + "q_proj.weight", (2 * heads * d, h))
            halves = [select_rows(both, tuple(
                ((2 * head + half) * d, (2 * head + half + 1) * d) for head in range(heads)))
                for half in (0, 1)]
            narrow = [tensor_source(store, a + f"{role}_proj.weight", (kv_heads * d, h))
                      for role in "kv"]
            rows = 2 * (heads + kv_heads) * d
            add(g + "input", filled_rows((*halves, *narrow), rows), (rows, h))
            scale(g + "query_norm", a + "q_norm.weight", d)
            scale(g + "key_norm", a + "k_norm.weight", d)
            add(g + "output", a + "o_proj.weight", (h, heads * d))
        add(p + "mlp/gate_up", interleaved_rows(
            tensor_source(store, s + "mlp.gate_proj.weight", (inner, h)),
            tensor_source(store, s + "mlp.up_proj.weight", (inner, h)), GATE_UP_ROWS),
            (2 * inner, h))
        add(p + "mlp/down", s + "mlp.down_proj.weight", (h, inner))

    w, mlp = vision["hidden_size"], vision["intermediate_size"]
    patch, temporal, merge = (vision["patch_size"], vision["temporal_patch_size"],
                              vision["spatial_merge_size"])
    visual = _VLM + "visual."
    affine("vision/patch_embedding", visual + "patch_embed.proj", w, 3 * temporal * patch * patch,
           source_shape=(w, 3, temporal, patch, patch))
    add("vision/position_embedding", visual + "pos_embed.weight",
        (vision["num_position_embeddings"], w), "fp32")
    for i in range(vision["depth"]):
        s, p = f"{visual}blocks.{i}.", f"vision/blocks/{i}/"
        for norm in ("norm1", "norm2"):
            add(p + norm, s + norm + ".weight", (w,), "fp32")
            add(p + norm + "_bias", s + norm + ".bias", (w,), "fp32")
        affine(p + "attention/qkv", s + "attn.qkv", 3 * w, w)
        affine(p + "attention/output", s + "attn.proj", w, w)
        affine(p + "mlp/up", s + "mlp.linear_fc1", mlp, w)
        affine(p + "mlp/down", s + "mlp.linear_fc2", w, mlp)
    merged = w * merge * merge
    add("vision/merger/norm", visual + "merger.norm.weight", (w,), "fp32")
    add("vision/merger/norm_bias", visual + "merger.norm.bias", (w,), "fp32")
    affine("vision/merger/up", visual + "merger.linear_fc1", merged, merged)
    affine("vision/merger/down", visual + "merger.linear_fc2", h, merged)

    pointer = policy["pointer_head_hidden_size"]
    head_tokens = policy["status_token_count"] + policy["shared_action_token_count"]
    shared = policy["shared_action_token_count"] * h
    add("text/policy/head_tokens", "model.head_tokens.weight", (head_tokens, h), "fp32")
    for name, tensor, rows, columns in (
            ("state_projection", "model.state_proj", h, policy["action_dim"]),
            ("pointer_query", "model.pointer_head.query", pointer, shared),
            ("pointer_prompt_query", "model.pointer_head.prompt_query", pointer, h),
            ("gesture", "model.step_expert.projection", 7, shared),
            ("status", "model.task_status_head.projection", 3,
             policy["status_token_count"] * h)):
        affine("text/policy/" + name, tensor, rows, columns, "fp32")
    # The key reads a token's hidden state and, in its last two columns, the token's position.
    key = tensor_source(store, "model.pointer_head.key.weight", (pointer, h + 2))
    add("text/policy/pointer_key", columns_of(key, 0, h), (pointer, h), "fp32")
    add("text/policy/pointer_key_position", columns_of(key, h, h + 2), (pointer, 2), "fp32")
    add("text/policy/pointer_key_bias", "model.pointer_head.key.bias", (pointer,), "fp32")
    if moments is not None:
        int8_model(model, moments)
    return model


def _rows_scaled(source: LogicalSource, factor: torch.Tensor) -> LogicalSource:
    columns = source.shape[1] if len(source.shape) == 2 else 1
    return LogicalSource(
        source.shape, f"rows({source.label}) * factor",
        lambda begin, end: (source.values().float().reshape(-1, columns) *
                            factor[:, None]).reshape(-1)[begin:end])


def int8_matrix(weight: torch.Tensor, moments: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Codes and binary16 scales of [rows, columns] values, a scale per INT8_GROUP columns.

    `moments` is the mean outer product of the inputs. Each column's rounding error is taken off the
    later columns in the proportion that keeps the product closest over those inputs.
    """

    rows, columns = weight.shape
    if columns % INT8_GROUP:
        raise ValueError(f"INT8 matrices need a multiple of {INT8_GROUP} columns, not {columns}")
    left = weight.float().clone()
    moments = moments.double()
    moments = moments / moments.diagonal().mean()
    moments.diagonal().add_(GPTQ_DAMPING)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(moments))
    spread = torch.linalg.cholesky(inverse, upper=True).float()
    codes = torch.empty((rows, columns), dtype=torch.int8)
    scales = torch.empty((rows, columns // INT8_GROUP), dtype=torch.float16)
    for first in range(0, columns, INT8_GROUP):
        last = first + INT8_GROUP
        group = left[:, first:last].clone()
        peak = group.abs().amax(-1).double().numpy() / 127
        scale = peak.astype(np.float16)
        # Rounding a scale down would clip its largest value.
        scale = np.where(scale < peak, np.nextafter(scale, np.float16(np.inf)), scale)
        if not np.isfinite(scale).all():
            raise ValueError("an INT8 scale is outside the binary16 range")
        scales[:, first // INT8_GROUP] = torch.from_numpy(scale)
        step = torch.from_numpy(scale).float().clamp_min(2.0**-24)
        errors = torch.empty_like(group)
        for i in range(INT8_GROUP):
            code = torch.round(group[:, i] / step).clamp(-127, 127)
            codes[:, first + i] = code.to(torch.int8)
            errors[:, i] = (group[:, i] - code * step) / spread[first + i, first + i]
            group[:, i:] -= errors[:, i, None] * spread[first + i, first + i:last]
        left[:, last:] -= errors @ spread[first:last, last:]
    return codes, scales


def int8_model(model: Model, moments: SafetensorsSource) -> None:
    """Replaces the towers' matrices with INT8 ones, their columns balanced (the module's text)."""

    text, vision = model.config, model.components["vision"]["config"]
    parameters = model.parameters

    def outer(name: str, columns: int) -> torch.Tensor:
        return moments.read_flat(name, 0, columns * columns).float().reshape(columns, columns)

    def balance(name: str) -> torch.Tensor:
        """What each input of a matrix is divided by, and its column multiplied by."""
        weight = parameters[name].source.values().float().reshape(parameters[name].shape)
        columns = weight.shape[1]
        inputs = outer(name, columns).diagonal().sqrt().clamp_min(1e-9)
        ratio = (inputs / weight.square().mean(0).sqrt().clamp_min(1e-9)).sqrt()
        return ratio / ratio.log().mean().exp()

    def replace(name: str, source: LogicalSource) -> None:
        old = parameters.pop(name)
        model.add(Parameter(name, old.shape, source, direct_format=old.direct_format))

    def through_norm(name: str, *norms: str) -> None:
        columns[name] = balance(name)
        for norm in norms:
            replace(norm, _rows_scaled(parameters[norm].source, 1.0 / columns[name]))

    def through_rows(name: str, *before: str, rows: slice | torch.Tensor) -> None:
        columns[name] = balance(name)
        for matrix in before:
            factor = torch.ones(parameters[matrix].shape[0])
            factor[rows] = 1.0 / columns[name]
            replace(matrix, _rows_scaled(parameters[matrix].source, factor))

    def stored(name: str, taken: torch.Tensor | float = 1.0) -> None:
        """`taken` is what the matrix before has multiplied the inputs by."""
        columns[name] = balance(name)
        factor = 1.0 / (columns[name] * taken)
        model.add(Parameter(name + "/balance", (len(factor),), LogicalSource(
            (len(factor),), f"1 / balance({name})",
            lambda begin, end: factor[begin:end]), direct_format="fp32"))

    def attention_heads(p: str) -> torch.Tensor:
        """Factors of the keys, which the norms take, and of the values, which are returned."""
        heads, kv_heads, d = (text["num_attention_heads"], text["num_key_value_heads"],
                              text["head_dim"])
        square = {role: moments.read_flat(p + role, 0, d * count).float().reshape(count, d)
                  for role, count in (("query", 1), ("key", 1), ("value", kv_heads))}
        # Of the first `turned` dimensions, i and i + turned / 2 rotate together and share a factor.
        turned = int(d * text["partial_rotary_factor"])
        for role in ("query", "key"):
            pairs = square[role][0, :turned].reshape(2, -1)
            pairs.copy_(pairs.sum(0))
        keys = (square["query"][0] / square["key"][0]).pow(0.25)
        keys = keys / keys.log().mean().exp()
        for norm, factor in (("query_norm", 1.0 / keys), ("key_norm", keys)):
            replace(p + norm, _rows_scaled(parameters[p + norm].source, factor))
        output = parameters[p + "output"]
        weight = output.source.values().float().reshape(-1, kv_heads, heads // kv_heads, d)
        values = (weight.square().sum((0, 2)) / square["value"]).pow(0.25)
        values = values / values.log().mean(1, keepdim=True).exp()
        factor = torch.ones(parameters[p + "input"].shape[0])
        factor[-kv_heads * d:] = values.reshape(-1)
        replace(p + "input", _rows_scaled(parameters[p + "input"].source, factor))
        return values.repeat_interleave(heads // kv_heads, 0).reshape(-1)

    # Each matrix's factors come from the stored weights, so its own rows are divided last.
    columns: dict[str, torch.Tensor] = {}
    for i, kind in enumerate(text["layer_types"]):
        p = f"text/layers/{i}/"
        mixer = p + ("gdn/" if kind == "linear_attention" else "attention/")
        through_norm(mixer + "input", p + "input_norm")
        stored(mixer + "output", 1.0 if kind == "linear_attention" else attention_heads(mixer))
        through_norm(p + "mlp/gate_up", p + "mlp_norm")
        up = torch.arange(2 * text["intermediate_size"]).reshape(-1, 2, GATE_UP_ROWS)[:, 1]
        through_rows(p + "mlp/down", p + "mlp/gate_up", rows=up.reshape(-1))
    for i in range(vision["depth"]):
        p = f"vision/blocks/{i}/"
        through_norm(p + "attention/qkv", p + "norm1", p + "norm1_bias")
        through_rows(p + "attention/output", p + "attention/qkv", p + "attention/qkv_bias",
                     rows=slice(2 * vision["hidden_size"], None))
        through_norm(p + "mlp/up", p + "norm2", p + "norm2_bias")
        stored(p + "mlp/down")

    for name, factor in columns.items():
        old = parameters.pop(name)

        @lru_cache(maxsize=1)
        def quantized(name=name, source=old.source, shape=old.shape, factor=factor):
            return int8_matrix(source.values().float().reshape(shape) * factor,
                               outer(name, shape[1]) / (factor[:, None] * factor))

        rows, inputs = old.shape
        model.add(Parameter(name + "/codes", (rows, inputs // 2), LogicalSource(
            (rows, inputs // 2), f"int8({old.source.label})",
            lambda begin, end, q=quantized: q()[0].reshape(-1).view(torch.uint16)[begin:end]),
            direct_format="uint16"))
        model.add(Parameter(name + "/scales", (rows, inputs // INT8_GROUP), LogicalSource(
            (rows, inputs // INT8_GROUP), f"scales({old.source.label})",
            lambda begin, end, q=quantized: q()[1].reshape(-1)[begin:end]),
            direct_format="fp16"))


def _recipe(name: str, int8: bool):
    def check(model, recipe, sources):
        if model.config.get("architectures") != list(ARCHITECTURES):
            raise ValueError(f"{name} requires a Dexter-1 release folder")
        if int8 != ("moments" in sources):
            raise ValueError("dexter_int8 needs --source moments=FILE, and dexter_bf16 reads none")

    return check  # build_model names every parameter's format and source


RECIPES = {"dexter_bf16": _recipe("dexter_bf16", False), "dexter_int8": _recipe("dexter_int8", True)}
