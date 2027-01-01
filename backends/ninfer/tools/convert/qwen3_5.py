"""Qwen3.5 architecture adapter: mathematical config, source axes, and packing groups.

Dense/MoE text, Vision, MTP, DFlash, DFlash2 and a recurrent-depth loop adapter share this
explicit mapping.
Official checkpoint names and quantization assignments live in official_recipes.
"""

from __future__ import annotations

from dataclasses import replace
from math import isqrt
from pathlib import Path
from typing import Mapping

from .config_fields import _f32, _fixed, _positive, _rope_source, _yarn_window
from .loop_adapter import Adapter, Writer as LoopWriter, read_adapter
from .loop_adapter import write_entry as write_loop_entry, write_lora as write_loop_lora
from .loop_adapter import write_mixer as write_loop_mixer
from .model import Model, Parameter
from .resources import load_resources
from .sources.logical import LogicalSource, select_rows, transpose_source
from .sources.safetensors import SafetensorsSource, tensor_source
from .sources.compressed_tensors import matrix_source

_TEXT_ARCHITECTURES = {
    "Qwen3_5ForCausalLM": False,
    "Qwen3_5ForConditionalGeneration": False,
    "Qwen3_5MoeForCausalLM": True,
    "Qwen3_5MoeForConditionalGeneration": True,
}


def text_config(source: dict, *, mtp: bool) -> dict:
    architectures = source.get("architectures")
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or architectures[0] not in _TEXT_ARCHITECTURES
    ):
        raise ValueError(f"unsupported Qwen text architecture {architectures!r}")
    moe = _TEXT_ARCHITECTURES[architectures[0]]
    raw = source.get("text_config", source)
    _fixed(raw, "hidden_act", "silu", "text")
    _fixed(raw, "attention_bias", False, "text")
    _fixed(raw, "attn_output_gate", True, "text")
    result = {
        "architectures": ["Qwen3_5MoeForCausalLM" if moe else "Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_moe_text" if moe else "qwen3_5_text",
    }
    for key in (
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "max_position_embeddings",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    tied = raw.get("tie_word_embeddings", source.get("tie_word_embeddings", False))
    if type(tied) is not bool:
        raise ValueError("text.tie_word_embeddings must be boolean")
    result["tie_word_embeddings"] = tied
    result["rms_norm_eps"] = _f32(raw.get("rms_norm_eps", 1e-6), "text.rms_norm_eps")
    layers = raw.get("layer_types")
    if layers is None:
        interval = _positive(
            raw.get("full_attention_interval", 4), "full_attention_interval"
        )
        layers = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(result["num_hidden_layers"])
        ]
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(k not in ("full_attention", "linear_attention") for k in layers)
    ):
        raise ValueError("text.layer_types must describe every block")
    result["layer_types"] = list(layers)
    if "full_attention" in layers or mtp:
        for key in ("num_attention_heads", "num_key_value_heads", "head_dim"):
            result[key] = _positive(raw.get(key), "text." + key)
        if result["num_attention_heads"] % result["num_key_value_heads"]:
            raise ValueError("text attention heads must be divisible by KV heads")
        rope = _rope_source(raw, "text", yarn=True)
        _fixed(rope, "mrope_interleaved", True, "text.rope_parameters")
        factor = _f32(
            rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.25)),
            "partial_rotary_factor",
        )
        theta = _f32(
            rope.get("rope_theta", raw.get("rope_theta", 10_000_000)), "rope_theta"
        )
        sections = rope.get("mrope_section")
        if (
            not isinstance(sections, list)
            or len(sections) != 3
            or any(type(v) is not int or v < 0 for v in sections)
        ):
            raise ValueError("mrope_section must contain three nonnegative integers")
        rotary = int(result["head_dim"] * factor)
        if factor > 1 or rotary <= 0 or rotary % 2 or sum(sections) != rotary // 2:
            raise ValueError("MRoPE sections and rotary width disagree")
        axes = [
            (
                1
                if r % 3 == 1 and r < 3 * sections[1]
                else 2 if r % 3 == 2 and r < 3 * sections[2] else 0
            )
            for r in range(rotary // 2)
        ]
        if [axes.count(i) for i in range(3)] != sections:
            raise ValueError("MRoPE sections exceed the interleaved axis ranges")
        result["rope_parameters"] = {
            "rope_theta": theta,
            "partial_rotary_factor": factor,
            "mrope_section": list(sections),
        }
        result["max_position_embeddings"], yarn = _yarn_window(
            rope, result["max_position_embeddings"], "text.rope_parameters")
        if yarn is not None:
            result["rope_parameters"]["yarn_factor"] = yarn
    if "linear_attention" in layers:
        _fixed(raw, "mamba_ssm_dtype", "float32", "text")
        for key in (
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        ):
            result[key] = _positive(raw.get(key), "text." + key)
        if result["linear_num_value_heads"] % result["linear_num_key_heads"]:
            raise ValueError("linear value heads must be divisible by key heads")
    fields = (
        (
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        )
        if moe
        else ("intermediate_size",)
    )
    for key in fields:
        result[key] = _positive(raw.get(key), "text." + key)
    if moe and result["num_experts_per_tok"] > result["num_experts"]:
        raise ValueError("selected experts exceed expert count")
    if mtp:
        _fixed(raw, "mtp_num_hidden_layers", 1, "text")
        _fixed(raw, "mtp_use_dedicated_embeddings", False, "text")
    return result


def vision_config(source: dict, text: dict) -> dict:
    raw = source.get("vision_config")
    if not isinstance(raw, dict):
        raise ValueError("Vision requires vision_config")
    _fixed(raw, "in_channels", 3, "vision")
    _fixed(raw, "hidden_act", "gelu_pytorch_tanh", "vision")
    _fixed(raw, "deepstack_visual_indexes", [], "vision")
    _fixed(raw, "out_hidden_size", text["hidden_size"], "vision")
    result = {
        "model_type": (
            "qwen3_5_moe_vision" if "num_experts" in text else "qwen3_5_vision"
        )
    }
    for key in (
        "depth",
        "hidden_size",
        "intermediate_size",
        "num_heads",
        "patch_size",
        "temporal_patch_size",
        "spatial_merge_size",
        "num_position_embeddings",
    ):
        result[key] = _positive(raw.get(key), "vision." + key)
    h, heads = result["hidden_size"], result["num_heads"]
    positions = result["num_position_embeddings"]
    if h % heads or (h // heads) % 4 or isqrt(positions) ** 2 != positions:
        raise ValueError("Vision head or square position geometry is invalid")
    if "direct_format" in raw:
        if raw["direct_format"] not in ("bf16", "fp32"):
            raise ValueError("Vision direct_format must be bf16 or fp32")
        result["direct_format"] = raw["direct_format"]
    return result


# A recurrent-depth loop adapter (docs/looped-qwen.md) over Qwen3.5 Dense layers.
LOOP_ARCHITECTURE = "LoopedQwen3_5Adapter"

# The LoRA targets of `lora_targets: routing_and_out`: (logical role, source module).
_LOOP_GDN_TARGETS = (
    ("gdn/qkv", "linear_attn.in_proj_qkv"),
    ("gdn/a", "linear_attn.in_proj_a"),
    ("gdn/b", "linear_attn.in_proj_b"),
    ("gdn/output", "linear_attn.out_proj"),
)
_LOOP_ATTENTION_TARGETS = (
    ("attention/query", "self_attn.q_proj"),
    ("attention/key", "self_attn.k_proj"),
    ("attention/value", "self_attn.v_proj"),
    ("attention/output", "self_attn.o_proj"),
)
_LOOP_MLP_TARGETS = (("mlp/up", "mlp.up_proj"), ("mlp/down", "mlp.down_proj"))


def loop_config(adapter: Adapter, target: dict) -> dict:
    """The `loop` component's config for a loop adapter in any published layout
    (tools/convert/loop_adapter.py), in the forms the Qwen3.5 Dense loop runs: the 27B adapter's
    RMS-matched entry, a mixer on every core layer reading the previous pass's core exit, one LoRA
    rank in core and coda, no router."""
    if "num_experts" in target:
        raise ValueError("a loop adapter requires Qwen3.5 Dense mathematics")
    begin, end = adapter.core
    if adapter.coda_end > target["num_hidden_layers"]:
        raise ValueError("loop adapter core and coda layers lie outside the target")
    if adapter.width != target["hidden_size"]:
        raise ValueError("loop adapter width differs from the target's hidden size")
    if (adapter.entry_scale != "rms_match" or adapter.mixer_source != "core_exit"
            or adapter.mixer_layers != tuple(range(begin, end))
            or adapter.router_rank or adapter.coda_router_rank or adapter.delta_scale != "raw"):
        raise ValueError("Qwen3.5 runs a loop adapter with an RMS-matched entry and a mixer on "
                         "every core layer over the previous pass's core exit, without a router "
                         "or matched deltas")
    if adapter.coda_lora_layers and adapter.coda_lora_rank != adapter.lora_rank:
        raise ValueError("loop adapter coda LoRA rank differs from the core's")
    if adapter.trained_passes > adapter.max_passes:
        raise ValueError("loop adapter trained passes exceed max_passes")
    return {
        "architectures": [LOOP_ARCHITECTURE],
        "core_layers": [begin, end],
        "coda_lora_layers": adapter.coda_lora_layers,
        "lora_rank": adapter.lora_rank,
        "lora_alpha": adapter.lora_alpha,
        "mixer_rank": adapter.mixer_rank,
        "entry_rank": adapter.entry_rank,
        # Per-pass gate rows: pass p of T reads row min(p - 1, T_max - 2) of the pass table and
        # row min(T - 1 - p, T_max - 2) of the remaining table.
        "gate_slots": adapter.gate_slots,
        "trained_passes": adapter.trained_passes,
        "max_passes": adapter.max_passes,
        "passes": adapter.passes,
        "loop_cd": {"omega": adapter.cd_omega, "reference": adapter.cd_reference,
                    "rms_match": adapter.cd_rms_match},
    }


def draft_config(raw: dict, target: dict, backend: str) -> dict:
    architecture = "DFlash2DraftModel" if backend == "dflash2" else "DFlashDraftModel"
    _fixed(raw, "architectures", [architecture], backend)
    _fixed(raw, "model_type", "qwen3", backend)
    _fixed(raw, "hidden_act", "silu", backend)
    _fixed(raw, "attention_bias", False, backend)
    # DFlash drafts attend across the whole block. A DFlash2 drafter may declare causal attention
    # inside the block (RadixArk's Qwen4-35B-A3B drafter, served by SGLang as decoder attention).
    causal = raw.get("is_causal", False)
    if type(causal) is not bool or (causal and backend != "dflash2"):
        raise ValueError(f"{backend}.is_causal: expected a boolean, True only for DFlash2")
    for key, value in (
        ("hidden_size", target["hidden_size"]),
        ("vocab_size", target["vocab_size"]),
    ):
        _fixed(raw, key, value, backend)
    if raw.get("num_target_layers") is not None:
        _fixed(raw, "num_target_layers", target["num_hidden_layers"], backend)
    # SGLang's draft options this engine does not implement must keep their plain values.
    for key, value in (
        ("use_gemma_norm", False),
        ("attention_sink_bias", False),
        ("partial_rotary_factor", 1.0),
        ("rope_is_neox_style", True),
        ("is_neox_style", True),
    ):
        _fixed(raw, key, value, backend)
    result = {"architectures": [architecture], "model_type": "qwen3"}
    for key in (
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_hidden_layers",
        "max_position_embeddings",
    ):
        result[key] = _positive(raw.get(key), backend + "." + key)
    if (
        result["num_attention_heads"] % result["num_key_value_heads"]
        or result["head_dim"] % 2
    ):
        raise ValueError(f"{backend}: invalid attention geometry")
    result["rms_norm_eps"] = _f32(
        raw.get("rms_norm_eps", 1e-6), backend + ".rms_norm_eps"
    )
    rope = _rope_source(raw, backend)
    for key, value in (("use_fope", False), ("partial_rotary_factor", 1.0)):
        _fixed(rope, key, value, backend + ".rope_parameters")
    result["rope_parameters"] = {
        "rope_theta": _f32(
            rope.get("rope_theta", raw.get("rope_theta", 10_000_000)),
            backend + ".rope_theta",
        )
    }
    layers = raw.get("layer_types")
    if layers is None:
        enabled = raw.get("use_sliding_window", False)
        if type(enabled) is not bool:
            raise ValueError(f"{backend}.use_sliding_window must be boolean")
        # Qwen3Config applies sliding attention at and above this layer index.
        threshold = raw.get("max_window_layers", 28)
        if type(threshold) is not int or threshold < 0:
            raise ValueError(f"{backend}.max_window_layers must be nonnegative")
        layers = [
            "sliding_attention" if enabled and i >= threshold else "full_attention"
            for i in range(result["num_hidden_layers"])
        ]
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(k not in ("sliding_attention", "full_attention") for k in layers)
    ):
        raise ValueError(f"{backend}: invalid layer_types")
    result["layer_types"] = list(layers)
    if "sliding_attention" in layers:
        result["sliding_window"] = _positive(
            raw.get("sliding_window"), backend + ".sliding_window"
        )
    draft = raw.get("dflash_config", {})
    taps = draft.get("target_layer_ids")
    if (
        not isinstance(taps, list)
        or not taps
        or any(
            type(i) is not int or not 0 <= i < target["num_hidden_layers"] for i in taps
        )
        or len(set(taps)) != len(taps)
    ):
        raise ValueError(f"{backend}: invalid target_layer_ids")
    mask = draft.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < target["vocab_size"]:
        raise ValueError(f"{backend}: mask token outside target embedding")
    output = {"target_layer_ids": list(taps), "mask_token_id": mask}
    if raw.get("num_target_layers") is None and draft.get("num_target_layers") is not None:
        _fixed(draft, "num_target_layers", target["num_hidden_layers"], backend)
    for key, value in (("attention_sink_bias", False), ("attention_mode", "gqa")):
        _fixed(draft, key, value, backend)
    for key in ("attention_value_scale", "projector_type"):
        if draft.get(key) is not None:
            raise ValueError(f"{backend}.{key} must be unset")
    if causal:
        output["causal"] = True
    # What a tapped layer gives a DFlash2 drafter: the residual after it (the default; of a
    # hyper-connection target the mean of its streams), or the next layer's attention read of its
    # streams, which SGLang's Qwen4-35B-A3B drafter (RadixArk) was trained on.
    feature = draft.get("target_feature")
    if feature is not None:
        if backend != "dflash2" or feature not in ("stream_mean", "attention_read"):
            raise ValueError(
                f"{backend}.target_feature: expected stream_mean or attention_read (DFlash2)"
            )
        if feature == "attention_read" and target.get("hc_count", 1) < 2:
            raise ValueError(
                f"{backend}.target_feature attention_read needs a hyper-connection target"
            )
        output["target_feature"] = feature
    if backend == "dflash2":
        for key in (
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        ):
            output[key] = _positive(draft.get(key), backend + "." + key)
        if target["hidden_size"] % output["conv_group_size"]:
            raise ValueError(
                "DFlash2 hidden width must be divisible by conv_group_size"
            )
        for scope in (raw, draft):
            for key, expected in (
                ("sample_from_anchor", False),
                ("input_embedding_scale", 1.0),
                ("output_multiplier", 1.0),
            ):
                _fixed(scope, key, expected, backend)
            if scope.get("final_logit_softcapping") not in (None, 0, 0.0):
                raise ValueError("DFlash2 final_logit_softcapping must be disabled")
    result["dflash_config"] = output
    return result


def _has_model_config(source: SafetensorsSource) -> bool:
    return bool(
        source.config.keys()
        - {
            "quantization_config",
            "_name_or_path",
            "transformers_version",
            "torch_dtype",
            "dtype",
        }
    )


def _check_source_fields(name, actual, expected, fields):
    for field in sorted(fields):
        if actual.get(field) != expected.get(field):
            raise ValueError(
                f"{name}: additional source {field} differs; provide an explicit logical source"
            )


class _Builder:
    def __init__(self, model: Model):
        self.model = model

    def validate_source(self, selected, original, name):
        if selected is original or not _has_model_config(selected):
            return
        component = name.split("/", 1)[0]
        if component == "loop":
            return
        target = self.model.config
        if component in ("text", "mtp"):
            expected = target
            if target.get("model_type") == "qwen4_exp_text":
                from .qwen4_exp import mtp_config as flash_mtp_config, text_config as flash_text_config

                actual = flash_text_config(selected.config)
                if component == "mtp":
                    actual = actual | flash_mtp_config(selected.config)
                    expected = target | self.model.components["mtp"]["config"]
            else:
                actual = text_config(selected.config, mtp=component == "mtp")
            fields = {"hidden_size"}
            if name.endswith(("token_embedding", "output_head")):
                fields.add("vocab_size")
            if name == "text/output_head":
                fields.add("tie_word_embeddings")
            if "/attention/" in name:
                fields.update(
                    ("num_attention_heads", "num_key_value_heads", "head_dim")
                )
            if "/gdn/" in name:
                fields.update(
                    (
                        "linear_num_key_heads",
                        "linear_key_head_dim",
                        "linear_num_value_heads",
                        "linear_value_head_dim",
                    )
                )
                if name.endswith("/convolution"):
                    fields.add("linear_conv_kernel_dim")
            if "/mlp/" in name:
                fields.add("intermediate_size")
            if "/moe/experts/" in name:
                fields.update(("num_experts", "moe_intermediate_size"))
            if "/moe/shared/" in name:
                fields.add("shared_expert_intermediate_size")
            if name.endswith("/moe/router"):
                fields.add("num_experts")
        elif component == "vision":
            actual = vision_config(selected.config, target)
            expected = self.model.components[component]["config"]
            fields = {"hidden_size"}
            if "/attention/" in name:
                fields.add("num_heads")
            if "/mlp/" in name:
                fields.add("intermediate_size")
            if name == "vision/patch_embedding":
                fields.update(("patch_size", "temporal_patch_size"))
            if name.startswith("vision/merger/fc"):
                fields.add("spatial_merge_size")
            if "position_embedding" in name:
                fields.add("num_position_embeddings")
        else:
            actual = draft_config(selected.config, target, component)
            expected = self.model.components[component]["config"]
            fields = set()
            if "/attention/" in name:
                fields.update(
                    ("num_attention_heads", "num_key_value_heads", "head_dim")
                )
            if "/mlp/" in name:
                fields.add("intermediate_size")
            draft_fields = set()
            if name.endswith("/feature_projection"):
                draft_fields.add("target_layer_ids")
            if "conv/" in name:
                draft_fields.add("conv_kernel_size")
                if name.endswith("/kernel_projection"):
                    draft_fields.add("conv_group_size")
            if "/candidate_selector/" in name:
                draft_fields.add("selector_rank")
            _check_source_fields(
                name, actual["dflash_config"], expected["dflash_config"], draft_fields
            )
        if "/layers/" in name:
            index = int(name.split("/layers/", 1)[1].split("/", 1)[0])
            if component == "vision":
                compatible = index < actual["depth"]
            elif component == "mtp":
                compatible = index == 0
            else:
                source_index = (self.model.source_layers[index]
                                if self.model.source_layers is not None else index)
                compatible = source_index < len(actual["layer_types"]) and (
                    actual["layer_types"][source_index] == expected["layer_types"][index]
                )
            if not compatible:
                raise ValueError(
                    f"{name}: additional source layer topology differs; provide an explicit logical source"
                )
        _check_source_fields(name, actual, expected, fields)

    def add(
        self,
        name,
        store,
        source_name,
        shape,
        *,
        inputs=(),
        direct="bf16",
        source_shape=None,
        offset=0,
        rows=None,
        transpose=None,
        split_source_name=None,
    ):
        shape = tuple(shape)
        original = shape if source_shape is None else tuple(source_shape)

        def factory(selected, format=None):
            self.validate_source(selected, store, name)
            def remap(source_key):
                if name.startswith("text/") and _has_model_config(selected):
                    if "text_config" not in selected.config:
                        return source_key.replace("model.language_model.", "model.", 1)
                    if "text_config" not in store.config and source_key.startswith("model."):
                        return source_key.replace("model.", "model.language_model.", 1)
                return source_key

            selected_name = remap(source_name)
            selected_shape, selected_offset = original, offset
            # Check the selected checkpoint, including recipe source overrides.
            if split_source_name is not None and selected.has(remap(split_source_name)):
                selected_name = remap(split_source_name)
                selected_shape, selected_offset = shape, 0
            if transpose is not None:
                if format is not None:
                    raise ValueError(f"{name}: transpose source requires value access")
                ref = tensor_source(selected, selected_name, original)
                return transpose_source(ref, transpose, shape)
            if len(selected_shape) == 2 and selected_offset == 0:
                ref = matrix_source(selected, selected_name, selected_shape, format)
                return select_rows(ref, rows) if rows is not None else ref
            if format is not None:
                raise ValueError(f"{name}: provide an explicit encoded source mapping")
            return tensor_source(
                selected, selected_name, shape, offset=selected_offset, source_shape=selected_shape
            )

        self.model.add(
            Parameter(
                name,
                shape,
                factory(store),
                factory,
                tuple(inputs),
                direct,
                residency=name.split("/", 1)[0],
            )
        )

    def group(self, *names):
        self.model.packing_groups.append(tuple(names))

    def attention(self, prefix, source_prefix, store, config):
        h, d = config["hidden_size"], config["head_dim"]
        q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
        for role, gate in (("query", False), ("gate", True)):
            ranges = tuple(
                (head * 2 * d + int(gate) * d, head * 2 * d + (int(gate) + 1) * d)
                for head in range(config["num_attention_heads"])
            )
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn.q_proj.weight",
                (q, h),
                source_shape=(2 * q, h),
                rows=ranges,
                inputs=(prefix + "mixer_input",),
            )
        for role, source in (("key", "k_proj"), ("value", "v_proj")):
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn." + source + ".weight",
                (k, h),
                inputs=(prefix + "mixer_input",),
            )
        for role, source in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn." + source + ".weight",
                (d,),
            )
        self.add(
            prefix + "attention/output",
            store,
            source_prefix + "self_attn.o_proj.weight",
            (h, q),
            inputs=(prefix + "attention/gated_output",),
        )
        roles = [
            prefix + "attention/" + role for role in ("query", "key", "gate", "value")
        ]
        self.group(*roles)
        self.group(*roles[:2])
        self.group(*roles[2:])

    def gdn(self, prefix, source_prefix, store, config):
        h = config["hidden_size"]
        kg = config["linear_num_key_heads"] * config["linear_key_head_dim"]
        vg = config["linear_num_value_heads"] * config["linear_value_head_dim"]
        nv, dv, taps = (
            config["linear_num_value_heads"],
            config["linear_value_head_dim"],
            config["linear_conv_kernel_dim"],
        )
        channels = 2 * kg + vg
        source_prefix += "linear_attn."
        for role, field in (("a_log", "A_log"), ("dt_bias", "dt_bias")):
            self.add(
                prefix + "gdn/" + role,
                store,
                source_prefix + field,
                (nv,),
                direct="fp32",
            )
        self.add(
            prefix + "gdn/convolution",
            store,
            source_prefix + "conv1d.weight",
            (taps, channels),
            source_shape=(channels, 1, taps),
            transpose=(2, 0, 1),
        )
        for role, field in (
            ("a_projection", "in_proj_a"),
            ("b_projection", "in_proj_b"),
        ):
            self.add(
                prefix + "gdn/" + role,
                store,
                source_prefix + field + ".weight",
                (nv, h),
                inputs=(prefix + "mixer_input",),
            )
        for role, start, count in (
            ("query", 0, kg),
            ("key", kg, kg),
            ("value", 2 * kg, vg),
        ):
            self.add(
                prefix + "gdn/" + role,
                store,
                source_prefix + "in_proj_qkv.weight",
                (count, h),
                source_shape=(channels, h),
                rows=((start, start + count),),
                inputs=(prefix + "mixer_input",),
            )
        self.add(
            prefix + "gdn/z",
            store,
            source_prefix + "in_proj_z.weight",
            (vg, h),
            inputs=(prefix + "mixer_input",),
        )
        self.add(prefix + "gdn/norm", store, source_prefix + "norm.weight", (dv,))
        self.add(
            prefix + "gdn/output",
            store,
            source_prefix + "out_proj.weight",
            (h, vg),
            inputs=(prefix + "gdn/gated_output",),
        )
        roles = [prefix + "gdn/" + role for role in ("query", "key", "value", "z")]
        self.group(*roles)
        self.group(*roles[:2])
        self.group(*roles[2:])
        self.group(prefix + "gdn/a_projection", prefix + "gdn/b_projection")

    def dense(self, prefix, source_prefix, store, h, intermediate, *, draft=False):
        stem_input = prefix + ("mlp_input" if draft else "ffn_input")
        for role in ("gate", "up"):
            self.add(
                prefix + "mlp/" + role,
                store,
                source_prefix + "mlp." + role + "_proj.weight",
                (intermediate, h),
                inputs=(stem_input,),
            )
        self.add(
            prefix + "mlp/down",
            store,
            source_prefix + "mlp.down_proj.weight",
            (h, intermediate),
            inputs=(prefix + ("mlp_product" if draft else "mlp/product"),),
        )
        self.group(prefix + "mlp/gate", prefix + "mlp/up")

    def moe(self, prefix, source_prefix, store, config, *, routed=True):
        """The router, the shared expert and, with `routed`, the routed experts of one MoE."""
        h, e = config["hidden_size"], config["num_experts"]
        ir, shared = (
            config["moe_intermediate_size"],
            config["shared_expert_intermediate_size"],
        )
        sp, p = source_prefix + "mlp.", prefix + "moe/"
        self.add(
            p + "router",
            store,
            sp + "gate.weight",
            (e, h),
            inputs=(prefix + "ffn_input",),
        )
        self.add(
            p + "shared_score",
            store,
            sp + "shared_expert_gate.weight",
            (1, h),
            inputs=(prefix + "ffn_input",),
        )
        self.group(p + "router", p + "shared_score")
        gate_up, downs = [], []
        for expert in range(e if routed else 0):
            ep = p + f"experts/{expert}/"
            for role, half in (("gate", 0), ("up", 1)):
                self.add(
                    ep + role,
                    store,
                    sp + "experts.gate_up_proj",
                    (ir, h),
                    source_shape=(e, 2 * ir, h),
                    offset=(expert * 2 + half) * ir * h,
                    split_source_name=sp + f"experts.{expert}.{role}_proj.weight",
                    inputs=(prefix + "ffn_input",),
                )
                gate_up.append(ep + role)
            self.add(
                ep + "down",
                store,
                sp + "experts.down_proj",
                (h, ir),
                source_shape=(e, h, ir),
                offset=expert * h * ir,
                split_source_name=sp + f"experts.{expert}.down_proj.weight",
                inputs=(ep + "product",),
            )
            downs.append(ep + "down")
        if routed:
            self.group(*gate_up)
            self.group(*downs)
        for role in ("gate", "up"):
            self.add(
                p + "shared/" + role,
                store,
                sp + "shared_expert." + role + "_proj.weight",
                (shared, h),
                inputs=(prefix + "ffn_input",),
            )
        self.add(
            p + "shared/down",
            store,
            sp + "shared_expert.down_proj.weight",
            (h, shared),
            inputs=(p + "shared/product",),
        )
        self.group(p + "shared/gate", p + "shared/up")

    def block(self, prefix, source_prefix, store, config, mixer):
        h = config["hidden_size"]
        self.add(
            prefix + "input_norm", store, source_prefix + "input_layernorm.weight", (h,)
        )
        if mixer == "full_attention":
            self.attention(prefix, source_prefix, store, config)
        else:
            self.gdn(prefix, source_prefix, store, config)
        self.add(
            prefix + "post_attention_norm",
            store,
            source_prefix + "post_attention_layernorm.weight",
            (h,),
        )
        if "num_experts" in config:
            self.moe(prefix, source_prefix, store, config)
        else:
            self.dense(prefix, source_prefix, store, h, config["intermediate_size"])

    def mtp(self, head, config, *, companion):
        """The MTP head from `head`: the base checkpoint's, or a separately published one
        (`companion`), whose norms may be stored as gains."""
        h = config["hidden_size"]
        self.add("mtp/input_projection", head, "mtp.fc.weight", (h, 2 * h),
                 inputs=("mtp/stem_input",))
        for role, field in (
            ("embedding_norm", "pre_fc_norm_embedding"),
            ("hidden_norm", "pre_fc_norm_hidden"),
            ("final_norm", "norm"),
        ):
            self.add("mtp/" + role, head, "mtp." + field + ".weight", (h,))
        self.block("mtp/layers/0/", "mtp.layers.0.", head, config, "full_attention")
        if companion:
            _offset_gain_norms(self.model, head, "mtp/")

    def loop(self, adapter, config, target):
        """A loop adapter's parameters, FP32 as stored: the workspace entry, each core layer's
        cross-pass mixer and per-pass LoRA, and the coda layers' LoRA. Every adapter tensor maps to
        exactly one parameter."""
        h = target["hidden_size"]
        begin, end = config["core_layers"]
        d, heads = target["head_dim"], target["num_attention_heads"]
        q, kv = heads * d, target["num_key_value_heads"] * d
        kg = target["linear_num_key_heads"] * target["linear_key_head_dim"]
        vg = target["linear_num_value_heads"] * target["linear_value_head_dim"]
        nv, inter = target["linear_num_value_heads"], target["intermediate_size"]
        widths = {
            "gdn/qkv": (h, 2 * kg + vg),
            "gdn/a": (h, nv),
            "gdn/b": (h, nv),
            "gdn/output": (vg, h),
            "attention/query": (h, 2 * q),
            "attention/key": (h, kv),
            "attention/value": (h, kv),
            "attention/output": (q, h),
            "mlp/up": (h, inter),
            "mlp/down": (inter, h),
        }
        writer = LoopWriter(self, adapter)
        write_loop_entry(writer, h)
        for layer in range(begin, end + config["coda_lora_layers"]):
            if layer < end:
                write_loop_mixer(writer, layer, h)
            kind = target["layer_types"][layer]
            targets = (
                _LOOP_GDN_TARGETS if kind == "linear_attention" else _LOOP_ATTENTION_TARGETS
            ) + _LOOP_MLP_TARGETS
            for role, module in targets:
                inputs, outputs = widths[role]
                # The query and gate rows of each head, as text/layers/*/attention splits them.
                write_loop_lora(writer, layer, module, role, inputs, outputs,
                                query=(heads, d) if role == "attention/query" else None)
        writer.finish()

    def vision(self, store, config, output_width):
        h, intermediate = config["hidden_size"], config["intermediate_size"]
        ps, pt = config["patch_size"], config["temporal_patch_size"]
        self.add(
            "vision/patch_embedding",
            store,
            "model.visual.patch_embed.proj.weight",
            (h, 3 * pt * ps * ps),
            source_shape=(h, 3, pt, ps, ps),
            inputs=("vision/patch_input",),
        )
        self.add(
            "vision/patch_embedding_bias",
            store,
            "model.visual.patch_embed.proj.bias",
            (h,),
        )
        self.add(
            "vision/position_embedding",
            store,
            "model.visual.pos_embed.weight",
            (config["num_position_embeddings"], h),
        )
        for i in range(config["depth"]):
            p, sp = f"vision/layers/{i}/", f"model.visual.blocks.{i}."
            for role in ("norm1", "norm2"):
                for kind in ("weight", "bias"):
                    self.add(p + role + "_" + kind, store, sp + role + "." + kind, (h,))
            for number, role in enumerate(("query", "key", "value")):
                self.add(
                    p + "attention/" + role,
                    store,
                    sp + "attn.qkv.weight",
                    (h, h),
                    source_shape=(3 * h, h),
                    rows=((number * h, (number + 1) * h),),
                    inputs=(p + "attention_input",),
                )
                self.add(
                    p + "attention/" + role + "_bias",
                    store,
                    sp + "attn.qkv.bias",
                    (h,),
                    source_shape=(3 * h,),
                    offset=number * h,
                )
            self.group(*(p + "attention/" + r for r in ("query", "key", "value")))
            self.group(
                *(p + "attention/" + r + "_bias" for r in ("query", "key", "value"))
            )
            for role, field, dims, inputs in (
                (
                    "attention/output",
                    "attn.proj.weight",
                    (h, h),
                    (p + "attention_output",),
                ),
                ("attention/output_bias", "attn.proj.bias", (h,), ()),
                (
                    "mlp/fc1",
                    "mlp.linear_fc1.weight",
                    (intermediate, h),
                    (p + "mlp_input",),
                ),
                ("mlp/fc1_bias", "mlp.linear_fc1.bias", (intermediate,), ()),
                (
                    "mlp/fc2",
                    "mlp.linear_fc2.weight",
                    (h, intermediate),
                    (p + "mlp_activation",),
                ),
                ("mlp/fc2_bias", "mlp.linear_fc2.bias", (h,), ()),
            ):
                self.add(p + role, store, sp + field, dims, inputs=inputs)
        merger = config["spatial_merge_size"] ** 2 * h
        for role, field, dims, inputs in (
            ("norm_weight", "norm.weight", (h,), ()),
            ("norm_bias", "norm.bias", (h,), ()),
            ("fc1", "linear_fc1.weight", (merger, merger), ("vision/merger/input",)),
            ("fc1_bias", "linear_fc1.bias", (merger,), ()),
            (
                "fc2",
                "linear_fc2.weight",
                (output_width, merger),
                ("vision/merger/activation",),
            ),
            ("fc2_bias", "linear_fc2.bias", (output_width,), ()),
        ):
            self.add(
                "vision/merger/" + role,
                store,
                "model.visual.merger." + field,
                dims,
                inputs=inputs,
            )

    def draft(self, store, config, target, backend):
        h, d = target["hidden_size"], config["head_dim"]
        q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
        draft = config["dflash_config"]
        self.add(
            backend + "/feature_projection",
            store,
            "fc.weight",
            (h, len(draft["target_layer_ids"]) * h),
            inputs=(backend + "/target_features",),
        )
        self.add(backend + "/context_norm", store, "hidden_norm.weight", (h,))
        self.add(backend + "/final_norm", store, "norm.weight", (h,))
        for i in range(config["num_hidden_layers"]):
            p, sp = f"{backend}/layers/{i}/", f"layers.{i}."
            self.add(p + "input_norm", store, sp + "input_layernorm.weight", (h,))
            self.add(
                p + "post_attention_norm",
                store,
                sp + "post_attention_layernorm.weight",
                (h,),
            )
            for role, field, rows in (
                ("query", "q_proj", q),
                ("key", "k_proj", k),
                ("value", "v_proj", k),
            ):
                self.add(
                    p + "attention/" + role,
                    store,
                    sp + "self_attn." + field + ".weight",
                    (rows, h),
                    inputs=(p + "query_projection_input",),
                )
                if role in ("key", "value"):
                    self.add(
                        p + "attention/context_" + role,
                        store,
                        sp + "self_attn." + field + ".weight",
                        (rows, h),
                        inputs=(backend + "/context_input",),
                    )
            self.group(*(p + "attention/" + r for r in ("query", "key", "value")))
            for role, field in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
                self.add(
                    p + "attention/" + role,
                    store,
                    sp + "self_attn." + field + ".weight",
                    (d,),
                )
            self.add(
                p + "attention/output",
                store,
                sp + "self_attn.o_proj.weight",
                (h, q),
                inputs=(p + "attention_output",),
            )
            self.dense(p, sp, store, h, config["intermediate_size"], draft=True)
            if backend == "dflash2":
                taps, groups = draft["conv_kernel_size"], h // draft["conv_group_size"]
                for branch in ("attention_conv", "mlp_conv"):
                    self.add(
                        p + branch + "/base_kernel",
                        store,
                        sp + branch + ".base_kernel",
                        (2, taps, h),
                    )
                    self.add(
                        p + branch + "/kernel_projection",
                        store,
                        sp + branch + ".kernel_projection.weight",
                        (2 * taps * groups, h),
                        inputs=(p + branch + "_input",),
                    )
        if backend == "dflash2":
            rank = draft["selector_rank"]
            self.add(
                backend + "/candidate_selector/hidden_projection",
                store,
                "candidate_selector.hidden_projection.weight",
                (rank, h),
                inputs=(backend + "/final_hidden",),
            )
            for role in ("predecessor_codebook", "successor_codebook"):
                self.add(
                    backend + "/candidate_selector/" + role,
                    store,
                    "candidate_selector." + role,
                    (target["vocab_size"], rank),
                )


def _offset_source(source: LogicalSource) -> LogicalSource:
    return LogicalSource(
        source.shape, source.label, lambda begin, end: source.read_values(begin, end) - 1.0
    )


def _offset_gain_norms(model: Model, store, prefix: str) -> None:
    """A separately published head may store its RMSNorm weights as gains (1 + w) instead of
    Qwen3.5's offsets w (the looped release's calibrated MTP head does). Like the release's own
    loader, a head whose input, query and final norms are each under 5% negative is read as gains
    and stored as offsets."""
    norms = [
        name
        for name in model.parameters
        if name.startswith(prefix) and name.endswith("_norm") and not model.parameters[name].inputs
    ]
    probes = {
        "layers/0/input_norm": "mtp.layers.0.input_layernorm.weight",
        "layers/0/attention/query_norm": "mtp.layers.0.self_attn.q_norm.weight",
        "final_norm": "mtp.norm.weight",
    }
    if not all(store.has(source) for source in probes.values()):
        return
    negative = max(
        float((model.parameters[prefix + name].source.values() < 0).double().mean())
        for name in probes
    )
    if negative > 0.05:
        return
    for name in norms:
        parameter = model.parameters[name]
        factory   = parameter.source_factory
        model.parameters[name] = replace(
            parameter,
            source=_offset_source(parameter.source),
            source_factory=None
            if factory is None
            else lambda selected, format=None, factory=factory: _offset_source(
                factory(selected, format)
            ),
        )


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
    loop_metadata: dict | None = None,
    mtp_hidden: str = "final_norm",
) -> Model:
    """`loop_metadata` is the loop adapter's metadata (component `loop`, from companions["loop"]);
    `mtp_hidden` is the hidden state the MTP head reads: the final-normed state the base release's
    head reads, or `pre_norm`, the last layer's residual (a head calibrated on it).

    Components without `text` (`loop`, optionally with `mtp`) form a loop adapter overlay: the
    engine attaches it to an artifact of the base model (--loop-adapter), whose `text` the
    components target and whose components of the same names they replace."""
    selected = set(components)
    overlay = "text" not in selected
    if overlay:
        if "loop" not in selected or selected - {"loop", "mtp"}:
            raise ValueError("a loop adapter overlay selects loop, optionally with mtp")
    elif selected - {"text", "vision", "mtp", "dflash", "dflash2", "loop"}:
        raise ValueError("select text and supported optional components")
    if mtp_hidden not in ("final_norm", "pre_norm") or (
        mtp_hidden != "final_norm" and "mtp" not in selected
    ):
        raise ValueError("mtp_hidden is final_norm or pre_norm, and pre_norm requires mtp")
    companions = {} if companions is None else companions
    config = text_config(base.config, mtp="mtp" in selected)
    records = {} if overlay else {"text": {"config": config}}
    adapter = None
    if "loop" in selected:
        if "loop" not in companions or loop_metadata is None:
            raise ValueError("selected loop requires its adapter source and metadata")
        adapter = read_adapter(loop_metadata, companions["loop"])
        records["loop"] = {"config": loop_config(adapter, config), "target": "text"}
    if "vision" in selected:
        records["vision"] = {
            "config": vision_config(base.config, config),
            "target": "text",
        }
    if "mtp" in selected:
        architecture = "Qwen3_5MoeMTP" if "num_experts" in config else "Qwen3_5MTP"
        records["mtp"] = {"config": {"architectures": [architecture]}, "target": "text"}
        if mtp_hidden == "pre_norm":
            records["mtp"]["config"]["hidden_input"] = "pre_norm"
    for backend in ("dflash", "dflash2"):
        if backend in selected:
            if backend not in companions:
                raise ValueError(f"selected {backend} requires its source")
            records[backend] = {
                "config": draft_config(companions[backend].config, config, backend),
                "target": "text",
            }
    h, r = config["hidden_size"], config["vocab_size"]
    if overlay:
        if resource_overrides:
            raise ValueError("a loop adapter overlay has no frontend resources")
        model = Model(records, overlay_target=config)
        builder = _Builder(model)
        if "mtp" in selected:
            builder.mtp(companions.get("mtp", base), config, companion="mtp" in companions)
        builder.loop(adapter, records["loop"]["config"], config)
        return model
    refs, resources, count, special = load_resources(
        base.root,
        vocab_size=config["vocab_size"],
        vision_config=records["vision"]["config"] if "vision" in selected else None,
        overrides=resource_overrides,
    )
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    model = Model(
        records, resources=resources, token_count=count, special_token_ids=special
    )
    builder = _Builder(model)
    text_prefix = "model.language_model." if "text_config" in base.config else "model."
    builder.add(
        "text/token_embedding", base, text_prefix + "embed_tokens.weight", (r, h)
    )
    head_source = (
        text_prefix + "embed_tokens.weight"
        if config["tie_word_embeddings"]
        else "lm_head.weight"
    )
    head_inputs = ("text/final_hidden",) + tuple(
        c + "/final_hidden" for c in ("mtp", "dflash", "dflash2") if c in selected
    )
    builder.add("text/output_head", base, head_source, (r, h), inputs=head_inputs)
    builder.add("text/final_norm", base, text_prefix + "norm.weight", (h,))
    for i, kind in enumerate(config["layer_types"]):
        builder.block(
            f"text/layers/{i}/", text_prefix + f"layers.{i}.", base, config, kind
        )
    if "mtp" in selected:
        builder.mtp(companions.get("mtp", base), config, companion="mtp" in companions)
    if "vision" in selected:
        builder.vision(base, records["vision"]["config"], h)
    if "loop" in selected:
        builder.loop(adapter, records["loop"]["config"], config)
    for backend in ("dflash", "dflash2"):
        if backend in selected:
            if (
                backend == "dflash2"
                and records[backend]["config"]["dflash_config"]["selector_top_k"]
                > count
            ):
                raise ValueError("DFlash2 selector_top_k exceeds public token domain")
            builder.draft(
                companions[backend], records[backend]["config"], config, backend
            )
    return model
