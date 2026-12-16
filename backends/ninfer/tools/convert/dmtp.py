"""Standalone Qwen4-35B-A3B DMTP drafter. The target supplies MTP, embeddings and logits."""

from __future__ import annotations

from .model import Model, Parameter
from .sources.safetensors import SafetensorsSource, tensor_source


def is_dmtp(config: dict) -> bool:
    draft = config.get("dflash_config")
    return isinstance(draft, dict) and draft.get("mtp_prefix") is True


def _check(config: dict, expected: dict, label: str) -> None:
    for key, value in expected.items():
        if config.get(key) != value or type(config.get(key)) is not type(value):
            raise ValueError(f"DMTP: expected {label}.{key} = {value!r}")


def dmtp_config(raw: dict) -> dict:
    """Only this geometry has a native DMTP executor."""
    _check(raw, dict(
        architectures=["DFlash2DraftModel"], model_type="qwen3", hidden_size=2048,
        num_hidden_layers=5, num_target_layers=40, intermediate_size=512,
        num_attention_heads=16, num_key_value_heads=2, head_dim=256, vocab_size=248320,
        max_position_embeddings=262144, rope_theta=10000000.0, partial_rotary_factor=0.25,
        rms_norm_eps=1e-6, is_causal=False, hidden_act="silu", attention_bias=False,
        block_size=8, sliding_window=2049,
        layer_types=["sliding_attention"] * 4 + ["full_attention"],
    ), "config")
    if not is_dmtp(raw):
        raise ValueError("DMTP requires dflash_config.mtp_prefix")
    draft = raw["dflash_config"]
    _check(draft, dict(
        target_layer_ids=[0, 10, 20, 30, 39], feature_source="post_next_hc_mix",
        target_hidden_size=2048, fc_in_features=10240, is_causal=False,
        full_attention_layer_ids=[4], swa_window_size=2048, block_size=8,
        mask_token_id=248280, mask_mode="consecutive", scored_query_slots=[1, 2, 3, 4, 5, 6],
        selector_top_k=16, selector_rank=256, use_hc=True, hc_count=4, hc_lowrank=256,
        hc_method="gated_residual_simple", hc_prev_mix=False, use_attn_output_gate=True,
        hc_per_branch_norm=True, has_final_layernorm=False, clip_mlp_output=1000.0,
        conv_kernel_size=2, conv_group_size=16, conv_base_kernel_identity_folded=True,
        known_prefix_tokens=2, mtp_drop_anchor=False, mtp_t1_input_slot=1,
        mtp_t1_residual_type="frozen_t1_lowrank_rmsnorm", mtp_t1_residual_rank=256,
        mtp_t1_residual_eps=1e-6, mtp_t1_residual_norm_zero_centered_gamma=False,
        mtp_t1_fusion=False, mtp_t1_residual=True, has_draft_embedding=False,
        zero_centered_gamma=dict(block_norms=True, hidden_norm=True, pre_fc_norm=True, hc_norm=True),
    ), "dflash_config")
    return {"architectures": ["Qwen4DmtpDraftModel"], "target": "Qwen4-35B-A3B",
            "target_layer_ids": draft["target_layer_ids"], "max_position_embeddings": 262144,
            "mask_token_id": draft["mask_token_id"], "block_size": 8}


def build_model(store: SafetensorsSource) -> Model:
    model = Model({"dmtp": {"config": dmtp_config(store.config)}})

    def add(key, *shape, matrix=False):
        name = "dmtp/" + key.replace(".", "/")
        info = store.describe(key)
        if info.dtype != "BF16" or info.shape != shape:
            raise ValueError(f"DMTP: expected BF16 {key} {shape}, got {info.dtype} {info.shape}")
        dims = (8192,) if len(shape) == 3 else shape
        source = tensor_source(store, key, dims, source_shape=shape)
        model.add(Parameter(name, dims, source, inputs=(name + "/input",) if matrix else (),
                            residency="dmtp"))

    def linear(key, rows, columns):
        add(key + ".weight", rows, columns, matrix=True)

    def mixer(prefix, inject=True):
        add(prefix + "hc_norm.weight", 8192)
        linear(prefix + "input_mix_weight_down", 256, 8192)
        linear(prefix + "input_mix_weight_up", 8192, 256)
        if inject:
            linear(prefix + "block_inject_weight", 4, 8192)

    linear("fc", 2048, 10240)
    add("hidden_norm.weight", 2048)
    add("mtp_prefix_conditioner.norm.weight", 2048)
    linear("mtp_prefix_conditioner.down_proj", 256, 2048)
    linear("mtp_prefix_conditioner.proj", 2048, 256)
    linear("candidate_selector.hidden_projection", 256, 2048)
    for role in ("predecessor", "successor"):
        add("candidate_selector." + role + "_codebook", 248320, 256)
    mixer("hc_mixer.", inject=False)
    for i in range(5):
        p = f"layers.{i}."
        for branch in ("attn_hc.", "mlp_hc."):
            mixer(p + branch)
        for conv in ("attention_conv.", "mlp_conv."):
            add(p + conv + "base_kernel", 2, 2, 2048)
            linear(p + conv + "kernel_projection", 512, 2048)
        a = p + "self_attn."
        for head in ("q", "k"):
            add(a + head + "_norm.weight", 256)
        for role, rows in (("q", 4096), ("k", 512), ("v", 512), ("output_gate", 4096)):
            linear(a + role + "_proj", rows, 2048)
        linear(a + "o_proj", 2048, 4096)
        linear(p + "mlp.gate_proj", 512, 2048)
        linear(p + "mlp.up_proj", 512, 2048)
        linear(p + "mlp.down_proj", 2048, 512)
    return model
