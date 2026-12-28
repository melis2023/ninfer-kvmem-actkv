"""An EAGLE-3 drafter's component (``eagle3``) of a text model, from Fermion Research's draft head of
Neutrino-2 (``FermionDraftSource``).

The head reads four taps of the target (the hidden state after visits 17, 29 and 41 and the final
hidden after the final norm) and drafts a token a pass. Its component holds:

* ``tap_norms`` ``[taps, hidden]``, ``fusion`` ``[layers + 1, taps, hidden]`` and ``context_norms``
  ``[layers + 1, hidden]``: a context column is the taps' sum by the fusion's row, RMS-normalized, a row
  per layer and the last for the anchor's input;
* ``target_gate``, ``draft_gate``, ``draft_norm`` and ``step_bias`` ``[hidden]``: what a pass adds to its
  token's embedding, the anchor's from the last context column and a later one from the pass before it;
* per layer the norms, the projections of the tokens and of the context, and the SwiGLU, and
  ``final_norm``. The token table, its norm and the head are the target's.

The matrices keep their stored codes and scales (``nf4_g128_fp16``); the norms that the engine's shared
Ops read stay BF16, and the other tensors become FP32, which holds their BF16 words exactly. The head's
confidence network (``conf_head``) is left out: a draft's own probability takes its place.
"""

from __future__ import annotations

import torch

from .methods import cast_direct, import_encoded
from .model import Parameter
from .sources.fermion import FermionDraftSource
from .sources.logical import array_source

COMPONENT = "eagle3"
FIXED = {"arch": "eagle3_v2_nf4_g128_v2", "tap_capture_mode": "core_exit_post_l17_plus_final_norm",
         "tap_fusion_mode": "per_channel", "rot_mode": "none", "weight_scheme": "nf4_g128"}


def drafter_config(draft: FermionDraftSource, target: dict, *, architecture: str, model_type: str,
                   tap_positions: int) -> dict:
    """The component's config for a target of ``target``'s hidden size and vocabulary, whose taps are
    numbered below ``tap_positions``."""

    source = draft.config
    for name, expected in FIXED.items():
        if source.get(name) != expected:
            raise ValueError(f"{draft.path}: {name} is {source.get(name)!r}, not {expected!r}")
    for name in ("hidden_size", "vocab_size"):
        if source.get(name) != target[name]:
            raise ValueError(f"{draft.path}: {name} is {source.get(name)!r}, the model's is "
                             f"{target[name]}")
    out = {"architectures": [architecture], "model_type": model_type}
    for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                 "num_key_value_heads", "head_dim", "vocab_size", "rms_norm_eps", "rope_theta",
                 "final_logit_softcapping", "target_layer_ids", "layer_windows"):
        if name not in source:
            raise ValueError(f"{draft.path}: the config has no {name}")
        out[name] = source[name]
    taps = out["target_layer_ids"]
    if not taps or taps != sorted(set(taps)) or taps[-1] != tap_positions - 1:
        raise ValueError(f"{draft.path}: target_layer_ids {taps} must ascend to the final hidden "
                         f"state, {tap_positions - 1}")
    if len(out["layer_windows"]) != out["num_hidden_layers"]:
        raise ValueError(f"{draft.path}: layer_windows must name a window a layer")
    return out | {"num_target_layers": tap_positions}


def add_drafter(model, draft: FermionDraftSource) -> None:
    c = model.components[COMPONENT]["config"]
    h, d, inner = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    q, kv = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
    layers, taps = c["num_hidden_layers"], len(c["target_layer_ids"])
    n = COMPONENT + "/"

    def add(name, source, *inputs, format="fp32"):
        model.add(Parameter(n + name, source.shape, source, inputs=inputs, direct_format=format,
                            residency=COMPONENT))

    def vector(name, tensor, size=h, format="fp32"):
        add(name, array_source(draft.values(tensor, (size,)), f"{draft.path.name}:{tensor}"),
            format=format)

    def rows(name, tensors):
        add(name, array_source(torch.stack([draft.values(tensor, (h,)) for tensor in tensors]),
                               f"{draft.path.name}:{tensors[0]}"))

    def matrix(name, tensor, shape, read):
        add(name, draft.matrix(tensor, shape), n + read)

    rows("tap_norms", [f"tap_norms.{j}.weight" for j in range(taps)])
    add("fusion", array_source(draft.values("fuse_ch_weight", (layers + 1, taps, h)),
                               f"{draft.path.name}:fuse_ch_weight"))
    rows("context_norms", [f"layers.{i}.dflare_norm.weight" for i in range(layers)]
         + ["input_dflare_norm.weight"])
    for name, tensor in (("target_gate", "gate_tgt"), ("draft_gate", "gate_rec"),
                         ("draft_norm", "rec_norm.weight"), ("step_bias", "step_bias")):
        vector(name, tensor)
    vector("final_norm", "norm.weight", format="bf16")
    for i in range(layers):
        g, p = f"layers.{i}.", f"layers/{i}/"
        a, own = p + "attention/", g + "self_attn."
        vector(p + "input_norm", g + "input_layernorm.weight", format="bf16")
        vector(p + "post_attention_norm", g + "post_attention_layernorm.weight", format="bf16")
        for name, tensor in (("query_norm", "q_norm"), ("key_norm", "k_norm"),
                             ("context_key_norm", "k_norm_ctx")):
            vector(a + name, own + tensor + ".weight", d, "bf16")
        for name, tensor, shape, read in (
                (a + "query", own + "q_proj", (q, h), p + "attention_input"),
                (a + "key", own + "k_proj", (kv, h), p + "attention_input"),
                (a + "value", own + "v_proj", (kv, h), p + "attention_input"),
                (a + "output", own + "o_proj", (h, q), a + "output_input"),
                (a + "context_key", own + "k_proj_ctx", (kv, h), p + "context_input"),
                (a + "context_value", own + "v_proj_ctx", (kv, h), p + "context_input"),
                (p + "mlp/gate", g + "mlp.gate_proj", (inner, h), p + "mlp_input"),
                (p + "mlp/up", g + "mlp.up_proj", (inner, h), p + "mlp_input"),
                (p + "mlp/down", g + "mlp.down_proj", (h, inner), p + "mlp_product")):
            matrix(name, tensor + ".weight", shape, read)
    if left := [name for name in draft.unread() if not name.startswith("conf_head.")]:
        raise ValueError(f"{draft.path}: {len(left)} tensors have no place here: {left[:4]}")


def assign_drafter(recipe, name: str, parameter) -> None:
    """A matrix keeps its stored rows and multiplies unquantized inputs, a tensor its direct format."""

    if parameter.projection:
        recipe.assign(name, format=parameter.source.read_encoded(0, 1).format, method=import_encoded,
                      source=parameter.source, activation_policy="A16Only")
    else:
        recipe.assign(name, format=parameter.direct_format, method=cast_direct,
                      source=parameter.source)
