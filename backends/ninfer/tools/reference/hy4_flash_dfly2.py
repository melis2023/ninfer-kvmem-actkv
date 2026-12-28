"""FP64 reference of the DFly2.1 draft model of Tencent Hy4.1-flash (HYV4FlashDFly2).

`draft` proposes a block after one token over the states that `hy4_flash.forward` computes for the
tokens before it. The equations are those of the release's drafter: a block of the new token and mask
tokens, whose first rows take the target's last hidden state; layers that read what one sparse layer
of the target has cached and chosen, and the rows of the block before them; and a low-rank correction
of each row's logits by the token before it.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .gemma4 import rms
from .hy4_flash import rope_angles, rotate_tail, sigmoid, silu


def target_state(result: dict, config: dict, position: int) -> dict:
    """What a block after the token at `position` reads of the target: `result` is what
    `hy4_flash.forward` returned for at least the `position` tokens before."""
    layers = []
    for target in config["target_layer_ids"]:
        cached = result["cached"][target]
        chosen = np.asarray(cached["visible"][position - 1])
        layers.append({"positions": chosen, "rows": np.concatenate(
            [cached["latents"][chosen], cached["keys"][chosen]], axis=-1)})
    return {"hidden": result["head_in"][position - 1], "layers": layers}


def draft(weight: Callable[[str], np.ndarray], config: dict, state: dict, newest: int, position: int, *,
          embedding: Callable[[int], np.ndarray], head: np.ndarray, theta: float, heads: int,
          key_width: int, rotary_width: int, domain: int) -> dict:
    """The greedy drafts after `newest`, the token at `position`, which the target has not read.

    `weight` returns a tensor by its name after `dfly_layers.`; a matrix may be any object whose `.T`
    multiplies rows from the right. `state` is that of `target_state`. `config` is the artifact's
    `dfly2` component config."""
    eps, mask, slots = config["rms_norm_eps"], config["mask_token_id"], config["block_size"] - 1
    at = np.arange(position, position + slots)
    angles = rope_angles(at, rotary_width, theta)

    h = np.stack([embedding(newest)] + [embedding(mask)] * (slots - 1)).astype(np.float64)
    fused = np.concatenate([rms(embedding(newest)[None], eps, weight("mtp_fusion.enorm.weight")),
                            rms(np.asarray(state["hidden"])[None], eps, weight("mtp_fusion.hnorm.weight"))],
                           axis=-1) @ weight("mtp_fusion.eh_proj.weight").T
    for row, name in enumerate(("gate", "gate1", "gate2")):
        h[row] += weight("mtp_fusion." + name) * fused[0]

    for i, theirs in enumerate(state["layers"]):
        a, theirs = f"{i}.self_attn.", np.asarray(theirs["rows"])
        x = rms(h, eps, weight(f"{i}.input_layernorm.weight"))
        q = rms(x @ weight(a + "q_a_proj.weight").T, eps, weight(a + "q_a_layernorm.weight"))
        q = (q @ weight(a + "q_b_proj.weight").T).reshape(slots, heads, key_width + rotary_width)
        own = x @ weight(a + "kv_a_proj_with_mqa.weight").T
        lora = own.shape[1] - rotary_width
        latents = rms(own[:, :lora], eps, weight(a + "kv_a_layernorm.weight"))
        keys = rotate_tail(own[:, None, lora:], angles)[:, 0]
        kv_b = np.asarray(weight(a + "kv_b_proj.weight"), dtype=np.float64)
        kv_b = kv_b.reshape(heads, -1, lora)
        queries = np.concatenate([np.einsum("thk,hkl->thl", q[..., :key_width], kv_b[:, :key_width]),
                                  rotate_tail(q[..., key_width:], angles)], axis=-1)
        sinks = weight(a + "learnable_sink_param").reshape(heads, 1)
        read = np.zeros((slots, heads, lora))
        for j in range(slots):
            rows = np.concatenate([theirs, np.concatenate([latents[:j + 1], keys[:j + 1]], axis=-1)])
            values = rows[:, :lora]
            scores = queries[j] @ rows.T / math.sqrt(key_width + rotary_width)
            top = np.maximum(scores.max(axis=-1, keepdims=True), sinks)
            share = np.exp(scores - top)
            read[j] = share / (share.sum(axis=-1, keepdims=True) + np.exp(sinks - top)) @ values
        y = np.einsum("thl,hvl->thv", read, kv_b[:, key_width:]).reshape(slots, -1)
        y *= sigmoid(x @ weight(a + "linear_gate.weight").T)
        h = h + rms(y @ weight(a + "o_proj.weight").T, eps, weight(a + "post_proj_norm.weight"))
        x, m = rms(h, eps, weight(f"{i}.post_attention_layernorm.weight")), f"{i}.mlp."
        h = h + (silu(x @ weight(m + "gate_proj.weight").T) * (x @ weight(m + "up_proj.weight").T)
                 ) @ weight(m + "down_proj.weight").T

    h = rms(h, eps, weight("final_norm.weight"))
    base, c, before = h @ head.T, "logit_correction.", newest
    scale = weight(c + "slot_scale").reshape(-1)
    judge, bias = weight("confidence_head.proj.weight").reshape(-1), weight("confidence_head.proj.bias")
    drafts, confidence, logits = [], [], []
    for s in range(slots):
        pair = np.concatenate([rms(h[s][None], eps, weight(c + "hidden_norm.weight")),
                               rms(embedding(before)[None], eps, weight(c + "embed_norm.weight"))], axis=-1)
        low = (silu(pair @ weight(c + "gate_proj.weight").T) * (pair @ weight(c + "up_proj.weight").T)
               ) @ weight(c + "down_proj.weight").T * scale[s]
        logits.append((base[s] + (low @ weight(c + "out_proj.weight").T)[0])[:domain])
        confidence.append(float(sigmoid(judge @ np.concatenate([h[s], low[0]]) + bias.reshape(-1)[0])))
        before = int(np.argmax(logits[-1]))
        drafts.append(before)
    return {"drafts": drafts, "confidence": confidence, "logits": np.stack(logits), "hidden": h}
