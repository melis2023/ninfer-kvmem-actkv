"""FP64 reference forward of Muse Glimmer 1.5's text model over the release's NVFP4 safetensors.

An independent transcription of transformers' MuseGlimmerForConditionalGeneration (text path) for
golden values: the token's embedding row under a weightless RMS norm; per layer the centered RMS
norm (1 + w), the grouped-query attention with weightless RMS norms over each query and key head
(queries then times qk_scale_factor), NeoX RoPE on the sliding layers only (full-attention layers
have no positional encoding), a sliding window of `sliding_window` positions including the
query's own, softmax with scale 1 / sqrt(head_dim), the output gated by sigmoid(gate_proj x) before
o_proj, and a centered post-attention norm (eps post_norm_eps) added to the residual; then the
centered pre-feedforward norm, the SwiGLU MLP and a centered post-feedforward norm. Last the final
RMS norm (weight w) and the untied head with the release's capped logits
cap * tanh(output_multiplier * W x / cap). Every value is FP64 over the checkpoint's exactly decoded
NVFP4 matrices.

`--a4` also rounds each MLP input as the checkpoint's static activation scales do (ModelOpt
NVFP4: per 16 values an E4M3 scale e4m3(amax / (6 * input_scale)), values E2M1), the arithmetic its
W4A4 MLPs declare. `--gguf FILE` takes the text weights from a llama.cpp GGUF of the model: its
matrices decoded per ggml's format definitions, its gains (1 + w, the final norm's w) as stored, and
its query and key rows left interleaved, rotated in ggml's pairs (2j, 2j + 1). A run over a GGUF also
prints the largest magnitude of the sum of 32 consecutive inputs of each layer's matrices, which the
engine's kernels for some block formats hold in FP16. `--ablation EDIT` applies an OpenUncensored ablation edit: each layer's
attention and MLP output o becomes o - s V (V . o) before its post norm.

    python3.11 -m tools.reference.muse_glimmer --checkpoint NVFP4_DIR --tokens ids.json \\
        [--layers 4] [--a4] [--gguf text.gguf] [--ablation abliteration_edit.safetensors] \\
        [--out reference.npz]

`ids.json` is the token ids to run (a JSON list). It prints the NLL of every target (token i + 1
given tokens 0..i), their total and the greedy tokens; `--out` keeps every layer's output and the
final hidden rows.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from tools.convert.gguf_blocks import _dequantize
from tools.convert.muse_glimmer import GGUF_GAINS, GGUF_MATRICES
from tools.convert.sources.gguf import TYPE_BF16, GGUFFile
from tools.convert.sources.nvfp4 import Nvfp4Matrix
from tools.convert.sources.safetensors import SafetensorsSource

from .deepseek_v41 import round_e2m1, round_e4m3

TEXT = "model.language_model."


def rms(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def nvfp4_activation(x: np.ndarray, input_scale: float) -> np.ndarray:
    """ModelOpt's NVFP4 activation rounding with the static global scale `input_scale`."""

    groups = x.reshape(-1, 16)
    amax = np.abs(groups).max(-1, keepdims=True)
    scale = round_e4m3(np.minimum(amax / (6.0 * input_scale), 448.0)) * input_scale
    safe = np.where(scale > 0, scale, 1.0)
    q = np.where(scale > 0, round_e2m1(np.clip(groups / safe, -6.0, 6.0)), 0.0)
    return (q * scale).reshape(x.shape)


class Text:
    def __init__(self, store: SafetensorsSource):
        self.store = store
        self.config = store.config.get("text_config", store.config)

    def matrix(self, prefix: str, shape: tuple[int, int], first: int = 0,
               last: int | None = None) -> np.ndarray:
        last = shape[0] if last is None else last
        source = Nvfp4Matrix(self.store, prefix, shape).source()
        k = shape[1]
        return (source.values(first * k, last * k).numpy().astype(np.float64)
                .reshape(last - first, k))

    def vector(self, name: str) -> np.ndarray:
        info = self.store.describe(name)
        n = int(np.prod(info.shape))
        return self.store.read_flat(name, 0, n).float().numpy().astype(np.float64).reshape(-1)

    def scalar(self, name: str) -> float:
        return float(self.store.read_flat(name, 0, 1).float()[0])

    def gain(self, name: str) -> np.ndarray:
        """A centered norm's gain, 1 + w."""
        return 1.0 + self.vector(name)


class GgufText(Text):
    """The text weights of a llama.cpp GGUF, under the release's names."""

    def __init__(self, store: SafetensorsSource, gguf: GGUFFile):
        super().__init__(store)
        self.gguf = gguf
        self.names = {TEXT + "embed_tokens": "token_embd.weight", "lm_head": "output.weight",
                      TEXT + "norm.weight": "output_norm.weight"}
        for i in range(self.config["num_hidden_layers"]):
            p, g = f"{TEXT}layers.{i}.", f"blk.{i}."
            self.names |= {p + ours: f"{g}{theirs}.weight" for theirs, ours in GGUF_MATRICES.items()}
            self.names |= {f"{p}{ours}.weight": f"{g}{theirs}.weight"
                           for theirs, ours in GGUF_GAINS.items()}

    def matrix(self, prefix: str, shape: tuple[int, int], first: int = 0,
               last: int | None = None) -> np.ndarray:
        last = shape[0] if last is None else last
        name = self.names[prefix]
        if self.gguf.info(name).type_id == TYPE_BF16:
            words = self.gguf.read_bf16_words(name, first, last)
            values = (np.asarray(words, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            values = _dequantize(self.gguf, name, first, last).numpy()
        return values.astype(np.float64).reshape(last - first, shape[1])

    def vector(self, name: str) -> np.ndarray:
        return np.array(self.gguf.read_direct(self.names[name]), dtype=np.float64).reshape(-1)

    def gain(self, name: str) -> np.ndarray:
        return self.vector(name)


def sum32(x: np.ndarray) -> float:
    return float(np.abs(x.reshape(-1, 32).sum(-1)).max())


def ablation_vectors(path: Path, layers: int) -> dict[tuple[int, str], tuple[float, np.ndarray]]:
    edit = SafetensorsSource(path)
    out = {}
    for i in range(layers):
        for key in ("attn", "mlp"):
            v = edit.read_flat(f"V.layers.{i}.{key}.V").float().numpy().astype(np.float64)
            s = float(edit.read_flat(f"V.layers.{i}.{key}.s").float()[0])
            out[(i, key)] = (s, v.reshape(-1))
    return out


def forward(store: SafetensorsSource, ids: list[int], layers: int | None, a4: bool,
            ablation: dict | None, gguf: GGUFFile | None = None) -> dict[str, np.ndarray]:
    w = Text(store) if gguf is None else GgufText(store, gguf)
    c = w.config
    h, heads, kv_heads, d = (c["hidden_size"], c["num_attention_heads"],
                             c["num_key_value_heads"], c["head_dim"])
    width, vocab = c["intermediate_size"], c["vocab_size"]
    eps, post_eps = c["rms_norm_eps"], c["post_norm_eps"]
    window, theta = c["sliding_window"], c["rope_parameters"]["rope_theta"]
    n = len(ids)
    blocks = c["num_hidden_layers"] if layers is None else layers

    x = np.concatenate([w.matrix(TEXT + "embed_tokens", (vocab, h), t, t + 1) for t in ids])
    x = rms(x, eps)
    positions = np.arange(n, dtype=np.float64)
    inv = 1.0 / theta ** (np.arange(0, d, 2, dtype=np.float64) / d)
    angles = np.concatenate([positions[:, None] * inv] * 2, axis=-1)
    cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]

    def rope(t: np.ndarray) -> np.ndarray:
        half = t.shape[-1] // 2
        if gguf is not None:
            a, b = t[..., 0::2], t[..., 1::2]
            c_, s_ = cos[..., :half], sin[..., :half]
            return np.stack([a * c_ - b * s_, a * s_ + b * c_], axis=-1).reshape(t.shape)
        rotated = np.concatenate([-t[..., half:], t[..., :half]], axis=-1)
        return t * cos + rotated * sin

    query, key = np.arange(n)[:, None], np.arange(n)[None, :]
    causal = key <= query
    sliding = causal & (key > query - window)
    out: dict[str, np.ndarray] = {}
    group = heads // kv_heads
    for il in range(blocks):
        p = f"{TEXT}layers.{il}."
        local = c["layer_types"][il] == "sliding_attention"
        y = rms(x, eps) * w.gain(p + "input_layernorm.weight")
        q = (y @ w.matrix(p + "self_attn.q_proj", (heads * d, h)).T).reshape(n, heads, d)
        k = (y @ w.matrix(p + "self_attn.k_proj", (kv_heads * d, h)).T).reshape(n, kv_heads, d)
        v = (y @ w.matrix(p + "self_attn.v_proj", (kv_heads * d, h)).T).reshape(n, kv_heads, d)
        q = rms(q, eps) * c["qk_scale_factor"]
        k = rms(k, eps)
        if local:
            q, k = rope(q), rope(k)
        mask = sliding if local else causal
        attended = np.zeros((n, heads, d))
        for head in range(heads):
            s = (q[:, head, :] @ k[:, head // group, :].T) / math.sqrt(d)
            s = np.where(mask, s, -np.inf)
            e = np.exp(s - s.max(-1, keepdims=True))
            attended[:, head, :] = (e / e.sum(-1, keepdims=True)) @ v[:, head // group, :]
        gate = y @ w.matrix(p + "self_attn.gate_proj", (heads * d, h)).T
        gated = attended.reshape(n, heads * d) / (1.0 + np.exp(-gate))
        o = gated @ w.matrix(p + "self_attn.o_proj", (h, heads * d)).T
        sums = {"attention_input": sum32(y), "gated_output": sum32(gated)}
        if ablation is not None:
            s_, vec = ablation[(il, "attn")]
            o = o - s_ * np.outer(o @ vec, vec)
        x = x + rms(o, post_eps) * w.gain(p + "post_attention_layernorm.weight")

        y = rms(x, eps) * w.gain(p + "pre_feedforward_layernorm.weight")
        gate_in = up_in = y
        if a4:
            gate_in = nvfp4_activation(y, w.scalar(p + "mlp.gate_proj.input_scale"))
            up_in = nvfp4_activation(y, w.scalar(p + "mlp.up_proj.input_scale"))
        middle = silu(gate_in @ w.matrix(p + "mlp.gate_proj", (width, h)).T) * \
            (up_in @ w.matrix(p + "mlp.up_proj", (width, h)).T)
        if a4:
            middle = nvfp4_activation(middle, w.scalar(p + "mlp.down_proj.input_scale"))
        sums |= {"mlp_input": sum32(y), "mlp_product": sum32(middle)}
        m = middle @ w.matrix(p + "mlp.down_proj", (h, width)).T
        if ablation is not None:
            s_, vec = ablation[(il, "mlp")]
            m = m - s_ * np.outer(m @ vec, vec)
        x = x + rms(m, post_eps) * w.gain(p + "post_feedforward_layernorm.weight")
        out[f"l_out-{il}"] = x.copy()
        print(json.dumps({"layer": il, "mean_abs": float(np.abs(x).mean())} |
                         ({} if gguf is None else {"sum32": sums})), flush=True)

    if blocks == c["num_hidden_layers"]:
        final = rms(x, eps) * w.vector(TEXT + "norm.weight")
        out["final"] = final.copy()
        cap, multiplier = c["final_logit_softcapping"], c["output_multiplier"]
        top = np.full(n, -np.inf)
        total = np.zeros(n)
        target = np.full(n, np.nan)
        argmax = np.zeros(n, dtype=np.int64)
        targets = np.array(ids[1:] + [-1])
        for first in range(0, vocab, 16384):
            last = min(vocab, first + 16384)
            logits = cap * np.tanh(multiplier * (final @ w.matrix("lm_head", (vocab, h), first,
                                                                  last).T) / cap)
            best = logits.max(-1)
            better = best > top
            argmax = np.where(better, first + logits.argmax(-1), argmax)
            peak = np.maximum(top, best)
            total = total * np.exp(top - peak) + np.exp(logits - peak[:, None]).sum(-1)
            top = peak
            inside = (targets >= first) & (targets < last)
            rows = np.nonzero(inside)[0]
            target[rows] = logits[rows, targets[rows] - first]
        lse = top + np.log(total)
        out["nll"] = (lse - target)[: n - 1]
        out["argmax"] = argmax
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path, help="JSON list of token ids")
    parser.add_argument("--layers", type=int, default=None, help="run only the first N layers")
    parser.add_argument("--a4", action="store_true", help="round the MLP inputs to NVFP4")
    parser.add_argument("--gguf", type=Path, default=None, help="take the text weights from a GGUF")
    parser.add_argument("--ablation", type=Path, default=None, help="ablation edit safetensors")
    parser.add_argument("--out", type=Path, default=None, help="write the tensors to this .npz")
    args = parser.parse_args()
    ids = [int(t) for t in json.loads(args.tokens.read_text())]
    store = SafetensorsSource(args.checkpoint)
    layers = store.config.get("text_config", store.config)["num_hidden_layers"]
    edit = ablation_vectors(args.ablation, layers) if args.ablation is not None else None
    if args.a4 and args.gguf is not None:
        parser.error("--a4 is the NVFP4 checkpoint's arithmetic; a GGUF declares none")
    gguf = GGUFFile(args.gguf) if args.gguf is not None else None
    result = forward(store, ids, args.layers, args.a4, edit, gguf)
    report = {"tokens": len(ids), "a4": args.a4, "gguf": gguf is not None,
              "ablation": args.ablation is not None}
    if "nll" in result:
        nll = result["nll"]
        report |= {"total_nll": float(nll.sum()), "mean_nll": float(nll.mean()),
                   "nll": [round(float(v), 4) for v in nll],
                   "argmax": [int(i) for i in result["argmax"]]}
    print(json.dumps(report))
    if args.out is not None:
        np.savez(args.out, **result)


if __name__ == "__main__":
    main()
