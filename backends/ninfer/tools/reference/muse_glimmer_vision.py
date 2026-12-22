"""FP64 reference of Muse Glimmer 1.5's vision tower (the ViT, the optional video pool, the 2 x 2
merge, the adapter, the projection and the perception norm) over the release's safetensors.

An independent transcription of the release's tower as Meta's 1.5 reference changes compute it
(SGLang PR 59492, llama.cpp PR 35153; transformers' MuseGlimmerVisionModel with
`use_ij_pos_encoding`). The patch projection has no bias. The position table [32 * 32, hidden] is
sampled bilinearly at each patch with "ij" indexing: patch (y, x) of a gh x gw grid reads table row
(y + 0.5) * (32 / gh) - 0.5 and column (x + 0.5) * (32 / gw) - 0.5, coordinates in FP32 as the
release computes them, taps outside the table dropped (grid_sample, align_corners false, zero
padding). LayerNorm (biased variance, with bias) gives the residual. Per block:
x += proj(attention(norm1 x)) + b and x += fc2(gelu(fc1(norm2 x) + b1)) + b2, the attention's Q, K
and V with biases, each head of D values turned by a 2D RoPE (rotate-half pairs (j, j + D / 2);
angle j < D / 4 by the patch's column + 1, D / 4 <= j < D / 2 by its row + 1, both at
theta^(-4j / D) of their own index), softmax attention with scale 1 / sqrt(D) over the patch's
32 x 32 window of the grid (window layers) or the whole grid (full-attention layers). After the
post-LayerNorm a video's groups average each pool x pool block of patches; each 2 x 2 cell becomes
one row of 4 hidden values (value c * 4 + dy * 2 + dx), cells row by row; the adapter (fc1, the erf
GELU, fc2, the erf GELU, no biases), the projection and an unweighted RMS norm take it to the text
width. Every value is FP64 over the checkpoint's BF16 values and its exactly decoded MXFP8 and
NVFP4 matrices.

A few rows of a real image depend on the tower's arithmetic far more than the rest: the same tower
with one BF16-sized error at each of its products' inputs turns them by tens of degrees. `--probe`
measures that: it runs the tower twice more, each time changing every input of a product inside it
(a norm's output, the rotated queries and keys, the values, the probabilities, the attention's
output, the MLP's middle, the merged cells and the adapter's activations): the first rounds each
value to BF16, as a BF16 tower does, the second scales it by 1 + e, e uniform in [-2^-9, 2^-9]
from seed 0. It writes the two runs' rows one after the other. A row a probe turns is
ill-conditioned: no BF16 tower, the release's included, is bound to reproduce it closer than the
probes do.

    python3.11 -m tools.reference.muse_glimmer_vision --checkpoint NVFP4_DIR \\
        --patches patches.bin --grid W H [--pool 2] --out reference.bin [--probe probe.bin]

`--patches` holds the engine's input, BF16 words [H * W, 2 * 3 * 14 * 14] (raw words of a .bin
file), each patch's values (frame, channel, y, x) with x fastest and the patches row by row; `--out`
receives the rows [(H / 2p) * (W / 2p), text hidden] as raw little-endian FP64.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from tools.convert.muse_glimmer import mxfp8_source
from tools.convert.sources.nvfp4 import Nvfp4Matrix
from tools.convert.sources.safetensors import SafetensorsSource

VISION = "model.vision_tower."


def bf16_words(words: np.ndarray) -> np.ndarray:
    return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def round_bf16(x: np.ndarray) -> np.ndarray:
    """x rounded to BF16, to nearest even (through FP32)."""

    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return bf16_words(bits.astype(np.uint16))


def gelu_erf(x: np.ndarray) -> np.ndarray:
    erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


class Weights:
    def __init__(self, store: SafetensorsSource):
        self.store = store

    def plain(self, name: str) -> np.ndarray:
        info = self.store.describe(name)
        n = int(np.prod(info.shape))
        return (self.store.read_flat(name, 0, n).float().numpy().astype(np.float64)
                .reshape(info.shape))

    def mxfp8(self, prefix: str, shape: tuple[int, int]) -> np.ndarray:
        source = mxfp8_source(self.store, prefix, shape)
        return source.values(0, shape[0] * shape[1]).numpy().astype(np.float64).reshape(shape)

    def nvfp4(self, prefix: str, shape: tuple[int, int]) -> np.ndarray:
        source = Nvfp4Matrix(self.store, prefix, shape).source()
        return source.values(0, shape[0] * shape[1]).numpy().astype(np.float64).reshape(shape)


def positions(table: np.ndarray, side_h: int, side_w: int, gh: int, gw: int) -> np.ndarray:
    """Rows [gh * gw, hidden] of the table [side_h * side_w, hidden] sampled at the grid."""

    f32 = np.float32

    def axis(n: int, side: int):
        coord = (np.arange(n, dtype=f32) + f32(0.5)) * f32(side / n) - f32(0.5)
        lo = np.floor(coord).astype(np.int64)
        frac = (coord - lo.astype(f32)).astype(np.float64)
        return lo, frac

    h0, hf = axis(gh, side_h)
    w0, wf = axis(gw, side_w)
    grid = table.reshape(side_h, side_w, -1)
    out = np.zeros((gh, gw, table.shape[1]))
    for dh, wh in ((0, 1.0 - hf), (1, hf)):
        rows = h0 + dh
        rv = (rows >= 0) & (rows < side_h)
        for dw, ww in ((0, 1.0 - wf), (1, wf)):
            cols = w0 + dw
            cv = (cols >= 0) & (cols < side_w)
            weight = (wh[:, None] * ww[None, :]) * (rv[:, None] & cv[None, :])
            taps = grid[np.clip(rows, 0, side_h - 1)][:, np.clip(cols, 0, side_w - 1)]
            out += taps * weight[:, :, None]
    return out.reshape(gh * gw, -1)


def tower(store: SafetensorsSource, patches: np.ndarray, gw: int, gh: int, pool: int,
          probe: str | None = None) -> np.ndarray:
    vc, tc = store.config["vision_config"], store.config["text_config"]
    if not vc.get("use_ij_pos_encoding", False):
        raise ValueError("only the 1.5 position layout (use_ij_pos_encoding) is transcribed")
    h, heads, eps = vc["hidden_size"], vc["num_attention_heads"], float(vc["layer_norm_eps"])
    inner, d = vc["intermediate_size"], vc["hidden_size"] // vc["num_attention_heads"]
    side_h, side_w = vc["pos_emb_height"], vc["pos_emb_width"]
    theta = float(vc["rope_parameters"]["rope_theta"])
    kinds = vc["layer_types"]
    n = gh * gw
    if patches.shape[0] != n or gh % (2 * pool) or gw % (2 * pool):
        raise ValueError("the patches do not fill a grid of whole pooled merge cells")
    w = Weights(store)

    noise = np.random.default_rng(0)

    def jitter(t: np.ndarray) -> np.ndarray:  # one BF16-sized error per value (--probe)
        if probe == "round":
            return round_bf16(t)
        if probe == "uniform":
            return t * (1.0 + noise.uniform(-2.0**-9, 2.0**-9, t.shape))
        return t

    x = patches @ w.plain(VISION + "patch_embedder.patch_embedding.weight").T
    x = x + positions(w.plain(VISION + "patch_embedder.position_embedding_table.weight"),
                      side_h, side_w, gh, gw)
    x = layer_norm(x, w.plain(VISION + "ln_pre.weight"), w.plain(VISION + "ln_pre.bias"), eps)

    rows, cols = np.divmod(np.arange(n), gw)
    inv = 1.0 / theta ** (np.arange(0, d // 2, 2, dtype=np.float64) / (d // 2))
    angle = np.concatenate([(cols + 1.0)[:, None] * inv, (rows + 1.0)[:, None] * inv], axis=1)
    angle = np.concatenate([angle, angle], axis=1)  # [n, d]
    cos, sin = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]

    def rope(t: np.ndarray) -> np.ndarray:  # [n, heads, d]
        half = np.concatenate([-t[..., d // 2:], t[..., :d // 2]], axis=-1)
        return t * cos + half * sin

    window = (rows // side_h) * (-(-gw // side_w)) + cols // side_w
    windows = [np.flatnonzero(window == k) for k in np.unique(window)]

    def attend(q, k, v, members):
        qh, kh, vh = (t[members].transpose(1, 0, 2) for t in (q, k, v))
        scores = qh @ kh.transpose(0, 2, 1) / math.sqrt(d)
        scores -= scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=-1, keepdims=True)
        return (jitter(p) @ vh).transpose(1, 0, 2).reshape(len(members), h)

    for i in range(vc["num_hidden_layers"]):
        g = f"{VISION}layers.{i}."
        normed = jitter(layer_norm(x, w.plain(g + "norm1.weight"), w.plain(g + "norm1.bias"), eps))
        q, k, v = (normed @ w.mxfp8(g + f"attn.{t}_proj", (h, h)).T
                   + w.plain(g + f"attn.{t}_proj.bias") for t in ("q", "k", "v"))
        q, k, v = (t.reshape(n, heads, d) for t in (q, k, v))
        q, k, v = jitter(rope(q)), jitter(rope(k)), jitter(v)
        o = np.empty((n, h))
        for members in ([np.arange(n)] if kinds[i] == "full_attention" else windows):
            o[members] = attend(q, k, v, members)
        x = x + jitter(o) @ w.mxfp8(g + "attn.proj", (h, h)).T + w.plain(g + "attn.proj.bias")
        normed = jitter(layer_norm(x, w.plain(g + "norm2.weight"), w.plain(g + "norm2.bias"), eps))
        up = jitter(gelu_erf(normed @ w.nvfp4(g + "mlp.fc1", (inner, h)).T
                             + w.plain(g + "mlp.fc1.bias")))
        x = x + up @ w.mxfp8(g + "mlp.fc2", (h, inner)).T + w.plain(g + "mlp.fc2.bias")
        print(f"layer {i} ({kinds[i]}): mean |x| {np.abs(x).mean():.6g}", flush=True)

    x = layer_norm(x, w.plain(VISION + "ln_post.weight"), w.plain(VISION + "ln_post.bias"), eps)
    if pool > 1:
        x = x.reshape(gh // pool, pool, gw // pool, pool, h).mean(axis=(1, 3))
        gh, gw = gh // pool, gw // pool
        x = x.reshape(gh * gw, h)
    m = vc["merge_size"]
    cells = x.reshape(gh // m, m, gw // m, m, h).transpose(0, 2, 4, 1, 3).reshape(-1, h * m * m)
    a = jitter(gelu_erf(jitter(cells) @ w.plain("model.vision_adapter.fc1.weight").T))
    a = jitter(gelu_erf(a @ w.plain("model.vision_adapter.fc2.weight").T))
    out = a @ w.plain("model.vision_projection.weight").T
    return out / np.sqrt((out * out).mean(axis=-1, keepdims=True) + float(tc["rms_norm_eps"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--grid", type=int, nargs=2, metavar=("W", "H"), required=True)
    parser.add_argument("--pool", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--probe", type=Path, default=None,
                        help="also write the rows of the tower with BF16-sized input errors")
    args = parser.parse_args()
    store = SafetensorsSource(args.checkpoint)
    vc = store.config["vision_config"]
    features = vc["patch_temporal"] * 3 * vc["patch_size"] ** 2
    words = np.fromfile(args.patches, dtype="<u2").reshape(-1, features)
    w, h = args.grid
    rows = tower(store, bf16_words(words), w, h, args.pool)
    print(f"rows {rows.shape}, mean |v| {np.abs(rows).mean():.6g}")
    if args.out is not None:
        rows.astype("<f8").tofile(args.out)
    if args.probe is not None:
        worst = np.ones(len(rows))
        with open(args.probe, "wb") as out:
            for kind in ("round", "uniform"):
                probe = tower(store, bf16_words(words), w, h, args.pool, kind)
                cos = ((probe * rows).sum(-1) / np.linalg.norm(probe, axis=-1)
                       / np.linalg.norm(rows, axis=-1))
                worst = np.minimum(worst, cos)
                probe.astype("<f8").tofile(out)
        print(f"probes: worst row cosine {worst.min():.6g}, "
              f"{int((worst < 0.999).sum())} of {len(worst)} rows below 0.999")


if __name__ == "__main__":
    main()
