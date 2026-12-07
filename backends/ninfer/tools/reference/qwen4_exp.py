"""FP64 reference forward of Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration) and dense
Qwen4 (Qwen4ForCausalLM), text path.

An independent transcription of transformers' modular_qwen4_exp.py (as summarised in
docs/maintainer/qwen4-exp-model.md, section 1) for producing golden tensors: the PLE
hash and block, hyper-connection read/write, Gated DeltaNet, QSA (indexer and sparse attention),
the 512-expert MoE or dense Qwen4's SwiGLU MLP, the final mixer and the head. Tensors load lazily
by name from the checkpoint's safetensors shards, so a layer slice needs only that slice's tensors
on disk.

    python -m tools.reference.qwen4_exp --checkpoint DIR --tokens 1,2,3 --layers 4 --out dump.pt

With --compare REPORT (a logits report of tests/models/qwen4_exp/test_generate_real.cpp,
NINFER_QWEN4_EXP_LOGITS_REPORT), it runs every prefix of the report through blocks 0 .. N-1
(--layers N, by default all the checkpoint's; the block count of a `--layers 0..N` slice artifact)
and the head and prints, per record, the engine's logits against these FP64 ones: relative L2, KL
divergence and top-1 agreement.

RoPE angles follow the reference's FP32 arithmetic (fl32(position) * fl32 frequency); everything
else is FP64. Single sequence, text only, no MTP. The mixers and the MoE take an optional `lora`,
which adds a low-rank update to a projection's output (tools/reference/qwen4_exp_loop.py).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

F64 = torch.float64
PREFIX = "model.language_model."


class Checkpoint:
    def __init__(self, root: Path):
        self.root = Path(root)
        source = json.loads((self.root / "config.json").read_text())
        self.config = source.get("text_config", source)
        self.dense = source["architectures"][0] in ("Qwen4ForConditionalGeneration",
                                                    "Qwen4ForCausalLM")
        index = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.files = index["weight_map"]
        self._open = {}

    def tensor(self, name: str, dtype=F64) -> torch.Tensor:
        file = self.files[name]
        if file not in self._open:
            self._open[file] = safe_open(str(self.root / file), framework="pt")
        value = self._open[file].get_tensor(name)
        return value if value.dtype == torch.int64 or dtype is None else value.to(dtype)

    def head(self) -> str:
        tied = self.config.get("tie_word_embeddings", False)
        return PREFIX + "embed_tokens.weight" if tied else "lm_head.weight"

    def layer(self, index: int, name: str, dtype=F64) -> torch.Tensor:
        return self.tensor(f"{PREFIX}layers.{index}.{name}", dtype)

    def expert(self, index: int, name: str, expert: int) -> torch.Tensor:
        """One expert's slice of a fused [E, ...] expert tensor, without reading the others, or
        its own tensors where the checkpoint stores each expert apart (as transformers saves
        them): `experts.gate_up_proj` is then its gate rows over its up rows."""
        full = f"{PREFIX}layers.{index}.{name}"
        if full not in self.files:
            base = f"mlp.experts.{expert}."
            if name.endswith("gate_up_proj"):
                return torch.cat([self.layer(index, base + "gate_proj.weight"),
                                  self.layer(index, base + "up_proj.weight")])
            return self.layer(index, base + "down_proj.weight")
        file = self.files[full]
        if file not in self._open:
            self._open[file] = safe_open(str(self.root / file), framework="pt")
        return self._open[file].get_slice(full)[expert].to(F64)


def plus(y: torch.Tensor, lora, module: str, x: torch.Tensor) -> torch.Tensor:
    """y with `module`'s low-rank update of x added, when `lora` has one."""
    delta = None if lora is None else lora(module, x)
    return y if delta is None else y + delta


def rms0(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Zero-centred RMSNorm over the last dim: x / rms(x) * (1 + w)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight)


def rope(x: torch.Tensor, position: int, rotary: int = 64, theta: float = 1e7) -> torch.Tensor:
    """Rotate-half RoPE of the first `rotary` dims at a text position (all three MRoPE axes equal)."""
    pairs = rotary // 2
    frequency = (1.0 / (theta ** (torch.arange(0, rotary, 2, dtype=F64) / rotary))).to(torch.float32)
    angle = (torch.tensor(float(position), dtype=torch.float32) * frequency).to(F64)
    cos, sin = torch.cos(angle), torch.sin(angle)
    out = x.clone()
    x1, x2 = x[..., :pairs], x[..., pairs:rotary]
    out[..., :pairs] = x1 * cos - x2 * sin
    out[..., pairs:rotary] = x2 * cos + x1 * sin
    return out


# --- PLE ------------------------------------------------------------------------------------------

def ngram_rows(ckpt: Checkpoint, layer: int, context: list[int]) -> list[int]:
    """The 16 table rows of the token context[0] with predecessors context[1:] (EOS-cut already)."""
    multipliers = ckpt.layer(layer, "ple.ple_embedding.layer_multipliers").tolist()
    vocab = ckpt.layer(layer, "ple.ple_embedding.ngram_heads_vocab_sizes").tolist()
    offset = ckpt.layer(layer, "ple.ple_embedding.ngram_heads_offsets").tolist()
    per_order = int(ckpt.config["heads_per_ngram"])
    mixed = context[0] * multipliers[0]
    rows = []
    for order in range(2, int(ckpt.config["ngram_size"]) + 1):
        mixed ^= context[order - 1] * multipliers[order - 1]
        for slot in range(per_order):
            head = (order - 2) * per_order + slot
            rows.append(mixed % vocab[head] + offset[head])
    return rows


def ngram_contexts(tokens: list[int], eos: int, order: int) -> list[list[int]]:
    """Each token with its predecessors, newest first; an EOS predecessor cuts the older ones."""
    previous = [eos] * (order - 1)
    contexts = []
    for token in tokens:
        context, cut = [token], False
        for p in previous:
            context.append(eos if cut else p)
            cut = cut or p == eos
        contexts.append(context)
        previous = [token] + previous[:-1]
    return contexts


class NgramTable:
    """The checkpoint's BF16 n-gram table, read row by row from its 128 shards, or from the
    sparse ngram_rows.npz that tools/reference/fetch_slice.py writes beside a slice."""

    def __init__(self, ckpt: Checkpoint, layer: int):
        self.ckpt, self.layer = ckpt, layer
        self.rows_per_shard = None
        self.handles = {}
        sparse = ckpt.root / "ngram_rows.npz"
        self.sparse = None
        if sparse.exists():
            import numpy as np
            self.sparse = {int(k): v for k, v in np.load(sparse).items()}

    def row(self, row: int) -> torch.Tensor:
        if self.sparse is not None:
            raw = torch.from_numpy(self.sparse[row].copy()).view(torch.bfloat16)
            return raw.to(F64)
        if self.rows_per_shard is None:
            first = f"{PREFIX}layers.{self.layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
            handle = safe_open(str(self.ckpt.root / self.ckpt.files[first]), framework="pt")
            self.rows_per_shard = handle.get_slice(first).get_shape()[0]
        shard, local = divmod(row, self.rows_per_shard)
        name = f"{PREFIX}layers.{self.layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        if name not in self.handles:
            self.handles[name] = safe_open(str(self.ckpt.root / self.ckpt.files[name]),
                                           framework="pt")
        return self.handles[name].get_slice(name)[local : local + 1].to(F64)[0]


def ple(ckpt, layer, R, tokens, eos, table, eps, state):
    """R (T, HC, H) += G + conv for a sequence from its start; state carries 'history' (9, HC*H)."""
    hc, h = R.shape[1], R.shape[2]
    key = ckpt.layer(layer, "ple.key_proj.weight")
    value = ckpt.layer(layer, "ple.value_proj.weight")
    nk, nq, nc = (ckpt.layer(layer, f"ple.{n}.weight").view(hc, h) for n in ("norm_key", "norm_query", "norm_conv"))
    conv = ckpt.layer(layer, "ple.conv1d.weight").view(hc * h, -1)  # taps oldest first
    taps = conv.shape[1]
    dilation = int(ckpt.config["ngram_size"])
    out = R.clone()
    order = int(ckpt.config["ngram_size"])
    for t, context in enumerate(ngram_contexts(tokens, eos, order)):
        emb = torch.cat([table.row(r) for r in ngram_rows(ckpt, layer, context)])
        k = rms0((key @ emb).view(hc, h), nk, eps)
        v = value @ emb
        q = rms0(R[t], nq, eps)
        s = (k * q).sum(-1) / math.sqrt(h)
        s = torch.sign(s) * torch.sqrt(torch.clamp(s.abs(), min=1e-6))
        g = torch.sigmoid(s)[:, None] * v[None, :]
        n = rms0(g, nc, eps).reshape(-1)
        window = torch.cat([state["history"], n[None]])  # positions t-9 .. t
        x = sum(conv[:, j] * window[window.shape[0] - 1 - dilation * (taps - 1 - j)] for j in range(taps))
        out[t] = R[t] + g + torch.nn.functional.silu(x).view(hc, h)
        state["history"] = window[1:]
    return out


# --- hyper-connections ----------------------------------------------------------------------------

def hc_read(ckpt, prefix, R, eps):
    """Returns (mixed (T, H), inject weights (T, HC) or None)."""
    T, hc, h = R.shape
    norm = ckpt.tensor(prefix + "hc_norm.weight").view(hc, h)
    down = ckpt.tensor(prefix + "input_mix_weight_down.weight")
    up = ckpt.tensor(prefix + "input_mix_weight_up.weight")
    xn = rms0(R, norm, eps).reshape(T, hc * h)
    low = torch.nn.functional.silu((xn @ down.T) / hc)
    gate = torch.sigmoid(low @ up.T).view(T, hc, h)
    mixed = (gate * xn.view(T, hc, h)).sum(1) / hc
    inject_name = prefix + "block_inject_weight.weight"
    inject = None
    if inject_name in ckpt.files:
        inject = 2.0 * torch.sigmoid((xn @ ckpt.tensor(inject_name).T) / hc)
    return mixed, inject


def hc_write(R, y, inject):
    return R + y[:, None, :] * inject[:, :, None]


# --- mixers ---------------------------------------------------------------------------------------

def gdn(ckpt, layer, a, eps, state, lora=None):
    cfg = ckpt.config
    nk, dk = int(cfg["linear_num_key_heads"]), int(cfg["linear_key_head_dim"])
    nv, dv = int(cfg["linear_num_value_heads"]), int(cfg["linear_value_head_dim"])
    w = lambda n: ckpt.layer(layer, "linear_attn." + n)
    project = lambda n: plus(a @ w(n + ".weight").T, lora, "linear_attn." + n, a)
    qkv_all = project("in_proj_qkv")                               # (T, 10240)
    z = project("in_proj_z").view(-1, nv, dv)
    beta = torch.sigmoid(project("in_proj_b"))
    g = -torch.exp(w("A_log")) * torch.nn.functional.softplus(project("in_proj_a") + w("dt_bias"))
    conv = w("conv1d.weight")[:, 0, :]                            # (10240, 4)
    taps = conv.shape[1]
    norm = w("norm.weight")
    # transformers' output_gate_type, by default hidden_act (SiLU).
    gate = (torch.sigmoid if (cfg.get("output_gate_type") or cfg.get("hidden_act", "silu"))
            == "sigmoid" else torch.nn.functional.silu)
    out = []
    for t in range(a.shape[0]):
        window = torch.cat([state["conv"], qkv_all[t][None]])     # last taps inputs
        state["conv"] = window[1:]
        x = torch.nn.functional.silu((window.T * conv).sum(-1))
        q = x[: nk * dk].view(nk, dk)
        k = x[nk * dk : 2 * nk * dk].view(nk, dk)
        v = x[2 * nk * dk :].view(nv, dv)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q, k = q.repeat_interleave(nv // nk, 0), k.repeat_interleave(nv // nk, 0)
        S = state["recurrent"] * torch.exp(g[t])[:, None, None]  # (nv, dk, dv)
        S = S + beta[t][:, None, None] * k[:, :, None] * (v - torch.einsum("hkv,hk->hv", S, k))[:, None, :]
        state["recurrent"] = S
        o = torch.einsum("hkv,hk->hv", S, q)
        y = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps) * norm * gate(z[t])
        out.append(y.reshape(-1))
    y = torch.stack(out)
    return plus(y @ w("out_proj.weight").T, lora, "linear_attn.out_proj", y)


def qsa(ckpt, layer, a, first_position, eps, state, lora=None):
    cfg = ckpt.config
    heads, kv_heads, dim = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
    w = lambda n: ckpt.layer(layer, "self_attn." + n)
    project = lambda n: plus(a @ w(n + ".weight").T, lora, "self_attn." + n, a)
    ratio, top = int(cfg["indexer_compress_ratio"]), int(cfg["indexer_budget"]) // int(cfg["indexer_compress_ratio"])
    ih, idim = int(cfg["indexer_n_heads"]), int(cfg["indexer_head_dim"])
    qg = project("q_proj").view(-1, heads, 2 * dim)
    q_all, gate_all = qg[..., :dim], qg[..., dim:]
    k_all = project("k_proj").view(-1, kv_heads, dim)
    v_all = project("v_proj").view(-1, kv_heads, dim)
    index_all = a @ w("indexer.index_qk_proj.weight").T
    out = []
    for t in range(a.shape[0]):
        p = first_position + t
        state["k"].append(rope(rms0(k_all[t], w("k_norm.weight"), eps), p))
        state["v"].append(v_all[t])
        state["index_keys"].append(index_all[t, ih * idim :])
        blocks = (p + 1) // ratio
        while len(state["pooled"]) < blocks:
            b = len(state["pooled"])
            mean = torch.stack(state["index_keys"][b * ratio : (b + 1) * ratio]).mean(0)
            state["pooled"].append(rope(rms0(mean, w("indexer.k_layernorm.weight"), eps), b * ratio))
        if blocks <= top:
            chosen = list(range(blocks))
        else:
            iq = rope(rms0(index_all[t, : ih * idim].view(ih, idim), w("indexer.q_layernorm.weight"), eps), p)
            pooled = torch.stack(state["pooled"])
            score = torch.relu(iq @ pooled.T).sum(0) / math.sqrt(idim)
            order = sorted(range(blocks), key=lambda b: (-float(score[b]), b))
            chosen = sorted(order[:top])
        positions = [b * ratio + i for b in chosen for i in range(ratio)] + list(range(blocks * ratio, p + 1))
        K = torch.stack([state["k"][j] for j in positions])        # (n, kv, dim)
        V = torch.stack([state["v"][j] for j in positions])
        q = rope(rms0(q_all[t], w("q_norm.weight"), eps), p)       # (heads, dim)
        group = heads // kv_heads
        o = []
        for h in range(heads):
            logits = (K[:, h // group] @ q[h]) / math.sqrt(dim)
            o.append(torch.softmax(logits, 0) @ V[:, h // group])
        o = torch.stack(o) * torch.sigmoid(gate_all[t])
        out.append(o.reshape(-1))
    y = torch.stack(out)
    return plus(y @ w("o_proj.weight").T, lora, "self_attn.o_proj", y)


def dense_mlp(ckpt, layer, m):
    """Dense Qwen4's SwiGLU MLP: down(silu(gate m) * up m)."""
    w = lambda n: ckpt.layer(layer, "mlp." + n)
    product = torch.nn.functional.silu(m @ w("gate_proj.weight").T) * (m @ w("up_proj.weight").T)
    return product @ w("down_proj.weight").T


def moe(ckpt, layer, m, lora=None):
    """Router softmax, top-k renormalised, the routed experts (read one at a time) and the
    shared expert scaled by sigmoid(shared_expert_gate)."""
    cfg = ckpt.config
    top, width = int(cfg["num_experts_per_tok"]), int(cfg["moe_intermediate_size"])
    w = lambda n: ckpt.layer(layer, "mlp." + n)
    logits = plus(m @ w("gate.weight").T, lora, "mlp.gate", m)
    shared_gate = torch.sigmoid(m @ w("shared_expert_gate.weight").T)[:, 0]
    choices = []
    for t in range(m.shape[0]):
        p = torch.softmax(logits[t], 0)
        order = sorted(range(p.shape[0]), key=lambda e: (-float(p[e]), e))[:top]
        choices.append((order, p[order] / p[order].sum()))
    out = torch.zeros_like(m)
    for e in sorted({e for order, _ in choices for e in order}):
        gate_up = ckpt.expert(layer, "mlp.experts.gate_up_proj", e)   # (2*width, H)
        down = ckpt.expert(layer, "mlp.experts.down_proj", e)         # (H, width)
        for t, (order, weights) in enumerate(choices):
            if e in order:
                gu = gate_up @ m[t]
                out[t] += weights[order.index(e)] * (
                    down @ (torch.nn.functional.silu(gu[:width]) * gu[width:]))
    sp = "shared_expert."
    project = lambda n, x: plus(x @ w(sp + n + ".weight").T, lora, "mlp." + sp + n, x)
    middle = torch.nn.functional.silu(project("gate_proj", m)) * project("up_proj", m)
    return out + shared_gate[:, None] * project("down_proj", middle)


# --- the stack ------------------------------------------------------------------------------------

def forward(ckpt: Checkpoint, tokens: list[int], layers: range, with_head: bool,
            positions=None):
    """Blocks `layers` (a prefix 0 .. N-1) over one sequence from position 0; with `positions`,
    the head's logits at those positions only."""
    cfg = ckpt.config
    eps = float(cfg["rms_norm_eps"])
    hc, h = int(cfg["hc_count"]), int(cfg["hidden_size"])
    eos = int(cfg["eos_token_id"])
    embed = ckpt.tensor(PREFIX + "embed_tokens.weight", None)[tokens].to(F64)
    R = embed[:, None, :].repeat(1, hc, 1)
    ple_blocks = [i - 1 for i in cfg.get("ple_layer_ids") or []]
    dumps = {"embed": embed, "R": []}
    for layer in layers:
        state = {}
        if layer in ple_blocks:
            table = NgramTable(ckpt, layer)
            pstate = {"history": torch.zeros(9, hc * h, dtype=F64)}
            R = ple(ckpt, layer, R, tokens, eos, table, eps, pstate)
        a, w1 = hc_read(ckpt, f"{PREFIX}layers.{layer}.attn_hyper_connection.", R, eps)
        if cfg["layer_types"][layer] == "linear_attention":
            nv, dk, dv = int(cfg["linear_num_value_heads"]), int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
            conv_channels = 2 * int(cfg["linear_num_key_heads"]) * dk + nv * dv
            state = {"conv": torch.zeros(int(cfg["linear_conv_kernel_dim"]) - 1, conv_channels, dtype=F64),
                     "recurrent": torch.zeros(nv, dk, dv, dtype=F64)}
            y = gdn(ckpt, layer, a, eps, state)
        else:
            state = {"k": [], "v": [], "index_keys": [], "pooled": []}
            y = qsa(ckpt, layer, a, 0, eps, state)
        R = hc_write(R, y, w1)
        m, w2 = hc_read(ckpt, f"{PREFIX}layers.{layer}.mlp_hyper_connection.", R, eps)
        R = hc_write(R, (dense_mlp if ckpt.dense else moe)(ckpt, layer, m), w2)
        dumps["R"].append(R.clone())
    if with_head:
        rows = R if positions is None else R[list(positions)]
        final, _ = hc_read(ckpt, PREFIX + "hyper_connection_mixer.", rows, eps)
        head = ckpt.tensor(ckpt.head(), None)
        # The head in FP64 a slice of rows at a time: the whole matrix would take 8 bytes a weight.
        dumps["logits"] = torch.cat([final @ head[at:at + 16384].to(F64).T
                                     for at in range(0, head.shape[0], 16384)], dim=1)
    return dumps


def compare(ckpt: Checkpoint, report_path: Path, layers: int | None = None) -> int:
    """The engine's teacher-forced logits (a NINFER_QWEN4_EXP_LOGITS_REPORT) against this forward
    over blocks 0 .. layers-1 (all by default); returns the number of records whose top-1 token
    differs."""
    import numpy as np

    report = json.loads(report_path.read_text())
    if report["dtype"] != "bf16-le":
        raise ValueError("expected a BF16 logits report")
    vocab, domain = report["vocab"], report["domain"]
    words = np.fromfile(report_path.parent / report["payload"], dtype="<u2").astype("<u4") << 16
    engine = words.view("<f4").reshape(-1, vocab)[:, :domain].astype(np.float64)
    layers = range(int(ckpt.config["num_hidden_layers"]) if layers is None else layers)
    differences = 0
    for prefix in report["prefixes"]:
        records = [(i, r) for i, r in enumerate(report["records"]) if r["prefix"] == prefix["prefix"]]
        # Step 0 reads the logits after the prefix, step k after its k-th further token.
        positions = [prefix["prefix"] - 1 + r["step"] for _, r in records]
        tokens = prefix["tokens"][: max(positions) + 1]
        logits = forward(ckpt, tokens, layers, True, positions)["logits"][:, :domain].numpy()
        for (index, record), want in zip(records, logits):
            got = engine[index]
            p = want - want.max()
            p -= np.log(np.exp(p).sum())
            q = got - got.max()
            q -= np.log(np.exp(q).sum())
            best, chosen = int(np.argmax(want)), int(np.argmax(got))
            same = best == chosen
            differences += 0 if same else 1
            # A differing top-1: the FP64 logit margin of the reference's token over the engine's.
            margin = "" if same else f", FP64 margin {want[best] - want[chosen]:.3e}"
            print(f"prefix {record['prefix']} step {record['step']}: relative L2 "
                  f"{np.linalg.norm(got - want) / np.linalg.norm(want):.3e}, KL "
                  f"{float(np.sum(np.exp(p) * (p - q))):.3e}, top-1 "
                  f"{'equal' if same else 'DIFFERENT'} ({best} / {chosen}){margin}", flush=True)
    print(f"top-1 differs at {differences} of {len(report['records'])} records")
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokens", help="comma-separated token ids")
    parser.add_argument("--compare", type=Path, metavar="REPORT",
                        help="compare an engine logits report against the whole forward and exit")
    parser.add_argument("--layers", type=int,
                        help="run blocks 0 .. N-1 (default: all the checkpoint's blocks)")
    parser.add_argument("--head", action="store_true", help="also apply the final mixer and lm_head")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list-ngram-rows", action="store_true",
                        help="print the n-gram table rows the tokens address and exit")
    args = parser.parse_args()
    if args.compare is not None:
        raise SystemExit(1 if compare(Checkpoint(args.checkpoint), args.compare, args.layers)
                         else 0)
    if args.tokens is None:
        parser.error("--tokens is required")
    if args.list_ngram_rows:
        ckpt = Checkpoint(args.checkpoint)
        tokens = [int(t) for t in args.tokens.split(",")]
        layer = int(ckpt.config["ple_layer_ids"][0]) - 1
        contexts = ngram_contexts(tokens, int(ckpt.config["eos_token_id"]), int(ckpt.config["ngram_size"]))
        rows = sorted({r for c in contexts for r in ngram_rows(ckpt, layer, c)})
        print(",".join(str(r) for r in rows))
        return
    if args.out is None:
        parser.error("--out is required")
    ckpt = Checkpoint(args.checkpoint)
    tokens = [int(t) for t in args.tokens.split(",")]
    count = int(ckpt.config["num_hidden_layers"]) if args.layers is None else args.layers
    dumps = forward(ckpt, tokens, range(count), args.head)
    torch.save(dumps, args.out)
    # Raw little-endian FP32 copies for C++ readers: golden.json names them.
    root = args.out.parent
    files = []
    for layer, R in enumerate(dumps["R"]):
        name = f"golden_R{layer}.f32"
        R.to(torch.float32).numpy().tofile(root / name)
        files.append(name)
    meta = {"tokens": tokens, "layers": len(dumps["R"]), "R": files}
    if "logits" in dumps:
        dumps["logits"].to(torch.float32).numpy().tofile(root / "golden_logits.f32")
        meta["logits"] = "golden_logits.f32"
    (root / "golden.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
