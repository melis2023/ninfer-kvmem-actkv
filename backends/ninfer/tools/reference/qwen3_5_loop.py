"""FP64 reference forward of a Qwen3.5-core dense model over a llama.cpp GGUF, with a recurrent-depth
loop adapter.

An independent transcription for golden values of Qwen3.5's dense text tower (Hugging Face
`Qwen3_5ForCausalLM`) and of jasontitus/loopedqwen's `gated_workspace` loop (`looped_qwen38.py`:
`WorkspaceEntry`, `CrossPassMixer`, `LoRALinear`, `_apply_loop_cd`). Every value is FP64 over the
GGUF's decoded blocks (gguf-py) and the adapter's FP32 tensors.

The tower: the token row; per layer x += mixer(rmsnorm(x)), x += mlp(rmsnorm(x)) with stored
`1 + w` gains; Gated DeltaNet layers (a causal 4-tap convolution and SiLU over the q, k, v rows,
L2-normed q and k, q scaled by 1/sqrt(d_k), each value head reading key head h // 3, the decay
exp(-exp(A_log) softplus(a + dt_bias)) and write strength sigmoid(b), the output RMS-normed per
head times its gain and SiLU(z)); every fourth layer full attention (q and an output gate
interleaved per head, RMS-normed q and k, rotate-half RoPE over the first `rope.dimension_count`
dims, causal GQA softmax, the output times sigmoid(gate)); a SwiGLU MLP; the final norm and head.
llama.cpp's exporter stores the value heads tiled (`r * 16 + k` for grouped head `k * 3 + r`);
the reference gathers them back to the grouped order the adapter's matrices use.

The loop with T passes: the prelude [0, core_start) gives `anchor`; pass 0 runs the core
[core_start, core_end) unchanged, giving m_0. Pass p >= 1 starts from
anchor + tanh(g_state) (rms_match(n_s(m_{p-1}), anchor) - anchor) + g_mix B (A [n_s(m_{p-1}); n_a(anchor)]),
and before each core layer x += dkappa x + gamma B (A n(m_{p-1})); its projections add
2 (rank 16, alpha 32) B ((A x) (1 + pass[p - 1] + rem[T - 1 - p])), slots clamped to T_max - 2, on
GDN qkv, a, b and out, attention q, k, v and o, MLP up and down. With T > 1 the first
`coda_lora_layers` coda layers add the ungated LoRA. LoopCD-Hidden before the coda:
h = m + omega (m - ref), RMS-matched to m, with ref m_{T-2} (prev) or m_0 (first).

    python -m tools.reference.qwen3_5_loop --gguf Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \\
        --adapter ckpt_200.safetensors --adapter-config ckpt_200.json --tokens ids.json \\
        [--run 1] [--run 3:0.15:prev] [--out reference.npz]

`ids.json` is a JSON list of token ids. Each `--run T[:omega[:prev|first]]` (default omega 0)
prints the mean NLL of its targets (token i + 1 given tokens 0..i); `--out` keeps their per-target
NLL and argmax. Runs share the prelude and the passes they have in common; passes of the same depth,
and the codas, run as one batch of streams.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from tools.convert.sources.gguf import GGUFFile

F64 = torch.float64
DIRECT = ("F32", "F16", "BF16")


class Weights:
    def __init__(self, gguf: GGUFFile):
        self.gguf = gguf

    def has(self, name: str) -> bool:
        return name in self.gguf.tensors

    def matrix(self, name: str, row_begin: int = 0, row_end: int | None = None) -> torch.Tensor:
        info = self.gguf.info(name)
        if info.type_name in DIRECT:
            values = self.gguf.read_direct(name).astype(np.float64)
            values = values.reshape(-1, values.shape[-1])[row_begin:row_end]
        else:
            from gguf import GGMLQuantizationType
            from gguf.quants import dequantize

            blocks = self.gguf.read_blocks(name, row_begin, row_end)
            kind = GGMLQuantizationType(info.type_id)
            values = dequantize(np.ascontiguousarray(blocks), kind).reshape(blocks.shape[0], -1)
        return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64))

    def vector(self, name: str) -> torch.Tensor:
        return torch.from_numpy(self.gguf.read_direct(name).astype(np.float64).reshape(-1))


def rms(x: torch.Tensor, eps: float, gain: torch.Tensor | None = None) -> torch.Tensor:
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    return y if gain is None else y * gain


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return src * (torch.sqrt((ref * ref).mean(-1, keepdim=True) + eps)
                  / torch.sqrt((src * src).mean(-1, keepdim=True) + eps))


def silu(x: torch.Tensor) -> torch.Tensor:
    return x / (1.0 + torch.exp(-x))


class Config:
    def __init__(self, kv: dict):
        a = "qwen35."
        # An -mtp GGUF counts its MTP block in block_count.
        self.layers = int(kv[a + "block_count"]) - int(kv.get(a + "nextn_predict_layers", 0))
        self.hidden = int(kv[a + "embedding_length"])
        self.eps = float(kv[a + "attention.layer_norm_rms_epsilon"])
        self.heads = int(kv[a + "attention.head_count"])
        kvh = kv[a + "attention.head_count_kv"]
        self.kv_heads = int(max(kvh) if isinstance(kvh, list) else kvh)
        self.head_dim = int(kv[a + "attention.key_length"])
        self.rotary = int(kv[a + "rope.dimension_count"])
        self.theta = float(kv[a + "rope.freq_base"])
        self.interval = int(kv[a + "full_attention_interval"])
        self.taps = int(kv[a + "ssm.conv_kernel"])
        self.dk = int(kv[a + "ssm.state_size"])
        self.nk = int(kv[a + "ssm.group_count"])
        self.nv = int(kv[a + "ssm.time_step_rank"])
        self.dv = int(kv[a + "ssm.inner_size"]) // self.nv

    def full_attention(self, layer: int) -> bool:
        return (layer + 1) % self.interval == 0


def grouped_heads(c: Config) -> np.ndarray:
    """For grouped value head h = k * per + r, its tiled position r * nk + k."""
    h = np.arange(c.nv)
    per = c.nv // c.nk
    return (h % per) * c.nk + h // per


def untile_rows(x: torch.Tensor, c: Config, width: int) -> torch.Tensor:
    """Axis 0 of [nv * width, ...] from the tiled value-head order to the grouped order."""
    view = x.reshape(c.nv, width, *x.shape[1:])
    return view[torch.from_numpy(grouped_heads(c))].reshape(x.shape)


class LoRA:
    """One LoRALinear delta: scale * B ((A x) * gate), gate = 1 + pass[pi] + rem[ri] on core layers."""

    def __init__(self, tensors: dict, prefix: str, scale: float):
        self.a = tensors[prefix + "lora_a"]
        self.b = tensors[prefix + "lora_b"] * scale
        self.pass_delta = tensors.get(prefix + "pass_delta")
        self.rem_delta = tensors.get(prefix + "rem_delta")

    def __call__(self, x: torch.Tensor, streams: "Streams") -> torch.Tensor:
        """x [B, n, K] for B streams; a stream without LoRA adds zero."""
        h = x @ self.a.T
        if self.pass_delta is not None:
            gates = [torch.ones(self.a.shape[0], dtype=F64) if slot is None
                     else 1.0 + self.pass_delta[slot[0]] + self.rem_delta[slot[1]]
                     for slot in streams.slots]
            h = h * torch.stack(gates)[:, None, :]
        return (h @ self.b.T) * streams.lora_on[:, None, None]


class Streams:
    """The streams one block runs at once: per stream its gate slots (pi, ri), or None without them,
    and whether its LoRA is on."""

    def __init__(self, slots: list, lora_on: list[bool]):
        self.slots = slots
        self.lora_on = torch.tensor([1.0 if on else 0.0 for on in lora_on], dtype=F64)


class Adapter:
    def __init__(self, path: str, config_path: str):
        from safetensors.numpy import load_file

        meta = json.loads(Path(config_path).read_text())
        lc = meta["loop_config"]
        if meta.get("version") != 2 or lc["mode"] != "gated_workspace":
            raise ValueError("expected a version 2 gated_workspace adapter")
        self.begin, self.end = int(lc["core_start"]), int(lc["core_end"])
        self.coda_layers = int(lc["coda_lora_layers"])
        rank, alpha = int(lc["lora_rank"]), float(lc["lora_alpha"])
        self.scale = alpha / rank
        max_extra = int(lc["max_passes"]) - 1
        t_max = meta.get("T_max", lc.get("T_max"))
        self.cap = max_extra - 1 if t_max is None else min(max_extra - 1, max(0, int(t_max) - 2))
        self.t = {k: torch.from_numpy(v.astype(np.float64)) for k, v in load_file(path).items()}

    def slot(self, index: int) -> int:
        return max(0, min(index, self.cap))

    def lora(self, layer: int, module: str) -> LoRA | None:
        if self.begin <= layer < self.end:
            prefix = f"core_steps.{layer - self.begin}.layer.{module}."
        elif self.end <= layer < self.end + self.coda_layers:
            prefix = f"coda.{layer - self.end}.{module}."
        else:
            return None
        return LoRA(self.t, prefix, self.scale) if prefix + "lora_a" in self.t else None

    def gate(self, prefix: str, base: str, field: str, streams: Streams) -> torch.Tensor:
        """[B, 1, H]: base + pass[pi] + rem[ri] of each stream."""
        t = self.t
        rows = [t[prefix + base] + t[prefix + field + "_pass"][pi] + t[prefix + field + "_rem"][ri]
                for pi, ri in streams.slots]
        return torch.stack(rows)[:, None, :]

    def entry(self, anchor: torch.Tensor, previous: torch.Tensor, streams: Streams) -> torch.Tensor:
        """anchor [n, H], previous [B, n, H]."""
        w = lambda n: self.t["workspace_entry." + n]
        ns = rms(previous, 1e-5, w("norm_s.weight"))
        na = rms(anchor, 1e-5, w("norm_a.weight")).expand_as(ns)
        s_hat = rms_match(ns, anchor)
        delta = (torch.cat([ns, na], -1) @ w("entry_a").T) @ w("entry_b").T
        gs = self.gate("workspace_entry.", "g_state_base", "g_state", streams)
        gm = self.gate("workspace_entry.", "g_mix_base", "g_mix", streams)
        return anchor + torch.tanh(gs) * (s_hat - anchor) + gm * delta

    def mix(self, layer: int, x: torch.Tensor, previous: torch.Tensor, streams: Streams):
        m = f"core_steps.{layer - self.begin}.mixer."
        w = lambda n: self.t[m + n]
        delta = (rms(previous, 1e-5, w("norm.weight")) @ w("mix_a").T) @ w("mix_b").T
        g = self.gate(m, "gamma", "gamma", streams)
        dk = self.gate(m, "delta_kappa", "dkappa", streams)
        return x + dk * x + g * delta


class Layer:
    """One stored layer's FP64 operands (value heads grouped), read once and kept for the core."""

    def __init__(self, w: Weights, c: Config, layer: int):
        g = f"blk.{layer}."
        self.full = c.full_attention(layer)
        self.input_norm = w.vector(g + "attn_norm.weight")
        self.post_norm = w.vector(g + "post_attention_norm.weight")
        self.gate = w.matrix(g + "ffn_gate.weight")
        self.up = w.matrix(g + "ffn_up.weight")
        self.down = w.matrix(g + "ffn_down.weight")
        if self.full:
            self.q = w.matrix(g + "attn_q.weight")
            self.k = w.matrix(g + "attn_k.weight")
            self.v = w.matrix(g + "attn_v.weight")
            self.o = w.matrix(g + "attn_output.weight")
            self.q_norm = w.vector(g + "attn_q_norm.weight")
            self.k_norm = w.vector(g + "attn_k_norm.weight")
            return
        key = c.nk * c.dk
        qkv = w.matrix(g + "attn_qkv.weight")
        self.qkv = torch.cat([qkv[: 2 * key], untile_rows(qkv[2 * key :], c, c.dv)])
        self.z = untile_rows(w.matrix(g + "attn_gate.weight"), c, c.dv)
        self.alpha = untile_rows(w.matrix(g + "ssm_alpha.weight"), c, 1)
        self.beta = untile_rows(w.matrix(g + "ssm_beta.weight"), c, 1)
        self.ssm_a = untile_rows(w.vector(g + "ssm_a"), c, 1)
        self.dt_bias = untile_rows(w.vector(g + "ssm_dt.bias"), c, 1)
        taps = w.matrix(g + "ssm_conv1d.weight")  # [channels, taps]
        self.conv = torch.cat([taps[: 2 * key], untile_rows(taps[2 * key :], c, c.dv)])
        self.norm = w.vector(g + "ssm_norm.weight")
        # ssm_out's input columns are tiled value heads: gather them to the grouped order.
        out = w.matrix(g + "ssm_out.weight")
        self.out = untile_rows(out.T.contiguous(), c, c.dv).T.contiguous()


def rope(x: torch.Tensor, positions: torch.Tensor, c: Config) -> torch.Tensor:
    half = c.rotary // 2
    frequency = 1.0 / (c.theta ** (torch.arange(0, c.rotary, 2, dtype=F64) / c.rotary))
    angle = positions[:, None].to(F64) * frequency[None, :]  # [n, half], x [B, n, heads, d]
    cos, sin = torch.cos(angle)[None, :, None, :], torch.sin(angle)[None, :, None, :]
    out = x.clone()
    x1, x2 = x[..., :half], x[..., half : c.rotary]
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half : c.rotary] = x2 * cos + x1 * sin
    return out


def attention(L: Layer, c: Config, a: torch.Tensor, lora, streams) -> torch.Tensor:
    B, n = a.shape[0], a.shape[1]
    add = lambda name, x: 0.0 if lora(name) is None else lora(name)(x, streams)
    qg = (a @ L.q.T + add("self_attn.q_proj", a)).reshape(B, n, c.heads, 2 * c.head_dim)
    q, gate = qg[..., : c.head_dim], qg[..., c.head_dim :]
    k = (a @ L.k.T + add("self_attn.k_proj", a)).reshape(B, n, c.kv_heads, c.head_dim)
    v = (a @ L.v.T + add("self_attn.v_proj", a)).reshape(B, n, c.kv_heads, c.head_dim)
    positions = torch.arange(n)
    q = rope(rms(q, c.eps, L.q_norm), positions, c)
    k = rope(rms(k, c.eps, L.k_norm), positions, c)
    group = c.heads // c.kv_heads
    mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
    out = torch.empty(B, n, c.heads, c.head_dim, dtype=F64)
    for h in range(c.heads):
        s = (q[:, :, h] @ k[:, :, h // group].transpose(1, 2)) / math.sqrt(c.head_dim)
        s = s.masked_fill(~mask, -math.inf)
        out[:, :, h] = torch.softmax(s, -1) @ v[:, :, h // group]
    y = (out * torch.sigmoid(gate)).reshape(B, n, -1)
    return y @ L.o.T + add("self_attn.o_proj", y)


def gdn(L: Layer, c: Config, a: torch.Tensor, lora, streams) -> torch.Tensor:
    B, n = a.shape[0], a.shape[1]
    add = lambda name, x: 0.0 if lora(name) is None else lora(name)(x, streams)
    qkv = a @ L.qkv.T + add("linear_attn.in_proj_qkv", a)
    z = (a @ L.z.T).reshape(B, n, c.nv, c.dv)
    beta = torch.sigmoid(a @ L.beta.T + add("linear_attn.in_proj_b", a))
    raw_a = a @ L.alpha.T + add("linear_attn.in_proj_a", a)
    decay = torch.exp(L.ssm_a * torch.nn.functional.softplus(raw_a + L.dt_bias))
    padded = torch.cat([torch.zeros(B, c.taps - 1, qkv.shape[2], dtype=F64), qkv], 1)
    conv = sum(padded[:, j : j + n] * L.conv[:, j] for j in range(c.taps))
    x = silu(conv)
    key = c.nk * c.dk
    q = x[..., :key].reshape(B, n, c.nk, c.dk)
    k = x[..., key : 2 * key].reshape(B, n, c.nk, c.dk)
    v = x[..., 2 * key :].reshape(B, n, c.nv, c.dv)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(c.dk)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    per = c.nv // c.nk
    q, k = q.repeat_interleave(per, 2), k.repeat_interleave(per, 2)
    S = torch.zeros(B, c.nv, c.dk, c.dv, dtype=F64)
    o = torch.empty(B, n, c.nv, c.dv, dtype=F64)
    for t in range(n):
        S = S * decay[:, t][:, :, None, None]
        error = v[:, t] - torch.einsum("bhkv,bhk->bhv", S, k[:, t])
        S = S + beta[:, t][:, :, None, None] * k[:, t][:, :, :, None] * error[:, :, None, :]
        o[:, t] = torch.einsum("bhkv,bhk->bhv", S, q[:, t])
    y = (rms(o, c.eps, L.norm) * silu(z)).reshape(B, n, -1)
    return y @ L.out.T + add("linear_attn.out_proj", y)


def block(L: Layer, c: Config, x: torch.Tensor, lora=lambda _: None, streams=None) -> torch.Tensor:
    """x [B, n, H] for B streams of the same layer."""
    a = rms(x, c.eps, L.input_norm)
    x = x + (attention if L.full else gdn)(L, c, a, lora, streams)
    m = rms(x, c.eps, L.post_norm)
    up = m @ L.up.T + (0.0 if lora("mlp.up_proj") is None else lora("mlp.up_proj")(m, streams))
    h = silu(m @ L.gate.T) * up
    down = lora("mlp.down_proj")
    return x + h @ L.down.T + (0.0 if down is None else down(h, streams))


def target_nll(logits: torch.Tensor, ids: list[int]) -> np.ndarray:
    lse = torch.logsumexp(logits[:-1], -1)
    picked = logits[:-1].gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
    return (lse - picked).numpy()


def forward(gguf: GGUFFile, adapter: Adapter, ids: list[int], runs: list[tuple[int, float, str]]):
    c = Config(gguf.kv)
    w = Weights(gguf)
    x = torch.cat([w.matrix("token_embd.weight", t, t + 1) for t in ids])[None]
    print(f"embedded {len(ids)} tokens, {c.layers} layers", flush=True)
    for layer in range(adapter.begin):
        x = block(Layer(w, c, layer), c, x)
    anchor = x[0]
    print("prelude done", flush=True)
    core = {layer: Layer(w, c, layer) for layer in range(adapter.begin, adapter.end)}
    m0 = anchor[None]
    for layer in range(adapter.begin, adapter.end):
        m0 = block(core[layer], c, m0)
    print("pass 0 done", flush=True)
    # The distinct pass chains: a chain is its runs' (pi, ri) slots of passes 1..p; passes of the
    # same depth run as one batch of streams.
    chains = {(): m0[0]}
    for depth in range(1, max(T for T, _, _ in runs)):
        keys = []
        for T, _, _ in runs:
            key = tuple((adapter.slot(p - 1), adapter.slot(T - 1 - p)) for p in range(1, min(T, depth + 1)))
            if len(key) == depth and key not in chains and key not in keys:
                keys.append(key)
        if not keys:
            continue
        streams = Streams([key[-1] for key in keys], [True] * len(keys))
        previous = torch.stack([chains[key[:-1]] for key in keys])
        h = adapter.entry(anchor, previous, streams)
        for layer in range(adapter.begin, adapter.end):
            h = adapter.mix(layer, h, previous, streams)
            h = block(core[layer], c, h, lambda m, l=layer: adapter.lora(l, m), streams)
        for i, key in enumerate(keys):
            chains[key] = h[i]
        print(f"passes at depth {depth} done ({len(keys)} chains)", flush=True)
    del core
    # Each run's coda input: m_{T-1}, LoopCD-Hidden against m_{T-2} or m_0 when omega != 0.
    inputs = []
    for T, omega, reference in runs:
        key = tuple((adapter.slot(p - 1), adapter.slot(T - 1 - p)) for p in range(1, T))
        m = chains[key]
        if T > 1 and omega != 0:
            ref = chains[()] if reference == "first" else chains[key[:-1]]
            m = rms_match(m + omega * (m - ref), m)
        inputs.append(m)
    x = torch.stack(inputs)
    coda = Streams([None] * len(runs), [T > 1 for T, _, _ in runs])
    for layer in range(adapter.end, c.layers):
        x = block(Layer(w, c, layer), c, x, lambda m, l=layer: adapter.lora(l, m), coda)
    print("coda done", flush=True)
    head = "output.weight" if w.has("output.weight") else "token_embd.weight"
    normed = rms(x, c.eps, w.vector("output_norm.weight"))
    vocabulary = int(gguf.info(head).shape[0])
    logits = torch.empty(len(runs), len(ids), vocabulary, dtype=F64)
    for begin in range(0, vocabulary, 16384):
        end = min(begin + 16384, vocabulary)
        logits[..., begin:end] = normed @ w.matrix(head, begin, end).T
    return [(target_nll(logits[i], ids), logits[i].argmax(-1).numpy()) for i in range(len(runs))]


def parse_run(text: str) -> tuple[int, float, str]:
    parts = text.split(":")
    T = int(parts[0])
    omega = float(parts[1]) if len(parts) > 1 else 0.0
    reference = parts[2] if len(parts) > 2 else "prev"
    if T < 1 or reference not in ("prev", "first"):
        raise ValueError(f"bad --run {text!r}")
    return T, omega, reference


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-config", required=True)
    parser.add_argument("--tokens", required=True, help="JSON list of token ids")
    parser.add_argument("--run", action="append", default=None, help="T[:omega[:prev|first]]")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    ids = json.loads(Path(args.tokens).read_text())
    runs = [parse_run(r) for r in (args.run or ["1"])]
    adapter = Adapter(args.adapter, args.adapter_config)
    with GGUFFile(args.gguf) as gguf:
        results = forward(gguf, adapter, ids, runs)
    saved = {}
    for (T, omega, reference), (nll, argmax) in zip(runs, results):
        name = f"T{T}_omega{omega:g}_{reference}"
        print(f"{name}: total nll {nll.sum():.6f} over {len(nll)} targets, mean {nll.mean():.6f}")
        saved[name + "_nll"], saved[name + "_argmax"] = nll, argmax
    if args.out:
        np.savez(args.out, **saved)


if __name__ == "__main__":
    main()
