"""FP64 reference forward of Qwen3.8-Flash-Next or Qwen4-35B-A3B with a recurrent-depth loop adapter.

An independent transcription of jasontitus/loopedqwen-next's looped forward
(`LoopedQwen4Exp.forward_from_anchor` and loop_math.py's `FourStreamWorkspaceEntry`,
`GroupedCrossPassMixer`, `HorizonLoRALinear`, `LoRARouterWrapper` and `apply_loop_cd_hidden`, at
8288d80) over tools/reference/qwen4_exp.py's blocks, for golden values. Every value is FP64 over
the checkpoint's BF16 weights and the adapter's FP32 tensors, read here from the author's files
(alesha-pro's version 3 or loopedqwen-next's version 1), not from a converted artifact.

The loop with T passes over a contiguous range of source layers, which starts from the embedding
as a qualification slice does: the layers before the core give `anchor` (a stack of S streams by
H); pass 0 runs the core [core_start, core_end) unchanged and gives s_0. Pass p >= 1 enters with

    x = anchor + tanh(g_s) (s_hat - anchor) + g_m B (A [n_s(s_{p-1}); n_a(anchor)])

per stream, n_* RMS norms over H with their gains, s_hat = n_s(s_{p-1}) times the anchor's RMS
(mul_ref_rms) or n_s(s_{p-1}) scaled to the anchor's RMS (rms_match); the gates are base + pass
row + remaining row. Before each mixer layer of the core the stack becomes
x + dkappa x + gamma B (A n(m)), m the previous pass's core exit (core_exit) or the stack that
entered this mixer layer in the previous pass (layer_tap). An adapter with `delta_rms_match`
(Looped Qwen4-35B-A3B) scales each delta to the value it updates, per stream: the entry adds
tanh(g_m) d rms(anchor) / rms(d), d its low-rank delta, and a mixer gives
x + tanh(dkappa) x + tanh(gamma) d rms(x) / rms(d). The core's projections then add
(alpha / r) B ((A x) (1 + pass + remaining)); pass row min(p - 1, slots - 1, trained - 2),
remaining row min(T - 1 - p, ...). The router's update adds to its logits before the softmax.
With T > 1 the coda's updates (ungated) apply to the layers [core_end, core_end + coda); LoopCD
before the coda: m + omega (m - ref), RMS-matched to m over the stack (global) or per stream, ref
s_{T-2} (prev) or s_0 (first). T = 1 is the base model.

    python -m tools.reference.qwen4_exp_loop --checkpoint SLICE --layers 2..6 \\
        --adapter sliced.safetensors --tokens ids.json --run 1 --run 2 --run 3:0.15:prev \\
        [--out reference.npz]

`ids.json` is a JSON list of token ids; the adapter's metadata is the .json of the same name. Each
`--run T[:omega[:prev|first]]` prints the mean NLL of its targets (token i + 1 given tokens 0..i)
and `--out` keeps every run's per-target NLL, argmax and final logits.

    python -m tools.reference.qwen4_exp_loop remap --adapter ckpt_final.safetensors \\
        --core 3..5 --coda 1 --map 3=19,4=20,5=32 --out sliced.safetensors

writes an adapter for a slice: its layer L takes the update tensors of the source adapter's layer
map[L] (a mixer only where the source layer has one), with the entry unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tools.reference.qwen4_exp import (F64, PREFIX, Checkpoint, NgramTable, gdn, hc_read,
                                       hc_write, moe, ple, qsa)

EPS = 1e-6  # loop_math.RMS_EPS


class LoopAdapter:
    """The author's tensors with the metadata's choices, defaults as loopedqwen-next reads them."""

    def __init__(self, path: Path, metadata: dict):
        self.file = safe_open(str(path), framework="pt")
        self.names = set(self.file.keys())
        lc = metadata["loop_config"]
        self.v1 = any(n.startswith("cross_pass_mixers.") for n in self.names)
        v3 = not self.v1 or bool(metadata.get("version") == 3 or "router_lora_rank" in lc
                                 or "lora_moe_router" in lc
                                 or (lc.get("mode") == "gated_workspace"
                                     and "mixer_layers" not in lc))
        self.core = (int(lc.get("core_start", 16)), int(lc.get("core_end", 32)))
        if self.v1:
            self.mixers = sorted({int(n.split(".")[1]) for n in self.names
                                  if n.startswith("cross_pass_mixers.")})
        else:
            self.mixers = sorted({self.core[0] + int(n.split(".")[1]) for n in self.names
                                  if n.startswith("core_steps.") and ".mixer." in n})
        self.coda = int(lc.get("coda_lora_layers", 8 if v3 else 16))
        self.alpha = float(lc.get("lora_alpha", 32.0))
        self.mixer_source = lc.get("mixer_source", "core_exit" if v3 else "layer_tap")
        self.s_hat = lc.get("s_hat_mode", "mul_ref_rms" if v3 else "rms_match")
        self.cd_scope = lc.get("loop_cd_rms_mode", "global" if v3 else "per_stream")
        self.cd_rms_match = bool(lc.get("loop_cd_rms_match", True))
        self.delta_match = bool(lc.get("delta_rms_match", False))
        self.max_passes = int(lc.get("max_passes", 8))
        trained = lc.get("max_trained_passes")
        if trained is None:
            tmax = metadata.get("T_max", lc.get("T_max", lc.get("t_max")))
            trained = (self.max_passes + 1 if tmax is None else tmax) if v3 else 4
        self.trained = int(trained)
        self.cd_reference = lc.get("loop_cd_ref", "prev" if v3 else "first")
        shape = self.file.get_slice("workspace_entry.norm_s.weight").get_shape()
        self.width = math.prod(shape)

    def has(self, name):
        return name in self.names

    def tensor(self, name) -> torch.Tensor:
        return self.file.get_tensor(name).to(F64)

    def stack_vector(self, name, streams) -> torch.Tensor:
        """A [S, H] vector (or [slots, S, H] table) from either layout."""
        value = self.tensor(name)
        return value.reshape(*value.shape[:-2 if self.v1 else -1], streams, -1)

    def gain(self, name, streams) -> torch.Tensor:
        value = self.stack_vector(name, streams)
        return 1.0 + value if self.v1 else value

    def slot(self, index: int) -> int:
        """loop_math.clamp_pass_slot with max_extra_passes slots and the trained cap."""
        return max(0, min(index, self.max_passes - 2, self.trained - 2))

    def prefix(self, layer: int) -> str:
        if self.v1:
            return f"layers.{layer}."
        if self.core[0] <= layer < self.core[1]:
            return f"core_steps.{layer - self.core[0]}.layer."
        return f"coda.{layer - self.core[1]}."

    def mixer_prefix(self, layer: int) -> str:
        if self.v1:
            return f"cross_pass_mixers.{layer}."
        return f"core_steps.{layer - self.core[0]}.mixer."

    def lora(self, layer: int, gates: tuple[int, int] | None):
        """The update hook of `layer`: gated by (pass row, remaining row) in the core."""
        prefix = self.prefix(layer)

        def apply(module, x):
            base = prefix + module + (".lora_proj." if self.v1 and module == "mlp.gate" else ".")
            if not self.has(base + "lora_a"):
                return None
            a, b = self.tensor(base + "lora_a"), self.tensor(base + "lora_b")
            rank = min(a.shape[0], a.shape[1], b.shape[0])
            h = x @ a.T
            if gates is not None and self.has(base + "pass_delta"):
                h = h * (1.0 + self.tensor(base + "pass_delta")[gates[0]]
                         + self.tensor(base + "rem_delta")[gates[1]])
            return (h @ b.T) * (self.alpha / rank)

        return apply


def rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((x * x).mean(-1, keepdim=True) + EPS)


def entry(adapter: LoopAdapter, anchor, state, gates):
    """FourStreamWorkspaceEntry: anchor and state (T, S, H)."""
    streams = anchor.shape[1]
    w = "workspace_entry."
    ns = state / rms(state) * adapter.gain(w + "norm_s.weight", streams)
    na = anchor / rms(anchor) * adapter.gain(w + "norm_a.weight", streams)
    if adapter.s_hat == "mul_ref_rms":
        s_hat = ns * rms(anchor)
    else:
        s_hat = ns * (rms(anchor) / rms(ns))
    gs, gm = (adapter.stack_vector(w + f"g_{g}_base", streams)
              + adapter.stack_vector(w + f"g_{g}_pass", streams)[gates[0]]
              + adapter.stack_vector(w + f"g_{g}_rem", streams)[gates[1]]
              for g in ("state", "mix"))
    flat = torch.cat([ns.flatten(1), na.flatten(1)], dim=1)
    delta = ((flat @ adapter.tensor(w + "entry_a").T)
             @ adapter.tensor(w + "entry_b").T).view_as(anchor)
    if adapter.delta_match:
        return (anchor + torch.tanh(gs) * (s_hat - anchor)
                + torch.tanh(gm) * (delta * (rms(anchor) / rms(delta))))
    return anchor + torch.tanh(gs) * (s_hat - anchor) + gm * delta


def mixer(adapter: LoopAdapter, layer, x, source, gates):
    """GroupedCrossPassMixer: x and source (T, S, H)."""
    streams = x.shape[1]
    p = adapter.mixer_prefix(layer)
    u = (source / rms(source) * adapter.gain(p + "norm.weight", streams)).flatten(1)
    delta = ((u @ adapter.tensor(p + "mix_a").T) @ adapter.tensor(p + "mix_b").T).view_as(x)
    g = (adapter.stack_vector(p + "gamma", streams)
         + adapter.stack_vector(p + "gamma_pass", streams)[gates[0]]
         + adapter.stack_vector(p + "gamma_rem", streams)[gates[1]])
    dk = (adapter.stack_vector(p + "delta_kappa", streams)
          + adapter.stack_vector(p + "dkappa_pass", streams)[gates[0]]
          + adapter.stack_vector(p + "dkappa_rem", streams)[gates[1]])
    if adapter.delta_match:
        return x + torch.tanh(dk) * x + torch.tanh(g) * (delta * (rms(x) / rms(delta)))
    return x + dk * x + g * delta


def loop_cd(adapter: LoopAdapter, m, ref, omega):
    """apply_loop_cd_hidden over (T, S, H)."""
    if omega == 0.0:
        return m
    if adapter.cd_scope == "global":
        mf, rf = m.flatten(1), ref.flatten(1)
        out = mf + omega * (mf - rf)
        if adapter.cd_rms_match:
            out = out * (rms(mf) / rms(out))
        return out.view_as(m)
    out = m + omega * (m - ref)
    return out * (rms(m) / rms(out)) if adapter.cd_rms_match else out


def block(ckpt: Checkpoint, layer: int, R, tokens, lora=None):
    """One layer over the whole sequence from position 0, with fresh state (one visit)."""
    cfg = ckpt.config
    eps = float(cfg["rms_norm_eps"])
    hc, h = R.shape[1], R.shape[2]
    if layer in [i - 1 for i in cfg["ple_layer_ids"]]:
        R = ple(ckpt, layer, R, tokens, int(cfg["eos_token_id"]), NgramTable(ckpt, layer), eps,
                {"history": torch.zeros(9, hc * h, dtype=F64)})
    a, w1 = hc_read(ckpt, f"{PREFIX}layers.{layer}.attn_hyper_connection.", R, eps)
    if cfg["layer_types"][layer] == "linear_attention":
        nv, dk, dv = (int(cfg[k]) for k in ("linear_num_value_heads", "linear_key_head_dim",
                                             "linear_value_head_dim"))
        channels = 2 * int(cfg["linear_num_key_heads"]) * dk + nv * dv
        state = {"conv": torch.zeros(int(cfg["linear_conv_kernel_dim"]) - 1, channels, dtype=F64),
                 "recurrent": torch.zeros(nv, dk, dv, dtype=F64)}
        y = gdn(ckpt, layer, a, eps, state, lora)
    else:
        y = qsa(ckpt, layer, a, 0, eps, {"k": [], "v": [], "index_keys": [], "pooled": []}, lora)
    R = hc_write(R, y, w1)
    m, w2 = hc_read(ckpt, f"{PREFIX}layers.{layer}.mlp_hyper_connection.", R, eps)
    return hc_write(R, moe(ckpt, layer, m, lora), w2)


class Runs:
    """The forward's shared parts: the prelude, then pass p of every run with T > p."""

    def __init__(self, ckpt: Checkpoint, adapter: LoopAdapter, tokens: list[int], layers: range):
        self.ckpt, self.adapter, self.tokens, self.layers = ckpt, adapter, tokens, layers
        begin, end = adapter.core
        if not layers.start < begin < end <= end + adapter.coda <= layers.stop:
            raise ValueError("the slice must hold a prelude, the core and the coda's layers")
        cfg = ckpt.config
        hc = int(cfg["hc_count"])
        embed = ckpt.tensor(PREFIX + "embed_tokens.weight")[tokens]
        R = embed[:, None, :].repeat(1, hc, 1)
        for layer in range(layers.start, begin):
            R = block(ckpt, layer, R, tokens)
        self.anchor = R

    def run(self, passes: int, omega: float, reference: str) -> torch.Tensor:
        """The final logits (T tokens, vocab) of `passes` passes."""
        a, ckpt, tokens = self.adapter, self.ckpt, self.tokens
        begin, end = a.core
        mixers = set(a.mixers)
        taps = {}
        h = self.anchor
        for layer in range(begin, end):
            if a.mixer_source == "layer_tap" and layer in mixers and passes > 1:
                taps[layer] = h
            h = block(ckpt, layer, h, tokens)
        first = state = h
        penultimate = first
        for p in range(1, passes):
            if p == passes - 1:
                penultimate = state
            gates = (a.slot(p - 1), a.slot(passes - 1 - p))
            h = entry(a, self.anchor, state, gates)
            following = {}
            for layer in range(begin, end):
                if layer in mixers:
                    source = state if a.mixer_source == "core_exit" else taps[layer]
                    if a.mixer_source == "layer_tap" and p < passes - 1:
                        following[layer] = h
                    h = mixer(a, layer, h, source, gates)
                h = block(ckpt, layer, h, tokens, a.lora(layer, gates))
            taps, state = following, h
        if passes > 1:
            h = loop_cd(a, state, first if reference == "first" else penultimate, omega)
        for layer in range(end, self.layers.stop):
            coda = passes > 1 and layer < end + a.coda
            h = block(ckpt, layer, h, tokens, a.lora(layer, None) if coda else None)
        eps = float(ckpt.config["rms_norm_eps"])
        final, _ = hc_read(ckpt, PREFIX + "hyper_connection_mixer.", h, eps)
        return final @ ckpt.tensor("lm_head.weight").T


def parse_run(text: str) -> tuple[int, float, str]:
    fields = text.split(":")
    passes = int(fields[0])
    omega = float(fields[1]) if len(fields) > 1 else 0.0
    reference = fields[2] if len(fields) > 2 else ""
    if passes < 1 or reference not in ("", "prev", "first") or len(fields) > 3:
        raise ValueError(f"--run {text}: T[:omega[:prev|first]]")
    return passes, omega, reference


def remap(args) -> None:
    """A slice's adapter from a source adapter: layer L takes map[L]'s update tensors."""
    source = safe_open(str(args.adapter), framework="pt")
    metadata = json.loads(args.adapter.with_suffix(".json").read_text())
    names = list(source.keys())
    v1 = any(n.startswith("cross_pass_mixers.") for n in names)
    lc = metadata["loop_config"]
    old_begin, old_end = int(lc.get("core_start", 16)), int(lc.get("core_end", 32))
    begin, end = map(int, args.core.split(".."))
    mapping = dict(tuple(map(int, item.split("="))) for item in args.map.split(","))

    def old_prefix(layer, kind):
        if v1:
            return f"cross_pass_mixers.{layer}." if kind == "mixer" else f"layers.{layer}."
        if old_begin <= layer < old_end:
            return f"core_steps.{layer - old_begin}." + ("mixer." if kind == "mixer" else "layer.")
        return f"coda.{layer - old_end}."

    def new_prefix(layer, kind):
        if v1:
            return f"cross_pass_mixers.{layer}." if kind == "mixer" else f"layers.{layer}."
        if begin <= layer < end:
            return f"core_steps.{layer - begin}." + ("mixer." if kind == "mixer" else "layer.")
        return f"coda.{layer - end}."

    out = {n: source.get_tensor(n) for n in names if n.startswith("workspace_entry.")}
    mixers = []
    for layer, old in sorted(mapping.items()):
        for kind in ("mixer", "layer"):
            if kind == "mixer" and not begin <= layer < end:
                continue
            o, n = old_prefix(old, kind), new_prefix(layer, kind)
            found = [name for name in names if name.startswith(o)]
            if kind == "mixer" and found:
                mixers.append(layer)
            for name in found:
                value = source.get_tensor(name)
                if not begin <= layer < end and name.endswith(("pass_delta", "rem_delta")):
                    continue
                out[n + name[len(o):]] = value
    lc = dict(lc, core_start=begin, core_end=end, coda_lora_layers=args.coda)
    if v1 or "mixer_layers" in lc:
        lc["mixer_layers"] = mixers
    save_file(out, str(args.out))
    args.out.with_suffix(".json").write_text(json.dumps(dict(metadata, loop_config=lc), indent=1))
    print(f"wrote {args.out}: {len(out)} tensors, mixers {mixers}")


def main(argv=None) -> None:
    if argv is None:
        import sys
        argv = sys.argv[1:]
    if argv[:1] == ["remap"]:
        parser = argparse.ArgumentParser(description="a slice's adapter")
        parser.add_argument("--adapter", required=True, type=Path)
        parser.add_argument("--core", required=True, help="the slice adapter's core, A..B")
        parser.add_argument("--coda", required=True, type=int)
        parser.add_argument("--map", required=True, help="L=SOURCE_LAYER,...")
        parser.add_argument("--out", required=True, type=Path)
        remap(parser.parse_args(argv[1:]))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--layers", required=True, help="source layers A..B (B excluded)")
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    ckpt = Checkpoint(args.checkpoint)
    adapter = LoopAdapter(args.adapter, json.loads(args.adapter.with_suffix(".json").read_text()))
    tokens = json.loads(args.tokens.read_text())
    first, last = map(int, args.layers.split(".."))
    runs = Runs(ckpt, adapter, tokens, range(first, last))
    results = {}
    for text in args.run or ["1"]:
        passes, omega, reference = parse_run(text)
        logits = runs.run(passes, omega, reference or adapter.cd_reference)
        logp = torch.log_softmax(logits[:-1], dim=-1)
        nll = -logp[torch.arange(len(tokens) - 1), torch.tensor(tokens[1:])]
        print(f"T={passes} omega={omega} ref={reference or adapter.cd_reference}: "
              f"mean NLL {float(nll.mean()):.6f} over {len(nll)} targets", flush=True)
        key = text.replace(":", "_").replace(".", "p")
        results[f"nll_{key}"] = nll.numpy()
        results[f"argmax_{key}"] = logits.argmax(-1).numpy()
        results[f"logits_{key}"] = logits.to(torch.float32).numpy()
    if args.out is not None:
        np.savez(args.out, **results)


if __name__ == "__main__":
    main()
