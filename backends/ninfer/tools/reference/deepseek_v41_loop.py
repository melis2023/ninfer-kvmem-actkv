"""FP64 reference forward of DeepSeek-V4.1-Flash with a recurrent-depth loop adapter.

An independent transcription of the looped forward of Jason Titus's Looped DeepSeek-V4.1-Flash
(sliderforthewin/Looped-DeepSeek-V4.1-Flash, its vLLM plugin `vllm_loop/dsv41_loop`: plugin.py
`run_looped_layers`, math_ops.py `entry_apply`, `loop_cd`, `lora_delta` and
`grouped_wo_a_lora_delta`) over tools/reference/deepseek_v41.py's blocks, for golden values. Every
value is FP64 over the GGUF's exactly decoded blocks and the adapter's FP32 tensors, read here from
the release's export directory (`loop.json`, `entry.safetensors`, `core/`, `coda/`), not from a
converted artifact:

- the blocks before the core give the anchor streams `a`, and the last of them the anchor's FFN
  pre mix (the collapse weights the next block's attention reads);
- pass 0 runs the core [core_start, core_end) unchanged and leaves s_0;
- pass p >= 1 enters with entry(a, s_{p-1}) and the anchor's pre mix: per stream, with
  rms(x) = sqrt(mean(x^2) + 1e-6) over the stream's values, ns = s / rms(s), na = a / rms(a),
  s_hat = ns rms(a) / rms(ns), out = a + tanh(gs) (s_hat - a) + gm ([ns; na] A) B, the gates and
  projection of entry slot min(p, P - 1) (P the trained passes); its core blocks add
  (alpha / r) (x A) B to the projections wq_a, wkv (before their norms), wq_b, each group of wo_a,
  wo_b and the shared expert's w1, w3 and w2, each of its own input; every pass's window
  attention reads its own pass's latents, and each index source selects from its own query;
- LoopCD-Hidden (omega != 0, T >= 2): s_{T-1} + omega (s_{T-1} - r), r = s_{T-2} (prev) or s_0
  (first), RMS-matched to s_{T-1} per token and stream;
- the coda blocks [core_end, core_end + coda) add their updates when T > 1; the head reads the
  streams collapsed with the last block's pre mix. T = 1 is the base model.

The adapters of DeepSeek-V4.1-Flash-1214 (0xMagnus's and sliderforthewin's, whose plugin is
`vllm_loop_next/dsv41_loop`) add:

- gates by the passes left: entry p adds `entry.horizon.p<q>_r<left>` (one value per stream) to gs
  and gm, left = min(T - 1 - p, P - 1 - q), the row for 0 passes left where that one is absent
  (math_ops.py `resolve_entry_gates`);
- the halting head (`halt_head.safetensors`, a run's fourth field, the probability tau; 0 or
  absent: off): after pass p < T - 1, from the head's first pass on (`min_depth`), with c = sum_s
  v[s] s_p[s], v = softmax(stream_w) or stream_w itself (`halt_head.json` `stream_softmax`), a
  token whose sigmoid(w . c / rms(c) + b) reaches tau keeps that pass's exit and pre mix, LoopCD
  against the pass before it from the second pass on, and runs the coda without the adapter's
  updates when it halted after the first (phase_gate.py `update_core_exit_state`,
  `finalize_core_exit`). Every token still runs every pass, as the release's captured graphs do.

    python -m tools.reference.deepseek_v41_loop --gguf DeepSeek-V4.1-Flash-1017-IQ1_M-00001-of-00004.gguf \\
        (--engram DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf | --no-engram) \\
        --adapter Looped-DeepSeek-V4.1-Flash --tokens ids.json \\
        --run 1 --run 2 --run 2:0.3 --run 3:0.3:first --run 3:0.3:prev:0.5 [--threads 16] [--out reference.npz]

`ids.json` is a JSON list of token ids. Each `--run T[:omega[:prev|first[:tau]]]` prints the NLL of
every target (token i + 1 given tokens 0..i) and their mean; the runs share the blocks they have in
common (the prelude, the passes). `--out` keeps every run's per-target NLL, argmax and logits.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from tools.convert.deepseek_v41 import GGUFShards
from tools.convert.sources.gguf import GGUFFile

from .deepseek_v41 import Context, block, head
from .gemma4 import target_nll

EPS = 1e-6  # math_ops.ENTRY_EPS


class LoopExport:
    """The release's export: the core and coda layers, the trained passes, the entries and each
    layer's updates in the trainer's layout (A [in, r], B [r, out]) with scale alpha / r."""

    TARGETS = {"wq_a": "attn.linears.wq_a", "wkv": "attn.linears.wkv",
               "wq_b": "attn.linears.wq_b", "wo_b": "attn.linears.wo_b",
               "shexp_w1": "ffn.shared_experts.w1", "shexp_w3": "ffn.shared_experts.w3",
               "shexp_w2": "ffn.shared_experts.w2"}

    def __init__(self, root: Path):
        meta = json.loads((root / "loop.json").read_text())
        if meta.get("format") != "sushi-dsv41-loop-v1":
            raise ValueError(f"{root}: not a sushi-dsv41-loop-v1 export")
        self.core = (int(meta["core"][0]), int(meta["core"][1]))
        self.coda = [int(layer) for layer in meta.get("coda", [])]
        self.passes = int(meta["passes"])
        entry = load_file(str(root / "entry.safetensors"))
        self.entries = {q: tuple(entry[f"entry.p{q}.{f}"].astype(np.float64)
                                 for f in ("gs", "gm", "a", "b"))
                        for q in range(1, self.passes)}
        self.horizon = {name.removeprefix("entry.horizon."): value.astype(np.float64)
                        for name, value in entry.items() if name.startswith("entry.horizon.")}
        head = root / "halt_head.safetensors"
        self.halt = _halt_head(head) if head.is_file() else None
        self.layers: dict[int, dict] = {}
        for region in ("core", "coda"):
            directory = root / region
            if not (directory / "adapter_config.json").is_file():
                continue
            config = json.loads((directory / "adapter_config.json").read_text())
            scale = float(config["alpha"]) / float(config["rank"])
            tensors = load_file(str(directory / "adapter.safetensors"))
            groups = int(config.get("wo_a_groups", 0))
            for layer in config["adapter_layers"]:
                lora: dict = {}
                for target in config["targets"]:
                    if target == "wo_a":
                        lora["wo_a"] = [
                            (tensors[f"blocks.{layer}.attn.linears.wo_a.g{g}.lora_a"].astype(np.float64),
                             tensors[f"blocks.{layer}.attn.linears.wo_a.g{g}.lora_b"].astype(np.float64),
                             scale) for g in range(groups)]
                        continue
                    key = f"blocks.{layer}.{self.TARGETS[target]}"
                    lora[target] = (tensors[key + ".lora_a"].astype(np.float64),
                                    tensors[key + ".lora_b"].astype(np.float64), scale)
                self.layers[int(layer)] = lora

    def entry(self, p: int, t: int):
        """Pass p's entry in a run of t passes."""
        q = min(p, self.passes - 1)
        gs, gm, a, b = self.entries[q]
        left = min(t - 1 - p, self.passes - 1 - q)
        for row in (left, 0):
            if f"p{q}_r{row}.gs" in self.horizon:
                gs = gs + self.horizon[f"p{q}_r{row}.gs"]
                gm = gm + self.horizon[f"p{q}_r{row}.gm"]
                break
        return gs, gm, a, b


def _halt_head(path: Path) -> tuple[np.ndarray, np.ndarray, float, int]:
    """(w, the streams' weights, b, min_depth) of the head's BF16 or F32 tensors, in FP64."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    values = {}
    for name, info in json.loads(raw[8:8 + size]).items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        data = raw[8 + size + begin:8 + size + end]
        if info["dtype"] == "BF16":
            value = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F32":
            value = np.frombuffer(data, "<f4")
        else:
            raise ValueError(f"{path}: {name} is {info['dtype']}")
        values[name] = value.astype(np.float64).reshape(info["shape"])
    form = path.with_suffix(".json")
    form = json.loads(form.read_text()) if form.is_file() else {}
    weights = values["stream_w"]
    if form.get("stream_softmax", True):
        weights = np.exp(weights - weights.max())
        weights /= weights.sum()
    return values["w_halt"], weights, float(values["b_halt"][0]), form.get("min_depth", 1)


def halt_probability(state: np.ndarray, head) -> np.ndarray:
    """Each token's halting probability [n] from [n, hc, D] streams."""
    w, streams, b, _ = head
    c = np.einsum("nsd,s->nd", state, streams)
    return 1.0 / (1.0 + np.exp(-((c / rms(c)) @ w + b)))


def rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt((x * x).mean(-1, keepdims=True) + EPS)


def entry(anchor: np.ndarray, state: np.ndarray, weights) -> np.ndarray:
    """math_ops.entry_apply over [n, hc, D] streams, in FP64."""
    gs, gm, a, b = weights
    ns = state / rms(state)
    na = anchor / rms(anchor)
    s_hat = ns * (rms(anchor) / rms(ns))
    delta = (np.concatenate([ns, na], -1) @ a) @ b
    return anchor + np.tanh(gs) * (s_hat - anchor) + gm * delta


def loop_cd(final: np.ndarray, ref: np.ndarray, omega: float) -> np.ndarray:
    """math_ops.loop_cd: RMS-matched per token and stream."""
    pushed = final + omega * (final - ref)
    return pushed * (rms(final) / rms(pushed))


def parse_run(text: str) -> tuple[int, float, str, float]:
    parts = text.split(":")
    passes = int(parts[0])
    omega = float(parts[1]) if len(parts) > 1 else 0.0
    reference = parts[2] if len(parts) > 2 else "prev"
    tau = float(parts[3]) if len(parts) > 3 else 0.0
    if passes < 1 or reference not in ("prev", "first") or len(parts) > 4 or not 0 <= tau < 1:
        raise argparse.ArgumentTypeError(f"--run {text}: T[:omega[:prev|first[:tau]]]")
    return passes, omega, reference, tau


def looped(ctx: Context, export: LoopExport, runs: list[tuple], depths: dict | None = None) -> dict:
    """Every run's logits, the passes they share computed once; `depths` receives each run's passes
    a token kept."""
    begin, end = export.core
    x, h, pre = ctx.embed()
    for il in range(begin):
        h, pre = block(ctx, il, h, pre)
    anchor, anchor_pre, anchor_shared = h, pre, copy.deepcopy(ctx.shared)
    # Each chain's exits, last pre mixes and shared states: one for every pass count, or without a
    # horizon one that every run reads the passes it needs of.
    chains: dict[int, tuple[list, list, list]] = {}

    def chain(t: int):
        key = t if export.horizon else max(run[0] for run in runs)
        if key in chains:
            return chains[key]
        states, pres, shared = chains.setdefault(key, ([], [], []))
        for p in range(key):
            ctx.shared = copy.deepcopy(anchor_shared)
            s = anchor if p == 0 else entry(anchor, states[-1], export.entry(p, key))
            q = anchor_pre
            for il in range(begin, end):
                s, q = block(ctx, il, s, q, lora=export.layers.get(il) if p > 0 else None)
            states.append(s)
            pres.append(q)
            shared.append(copy.deepcopy(ctx.shared))
        return chains[key]

    out = {}
    for run in runs:
        t, omega, reference = run[:3]
        tau = run[3] if len(run) > 3 else 0.0
        if tau > 0 and export.halt is None:
            raise ValueError("a halting run needs the export's halt_head.safetensors")
        states, pres, shared = chain(t)
        n = anchor.shape[0]
        depth = np.full(n, t)
        if tau > 0:
            for p in reversed(range(export.halt[3] - 1, t - 1)):
                depth[halt_probability(states[p], export.halt) >= tau] = p + 1
        h, q = np.empty_like(states[0]), np.empty_like(pres[0])
        for d in range(1, t + 1):
            exit_state = states[d - 1]
            if d >= 2 and omega != 0.0:
                exit_state = loop_cd(exit_state, states[d - 2] if reference == "prev" else states[0],
                                     omega)
            h[depth == d], q[depth == d] = exit_state[depth == d], pres[d - 1][depth == d]
        ctx.shared = copy.deepcopy(shared[t - 1])
        for il in range(end, ctx.blocks):
            lora = export.layers.get(il) if t > 1 and il in export.coda else None
            h, q = block(ctx, il, h, q, lora=_masked(lora, depth >= 2))
        _, logits = head(ctx, h, q)
        out[run] = logits
        if depths is not None:
            depths[run] = depth
    return out


def _masked(lora: dict | None, rows: np.ndarray) -> dict | None:
    """The updates of a layer for the tokens `rows` selects: their scale per token."""
    if lora is None or rows.all():
        return lora
    scale = rows.astype(np.float64)[:, None]
    return {site: [(a, b, s * scale) for a, b, s in value] if site == "wo_a" else
            (value[0], value[1], value[2] * scale) for site, value in lora.items()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gguf", required=True, type=Path, help="the first shard of the model")
    parser.add_argument("--engram", type=Path, help="the Engram tables' GGUF")
    parser.add_argument("--no-engram", action="store_true",
                        help="run without the Engram (as the engine's --no-ngram-table does)")
    parser.add_argument("--adapter", required=True, type=Path, help="the release's export directory")
    parser.add_argument("--tokens", required=True, type=Path, help="JSON list of token ids")
    parser.add_argument("--run", action="append", type=parse_run, required=True,
                        help="T[:omega[:prev|first[:tau]]]: passes, LoopCD and the halting probability")
    parser.add_argument("--threads", type=int, default=1, help="experts decoded at once")
    parser.add_argument("--out", type=Path, default=None, help="write the runs to this .npz")
    args = parser.parse_args(argv)
    if (args.engram is None) != args.no_engram:
        parser.error("give --engram TABLE.gguf or --no-engram")
    ids = json.loads(args.tokens.read_text())
    export = LoopExport(args.adapter)
    with GGUFShards(args.gguf) as gguf:
        table = None if args.no_engram else GGUFFile(args.engram)
        ctx = Context(gguf, table, ids, args.threads)
        depths: dict = {}
        results = looped(ctx, export, args.run, depths)
    saved = {}
    for run, logits in results.items():
        t, omega, reference, tau = run
        name = f"T{t}" + (f"-cd{omega:g}-{reference}" if t >= 2 and omega != 0.0 else "")
        if tau > 0:
            name += f"-halt{tau:g}"
            print(f"{name} passes kept {depths[run].tolist()}")
            saved[name + "-depth"] = depths[run]
        nll = target_nll(logits, ids)
        for i, value in enumerate(nll):
            print(f"{name} target {i + 1} (token {ids[i + 1]}): nll {value:.6f} "
                  f"argmax {int(np.argmax(logits[i]))}")
        print(f"{name} mean nll {nll.mean():.6f} over {len(nll)} targets", flush=True)
        saved[name + "-nll"] = nll
        saved[name + "-argmax"] = np.argmax(logits, -1)
        saved[name + "-logits"] = logits.astype(np.float32)
    if args.out is not None:
        np.savez(args.out, **saved)


if __name__ == "__main__":
    main()
