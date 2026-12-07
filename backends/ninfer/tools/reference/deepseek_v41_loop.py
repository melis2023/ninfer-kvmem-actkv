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

    python -m tools.reference.deepseek_v41_loop --gguf DeepSeek-V4.1-Flash-1017-IQ1_M-00001-of-00004.gguf \\
        (--engram DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf | --no-engram) \\
        --adapter Looped-DeepSeek-V4.1-Flash --tokens ids.json \\
        --run 1 --run 2 --run 2:0.3 --run 3:0.3:first [--threads 16] [--out reference.npz]

`ids.json` is a JSON list of token ids. Each `--run T[:omega[:prev|first]]` prints the NLL of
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

    def entry(self, p: int):
        return self.entries[min(p, self.passes - 1)]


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


def parse_run(text: str) -> tuple[int, float, str]:
    parts = text.split(":")
    passes = int(parts[0])
    omega = float(parts[1]) if len(parts) > 1 else 0.0
    reference = parts[2] if len(parts) > 2 else "prev"
    if passes < 1 or reference not in ("prev", "first") or len(parts) > 3:
        raise argparse.ArgumentTypeError(f"--run {text}: T[:omega[:prev|first]]")
    return passes, omega, reference


def looped(ctx: Context, export: LoopExport, runs: list[tuple[int, float, str]]) -> dict:
    """Every run's logits, the passes they share computed once."""
    begin, end = export.core
    x, h, pre = ctx.embed()
    for il in range(begin):
        h, pre = block(ctx, il, h, pre)
    anchor, anchor_pre, anchor_shared = h, pre, copy.deepcopy(ctx.shared)
    passes = max(t for t, _, _ in runs)
    states, pres, shared = [], [], []  # each pass's exit, its last pre mix and the shared state
    for p in range(passes):
        ctx.shared = copy.deepcopy(anchor_shared)
        s = anchor if p == 0 else entry(anchor, states[-1], export.entry(p))
        q = anchor_pre
        for il in range(begin, end):
            s, q = block(ctx, il, s, q, lora=export.layers.get(il) if p > 0 else None)
        states.append(s)
        pres.append(q)
        shared.append(copy.deepcopy(ctx.shared))
    out = {}
    for t, omega, reference in runs:
        h, q = states[t - 1], pres[t - 1]
        if t >= 2 and omega != 0.0:
            h = loop_cd(h, states[t - 2] if reference == "prev" else states[0], omega)
        ctx.shared = copy.deepcopy(shared[t - 1])
        for il in range(end, ctx.blocks):
            lora = export.layers.get(il) if t > 1 and il in export.coda else None
            h, q = block(ctx, il, h, q, lora=lora)
        _, logits = head(ctx, h, q)
        out[(t, omega, reference)] = logits
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gguf", required=True, type=Path, help="the first shard of the model")
    parser.add_argument("--engram", type=Path, help="the Engram tables' GGUF")
    parser.add_argument("--no-engram", action="store_true",
                        help="run without the Engram (as the engine's --no-ngram-table does)")
    parser.add_argument("--adapter", required=True, type=Path, help="the release's export directory")
    parser.add_argument("--tokens", required=True, type=Path, help="JSON list of token ids")
    parser.add_argument("--run", action="append", type=parse_run, required=True,
                        help="T[:omega[:prev|first]]: passes and LoopCD")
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
        results = looped(ctx, export, args.run)
    saved = {}
    for (t, omega, reference), logits in results.items():
        name = f"T{t}" + (f"-cd{omega:g}-{reference}" if t >= 2 and omega != 0.0 else "")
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
