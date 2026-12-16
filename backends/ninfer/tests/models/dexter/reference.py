"""Answers of the release's own PyTorch model, for ninfer_dexter_real_test.

Run it in the environment of the release's server (github.com/Steelman-Labs/dexter, server/):

    uv run python reference.py --model MODEL_DIR --out DIR FIRE.npz...

A fire is one step's input as the release stores its parity fixtures
(server/tests/fixtures/parity/fire_*.npz). DIR receives the JPEGs and fires.json: the cursor
history, the task, and the model's answer in FP32 and as the release runs it on a GPU (BF16 with an
FP32 pointer head). With --moments, FILE receives the second moments of the inputs of the towers'
matrices over the fires' FP32 passes (2.4 GB), which the converter's dexter_int8 recipe reads.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from dexter_model import inference
from dexter_server.config import CAPTURE_SIZES
from dexter_server.runner import Fire, ModelRunner
from safetensors.torch import save_file

autocast = torch.autocast
select_outputs = inference.select_outputs


class Fp32Autocast(autocast):
    def __init__(self, device_type, dtype=None, enabled=True, **options):
        super().__init__(device_type, dtype=dtype, enabled=False, **options)


def read_fire(path: Path) -> Fire:
    raw = np.load(path, allow_pickle=True)
    return Fire(
        [bytes(jpeg) for jpeg in raw["JPEGS"][0]],
        raw["STATES"][0].tolist(),
        raw["OBS_TIMES"][0].tolist(),
        float(raw["INSTRUCTION_START"][0, 0]),
        raw["TASK"][0, 0].decode(),
    )


def answer(runner: ModelRunner, fire: Fire) -> dict:
    heads = {}

    def keep(config, x_t, batch, action_stats, auxiliary):
        heads["gesture"] = auxiliary.gesture[0].float().tolist()
        heads["status"] = auxiliary.status[0].float().tolist()
        heads["pointer"] = auxiliary.pointer.xy[0].float().tolist()
        return select_outputs(config, x_t, batch, action_stats, auxiliary)

    inference.select_outputs = keep
    result = runner.run(fire)
    return {**heads, "rows": np.asarray(result.actions).astype(float).tolist()}


class Moments:
    """Accumulates the outer products of the inputs of the matrices an artifact names.

    For the text attention it adds the squares of the normed queries and keys, a value per head
    dimension, and of the values, one per head and dimension.
    """

    MODULES = {
        "linear_attn.in_proj_qkv": "gdn/input", "linear_attn.out_proj": "gdn/output",
        "self_attn.q_proj": "attention/input", "self_attn.o_proj": "attention/output",
        "mlp.up_proj": "mlp/gate_up", "mlp.down_proj": "mlp/down",
        "attn.qkv": "attention/qkv", "attn.proj": "attention/output",
        "mlp.linear_fc1": "mlp/up", "mlp.linear_fc2": "mlp/down"}
    HEADS = {"self_attn.q_norm": "attention/query", "self_attn.k_norm": "attention/key",
             "self_attn.v_proj": "attention/value"}

    def __init__(self, policy: torch.nn.Module):
        self.sums, self.rows = {}, {}
        for path, module in policy.named_modules():
            found = re.search(r"\.(language_model\.layers|visual\.blocks)\.(\d+)\.(.+)$", path)
            if not found:
                continue
            place = ("text/layers" if found[1].startswith("language") else "vision/blocks") + (
                f"/{found[2]}/")
            if found[3] in self.MODULES:
                module.register_forward_pre_hook(
                    lambda module, inputs, name=place + self.MODULES[found[3]]:
                        self.add(name, inputs[0], lambda rows: rows.T @ rows))
            elif found[3] in self.HEADS:
                module.register_forward_hook(
                    lambda module, inputs, output, name=place + self.HEADS[found[3]]:
                        self.add(name, output, lambda rows: rows.square().sum(0)))

    def add(self, name: str, values: torch.Tensor, square) -> None:
        rows = values.detach().flatten(0, -2).double()
        self.sums[name] = self.sums.get(name, 0) + square(rows)
        self.rows[name] = self.rows.get(name, 0) + rows.shape[0]

    def save(self, path: Path) -> None:
        save_file({name: (total / self.rows[name]).float().cpu().contiguous()
                   for name, total in self.sums.items()}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--moments", type=Path, metavar="FILE")
    parser.add_argument("fires", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner = ModelRunner.load(args.model, "cuda:0", CAPTURE_SIZES)
    fires = []
    for path in args.fires:
        fire = read_fire(path)
        names = []
        for name, jpeg in zip(("earlier", "newest"), fire.jpegs, strict=True):
            names.append(f"{path.stem}.{name}.jpg")
            (args.out / names[-1]).write_bytes(jpeg)
        fires.append({"name": path.stem, "jpegs": names, "prompt": fire.task + "\n",
                      "states": fire.states, "times": fire.times, "bf16": answer(runner, fire)})
    torch.autocast = Fp32Autocast
    policy = runner.backend.policy.float()
    moments = Moments(policy) if args.moments else None
    for path, record in zip(args.fires, fires, strict=True):
        record["fp32"] = answer(runner, read_fire(path))
    (args.out / "fires.json").write_text(json.dumps(fires))
    if moments:
        moments.save(args.moments)


if __name__ == "__main__":
    main()
