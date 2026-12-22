"""Pack OpenUncensored projection edits as NInfer-all direction GGUF adapters."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .sources.gguf import write_gguf


# The source is specific to these model widths, layer sets and projection sites.
MODELS = {
    "nemochonk_nano": (3072, 3),
    "qwen4_35b": (2048, 2),
    "inkling2_mini": (2304, 2),
    "deepseek_v41_1214": (5120, 2),
}


def convert(model: str, edit: Path, out: Path) -> None:
    if out.resolve() == edit.resolve() or out.suffix != ".gguf":
        raise ValueError("use a separate .gguf output")
    width, rank = MODELS[model]
    tensors = []

    def site(layer, role, basis, strength):
        if (basis.shape != (width, rank) or basis.dtype != torch.float32 or
                strength.dtype != torch.float32 or strength.numel() not in (1, rank) or
                not torch.isfinite(strength).all() or not (strength > 0).all() or
                not torch.allclose(basis.T @ basis, torch.eye(rank), atol=1e-4, rtol=0)):
            raise ValueError(f"invalid directions or strength at layer {layer} {role}")
        prefix = f"blk.{layer}.{role}."
        for key, value in (("basis", basis), ("strength", strength.reshape(-1).expand(rank))):
            tensors.append((prefix + key, tuple(value.shape), 0, value.numpy().tobytes()))

    if model == "inkling2_mini":
        data = torch.load(edit, weights_only=True, map_location="cpu")
        if (data["s_attn"].shape != (24,) or data["s_mlp"].shape != (24,) or
                data["s_mlp"].any() or data["s_attn"][:4].any()):
            raise ValueError("expected the Inkling 2 Mini attention-only edit")
        for i in range(4, 24):
            site(i, "attn_output", data["Q"], data["s_attn"][i])
    else:
        data = load_file(edit)
        if model == "nemochonk_nano":
            for i in range(8, 36):
                b, s = data.pop(f"B.{i}"), data.pop(f"s.{i}")
                site(i, "attn_output", b, s)
                # Nano has no FFN after these mixers in hybrid_layer_pattern.
                if i not in (11, 16, 21, 26, 31, 35):
                    site(i, "ffn_output", b, s)
        elif model == "qwen4_35b":
            for i in range(8, 34):
                prefix = f"model.language_model.layers.{i}."

                def pair(name):
                    return data.pop(prefix + name + ".B"), data.pop(prefix + name + ".s")

                mixer = ("self_attn.o_proj" if prefix + "self_attn.o_proj.weight.B" in data
                         else "linear_attn.out_proj")
                site(i, "attn_output", *pair(mixer + ".weight"))
                shared = pair("mlp.shared_expert.down_proj.weight")
                routed = pair("mlp.experts.down_proj")
                # The projection commutes with the weighted sum only for identical edits.
                if not all(torch.equal(a, b) for a, b in zip(shared, routed)):
                    raise ValueError(f"shared and routed edits differ in layer {i}")
                site(i, "ffn_output", *shared)
        elif model == "deepseek_v41_1214":
            for i in range(40):
                b = data.pop(f"basis.layer{i}")
                if i < 32:
                    site(i, "attn_output", b, data.pop(f"strength.layer{i}.attn.wo_b"))
                if i >= 10:
                    site(i, "ffn_down_shexp", b, data.pop(f"strength.layer{i}.ffn.shared_experts.w2"))
        if data:
            raise ValueError(f"unrecognized edit tensor: {next(iter(data))}")

    write_gguf(out, {"general.architecture": model, "general.type": "adapter",
                     "adapter.type": "ninfer.direction"}, tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--edit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    convert(**vars(parser.parse_args()))
