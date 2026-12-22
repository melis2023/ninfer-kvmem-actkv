"""Write a Muse Glimmer direction LoRA GGUF from an OpenUncensored edit."""

import argparse
import math
from pathlib import Path

import torch

from tools.artifact.codecs.nvfp4 import decode_nvfp4_words
from tools.artifact.formats import decode_e2m1_word
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts

from .muse_glimmer import TEXT_ARCHITECTURE, ablation_config
from .sources.gguf import write_gguf
from .sources.safetensors import SafetensorsSource


def _left_product(model: Artifact, name: str, b: torch.Tensor) -> torch.Tensor:
    """A = -B^T W for this NVFP4 base. Limit temporary decoded weights to 256 rows."""
    (parent, begin, end), = binding_parts(model.directory.bindings[name], model.by_id)
    obj = model.object(parent)
    if obj.format != "nvfp4" or len(obj.shape) != 2:
        raise ValueError(f"{name}: use an NVFP4 base for the LoRA A matrices")
    _, width = obj.shape
    if begin % width or end - begin != b.numel() * width:
        raise ValueError(f"{name}: incompatible direction or row range")
    codes, scales, divisor = decode_nvfp4_words(model.read_object(parent), obj.shape)
    lut = torch.tensor([decode_e2m1_word(i) for i in range(16)], dtype=torch.float64)
    result = torch.zeros(width, dtype=torch.float64)
    for start in range(0, b.numel(), 256):
        count = min(256, b.numel() - start)
        first = begin // width + start
        packed = codes[first:first + count]
        indices = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(count, width)
        factors = scales[first:first + count].view(torch.float8_e4m3fn).double()
        weights = lut[indices.long()] * factors.repeat_interleave(16, 1)
        result -= b[start:start + count].double() @ weights
    return (result / divisor.double()).float().reshape(1, width)


def convert(base: Path, edit: Path, out: Path) -> None:
    if out.resolve() in (base.resolve(), edit.resolve()) or out.suffix != ".gguf":
        raise ValueError("use a separate .gguf output file")
    tensors = []
    with Artifact(base) as model, SafetensorsSource(edit) as source:
        config = model.directory.components["text"]["config"]
        if config["architectures"] != [TEXT_ARCHITECTURE]:
            raise ValueError("expected a Muse Glimmer text model")
        layers = config["num_hidden_layers"]
        strengths = ablation_config(source, layers, None)
        for i in range(layers):
            for key, role, projection, target in (
                ("attn", "attention", "attention/output", "attn_output"),
                ("mlp", "mlp", "mlp/down", "ffn_down"),
            ):
                strength = strengths[role + "_strength"][i]
                if not strength:
                    continue
                name = f"V.layers.{i}.{key}.V"
                info = source.describe(name)
                if info.dtype != "F32" or info.shape != (config["hidden_size"], 1):
                    raise ValueError(f"{name}: expected an FP32 column of the model's hidden width")
                b = source.read_flat(name).float() * math.sqrt(strength)
                if not torch.isfinite(b).all() or not b.any():
                    raise ValueError(f"{name}: expected a finite nonzero direction")
                a = _left_product(model, f"text/layers/{i}/{projection}", b)
                if not torch.isfinite(a).all():
                    raise ValueError(f"{name}: LoRA A overflows FP32")
                prefix = f"blk.{i}.{target}.weight.lora_"
                for suffix, value in (("a", a), ("b", b.reshape(-1, 1))):
                    tensors.append((prefix + suffix, tuple(value.shape), 0, value.numpy().tobytes()))
    if not tensors:
        raise ValueError("the edit has no active directions")
    write_gguf(out, {"general.architecture": "muse_glimmer", "general.type": "adapter",
                     "adapter.type": "lora", "adapter.lora.alpha": 1.0}, tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="NVFP4 .ninfer text artifact")
    parser.add_argument("--edit", type=Path, required=True, help="abliteration_edit.safetensors")
    parser.add_argument("--out", type=Path, required=True, help="direction adapter .gguf")
    args = parser.parse_args()
    convert(args.model, args.edit, args.out)
