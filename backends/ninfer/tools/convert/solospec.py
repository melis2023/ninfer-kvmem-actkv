"""A SoloSpec draft adapter: PEFT LoRA factors mapped onto the target's modules.

SoloSpec turns a frozen target into its own drafter with a PEFT LoRA adapter that
is applied only inside the draft pass (see docs/maintainer/solospec.md). This
module reads the adapter's files and produces one entry per adapted module:

    adapter_config.json      r, lora_alpha, target_modules, fan_in_fan_out
    adapter_model.safetensors  base_model.model.<module>.lora_A.weight [r, in]
                               base_model.model.<module>.lora_B.weight [out, r]

The draft-pass product of one entry is

    y += scale * B (A x),   scale = lora_alpha / r

which is the form the runtime applies beside a layer's own weight.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The prefix PEFT writes around a module's own name in the state dict.
_PEFT_PREFIX = "base_model.model."
_A_SUFFIX = ".lora_A.weight"
_B_SUFFIX = ".lora_B.weight"


@dataclass(frozen=True)
class LoraFactors:
    """One adapted module: A [rank, in], B [out, rank], and the scale of their product."""

    module: str
    a: np.ndarray
    b: np.ndarray
    scale: float

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def input_size(self) -> int:
        return int(self.a.shape[1])

    @property
    def output_size(self) -> int:
        return int(self.b.shape[0])


def read_config(directory: Path) -> dict:
    """The adapter's PEFT configuration."""
    return json.loads((Path(directory) / "adapter_config.json").read_text(encoding="utf-8"))


def read_factors(directory: Path, config: dict | None = None, *,
                 alpha: float | None = None) -> list[LoraFactors]:
    """Every adapted module of the adapter, sorted by module name.

    Without an adapter_config.json the rank comes from the tensors and the
    alpha from the `alpha` argument (or the rank, scale 1). A fan-in-fan-out
    adapter (a conv1d target) stores A transposed, so its factors are
    transposed back to [rank, in] / [out, rank].
    """
    directory = Path(directory)
    config_path = directory / "adapter_config.json"
    if config is None and config_path.exists():
        config = read_config(directory)

    weights = _load_safetensors(directory / "adapter_model.safetensors")
    if config is None:
        ranks = {int(v.shape[0]) for n, v in weights.items() if n.endswith(_A_SUFFIX)}
        if len(ranks) != 1:
            raise ValueError(f"adapter tensors disagree on the rank: {sorted(ranks)}")
        rank = ranks.pop()
        scale = (float(alpha) if alpha is not None else float(rank)) / rank
        transpose = False
    else:
        rank = int(config["r"])
        alpha_value = float(config.get("lora_alpha", rank)) if alpha is None else float(alpha)
        scale = alpha_value / rank
        transpose = bool(config.get("fan_in_fan_out", False))
    pairs: dict[str, dict[str, np.ndarray]] = {}
    for name, value in weights.items():
        if name.endswith(_A_SUFFIX):
            module = _module_of(name, _A_SUFFIX)
            pairs.setdefault(module, {})["a"] = value
        elif name.endswith(_B_SUFFIX):
            module = _module_of(name, _B_SUFFIX)
            pairs.setdefault(module, {})["b"] = value

    out: list[LoraFactors] = []
    for module in sorted(pairs):
        pair = pairs[module]
        if "a" not in pair or "b" not in pair:
            raise ValueError(f"adapter module {module} has only one of A and B")
        a = np.asarray(pair["a"], dtype=np.float32)
        b = np.asarray(pair["b"], dtype=np.float32)
        if transpose:
            a = a.T
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"adapter module {module} does not match rank {rank}")
        if a.shape[1] != b.shape[0] and b.shape[0] != a.shape[1]:
            # A is [rank, in] and B is [out, rank]; only the shared rank must match.
            pass
        out.append(LoraFactors(module=module, a=a, b=b, scale=scale))
    return out


def _module_of(name: str, suffix: str) -> str:
    module = name[: -len(suffix)]
    return module.removeprefix(_PEFT_PREFIX)


def _load_safetensors(path: Path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file

    return load_file(str(path))
