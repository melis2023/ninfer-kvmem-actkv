"""A SoloSpec draft adapter: PEFT LoRA factors, the LiteTree head, and the manifest.

The layout is the one of nvidia/Qwen3.8-27B-SoloSpec:

    adapter_config.json         r, lora_alpha, target_modules, fan_in_fan_out
    adapter_model.safetensors   base_model.model.<module>.lora_A/lora_B.weight
    litetree/config.json        the tree head's geometry
    litetree/head.safetensors    its named parameters
    manifest.json               base model revision, tensor counts, file hashes

The draft-pass product of one LoRA entry is

    y += scale * B (A x),   scale = lora_alpha / r

which is what the runtime applies beside a layer's own weight.
"""

import hashlib
import json
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class LiteTreeHead:
    """The tree re-scorer: its geometry and its named FP32 parameters."""

    config: dict
    tensors: dict[str, np.ndarray]

    @property
    def key_count(self) -> int:
        return int(self.config["K"])


@dataclass(frozen=True)
class SoloSpecAdapter:
    directory: Path
    config: dict
    factors: list[LoraFactors]
    litetree: LiteTreeHead | None = None
    manifest: dict | None = None
    verified_files: list[str] = field(default_factory=list)

    @property
    def scale(self) -> float:
        return self.factors[0].scale if self.factors else 0.0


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
            pairs.setdefault(_module_of(name, _A_SUFFIX), {})["a"] = value
        elif name.endswith(_B_SUFFIX):
            pairs.setdefault(_module_of(name, _B_SUFFIX), {})["b"] = value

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
        out.append(LoraFactors(module=module, a=a, b=b, scale=scale))
    return out


def read_litetree(directory: Path) -> LiteTreeHead | None:
    """The LiteTree head of `directory/litetree`, or None without one."""
    tree = Path(directory) / "litetree"
    if not (tree / "config.json").exists():
        return None
    config = json.loads((tree / "config.json").read_text(encoding="utf-8"))
    tensors = _load_safetensors(tree / "head.safetensors")
    return LiteTreeHead(config=config, tensors=dict(tensors))


def read_solospec(directory: Path, verify: bool = True) -> SoloSpecAdapter:
    """The whole adapter: LoRA factors, LiteTree head, manifest and its file hashes."""
    directory = Path(directory)
    config = read_config(directory)
    factors = read_factors(directory, config)
    litetree = read_litetree(directory)
    manifest_path = directory / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    )
    verified: list[str] = []
    if verify and manifest is not None:
        for name, digest in manifest.get("files_sha256", {}).items():
            path = directory / name
            if not path.exists():
                raise FileNotFoundError(f"the manifest names a missing file: {name}")
            actual = _sha256(path)
            if actual != digest:
                raise ValueError(f"{name} does not match the manifest: {actual} != {digest}")
            verified.append(name)
    return SoloSpecAdapter(directory=directory, config=config, factors=factors,
                           litetree=litetree, manifest=manifest, verified_files=verified)


def _module_of(name: str, suffix: str) -> str:
    return name[: -len(suffix)].removeprefix(_PEFT_PREFIX)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_safetensors(path: Path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file

    return load_file(str(path))
