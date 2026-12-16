"""A checkpoint with a PEFT LoRA adapter merged into it while the converter reads it.

`LoraSource` stands in for the base checkpoint's `SafetensorsSource`: a tensor the adapter updates
reads as the FP32 sum `W + scale * B A` (one rounding, at the recipe's target format), every other
tensor as stored. The adapter is the directory `save_pretrained` writes: `adapter_config.json` and
`adapter_model.safetensors`. Its updates are

- a linear layer's `lora_A` [rank, inputs] and `lora_B` [outputs, rank];
- an embedding's `lora_embedding_A` [rank, tokens] and `lora_embedding_B` [hidden, rank];
- a three-dimensional expert parameter's (PEFT `target_parameters`) `lora_A` [rank * experts,
  inputs] and `lora_B` [outputs, rank * experts], where A holds one [rank, inputs] block per expert
  and B interleaves the experts along its second axis (PEFT `ParamWrapper.get_delta_weight`). The
  parameter is [experts, outputs, inputs]; the adapter names only its module, so the shapes choose
  the module's parameter.
- a whole replaced tensor (`modules_to_save`, or the embedding PEFT saves beside its update).

`scale` is `alpha / rank`, or `alpha / sqrt(rank)` with `use_rslora`, with the adapter's
`alpha_pattern`; the rank comes from the tensors. An adapter whose factors mean something else
(DoRA, QALoRA), or whose initialization changed the base weights (PiSSA, LoftQ, CorDA, OLoRA,
LoRA-GA), is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from math import prod, sqrt
from pathlib import Path
import re

import torch

from .safetensors import SafetensorsSource, TensorInfo

_PREFIX = "base_model.model."
_FACTOR = re.compile(r"(.+?)\.(lora(?:_embedding)?)_([AB])(?:\.default)?(?:\.weight)?")
_REFUSED = ("lora_magnitude_vector", "lora_bias", "lora_B.bias", "lora_variant", "trainable_tokens")
# The forms an adapter of another kind turns on; each changes what the factors mean.
_REFUSED_CONFIG = ("use_dora", "use_qalora", "use_bdlora", "fan_in_fan_out", "lora_bias",
                   "layer_replication", "megatron_config", "trainable_token_indices",
                   "arrow_config", "alora_invocation_tokens")
# The initializations that leave the base weights as they are.
_INITIALIZATIONS = (True, False, "gaussian", "eva", "orthogonal", "nora")


@dataclass(frozen=True)
class _Update:
    """Rows of `scale * left @ right`; one pair of factors an expert for a stacked parameter."""

    left: torch.Tensor  # [experts, outputs, rank]
    right: torch.Tensor  # [experts, rank, inputs]
    scale: float

    def rows(self, begin: int, end: int) -> torch.Tensor:
        outputs = self.left.shape[1]
        pieces = []
        while begin < end:
            expert, row = divmod(begin, outputs)
            count = min(end - begin, outputs - row)
            pieces.append(self.scale * (self.left[expert, row:row + count] @ self.right[expert]))
            begin += count
        return torch.cat(pieces)


def _pattern(patterns: dict, module: str, default: float) -> float:
    """PEFT's `get_pattern_key`: a pattern names a module by its end."""
    for pattern, value in patterns.items():
        if re.match(rf"(.*\.)?({pattern})$", module):
            return value
    return default


class LoraSource(SafetensorsSource):
    """The base checkpoint with the adapter's updates added to the tensors it names."""

    def __init__(self, base: SafetensorsSource, adapter: str | Path) -> None:
        # The base checkpoint's reader stays the one that opens its files.
        path = Path(adapter)
        root = path if path.is_dir() else path.parent
        file = root / "adapter_model.safetensors" if path.is_dir() else path
        config_path = root / "adapter_config.json"
        if not file.is_file() or not config_path.is_file():
            raise ValueError(f"{adapter}: a PEFT LoRA adapter is a directory with "
                             "adapter_config.json and adapter_model.safetensors")
        self._config = json.loads(config_path.read_text())
        kind = self._config.get("peft_type", "LORA")
        if kind != "LORA":
            raise ValueError(f"{config_path}: peft_type {kind} is not a LoRA adapter")
        refused = [key for key in _REFUSED_CONFIG if self._config.get(key)]
        if refused or self._config.get("bias", "none") != "none":
            raise ValueError(f"{config_path}: unsupported adapter form "
                             f"{refused or ['bias']}; merge it with PEFT and convert the result")
        initialization = self._config.get("init_lora_weights", True)
        if initialization not in _INITIALIZATIONS:
            raise ValueError(f"{config_path}: init_lora_weights {initialization!r} changed the "
                             "base weights too; merge the adapter with PEFT and convert the result")
        self.base = base
        self.path, self.root = base.path, base.root
        self.config = base.config
        self.weight_map = base.weight_map
        self.adapter_path = path
        self._updates: dict[str, _Update] = {}
        self._replaced: dict[str, str] = {}
        self._read: set[str] = set()
        self._adapter = SafetensorsSource(file)
        try:
            self._resolve()
        except BaseException:
            self._adapter.close()
            raise

    def _text_config(self) -> dict:
        return self.config.get("text_config", self.config)

    def _names(self, module: str) -> tuple[str, ...]:
        """The checkpoint's possible names of an adapter's module: PEFT names it as the class it
        trained, whose text model may sit one level higher or lower than the checkpoint's."""
        names = [module]
        if module.startswith("model.language_model."):
            names.append(module.replace("model.language_model.", "model.", 1))
        elif module.startswith("model."):
            names.append(module.replace("model.", "model.language_model.", 1))
        if module.startswith("language_model.model."):
            names.append(module.replace("language_model.model.", "model.language_model.", 1))
        if module.endswith("lm_head"):
            names.append("lm_head")
        return tuple(dict.fromkeys(names))

    def _tensor(self, name: str) -> torch.Tensor:
        return self._adapter.read_flat(name).to(torch.float32).reshape(
            self._adapter.describe(name).shape)

    def _scale(self, owner: str, parameter: str, rank: int) -> float:
        # PEFT matches its patterns with a targeted parameter's name, and otherwise the module's.
        key = f"{owner}.{parameter}"
        if not any(key == target or key.endswith("." + target)
                   for target in self._config.get("target_parameters") or ()):
            key = owner
        alpha = _pattern(self._config.get("alpha_pattern") or {}, key, self._config["lora_alpha"])
        return alpha / (sqrt(rank) if self._config.get("use_rslora") else rank)

    def _resolve(self) -> None:
        factors: dict[str, dict[str, str]] = {}
        for name in self._adapter.weight_map:
            if any(part in name for part in _REFUSED):
                raise ValueError(f"{name}: unsupported adapter tensor; merge it with PEFT and "
                                 "convert the result")
            module = name.removeprefix(_PREFIX)
            match = _FACTOR.fullmatch(module)
            if match is None:
                self._replace(name, module)
                continue
            module, form, side = match.groups()
            factors.setdefault(module, {})[form + side] = name
        for module, sides in factors.items():
            embedding = "lora_embeddingA" in sides
            form = "lora_embedding" if embedding else "lora"
            if set(sides) != {form + "A", form + "B"}:
                raise ValueError(f"{module}: the adapter holds only {sorted(sides.values())}")
            a, b = self._tensor(sides[form + "A"]), self._tensor(sides[form + "B"])
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(f"{module}: factors {tuple(a.shape)} and {tuple(b.shape)} do not "
                                 "multiply")
            # A module that wraps several parameters nests their updates under `base_layer`.
            owner = module.replace(".base_layer", "")
            if embedding:
                if self._text_config().get("tie_word_embeddings", self.config.get(
                        "tie_word_embeddings", False)):
                    raise ValueError(f"{module}: the model ties its output head to the embedding; "
                                     "an update of the embedding alone has no place in it")
                self._add(owner, (a.shape[1], b.shape[0]), a.T[None], b.T[None], module)
            else:
                self._add(owner, (b.shape[0], a.shape[1]), b[None], a[None], module)
        if not self._updates and not self._replaced:
            raise ValueError(f"{self._adapter.path}: the adapter holds no update")

    def _add(self, owner: str, shape: tuple[int, int], left: torch.Tensor, right: torch.Tensor,
             module: str) -> None:
        for name in self._names(owner):
            if self.base.has(name + ".weight"):
                self._update(name + ".weight", shape, left, right, owner)
                return
        # An expert parameter: the module's one parameter of [experts, outputs, inputs].
        found = []
        for name in self._names(owner):
            for key in self.base.weight_map:
                if not key.startswith(name + ".") or "." in key[len(name) + 1:]:
                    continue
                stored = self.base.describe(key).shape
                if len(stored) == 3 and stored[1:] == shape and right.shape[1] % stored[0] == 0:
                    found.append(key)
        if len(found) != 1:
            raise ValueError(f"{module}: the checkpoint holds "
                             + (f"several parameters of {shape}: {found}" if found else
                                f"no unquantized tensor of {shape} under this name"))
        experts = self.base.describe(found[0]).shape[0]
        rank = right.shape[1] // experts
        # A stacks one [rank, inputs] block an expert; B runs over the experts within each rank.
        self._update(found[0], (experts, *shape),
                     left[0].reshape(shape[0], rank, experts).permute(2, 0, 1),
                     right[0].reshape(experts, rank, shape[1]), owner)

    def _update(self, key: str, shape: tuple[int, ...], left: torch.Tensor, right: torch.Tensor,
                owner: str) -> None:
        info = self.base.describe(key)
        if info.shape != shape or info.dtype not in ("BF16", "F16", "F32"):
            raise ValueError(f"{key}: an update of {shape} needs the checkpoint's unquantized "
                             f"weight, not {info.dtype}{info.shape}")
        if key in self._updates:
            raise ValueError(f"{key}: the adapter updates it twice")
        self._updates[key] = _Update(
            left, right, self._scale(owner, key.rpartition(".")[2], right.shape[1]))

    def _replace(self, name: str, module: str) -> None:
        tensor = re.sub(r"\.(modules_to_save(\.default)?|base_layer)(?=\.)", "", module)
        stem, _, leaf = tensor.rpartition(".")
        for candidate in self._names(stem):
            key = f"{candidate}.{leaf}"
            if self.base.has(key):
                stored, given = self.base.describe(key).shape, self._adapter.describe(name).shape
                if stored != given:
                    raise ValueError(f"{key}: the adapter replaces {stored} with {given}")
                if key in self._replaced:
                    raise ValueError(f"{key}: the adapter replaces it twice")
                self._replaced[key] = name
                return
        raise ValueError(f"{name}: the checkpoint holds no such tensor")

    @property
    def updated(self) -> tuple[str, ...]:
        """The checkpoint's tensors the adapter changes."""
        return tuple(sorted({*self._updates, *self._replaced}))

    def require_read(self) -> None:
        """Refuses a conversion that never read an updated tensor: it would drop the update."""
        unread = [name for name in self.updated if name not in self._read]
        if unread:
            raise ValueError(f"the conversion does not read {len(unread)} tensors the LoRA adapter "
                             f"updates, {unread[0]} among them; an adapter merges into weights the "
                             "recipe takes from --model")

    def has(self, name: str) -> bool:
        return self.base.has(name)

    def describe(self, name: str) -> TensorInfo:
        info = self.base.describe(name)
        if name in self._updates:
            return replace(info, dtype="F32", bytes=4 * prod(info.shape))
        return self._adapter.describe(self._replaced[name]) if name in self._replaced else info

    def read_flat(self, name: str, begin: int = 0, end: int | None = None) -> torch.Tensor:
        if name in self._replaced:
            self._read.add(name)
            values = self._adapter.read_flat(self._replaced[name], begin, end)
        else:
            values = self.base.read_flat(name, begin, end)
        update = self._updates.get(name)
        if update is None:
            return values
        self._read.add(name)
        columns = update.right.shape[2]
        end = begin + values.numel()
        if begin == end:
            return values.to(torch.float32)
        first, last = begin // columns, (end + columns - 1) // columns
        delta = update.rows(first, last).reshape(-1)[begin - first * columns:end - first * columns]
        return values.to(torch.float32) + delta

    @property
    def bytes_read(self) -> int:
        return self.base.bytes_read + self._adapter.bytes_read

    def close(self) -> None:
        self._adapter.close()

    def __enter__(self) -> LoraSource:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
