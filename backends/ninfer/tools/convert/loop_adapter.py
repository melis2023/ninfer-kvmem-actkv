"""Recurrent-depth loop adapters as their authors publish them, read for the `loop` component.

A loop adapter reenters a frozen model's core layers several times a token (docs/looped-qwen.md).
Three layouts are published (December 2026); `read_adapter` takes any of them and gives each tensor
one canonical role, which a family (qwen3_5.py, qwen4_exp.py) names as a logical parameter:

- `loopedqwen-v2`: jasontitus/loopedqwen's version-2 metadata (Looped Qwen3.8-27B). Tensors under
  `workspace_entry.`, `core_steps.N.mixer.`, `core_steps.N.layer.<module>.` and `coda.N.<module>.`
  (N counts from the core's or the coda's first layer); norms as the gains they multiply by.
- `alesha-v3`: alesha-pro's version 3 for Qwen3.8-Flash-Next, which jasontitus/loopedqwen-next
  exports as well (sliderforthewin's `ckpt_final.safetensors`): the same keys; a vector over the
  hyper-connection stack stored flat ([streams * hidden], stream-major); norms as gains;
  `dflash_bridges.*`, a training loss that neither author's engine reads.
- `looped-qwen4-exp-v1`: jasontitus/loopedqwen-next's own layout: `workspace_entry.`,
  `cross_pass_mixers.L.` and `layers.L.<module>.` (L the model's layer; the router's update under
  `mlp.gate.lora_proj.`); stack vectors [streams, hidden]; norms zero-centred, which the author's
  GroupedRMSNorm multiplies by 1 + w in FP32. The reader stores that FP32 sum, the gain the
  reference computes, so both layouts of one adapter give the same parameters.

The metadata beside the tensors (the `.json` of the same name) gives the passes, gate slots, LoopCD
and the forms the version-3 and version-1 adapters choose: the entry's state scale (`rms_match`, the
27B's, or `mul_ref_rms`: the normed state times the anchor's RMS), the mixers' source (the previous
pass's core exit, or the input of the mixer's layer in the previous pass), LoopCD's RMS scope (the
whole stack at once, or each stream) and the delta scale (`delta_rms_match`, Looped
Qwen4-35B-A3B's: the entry's and the mixers' low-rank deltas matched per stream to the RMS of the
value they update, their gates through tanh). Absent fields take the defaults of the authors'
loaders (loopedqwen-next `LoopNextConfig.from_dict` and `infer_loop_config_from_ckpt`, at 8288d80).

A low-rank update whose `lora_b` is zero everywhere adds exactly nothing (loopedqwen-next
initialises `lora_b` to zero, and an adapter trained with its updates frozen keeps it there). Its
engines run the base projection for such an update and its exports strip it; the reader of the
version-3 and version-1 layouts leaves it out as well (`Adapter.dropped`), so the engine binds no
update for it.

DeepSeek-V4.1's adapters (Jason Titus's Looped DeepSeek-V4.1-Flash) come as kforge's sushi export,
`sushi-dsv41-loop-v1` (`read_stream_adapter`): a directory of `loop.json`, `entry.safetensors`
(per trained pass q >= 1 the gate rows `entry.p<q>.gs`, `.gm` [hc, hidden] and the entry's shared
projection `.a` [2 hidden, rank], `.b` [rank, hidden]) and the low-rank updates of the core and
coda layers in `core/` and `coda/` (`adapter.safetensors` and `adapter_config.json`, kforge's
`exl3-mlx-deepseek-short-text-v1-wide1`: `blocks.L.<module>.lora_a` [inputs, rank] and `.lora_b`
[rank, outputs], the grouped output projection's per group `wo_a.g<g>`). The vLLM plugin of the
release (`vllm_loop/dsv41_loop`, `math_ops.py`) reads the same files. The adapters of
DeepSeek-V4.1-Flash-1214 add two parts to the layout: with `horizon_cond` (0xMagnus's) the entry's
gates take a value per stream for the passes left (`entry.horizon.p<q>_r<left>.gs`, `.gm` [hc, 1]),
and `halt_head.safetensors` holds a per-token halting head after the core's last block (`w_halt`
[hidden], `stream_w` [hc], `b_halt` [1]), whose form `halt_head.json` changes from the loader's
defaults (`read_halt_head`; sliderforthewin's). `lora_round` names the BF16 rounding the trainer
gave each updated projection: once after the sum (`trainer`), or of the projection and the update
apart and again of their sum (`sushi`, which Sushi's own kernels do). The vLLM plugin reads neither
and rounds as its products do; NInfer adds the FP32 update as docs/looped-deepseek.md says.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import isfinite, prod
from pathlib import Path
import re

import torch

from .model import Parameter
from .sources.logical import LogicalSource

V2 = "loopedqwen-v2"
V3 = "alesha-v3"
V1 = "looped-qwen4-exp-v1"

# A field's canonical role, and the author's tensor below `workspace_entry.`, a mixer's prefix or a
# low-rank update's module.
ENTRY_FIELDS = {
    "state_norm": "norm_s.weight",
    "anchor_norm": "norm_a.weight",
    "down": "entry_a",
    "up": "entry_b",
    "state_gate": "g_state_base",
    "state_gate_pass": "g_state_pass",
    "state_gate_remaining": "g_state_rem",
    "mix_gate": "g_mix_base",
    "mix_gate_pass": "g_mix_pass",
    "mix_gate_remaining": "g_mix_rem",
}
MIXER_FIELDS = {
    "norm": "norm.weight",
    "down": "mix_a",
    "up": "mix_b",
    "kappa": "delta_kappa",
    "kappa_pass": "dkappa_pass",
    "kappa_remaining": "dkappa_rem",
    "gamma": "gamma",
    "gamma_pass": "gamma_pass",
    "gamma_remaining": "gamma_rem",
}
LORA_FIELDS = {
    "down": "lora_a",
    "up": "lora_b",
    "pass_gate": "pass_delta",
    "remaining_gate": "rem_delta",
}
_NORMS = ("state_norm", "anchor_norm", "norm")
# The MoE router's module, under `mlp.gate.lora_proj.` in the version-1 layout.
ROUTER = "mlp.gate"
_BRIDGE = re.compile(r"dflash_bridges\.layer_\d+\.(norm\.weight|proj_a|proj_b)")


@dataclass(frozen=True)
class TensorRef:
    """A stored tensor: its name and shape, and whether it holds the zero-centred w of a norm whose
    gain the reference computes as fl32(1 + w)."""

    name: str
    shape: tuple[int, ...]
    zero_centred: bool = False


@dataclass(frozen=True)
class Adapter:
    """One adapter checkpoint in one layout: its tensors by canonical role and its metadata in the
    common form. `width` is a stack vector's values (streams * hidden; the hidden width for a model
    without hyper-connections); `modules[layer]` the modules of a layer with a low-rank update.
    Ranks of absent updates are 0."""

    layout: str
    store: object
    width: int
    core: tuple[int, int]
    coda_lora_layers: int
    lora_rank: int
    coda_lora_rank: int
    router_rank: int
    coda_router_rank: int
    lora_alpha: float
    mixer_rank: int
    entry_rank: int
    mixer_layers: tuple[int, ...]
    mixer_source: str  # "core_exit" or "layer_tap"
    entry_scale: str  # "rms_match" or "reference_rms" (mul_ref_rms)
    gate_slots: int
    trained_passes: int
    max_passes: int
    passes: int
    cd_omega: float
    cd_reference: str  # "previous" or "first"
    cd_rms_match: bool
    cd_scope: str  # "stack" (global) or "stream" (per_stream)
    delta_scale: str  # "raw", or "rms_match" (delta_rms_match)
    modules: dict
    bridges: tuple[str, ...]
    # The updates left out because their lora_b is zero everywhere: each layer's modules, and
    # their stored tensors.
    zero_modules: dict
    dropped: tuple[str, ...]

    @property
    def coda_end(self) -> int:
        return self.core[1] + self.coda_lora_layers

    def in_core(self, layer: int) -> bool:
        return self.core[0] <= layer < self.core[1]

    def entry(self, field: str) -> TensorRef:
        return self._ref("workspace_entry." + ENTRY_FIELDS[field], field in _NORMS)

    def mixer(self, layer: int, field: str) -> TensorRef:
        if self.layout == V1:
            name = f"cross_pass_mixers.{layer}."
        else:
            name = f"core_steps.{layer - self.core[0]}.mixer."
        return self._ref(name + MIXER_FIELDS[field], field in _NORMS)

    def lora(self, layer: int, module: str, field: str) -> TensorRef:
        return self._ref(_lora_name(self.layout, self.core, layer, module, LORA_FIELDS[field]),
                         False)

    def rank(self, layer: int, module: str) -> int:
        """The rank of `module`'s update in `layer`; 0 when it has none."""
        if module not in self.modules.get(layer, ()):
            return 0
        if module == ROUTER:
            return self.router_rank if self.in_core(layer) else self.coda_router_rank
        return self.lora_rank if self.in_core(layer) else self.coda_lora_rank

    def _ref(self, name: str, norm: bool) -> TensorRef:
        if not self.store.has(name):
            raise ValueError(f"loop adapter ({self.layout}): {name} is missing")
        return TensorRef(name, tuple(self.store.describe(name).shape),
                         norm and self.layout == V1)


def _lora_name(layout, core, layer, module, stored) -> str:
    if layout == V1:
        module = module + ".lora_proj" if module == ROUTER else module
        return f"layers.{layer}.{module}.{stored}"
    if core[0] <= layer < core[1]:
        return f"core_steps.{layer - core[0]}.layer.{module}.{stored}"
    return f"coda.{layer - core[1]}.{module}.{stored}"


def _int(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"loop adapter metadata: {name} must be an integer >= {minimum}")
    return value


def _real(value, name):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"loop adapter metadata: {name} must be a finite number")
    return float(value)


def _layout(metadata: dict, names: set) -> str:
    v1 = any(n.startswith(("cross_pass_mixers.", "layers.")) for n in names)
    steps = any(n.startswith(("core_steps.", "coda.")) for n in names)
    if v1 == steps:
        raise ValueError("loop adapter: its tensors match no published layout")
    if v1:
        if metadata.get("format", V1) != V1:
            raise ValueError("loop adapter: its metadata names another format than its tensors")
        return V1
    return V2 if metadata.get("version") == 2 else V3


def _indices(names, pattern) -> list[int]:
    return sorted({int(m.group(1)) for n in names if (m := re.match(pattern, n))})


def _modules(names: set, layout: str, core: tuple[int, int]) -> dict:
    """Each layer's modules with a low-rank update, from the names of their `lora_a` tensors."""
    modules: dict[int, set[str]] = {}
    for name in names:
        if not name.endswith(".lora_a"):
            continue
        body = name[: -len(".lora_a")]
        if layout == V1:
            m = re.fullmatch(r"layers\.(\d+)\.(.+)", body)
            if m is None:
                raise ValueError(f"loop adapter: {name} belongs to no layer")
            layer, module = int(m.group(1)), m.group(2)
            if module == ROUTER + ".lora_proj":
                module = ROUTER
            elif module == ROUTER:
                raise ValueError(f"loop adapter: {name} is a router update outside lora_proj")
        elif m := re.fullmatch(r"core_steps\.(\d+)\.layer\.(.+)", body):
            layer, module = core[0] + int(m.group(1)), m.group(2)
        elif m := re.fullmatch(r"coda\.(\d+)\.(.+)", body):
            layer, module = core[1] + int(m.group(1)), m.group(2)
        else:
            raise ValueError(f"loop adapter: {name} belongs to no layer")
        modules.setdefault(layer, set()).add(module)
    return {layer: tuple(sorted(found)) for layer, found in sorted(modules.items())}


def _live_modules(store, layout: str, core: tuple[int, int], modules: dict):
    """`modules` without the updates whose `lora_b` is zero everywhere, those updates by layer,
    and their stored tensors."""
    live, zero, dropped = {}, {}, []
    for layer, found in modules.items():
        for module in found:
            up = _lora_name(layout, core, layer, module, "lora_b")
            if not store.has(up):
                raise ValueError(f"loop adapter ({layout}): {up} is missing")
            values = store.read_flat(up, 0, prod(store.describe(up).shape))
            if bool(torch.any(values != 0)):
                live.setdefault(layer, []).append(module)
                continue
            zero.setdefault(layer, []).append(module)
            dropped.extend(name for stored in LORA_FIELDS.values()
                           if store.has(name := _lora_name(layout, core, layer, module, stored)))
    return ({layer: tuple(found) for layer, found in live.items()},
            {layer: tuple(found) for layer, found in zero.items()}, tuple(sorted(dropped)))


def _check_ranks(adapter: Adapter) -> Adapter:
    for name in ("lora_rank", "coda_lora_rank", "router_rank", "coda_router_rank", "mixer_rank",
                 "entry_rank"):
        rank = getattr(adapter, name)
        if rank % 4 or rank > 128 or (rank == 0 and name in ("mixer_rank", "entry_rank")):
            raise ValueError(f"loop adapter {name} must be a multiple of four up to 128")
    return adapter


def read_adapter(metadata: dict, store) -> Adapter:
    """The adapter in `store` (a SafetensorsSource) with its metadata, in any published layout."""
    if not isinstance(metadata, dict):
        raise ValueError("loop adapter metadata must be a JSON object")
    names = set(store.weight_map)
    layout = _layout(metadata, names)
    lc = metadata.get("loop_config")
    if not isinstance(lc, dict):
        raise ValueError("loop adapter metadata: expected a loop_config object")
    if layout == V2:
        return _check_ranks(_read_v2(metadata, lc, store, names))
    return _check_ranks(_read_next(metadata, lc, store, names, layout))


def _read_v2(metadata, lc, store, names) -> Adapter:
    """jasontitus/loopedqwen version 2, with the defaults its v3.1.2 release serves with: three
    passes, LoopCD-Hidden at omega 0.15 against the pass before the last, RMS-matched."""
    for key, value in (
        ("mode", "gated_workspace"),
        ("lora_targets", "routing_and_out"),
        ("per_pass_conditioning", True),
        ("enable_dflash_bridges", False),
    ):
        if lc.get(key) != value:
            raise ValueError(f"loop adapter metadata: {key} must be {value!r}")
    begin = _int(lc.get("core_start"), "loop.core_start")
    end = _int(lc.get("core_end"), "loop.core_end")
    coda = _int(lc.get("coda_lora_layers", 0), "loop.coda_lora_layers", minimum=0)
    if not begin < end:
        raise ValueError("loop adapter core and coda layers lie outside the target")
    rank = _int(lc.get("lora_rank"), "loop.lora_rank")
    if _int(lc.get("coda_lora_rank", rank), "loop.coda_lora_rank") != rank:
        raise ValueError("loop adapter coda LoRA rank differs from the core's")
    alpha = _real(lc.get("lora_alpha", 0), "loop.lora_alpha")
    if not alpha > 0:
        raise ValueError("loop adapter lora_alpha must be positive")
    max_passes = _int(lc.get("max_passes"), "loop.max_passes")
    trained = _int(metadata.get("T_max", lc.get("T_max")), "loop.T_max")
    if not 2 <= trained <= max_passes or 3 > max_passes:
        raise ValueError("loop adapter T_max must lie in [2, max_passes]")
    width = (store.describe("workspace_entry.norm_s.weight").shape[-1]
             if store.has("workspace_entry.norm_s.weight") else 0)
    if lc.get("delta_rms_match", False) is not False:
        raise ValueError("loop adapter metadata: a version-2 adapter has no delta_rms_match")
    return Adapter(
        layout=V2, store=store, width=width, core=(begin, end), coda_lora_layers=coda,
        lora_rank=rank, coda_lora_rank=rank, router_rank=0, coda_router_rank=0,
        lora_alpha=alpha, mixer_rank=_int(lc.get("mixer_rank"), "loop.mixer_rank"),
        entry_rank=_int(lc.get("entry_rank"), "loop.entry_rank"),
        mixer_layers=tuple(range(begin, end)), mixer_source="core_exit",
        entry_scale="rms_match", gate_slots=max_passes - 1, trained_passes=trained,
        max_passes=max_passes, passes=3, cd_omega=0.15, cd_reference="previous",
        cd_rms_match=True, cd_scope="stack", delta_scale="raw",
        modules=_modules(names, V2, (begin, end)), bridges=(), zero_modules={}, dropped=())


def _read_next(metadata, lc, store, names, layout) -> Adapter:
    """The version-3 and version-1 layouts. A version-3 layout, and version-1 metadata that
    loopedqwen-next reads as version 3, take the defaults of alesha-pro's release (mul_ref_rms,
    core-exit mixers, LoopCD over the whole stack against the previous pass at omega 0); other
    version-1 metadata takes LoopNextConfig's (rms_match, layer-tap mixers, LoopCD per stream
    against the first pass at omega 0.15, four trained passes)."""
    v3 = layout == V3 or bool(
        metadata.get("version") == 3 or lc.get("version") == 3 or "lora_moe_router" in lc
        or "router_lora_rank" in lc
        or (lc.get("mode") == "gated_workspace" and "mixer_layers" not in lc))
    if lc.get("per_pass_conditioning", True) is not True:
        raise ValueError("loop adapter metadata: per_pass_conditioning must be true (every "
                         "published adapter conditions on the pass)")
    if lc.get("mode", "gated_workspace") != "gated_workspace":
        raise ValueError("loop adapter metadata: mode must be 'gated_workspace'")
    steps = _indices(names, r"core_steps\.(\d+)\.")
    begin = _int(lc.get("core_start", 16), "loop.core_start")
    end = _int(lc.get("core_end", begin + (steps[-1] + 1 if steps else 16)), "loop.core_end")
    if not begin < end:
        raise ValueError("loop adapter: core_end must exceed core_start")
    core = (begin, end)
    stored_modules = _modules(names, layout, core)
    if any(layer < begin for layer in stored_modules):
        raise ValueError("loop adapter: an update lies before the core")
    # The coda the adapter declares or stores, zero updates included.
    coda = max((layer + 1 - end for layer in stored_modules if layer >= end), default=0)
    modules, zero_modules, dropped = _live_modules(store, layout, core, stored_modules)

    def rank_of(name):
        return store.describe(name).shape[0] if store.has(name) else 0

    def region_rank(layers, router):
        found = {rank_of(_lora_name(layout, core, layer, module, "lora_a"))
                 for layer in layers for module in modules.get(layer, ())
                 if (module == ROUTER) == router}
        if len(found) > 1:
            raise ValueError("loop adapter: the updates of one region have several ranks")
        return found.pop() if found else 0

    coda = max([coda] + [i + 1 for i in _indices(names, r"coda\.(\d+)\.")])
    declared = lc.get("coda_lora_layers")
    if declared is not None:
        if _int(declared, "loop.coda_lora_layers", minimum=0) < coda:
            raise ValueError("loop adapter: coda updates lie past coda_lora_layers")
        coda = declared
    ranks = {
        "lora_rank": (region_rank(range(begin, end), False), ("lora_rank",)),
        "coda_lora_rank": (region_rank(range(end, end + coda), False), ("coda_lora_rank",)),
        "router_rank": (region_rank(range(begin, end), True),
                        ("router_lora_rank", "gate_lora_rank")),
        "coda_router_rank": (region_rank(range(end, end + coda), True),
                             ("coda_router_lora_rank", "coda_gate_lora_rank")),
    }
    for value, keys in ranks.values():
        for key in keys:
            if value and lc.get(key) not in (None, value):
                raise ValueError(f"loop adapter: {key} {lc[key]} differs from its tensors' {value}")
    alpha = _real(lc.get("lora_alpha", 32.0), "loop.lora_alpha")
    if not alpha > 0:
        raise ValueError("loop adapter lora_alpha must be positive")

    if layout == V1:
        mixers = _indices(names, r"cross_pass_mixers\.(\d+)\.")
        mixer_down = f"cross_pass_mixers.{mixers[0]}.mix_a" if mixers else ""
    else:
        mixers = [begin + s for s in _indices(names, r"core_steps\.(\d+)\.mixer\.")]
        mixer_down = f"core_steps.{mixers[0] - begin}.mixer.mix_a" if mixers else ""
    declared = lc.get("mixer_layers")
    if declared is not None and sorted(declared) != mixers:
        raise ValueError("loop adapter: mixer_layers differs from its mixers' tensors")
    if not mixers or any(not begin <= layer < end for layer in mixers):
        raise ValueError("loop adapter: its mixers must lie in the core")

    source = lc.get("mixer_source", "core_exit" if v3 else "layer_tap")
    scale = lc.get("s_hat_mode", "mul_ref_rms" if v3 else "rms_match")
    scope = lc.get("loop_cd_rms_mode", "global" if v3 else "per_stream")
    reference = lc.get("loop_cd_ref", "prev" if v3 else "first")
    for key, value, allowed in (("mixer_source", source, ("core_exit", "layer_tap")),
                                ("s_hat_mode", scale, ("rms_match", "mul_ref_rms")),
                                ("loop_cd_rms_mode", scope, ("global", "per_stream")),
                                ("loop_cd_ref", reference, ("prev", "first"))):
        if value not in allowed:
            raise ValueError(f"loop adapter metadata: {key} must be one of {allowed}")
    rms_match = lc.get("loop_cd_rms_match", True)
    if type(rms_match) is not bool:
        raise ValueError("loop adapter metadata: loop_cd_rms_match must be a boolean")
    delta_match = lc.get("delta_rms_match", False)
    if type(delta_match) is not bool:
        raise ValueError("loop adapter metadata: delta_rms_match must be a boolean")
    omega = _real(lc.get("loop_cd_omega", 0.0 if v3 else 0.15), "loop.loop_cd_omega")

    max_passes = _int(lc.get("max_passes", 8), "loop.max_passes", minimum=2)
    slots = store.describe("workspace_entry.g_state_pass").shape[0]
    if slots != max_passes - 1:
        raise ValueError("loop adapter: its gate tables hold other than max_passes - 1 rows")
    trained = lc.get("max_trained_passes")
    if trained is None:
        tmax = metadata.get("T_max", lc.get("T_max", lc.get("t_max")))
        trained = (max_passes + 1 if tmax is None else tmax) if v3 else 4
    trained = _int(trained, "loop.max_trained_passes", minimum=2)
    passes = _int(lc.get("num_passes", 3), "loop.num_passes")
    if passes > max_passes:
        raise ValueError("loop adapter: num_passes exceeds max_passes")

    return Adapter(
        layout=layout, store=store,
        width=prod(store.describe("workspace_entry.norm_s.weight").shape), core=core,
        coda_lora_layers=coda, lora_rank=ranks["lora_rank"][0],
        coda_lora_rank=ranks["coda_lora_rank"][0], router_rank=ranks["router_rank"][0],
        coda_router_rank=ranks["coda_router_rank"][0], lora_alpha=alpha,
        mixer_rank=rank_of(mixer_down), entry_rank=rank_of("workspace_entry.entry_a"),
        mixer_layers=tuple(mixers), mixer_source=source,
        entry_scale="reference_rms" if scale == "mul_ref_rms" else scale, gate_slots=slots,
        trained_passes=trained, max_passes=max_passes, passes=passes, cd_omega=omega,
        cd_reference="previous" if reference == "prev" else "first", cd_rms_match=rms_match,
        cd_scope="stack" if scope == "global" else "stream",
        delta_scale="rms_match" if delta_match else "raw", modules=modules,
        bridges=tuple(sorted(n for n in names if _BRIDGE.fullmatch(n))) if layout == V3 else (),
        zero_modules=zero_modules, dropped=dropped)


class Writer:
    """Adds an adapter's tensors as FP32 parameters named loop/<name> through a family's builder
    and checks at the end that every stored tensor became one (version-3 bridges and the zero
    updates the reader left out excepted)."""

    def __init__(self, builder, adapter: Adapter, *, layer_offset: int = 0):
        self.builder = builder
        self.adapter = adapter
        # Subtracted from the adapter's layer numbers: a layer slice's first source layer.
        self.layer_offset = layer_offset
        self.used: set[str] = set()

    def layer(self, layer: int) -> str:
        return f"layers/{layer - self.layer_offset}/"

    def add(self, name: str, ref: TensorRef, shape, *, rows=None, source_shape=None):
        """loop/`name` from `ref`, as stored (or rows of it) when the shapes agree; a version-1
        stack vector flattened, and a version-1 norm as its gain."""
        shape = tuple(shape)
        self.used.add(ref.name)
        expected = shape if source_shape is None else tuple(source_shape)
        if ref.shape == expected and not ref.zero_centred:
            self.builder.add("loop/" + name, self.adapter.store, ref.name, shape, direct="fp32",
                             rows=rows, source_shape=source_shape)
            return
        if self.adapter.layout != V1 or rows is not None or prod(ref.shape) != prod(shape):
            raise ValueError(f"{ref.name}: stored {ref.shape} does not hold loop/{name} {shape}")
        self.builder.model.add(Parameter(
            "loop/" + name, shape, _flat_source(self.adapter.store, ref, shape),
            lambda selected, format=None, ref=ref, shape=shape: _flat_source(
                selected, ref, shape, format),
            (), "fp32", residency="loop"))

    def finish(self):
        unused = sorted(set(self.adapter.store.weight_map) - self.used
                        - set(self.adapter.bridges) - set(self.adapter.dropped))
        if unused:
            raise ValueError(f"loop adapter tensors without a parameter: {unused[:4]}")


def _flat_source(store, ref: TensorRef, shape, format=None) -> LogicalSource:
    if format is not None:
        raise ValueError(f"{ref.name}: a loop parameter is stored as its FP32 values")

    def read(begin, end):
        info = store.describe(ref.name)
        if tuple(info.shape) != ref.shape:
            raise ValueError(f"{ref.name}: expected source shape {ref.shape}, got {info.shape}")
        values = store.read_flat(ref.name, begin, end).to(torch.float32)
        # loopedqwen-next GroupedRMSNorm: x * inv_rms * (1.0 + weight), the sum in FP32.
        return values + 1.0 if ref.zero_centred else values

    label = f"{store.path}:{ref.name}" + (" + 1" if ref.zero_centred else "")
    return LogicalSource(shape, label, read)


def write_entry(writer: Writer, width: int):
    """The workspace entry: loop/entry/*."""
    a = writer.adapter
    slots = a.gate_slots
    writer.add("entry/state_norm", a.entry("state_norm"), (width,))
    writer.add("entry/anchor_norm", a.entry("anchor_norm"), (width,))
    writer.add("entry/down", a.entry("down"), (a.entry_rank, 2 * width))
    writer.add("entry/up", a.entry("up"), (width, a.entry_rank))
    for role in ("state_gate", "mix_gate"):
        writer.add("entry/" + role, a.entry(role), (width,))
        writer.add("entry/" + role + "_pass", a.entry(role + "_pass"), (slots, width))
        writer.add("entry/" + role + "_remaining", a.entry(role + "_remaining"), (slots, width))


def write_mixer(writer: Writer, layer: int, width: int):
    """A core layer's cross-pass mixer: loop/layers/L/mixer/*."""
    a = writer.adapter
    slots, prefix = a.gate_slots, writer.layer(layer) + "mixer/"
    writer.add(prefix + "norm", a.mixer(layer, "norm"), (width,))
    writer.add(prefix + "down", a.mixer(layer, "down"), (a.mixer_rank, width))
    writer.add(prefix + "up", a.mixer(layer, "up"), (width, a.mixer_rank))
    for role in ("kappa", "gamma"):
        writer.add(prefix + role, a.mixer(layer, role), (width,))
        writer.add(prefix + role + "_pass", a.mixer(layer, role + "_pass"), (slots, width))
        writer.add(prefix + role + "_remaining", a.mixer(layer, role + "_remaining"),
                   (slots, width))


def write_lora(writer: Writer, layer: int, module: str, role: str, inputs: int, outputs: int, *,
               query: tuple[int, int] | None = None):
    """`module`'s update in `layer` as loop/layers/L/`role`_lora/: down [rank, inputs], up [outputs,
    rank] (an interleaved [heads, 2, head_dim] query's as up_query and up_gate, `query` = (heads,
    head_dim)), and in the core its pass and remaining-pass gate tables."""
    a = writer.adapter
    rank = a.rank(layer, module)
    prefix = writer.layer(layer) + role + "_lora/"
    writer.add(prefix + "down", a.lora(layer, module, "down"), (rank, inputs))
    up = a.lora(layer, module, "up")
    if query is not None:
        heads, d = query
        for part, gate in (("up_query", 0), ("up_gate", 1)):
            writer.add(prefix + part, up, (heads * d, rank), source_shape=(2 * heads * d, rank),
                       rows=tuple((head * 2 * d + gate * d, head * 2 * d + (gate + 1) * d)
                                  for head in range(heads)))
    else:
        writer.add(prefix + "up", up, (outputs, rank))
    if a.in_core(layer):
        writer.add(prefix + "pass_gate", a.lora(layer, module, "pass_gate"), (a.gate_slots, rank))
        writer.add(prefix + "remaining_gate", a.lora(layer, module, "remaining_gate"),
                   (a.gate_slots, rank))


# ---- DeepSeek-V4.1: kforge's sushi export -----------------------------------------------------

DSV41 = "sushi-dsv41-loop-v1"
DSV41_LORA = "exl3-mlx-deepseek-short-text-v1-wide1"
# The trainer's targets: the logical role a DeepSeek-V4.1 block names each update by, and the
# module's key below `blocks.L.` (wo_a's per group, `.g<g>` appended).
DSV41_TARGETS = {
    "wq_a": ("attention/query_a", "attn.linears.wq_a"),
    "wkv": ("attention/kv", "attn.linears.wkv"),
    "wq_b": ("attention/query_b", "attn.linears.wq_b"),
    "wo_a": ("attention/output_a", "attn.linears.wo_a"),
    "wo_b": ("attention/output_b", "attn.linears.wo_b"),
    "shexp_w1": ("moe/shared_gate", "ffn.shared_experts.w1"),
    "shexp_w3": ("moe/shared_up", "ffn.shared_experts.w3"),
    "shexp_w2": ("moe/shared_down", "ffn.shared_experts.w2"),
}


@dataclass(frozen=True)
class HaltHead:
    """A per-token halting head after the core's last block: its store (`w_halt` [hidden],
    `stream_w` [streams], `b_halt` [1]), whether the streams collapse by the softmax of `stream_w`
    or by its values, the probability from which a token halts and the passes it runs at least."""

    store: object
    softmax: bool = True
    threshold: float = 0.5
    min_depth: int = 1


@dataclass(frozen=True)
class StreamAdapter:
    """A DeepSeek-V4.1 loop export: the core [core[0], core[1]) and the coda layers that take
    low-rank updates, the trained passes (entries 1 .. passes - 1), the entry's rank over each
    stream's [2 hidden] inputs, and per region the LoRA rank, alpha, targets and wo_a groups."""

    root: Path
    entry: object
    lora: dict  # "core" / "coda" -> SafetensorsSource
    core: tuple[int, int]
    coda: tuple[int, ...]
    trained_passes: int
    hidden: int
    streams: int
    entry_rank: int
    lora_rank: int
    lora_alpha: float
    targets: tuple[str, ...]
    groups: int
    source: dict
    # Whether the gates take a value for the passes left, and the halting head, if any.
    horizon: bool = False
    halt: HaltHead | None = None

    def horizon_keys(self, q: int) -> list[str | None]:
        """Per count of passes left after pass q, 0 .. trained_passes - 1 - q, the stem of its
        `.gs` and `.gm`: the release's plugin reads the values for 0 passes left where a count has
        none, and adds nothing where that is absent too."""
        names = set(self.entry.weight_map)
        found = [f"entry.horizon.p{q}_r{left}" for left in range(self.trained_passes - q)]
        last = found[0] if found[0] + ".gs" in names else None
        return [stem if stem + ".gs" in names else last for stem in found]

    def lora_store(self, layer: int):
        return self.lora["core" if self.core[0] <= layer < self.core[1] else "coda"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_halt_head(root: Path, meta: dict, open_store, core, hidden: int,
                   streams: int) -> HaltHead | None:
    """The halting head beside the export, or None. The published ones are linear: the streams
    collapsed by learned weights, over their RMS. `halt_head.json`, where the export has one,
    changes the defaults of the release's loader (math_ops.py load_halt_head): the weights through
    softmax, a threshold of 0.5 (`threshold`, or `tau`) from the first pass on (`min_depth` 1)."""
    path = root / "halt_head.safetensors"
    record = meta.get("halt_head")
    if not path.is_file():
        if record:
            raise ValueError(f"{path}: loop.json names a halting head and the file is missing")
        return None
    record = record or {}
    if record.get("layer", core[1] - 1) != core[1] - 1:
        raise ValueError("a halting head reads the output of the core's last block")
    if record.get("sha256") not in (None, _sha256(path)):
        raise ValueError(f"{path}: its SHA-256 differs from loop.json halt_head")
    form_path = root / "halt_head.json"
    form = json.loads(form_path.read_text()) if form_path.is_file() else {}
    known = {"collapse", "stream_softmax", "unit_rms", "threshold", "tau", "min_depth"}
    if not isinstance(form, dict) or set(form) - known:
        raise ValueError(f"{form_path}: expected an object of {sorted(known)}")
    if form.get("collapse", "learned") != "learned" or form.get("unit_rms", True) is not True:
        raise ValueError(f"{form_path}: the engine runs a head over the streams' learned weights "
                         "and the collapsed state's RMS")
    softmax = form.get("stream_softmax", True)
    if type(softmax) is not bool:
        raise ValueError(f"{form_path}: stream_softmax must be a boolean")
    threshold = _real(form.get("threshold", form.get("tau", 0.5)), "halt_head.json threshold")
    if not 0 < threshold < 1:
        raise ValueError(f"{form_path}: the threshold must lie between 0 and 1")
    min_depth = _int(form.get("min_depth", 1), "halt_head.json min_depth")
    store = open_store(path)
    shapes = {"w_halt": (hidden,), "stream_w": (streams,), "b_halt": (1,)}
    if set(store.weight_map) != set(shapes):
        raise ValueError(f"{path}: expected exactly {sorted(shapes)}, found "
                         f"{sorted(store.weight_map)[:6]}")
    for name, shape in shapes.items():
        info = store.describe(name)
        if tuple(info.shape) != shape or info.dtype not in ("BF16", "F32"):
            raise ValueError(f"{name}: expected BF16 or F32 {shape}, found {info.dtype} "
                             f"{tuple(info.shape)}")
    return HaltHead(store=store, softmax=softmax, threshold=threshold, min_depth=min_depth)


def read_stream_adapter(root, open_store) -> StreamAdapter:
    """The export in directory `root`, its safetensors opened with `open_store(path)` (a
    SafetensorsSource). Every file's digest that loop.json and the adapter configs record must
    match, and every tensor the export holds must be one the engine runs."""
    root = Path(root)
    meta = json.loads((root / "loop.json").read_text())
    if not isinstance(meta, dict) or meta.get("format") != DSV41:
        raise ValueError(f"{root}: loop.json is not a {DSV41} export")
    if meta.get("control"):
        raise ValueError("a control export runs its adapters at one pass; the engine runs the "
                         "looped adapter")
    if meta.get("lora_round", "trainer") not in ("trainer", "sushi"):
        raise ValueError("loop.json lora_round must be trainer or sushi")
    if meta.get("delta_rms_match"):
        raise ValueError("loop.json delta_rms_match: an RMS-matched entry delta is not implemented")
    core = meta.get("core")
    if (not isinstance(core, list) or len(core) != 2
            or any(type(v) is not int or v < 0 for v in core) or core[0] >= core[1]):
        raise ValueError("loop.json core must be [start, end)")
    coda = meta.get("coda", [])
    if not isinstance(coda, list) or any(type(v) is not int for v in coda) or \
            coda != list(range(core[1], core[1] + len(coda))):
        raise ValueError("loop.json coda must name the layers right after the core")
    passes = _int(meta.get("passes"), "loop.json passes", minimum=2)
    hidden = _int(meta.get("hidden"), "loop.json hidden")
    streams = _int(meta.get("hc_mult"), "loop.json hc_mult")
    entry_rank = _int(meta.get("entry_rank"), "loop.json entry_rank")
    rank = _int(meta.get("lora_rank"), "loop.json lora_rank")
    scale = _real(meta.get("lora_scale"), "loop.json lora_scale")
    if not scale > 0:
        raise ValueError("loop.json lora_scale must be positive")
    entry_path = root / "entry.safetensors"
    if meta.get("entry_sha256") not in (None, _sha256(entry_path)):
        raise ValueError(f"{entry_path}: its SHA-256 differs from loop.json entry_sha256")
    entry = open_store(entry_path)
    names = set(entry.weight_map)
    expected = {f"entry.p{q}.{f}" for q in range(1, passes) for f in ("gs", "gm", "a", "b")}
    horizon = meta.get("horizon_cond", False)
    if type(horizon) is not bool:
        raise ValueError("loop.json horizon_cond must be a boolean")
    if horizon:
        stems = {f"entry.horizon.p{q}_r{left}" for q in range(1, passes)
                 for left in range(passes - q)}
        stored = {name.rpartition(".")[0] for name in names - expected} & stems
        if not stored:
            raise ValueError(f"{entry_path}: horizon_cond is set and no entry.horizon tensor is "
                             "stored")
        expected |= {f"{stem}.{f}" for stem in stored for f in ("gs", "gm")}
        for name in sorted(names & expected - {f"entry.p{q}.{f}" for q in range(1, passes)
                                               for f in ("gs", "gm", "a", "b")}):
            info = entry.describe(name)
            if tuple(info.shape) != (streams, 1) or info.dtype != "F32":
                raise ValueError(f"{name}: expected F32 {(streams, 1)}, found {info.dtype} "
                                 f"{tuple(info.shape)}")
    if names != expected:
        raise ValueError(f"{entry_path}: expected exactly entry.p<q>.{{gs,gm,a,b}} for q = 1.."
                         f"{passes - 1}, found {sorted(names - expected)[:4] or 'fewer'}")
    for q in range(1, passes):
        for field, shape in (("gs", (streams, hidden)), ("gm", (streams, hidden)),
                             ("a", (2 * hidden, entry_rank)), ("b", (entry_rank, hidden))):
            info = entry.describe(f"entry.p{q}.{field}")
            if tuple(info.shape) != shape or info.dtype != "F32":
                raise ValueError(f"entry.p{q}.{field}: expected F32 {shape}, found "
                                 f"{info.dtype} {tuple(info.shape)}")
    halt = read_halt_head(root, meta, open_store, core, hidden, streams)
    adapters = meta.get("adapters") or {}
    lora, targets, groups, alpha = {}, None, 0, None
    for region, layers in (("core", list(range(*core))), ("coda", coda)):
        if not layers:
            continue
        directory = root / region
        config = json.loads((directory / "adapter_config.json").read_text())
        if config.get("format") != DSV41_LORA:
            raise ValueError(f"{directory}: adapter_config.json is not {DSV41_LORA}")
        if config.get("activation_mode", "checkpoint") != "checkpoint":
            raise ValueError(f"{directory}: activation_mode must be checkpoint")
        if config.get("expert_adapter_layers"):
            raise ValueError(f"{directory}: updates of the routed experts are not implemented")
        if config.get("adapter_layers") != layers:
            raise ValueError(f"{directory}: adapter_layers must be the {region}'s {layers}")
        if _int(config.get("rank"), f"{region} rank") != rank:
            raise ValueError(f"{directory}: its rank differs from loop.json lora_rank")
        region_alpha = _real(config.get("alpha"), f"{region} alpha")
        if abs(region_alpha / rank - scale) > 1e-6 * scale:
            raise ValueError(f"{directory}: alpha / rank differs from loop.json lora_scale")
        region_targets = config.get("targets")
        if not isinstance(region_targets, list) or not region_targets or \
                set(region_targets) - set(DSV41_TARGETS):
            raise ValueError(f"{directory}: targets must be among {sorted(DSV41_TARGETS)}")
        if targets is not None and sorted(region_targets) != list(targets):
            raise ValueError("the core's and the coda's adapters update different targets")
        targets = tuple(sorted(region_targets))
        alpha = region_alpha
        if "wo_a" in targets:
            groups = _int(config.get("wo_a_groups"), f"{region} wo_a_groups")
        path = directory / "adapter.safetensors"
        recorded = (adapters.get(region) or {}).get("adapter_sha256", config.get("adapter_sha256"))
        if recorded not in (None, _sha256(path)):
            raise ValueError(f"{path}: its SHA-256 differs from the recorded adapter_sha256")
        lora[region] = open_store(path)
    if targets is None:
        raise ValueError(f"{root}: the export holds no low-rank updates")
    adapter = StreamAdapter(
        root=root, entry=entry, lora=lora, core=(core[0], core[1]), coda=tuple(coda),
        trained_passes=passes, hidden=hidden, streams=streams, entry_rank=entry_rank,
        lora_rank=rank, lora_alpha=alpha, targets=targets, groups=groups,
        source=dict(meta.get("source") or {}), horizon=horizon, halt=halt)
    for name, rank_value in (("entry_rank", entry_rank), ("lora_rank", rank)):
        if rank_value % 4 or rank_value > 128:
            raise ValueError(f"loop adapter {name} must be a multiple of four up to 128")
    return adapter


def stream_lora_keys(adapter: StreamAdapter, layer: int, target: str) -> list[str]:
    """The keys without `.lora_a` / `.lora_b` of `target`'s update in `layer`: one, or one per
    group for wo_a."""
    module = f"blocks.{layer}.{DSV41_TARGETS[target][1]}"
    if target == "wo_a":
        return [f"{module}.g{g}" for g in range(adapter.groups)]
    return [module]
