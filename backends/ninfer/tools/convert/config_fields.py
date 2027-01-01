"""Typed reads of checkpoint config fields shared by the architecture adapters."""

from __future__ import annotations

from math import isfinite
import struct


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def _f32(value, name):
    if type(value) not in (float, int):
        raise ValueError(f"{name}: expected a real value")
    try:
        result = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(f"{name}: not representable as F32") from error
    if not isfinite(result) or result <= 0:
        raise ValueError(f"{name}: expected positive finite F32")
    return result


def _fixed(config, key, value, label):
    if key in config and (
        config[key] != value
        or isinstance(value, bool)
        and type(config[key]) is not bool
    ):
        raise ValueError(f"{label}.{key}: expected {value!r}, got {config[key]!r}")


def _rope_source(raw: dict, label: str, *, yarn: bool = False) -> dict:
    """The merged RoPE fields of a config. With `yarn` a config may scale its rotation by YaRN
    (_yarn_window reads the factor); any other scaling is refused."""

    rope = {}
    for field in ("rope_scaling", "rope_parameters"):
        value = raw.get(field)
        if value is None:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{label}.{field}: expected an object")
        scaled = yarn and "yarn" in (value.get("type"), value.get("rope_type"))
        for alias in ("type", "rope_type"):
            _fixed(value, alias, "yarn" if scaled else "default", label + "." + field)
        if not scaled and "factor" in value and _f32(value["factor"], label + ".factor") != 1.0:
            raise ValueError(f"{label}: scaled RoPE is not implemented")
        for key, item in value.items():
            if key in rope and rope[key] != item:
                raise ValueError(f"{label}: conflicting RoPE field {key}")
            rope[key] = item
    return rope


def _yarn_window(rope: dict, positions: int, label: str) -> tuple[int, float | None]:
    """The native window and the YaRN factor of a config whose own rotation is scaled
    (`rope_type: yarn`, as Agnes-3.1-Pro's: factor 4 over 262,144 positions at any length), or
    `positions` and None. The Engine applies the factor unless its options name another one."""

    if "yarn" not in (rope.get("type"), rope.get("rope_type")):
        return positions, None
    # What the Engine's YaRN is fixed to (include/ninfer/ops/rope.h), and transformers' defaults.
    for key, value in (("beta_fast", 32), ("beta_slow", 1), ("truncate", True)):
        if rope.get(key) is not None:
            _fixed(rope, key, value, label)
    for key in ("attention_factor", "mscale", "mscale_all_dim"):
        if rope.get(key) is not None:
            raise ValueError(f"{label}.{key}: only YaRN's own attention factor is implemented")
    factor = _f32(rope.get("factor"), label + ".factor")
    if not 1.0 < factor <= 4.0:
        raise ValueError(f"{label}.factor: YaRN's factor must be above 1 and at most 4")
    native = rope.get("original_max_position_embeddings")
    return positions if native is None else _positive(
        native, label + ".original_max_position_embeddings"), factor
