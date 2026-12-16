"""The conversion report's quantization error against the values the artifact stores."""

from __future__ import annotations

import json

import pytest
import torch

from tools.artifact.codecs.fp8_row import dequantize_fp8_row_scaled
from tools.artifact.codecs.row_split import dequantize_row_split
from tools.artifact.reader import Artifact
from tools.convert.methods import cast_direct, fp8_row_maxabs, grouped_absmax, grouped_search
from tools.convert.model import Model, Parameter
from tools.convert.pipeline import convert, describe
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source


def stored_values(payload: bytes, format: str, shape: tuple[int, int]) -> torch.Tensor:
    if format == "bf16":
        return torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(shape).double()
    if format == "fp8_e4m3fn_row_bf16":
        return dequantize_fp8_row_scaled(payload, shape).double()
    return dequantize_row_split(payload, format, shape, dtype=torch.float64)


@pytest.mark.parametrize("format,method", [
    ("q8_g32_fp16", grouped_absmax),
    ("q4_g64_fp16", grouped_search),
    ("q6_g64_fp16", grouped_absmax),
    ("fp8_e4m3fn_row_bf16", fp8_row_maxabs),
    ("bf16", cast_direct),
])
def test_the_report_states_the_error_of_the_stored_values(tmp_path, format, method):
    shape = (70, 192)
    generator = torch.Generator().manual_seed(7)
    weights = {name: torch.randn(shape, generator=generator) * scale
               for name, scale in (("a", 0.02), ("b", 3.0))}
    # One group of `b` holds an outlier, so its relative error is the larger one.
    weights["b"][5, 3] = 400.0
    model = Model({"text": {"config": {}}})
    for name, values in weights.items():
        model.add(Parameter(name, shape, array_source(values, name)))
    recipe = Recipe(model)
    recipe.assign(tuple(weights), format=format, method=method)
    path = tmp_path / "model.ninfer"
    report = convert(model, recipe, path, device="cpu", rows_per_chunk=32)
    assert json.loads((tmp_path / "model.ninfer.conversion.json").read_text()) == json.loads(
        json.dumps(report, default=str))

    squared = energy = 0.0
    errors = {}
    with Artifact(path) as artifact:
        for entry in report["methods"]:
            (name,) = entry["parameters"]
            stored = stored_values(artifact.read_object(entry["object"]), format, shape)
            source = weights[name].double()
            error, power = float((stored - source).square().sum()), float(source.square().sum())
            assert entry["relative_error"] == pytest.approx((error / power) ** 0.5, rel=1e-5)
            errors[name] = entry["relative_error"]
            squared, energy = squared + error, energy + power
    summary = report["quantization_error"][format]
    assert summary["objects"] == 2
    assert summary["relative_error"] == pytest.approx((squared / energy) ** 0.5, rel=1e-5)
    worst = sorted(errors, key=lambda name: -errors[name])
    assert [list(item["parameters"]) for item in summary["largest"]] == [[name] for name in worst]
    assert f"{format}: 2 tensors, relative error" in describe(report)
    assert describe(report).endswith(f" in {worst[0]}")


def test_exact_values_have_no_error(tmp_path):
    model = Model({"text": {"config": {}}})
    model.add(Parameter("w", (4, 64), array_source(torch.ones(4, 64, dtype=torch.bfloat16), "w")))
    recipe = Recipe(model)
    recipe.assign("w", format="bf16", method=cast_direct)
    report = convert(model, recipe, tmp_path / "exact.ninfer", device="cpu")
    assert report["quantization_error"] == {}
    assert "relative_error" not in report["methods"][0]
    assert describe(report).count("\n") == 0
