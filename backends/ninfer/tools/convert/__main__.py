"""Convert explicitly selected local weights into a NInfer artifact."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from collections.abc import Mapping

from tools.artifact.cli import add_artifact_version

from .official_recipes import RECIPES
from .pipeline import convert, describe
from .proposal import DEFAULT_RANKING, add_official_proposal
from .qwen3_5 import _TEXT_ARCHITECTURES as QWEN3_5_ARCHITECTURES
from .qwen3_5 import build_model as build_qwen3_5
from .qwen4_exp import _ARCHITECTURES as QWEN4_EXP_ARCHITECTURES
from .qwen4_exp import has_ple as qwen4_has_ple
from .qwen4_exp import is_dense as qwen4_is_dense
from .qwen4_exp import build_model as build_qwen4_exp
from .qwen4_exp_gguf import RECIPES as QWEN4_EXP_GGUF_RECIPES
from .qwen4_exp_gguf import with_gguf_expert_count, with_mtp_expert_count
from .edge0 import RECIPES as EDGE0_RECIPES
from .edge0 import Edge0Pack, with_latent_moe
from .recipe import Recipe
from .sources.gguf import GGUFFile, open_gguf
from .sources.lora import LoraSource
from .sources.safetensors import SafetensorsSource
from .gguf_blocks import RECIPES as GGUF_RECIPES
from .gemma4 import ARCHITECTURES as GEMMA4_ARCHITECTURES
from .gemma4 import RECIPES as GEMMA4_RECIPES
from .gemma4 import build_model as build_gemma4
from .flint import ARCHITECTURES as FLINT_ARCHITECTURES
from .flint import RECIPES as FLINT_RECIPES
from .flint import build_model as build_flint
from .deepseek_v41 import ARCHITECTURES as DEEPSEEK_V41_ARCHITECTURES
from .deepseek_v41 import RECIPES as DEEPSEEK_V41_RECIPES
from .deepseek_v41 import GGUFShards
from .deepseek_v41 import build_loop_overlay as build_deepseek_v41_loop_overlay
from .deepseek_v41 import build_model as build_deepseek_v41
from .inkling2 import ARCHITECTURES as INKLING2_ARCHITECTURES
from .inkling2 import RECIPES as INKLING2_RECIPES
from .inkling2 import build_model as build_inkling2
from .muse_glimmer import ARCHITECTURES as MUSE_GLIMMER_ARCHITECTURES
from .muse_glimmer import RECIPES as MUSE_GLIMMER_RECIPES
from .muse_glimmer import build_model as build_muse_glimmer
from .hy4_flash import ARCHITECTURES as HY4_FLASH_ARCHITECTURES
from .hy4_flash import RECIPES as HY4_FLASH_RECIPES
from .hy4_flash import Hy4GGUFShards
from .hy4_flash import build_model as build_hy4_flash
from .dspine import RECIPES as DSPINE_RECIPES
from .dspine import build_model as build_dspine
from .dspine import build_dspine2
from .dspine import is_dspine
from .dspine import is_dspine2
from .dmtp import build_model as build_dmtp, is_dmtp
from .dexter import RECIPES as DEXTER_RECIPES
from .dexter import build_model as build_dexter
from .dexter import is_dexter
from .ternary import RECIPES as TERNARY_RECIPES


def usable_cpus(cgroup: Path = Path("/sys/fs/cgroup")) -> int:
    """The CPUs this process may run on, capped by a container's CPU quota (cgroup v2 `cpu.max`,
    v1 `cpu.cfs_quota_us`), as the engine's CPU pool counts them. torch sizes its thread pool by
    the affinity mask alone: 96 threads on a 7.65-CPU quota made the n-gram table hash about 12 times
    slower than 3 threads."""
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    quota = 0.0
    try:
        limit, period = (cgroup / "cpu.max").read_text().split()[:2]
        quota = int(limit) / int(period) if limit != "max" else 0.0
    except (OSError, ValueError):
        try:
            limit = int((cgroup / "cpu" / "cpu.cfs_quota_us").read_text())
            period = int((cgroup / "cpu" / "cpu.cfs_period_us").read_text())
            quota = limit / period if limit > 0 and period > 0 else 0.0
        except (OSError, ValueError):
            pass
    return min(count, max(1, int(quota))) if quota > 0 else max(1, count)


def _open_named_source(name: str, path: Path, block_sources: frozenset[str]):
    if path.suffix == ".gguf":
        # The ternary and GGUF block recipes read their block formats themselves, without gguf-py.
        if name in block_sources:
            return open_gguf(path)
        from .sources.gguf_source import GGUFSource

        return GGUFSource(path)
    return SafetensorsSource(path)


class SourceInputs(Mapping):
    """Named optional sources are opened only when a recipe or component requests one."""

    def __init__(self, base, paths, stack, block_sources, opened=None):
        self._sources = {"base": base, **(opened or {})}
        self._paths = dict(paths)
        self._stack = stack
        self._block_sources = block_sources

    def __getitem__(self, name):
        if name not in self._sources:
            if name not in self._paths:
                raise ValueError(
                    f"selected recipe requires source {name!r}; provide --source {name}=PATH"
                )
            self._sources[name] = self._stack.enter_context(
                _open_named_source(name, self._paths[name], self._block_sources)
            )
        return self._sources[name]

    def __contains__(self, name):
        # Whether the source was given, without opening it (Mapping's default reads the item).
        return name in self._sources or name in self._paths

    def __iter__(self):
        return iter(dict.fromkeys((*self._sources, *self._paths)))

    def __len__(self):
        return len(set(self._sources) | set(self._paths))

    def provenance(self):
        return {
            name: {"path": str(source.path)} for name, source in self._sources.items()
        }


def _pairs(values, label):
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError(f"{label} requires unique NAME=PATH entries")
        result[name] = Path(path)
    return result


def _recipe_parts(value: str):
    """Split a FILE[:function] recipe reference.

    Only a colon followed by a bare identifier is the separator; any other colon -
    such as a Windows drive letter, or one inside a POSIX path component - belongs
    to the path."""
    filename, separator, function = value.rpartition(":")
    if not separator or not function.isidentifier():
        return value, "configure"
    return filename, function


def _layers(value: str):
    match = re.fullmatch(r"([0-9]+)\.\.([0-9]+)", value)
    if match is not None:
        begin, end = map(int, match.groups())
        if begin < end:
            return begin, end
    raise argparse.ArgumentTypeError("expected a zero-based range a..b with a < b; b is excluded")


def _function(value: str):
    recipes = {**RECIPES, **TERNARY_RECIPES, **GGUF_RECIPES, **QWEN4_EXP_GGUF_RECIPES,
               **EDGE0_RECIPES, **GEMMA4_RECIPES, **FLINT_RECIPES, **DEEPSEEK_V41_RECIPES,
               **INKLING2_RECIPES, **MUSE_GLIMMER_RECIPES, **HY4_FLASH_RECIPES, **DSPINE_RECIPES,
               **DEXTER_RECIPES}
    if value in recipes:
        return recipes[value]
    filename, function = _recipe_parts(value)
    path = Path(filename).resolve()
    spec = importlib.util.spec_from_file_location("ninfer_user_recipe", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load recipe file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    result = getattr(module, function)
    if not callable(result):
        raise TypeError(f"{value}: recipe entry must be callable")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="primary checkpoint/config and default resources",
    )
    parser.add_argument(
        "--recipe",
        required=True,
        help="official name or Python file[:function]; defaults to configure in a file",
    )
    parser.add_argument(
        "--override",
        help="Python configuration applied after the selected recipe and proposal",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="named source such as quantized, dflash, dflash2, mtp (replaces the base MTP head) or "
        "loop (a loop adapter's safetensors, its metadata in the .json of the same name); "
        "lora=DIR, a PEFT LoRA adapter merged into the weights of --model while they convert "
        "(the Qwen3.5 core, Qwen3.8-Flash-Next and Qwen4); "
        "for Qwen3.8-Flash-Next pack=FOLDER, an Edge0 release folder, whose skeleton, n-gram table "
        "and MTP block are the defaults of gguf, ngram and mtp",
    )
    parser.add_argument(
        "--components",
        help="comma-separated text,vision,mtp,dflash,dflash2,loop (default text; loop from "
        "--source loop=ADAPTER.safetensors), or loop[,mtp] alone for a loop adapter overlay "
        "(recipe loop_adapter; the engine attaches it with --loop-adapter); for "
        "Qwen3.8-Flash-Next and Qwen4 MoE with PLE text,ngram (the default: the model with its "
        "n-gram table), text (the model alone, its table read from a table artifact at run time) "
        "or ngram (that table artifact), vision, mtp (from --source mtp=MTP.gguf or an HF "
        "safetensors subset) and loop (Flash-Next) beside text, or loop alone for a loop adapter "
        "overlay; "
        "for DeepSeek-V4.1 text,engram (the default), text or engram, and dspark (its drafter, from "
        "--source dspark=DRAFTER.gguf or an STQ pack directory) and vision (its tower, from "
        "--source vision=MMPROJ.gguf and --source bias_vl=BIAS_VL.safetensors) beside text, "
        "with --source edit=EDIT.safetensors an edit of the release's FP8 attn.wo_b and "
        "ffn.shared_experts.w2 matrices in place of the GGUF's, or "
        "loop alone for a loop adapter overlay from --source loop=DIR (kforge's sushi export); "
        "for Inkling 2 vision, dspark and dflash2 (incoai's drafter, from --source dflash2=DIR) "
        "beside text; for Gemma 4 mtp, vision, dflash and dspark (DFlashDraftModel directories, "
        "from --source dflash=DIR and --source dspark=DIR) beside text; for Muse Glimmer vision, "
        "dflash2 (from --source dflash2=DIR, the -assistant directory) and ablation (from --source "
        "ablation=EDIT.safetensors) beside text",
    )
    parser.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="override a final frontend resource; Flash-Next also accepts ngram.hot=PROFILE "
        "to embed a hot-row profile with the stored n-gram table, DeepSeek-V4.1 engram.hot=PROFILE "
        "with the stored Engram table (checked against the Engram hash of --source gguf)",
    )
    parser.add_argument(
        "--layers", type=_layers, metavar="A..B",
        help="Flash-Next or dense Qwen4 qualification slice: source layers A through B-1, rebased "
        "to zero; "
        "retains embedding and head, omits the table when the slice has no PLE",
    )
    parser.add_argument(
        "--proposal",
        action="store_true",
        help="include the existing indexed proposal head",
    )
    parser.add_argument("--proposal-rows", type=int, default=131072)
    parser.add_argument(
        "--mtp-hidden",
        choices=("final_norm", "pre_norm"),
        default="final_norm",
        help="the hidden state the MTP head reads: the final-normed state (the base release's "
        "head) or pre_norm, the last layer's residual (a head calibrated on it, such as the "
        "Looped-Qwen3.8-27B release's)",
    )
    parser.add_argument(
        "--loop-passes", type=int, metavar="N",
        help="a DeepSeek-V4.1 loop adapter overlay (--components loop): the passes the engine runs "
        "by default (default 2, the release's)")
    parser.add_argument(
        "--loop-cd-omega", type=float, metavar="X",
        help="a DeepSeek-V4.1 loop adapter overlay: its default LoopCD-Hidden weight (default 0; "
        "the release recommends 0.3 for its r5a-000250 checkpoint on low-bit weights)")
    parser.add_argument(
        "--loop-cd-ref", choices=("prev", "first"),
        help="a DeepSeek-V4.1 loop adapter overlay: its default LoopCD reference (default prev)")
    parser.add_argument("--ranking", type=Path, default=DEFAULT_RANKING)
    parser.add_argument("--name", help="public instance name saved in metadata")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--ngram-sha256", help="require this SHA-256 of the encoded Flash-Next table before writing")
    parser.add_argument("--compat-bf16", action="store_true",
                        help="preservation recipe only: explicitly reproduce Basalt's BF16 compatibility casts")
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        help="split the artifact into an entry and .part-NNNN files of at most this many bytes "
        "(default: one file)",
    )
    add_artifact_version(parser)
    args = parser.parse_args(argv)
    if args.compat_bf16 and args.recipe != "qwen3_8_flash_next_gguf_preserve":
        raise ValueError("--compat-bf16 requires qwen3_8_flash_next_gguf_preserve")
    if args.ngram_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", args.ngram_sha256):
        raise ValueError("--ngram-sha256 requires 64 hexadecimal digits")
    if "OMP_NUM_THREADS" not in os.environ:
        import torch

        torch.set_num_threads(usable_cpus())
    paths = _pairs(args.source, "source")
    if "base" in paths:
        raise ValueError("select the base source with --model")
    overrides = _pairs(args.resource, "resource")
    with ExitStack() as stack:
        if args.recipe == "mistral5_mxfp4":
            from . import mistral5

            if (paths or overrides or args.layers or args.proposal or args.components or
                    args.override or args.ngram_sha256 or args.loop_passes):
                raise ValueError("Mistral 5 converts text, vision and MTP from --model FOLDER")
            index = args.model / "consolidated.safetensors.index.json"
            model = mistral5.build_model(stack.enter_context(SafetensorsSource(index)))
            recipe = Recipe(model)
            mistral5.configure(model, recipe)
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes, artifact_version=args.artifact_version,
                progress=lambda i, total, job: print(
                    f"[{i+1}/{total}] {job.parameters[0]} {job.spec.format}", flush=True))
            print(describe(report), flush=True)
            return
        if args.model.is_dir() and is_dexter(args.model):
            if set(paths) - {"moments"} or overrides or args.layers or args.proposal or \
                    args.components:
                raise ValueError("Dexter-1 converts whole from its release folder: --model FOLDER "
                                 "--recipe dexter_bf16, or dexter_int8 with --source moments=FILE")
            weights = args.model / "pretrained_model"
            base = stack.enter_context(SafetensorsSource(weights / "model.safetensors"))
            statistics = stack.enter_context(SafetensorsSource(
                weights / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
            sources = {"base": base} | {name: stack.enter_context(SafetensorsSource(path))
                                        for name, path in paths.items()}
            model = build_dexter(args.model, base, statistics, sources.get("moments"))
            recipe = Recipe(model)
            _function(args.recipe)(model, recipe, sources)
            if args.override:
                _function(args.override)(model, recipe, sources)
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": {"base": {"path": str(args.model)}} |
                            {name: {"path": str(path)} for name, path in paths.items()}},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        base = stack.enter_context(SafetensorsSource(args.model))
        architectures = base.config.get("architectures") or [None]
        adapter = None
        if "lora" in paths:
            if architectures[0] not in {*QWEN3_5_ARCHITECTURES, *QWEN4_EXP_ARCHITECTURES}:
                raise ValueError("--source lora merges into a Qwen3.5-core, Qwen3.8-Flash-Next or "
                                 "Qwen4 safetensors checkpoint")
            base = adapter = stack.enter_context(LoraSource(base, paths.pop("lora")))
        if args.ngram_sha256 is not None and (architectures[0] not in QWEN4_EXP_ARCHITECTURES
                                              or not qwen4_has_ple(base.config)):
            raise ValueError("--ngram-sha256 requires Qwen3.8-Flash-Next or Qwen4 MoE with PLE")
        if (args.loop_passes or args.loop_cd_omega is not None or args.loop_cd_ref) and \
                architectures[0] not in DEEPSEEK_V41_ARCHITECTURES:
            raise ValueError("--loop-passes, --loop-cd-omega and --loop-cd-ref set a DeepSeek-V4.1 "
                             "loop adapter overlay's defaults; a Qwen adapter's come from its "
                             "metadata")
        if is_dmtp(base.config) or is_dspine(base.config) or is_dspine2(base.config):
            dmtp = is_dmtp(base.config)
            dspine2 = not dmtp and is_dspine2(base.config)
            component = "dmtp" if dmtp else ("dspine2" if dspine2 else "dspine")
            if (paths or overrides or args.layers or args.proposal
                    or (args.components or component) != component):
                raise ValueError(f"The {component} drafter converts alone with --model DRAFTER "
                                 f"--recipe {component}_bf16. Load it with --draft-model")
            if dmtp and (args.recipe != "dmtp_bf16" or args.override):
                raise ValueError("DMTP requires --recipe dmtp_bf16 without overrides")
            model = (build_dmtp(base) if dmtp
                     else (build_dspine2(base) if dspine2 else build_dspine(base)))
            recipe = Recipe(model)
            if not dmtp:
                _function(args.recipe)(model, recipe, {"base": base})
                if args.override:
                    _function(args.override)(model, recipe, {"base": base})
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": {"base": {"path": str(args.model)}}},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        flash_next = architectures[0] in QWEN4_EXP_ARCHITECTURES
        gemma4 = architectures[0] in GEMMA4_ARCHITECTURES
        flint = architectures[0] in FLINT_ARCHITECTURES
        if architectures[0] in DEEPSEEK_V41_ARCHITECTURES:
            components = tuple((args.components or "text,engram").split(","))
            if components == ("loop",):
                # A loop adapter overlay: kforge's sushi export of Looped DeepSeek-V4.1-Flash.
                if set(paths) != {"loop"} or not Path(paths["loop"]).is_dir() or \
                        args.recipe != "loop_adapter":
                    raise ValueError("a DeepSeek-V4.1 loop adapter overlay converts with --recipe "
                                     "loop_adapter --components loop --source loop=DIR, DIR the "
                                     "export's loop.json, entry.safetensors, core/ and coda/")
                from .loop_adapter import read_stream_adapter
                adapter = read_stream_adapter(
                    paths["loop"], lambda path: stack.enter_context(SafetensorsSource(path)))
                model = build_deepseek_v41_loop_overlay(
                    base, adapter, passes=2 if args.loop_passes is None else args.loop_passes,
                    cd_omega=0.0 if args.loop_cd_omega is None else args.loop_cd_omega,
                    cd_reference="first" if args.loop_cd_ref == "first" else "previous")
                recipe = Recipe(model)
                _function(args.recipe)(model, recipe, {"base": base})
                report = convert(
                    model, recipe, args.out, name=args.name,
                    provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                                "sources": {"base": {"path": str(args.model)},
                                            "loop": {"path": str(paths["loop"])}}},
                    device=args.device, rows_per_chunk=args.rows_per_chunk,
                    max_file_bytes=args.max_file_bytes,
                    artifact_version=args.artifact_version,
                    progress=lambda index, total, job: print(
                        f"[{index+1}/{total}] {job.parameters[0]}: {job.spec.format} "
                        f"{job.spec.shape}", flush=True))
                print(describe(report), flush=True)
                return
            if args.loop_passes or args.loop_cd_omega is not None or args.loop_cd_ref:
                raise ValueError("--loop-passes, --loop-cd-omega and --loop-cd-ref set a "
                                 "DeepSeek-V4.1 loop adapter overlay's defaults")
            if args.layers or "engram" not in paths or (
                    "text" in components and "gguf" not in paths) or (
                    ("dspark" in components) != ("dspark" in paths)) or (
                    ("vision" in components) != ("vision" in paths)) or (
                    "bias_vl" in paths and "vision" not in paths) or (
                    "edit" in paths and "text" not in components):
                raise ValueError("DeepSeek-V4.1 converts its text component from --source "
                                 "gguf=SHARD1.gguf, its Engram table from --source "
                                 "engram=ENGRAM.gguf, with --components ...,dspark its "
                                 "drafter from --source dspark=DRAFTER.gguf (or an STQ pack "
                                 "directory) and with "
                                 "--components ...,vision its vision tower from --source "
                                 "vision=MMPROJ.gguf, for an earlier-layout GGUF with "
                                 "--source bias_vl=BIAS_VL.safetensors, and an edit of the "
                                 "text component's matrices from --source "
                                 "edit=EDIT.safetensors")
            # A table alone reads the model's GGUF only for the Engram hash a profile is checked against.
            gguf = (stack.enter_context(GGUFShards(paths["gguf"]))
                    if "text" in components or "gguf" in paths else None)
            engram = stack.enter_context(GGUFFile(paths["engram"]))
            # A directory is an STQ pack whose drafter (mtp.*) the dspark component stores.
            dspark = None
            if "dspark" in components:
                dspark = stack.enter_context(
                    SafetensorsSource(paths["dspark"]) if Path(paths["dspark"]).is_dir()
                    else GGUFShards(paths["dspark"]))
            vision = (stack.enter_context(GGUFFile(paths["vision"]))
                      if "vision" in components else None)
            bias_vl = (stack.enter_context(SafetensorsSource(paths["bias_vl"]))
                       if "bias_vl" in paths else None)
            edit = (stack.enter_context(SafetensorsSource(paths["edit"]))
                    if "edit" in paths else None)
            model = build_deepseek_v41(base, gguf, components=components, dspark=dspark,
                                       vision=vision, bias_vl=bias_vl,
                                       resource_overrides=overrides, edit=edit)
            recipe = Recipe(model)
            deepseek_sources = ({"base": base, "engram": engram}
                                | ({"gguf": gguf} if gguf is not None else {})
                                | ({"dspark": dspark} if dspark is not None else {})
                                | ({"vision": vision} if vision is not None else {}))
            _function(args.recipe)(model, recipe, deepseek_sources)
            if args.override:
                _function(args.override)(model, recipe, deepseek_sources)
            source_paths = {"base": {"path": str(args.model)},
                            "engram": {"path": str(paths["engram"])}}
            for name in ("gguf", "dspark", "vision", "bias_vl", "edit"):
                if name in paths:
                    source_paths[name] = {"path": str(paths[name])}
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": source_paths},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        if architectures[0] in HY4_FLASH_ARCHITECTURES:
            components = tuple((args.components or "text,engram").split(","))
            if args.layers or ("text" in components and "gguf" not in paths):
                raise ValueError("Hy4-Flash converts its text component from --source "
                                 "gguf=SHARD1.gguf and its Engram table from the last shard "
                                 "or --source engram=ENGRAM.gguf")
            gguf = (stack.enter_context(Hy4GGUFShards(paths["gguf"]))
                    if "gguf" in paths else None)
            engram = (stack.enter_context(GGUFFile(paths["engram"]))
                      if "engram" in paths else None)
            model = build_hy4_flash(base, gguf, components=components, engram=engram,
                                    resource_overrides=overrides)
            recipe = Recipe(model)
            hy4_sources = ({"base": base}
                           | ({"gguf": gguf} if gguf is not None else {})
                           | ({"engram": engram} if engram is not None else {}))
            _function(args.recipe)(model, recipe, hy4_sources)
            if args.override:
                _function(args.override)(model, recipe, hy4_sources)
            source_paths = {"base": {"path": str(args.model)}}
            for name in ("gguf", "engram"):
                if name in paths:
                    source_paths[name] = {"path": str(paths[name])}
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": source_paths},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        if architectures[0] in INKLING2_ARCHITECTURES:
            wanted = (args.components or "text").split(",")
            if ("gguf" not in paths or args.layers or wanted[0] != "text"
                    or not set(wanted) <= {"text", "vision", "dspark", "dflash2"}
                    or len(set(wanted)) != len(wanted)
                    or any((name in wanted) != (name in paths)
                           for name in ("vision", "dspark", "dflash2"))):
                raise ValueError("Inkling 2 converts its text component from --source gguf=FILE; "
                                 "--components text,vision adds its vision tower from --source "
                                 "vision=MMPROJ.gguf, text,dspark its DSpark drafter from --source "
                                 "dspark=DRAFTER.gguf and text,dflash2 its DFlash2 drafter from "
                                 "--source dflash2=DIR")
            gguf = stack.enter_context(open_gguf(paths["gguf"]))
            vision = stack.enter_context(GGUFFile(paths["vision"])) if "vision" in paths else None
            dspark = stack.enter_context(GGUFFile(paths["dspark"])) if "dspark" in paths else None
            dflash2 = (stack.enter_context(SafetensorsSource(paths["dflash2"]))
                       if "dflash2" in paths else None)
            model = build_inkling2(base, gguf, vision=vision, dspark=dspark, dflash2=dflash2,
                                   resource_overrides=overrides)
            recipe = Recipe(model)
            inkling_sources = ({"base": base, "gguf": gguf} | ({"vision": vision} if vision else {})
                               | ({"dspark": dspark} if dspark else {})
                               | ({"dflash2": dflash2} if dflash2 else {}))
            _function(args.recipe)(model, recipe, inkling_sources)
            if args.override:
                _function(args.override)(model, recipe, inkling_sources)
            source_paths = {"base": {"path": str(args.model)},
                            "gguf": {"path": str(paths["gguf"])}}
            for name in ("vision", "dspark", "dflash2"):
                if name in paths:
                    source_paths[name] = {"path": str(paths[name])}
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": source_paths},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        if architectures[0] in MUSE_GLIMMER_ARCHITECTURES:
            wanted = (args.components or "text").split(",")
            if (args.layers or wanted[0] != "text" or len(set(wanted)) != len(wanted)
                    or not set(wanted) <= {"text", "vision", "dflash2", "ablation"}
                    or set(paths) - {"gguf"} != set(wanted) - {"text", "vision"}
                    or ("gguf" in paths) != (args.recipe == "muse_glimmer_gguf")):
                raise ValueError("Muse Glimmer converts its text component from --model, Meta's "
                                 "NVFP4 or INT4 directory, or with muse_glimmer_gguf from --source "
                                 "gguf=FILE beside the NVFP4 directory. --components text,vision adds its vision tower "
                                 "from the same directory, text,dflash2 its DFlash2 drafter from "
                                 "--source dflash2=DIR (the -assistant directory) and "
                                 "text,ablation a directional ablation from --source "
                                 "ablation=EDIT.safetensors")
            dflash2 = (stack.enter_context(SafetensorsSource(paths["dflash2"]))
                       if "dflash2" in paths else None)
            ablation = (stack.enter_context(SafetensorsSource(paths["ablation"]))
                        if "ablation" in paths else None)
            gguf = stack.enter_context(open_gguf(paths["gguf"])) if "gguf" in paths else None
            model = build_muse_glimmer(base, vision="vision" in wanted, dflash2=dflash2,
                                       ablation=ablation, gguf=gguf, resource_overrides=overrides)
            recipe = Recipe(model)
            muse_sources = ({"base": base} | ({"dflash2": dflash2} if dflash2 else {})
                            | ({"ablation": ablation} if ablation else {})
                            | ({"gguf": gguf} if gguf else {}))
            _function(args.recipe)(model, recipe, muse_sources)
            if args.override:
                _function(args.override)(model, recipe, muse_sources)
            source_paths = {"base": {"path": str(args.model)}}
            for name in ("gguf", "dflash2", "ablation"):
                if name in paths:
                    source_paths[name] = {"path": str(paths[name])}
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": source_paths},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        if flint:
            if "gguf" not in paths or args.layers or (args.components or "text") != "text":
                raise ValueError("Flint converts its text component from --source gguf=FILE")
            gguf = stack.enter_context(open_gguf(paths["gguf"]))
            model = build_flint(base, gguf, resource_overrides=overrides)
            recipe = Recipe(model)
            flint_sources = {"base": base, "gguf": gguf}
            _function(args.recipe)(model, recipe, flint_sources)
            if args.override:
                _function(args.override)(model, recipe, flint_sources)
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": {"base": {"path": str(args.model)},
                                        "gguf": {"path": str(paths["gguf"])}}},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        if gemma4:
            wanted = (args.components or "text").split(",")
            optional = ("mtp", "vision", "dflash", "dspark")
            if ("gguf" not in paths or args.layers or wanted[0] != "text"
                    or not set(wanted) <= {"text", *optional}
                    or len(set(wanted)) != len(wanted)
                    or any((name in wanted) != (name in paths) for name in optional)):
                raise ValueError("Gemma 4 converts its text component from --source gguf=FILE; "
                                 "--components text,mtp adds its assistant from --source "
                                 "mtp=FILE, text,vision its vision tower from --source "
                                 "vision=MMPROJ.gguf, text,dflash a DFlash drafter from --source "
                                 "dflash=DIR and text,dspark a DSpark drafter from --source "
                                 "dspark=DIR")
            gguf = stack.enter_context(open_gguf(paths["gguf"]))
            mtp = stack.enter_context(open_gguf(paths["mtp"])) if "mtp" in paths else None
            vision = stack.enter_context(GGUFFile(paths["vision"])) if "vision" in paths else None
            drafters = {name: stack.enter_context(SafetensorsSource(paths[name]))
                        for name in ("dflash", "dspark") if name in paths}
            model = build_gemma4(base, gguf, mtp=mtp, vision=vision, drafters=drafters,
                                 resource_overrides=overrides)
            recipe = Recipe(model)
            gemma_sources = ({"base": base, "gguf": gguf} | ({"mtp": mtp} if mtp else {})
                             | ({"vision": vision} if vision else {}) | drafters)
            _function(args.recipe)(model, recipe, gemma_sources)
            if args.override:
                _function(args.override)(model, recipe, gemma_sources)
            source_paths = {"base": {"path": str(args.model)},
                            "gguf": {"path": str(paths["gguf"])}}
            for name in optional:
                if name in paths:
                    source_paths[name] = {"path": str(paths[name])}
            report = convert(
                model, recipe, args.out, name=args.name,
                provenance={"converter": f"ninfer-v{args.artifact_version}", "recipe": args.recipe,
                            "sources": source_paths, "resource_edits": model.resource_edits},
                device=args.device, rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                artifact_version=args.artifact_version,
                progress=lambda index, total, job: print(
                    f"[{index+1}/{total}] {job.parameters[0]}"
                    + (f" (+{len(job.parameters)-1})" if len(job.parameters) > 1 else "")
                    + f": {job.spec.format} {job.spec.shape}", flush=True))
            print(describe(report), flush=True)
            return
        if args.layers is not None and not flash_next:
            raise ValueError("--layers is implemented for Qwen3.8-Flash-Next and dense Qwen4")
        if flash_next and qwen4_is_dense(base.config) and ({"gguf", "pack"} & set(paths)):
            raise ValueError("dense Qwen4 converts from its safetensors checkpoint: no GGUF "
                             "layout of it exists")
        # Flash-Next's MTP GGUF is read block by block, as its model shard is.
        block_sources = frozenset(("ternary", "gguf", "ngram") + (("mtp",) if flash_next else ()))
        opened = {}
        if "pack" in paths:
            if not flash_next:
                raise ValueError("--source pack names an Edge0 release of Qwen3.8-Flash-Next")
            # An Edge0 release: a latent MoE beside the skeleton, table and MTP block it ships.
            pack = opened["pack"] = stack.enter_context(Edge0Pack(paths["pack"]))
            paths.setdefault("gguf", pack.skeleton)
            paths.setdefault("ngram", pack.table)
            pack.check_tokenizer(overrides.get("tokenizer.json", Path(args.model) / "tokenizer.json"))
            base.config = with_latent_moe(base.config, pack)
        sources = SourceInputs(base, paths, stack, block_sources, opened)
        if args.components is None:
            components = (("text", "ngram") if flash_next and qwen4_has_ple(base.config)
                          else ("text",))
        else:
            components = tuple(args.components.split(","))
        if len(components) != len(set(components)):
            raise ValueError("components must not repeat")
        companions = {
            key: sources[key] for key in ("dflash", "dflash2") if key in components
        }
        if "mtp" in components and "mtp" in paths:
            companions["mtp"] = sources["mtp"]
        loop_options = {}
        if "loop" in components:
            if "loop" not in paths:
                raise ValueError("--components ...,loop requires --source loop=ADAPTER.safetensors")
            companions["loop"] = sources["loop"]
            loop_options["loop_metadata"] = json.loads(
                paths["loop"].with_suffix(".json").read_text())
        if args.mtp_hidden != "final_norm":
            if flash_next:
                raise ValueError("--mtp-hidden converts Qwen3.5 models")
            loop_options["mtp_hidden"] = args.mtp_hidden
        build_model = build_qwen4_exp if flash_next else build_qwen3_5
        if build_model is build_qwen4_exp and "gguf" in paths:
            # An expert-pruned release takes the model's config with its own expert count.
            base.config = with_gguf_expert_count(base.config, paths["gguf"])
        if args.recipe in ("qwen3_8_flash_next_nvfp4", "qwen3_8_flash_next_nvfp4_hc8",
                           "qwen3_8_flash_next_nvfp4_hc12"):
            if not flash_next or qwen4_is_dense(base.config):
                raise ValueError(f"{args.recipe} converts a Qwen4 MoE checkpoint")
            from .qwen4_exp_nvfp4 import with_expert_scales
            base.config = with_expert_scales(base.config)
        if args.recipe == "qwen3_8_flash_next_gguf_preserve":
            if not flash_next or ("text" in components and "gguf" not in paths):
                raise ValueError("the preservation recipe requires Flash-Next and --source gguf for text")
            from .qwen4_exp_preserve import model_config
            base.config = model_config(base.config)
        if build_model is build_qwen4_exp and "mtp" in components and isinstance(
            companions.get("mtp"), GGUFFile
        ):
            # The MTP block keeps the experts its GGUF holds, whatever the model kept.
            base.config = with_mtp_expert_count(base.config, paths["mtp"])
        model = build_model(
            base,
            components=components,
            companions=companions,
            resource_overrides=overrides,
            **({"layers": args.layers} if flash_next else {}),
            **loop_options,
        )
        if model.overlay and args.proposal:
            raise ValueError("--proposal belongs to the text component, which an overlay lacks")
        recipe = Recipe(model)
        if args.recipe == "qwen3_8_flash_next_gguf_preserve":
            _function(args.recipe)(model, recipe, sources, compat_bf16=args.compat_bf16)
        else:
            _function(args.recipe)(model, recipe, sources)
        if args.proposal:
            add_official_proposal(recipe, ranking=args.ranking, rows=args.proposal_rows)
        if args.override:
            _function(args.override)(model, recipe, sources)

        if args.ngram_sha256 is not None:
            expected = args.ngram_sha256.lower()
            actual = model.components.get("ngram", {}).get("config", {}).get("table_sha256")
            if actual != expected:
                raise ValueError(f"n-gram table SHA-256 mismatch: expected {expected}, got {actual}")

        def progress(index, total, job):
            label = job.parameters[0]
            if len(job.parameters) > 1:
                label += f" (+{len(job.parameters)-1})"
            print(
                f"[{index+1}/{total}] {label}: {job.spec.format} {job.spec.shape}",
                flush=True,
            )

        provenance = {
            "converter": f"ninfer-v{args.artifact_version}",
            "recipe": args.recipe,
            "sources": sources.provenance(),
        }
        if adapter is not None:
            provenance["sources"]["lora"] = {"path": str(adapter.adapter_path),
                                             "updated_tensors": len(adapter.updated)}
        if args.compat_bf16:
            provenance["compat_bf16"] = True
        if args.override:
            provenance["override"] = args.override
        if args.layers is not None:
            provenance["source_layers"] = list(model.source_layers)
        if args.proposal:
            provenance["ranking"] = str(args.ranking)
        report = convert(
            model,
            recipe,
            args.out,
            name=args.name,
            provenance=provenance,
            device=args.device,
            rows_per_chunk=args.rows_per_chunk,
            max_file_bytes=args.max_file_bytes,
            artifact_version=args.artifact_version,
            progress=progress,
            check=None if adapter is None else adapter.require_read,
        )
        print(describe(report), flush=True)
        if adapter is not None:
            print(f"{len(adapter.updated)} tensors updated by the LoRA adapter", flush=True)


if __name__ == "__main__":
    main()
