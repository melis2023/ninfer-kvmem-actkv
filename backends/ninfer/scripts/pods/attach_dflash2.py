#!/usr/bin/env python3
"""Append a DFlash2 drafter to a Qwen4Exp target (Qwen3.8-Flash-Next, Qwen4-35B-A3B) unchanged.

From a llama.cpp GGUF (``--gguf``), every drafter matrix keeps its ggml blocks as stored
(``gguf_blocks_v1``); the norms and the convolution bases, F32 words in the GGUF whose values are
BF16, become BF16 words (a value that is not BF16 is refused). The selector reads its two codebooks
as Q4_0 rows or BF16 words; ``--codebooks-gguf`` takes them from a Q4_0 GGUF of the same drafter
where ``--gguf`` stores another type (Q8_0). From an SGLang safetensors release
(``--safetensors``, RadixArk's Qwen4-35B-A3B drafter), every tensor keeps its BF16 words, or
``--matrix-format q8_0`` or ``q4_0`` stores the projections as ggml Q8_0 or Q4_0 blocks
(quantize_row_q8_0_ref, quantize_row_q4_0_ref); the selector's codebooks stay BF16 either way. Each layer's context K/V projections share the block's
own K/V objects, as in the official recipe, and the drafter invokes the target's output head with
the activation contract the target declares for its own final hidden state. The component's config
is the release's ``config.json``, checked against the target's text geometry, with the feature the
drafter reads at its taps (``--target-feature``): the mean of a tapped layer's streams for a GGUF
release (incoai's Flash-Next drafter), the next layer's attention read of them for an SGLang
release (as SGLang serves RadixArk's Qwen4-35B-A3B drafter).
"""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.pods.attach_mtp import spec, verify_copy
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.artifact.formats import GGUF_Q4_0, GGUF_Q8_0
from tools.convert.gguf_blocks import dequantize_q8_0, quantize_q4_0, quantize_q8_0
from tools.convert.qwen3_5 import draft_config
from tools.convert.sources.gguf import BLOCK_FORMATS, TYPE_F32, GGUFFile

PREFIX = "dflash2-import/"

# The selector's two codebooks in a GGUF release.
CODEBOOKS = ("selector_predecessor.weight", "selector_successor.weight")

# Logical parameter (after "dflash2/") -> GGUF tensor, the drafter-wide tensors.
GLOBAL = {
    "feature_projection": "fc.weight",
    "context_norm": "enc.output_norm.weight",
    "final_norm": "output_norm.weight",
    "candidate_selector/hidden_projection": "selector_hidden.weight",
    "candidate_selector/predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector/successor_codebook": "selector_successor.weight",
}
# Logical parameter (after "dflash2/layers/{l}/") -> GGUF tensor (after "blk.{l}.").
LAYER = {
    "input_norm": "attn_norm.weight",
    "post_attention_norm": "ffn_norm.weight",
    "attention/query": "attn_q.weight",
    "attention/key": "attn_k.weight",
    "attention/value": "attn_v.weight",
    "attention/output": "attn_output.weight",
    "attention/query_norm": "attn_q_norm.weight",
    "attention/key_norm": "attn_k_norm.weight",
    "mlp/gate": "ffn_gate.weight",
    "mlp/up": "ffn_up.weight",
    "mlp/down": "ffn_down.weight",
    "attention_conv/base_kernel": "attn_conv_base",
    "attention_conv/kernel_projection": "attn_conv_proj.weight",
    "mlp_conv/base_kernel": "ffn_conv_base",
    "mlp_conv/kernel_projection": "ffn_conv_proj.weight",
}

# The same parameters in an SGLang safetensors release (DFlash2DraftModel).
ST_GLOBAL = {
    "feature_projection": "fc.weight",
    "context_norm": "hidden_norm.weight",
    "final_norm": "norm.weight",
    "candidate_selector/hidden_projection": "candidate_selector.hidden_projection.weight",
    "candidate_selector/predecessor_codebook": "candidate_selector.predecessor_codebook",
    "candidate_selector/successor_codebook": "candidate_selector.successor_codebook",
}
ST_LAYER = {
    "input_norm": "input_layernorm.weight",
    "post_attention_norm": "post_attention_layernorm.weight",
    "attention/query": "self_attn.q_proj.weight",
    "attention/key": "self_attn.k_proj.weight",
    "attention/value": "self_attn.v_proj.weight",
    "attention/output": "self_attn.o_proj.weight",
    "attention/query_norm": "self_attn.q_norm.weight",
    "attention/key_norm": "self_attn.k_norm.weight",
    "mlp/gate": "mlp.gate_proj.weight",
    "mlp/up": "mlp.up_proj.weight",
    "mlp/down": "mlp.down_proj.weight",
    "attention_conv/base_kernel": "attention_conv.base_kernel",
    "attention_conv/kernel_projection": "attention_conv.kernel_projection.weight",
    "mlp_conv/base_kernel": "mlp_conv.base_kernel",
    "mlp_conv/kernel_projection": "mlp_conv.kernel_projection.weight",
}


def geometry(config, target):
    """Each parameter's row-major shape and the activations its Uses name."""
    h, d = target["hidden_size"], config["head_dim"]
    q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
    i, draft = config["intermediate_size"], config["dflash_config"]
    taps, groups = draft["conv_kernel_size"], h // draft["conv_group_size"]
    n = "dflash2/"
    out = {
        n + "feature_projection": ((h, len(draft["target_layer_ids"]) * h), (n + "target_features",)),
        n + "context_norm": ((h,), ()),
        n + "final_norm": ((h,), ()),
        n + "candidate_selector/hidden_projection": ((draft["selector_rank"], h), (n + "final_hidden",)),
        n + "candidate_selector/predecessor_codebook": ((target["vocab_size"], draft["selector_rank"]), ()),
        n + "candidate_selector/successor_codebook": ((target["vocab_size"], draft["selector_rank"]), ()),
    }
    for layer in range(config["num_hidden_layers"]):
        p = f"{n}layers/{layer}/"
        out.update({
            p + "input_norm": ((h,), ()),
            p + "post_attention_norm": ((h,), ()),
            p + "attention/query": ((q, h), (p + "query_projection_input",)),
            p + "attention/key": ((k, h), (p + "query_projection_input",)),
            p + "attention/value": ((k, h), (p + "query_projection_input",)),
            p + "attention/output": ((h, q), (p + "attention_output",)),
            p + "attention/query_norm": ((d,), ()),
            p + "attention/key_norm": ((d,), ()),
            p + "mlp/gate": ((i, h), (p + "mlp_input",)),
            p + "mlp/up": ((i, h), (p + "mlp_input",)),
            p + "mlp/down": ((h, i), (p + "mlp_product",)),
            p + "attention_conv/base_kernel": ((2, taps, h), ()),
            p + "attention_conv/kernel_projection": ((2 * taps * groups, h), (p + "attention_conv_input",)),
            p + "mlp_conv/base_kernel": ((2, taps, h), ()),
            p + "mlp_conv/kernel_projection": ((2 * taps * groups, h), (p + "mlp_conv_input",)),
        })
    return out


def source_name(parameter):
    name = parameter.removeprefix("dflash2/")
    if name.startswith("layers/"):
        _, layer, rest = name.split("/", 2)
        return f"blk.{layer}.{LAYER[rest]}"
    return GLOBAL[name]


def safetensors_name(parameter):
    name = parameter.removeprefix("dflash2/")
    if name.startswith("layers/"):
        _, layer, rest = name.split("/", 2)
        return f"layers.{layer}.{ST_LAYER[rest]}"
    return ST_GLOBAL[name]


class Encoded:
    """The drafter's objects, read from the GGUF in the form the artifact stores them. ``codebooks``,
    another GGUF of the same drafter, supplies the selector's two codebooks instead."""

    # A GGUF projection must keep its blocks: its F32 words hold only the norms and bases.
    bf16_projections = False

    def __init__(self, gguf, codebooks=None):
        self.gguf, self.codebooks, self.objects = gguf, codebooks, {}
        self.tensors = set(gguf.tensors)

    @staticmethod
    def name(parameter):
        return source_name(parameter)

    def add(self, object_id, tensor, shape):
        codebook = tensor in CODEBOOKS
        source = self.codebooks if codebook and self.codebooks is not None else self.gguf
        info = source.info(tensor)
        if tuple(info.shape) != tuple(shape):
            raise ValueError(f"{tensor}: shape {info.shape}, expected {shape}")
        if info.type_id in BLOCK_FORMATS:
            fmt = BLOCK_FORMATS[info.type_id]
            # The selector reads its codebooks as Q4_0 rows or BF16 words. Q8_0 GGUF drafts
            # (RadixArk's Qwen4 Q8_0 export) carry Q8_0 codebooks: dequantize them to BF16.
            if codebook and fmt.name == GGUF_Q8_0.name:
                raw = np.ascontiguousarray(source.tensor_bytes(tensor), dtype=np.uint8)
                blocks = raw.reshape(int(shape[0]), -1)
                values = dequantize_q8_0(blocks).astype("<f4")
                u = values.view("<u4")
                rounded = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))
                           >> np.uint32(16)).astype("<u2")
                self.objects[object_id] = ("bf16", rounded.tobytes())
                return TensorSpec(object_id, tuple(shape), "bf16", "contiguous_le_v1")
            if codebook and fmt.name != GGUF_Q4_0.name:
                raise ValueError(f"{tensor}: {info.type_name} codebook; the selector reads Q4_0 "
                                 "rows or BF16 (--codebooks-gguf takes both codebooks from a Q4_0 "
                                 "GGUF of the same drafter)")
            self.objects[object_id] = ("blocks", source, tensor)
            return TensorSpec(object_id, tuple(shape), fmt.name, "gguf_blocks_v1")
        if info.type_id != TYPE_F32:
            raise ValueError(f"{tensor}: unsupported GGUF type {info.type_name}")
        words = source.read_direct(tensor).astype("<f4").view("<u4")
        if np.any(words & 0xFFFF):
            raise ValueError(f"{tensor}: F32 words are not BF16 values")
        self.objects[object_id] = ("bf16", (words >> 16).astype("<u2").tobytes())
        return TensorSpec(object_id, tuple(shape), "bf16", "contiguous_le_v1")

    def iter_object(self, object_id):
        kind, *value = self.objects[object_id]
        if kind == "bf16":
            yield value[0]
            return
        source, tensor = value
        data = source.tensor_bytes(tensor)
        for begin in range(0, len(data), 8 << 20):
            yield data[begin:begin + (8 << 20)].tobytes()


class SafetensorsEncoded:
    """The drafter's objects from an SGLang safetensors release: BF16 words as stored, or the
    projections as Q8_0 or Q4_0 blocks (``matrix_format="q8_0"`` or ``"q4_0"``)."""

    bf16_projections = True

    def __init__(self, path, matrix_format="bf16"):
        if matrix_format not in ("bf16", "q8_0", "q4_0"):
            raise ValueError(f"matrix format {matrix_format!r}: expected bf16, q8_0 or q4_0")
        self.path, self.matrix_format, self.objects = Path(path), matrix_format, {}
        with self.path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        self.base, self.header = 8 + size, header
        self.tensors = set(header)

    @staticmethod
    def name(parameter):
        return safetensors_name(parameter)

    def _words(self, tensor):
        info = self.header[tensor]
        begin, end = info["data_offsets"]
        with self.path.open("rb") as stream:
            stream.seek(self.base + begin)
            data = stream.read(end - begin)
        if len(data) != end - begin:
            raise ValueError(f"{tensor}: truncated data")
        return np.frombuffer(data, dtype="<u2")

    def add(self, object_id, tensor, shape, projection=False):
        info = self.header[tensor]
        if info["dtype"] != "BF16" or tuple(info["shape"]) != tuple(shape):
            raise ValueError(f"{tensor}: {info['dtype']} {info['shape']}, expected BF16 {shape}")
        if projection and self.matrix_format != "bf16":
            if shape[-1] % 32:
                raise ValueError(f"{tensor}: rows are not whole {self.matrix_format} blocks")
            self.objects[object_id] = (self.matrix_format, tensor, shape)
            block = GGUF_Q8_0 if self.matrix_format == "q8_0" else GGUF_Q4_0
            return TensorSpec(object_id, tuple(shape), block.name, "gguf_blocks_v1")
        self.objects[object_id] = ("bf16", tensor, shape)
        return TensorSpec(object_id, tuple(shape), "bf16", "contiguous_le_v1")

    def iter_object(self, object_id):
        kind, tensor, shape = self.objects[object_id]
        words = self._words(tensor)
        if kind == "bf16":
            data = words.tobytes()
            for begin in range(0, len(data), 8 << 20):
                yield data[begin:begin + (8 << 20)]
            return
        rows = words.reshape(shape[0], -1)
        quantize = quantize_q8_0 if kind == "q8_0" else quantize_q4_0
        for begin in range(0, shape[0], 4096):
            values = (rows[begin:begin + 4096].astype("<u4") << 16).view("<f4")
            yield quantize(values).tobytes()


FEATURE_TAP_MODES = {"hc_mean": "stream_mean", "attn_mix": "attention_read"}
FEATURE_TAPS = {"layer_input": "stream_mean", "attn_input": "attention_read"}


def target_feature_for(encoded, raw_config, text, target_feature=None):
    """The tap feature a drafter reads: explicit choice, its config's feature_tap_mode, its GGUF's
    dflash.target_feature_tap, or the source/target default. Legacy Qwen4-35B-A3B GGUF drafters
    (RadixArk, incoai) read the next layer's attention input without saying so; Qwen3.8-Flash-Next
    GGUF drafters read the stream mean. SGLang safetensors releases read the attention input."""
    if target_feature is not None:
        return target_feature
    mode = (raw_config.get("dflash_config") or {}).get("feature_tap_mode")
    if mode is not None:
        if mode not in FEATURE_TAP_MODES:
            raise ValueError(f"dflash_config.feature_tap_mode must be hc_mean or attn_mix, got {mode!r}")
        return FEATURE_TAP_MODES[mode]
    if isinstance(encoded, Encoded):
        tap = encoded.gguf.kv.get("dflash.target_feature_tap")
        if tap is not None:
            if tap not in FEATURE_TAPS:
                raise ValueError(f"dflash.target_feature_tap must be layer_input or attn_input, got {tap!r}")
            return FEATURE_TAPS[tap]
        if text.get("hidden_size") == 2048 and text.get("num_experts") == 256:
            return "attention_read"
        return "stream_mean"
    return "attention_read"


def plan(base, encoded, raw_config, target_feature=None):
    """The drafter's component, objects, bindings and Uses beside the target's."""
    if "dflash2" in base.components or any(k.startswith("dflash2/") for k in base.bindings):
        raise ValueError("target already contains DFlash2; refusing to replace it")
    text = base.components.get("text", {}).get("config", {})
    if text.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("expected the Flash-Next architecture")
    raw_config = json.loads(json.dumps(raw_config))
    feature = target_feature_for(encoded, raw_config, text, target_feature)
    if feature != "stream_mean":
        raw_config.setdefault("dflash_config", {})["target_feature"] = feature
    config = draft_config(raw_config, text, "dflash2")
    shapes = geometry(config, text)
    existing = {obj.id for obj in base.objects}
    specs, bindings, uses = [], {}, []
    shared = {}
    for parameter, (shape, inputs) in shapes.items():
        role = parameter.rsplit("/", 1)[-1]
        if role in ("context_key", "context_value"):
            continue
        tensor = encoded.name(parameter)
        object_id = PREFIX + tensor
        if object_id in existing:
            raise ValueError(f"object {object_id} already exists in the target")
        if encoded.bf16_projections:
            object_spec = encoded.add(object_id, tensor, shape, projection=bool(inputs))
        else:
            object_spec = encoded.add(object_id, tensor, shape)
        specs.append(object_spec)
        bindings[parameter] = {"object": object_id}
        policy = "AllowA8" if object_spec.layout == "gguf_blocks_v1" else (
            "A16Only" if encoded.bf16_projections else None)
        for name in inputs:
            if policy is None:
                raise ValueError(f"{parameter}: a projection must keep its GGUF blocks")
            uses.append({"parameter": parameter, "input": name, "activation_policy": policy})
        if role in ("key", "value"):
            shared[parameter] = object_id
    # Each layer's context projections are its own K/V matrices over the committed features.
    for parameter, object_id in shared.items():
        context = parameter.rsplit("/", 1)[0] + "/context_" + parameter.rsplit("/", 1)[1]
        bindings[context] = {"object": object_id}
        policy = next(u["activation_policy"] for u in uses if u["parameter"] == parameter)
        uses.append({"parameter": context, "input": "dflash2/context_input",
                     "activation_policy": policy})
    used = {encoded.name(p) for p in shapes if not p.endswith(("/context_key", "/context_value"))}
    if encoded.tensors != used:
        raise ValueError(f"unexpected source tensors: {sorted(encoded.tensors ^ used)[:8]}")
    head = [u for u in base.uses if u["parameter"] == "text/output_head"
            and u["input"] == "text/final_hidden"]
    if len(head) != 1:
        raise ValueError("target output head has no unambiguous activation contract")
    head_use = json.loads(json.dumps(head[0]))
    head_use["input"] = "dflash2/final_hidden"
    head_uses = [head_use]
    # A stored proposal head (--proposal) serves the drafter's drafts as it serves the MTP block's,
    # under the same activation contract.
    proposal = [u for u in base.uses if u["parameter"] == "proposal/head"
                and u["input"] == "mtp/final_hidden"]
    if len(proposal) == 1:
        proposal_use = json.loads(json.dumps(proposal[0]))
        proposal_use["input"] = "dflash2/final_hidden"
        head_uses.append(proposal_use)
    components = {**json.loads(json.dumps(base.components)),
                  "dflash2": {"config": config, "target": "text"}}
    all_bindings = {**json.loads(json.dumps(base.bindings)), **bindings}
    all_uses = [*json.loads(json.dumps(list(base.uses))), *uses, *head_uses]
    return specs, components, all_bindings, all_uses


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attach(base, encoded, raw_config, output: Path, *, provenance=None, target_feature=None):
    report_path = Path(str(output) + ".conversion.json")
    if output.exists() or report_path.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    specs, components, bindings, uses = plan(base.directory, encoded, raw_config, target_feature)
    kind = "append_dflash2_gguf" if isinstance(encoded, Encoded) else "append_dflash2_safetensors"
    transformation = {"type": kind, "parent_artifact_id": base.artifact_id.hex(),
                      "source": provenance or {},
                      "dflash2_bytes": sum(len(b) for o in specs for b in encoded.iter_object(o.id))}
    all_specs = [spec(obj, obj.id) for obj in base.objects] + specs
    sources = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ArtifactWriter(output, all_specs, components=components, bindings=bindings, uses=uses,
                        metadata=base.directory.metadata,
                        provenance={**base.directory.provenance,
                                    "dflash2_attachment": transformation}) as writer:
        total = sum(obj.bytes for obj in base.objects)
        done, last = 0, time.monotonic()
        for obj in base.objects:
            writer.write_object(obj.id, base.iter_object(obj.id))
            sources[obj.id] = (base, obj.id)
            done += obj.bytes
            if time.monotonic() - last >= 15:
                print(json.dumps({"stage": "base", "bytes": done, "total": total}), flush=True)
                last = time.monotonic()
        for object_spec in specs:
            writer.write_object(object_spec.id, encoded.iter_object(object_spec.id))
            sources[object_spec.id] = (encoded, object_spec.id)
        identity = writer.artifact_id.hex()
    with Artifact(output) as result:
        digests, file_digest = verify_copy(result, output, sources)
        if (result.directory.components != components or result.directory.bindings != bindings or
                list(result.directory.uses) != uses):
            raise ValueError("output metadata mismatch")
    report = {"artifact_id": identity, "file": output.name, "bytes": output.stat().st_size,
              "transformation": transformation, "components": components,
              "base_objects_verified": len(base.objects), "dflash2_objects_verified": len(specs),
              "dflash2_bindings": sum(k.startswith("dflash2/") for k in bindings),
              "object_sha256": digests, "file_sha256": file_digest,
              "elapsed_seconds": time.monotonic() - started}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="the target .ninfer artifact")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf", type=Path, help="the drafter's llama.cpp GGUF")
    source.add_argument("--safetensors", type=Path, help="the drafter's SGLang safetensors")
    parser.add_argument("--codebooks-gguf", type=Path,
                        help="the selector's two codebooks from this GGUF of the same drafter "
                             "(Q4_0), the other tensors from --gguf")
    parser.add_argument("--matrix-format", choices=("bf16", "q8_0", "q4_0"), default="bf16",
                        help="safetensors projections: BF16 as released, or Q8_0 or Q4_0 blocks")
    parser.add_argument("--config", type=Path, required=True, help="the drafter's config.json")
    parser.add_argument("--target-feature", choices=("stream_mean", "attention_read"),
                        help="what the drafter reads at its taps (default: dflash_config."
                             "feature_tap_mode, the GGUF's dflash.target_feature_tap, or "
                             "attention_read for Qwen4-35B-A3B GGUF and SGLang safetensors "
                             "drafters, stream_mean for Qwen3.8-Flash-Next)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[], metavar="KEY=VALUE",
                        help="provenance recorded with the attachment (repeatable)")
    args = parser.parse_args()
    provenance = dict(item.split("=", 1) for item in args.source)
    provenance["config_sha256"] = file_sha(args.config)
    raw = json.loads(args.config.read_text())
    if args.gguf is not None:
        if args.matrix_format != "bf16":
            parser.error("--matrix-format applies to --safetensors")
        provenance["gguf_sha256"] = file_sha(args.gguf)
        with contextlib.ExitStack() as stack:
            base = stack.enter_context(Artifact(args.base))
            gguf = stack.enter_context(GGUFFile(args.gguf))
            codebooks = None
            if args.codebooks_gguf is not None:
                provenance["codebooks_gguf_sha256"] = file_sha(args.codebooks_gguf)
                codebooks = stack.enter_context(GGUFFile(args.codebooks_gguf))
            report = attach(base, Encoded(gguf, codebooks), raw, args.output,
                            provenance=provenance, target_feature=args.target_feature)
    else:
        if args.codebooks_gguf is not None:
            parser.error("--codebooks-gguf applies to --gguf")
        provenance["safetensors_sha256"] = file_sha(args.safetensors)
        provenance["matrix_format"] = args.matrix_format
        with Artifact(args.base) as base:
            encoded = SafetensorsEncoded(args.safetensors, args.matrix_format)
            report = attach(base, encoded, raw, args.output, provenance=provenance,
                            target_feature=args.target_feature)
    print(json.dumps({k: report[k] for k in ("artifact_id", "file", "bytes", "file_sha256",
                                              "dflash2_objects_verified", "dflash2_bindings")}))


if __name__ == "__main__":
    main()
