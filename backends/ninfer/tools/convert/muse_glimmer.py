"""Muse Glimmer (MuseGlimmerForConditionalGeneration) from Meta's NVFP4 or packed INT4 checkpoint,
or its text model from a llama.cpp GGUF kept in its blocks.

Muse Glimmer 1.5 30B is a dense 52-layer transformer: grouped-query attention (32 query heads over
2 KV heads of 128) with a weightless RMS norm of each query and key head (the query's then scaled
by qk_scale_factor), an output gate (the sigmoid of its own projection of the layer input, per
channel), three sliding-window layers with RoPE (window 2048) before each full-attention layer
without it, SwiGLU MLPs, sandwich norms (an RMS norm of every sublayer's output before the residual
add, eps 1e-8), a weightless RMS norm of the token rows, an untied head and logits
20 tanh(0.196 x / 20).

Meta's NVFP4 release (meta-models/Muse-Glimmer-1.5-30B-NVFP4, ModelOpt MIXED_PRECISION) stores
every text matrix as NVFP4: the MLPs W4A4 with calibrated static activation scales, attention, the
token table and the head W4A16. The recipe keeps the checkpoint's E2M1 codes and E4M3 block scales
as stored, one FP32 divisor per matrix (the rounded reciprocal of its weight_scale_2) and, for the
MLPs, the activation divisor of their input_scale. The token table and the head gain 64 zero rows,
to 202,112, whole 128-row tiles of the NVFP4 layout; `padded_vocab_size` records the stored rows.
The centered norms' gains become FP32 (1 + w), as the release computes them, the final norm's FP32
w; the query and key norms are weightless.

Beside `text`:

- `vision`: the vision tower (50 layers of 1536, windowed and full attention with 2D rotations, a
  bilinear position table), its 2 x 2 merge and adapter, and the projection to the text width. Its
  attention and fc2 matrices keep the checkpoint's MXFP8 codes and E8M0 scales, fc1 its NVFP4
  words; the patch embedding, position table, adapter and projection stay BF16, norms and biases
  FP32. The release's processor_config.json is stored as is.
- `dflash2`: the release's DFlash2 drafter (`--source dflash2=DIR`, the safetensors directory of
  meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant): five sliding-window layers over the anchor
  and its masks, with a dynamic grouped convolution around each branch, a context ring projected
  from the target's hidden states at the outputs of the layers it names, the target's head and a
  candidate selector. Its NVFP4 matrices keep their words (W4A16), its convolution and selector
  projections, norms, bases and codebooks their BF16 values.
- `ablation`: a directional ablation of every sublayer's output, from an edit file in
  OpenUncensored's layout (`--source ablation=abliteration_edit.safetensors`): for layer i and
  sublayer k (attention, MLP) the unit vector V.layers.<i>.<k>.V and strength s; the engine
  computes o - s V (V^T o) of the sublayer's output o before its post norm, in FP32, on the
  artifact's own weights.

    python -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_nvfp4 \\
        --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \\
        --source ablation=abliteration_edit.safetensors \\
        --components text,vision,dflash2,ablation --out muse-glimmer-1.5-30b-NVFP4.ninfer

`muse_glimmer_gguf` takes the text matrices from a llama.cpp GGUF (`--source gguf=FILE`), each in the
ggml block format the GGUF stores it in, block for block; the other components still come from
`--model` (Meta's NVFP4 directory) and `--source`. llama.cpp's exporter stores each head's query and
key rows interleaved for its rotation, (0, D/2, 1, D/2 + 1, ...) of the release's order: the recipe
moves the whole rows back, which changes no block. BF16 matrices keep their words. A GGUF of the
release's NVFP4 words keeps each matrix's multiplier beside its blocks: those matrices become the
release's own NVFP4 words again. The norms are the GGUF's FP32 gains, 1 + w but for the final norm's w.

    python -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_gguf \\
        --source gguf=Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \\
        --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \\
        --components text,vision,dflash2 --out muse-glimmer-1.5-30b-GSQ-RCO-IQ3_XXS.ninfer

`muse_glimmer_nvfp4_bf16` quantises a BF16 checkpoint, such as a fine-tune without an NVFP4 release,
to the NVFP4 artifact's formats: the text matrices and the tower's fc1 become NVFP4 (nvfp4_absmax),
the tower's attention and fc2 MXFP8 (mxfp8_absmax). No activation scales come with such a checkpoint,
so its MLPs permit BF16 activations alone.

With any recipe but `muse_glimmer_int4`, `--source dflash2=FILE.gguf` takes the drafter from a
llama.cpp `dflash` GGUF: its block matrices stay as stored, the norms, convolution bases and
codebooks become BF16.

    python -m tools.convert --model Muse-Glimmer-1.5-30B-Unbound --recipe muse_glimmer_nvfp4_bf16 \\
        --source dflash2=dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \\
        --components text,vision,dflash2 --out muse-glimmer-1.5-30b-Unbound-NVFP4.ninfer
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from tools.artifact.formats import GGUF_FORMATS_BY_TYPE

from .gguf_blocks import (FLOAT_WORDS, bf16_source, block_source, matrix_multiplier, nvfp4_words)
from .methods import cast_direct, import_encoded, mxfp8_absmax, nvfp4_absmax
from .resources import token_domain
from .rotated_gguf import HADAMARD_BLOCKS
from .sources.gguf import TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_TQ1_G, GGUFFile
from .sources.logical import EncodedRows, LogicalSource, array_source
from .sources.nvfp4 import Nvfp4Matrix
from .sources.safetensors import SafetensorsSource, tensor_source
from .ternary import RowMap, rows as rows_as_stored

ARCHITECTURES = ("MuseGlimmerForConditionalGeneration",)
TEXT_ARCHITECTURE = "MuseGlimmerForCausalLM"
VISION_ARCHITECTURE = "MuseGlimmerVisionModel"
DFLASH2_ARCHITECTURE = "MuseGlimmerDFlash2"
ABLATION_ARCHITECTURE = "MuseGlimmerAblation"
RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
COMPONENTS = ("text", "vision", "dflash2", "ablation")
SUBLAYERS = (("attention", "attn"), ("mlp", "mlp"))
# Rows of one NVFP4 scale tile: the token table and the head are stored in whole tiles.
TILE_ROWS = 128
TEXT = "model.language_model."
VISION = "model.vision_tower."


def _int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def _real(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a real value")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(f"{name}: out of range")
    return value


def text_config(source: dict) -> dict:
    """The text model's config from the release's config.json, normalised for
    src/models/muse_glimmer."""

    if (source.get("architectures") != list(ARCHITECTURES)
            or source.get("model_type") != "muse_glimmer"):
        raise ValueError(f"unsupported Muse Glimmer architecture {source.get('architectures')!r}")
    text = source.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "muse_glimmer_text":
        raise ValueError("config.json has no muse_glimmer_text text_config")
    if text.get("hidden_activation", "silu") != "silu":
        raise ValueError("Muse Glimmer uses SwiGLU (hidden_activation silu)")
    if text.get("attention_bias"):
        raise ValueError("attention biases are not implemented")
    if text.get("tie_word_embeddings") is not False:
        raise ValueError("Muse Glimmer's output head is untied from its token table")
    rope = text.get("rope_parameters") or {}
    if text.get("rope_scaling") or rope.get("rope_type", "default") != "default":
        raise ValueError("Muse Glimmer's RoPE is unscaled")
    out = {"architectures": [TEXT_ARCHITECTURE], "model_type": "muse_glimmer"}
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings",
                "num_attention_heads", "num_key_value_heads", "head_dim", "sliding_window",
                "intermediate_size"):
        out[key] = _int(text.get(key), f"text_config.{key}")
    out["padded_vocab_size"] = -(-out["vocab_size"] // TILE_ROWS) * TILE_ROWS
    layers = text.get("layer_types")
    if (not isinstance(layers, list) or len(layers) != out["num_hidden_layers"]
            or any(k not in ("sliding_attention", "full_attention") for k in layers)):
        raise ValueError("text_config.layer_types must name every layer")
    out["layer_types"] = list(layers)
    out["rope_theta"] = _real(rope.get("rope_theta", text.get("rope_theta")),
                              "text_config.rope_parameters.rope_theta")
    thetas = text.get("layer_rope_theta")
    if not isinstance(thetas, list) or len(thetas) != len(layers):
        raise ValueError("text_config.layer_rope_theta must name every layer")
    for i, theta in enumerate(thetas):
        if _real(theta, f"layer_rope_theta[{i}]", zero=True) not in (0.0, out["rope_theta"]):
            raise ValueError("a layer rotates with a base other than rope_theta")
    # NoPE layers (layer_rope_theta 0) take no rotation.
    out["rope_layers"] = [float(theta) != 0.0 for theta in thetas]
    if out["rope_layers"] != [kind == "sliding_attention" for kind in layers]:
        raise ValueError("the rotated layers must be the sliding-window layers")
    if out["num_attention_heads"] % out["num_key_value_heads"]:
        raise ValueError("query heads must be a multiple of the key/value heads")
    out["rms_norm_eps"] = _real(text.get("rms_norm_eps"), "text_config.rms_norm_eps")
    out["post_norm_eps"] = _real(text.get("post_norm_eps"), "text_config.post_norm_eps")
    out["qk_scale_factor"] = _real(text.get("qk_scale_factor"), "text_config.qk_scale_factor")
    out["output_multiplier"] = _real(text.get("output_multiplier"),
                                     "text_config.output_multiplier")
    out["final_logit_softcapping"] = _real(text.get("final_logit_softcapping"),
                                           "text_config.final_logit_softcapping")
    out["tie_word_embeddings"] = False
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if text.get(key) is not None:
            out[key] = text[key]
    for key in ("image_token_id", "video_token_id"):
        if source.get(key) is not None:
            out[key] = _int(source[key], key)
    return out


def vision_config(source: dict, text: dict) -> dict:
    """The `vision` component's config: the release's vision_config with its adapter and
    projection widths."""

    raw = source.get("vision_config")
    if not isinstance(raw, dict) or raw.get("model_type") != "muse_glimmer_vision":
        raise ValueError("config.json has no muse_glimmer_vision vision_config")
    out = {"architectures": [VISION_ARCHITECTURE], "model_type": "muse_glimmer_vision"}
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "patch_size", "patch_temporal", "merge_size", "pos_emb_height", "pos_emb_width",
                "video_compression_ratio"):
        out[key] = _int(raw.get(key), f"vision_config.{key}")
    for key in ("out_hidden_size", "projector_hidden_size"):
        out[key] = _int(source.get(key), key)
    if raw.get("hidden_act") != "gelu" or source.get("projector_hidden_act") != "gelu":
        raise ValueError("the vision tower and its adapter use the exact GELU")
    if not raw.get("use_ij_pos_encoding", False):
        raise ValueError("vision_config.use_ij_pos_encoding: only the release's layout is "
                         "implemented")
    kinds = raw.get("layer_types")
    if (not isinstance(kinds, list) or len(kinds) != out["num_hidden_layers"]
            or any(k not in ("window_attention", "full_attention") for k in kinds)):
        raise ValueError("vision_config.layer_types must name every layer")
    out["layer_types"] = list(kinds)
    out["layer_norm_eps"] = _real(raw.get("layer_norm_eps"), "vision_config.layer_norm_eps")
    rope = raw.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("the vision tower's rotation is unscaled")
    out["rope_theta"] = _real(rope.get("rope_theta"), "vision_config.rope_parameters.rope_theta")
    heads = out["num_attention_heads"]
    if out["hidden_size"] % heads or (out["hidden_size"] // heads) % 4:
        raise ValueError("vision heads must split the width into heads of 2D-rotated pairs")
    merged = out["hidden_size"] * out["merge_size"] ** 2
    if out["out_hidden_size"] != merged:
        raise ValueError(f"out_hidden_size {out['out_hidden_size']} is not the merged width "
                         f"{merged}")
    out["text_hidden_size"] = text["hidden_size"]
    return out


def _load_resources(root: Path, vocab: int, overrides: dict, roles=RESOURCES, scope="text"):
    references, payloads = {}, {}
    for role in roles:
        path = Path(overrides[role]) if role in overrides else root / role
        data = path.read_bytes()
        if not data:
            raise ValueError(f"{path}: resource is empty")
        object_id = f"resource/{scope}/{role}"
        references[role] = object_id
        payloads[object_id] = data
    return references, payloads


def nvfp4_source(store: SafetensorsSource, prefix: str, shape: tuple[int, int],
                 rows: int | None = None) -> LogicalSource:
    """A ModelOpt NVFP4 matrix's words as stored; with `rows` above its own, zero rows after them
    (zero codes and scales, values zero)."""

    matrix = Nvfp4Matrix(store, prefix, shape)
    if not matrix.multiply:
        raise ValueError(f"{prefix}: expected ModelOpt NVFP4 with a matrix multiplier")
    source = matrix.source()
    if not store.has(matrix.activation):
        # A W4A16 matrix: its activations stay BF16 and it has no activation divisor.
        source = LogicalSource(source.shape, source.label, source.read_values,
                               source.read_encoded, source.weight_divisor)
    n, k = shape
    rows = n if rows is None else rows
    if rows == n:
        return source
    if rows < n:
        raise ValueError(f"{prefix}: cannot store {n} rows in {rows}")

    def encoded(begin: int, end: int) -> EncodedRows:
        stored = source.read_encoded(begin, min(end, n)) if begin < n else None
        pad = max(0, end - max(begin, n))
        codes = torch.zeros((pad, k // 2), dtype=torch.uint8)
        scales = torch.zeros((pad, k // 16), dtype=torch.uint8)
        if stored is None:
            return EncodedRows("nvfp4", codes, scales, source.weight_divisor())
        return EncodedRows("nvfp4", torch.cat((stored.codes, codes)),
                           torch.cat((stored.scales, scales)), stored.weight_divisor)

    def values(begin: int, end: int) -> torch.Tensor:
        real = min(end, n * k)
        head = source.values(begin, real) if begin < real else torch.empty(0)
        return torch.cat((head.to(torch.float32),
                          torch.zeros(end - max(begin, real), dtype=torch.float32)))

    return LogicalSource((rows, k), f"{source.label} padded to {rows} rows", values, encoded,
                         source.weight_divisor, source.input_divisor)


def fractional_q4_source(store: SafetensorsSource, prefix: str, shape: tuple[int, int],
                         rows: int | None = None, *, mma: bool = False) -> LogicalSource:
    """Preserve each 256-code block and both FP16 words of the packed QAT checkpoint."""
    n, k = shape
    rows = n if rows is None else rows
    if k % 256 or rows < n:
        raise ValueError(f"{prefix}: expected whole fractional Q4 blocks and at least {n} rows")
    groups = k // 256
    weight, scale, offset = (prefix + suffix for suffix in
                             (".weight_packed", ".weight_scale", ".weight_offset"))
    for name, dtype, width in ((weight, "U8", k // 2), (scale, "F16", groups),
                               (offset, "F16", groups)):
        info = store.describe(name)
        if info.dtype != dtype or info.shape != (n, width):
            raise ValueError(f"{name}: expected {dtype}[{n},{width}]")

    def encoded(first: int, last: int) -> EncodedRows:
        data = torch.zeros((last - first, groups, 132), dtype=torch.uint8)
        stop = min(n, last)
        if first < stop:
            target = data[:stop - first]
            target[..., :128] = store.read_flat(weight, first * (k // 2),
                                                 stop * (k // 2)).reshape(-1, groups, 128)
            for name, start in ((scale, 128), (offset, 130)):
                words = store.read_flat(name, first * groups, stop * groups)
                if not bool(torch.isfinite(words).all()):
                    raise ValueError(f"{name}: expected finite FP16 values")
                target[..., start:start + 2] = words.view(torch.uint8).reshape(-1, groups, 2)
        if mma:
            # One lane reads four K8 pairs in a single 32-bit load.
            codes = data[..., :128].unflatten(-1, (8, 4, 4))
            codes.copy_(codes.transpose(-2, -1).contiguous())
        fmt = "fractional_q4_g256_mma" if mma else "fractional_q4_g256"
        return EncodedRows(fmt, data.flatten(1), torch.empty(0, dtype=torch.float16))

    def values(begin: int, end: int) -> torch.Tensor:
        first, last = begin // k, -(-end // k)
        data = encoded(first, last).codes.reshape(last - first, groups, 132)
        codes = data[..., :128]
        if mma:
            codes = codes.unflatten(-1, (8, 4, 4)).transpose(-2, -1).flatten(-3)
        q = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(2).float()
        params = data[..., 128:].view(torch.float16).float()
        decoded = ((q + params[..., 1:]) * params[..., :1]).bfloat16()
        return decoded.flatten()[begin - first * k:end - first * k]

    return LogicalSource((rows, k), f"{store.path}:{prefix} (fractional Q4)", values, encoded)


def _fractional(store: SafetensorsSource) -> bool:
    spec = store.config.get("quantization_config") or {}
    if spec.get("quant_method") != "fractional_q4":
        return False
    if (spec.get("bits"), spec.get("group_size"), spec.get("format")) != (4, 256, "packed"):
        raise ValueError("Muse Glimmer INT4 requires packed fractional_q4 with 256 weights per group")
    return True


def _plain(store: SafetensorsSource, prefix: str) -> bool:
    """Whether the checkpoint stores a matrix as BF16 values, which the recipe quantises."""

    return store.describe(prefix + ".weight").dtype == "BF16"


def plain_source(store: SafetensorsSource, prefix: str, shape: tuple[int, int],
                 rows: int | None = None) -> LogicalSource:
    """A BF16 matrix's values, zero rows after its own up to `rows`."""

    source = _bf16(store, prefix + ".weight", shape)
    if rows is None or rows == shape[0]:
        return source
    if rows < shape[0]:
        raise ValueError(f"{prefix}: cannot store {shape[0]} rows in {rows}")
    stored = shape[0] * shape[1]

    def values(begin: int, end: int) -> torch.Tensor:
        first = source.values(min(begin, stored), min(end, stored))
        return torch.cat((first, first.new_zeros(end - begin - first.numel())))

    return LogicalSource((rows, shape[1]), source.label, values)


def rotation_rows(head_dim: int) -> RowMap:
    """The GGUF row of each query or key row: llama.cpp interleaves the halves of a head, whose
    pairs the release rotates as (j, j + D/2)."""

    half = head_dim // 2

    def select(begin: int, end: int) -> np.ndarray:
        row = np.arange(begin, end, dtype=np.int64)
        head, at = row // head_dim, row % head_dim
        return head * head_dim + 2 * (at % half) + at // half

    return select


def gguf_matrix(gguf: GGUFFile, tensor: str, shape: tuple[int, int], *,
                select: RowMap | None = None, rows: int | None = None) -> LogicalSource:
    """A stored matrix as the GGUF holds it (ggml blocks or BF16 values), zero rows after its own up
    to `rows`. An NVFP4 matrix with a multiplier of its own takes the release's NVFP4 words, whose
    divisor the multiplier is (gguf_nvfp4)."""

    info = gguf.info(tensor)
    if tuple(info.shape) != shape:
        raise ValueError(f"{tensor}: stored {info.shape}, expected rows x columns {shape}")
    padded = (shape[0] if rows is None else rows, shape[1])
    if info.type_id not in GGUF_FORMATS_BY_TYPE and info.type_id not in FLOAT_WORDS:
        raise ValueError(f"{tensor}: expected ggml block rows or a BF16, F16 or F32 matrix, found "
                         f"{info.type_name}")
    if matrix_multiplier(gguf, tensor) is not None:
        return gguf_nvfp4(gguf, tensor, padded, select or rows_as_stored(), shape[0])
    return block_source(gguf, tensor, padded, select or rows_as_stored(), stored_rows=shape[0])


def gguf_nvfp4(gguf: GGUFFile, tensor: str, shape: tuple[int, int], select: RowMap,
               stored_rows: int) -> LogicalSource:
    """A GGUF's NVFP4 matrix as nvfp4_source gives a ModelOpt one: its codes and E4M3 scales, the
    reciprocals of its multiplier `.scale` and of its activations' `.input_scale`."""

    blocks = block_source(gguf, tensor, shape, select, stored_rows=stored_rows, scaled=True)
    stem = tensor.removesuffix(".weight")

    def factor(name: str) -> float:
        value = np.asarray(gguf.read_direct(name), dtype=np.float32).reshape(-1)
        if value.size != 1 or not np.isfinite(value[0]) or value[0] <= 0:
            raise ValueError(f"{name}: expected one positive factor, found {value[:4]}")
        return float(value[0])

    multiplier = factor(stem + ".scale")
    divisor = struct.pack("<f", 1.0 / multiplier)

    def encoded(begin: int, end: int) -> EncodedRows:
        codes, scales = nvfp4_words(blocks.read_encoded(begin, end).codes.numpy())
        return EncodedRows("nvfp4", torch.from_numpy(codes), torch.from_numpy(scales), divisor)

    def values(begin: int, end: int) -> torch.Tensor:
        return blocks.values(begin, end).to(torch.float32) * multiplier

    calibrated = stem + ".input_scale"
    return LogicalSource(
        shape, f"{tensor}[gguf_nvfp4 as nvfp4]{list(shape)}", values, encoded, lambda: divisor,
        (lambda: struct.pack("<f", 1.0 / factor(calibrated)))
        if calibrated in gguf.tensors else None)


def gguf_gain(gguf: GGUFFile, tensor: str, shape: tuple[int]) -> LogicalSource:
    info = gguf.info(tensor)
    if info.type_name != "F32" or tuple(info.shape) != shape:
        raise ValueError(f"{tensor}: expected F32{list(shape)}, found {info.type_name}"
                         f"{list(info.shape)}")
    return array_source(torch.from_numpy(np.array(gguf.read_direct(tensor), dtype=np.float32)),
                        tensor)


def gguf_values(gguf: GGUFFile, tensor: str, shape: tuple[int, ...]) -> LogicalSource:
    """A stored tensor's values: the decoded blocks of a matrix, or direct words."""

    info = gguf.info(tensor)
    if tuple(info.shape) != shape:
        raise ValueError(f"{tensor}: stored {info.shape}, expected {shape}")
    if info.type_id in GGUF_FORMATS_BY_TYPE:
        return block_source(gguf, tensor, shape, rows_as_stored())
    if info.type_id == TYPE_BF16:
        return bf16_source(gguf, tensor, shape) if len(shape) == 2 else array_source(
            torch.from_numpy(np.frombuffer(gguf.tensor_bytes(tensor), dtype="<i2").copy())
            .view(torch.bfloat16).reshape(shape), tensor)
    return array_source(torch.from_numpy(np.array(gguf.read_direct(tensor), dtype=np.float32))
                        .reshape(shape), tensor)


def _scaled_hadamard(gguf: GGUFFile, layers: int, taken: set[str]) -> int:
    """Check the complete scaled projection layout before discarding its implicit FWHT matrices."""
    if not any(t.type_id == TYPE_TQ1_G or name.endswith((".in_scale", ".out_scale", ".hadamard"))
               for name, t in gguf.tensors.items()):
        return 0
    transforms = ["token_embd", "output"] + [f"blk.{i}.attn_q" for i in range(layers)]
    block = gguf.info("token_embd.hadamard").shape[0]
    if block not in HADAMARD_BLOCKS:
        raise ValueError(f"unsupported Hadamard block {block}")
    # llama.cpp's FWHT takes the order from the tensor and computes 1/sqrt(order).
    # Verify every entry at the tensor's precision. Arbitrary dense rotations are not FWHTs.
    sylvester = np.ones((1, 1), dtype=np.int8)
    while len(sylvester) < block:
        sylvester = np.block([[sylvester, sylvester], [sylvester, -sylvester]])
    expected = sylvester / np.sqrt(block)
    for name in transforms:
        key = name + ".hadamard"
        info = gguf.info(key)
        if (info.type_id not in (TYPE_F16, TYPE_F32) or info.shape != (block, block) or
                not np.array_equal(gguf.read_direct(key), expected.astype(FLOAT_WORDS[info.type_id]))):
            raise ValueError(f"{key}: expected a normalized Sylvester matrix of order {block}")
        taken.add(key)
    matrices = ["token_embd", "output"] + [
        f"blk.{i}.{name}" for i in range(layers) for name in GGUF_MATRICES]
    for matrix in matrices:
        w = gguf.info(matrix + ".weight")
        if w.type_name not in ("TQ1_G", "Q8_0", "Q4_0", "Q4_1") or w.shape[-1] % block:
            raise ValueError(f"{matrix}: unsupported scaled Hadamard matrix {w.type_name} {w.shape}")
        if matrix in ("token_embd", "output") and w.type_id == TYPE_TQ1_G:
            raise ValueError(f"{matrix}: ternary vocabulary tables are not supported")
        taken.add(matrix + ".in_scale")
        if w.type_id == TYPE_TQ1_G:
            taken.add(matrix + ".out_scale")
    return block


def _channel_scale(gguf: GGUFFile, key: str, size: int, select: RowMap | None = None):
    info = gguf.info(key)
    if info.type_id not in FLOAT_WORDS or info.shape != (size,):
        raise ValueError(f"{key}: expected {size} floating-point channel scales")
    value = gguf.read_direct(key)
    if not np.isfinite(value).all():
        raise ValueError(f"{key}: nonfinite channel scale")
    if select is not None:
        value = value[select(0, size)]
    return array_source(torch.from_numpy(value.copy()), key)


def validate_gguf(gguf: GGUFFile, config: dict) -> int:
    """The GGUF's metadata against the release's config, its query and key norms against the
    constants llama.cpp's exporter writes for them, and no tensor the recipe would leave out."""

    kv, m = gguf.kv, "muse-glimmer."
    if kv.get("general.architecture") != "muse-glimmer":
        raise ValueError(f"{gguf.path}: expected a llama.cpp muse-glimmer GGUF")
    expected = {
        "block_count": config["num_hidden_layers"],
        "embedding_length": config["hidden_size"],
        "feed_forward_length": config["intermediate_size"],
        "attention.head_count": config["num_attention_heads"],
        "attention.head_count_kv": config["num_key_value_heads"],
        "attention.key_length": config["head_dim"],
        "attention.value_length": config["head_dim"],
        "attention.sliding_window": config["sliding_window"],
    }
    for key, value in expected.items():
        if kv.get(m + key) != value:
            raise ValueError(f"{gguf.path}: {m + key} is {kv.get(m + key)!r}, the config's "
                             f"{value!r}")
    if list(kv.get(m + "attention.sliding_window_pattern", [])) != config["rope_layers"]:
        raise ValueError(f"{gguf.path}: sliding_window_pattern differs from layer_types")
    for key, name in (("rope.freq_base", "rope_theta"),
                      ("attention.layer_norm_rms_epsilon", "rms_norm_eps"),
                      ("logit_scale", "output_multiplier"),
                      ("final_logit_softcapping", "final_logit_softcapping")):
        if not np.isclose(float(kv.get(m + key, 0.0)), config[name], rtol=1e-6, atol=0.0):
            raise ValueError(f"{gguf.path}: {m + key} is {kv.get(m + key)!r}, the config's {name} "
                             f"{config[name]!r}")
    taken = {"token_embd.weight", "output.weight", "output_norm.weight"}
    for i in range(config["num_hidden_layers"]):
        for name, value in (("attn_q_norm", config["qk_scale_factor"]), ("attn_k_norm", 1.0)):
            tensor = f"blk.{i}.{name}.weight"
            if not np.allclose(gguf.read_direct(tensor), value, rtol=1e-6, atol=0.0):
                raise ValueError(f"{tensor}: a learned query or key norm is not implemented")
            taken.add(tensor)
        taken |= {f"blk.{i}.{name}.weight" for name in (*GGUF_MATRICES, *GGUF_GAINS)}
    taken |= {name.removesuffix(".weight") + factor for name in taken
              for factor in (".scale", ".input_scale")
              if matrix_multiplier(gguf, name) is not None}
    block = _scaled_hadamard(gguf, config["num_hidden_layers"], taken)
    left = sorted(set(gguf.tensors) - taken - {"rope_freqs.weight"})
    if left:
        raise ValueError(f"{gguf.path}: unexpected tensors {left[:4]}")
    return block


# llama.cpp's names of a block's matrices and norms, and the release's.
GGUF_MATRICES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
                 "attn_v": "self_attn.v_proj", "attn_gate": "self_attn.gate_proj",
                 "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj",
                 "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
GGUF_GAINS = {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
              "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm"}


def mxfp8_source(store: SafetensorsSource, prefix: str, shape: tuple[int, int]) -> LogicalSource:
    """A ModelOpt MXFP8 matrix (E4M3 codes `weight`, an E8M0 exponent a row's 32 values
    `weight_scale_inv`) as stored: a weight is code * 2^(exponent - 127)."""

    n, k = shape
    weight, scale = prefix + ".weight", prefix + ".weight_scale_inv"
    info = store.describe(weight)
    if info.dtype != "F8_E4M3" or info.shape != shape or k % 32:
        raise ValueError(f"{weight}: expected F8_E4M3{list(shape)} rows of whole 32 values")
    info = store.describe(scale)
    if info.dtype != "U8" or info.shape != (n, k // 32):
        raise ValueError(f"{scale}: expected U8[{n},{k // 32}] E8M0 exponents")

    def words(first: int, last: int) -> tuple[torch.Tensor, torch.Tensor]:
        codes = store.read_flat(weight, first * k, last * k).view(torch.uint8).reshape(-1, k)
        exponents = store.read_flat(scale, first * (k // 32), last * (k // 32))
        exponents = exponents.view(torch.uint8).reshape(-1, k // 32)
        if bool(((codes & 0x7F) == 0x7F).any()) or bool((exponents == 255).any()):
            raise ValueError(f"{prefix}: MXFP8 codes and exponents must be finite")
        return codes, exponents

    def encoded(first: int, last: int) -> EncodedRows:
        codes, exponents = words(first, last)
        return EncodedRows("mxfp8", codes, exponents, packed=True)

    def values(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, -(-end // k)
        codes, exponents = words(first, last)
        floats = (codes.view(torch.float8_e4m3fn).to(torch.float32).reshape(last - first, -1, 32)
                  * torch.ldexp(torch.ones(exponents.shape),
                                exponents.to(torch.int32) - 127).unsqueeze(-1))
        return floats.reshape(-1)[begin - first * k:end - first * k]

    return LogicalSource(shape, f"{store.path}:{prefix} (mxfp8)", values, encoded)


def _bf16(store: SafetensorsSource, name: str, shape: tuple[int, ...]) -> LogicalSource:
    info = store.describe(name)
    if info.dtype != "BF16" or int(np.prod(info.shape)) != int(np.prod(shape)):
        raise ValueError(f"{name}: expected BF16{list(shape)}, found {info.dtype}{list(info.shape)}")
    return tensor_source(store, name, shape, source_shape=info.shape)


def _gain(store: SafetensorsSource, name: str, shape: tuple[int], *, centered: bool):
    """A norm's FP32 gain: (1 + w) of a centered norm, as the release computes it (an FP32 add),
    else w."""

    values = _bf16(store, name, shape).values().to(torch.float32)
    return array_source(1.0 + values if centered else values, name)


def dflash2_config(source: dict, config: dict) -> dict:
    """The `dflash2` component's config from the release's -assistant config, its fields flat.
    The release names the target layers whose outputs it reads (DFlash's hidden_states[id + 1]);
    the engine's taps are layer inputs, so target_layer_ids becomes the release's plus one, and
    num_target_layers counts the layer inputs and the final hidden state."""

    if source.get("architectures") != ["DFlash2DraftModel"] or source.get("model_type") != "qwen3":
        raise ValueError("--source dflash2 must be a DFlash2DraftModel (qwen3) directory")
    for key, expected in (("hidden_act", "silu"), ("attention_bias", False),
                          ("is_causal", False), ("hidden_size", config["hidden_size"]),
                          ("vocab_size", config["vocab_size"]),
                          ("num_target_layers", config["num_hidden_layers"])):
        if source.get(key) != expected:
            raise ValueError(f"dflash2.{key} is {source.get(key)!r}, expected {expected!r}")
    out = {"architectures": [DFLASH2_ARCHITECTURE], "model_type": "muse_glimmer_dflash2"}
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "vocab_size", "sliding_window"):
        out[key] = _int(source.get(key), f"dflash2.{key}")
    if source.get("layer_types") != ["sliding_attention"] * out["num_hidden_layers"]:
        raise ValueError("dflash2.layer_types: every layer must slide (the release's)")
    out["rms_norm_eps"] = _real(source.get("rms_norm_eps"), "dflash2.rms_norm_eps")
    rope = source.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("dflash2.rope_parameters: only the default rotation is implemented")
    out["rope_theta"] = _real(rope.get("rope_theta", source.get("rope_theta")),
                              "dflash2.rope_theta")
    draft = source.get("dflash_config")
    if not isinstance(draft, dict):
        raise ValueError("dflash2: config.json has no dflash_config")
    for key in ("block_size", "conv_kernel_size", "conv_group_size", "selector_rank",
                "selector_top_k", "mask_token_id"):
        out[key] = _int(draft.get(key), f"dflash_config.{key}")
    for scope, where in ((source, "dflash2"), (draft, "dflash_config")):
        for key, expected in (("sample_from_anchor", False), ("input_embedding_scale", 1.0),
                              ("output_multiplier", 1.0)):
            if scope.get(key, expected) != expected:
                raise ValueError(f"{where}.{key} is {scope.get(key)!r}, expected {expected!r}")
    if draft.get("final_logit_softcapping") not in (None, 0, 0.0):
        raise ValueError("dflash_config.final_logit_softcapping: the release's selector is "
                         "uncapped")
    out["selector_softcap"] = 0.0
    layers = config["num_hidden_layers"]
    taps = draft.get("target_layer_ids")
    if (not isinstance(taps, list) or not taps or taps != sorted(set(taps))
            or any(type(v) is not int or not 0 <= v < layers for v in taps)):
        raise ValueError("dflash_config.target_layer_ids must name distinct layers in order")
    out["target_layer_ids"] = [v + 1 for v in taps]
    out["num_target_layers"] = layers + 1
    if out["mask_token_id"] >= config["vocab_size"]:
        raise ValueError("dflash_config.mask_token_id lies outside the vocabulary")
    if out["selector_top_k"] > config["vocab_size"]:
        raise ValueError("dflash_config.selector_top_k exceeds the vocabulary")
    if out["hidden_size"] % out["conv_group_size"]:
        raise ValueError("dflash_config.conv_group_size must divide the width")
    return out


# A llama.cpp `dflash` GGUF's name of each of the release's drafter tensors; {i} is a layer.
DFLASH2_GGUF = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}
DFLASH2_GGUF_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
}


def dflash2_gguf_config(gguf: GGUFFile, config: dict) -> dict:
    """The `dflash2` component's config from a llama.cpp `dflash` GGUF's metadata, whose
    target_layers already count the token rows' layer input."""

    kv, m = gguf.kv, "dflash."
    if kv.get("general.architecture") != "dflash":
        raise ValueError(f"{gguf.path}: expected a llama.cpp dflash GGUF")
    out = {"architectures": [DFLASH2_ARCHITECTURE], "model_type": "muse_glimmer_dflash2"}
    for name, key in (("hidden_size", "embedding_length"),
                      ("intermediate_size", "feed_forward_length"),
                      ("num_hidden_layers", "block_count"),
                      ("num_attention_heads", "attention.head_count"),
                      ("num_key_value_heads", "attention.head_count_kv"),
                      ("head_dim", "attention.key_length"),
                      ("sliding_window", "attention.sliding_window"),
                      ("block_size", "block_size"), ("conv_kernel_size", "conv_kernel_size"),
                      ("conv_group_size", "conv_group_size"), ("selector_rank", "selector_rank"),
                      ("selector_top_k", "selector_top_k")):
        out[name] = _int(kv.get(m + key), m + key)
    out["mask_token_id"] = _int(kv.get("tokenizer.ggml.mask_token_id"),
                                "tokenizer.ggml.mask_token_id")
    out["vocab_size"] = config["vocab_size"]
    out["rms_norm_eps"] = _real(kv.get(m + "attention.layer_norm_rms_epsilon"),
                                m + "attention.layer_norm_rms_epsilon")
    out["rope_theta"] = _real(kv.get(m + "rope.freq_base"), m + "rope.freq_base")
    if float(kv.get(m + "final_logit_softcapping", 0.0)) != 0.0:
        raise ValueError(f"{m}final_logit_softcapping: the release's selector is uncapped")
    out["selector_softcap"] = 0.0
    layers = config["num_hidden_layers"]
    taps = [int(v) for v in kv.get(m + "target_layers", [])]
    if not taps or taps != sorted(set(taps)) or not 0 <= taps[0] <= taps[-1] <= layers:
        raise ValueError(f"{m}target_layers must name distinct layer inputs in order")
    out["target_layer_ids"] = taps
    out["num_target_layers"] = layers + 1
    if out["hidden_size"] != config["hidden_size"]:
        raise ValueError(f"{m}embedding_length is {out['hidden_size']}, the target's "
                         f"{config['hidden_size']}")
    if out["mask_token_id"] >= config["vocab_size"]:
        raise ValueError("tokenizer.ggml.mask_token_id lies outside the vocabulary")
    if out["selector_top_k"] > config["vocab_size"]:
        raise ValueError(f"{m}selector_top_k exceeds the vocabulary")
    if out["hidden_size"] % out["conv_group_size"]:
        raise ValueError(f"{m}conv_group_size must divide the width")
    return out


def ablation_config(edit: SafetensorsSource, layers: int, metadata: dict | None) -> dict:
    """The `ablation` component's config: each layer's attention and MLP strengths s."""

    out = {"architectures": [ABLATION_ARCHITECTURE], "model_type": "muse_glimmer_ablation"}
    for name, key in SUBLAYERS:
        strengths = []
        for i in range(layers):
            tensor = f"V.layers.{i}.{key}.s"
            info = edit.describe(tensor)
            if info.dtype != "F32" or info.shape not in ((1,), ()):
                raise ValueError(f"{tensor}: expected one F32 strength")
            strengths.append(_real(float(edit.read_flat(tensor)[0]), tensor, zero=True))
        out[f"{name}_strength"] = strengths
    recipe = (metadata or {}).get("recipe")
    if isinstance(recipe, str):
        out["recipe"] = recipe
    return out


def _safetensors_metadata(path: Path) -> dict | None:
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    metadata = header.get("__metadata__")
    return metadata if isinstance(metadata, dict) else None


def build_model(base: SafetensorsSource, *, vision: bool = False,
                dflash2: SafetensorsSource | GGUFFile | None = None,
                ablation: SafetensorsSource | None = None, gguf: GGUFFile | None = None,
                resource_overrides=None):
    """Muse Glimmer's text component from checkpoint `base`, or its weights from `gguf`, with `vision`
    `base`'s vision tower, with `dflash2` the release's drafter from its -assistant directory or a llama.cpp GGUF and
    with `ablation` the directional ablation of an edit file. A BF16 checkpoint's matrices carry
    the format their recipe quantises them to."""

    from .model import Model, Parameter

    config = text_config(base.config)
    fractional = _fractional(base)
    drafter_gguf = isinstance(dflash2, GGUFFile)
    if dflash2 is not None and fractional != (not drafter_gguf and _fractional(dflash2)):
        raise ValueError("Muse Glimmer text and DFlash2 must use the same release format")
    if gguf is not None:
        if fractional:
            raise ValueError("a Muse Glimmer GGUF converts beside Meta's NVFP4 directory")
        block = validate_gguf(gguf, config)
        if block:
            config["scaled_hadamard_block"] = block
    if fractional and vision:
        raise ValueError("The Muse Glimmer INT4 vision tower uses separate affine and INT8 weights")
    h, vocab, rows = config["hidden_size"], config["vocab_size"], config["padded_vocab_size"]
    overrides = dict(resource_overrides or {})
    references, payloads = _load_resources(base.root, vocab, overrides)
    count, special = token_domain(json.loads(payloads["resource/text/tokenizer.json"]),
                                  json.loads(payloads["resource/text/tokenizer_config.json"]),
                                  vocab)
    records = {"text": {"config": config, "resources": references}}
    if vision:
        refs, data = _load_resources(base.root, vocab, overrides, ("processor_config.json",),
                                     "vision")
        records["vision"] = {"config": vision_config(base.config, config), "target": "text",
                             "resources": refs}
        payloads |= data
    if dflash2 is not None:
        records["dflash2"] = {
            "config": (dflash2_gguf_config(dflash2, config) if drafter_gguf
                       else dflash2_config(dflash2.config, config)), "target": "text"}
    if ablation is not None:
        records["ablation"] = {"config": ablation_config(
            ablation, config["num_hidden_layers"], _safetensors_metadata(ablation.path)),
            "target": "text"}
    model = Model(records, resources=payloads, token_count=count, special_token_ids=special)

    def add(name, shape, source, inputs=(), residency="text", direct="bf16"):
        model.add(Parameter(name, shape, source, inputs=tuple(inputs), direct_format=direct,
                            residency=residency))

    def matrix(name, prefix, shape, inputs=(), store=base, residency="text", padded=None):
        if fractional:
            mma = name != "text/token_embedding"  # its rows are decoded whole, in column order
            source = fractional_q4_source(store, prefix, shape, padded, mma=mma)
            fmt = "fractional_q4_g256_mma" if mma else "fractional_q4_g256"
        else:
            source = (plain_source if _plain(store, prefix) else nvfp4_source)(store, prefix, shape, padded)
            fmt = "nvfp4"
        add(name, (padded or shape[0], shape[1]), source, inputs, residency, fmt)

    def gain(name, tensor, shape, centered, store=base, residency="text"):
        add(name, shape, _gain(store, tensor, shape, centered=centered), (), residency, "fp32")

    text_matrix, text_gain = matrix, gain
    if gguf is not None:
        interleaved = rotation_rows(config["head_dim"])
        names = {TEXT + "embed_tokens": "token_embd.weight", "lm_head": "output.weight",
                 TEXT + "norm.weight": "output_norm.weight"}
        for i in range(config["num_hidden_layers"]):
            g = f"{TEXT}layers.{i}."
            names |= {g + ours: f"blk.{i}.{theirs}.weight" for theirs, ours in GGUF_MATRICES.items()}
            names |= {f"{g}{ours}.weight": f"blk.{i}.{theirs}.weight"
                      for theirs, ours in GGUF_GAINS.items()}

        def text_matrix(name, prefix, shape, inputs=(), padded=None):
            select = interleaved if prefix.endswith((".q_proj", ".k_proj")) else None
            source = gguf_matrix(gguf, names[prefix], shape, select=select, rows=padded)
            fmt = "bf16" if source.read_encoded is None else source.read_encoded(0, 1).format
            add(name, (padded or shape[0], shape[1]), source, inputs, "text", fmt)
            if block:
                key = names[prefix].removesuffix(".weight")
                add(name + "/in_scale", (shape[1],),
                    _channel_scale(gguf, key + ".in_scale", shape[1]), (), "text", "fp32")
                if fmt == "gguf_tq1_g":
                    add(name + "/out_scale", (shape[0],),
                        _channel_scale(gguf, key + ".out_scale", shape[0], select), (), "text", "fp32")

        def text_gain(name, tensor, shape, centered):
            add(name, shape, gguf_gain(gguf, names[tensor], shape), (), "text", "fp32")

    text_matrix("text/token_embedding", TEXT + "embed_tokens", (vocab, h), padded=rows)
    text_matrix("text/output_head", "lm_head", (vocab, h), ("text/final_hidden",), padded=rows)
    text_gain("text/final_norm", TEXT + "norm.weight", (h,), False)
    heads, kv_heads, d = (config["num_attention_heads"], config["num_key_value_heads"],
                          config["head_dim"])
    width = config["intermediate_size"]
    for i in range(config["num_hidden_layers"]):
        g, p = f"{TEXT}layers.{i}.", f"text/layers/{i}/"
        a = p + "attention/"
        for role, source, n in (("query", "q_proj", heads * d), ("key", "k_proj", kv_heads * d),
                                ("value", "v_proj", kv_heads * d), ("gate", "gate_proj", heads * d)):
            text_matrix(a + role, g + "self_attn." + source, (n, h), (p + "attention_input",))
        text_matrix(a + "output", g + "self_attn.o_proj", (h, heads * d), (a + "gated_output",))
        text_gain(p + "input_norm", g + "input_layernorm.weight", (h,), True)
        text_gain(p + "post_attention_norm", g + "post_attention_layernorm.weight", (h,), True)
        text_gain(p + "ffn_norm", g + "pre_feedforward_layernorm.weight", (h,), True)
        text_gain(p + "post_ffn_norm", g + "post_feedforward_layernorm.weight", (h,), True)
        text_matrix(p + "mlp/gate", g + "mlp.gate_proj", (width, h), (p + "mlp_input",))
        text_matrix(p + "mlp/up", g + "mlp.up_proj", (width, h), (p + "mlp_input",))
        text_matrix(p + "mlp/down", g + "mlp.down_proj", (h, width), (p + "mlp_product",))
    if vision:
        _vision(model, base, records["vision"]["config"], add, matrix)
    if dflash2 is not None:
        _dflash2(model, dflash2, records["dflash2"]["config"], add, matrix)
    if ablation is not None:
        for i in range(config["num_hidden_layers"]):
            for name, key in SUBLAYERS:
                tensor = f"V.layers.{i}.{key}.V"
                info = ablation.describe(tensor)
                if info.dtype != "F32" or info.shape not in ((h, 1), (h,)):
                    raise ValueError(f"{tensor}: expected an F32 vector of {h}")
                values = ablation.read_flat(tensor).to(torch.float32).reshape(h)
                if not bool(torch.isfinite(values).all()):
                    raise ValueError(f"{tensor}: values must be finite")
                add(f"ablation/layers/{i}/{name}", (h,), array_source(values.clone(), tensor),
                    residency="ablation", direct="fp32")
    return model


def _vision(model, store: SafetensorsSource, vc: dict, add, nvfp4) -> None:
    """The tower as stored: MXFP8 attention and fc2 matrices, NVFP4 fc1, BF16 patch embedding,
    position table, adapter and projection, FP32 norms and biases."""

    vh, inner = vc["hidden_size"], vc["intermediate_size"]
    patch = 3 * vc["patch_temporal"] * vc["patch_size"] ** 2
    cells = vc["pos_emb_height"] * vc["pos_emb_width"]
    merged, hidden = vc["out_hidden_size"], vc["projector_hidden_size"]

    def bf16(name, tensor, shape, inputs=()):
        add(name, shape, _bf16(store, tensor, shape), inputs, "vision", "bf16")

    def fp32(name, tensor, shape):
        add(name, shape, array_source(_bf16(store, tensor, shape).values().to(torch.float32),
                                      tensor), (), "vision", "fp32")

    def mxfp8(name, prefix, shape, inputs):
        add(name, shape, (plain_source if _plain(store, prefix) else mxfp8_source)(store, prefix, shape),
            inputs, "vision", "mxfp8")

    v = "vision/"
    bf16(v + "patch_embedding", VISION + "patch_embedder.patch_embedding.weight", (vh, patch),
         (v + "patches",))
    bf16(v + "position_table", VISION + "patch_embedder.position_embedding_table.weight",
         (cells, vh))
    for norm in ("ln_pre", "ln_post"):
        fp32(f"{v}{norm}/weight", f"{VISION}{norm}.weight", (vh,))
        fp32(f"{v}{norm}/bias", f"{VISION}{norm}.bias", (vh,))
    for i in range(vc["num_hidden_layers"]):
        g, p = f"{VISION}layers.{i}.", f"{v}layers/{i}/"
        for norm in ("norm1", "norm2"):
            fp32(f"{p}{norm}/weight", f"{g}{norm}.weight", (vh,))
            fp32(f"{p}{norm}/bias", f"{g}{norm}.bias", (vh,))
        for role, source in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            mxfp8(f"{p}attention/{role}", f"{g}attn.{source}", (vh, vh), (p + "attention_input",))
            fp32(f"{p}attention/{role}_bias", f"{g}attn.{source}.bias", (vh,))
        mxfp8(p + "attention/output", g + "attn.proj", (vh, vh), (p + "attention/output_input",))
        fp32(p + "attention/output_bias", g + "attn.proj.bias", (vh,))
        nvfp4(p + "mlp/fc1", g + "mlp.fc1", (inner, vh), (p + "mlp_input",), residency="vision")
        fp32(p + "mlp/fc1_bias", g + "mlp.fc1.bias", (inner,))
        mxfp8(p + "mlp/fc2", g + "mlp.fc2", (vh, inner), (p + "mlp_product",))
        fp32(p + "mlp/fc2_bias", g + "mlp.fc2.bias", (vh,))
    bf16(v + "adapter/fc1", "model.vision_adapter.fc1.weight", (hidden, merged),
         (v + "merged",))
    bf16(v + "adapter/fc2", "model.vision_adapter.fc2.weight", (hidden, hidden),
         (v + "adapter/hidden",))
    bf16(v + "projection", "model.vision_projection.weight", (vc["text_hidden_size"], hidden),
         (v + "adapter/output",))


def _dflash2(model, store: SafetensorsSource | GGUFFile, drafter: dict, add, project) -> None:
    """The release's drafter: packed matrices as stored (W4A16), the convolution and selector
    projections, norms, convolution bases [side][tap][hidden] and the selector's codebooks
    [vocab][rank] BF16."""

    h, d = drafter["hidden_size"], drafter["head_dim"]
    q, kv = drafter["num_attention_heads"] * d, drafter["num_key_value_heads"] * d
    inner, rank, vocab = drafter["intermediate_size"], drafter["selector_rank"], drafter["vocab_size"]
    taps, conv = len(drafter["target_layer_ids"]), drafter["conv_kernel_size"]
    coefficients = 2 * conv * (h // drafter["conv_group_size"])

    if isinstance(store, GGUFFile):
        names = dict(DFLASH2_GGUF)
        for i in range(drafter["num_hidden_layers"]):
            names |= {f"layers.{i}.{ours}": f"blk.{i}.{theirs}"
                      for ours, theirs in DFLASH2_GGUF_LAYER.items()}
        factors = {name.removesuffix(".weight") + ".scale" for name in names.values()
                   if matrix_multiplier(store, name) is not None}
        if left := sorted(set(store.tensors) - set(names.values()) - factors):
            raise ValueError(f"{store.path}: the recipe would leave out {left[:4]}")

        def matrix(name, prefix, shape, inputs):
            source = gguf_matrix(store, names[prefix + ".weight"], shape)
            fmt = "bf16" if source.read_encoded is None else source.read_encoded(0, 1).format
            add(name, shape, source, inputs, "dflash2", fmt)

        def bf16(name, tensor, shape, inputs=()):
            if inputs:
                matrix(name, tensor.removesuffix(".weight"), shape, inputs)
            else:
                add(name, shape, gguf_values(store, names[tensor], shape), (), "dflash2", "bf16")
    else:
        def bf16(name, tensor, shape, inputs=()):
            add(name, shape, _bf16(store, tensor, shape), inputs, "dflash2", "bf16")

        def matrix(name, prefix, shape, inputs):
            project(name, prefix, shape, inputs, store=store, residency="dflash2")

    n = "dflash2/"
    matrix(n + "feature_projection", "fc", (h, taps * h), (n + "target_features",))
    bf16(n + "context_norm", "hidden_norm.weight", (h,))
    bf16(n + "final_norm", "norm.weight", (h,))
    bf16(n + "candidate_selector/hidden_projection", "candidate_selector.hidden_projection.weight",
         (rank, h), (n + "final_hidden",))
    for role in ("predecessor_codebook", "successor_codebook"):
        bf16(n + "candidate_selector/" + role, "candidate_selector." + role, (vocab, rank))
    for i in range(drafter["num_hidden_layers"]):
        g, p = f"layers.{i}.", f"{n}layers/{i}/"
        a = p + "attention/"
        bf16(p + "input_norm", g + "input_layernorm.weight", (h,))
        bf16(p + "post_attention_norm", g + "post_attention_layernorm.weight", (h,))
        bf16(a + "query_norm", g + "self_attn.q_norm.weight", (d,))
        bf16(a + "key_norm", g + "self_attn.k_norm.weight", (d,))
        matrix(a + "query", g + "self_attn.q_proj", (q, h), (p + "attention_input",))
        matrix(a + "key", g + "self_attn.k_proj", (kv, h), (p + "attention_input",))
        matrix(a + "value", g + "self_attn.v_proj", (kv, h), (p + "attention_input",))
        matrix(a + "output", g + "self_attn.o_proj", (h, q), (a + "output_input",))
        matrix(p + "mlp/gate", g + "mlp.gate_proj", (inner, h), (p + "mlp_input",))
        matrix(p + "mlp/up", g + "mlp.up_proj", (inner, h), (p + "mlp_input",))
        matrix(p + "mlp/down", g + "mlp.down_proj", (h, inner), (p + "mlp_product",))
        for branch, norm in (("attention_conv", "attention_norm"), ("mlp_conv", "mlp_norm")):
            bf16(p + branch + "/base_kernel", g + branch + ".base_kernel", (2, conv, h))
            bf16(p + branch + "/kernel_projection", g + branch + ".kernel_projection.weight",
                 (coefficients, h), (p + norm,))


def _assign(model, recipe, stored: str, *, quantize: bool = False):
    """Every parameter as its source holds it, or with `quantize` a BF16 source's matrices in their
    formats; `stored` is the text matrices' format, "gguf" for a GGUF's own."""

    probe = model.parameters["text/token_embedding"]
    if (model.config.get("architectures") != [TEXT_ARCHITECTURE] or
            (stored != "gguf" and probe.direct_format != stored) or
            (stored != "gguf" and (probe.source.read_encoded is None) != quantize)):
        raise ValueError("expected a Muse Glimmer checkpoint with "
                         f"{'BF16' if quantize else stored} text weights")
    for name, parameter in model.parameters.items():
        fmt = parameter.direct_format
        if (fmt in ("nvfp4", "mxfp8", "fractional_q4_g256", "fractional_q4_g256_mma") or
                fmt.startswith("gguf_")):
            # NVFP4 activations need the release's calibrated input scale.
            a4 = (fmt == "nvfp4" and name.startswith("text/layers/") and "/mlp/" in name and
                  parameter.source.input_divisor is not None)
            scaled = model.config.get("scaled_hadamard_block") and name.startswith("text/")
            policy = ("AllowA8" if fmt.startswith("gguf_") and not scaled else
                      "AllowA4" if a4 else "A16Only")
            method = (import_encoded if parameter.source.read_encoded is not None else
                      {"nvfp4": nvfp4_absmax, "mxfp8": mxfp8_absmax}[fmt])
            recipe.assign(name, format=fmt, method=method, source=parameter.source,
                          **({"activation_policy": policy}
                             if parameter.projection else {}))
        elif parameter.projection:
            recipe.assign(name, format="bf16", method=cast_direct, source=parameter.source,
                          activation_policy="A16Only")
        else:
            recipe.assign(name, format=fmt, method=cast_direct, source=parameter.source)

    # A GGUF's block matrices stay one object each: their formats differ within a block.
    for i in range(model.config["num_hidden_layers"]):
        p = f"text/layers/{i}/"
        a = p + "attention/"
        for group in ([a + "query", a + "key", a + "value", a + "gate"],
                      [p + "mlp/gate", p + "mlp/up"]):
            if stored != "gguf" or all(model.parameters[name].direct_format == "nvfp4"
                                       for name in group):
                recipe.group(group)
    if "vision" in model.components:
        for i in range(model.components["vision"]["config"]["num_hidden_layers"]):
            a = f"vision/layers/{i}/attention/"
            recipe.group([a + "query", a + "key", a + "value"])
    # The drafter's projections stay one object each: the shared DFlash2 drafter reads its query,
    # key and value (the context's keys and values go through the key and value alone), gate and
    # up one at a time, and an NVFP4 object cannot be read a slice at a time.


def muse_glimmer_nvfp4(model, recipe, sources):
    """Preserve ModelOpt words and calibrated A4 permissions for the text MLPs."""
    _assign(model, recipe, "nvfp4")


def muse_glimmer_nvfp4_bf16(model, recipe, sources):
    """Quantise a BF16 checkpoint to the NVFP4 artifact's formats."""
    _assign(model, recipe, "nvfp4", quantize=True)


def muse_glimmer_int4(model, recipe, sources):
    """Keep the original fractional INT4 words and BF16 inputs throughout."""
    _assign(model, recipe, "fractional_q4_g256")


def muse_glimmer_gguf(model, recipe, sources):
    """Keep the GGUF's blocks, its BF16 matrices and its FP32 norms."""
    _assign(model, recipe, "gguf")


RECIPES = {"muse_glimmer_nvfp4": muse_glimmer_nvfp4, "muse_glimmer_int4": muse_glimmer_int4,
           "muse_glimmer_gguf": muse_glimmer_gguf,
           "muse_glimmer_nvfp4_bf16": muse_glimmer_nvfp4_bf16}
