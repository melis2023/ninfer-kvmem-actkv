"""A Qwen3.5/3.8 dense GGUF kept in its own ggml block formats (GSQ-RCO mixed-precision releases).

Every text projection, the token table, the output head and the MTP head of an ``-mtp`` build are
stored as the exporter's own blocks, one ggml type per tensor, so no weight is re-quantised: a row
of the artifact is byte for byte a row of the GGUF. ``--source mtp`` replaces the GGUF's MTP head
with a safetensors one, whose projections take the official recipe's Q8 rows. An untied BF16 output
head, which some community builds keep, stays BF16, its words exact. llama.cpp's Qwen3.5 exporter
conventions are undone where they touch rows or small tensors: value heads return to the grouped
order, zero-centred norms drop their stored ``1 + w`` and ``ssm_a`` becomes ``A_log`` again.

``ssm_out`` is the exception. Its tiled value heads are its input columns, which a row copy cannot
move without re-quantising. Its encoded rows keep the stored order, and their import gives the Use an
``input_columns`` auxiliary: column ``c`` of the stored matrix multiplies element ``input_columns[c]``
of the grouped activation. Its values, like every source's, are in the grouped order, so a recipe
that re-quantises ``ssm_out`` writes grouped columns and no gather.

The GDN controls ``ssm_alpha`` and ``ssm_beta`` are BF16 operands of the Engine. Exporters store
them as BF16 words or as Q8_0 blocks (Underdog-Saluki and similar releases), whose values are
rounded to BF16: the one place a stored value changes.

Vision comes from the release's ``mmproj`` GGUF (``--source vision=mmproj.gguf``) with the official
Vision formats, DFlash2 from ``--source dflash2`` and the frontend resources from ``--model``, which
needs only the base checkpoint's config and tokenizer files.

A GGUF whose vocabulary was condensed (pruned to fewer token rows and numbered anew) converts the
same way. Its token table and output head gain zero rows up to whole 128-row tiles, the GGUF
products' row unit, and ``--model`` is the directory ``tools.convert.condense_vocabulary`` writes:
the GGUF's tokens at its ids, ``vocab_size`` the padded row count. Its drafts come from MTP or
context lookup; DFlash and DFlash2 drafters are trained on the official ids.
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable

import numpy as np
import torch

from tools.artifact.formats import GGUF_FORMATS_BY_TYPE

from .methods import cast_direct, grouped_absmax, import_encoded
from .official_recipes import Q4, Q5, Q6, Q8
from .sources.gguf import TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_PTQ1_0, GGUFFile, decode_ptq1_0
from .sources.logical import EncodedRows, LogicalSource, array_source, select_rows
from .ternary import (
    ATTENTION_HEAD_DIM,
    ATTENTION_KV_ROWS,
    ATTENTION_QUERY_ROWS,
    GDN_CHANNELS,
    GDN_HEAD_DIM,
    GDN_KEY_DIM,
    GDN_KEY_HEADS,
    GDN_TAPS,
    GDN_VALUE_DIM,
    GDN_VALUE_HEADS,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    VOCABULARY,
    RowMap,
    _direct,
    _flat,
    _norm,
    attention_rows,
    full_attention,
    rows,
    untile,
    untiled_rows,
)

MTP_BLOCK = LAYERS
# The floating-point types of a matrix stored as BF16 (bf16_source), by their words.
FLOAT_WORDS = {TYPE_BF16: "<u2", TYPE_F16: "<f2", TYPE_F32: "<f4"}

EXPECTED_HEADER = {
    "general.architecture": "qwen35",
    "qwen35.embedding_length": HIDDEN,
    "qwen35.feed_forward_length": INTERMEDIATE,
    "qwen35.attention.head_count": 24,
    "qwen35.attention.head_count_kv": 4,
    "qwen35.attention.key_length": ATTENTION_HEAD_DIM,
    "qwen35.attention.value_length": ATTENTION_HEAD_DIM,
    "qwen35.ssm.conv_kernel": GDN_TAPS,
    "qwen35.ssm.state_size": GDN_HEAD_DIM,
    "qwen35.ssm.group_count": GDN_KEY_HEADS,
    "qwen35.ssm.time_step_rank": GDN_VALUE_HEADS,
    "qwen35.ssm.inner_size": GDN_VALUE_DIM,
    "qwen35.full_attention_interval": 4,
}


def _attention_tensors(prefix: str) -> dict[str, tuple[tuple[int, ...], str]]:
    return {
        prefix + "attn_q.weight": ((2 * ATTENTION_QUERY_ROWS, HIDDEN), "blocks"),
        prefix + "attn_k.weight": ((ATTENTION_KV_ROWS, HIDDEN), "blocks"),
        prefix + "attn_v.weight": ((ATTENTION_KV_ROWS, HIDDEN), "blocks"),
        prefix + "attn_output.weight": ((HIDDEN, ATTENTION_QUERY_ROWS), "blocks"),
        prefix + "attn_q_norm.weight": ((ATTENTION_HEAD_DIM,), "F32"),
        prefix + "attn_k_norm.weight": ((ATTENTION_HEAD_DIM,), "F32"),
    }


def _layer_tensors(prefix: str) -> dict[str, tuple[tuple[int, ...], str]]:
    return {
        prefix + "attn_norm.weight": ((HIDDEN,), "F32"),
        prefix + "post_attention_norm.weight": ((HIDDEN,), "F32"),
        prefix + "ffn_gate.weight": ((INTERMEDIATE, HIDDEN), "blocks"),
        prefix + "ffn_up.weight": ((INTERMEDIATE, HIDDEN), "blocks"),
        prefix + "ffn_down.weight": ((HIDDEN, INTERMEDIATE), "blocks"),
    }


def stored_vocabulary(gguf: GGUFFile) -> int:
    """Rows of the stored token table: ``VOCABULARY``, or fewer in a condensed vocabulary (141141
    in a pruned UD-Q3_K_XL). ``validate`` holds the output head to the same rows and
    ``check_vocabulary`` the model's resources."""

    info = gguf.tensors.get("token_embd.weight")
    if info is None or len(info.shape) != 2:
        return VOCABULARY
    return int(info.shape[0])


# The GGUF matrix products (ggml_bridge_mmq.cuh) take whole 128-row tiles, so the token table and
# the output head gain zero rows up to a multiple of 128 (``VOCABULARY`` already is one). A zero
# block has a zero scale and decodes to zeros; the tokenizer's smaller public domain never reaches
# those rows.
ROW_TILE = 128


def padded_rows(rows: int) -> int:
    return -(-rows // ROW_TILE) * ROW_TILE


def tokenizer_ids(tokenizer: dict) -> dict[str, int]:
    """Every token text of a tokenizer.json and its id: the model vocabulary and added tokens."""

    ids = dict(tokenizer["model"]["vocab"])
    for entry in tokenizer.get("added_tokens", []):
        ids[entry["content"]] = entry["id"]
    return ids


def check_vocabulary(model, gguf: GGUFFile, vocabulary: int) -> None:
    """Refuse a model whose resources do not describe the GGUF's token table.

    ``vocab_size`` must be the padded row count. A condensed vocabulary also needs every tokenizer
    token at the GGUF's id of the same text (``tools.convert.condense_vocabulary`` writes such a
    ``--model`` directory) and drafts without DFlash and DFlash2, whose drafters were trained on
    the official ids.
    """

    rows = padded_rows(vocabulary)
    declared = model.config.get("vocab_size")
    if declared != rows:
        raise ValueError(
            f"{gguf.path}: token_embd.weight has {vocabulary} rows, {rows} with the zero rows "
            f"of whole 128-row tiles, but the model config declares vocab_size {declared}"
            + (
                ""
                if vocabulary == VOCABULARY
                else "; write the --model directory of a condensed vocabulary with "
                "python -m tools.convert.condense_vocabulary"
            )
        )
    if vocabulary == VOCABULARY:
        return
    drafters = [name for name in ("dflash", "dflash2") if name in model.components]
    if drafters:
        raise ValueError(
            f"{gguf.path}: a condensed vocabulary of {vocabulary} rows drafts with MTP or context "
            f"lookup; the {' and '.join(drafters)} drafter predicts the official "
            f"{VOCABULARY}-row ids"
        )
    if model.token_count > vocabulary:
        raise ValueError(
            f"{gguf.path}: the tokenizer has {model.token_count} tokens, the GGUF {vocabulary} "
            "rows; write the --model directory with python -m tools.convert.condense_vocabulary"
        )
    tokens = gguf.kv.get("tokenizer.ggml.tokens")
    payload = model.resources.get("resource/text/tokenizer.json")
    if not isinstance(tokens, list) or payload is None:
        raise ValueError(
            f"{gguf.path}: a condensed vocabulary needs the GGUF's tokenizer.ggml.tokens and the "
            "model's tokenizer.json to check one against the other"
        )
    ids = tokenizer_ids(json.loads(payload))
    wrong = sorted(
        (index, text)
        for text, index in ids.items()
        if index >= len(tokens) or tokens[index] != text
    )
    if wrong:
        index, text = wrong[0]
        stored = tokens[index] if index < len(tokens) else None
        raise ValueError(
            f"{gguf.path}: {len(wrong)} tokenizer tokens differ from the GGUF's, the first id "
            f"{index}: {text!r} in tokenizer.json, {stored!r} in the GGUF; write the --model "
            "directory from this GGUF with python -m tools.convert.condense_vocabulary"
        )


def expected_tensors(
    mtp: bool, vocabulary: int = VOCABULARY
) -> dict[str, tuple[tuple[int, ...], str | tuple[str, ...]]]:
    """Row-major shape and kinds of every tensor: "blocks" (any stored ggml block type, BF16, F16
    or F32) and the ggml type names it may have."""

    out = {
        "token_embd.weight": ((vocabulary, HIDDEN), "blocks"),
        "output.weight": ((vocabulary, HIDDEN), "blocks"),
        "output_norm.weight": ((HIDDEN,), "F32"),
    }
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        out |= _layer_tensors(p)
        if full_attention(layer):
            out |= _attention_tensors(p)
            continue
        out |= {
            p + "attn_qkv.weight": ((GDN_CHANNELS, HIDDEN), "blocks"),
            p + "attn_gate.weight": ((GDN_VALUE_DIM, HIDDEN), "blocks"),
            p + "ssm_out.weight": ((HIDDEN, GDN_VALUE_DIM), "blocks"),
            p + "ssm_alpha.weight": ((GDN_VALUE_HEADS, HIDDEN), "blocks"),
            p + "ssm_beta.weight": ((GDN_VALUE_HEADS, HIDDEN), "blocks"),
            p + "ssm_a": ((GDN_VALUE_HEADS,), "F32"),
            p + "ssm_dt.bias": ((GDN_VALUE_HEADS,), "F32"),
            p + "ssm_conv1d.weight": ((GDN_CHANNELS, GDN_TAPS), "F32"),
            p + "ssm_norm.weight": ((GDN_HEAD_DIM,), "F32"),
        }
    if mtp:
        p = f"blk.{MTP_BLOCK}."
        out |= _layer_tensors(p) | _attention_tensors(p)
        out |= {
            p + "nextn.eh_proj.weight": ((HIDDEN, 2 * HIDDEN), "blocks"),
            p + "nextn.enorm.weight": ((HIDDEN,), "F32"),
            p + "nextn.hnorm.weight": ((HIDDEN,), "F32"),
            p + "nextn.shared_head_norm.weight": ((HIDDEN,), "F32"),
        }
    return out


def has_mtp(gguf: GGUFFile) -> bool:
    return f"blk.{MTP_BLOCK}.nextn.eh_proj.weight" in gguf.tensors


def validate(gguf: GGUFFile) -> None:
    """Refuse any GGUF that is not a dense Qwen3.5/3.8-27B text tower of stored block types."""

    if any(key.startswith("prism.hadamard.") for key in gguf.kv):
        raise ValueError(
            f"{gguf.path}: a Hadamard-rotated PrismML GGUF converts with bonsai2_27b_ternary"
        )
    for key, expected in EXPECTED_HEADER.items():
        if gguf.kv.get(key) != expected:
            raise ValueError(
                f"{gguf.path}: {key} = {gguf.kv.get(key)!r}, expected {expected!r}"
            )
    mtp = has_mtp(gguf)
    blocks = gguf.kv.get("qwen35.block_count")
    if blocks != LAYERS + (1 if mtp else 0):
        raise ValueError(f"{gguf.path}: {blocks} blocks, expected {LAYERS} (+1 for MTP)")
    expected = expected_tensors(mtp, stored_vocabulary(gguf))
    if set(gguf.tensors) != set(expected):
        missing = sorted(set(expected) - set(gguf.tensors))[:5]
        extra = sorted(set(gguf.tensors) - set(expected))[:5]
        raise ValueError(
            f"{gguf.path}: tensor set mismatch (missing {missing}, extra {extra})"
        )
    for name, (shape, kind) in expected.items():
        info = gguf.tensors[name]
        kinds = (kind,) if isinstance(kind, str) else kind
        accepted = info.type_name in kinds or (
            "blocks" in kinds
            and (info.type_id in GGUF_FORMATS_BY_TYPE or info.type_id in FLOAT_WORDS)
        )
        if info.shape != shape:
            raise ValueError(
                f"{gguf.path}: {name} is {info.type_name} {info.shape}, expected {shape}"
            )
        if not accepted:
            allowed = [kind for kind in kinds if kind != "blocks"]
            if "blocks" in kinds:
                allowed.insert(0, "a block type of tools.artifact.formats.GGUF_FORMATS_BY_TYPE, "
                                  "BF16, F16 or F32")
            raise ValueError(
                f"{gguf.path}: {name} is {info.type_name} (ggml type {info.type_id}), "
                f"expected {' or '.join(allowed)}"
            )
    if gguf.truncated():
        raise ValueError(f"{gguf.path}: the data section is truncated")


def block_format(gguf: GGUFFile, tensor: str) -> str:
    return GGUF_FORMATS_BY_TYPE[gguf.info(tensor).type_id].name


GGML_Q8_0 = 8
GGML_Q2_0 = 42


def dequantize_q2_0(blocks: np.ndarray) -> np.ndarray:
    """ggml Q2_0 rows: 64 values per 18-byte block, a binary16 d then 16 code bytes; value j is
    d * (c - 1) with c the bit pair 2 (j % 4) of byte j / 4. gguf-py predates the type."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 18)
    d = b[..., :2].copy().view("<f2").astype(np.float32)
    q = b[..., 2:]
    codes = np.stack([(q >> (2 * i)) & 3 for i in range(4)], axis=-1).reshape(rows, b.shape[1], 64)
    return ((codes.astype(np.float32) - 1.0) * d).reshape(rows, -1)


def dequantize_q8_0(blocks: np.ndarray) -> np.ndarray:
    """ggml Q8_0 rows: 32 values per 34-byte block, a binary16 d then 32 signed code bytes q;
    value j is d * q[j], exact in FP32."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 34)
    d = b[..., :2].copy().view("<f2").astype(np.float32)
    q = b[..., 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(rows, -1)


def quantize_q8_0(values: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q8_0_ref over rows of whole blocks, in FP32: per 32 values a binary16
    d = amax / 127 and codes round(x / d), halves away from zero. Returns [rows, row bytes]."""

    rows = values.shape[0]
    blocks = np.ascontiguousarray(values, dtype=np.float32).reshape(rows, -1, 32)
    d = np.abs(blocks).max(axis=-1) / np.float32(127.0)
    inverse = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=d != 0)
    scaled = blocks * inverse[..., None]
    magnitude = np.abs(scaled)
    whole = np.floor(magnitude)  # magnitude + 0.5 would round 0.49999997 up to 1 in FP32
    codes = (np.sign(scaled) * (whole + (magnitude - whole >= np.float32(0.5)))).astype(np.int8)
    out = np.empty((rows, blocks.shape[1], 34), dtype=np.uint8)
    out[..., :2] = d.astype("<f2")[..., None].view(np.uint8)
    out[..., 2:] = codes.view(np.uint8)
    return out.reshape(rows, -1)


def dequantize_q4_0(blocks: np.ndarray) -> np.ndarray:
    """ggml Q4_0 rows: 32 values per 18-byte block, a binary16 d then 16 code bytes; value j is
    d * (c - 8), c the low nibble of byte j for j < 16 and the high nibble of byte j - 16 after."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 18)
    d = b[..., :2].copy().view("<f2").astype(np.float32)
    q = b[..., 2:]
    codes = np.concatenate([q & 15, q >> 4], axis=-1).astype(np.float32) - np.float32(8.0)
    return (codes * d).reshape(rows, -1)


def quantize_q4_0(values: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q4_0_ref over rows of whole blocks, in FP32: per 32 values the value m of
    the largest magnitude (the first such), d = m / -8 stored as binary16, and codes
    min(15, floor(x / d + 8.5)) from the FP32 d; value j's code is the low nibble of byte j for
    j < 16 and the high nibble of byte j - 16 after. Returns [rows, row bytes]."""

    rows = values.shape[0]
    blocks = np.ascontiguousarray(values, dtype=np.float32).reshape(rows, -1, 32)
    first = np.abs(blocks).argmax(axis=-1)
    m = np.take_along_axis(blocks, first[..., None], axis=-1)[..., 0]
    d = m / np.float32(-8.0)
    inverse = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=d != 0)
    scaled = blocks * inverse[..., None] + np.float32(8.5)
    codes = np.minimum(np.floor(scaled), np.float32(15.0)).astype(np.uint8)
    out = np.empty((rows, blocks.shape[1], 18), dtype=np.uint8)
    out[..., :2] = d.astype("<f2")[..., None].view(np.uint8)
    out[..., 2:] = codes[..., :16] | (codes[..., 16:] << 4)
    return out.reshape(rows, -1)


# ggml's E2M1 code values, doubled (kvalues_mxfp4), and UE4M3 scale bytes halved to match.
_NVFP4_VALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
                         dtype=np.float32)


def ue4m3_half(words: np.ndarray) -> np.ndarray:
    """ggml_ue4m3_to_fp32: half the unsigned E4M3 value (bias 7) of each byte, which reads bits
    0-6 only; 0x00 and 0x7F are zero."""

    x = np.asarray(words, dtype=np.uint8)
    exponent = ((x >> 3) & 15).astype(np.int32)
    mantissa = (x & 7).astype(np.float32)
    raw = np.where(exponent == 0, np.ldexp(mantissa, -9),
                   np.ldexp(np.float32(1.0) + mantissa / np.float32(8.0), exponent - 7))
    return np.where((x == 0) | (x == 0x7F), np.float32(0.0),
                    raw.astype(np.float32) * np.float32(0.5))


def dequantize_nvfp4(blocks: np.ndarray) -> np.ndarray:
    """ggml NVFP4 rows: 64 values per 36-byte block, four UE4M3 scale bytes (one per 16 values)
    then 32 code bytes; value j of sub-block s is kvalues[c] * ue4m3_half(d[s]), c the low nibble of
    byte 8 s + j for j < 8 and the high nibble of byte 8 s + j - 8 after. Exact in FP32."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 36)
    scale = ue4m3_half(b[..., :4])[..., None]
    q = b[..., 4:].reshape(rows, b.shape[1], 4, 8)
    codes = np.concatenate([q & 15, q >> 4], axis=-1)
    return (_NVFP4_VALUES[codes] * scale).reshape(rows, -1)


def nvfp4_blocks(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """ggml NVFP4 rows of pair-packed rows: `codes` uint8 ``[rows, k / 2]`` holds value 2 i in the
    low nibble of byte i and value 2 i + 1 in the high one (compressed-tensors' and ModelOpt's
    order), `scales` uint8 ``[rows, k / 16]`` an E4M3 byte for each 16 values. The bytes move and
    keep their meaning: a ggml block halves its scale and doubles its code values
    (dequantize_nvfp4), so every weight is the source's code times its scale."""

    rows = codes.shape[0] if codes.ndim == 2 else -1
    if (codes.dtype != np.uint8 or scales.dtype != np.uint8 or rows < 0
            or codes.shape[1] % 32 or scales.shape != (rows, codes.shape[1] // 8)):
        raise ValueError("NVFP4 rows need uint8 codes [rows, k / 2] and scales [rows, k / 16] "
                         "with k a multiple of 64")
    # ggml reads bits 0-6 of a scale byte and takes 0x7F as zero; E4M3 has NaN there.
    if ((scales & 0x80) != 0).any() or (scales == 0x7F).any():
        raise ValueError("NVFP4 block scales must be nonnegative finite E4M3 bytes")
    pairs = codes.reshape(rows, -1, 8)
    values = np.stack((pairs & 15, pairs >> 4), axis=-1).reshape(rows, -1, 16)
    out = np.empty((rows, codes.shape[1] // 32, 36), dtype=np.uint8)
    out[..., :4] = scales.reshape(rows, -1, 4)
    out[..., 4:] = (values[..., :8] | (values[..., 8:] << 4)).reshape(rows, -1, 32)
    return out.reshape(rows, -1)


def nvfp4_words(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of nvfp4_blocks: the pair-packed codes ``[rows, k / 2]`` and E4M3 scales
    ``[rows, k / 16]`` of ggml NVFP4 rows. ggml takes a 0x7F scale as zero; E4M3 stores 0x00."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 36)
    scales = b[..., :4].reshape(rows, -1) & 0x7F
    q = b[..., 4:].reshape(rows, -1, 8)
    values = np.concatenate([q & 15, q >> 4], axis=-1)
    codes = (values[..., 0::2] | (values[..., 1::2] << 4)).reshape(rows, -1)
    return codes, np.where(scales == 0x7F, np.uint8(0), scales)


def matrix_multiplier(gguf: GGUFFile, tensor: str) -> np.ndarray | None:
    """The FP32 factors llama.cpp multiplies an NVFP4 matrix's products by (``<name>.scale``: one a
    matrix, or one an expert of a bank), beside its blocks; None without them."""

    name = tensor.removesuffix(".weight") + ".scale"
    if gguf.info(tensor).type_id != GGML_NVFP4 or name not in gguf.tensors:
        return None
    return np.asarray(gguf.read_direct(name), dtype=np.float32).reshape(-1)


def dequantize_mxfp4(blocks: np.ndarray) -> np.ndarray:
    """ggml MXFP4 rows: 32 values per 17-byte block, an E8M0 exponent byte e then 16 code bytes;
    value j is kvalues[c] * 2^(e - 128) (kvalues doubled), c the low nibble of byte j for j < 16
    and the high nibble of byte j - 16 after. Exact in FP32."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 17)
    scale = np.ldexp(np.float32(1.0), b[..., 0].astype(np.int32) - 128).astype(np.float32)
    q = b[..., 1:]
    codes = np.concatenate([q & 15, q >> 4], axis=-1)
    return (_NVFP4_VALUES[codes] * scale[..., None]).reshape(rows, -1)


def mxfp4_as_q8_0(blocks: np.ndarray) -> np.ndarray:
    """The same values as Q8_0 rows, exactly: per block the codes' doubled values as q and
    d = 2^(e - 128) as binary16, which holds it for e in [104, 143]. A block outside that range
    raises instead of rounding."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 17)
    exponent = b[..., 0].astype(np.int32) - 128
    if exponent.size and (exponent.min() < -24 or exponent.max() > 15):
        raise ValueError(f"MXFP4 scales 2^{exponent.min()}..2^{exponent.max()} leave binary16")
    q = b[..., 1:]
    codes = np.concatenate([q & 15, q >> 4], axis=-1)
    out = np.empty((rows, b.shape[1], 34), dtype=np.uint8)
    out[..., :2] = np.ldexp(np.float32(1.0), exponent).astype("<f2")[..., None].view(np.uint8)
    out[..., 2:] = _NVFP4_VALUES[codes].astype(np.int8).view(np.uint8)
    out = out.reshape(rows, -1)
    if not np.array_equal(dequantize_q8_0(out), dequantize_mxfp4(blocks)):
        raise AssertionError("MXFP4 to Q8_0 changed a value")
    return out


def dequantize_q1_0(blocks: np.ndarray) -> np.ndarray:
    """ggml Q1_0 rows: 128 values per 18-byte block, a binary16 d then a bit a value, low bits first;
    d where the bit is set and -d where it is clear."""

    rows = blocks.shape[0]
    b = np.ascontiguousarray(blocks).reshape(rows, -1, 18)
    d = b[..., :2].copy().view("<f2").astype(np.float32)
    signs = np.unpackbits(b[..., 2:], axis=-1, bitorder="little").astype(np.float32) * 2 - 1
    return (signs * d).reshape(rows, -1)


def dequantize_ptq1_0(blocks: np.ndarray) -> np.ndarray:
    """PrismML PTQ1_0 rows (``uint8 [rows, row bytes]``, 28-byte blocks of 128 ternary values):
    each value times its block's binary16 d."""

    rows = blocks.shape[0]
    ternary = decode_ptq1_0(np.ascontiguousarray(blocks).reshape(rows, -1, 28))
    values = ternary.values.astype(np.float32) * ternary.scales.astype(np.float32)[..., None]
    return values.reshape(rows, -1)


GGML_Q4_0 = 2
GGML_MXFP4 = 39
GGML_NVFP4 = 40
GGML_Q1_0 = 41
_LOCAL_DECODERS = {GGML_Q2_0: dequantize_q2_0, GGML_Q4_0: dequantize_q4_0,
                   GGML_Q8_0: dequantize_q8_0, GGML_MXFP4: dequantize_mxfp4,
                   GGML_NVFP4: dequantize_nvfp4, GGML_Q1_0: dequantize_q1_0,
                   TYPE_PTQ1_0: dequantize_ptq1_0}


def dequantize_blocks(type_id: int, blocks: np.ndarray) -> torch.Tensor:
    """FP32 values ``[rows, columns]`` of encoded ggml rows ``blocks`` (``uint8 [rows, row
    bytes]``) of block type `type_id`: local decoders for Q1_0, Q2_0, Q4_0, Q8_0, MXFP4, NVFP4
    and PTQ1_0, gguf-py's for the others."""

    rows = blocks.shape[0]
    local = _LOCAL_DECODERS.get(type_id)
    if local is not None:
        return torch.from_numpy(np.ascontiguousarray(local(blocks))).reshape(rows, -1)
    try:
        from gguf import GGMLQuantizationType
        from gguf.quants import dequantize
    except ImportError as error:
        raise ValueError(
            "reading the values of a GGUF block matrix needs the `gguf` package; "
            "storing its blocks does not"
        ) from error
    values = dequantize(np.ascontiguousarray(blocks), GGMLQuantizationType(type_id))
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).reshape(rows, -1)


def _dequantize(gguf: GGUFFile, tensor: str, first: int, last: int) -> torch.Tensor:
    return _dequantize_rows(gguf, tensor, gguf.read_blocks(tensor, first, last))


def _dequantize_rows(gguf: GGUFFile, tensor: str, blocks: np.ndarray) -> torch.Tensor:
    """Values of encoded rows ``blocks`` (``uint8 [rows, row bytes]``) of a stored block matrix."""

    return dequantize_blocks(gguf.info(tensor).type_id, blocks)


def block_source(
    gguf: GGUFFile,
    tensor: str,
    shape: tuple[int, int],
    select: RowMap,
    columns: np.ndarray | None = None,
    stored_rows: int | None = None,
    scaled: bool = False,
) -> LogicalSource:
    """Rows of a stored matrix as encoded ggml rows, and their values on request; of a BF16, F16 or
    F32 one as its BF16 values alone (bf16_source; no encoded rows).

    ``stored_rows`` is the number of rows the GGUF holds when ``shape[0]`` is larger: the logical
    rows past it are padding, all-zero blocks (a zero scale, so every value is zero).

    ``columns`` describes a matrix stored over permuted input columns: stored column ``c``
    multiplies logical input element ``columns[c]``. The encoded rows keep the stored order and
    carry it (EncodedRows.input_columns) to the Use that imports them; the values return to the
    logical order, which every value-reading method quantises.

    An NVFP4 matrix whose product llama.cpp multiplies by a factor of its own (matrix_multiplier) is
    an error unless the caller, which passes ``scaled``, stores that factor.
    """

    factors = None if scaled else matrix_multiplier(gguf, tensor)
    if factors is not None and np.any(factors != 1.0):
        raise ValueError(f"{tensor}: the GGUF multiplies this NVFP4 matrix's products by "
                         f"{tensor.removesuffix('.weight')}.scale, which this recipe does not store")

    if gguf.info(tensor).type_id in FLOAT_WORDS:
        return bf16_source(gguf, tensor, shape, select, columns, stored_rows)
    format = block_format(gguf, tensor)
    empty = torch.empty(0, dtype=torch.float16)
    real = shape[0] if stored_rows is None else stored_rows
    if not 0 < real <= shape[0]:
        raise ValueError(f"{tensor}: {real} stored rows do not fit {shape[0]} logical rows")
    gather, logical = None, None
    if columns is not None:
        columns = np.asarray(columns, dtype=np.int64)
        if not np.array_equal(np.sort(columns), np.arange(shape[1])):
            raise ValueError(f"{tensor}: stored input columns must permute [0, {shape[1]})")
        gather = columns.astype("<i4").tobytes()
        # Logical column g is the stored column that multiplies element g.
        logical = torch.from_numpy(np.argsort(columns))

    def first_row() -> np.ndarray:
        row = gguf.read_rows(tensor, select(0, 1))
        if row.ndim != 2 or row.shape[0] != 1:
            raise ValueError(f"{tensor}: expected one uint8 row, got shape {row.shape}")
        return row

    def encoded(begin: int, end: int) -> EncodedRows:
        parts = []
        if begin < min(end, real):
            parts.append(gguf.read_rows(tensor, select(begin, min(end, real))))
        padding = end - max(begin, min(end, real))
        if padding > 0:
            row = first_row()
            parts.append(np.zeros((padding, row.shape[1]), dtype=row.dtype))
        blocks = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return EncodedRows(format, torch.from_numpy(blocks), empty, input_columns=gather)

    def values(first: int, last: int) -> torch.Tensor:
        parts = []
        if first < min(last, real):
            blocks = gguf.read_rows(tensor, select(first, min(last, real)))
            parts.append(_dequantize_rows(gguf, tensor, blocks))
        padding = last - max(first, min(last, real))
        if padding > 0:
            reference = parts[0] if parts else _dequantize_rows(gguf, tensor, first_row())
            parts.append(reference.new_zeros((padding, reference.shape[1])))
        matrix = parts[0] if len(parts) == 1 else torch.cat(parts)
        return matrix if logical is None else matrix[:, logical]

    return LogicalSource(
        shape, f"{tensor}[{format}]{list(shape)}", _flat(values, shape[1]), encoded
    )


def bf16_source(
    gguf: GGUFFile, tensor: str, shape: tuple[int, int], select: RowMap = rows(),
    columns: np.ndarray | None = None, stored_rows: int | None = None,
) -> LogicalSource:
    """Rows of a stored BF16 matrix as its exact words, or of an F16 or F32 one whose every value
    BF16 holds (llama.cpp writes a BF16 release so; any other value is an error). The arguments are
    block_source's; the values have their columns in the logical order."""

    info = gguf.info(tensor)
    stored = int(np.prod(info.shape[:-1])) if len(info.shape) > 1 else 1
    real = shape[0] if stored_rows is None else stored_rows
    if info.type_id not in FLOAT_WORDS or info.shape[-1] != shape[1]:
        raise ValueError(f"{tensor}: stored {info.type_name} {list(info.shape)}, expected BF16, "
                         f"F16 or F32 rows of {shape[1]} values")
    word = np.dtype(FLOAT_WORDS[info.type_id])
    row_bytes = word.itemsize * shape[1]
    logical = None if columns is None else np.argsort(columns)

    def values(first: int, last: int) -> torch.Tensor:
        count = max(min(last, real) - first, 0)
        out = np.zeros((last - first, shape[1]), dtype="<u2")
        if count:
            index = np.asarray(select(first, first + count), dtype=np.int64)
            if index.shape != (count,) or index.min() < 0 or index.max() >= stored:
                raise ValueError(f"{tensor}: selected rows exceed its {stored} stored rows")
            # Read runs of consecutive rows; a chunked conversion never holds a whole matrix.
            unique, inverse = np.unique(index, return_inverse=True)
            splits = np.flatnonzero(np.diff(unique) != 1) + 1
            words = np.empty((unique.size, shape[1]), dtype=word)
            for low, high in zip((0, *splits.tolist()), (*splits.tolist(), unique.size)):
                raw = gguf.tensor_bytes(tensor, int(unique[low]) * row_bytes,
                                        (int(unique[high - 1]) + 1) * row_bytes)
                words[low:high] = np.frombuffer(raw, dtype=word).reshape(high - low, shape[1])
            words = words[inverse]
            if logical is not None:
                words = words[:, logical]
            if info.type_id != TYPE_BF16:
                exact = np.ascontiguousarray(words, dtype="<f4").view("<u4")
                if np.any(exact & 0xFFFF):
                    raise ValueError(f"{tensor}: {info.type_name} values that BF16 does not hold")
                words = (exact >> 16).astype("<u2")
            out[:count] = words
        return torch.from_numpy(out.view(np.int16)).view(torch.bfloat16)

    return LogicalSource(shape, f"{tensor}[BF16]{list(shape)}", _flat(values, shape[1]))


def matrix_source(gguf: GGUFFile, tensor: str, shape: tuple[int, int], *,
                  scaled: bool = False) -> LogicalSource:
    """Every row of a stored matrix (block_source), or of a stack of matrices (an expert bank
    ``[experts, rows, k]``) by its flattened rows, matrix-major, as the file stores them."""

    info = gguf.info(tensor)
    if info.type_id not in GGUF_FORMATS_BY_TYPE and info.type_id not in FLOAT_WORDS:
        raise ValueError(f"{tensor}: expected ggml block rows or a BF16, F16 or F32 matrix, found "
                         f"{info.type_name}")
    stored = (int(np.prod(info.shape[:-1])), info.shape[-1])
    if stored != shape:
        raise ValueError(f"{tensor}: stored {info.shape}, expected rows x columns {shape}")
    return block_source(gguf, tensor, shape, rows(), scaled=scaled)


def expert_gate_up(gate: LogicalSource, up: LogicalSource, label: str, experts: int,
                   width: int) -> LogicalSource | None:
    """The gate and up rows ``[experts * width, k]`` of a layer's experts as one bank, each expert's
    gate rows followed by its up rows; None where they are stored in different formats, which keep
    a bank each."""

    if stored_format(gate) != stored_format(up):
        return None
    spans = []
    for e in range(experts):
        spans += [(e * width, (e + 1) * width),
                  ((experts + e) * width, (experts + e + 1) * width)]
    return select_rows(stacked([gate, up], label), tuple(spans))


def stored_format(source: LogicalSource) -> str:
    """The artifact format of a matrix_source."""

    return "bf16" if source.read_encoded is None else source.read_encoded(0, 1).format


def fp32_source(gguf: GGUFFile, tensor: str, shape: tuple[int, ...]) -> LogicalSource:
    """A stored tensor's values as FP32: floating-point words of any width, which it holds exactly,
    or ggml blocks decoded in FP32 as ggml decodes them."""

    info = gguf.info(tensor)
    if info.elements != int(np.prod(shape)) or (len(shape) > 1 and info.shape[-1] != shape[-1]):
        raise ValueError(f"{tensor}: stored {info.type_name} {info.shape}, expected {shape}")
    if info.type_id in GGUF_FORMATS_BY_TYPE:
        values = _dequantize(gguf, tensor, 0, int(np.prod(info.shape[:-1]))).float().reshape(shape)
        return array_source(values, tensor)
    values = gguf.read_direct(tensor).astype(np.float32).reshape(shape)
    return array_source(torch.from_numpy(np.ascontiguousarray(values)), tensor)


def stacked(parts: list[LogicalSource], label: str) -> LogicalSource:
    """The rows of `parts` one after the other: encoded rows where every part has them (blocks),
    values alone where none does (BF16)."""

    k = parts[0].shape[1]
    if any(len(p.shape) != 2 or p.shape[1] != k for p in parts):
        raise ValueError(f"{label}: stacked parts must be matrices of one width")
    if len({p.read_encoded is None for p in parts}) != 1:
        raise ValueError(f"{label}: stacked parts are stored in different formats")
    starts = np.cumsum([0] + [p.shape[0] for p in parts]).tolist()

    def pieces(begin: int, end: int):
        for part, low, high in zip(parts, starts, starts[1:]):
            a, b = max(begin, low), min(end, high)
            if a < b:
                yield part, a - low, b - low

    def values(begin: int, end: int) -> torch.Tensor:
        first, last = begin // k, -(-end // k)
        flat = torch.cat([p.values(a * k, b * k) for p, a, b in pieces(first, last)])
        return flat[begin - first * k:end - first * k]

    def encoded(begin: int, end: int) -> EncodedRows:
        blocks = [p.read_encoded(a, b) for p, a, b in pieces(begin, end)]
        if len({b.format for b in blocks}) != 1:
            raise ValueError(f"{label}: stacked parts are stored in different formats")
        if len(blocks) == 1:
            return blocks[0]
        return EncodedRows(blocks[0].format, torch.cat([b.codes for b in blocks]),
                           torch.cat([b.scales for b in blocks]))

    return LogicalSource((starts[-1], k), label, values,
                         None if parts[0].read_encoded is None else encoded)


def assign_matrix(recipe, name: str, source: LogicalSource, policy: str | None) -> str:
    """Assign a matrix_source as it is stored, blocks (with activation `policy`) or BF16 words
    (A16Only); a parameter that is no projection has no policy (None). Returns its format."""

    if source.read_encoded is None:
        fmt, method, policy = "bf16", cast_direct, policy and "A16Only"
    else:
        fmt, method = source.read_encoded(0, 1).format, import_encoded
    recipe.assign(name, format=fmt, method=method, source=source,
                  **({} if policy is None else {"activation_policy": policy}))
    return fmt


def table_digest(gguf: GGUFFile, *tensors: str) -> str:
    """SHA-256 of the bytes the artifact stores for the matrix_source of an n-gram table, or of the
    `tensors` that hold it one after another: the GGUF's own, or the BF16 words of an F16 or F32
    tensor."""

    digest = hashlib.sha256()
    for tensor in tensors:
        info = gguf.info(tensor)
        if info.type_id in FLOAT_WORDS and info.type_id != TYPE_BF16:
            source = bf16_source(gguf, tensor, info.shape)
            size, step = int(np.prod(info.shape)), info.shape[1] << 18
            for begin in range(0, size, step):
                words = source.values(begin, min(begin + step, size)).view(torch.int16)
                digest.update(words.numpy().tobytes())
            continue
        size, step = info.nbytes, 1 << 28
        for begin in range(0, size, step):
            digest.update(gguf.tensor_bytes(tensor, begin, min(begin + step, size)))
    return digest.hexdigest()


def head_source(gguf: GGUFFile) -> LogicalSource:
    """The output head as stored, padded with zero rows up to a whole number of 128-row tiles."""

    shape = tuple(gguf.info("output.weight").shape)
    return block_source(gguf, "output.weight", (padded_rows(shape[0]), shape[1]), rows(),
                        stored_rows=shape[0])


def gdn_control_source(gguf: GGUFFile, tensor: str) -> LogicalSource:
    """A GDN A/B control as its BF16 operand, its value heads in the grouped order: BF16 values
    as stored, the values of ggml blocks rounded to BF16."""

    if gguf.info(tensor).type_id not in FLOAT_WORDS:
        values = untile(_dequantize(gguf, tensor, 0, GDN_VALUE_HEADS).numpy(), 1)
        return array_source(
            torch.from_numpy(np.ascontiguousarray(values)).to(torch.bfloat16), tensor
        )
    return bf16_source(gguf, tensor, (GDN_VALUE_HEADS, HIDDEN), untiled_controls)


def untiled_controls(begin: int, end: int) -> np.ndarray:
    """RowMap of the grouped order over the stored, tiled value heads."""

    return untile(np.arange(GDN_VALUE_HEADS, dtype=np.int64), 1)[begin:end]


def q2_native_source(
    gguf: GGUFFile, tensor: str, shape: tuple[int, int], select: RowMap
) -> LogicalSource:
    """Import GSQ Q2_0 as native offset codes and the exact signed binary16 scale words.

    The row map selects rows within a tensor or flattened expert bank. The physical K padding
    holds logical integer zero (stored code 1); wholly padding groups have positive-zero scales.
    No floating-point dequantization or quantizer participates in the encoded import.
    """
    if gguf.info(tensor).type_id != GGML_Q2_0:
        raise ValueError(f"{tensor}: native Q2 import requires stored Q2_0 blocks")
    if len(shape) != 2 or shape[1] != gguf.info(tensor).shape[-1] or shape[1] % 64:
        raise ValueError(f"{tensor}: native Q2 import requires complete 64-value blocks")
    raw_source = block_source(gguf, tensor, shape, select)
    k = shape[1]
    groups, padded_groups = k // 64, ((k + 127) // 128) * 2

    def encoded(begin: int, end: int) -> EncodedRows:
        blocks = gguf.read_rows(tensor, select(begin, end)).reshape(end - begin, groups, 18)
        scale_words = np.zeros((end - begin, padded_groups), dtype="<u2")
        scale_words[:, :groups] = np.ascontiguousarray(blocks[..., :2]).view("<u2").squeeze(-1)
        scales = scale_words.view("<f2")
        if not np.isfinite(scales).all():
            raise ValueError(f"{tensor}: Q2 scales must be finite binary16 words")
        codes = np.full((end - begin, padded_groups, 16), 0x55, dtype=np.uint8)
        codes[:, :groups] = blocks[..., 2:]
        return EncodedRows("q2_g64_fp16", torch.from_numpy(codes.reshape(end - begin, -1)),
                           torch.from_numpy(scales), packed=True)

    return LogicalSource(shape, f"{tensor}[q2_g64_fp16]{list(shape)}",
                         raw_source.read_values, encoded)


def q8_native_source(
    gguf: GGUFFile, tensor: str, shape: tuple[int, int], select: RowMap
) -> LogicalSource:
    """Preserve compatible Q8_0 integer codes and binary16 scales as native Q8 planes.

    Native Q8 excludes -128 and negative-zero scales, and requires zero codes for zero-scale
    groups. Refuse an incompatible source instead of silently changing its representation.
    """
    if gguf.info(tensor).type_id != 8:
        raise ValueError(f"{tensor}: native Q8 import requires stored Q8_0 blocks")
    if len(shape) != 2 or shape[1] != gguf.info(tensor).shape[-1] or shape[1] % 32:
        raise ValueError(f"{tensor}: native Q8 import requires complete 32-value blocks")
    raw_source = block_source(gguf, tensor, shape, select)
    groups, padded_groups = shape[1] // 32, ((shape[1] + 127) // 128) * 4

    def encoded(begin: int, end: int) -> EncodedRows:
        blocks = gguf.read_rows(tensor, select(begin, end)).reshape(end - begin, groups, 34)
        raw_words = np.ascontiguousarray(blocks[..., :2]).view("<u2").squeeze(-1)
        raw_scales = raw_words.view("<f2")
        raw_codes = blocks[..., 2:]
        if (not np.isfinite(raw_scales).all() or (raw_words == 0x8000).any() or
                (raw_codes == 0x80).any() or
                ((raw_scales == 0)[..., None] & (raw_codes != 0)).any()):
            raise ValueError(f"{tensor}: Q8_0 source is outside the native Q8 code/scale contract")
        scales = np.zeros((end - begin, padded_groups), dtype="<f2")
        scales[:, :groups] = raw_scales
        codes = np.zeros((end - begin, padded_groups, 32), dtype=np.uint8)
        codes[:, :groups] = raw_codes
        return EncodedRows("q8_g32_fp16", torch.from_numpy(codes.reshape(end - begin, -1)),
                           torch.from_numpy(scales), packed=True)

    return LogicalSource(shape, f"{tensor}[q8_g32_fp16]{list(shape)}",
                         raw_source.read_values, encoded)


def tiled_input_columns(
    k_heads: int = GDN_KEY_HEADS,
    v_heads: int = GDN_VALUE_HEADS,
    head_dim: int = GDN_HEAD_DIM,
) -> np.ndarray:
    """For each stored ``ssm_out`` column (tiled value heads), its grouped activation element."""

    columns = np.arange(v_heads * head_dim, dtype=np.int64)
    tiled_head, lane = columns // head_dim, columns % head_dim
    per_key = v_heads // k_heads
    grouped_head = (tiled_head % k_heads) * per_key + tiled_head // k_heads
    return (grouped_head * head_dim + lane).astype(np.int32)


def _attention(
    gguf: GGUFFile, g: str, a: str
) -> tuple[dict[str, LogicalSource], dict[str, LogicalSource]]:
    q_shape, kv_shape = (ATTENTION_QUERY_ROWS, HIDDEN), (ATTENTION_KV_ROWS, HIDDEN)
    encoded = {
        a + "query": block_source(gguf, g + "attn_q.weight", q_shape, attention_rows(False)),
        a + "gate": block_source(gguf, g + "attn_q.weight", q_shape, attention_rows(True)),
        a + "key": block_source(gguf, g + "attn_k.weight", kv_shape, rows()),
        a + "value": block_source(gguf, g + "attn_v.weight", kv_shape, rows()),
        a + "output": block_source(
            gguf, g + "attn_output.weight", (HIDDEN, ATTENTION_QUERY_ROWS), rows()
        ),
    }
    direct = {
        a + "query_norm": _norm(gguf, g + "attn_q_norm.weight", True),
        a + "key_norm": _norm(gguf, g + "attn_k_norm.weight", True),
    }
    return encoded, direct


def _layer(
    gguf: GGUFFile, g: str, p: str
) -> tuple[dict[str, LogicalSource], dict[str, LogicalSource]]:
    encoded = {
        p + "mlp/gate": block_source(gguf, g + "ffn_gate.weight", (INTERMEDIATE, HIDDEN), rows()),
        p + "mlp/up": block_source(gguf, g + "ffn_up.weight", (INTERMEDIATE, HIDDEN), rows()),
        p + "mlp/down": block_source(
            gguf, g + "ffn_down.weight", (HIDDEN, INTERMEDIATE), rows()
        ),
    }
    direct = {
        p + "input_norm": _norm(gguf, g + "attn_norm.weight", True),
        p + "post_attention_norm": _norm(gguf, g + "post_attention_norm.weight", True),
    }
    return encoded, direct


def text_sources(
    gguf: GGUFFile, *, mtp: bool, vocabulary: int | None = None
) -> tuple[dict[str, LogicalSource], dict[str, LogicalSource]]:
    """Matrix sources (block_source) and direct sources of every GGUF-backed text (and MTP)
    parameter."""

    vocabulary = stored_vocabulary(gguf) if vocabulary is None else vocabulary
    encoded = {
        "text/token_embedding": block_source(
            gguf,
            "token_embd.weight",
            (padded_rows(vocabulary), HIDDEN),
            rows(),
            stored_rows=vocabulary,
        ),
    }
    direct = {"text/final_norm": _norm(gguf, "output_norm.weight", True)}
    encoded["text/output_head"] = head_source(gguf)
    for layer in range(LAYERS):
        g, p = f"blk.{layer}.", f"text/layers/{layer}/"
        e, d = _layer(gguf, g, p)
        encoded |= e
        direct |= d
        if full_attention(layer):
            e, d = _attention(gguf, g, p + "attention/")
            encoded |= e
            direct |= d
            continue
        n = p + "gdn/"
        qkv = g + "attn_qkv.weight"
        encoded[n + "query"] = block_source(gguf, qkv, (GDN_KEY_DIM, HIDDEN), rows())
        encoded[n + "key"] = block_source(gguf, qkv, (GDN_KEY_DIM, HIDDEN), rows(GDN_KEY_DIM))
        encoded[n + "value"] = block_source(
            gguf, qkv, (GDN_VALUE_DIM, HIDDEN), untiled_rows(2 * GDN_KEY_DIM)
        )
        encoded[n + "z"] = block_source(
            gguf, g + "attn_gate.weight", (GDN_VALUE_DIM, HIDDEN), untiled_rows(0)
        )
        # Tiled input columns: an import keeps them and its Use gathers the grouped activation.
        encoded[n + "output"] = block_source(
            gguf,
            g + "ssm_out.weight",
            (HIDDEN, GDN_VALUE_DIM),
            rows(),
            tiled_input_columns(),
        )
        for role, tensor in (("a_projection", "ssm_alpha.weight"), ("b_projection", "ssm_beta.weight")):
            direct[n + role] = gdn_control_source(gguf, g + tensor)
        ssm_a = untile(gguf.read_direct(g + "ssm_a"), 1).astype(np.float64)
        if not np.all(ssm_a < 0):
            raise ValueError(f"{g}ssm_a must be strictly negative (-exp(A_log))")
        direct[n + "a_log"] = _direct(
            np.log(-ssm_a).astype(np.float32), torch.float32, g + "ssm_a"
        )
        direct[n + "dt_bias"] = _direct(
            untile(gguf.read_direct(g + "ssm_dt.bias"), 1), torch.float32, g + "ssm_dt.bias"
        )
        taps = gguf.read_direct(g + "ssm_conv1d.weight")
        channels = np.concatenate(
            [taps[: 2 * GDN_KEY_DIM], untile(taps[2 * GDN_KEY_DIM :], GDN_HEAD_DIM)]
        )
        direct[n + "convolution"] = _direct(
            channels.T, torch.bfloat16, g + "ssm_conv1d.weight"
        )
        direct[n + "norm"] = _norm(gguf, g + "ssm_norm.weight", False)
    if mtp:
        g, p = f"blk.{MTP_BLOCK}.", "mtp/layers/0/"
        e, d = _layer(gguf, g, p)
        encoded |= e
        direct |= d
        e, d = _attention(gguf, g, p + "attention/")
        encoded |= e
        direct |= d
        encoded["mtp/input_projection"] = block_source(
            gguf, g + "nextn.eh_proj.weight", (HIDDEN, 2 * HIDDEN), rows()
        )
        for role, tensor in (
            ("embedding_norm", "nextn.enorm.weight"),
            ("hidden_norm", "nextn.hnorm.weight"),
            ("final_norm", "nextn.shared_head_norm.weight"),
        ):
            direct["mtp/" + role] = _norm(gguf, g + tensor, True)
    return encoded, direct


def _vision_format(name: str) -> str:
    if name == "vision/patch_embedding":
        return Q6
    if name.startswith("vision/merger/"):
        return Q8
    if name.endswith(("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")):
        return Q4
    return Q5


def _vision_source(model, sources):
    from .sources.gguf_source import GGUFSource, HFAliasSource, qwen35_vision_name_map

    mmproj = sources["vision"]
    if not isinstance(mmproj, GGUFSource):
        return mmproj
    config = model.components["vision"]["config"]
    names, transforms, shapes, composites = qwen35_vision_name_map(
        config["depth"],
        hidden_size=config["hidden_size"],
        in_channels=config.get("in_channels", 3),
        temporal_patch_size=config["temporal_patch_size"],
        patch_size=config["patch_size"],
    )
    return HFAliasSource(
        mmproj, names, transforms=transforms, shapes=shapes, composites=composites
    )


def assign_vision(model, recipe, sources) -> None:
    """Every Vision parameter from `--source vision` (the release's mmproj GGUF, or a checkpoint):
    projections in the official Vision formats, the rest in their direct formats."""

    vision = _vision_source(model, sources)
    for name, parameter in model.parameters.items():
        if not name.startswith("vision/"):
            continue
        source = model.source(name, vision)
        if parameter.projection:
            recipe.assign(name, format=_vision_format(name), method=grouped_absmax, source=source)
        else:
            recipe.assign(
                name, format=parameter.direct_format, method=cast_direct, source=source
            )


def _companions(model, recipe, sources) -> None:
    """Vision from the mmproj GGUF in the official formats; DFlash2 as the official recipe."""

    if "vision" in model.components:
        assign_vision(model, recipe, sources)
    for name, parameter in model.parameters.items():
        if name.startswith(("dflash/", "dflash2/")) and parameter.projection:
            if name.endswith(
                (
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            recipe.assign(name, format=Q8, method=grouped_absmax)
    for backend in ("dflash", "dflash2"):
        if backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _group_same_format(recipe, names: list[str], formats: dict[str, str]) -> None:
    if len({formats[name] for name in names}) == 1:
        recipe.group(names)


def qwen3_8_27b_gguf(model, recipe, sources):
    """A Qwen3.8-27B GGUF in its own block formats from `--source gguf=MODEL.gguf`."""

    config = model.config
    if (
        "num_experts" in config
        or config["hidden_size"] != HIDDEN
        or config["num_hidden_layers"] != LAYERS
    ):
        raise ValueError("the GGUF block recipe requires the Qwen3.8-27B Dense geometry")
    gguf = sources["gguf"]
    if not isinstance(gguf, GGUFFile):
        raise ValueError("--source gguf must name the model's .gguf file")
    validate(gguf)
    vocabulary = stored_vocabulary(gguf)
    check_vocabulary(model, gguf, vocabulary)
    # The GGUF's own MTP head (block 64), unless `--source mtp` names another one, which takes the
    # official recipe's Q8 projections.
    mtp = "mtp" in model.components and "mtp" not in sources
    if mtp and not has_mtp(gguf):
        raise ValueError(f"{gguf.path}: the MTP component needs an -mtp GGUF (blk.64.nextn.*)")
    _companions(model, recipe, sources)
    if "mtp" in model.components and not mtp:
        for name, parameter in model.parameters.items():
            if name.startswith("mtp/") and parameter.projection:
                recipe.assign(name, format=Q8, method=grouped_absmax)
    encoded, direct = text_sources(gguf, mtp=mtp, vocabulary=vocabulary)
    formats = {}
    for name, source in encoded.items():
        formats[name] = assign_matrix(recipe, name, source, "AllowA8")
    for name, source in direct.items():
        recipe.assign(
            name,
            format=model.parameters[name].direct_format,
            method=cast_direct,
            source=source,
        )
    prefixes = [f"text/layers/{layer}/" for layer in range(LAYERS)]
    if mtp:
        prefixes.append("mtp/layers/0/")
    for p in prefixes:
        if p.startswith("text/") and not full_attention(int(p.split("/")[2])):
            n = p + "gdn/"
            qkv = [n + "query", n + "key", n + "value"]
            recipe.group(qkv + [n + "z"] if formats[n + "z"] == formats[n + "query"] else qkv)
            recipe.separate([n + "a_projection", n + "b_projection"])
        else:
            a = p + "attention/"
            _group_same_format(
                recipe, [a + "query", a + "key", a + "gate", a + "value"], formats
            )
        _group_same_format(recipe, [p + "mlp/gate", p + "mlp/up"], formats)


RECIPES = {"qwen3_8_27b_gguf": qwen3_8_27b_gguf}

__all__ = [
    "EXPECTED_HEADER",
    "RECIPES",
    "assign_vision",
    "block_format",
    "assign_matrix",
    "bf16_source",
    "block_source",
    "check_vocabulary",
    "expected_tensors",
    "gdn_control_source",
    "has_mtp",
    "head_source",
    "qwen3_8_27b_gguf",
    "q2_native_source",
    "padded_rows",
    "stored_vocabulary",
    "tokenizer_ids",
    "q8_native_source",
    "text_sources",
    "tiled_input_columns",
    "validate",
]
