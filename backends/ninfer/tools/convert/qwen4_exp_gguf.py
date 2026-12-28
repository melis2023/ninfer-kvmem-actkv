"""A Qwen3.8-Flash-Next GGUF (llama.cpp ``qwen4exp``) kept in its own ggml block formats.

The GSQ-RCO releases store every matrix in the type its allocation chose, one ggml type per tensor,
so no weight is re-quantised: a row of the artifact is byte for byte a row of the GGUF, and the
expert banks keep the exporter's expert-major layout. The hyper-connection matrices, BF16 in the
release, become ggml Q8_0 rows, the one re-quantised form, which their kernels read; the other BF16
matrices (router, indexer, the GDN gates) stay BF16; F32/F16 vectors become the artifact's direct
formats.

llama.cpp's exporter conventions are undone where they touch rows or small tensors: Gated DeltaNet
value heads return to the grouped order (stored ``ssm_out`` blocks keep their tiled input columns,
which a row copy cannot move, and their import carries them as an ``input_columns`` auxiliary; its
values and BF16 rows return to the grouped order), zero-centred norms drop their
stored ``1 + w`` (every norm but ``ssm_norm``), ``ssm_a`` becomes ``A_log`` again, the head-
interleaved ``attn_q`` splits into query and gate rows, and the indexer's split projections and the
squeezed PLE convolution keep the layout the HF adapter (qwen4_exp.py) declares.

The first shard of a GSQ-RCO release holds the model; the second holds only
``per_layer_token_embd``, the n-gram table, which every release shares byte for byte. A llama.cpp
split (Unsloth's releases: the metadata in the first shard, the tensors in the next ones, the table
in the last) is read as one file from its first shard (``GGUFSplit``), and its last shard is the
``ngram`` source. The recipe imports the table row for row as the ``ngram`` component's table, into
the model's artifact or into a table artifact of its own, and records the SHA-256 of its bytes, by
which a model stored without the table names the one it reads.

The MTP block is the block after the model's last, with ``nextn.*`` tensors: in an MTP GGUF of its
own (Unsloth's ``MTP/`` folder; Flash-Next's has no embedding or head) or in the model's own GGUF
(Unsloth's Qwen4-35B-A3B releases: ``nextn_predict_layers`` 1, 41 blocks for 40 layers).

llama.cpp's exporter writes matrices that read the same input as one tensor, the plain row
concatenation of the two it replaces (its pull requests 31028 and 32102; Unsloth's Qwen4 releases):
``attn_qkv_gate`` = [``attn_qkv``; ``attn_gate``] and ``ssm_beta_alpha`` = [``ssm_beta``;
``ssm_alpha``] in the Gated DeltaNet layers, ``hc_{attn,ffn}_down_inject`` = [``hc_*_down``;
``hc_*_inject``] in every block. Each part keeps its conventions, and the converter reads both
layouts.
"""

from __future__ import annotations

from math import prod

import numpy as np
import torch

from tools.artifact.formats import GGUF_FORMATS_BY_TYPE

from .gguf_blocks import (
    FLOAT_WORDS,
    GGML_Q8_0,
    _dequantize,
    _vision_source,
    assign_matrix,
    block_format,
    block_source,
    dequantize_q8_0,
    q2_native_source,
    q8_native_source,
    quantize_q8_0,
    refuse_rotated,
    table_digest,
    table_source,
)
from .gguf_blocks import matrix_source as stored_matrix
from .methods import cast_direct, import_encoded
from .sources.gguf import TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_I32, GGUFFile
from .sources.logical import EncodedRows, LogicalSource, array_source
from .ternary import (
    GDN_CHANNELS,
    GDN_HEAD_DIM,
    GDN_KEY_DIM,
    GDN_VALUE_DIM,
    GDN_VALUE_HEADS,
    RowMap,
    _flat,
    attention_rows,
    rows,
    sign_auxiliary,
    tiled_to_grouped_permutation,
    untile,
    untiled_rows,
)
from .gguf_blocks import tiled_input_columns
from .ternarynet import (
    Rotations,
    check_rotations,
    expected_layout,
    expert_place,
    expert_rotation,
    read_rotations,
    rotated,
    split_head,
    tiers,
    unrotated,
    widened_q8_0,
)

HIDDEN = 2560
LAYERS = 48
VOCABULARY = 248320
STREAMS = 4
WIDTH = STREAMS * HIDDEN
LOWRANK = 320
EXPERTS = 512
EXPERT_WIDTH = 640
SHARED_WIDTH = 640
QUERY_ROWS = 24 * 256
KV_ROWS = 2 * 256
HEAD_DIM = 256
INDEXER_HEADS = 4
INDEXER_DIM = 128
NGRAM_WIDTH = 160
NGRAM_HEADS = 16
NGRAM_TENSOR = "per_layer_token_embd.weight"

EXPECTED_HEADER = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": LAYERS,
    "qwen4exp.embedding_length": HIDDEN,
    "qwen4exp.attention.head_count": 24,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": HEAD_DIM,
    "qwen4exp.attention.value_length": HEAD_DIM,
    "qwen4exp.expert_used_count": 10,
    "qwen4exp.expert_feed_forward_length": EXPERT_WIDTH,
    "qwen4exp.expert_shared_feed_forward_length": SHARED_WIDTH,
    "qwen4exp.ssm.conv_kernel": 4,
    "qwen4exp.ssm.state_size": GDN_HEAD_DIM,
    "qwen4exp.ssm.group_count": 16,
    "qwen4exp.ssm.time_step_rank": GDN_VALUE_HEADS,
    "qwen4exp.ssm.inner_size": GDN_VALUE_DIM,
    "qwen4exp.full_attention_interval": 4,
    "qwen4exp.hyper_connection.count": STREAMS,
    "qwen4exp.hyper_connection.low_rank": LOWRANK,
    "qwen4exp.attention.indexer.head_count": INDEXER_HEADS,
    "qwen4exp.attention.indexer.key_length": INDEXER_DIM,
    "qwen4exp.attention.indexer.top_k": 2048,
    "qwen4exp.ple.layers": [1],
    "qwen4exp.ple.ngram_size": 3,
    "qwen4exp.ple.heads_per_ngram": 8,
    "qwen4exp.ple.conv_kernel": 4,
    "qwen4exp.embedding_length_per_layer_input": NGRAM_WIDTH,
}

# What a tensor may be stored as: a ggml block matrix or BF16 ("matrix"), or a direct vector.
MATRIX = "matrix"
DIRECT = (TYPE_F32, TYPE_F16, TYPE_BF16)

# The MTP block of an MTP GGUF (Unsloth's `MTP/mtp-Qwen3.8-Flash-Next-shared-*.gguf`): the trailing
# block 48, which shares the token embedding and the head with the model it drafts for.
MTP_BLOCK = LAYERS
MTP_HEADER = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": LAYERS + 1,
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.nextn_shared_target_tensors": True,
    "qwen4exp.embedding_length": HIDDEN,
    "qwen4exp.attention.head_count": 24,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": HEAD_DIM,
    "qwen4exp.attention.value_length": HEAD_DIM,
    "qwen4exp.expert_used_count": 10,
    "qwen4exp.expert_feed_forward_length": EXPERT_WIDTH,
    "qwen4exp.expert_shared_feed_forward_length": SHARED_WIDTH,
    "qwen4exp.hyper_connection.count": STREAMS,
    "qwen4exp.hyper_connection.low_rank": LOWRANK,
    "qwen4exp.attention.indexer.head_count": INDEXER_HEADS,
    "qwen4exp.attention.indexer.key_length": INDEXER_DIM,
    "qwen4exp.attention.indexer.top_k": 2048,
}


def untiled_heads(k_heads: int = 16, v_heads: int = GDN_VALUE_HEADS, base: int = 0) -> RowMap:
    """Grouped value heads of a [heads, k] matrix (one row per head) stored tiled from source row
    `base`."""

    permutation = tiled_to_grouped_permutation(k_heads, v_heads)

    def select(begin: int, end: int) -> np.ndarray:
        return base + permutation[np.arange(begin, end, dtype=np.int64)]

    return select


QKV_GATE = "qkv_gate"
BETA_ALPHA = "beta_alpha"
DOWN_INJECT = "down_inject"
_FUSED_SUFFIXES = {
    QKV_GATE: ".attn_qkv_gate.weight",
    BETA_ALPHA: ".ssm_beta_alpha.weight",
    DOWN_INJECT: ".hc_attn_down_inject.weight",
}


def fused_layout(gguf: GGUFFile) -> frozenset[str]:
    """Which of llama.cpp's concatenated matrices the GGUF stores (module docstring)."""

    names = tuple(gguf.tensors)
    return frozenset(kind for kind, suffix in _FUSED_SUFFIXES.items()
                     if any(name.endswith(suffix) for name in names))


def full_attention(layer: int) -> bool:
    return layer % 4 == 3


def _geometry(config: dict | None, experts_override: int | None = None) -> dict:
    """Resolve Qwen4 / Qwen3.8-Flash-Next geometry from an artifact text config (or Flash-Next 80B
    defaults when config is None)."""

    if config is None:
        return {
            "dense": False,
            "hidden": HIDDEN,
            "layers": LAYERS,
            "vocab": VOCABULARY,
            "streams": STREAMS,
            "width": WIDTH,
            "lowrank": LOWRANK,
            "q_heads": 24,
            "kv_heads": 2,
            "head_dim": HEAD_DIM,
            "query_rows": QUERY_ROWS,
            "kv_rows": KV_ROWS,
            "idx_heads": INDEXER_HEADS,
            "idx_dim": INDEXER_DIM,
            "idx_budget": 2048,
            "gdn_k_heads": 16,
            "gdn_v_heads": GDN_VALUE_HEADS,
            "gdn_head_dim": GDN_HEAD_DIM,
            "gdn_k_dim": GDN_KEY_DIM,
            "gdn_v_dim": GDN_VALUE_DIM,
            "gdn_channels": GDN_CHANNELS,
            "gdn_conv": 4,
            "intermediate": 0,
            "experts": EXPERTS if experts_override is None else experts_override,
            "top_k": 10,
            "expert_width": EXPERT_WIDTH,
            "shared_width": SHARED_WIDTH,
            "layer_types": ["full_attention" if full_attention(i) else "linear_attention"
                            for i in range(LAYERS)],
            "ple_layers": (1,),
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_conv": 4,
            "ngram_width": NGRAM_WIDTH,
            "gdn_gate_silu": True,
        }
    dense = config.get("architectures") == ["Qwen4ForCausalLM"] or not config.get("num_experts")
    hidden = int(config["hidden_size"])
    streams = int(config["hc_count"])
    q_heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config["head_dim"])
    gdn_k_heads = int(config["linear_num_key_heads"])
    gdn_v_heads = int(config["linear_num_value_heads"])
    gdn_head_dim = int(config["linear_value_head_dim"])
    gdn_k_dim = gdn_k_heads * int(config["linear_key_head_dim"])
    gdn_v_dim = gdn_v_heads * gdn_head_dim
    ple_layers = tuple(config.get("ple_layers", ()))
    ngram_size = int(config.get("ngram_size", 3))
    heads_per_ngram = int(config.get("heads_per_ngram", 8))
    ple_embed_dim = int(config.get("ple_embed_dim", 0))
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ngram_width = ple_embed_dim // ngram_heads if ple_embed_dim and ngram_heads else 0
    return {
        "dense": dense,
        "hidden": hidden,
        "layers": int(config["num_hidden_layers"]),
        "vocab": int(config["vocab_size"]),
        "streams": streams,
        "width": streams * hidden,
        "lowrank": int(config["hc_lowrank"]),
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "query_rows": q_heads * head_dim,
        "kv_rows": kv_heads * head_dim,
        "idx_heads": int(config["indexer_n_heads"]),
        "idx_dim": int(config["indexer_head_dim"]),
        "idx_budget": int(config["indexer_budget"]),
        "gdn_k_heads": gdn_k_heads,
        "gdn_v_heads": gdn_v_heads,
        "gdn_head_dim": gdn_head_dim,
        "gdn_k_dim": gdn_k_dim,
        "gdn_v_dim": gdn_v_dim,
        "gdn_channels": 2 * gdn_k_dim + gdn_v_dim,
        "gdn_conv": int(config["linear_conv_kernel_dim"]),
        "intermediate": int(config.get("intermediate_size", 0)),
        "experts": 0 if dense else (int(config["num_experts"]) if experts_override is None
                                    else experts_override),
        "top_k": 0 if dense else int(config["num_experts_per_tok"]),
        "expert_width": 0 if dense else int(config["moe_intermediate_size"]),
        "shared_width": 0 if dense else int(config["shared_expert_intermediate_size"]),
        "layer_types": list(config["layer_types"]),
        "ple_layers": ple_layers,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ple_conv": int(config.get("ple_conv_kernel_size", 4)),
        "ngram_width": ngram_width,
        "gdn_gate_silu": bool(config.get("gdn_gate_silu", True)),
    }


def _hc(prefix: str) -> dict[str, tuple[tuple[int, ...], str]]:
    return {
        prefix + "norm.weight": ((WIDTH,), "direct"),
        prefix + "down.weight": ((LOWRANK, WIDTH), MATRIX),
        prefix + "up.weight": ((WIDTH, LOWRANK), MATRIX),
    }


def expected_tensors(
    ple_layers: tuple[int, ...] = (1,),
    experts: int = EXPERTS,
    routed: bool = True,
    *,
    config: dict | None = None,
    separate_q_gate: bool = False,
    fused: frozenset[str] = frozenset(),
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Row-major shape and kind of every tensor of the model shard; an expert-pruned release keeps
    `experts` of the 512 (and one router row for each). A skeleton GGUF, whose routed experts are
    stored elsewhere (an Edge0 release), has none of the three expert banks (`routed` false). Pass
    `config` to derive geometry for dense Qwen4 or Qwen4-35B-A3B instead of Flash-Next 80B, and
    `fused` (fused_layout) for llama.cpp's concatenated matrices."""

    g = _geometry(config, None if config is not None else experts)
    hidden, width, lowrank, streams = g["hidden"], g["width"], g["lowrank"], g["streams"]
    query_rows, kv_rows, head_dim = g["query_rows"], g["kv_rows"], g["head_dim"]
    idx_heads, idx_dim = g["idx_heads"], g["idx_dim"]
    gdn_channels, gdn_v_dim, gdn_v_heads = g["gdn_channels"], g["gdn_v_dim"], g["gdn_v_heads"]
    gdn_head_dim, gdn_conv = g["gdn_head_dim"], g["gdn_conv"]
    ple = g["ple_layers"] if config is not None else ple_layers
    out = {
        "token_embd.weight": ((g["vocab"], hidden), MATRIX),
        "output.weight": ((g["vocab"], hidden), MATRIX),
        "output_hc_norm.weight": ((width,), "direct"),
        "output_hc_down.weight": ((lowrank, width), MATRIX),
        "output_hc_up.weight": ((width, lowrank), MATRIX),
    }
    for layer in range(g["layers"]):
        p = f"blk.{layer}."
        out |= _block_hc(p, g, fused)
        if g["dense"]:
            inter = g["intermediate"]
            out |= {
                p + "ffn_gate.weight": ((inter, hidden), MATRIX),
                p + "ffn_up.weight": ((inter, hidden), MATRIX),
                p + "ffn_down.weight": ((hidden, inter), MATRIX),
            }
        else:
            n_exp, e_w, s_w = g["experts"], g["expert_width"], g["shared_width"]
            out |= {
                p + "ffn_gate_inp.weight": ((n_exp, hidden), MATRIX),
                p + "ffn_gate_inp_shexp.weight": ((hidden,), "direct"),
                p + "ffn_gate_shexp.weight": ((s_w, hidden), MATRIX),
                p + "ffn_up_shexp.weight": ((s_w, hidden), MATRIX),
                p + "ffn_down_shexp.weight": ((hidden, s_w), MATRIX),
            }
            if routed:
                out |= {
                    p + "ffn_gate_exps.weight": ((n_exp, e_w, hidden), MATRIX),
                    p + "ffn_up_exps.weight": ((n_exp, e_w, hidden), MATRIX),
                    p + "ffn_down_exps.weight": ((n_exp, hidden, e_w), MATRIX),
                }
        if g["layer_types"][layer] == "full_attention":
            if separate_q_gate:
                out |= {
                    p + "attn_q.weight": ((query_rows, hidden), MATRIX),
                    p + "attn_q_gate.weight": ((query_rows, hidden), MATRIX),
                }
            else:
                out[p + "attn_q.weight"] = ((2 * query_rows, hidden), MATRIX)
            out |= {
                p + "attn_k.weight": ((kv_rows, hidden), MATRIX),
                p + "attn_v.weight": ((kv_rows, hidden), MATRIX),
                p + "attn_output.weight": ((hidden, query_rows), MATRIX),
                p + "attn_q_norm.weight": ((head_dim,), "direct"),
                p + "attn_k_norm.weight": ((head_dim,), "direct"),
                p + "indexer.q_proj.weight": ((idx_heads * idx_dim, hidden), MATRIX),
                p + "indexer.k_proj.weight": ((idx_dim, hidden), MATRIX),
                p + "indexer.q_norm.weight": ((idx_dim,), "direct"),
                p + "indexer.k_norm.weight": ((idx_dim,), "direct"),
            }
        else:
            if QKV_GATE in fused:
                out[p + "attn_qkv_gate.weight"] = ((gdn_channels + gdn_v_dim, hidden), MATRIX)
            else:
                out |= {
                    p + "attn_qkv.weight": ((gdn_channels, hidden), MATRIX),
                    p + "attn_gate.weight": ((gdn_v_dim, hidden), MATRIX),
                }
            if BETA_ALPHA in fused:
                out[p + "ssm_beta_alpha.weight"] = ((2 * gdn_v_heads, hidden), MATRIX)
            else:
                out |= {
                    p + "ssm_alpha.weight": ((gdn_v_heads, hidden), MATRIX),
                    p + "ssm_beta.weight": ((gdn_v_heads, hidden), MATRIX),
                }
            out |= {
                p + "ssm_out.weight": ((hidden, gdn_v_dim), MATRIX),
                p + "ssm_a": ((gdn_v_heads,), "direct"),
                p + "ssm_dt.bias": ((gdn_v_heads,), "direct"),
                p + "ssm_conv1d.weight": ((gdn_channels, gdn_conv), "direct"),
                p + "ssm_norm.weight": ((gdn_head_dim,), "direct"),
            }
        if layer in ple:
            out |= {
                p + "ple_key.weight": ((width, hidden), MATRIX),
                p + "ple_value.weight": ((hidden, hidden), MATRIX),
                p + "ple_norm_key.weight": ((width,), "direct"),
                p + "ple_norm_query.weight": ((width,), "direct"),
                p + "ple_norm_conv.weight": ((width,), "direct"),
                p + "ple_conv1d.weight": ((width, g["ple_conv"]), "direct"),
            }
    return out


def _block_hc(p: str, g: dict, fused: frozenset[str]) -> dict[str, tuple[tuple[int, ...], str]]:
    """A block's two hyper-connection mixers: down and inject apart, or concatenated."""

    width, lowrank, streams = g["width"], g["lowrank"], g["streams"]
    out = {}
    for half in ("attn", "ffn"):
        out |= {
            p + f"hc_{half}_norm.weight": ((width,), "direct"),
            p + f"hc_{half}_up.weight": ((width, lowrank), MATRIX),
        }
        if DOWN_INJECT in fused:
            out[p + f"hc_{half}_down_inject.weight"] = ((lowrank + streams, width), MATRIX)
        else:
            out |= {
                p + f"hc_{half}_down.weight": ((lowrank, width), MATRIX),
                p + f"hc_{half}_inject.weight": ((streams, width), MATRIX),
            }
    return out


def _qsa_layer(p: str, experts: int, g: dict | None = None,
               fused: frozenset[str] = frozenset()) -> dict[str, tuple[tuple[int, ...], str]]:
    """A sparse-attention block's tensors with their MoE (the MTP block's layer)."""

    g = g or _geometry(None)
    hidden, head_dim = g["hidden"], g["head_dim"]
    query_rows, kv_rows = g["query_rows"], g["kv_rows"]
    idx_heads, idx_dim = g["idx_heads"], g["idx_dim"]
    expert_width, shared_width = g["expert_width"], g["shared_width"]
    return _block_hc(p, g, fused) | {
        p + "attn_q.weight": ((2 * query_rows, hidden), MATRIX),
        p + "attn_k.weight": ((kv_rows, hidden), MATRIX),
        p + "attn_v.weight": ((kv_rows, hidden), MATRIX),
        p + "attn_output.weight": ((hidden, query_rows), MATRIX),
        p + "attn_q_norm.weight": ((head_dim,), "direct"),
        p + "attn_k_norm.weight": ((head_dim,), "direct"),
        p + "indexer.q_proj.weight": ((idx_heads * idx_dim, hidden), MATRIX),
        p + "indexer.k_proj.weight": ((idx_dim, hidden), MATRIX),
        p + "indexer.q_norm.weight": ((idx_dim,), "direct"),
        p + "indexer.k_norm.weight": ((idx_dim,), "direct"),
        p + "ffn_gate_inp.weight": ((experts, hidden), MATRIX),
        p + "ffn_gate_inp_shexp.weight": ((hidden,), "direct"),
        p + "ffn_gate_exps.weight": ((experts, expert_width, hidden), MATRIX),
        p + "ffn_up_exps.weight": ((experts, expert_width, hidden), MATRIX),
        p + "ffn_down_exps.weight": ((experts, hidden, expert_width), MATRIX),
        p + "ffn_gate_shexp.weight": ((shared_width, hidden), MATRIX),
        p + "ffn_up_shexp.weight": ((shared_width, hidden), MATRIX),
        p + "ffn_down_shexp.weight": ((hidden, shared_width), MATRIX),
    }


def expected_mtp_tensors(experts: int = EXPERTS, *, config: dict | None = None,
                         fused: frozenset[str] = frozenset(),
                         block: int | None = None) -> dict[str, tuple[tuple[int, ...], str]]:
    """Row-major shape and kind of every tensor of the MTP block: the layer of block `block` (the
    one after the model's last: 48 in Flash-Next), the fused input projection `eh_proj` =
    [fc_embedding | fc_hidden] (embedding columns first), the two input norms and the block's own
    final mixer (`hc_head_*`). `config` gives a Qwen4 MoE geometry instead of Flash-Next's."""

    g = _geometry(config)
    hidden, width, lowrank = g["hidden"], g["width"], g["lowrank"]
    p = f"blk.{g['layers'] if block is None else block}."
    return _qsa_layer(p, experts, g, fused) | {
        p + "nextn.eh_proj.weight": ((hidden, 2 * hidden), MATRIX),
        p + "nextn.enorm.weight": ((hidden,), "direct"),
        p + "nextn.hnorm.weight": ((width,), "direct"),
        p + "nextn.hc_head_norm.weight": ((width,), "direct"),
        p + "nextn.hc_head_down.weight": ((lowrank, width), MATRIX),
        p + "nextn.hc_head_up.weight": ((width, lowrank), MATRIX),
    }


def _stored(info, kind: str) -> bool:
    if kind == "words":
        return info.type_id == TYPE_I32
    if kind == MATRIX:
        return info.type_id in GGUF_FORMATS_BY_TYPE or info.type_id in DIRECT
    return info.type_id in DIRECT


def _has_separate_q_gate(gguf: GGUFFile, layer_types: list[str],
                         source_layers: tuple[int, ...]) -> bool:
    for source_layer, kind in zip(source_layers, layer_types):
        if kind == "full_attention":
            return f"blk.{source_layer}.attn_q_gate.weight" in gguf.tensors
    return False


def nextn_block(gguf: GGUFFile) -> int | None:
    """The block of the MTP layer a model GGUF stores after its last layer, or None."""

    arch = gguf.kv.get("general.architecture")
    count = gguf.kv.get(f"{arch}.nextn_predict_layers", 0)
    if count in (None, 0):
        return None
    if count != 1:
        raise ValueError(f"{gguf.path}: {count} MTP blocks; the engine runs one")
    return gguf.kv[f"{arch}.block_count"] - 1


def validate(gguf: GGUFFile, config: dict, source_layers: tuple[int, ...] | None = None,
             routed: bool = True) -> None:
    """Refuse any GGUF that is not the Qwen4 / Qwen3.8-Flash-Next text model this config describes
    (without its routed expert banks when `routed` is false), with its MTP block when the GGUF
    counts one (`nextn_predict_layers`)."""

    g = _geometry(config)
    arch = gguf.kv.get("general.architecture")
    valid_arches = ("qwen4exp", "qwen4") if g["dense"] else ("qwen4exp",)
    if arch not in valid_arches:
        raise ValueError(f"{gguf.path}: general.architecture = {arch!r}, expected one of {valid_arches!r}")
    pfx = arch + "."
    block_count = gguf.kv.get(pfx + "block_count")
    if type(block_count) is not int or block_count <= 0:
        raise ValueError(f"{gguf.path}: {pfx}block_count = {block_count!r}")
    mtp_block = nextn_block(gguf)
    layers = block_count if mtp_block is None else mtp_block
    indices = tuple(range(layers)) if source_layers is None else source_layers
    if (not indices or any(not 0 <= i < layers for i in indices)
            or indices != tuple(range(indices[0], indices[-1] + 1))
            or config["num_hidden_layers"] != len(indices)):
        raise ValueError(
            f"{gguf.path}: layer slice {indices!r} does not fit {layers} GGUF layers"
        )
    header = {
        pfx + "embedding_length": g["hidden"],
        pfx + "attention.head_count": g["q_heads"],
        pfx + "attention.head_count_kv": g["kv_heads"],
        pfx + "attention.key_length": g["head_dim"],
        pfx + "attention.value_length": g["head_dim"],
        pfx + "ssm.conv_kernel": g["gdn_conv"],
        pfx + "ssm.state_size": g["gdn_head_dim"],
        pfx + "ssm.group_count": g["gdn_k_heads"],
        pfx + "ssm.time_step_rank": g["gdn_v_heads"],
        pfx + "ssm.inner_size": g["gdn_v_dim"],
        pfx + "hyper_connection.count": g["streams"],
        pfx + "hyper_connection.low_rank": g["lowrank"],
        pfx + "attention.indexer.head_count": g["idx_heads"],
        pfx + "attention.indexer.key_length": g["idx_dim"],
        pfx + "attention.indexer.top_k": g["idx_budget"],
    }
    if g["dense"]:
        header[pfx + "feed_forward_length"] = g["intermediate"]
        exp_count = gguf.kv.get(pfx + "expert_count")
        if exp_count not in (None, 0):
            raise ValueError(f"{gguf.path}: dense Qwen4 expects no experts, got {exp_count!r}")
    else:
        header |= {
            pfx + "expert_count": g["experts"],
            pfx + "expert_used_count": g["top_k"],
            pfx + "expert_feed_forward_length": g["expert_width"],
            pfx + "expert_shared_feed_forward_length": g["shared_width"],
        }
    for key, expected_val in header.items():
        if gguf.kv.get(key) != expected_val:
            raise ValueError(f"{gguf.path}: {key} = {gguf.kv.get(key)!r}, expected {expected_val!r}")
    out_gate = gguf.kv.get(pfx + "ssm.output_gate")
    if out_gate is not None:
        expected_gate = "silu" if g["gdn_gate_silu"] else "sigmoid"
        if out_gate != expected_gate:
            raise ValueError(
                f"{gguf.path}: {pfx}ssm.output_gate = {out_gate!r}, expected {expected_gate!r}"
            )
    gguf_ple = list(gguf.kv.get(pfx + "ple.layers") or ())
    if gguf_ple:
        for key, expected_val in {
            pfx + "ple.ngram_size": g["ngram_size"],
            pfx + "ple.heads_per_ngram": g["heads_per_ngram"],
            pfx + "ple.conv_kernel": g["ple_conv"],
            pfx + "embedding_length_per_layer_input": g["ngram_width"],
        }.items():
            if gguf.kv.get(key) != expected_val:
                raise ValueError(f"{gguf.path}: {key} = {gguf.kv.get(key)!r}, expected {expected_val!r}")
        if gguf.kv.get(pfx + "ple.eos_token_id") != config["eos_token_id"]:
            raise ValueError(f"{gguf.path}: the PLE EOS differs from the model's")
        expected_ple = [i for i, source in enumerate(indices) if source in gguf_ple]
        if list(g["ple_layers"]) != expected_ple:
            raise ValueError(f"{gguf.path}: PLE layers {list(g['ple_layers'])} != {expected_ple}")
    elif g["ple_layers"]:
        raise ValueError(f"{gguf.path}: config declares PLE layers {list(g['ple_layers'])}, GGUF has none")
    interval = gguf.kv.get(pfx + "full_attention_interval", 4)
    for layer, kind in zip(indices, config["layer_types"], strict=True):
        if (kind == "full_attention") != (layer % interval == interval - 1):
            raise ValueError(f"{gguf.path}: full_attention_interval={interval} disagrees with layer_types")
    full_config = dict(config)
    full_config["num_hidden_layers"] = layers
    full_config["layer_types"] = [
        "full_attention" if i % interval == interval - 1 else "linear_attention"
        for i in range(layers)
    ]
    full_config["ple_layers"] = gguf_ple
    sep_q = _has_separate_q_gate(gguf, config["layer_types"], indices)
    fused = fused_layout(gguf)
    expected = expected_tensors(tuple(gguf_ple), g["experts"], routed,
                                config=full_config, separate_q_gate=sep_q, fused=fused)
    if mtp_block is not None:
        if g["dense"]:
            raise ValueError(f"{gguf.path}: an MTP block in the model GGUF of dense Qwen4")
        expected |= expected_mtp_tensors(g["experts"], config=full_config, fused=fused,
                                         block=mtp_block)
    if routed:
        expected = expected_layout(gguf, expected, layers)
    model = {name for name in gguf.tensors if name != NGRAM_TENSOR}
    if model != set(expected):
        missing = sorted(set(expected) - model)[:5]
        extra = sorted(model - set(expected))[:5]
        raise ValueError(f"{gguf.path}: tensor set mismatch (missing {missing}, extra {extra})")
    for name, (shape, kind) in expected.items():
        info = gguf.tensors[name]
        # A vector may be stored as a one-row matrix (Strata's skeleton keeps ffn_gate_inp_shexp so).
        vector = kind == "direct" and len(shape) == 1 and info.shape == (1, *shape)
        if (info.shape != shape and not vector) or not _stored(info, kind):
            raise ValueError(f"{gguf.path}: {name} is {info.type_name} {info.shape}")
    rotations = read_rotations(gguf)
    if _rotation_config(rotations) != {key: config[key] for key in ROTATION_FIELDS if key in config
                                       and config[key] is not False}:
        raise ValueError(f"{gguf.path}: the GGUF's rotated experts and the model's config disagree "
                         "(with_gguf_expert_count)")
    check_rotations(gguf, rotations, layers)
    if gguf.truncated():
        raise ValueError(f"{gguf.path}: the data section is truncated")


def validate_mtp(gguf: GGUFFile, experts: int, config: dict | None = None) -> None:
    """Refuse any GGUF that does not hold an MTP block of `experts` experts after the model's
    layers. Without `config`, a Flash-Next MTP GGUF: block 48 alone, sharing the target's
    embedding and head. With a Qwen4 MoE `config`, the block of that geometry, in the model's own
    GGUF or in one of its own; the engine drafts with the model's embedding and head, so an MTP
    GGUF's copies of them are not read."""

    if config is None:
        header = MTP_HEADER
    else:
        g = _geometry(config)
        header = {
            "general.architecture": "qwen4exp",
            "qwen4exp.nextn_predict_layers": 1,
            "qwen4exp.embedding_length": g["hidden"],
            "qwen4exp.attention.head_count": g["q_heads"],
            "qwen4exp.attention.head_count_kv": g["kv_heads"],
            "qwen4exp.attention.key_length": g["head_dim"],
            "qwen4exp.attention.value_length": g["head_dim"],
            "qwen4exp.expert_used_count": g["top_k"],
            "qwen4exp.expert_feed_forward_length": g["expert_width"],
            "qwen4exp.expert_shared_feed_forward_length": g["shared_width"],
            "qwen4exp.hyper_connection.count": g["streams"],
            "qwen4exp.hyper_connection.low_rank": g["lowrank"],
            "qwen4exp.attention.indexer.head_count": g["idx_heads"],
            "qwen4exp.attention.indexer.key_length": g["idx_dim"],
            "qwen4exp.attention.indexer.top_k": g["idx_budget"],
        }
    for key, expected in header.items():
        if gguf.kv.get(key) != expected:
            raise ValueError(f"{gguf.path}: {key} = {gguf.kv.get(key)!r}, expected {expected!r}")
    if gguf.kv.get("qwen4exp.expert_count") != experts:
        raise ValueError(
            f"{gguf.path}: {gguf.kv.get('qwen4exp.expert_count')} experts in the MTP block, the "
            f"mtp component {experts}"
        )
    block = nextn_block(gguf)
    for name in gguf.tensors:
        if name.startswith(f"blk.{block}."):
            refuse_rotated(gguf.kv, name)
    fused = fused_layout(gguf)
    expected = expected_mtp_tensors(experts, config=config, fused=fused, block=block)
    if config is None:
        stored = set(gguf.tensors)
    else:
        # The block's tensors exactly; nothing of a later block.
        stored = {name for name in gguf.tensors if name.startswith(f"blk.{block}.")}
        later = sorted(name for name in gguf.tensors if name.startswith("blk.")
                       and int(name.split(".")[1]) > block)
        if later:
            raise ValueError(f"{gguf.path}: tensors after the MTP block ({later[:3]})")
    if stored != set(expected):
        missing = sorted(set(expected) - stored)[:5]
        extra = sorted(stored - set(expected))[:5]
        raise ValueError(f"{gguf.path}: tensor set mismatch (missing {missing}, extra {extra})")
    for name, (shape, kind) in expected.items():
        info = gguf.tensors[name]
        # A vector may be stored as a one-row matrix, as in the text layers (Unsloth's UD-Q8_K_XL
        # stores the MTP block's ffn_gate_inp_shexp so).
        vector = kind == "direct" and len(shape) == 1 and info.shape == (1, *shape)
        if (info.shape != shape and not vector) or not _stored(info, kind):
            raise ValueError(f"{gguf.path}: {name} is {info.type_name} {info.shape}")
    if gguf.truncated():
        raise ValueError(f"{gguf.path}: the data section is truncated")


# The config's description of the routed experts' rotation: Agention's trellis experts (Gyro releases)
# read each 128 values rotated beside a plain shared expert, TernaryNet's each 512 with it.
ROTATION_FIELDS = ("expert_rotation", "expert_rotation_block", "shared_expert_rotation")


def _rotation_config(rotations: Rotations) -> dict:
    experts = expert_rotation(rotations)
    if experts is None:
        return {}
    out = {"expert_rotation": True}
    if experts.block != 128:
        out["expert_rotation_block"] = experts.block
    if experts.shared:
        out["shared_expert_rotation"] = True
    return out


def rotation_signs(gguf: GGUFFile, layers: int, hidden: int, width: int) -> dict[str, np.ndarray]:
    """The +-1 signs of the routed experts' inputs and middles, of every bank of the GGUF's `layers`
    text layers."""

    rotations = read_rotations(gguf)
    experts = expert_rotation(rotations)
    if experts is None:
        raise ValueError(f"{gguf.path}: no routed expert is rotated")
    check_rotations(gguf, rotations, layers)
    if any(size not in rotations.signs or size % experts.block for size in (hidden, width)):
        raise ValueError(f"{gguf.path}: the rotation needs {hidden} and {width} signs of +-1")
    return {"input_signs": rotations.signs[hidden], "middle_signs": rotations.signs[width]}


def _words(gguf: GGUFFile, tensor: str) -> np.ndarray:
    """A direct tensor's values as float32, row-major."""

    return gguf.read_direct(tensor)


def _direct(values: np.ndarray, dtype: torch.dtype, label: str) -> LogicalSource:
    return array_source(torch.from_numpy(np.array(values, copy=True)).to(dtype), label)


def _norm(gguf: GGUFFile, tensor: str, zero_centred: bool) -> LogicalSource:
    """llama.cpp stores a zero-centred gamma as `1 + w` (exact in FP32 for every BF16 w)."""

    values = _words(gguf, tensor)
    return _direct(values - 1.0 if zero_centred else values, torch.bfloat16, tensor)


def matrix_source(
    gguf: GGUFFile, tensor: str, shape: tuple[int, int], select: RowMap,
    columns: np.ndarray | None = None, rotations: Rotations | None = None,
) -> tuple[LogicalSource, bool]:
    """Rows of a stored matrix: encoded ggml rows (True) or BF16 values (False). ``columns`` is the
    stored input order of a matrix over permuted columns (block_source). A matrix of `rotations`
    keeps its stored basis, whose signs the recipe stores."""

    turned = rotations is not None and tensor in rotations.blocks
    source = block_source(gguf, tensor, shape, select, columns, rotated=turned)
    if turned and source.read_encoded is None:
        raise ValueError(f"{tensor}: a matrix over a rotated input runs from ggml blocks, not from "
                         "floating-point words")
    return source, source.read_encoded is not None


def bf16_matrix_source(
    gguf: GGUFFile, tensor: str, shape: tuple[int, int]
) -> tuple[LogicalSource, bool]:
    """A matrix as BF16 values: kept when stored BF16, decoded from its blocks otherwise."""

    return block_source(gguf, tensor, shape, rows()), False


def hc_matrix_source(gguf: GGUFFile, tensor: str, shape: tuple[int, int], first: int = 0,
                     rotations: Rotations | None = None) -> LogicalSource:
    """A hyper-connection matrix (the stored rows from `first`) as ggml Q8_0 rows, which its kernels
    read: Q8_0, Q5_0 and Q4_0 blocks with their values, otherwise its values (BF16 words exactly,
    other blocks decoded, a matrix of `rotations` in the plain basis) quantized by ggml's
    quantize_row_q8_0_ref."""

    info = gguf.info(tensor)
    turned = rotations is not None and tensor in rotations.blocks
    stored = block_source(gguf, tensor, shape, rows(first), rotated=turned)
    if info.type_id == GGML_Q8_0 and not turned:
        return stored
    columns = shape[1]
    empty = torch.empty(0, dtype=torch.float16)
    exact = not turned and stored.read_encoded is not None and block_format(gguf, tensor) in (
        "gguf_q4_0", "gguf_q5_0")

    def encoded(first: int, last: int) -> EncodedRows:
        if exact:
            rows = stored.read_encoded(first, last)
            blocks = widened_q8_0(rows.format, rows.codes.numpy())
        else:
            values = stored.values(first * columns, last * columns).float().numpy()
            values = values.reshape(last - first, columns)
            blocks = quantize_q8_0(unrotated(rotations, tensor, values) if turned else values)
        return EncodedRows("gguf_q8_0", torch.from_numpy(blocks), empty)

    def values(first: int, last: int) -> torch.Tensor:
        return torch.from_numpy(dequantize_q8_0(encoded(first, last).codes.numpy()))

    return LogicalSource(
        shape, f"{tensor}[{info.type_name} as Q8_0]{list(shape)}", _flat(values, columns), encoded
    )


def column_source(
    gguf: GGUFFile, tensor: str, begin: int, end: int
) -> tuple[LogicalSource, bool]:
    """Columns [begin, end) of every row of a stored matrix: encoded ggml rows (True) cut between
    blocks, or BF16 values (False)."""

    info = gguf.info(tensor)
    shape = (prod(info.shape[:-1]), end - begin)
    label = f"{tensor}[{info.type_name}][:, {begin}:{end}]"
    if info.type_id not in GGUF_FORMATS_BY_TYPE:
        if info.type_id == TYPE_BF16:
            words = gguf.read_bf16_words(tensor).reshape(shape[0], -1)[:, begin:end]
            values = torch.from_numpy(np.ascontiguousarray(words).view(np.int16)).view(
                torch.bfloat16
            )
        else:
            values = torch.from_numpy(
                np.ascontiguousarray(_words(gguf, tensor).reshape(shape[0], -1)[:, begin:end])
            ).to(torch.bfloat16)
        return array_source(values, label), False
    stored = GGUF_FORMATS_BY_TYPE[info.type_id]
    if begin % stored.block_elements or end % stored.block_elements:
        raise ValueError(f"{label}: the columns do not fall between {stored.name} blocks")
    low = begin // stored.block_elements * stored.block_bytes
    high = end // stored.block_elements * stored.block_bytes
    empty = torch.empty(0, dtype=torch.float16)

    def encoded(first: int, last: int) -> EncodedRows:
        blocks = gguf.read_blocks(tensor, first, last)
        return EncodedRows(
            stored.name, torch.from_numpy(np.array(blocks[:, low:high], copy=True)), empty
        )

    def values(first: int, last: int) -> torch.Tensor:
        return _dequantize(gguf, tensor, first, last)[:, begin:end]

    return LogicalSource(shape, label, _flat(values, shape[1]), encoded), True


def _hc_sources(out: dict, gguf: GGUFFile, prefix: str, stored: str, inject: bool, geom: dict,
                norm, rotations: Rotations | None = None) -> None:
    """A mixer's norm and Q8_0 matrices: `stored` + norm, up and down (and inject), or the
    concatenated down_inject."""

    width, lowrank, streams = geom["width"], geom["lowrank"], geom["streams"]
    out[prefix + "norm"] = norm(gguf, stored + "norm.weight", True), False
    out[prefix + "up"] = (
        hc_matrix_source(gguf, stored + "up.weight", (width, lowrank), rotations=rotations), True
    )
    if inject and stored + "down_inject.weight" in gguf.tensors:
        both = stored + "down_inject.weight"
        out[prefix + "down"] = hc_matrix_source(gguf, both, (lowrank, width)), True
        out[prefix + "inject"] = hc_matrix_source(gguf, both, (streams, width), lowrank), True
        return
    out[prefix + "down"] = hc_matrix_source(gguf, stored + "down.weight", (lowrank, width)), True
    if inject:
        out[prefix + "inject"] = (
            hc_matrix_source(gguf, stored + "inject.weight", (streams, width)), True
        )


def mtp_sources(gguf: GGUFFile, experts: int, *, norm_source=None,
                config: dict | None = None) -> dict[str, tuple[LogicalSource, bool]]:
    """Every parameter of the `mtp` component from the GGUF that holds the MTP block (validate_mtp);
    True marks encoded block rows. Every norm drops its stored `1 + w`; the hyper-connection
    matrices are Q8_0 rows. `config` gives a Qwen4 MoE geometry instead of Flash-Next's."""

    out: dict[str, tuple[LogicalSource, bool]] = {}
    geom = _geometry(config)
    hidden, head_dim = geom["hidden"], geom["head_dim"]
    query_rows, kv_rows = geom["query_rows"], geom["kv_rows"]
    idx_heads, idx_dim = geom["idx_heads"], geom["idx_dim"]
    block = nextn_block(gguf)
    g = f"blk.{MTP_BLOCK if block is None else block}."
    n = g + "nextn."
    norm = norm_source or _norm

    def matrix(name: str, tensor: str, shape: tuple[int, int], select: RowMap = rows()):
        out[name] = matrix_source(gguf, tensor, shape, select)

    def direct(name: str, source: LogicalSource):
        out[name] = (source, False)

    def hc(prefix: str, stored: str, inject: bool):
        _hc_sources(out, gguf, prefix, stored, inject, geom, norm)

    direct("mtp/embedding_norm", norm(gguf, n + "enorm.weight", True))
    direct("mtp/hidden_norm", norm(gguf, n + "hnorm.weight", True))
    out["mtp/fc_embedding"] = column_source(gguf, n + "eh_proj.weight", 0, hidden)
    out["mtp/fc_hidden"] = column_source(gguf, n + "eh_proj.weight", hidden, 2 * hidden)
    hc("mtp/final_mixer/", n + "hc_head_", inject=False)
    p = "mtp/layer/"
    hc(p + "attn_hc/", g + "hc_attn_", inject=True)
    hc(p + "mlp_hc/", g + "hc_ffn_", inject=True)
    a = p + "attention/"
    matrix(a + "query", g + "attn_q.weight", (query_rows, hidden),
           attention_rows(False, head_dim))
    matrix(a + "gate", g + "attn_q.weight", (query_rows, hidden), attention_rows(True, head_dim))
    matrix(a + "key", g + "attn_k.weight", (kv_rows, hidden))
    matrix(a + "value", g + "attn_v.weight", (kv_rows, hidden))
    matrix(a + "output", g + "attn_output.weight", (hidden, query_rows))
    direct(a + "query_norm", norm(gguf, g + "attn_q_norm.weight", True))
    direct(a + "key_norm", norm(gguf, g + "attn_k_norm.weight", True))
    i = p + "indexer/"
    matrix(i + "query", g + "indexer.q_proj.weight", (idx_heads * idx_dim, hidden))
    matrix(i + "key", g + "indexer.k_proj.weight", (idx_dim, hidden))
    direct(i + "query_norm", norm(gguf, g + "indexer.q_norm.weight", True))
    direct(i + "key_norm", norm(gguf, g + "indexer.k_norm.weight", True))
    _moe_sources(out, gguf, g, p + "moe/", experts, hidden=hidden,
                 expert_width=geom["expert_width"], shared_width=geom["shared_width"])
    return out


def _moe_sources(out: dict, gguf: GGUFFile, g: str, m: str, experts: int,
                 routed: bool = True, *, hidden: int = HIDDEN,
                 expert_width: int = EXPERT_WIDTH, shared_width: int = SHARED_WIDTH,
                 rotations: Rotations | None = None) -> None:
    out[m + "router"] = matrix_source(gguf, g + "ffn_gate_inp.weight", (experts, hidden), rows())
    out[m + "shared_score"] = (
        _direct(_words(gguf, g + "ffn_gate_inp_shexp.weight").reshape(1, hidden),
                torch.bfloat16, g + "ffn_gate_inp_shexp.weight"),
        False,
    )
    for role, shape in ((("gate", (expert_width, hidden)), ("up", (expert_width, hidden)),
                         ("down", (hidden, expert_width))) if routed else ()):
        stacks = tiers(gguf, g, role, shape[0])
        for expert in range(experts):
            tensor, place = expert_place(g, role, stacks, expert)
            out[m + f"experts/{expert}/{role}"] = matrix_source(
                gguf, tensor, shape, rows(place * shape[0]), rotations=rotations)
    for role, shape in (("gate", (shared_width, hidden)), ("up", (shared_width, hidden)),
                        ("down", (hidden, shared_width))):
        out[m + f"shared/{role}"] = matrix_source(gguf, g + f"ffn_{role}_shexp.weight", shape,
                                                  rows(), rotations=rotations)


def text_sources(gguf: GGUFFile, config: dict, source_layers: tuple[int, ...] | None = None,
                 routed: bool = True, *, norm_source=None, direct_dtype=torch.bfloat16,
                 rotated_inputs: dict[str, tuple[int, int]] | None = None,
                 ) -> dict[str, tuple[LogicalSource, bool]]:
    """Every text parameter's GGUF source; True marks encoded block rows. A skeleton GGUF supplies
    every parameter but the routed experts (`routed` false). `rotated_inputs` receives the input width
    and the rotation's block of every mixer matrix stored in a rotated basis."""

    geom = _geometry(config)
    hidden, width, lowrank, streams = geom["hidden"], geom["width"], geom["lowrank"], geom["streams"]
    vocab = geom["vocab"]
    query_rows, kv_rows, head_dim = geom["query_rows"], geom["kv_rows"], geom["head_dim"]
    idx_heads, idx_dim = geom["idx_heads"], geom["idx_dim"]
    gdn_k_heads, gdn_v_heads = geom["gdn_k_heads"], geom["gdn_v_heads"]
    gdn_k_dim, gdn_v_dim, gdn_head_dim = geom["gdn_k_dim"], geom["gdn_v_dim"], geom["gdn_head_dim"]
    out: dict[str, tuple[LogicalSource, bool]] = {}

    norm = norm_source or _norm
    rotations = read_rotations(gguf) if rotated(gguf) else None

    def matrix(name: str, tensor: str, shape: tuple[int, int], select: RowMap = rows(),
               columns: np.ndarray | None = None):
        out[name] = matrix_source(gguf, tensor, shape, select, columns, rotations)
        if rotations is not None and tensor in rotations.blocks:
            if rotated_inputs is None:
                raise ValueError(f"{tensor}: this recipe takes no matrices in a rotated basis")
            rotated_inputs[name] = shape[1], rotations.blocks[tensor]

    def direct(name: str, source: LogicalSource):
        out[name] = (source, False)

    def hc(prefix: str, stored: str, inject: bool):
        _hc_sources(out, gguf, prefix, stored, inject, geom, norm, rotations)

    fused = fused_layout(gguf)
    matrix("text/token_embedding", "token_embd.weight", (vocab, hidden))
    if "output_hi.weight" in gguf.tensors:
        out["text/output_head"] = split_head(gguf, (vocab, hidden)), True
    else:
        matrix("text/output_head", "output.weight", (vocab, hidden))
    hc("text/final_mixer/", "output_hc_", inject=False)
    indices = tuple(range(config["num_hidden_layers"])) if source_layers is None else tuple(source_layers)
    sep_q = _has_separate_q_gate(gguf, config["layer_types"], indices)
    for layer, source_layer in enumerate(indices):
        g, p = f"blk.{source_layer}.", f"text/layers/{layer}/"
        hc(p + "attn_hc/", g + "hc_attn_", inject=True)
        hc(p + "mlp_hc/", g + "hc_ffn_", inject=True)
        if config["layer_types"][layer] == "full_attention":
            a = p + "attention/"
            if sep_q:
                matrix(a + "query", g + "attn_q.weight", (query_rows, hidden))
                matrix(a + "gate", g + "attn_q_gate.weight", (query_rows, hidden))
            else:
                matrix(a + "query", g + "attn_q.weight", (query_rows, hidden),
                       attention_rows(False, head_dim))
                matrix(a + "gate", g + "attn_q.weight", (query_rows, hidden),
                       attention_rows(True, head_dim))
            matrix(a + "key", g + "attn_k.weight", (kv_rows, hidden))
            matrix(a + "value", g + "attn_v.weight", (kv_rows, hidden))
            matrix(a + "output", g + "attn_output.weight", (hidden, query_rows))
            direct(a + "query_norm", norm(gguf, g + "attn_q_norm.weight", True))
            direct(a + "key_norm", norm(gguf, g + "attn_k_norm.weight", True))
            i = p + "indexer/"
            matrix(i + "query", g + "indexer.q_proj.weight", (idx_heads * idx_dim, hidden))
            matrix(i + "key", g + "indexer.k_proj.weight", (idx_dim, hidden))
            direct(i + "query_norm", norm(gguf, g + "indexer.q_norm.weight", True))
            direct(i + "key_norm", norm(gguf, g + "indexer.k_norm.weight", True))
        else:
            n = p + "gdn/"
            # [attn_qkv; attn_gate] and [ssm_beta; ssm_alpha] when llama.cpp concatenated them.
            qkv = g + ("attn_qkv_gate.weight" if QKV_GATE in fused else "attn_qkv.weight")
            gate, gate_row = ((qkv, 2 * gdn_k_dim + gdn_v_dim) if QKV_GATE in fused
                              else (g + "attn_gate.weight", 0))
            matrix(n + "query", qkv, (gdn_k_dim, hidden))
            matrix(n + "key", qkv, (gdn_k_dim, hidden), rows(gdn_k_dim))
            matrix(n + "value", qkv, (gdn_v_dim, hidden),
                   untiled_rows(2 * gdn_k_dim, gdn_k_heads, gdn_v_heads, gdn_head_dim))
            matrix(n + "z", gate, (gdn_v_dim, hidden),
                   untiled_rows(gate_row, gdn_k_heads, gdn_v_heads, gdn_head_dim))
            # Tiled input columns: an import keeps them and its Use gathers the grouped activation.
            matrix(n + "output", g + "ssm_out.weight", (hidden, gdn_v_dim), rows(),
                   tiled_input_columns(gdn_k_heads, gdn_v_heads, gdn_head_dim))
            if BETA_ALPHA in fused:
                stored = (("a_projection", "ssm_beta_alpha.weight", gdn_v_heads),
                          ("b_projection", "ssm_beta_alpha.weight", 0))
            else:
                stored = (("a_projection", "ssm_alpha.weight", 0),
                          ("b_projection", "ssm_beta.weight", 0))
            for role, tensor, base in stored:
                matrix(n + role, g + tensor, (gdn_v_heads, hidden),
                       untiled_heads(gdn_k_heads, gdn_v_heads, base))
            ssm_a = untile(_words(gguf, g + "ssm_a"), 1, gdn_k_heads, gdn_v_heads).astype(np.float64)
            if not np.all(ssm_a < 0):
                raise ValueError(f"{g}ssm_a must be strictly negative (-exp(A_log))")
            if config.get("gdn_a_is_log", True):
                direct(n + "a_log", _direct(np.log(-ssm_a).astype(np.float32), torch.float32,
                                            g + "ssm_a"))
            else:
                direct(n + "decay", _direct(ssm_a.astype(np.float32), torch.float32, g + "ssm_a"))
            direct(n + "dt_bias", _direct(untile(_words(gguf, g + "ssm_dt.bias"), 1,
                                                 gdn_k_heads, gdn_v_heads),
                                          torch.float32, g + "ssm_dt.bias"))
            taps = _words(gguf, g + "ssm_conv1d.weight")
            channels = np.concatenate([taps[: 2 * gdn_k_dim],
                                       untile(taps[2 * gdn_k_dim:], gdn_head_dim,
                                              gdn_k_heads, gdn_v_heads)])
            direct(n + "convolution", _direct(channels.T, direct_dtype, g + "ssm_conv1d.weight"))
            direct(n + "norm", norm(gguf, g + "ssm_norm.weight", False))
        if geom["dense"]:
            m = p + "mlp/"
            inter = geom["intermediate"]
            matrix(m + "gate", g + "ffn_gate.weight", (inter, hidden))
            matrix(m + "up", g + "ffn_up.weight", (inter, hidden))
            matrix(m + "down", g + "ffn_down.weight", (hidden, inter))
        else:
            _moe_sources(out, gguf, g, p + "moe/", geom["experts"], routed,
                         hidden=hidden, expert_width=geom["expert_width"],
                         shared_width=geom["shared_width"], rotations=rotations)
        if layer in config["ple_layers"]:
            q = p + "ple/"
            matrix(q + "key", g + "ple_key.weight", (width, hidden))
            matrix(q + "value", g + "ple_value.weight", (hidden, hidden))
            for role in ("norm_key", "norm_query", "norm_conv"):
                direct(q + role, norm(gguf, g + f"ple_{role}.weight", True))
            # Each channel's taps stay contiguous, oldest first (the HF conv squeezed).
            direct(q + "convolution", _direct(_words(gguf, g + "ple_conv1d.weight"),
                                              direct_dtype, g + "ple_conv1d.weight"))
    return out


def _assign(recipe, name: str, source: LogicalSource, encoded: bool, model) -> str:
    if encoded:
        format = source.read_encoded(0, 1).format
        # The hyper-connection kernels keep their activations FP32: the default A16Only Use.
        mixer = name.rsplit("/", 2)[-2] in ("attn_hc", "mlp_hc", "final_mixer")
        recipe.assign(name, format=format, method=import_encoded, source=source,
                      activation_policy=None if mixer else "AllowA8")
        return format
    format = model.parameters[name].direct_format
    recipe.assign(name, format=format, method=cast_direct, source=source)
    return format


def _group_same_format(recipe, names: list[str], formats: dict[str, str]) -> None:
    if len({formats[name] for name in names}) == 1:
        recipe.group(names)


def _group_attention(recipe, p: str, formats: dict[str, str]) -> None:
    a = p + "attention/"
    _group_same_format(recipe, [a + "query", a + "gate"], formats)
    _group_same_format(recipe, [a + "key", a + "value"], formats)
    _group_same_format(recipe, [p + "indexer/query", p + "indexer/key"], formats)


def _group_moe(recipe, m: str, experts: int, formats: dict[str, str]) -> None:
    gates = [m + f"experts/{e}/gate" for e in range(experts)]
    ups = [m + f"experts/{e}/up" for e in range(experts)]
    downs = [m + f"experts/{e}/down" for e in range(experts)]

    def bank(names: list[str]) -> None:
        # One bank for each format: TernaryNet's layers keep some experts in a second one.
        for format in dict.fromkeys(formats[name] for name in names):
            recipe.group([name for name in names if formats[name] == format])

    if all(formats[gate] == formats[up] for gate, up in zip(gates, ups)):
        # Each expert's gate rows then its up rows, expert-major: one [gate; up] parent per
        # expert, one bank per layer.
        bank([name for pair in zip(gates, ups) for name in pair])
    else:
        bank(gates)
        bank(ups)
    bank(downs)
    recipe.group([m + "router", m + "shared_score"])
    _group_same_format(recipe, [m + "shared/gate", m + "shared/up"], formats)


def configure_ngram_gguf(model, recipe, table):
    """Bind the table's rows as the GGUF stores them, ggml blocks or BF16, and hash their bytes."""
    if not isinstance(table, GGUFFile):
        raise ValueError("--source ngram must name the release's n-gram table shard (.gguf)")
    descriptor = model.components["ngram"]["config"]
    source = table_source(table, NGRAM_TENSOR,
                          (descriptor["rows"], descriptor.get("row_width", NGRAM_WIDTH)))
    descriptor["format"] = ("bf16" if source.read_encoded is None
                            else source.read_encoded(0, 1).format)
    size = table.info(NGRAM_TENSOR).nbytes
    print(f"hashing the n-gram table ({size / 1e9:.1f} GB)", flush=True)
    descriptor["table_sha256"] = table_digest(table, NGRAM_TENSOR)
    if "ngram/table" in model.parameters:
        assign_matrix(recipe, "ngram/table", source, None)


def qwen3_8_flash_next_gguf(model, recipe, sources, *, preserve=False, compat_bf16=False):
    """A Qwen4 / Qwen3.8-Flash-Next GGUF release (GSQ-RCO's two shards or a llama.cpp split) in its
    own block formats: the first shard as `--source gguf=SHARD1.gguf` (for the text component) and
    the n-gram table shard (when the model has PLE), as `--source ngram=SHARD.gguf`. The Vision
    tower comes from the release's BF16 `mmproj` GGUF (`--source vision=mmproj.gguf`) and stays
    BF16; the MTP block from an MTP GGUF (`--source mtp=mtp-*.gguf`) or, without one, from the
    model's GGUF when it stores the block (nextn_block); its matrices keep their blocks. Every
    hyper-connection matrix is stored as ggml Q8_0 rows (hc_matrix_source)."""

    from .qwen4_exp_ngram import configure_ngram

    if "text" not in model.components:
        configure_ngram(model, recipe, sources["ngram"])
        return
    config = model.config
    if config.get("architectures") not in (["Qwen4ExpForCausalLM"], ["Qwen4ForCausalLM"]):
        raise ValueError("the qwen4exp GGUF recipe requires a Qwen4 or Qwen3.8-Flash-Next model")
    gguf = sources["gguf"]
    if not isinstance(gguf, GGUFFile):
        raise ValueError("--source gguf must name the model's first .gguf shard")
    validate(gguf, config, model.source_layers)
    if "ngram" in model.components:
        check_hash_constants(gguf, model.components["ngram"]["config"])
    dense = config.get("architectures") == ["Qwen4ForCausalLM"] or not config.get("num_experts")
    from . import qwen4_exp_preserve as kept
    formats: dict[str, str] = {}
    rotated_inputs: dict[str, tuple[int, int]] = {}
    found = (kept.text_sources(gguf, model, compat_bf16=compat_bf16) if preserve
             else text_sources(gguf, config, model.source_layers, rotated_inputs=rotated_inputs))
    for name, (text_source, encoded) in found.items():
        formats[name] = _assign(recipe, name, text_source, encoded, model)
    signs = read_rotations(gguf).signs
    auxiliaries = {(width, block): sign_auxiliary(torch.from_numpy(signs[width]), block)
                   for width, block in set(rotated_inputs.values())}
    for name, rotation in rotated_inputs.items():
        for input_name in model.parameters[name].inputs:
            recipe.use(name, input_name, auxiliaries={"hadamard_signs": auxiliaries[rotation]})
    if config.get("expert_rotation", False):
        signs = rotation_signs(gguf, gguf.kv["qwen4exp.block_count"] - (nextn_block(gguf) is not None),
                               config["hidden_size"], config["moe_intermediate_size"])
        for layer in range(config["num_hidden_layers"]):
            for role, values in signs.items():
                name = f"text/layers/{layer}/moe/{role}"
                formats[name] = _assign(recipe, name, _direct(values, torch.float32, name), False, model)
    if "mtp" in model.components:
        from .official_recipes import flash_next_mtp_formats
        from .sources.safetensors import SafetensorsSource

        if "mtp" in sources or nextn_block(gguf) is None:
            mtp = sources["mtp"]
        else:
            mtp = gguf
        experts = model.components["mtp"]["config"].get("num_experts", 0)
        # Flash-Next's MTP GGUFs that share the target's embedding and head keep its geometry check;
        # a Qwen4 MoE block, or a GGUF with copies of them (Agention's), takes the config's.
        shared = isinstance(mtp, GGUFFile) and mtp.kv.get("qwen4exp.nextn_shared_target_tensors")
        geometry = (None if config["hidden_size"] == HIDDEN and mtp is not gguf
                    and (shared or not isinstance(mtp, GGUFFile)) else config)
        if isinstance(mtp, SafetensorsSource):
            if preserve:
                raise ValueError("the preservation recipe requires an MTP GGUF; "
                                 "omit MTP when attaching DFlash2")
            formats.update(flash_next_mtp_formats(model, recipe))
        elif isinstance(mtp, GGUFFile):
            validate_mtp(mtp, experts, geometry)
            if preserve and geometry is not None:
                raise ValueError("the preservation recipe reads Flash-Next's MTP GGUF only")
            found_mtp = (kept.mtp_sources(mtp, experts, model, compat_bf16=compat_bf16) if preserve
                         else mtp_sources(mtp, experts, config=geometry))
            for name, (mtp_source, encoded) in found_mtp.items():
                formats[name] = _assign(recipe, name, mtp_source, encoded, model)
        else:
            raise ValueError("--source mtp must name an MTP GGUF or HF safetensors subset")
    if "vision" in model.components:
        vision = _vision_source(model, sources)
        for name, parameter in model.parameters.items():
            if name.startswith("vision/"):
                direct = preserve and not parameter.inputs
                formats[name] = "fp32" if direct else parameter.direct_format
                operand = model.source(name, vision)
                recipe.assign(name, format=formats[name], method=cast_direct,
                              source=kept.vision_source(operand) if preserve and not direct else operand)
    if set(formats) != set(model.parameters) - {"ngram/table"}:
        missing = sorted(set(model.parameters) - set(formats) - {"ngram/table"})[:5]
        raise ValueError(f"the GGUF leaves logical parameters without a source: {missing}")
    # A malformed model, missing component or invalid source must fail before the large scan.
    if "ngram" in model.components:
        configure_ngram(model, recipe, sources["ngram"])
    for layer in range(config["num_hidden_layers"]):
        p = f"text/layers/{layer}/"
        if config["layer_types"][layer] == "full_attention":
            _group_attention(recipe, p, formats)
        else:
            n = p + "gdn/"
            qkv = [n + "query", n + "key", n + "value"]
            recipe.group(qkv + [n + "z"] if formats[n + "z"] == formats[n + "query"] else qkv)
            recipe.group([n + "a_projection", n + "b_projection"])
        if dense:
            _group_same_format(recipe, [p + "mlp/gate", p + "mlp/up"], formats)
        else:
            _group_moe(recipe, p + "moe/", config["num_experts"], formats)
        if layer in config["ple_layers"]:
            _group_same_format(recipe, [p + "ple/key", p + "ple/value"], formats)
    if "mtp" in model.components:
        _group_attention(recipe, "mtp/layer/", formats)
        if not dense:
            _group_moe(recipe, "mtp/layer/moe/", model.components["mtp"]["config"]["num_experts"],
                       formats)
        else:
            _group_same_format(recipe, ["mtp/layer/mlp/gate", "mtp/layer/mlp/up"], formats)


def qwen3_8_flash_next_gguf_preserve(model, recipe, sources, *, compat_bf16=False):
    """Keep quantized GGUF rows, stored FP32 norms, native decay and Basalt HC8 operands."""
    if "text" in model.components and not all((model.config.get("fp32_direct"),
            not model.config.get("norm_unit_offset", True), model.config.get("hc_prefill_inject"),
            not model.config.get("gdn_a_is_log", True))):
        raise ValueError("build the preservation model with qwen4_exp_preserve.model_config first")
    qwen3_8_flash_next_gguf(model, recipe, sources, preserve=True, compat_bf16=compat_bf16)


def qwen3_8_flash_next_gsq_q2(model, recipe, sources):
    """Preserve GSQ Q2_0 routed grids in native planes. Preserve shared Q2_0/Q8_0/BF16 operands;
    other shared block formats decode to BF16. Other projections, MTP and the table retain
    their GGUF recipe contracts."""
    if "text" in model.components:
        gguf = sources["gguf"]
        if not isinstance(gguf, GGUFFile):
            raise ValueError("--source gguf must name the model's first .gguf shard")
        # Check the trained grids before hashing a 28.8 GB companion or reading other weights.
        for layer in model.source_layers or range(LAYERS):
            for role in ("gate", "up", "down"):
                tensor = f"blk.{layer}.ffn_{role}_exps.weight"
                if gguf.info(tensor).type_id != 42:
                    raise ValueError(f"{tensor}: native GSQ Q2 requires stored Q2_0 experts")
    qwen3_8_flash_next_gguf(model, recipe, sources)
    if "text" not in model.components:
        return
    gguf = sources["gguf"]
    for layer, source_layer in enumerate(model.source_layers or range(LAYERS)):
        g, m = f"blk.{source_layer}.", f"text/layers/{layer}/moe/"
        for expert in range(model.config["num_experts"]):
            for role, shape in (("gate", (EXPERT_WIDTH, HIDDEN)),
                                ("up", (EXPERT_WIDTH, HIDDEN)),
                                ("down", (HIDDEN, EXPERT_WIDTH))):
                source = q2_native_source(gguf, g + f"ffn_{role}_exps.weight", shape,
                                          rows(expert * shape[0]))
                recipe.assign(m + f"experts/{expert}/{role}", format="q2_g64_fp16",
                              method=import_encoded, source=source, activation_policy="AllowA8")
        for role, shape in (("gate", (SHARED_WIDTH, HIDDEN)),
                            ("up", (SHARED_WIDTH, HIDDEN)),
                            ("down", (HIDDEN, SHARED_WIDTH))):
            tensor = g + f"ffn_{role}_shexp.weight"
            if gguf.info(tensor).type_id == TYPE_BF16:
                # The base recipe already supplies the exact BF16 rows and A16 permission.
                continue
            if gguf.info(tensor).type_id == 42:
                source = q2_native_source(gguf, tensor, shape, rows())
                recipe.assign(m + f"shared/{role}", format="q2_g64_fp16", method=import_encoded,
                              source=source, activation_policy="AllowA8")
                continue
            if gguf.info(tensor).type_id == 8:
                source = q8_native_source(gguf, tensor, shape, rows())
                recipe.assign(m + f"shared/{role}", format="q8_g32_fp16", method=import_encoded,
                              source=source, activation_policy="AllowA8")
            else:
                source, _ = bf16_matrix_source(gguf, tensor, shape)
                recipe.assign(m + f"shared/{role}", format="bf16", method=cast_direct,
                              source=source, activation_policy="A16Only")
                print(f"{tensor}: {gguf.info(tensor).type_name} shared rows decoded to BF16",
                      flush=True)


def with_mtp_expert_count(config: dict, path) -> dict:
    """The HF config with the MTP block's expert count read from the MTP GGUF at `path`: an
    expert-pruned model keeps fewer experts per layer than the MTP block it drafts with."""

    from copy import deepcopy

    with GGUFFile(path) as gguf:
        count = gguf.kv.get("qwen4exp.expert_count")
    if type(count) is not int or count <= 0:
        raise ValueError(f"{path}: the MTP GGUF names no expert count")
    out = deepcopy(config)
    text = out.get("text_config", out)
    if not isinstance(text.get("mtp"), dict):
        raise ValueError("text.mtp must describe the MTP block")
    text["mtp"]["num_experts"] = count
    return out


def with_gguf_expert_count(config: dict, path) -> dict:
    """The HF config with the expert count of the GGUF at `path`: an expert-pruned release (the
    Coder build keeps 256 of 512 per layer) is that model's config with fewer experts. A GGUF whose
    routed experts are rotated (rotation_signs) sets `expert_rotation` and its blocks."""

    from copy import deepcopy

    with GGUFFile(path) as gguf:
        count = gguf.kv.get("qwen4exp.expert_count")
        if rotated(gguf):
            config = deepcopy(config)
            config.get("text_config", config).update(_rotation_config(read_rotations(gguf)))
    text = config.get("text_config", config)
    if type(count) is not int or count == text.get("num_experts"):
        return config
    if not 10 <= count <= text.get("num_experts", 0):
        raise ValueError(f"{path}: {count} experts per layer cannot be a pruning of this model")
    out = deepcopy(config)
    out.get("text_config", out)["num_experts"] = count
    return out


def check_hash_constants(gguf: GGUFFile, descriptor: dict) -> None:
    """Refuse a GGUF whose n-gram hash constants (llama.cpp writes them since its Qwen4 support)
    differ from those the model's config derives (qwen4_exp.ngram_config)."""

    arch = gguf.kv.get("general.architecture")
    for key, field in (("ple.layer_multipliers", "multipliers"),
                       ("ple.head_vocab_sizes", "head_vocab"),
                       ("ple.head_offsets", "head_offset")):
        stored = gguf.kv.get(f"{arch}.{key}")
        if stored is not None and list(stored) != descriptor[field]:
            raise ValueError(f"{gguf.path}: {arch}.{key} differs from the n-gram hash the config "
                             "derives")


RECIPES = {
    "qwen3_8_flash_next_gguf": qwen3_8_flash_next_gguf,
    "qwen3_8_flash_next_gguf_preserve": qwen3_8_flash_next_gguf_preserve,
    "qwen3_8_flash_next_gsq_q2": qwen3_8_flash_next_gsq_q2,
    "qwen4_gguf": qwen3_8_flash_next_gguf,
}

__all__ = [
    "EXPECTED_HEADER",
    "MTP_HEADER",
    "NGRAM_TENSOR",
    "check_hash_constants",
    "fused_layout",
    "nextn_block",
    "RECIPES",
    "column_source",
    "expected_mtp_tensors",
    "expected_tensors",
    "mtp_sources",
    "validate_mtp",
    "with_gguf_expert_count",
    "with_mtp_expert_count",
    "qwen3_8_flash_next_gguf",
    "qwen3_8_flash_next_gguf_preserve",
    "qwen3_8_flash_next_gsq_q2",
    "table_digest",
    "text_sources",
    "validate",
]
