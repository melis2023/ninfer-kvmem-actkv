"""Tencent Hy4-Flash (HYV4FlashForCausalLM) from a llama.cpp GGUF, kept in its blocks.

Hy4-Flash is a 42-block MoE transformer whose residual stream is four parallel copies mixed by
independent hyper-connections (iHC: identity stream combination, learned pre/post sigmoid gates
and an output head reduction):
- Hybrid gated MLA with learnable sinks: one shared KV latent (512 + 64 RoPE) per block, 12 sparse
  blocks (32 heads, RoPE base 1e7) with a compressed k-pool indexer (kpool=4, top_k=2048, tail pool
  always kept) and 30 sliding-window blocks (64 heads, window 512, RoPE base 1e4); per-head sigmoid
  output gates and sandwich RMS norms (`post_attention_norm`, `post_ffw_norm`).
- One leading dense SwiGLU block (`intermediate_size = 13824`), then 41 latent MoE blocks:
  sigmoid + bias router (top 16 of 512, renormalized and scaled by 3.998), latent down/up
  projections (`3072 <-> 1536`), 512 routed SwiGLU experts at latent width 1536 with clamped SwiGLU
  (`swiglu_limit = 10.0`), beside one unclamped shared expert (`3072 <-> 1536`).
- Four Engram blocks (0-based layers 1, 11, 21, 31): 2- and 3-grams over the GGUF's compressed
  token map, 8 heads per n-gram (16 columns), 96-dim rows from the shared `per_layer_token_embd`
  table (`Q4_0`, `IQ4_NL` or `Q8_0`), RMS-normed per head, projected with bias to 4 keys and 1
  value, gated per stream by the signed square root of the normalized match plus an additive
  per-channel offset.

    python -m tools.convert --model HF_DIR --recipe hy4_flash_gguf \\
        --source gguf=Hy4-flash-dondon-Q2_K_M-00001-of-00002.gguf \\
        [--source engram=Hy4-flash-engram.gguf] \\
        --components text,engram --out hy4-flash.ninfer

`HF_DIR` holds the release's `config.json`, `tokenizer.json`, `tokenizer_config.json`,
`chat_template.jinja` and `generation_config.json` (no weights are read from it).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
import torch

from tools.artifact.formats import GGUF_FORMATS_BY_TYPE

from .gguf_blocks import block_source
from .methods import cast_direct, import_encoded
from .resources import _dump_json, _normalize_added_decoder, token_domain
from .sources.gguf import GGUFFile
from .sources.logical import EncodedRows, LogicalSource, array_source, select_rows
from .ternary import rows

ARCHITECTURES = ("HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM")
CANONICAL_ARCHITECTURE = "HYV4FlashForCausalLM"
TABLE_ARCHITECTURE = "HYV4FlashEngramTable"
RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
TABLE_TENSOR = "per_layer_token_embd.weight"
SUPPORTED_TABLE_TYPES = {
    "Q4_0": "gguf_q4_0",
    "IQ4_NL": "gguf_iq4_nl",
    "Q8_0": "gguf_q8_0",
}
SIGMOID_GATING = 2
SPLIT_NAME = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf")
P = "hy_v4_flash."


class Hy4GGUFShards:
    """One or more split GGUF shards (`NAME-0000k-of-0000n.gguf`) as one tensor directory.

    If the last shard (commonly holding `per_layer_token_embd.weight`) is absent on disk, the
    remaining shards still open and `--source engram` may supply the table separately.
    """

    def __init__(self, first: str | Path) -> None:
        first = Path(first)
        match = SPLIT_NAME.fullmatch(first.name)
        if match is None:
            paths = [first]
        else:
            stem, count = match[1], int(match[3])
            if int(match[2]) != 1:
                raise ValueError(f"{first}: name the first shard of the split GGUF")
            paths = [first.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf")
                     for i in range(1, count + 1)]
        self.files = [GGUFFile(paths[0])]
        self.kv = self.files[0].kv
        for path in paths[1:]:
            if path == paths[-1] and not path.exists():
                continue
            self.files.append(GGUFFile(path))
        if int(self.kv.get("split.count", 1)) != len(paths):
            raise ValueError(f"{first}: split.count is {self.kv.get('split.count')}, "
                             f"{len(paths)} files named")
        self.path = first
        self.tensors = {}
        self._owner = {}
        for file in self.files:
            for name, info in file.tensors.items():
                if name in self._owner:
                    raise ValueError(f"{file.path}: tensor {name} repeats another shard's")
                self._owner[name] = file
                self.tensors[name] = info

    def __enter__(self) -> Hy4GGUFShards:
        return self

    def __exit__(self, *_exc) -> None:
        for file in self.files:
            file.__exit__()

    def has(self, name: str) -> bool:
        return name in self._owner

    def file(self, name: str) -> GGUFFile:
        try:
            return self._owner[name]
        except KeyError as error:
            raise KeyError(f"{self.path}: tensor {name} is absent") from error

    def info(self, name: str):
        return self.file(name).info(name)


def _int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def text_config(source: dict) -> dict:
    """Hy4-Flash's text config, normalized for src/models/hy4_flash."""

    archs = source.get("architectures") or []
    if not archs or archs[0] not in ARCHITECTURES:
        raise ValueError(f"unsupported Hy4-Flash architecture {archs!r}")
    t = source.get("text_config", source)
    if not isinstance(t, dict) or t.get("model_type") != "hy_v4_flash":
        raise ValueError("expected Hy4-Flash text_config (model_type hy_v4_flash)")
    if t.get("hidden_act") != "silu" or t.get("attention_bias"):
        raise ValueError("Hy4-Flash uses SwiGLU and no attention biases")
    if not t.get("use_mla") or not t.get("gated_mla") or not t.get("learnable_sink"):
        raise ValueError("Hy4-Flash requires gated MLA with learnable sinks")
    if not t.get("enable_ihc") or not t.get("sandwich_norm"):
        raise ValueError("Hy4-Flash requires iHC hyper-connections and sandwich norms")
    if t.get("tie_word_embeddings") is not False:
        raise ValueError("Hy4-Flash's output head is untied from its token table")
    if not t.get("moe_router_use_sigmoid") or t.get("norm_topk_prob") is not True:
        raise ValueError("Hy4-Flash routes by normalized sigmoid scores")

    out: dict = {
        "architectures": [CANONICAL_ARCHITECTURE],
        "model_type": "hy4_flash",
    }
    for key in (
        "hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings",
        "intermediate_size", "num_attention_heads", "swa_num_attention_heads",
        "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
        "v_head_dim", "sliding_window", "hc_mult",
        "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size",
        "n_shared_experts", "routed_expert_hidden_size", "first_k_dense_replace",
        "index_n_heads", "index_head_dim", "index_topk",
        "compressed_indexer_compress_ratio",
    ):
        out[key] = _int(t.get(key), key)

    n_layers = out["num_hidden_layers"]
    layer_types = t.get("layer_types")
    if (not isinstance(layer_types, list) or len(layer_types) != n_layers
            or any(k not in ("deepseek_sparse_attention", "sliding_attention") for k in layer_types)):
        raise ValueError("layer_types must name deepseek_sparse_attention or sliding_attention for every layer")
    out["layer_types"] = list(layer_types)
    out["sliding_window_pattern"] = [k == "sliding_attention" for k in layer_types]
    out["head_counts"] = [
        out["swa_num_attention_heads"] if is_swa else out["num_attention_heads"]
        for is_swa in out["sliding_window_pattern"]
    ]

    rope = t.get("rope_parameters") or {}
    sparse_rope = rope.get("deepseek_sparse_attention") or {}
    swa_rope = rope.get("sliding_attention") or {}
    out["rope_theta"] = float(sparse_rope.get("rope_theta", 10000000.0))
    out["rope_theta_swa"] = float(swa_rope.get("rope_theta", 10000.0))
    out["rms_norm_eps"] = float(t.get("rms_norm_eps", 1e-5))
    out["hc_eps"] = float(t.get("hc_eps", 1e-6))
    out["hc_magnitude"] = float(t.get("hc_magnitude", 2.0))
    out["routed_scaling_factor"] = float(t.get("routed_scaling_factor", 1.0))
    out["swiglu_limit"] = float(t.get("swiglu_limit", 10.0))
    out["indexer_kpool_select_tail"] = True
    out["tie_word_embeddings"] = False

    # HF config.json uses 1-based layer ids for Engram (`[2, 12, 22, 32]`); normalize to 0-based
    # (`[1, 11, 21, 31]`) matching llama.cpp `hy_v4_flash.ple.layers`.
    hf_engram_layers = t.get("engram_layer_ids") or []
    if hf_engram_layers:
        out["engram_max_ngram_size"] = _int(t.get("engram_max_ngram_size"), "engram_max_ngram_size")
        out["engram_heads_per_ngram"] = _int(t.get("engram_n_head_per_ngram"), "engram_n_head_per_ngram")
        embed_per_ngram = _int(t.get("engram_n_embed_per_ngram"), "engram_n_embed_per_ngram")
        if embed_per_ngram % out["engram_heads_per_ngram"] != 0:
            raise ValueError("engram_n_embed_per_ngram must be a multiple of engram_n_head_per_ngram")
        out["engram_head_dim"] = embed_per_ngram // out["engram_heads_per_ngram"]
        out["engram_pad_token_id"] = int(t.get("engram_pad_id", t.get("pad_token_id", 0)))
        out["engram_layer_ids"] = [int(i) - 1 for i in hf_engram_layers]
        if any(i < 0 or i >= n_layers for i in out["engram_layer_ids"]):
            raise ValueError(f"normalized engram_layer_ids out of range: {out['engram_layer_ids']}")
    else:
        out["engram_layer_ids"] = []

    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if key in t and t[key] is not None:
            out[key] = int(t[key])
    return out


def extract_engram_constants(gguf: Hy4GGUFShards, config: dict) -> dict:
    """Validate and extract Hy4-Flash's Engram hash constants from GGUF metadata."""

    kv = gguf.kv
    layers = [int(x) for x in kv.get(P + "ple.layers", [])]
    if layers != config["engram_layer_ids"]:
        raise ValueError(f"{gguf.path}: {P}ple.layers is {layers}, expected {config['engram_layer_ids']}")
    if not layers:
        return {}
    n_gram = int(kv[P + "ple.ngram_size"])
    n_head = int(kv[P + "ple.heads_per_ngram"])
    head_dim = int(kv[P + "embedding_length_per_layer_input"])
    if (n_gram != config["engram_max_ngram_size"]
            or n_head != config["engram_heads_per_ngram"]
            or head_dim != config["engram_head_dim"]):
        raise ValueError(f"{gguf.path}: Engram geometry disagrees with config.json")
    n_e = len(layers)
    n_cols = (n_gram - 1) * n_head
    mult = np.asarray(kv[P + "ple.layer_multipliers"], dtype=np.uint64)
    offsets = np.asarray(kv[P + "ple.head_offsets"], dtype=np.uint64)
    primes = np.asarray(kv[P + "ple.head_vocab_sizes"], dtype=np.uint64)
    token_map = np.asarray(kv[P + "engram.token_map"], dtype=np.int32)
    pad_token_id = int(kv[P + "engram.pad_token_id"])
    if (mult.size != n_e * n_gram or offsets.size != n_e * n_cols
            or primes.size != n_e * n_cols or token_map.size != config["vocab_size"]
            or not 0 <= pad_token_id < token_map.size):
        raise ValueError(f"{gguf.path}: Engram metadata array sizes are inconsistent")
    pad_compressed = int(token_map[pad_token_id])
    if pad_compressed < 0:
        raise ValueError(f"{gguf.path}: engram.pad_token_id maps to dead id {pad_compressed}")

    mult_2d = mult.reshape(n_e, n_gram)
    primes_2d = primes.reshape(n_e, n_cols)
    offsets_2d = offsets.reshape(n_e, n_cols)
    total_rows = int((offsets + primes).max())
    layer_rows = [int(primes_2d[e].sum()) for e in range(n_e)]
    # Check offsets are global indices into the single shared table (each block's offsets follow
    # the previous block's end, or stay within total_rows).
    return {
        "layers": layers,
        "layer_rows": layer_rows,
        "total_rows": total_rows,
        "pad_id": pad_compressed,
        "pad_token_id": pad_token_id,
        "token_map": token_map,
        "multipliers": [[int(v) for v in row] for row in mult_2d],
        "primes": [[int(v) for v in row] for row in primes_2d],
        "offsets": [[int(v) for v in row] for row in offsets_2d],
    }


def validate(gguf: Hy4GGUFShards, config: dict) -> dict:
    """Validate GGUF metadata against normalized config and return Engram constants."""

    kv = gguf.kv
    if kv.get("general.architecture") != "hy_v4_flash":
        raise ValueError(f"{gguf.path}: expected general.architecture == 'hy_v4_flash', "
                         f"found {kv.get('general.architecture')!r}")
    expected = {
        "block_count": config["num_hidden_layers"],
        "embedding_length": config["hidden_size"],
        "feed_forward_length": config["intermediate_size"],
        "attention.head_count_kv": 1,
        "attention.q_lora_rank": config["q_lora_rank"],
        "attention.kv_lora_rank": config["kv_lora_rank"],
        "attention.key_length_mla": config["qk_nope_head_dim"] + config["qk_rope_head_dim"],
        "attention.value_length_mla": config["v_head_dim"],
        "attention.sliding_window": config["sliding_window"],
        "rope.dimension_count": config["qk_rope_head_dim"],
        "leading_dense_block_count": config["first_k_dense_replace"],
        "expert_count": config["n_routed_experts"],
        "expert_used_count": config["num_experts_per_tok"],
        "expert_feed_forward_length": config["moe_intermediate_size"],
        "expert_shared_count": config["n_shared_experts"],
        "expert_latent_length": config["routed_expert_hidden_size"],
        "expert_gating_func": SIGMOID_GATING,
        "expert_weights_norm": True,
        "hyper_connection.count": config["hc_mult"],
        "attention.indexer.head_count": config["index_n_heads"],
        "attention.indexer.key_length": config["index_head_dim"],
        "attention.indexer.top_k": config["index_topk"],
        "attention.indexer.kpool": config["compressed_indexer_compress_ratio"],
    }
    for key, value in expected.items():
        if kv.get(P + key) != value:
            raise ValueError(f"{gguf.path}: {P}{key} is {kv.get(P + key)!r}, expected {value!r}")
    if [bool(x) for x in kv.get(P + "attention.sliding_window_pattern", [])] != config["sliding_window_pattern"]:
        raise ValueError(f"{gguf.path}: sliding_window_pattern differs from config.json")
    if [int(x) for x in kv.get(P + "attention.head_count", [])] != config["head_counts"]:
        raise ValueError(f"{gguf.path}: attention.head_count differs from config.json")
    for key, field in (
        ("rope.freq_base", "rope_theta"),
        ("rope.freq_base_swa", "rope_theta_swa"),
        ("attention.layer_norm_rms_epsilon", "rms_norm_eps"),
        ("hyper_connection.epsilon", "hc_eps"),
        ("hyper_connection.magnitude", "hc_magnitude"),
        ("expert_weights_scale", "routed_scaling_factor"),
    ):
        actual = float(kv.get(P + key, 0.0))
        if not np.isclose(actual, config[field], rtol=1e-5, atol=1e-9):
            raise ValueError(f"{gguf.path}: {P}{key} is {actual}, expected {config[field]}")
    return extract_engram_constants(gguf, config)


def _load_resources(root: Path, vocab: int, overrides: dict):
    references, payloads = {}, {}
    for role in RESOURCES:
        path = Path(overrides[role]) if role in overrides else root / role
        data = path.read_bytes()
        if not data:
            raise ValueError(f"{path}: resource is empty")
        object_id = f"resource/text/{role}"
        references[role] = object_id
        payloads[object_id] = data
    tokenizer = json.loads(payloads["resource/text/tokenizer.json"])
    tokenizer_config = json.loads(payloads["resource/text/tokenizer_config.json"])
    if _normalize_added_decoder(tokenizer, tokenizer_config):
        payloads["resource/text/tokenizer_config.json"] = _dump_json(tokenizer_config)
    count, special = token_domain(tokenizer, tokenizer_config, vocab)
    return references, payloads, count, special


def _direct_f32(gguf: Hy4GGUFShards, tensor: str, shape: tuple[int, ...]) -> LogicalSource:
    info = gguf.info(tensor)
    if info.type_name not in ("F32", "BF16", "F16"):
        raise ValueError(f"{tensor}: expected float vector/matrix, found {info.type_name}")
    values = gguf.file(tensor).read_direct(tensor).astype(np.float32).reshape(shape)
    return array_source(torch.from_numpy(np.ascontiguousarray(values)), tensor)


def _matrix_or_direct(gguf: Hy4GGUFShards, tensor: str, shape: tuple[int, int]) -> tuple[LogicalSource, str | None]:
    """Import either GGUF block rows (`None` direct_format) or direct BF16/F16/F32 (`bf16`)."""
    info = gguf.info(tensor)
    stored = (int(np.prod(info.shape[:-1])), info.shape[-1])
    if stored != shape:
        raise ValueError(f"{tensor}: stored {info.shape}, expected rows x columns {shape}")
    if info.type_id in GGUF_FORMATS_BY_TYPE:
        return block_source(gguf.file(tensor), tensor, shape, rows()), None
    if info.type_name in ("BF16", "F16", "F32"):
        values = gguf.file(tensor).read_direct(tensor).astype(np.float32).reshape(shape)
        return array_source(torch.from_numpy(np.ascontiguousarray(values)), tensor), "bf16"
    raise ValueError(f"{tensor}: unsupported tensor type {info.type_name}")


def _stacked(parts: list[LogicalSource], label: str) -> LogicalSource:
    k = parts[0].shape[1]
    if any(len(p.shape) != 2 or p.shape[1] != k for p in parts):
        raise ValueError(f"{label}: stacked parts must be matrices of one width")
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

    return LogicalSource((starts[-1], k), label, values, encoded)


def expert_gate_up(gguf: Hy4GGUFShards, layer: int, experts: int, width: int,
                   latent: int) -> LogicalSource:
    """Interleave `ffn_gate_exps` and `ffn_up_exps` per expert: [gate; up] for each expert."""

    g = f"blk.{layer}."
    gate, df_g = _matrix_or_direct(gguf, g + "ffn_gate_exps.weight", (experts * width, latent))
    up, df_u = _matrix_or_direct(gguf, g + "ffn_up_exps.weight", (experts * width, latent))
    if df_g is not None or df_u is not None:
        raise ValueError(f"{g}: routed experts must be stored in GGUF blocks")
    if gguf.info(g + "ffn_gate_exps.weight").type_id != gguf.info(g + "ffn_up_exps.weight").type_id:
        raise ValueError(f"{g}: expert gate and up banks are stored in different formats")
    both = _stacked([gate, up], f"{g}ffn_gate_exps+ffn_up_exps")
    up_base = experts * width
    spans = []
    for e in range(experts):
        spans += [(e * width, (e + 1) * width), (up_base + e * width, up_base + (e + 1) * width)]
    return select_rows(both, tuple(spans))


def _resolve_table_file(gguf: Hy4GGUFShards | None, engram: GGUFFile | None) -> GGUFFile:
    if engram is not None:
        if TABLE_TENSOR not in engram.tensors:
            raise ValueError(f"{engram.path}: lacks {TABLE_TENSOR}")
        return engram
    if gguf is not None and gguf.has(TABLE_TENSOR):
        return gguf.file(TABLE_TENSOR)
    raise ValueError("Hy4-Flash Engram table not found; place the last GGUF shard beside shard 1 "
                     "or pass --source engram=ENGRAM.gguf")


def table_info(table: GGUFFile, total_rows: int, head_dim: int) -> tuple[str, int]:
    info = table.info(TABLE_TENSOR)
    if info.shape != (total_rows, head_dim) or info.type_name not in SUPPORTED_TABLE_TYPES:
        raise ValueError(f"{table.path}: {TABLE_TENSOR} is {info.type_name} {info.shape}; "
                         f"expected one of {sorted(SUPPORTED_TABLE_TYPES)} ({total_rows}, {head_dim})")
    return SUPPORTED_TABLE_TYPES[info.type_name], info.nbytes


def table_digest(table: GGUFFile) -> str:
    digest = hashlib.sha256()
    step = 1 << 28
    size = table.info(TABLE_TENSOR).nbytes
    for begin in range(0, size, step):
        digest.update(table.tensor_bytes(TABLE_TENSOR, begin, min(begin + step, size)))
    return digest.hexdigest()


def build_model(base, gguf: Hy4GGUFShards | None, *, components=("text", "engram"),
                engram: GGUFFile | None = None, resource_overrides=None):
    """Build Hy4-Flash's logical Model for `text`, `engram`, or `text,engram`."""

    from .model import Model, Parameter

    selected = tuple(components)
    if len(set(selected)) != len(selected) or set(selected) not in ({"text", "engram"}, {"text"}, {"engram"}):
        raise ValueError("Hy4-Flash converts --components text,engram, text, or engram")
    if "text" in selected and gguf is None:
        raise ValueError("--components with text requires --source gguf=SHARD1.gguf")

    config = text_config(base.config)
    constants = validate(gguf, config) if gguf is not None else {}
    has_engram = bool(config["engram_layer_ids"])

    comp_records: dict = {}
    resources: dict[str, bytes] = {}
    token_count = None
    special_ids = None

    if has_engram:
        table_file = _resolve_table_file(gguf, engram)
        total_rows = constants["total_rows"] if constants else int(table_file.info(TABLE_TENSOR).shape[0])
        head_dim = config["engram_head_dim"]
        table_fmt, _ = table_info(table_file, total_rows, head_dim)
        engram_cfg = {
            "architectures": [TABLE_ARCHITECTURE],
            "model_type": "hy4_flash_engram",
            "layers": list(config["engram_layer_ids"]),
            "layer_rows": list(constants["layer_rows"]) if constants else [],
            "rows": total_rows,
            "row_width": head_dim,
            "format": table_fmt,
            "table_sha256": table_digest(table_file),
        }
        comp_records["engram"] = {"config": engram_cfg}
        if constants:
            config["engram"] = {
                "layers": constants["layers"],
                "layer_rows": constants["layer_rows"],
                "total_rows": total_rows,
                "ngram_size": config["engram_max_ngram_size"],
                "heads": config["engram_heads_per_ngram"],
                "head_dim": head_dim,
                "pad_id": constants["pad_id"],
                "multipliers": constants["multipliers"],
                "primes": constants["primes"],
                "offsets": constants["offsets"],
            }

    if "text" in selected:
        refs, payloads, token_count, special_ids = _load_resources(
            base.root, config["vocab_size"], dict(resource_overrides or {}))
        resources.update(payloads)
        if has_engram and constants:
            map_obj = "resource/text/engram_token_map"
            refs["engram_token_map"] = map_obj
            resources[map_obj] = np.ascontiguousarray(constants["token_map"], dtype="<i4").tobytes()
        comp_records["text"] = {"config": config, "resources": refs}

    model = Model(comp_records, resources=resources, token_count=token_count,
                  special_token_ids=special_ids)

    if has_engram and "engram" in selected:
        table_file = _resolve_table_file(gguf, engram)
        total_rows = comp_records["engram"]["config"]["rows"]
        head_dim = config["engram_head_dim"]
        src = block_source(table_file, TABLE_TENSOR, (total_rows, head_dim), rows())
        model.add(Parameter("engram/table", (total_rows, head_dim), src))

    if "text" not in selected:
        return model

    assert gguf is not None
    h = config["hidden_size"]
    vocab = config["vocab_size"]
    hc = config["hc_mult"]
    q_lora = config["q_lora_rank"]
    kv_lora = config["kv_lora_rank"]
    qk_nope = config["qk_nope_head_dim"]
    qk_rope = config["qk_rope_head_dim"]
    qk_dim = qk_nope + qk_rope
    v_dim = config["v_head_dim"]
    n_idx_head = config["index_n_heads"]
    n_idx = config["index_head_dim"]
    kpool = config["compressed_indexer_compress_ratio"]
    engram_set = set(config["engram_layer_ids"])

    def matrix(name: str, tensor: str | None, shape: tuple[int, int], inputs=(), source=None):
        if source is not None:
            model.add(Parameter(name, shape, source, inputs=tuple(inputs)))
        else:
            src, df = _matrix_or_direct(gguf, tensor, shape)
            model.add(Parameter(name, shape, src, inputs=tuple(inputs), direct_format=df))

    def vector(name: str, tensor: str, shape: tuple[int, ...]):
        model.add(Parameter(name, shape, _direct_f32(gguf, tensor, shape), direct_format="fp32"))

    matrix("text/token_embedding", "token_embd.weight", (vocab, h))
    matrix("text/output_head", "output.weight", (vocab, h), ("text/final_hidden",))
    vector("text/final_norm", "output_norm.weight", (h,))
    vector("text/hc_head_fn", "output_hc_fn.weight", (hc, hc * h))
    vector("text/hc_head_base", "output_hc_base.weight", (hc,))
    vector("text/hc_head_scale", "output_hc_scale.weight", (1,))

    for i in range(config["num_hidden_layers"]):
        g, p = f"blk.{i}.", f"text/layers/{i}/"
        n_head = config["head_counts"][i]
        is_swa = config["sliding_window_pattern"][i]

        # iHC sites (attention & FFN)
        vector(p + "hc_attn/fn", g + "hc_attn_fn.weight", (2 * hc, hc * h))
        vector(p + "hc_attn/base", g + "hc_attn_base.weight", (2 * hc,))
        vector(p + "hc_attn/scale", g + "hc_attn_scale.weight", (2,))
        vector(p + "hc_ffn/fn", g + "hc_ffn_fn.weight", (2 * hc, hc * h))
        vector(p + "hc_ffn/base", g + "hc_ffn_base.weight", (2 * hc,))
        vector(p + "hc_ffn/scale", g + "hc_ffn_scale.weight", (2,))

        vector(p + "input_norm", g + "attn_norm.weight", (h,))
        vector(p + "post_attention_norm", g + "post_attention_norm.weight", (h,))
        vector(p + "ffn_norm", g + "ffn_norm.weight", (h,))
        vector(p + "post_ffw_norm", g + "post_ffw_norm.weight", (h,))

        # Gated MLA + sinks
        a = p + "attention/"
        matrix(a + "q_a", g + "attn_q_a.weight", (q_lora, h), (p + "attn_input",))
        vector(a + "q_a_norm", g + "attn_q_a_norm.weight", (q_lora,))
        matrix(a + "q_b", g + "attn_q_b.weight", (n_head * qk_dim, q_lora), (a + "q_a_out",))
        matrix(a + "kv_a_mqa", g + "attn_kv_a_mqa.weight", (kv_lora + qk_rope, h), (p + "attn_input",))
        vector(a + "kv_a_norm", g + "attn_kv_a_norm.weight", (kv_lora,))
        matrix(a + "k_b", g + "attn_k_b.weight", (n_head * kv_lora, qk_nope))
        matrix(a + "v_b", g + "attn_v_b.weight", (n_head * v_dim, kv_lora))
        matrix(a + "gate", g + "attn_gate.weight", (n_head * v_dim, h), (p + "attn_input",))
        matrix(a + "output", g + "attn_output.weight", (h, n_head * v_dim), (a + "gated_out",))
        vector(a + "sinks", g + "attn_sinks.weight", (n_head,))

        if not is_swa:
            ix = p + "indexer/"
            matrix(ix + "q_b", g + "indexer.attn_q_b.weight", (n_idx_head * n_idx, q_lora), (a + "q_a_out",))
            matrix(ix + "k", g + "indexer.attn_k.weight", (n_idx, h), (p + "attn_input",))
            vector(ix + "k_norm", g + "indexer.k_norm.weight", (n_idx,))
            vector(ix + "proj", g + "indexer.proj.weight", (n_idx_head, h))
            vector(ix + "comp_value", g + "indexer_compressor_value.weight", (n_idx, n_idx))
            vector(ix + "comp_gate", g + "indexer_compressor_gate.weight", (n_idx, n_idx))
            vector(ix + "comp_ape", g + "indexer_compressor_ape.weight", (kpool, n_idx))
            vector(ix + "comp_norm", g + "indexer_compressor_norm.weight", (n_idx,))

        if i in engram_set:
            en = p + "engram/"
            n_cols = (config["engram_max_ngram_size"] - 1) * config["engram_heads_per_ngram"]
            hd = config["engram_head_dim"]
            matrix(en + "kv", g + "engram_kv.weight", ((hc + 1) * h, n_cols * hd), (en + "rows",))
            vector(en + "kv_b", g + "engram_kv_b.weight", (hc + 1, h))
            vector(en + "gate", g + "engram_gate.weight", (hc, h))
            vector(en + "lookup_norm", g + "engram_lookup_norm.weight", (n_cols, hd))
            vector(en + "pre_gamma", g + "engram_pre_gamma.weight", (h,))
            vector(en + "hc_scale", g + "engram_hc_scale.weight", (hc, h))

        if i < config["first_k_dense_replace"]:
            w = config["intermediate_size"]
            matrix(p + "mlp/gate", g + "ffn_gate.weight", (w, h), (p + "mlp_input",))
            matrix(p + "mlp/up", g + "ffn_up.weight", (w, h), (p + "mlp_input",))
            matrix(p + "mlp/down", g + "ffn_down.weight", (h, w), (p + "mlp_product",))
        else:
            e = config["n_routed_experts"]
            w = config["moe_intermediate_size"]
            lat = config["routed_expert_hidden_size"]
            s = w * config["n_shared_experts"]
            m = p + "moe/"
            vector(m + "router", g + "ffn_gate_inp.weight", (e, h))
            if gguf.has(g + "exp_probs_b.bias"):
                vector(m + "router_bias", g + "exp_probs_b.bias", (e,))
            matrix(m + "routed_down", g + "ffn_routed_down.weight", (lat, h), (m + "input",))
            matrix(m + "routed_up", g + "ffn_routed_up.weight", (h, lat), (m + "routed_out",))
            matrix(m + "gate_up", None, (e * 2 * w, lat), (m + "routed_in",),
                   expert_gate_up(gguf, i, e, w, lat))
            matrix(m + "down", g + "ffn_down_exps.weight", (e * lat, w), (m + "product",))
            matrix(m + "shared_gate", g + "ffn_gate_shexp.weight", (s, h), (m + "input",))
            matrix(m + "shared_up", g + "ffn_up_shexp.weight", (s, h), (m + "input",))
            matrix(m + "shared_down", g + "ffn_down_shexp.weight", (h, s), (m + "shared_product",))

    return model


def hy4_flash_gguf(model, recipe, sources):
    """Every matrix keeps its GGUF blocks (or BF16 if stored unquantized); vectors are FP32."""

    if "text" in model.components:
        if model.components["text"]["config"].get("architectures") != [CANONICAL_ARCHITECTURE]:
            raise ValueError("the hy4_flash_gguf recipe requires a Hy4-Flash model")
    formats = {}
    for name, parameter in model.parameters.items():
        if parameter.direct_format == "fp32" and not parameter.projection:
            recipe.assign(name, format="fp32", method=cast_direct, source=parameter.source)
            continue
        if parameter.source.read_encoded is None:
            formats[name] = "bf16"
            recipe.assign(name, format="bf16", method=cast_direct, source=parameter.source)
            continue
        fmt = formats[name] = parameter.source.read_encoded(0, 1).format
        recipe.assign(name, format=fmt, method=import_encoded, source=parameter.source,
                      **({"activation_policy": "AllowA8"} if parameter.projection else {}))

    if "text" not in model.components:
        return
    config = model.components["text"]["config"]
    for i in range(config["num_hidden_layers"]):
        p = f"text/layers/{i}/"
        pair = ([p + "mlp/gate", p + "mlp/up"] if i < config["first_k_dense_replace"]
                else [p + "moe/shared_gate", p + "moe/shared_up"])
        if formats.get(pair[0]) == formats.get(pair[1]) and formats.get(pair[0]) not in (None, "bf16"):
            recipe.group(pair)


RECIPES = {"hy4_flash_gguf": hy4_flash_gguf}
