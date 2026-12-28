"""Tencent Hy4.1-flash (HYV4FlashForCausalLM) from OrbitQuant's conversion of it, without a GGUF.

`--source orbitquant=FOLDER` names one folder with the files OrbitQuant writes:

- `experts-layer-NN.safetensors`: the routed experts in STQ rows of 1 to 8 bits (ExpertPack),
- `trunk-*.safetensors` and `embed.safetensors`: the other matrices, the output head and the token
  table as STQ tiles (`NAME.codes_nR`, R bits per 16 weights) with a BF16 norm a row (`NAME.norms`),
- `engram-layer-N.safetensors`: the n-gram table in rows of unequal length (EngramSteps),
- `rest.safetensors`: the text tensors that stay as the checkpoint has them, by their own names.

    python -m tools.convert --model HF_DIR --recipe hy4_flash_orbitquant \\
        --source orbitquant=FOLDER --source dfly2=DRAFT.safetensors \\
        --components text,dfly2,engram --out hy4.1-flash.ninfer

`HF_DIR` holds the release's `config.json`, `tokenizer.json`, `tokenizer_config.json`,
`chat_template.jinja` and `generation_config.json`. Everything is imported as stored. The n-gram
hash comes from `config.json` and the checkpoint's `lookup_table` as the model draws it. The draft
model is a component of its own (`hy4_flash_dfly2`), which `--components text,engram` leaves out. The
image encoder has no place in the artifact: the engine runs Hy4-Flash as a text model. The tables of
the matrices' input bases need the `orbitquant` package.
"""

from __future__ import annotations

from functools import cache
from math import prod
from pathlib import Path

import numpy as np
import torch

from tools.artifact.formats import TRELLIS_FORMATS

from .hy4_flash import CANONICAL_ARCHITECTURE
from .hy4_flash_dfly2 import assign_dfly2
from .methods import cast_direct, import_encoded
from .orbitquant import input_basis
from .sources.engram_steps import EngramSteps, stored_words
from .sources.logical import LogicalSource
from .sources.orbitquant import ExpertPack, safetensors_metadata, stq_rows
from .sources.safetensors import SafetensorsSource, tensor_source

ENGRAM_SEED_STRIDE = 10007
# OrbitQuant's names of matrices that the checkpoint calls otherwise.
RENAMED = {"mlp.routed_expert_down_proj": "mlp.pre_expert_proj",
           "mlp.routed_expert_up_proj": "mlp.post_expert_proj",
           "self_attn.linear_gate": "self_attn.gate_proj"}
MODEL = {
    "token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight",
    "output_norm.weight": "model.norm.weight", "output_hc_fn.weight": "model.hc_head.hc_head_fn",
    "output_hc_base.weight": "model.hc_head.hc_head_base",
    "output_hc_scale.weight": "model.hc_head.hc_head_scale",
}
INDEXER = "self_attn.compressed_indexer."
# The checkpoint's name of a layer's tensor by its llama.cpp name, which hy4_flash.build_model uses.
LAYER = {
    **{f"hc_{ours}_{part}.weight": f"hc_{theirs}_layer.hc_pre.hc_{part}"
       for ours, theirs in (("attn", "attn"), ("ffn", "mlp")) for part in ("fn", "base", "scale")},
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "self_attn.post_proj_norm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q_a.weight": "self_attn.q_a_proj.weight",
    "attn_q_a_norm.weight": "self_attn.q_a_layernorm.weight",
    "attn_q_b.weight": "self_attn.q_b_proj.weight",
    "attn_kv_a_mqa.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "attn_kv_a_norm.weight": "self_attn.kv_a_layernorm.weight",
    "attn_kv_b.weight": "self_attn.kv_b_proj.weight",
    "attn_gate.weight": "self_attn.linear_gate.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_sinks.weight": "self_attn.learnable_sink_param",
    "indexer.attn_q_b.weight": INDEXER + "query_projection.weight",
    "indexer.attn_k.weight": INDEXER + "token_key_projection.weight",
    "indexer.k_norm.weight": INDEXER + "token_key_norm.weight",
    "indexer.proj.weight": INDEXER + "head_weight_projection.weight",
    "indexer_compressor_value.weight": INDEXER + "key_value_projection.weight",
    "indexer_compressor_gate.weight": INDEXER + "key_gate_projection.weight",
    "indexer_compressor_ape.weight": INDEXER + "intra_group_ape",
    "indexer_compressor_norm.weight": INDEXER + "key_norm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight", "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    "ffn_routed_down.weight": "mlp.routed_expert_down_proj.weight",
    "ffn_routed_up.weight": "mlp.routed_expert_up_proj.weight",
    "ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight",
}


def _layer_name(tensor: str) -> tuple[str, str]:
    _, layer, name = tensor.split(".", 2)
    return f"model.layers.{layer}.", name


class OrbitQuantFolder:
    """The files of one conversion. Tensors go by the llama.cpp names of `hy4_flash.build_model`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.rest = SafetensorsSource(self.path / "rest.safetensors")
        self._packed: dict[str, SafetensorsSource] = {}
        self.stores = [self.rest]
        for file in sorted([*self.path.glob("trunk-*.safetensors"), self.path / "embed.safetensors"]):
            store = SafetensorsSource(file)
            self.stores.append(store)
            for name in store.weight_map:
                key, _, role = name.rpartition(".")
                if role == "norms":
                    if key in self._packed:
                        raise ValueError(f"{file}: {key} repeats another file's")
                    self._packed[key] = store
                elif not role.startswith("codes_n"):
                    raise ValueError(f"{file}: {name} has no form here")
        self.experts = ExpertPack(self.path)
        for store in self.stores[1:]:
            self._check_rotation(store.path)
        self._table: EngramSteps | None = None

    def _check_rotation(self, file: Path) -> None:
        """Refuses matrices whose metadata names tiles or an input rotation other than the experts',
        whose basis every matrix takes. A file without metadata passes: nothing in it tells."""
        expected = ExpertPack.FIXED | {key: self.experts.metadata[key]
                                       for key in ("rotation_seed", "block_size", "rotation_rounds")}
        for key, value in safetensors_metadata(file).items():
            if value != expected.get(key, value):
                raise ValueError(f"{file}: {key} is {value!r}, the experts have {expected[key]!r}")

    def __enter__(self) -> OrbitQuantFolder:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self.experts.close()
        if self._table is not None:
            self._table.close()
        for store in self.stores:
            store.close()

    def _source_name(self, tensor: str) -> str:
        if tensor in MODEL:
            return MODEL[tensor]
        layer, name = _layer_name(tensor)
        if name == "post_ffw_norm.weight":  # one norm under a name for each kind of block
            for theirs in ("mlp.combine_output_norm.weight", "mlp.post_fc2_norm.weight"):
                if self.rest.has(layer + theirs):
                    return layer + theirs
        return layer + LAYER[name]

    def has(self, tensor: str) -> bool:
        return self.rest.has(self._source_name(tensor)) or self._key(tensor) in self._packed

    def _key(self, tensor: str) -> str:
        key = self._source_name(tensor).removeprefix("model.").removesuffix(".weight")
        for theirs, ours in RENAMED.items():
            key = key.replace(theirs, ours)
        return key

    def _stacked(self, names: list[str], shape: tuple[int, ...]) -> LogicalSource:
        """Tensors of one shape one after another, as FP32 values."""
        size = prod(shape) // len(names)
        values = [self.rest.read_flat(name).to(torch.float32) for name in names]
        if any(value.numel() != size for value in values):
            raise ValueError(f"{self.rest.path}: {names[0]} and the like do not fill {shape}")
        data = torch.cat(values)
        return LogicalSource(shape, f"{self.rest.path}:{names[0]}[{len(names)}]",
                             lambda begin, end: data[begin:end])

    def vector(self, tensor: str, shape: tuple[int, ...]) -> LogicalSource:
        """The FP32 source of a tensor the engine reads in FP32."""
        if tensor in MODEL or ".engram_" not in tensor:
            name = self._source_name(tensor)
            stored = self.rest.describe(name)
            if tuple(stored.shape) != shape:
                raise ValueError(f"{self.rest.path}:{name} is {stored.shape}, not {shape}")
            return LogicalSource(shape, f"{self.rest.path}:{name}", lambda begin, end:
                                 self.rest.read_flat(name, begin, end).to(torch.float32))
        layer, name = _layer_name(tensor)
        prefix = layer + "engram_layer."
        streams = range(shape[0])
        if name == "engram_kv_b.weight":  # a key a stream, then the value
            return self._stacked([f"{prefix}key_projs.{c}.bias" for c in streams[:-1]]
                                 + [prefix + "value_proj.bias"], shape)
        if name == "engram_lookup_norm.weight":
            return self._stacked([f"{prefix}lookup_per_head_norms.{c}.weight" for c in streams], shape)
        if name == "engram_hc_scale.weight":
            return self._stacked([f"{prefix}unified_per_hc_scales.{c}" for c in streams], shape)
        if name == "engram_pre_gamma.weight":
            return self._stacked([prefix + "unified_pre_gamma"], shape)
        if name == "engram_gate.weight":  # the weights of the key's and the query's norms
            key, query = (self._stacked([f"{prefix}norm_{side}.{c}.weight" for c in streams], shape)
                          for side in ("key", "query"))
            return LogicalSource(shape, f"{key.label}*{query.label}", lambda begin, end:
                                 key.values(begin, end) * query.values(begin, end))
        raise ValueError(f"{self.path}: {tensor} has no form here")

    def matrix(self, tensor: str, shape: tuple[int, int]) -> LogicalSource:
        """A matrix as it is stored: STQ rows, or the checkpoint's BF16 words."""
        if tensor.endswith("engram_kv.weight"):  # the streams' keys, then the value
            prefix = _layer_name(tensor)[0] + "engram_layer."
            rows = self.rest.describe(prefix + "value_proj.weight").shape[0]
            names = [f"{prefix}key_projs.{c}.weight" for c in range(shape[0] // rows - 1)]
            names.append(prefix + "value_proj.weight")
            parts = [tensor_source(self.rest, name, (rows, shape[1])) for name in names]
            size = rows * shape[1]

            def values(begin: int, end: int) -> torch.Tensor:
                return torch.cat([
                    part.values(max(begin - i * size, 0), min(end - i * size, size))
                    for i, part in enumerate(parts) if begin < (i + 1) * size and i * size < end])

            return LogicalSource(shape, f"{self.rest.path}:{names[0]}[{len(names)}]", values)
        store = self._packed.get(key := self._key(tensor))
        if store is None:
            return tensor_source(self.rest, self._source_name(tensor), shape)
        held = [item for item in TRELLIS_FORMATS.values() if store.has(f"{key}.codes_n{item.rate}")]
        if len(held) != 1:
            raise ValueError(f"{store.path}: {key} needs codes of one known width, it has {len(held)}")
        codes = f"{key}.codes_n{held[0].rate}"
        if prod(store.describe(codes).shape) != shape[0] * held[0].row_bytes(shape[1]):
            raise ValueError(f"{store.path}:{codes} does not hold {shape} weights")
        return stq_rows(store, key, codes, key + ".norms", shape, held[0].name)

    def table(self, constants: dict) -> EngramSteps:
        if self._table is None:
            self._table = EngramSteps(self.path, constants["layers"], constants["primes"])
        return self._table

    def engram_constants(self, source: dict, config: dict) -> dict:
        """The hash of the n-gram table, as the model draws it from its config and token map, with
        the rows where the artifact's table has them."""
        text = source.get("text_config", source)
        layers = config["engram_layer_ids"]
        if not layers:
            return {}
        orders, heads = config["engram_max_ngram_size"] - 1, config["engram_heads_per_ngram"]
        primes = []
        for layer in layers:
            sizes = text["engram_layer_head_vocab_sizes"][str(layer + 1)]
            if len(sizes) != orders or any(len(row) != heads for row in sizes):
                raise ValueError(f"config.json: the heads of Engram layer {layer + 1} are not "
                                 f"{orders} orders of {heads}")
            primes.append([int(size) for row in sizes for size in row])
        maps = [self.rest.read_flat(f"model.layers.{layer}.engram_layer.lookup_table").numpy()
                for layer in layers]
        if any(not np.array_equal(table, maps[0]) for table in maps):
            raise ValueError(f"{self.rest.path}: the Engram layers map tokens in different ways")
        pad = int(text["engram_pad_id"])
        # A token past the map counts as the pad token; the pad token itself owns no n-gram.
        token_map = np.full(config["vocab_size"], maps[0][pad], dtype=np.int32)
        token_map[: len(maps[0])] = maps[0]
        token_map[pad] = -1
        bound = max(1, np.iinfo(np.int64).max // (int(maps[0].max()) + 1) // 2)
        multipliers = []
        for layer in layers:
            generator = np.random.default_rng(int(text["engram_seed"])
                                              + ENGRAM_SEED_STRIDE * (layer + 1))
            drawn = generator.integers(0, bound, size=orders + 1, dtype=np.int64)
            multipliers.append([int(value) * 2 + 1 for value in drawn])
        constants = {"layers": list(layers), "primes": primes, "multipliers": multipliers,
                     "pad_token_id": pad, "pad_id": int(maps[0][pad]), "token_map": token_map}
        steps = self.table(constants)
        offsets = [[first + sum(sizes[:head]) for head in range(len(sizes))]
                   for first, sizes in zip(steps.first_rows, primes)]
        return constants | {"offsets": offsets, "layer_rows": steps.layer_rows,
                            "total_rows": steps.rows}


def hy4_flash_orbitquant(model, recipe, sources):
    """Every tensor as OrbitQuant's files store it. An STQ matrix's Use carries the tables that take
    its input into the rows' basis; the token table's takes its rows back."""

    folder = sources["orbitquant"]

    @cache
    def basis(width):
        return input_basis(folder.experts.basis_config(), width)

    if "dfly2" in model.components:
        assign_dfly2(model, recipe, sources["dfly2"], folder)
    for name, parameter in model.parameters.items():
        if name.startswith("dfly2/"):
            continue
        if name.startswith("engram/"):
            recipe.assign(name, format=EngramSteps.TENSORS[name.removeprefix("engram/")][2],
                          method=stored_words)
            continue
        if parameter.direct_format == "fp32" and not parameter.projection:
            recipe.assign(name, format="fp32", method=cast_direct, source=parameter.source)
            continue
        if name.endswith(("/moe/gate_up", "/moe/down")):
            _, _, layer, _, bank = name.split("/")
            tables = basis(parameter.shape[1])  # drawn as every other width's; these have digests
            rounds, _, block = tables["rpbh_signs"].shape
            folder.experts.check_basis(rounds, block, tables["rpbh_permutation"].data,
                                       tables["rpbh_signs"].data)
            recipe.scatter(name, [(rows.format, rows.source, rows.runs())
                                  for rows in folder.experts.bank(int(layer), bank, parameter.shape)])
            recipe.assign(name, activation_policy="AllowA8")
        elif parameter.source.read_encoded is None:
            recipe.assign(name, format="bf16", method=cast_direct, source=parameter.source,
                          activation_policy="A16Only")
            continue
        else:
            recipe.assign(name, format=parameter.source.read_encoded(0, 16).format,
                          method=import_encoded, source=parameter.source, activation_policy="AllowA8")
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries=basis(parameter.shape[1]))

    if "text" not in model.components:
        return
    config = model.components["text"]["config"]
    if config.get("architectures") != [CANONICAL_ARCHITECTURE]:
        raise ValueError("the hy4_flash_orbitquant recipe requires a Hy4-Flash model")
    for i in range(config["num_hidden_layers"]):
        p = f"text/layers/{i}/" + ("mlp/" if i < config["first_k_dense_replace"] else "moe/shared_")
        recipe.group([p + "gate", p + "up"])


RECIPES = {"hy4_flash_orbitquant": hy4_flash_orbitquant}
