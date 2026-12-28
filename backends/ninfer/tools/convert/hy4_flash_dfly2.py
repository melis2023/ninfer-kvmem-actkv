"""The DFly2.1 draft model of Tencent Hy4.1-flash as the artifact's `dfly2` component.

`--source dfly2=PATH` names the draft layers of the checkpoint (`dfly_layers.*`): a safetensors file or
a checkpoint folder with their BF16 tensors, or the file OrbitQuant writes, whose matrices are STQ
tiles (`NAME.codes_nR`, R bits per 16 weights) with a BF16 norm a row (`NAME.norms`). The config comes
from the `dfly_*` keys of the checkpoint's `config.json`.

The drafter keeps no keys or values of its own. Each of its layers reads the latents and keys that one
sparse layer of the target has cached, at the positions that layer's indexer chose for the last token
the target read, through a `kv_b` of the drafter's own. So `kv_b` is stored in the basis in which the
artifact's target caches its latents: as it is where both agree, else turned and rounded to BF16.
Everything else is imported as stored.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import torch

from tools.artifact.formats import TRELLIS_FORMATS

from .methods import cast_direct, import_encoded
from .orbitquant import input_basis
from .sources.logical import LogicalSource
from .sources.orbitquant import (ExpertPack, rotation_config, safetensors_metadata, stq_rows,
                                 stq_weights)
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "HYV4FlashDFly2"
PREFIX = "dfly_layers."
# The form of the release's drafter that the engine runs; a checkpoint of another form is refused.
FORM = {
    "dfly_attn_causal": True, "dfly_attn_post_proj_norm": True, "dfly_confidence_head_with_lc": True,
    "dfly_context_local_window": None, "dfly_enable_confidence_head": True,
    "dfly_enable_hidden_correction": False, "dfly_enable_ihc": False,
    "dfly_enable_logit_correction": True, "dfly_has_own_lm_head": False, "dfly_mlp_type": "dense",
    "dfly_mtp_fusion": "fuse012", "dfly_sample_from_anchor": True,
}
FUSED_ROWS = 3  # the rows of a block that the target's hidden state enters, a gate each


def dfly2_config(source: dict, config: dict) -> dict:
    """The component's config. `config` is the target's text config."""

    def whole(key: str) -> int:
        value = source.get("dfly_" + key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"config.json: dfly_{key} is {value!r}, not a positive integer")
        return value

    for key, value in FORM.items():
        if key not in source or source[key] != value:
            raise ValueError(f"config.json: {key} is {source.get(key)!r}; the engine runs the draft "
                             f"model of Hy4.1-flash, where it is {value!r}")
    layers, block = whole("num_hidden_layers"), whole("block_size")
    targets = source.get("dfly_target_kv_layers")
    sliding = config["sliding_window_pattern"]
    if (not isinstance(targets, list) or len(targets) != layers
            or source.get("dfly_target_index_layer") != targets
            or any(type(t) is not int or not 0 <= t < len(sliding) or sliding[t] for t in targets)):
        raise ValueError(f"config.json: dfly_target_kv_layers {targets!r} must name a sparse layer of "
                         f"the target for each of the {layers} draft layers, whose indexer they read")
    if source.get("dfly_target_index_topk") != config["index_topk"]:
        raise ValueError("config.json: the draft layers must read all positions the target's indexer "
                         "chooses (dfly_target_index_topk)")
    if whole("logit_correction_num_slots") != block - 1 or block - 1 < FUSED_ROWS:
        raise ValueError(f"config.json: a block of {block} needs {block - 1} correction slots, "
                         f"{FUSED_ROWS} at least")
    mask = source.get("dfly_mask_token_id")
    if type(mask) is not int or not 0 <= mask < config["vocab_size"]:
        raise ValueError(f"config.json: dfly_mask_token_id {mask!r} is no token")
    return {
        "architectures": [ARCHITECTURE], "model_type": "hy4_flash_dfly2",
        "num_hidden_layers": layers, "target_layer_ids": list(targets), "block_size": block,
        "mask_token_id": mask, "intermediate_size": whole("intermediate_size"),
        "correction_rank": whole("logit_correction_rank"),
        "correction_intermediate_size": whole("logit_correction_intermediate_size"),
        "rms_norm_eps": float(source["dfly_rms_norm_eps"]),
    }


class DraftLayers:
    """The tensors `dfly_layers.*` of a checkpoint or of OrbitQuant's file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.store = SafetensorsSource(self.path)
        names = [name for name in self.store.weight_map if name.removeprefix("model.").startswith(PREFIX)]
        if not names:
            raise ValueError(f"{self.path}: holds no draft layers (dfly_layers.*)")
        self.prefix = names[0][: names[0].index(PREFIX) + len(PREFIX)]
        self.unread = set(names)
        self.stq = any(".codes_n" in name for name in names)
        self.metadata = safetensors_metadata(self.path) if self.stq else {}
        expected = {key: ExpertPack.FIXED[key] for key in ("format", "rotation", "tile_order")}
        for key, value in expected.items():
            if self.stq and self.metadata.get(key) != value:
                raise ValueError(f"{self.path}: {key} is {self.metadata.get(key)!r}, not {value!r}")

    def __enter__(self) -> DraftLayers:
        return self

    def __exit__(self, *_) -> None:
        self.store.close()

    def rotation(self):
        """What `orbitquant.input_basis` reads of an OrbitQuantConfig; None for unrotated weights."""
        return rotation_config({"rotation_rounds": "auto"} | self.metadata) if self.stq else None

    def tensor(self, name: str, shape: tuple[int, ...]) -> LogicalSource:
        self.unread.discard(self.prefix + name)
        return tensor_source(self.store, self.prefix + name, shape)

    def matrix(self, name: str, shape: tuple[int, int]) -> LogicalSource:
        key = self.prefix + name
        if not self.store.has(key + ".norms"):
            return self.tensor(name + ".weight", shape)
        held = [item for item in TRELLIS_FORMATS.values() if self.store.has(f"{key}.codes_n{item.rate}")]
        if len(held) != 1:
            raise ValueError(f"{self.path}: {name} needs codes of one known width, it has {len(held)}")
        codes = f"{key}.codes_n{held[0].rate}"
        if self.store.describe(codes).bytes != shape[0] * held[0].row_bytes(shape[1]):
            raise ValueError(f"{self.path}:{codes} does not hold {shape} weights")
        self.unread -= {codes, key + ".norms"}
        return stq_rows(self.store, key, codes, key + ".norms", shape, held[0].name)


def _latents(model, target: int, orbitquant):
    """The rotation config of the basis in which layer `target` of the artifact's text component caches
    its latents, that of its `kv_b`; None where it caches them as they are."""
    kv_b = model.parameters.get(f"text/layers/{target}/attention/kv_b")
    rotated = kv_b is not None and kv_b.source.read_encoded is not None
    return orbitquant.experts.basis_config() if rotated else None


def _same_basis(left, right, width: int) -> bool:
    if left is None or right is None:
        return left is right
    return input_basis(left, width) == input_basis(right, width)


def _turned(source: LogicalSource, stored, wanted) -> LogicalSource:
    """BF16 rows of `source`, whose inputs lie in the basis `stored`, for inputs in `wanted` (rotation
    configs; None: as the checkpoint has them)."""
    n, k = source.shape

    @cache
    def rows() -> torch.Tensor:
        from orbitquant.rotations import get_pre_rotation, get_rpbh_rotation

        def rounds(config):
            options = {"seed": config.rotation_seed, "block_size": config.block_size}
            both = (get_pre_rotation(k, rotation_rounds=config.rotation_rounds, **options),
                    get_rpbh_rotation(k, **options))
            return [item for item in both if item is not None]

        weights = (source.values().reshape(n, k).to(torch.float64) if source.read_encoded is None
                   else stq_weights(source))
        for item in reversed(rounds(stored)) if stored else ():
            weights = item.apply_inverse_to_weight(weights)
        for item in rounds(wanted) if wanted else ():
            weights = item.apply_to_weight(weights)
        return weights.to(torch.bfloat16).reshape(-1)

    return LogicalSource((n, k), f"turned({source.label})", lambda begin, end: rows()[begin:end])


def add_dfly2(model, draft: DraftLayers, orbitquant) -> None:
    """The component's parameters, after those of `text`. `orbitquant`: the OrbitQuantFolder of a text
    component without a GGUF, else None."""
    from .model import Parameter

    config, own = (model.components[name]["config"] for name in ("text", "dfly2"))
    h, heads = config["hidden_size"], config["num_attention_heads"]
    q_lora, kv_lora = config["q_lora_rank"], config["kv_lora_rank"]
    keys, values, turned = config["qk_nope_head_dim"], config["v_head_dim"], config["qk_rope_head_dim"]
    width, rank = own["intermediate_size"], own["correction_rank"]
    middle, drafts = own["correction_intermediate_size"], own["block_size"] - 1

    def matrix(name, tensor, shape, reads):
        model.add(Parameter("dfly2/" + name, shape, draft.matrix(tensor, shape),
                            inputs=("dfly2/" + reads,), residency="dfly2"))

    def vector(name, tensor, shape, read_shape=None):
        source = draft.tensor(tensor, read_shape or shape)
        model.add(Parameter("dfly2/" + name, shape,
                            LogicalSource(shape, source.label, source.read_values),
                            direct_format="fp32", residency="dfly2"))

    def norm(name, tensor, size):
        vector(name, tensor + ".weight", (size,))

    norm("fusion/embedding_norm", "mtp_fusion.enorm", h)
    norm("fusion/hidden_norm", "mtp_fusion.hnorm", h)
    matrix("fusion/projection", "mtp_fusion.eh_proj", (h, 2 * h), "fusion/pair")
    gates = [draft.tensor("mtp_fusion.gate" + suffix, (h,)).values() for suffix in ("", "1", "2")]
    gates = torch.cat(gates)
    model.add(Parameter("dfly2/fusion/gates", (FUSED_ROWS, h),
                        LogicalSource((FUSED_ROWS, h), f"{draft.path}:mtp_fusion.gate[{FUSED_ROWS}]",
                                      lambda begin, end: gates[begin:end]),
                        direct_format="fp32", residency="dfly2"))
    for i in range(own["num_hidden_layers"]):
        p, t = f"layers/{i}/", f"{i}."
        a, s = p + "attention/", t + "self_attn."
        norm(p + "input_norm", t + "input_layernorm", h)
        matrix(a + "q_a", s + "q_a_proj", (q_lora, h), p + "attn_input")
        norm(a + "q_a_norm", s + "q_a_layernorm", q_lora)
        matrix(a + "q_b", s + "q_b_proj", (heads * (keys + turned), q_lora), a + "q_a_out")
        matrix(a + "kv_a_mqa", s + "kv_a_proj_with_mqa", (kv_lora + turned, h), p + "attn_input")
        norm(a + "kv_a_norm", s + "kv_a_layernorm", kv_lora)
        shape = (heads * (keys + values), kv_lora)
        rows = draft.matrix(s + "kv_b_proj", shape)
        stored = draft.rotation() if rows.read_encoded is not None else None
        latents = _latents(model, own["target_layer_ids"][i], orbitquant)
        if not _same_basis(stored, latents, kv_lora):
            rows = _turned(rows, stored, latents)
        model.add(Parameter("dfly2/" + a + "kv_b", shape, rows,
                            inputs=("dfly2/" + a + "kv_latent",), residency="dfly2"))
        matrix(a + "gate", s + "linear_gate", (heads * values, h), p + "attn_input")
        matrix(a + "output", s + "o_proj", (h, heads * values), a + "gated_out")
        vector(a + "sinks", s + "learnable_sink_param", (heads,))
        norm(p + "post_attention_norm", s + "post_proj_norm", h)
        norm(p + "ffn_norm", t + "post_attention_layernorm", h)
        matrix(p + "mlp/gate", t + "mlp.gate_proj", (width, h), p + "mlp_input")
        matrix(p + "mlp/up", t + "mlp.up_proj", (width, h), p + "mlp_input")
        matrix(p + "mlp/down", t + "mlp.down_proj", (h, width), p + "mlp_product")
    norm("final_norm", "final_norm", h)
    c, s = "correction/", "logit_correction."
    norm(c + "hidden_norm", s + "hidden_norm", h)
    norm(c + "embedding_norm", s + "embed_norm", h)
    matrix(c + "gate", s + "gate_proj", (middle, 2 * h), c + "pair")
    matrix(c + "up", s + "up_proj", (middle, 2 * h), c + "pair")
    matrix(c + "down", s + "down_proj", (rank, middle), c + "product")
    vector(c + "slot_scale", s + "slot_scale", (drafts,))
    matrix(c + "output", s + "out_proj", (config["vocab_size"], rank), c + "low")
    vector("confidence", "confidence_head.proj.weight", (h + rank,), (1, h + rank))
    vector("confidence_bias", "confidence_head.proj.bias", (1,))
    if draft.unread:
        raise ValueError(f"{draft.path}: {', '.join(sorted(draft.unread)[:4])} have no form here")


def assign_dfly2(model, recipe, draft: DraftLayers, orbitquant) -> None:
    """Every tensor of the component as add_dfly2 took it, with the bases of the matrices' inputs."""

    own = model.components["dfly2"]["config"]
    basis = cache(lambda width: input_basis(draft.rotation(), width))
    for name, parameter in model.parameters.items():
        if not name.startswith("dfly2/"):
            continue
        source = parameter.source
        if not parameter.projection:
            recipe.assign(name, format="fp32", method=cast_direct, source=source)
            continue
        rotated = source.read_encoded is not None
        if rotated:
            recipe.assign(name, format=source.read_encoded(0, 16).format, method=import_encoded,
                          source=source, activation_policy="AllowA8")
        else:
            recipe.assign(name, format="bf16", method=cast_direct, source=source,
                          activation_policy="A16Only")
        tables = None
        if name.endswith("/kv_b"):
            latents = _latents(model, own["target_layer_ids"][int(name.split("/")[2])], orbitquant)
            tables = input_basis(latents, parameter.shape[1]) if latents is not None else None
        elif rotated:
            tables = basis(parameter.shape[1])
        if tables is not None:
            for input_name in parameter.inputs:
                recipe.use(name, input_name, auxiliaries=tables)
    for p in [f"dfly2/layers/{i}/mlp/" for i in range(own["num_hidden_layers"])] + ["dfly2/correction/"]:
        gate, up = (model.parameters[p + name].source for name in ("gate", "up"))
        if None not in (gate.read_encoded, up.read_encoded) and (
                gate.read_encoded(0, 16).format == up.read_encoded(0, 16).format):
            recipe.group([p + "gate", p + "up"])
