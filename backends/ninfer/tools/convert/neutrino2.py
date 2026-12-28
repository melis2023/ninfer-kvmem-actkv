"""Neutrino-2 (Fermion Research) from its server weights, every code and scale as stored.

Neutrino-2 is Inkling 2 Mini (tools/convert/inkling2.py) with its matrices requantized in rotated
bases of their inputs, so the artifact is an ``Inkling2ForCausalLM`` whose text component also holds:

* attention projections as centroid rows of 4 or 5 bits (``nf4_g128_fp16``, ``nf5_g64_fp16``) and, where
  the release adds a low-rank product, its factors ``<name>_left`` ``[n, r]`` and ``<name>_right``
  ``[r, k]`` over the plain input;
* routed experts as trellis rows of 1 to 2 bits, each expert of its own width (``tcq*_row_fp16``), over
  the code table ``text/expert_codes``;
* the token table and the head as parts of one format each: ``nf4``, ``nf3``, ``tcq`` (over
  ``text/vocabulary_codes``) and ``bf16``, the last in the plain basis. ``text/token_embedding/rows``
  gives each token its row in the parts one after the other, ``text/output_head/tokens`` each such row
  its token;
* the rotations: ``<name>_rotation/signs`` ``[k]`` and ``<name>_rotation/mix`` ``[blocks, blocks]``. The
  release computes them from the layer and the input's name; the artifact stores them.

The remaining tensors (norms, clips, sinks, convolutions, distances, router, message controllers) are
FP32, which holds their BF16 words and their 8-bit codes times FP16 scales exactly.

    python -m tools.convert --model HF_DIR --recipe neutrino2 --out neutrino-2.ninfer \\
        --components text,vision,dspark --source inkling=INKLING_DIR \\
        --source vision=mmproj-Inkling-2-Mini-Q8_0.gguf --source dspark=dspark-Inkling-2-Mini-Q8_0.gguf

``HF_DIR`` holds the release's ``neutrino-2-server.weights``, ``config.json``, ``tokenizer.json`` and
``chat_template.jinja``. The release has no ``tokenizer_config.json`` and ``generation_config.json``: a
folder without them gets the special tokens of ``tokenizer.json`` and the sampling defaults of the
release's own server.

The release quantizes the text model of Inkling 2 Mini and keeps its hidden states and tokens, so that
release's vision tower, DSpark drafter and DFlash2 drafter (``--source dflash2=DIR``) run beside it, as
tools/convert/inkling2.py converts them. ``INKLING_DIR`` holds Inkling 2 Mini's ``config.json``, which
describes the tower and the DSpark drafter. ``--components text,eagle3`` with ``--source
eagle3=neutrino-2-draft-server.weights`` adds Fermion Research's own draft head
(tools/convert/eagle3.py), which names the server file it drafts for by its SHA-256.
"""

from __future__ import annotations

import json
from math import prod
from pathlib import Path

import torch

from .eagle3 import COMPONENT as EAGLE3
from .eagle3 import add_drafter, assign_drafter, drafter_config
from .inkling2 import (CONTROLLERS, RESOURCES, TEXT_ARCHITECTURE, add_extras, assign_stored,
                       extra_records, group_drafter, visits)
from .methods import cast_direct, import_encoded
from .model import Model, Parameter
from .resources import _dump_json, token_domain
from .sources.fermion import FermionSource, check_rotation, rotation
from .sources.logical import array_source

ARCHITECTURES = ("Neutrino2",)
WEIGHTS = "neutrino-2-server.weights"
# The constants of the release's runtime, which its config.json leaves out; all are Inkling 2 Mini's.
CONFIG = {
    "hidden_size": 2304, "num_hidden_layers": 24, "num_attention_heads": 24,
    "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16, "rel_extent": 1024,
    "sliding_window_size": 1024, "rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0, "log_scaling_alpha": 0.1, "log_scaling_n_floor": 8192,
    "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 6, "n_routed_experts": 128,
    "num_experts_per_tok": 8, "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0, "route_scale": 8.0, "final_logit_softcapping": 30.0,
    "loop": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
}
FULL_ATTENTION = (5, 11, 17, 23)
# The release's server samples so unless a request says otherwise.
SAMPLING = {"do_sample": True, "temperature": 0.6, "top_p": 0.95}
MESSAGE_GATES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
TABLES = {"token_embedding": "v51_embed", "output_head": "v51_head"}


def text_config(source: dict) -> dict:
    if source.get("architectures") != list(ARCHITECTURES) or source.get("model_type") != "neutrino2":
        raise ValueError(f"unsupported Neutrino-2 architecture {source.get('architectures')!r}")
    vocab, positions = source.get("vocab_size"), source.get("max_position_embeddings")
    if vocab != 200058 or type(positions) is not int or positions <= 0:
        raise ValueError(f"config.json: a vocabulary of {vocab!r} tokens over {positions!r} positions")
    out = {"architectures": [TEXT_ARCHITECTURE], "model_type": "inkling2", **CONFIG,
           "vocab_size": vocab, "unpadded_vocab_size": vocab, "max_position_embeddings": positions,
           "layer_types": ["full_attention" if i in FULL_ATTENTION else "sliding_attention"
                           for i in range(CONFIG["num_hidden_layers"])]}
    if source.get("eos_token_id") is not None:
        out["eos_token_id"] = source["eos_token_id"]
    return out


def _resources(root: Path, config: dict, overrides: dict):
    payloads = {}
    for role in RESOURCES:
        path = Path(overrides[role]) if role in overrides else root / role
        if path.exists() or role in overrides or role in ("tokenizer.json", "chat_template.jinja"):
            payloads[role] = path.read_bytes()
            if not payloads[role]:
                raise ValueError(f"{path}: resource is empty")
    tokenizer = json.loads(payloads["tokenizer.json"])
    added = {token["id"]: token for token in tokenizer.get("added_tokens", [])}
    stop = config["eos_token_id"]
    payloads.setdefault("tokenizer_config.json", _dump_json({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": config["max_position_embeddings"],
        "clean_up_tokenization_spaces": False,
        "added_tokens_decoder": {str(index): {key: value for key, value in token.items() if key != "id"}
                                 for index, token in sorted(added.items())}}))
    payloads.setdefault("generation_config.json", _dump_json({**SAMPLING, "eos_token_id": stop}))
    count, special = token_domain(tokenizer, json.loads(payloads["tokenizer_config.json"]),
                                  config["vocab_size"])
    if count != config["vocab_size"]:
        raise ValueError(f"the tokenizer has {count} tokens, the model {config['vocab_size']}")
    references = {role: f"resource/text/{role}" for role in RESOURCES}
    return references, {references[role]: data for role, data in payloads.items()}, count, special


def build_model(base, weights: FermionSource, *, release: dict | None = None, vision=None,
                dspark=None, dflash2=None, eagle3=None, resource_overrides=None) -> Model:
    """`release` is Inkling 2 Mini's config.json for its `vision` tower and `dspark` drafter."""

    check_rotation()
    config = text_config(base.config)
    h, vocab = config["hidden_size"], config["vocab_size"]
    heads, kv_heads, d = (config["num_attention_heads"], config["num_key_value_heads"],
                          config["head_dim"])
    rel, taps, extent = config["d_rel"], config["sconv_kernel_size"], config["rel_extent"]
    e, w, loop = config["n_routed_experts"], config["intermediate_size"], config["loop"]
    vocabulary_codes = weights.table("vocab_lut_i8")
    tables = {name: weights.vocabulary(stored, vocab, h, vocabulary_codes)
              for name, stored in (("token_embedding", "embed"), ("output_head", "head"))}
    for name, parts in tables.items():
        config[f"{name}_rows"] = {part.name: len(part.tokens) for part in parts}
    references, payloads, count, special = _resources(base.root, config,
                                                      dict(resource_overrides or {}))
    extras = {"vision": vision, "dspark": dspark, "dflash2": dflash2}
    records = {"text": {"config": config, "resources": references}}
    records |= extra_records(release or {}, config, payloads, **extras)
    if eagle3 is not None:
        if eagle3.target != weights.file_digest():
            raise ValueError(f"{eagle3.path} drafts for the server file {eagle3.target}, which "
                             f"{weights.path} is not")
        records[EAGLE3] = {"target": "text", "config": drafter_config(
            eagle3, config, architecture="Inkling2Eagle3", model_type="inkling2_eagle3",
            tap_positions=len(visits(config)) + 1)}
    model = Model(records, resources=payloads, token_count=count, special_token_ids=special)

    def add(name, source, *inputs, format="fp32"):
        model.add(Parameter(name, source.shape, source, inputs=inputs, direct_format=format))

    def values(name, tensor, format="fp32"):
        add(name, array_source(tensor, name), format=format)

    def side(name, tensor, shape):
        values(name, weights.side(tensor, shape).values(0, prod(shape)).reshape(shape))

    def columns(name, tensor, shape):  # stored by column
        n, k = shape
        values(name, weights.side(tensor, (k, n)).values(0, n * k).reshape(k, n).T)

    def basis(name, layer, stored, k):
        tables = rotation(layer, stored, k)
        values(name + "_rotation/signs", tables.signs)
        values(name + "_rotation/mix", tables.mix)

    def projection(name, scope, shape, read):
        add(name, weights.matrix(scope, shape), read)
        factors = weights.low_rank(scope, shape)
        if factors is not None:
            add(name + "_left", factors[0])
            add(name + "_right", factors[1])

    values("text/expert_codes", weights.table("exp_lut_i8"), "int8")
    values("text/vocabulary_codes", vocabulary_codes, "int8")
    for name, parts in tables.items():
        order = torch.cat([part.tokens for part in parts]).to(torch.int32)
        if name == "token_embedding":
            rows = torch.empty_like(order)
            rows[order.long()] = torch.arange(vocab, dtype=torch.int32)
            values(f"text/{name}/rows", rows, "int32")
        else:
            values(f"text/{name}/tokens", order, "int32")
        for part in parts:
            add(f"text/{name}/{part.name}", part.source,
                *(("text/final_hidden",) if name == "output_head" else ()), format="bf16")
        basis(f"text/{name}", 0, TABLES[name], h)
    side("text/embedding_norm", "embed_tokens.embed_norm.weight", (h,))
    embedding_norm = model.parameters["text/embedding_norm"].source.values(0, h)
    side("text/final_norm", "norm.weight", (h,))
    side("text/output_mix", "final_input.query", (h,))
    queries = weights.side("message_input.query", (loop["core_end"] - loop["core_start"], 4, h))
    for i in range(config["num_hidden_layers"]):
        g, p = f"layers.{i}.", f"text/layers/{i}/"
        a, m, own = p + "attention/", p + "moe/", g + "self_attn."
        full = i in FULL_ATTENTION
        scope = f"L{i}.self_attn."
        query, key, value = a + "query_input", a + "key_input", a + "value_input"
        projection(a + "query", scope + "q_proj.linear", (heads * d, h), query)
        projection(a + "gate", scope + "o_proj.gate_proj", (heads * d, h), query)
        projection(a + "relative", scope + "relative_position_bias.linear", (heads * rel, h), query)
        projection(a + "key", scope + "k_proj.linear", (kv_heads * d, h), key)
        projection(a + "value", scope + "v_proj.linear", (kv_heads * d, h), value)
        projection(a + "output", scope + "o_proj.linear", (h, heads * d), a + "gated_output")
        basis(a + "input", i, "attn_in", h)
        basis(a + "output", i, "o_in", heads * d)
        side(a + "sinks", own + "sink_proj.weight", (heads, h))
        side(a + "query_clip", own + "q_proj.norm.scale", (heads, d))
        side(a + "relative_clip", own + "relative_position_bias.norm.scale", (heads, rel))
        columns(a + "distances", own + "relative_position_bias.proj", (extent, rel))
        side(a + "output_conv", g + "post_attention_convolution.conv1d.weight", (h, taps))
        for name, stored in (("key", "k"), ("value", "v")):
            conv = own + f"{stored}_proj.sconv."
            if full:
                # The release stores these taps by column and the latest first.
                static = weights.side(conv + "static_weight", (taps, kv_heads * d))
                values(a + name + "_conv", static.values(0, taps * kv_heads * d)
                       .reshape(taps, kv_heads * d).flip(0).T)
                side(a + name + "_taps", conv + "weight_proj.weight", (kv_heads * taps, h))
            else:
                side(a + name + "_conv", conv + "conv1d.weight", (kv_heads * d, taps))
        if full:
            for name, stored in (("query", "q"), ("key", "k"), ("value", "v")):
                side(a + name + "_norm", g + f"{stored}_input_layernorm.weight", (h,))
        else:
            side(a + "input_norm", g + "input_layernorm.weight", (h,))
        if i > 0:
            side(p + "attention_mix", g + "attention_input.query", (3 if full else 1, h))
        side(p + "ffn_mix", g + "mlp_input.query", (h,))
        side(p + "ffn_norm", g + "post_attention_layernorm.weight", (h,))
        side(m + "router", g + "mlp.gate.weight", (e, h))
        values(m + "router_bias", weights.array("bias", "e_score_correction_bias", "<f4",
                                                (config["num_hidden_layers"], e), i, i + 1)[0])
        add(m + "gate_up", weights.bank_matrix(i, "gu", e, 2 * w, h), m + "input")
        add(m + "down", weights.bank_matrix(i, "dn", e, h, w), m + "product")
        basis(m + "gate_up", i, "gu", h)
        basis(m + "down", i, "dn", w)
        side(m + "output_conv", g + "post_mlp_convolution.conv1d.weight", (h, taps))
        if loop["core_start"] <= i < loop["core_end"]:
            at = 4 * h * (i - loop["core_start"])
            values(p + "loop/queries", queries.values(at, at + 4 * h).reshape(4, h))
            r = loop["gate_rank"]
            for name, gate in zip(CONTROLLERS, MESSAGE_GATES):
                c = f"{p}loop/{name}/"
                side(c + "down", g + gate + ".down_proj.weight", (r, 2 * h))
                side(c + "gain", g + gate + ".message_gate_proj.weight", (h, r))
                side(c + "forget", g + gate + ".forget_gate_proj.weight", (h, r))
    if left := weights.unread():
        raise ValueError(f"{weights.path}: {len(left)} entries have no place here: {left[:4]}")
    # A few values of the norm lie up to two BF16 steps from the release's.
    add_extras(model, config, embedding_norm, **extras, norm_tolerance=2**-6)
    if eagle3 is not None:
        add_drafter(model, eagle3)
    return model


def neutrino2(model, recipe, sources):
    """The matrices import their stored rows; every other tensor of the text model keeps its direct
    format. The other components take the formats of tools/convert/inkling2.py."""
    if "text/expert_codes" not in model.parameters:
        raise ValueError("the neutrino2 recipe requires a Neutrino-2 model")
    config, weights = model.config, sources["weights"]
    e, h, w = config["n_routed_experts"], config["hidden_size"], config["intermediate_size"]
    formats = {}
    for name, parameter in model.parameters.items():
        if name.startswith(EAGLE3 + "/"):
            assign_drafter(recipe, name, parameter)
            continue
        if not name.startswith("text/"):
            formats[name] = assign_stored(recipe, name, parameter)
            continue
        policy = {"activation_policy": "AllowA8"} if parameter.projection else {}
        if name.endswith(("/moe/gate_up", "/moe/down")):
            layer, stored, rows, k = ((name.split("/")[2], "gu", 2 * w, h) if name.endswith("gate_up")
                                      else (name.split("/")[2], "dn", h, w))
            recipe.scatter(name, [(part.format, part.source, part.runs())
                                  for part in weights.bank(int(layer), stored, e, rows, k)])
            recipe.assign(name, **policy)
        elif parameter.source.read_encoded is not None:
            recipe.assign(name, format=parameter.source.read_encoded(0, 1).format,
                          method=import_encoded, source=parameter.source, **policy)
        else:
            recipe.assign(name, format=parameter.direct_format, method=cast_direct,
                          source=parameter.source,
                          **({"activation_policy": "A16Only"} if parameter.projection else {}))
    group_drafter(model, recipe, formats)


RECIPES = {"neutrino2": neutrino2}
