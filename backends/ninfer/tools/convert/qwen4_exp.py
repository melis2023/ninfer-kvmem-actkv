"""Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration), Qwen4-35B-A3B and dense Qwen4
(Qwen4ForCausalLM) adapter: the mathematical text config.

The architecture: 48 blocks of Gated DeltaNet and Qwen Sparse Attention (QSA) mixers, each half
read from and written into a four-stream hyper-connection residual, a 512-expert top-10 MoE in
every block, and a hashed n-gram embedding (PLE) injected into the residual before one block; an
MTP block of one more QSA layer drafts for speculative decoding. Qwen4-35B-A3B is the same
architecture at hidden 2048: 40 blocks, 16 query heads, 32 Gated DeltaNet value heads and a
256-expert top-8 MoE of width 512. transformers names this family's release Qwen4 MoE
(`Qwen4Moe*` architectures, model types `qwen4_moe` and `qwen4_moe_text`, the Flash-Next
mathematics); the converter takes those beside Flash-Next's names, and `AgnesMoe*` (Agnes-3.1-Flash,
the same architecture in 48 blocks, its mixers named `agnes_delta_attention` and
`agnes_global_attention`) and `AgnesPro*` (Agnes-3.1-Pro, Flash-Next in 56 blocks with the same two
names, whose own rotation is YaRN at factor 4 over 262,144 positions). Its PLE is optional (an empty
or absent `ple_layer_ids` leaves out the PLE and n-gram fields and the `ngram` component). The
converter normalises the checkpoint's config into the text and MTP components' configs, which
src/models/qwen4_exp/config.cpp parses strictly.

Dense Qwen4 has the same blocks with a SwiGLU MLP (`mlp.{gate,up,down}_proj`, `intermediate_size`
wide) in place of the MoE, in the MTP block too, at hidden 2560 or 5120 (hyper-connection rank
hidden / 8) with two or four KV heads, and no PLE (transformers' Qwen4 drops it).

The Gated DeltaNet output gate is `output_gate_type`, or `hidden_act` (SiLU) where the config
leaves it out or null, as in transformers.

The original Qwen4 MoE checkpoints keep a tiktoken vocabulary at the root, with tokenizer configs
that point at remote code; their regular tokenizer and chat template are in `tokenizer-compat`
(optimum-intel's Qwen4 MoE export reads them there). Where the root has no `tokenizer.json`, the
converter takes the tokenizer resources from that folder.

A latent MoE (`text_config.latent_moe`, Edge0's models) keeps the router and the shared expert and
moves the routed experts into a narrower space: each layer has `groups` pairs of projections, an
encoder `[width, hidden]` and a decoder `[hidden, width]`, every expert belongs to one group, its
gate and up rows read the encoder's output and its down rows write the decoder's input.

A loop adapter (the `loop` component; docs/looped-qwen.md) reenters the core layers; its entry,
mixers and LoopCD act on the whole hyper-connection stack, and its low-rank updates reach the
mixers' projections, the MoE router's logits and the shared expert's projections.
"""

from __future__ import annotations

from .config_fields import _f32, _fixed, _positive, _rope_source, _yarn_window

_EXP_ARCHITECTURES = ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                      "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM",
                      "AgnesMoeForConditionalGeneration", "AgnesMoeForCausalLM",
                      "AgnesProForConditionalGeneration", "AgnesProForCausalLM")
# The MoE text config's model types: Flash-Next's, the qwen4_moe alias and Agnes's two.
_EXP_MODEL_TYPES = ("qwen4_exp_text", "qwen4_moe_text", "qwen4_moe", "agnes_moe_text",
                    "agnes_pro_text")
# Other names of the two mixers: transformers saves the sparse-attention blocks as
# "indexed_attention", and the Agnes-3.1 models rename both.
_MIXER_NAMES = {"indexed_attention": "full_attention",
                "agnes_global_attention": "full_attention",
                "agnes_delta_attention": "linear_attention"}
_DENSE_ARCHITECTURES = ("Qwen4ForConditionalGeneration", "Qwen4ForCausalLM")
# Every architecture this adapter converts; the converter routes them all here.
_ARCHITECTURES = _EXP_ARCHITECTURES + _DENSE_ARCHITECTURES

# The MoE fields a dense config must not carry (null or absent).
_MOE_FIELDS = ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
               "shared_expert_intermediate_size", "decoder_sparse_step", "mlp_only_layers",
               "latent_moe", "expert_output_scales", "expert_rotation", "expert_rotation_block",
               "shared_expert_rotation")
_PLE_FIELDS = ("ple_embed_dim", "ngram_size", "heads_per_ngram", "ngram_vocab_size_base",
               "make_ngram_vocab_size_divisible_by", "ple_conv_kernel_size")

# The reference's class default for the n-gram multipliers (absent from config.json).
_NGRAM_SEED = 1234

LOOP_ARCHITECTURE = "LoopedQwen4ExpAdapter"


def _nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name}: expected a nonnegative integer")
    return value


def latent_moe_config(raw: dict) -> dict | None:
    """The optional `latent_moe` object of a text config: the latent width, the projection groups
    per layer, and which of the two optional operands the artifact stores (the per-expert output
    multipliers of an NVFP4 release, the per-layer input column scale of a Q3_K release)."""

    latent = raw.get("latent_moe")
    if latent is None:
        return None
    keys = {"width", "groups", "expert_scales", "column_scale"}
    if not isinstance(latent, dict) or set(latent) != keys:
        raise ValueError(f"text.latent_moe must hold exactly {sorted(keys)}")
    for key in ("expert_scales", "column_scale"):
        if type(latent[key]) is not bool:
            raise ValueError(f"text.latent_moe.{key} must be boolean")
    width = _positive(latent["width"], "text.latent_moe.width")
    groups = _positive(latent["groups"], "text.latent_moe.groups")
    # Every latent activation is quantized in whole q8_1 blocks of 32 values.
    if width % 32:
        raise ValueError("text.latent_moe.width must be a whole number of 32-value blocks")
    return {"width": width, "groups": groups, "expert_scales": latent["expert_scales"],
            "column_scale": latent["column_scale"]}


def _mixers(names):
    """A config's `layer_types` with this family's names of the mixers."""
    if not isinstance(names, list):
        return names
    return [_MIXER_NAMES.get(name, name) if isinstance(name, str) else name for name in names]


def is_dense(source: dict) -> bool:
    """Whether a checkpoint config is dense Qwen4's (rather than Qwen3.8-Flash-Next's)."""
    architectures = source.get("architectures")
    return (isinstance(architectures, list) and len(architectures) == 1
            and architectures[0] in _DENSE_ARCHITECTURES)


def has_ple(source: dict) -> bool:
    """Whether the checkpoint's text model injects the hashed n-gram embedding into any block
    (always for Qwen3.8-Flash-Next, never for dense Qwen4)."""
    return bool(source.get("text_config", source).get("ple_layer_ids"))


def text_config(source: dict) -> dict:
    architectures = source.get("architectures")
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or architectures[0] not in _ARCHITECTURES
    ):
        raise ValueError(f"unsupported Qwen4 architecture {architectures!r}")
    dense = is_dense(source)
    raw = source.get("text_config", source)
    if dense:
        _fixed(raw, "model_type", "qwen4_text", "text")
    elif "model_type" in raw and raw["model_type"] not in _EXP_MODEL_TYPES:
        raise ValueError(f"text.model_type: expected one of {_EXP_MODEL_TYPES!r}, got "
                         f"{raw['model_type']!r}")
    _fixed(raw, "hidden_act", "silu", "text")
    _fixed(raw, "attention_bias", False, "text")
    _fixed(raw, "mamba_ssm_dtype", "float32", "text")
    _fixed(raw, "indexer_kv_heads", 1, "text")
    # transformers' Qwen4 gates the Gated DeltaNet output with output_gate_type, or with
    # hidden_act (SiLU) where the config leaves it out or null.
    gate = raw.get("output_gate_type") or "silu"
    if gate not in ("sigmoid", "silu"):
        raise ValueError(f"text.output_gate_type: expected 'sigmoid' or 'silu', got {gate!r}")
    ple = has_ple(source)
    if dense:
        _fixed(raw, "attn_output_gate", True, "text")
        for key in _MOE_FIELDS:
            if raw.get(key) is not None:
                raise ValueError(f"text.{key}: dense Qwen4 has no MoE")
        kinds = raw.get("mlp_layer_types")
        if kinds is not None and (not isinstance(kinds, list)
                                  or any(kind != "dense" for kind in kinds)):
            raise ValueError("text.mlp_layer_types: dense Qwen4 has dense MLPs only")
        # transformers' Qwen4 has no PLE: its text config drops these fields.
        for key in ("ple_layer_ids",) + _PLE_FIELDS + ("seed",):
            if raw.get(key) not in (None, []):
                raise ValueError(f"text.{key}: dense Qwen4 has no PLE")
        result = {"architectures": ["Qwen4ForCausalLM"], "model_type": "qwen4_text"}
        keys = ("intermediate_size",)
    else:
        result = {"architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp_text"}
        keys = ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
                "shared_expert_intermediate_size") + (_PLE_FIELDS if ple else ())
    for key in (
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "max_position_embeddings",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_num_key_heads",
        "linear_key_head_dim",
        "linear_num_value_heads",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "hc_count",
        "hc_lowrank",
        "indexer_n_heads",
        "indexer_head_dim",
        "indexer_compress_ratio",
        "indexer_budget",
    ) + keys:
        result[key] = _positive(raw.get(key), "text." + key)
    tied = raw.get("tie_word_embeddings", source.get("tie_word_embeddings", False))
    if type(tied) is not bool:
        raise ValueError("text.tie_word_embeddings must be boolean")
    result["tie_word_embeddings"] = tied
    flags = (("fp32_direct", False), ("norm_unit_offset", True), ("hc_prefill_inject", False),
             ("gdn_a_is_log", True)) + ((("expert_output_scales", False),
                                         ("expert_rotation", False),
                                         ("shared_expert_rotation", False)) if not dense else ())
    for key, default in flags:
        if key in raw:
            if type(raw[key]) is not bool:
                raise ValueError(f"text.{key} must be boolean")
            result[key] = raw[key]
    if raw.get("expert_rotation_block") is not None:
        if raw["expert_rotation_block"] not in (128, 512) or not result.get("expert_rotation"):
            raise ValueError("text.expert_rotation_block must be 128 or 512 with expert_rotation")
        result["expert_rotation_block"] = raw["expert_rotation_block"]
    result["gdn_gate_silu"] = gate == "silu"
    result["rms_norm_eps"] = _f32(raw.get("rms_norm_eps", 1e-6), "text.rms_norm_eps")
    result["eos_token_id"] = _nonnegative(raw.get("eos_token_id"), "text.eos_token_id")
    if result["eos_token_id"] >= result["vocab_size"]:
        raise ValueError("text.eos_token_id exceeds the vocabulary")
    if ple:
        result["ngram_seed"] = _nonnegative(raw.get("seed", _NGRAM_SEED), "text.seed")

    layers = _mixers(raw.get("layer_types"))
    if layers is None:
        # transformers' Qwen4ExpConfig derives the blocks from the interval when the list is absent.
        interval = _positive(raw.get("full_attention_interval", 4), "text.full_attention_interval")
        layers = ["linear_attention" if (i + 1) % interval else "full_attention"
                  for i in range(result["num_hidden_layers"])]
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(k not in ("full_attention", "linear_attention") for k in layers)
    ):
        raise ValueError("text.layer_types must describe every block")
    result["layer_types"] = list(layers)

    rope = _rope_source(raw, "text", yarn=True)
    _fixed(rope, "mrope_interleaved", True, "text.rope_parameters")
    factor = _f32(rope.get("partial_rotary_factor", raw.get("partial_rotary_factor")),
                  "partial_rotary_factor")
    sections = rope.get("mrope_section")
    if dense and sections is None:
        # A text-only config rotates one position axis: every pair on the first section, which
        # the interleaved MRoPE of text positions (equal on all three axes) computes the same way.
        pairs = result["head_dim"] * factor / 2
        if pairs != int(pairs):
            raise ValueError("partial_rotary_factor must rotate whole pairs of the head")
        sections = [int(pairs), 0, 0]
    if (
        not isinstance(sections, list)
        or len(sections) != 3
        or any(type(v) is not int or v < 0 for v in sections)
    ):
        raise ValueError("mrope_section must contain three nonnegative integers")
    result["rope_parameters"] = {
        "rope_theta": _f32(rope.get("rope_theta", raw.get("rope_theta")), "rope_theta"),
        "partial_rotary_factor": factor,
        "mrope_section": list(sections),
    }
    result["max_position_embeddings"], yarn = _yarn_window(
        rope, result["max_position_embeddings"], "text.rope_parameters")
    if yarn is not None:
        result["rope_parameters"]["yarn_factor"] = yarn

    # ple_layer_ids is one-indexed in the checkpoint ([2] is the second block); the artifact
    # stores zero-based block indices. An MoE without PLE names none (transformers still saves
    # the PLE fields' defaults, which then mean nothing and are left out).
    ple_ids = raw.get("ple_layer_ids") or []
    if not isinstance(ple_ids, list):
        raise ValueError("text.ple_layer_ids must list blocks")
    blocks = []
    for value in ple_ids:
        index = _positive(value, "text.ple_layer_ids") - 1
        if index >= result["num_hidden_layers"] or layers[index] != "linear_attention":
            raise ValueError("text.ple_layer_ids must name Gated DeltaNet blocks")
        blocks.append(index)
    if blocks != sorted(set(blocks)):
        raise ValueError("text.ple_layer_ids must be increasing")
    result["ple_layers"] = blocks

    if result["indexer_budget"] % result["indexer_compress_ratio"]:
        raise ValueError("text.indexer_budget must be a whole number of compressed blocks")
    if ple and result["ple_embed_dim"] % ((result["ngram_size"] - 1) * result["heads_per_ngram"]):
        raise ValueError("text.ple_embed_dim must divide among the n-gram heads")
    if dense:
        return result
    if result["num_experts_per_tok"] > result["num_experts"]:
        raise ValueError("selected experts exceed expert count")
    latent = latent_moe_config(raw)
    if latent is not None:
        if result.get("expert_output_scales", False):
            raise ValueError("text.expert_output_scales requires ordinary, not latent experts")
        if latent["groups"] > result["num_experts"]:
            raise ValueError("text.latent_moe.groups exceeds the expert count")
        result["latent_moe"] = latent
    return result


def mtp_config(source: dict) -> dict:
    """The `mtp` component's config: the MTP block is one sparse-attention layer with the text
    model's geometry, its own MoE and final mixer, sharing the token embedding and the head. Its
    expert count is the text model's unless the block keeps more (an expert-pruned model with the
    full model's MTP block): `text_config.mtp.num_experts`, which with_mtp_expert_count sets from an
    MTP GGUF. Dense Qwen4's block has a SwiGLU MLP, `text_config.mtp.intermediate_size` wide or
    as wide as the text model's."""

    raw = source.get("text_config", source)
    _fixed(raw, "mtp_num_hidden_layers", 1, "text")
    _fixed(raw, "mtp_use_dedicated_embeddings", False, "text")
    mtp = raw.get("mtp")
    if not isinstance(mtp, dict):
        raise ValueError("text.mtp must describe the MTP block")
    _fixed(mtp, "num_hidden_layers", 1, "text.mtp")
    _fixed(mtp, "hybrid", True, "text.mtp")
    if _mixers(mtp.get("layer_types")) != ["full_attention"]:
        raise ValueError("text.mtp.layer_types: expected ['full_attention'], got "
                         f"{mtp.get('layer_types')!r}")
    if is_dense(source):
        if mtp.get("num_experts") is not None:
            raise ValueError("text.mtp.num_experts: dense Qwen4's MTP block has no MoE")
        middle = _positive(mtp.get("intermediate_size", raw.get("intermediate_size")),
                           "text.mtp.intermediate_size")
        return {
            "architectures": ["Qwen4MTP"],
            "rope_theta": _f32(mtp.get("rope_theta"), "text.mtp.rope_theta"),
            "intermediate_size": middle,
        }
    experts = _positive(mtp.get("num_experts", raw.get("num_experts")), "text.mtp.num_experts")
    if experts < _positive(raw.get("num_experts_per_tok"), "text.num_experts_per_tok"):
        raise ValueError("text.mtp.num_experts is below the experts each token selects")
    return {
        "architectures": ["Qwen4ExpMTP"],
        "rope_theta": _f32(mtp.get("rope_theta"), "text.mtp.rope_theta"),
        "num_experts": experts,
    }


# --- logical parameters ---------------------------------------------------------------------------
# Names follow the Qwen3.5 adapter's where the mathematics is shared (attention, Gated DeltaNet,
# MoE); hyper-connections, the indexer and PLE add their own. The n-gram table is the `ngram`
# component's one parameter, stored with the model or in a table artifact of its own (see the
# plan's section 2.5).

def _hyper_connection(builder, prefix, source_prefix, store, config, *, inject):
    width = config["hc_count"] * config["hidden_size"]
    lowrank = config["hc_lowrank"]
    builder.add(prefix + "norm", store, source_prefix + "hc_norm.weight", (width,))
    builder.add(prefix + "down", store, source_prefix + "input_mix_weight_down.weight",
                (lowrank, width), inputs=(prefix + "normalized",))
    builder.add(prefix + "up", store, source_prefix + "input_mix_weight_up.weight",
                (width, lowrank), inputs=(prefix + "low",))
    if inject:
        builder.add(prefix + "inject", store, source_prefix + "block_inject_weight.weight",
                    (config["hc_count"], width), inputs=(prefix + "normalized",))
        if config.get("hc_prefill_inject", False):
            builder.add(prefix + "prefill_inject", store, source_prefix + "block_inject_weight.weight",
                        (config["hc_count"], width), inputs=(prefix + "normalized",))


def _indexer(builder, prefix, source_prefix, store, config):
    h = config["hidden_size"]
    heads, dim = config["indexer_n_heads"], config["indexer_head_dim"]
    source = source_prefix + "self_attn.indexer."
    for role, start, count in (("query", 0, heads * dim), ("key", heads * dim, dim)):
        builder.add(prefix + "indexer/" + role, store, source + "index_qk_proj.weight",
                    (count, h), source_shape=((heads + 1) * dim, h),
                    rows=((start, start + count),), inputs=(prefix + "mixer_input",))
    for role, field in (("query_norm", "q_layernorm"), ("key_norm", "k_layernorm")):
        builder.add(prefix + "indexer/" + role, store, source + field + ".weight", (dim,))
    builder.group(prefix + "indexer/query", prefix + "indexer/key")


def _ple(builder, prefix, source_prefix, store, config):
    h, hc = config["hidden_size"], config["hc_count"]
    taps = config["ple_conv_kernel_size"]
    source = source_prefix + "ple."
    builder.add(prefix + "ple/key", store, source + "key_proj.weight",
                (hc * h, config["ple_embed_dim"]), inputs=(prefix + "ple/embedding",))
    builder.add(prefix + "ple/value", store, source + "value_proj.weight",
                (h, config["ple_embed_dim"]), inputs=(prefix + "ple/embedding",))
    builder.group(prefix + "ple/key", prefix + "ple/value")
    for role in ("norm_key", "norm_query", "norm_conv"):
        builder.add(prefix + "ple/" + role, store, source + role + ".weight", (hc * h,))
    # Each channel's taps stay contiguous, oldest first, as ple_inject reads them.
    builder.add(prefix + "ple/convolution", store, source + "conv1d.weight",
                (hc * h, taps), source_shape=(hc * h, 1, taps))


def _latent_moe(builder, prefix, source_prefix, store, config):
    """A latent MoE's parameters: the router and the shared expert as in the plain MoE, the two
    projections, the experts' group labels, the optional scales, and experts whose gate and up rows
    read `latent.width` values and whose down rows write them. No checkpoint names these tensors;
    a recipe supplies every source (tools/convert/edge0.py)."""

    from .model import Parameter
    from .sources.logical import LogicalSource

    latent = config["latent_moe"]
    h, experts, middle = (config["hidden_size"], config["num_experts"],
                          config["moe_intermediate_size"])
    width, groups = latent["width"], latent["groups"]
    builder.moe(prefix, source_prefix, store, config, routed=False)
    p = prefix + "moe/"

    def add(name, shape, inputs=(), direct="bf16"):
        def unavailable(begin, end, name=name):
            raise ValueError(f"{name}: a latent MoE parameter has no checkpoint source")

        builder.model.add(Parameter(name, shape, LogicalSource(shape, name, unavailable), None,
                                    tuple(inputs), direct, residency="text"))

    add(p + "latent/encode", (groups * width, h), (prefix + "ffn_input",))
    add(p + "latent/decode", (groups * h, width), (p + "latent/sum",))
    add(p + "latent/labels", (experts,), direct="int32")
    if latent["expert_scales"]:
        add(p + "latent/expert_scales", (experts, 3), direct="fp32")
    if latent["column_scale"]:
        add(p + "latent/column_scale", (width,), direct="fp32")
    for expert in range(experts):
        e = p + f"experts/{expert}/"
        add(e + "gate", (middle, width), (p + "latent/input",))
        add(e + "up", (middle, width), (p + "latent/input",))
        add(e + "down", (width, middle), (e + "product",))


def ngram_config(source: dict) -> dict:
    """The `ngram` component's config: the table and the hash that addresses it.

    The component carries the constants its rows were written for; the runtime derives them again
    from the text config and refuses a table that disagrees. A recipe adds the rows' `format` and
    the `table_sha256` of their bytes, by which a model stored without its rows names the table
    artifact it reads.
    """
    text = text_config(source)
    heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]
    multipliers, head_vocab = ngram_hash_constants(text)
    offsets = [sum(head_vocab[:h]) for h in range(heads)]
    divisible = text["make_ngram_vocab_size_divisible_by"]
    rows = -(-sum(head_vocab) // divisible) * divisible
    return {
        "architectures": ["Qwen4ExpNgramTable"],
        "model_type": "qwen4_exp_ngram",
        "vocab_size": text["vocab_size"],
        "eos_token_id": text["eos_token_id"],
        "ngram_size": text["ngram_size"],
        "heads_per_ngram": text["heads_per_ngram"],
        "row_width": text["ple_embed_dim"] // heads,
        "rows": rows,
        "multipliers": multipliers,
        "head_vocab": head_vocab,
        "head_offset": offsets,
    }


def _splitmix64(value: int) -> int:
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def ngram_hash_constants(text: dict, ple_layer_index: int = 0) -> tuple[list[int], list[int]]:
    """The reference's multipliers (newest context position first) and per-head table sizes."""

    vocab, order = text["vocab_size"], text["ngram_size"]
    half = ((2**63 - 1) // vocab) // 2
    base_seed = text["ngram_seed"] + 10007 * ple_layer_index
    multipliers = [
        2 * (_splitmix64((base_seed + 0x9E3779B97F4A7C15 * (i + 1)) % (1 << 64)) % half) + 1
        for i in range(order)
    ]
    heads = (order - 1) * text["heads_per_ngram"]
    head_vocab, candidate = [], text["ngram_vocab_size_base"] - 1
    skip = ple_layer_index * heads
    while len(head_vocab) < heads:
        candidate += 1
        if _is_prime(candidate):
            if skip:
                skip -= 1
                continue
            head_vocab.append(candidate)
    return multipliers, head_vocab


def loop_modules(config: dict, kind: str) -> tuple:
    """The modules a loop adapter may update in a layer of `kind`: (logical role, the author's
    module, input width, output width)."""
    h, shared = config["hidden_size"], config["shared_expert_intermediate_size"]
    if kind == "linear_attention":
        kg = config["linear_num_key_heads"] * config["linear_key_head_dim"]
        vg = config["linear_num_value_heads"] * config["linear_value_head_dim"]
        nv = config["linear_num_value_heads"]
        mixer = (("gdn/qkv", "linear_attn.in_proj_qkv", h, 2 * kg + vg),
                 ("gdn/z", "linear_attn.in_proj_z", h, vg),
                 ("gdn/a", "linear_attn.in_proj_a", h, nv),
                 ("gdn/b", "linear_attn.in_proj_b", h, nv),
                 ("gdn/output", "linear_attn.out_proj", vg, h))
    else:
        q = config["num_attention_heads"] * config["head_dim"]
        kv = config["num_key_value_heads"] * config["head_dim"]
        mixer = (("attention/query", "self_attn.q_proj", h, 2 * q),
                 ("attention/key", "self_attn.k_proj", h, kv),
                 ("attention/value", "self_attn.v_proj", h, kv),
                 ("attention/output", "self_attn.o_proj", q, h))
    return mixer + (("moe/router", "mlp.gate", h, config["num_experts"]),
                    ("moe/shared/gate", "mlp.shared_expert.gate_proj", h, shared),
                    ("moe/shared/up", "mlp.shared_expert.up_proj", h, shared),
                    ("moe/shared/down", "mlp.shared_expert.down_proj", shared, h))


def loop_config(adapter, config: dict, offset: int = 0) -> dict:
    """The `loop` component's config for a loop adapter in any published layout
    (tools/convert/loop_adapter.py) over `config`, whose layer i is the adapter's layer
    offset + i (a layer slice's)."""
    if "latent_moe" in config:
        raise ValueError("a loop adapter updates a router of ordinary experts; a latent MoE has none")
    begin, end = adapter.core[0] - offset, adapter.core[1] - offset
    if begin < 0 or adapter.coda_end - offset > config["num_hidden_layers"]:
        raise ValueError("loop adapter core and coda layers lie outside the target's layers")
    if adapter.width != config["hc_count"] * config["hidden_size"]:
        raise ValueError("loop adapter stack width differs from the target's streams x hidden size")
    for layer in sorted(set(adapter.modules) | set(adapter.zero_modules)):
        modules = adapter.modules.get(layer, ())
        kind = config["layer_types"][layer - offset]
        known = {module for _, module, _, _ in loop_modules(config, kind)}
        stored = set(modules) | set(adapter.zero_modules.get(layer, ()))
        if stored - known:
            raise ValueError(f"loop adapter: layer {layer} updates {sorted(stored - known)}, "
                             f"which a {kind} layer lacks")
        if "mlp.gate" in modules:
            experts = adapter.lora(layer, "mlp.gate", "up").shape[0]
            if experts != config["num_experts"]:
                raise ValueError(f"loop adapter: its router update covers {experts} experts, "
                                 f"the target {config['num_experts']}")
    loop = {
        "architectures": [LOOP_ARCHITECTURE],
        "core_layers": [begin, end],
        "coda_lora_layers": adapter.coda_lora_layers,
        "lora_rank": adapter.lora_rank,
        "coda_lora_rank": adapter.coda_lora_rank,
        "router_rank": adapter.router_rank,
        "coda_router_rank": adapter.coda_router_rank,
        "lora_alpha": adapter.lora_alpha,
        "mixer_rank": adapter.mixer_rank,
        "entry_rank": adapter.entry_rank,
        "mixer_layers": [layer - offset for layer in adapter.mixer_layers],
        # core_exit: a mixer reads the previous pass's core exit; layer_tap: its own layer's
        # pre-mixer stack in the previous pass.
        "mixer_source": adapter.mixer_source,
        # reference_rms: the normed state times the anchor's RMS; rms_match: the normed state
        # scaled to the anchor's RMS.
        "entry_scale": adapter.entry_scale,
        "gate_slots": adapter.gate_slots,
        "trained_passes": adapter.trained_passes,
        "max_passes": adapter.max_passes,
        "passes": adapter.passes,
        "loop_cd": {"omega": adapter.cd_omega, "reference": adapter.cd_reference,
                    "rms_match": adapter.cd_rms_match, "scope": adapter.cd_scope},
    }
    if adapter.delta_scale != "raw":
        # rms_match: the entry's and the mixers' low-rank deltas are scaled per stream to the RMS of
        # the value they update and gated through tanh; an adapter without it names no scale.
        loop["delta_scale"] = adapter.delta_scale
    return loop


def _loop(builder, adapter, config, offset):
    """A loop adapter's parameters, FP32 as stored (a version-1 norm as its gain): the entry, the
    mixers and each layer's low-rank updates. Every adapter tensor but a training bridge maps to
    exactly one parameter."""
    from .loop_adapter import Writer, write_entry, write_lora, write_mixer

    width = config["hc_count"] * config["hidden_size"]
    writer = Writer(builder, adapter, layer_offset=offset)
    write_entry(writer, width)
    for layer in range(adapter.core[0], adapter.coda_end):
        if layer in adapter.mixer_layers:
            write_mixer(writer, layer, width)
        for role, module, inputs, outputs in loop_modules(config,
                                                          config["layer_types"][layer - offset]):
            if adapter.rank(layer, module):
                write_lora(writer, layer, module, role, inputs, outputs,
                           query=((config["num_attention_heads"], config["head_dim"])
                                  if role == "attention/query" else None))
    writer.finish()


TOKENIZER_COMPAT = "tokenizer-compat"


def tokenizer_resources(root, overrides, scratch):
    """The text resources' paths: `overrides`, and where the checkpoint's root has no
    `tokenizer.json` but `tokenizer-compat` has one, that folder's tokenizer, its config and its
    chat template (`chat_template.jinja`, or the config's `chat_template` written to `scratch`)."""
    import json
    from pathlib import Path

    root, compat = Path(root), Path(root) / TOKENIZER_COMPAT
    result = dict(overrides)
    if (root / "tokenizer.json").is_file() or not (compat / "tokenizer.json").is_file():
        return result
    for role in ("tokenizer.json", "tokenizer_config.json"):
        result.setdefault(role, compat / role)
    if "chat_template.jinja" not in result:
        if (compat / "chat_template.jinja").is_file():
            result["chat_template.jinja"] = compat / "chat_template.jinja"
        else:
            config = json.loads(Path(result["tokenizer_config.json"]).read_text(encoding="utf-8"))
            template = config.get("chat_template")
            if not isinstance(template, str) or not template:
                raise ValueError(f"{compat}: no chat_template.jinja and no chat_template string in "
                                 "tokenizer_config.json")
            path = Path(scratch) / "chat_template.jinja"
            path.write_text(template, encoding="utf-8", newline="")
            result["chat_template.jinja"] = path
    if (not (root / "generation_config.json").is_file()
            and (compat / "generation_config.json").is_file()):
        result.setdefault("generation_config.json", compat / "generation_config.json")
    return result


def build_model(base, *, components=("text", "ngram"), companions=None, resource_overrides=None,
                layers=None, loop_metadata=None):
    """A Qwen3.8-Flash-Next or dense Qwen4 checkpoint's text component, optionally its Vision
    tower and its MTP block, and its n-gram table (absent from a dense model without PLE).

    The model always describes the table it reads in its `ngram` component; selecting `ngram` also
    stores the table's rows. `text,ngram` is the self-contained model, `text` the model alone (its
    rows come from a table artifact at run time), and `ngram` alone that table artifact; `vision`
    adds the tower to a model and `mtp` the MTP block that drafts for speculative decoding.
    `loop` adds a loop adapter (companions["loop"], its metadata `loop_metadata`) beside `text`,
    or alone forms an overlay the engine attaches to an artifact of the model (--loop-adapter).
    `layers=(begin, end)` selects a zero-based, half-open source layer range for qualification.
    The slice retains the embedding, final mixer and head. A slice without PLE has no table.
    """
    from .model import Model
    from .qwen3_5 import _Builder, vision_config
    from .resources import load_resources
    from .qwen4_exp_ngram import attach_hot_profile
    from pathlib import Path
    import tempfile

    resource_overrides = dict(resource_overrides or {})
    explicit_profile = resource_overrides.pop("ngram.hot", None)

    def add_profile(model):
        path = Path(explicit_profile) if explicit_profile is not None else None
        if path is None and "ngram/table" in model.parameters and (base.root / "ngram.hot").is_file():
            path = base.root / "ngram.hot"
        attach_hot_profile(model, path)

    selected = set(components)
    if len(selected) != len(tuple(components)) or not (
        selected in ({"ngram"}, {"loop"})
        or ("text" in selected and selected <= {"text", "ngram", "vision", "mtp", "loop"})
    ):
        raise ValueError(
            "Qwen3.8-Flash-Next and Qwen4 convert --components text,ngram (the model with its "
            "n-gram table), text (the model alone), ngram (the table alone) or loop (a loop "
            "adapter overlay), with vision, mtp and loop optional beside text"
        )
    if "ngram" in selected and not has_ple(base.config):
        raise ValueError("a model without PLE blocks has no n-gram table: convert --components "
                         "text")
    if "loop" in selected and is_dense(base.config):
        raise ValueError("dense Qwen4 takes no loop adapter: the adapters update a router and a "
                         "shared expert, which its MLP blocks lack")
    adapter = None
    if "loop" in selected:
        from .loop_adapter import read_adapter

        if "loop" not in (companions or {}) or loop_metadata is None:
            raise ValueError("selected loop requires its adapter source and metadata")
        adapter = read_adapter(loop_metadata, companions["loop"])
    if selected == {"ngram"}:
        if layers is not None:
            raise ValueError("--layers requires the text component")
        model = Model({"ngram": {"config": ngram_config(base.config)}})
        _ngram_table(model)
        if resource_overrides:
            raise ValueError("resource overrides have no selected frontend consumer")
        add_profile(model)
        return model
    config = text_config(base.config)
    begin, end = 0, config["num_hidden_layers"]
    if layers is not None:
        if (not isinstance(layers, (tuple, list)) or len(layers) != 2
                or any(type(v) is not int for v in layers)
                or not 0 <= layers[0] < layers[1] <= end):
            raise ValueError(f"--layers requires 0 <= begin < end <= {end} (end excluded)")
        begin, end = layers
    source_layers = tuple(range(begin, end))
    config["num_hidden_layers"] = len(source_layers)
    config["layer_types"] = config["layer_types"][begin:end]
    config["ple_layers"] = [i - begin for i in config["ple_layers"] if begin <= i < end]
    if selected == {"loop"}:
        if resource_overrides:
            raise ValueError("a loop adapter overlay has no frontend resources")
        model = Model({"loop": {"config": loop_config(adapter, config, begin), "target": "text"}},
                      overlay_target=config, source_layers=source_layers)
        _loop(_Builder(model), adapter, config, begin)
        return model
    records = {"text": {"config": config}}
    if "loop" in selected:
        records["loop"] = {"config": loop_config(adapter, config, begin), "target": "text"}
    if config["ple_layers"]:
        records["ngram"] = {"config": ngram_config(base.config)}
    if "vision" in selected:
        if is_dense(base.config) and "mrope_section" not in _rope_source(
                base.config.get("text_config", base.config), "text", yarn=True):
            raise ValueError("a Vision tower needs the checkpoint's mrope_section: the text "
                             "config rotates image positions on three axes")
        records["vision"] = {"config": vision_config(base.config, config), "target": "text"}
    if "mtp" in selected:
        from .sources.safetensors import SafetensorsSource

        mtp_source = (companions or {}).get("mtp", base)
        # GGUF recipes replace these lazy logical sources after building the model.
        # A safetensors subset already has the HF names and supplies them directly.
        mtp_store = mtp_source if isinstance(mtp_source, SafetensorsSource) else base
        mtp_description = mtp_store.config or base.config
        if mtp_store is not base:
            actual = text_config(mtp_description)
            keys = ("hidden_size", "hc_count", "hc_lowrank", "num_attention_heads",
                    "num_key_value_heads", "head_dim", "indexer_n_heads", "indexer_head_dim")
            keys += (() if is_dense(base.config)
                     else ("moe_intermediate_size", "shared_expert_intermediate_size"))
            for key in keys:
                if actual.get(key) != config.get(key):
                    raise ValueError(f"MTP companion {key} differs from the target model")
        records["mtp"] = {"config": mtp_config(mtp_description), "target": "text"}
    with tempfile.TemporaryDirectory() as scratch:
        refs, resources, count, special = load_resources(
            base.root, vocab_size=config["vocab_size"],
            vision_config=records["vision"]["config"] if "vision" in selected else None,
            overrides=tokenizer_resources(base.root, resource_overrides, scratch))
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    model = Model(records, resources=resources, token_count=count, special_token_ids=special,
                  source_layers=source_layers)
    builder = _Builder(model)
    h, vocab = config["hidden_size"], config["vocab_size"]
    prefix = "model.language_model."
    builder.add("text/token_embedding", base, prefix + "embed_tokens.weight", (vocab, h))
    head = prefix + "embed_tokens.weight" if config["tie_word_embeddings"] else "lm_head.weight"
    # The MTP block reads the head with its own final mixer's output.
    head_inputs = ("text/final_hidden",) + (("mtp/final_hidden",) if "mtp" in selected else ())
    builder.add("text/output_head", base, head, (vocab, h), inputs=head_inputs)
    _hyper_connection(builder, "text/final_mixer/", prefix + "hyper_connection_mixer.", base,
                      config, inject=False)
    for i, kind in enumerate(config["layer_types"]):
        p, sp = f"text/layers/{i}/", prefix + f"layers.{source_layers[i]}."
        _hyper_connection(builder, p + "attn_hc/", sp + "attn_hyper_connection.", base, config,
                          inject=True)
        _hyper_connection(builder, p + "mlp_hc/", sp + "mlp_hyper_connection.", base, config,
                          inject=True)
        if kind == "full_attention":
            builder.attention(p, sp, base, config)
            _indexer(builder, p, sp, base, config)
        else:
            builder.gdn(p, sp, base, config)
            if not config.get("gdn_a_is_log", True):
                from dataclasses import replace
                parameter = model.parameters.pop(p + "gdn/a_log")
                model.add(replace(parameter, name=p + "gdn/decay"))
        if config["model_type"] == "qwen4_text":
            builder.dense(p, sp, base, h, config["intermediate_size"])
        elif "latent_moe" in config:
            _latent_moe(builder, p, sp, base, config)
        else:
            builder.moe(p, sp, base, config)
            if config.get("expert_output_scales", False):
                from .model import Parameter
                from .sources.logical import LogicalSource
                name, shape = p + "moe/expert_scales", (config["num_experts"], 3)
                def unavailable(begin, end, name=name):
                    raise ValueError(f"{name}: the recipe must supply stored expert scales")
                model.add(Parameter(name, shape, LogicalSource(shape, name, unavailable), None,
                                    (), "fp32", residency="text"))
            if config.get("expert_rotation", False):
                from .model import Parameter
                from .sources.logical import LogicalSource
                for role, width in (("input_signs", h),
                                    ("middle_signs", config["moe_intermediate_size"])):
                    name = p + "moe/" + role
                    def unavailable(begin, end, name=name):
                        raise ValueError(f"{name}: the recipe must supply the rotation's signs")
                    model.add(Parameter(name, (width,), LogicalSource((width,), name, unavailable),
                                        None, (), "fp32", residency="text"))
        if i in config["ple_layers"]:
            _ple(builder, p, sp, base, config)
    if "vision" in selected:
        builder.vision(base, records["vision"]["config"], h)
    if "mtp" in selected:
        _mtp(builder, mtp_store, config, records["mtp"]["config"])
    if "ngram" in selected and "ngram" in records:
        _ngram_table(model)
    if "loop" in selected:
        _loop(builder, adapter, config, begin)
    if config.get("fp32_direct", False):
        from dataclasses import replace
        for name, parameter in model.parameters.items():
            role = name.rsplit("/", 1)[-1]
            if name.startswith(("text/", "mtp/")) and ("norm" in role or role == "convolution"):
                model.parameters[name] = replace(parameter, direct_format="fp32")
    add_profile(model)
    return model


def _mtp(builder, store, config, mtp):
    """The MTP block (vLLM Qwen4ExpMultiTokenPredictor): the token's embedding and the target's
    pre-mixer stack, each normalised and projected (the stack one stream at a time, by one shared
    matrix), start a stack that one sparse-attention layer advances; its own final mixer feeds the
    shared head. `pre_fc_norm_hidden` normalises all four streams of a position at once. Dense
    Qwen4's layer has a SwiGLU MLP (`mtp.layers.0.mlp.*`) in place of the MoE."""

    h, width = config["hidden_size"], config["hc_count"] * config["hidden_size"]
    p, sp = "mtp/", "mtp."
    builder.add(p + "embedding_norm", store, sp + "pre_fc_norm_embedding.weight", (h,))
    builder.add(p + "hidden_norm", store, sp + "pre_fc_norm_hidden.weight", (width,))
    builder.add(p + "fc_embedding", store, sp + "fc_embedding.weight", (h, h),
                inputs=(p + "embedding_normalized",))
    builder.add(p + "fc_hidden", store, sp + "fc_hidden.weight", (h, h),
                inputs=(p + "hidden_normalized",))
    layer, source = p + "layer/", sp + "layers.0."
    _hyper_connection(builder, layer + "attn_hc/", source + "attn_hyper_connection.", store,
                      config, inject=True)
    _hyper_connection(builder, layer + "mlp_hc/", source + "mlp_hyper_connection.", store,
                      config, inject=True)
    builder.attention(layer, source, store, config)
    _indexer(builder, layer, source, store, config)
    if "intermediate_size" in mtp:
        builder.dense(layer, source, store, h, mtp["intermediate_size"])
    else:
        builder.moe(layer, source, store, {**config, "num_experts": mtp["num_experts"]})
    _hyper_connection(builder, p + "final_mixer/", sp + "hyper_connection_mixer.", store, config,
                      inject=False)


def _ngram_table(model):
    from .model import Parameter
    from .sources.logical import LogicalSource

    config = model.components["ngram"]["config"]
    shape = (config["rows"], config["row_width"])

    def unavailable(begin, end):
        raise ValueError("the n-gram table has no default source: provide --source ngram")

    model.add(Parameter("ngram/table", shape, LogicalSource(shape, "ngram", unavailable),
                        residency="ngram"))
