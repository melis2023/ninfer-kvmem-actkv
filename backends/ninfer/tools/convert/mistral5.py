"""Mistral 5 Nano and Flash. Convert the consolidated Mistral checkpoint and its Tekken v15
vocabulary."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import torch

from tools.artifact.formats import BF16_C12_G256

from .coded_bf16 import coded_bf16_source, coded_format
from .gguf_blocks import dequantize_mxfp4, dequantize_q4_0, quantize_q4_0
from .methods import import_encoded
from .model import Model, Parameter
from .sources.logical import EncodedRows, LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source


def pack_mxfp4(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pair lanes j and j+16 in ggml order. Mistral pairs adjacent lanes, low nibble first."""
    if (codes.dtype != np.uint8 or scales.dtype != np.uint8 or codes.ndim != 2 or
            codes.shape[1] % 16 or scales.shape != (len(codes), codes.shape[1] // 16)):
        raise ValueError("MXFP4 requires one exponent per 16 packed bytes in each row")
    if np.any(scales == 255):
        raise ValueError("MXFP4 contains a reserved E8M0 exponent")
    src = codes.reshape(*scales.shape, 16)
    blocks = np.empty((*scales.shape, 17), dtype=np.uint8)
    blocks[..., 0] = scales
    first, last = src[..., :8], src[..., 8:]
    blocks[..., 1::2] = (first & 15) | (last << 4)
    blocks[..., 2::2] = (first >> 4) | (last & 240)
    return blocks.reshape(len(codes), -1)


def expert_bank(store, prefix, projection, count, rows, cols, consumed):
    keys = [(f"{prefix}.experts.{e}.{projection}.weight", f"{prefix}.experts.{e}.{projection}.weight_scale")
            for e in range(count)]
    for codes, scales in keys:
        for key, width in ((codes, cols // 2), (scales, cols // 32)):
            info = store.describe(key)
            if info.shape != (rows, width) or info.dtype != "U8":
                raise ValueError(f"{key} must have shape {(rows, width)} and dtype U8")
            consumed.add(key)

    def encoded(begin, end):
        blocks = np.empty((end - begin, cols // 32 * 17), dtype=np.uint8)
        offset = 0
        while begin < end:
            expert, low = divmod(begin, rows)
            n = min(rows - low, end - begin)
            def read(key, width):
                return store.read_flat(key, low * width, (low + n) * width).numpy().reshape(n, width)
            codes, scales = keys[expert]
            blocks[offset:offset+n] = pack_mxfp4(read(codes, cols // 2), read(scales, cols // 32))
            offset += n
            begin += n
        return EncodedRows("gguf_mxfp4", torch.from_numpy(blocks), torch.empty(0, dtype=torch.float16))

    def values(begin, end):
        a, b = begin // cols, -(-end // cols)
        floats = dequantize_mxfp4(encoded(a, b).codes.numpy()).reshape(-1)
        return torch.from_numpy(floats[begin-a*cols:end-a*cols])

    return LogicalSource((count * rows, cols), prefix, values, encoded)


def mxfp8_rows(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 rows `weight` [n, k] with their FP32 powers of two `scale` [n, k / 32] (`qscale_weight`)
    as MXFP8 codes and E8M0 exponents, as Mistral's inference quantizes them at load: the E4M3 of
    clamp(weight / scale, +-448), rounded to nearest even. Every value they encode is exact in BF16."""
    n, k = weight.shape
    bits = scale.contiguous().view(torch.int32)
    exponent = bits >> 23
    if (weight.dtype != torch.bfloat16 or scale.dtype != torch.float32 or k % 32 or
            scale.shape != (n, k // 32) or torch.any(bits & ~0x7F800000) or
            torch.any((exponent < 1) | (exponent > 246))):
        raise ValueError("MXFP8 rows need BF16 values and positive E8M0 powers of two per 32")
    groups = weight.reshape(n, k // 32, 32).to(torch.float32) / scale.unsqueeze(-1)
    codes = groups.clamp(-448, 448).to(torch.float8_e4m3fn)
    values = codes.to(torch.float32) * scale.unsqueeze(-1)
    if not torch.equal(values.to(torch.bfloat16).to(torch.float32), values):
        raise ValueError("MXFP8 rows encode a value outside BF16")
    return codes.view(torch.uint8).reshape(n, k), exponent.to(torch.uint8)


def mxfp8_source(store, name: str, shape: tuple[int, int]) -> LogicalSource:
    """`name` (BF16) by its `qscale_weight` as MXFP8 rows."""
    weight, scale = tensor_source(store, name, shape), name.removesuffix("weight") + "qscale_weight"
    scales = tensor_source(store, scale, (shape[0], shape[1] // 32))
    cols = shape[1]

    def encoded(begin, end):
        codes, exponents = mxfp8_rows(weight.rows(begin, end), scales.rows(begin, end))
        return EncodedRows("mxfp8", codes, exponents, packed=True)

    def values(begin, end):
        a, b = begin // cols, -(-end // cols)
        codes, exponents = mxfp8_rows(weight.rows(a, b), scales.rows(a, b))
        floats = (codes.view(torch.float8_e4m3fn).to(torch.float32).reshape(b - a, -1, 32) *
                  torch.ldexp(torch.ones(exponents.shape), exponents.to(torch.int32) - 127).unsqueeze(-1))
        return floats.reshape(-1)[begin-a*cols:end-a*cols]

    return LogicalSource(shape, f"mxfp8({weight.label})", values, encoded)


def draft_head(head: LogicalSource) -> LogicalSource:
    """The output head's rows as ggml Q4_0 blocks. The MTP block drafts through them; the target
    verifies with the BF16 head."""
    cols = head.shape[1]

    def encoded(begin, end):
        blocks = quantize_q4_0(head.rows(begin, end).to(torch.float32).numpy())
        return EncodedRows("gguf_q4_0", torch.from_numpy(blocks), torch.empty(0, dtype=torch.float16))

    def values(begin, end):
        a, b = begin // cols, -(-end // cols)
        floats = dequantize_q4_0(encoded(a, b).codes.numpy()).reshape(-1)
        return torch.from_numpy(floats[begin-a*cols:end-a*cols])

    return LogicalSource(head.shape, f"q4_0({head.label})", values, encoded)


def tekken_resources(data: dict, vocab: int):
    cfg = data["config"]
    first = cfg["default_num_special_tokens"]
    if cfg["version"] != "v15" or cfg["default_vocab_size"] != vocab or first != 1000:
        raise ValueError("Mistral 5 requires its Tekken v15 tokenizer")
    # Use the same byte alphabet as the engine's other byte-level BPE models.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escape = iter(range(256, 512))
    chars = [chr(b if b in visible else next(escape)) for b in range(256)]
    ranks = {}
    merges = []
    for row in data["vocab"][:vocab-first]:
        raw = base64.b64decode(row["token_bytes"], validate=True)
        token = "".join(chars[b] for b in raw)
        if row["rank"] != len(ranks) or not token or token in ranks:
            raise ValueError("Tekken requires distinct byte strings in rank order")
        # A rank of the concatenation licenses every split into two lower-ranked bytestrings.
        for j in range(1, len(token)):
            if token[:j] in ranks and token[j:] in ranks:
                merges.append([token[:j], token[j:]])
        ranks[token] = first + row["rank"]
    if len(ranks) + first != vocab or any(c not in ranks for c in chars):
        raise ValueError("Incomplete Tekken vocabulary")
    special = {x["rank"]: x["token_str"] for x in data["special_tokens"]}
    added = [dict(id=i, content=special.get(i, f"<SPECIAL_{i}>"), normalized=False,
                  special=True, single_word=False, lstrip=False, rstrip=False) for i in range(first)]
    tokenizer = dict(model=dict(type="BPE", vocab=ranks, merges=merges, ignore_merges=True),
                     normalizer=None, added_tokens=added, decoder=dict(type="ByteLevel"),
                     pre_tokenizer=dict(type="Sequence", pretokenizers=[
                         dict(type="Split", pattern=dict(Regex=cfg["pattern"]), behavior="Isolated"),
                         dict(type="ByteLevel", add_prefix_space=False, use_regex=False)]))
    controls = dict(bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
                    add_bos_token=False, add_prefix_space=False,
                    added_tokens_decoder={str(x["id"]): {k: v for k, v in x.items() if k != "id"}
                                          for x in added})
    template = Path(__file__).parents[1] / "chat_templates/mistral5.jinja"
    return {"tokenizer.json": json.dumps(tokenizer, ensure_ascii=False).encode(),
            "tokenizer_config.json": json.dumps(controls).encode(),
            "chat_template.jinja": template.read_bytes(),
            "generation_config.json": b'{"bos_token_id":1,"eos_token_id":2,"pad_token_id":11}'}


# The two released geometries: hidden size, sublayers, attention and index heads, GDP heads,
# dense MLP width, expert width and latent width. The engine compiles both.
GEOMETRIES = {"Nano": (3072, 72, 16, 4, 24, 12288, 4096, 768),
              "Flash": (5632, 92, 32, 8, 40, 22528, 7168, 1536)}


def geometry(config: dict) -> str:
    moe, gdp = config["moe"], config["gdp"]
    shape = (config["dim"], config["n_layers"], config["n_heads"], config["dsa"]["n_heads"],
             gdp["n_qk_heads"], config["hidden_dim"], moe["expert_hidden_dim"], moe["expert_latent_dim"])
    name = next((n for n, g in GEOMETRIES.items() if g == shape), None)
    if name is None or gdp["n_v_heads"] != gdp["n_qk_heads"]:
        raise ValueError(f"Expected the Mistral 5 Nano or Flash geometry, not {shape}")
    return name


def build_model(store: SafetensorsSource) -> Model:
    config = json.loads((store.root / "params.json").read_text())
    pattern = config["hybrid_layer_pattern"]
    moe = config["moe"]
    geometry(config)
    if (len(pattern) != config["n_layers"] or
            config["ffn_type"] != "squared_relu" or config["nope"] != "nope" or
            moe["router_bias_space"] not in ("score", "logit") or not moe["shortcut_moe_pos1"] or
            moe["renorm_strategy"] != "NORMALIZED_SIGMOID" or
            not config["converted"]["PackMxfp4RoutedExperts"]):
        raise ValueError("Expected Mistral 5 with sigmoid routing and MXFP4 experts")
    vocab = config["vocab_size"]
    tekken = json.loads((store.root / "tekken.json").read_bytes())
    resources = tekken_resources(tekken, vocab)
    refs = {role: "resource/text/" + role for role in resources}
    text = {**config, "architectures": ["Mistral5ForCausalLM"], "model_type": "mistral5",
            "hidden_size": config["dim"], "num_hidden_layers": len(pattern)}
    model = Model({"text": {"config": text, "resources": refs},
                   "vision": {"config": text.pop("vision_encoder"), "resources": {}},
                   "mtp": {"config": text.pop("mtp"), "resources": {}}},
                  resources={refs[k]: v for k, v in resources.items()},
                  token_count=vocab, special_token_ids=tuple(range(1000)))
    consumed = set()
    for pos in [i-1 for i, kind in enumerate(pattern) if kind == "E"] + [None]:
        if pos is None:
            prefix, target = "mtp_layers.0", "mtp/layers/0"
        else:
            if pos < 0 or pattern[pos] not in "M*":
                raise ValueError("Each MoE must follow a mixer")
            prefix, target = f"layers.{pos}", f"text/layers/{pos}"
        latent, width = moe["expert_latent_dim"], moe["expert_hidden_dim"]
        for projection, rows, cols in (("w1", width, latent), ("w2", latent, width)):
            source = expert_bank(store, prefix, projection, moe["num_experts"], rows, cols, consumed)
            name = f"{target}/experts/{projection}"
            model.add(Parameter(name, source.shape, source, inputs=(name + "/input",),
                                direct_format="gguf_mxfp4", residency="experts"))

    # The matrices the release quantizes to MXFP8 (params.json "quantization"), each with its scales.
    # Flash has no such block: its matrices are BF16.
    quantization = config.get("quantization")
    if quantization and (quantization["qformat_weight"], quantization["qscheme_weight"],
                         quantization["block_size_out"], quantization["block_size_in"],
                         quantization["use_ue8m0_for_qscales"]) != ("fp8_e4m3", "BLOCK", 1, 32, True):
        raise ValueError("Expected MXFP8 weights with one E8M0 scale a row's 32 values")
    scaled = {name.removesuffix("qscale_weight") + "weight" for name in store.weight_map
              if name.endswith(".qscale_weight")}
    if scaled and not quantization:
        raise ValueError("qscale_weight tensors need params.json's quantization block")
    consumed |= {name.removesuffix("weight") + "qscale_weight" for name in scaled}
    for name in sorted(store.weight_map.keys() - consumed):
        info = store.describe(name)
        if ".experts." in name or info.dtype not in ("BF16", "F32"):
            raise ValueError(f"{name}: unexpected {info.dtype} tensor")
        component = ("mtp" if name.startswith("mtp_") else "vision" if name.startswith(
            ("vision_", "patch_merger.", "pre_mm_projector_norm.")) else "text")
        dims = info.shape
        if len(dims) > 2:
            if name != "vision_encoder.patch_conv.weight" or dims != (2048, 3, 14, 14):
                raise ValueError(f"{name}: unexpected shape {dims}")
            dims = (dims[0], int(np.prod(dims[1:])))
        path = component + "/" + name.removeprefix("mtp_").replace(".", "/")
        if name in scaled:
            if info.dtype != "BF16" or len(dims) != 2 or dims[1] % 256:
                raise ValueError(f"{name}: MXFP8 needs BF16 rows of whole 256 columns")
            model.add(Parameter(path, dims, mxfp8_source(store, name, dims),
                                direct_format="mxfp8", residency=component))
            continue
        model.add(Parameter(path, dims, tensor_source(store, name, dims, source_shape=info.shape),
                            direct_format="bf16" if info.dtype == "BF16" else "fp32",
                            residency=component))
    head = draft_head(model.parameters["text/output/weight"].source)
    model.components["text"]["proposal"] = {"domain": "full"}
    model.add(Parameter("proposal/head", head.shape, head, inputs=("mtp/final_hidden",),
                        direct_format="gguf_q4_0", residency="proposal"))
    return model


# The BF16 matrices that the engine reads in 12 bits a value where their blocks allow it: the head
# and the GDP mixers' projections, and in Flash also the MQA, indexer, MLP and shared-expert matrices
# (Nano's are MXFP8).
# The router and the experts' latent projections stay in BF16, which the engine reads faster.
CODED = re.compile(r"(text|mtp)/(output/weight|linear/weight|layers/\d+/("
                   r"attention/(wq|wk|wv|w_decay|w_beta|wo_gate|wo)/weight|"
                   r"attention/indexer/(wq_b|wk|weights_proj)/weight|"
                   r"shared_experts/w[12]/weight|ffn/ffn/w[12]/weight))")


def configure(model, recipe):
    for name, parameter in model.parameters.items():
        if parameter.direct_format in ("gguf_mxfp4", "gguf_q4_0", "mxfp8"):
            recipe.assign(name, method=import_encoded)
        elif (CODED.fullmatch(name) and coded_format(parameter.shape[1]) == BF16_C12_G256 and
              (source := coded_bf16_source(parameter.source))):
            recipe.assign(name, format=BF16_C12_G256.name, method=import_encoded, source=source)
