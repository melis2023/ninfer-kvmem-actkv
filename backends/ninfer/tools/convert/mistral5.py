"""Mistral 5 Nano and Flash. Convert the consolidated Mistral checkpoint and its Tekken v15
vocabulary (`mistral5_mxfp4`), or a llama.cpp GGUF of the text model (`mistral5_gguf`):

    python -m tools.convert --model FOLDER --recipe mistral5_gguf \\
        --source gguf=NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \\
        --source mtp=mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \\
        --source mmproj=mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --out nano-iq3_s.ninfer

FOLDER holds the release's params.json and tekken.json; its weights are not read. The GGUF's block
matrices and routed experts stay as stored, block for block, but for the order of the mixers' key,
value and beta rows, which the engine takes head by head. The MTP block and the vision tower come
from their own GGUFs and are left out without them."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import torch

from tools.artifact.formats import BF16_C12_G256, GGUF_FORMATS_BY_TYPE
from tools.artifact.layouts import COLUMN_TILES_M64_V1

from .coded_bf16 import coded_bf16_source, coded_format
from .gguf_blocks import (block_format, block_source, dequantize_mxfp4, dequantize_q4_0,
                          matrix_source, quantize_q4_0)
from .methods import import_encoded
from .model import Model, Parameter
from .sources.gguf import TYPE_BF16, GGUFFile
from .sources.logical import EncodedRows, LogicalSource, array_source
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


def frame(root: Path, components=("text", "vision", "mtp")) -> tuple[dict, Model]:
    """The release's params.json, checked, and the model of `components` without its weights."""
    config = json.loads((root / "params.json").read_text())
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
    tekken = json.loads((root / "tekken.json").read_bytes())
    resources = tekken_resources(tekken, vocab)
    refs = {role: "resource/text/" + role for role in resources}
    text = {**config, "architectures": ["Mistral5ForCausalLM"], "model_type": "mistral5",
            "hidden_size": config["dim"], "num_hidden_layers": len(pattern)}
    parts = {"text": {"config": text, "resources": refs},
             "vision": {"config": text.pop("vision_encoder"), "resources": {}},
             "mtp": {"config": text.pop("mtp"), "resources": {}}}
    model = Model({name: parts[name] for name in parts if name in components},
                  resources={refs[k]: v for k, v in resources.items()},
                  token_count=vocab, special_token_ids=tuple(range(1000)))
    return config, model


def build_model(store: SafetensorsSource) -> Model:
    config, model = frame(store.root)
    pattern, moe = config["hybrid_layer_pattern"], config["moe"]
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
    add_draft_head(model)
    return model


def add_draft_head(model: Model) -> None:
    head = draft_head(model.parameters["text/output/weight"].source)
    model.components["text"]["proposal"] = {"domain": "full"}
    model.add(Parameter("proposal/head", head.shape, head, inputs=("mtp/final_hidden",),
                        direct_format="gguf_q4_0", residency="proposal"))


def exact_bf16(values: np.ndarray, label: str) -> LogicalSource:
    """FP32 values that BF16 holds, as its words: llama.cpp writes the release's vectors so."""
    words = np.ascontiguousarray(values, dtype="<f4").view("<u4")
    if np.any(words & 0xFFFF):
        raise ValueError(f"{label}: values that BF16 does not hold")
    return array_source(torch.from_numpy((words >> 16).astype("<u2").view(np.int16)).view(
        torch.bfloat16).reshape(values.shape), label)


def undo(stored: np.ndarray, inverse, function, label: str) -> LogicalSource:
    """The BF16 values whose `function` llama.cpp stored in FP32: the nearest to the `inverse` of
    each, which must give the stored value back. Where FP32 cannot tell neighbours apart, neither
    can the engine, which evaluates the same function in FP32."""
    stored = np.asarray(stored, dtype=np.float32)
    with np.errstate(divide="ignore"):
        exact = np.clip(inverse(stored.astype(np.float64)), -120.0, 120.0)
    values = torch.from_numpy(exact).to(torch.float32).to(torch.bfloat16)
    again = function(values.to(torch.float64).numpy())
    if not np.all(np.abs(again - stored) <= 2 * np.spacing(np.abs(stored))):
        raise ValueError(f"{label}: not a function of the release's BF16 values")
    return array_source(values, label)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def by_heads(heads: int, width: int):
    """The GGUF row of each release row of a mixer's three keys, values or betas: the release goes
    through the reflections of a head, llama.cpp through the heads of a reflection."""
    def select(begin: int, end: int) -> np.ndarray:
        row = np.arange(begin, end, dtype=np.int64)
        head, reflection, at = row // (3 * width), row // width % 3, row % width
        return (reflection * heads + head) * width + at
    return select


class Blocks:
    """The tensors of one GGUF as parameters under the release's names."""

    def __init__(self, model: Model, gguf: GGUFFile, component: str):
        self.model, self.gguf, self.component = model, gguf, component
        self.left = set(gguf.tensors)

    def take(self, tensor: str) -> np.ndarray:
        self.left.discard(tensor)
        return np.asarray(self.gguf.read_direct(tensor))

    def add(self, name: str, source: LogicalSource, format: str = "bf16", residency=None):
        path = self.component + "/" + name.replace(".", "/")
        inputs = (path + "/input",) if residency == "experts" else ()
        self.model.add(Parameter(path, source.shape, source, inputs=inputs, direct_format=format,
                                 residency=residency or self.component))

    def vector(self, name: str, tensor: str, shape: tuple[int, ...]):
        values = self.take(tensor)
        if values.size != int(np.prod(shape)):
            raise ValueError(f"{tensor}: stored {values.shape}, expected {shape}")
        self.add(name, exact_bf16(values.astype(np.float32).reshape(shape), tensor))

    def matrix(self, name: str, tensor: str, shape: tuple[int, int], select=None, residency=None):
        self.left.discard(tensor)
        source = (matrix_source(self.gguf, tensor, shape) if select is None
                  else block_source(self.gguf, tensor, shape, select))
        blocks = source.read_encoded is not None
        if residency == "experts" and not blocks:
            raise ValueError(f"{tensor}: routed experts need ggml blocks")
        self.add(name, source, block_format(self.gguf, tensor) if blocks else "bf16", residency)

    def finish(self):
        if self.left:
            raise ValueError(f"{self.gguf.path}: tensors this recipe does not know: "
                             f"{sorted(self.left)[:8]}")


def gguf_text(model: Model, config: dict, gguf: GGUFFile) -> None:
    pattern, hidden = config["hybrid_layer_pattern"], config["dim"]
    mixers = [i for i, kind in enumerate(pattern) if kind in "M*"]
    check_metadata(config, gguf, len(mixers))
    out = Blocks(model, gguf, "text")
    out.matrix("tok_embeddings.weight", "token_embd.weight", (config["vocab_size"], hidden))
    out.matrix("output.weight", "output.weight", (config["vocab_size"], hidden))
    out.vector("norm.weight", "output_norm.weight", (hidden,))

    def gate(name, tensor, scale=1):
        out.add(name, undo(out.take(tensor), lambda p: logit(np.minimum(p / scale, 1)),
                           lambda x: scale * sigmoid(x), tensor))

    gate("wide_residual_readout.read_logit", "hc_head_read.weight")

    def connection(name, b, short):
        gate(name + "_connection.reader.read_logit", f"{b}hc_{short}_read.weight")
        gate(name + "_connection.writer.write_logit", f"{b}hc_{short}_write.weight", 2)
        # The streams' retention, 0.9 + 0.1 sigmoid(logit), on the diagonal of a 3 x 3 matrix.
        tensor = f"{b}hc_{short}_mix.weight"
        mix = out.take(tensor).reshape(3, 3)
        forget = config["residual"]["wide_residual"]["retention"]["max_forget"]
        if gguf.info(tensor).type_id == TYPE_BF16:
            raise ValueError(f"{gguf.path}: an early llama.cpp conversion, which rounds the "
                             f"streams' retention ({tensor}) to BF16. Take a GGUF that stores it "
                             "in F32")
        if np.any(mix != np.diag(np.diag(mix))):
            raise ValueError(f"{tensor}: the streams mix")
        out.add(name + "_connection.writer.discount.retention_logit",
                undo(np.diag(mix), lambda p: logit(np.clip((p - (1 - forget)) / forget, 0, 1)),
                     lambda x: 1 - forget + forget * sigmoid(x), tensor))
        out.vector(name + "_norm.weight", f"{b}{short}_norm.weight", (hidden,))

    gdp, heads = config["gdp"], config["n_heads"]
    qk, v, gates = gdp["qk_head_dim"], gdp["v_head_dim"], gdp["n_qk_heads"]
    for block, pos in enumerate(mixers):
        b, p = f"blk.{block}.", f"layers.{pos}."
        a = p + "attention."
        connection(p + "attention", b, "attn")
        if pattern[pos] == "M":
            values = gates * v
            keys, thirds = by_heads(gates, qk), by_heads(gates, v)
            out.matrix(a + "wq.weight", b + "attn_q.weight", (gates * qk, hidden))
            out.matrix(a + "wk.weight", b + "attn_k.weight", (3 * gates * qk, hidden), keys)
            out.matrix(a + "wv.weight", b + "attn_v.weight", (3 * values, hidden), thirds)
            out.matrix(a + "wo.weight", b + "attn_output.weight", (hidden, values))
            out.matrix(a + "wo_gate.weight", b + "attn_gate.weight", (values, hidden))
            out.matrix(a + "w_decay.weight", b + "ssm_alpha.weight", (gates, hidden))
            out.matrix(a + "w_beta.weight", b + "ssm_beta.weight", (3 * gates, hidden),
                       by_heads(gates, 1))
            conv = out.take(b + "ssm_conv1d.weight").reshape(-1, gdp["conv_kernel_size"])
            ends = np.cumsum([gates * qk, 3 * gates * qk, 3 * values])
            if len(conv) != ends[-1]:
                raise ValueError(f"{b}ssm_conv1d.weight: {len(conv)} rows, expected {ends[-1]}")
            for name, rows, select in (("q", conv[:ends[0]], None),
                                       ("k", conv[ends[0]:ends[1]], keys),
                                       ("v", conv[ends[1]:], thirds)):
                rows = rows if select is None else rows[select(0, len(rows))]
                out.add(f"{a}{name}_conv1d.weight",
                        exact_bf16(rows.astype(np.float32), f"{b}ssm_conv1d.weight"))
            out.add(a + "decay.A_log", undo(out.take(b + "ssm_a.weight"),
                                            lambda x: np.log(-x), lambda x: -np.exp(x),
                                            b + "ssm_a.weight"))
            out.vector(a + "decay.dt_bias", b + "ssm_dt.bias", (gates,))
            out.vector(a + "o_norm.weight", b + "ssm_norm.weight", (values,))
        else:
            attention(out, config, a, b)
        after = pattern[pos + 1:pos + 2]
        if after == "E":
            gate(p + "shortcut_moe_reader.read_logit", b + "hc_moe_read.weight")
            connection(p + "ffn", b, "ffn")
            experts(out, config, p, b)
        elif after == "-":
            f, wide = f"layers.{pos + 1}.ffn", config["hidden_dim"]
            connection(f, b, "ffn")
            out.matrix(f + ".ffn.w1.weight", b + "ffn_up.weight", (wide, hidden))
            out.matrix(f + ".ffn.w2.weight", b + "ffn_down.weight", (hidden, wide))
    out.finish()


def attention(out: Blocks, config: dict, a: str, b: str) -> None:
    hidden, width, dsa = config["dim"], config["head_dim"], config["dsa"]
    queries, index = config["n_heads"] * width, dsa["head_dim"]
    out.matrix(a + "wq.weight", b + "attn_q.weight", (queries, hidden))
    out.matrix(a + "wk.weight", b + "attn_k.weight", (width, hidden))
    out.matrix(a + "wv.weight", b + "attn_v.weight", (width, hidden))
    out.matrix(a + "wo.weight", b + "attn_output.weight", (hidden, queries))
    out.matrix(a + "indexer.wq_b.weight", b + "indexer.attn_q_b.weight",
               (dsa["n_heads"] * index, hidden))
    out.matrix(a + "indexer.wk.weight", b + "indexer.attn_k.weight", (index, hidden))
    out.matrix(a + "indexer.weights_proj.weight", b + "indexer.proj.weight",
               (dsa["n_heads"], hidden))
    for name, tensor, size in (("q_input_norm", "q_norm", hidden), ("k_norm", "k_norm", index)):
        for part in ("weight", "bias"):
            out.vector(f"{a}indexer.{name}.{part}", f"{b}indexer.{tensor}.{part}", (size,))


def experts(out: Blocks, config: dict, p: str, b: str, shortcut: bool = True) -> None:
    hidden, moe = config["dim"], config["moe"]
    count, latent, width = moe["num_experts"], moe["expert_latent_dim"], moe["expert_hidden_dim"]
    out.matrix(p + "gate.weight", b + "ffn_gate_inp.weight", (count, hidden))
    out.add(p + "router_biases", array_source(torch.from_numpy(
        out.take(b + "exp_probs_b.bias").astype(np.float32).reshape(count)), b + "exp_probs_b.bias"),
        "fp32")
    if shortcut:
        out.vector(p + "shortcut_moe_pre_norm.weight", b + "ffn_pre_exp_norm.weight", (hidden,))
    out.matrix(p + "routed_expert_down_proj.weight", b + "ffn_latent_down.weight", (latent, hidden))
    out.vector(p + "routed_expert_norm.weight", b + "ffn_routed_norm.weight", (latent,))
    out.matrix(p + "routed_expert_up_proj.weight", b + "ffn_latent_up.weight", (hidden, latent))
    out.matrix(p + "shared_experts.w1.weight", b + "ffn_up_shexp.weight", (width, hidden))
    out.matrix(p + "shared_experts.w2.weight", b + "ffn_down_shexp.weight", (hidden, width))
    out.matrix(p + "experts.w1", b + "ffn_up_exps.weight", (count * width, latent),
               residency="experts")
    out.matrix(p + "experts.w2", b + "ffn_down_exps.weight", (count * latent, width),
               residency="experts")


def gguf_mtp(model: Model, config: dict, gguf: GGUFFile) -> None:
    """The MTP block's own GGUF. Its embedding and head repeat the text model's, which the engine
    drafts through."""
    hidden, mixers = config["dim"], sum(kind in "M*" for kind in config["hybrid_layer_pattern"])
    check_metadata(config, gguf, mixers + 1)
    out = Blocks(model, gguf, "mtp")
    out.left -= {"token_embd.weight", "output.weight"}
    b, p = f"blk.{mixers}.", "layers.0."
    out.vector("norm_e.weight", b + "nextn.enorm.weight", (hidden,))
    out.vector("norm_h.weight", b + "nextn.hnorm.weight", (hidden,))
    out.vector("norm.weight", b + "nextn.shared_head_norm.weight", (hidden,))
    out.matrix("linear.weight", b + "nextn.eh_proj.weight", (hidden, 2 * hidden))
    out.vector(p + "attention_norm.weight", b + "attn_norm.weight", (hidden,))
    out.vector(p + "ffn_norm.weight", b + "ffn_norm.weight", (hidden,))
    attention(out, config, p + "attention.", b)
    # Flash's MTP block gives its routed experts the shared expert's input.
    experts(out, config, p, b, config["mtp"].get("shortcut_moe") is True)
    out.finish()


def gguf_vision(model: Model, config: dict, gguf: GGUFFile) -> None:
    vision = config["vision_encoder"]
    expected = {"general.architecture": "clip", "clip.projector_type": "pixtral",
                "clip.vision.embedding_length": vision["hidden_size"],
                "clip.vision.block_count": vision["num_hidden_layers"],
                "clip.vision.projection_dim": config["dim"]}
    found = {key: gguf.kv.get(key) for key in expected}
    if found != expected:
        raise ValueError(f"{gguf.path}: expected Mistral 5's Pixtral projector, found {found}")
    out = Blocks(model, gguf, "vision")
    hidden, wide, patch = vision["hidden_size"], vision["intermediate_size"], vision["patch_size"]
    text = config["dim"]
    # The embedding of the image-break token, which the text model's table holds.
    out.left.discard("v.token_embd.img_break")
    out.vector("vision_encoder.patch_conv.weight", "v.patch_embd.weight",
               (hidden, vision["num_channels"] * patch * patch))
    out.vector("vision_encoder.ln_pre.weight", "v.pre_ln.weight", (hidden,))
    out.vector("pre_mm_projector_norm.weight", "mm.input_norm.weight", (hidden,))
    out.vector("patch_merger.merging_layer.weight", "mm.patch_merger.weight",
               (hidden, hidden * vision["spatial_merge_size"] ** 2))
    values(out, "vision_language_adapter.w_in.weight", "mm.1.weight", (text, hidden))
    values(out, "vision_language_adapter.w_out.weight", "mm.2.weight", (text, text))
    for i in range(vision["num_hidden_layers"]):
        p, b = f"vision_encoder.transformer.layers.{i}.", f"v.blk.{i}."
        out.vector(p + "attention_norm.weight", b + "ln1.weight", (hidden,))
        out.vector(p + "ffn_norm.weight", b + "ln2.weight", (hidden,))
        for name, tensor in (("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"),
                             ("wo", "attn_out")):
            values(out, f"{p}attention.{name}.weight", f"{b}{tensor}.weight", (hidden, hidden))
        for name, tensor, shape in (("w1", "ffn_gate", (wide, hidden)),
                                    ("w3", "ffn_up", (wide, hidden)),
                                    ("w2", "ffn_down", (hidden, wide))):
            values(out, f"{p}feed_forward.{name}.weight", f"{b}{tensor}.weight", shape)
    out.finish()


def values(out: Blocks, name: str, tensor: str, shape: tuple[int, int]) -> None:
    """A matrix of the tower, which the engine reads in BF16."""
    if out.gguf.info(tensor).type_id in GGUF_FORMATS_BY_TYPE:
        raise ValueError(f"{tensor}: the vision tower runs in BF16; pass the BF16 mmproj")
    out.matrix(name, tensor, shape)


def check_metadata(config: dict, gguf: GGUFFile, blocks: int) -> None:
    moe, arch = config["moe"], gguf.kv.get("general.architecture")
    expected = {"block_count": blocks, "embedding_length": config["dim"],
                "vocab_size": config["vocab_size"], "expert_count": moe["num_experts"],
                "expert_used_count": moe["num_experts_per_tok"],
                "moe_latent_size": moe["expert_latent_dim"],
                "attention.head_count": config["n_heads"],
                "attention.indexer.head_count": config["dsa"]["n_heads"],
                "ssm.group_count": config["gdp"]["n_qk_heads"],
                "router_bias_space": moe["router_bias_space"],
                "hyper_connection.count": config["residual"]["wide_residual"]["num_residuals"]}
    found = {key: gguf.kv.get(f"nemochonk.{key}") for key in expected}
    wrong = {key: (found[key], expected[key]) for key in expected if found[key] != expected[key]}
    if arch == "nemochonk" and set(wrong) == {"block_count"} and found["block_count"] == blocks + 1:
        raise ValueError(f"{gguf.path}: the file holds the MTP block behind the text layers; "
                         "llama.cpp's converter leaves it out with --no-mtp and writes it to a file "
                         "of its own with --mtp")
    if arch != "nemochonk" or wrong:
        raise ValueError(f"{gguf.path}: architecture {arch!r} is not this Mistral 5 release's "
                         f"nemochonk (stored, expected): {wrong}")


def build_gguf_model(root: Path, gguf: GGUFFile, mtp: GGUFFile | None = None,
                     mmproj: GGUFFile | None = None) -> Model:
    """The model of a text GGUF beside the release's params.json and tekken.json in `root`."""
    files = {"text": gguf, "mtp": mtp, "vision": mmproj}
    config, model = frame(root, [name for name, file in files.items() if file is not None])
    gguf_text(model, config, gguf)
    if mtp is not None:
        gguf_mtp(model, config, mtp)
        # A head of more than six bits a weight drafts from a Q4_0 copy.
        if gguf.info("output.weight").nbytes * 8 > 6 * config["vocab_size"] * config["dim"]:
            add_draft_head(model)
    if mmproj is not None:
        gguf_vision(model, config, mmproj)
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
    # The kernels of column tiles read MXFP4 alone, and every layer's experts share one layout.
    tiles = all(parameter.direct_format == "gguf_mxfp4" for name, parameter in
                model.parameters.items() if "/experts/" in name)
    for name, parameter in model.parameters.items():
        # Nano's experts leave most inputs of w2 zero, and the engine reads its other columns only.
        # Flash (7168 columns) has no such kernels.
        if tiles and name.endswith("/experts/w2") and parameter.shape[1] == 4096:
            recipe.assign(name, layout=COLUMN_TILES_M64_V1.name)
        if parameter.direct_format.startswith("gguf_") or parameter.direct_format == "mxfp8":
            recipe.assign(name, method=import_encoded)
        elif (CODED.fullmatch(name) and coded_format(parameter.shape[1]) == BF16_C12_G256 and
              (source := coded_bf16_source(parameter.source))):
            recipe.assign(name, format=BF16_C12_G256.name, method=import_encoded, source=source)
