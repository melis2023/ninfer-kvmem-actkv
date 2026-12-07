"""Compare the FP64 reference (tools/reference/qwen4_exp.py) with transformers' Qwen4 and Qwen4 MoE
on tiny random checkpoints that transformers itself writes, and convert their configs.

transformers implements both models since its pull request 51678 (merged 2026-12-03, 5.26
development builds). Each checkpoint has four layers of hidden 64 (three Gated DeltaNet layers and
one sparse-attention layer whose indexer keeps 8 positions), random weights that BF16 represents,
stored as BF16, and the tokenizer files of a Qwen3.5-frontend model. The dense model has no PLE; one
MoE has PLE on layer 2, the other none. transformers and the reference run in FP64 on a prompt of
random tokens with one end-of-sequence token inside, which cuts the n-gram contexts after it.

    python3.11 -m tools.reference.qwen4_transformers --out DIR --tokenizer DIR \
        [--gate sigmoid|silu|unset] [--tokens 40]

`--gate` sets `output_gate_type` (`unset` leaves it out: transformers then gates the Gated DeltaNet
output with `hidden_act`, SiLU). The exit status is 1 if a model's logits differ by more than 1e-4
relative L2 or a top-1 token differs.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tools.convert.qwen4_exp import text_config
from tools.reference import qwen4_exp as reference

EOS = 248044
KINDS = ("dense", "moe", "moe_without_ple")


def tiny_text(kind: str, gate: str) -> dict:
    text = {
        "vocab_size": 248320,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 32,
        "indexer_n_heads": 3,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 96,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "rms_norm_eps": 1e-6,
        "eos_token_id": EOS,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1e7,
                            "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10],
                            "mrope_interleaved": True},
    }
    if gate != "unset":
        text["output_gate_type"] = gate
    if kind == "dense":
        text["intermediate_size"] = 96
    else:
        text.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
                    shared_expert_intermediate_size=32)
    if kind == "moe":
        text.update(ple_layer_ids=[2], ple_embed_dim=64, ngram_size=3, heads_per_ngram=8,
                    ngram_vocab_size_base=500, make_ngram_vocab_size_divisible_by=8,
                    split_ngram_parts=4)
    return text


def tiny_vision() -> dict:
    return {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
            "out_hidden_size": 64, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "num_position_embeddings": 64}


def randomize(model: torch.nn.Module, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.01, 4, generator=generator).log())
            elif name.endswith("dt_bias"):
                p.copy_(torch.rand(p.shape, generator=generator))
            elif p.ndim == 1:
                p.copy_(0.2 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(torch.randn(p.shape, generator=generator) / max(p.shape[-1], 1) ** 0.5)
            # Values BF16 represents, so the BF16 checkpoint holds the model transformers runs.
            p.copy_(p.to(torch.bfloat16).to(p.dtype))


def write(kind: str, gate: str, out: Path, tokenizer: Path) -> torch.nn.Module:
    import transformers

    dense = kind == "dense"
    config = (transformers.Qwen4Config if dense else transformers.Qwen4MoeConfig)(
        text_config=tiny_text(kind, gate), vision_config=tiny_vision())
    model_class = (transformers.Qwen4ForConditionalGeneration if dense
                   else transformers.Qwen4MoeForConditionalGeneration)
    torch.manual_seed(0)
    # Eager attention and experts: transformers' grouped expert products take no FP64.
    model = model_class._from_config(config, attn_implementation="eager",
                                     experts_implementation="eager")
    randomize(model, KINDS.index(kind) + 1)
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    weight_map = {}
    for path in sorted(out.glob("*.safetensors")):
        tensors = load_file(str(path))
        save_file({k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v
                   for k, v in tensors.items()}, str(path), metadata={"format": "pt"})
        with safe_open(str(path), framework="pt") as handle:
            weight_map.update({name: path.name for name in handle.keys()})
    index = out / "model.safetensors.index.json"
    if not index.exists():
        index.write_text(json.dumps({"weight_map": weight_map}))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(tokenizer / name, out / name)
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="a Qwen3.5-frontend model directory's tokenizer files")
    parser.add_argument("--gate", default="sigmoid", choices=("sigmoid", "silu", "unset"))
    parser.add_argument("--tokens", type=int, default=40)
    args = parser.parse_args()
    if args.tokens < 18:
        parser.error("--tokens: at least 18 (the end-of-sequence token sits at position 17)")

    tokens = torch.randint(8, 248000, (args.tokens,),
                           generator=torch.Generator().manual_seed(3)).tolist()
    tokens[17] = EOS
    status = 0
    for kind in KINDS:
        directory = args.out / f"{kind}-{args.gate}"
        model = write(kind, args.gate, directory, args.tokenizer).to(torch.float64)
        with torch.no_grad():
            expected = model(input_ids=torch.tensor([tokens])).logits[0].to(torch.float64)
        checkpoint = reference.Checkpoint(directory)
        layers = range(int(checkpoint.config["num_hidden_layers"]))
        logits = reference.forward(checkpoint, tokens, layers, True)["logits"]
        relative = float((logits - expected).norm() / expected.norm())
        agree = int((logits.argmax(-1) == expected.argmax(-1)).sum())
        saved = json.loads((directory / "config.json").read_text())
        converted = text_config(saved)
        print(f"{kind}, output_gate_type {saved['text_config'].get('output_gate_type')!r}: "
              f"logits relative L2 {relative:.3e}, max |diff| "
              f"{float((logits - expected).abs().max()):.3e}, top-1 equal at {agree} of "
              f"{len(tokens)}; converted {converted['architectures'][0]}, gdn_gate_silu "
              f"{converted['gdn_gate_silu']}, ple_layers {converted['ple_layers']}")
        if relative > 1e-4 or agree != len(tokens):
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
