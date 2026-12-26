from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import hy4_flash
from tools.convert.sources.gguf import TYPE_BF16, TYPE_F8_E4M3, TYPE_F32, GGUFFile, write_gguf
from tools.reference import hy4_flash as hy4_ref

TYPE_Q4_0 = 2
TYPE_Q8_0 = 8

HIDDEN, VOCAB, HC = 256, 512, 4
Q_LORA, KV_LORA, QK_NOPE, QK_ROPE, V_DIM = 128, 64, 32, 32, 64
HEADS_SPARSE, HEADS_SWA = 4, 8
N_IDX_HEAD, N_IDX, KPOOL, IDX_TOPK = 4, 64, 4, 8
WIDTH, EXPERTS, TOP_K, EXP_FF, EXP_LAT = 256, 4, 2, 128, 128
NGRAM_SIZE, HEADS_PER_NGRAM, PLE_HEAD_DIM = 3, 2, 32
N_COLS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM


def _q8_0(rng, rows, cols):
    blocks = rng.integers(0, 256, size=(rows, cols // 32, 34), dtype=np.uint8)
    scales = rng.uniform(0.005, 0.01, size=(rows, cols // 32)).astype(np.float16)
    blocks[:, :, :2] = scales.view(np.uint8).reshape(rows, cols // 32, 2)
    return blocks.reshape(rows, -1)


def _q4_0(rng, rows, cols):
    blocks = rng.integers(0, 256, size=(rows, cols // 32, 18), dtype=np.uint8)
    scales = rng.uniform(0.005, 0.01, size=(rows, cols // 32)).astype(np.float16)
    blocks[:, :, :2] = scales.view(np.uint8).reshape(rows, cols // 32, 2)
    return blocks.reshape(rows, -1)


def _f32(rng, *shape, scale=0.02):
    return rng.normal(0.0, scale, size=shape).astype(np.float32)


def _bf16_u16(rng, *shape, scale=0.02):
    f = rng.normal(0.0, scale, size=shape).astype(np.float32)
    return (f.view(np.uint32) >> 16).astype(np.uint16)


def _hf_config():
    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": {
            "architectures": ["HYV4FlashForCausalLM"],
            "model_type": "hy_v4_flash",
            "hidden_act": "silu",
            "attention_bias": False,
            "use_mla": True,
            "gated_mla": True,
            "learnable_sink": True,
            "enable_ihc": True,
            "sandwich_norm": True,
            "tie_word_embeddings": False,
            "moe_router_use_sigmoid": True,
            "norm_topk_prob": True,
            "hidden_size": HIDDEN,
            "vocab_size": VOCAB,
            "num_hidden_layers": 3,
            "max_position_embeddings": 4096,
            "intermediate_size": WIDTH,
            "num_attention_heads": HEADS_SPARSE,
            "swa_num_attention_heads": HEADS_SWA,
            "q_lora_rank": Q_LORA,
            "kv_lora_rank": KV_LORA,
            "qk_nope_head_dim": QK_NOPE,
            "qk_rope_head_dim": QK_ROPE,
            "v_head_dim": V_DIM,
            "sliding_window": 16,
            "hc_mult": HC,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "rms_norm_eps": 1e-5,
            "n_routed_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": EXP_FF,
            "n_shared_experts": 1,
            "routed_expert_hidden_size": EXP_LAT,
            "routed_scaling_factor": 3.998,
            "swiglu_limit": 10.0,
            "first_k_dense_replace": 1,
            "index_n_heads": N_IDX_HEAD,
            "index_head_dim": N_IDX,
            "index_topk": IDX_TOPK,
            "compressed_indexer_compress_ratio": KPOOL,
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_theta": 10000000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
            # 1-based layer id 2 -> 0-based layer 1
            "engram_layer_ids": [2],
            "engram_max_ngram_size": NGRAM_SIZE,
            "engram_n_head_per_ngram": HEADS_PER_NGRAM,
            "engram_n_embed_per_ngram": HEADS_PER_NGRAM * PLE_HEAD_DIM,
            "engram_pad_id": VOCAB - 3,
            "bos_token_id": VOCAB - 2,
            "eos_token_id": VOCAB - 1,
            "pad_token_id": VOCAB - 3,
        },
    }


def _build_synthetic_release(tmp_path: Path, mixed=False, fp8_table=False, hf_experts=EXPERTS):
    """`mixed`: the routed and the shared experts' up matrices in Q4_0 beside Q8_0 gates.
    `fp8_table`: the Engram table in F8_E4M3. `hf_experts`: the checkpoint's experts a block, of which
    the GGUF keeps EXPERTS."""
    up_type, up_rows = (TYPE_Q4_0, _q4_0) if mixed else (TYPE_Q8_0, _q8_0)
    rng = np.random.default_rng(1234)
    hf = tmp_path / "hf"
    hf.mkdir()
    config = _hf_config()
    config["text_config"]["n_routed_experts"] = hf_experts
    (hf / "config.json").write_text(json.dumps(config))
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    vocab = {chr(c): i for i, c in enumerate(cs)}
    for i in range(256, VOCAB - 5):
        vocab[f"t{i}"] = i
    (hf / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": VOCAB - 5, "content": "<think:opensource>", "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": VOCAB - 4, "content": "</think:opensource>", "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": VOCAB - 3, "content": "<｜hy_pad:opensource｜>", "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": VOCAB - 2, "content": "<｜hy_start:opensource｜>", "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": VOCAB - 1, "content": "<｜hy_end:opensource｜>", "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
    }))
    (hf / "tokenizer_config.json").write_text("{}")
    (hf / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")
    (hf / "generation_config.json").write_text(json.dumps({
        "bos_token_id": VOCAB - 2,
        "eos_token_id": [VOCAB - 1],
        "pad_token_id": VOCAB - 3,
        "temperature": 0.9,
        "top_p": 1.0,
    }))

    primes = [31, 37, 41, 43]
    offsets = [0, 31, 68, 109]
    total_rows = sum(primes)
    token_map = np.arange(VOCAB, dtype=np.int32)
    mult = [10007, 20011, 30013]

    p = hy4_flash.P
    kv1 = {
        "general.architecture": "hy_v4_flash",
        "split.no": 0,
        "split.count": 2,
        p + "block_count": 3,
        p + "embedding_length": HIDDEN,
        p + "feed_forward_length": WIDTH,
        p + "attention.head_count": [HEADS_SPARSE, HEADS_SPARSE, HEADS_SWA],
        p + "attention.head_count_kv": 1,
        p + "attention.q_lora_rank": Q_LORA,
        p + "attention.kv_lora_rank": KV_LORA,
        p + "attention.key_length_mla": QK_NOPE + QK_ROPE,
        p + "attention.value_length_mla": V_DIM,
        p + "attention.sliding_window": 16,
        p + "attention.sliding_window_pattern": [False, False, True],
        p + "rope.dimension_count": QK_ROPE,
        p + "rope.freq_base": 10000000.0,
        p + "rope.freq_base_swa": 10000.0,
        p + "attention.layer_norm_rms_epsilon": 1e-5,
        p + "leading_dense_block_count": 1,
        p + "expert_count": EXPERTS,
        p + "expert_used_count": TOP_K,
        p + "expert_feed_forward_length": EXP_FF,
        p + "expert_shared_count": 1,
        p + "expert_latent_length": EXP_LAT,
        p + "expert_gating_func": 2,
        p + "expert_weights_norm": True,
        p + "expert_weights_scale": 3.998,
        p + "swiglu_clamp_exp": [10.0, 10.0, 10.0],
        p + "hyper_connection.count": HC,
        p + "hyper_connection.epsilon": 1e-6,
        p + "hyper_connection.magnitude": 2.0,
        p + "attention.indexer.head_count": N_IDX_HEAD,
        p + "attention.indexer.key_length": N_IDX,
        p + "attention.indexer.top_k": IDX_TOPK,
        p + "attention.indexer.kpool": KPOOL,
        p + "attention.indexer.kpool_select_tail": True,
        p + "ple.layers": [1],
        p + "ple.ngram_size": NGRAM_SIZE,
        p + "ple.heads_per_ngram": HEADS_PER_NGRAM,
        p + "embedding_length_per_layer_input": PLE_HEAD_DIM,
        p + "ple.layer_multipliers": mult,
        p + "ple.head_offsets": offsets,
        p + "ple.head_vocab_sizes": primes,
        p + "engram.pad_token_id": VOCAB - 3,
        p + "engram.token_map": token_map.tolist(),
    }

    tensors1 = [
        ("token_embd.weight", TYPE_Q8_0, (VOCAB, HIDDEN), _q8_0(rng, VOCAB, HIDDEN)),
        ("output.weight", TYPE_BF16, (VOCAB, HIDDEN), _bf16_u16(rng, VOCAB, HIDDEN)),
        ("output_norm.weight", TYPE_F32, (HIDDEN,), np.ones(HIDDEN, dtype=np.float32)),
        ("output_hc_fn.weight", TYPE_F32, (HC, HC * HIDDEN), _f32(rng, HC, HC * HIDDEN)),
        ("output_hc_base.weight", TYPE_F32, (HC,), _f32(rng, HC)),
        ("output_hc_scale.weight", TYPE_F32, (1,), np.array([0.5], dtype=np.float32)),
    ]
    for i in range(3):
        g = f"blk.{i}."
        nh = HEADS_SWA if i == 2 else HEADS_SPARSE
        tensors1 += [
            (g + "hc_attn_fn.weight", TYPE_F32, (2 * HC, HC * HIDDEN), _f32(rng, 2 * HC, HC * HIDDEN)),
            (g + "hc_attn_base.weight", TYPE_F32, (2 * HC,), _f32(rng, 2 * HC)),
            (g + "hc_attn_scale.weight", TYPE_F32, (2,), np.array([0.5, 0.5], dtype=np.float32)),
            (g + "hc_ffn_fn.weight", TYPE_F32, (2 * HC, HC * HIDDEN), _f32(rng, 2 * HC, HC * HIDDEN)),
            (g + "hc_ffn_base.weight", TYPE_F32, (2 * HC,), _f32(rng, 2 * HC)),
            (g + "hc_ffn_scale.weight", TYPE_F32, (2,), np.array([0.5, 0.5], dtype=np.float32)),
            (g + "attn_norm.weight", TYPE_F32, (HIDDEN,), np.ones(HIDDEN, dtype=np.float32)),
            (g + "post_attention_norm.weight", TYPE_F32, (HIDDEN,), np.ones(HIDDEN, dtype=np.float32)),
            (g + "ffn_norm.weight", TYPE_F32, (HIDDEN,), np.ones(HIDDEN, dtype=np.float32)),
            (g + "post_ffw_norm.weight", TYPE_F32, (HIDDEN,), np.ones(HIDDEN, dtype=np.float32)),
            (g + "attn_q_a.weight", TYPE_Q8_0, (Q_LORA, HIDDEN), _q8_0(rng, Q_LORA, HIDDEN)),
            (g + "attn_q_a_norm.weight", TYPE_F32, (Q_LORA,), np.ones(Q_LORA, dtype=np.float32)),
            (g + "attn_q_b.weight", TYPE_Q8_0, (nh * (QK_NOPE + QK_ROPE), Q_LORA),
             _q8_0(rng, nh * (QK_NOPE + QK_ROPE), Q_LORA)),
            (g + "attn_kv_a_mqa.weight", TYPE_Q8_0, (KV_LORA + QK_ROPE, HIDDEN),
             _q8_0(rng, KV_LORA + QK_ROPE, HIDDEN)),
            (g + "attn_kv_a_norm.weight", TYPE_F32, (KV_LORA,), np.ones(KV_LORA, dtype=np.float32)),
            (g + "attn_k_b.weight", TYPE_Q8_0, (nh, KV_LORA, QK_NOPE), _q8_0(rng, nh * KV_LORA, QK_NOPE)),
            (g + "attn_v_b.weight", TYPE_Q8_0, (nh, V_DIM, KV_LORA), _q8_0(rng, nh * V_DIM, KV_LORA)),
            (g + "attn_gate.weight", TYPE_Q8_0, (nh * V_DIM, HIDDEN), _q8_0(rng, nh * V_DIM, HIDDEN)),
            (g + "attn_output.weight", TYPE_Q8_0, (HIDDEN, nh * V_DIM), _q8_0(rng, HIDDEN, nh * V_DIM)),
            (g + "attn_sinks.weight", TYPE_F32, (nh,), np.zeros(nh, dtype=np.float32)),
        ]
        if i != 2:
            tensors1 += [
                (g + "indexer.attn_q_b.weight", TYPE_Q8_0, (N_IDX_HEAD * N_IDX, Q_LORA),
                 _q8_0(rng, N_IDX_HEAD * N_IDX, Q_LORA)),
                (g + "indexer.attn_k.weight", TYPE_Q8_0, (N_IDX, HIDDEN), _q8_0(rng, N_IDX, HIDDEN)),
                (g + "indexer.k_norm.weight", TYPE_F32, (N_IDX,), np.ones(N_IDX, dtype=np.float32)),
                (g + "indexer.proj.weight", TYPE_F32, (N_IDX_HEAD, HIDDEN), _f32(rng, N_IDX_HEAD, HIDDEN)),
                (g + "indexer_compressor_value.weight", TYPE_F32, (N_IDX, N_IDX), _f32(rng, N_IDX, N_IDX)),
                (g + "indexer_compressor_gate.weight", TYPE_F32, (N_IDX, N_IDX), _f32(rng, N_IDX, N_IDX)),
                (g + "indexer_compressor_ape.weight", TYPE_F32, (KPOOL, N_IDX), _f32(rng, KPOOL, N_IDX)),
                (g + "indexer_compressor_norm.weight", TYPE_F32, (N_IDX,), np.ones(N_IDX, dtype=np.float32)),
            ]
        if i == 1:
            tensors1 += [
                (g + "engram_kv.weight", TYPE_Q8_0, ((HC + 1) * HIDDEN, N_COLS * PLE_HEAD_DIM),
                 _q8_0(rng, (HC + 1) * HIDDEN, N_COLS * PLE_HEAD_DIM)),
                (g + "engram_kv_b.weight", TYPE_F32, (HC + 1, HIDDEN), _f32(rng, HC + 1, HIDDEN)),
                (g + "engram_gate.weight", TYPE_F32, (HC, HIDDEN), np.ones((HC, HIDDEN), dtype=np.float32)),
                (g + "engram_lookup_norm.weight", TYPE_F32, (N_COLS, PLE_HEAD_DIM),
                 np.ones((N_COLS, PLE_HEAD_DIM), dtype=np.float32)),
                (g + "engram_pre_gamma.weight", TYPE_F32, (HIDDEN,), np.ones(HIDDEN, dtype=np.float32)),
                (g + "engram_hc_scale.weight", TYPE_F32, (HC, HIDDEN), np.zeros((HC, HIDDEN), dtype=np.float32)),
            ]
        if i == 0:
            tensors1 += [
                (g + "ffn_gate.weight", TYPE_Q8_0, (WIDTH, HIDDEN), _q8_0(rng, WIDTH, HIDDEN)),
                (g + "ffn_up.weight", TYPE_Q8_0, (WIDTH, HIDDEN), _q8_0(rng, WIDTH, HIDDEN)),
                (g + "ffn_down.weight", TYPE_Q8_0, (HIDDEN, WIDTH), _q8_0(rng, HIDDEN, WIDTH)),
            ]
        else:
            tensors1 += [
                (g + "ffn_gate_inp.weight", TYPE_F32, (EXPERTS, HIDDEN), _f32(rng, EXPERTS, HIDDEN)),
                (g + "exp_probs_b.bias", TYPE_F32, (EXPERTS,), _f32(rng, EXPERTS)),
                (g + "ffn_routed_down.weight", TYPE_Q8_0, (EXP_LAT, HIDDEN), _q8_0(rng, EXP_LAT, HIDDEN)),
                (g + "ffn_routed_up.weight", TYPE_Q8_0, (HIDDEN, EXP_LAT), _q8_0(rng, HIDDEN, EXP_LAT)),
                (g + "ffn_gate_exps.weight", TYPE_Q8_0, (EXPERTS, EXP_FF, EXP_LAT),
                 _q8_0(rng, EXPERTS * EXP_FF, EXP_LAT)),
                (g + "ffn_up_exps.weight", up_type, (EXPERTS, EXP_FF, EXP_LAT),
                 up_rows(rng, EXPERTS * EXP_FF, EXP_LAT)),
                (g + "ffn_down_exps.weight", TYPE_Q8_0, (EXPERTS, EXP_LAT, EXP_FF),
                 _q8_0(rng, EXPERTS * EXP_LAT, EXP_FF)),
                (g + "ffn_gate_shexp.weight", TYPE_Q8_0, (EXP_FF, HIDDEN), _q8_0(rng, EXP_FF, HIDDEN)),
                (g + "ffn_up_shexp.weight", up_type, (EXP_FF, HIDDEN), up_rows(rng, EXP_FF, HIDDEN)),
                (g + "ffn_down_shexp.weight", TYPE_Q8_0, (HIDDEN, EXP_FF), _q8_0(rng, HIDDEN, EXP_FF)),
            ]

    shard1 = tmp_path / "hy4-test-00001-of-00002.gguf"
    shard2 = tmp_path / "hy4-test-00002-of-00002.gguf"
    write_gguf(shard1, kv1, [(n, s, t, a.tobytes()) for n, t, s, a in tensors1])
    table = (TYPE_Q4_0, _q4_0(rng, total_rows, PLE_HEAD_DIM))
    if fp8_table:
        table = (TYPE_F8_E4M3, rng.integers(0, 0x7F, (total_rows, PLE_HEAD_DIM), dtype=np.uint8))
    write_gguf(shard2, {"general.architecture": "hy_v4_flash", "split.no": 1, "split.count": 2}, [
        ("per_layer_token_embd.weight", (total_rows, PLE_HEAD_DIM), table[0], table[1].tobytes()),
    ])
    return hf, shard1, shard2


def test_hy4_flash_convert_and_reference(tmp_path: Path):
    hf, shard1, shard2 = _build_synthetic_release(tmp_path)
    out = tmp_path / "hy4.ninfer"
    root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable, "-m", "tools.convert",
        "--model", str(hf),
        "--recipe", "hy4_flash_gguf",
        "--source", f"gguf={shard1}",
        "--components", "text,engram",
        "--out", str(out),
        "--device", "cpu",
        "--name", "hy4-test",
    ]
    subprocess.run(cmd, cwd=root, check=True)

    with Artifact(out) as reader:
        d = reader.directory
        assert set(d.components) == {"text", "engram"}
        tc = d.components["text"]["config"]
        assert tc["architectures"] == ["HYV4FlashForCausalLM"]
        assert tc["engram_layer_ids"] == [1]
        assert d.components["engram"]["config"]["format"] == "gguf_q4_0"

        def stored(name: str):
            return reader.object(binding_parts(d.bindings[name], reader.by_id)[0][0])

        assert stored("text/output_head").format == "bf16"
        assert stored("engram/table").format == "gguf_q4_0"
        assert stored("text/layers/1/moe/gate_up").format == "gguf_q8_0"

    # Also test split table artifact (`--components text` and `--components engram`)
    out_text = tmp_path / "hy4-text.ninfer"
    out_eng = tmp_path / "hy4-engram.ninfer"
    subprocess.run(cmd[:-6] + ["--components", "text", "--out", str(out_text), "--device", "cpu"],
                   cwd=root, check=True)
    subprocess.run(cmd[:-6] + ["--components", "engram", "--out", str(out_eng), "--device", "cpu"],
                   cwd=root, check=True)
    with Artifact(out_text) as rt, Artifact(out_eng) as re:
        assert "engram/table" not in rt.directory.bindings
        assert "engram/table" in re.directory.bindings
        assert (rt.directory.components["engram"]["config"]["table_sha256"]
                == re.directory.components["engram"]["config"]["table_sha256"])

    # Reference FP64 forward over 10 tokens (exercises kpool=4 > n_top_pool=1 sparse selection!)
    with hy4_flash.Hy4GGUFShards(shard1) as gguf:
        res = hy4_ref.forward(gguf, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert res["logits"].shape == (10, VOCAB)
    assert np.all(np.isfinite(res["logits"]))


def test_a_pruned_gguf_with_an_fp8_table_keeps_its_experts_and_codes(tmp_path: Path):
    hf, shard1, shard2 = _build_synthetic_release(tmp_path, fp8_table=True, hf_experts=2 * EXPERTS)
    out = tmp_path / "hy4.ninfer"
    subprocess.run([sys.executable, "-m", "tools.convert", "--model", str(hf), "--recipe",
                    "hy4_flash_gguf", "--source", f"gguf={shard1}", "--components", "text,engram",
                    "--out", str(out), "--device", "cpu"],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    with Artifact(out) as reader, GGUFFile(shard2) as gguf:
        directory = reader.directory
        assert directory.components["text"]["config"]["n_routed_experts"] == EXPERTS
        rows = gguf.stored["per_layer_token_embd.weight"].shape[0]
        codes = gguf.stored_bytes("per_layer_token_embd.weight", 0, rows * PLE_HEAD_DIM)
        one = np.tile(np.array([0x00, 0x3C], dtype=np.uint8), (rows, 1))
        expected = np.concatenate([codes.reshape(rows, PLE_HEAD_DIM), one], axis=1).tobytes()
        config = directory.components["engram"]["config"]
        assert config["format"] == "fp8_e4m3fn_row_fp16"
        assert config["table_sha256"] == hashlib.sha256(expected).hexdigest()
        assert reader.read_object(directory.bindings["engram/table"]["object"]) == expected


def test_gate_and_up_in_different_formats_are_banks_of_their_own(tmp_path: Path):
    hf, shard1, _ = _build_synthetic_release(tmp_path, mixed=True)
    out = tmp_path / "hy4.ninfer"
    subprocess.run([sys.executable, "-m", "tools.convert", "--model", str(hf), "--recipe",
                    "hy4_flash_gguf", "--source", f"gguf={shard1}", "--components", "text,engram",
                    "--out", str(out), "--device", "cpu"],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    with Artifact(out) as reader, GGUFFile(shard1) as gguf:
        bindings = reader.directory.bindings
        assert "text/layers/1/moe/gate_up" not in bindings
        for name, tensor in (("gate", "ffn_gate_exps"), ("up", "ffn_up_exps"),
                             ("shared_gate", "ffn_gate_shexp"), ("shared_up", "ffn_up_shexp")):
            stored = reader.object(binding_parts(bindings[f"text/layers/1/moe/{name}"],
                                                 reader.by_id)[0][0])
            assert stored.format == ("gguf_q4_0" if "up" in name else "gguf_q8_0")
            assert (bytes(reader.read_object(stored.id))
                    == bytes(gguf.tensor_bytes(f"blk.1.{tensor}.weight")))


def test_orbitquant_experts_replace_the_ggufs(tmp_path: Path):
    """Files of OrbitQuant's calibration become the banks byte for byte, an object a width; the Uses of
    both banks carry the tables of their input's basis, and every other matrix is the GGUF's."""

    pytest.importorskip("orbitquant")
    torch = pytest.importorskip("torch")
    from orbitquant.rotations import get_rpbh_rotation
    from safetensors.torch import save_file

    hf, shard1, _ = _build_synthetic_release(tmp_path)
    pack = tmp_path / "experts"
    rotation = get_rpbh_rotation(EXP_LAT, 0, "paper")

    def digest(table, dtype):
        return hashlib.sha256(table.numpy().astype(dtype).tobytes()).hexdigest()

    pack.mkdir()
    metadata = {"format": "orbitquant-stq", "bits": "2", "activation_bits": "8", "rotation": "rpbh",
                "rotation_seed": "0", "block_size": "paper", "rotation_rounds": "auto",
                "tile_order": "output_major", "activation": "absmax_int8", "rounds": "1",
                "hadamard_block": str(EXP_LAT),
                "permutation_sha256": digest(rotation.permutation, "<i4"),
                "signs_sha256": digest(rotation.signs, "i1")}
    generator = torch.Generator().manual_seed(7)
    banks = {"gate_up": (2 * EXP_FF, EXP_LAT), "down": (EXP_LAT, EXP_FF)}

    def codes(count, rate, rows, k):
        return torch.randint(0, 256, (count, rows // 16, k * rate // 8), dtype=torch.uint8,
                             generator=generator)

    layers = {1: {f"{name}_codes": codes(EXPERTS, 32, *shape) for name, shape in banks.items()}, 2: {}}
    # The second layer's experts by bits per 16 weights: two of a width lie apart, two of another
    # follow each other, and a width may have none.
    widths = {24: [0, 3], 40: [1, 2], 48: []}
    for rate, held in widths.items():
        layers[2][f"experts_n{rate}"] = torch.tensor(held, dtype=torch.int32)
        for name, shape in banks.items():
            layers[2][f"{name}_codes_n{rate}"] = codes(len(held), rate, *shape)
    for layer, values in layers.items():
        for name, (rows, _) in banks.items():
            values[f"{name}_norms"] = (torch.rand(EXPERTS, rows, generator=generator) + 0.5).to(
                torch.bfloat16)
        save_file({f"layers.{layer}.{name}": value for name, value in values.items()},
                  pack / f"experts-layer-{layer:02d}.safetensors", metadata)

    out = tmp_path / "hy4.ninfer"
    cmd = [sys.executable, "-m", "tools.convert", "--model", str(hf), "--recipe", "hy4_flash_gguf",
           "--source", f"gguf={shard1}", "--source", f"experts={pack}", "--components",
           "text,engram", "--out", str(out), "--device", "cpu"]
    root = Path(__file__).resolve().parents[2]
    subprocess.run(cmd, cwd=root, check=True)
    with Artifact(out) as reader:
        directory = reader.directory
        for layer, values in layers.items():
            for name, used, columns in (("gate_up", "routed_in", EXP_LAT), ("down", "product", EXP_FF)):
                parameter = f"text/layers/{layer}/moe/{name}"
                parts = binding_parts(directory.bindings[parameter], reader.by_id)
                rows = banks[name][0]
                if layer == 1:
                    kinds = {"stq2_row_bf16": (values[f"{name}_codes"], range(EXPERTS))}
                    assert len(parts) == 1
                else:
                    kinds = {format: (values[f"{name}_codes_n{rate}"], widths[rate])
                             for rate, format in ((24, "stq1_5_row_bf16"), (40, "stq2_5_row_bf16"))}
                    # Where the experts of each run lie among those of their width.
                    size = rows * columns
                    assert [(reader.object(id).format, first // size, last // size)
                            for id, first, last in parts] == [
                        ("stq1_5_row_bf16", 0, 1), ("stq2_5_row_bf16", 0, 2),
                        ("stq1_5_row_bf16", 1, 2)]
                for id in {id for id, _, _ in parts}:
                    stored = reader.object(id)
                    tiles, held = kinds.pop(stored.format)
                    assert stored.layout == "trellis_tiles_m16_v1"
                    payload = bytes(reader.read_object(stored.id))
                    norms = values[f"{name}_norms"][list(held)].reshape(-1)
                    assert payload.startswith(tiles.numpy().tobytes())
                    assert payload.endswith(norms.view(torch.uint8).numpy().tobytes())
                assert not kinds
                use = next(use for use in directory.uses
                           if (use["parameter"], use["input"]) ==
                           (parameter, f"text/layers/{layer}/moe/{used}"))
                assert set(use["auxiliaries"]) == {"rpbh_permutation", "rpbh_signs"}
        shared = reader.object(binding_parts(directory.bindings["text/layers/1/moe/shared_gate"],
                                             reader.by_id)[0][0])
        assert shared.format == "gguf_q8_0"

    # A recipe's change of a bank that lies in objects of several widths.
    override = tmp_path / "override.py"
    override.write_text("def edit(model, recipe, sources):\n"
                        "    recipe.assign('text/layers/2/moe/gate_up', format='bf16')\n")
    changed = subprocess.run([*cmd, "--override", f"{override}:edit"], cwd=root,
                             capture_output=True, text=True)
    assert changed.returncode != 0 and "objects of several formats" in changed.stderr

    # An expert in no list of the layer's widths.
    kept = pack / "experts-layer-02.safetensors"
    save_file({f"layers.2.{name}": value for name, value in layers[2].items()}
              | {"layers.2.experts_n24": torch.tensor([0, 0], dtype=torch.int32)}, kept, metadata)
    absent = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert absent.returncode != 0 and f"each of the {EXPERTS} once" in absent.stderr

    # A tensor the engine has no form for.
    save_file({f"layers.2.{name}": value for name, value in layers[2].items()}
              | {"layers.2.outlier_channels": torch.zeros(4, dtype=torch.int32)}, kept, metadata)
    outliers = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert outliers.returncode != 0 and "layers.2.outlier_channels" in outliers.stderr

    # The calibration's rules for "auto" and "paper", or its draw of the seed, are not the installed
    # packages'.
    for change, message in (({"rounds": "2"}, "calibrated with 2 rounds"),
                            ({"permutation_sha256": "0" * 64}, "the permutation table"),
                            ({"signs_sha256": "0" * 64}, "the signs table")):
        for layer in (1, 2):
            save_file({f"layers.{layer}.{name}": value for name, value in layers[layer].items()},
                      pack / f"experts-layer-{layer:02d}.safetensors", metadata | change)
        other = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        assert other.returncode != 0 and message in other.stderr

    (pack / "experts-layer-02.safetensors").unlink()
    missing = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert missing.returncode != 0 and "no experts of layer 2" in missing.stderr
