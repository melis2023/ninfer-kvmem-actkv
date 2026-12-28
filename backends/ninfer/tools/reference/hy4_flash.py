"""FP64 reference forward of Tencent Hy4-Flash (HYV4FlashForCausalLM) over its split GGUF.

An independent FP64 transcription of llama.cpp's `src/models/hy-v4-flash.cpp` for golden values
over the GGUF's exactly decoded blocks and Engram table:

    python -m tools.reference.hy4_flash \\
        --gguf Hy4-flash-dondon-Q2_K_M-00001-of-00002.gguf \\
        [--engram Hy4-flash-engram.gguf] --tokens ids.json \\
        [--layers 4] [--out reference.npz]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from tools.convert.hy4_flash import Hy4GGUFShards, P, TABLE_TENSOR
from tools.convert.sources.gguf import TYPE_BF16, TYPE_F16, TYPE_F32, GGUFFile

from .gemma4 import rms, target_nll

DIRECT_TYPES = (TYPE_F32, TYPE_F16, TYPE_BF16)
HY_V4_FLASH_ENGRAM_EPS = float(np.float32(1.1920929e-7))


def dequantize(file: GGUFFile, name: str, row_begin: int = 0,
               row_end: int | None = None) -> np.ndarray:
    info = file.info(name)
    if info.type_id in DIRECT_TYPES:
        values = file.read_direct(name).astype(np.float64)
        return values.reshape(-1, info.shape[-1])[row_begin:row_end]
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize as decode

    blocks = file.read_blocks(name, row_begin, row_end)
    values = decode(np.ascontiguousarray(blocks), GGMLQuantizationType(info.type_id))
    return np.asarray(values, dtype=np.float64).reshape(blocks.shape[0], -1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def rope_angles(positions: np.ndarray, dim: int, base: float) -> np.ndarray:
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    return positions[:, None].astype(np.float64) * freqs[None, :]


def rotate_tail(x: np.ndarray, angles: np.ndarray) -> np.ndarray:
    pairs = angles.shape[-1]
    shape = (angles.shape[0],) + (1,) * (x.ndim - 2) + (pairs,)
    cos = np.cos(angles).reshape(shape)
    sin = np.sin(angles).reshape(shape)
    out = x.copy()
    tail = x[..., -2 * pairs:]
    even, odd = tail[..., 0::2], tail[..., 1::2]
    out[..., -2 * pairs::2] = even * cos - odd * sin
    out[..., -2 * pairs + 1::2] = even * sin + odd * cos
    return out


def ihc_pre(x: np.ndarray, fn: np.ndarray, scale: np.ndarray, base: np.ndarray,
            hc: int, hc_eps: float, hc_mag: float, rms_eps: float):
    flat = x.reshape(x.shape[0], -1)
    mixes = rms(flat, rms_eps) @ fn.T
    pre = sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = hc_mag * sigmoid(mixes[:, hc:] * scale[1] + base[hc:]) + hc_eps
    return (pre[..., None] * x).sum(axis=1), post


def ihc_post(x: np.ndarray, residual: np.ndarray, post: np.ndarray) -> np.ndarray:
    return residual + post[..., None] * x[:, None, :]


def ihc_head(x: np.ndarray, fn: np.ndarray, scale: np.ndarray, base: np.ndarray,
             hc_eps: float, rms_eps: float) -> np.ndarray:
    flat = x.reshape(x.shape[0], -1)
    mixes = rms(flat, rms_eps) @ fn.T
    pre = sigmoid(mixes * scale[0] + base) + hc_eps
    return (pre[..., None] * x).sum(axis=1)


def engram_hash_layer(tokens: np.ndarray, token_map: np.ndarray, pad_token_id: int,
                      mult: np.ndarray, primes: np.ndarray, offsets: np.ndarray,
                      ngram_size: int, heads_per_ngram: int):
    nt = len(tokens)
    n_cols = (ngram_size - 1) * heads_per_ngram
    pad = int(token_map[pad_token_id])
    ids = np.zeros((nt, n_cols), dtype=np.int64)
    valid = np.zeros((nt, n_cols), dtype=np.float64)
    vocab = len(token_map)
    for i in range(nt):
        toks = np.empty(ngram_size, dtype=np.uint64)
        t0 = int(tokens[i])
        c0 = int(token_map[t0]) if 0 <= t0 < vocab else -1
        dead = c0 < 0
        toks[0] = np.uint64(pad if dead else c0)
        for s in range(1, ngram_size):
            if i - s < 0:
                cs = -1
            else:
                ts = int(tokens[i - s])
                cs = int(token_map[ts]) if 0 <= ts < vocab else -1
            toks[s] = np.uint64(pad if cs < 0 else cs)
        rolling = np.uint64(toks[0] * np.uint64(mult[0]))
        for o in range(1, ngram_size):
            rolling = np.uint64(rolling ^ np.uint64(toks[o] * np.uint64(mult[o])))
            for h in range(heads_per_ngram):
                col = (o - 1) * heads_per_ngram + h
                ids[i, col] = int(rolling % np.uint64(primes[col])) + int(offsets[col])
                valid[i, col] = 0.0 if dead else 1.0
    return ids, valid


def engram_apply(x: np.ndarray, rows: np.ndarray, valid: np.ndarray,
                 lookup_norm: np.ndarray, kv_w: np.ndarray, kv_b: np.ndarray,
                 gate_w: np.ndarray, pre_gamma: np.ndarray, hc_scale: np.ndarray) -> np.ndarray:
    nt, hc, hidden = x.shape
    r = (rms(rows, HY_V4_FLASH_ENGRAM_EPS, lookup_norm) * valid[..., None]).reshape(nt, -1)
    kv = (r @ kv_w.T).reshape(nt, hc + 1, hidden) + kv_b[None, :, :]
    key, value = kv[:, :hc, :], kv[:, hc:, :]
    dot = (rms(x, HY_V4_FLASH_ENGRAM_EPS) * rms(key, HY_V4_FLASH_ENGRAM_EPS)
           * gate_w[None, :, :]).sum(-1, keepdims=True) / math.sqrt(float(hidden))
    gate = sigmoid(np.where(dot < 0.0, -1.0, 1.0) * np.sqrt(np.maximum(np.abs(dot), 1e-6)))
    signal = rms(value, HY_V4_FLASH_ENGRAM_EPS, pre_gamma)
    delta = signal * (gate + hc_scale[None, :, :])
    any_valid = (valid.sum(-1) > 0.0).astype(np.float64)[:, None, None]
    return x + delta * any_valid


def forward(gguf: Hy4GGUFShards, tokens: list[int], *, engram: GGUFFile | None = None,
            layers_limit: int | None = None) -> dict:
    kv = gguf.kv
    n_layer = int(kv[P + "block_count"]) if layers_limit is None else layers_limit
    h = int(kv[P + "embedding_length"])
    hc = int(kv[P + "hyper_connection.count"])
    hc_eps = float(kv[P + "hyper_connection.epsilon"])
    hc_mag = float(kv[P + "hyper_connection.magnitude"])
    rms_eps = float(kv[P + "attention.layer_norm_rms_epsilon"])
    kv_lora = int(kv[P + "attention.kv_lora_rank"])
    qk_dim = int(kv[P + "attention.key_length_mla"])
    qk_rope = int(kv[P + "rope.dimension_count"])
    qk_nope = qk_dim - qk_rope
    v_dim = int(kv[P + "attention.value_length_mla"])
    swa_window = int(kv[P + "attention.sliding_window"])
    is_swa = [bool(x) for x in kv[P + "attention.sliding_window_pattern"]]
    head_counts = [int(x) for x in kv[P + "attention.head_count"]]
    freq_sparse = float(kv[P + "rope.freq_base"])
    freq_swa = float(kv[P + "rope.freq_base_swa"])
    n_dense = int(kv[P + "leading_dense_block_count"])
    n_exp = int(kv[P + "expert_count"])
    top_k = int(kv[P + "expert_used_count"])
    exp_ff = int(kv[P + "expert_feed_forward_length"])
    exp_lat = int(kv[P + "expert_latent_length"])
    exp_scale = float(kv[P + "expert_weights_scale"])
    clamp_arr = kv.get(P + "swiglu_clamp_exp", [10.0] * int(kv[P + "block_count"]))
    n_idx_head = int(kv[P + "attention.indexer.head_count"])
    n_idx = int(kv[P + "attention.indexer.key_length"])
    idx_topk = int(kv[P + "attention.indexer.top_k"])
    kpool = int(kv[P + "attention.indexer.kpool"])
    select_tail = bool(kv.get(P + "attention.indexer.kpool_select_tail", True))

    ple_layers = [int(x) for x in kv.get(P + "ple.layers", [])]
    engram_file = engram if engram is not None else (gguf.file(TABLE_TENSOR) if gguf.has(TABLE_TENSOR) else None)
    if ple_layers and engram_file is not None:
        n_gram = int(kv[P + "ple.ngram_size"])
        n_head_ng = int(kv[P + "ple.heads_per_ngram"])
        ple_hd = int(kv[P + "embedding_length_per_layer_input"])
        n_cols = (n_gram - 1) * n_head_ng
        mult_all = np.asarray(kv[P + "ple.layer_multipliers"], dtype=np.uint64).reshape(len(ple_layers), n_gram)
        primes_all = np.asarray(kv[P + "ple.head_vocab_sizes"], dtype=np.uint64).reshape(len(ple_layers), n_cols)
        offsets_all = np.asarray(kv[P + "ple.head_offsets"], dtype=np.uint64).reshape(len(ple_layers), n_cols)
        token_map = np.asarray(kv[P + "engram.token_map"], dtype=np.int32)
        pad_id = int(kv[P + "engram.pad_token_id"])
    else:
        ple_layers = []

    def mat(name: str, r0: int = 0, r1: int | None = None) -> np.ndarray:
        return dequantize(gguf.file(name), name, r0, r1)

    def vec(name: str) -> np.ndarray:
        return gguf.file(name).read_direct(name).astype(np.float64)

    tok_arr = np.asarray(tokens, dtype=np.int64)
    nt = len(tokens)
    positions = np.arange(nt, dtype=np.int64)
    emb = np.stack([mat("token_embd.weight", int(t), int(t) + 1)[0] for t in tokens])
    stream = np.repeat(emb[:, None, :], hc, axis=1)

    traces = {}
    # What a draft model reads of the sparse layers (hy4_flash_dfly2.py): the cached latents and
    # rotated keys, and the positions each token's indexer chose.
    cached = {}
    for il in range(n_layer):
        g = f"blk.{il}."
        if il in ple_layers:
            e_idx = ple_layers.index(il)
            ids, valid = engram_hash_layer(
                tok_arr, token_map, pad_id, mult_all[e_idx], primes_all[e_idx],
                offsets_all[e_idx], n_gram, n_head_ng)
            flat_ids = ids.reshape(-1)
            uniq, inv = np.unique(flat_ids, return_inverse=True)
            uniq_rows = np.stack([dequantize(engram_file, TABLE_TENSOR, int(r), int(r) + 1)[0] for r in uniq])
            gathered = uniq_rows[inv].reshape(nt, n_cols, ple_hd)
            stream = engram_apply(
                stream, gathered, valid,
                vec(g + "engram_lookup_norm.weight").reshape(n_cols, ple_hd),
                mat(g + "engram_kv.weight"),
                vec(g + "engram_kv_b.weight").reshape(hc + 1, h),
                vec(g + "engram_gate.weight").reshape(hc, h),
                vec(g + "engram_pre_gamma.weight").reshape(h),
                vec(g + "engram_hc_scale.weight").reshape(hc, h),
            )

        res = stream
        cur, post_a = ihc_pre(
            stream, vec(g + "hc_attn_fn.weight").reshape(2 * hc, hc * h),
            vec(g + "hc_attn_scale.weight").reshape(2),
            vec(g + "hc_attn_base.weight").reshape(2 * hc),
            hc, hc_eps, hc_mag, rms_eps)
        cur = rms(cur, rms_eps, vec(g + "attn_norm.weight").reshape(h))

        nh = head_counts[il]
        freq = freq_swa if is_swa[il] else freq_sparse
        qr = rms(cur @ mat(g + "attn_q_a.weight").T, rms_eps, vec(g + "attn_q_a_norm.weight").reshape(-1))
        q = (qr @ mat(g + "attn_q_b.weight").T).reshape(nt, nh, qk_dim)
        q_nope = q[..., :qk_nope]
        q_pe = rotate_tail(q[..., qk_nope:], rope_angles(positions, qk_rope, freq))
        kv_pe = cur @ mat(g + "attn_kv_a_mqa.weight").T
        kv_cmpr = rms(kv_pe[:, :kv_lora], rms_eps, vec(g + "attn_kv_a_norm.weight").reshape(kv_lora))
        k_pe = rotate_tail(kv_pe[:, kv_lora:][:, None, :], rope_angles(positions, qk_rope, freq))[:, 0, :]

        wk_b = mat(g + "attn_k_b.weight").reshape(nh, kv_lora, qk_nope)
        wv_b = mat(g + "attn_v_b.weight").reshape(nh, v_dim, kv_lora)
        q_abs = np.einsum("thk,hlk->thl", q_nope, wk_b)
        Q = np.concatenate([q_abs, q_pe], axis=-1)
        K = np.concatenate([kv_cmpr, k_pe], axis=-1)
        V = kv_cmpr

        if not is_swa[il]:
            iq = (qr @ mat(g + "indexer.attn_q_b.weight").T).reshape(nt, n_idx_head, n_idx)
            iq = rotate_tail(iq, rope_angles(positions, qk_rope, freq))
            ik = rms(cur @ mat(g + "indexer.attn_k.weight").T, rms_eps,
                     vec(g + "indexer.k_norm.weight").reshape(n_idx))
            iv = ik @ vec(g + "indexer_compressor_value.weight").reshape(n_idx, n_idx).T
            ig = ik @ vec(g + "indexer_compressor_gate.weight").reshape(n_idx, n_idx).T
            n_pool = nt // kpool
            pooled = np.zeros((n_pool, n_idx), dtype=np.float64)
            if n_pool > 0:
                pv = iv[:n_pool * kpool].reshape(n_pool, kpool, n_idx)
                pg = ig[:n_pool * kpool].reshape(n_pool, kpool, n_idx)
                ape = vec(g + "indexer_compressor_ape.weight").reshape(kpool, n_idx)
                lg = pg + ape[None, :, :]
                lg -= lg.max(axis=1, keepdims=True)
                pr = np.exp(lg)
                pr /= pr.sum(axis=1, keepdims=True)
                pooled = rms((pr * pv).sum(axis=1), rms_eps,
                             vec(g + "indexer_compressor_norm.weight").reshape(n_idx))
                pooled = rotate_tail(pooled[:, None, :],
                                     rope_angles(positions[0:n_pool * kpool:kpool], qk_rope, freq))[:, 0, :]
            iweights = (cur @ vec(g + "indexer.proj.weight").reshape(n_idx_head, h).T) / math.sqrt(float(n_idx * n_idx_head))
            n_top_pool = idx_topk // kpool - (1 if select_tail else 0)
            vis_list = []
            for t in range(nt):
                grp = t // kpool
                if grp <= n_top_pool:
                    vis_list.append(np.arange(0, t + 1, dtype=np.int64))
                else:
                    dots = np.einsum("hd,gd->hg", iq[t], pooled[:grp])
                    sc = (np.maximum(dots, 0.0) * iweights[t, :, None]).sum(axis=0)
                    picks = np.sort(np.argsort(-sc, kind="stable")[:n_top_pool])
                    cells = [p for gp in picks for p in range(int(gp) * kpool, (int(gp) + 1) * kpool)]
                    if select_tail:
                        cells.extend(range(grp * kpool, t + 1))
                    vis_list.append(np.asarray(cells, dtype=np.int64))
        else:
            vis_list = None

        if vis_list is not None:
            cached[il] = {"latents": kv_cmpr, "keys": k_pe, "visible": vis_list}
        sinks = vec(g + "attn_sinks.weight").reshape(nh)
        scale = 1.0 / math.sqrt(float(qk_dim))
        o_lat = np.zeros((nt, nh, kv_lora), dtype=np.float64)
        for t in range(nt):
            vis = np.arange(max(0, t - swa_window + 1), t + 1, dtype=np.int64) if is_swa[il] else vis_list[t]
            logits = (Q[t] @ K[vis].T) * scale
            m = np.maximum(logits.max(axis=-1, keepdims=True), sinks[:, None])
            ex = np.exp(logits - m)
            o_lat[t] = (ex / (ex.sum(axis=-1, keepdims=True) + np.exp(sinks[:, None] - m))) @ V[vis]

        attn = np.einsum("thl,hvl->thv", o_lat, wv_b).reshape(nt, nh * v_dim)
        attn *= sigmoid(cur @ mat(g + "attn_gate.weight").T)
        attn_out = rms(attn @ mat(g + "attn_output.weight").T, rms_eps,
                       vec(g + "post_attention_norm.weight").reshape(h))
        stream = ihc_post(attn_out, res, post_a)

        res = stream
        cur, post_f = ihc_pre(
            stream, vec(g + "hc_ffn_fn.weight").reshape(2 * hc, hc * h),
            vec(g + "hc_ffn_scale.weight").reshape(2),
            vec(g + "hc_ffn_base.weight").reshape(2 * hc),
            hc, hc_eps, hc_mag, rms_eps)
        cur = rms(cur, rms_eps, vec(g + "ffn_norm.weight").reshape(h))

        if il < n_dense:
            ffn_out = (silu(cur @ mat(g + "ffn_gate.weight").T) * (cur @ mat(g + "ffn_up.weight").T)) @ mat(g + "ffn_down.weight").T
        else:
            rlogits = cur @ vec(g + "ffn_gate_inp.weight").reshape(n_exp, h).T
            rscores = sigmoid(rlogits)
            bias = vec(g + "exp_probs_b.bias").reshape(n_exp) if gguf.has(g + "exp_probs_b.bias") else None
            rbiased = rscores + bias[None, :] if bias is not None else rscores
            routed_in = cur @ mat(g + "ffn_routed_down.weight").T
            moe_lat = np.zeros_like(routed_in)
            limit = float(clamp_arr[il])
            for t in range(nt):
                picks = np.argsort(-rbiased[t], kind="stable")[:top_k]
                wt = rscores[t, picks]
                wt = wt / max(float(wt.sum()), 1e-20) * exp_scale
                acc = np.zeros(exp_lat, dtype=np.float64)
                for e, wv in zip(picks, wt):
                    e = int(e)
                    ge = np.minimum(routed_in[t] @ mat(g + "ffn_gate_exps.weight", e * exp_ff, (e + 1) * exp_ff).T, limit)
                    ue = np.clip(routed_in[t] @ mat(g + "ffn_up_exps.weight", e * exp_ff, (e + 1) * exp_ff).T, -limit, limit)
                    de = mat(g + "ffn_down_exps.weight", e * exp_lat, (e + 1) * exp_lat)
                    acc += wv * ((silu(ge) * ue) @ de.T)
                moe_lat[t] = acc
            moe_out = moe_lat @ mat(g + "ffn_routed_up.weight").T
            sh_out = (silu(cur @ mat(g + "ffn_gate_shexp.weight").T) * (cur @ mat(g + "ffn_up_shexp.weight").T)) @ mat(g + "ffn_down_shexp.weight").T
            ffn_out = moe_out + sh_out

        ffn_out = rms(ffn_out, rms_eps, vec(g + "post_ffw_norm.weight").reshape(h))
        stream = ihc_post(ffn_out, res, post_f)
        traces[f"layer_{il}"] = stream.copy()

    result = {"stream": stream, "traces": traces, "cached": cached}
    if layers_limit is None:
        head_in = ihc_head(
            stream, vec("output_hc_fn.weight").reshape(hc, hc * h),
            vec("output_hc_scale.weight").reshape(1),
            vec("output_hc_base.weight").reshape(hc),
            hc_eps, rms_eps)
        head_in = rms(head_in, rms_eps, vec("output_norm.weight").reshape(h))
        logits = head_in @ mat("output.weight").T
        result["head_in"] = head_in
        result["logits"] = logits
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--engram", type=Path)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    tokens = json.loads(args.tokens.read_text())
    with Hy4GGUFShards(args.gguf) as gguf:
        engram = GGUFFile(args.engram) if args.engram else None
        try:
            res = forward(gguf, tokens, engram=engram, layers_limit=args.layers)
        finally:
            if engram is not None:
                engram.__exit__()
    if "logits" in res and len(tokens) > 1:
        nlls = target_nll(res["logits"][:-1], tokens[1:])
        for i, nll in enumerate(nlls):
            print(f"pos {i} -> {tokens[i + 1]}: nll={nll:.6f}")
        print(f"total={float(np.sum(nlls)):.6f} mean={float(np.mean(nlls)):.6f}")
    if args.out is not None:
        save = {"stream": res["stream"], **{k: v for k, v in res["traces"].items()}}
        if "logits" in res:
            save["logits"] = res["logits"]
        np.savez(args.out, **save)


if __name__ == "__main__":
    main()
