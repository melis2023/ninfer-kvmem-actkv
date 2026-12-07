# Tencent Hy4-Flash

NInfer runs Tencent's Hy4-Flash (`HYV4FlashForCausalLM`, 125B total / 13B active parameters, 42
layers) as an explicit model family (`src/models/hy4_flash`, `src/runtime/engine/hy4_flash_core`)
converted directly from community GGUF releases with their ggml block formats kept as stored.

## Architecture

- **4-stream identity Hyper-Connections (iHC):** 4 parallel residual streams (`hidden_size = 3072`,
  `hc_mult = 4`) around both attention and FFN with sandwich RMSNorm (`post_attention_norm`,
  `post_ffw_norm`) and a learned 4-stream collapse before the final norm and output head.
- **Hybrid Gated MLA with learnable attention sinks:** `q_lora_rank = 1024`, `kv_lora_rank = 512`,
  `qk_nope_head_dim = 192`, `qk_rope_head_dim = 64`, `v_head_dim = 256`, sigmoid output gate, and
  per-head learnable attention sinks (`attn_sinks`).
  - 30 sliding-window layers (`n_head = 64`, `sliding_window = 512`, `rope_theta = 1e4`)
  - 12 sparse MLA layers (`n_head = 32`, `rope_theta = 1e7`) using a compressed k-pool indexer
    (`index_heads = 16`, `index_dim = 128`, `index_kpool = 4`, `index_topk = 2048`). Completed
    4-token pooled keys are cached once in F16 (`[max_ctx / 4][128]`), avoiding full-history
    recomputation on each decode step.
- **Latent MoE:** Layer 0 is a dense SwiGLU FFN (`intermediate_size = 13824`). Layers 1..41 are
  latent MoE blocks (`512` routed experts, `top_k = 16`, sigmoid routing with learned bias and
  renormalization × `3.998`) projecting `[3072 -> 1536]`, running `[1536, 1536]` experts with
  clamped SwiGLU (`limit = 10.0`), projecting `[1536 -> 3072]`, and adding 1 unclamped shared
  expert (`[3072, 1536]`).
- **Engram:** 4 blocks at 0-based layers `[1, 11, 21, 31]` (`ngram_size = 3`, `heads_per_ngram = 8`,
  `head_dim = 96`), stored embedded or as a separate table artifact (`--ngram-table`) in `Q4_0`,
  `IQ4_NL`, or `Q8_0` rows, read via `NgramTableReader` (`--ngram-residency disk|ram|ram-hot`).

## Conversion

Recommended community GGUF quantizations:

- **24 GB GPU + 64–96 GB RAM (`kaitchup/Hy4-flash-dondon-GGUF`, `Q2_K_M`):** 56.26 GB model weights
  (BF16 `output.weight`, `Q8_0` dense/attention/shared/latent, `IQ2_S` expert gate/up, `IQ3_S`
  expert down) + 35.64 GB `Q4_0` Engram shard.
- **128 GB+ RAM (`Xylolabs/Hy4-flash-GGUF`, `Q4M-E4`):** higher-precision `Q4` experts + `Q4_0`
  Engram shard.

Convert from a local GGUF folder (2 shards: model + Engram) plus the Hugging Face tokenizer and chat
template (`tencent/Hy4-flash`):

```bash
python3.11 -m tools.convert \
  --model /path/to/hy4-flash-gguf-dir \
  --source /path/to/tencent-hy4-flash-hf-config-and-tokenizer \
  --recipe hy4_flash_gguf \
  --components text,engram \
  --output models/hy4-flash-q2km.ninfer
```

To keep the Engram table in its own artifact (reusable across quantizations with the same hash
geometry), convert `--components text` and `--components engram` separately and pass the table with
`--ngram-table`:

```bash
python3.11 -m tools.convert \
  --model /path/to/hy4-flash-gguf-dir \
  --source /path/to/tencent-hy4-flash-hf-config-and-tokenizer \
  --recipe hy4_flash_gguf \
  --components text \
  --output models/hy4-flash-q2km-text.ninfer

python3.11 -m tools.convert \
  --model /path/to/hy4-flash-gguf-dir \
  --source /path/to/tencent-hy4-flash-hf-config-and-tokenizer \
  --recipe hy4_flash_gguf \
  --components engram \
  --output models/hy4-flash-engram-q4_0.ninfer
```

## Serving and Placements

```bash
# Single 24 GB GPU with routed experts in pinned host RAM + Engram on SSD
./build/ninfer-serve \
  --model models/hy4-flash-q2km-text.ninfer \
  --ngram-table models/hy4-flash-engram-q4_0.ninfer \
  --expert-residency host \
  --max-context 32768

# Multi-GPU expert parallelism
./build/ninfer-serve \
  --model models/hy4-flash-q2km.ninfer \
  --tensor-parallel \
  --devices 0,1 \
  --max-context 32768
```

## Frontend Dialect

Hy4-Flash shares the Qwen3.5 frontend in its Hy4 dialect:

- **Reasoning:** `<think:opensource>` / `</think:opensource>`, with `reasoning_effort=no_think`
  (or `enable_thinking: false` / `reasoning_effort=off`) disabling reasoning through the official
  chat template.
- **Tool calls:** `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`.
- **Default sampling:** `temperature = 0.9`, `top_p = 1.0`, `top_k = 0` (uncapped).

## Limitations

- F16 MLA KV and F16 pooled indexer caches only (`--kv-dtype bf16` or `fp16`).
- Context-lookup speculative decoding (`--lookup-ngram`) is supported; no standalone draft model or
  vision tower is part of the release.
- No pipeline stages (`--devices` without `--tensor-parallel`).
