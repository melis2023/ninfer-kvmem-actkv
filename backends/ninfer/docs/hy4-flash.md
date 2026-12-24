# Tencent Hy4-Flash

NInfer runs Tencent's Hy4-Flash (`HYV4FlashForCausalLM`, 125B total / 13B active parameters, 42
layers) as an explicit model family (`src/models/hy4_flash`, `src/runtime/engine/hy4_flash_core`)
converted directly from community GGUF releases with their ggml block formats kept as stored.

Hy4-Flash uses the [context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families). Before
its first prefill step a request can reuse a longer prefix that another request just stored.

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
  The rows stay in the file by default, so prefer a `Q8_0` Engram shard where one is available; the
  4-bit ones are for machines short of disk space
  ([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)).

## Conversion

Recommended community GGUF quantizations:

- **24 GB GPU + 64–96 GB RAM (`kaitchup/Hy4-flash-dondon-GGUF`, `Q2_K_M`):** 56.26 GB model weights
  (BF16 `output.weight`, `Q8_0` dense/attention/shared/latent, `IQ2_S` expert gate/up, `IQ3_S`
  expert down) + 35.64 GB `Q4_0` Engram shard.
- **128 GB+ RAM (`Xylolabs/Hy4-flash-GGUF`, `Q4M-E4`):** higher-precision `Q4` experts + `Q4_0`
  Engram shard.

Other GGUFs of the model convert in any block type ([formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats)), those whose
experts store gate and up rows in different types included. A GGUF with fewer experts than Tencent's
checkpoint (a pruned one) does not.

The converter reads the config, tokenizer and chat template from Tencent's Hugging Face checkpoint.
Pass the GGUF weights as named sources. For the dondon Q2_K_M release with the Q4_0 Engram table,
build a single artifact with this command.

```bash
hf=/path/to/tencent/Hy4-flash
gguf=/path/to/Hy4-flash-dondon-GGUF
weights="$gguf/Hy4-flash-dondon-Q2_K_M-00001-of-00002.gguf"
table="$gguf/Hy4-flash-dondon-engram-Q4_0.gguf"

python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf \
  --source gguf="$weights" --source engram="$table" \
  --components text,engram --device cpu --rows-per-chunk 16384 \
  --out models/hy4-flash-q2km.ninfer
```

To share an Engram artifact between compatible models, build the components separately.
The text conversion reads the table to record its digest.

```bash
python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf \
  --source gguf="$weights" --source engram="$table" \
  --components text --device cpu --out models/hy4-flash-q2km-text.ninfer

python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf \
  --source gguf="$weights" --source engram="$table" \
  --components engram --device cpu --out models/hy4-flash-engram-q4_0.ninfer
```

## Serving and Placements

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
# One 24 GB GPU, routed experts in host memory and the separate Engram table on disk.
./build/apps/ninfer-serve models/hy4-flash-q2km-text.ninfer \
  --ngram-table models/hy4-flash-engram-q4_0.ninfer \
  --expert-residency host --max-context 32768

# Two GPUs, routed experts in host memory and Engram in the model artifact.
./build/apps/ninfer-serve models/hy4-flash-q2km.ninfer \
  --tensor-parallel --devices 0,1 --expert-residency host --max-context 32768
```

The full Q2_K_M model with the Q4_0 table ran on one RTX 3090 (24 GB, 350 W). With a 512 MiB
expert cache, host and disk residency produced the same total negative log-likelihood,
393.45104455431647, across 135 targets in the first 560 bytes of the repository's
[WikiText sample](../eval/corpora/perplexity-1m/data/wikitext/00.txt). The scoring context was
256 tokens and the stride was 128. With host or disk experts, a prompt can use both experts already on
the GPU and experts copied for this call. The engine includes both sets in each token’s weighted
sum. Repeating a nine-token prompt on the full model produced identical BF16 logits with a cold
or warm expert cache at 0 and 512 MiB.

`ninfer-serve --kv-page-budget N` keeps the sparse layers' latent KV and pooled index keys of every
sequence in one pool of N MiB instead of one `--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).

## Frontend Dialect

Hy4-Flash shares the Qwen3.5 frontend in its Hy4 dialect:

- **Reasoning:** `<think:opensource>` / `</think:opensource>`, with `reasoning_effort=no_think`
  (or `enable_thinking: false` / `reasoning_effort=off`) disabling reasoning through the official
  chat template.
- **Tool calls:** `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`.
- **Structured output:** a response format constrains the text after `</think:opensource>`; beside
  tools the response may be a block of the calls above instead. Strict tools are refused with HTTP
  400.
- **Default sampling:** `temperature = 0.9`, `top_p = 1.0`, `top_k = 0` (uncapped).

## Limitations

- F16 MLA KV and F16 pooled indexer caches only (`--kv-dtype bf16` or `fp16`).
- Context-lookup speculative decoding (`--lookup-ngram`, up to `--lookup-draft-tokens` drafts a
  round, 3 by default, at most 7) is supported; no standalone draft model or
  vision tower is part of the release.
- No pipeline stages (`--devices` without `--tensor-parallel`).
