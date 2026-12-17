# SoloSpec draft pass (exp/solospec)

SoloSpec turns a frozen target model into its own diffusion drafter: a LoRA
adapter runs a bidirectional draft block over the target's own layers, then the
adapter is turned off and the unchanged target verifies the proposal causally,
keeping the accepted prefix. The output distribution is the target's.

The reference is NVIDIA's `nvidia/Qwen3.8-27B-SoloSpec` adapter and the
reference implementations in `NVlabs/SoloSpec` (`pytorch/solospec/rollout.py`,
`litetree_head.py`, `litetree_kernels.py`) and its SGLang integration.

## Current implementation

| Piece | Where | State |
| --- | --- | --- |
| PEFT adapter read and module mapping | `tools/convert/solospec.py` | done, tested |
| LoRA applied only inside a draft pass | `src/ops/lora/lora.cu`, `src/models/qwen3_5/execution/text.cpp` | done, tested (`ninfer_lora_test`) |
| Non-causal draft block over the target's layers | full-visible cached attention (`full_visible` in `softmax_attention_envelope.h`) and GDN `GdnStateAction::Snapshot` | done, tested (`ninfer_solospec_attention_test`) |
| GDN read-only style draft state | draft pass advances the conv/recurrent states into a per-lane scratch slot; committed state unchanged | done |
| Two-pass round: draft, verify, carry | `src/models/qwen3_5/program/speculative/solospec.cpp` | done |
| Carry from verifier top-8 | `solospec_carry_init/update` + fallback path when no LiteTree runtime files | done |
| LiteTree top-20 scorer and chain | `src/ops/lora/litetree.cu`, `include/ninfer/ops/litetree.h`, `litetree/head.bin` + `tables.bin` in the adapter directory | done, tested against an FP32/BF16-boundary host oracle (`ninfer_litetree_test`) |
| LiteTree branching tree verification | not implemented yet: the scorer's greedy root-to-leaf chain is verified as a causal draft block; the full 32-node branch tree and its tree attention/GDN verifier remain future work | not done |
| Adapter training | outside this repository | not in scope |

The engine uses the LiteTree runtime files (`litetree/head.bin` and
`litetree/tables.bin`) when the adapter directory has `litetree/config.json`,
and otherwise falls back to the carry-proposal two-pass path. `--spec solospec`
runs on one device, at most eight concurrent requests, with a fixed 32-position
block (31 draft positions); `--solospec-adapter DIR` names the adapter directory.
Full-width SoloSpec rounds (32 verification columns, 31 draft extent) capture
CUDA Graphs for the draft and target-verification transaction; tail rounds with
a narrower block run eagerly. KVMem (`--kvmem-budget`, `--kvmem-gen-reserve`) is
supported; its reserve must cover the verification block (at least 32 tokens) and
the per-round decode preparation reserves `draft_window + 1` tokens.

## Runtime files and conversion

`tools/convert/solospec.py --adapter DIR --embedding FILE` writes:

- `DIR/adapter.lora`: the rank-128 LoRA factors (PEFT `lora_A`/`lora_B`,
  `alpha/r = 2.0`) for every layer's `self_attn.o_proj` or
  `linear_attn.out_proj`, as BF16-ready float32 rows;
- `DIR/litetree/head.bin`: the 17 LiteTree head tensors in the `SLTR` runtime
  format (`read_tree_file`);
- `DIR/litetree/tables.bin`: the vocabulary tables (`SLTT` v1): unary `[vocab]`,
  child `[vocab, 512]`, parent `[vocab, 512]`, FP32, projected from the base
  model's BF16 token embedding exactly as `litetree_head._project_vocab`
  (RMS-normalize the embedding rows with eps 1e-5, BF16 linear projections
  through `w`, `Wv`, `Wu`, layer-norm the parent projection).

`FILE` is a raw little-endian BF16 `[vocab, 5120]` matrix, e.g. the
`model.language_model.embed_tokens.weight` tensor extracted from the base
model's safetensors shard (sha256
`a158f24c6ad72736067768b4255e70a384e2e931f601b12f853e98ce83ec6bbe` for the
released Qwen3.8-27B embedding). The runtime does not read the BF16 embedding
file after conversion; `tables.bin` costs about 1.0 GB of device memory.

## Engine integration

- `--spec solospec` adds `SpeculativeBackend::SoloSpec`; the options normalize
  `draft_tokens` to 31, reject `--lm-head-draft` / `--full-draft-head`, and
  require `--solospec-adapter`.
- Program setup allocates the SoloSpec round frame from the MTP decode frame
  (`MtpDecodeIngress`/`Egress` extended with `active_lanes`), persistent carry
  buffers and per-lane GDN scratch slots. Workspace planning reserves the draft,
  verify, acceptance and LiteTree scratch sizes. The Main KV entitlement reserves
  the 32-column verification block past the requested output window.
- `ProgramImpl::decode_solospec_batch` builds the host ingress, ensures the Main
  KV coverage, arms execution, and records `PendingKind::Speculative` with
  `record_width = width`; `resolve_speculative_pending` settles the GDN replay
  fold and commits the licensed prefix and bonus token like MTP.
- The draft block embeds either the carry top-8 mixture (`solospec_draft_batch`)
  or `[pending, mask, ...]` (`solospec_draft_tokens`, the LiteTree input). Full
  visible attention runs over the committed prefix plus the block; GDN layers
  run from the committed state into a scratch slot. The target verification is
  the ordinary causal `target_verify_accept`, so `--spec solospec` can reuse
  `target_verify_batch`, `GdnReplayRecords`, acceptance and hidden selection.
- Full-width rounds capture and replay CUDA Graphs (`solospec_graphs`): the pinned
  host ingress updates the device frame through the captured copy, and the draft
  token ids, cache positions, uniform full-visible positions and LiteTree root are
  device tensors computed from the copied ingress (`solospec_draft_ids`,
  `solospec_draft_positions`, `litetree_scores` device root). A round uses the
  graph only when it is full width (32, extent 31), carries no logprobs, and each
  row's active lane, KV table row and state source/destination slot match the
  captured row index; tail and non-canonical rows run the eager path.
- With LiteTree files, the draft head's final-normalized hidden (`[5120, 31]`
  columns 1..31), its top-20 masked log-softmax candidates and the pending token
  feed `litetree_scores`; `litetree_chain` writes the greedy best chain into the
  round's proposal slots. Near the output/context limit `extent` shrinks with
  the remaining budget and unused verify columns are marked invalid, mirroring
  MTP's `current_extents` / `target_valid_columns` handling.

## Verification record

Environment: RTX 5060 Ti 16 GB (`sm_120a`), CUDA 13.4, artifact
`Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.ninfer`, adapter `I:\model\loras\solospec`.

Builds and tests:

- `ninfer`, `ninfer-serve`, `ninfer-perplexity`, `ninfer_lora_test`,
  `ninfer_solospec_attention_test`, `ninfer_litetree_test` build.
- `ninfer_lora_test`: PASS (LoRA matrix product, plan, file, carry, blend, tree
  file); `ninfer_solospec_attention_test`: PASS (BF16 rel L2 0, INT8 rel L2
  8.63e-4, full-visible split-KV); `ninfer_litetree_test`: PASS (top-k order/log
  probs, score lattice max abs difference 1.43e-6 against the host oracle,
  chain).
- `tests/convert/test_solospec.py` and `tests/convert/test_litetree.py`: 11
  passed; `tools/convert/solospec.py` and `tools/convert/litetree.py` compile.
- Greedy correctness (token IDs): SoloSpec equals ordinary greedy on the
  64-token Fibonacci prompt in both `bf16` and `rk8v4`, and on the 16-token
  `Hi` prompt in `bf16`. On the 128-token "sky is blue" prompt the 32-column
  verification route agrees with MTP width-15 but differs from ordinary decode
  at token 25 (an existing verifier-width numerical parity difference, also
  present with `--spec mtp --draft-tokens 15`, not introduced by SoloSpec).
- Perplexity without an adapter: `5.618573` on `ppl-text.txt`
  (`--context 4096 --stride 2048`), unchanged from the baseline.
- KVMem with SoloSpec: a serve run at `--kvmem-budget 512 --kvmem-gen-reserve 256`
  completed a 303-token prompt and 568 generated tokens (crossing the 768-token
  device window with page swaps) without error. With the 27B server configuration
  `--kvmem-budget 36834 --kvmem-gen-reserve 2048` (resolved to a 38,848-token
  device window), both backends started and decoded on the same `rk8v4` artifact;
  `dflash2 --draft-tokens 4` measured 106.9 / 60.3 / 112.2 tok/s on the fib, sky
  and LRU prompts against SoloSpec's 67.2 / 20.8 / 59.0 tok/s with CUDA Graphs
  enabled (same prompt template, greedy, no ngram copy drafting). The 32-column
  two-pass SoloSpec round takes ~145 ms on this card (a 32-column draft pass plus
  a 32-column target verification pass) against ~45 ms for a DFlash2 round, so the
  decode gap on the RTX 5060 Ti is compute-bound rather than a launch-graph gap:
  enabling CUDA Graphs lifted SoloSpec by about 2-16% on the three prompts (CLI
  Fibonacci: 54.1 vs 53.1 tok/s bf16, 45.4 tok/s rk8v4; `CUDA Graph used` 20 MiB).

KVMem transfer/decode fixes and the 119k-token DFlash2 comparison (same artifact,
`--kvmem-budget 36834 --kvmem-gen-reserve 1024 --kvmem-host-mib 12288 --kvmem-keep`,
`--kv-dtype rk8v4 --spec dflash2 --draft-tokens 4 --ngram-draft-tokens 20`,
greedy, no thinking; prompt `119,123` tokens, `512` output tokens):

- The synced tree passed logical page IDs as `record_groups` to
  `DeviceKVPagePool::copy_to_host_records`/`copy_from_host_records`, disabling
  physical run merging and issuing 575 one-page copies per restore. Passing an
  empty `record_groups` view restores one strided copy; the 575-page H2D restore
  dropped from ~250 ms to ~115 ms.
- Host-only KVMem (`--kvmem-host-mib` without `--kvmem-disk-path`) no longer
  takes the asynchronous `StorageIoQueue` path: it waits inline and copies
  directly between the pinned staging buffer and host archive, matching the
  previous behavior; the SSD tier still uses the queue.
- `observe_memory_attention` during decode now samples one output row per 16
  eligible tokens instead of every accepted row of each speculative round. The
  old sampling ran `attention_page_mass` over the whole KV window for every
  round outside the decode batch and cost about 17% of DFlash2 decode time.
- Current build (no `--device-state-slots` forced, exact same flags as the
  backup): prefill **854.4 tok/s**, decode **242.5 tok/s** (API `timings`; server
  log `255.2 tok/s`), total 141.9 s. With the production bat's
  `--device-state-slots 0`: prefill **851.3 tok/s**, decode **239.3 tok/s**.
  Backup (`I:\llama\backup-kvmem-mbf-exp-dspine-20261124-0615`): prefill
  **833.2 tok/s**, decode **219.5 tok/s** (server log `230.3`), total 145.6 s.
  The current tree is now faster than the backup on both prefill and decode.
- SoloSpec KVMem smoke after the same fixes: 69,101-token prompt with a
  deliberately tiny device window (`--kvmem-budget 4098 --kvmem-gen-reserve 2048`,
  6,144 tokens) completed 64 generated tokens with 59/100 drafts accepted
  (prefill 1.09k tok/s, decode 109-110 tok/s, CUDA Graphs active) without error.

Measured decode throughput (same prompt, greedy, `--max-context 2048
--prefill-chunk 256`, RTX 5060 Ti 16 GB; AR with default CUDA Graph, SoloSpec
runs without graphs by design):

| Prompt / tokens | KV | `--spec none` | `--spec none --no-cuda-graph` | `--spec solospec` | Speedup vs AR | Solospec rounds / accepted length |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Fibonacci code, 64 | bf16 | 31.8 tok/s | 29.5 tok/s | 52.6 tok/s | 1.65x (1.78x vs eager) | 8 rounds, 7.88 tok/round |
| Fibonacci code, 64 | rk8v4 | 31.8 tok/s | — | 44.4 tok/s | 1.40x | 9 rounds, 6.89 tok/round |
| "sky is blue" prose, 128 | bf16 | 38.8 tok/s | — | 38.0 tok/s | 0.98x | 22 rounds, 4.64 tok/round |
| "sky is blue" prose, 128 | rk8v4 | 38.9 tok/s | — | 34.7 tok/s | 0.89x | 24 rounds, 4.25 tok/round |

The code-completion prompt gains from long accepted chains; prose acceptance is
shorter and the two full target-weight sweeps per round (draft + verify) exceed
AR's one sweep per token. The LiteTree branch tree is the reference's main
mitigation for prose; without it the tested prose cases are near parity/slightly
slower, as reported above.
