# Grafts and adapters

Load a prompt prefix, apply LoRA weights or steer a response.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Prompt grafts

A prompt graft is a hidden conversation prefix, for example a system turn plus an assistant
acknowledgement, which the operator loads at startup and a request selects by name. Grafts are
[phantom-kv](https://github.com/lordx64/phantom-kv) containers (format_version 1): a safetensors
file plus a `.json` sidecar beside it. A `prefill_kv` graft carries token ids that NInfer replays;
a trained `softprompt_kv` or `direct_kv` graft carries cache state that NInfer writes directly
(both described below).

```bash
ninfer-serve model.ninfer --graft v1=grafts/qwen38-27b/v1.bin --graft red=grafts/qwen38-27b/red.bin
```

A request selects one with the top-level `"graft": "NAME"` field on OpenAI Chat Completions,
Responses (create and input token count) and Anthropic Messages. A name the server did not load
fails with `400 unknown_graft`, and a non-string value fails as a malformed `graft` field.

`--default-graft NAME` makes one loaded graft the default for requests that state none. It must
name a `--graft`, or the server refuses to start.

Grafts are local files; the repository and release archives ship none. `scripts/run.sh` and
`scripts/run.bat` pass `--graft NAME=<file>` for every `NAME.bin` with its `NAME.json` sidecar in
`grafts/<model key>/` beside `models/` (or `NINFER_GRAFT_DIR`), serve without grafts when there are
none, skip them under `NINFER_GRAFTS=off`, and pass `--default-graft` from `NINFER_DEFAULT_GRAFT`.

| request `graft` | without `--default-graft` | with `--default-graft D` |
|---|---|---|
| absent or `null` | none | `D` |
| `""` | none | none (explicit opt-out) |
| `"X"` | `X` | `X` |

A grafted request runs exactly as if the graft's hidden turns preceded its own messages. The
graft's tokens occupy positions `[0, n)` and the request's own rendered prompt starts at `n`. With
greedy decoding, output is identical to sending those turns as literal messages. The rendered
prompt should carry no system turn of its own, because the graft already holds one. Graft tokens
count toward `--max-context` and the reported prompt/input tokens.

A `prefill_kv` container also stores the cache state that phantom-kv computed for the graft
(attention K/V and Gated DeltaNet conv/recurrent state). NInfer does not inject that state for this
kind. It replays the graft's own token ids through its own prefill, which is exact for the loaded weights and KV
storage and covers every layer, including the MTP draft layer. The end of the graft is offered to
the shared-prefix cache, so conversations after the first reuse the whole graft instead of
re-prefilling it. When the shared catalog is already full of other prefixes, the engine's
admission rule for structural candidates admits the graft on its second use.

Startup validates each graft against the loaded model and refuses to start on any mismatch:
- the per-layer attention/linear-attention layout;
- the KV-head, conv and recurrent-state geometry;
- the sidecar's payload sha256;
- the replay ids against the vocabulary.

Trained `softprompt_kv` and `direct_kv` grafts carry no replayable token ids. Their stored K/V and
Gated DeltaNet state are instead written at startup into a pinned shared-prefix slot, and grafted
requests start from it. Because nothing is replayed, these grafts cover the text layers only: the
graft carries no draft-backend state, so under `--spec` the MTP or DFlash cache over the graft's
positions is zero-filled and the draft proposes without graft context there. Output is unchanged,
because the target verifies every proposal against the injected state; only the acceptance rate
can fall. Each one holds a Device StateImage and a shared-prefix slot for the life of the server;
startup adds them on top of `--device-state-slots` and `--max-shared-prefixes`, and a disabled
context cache refuses them. Grafted requests use the context cache like any other: the pinned slot
is the root, and later turns and shared prefixes are captured after it. In the prompt the graft's
positions are held by ids derived from the container's sha256, so a cached prefix is only ever
matched by requests using the same graft. With `--devices`, each layer's K/V and state are written on the device
of the stage that holds that layer. The pinned slot belongs to the checkpoint catalog, so a `--graft` selects
the catalog in place of the default hybrid prefix cache.

## LoRA adapters and control vectors

Qwen3.5-core models read two kinds of llama.cpp residual edits: control vectors, which every request
runs with, and LoRA adapters that remove one direction from the residual, which each request scales.
Gemma 4, Flint, Inkling 2, Qwen3.8-Flash-Next and DeepSeek-V4.1 refuse both at startup.

```bash
ninfer-serve model.ninfer --lora-scaled abliterate.gguf:0 \
  --control-vector-scaled happy.gguf:0.8 --control-vector-layer-range 10 40
```

A control vector is a llama.cpp control vector GGUF: F32 tensors `direction.N`, each added to the
residual after layer N (zero-based, N >= 1, as llama.cpp). `--control-vector` adds a file at scale 1,
`--control-vector-scaled FNAME:SCALE` at its own scale, and several files add up.
`--control-vector-layer-range START END` keeps only layers START to END; a range that keeps no layer
of the files refuses startup. The files, scales and range are part of the persisted cache's
fingerprint and of the disk tier's directory name, so a cache written without them is not read with
them.

A LoRA adapter is a llama.cpp LoRA GGUF (`general.type` `adapter`, `adapter.type` `lora`) for the
model's architecture (`qwen35` or `qwen35moe`). NInfer runs the form that abliteration tools write:
rank one at every site, the same `lora_b = -r` at every site, and sites only on `token_embd`,
`attn_output`, `ssm_out` and `ffn_down`. Each site's write o becomes o - s * alpha * r (r^T o), with s
the request's scale and alpha the file's `adapter.lora.alpha` (one without it). This is what llama.cpp
computes when the adapter's `lora_a` is r^T W, W being the site's weight. NInfer does not read
`lora_a` and does not check it against the weights: an adapter of another form steers the model
differently from llama.cpp. Startup refuses a rank above one, a `lora_b` that differs between sites,
any other projection (`attn_q`, the MoE experts and so on) and activated LoRA, naming the tensor.
At most 8 adapters load, and their edits add up. A PEFT adapter of any rank merges into an artifact
at [conversion](https://iamwavecut.github.io/ninfer-all/docs/custom-conversion.html#merge-a-lora-adapter).

A request scales the adapters with llama.cpp's `lora` field on every API:
`"lora": [{"id": 0, "scale": 1.5}]`. `id` is the adapter's position in the `--lora` and
`--lora-scaled` order. Each listed adapter runs at its scale and every other adapter at 0, so
`"lora": []` turns them all off. A request without `lora` runs each adapter at its startup scale,
which `--lora-init-without-apply` makes 0. An id past the loaded adapters fails with
`400 unknown_lora_adapter`; a malformed entry fails as a malformed `lora` field.
`GET /lora-adapters` lists `[{"id", "path", "scale"}]` with the startup scales. NInfer has no
`POST /lora-adapters`: the startup scales stay fixed while the server runs.

The adapter files and scales are part of a prompt's cache identity: a cached prefix serves only
requests that run the same adapters at the same scales, and requests whose scales are all 0 share
the cache of a server without adapters. The hybrid prefix cache keeps no state snapshot inside the
first 64-token block for a request with a nonzero scale, so such a request reuses whole blocks only.
Direct grafts (`softprompt_kv`, `direct_kv`) do not load beside adapters or control vectors, because
their stored state comes from the unedited model; `prefill_kv` grafts do. MTP and DFlash drafters
run unedited: the output stays the steered model's, because the target verifies every draft, but
the acceptance rate can fall.

Each adapter site is one more kernel per step. On an RTX 3090 with Ternary Bonsai 2 27B, a request
with AtomicChat's abliteration adapter at scale 1 decodes at 83.9 tok/s against the plain model's
90.9 (−7.8%) and prefills 1.4% slower; adapters loaded at scale 0 cost 1.8% of decode, and a
control vector on one layer 0.1%.
