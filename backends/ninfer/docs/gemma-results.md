# Gemma 4 validation

Check the measurement setup and numerical tests.

[Return to Gemma 4 26B-A4B and 31B](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html)

## Measurements

An RTX 3090 (24 GB) at its 350 W power limit, CUDA 12.8; three repetitions each; `ninfer_bench`
over a 65,536-token slice of the perplexity corpus (its first stream, NInfer source text, tokenized
for Gemma) against `llama-bench` (llama.cpp `23b0202`, `-fa 1 -ngl 99`) on the same GGUF. Prefill is
tokens per second of a prompt of that length from an empty context; decode is 128 generated tokens
after a prompt of that length (llama.cpp: `tg128 @ d<N>`).

| Test | NInfer | llama.cpp |
|---|---:|---:|
| prefill 2,048 | 6,566 | 4,925 |
| prefill 10,000 | 6,045 | 4,697 |
| prefill 40,000 | 4,698 | 3,767 |
| decode, empty context | 215.4 | 168.6 |
| decode after 10,000 | 190.4 | 151.7 |
| decode after 40,000 | 162.2 | 135.7 |

Deriving the full-attention keys from the values and the eight-warp attention kernel moved decode
after 40,000 tokens from 148.5 to 162.2 tok/s (after 10,000: 182.6 to 190.4; empty context 216.2 to
215.4, within its spread) and halved those blocks' cache. Perplexity over eleven 8,192-token
windows of a NInfer source stream: 24.8036 with stored keys, 24.7948 with derived ones (the keys
are rounded from the F16 values rather than from the unrounded projection).

Chat requests in parallel streams to `ninfer-serve --max-concurrency N` (eight prompts, 384-token
greedy answers, three requests per stream) finish at 208.4 tok/s together for one stream, 310.1 for
two, 354.7 for three and 397.2 for four.

## Numerical checks

- The GGUF vector and matrix products at Gemma's widths (2816, 2112 and 704, the last two no whole
  number of the matrix kernel's 256-value steps) and the routed-expert GeGLU products match an FP64
  product of the decoded blocks (`ninfer_linear_gguf_test`, `ninfer_gguf_moe_geglu_test`); the
  decode attention (both head widths, stored and derived keys, several rows of one sequence at
  consecutive positions), its q8_1 output and the decode routing match FP64 oracles
  (`ninfer_gemma4_kernels_test`); Gemma's tool-call markup parses as streamed, a forced call
  from its seeded opener included (`ninfer_gemma4_output_test`, `ninfer_qwen3_5_frontend_test`).
- The KV-cache formats (`ninfer_gemma4_kv_test`), each of the eight quantized ones: the codes and
  scales a store writes, decoded on the host by the engine's codec oracles (and turned back in FP64
  for a rotated plane), stay within the coding's error of the rows stored; a ring's load and a prompt
  chunk's stored-and-replaced rows equal that host decode; and the decode attention over the planes
  matches FP64 attention over the host-decoded rows, for a sliding block (rotated keys, turned
  queries, NVFP4 values turned back) and a full-attention block whose keys derive from its plane.
  With an artifact and `NINFER_GEMMA4_KV` set, `ninfer_gemma4_assistant_real_test` also runs the
  assistant, a prefix checkpoint's restore, a host image's round trip through pages, and the
  prompt route against the decode route past the sliding window in that format: prefilled at once,
  the decode route's greedy text gets the same greedy tokens over its last 256 positions (all of
  them in every format but `k8v4`, 255 there). That text repeats itself by then, so this checks
  that a prompt chunk reads the stored window and its own stored rows, not their precision.
- The assistant: [`tools/reference/gemma4.py`](../tools/reference/gemma4.py) `--assistant` runs
  transformers' drafting algorithm in FP64 over the decoded GGUFs. On a 40-token prompt its three
  drafts after the greedy anchor (top-2 margins 15.4, 18.0 and 12.5 logits) are NInfer's
  (`ninfer_gemma4_assistant_real_test`, given an artifact). The same test verifies the anchor and
  the drafts in one pass and decodes them one at a time on another sequence: the logits are equal
  bit for bit.
- Shared prompt passes: `ninfer_gemma4_shared_prompt_real_test` (given an artifact) runs the prompts
  of four sequences in one pass, one past the 1,024-position window, and again with one cut over two
  passes. A pass repeats bit for bit, and each prompt reads the same bits beside other prompts of
  the same lengths. The next decode step lies nearer each prompt run alone than any other prompt run
  alone, and so do the passes' last logits, all but one in each check. With random tokens the 26B's
  rows lie up to 17.4 logits from alone (one chunk against two of the same prompt: up to 8.1), the
  31B's up to 1.3 (1.5).
- End to end, [`tools/reference/gemma4.py`](../tools/reference/gemma4.py), an FP64 NumPy forward
  of the model over the exactly decoded GGUF, is the oracle. NInfer agrees with it within the
  activation-quantization noise llama.cpp shows against the same oracle: over a 147-token WikiText
  window NInfer's total NLL is 1229.1 nats against the oracle's 1220.5, and on the last 64 targets
  of a fresh 256-token window llama.cpp gives 557.9 against the oracle's 555.7. Block by
  block, both engines drift from the oracle alike (about 10% relative error in the last blocks'
  hidden states for a 26-token prompt), the cost of 8-bit activations in a model this deep.
- The vision tower: [`tools/reference/gemma4_vision.py`](../tools/reference/gemma4_vision.py), an
  FP64 NumPy tower over the mmproj GGUF, is the oracle. transformers' own `Gemma4VisionModel` and
  embedder with the BF16 release's weights agree with it block by block within FP64 rounding (fed
  the same input, a relative error below 1e-7 per block). The QAT release's mmproj carries its own
  projection into the text model, up to 0.23 away from the BF16 release's, so the comparison
  projects with the GGUF's. On a 768 x 512 picture (260 soft tokens,
  `ninfer_gemma4_vision_real_test`, given an artifact) the device tower's soft tokens lie within
  2.2% relative RMS error of the oracle's, every token's cosine at least 0.988 (transformers' tower
  in BF16: 6.9% and 0.889); the CPU tower within 0.17% and 0.999998, the error of its BF16 output;
  the streamed tower equals the resident one bit for bit. The tower's kernels and the CPU tower's
  products, softmax and GeGLU match FP64 oracles (`ninfer_gemma4_vision_kernels_test`,
  `ninfer_gemma4_vision_cpu_kernels_test`), and the BF16 projections with BF16 or FP32 results the
  FP64 product (`ninfer_linear_bf16_a16_test`).
- The preprocessing matches transformers' `Gemma4ImageProcessor` on the same picture: the same
  patch grid and soft-token count, pixel values within 2.2 of 255 (mean 0.08), the two bicubic
  resamplers' difference.
- Compare perplexity with llama.cpp on whole fresh windows only: `llama-perplexity
  --ppl-stride` on this model does not reproduce its own fresh-window result for the windows after
  the first (a window scored alone gives 487.6 nats where the strided run reports 401.3), so its
  strided totals are not a reference here.
