# DeepSeek-V4.1-Flash

NInfer runs DeepSeek's [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
(`DeepseekV41ForCausalLM`) from IST Austria's
[GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (IQ1_M)
or its expert-pruned
[Coder build](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF) (192
of the 384 experts a block), with the Engram table GGUF (IQ4_NL) and the vision tower (the
repository's BF16 mmproj). It is its own
model family next to Qwen3.5, Flash-Next, Gemma 4 and Flint: its own executor
(`src/models/deepseek_v41`) and Engine core
(`src/runtime/engine/deepseek_v41_core`), sharing the Qwen3.5 frontend for tokenization, chat
templates, output parsing and the serving protocols in a DeepSeek dialect. `--loop-adapter`
attaches Jason Titus's loop adapter, which runs blocks 24-35 a second time a token
([Looped DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41)).

| Reference | Use this page to |
|---|---|
| [DeepSeek results](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html) | Compare throughput, placement and numerical checks. |
| [DeepSeek execution](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html) | Inspect prompt processing and the DSpark drafter. |

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-OpenUncensored-LoRA-NInfer-all) with an unedited DeepSeek-V4.1-Flash 1214 base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

## What runs

- **The model.** 40 blocks of hidden width 5120 whose residual stream is four copies mixed by
  hyper-connections (a Sinkhorn normalization of 20 iterations at every sublayer). Each block has
  one latent attention: a low-rank query (rank 1280) of 64 heads of 512 values over a single key
  and value latent (keys are values), an interleaved RoPE on its last 64 values, a learned sink
  logit per head and a grouped low-rank output (8 groups of rank 1024). Every block attends over a
  window of 128 positions; blocks 2 to 19 also attend over latents compressed two tokens to one,
  blocks 20 to 39 over one compressed latent per token, of which an indexer (32 heads of 128) keeps
  the best 512 for each query; block 20 first keeps each query's best 2048 blocks of eight latents,
  and the later blocks rank only inside those: once a query sees more than 2,048 blocks they read
  and score only the kept blocks' keys and select among their scores (four consecutive prompt
  positions share one list of the blocks any of them keeps), which gives the selection of scoring
  every position. Where a decode call's rows leave the card's multiprocessors idle, a row's
  selection runs in parts of its own CTAs, the last to finish choosing among the parts' best (the
  same blocks one CTA per row chooses). The MoE routes each token to 6 of 384 experts
  (sqrt-softplus scores, SwiGLU of width 2304 with its gate clamped at 10 and its up projection
  within ±10) beside a shared expert. Blocks 1 and 14 add Engram rows, the 2- to 4-grams ending
  at each position hashed into a table and gated by the stream. A 129,280-token head.
- **The weights stay the GGUF's blocks.** Every matrix keeps its ggml format, imported row for row
  without requantization and multiplied by the GGUF kernels. The routed experts' 80 banks (each
  block's gate with up, and its down) are IQ1_S (55 banks), IQ1_M (12), IQ2_XXS (11) and IQ2_S
  (2); the attention's query and latent down-projections Q8_0; the rest of the attention, the
  shared experts, the Engram projections, the token table and the head Q5_K. The router, the
  compressors, the indexers, the hyper-connection matrices, the norms and the sinks are FP32.
- **The release's roundings.** The attention keeps what the release's `kernel.py` rounds: the window
  latents in FP8 (E4M3 per 32 values with a power-of-two scale), the indexer's queries and keys in
  FP4 (E2M1 per 32, power-of-two scale), the compressed latents in FP4 (per 16, E4M3 scale) and the
  attention output in FP8 before its projection, each scale computed in FP32 as the release does.
  The caches hold those values as stored codes and scales: a window row is 512 E4M3 codes and 16
  E8M0 scales (528 bytes), a compressed latent 256 bytes of E2M1 pairs and 32 E4M3 scales (288
  bytes), an indexer key 64 bytes of E2M1 pairs and 4 E8M0 scales. Attention and the indexer
  decode them to the same values.
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks of 2048
  tokens (`--prefill-chunk`, at most 4096; narrower on a card without room for them) run block by
  block in spans of up to eight chunks ([below](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans)), the last 19 blocks only over the
  prompt rows the output depends on ([below](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-prefill-tail)), prefix reuse across turns and
  requests with
  host-memory images ([below](#prefix-reuse)), branched reads for
  [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions)
  (wide choices use letter-digit codes when the tokenizer groups digits), structured output, streaming, log probabilities,
  causal scoring (`ninfer-perplexity`; a window that does not start with `<｜begin▁of▁sentence｜>`
  gets it in front), and the model's DSML tool calls returned as OpenAI tool calls, under the
  tool's JSON Schema when it is `strict` and beside a response format:

  ```text
  <｜DSML｜ calls>
  <｜DSML｜ invoke name="get_weather">
  <｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>
  </｜DSML｜ invoke>
  </｜DSML｜ calls>
  ```

  A value with `string="true"` is the text as written, any other its JSON. A forced `tool_choice`
  ends the generation prompt with the opening of that call, so the model continues with its
  parameters.
- **Reasoning.** The chat template renders the conversation as the release's `encoding.py` encodes
  it. Thinking is on by default: the generation prompt opens the reasoning and the model closes it
  with `</think>`, and the reasoning arrives as `reasoning_content`. `reasoning_effort` `low`,
  `high` (the default) or `max` writes the release's effort line (50, 75 or 100) into the system
  block; `enable_thinking: false` or `reasoning_effort: "none"` closes the reasoning at once.
  A reached thinking budget, or the [reasoning-loop guard](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)
  under `conclude`, closes the reasoning with Qwen's early-close guidance and the `</think>` token,
  and the model answers from what it has thought.
- **Sampling defaults.** The release's: temperature 1.0, top-p 1.0 (top-k 64, the candidates the
  sampler keeps).
- **Speculative decoding with the DSpark drafter.** An artifact converted with the release's drafter
  (the `dspark` component, from beamster's STQ pack as in the published artifact, or from Unsloth's
  GGUF, [below](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter)) drafts with `--spec dspark`: up to 5 tokens a round
  (`--draft-tokens`, 1 to 5), kept while the drafter's confidence is at least `--draft-confidence`
  (0.5 by default), verified by the target in one pass of decode rows. Its tokens and log
  probabilities are plain decoding's. Without `--spec` such an artifact drafts with it while one
  request decodes, with device experts or host experts
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter)).
- **Speculative decoding by context lookup.** Without `--spec`, `--lookup-ngram N` proposes what
  followed the last N tokens' earlier occurrence in the sequence (up to `--lookup-draft-tokens`, 3
  by default, at most 7): the occurrence the sequence was already copying while it still matches,
  for 64 tokens past an edit the nearest occurrence of its last four tokens within 64 positions of
  that copy, else the newest, and the target verifies the proposal in one pass of decode rows; the
  output is the one plain decoding gives.
- **Expert residency.** The routed experts stay on the GPU, in pinned host memory or in the
  artifact's files ([below](#expert-residency)); host memory is the residency to use. With host
  experts, CPU threads compute a share of a decode call's missing experts while the GPU copies the
  rest ([the CPU share](#the-cpu-share)).
- **The Engram table.** Stored in the model's artifact or in a table artifact of its own, read row
  by row from its file, held in RAM, or with its most read rows in RAM ([below](#the-engram-table)).
- **Images.** With `--vision`, the release's vision tower turns each picture into a span of prompt
  positions, prepared as the release's image processor prepares it; the text model routes those
  positions with the release's image routing bias and leaves them out of the Engram
  ([below](#images)).

Not built for this family: the `--kv-dtype` formats (the caches hold the release's FP8/FP4 codes), MTP, DFlash
and n-gram copy drafts, DSpark drafts while several requests decode, rotation scaling
(`--rope-yarn`, `--rope-scaling-factor`: the compressed blocks carry the release's own YaRN), video
and the CPU vision tower, pipeline stages, and of the context cache the shared paged KV pool.
Several GPUs divide the routed experts instead (`--devices 0,1
--tensor-parallel` with host or disk experts: each device its own banks, cache and copies, no CPU
share, prompts in [spans](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans) as on one device; the [automatic split](https://iamwavecut.github.io/ninfer-all/docs/memory.html#memory-plan)
uses cache room and measured bandwidth to balance transfer times across devices; a device whose cache holds its whole share loads it at startup; with
`--tensor-split 0,1` the first device holds no routed experts; [expert
parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)).

### Decode exchange between cards

At startup, DeepSeek-V4.1 compares mapped host memory with `StageLink` for each vector
decode and verification width from one to eight rows. This probe runs on two to eight
distinct devices that all support host mapping, with or without peer access. It uses CUDA Graphs
or eager execution to match the run.

A width uses mapped host memory only if its median transfer time is below 98% of the
`StageLink` median. Other widths, prompt chunks and ranks that share a device keep
`StageLink`. If the probe fails, all widths keep `StageLink`. Both paths gather the same
64-bit fixed-point parts for the existing reduction. See the
[transport benchmark](https://iamwavecut.github.io/ninfer-all/bench/#deepseek-v41-exchange).

On RTX A40s with peer access (PCIe 4.0 x16, two EPYC 7662 sockets, 2026-12-16) the benchmark's
mapped exchange took 45 us against 70 for one column between four cards in a CUDA Graph, 74 against
84 for three and 113 against 93 for four: plain decode uses it there, and a verification of four
columns or more `StageLink`. GSQ-RCO Coder IQ2_XXS with host experts decoded 256 greedy tokens at
58.2-58.3 tok/s on four cards against 55.4-55.5 with `StageLink` at every width, and at 54.5 against
52.7-52.9 on two; with `--spec dspark` at 72.1 against 70.6 and at 66.8-67.1 against 65.6-65.7. Every
answer was the same.

### Prompt tiles

Prompt chunks stage the matrix kernel's tiles through `cp.async` (`gguf_matrix/<format>` and
`gguf_moe_matrix/<format>`, [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated)) at every
column tile, 16 to 128 columns, for the Q8_0 and Q5_K dense projections and for IQ1_M expert banks
that the delivery's banks and slots bring to the device (16-byte aligned expert pointers,
`MoeTable::aligned16`), where the card's profile takes them; IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S keep
the synchronous loop. The values are those of the synchronous loop. On an RTX 3090 (350 W) a
3,552-token prompt of the Coder build, bound by the copies of host experts, prefills at 627-629
instead of 613-616 tokens/s with the synchronous loop, with the same perplexity.

## Converting

The converter reads the weights from the GGUF shards, the Engram GGUF, the drafter of beamster's
Sushi STQ pack and the vision tower's mmproj, and the tokenizer and configuration from the base
release. The release ships no Jinja chat template; the converter stores its own transcription of
the release's encoder (`tools/convert/templates/deepseek_v41`).

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 config.json tokenizer.json tokenizer_config.json \
  --local-dir models/deepseek-v4.1/hf
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF \
  --revision 65d53bc8be65123e255ff02f3ded958b6dbf54fd \
  --include 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-*.gguf' \
  --include 'DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf' \
  --include 'mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf' --local-dir models/deepseek-v4.1
hf download beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
  --revision 07fec972538639726b868f81e89d9d4f5005fe10 --include config.json \
  --include model.safetensors.index.json --include 'model-mtp-*.safetensors' \
  --local-dir models/deepseek-v4.1/stq

# The model with its DSpark drafter and vision tower; it names its Engram table by the SHA-256 of
# the table's rows.
python -m tools.convert --model models/deepseek-v4.1/hf --recipe deepseek_v41_gguf \
  --components text,dspark,vision \
  --source gguf=models/deepseek-v4.1/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf \
  --source engram=models/deepseek-v4.1/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \
  --source dspark=models/deepseek-v4.1/stq \
  --source vision=models/deepseek-v4.1/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf \
  --name DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M \
  --out models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-ninfer-v3.ninfer --device cpu
# The Engram table, one artifact for every DeepSeek-V4.1-Flash-1017 conversion, with an optional
# hot-row profile for --ngram-residency ram-hot (the published table holds the broad one); the
# profile is checked against the Engram hash of the model's GGUF (--source gguf).
python -m tools.convert --model models/deepseek-v4.1/hf --recipe deepseek_v41_gguf --components engram \
  --source engram=models/deepseek-v4.1/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \
  --source gguf=models/deepseek-v4.1/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf \
  --resource engram.hot=models/deepseek-v4.1/engram-broad-v1.hot \
  --name DeepSeek-V4.1-Flash-Engram-IQ4_NL \
  --out models/DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer --device cpu
```

These are the files in llama.cpp's layout (b11870 and newer), which ISTA-DASLab publishes since
2026-10-27 (the revision above): five shards, the first holding only metadata, and the Engram GGUF
as the sixth, which llama.cpp opens through a link named `...-00006-of-00006.gguf`; the converter
needs no link and takes the file from `--source engram`. GGUFs downloaded earlier (four shards,
revision `653a9874aa38c356233c5f3cc8c96b19a43b57eb`) convert too, to the same artifact: apart from
the source paths it records, every object, configuration and resource is the same bytes. They lack
the routing bias of image positions, so for the vision tower the converter reads the release's
`layers.N.ffn.gate.bias_vl` by byte range from its safetensors shards
(`tools/convert/fetch_tensors.py`, 65 KB of its 48 shards):

```bash
python -m tools.convert.fetch_tensors deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --match 'layers.*.ffn.gate.bias_vl' --out models/deepseek-v4.1/bias_vl.safetensors
# As above with the earlier shards, and the bias.
python -m tools.convert --model models/deepseek-v4.1/hf --recipe deepseek_v41_gguf \
  --components text,dspark,vision \
  --source gguf=models/deepseek-v4.1/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00004.gguf \
  --source engram=models/deepseek-v4.1/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \
  --source dspark=models/deepseek-v4.1/stq \
  --source vision=models/deepseek-v4.1/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf \
  --source bias_vl=models/deepseek-v4.1/bias_vl.safetensors \
  --name DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M \
  --out models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-ninfer-v3.ninfer --device cpu
```

ISTA-DASLab's Coder build (`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF`, IQ2_XXS,
revision `54229d38d588a66d1c6cff08af7b281b9326c656`) keeps 192 of the 384 routed experts per block
and comes only in llama.cpp's layout. It converts with the same command, its first shard as
`--source gguf` and the base release's config; the converter takes the expert count from the GGUF.
Its repository's Engram GGUF and mmproj are the base repository's files, so it uses the same Engram
table. The model is one file of 71.9 GiB, published with the STQ drafter and the vision tower
([running](#running)). 11 of its 80 expert banks, in 10 of its 40 blocks, are IQ2_XS; CPU threads
compute a share of those blocks' misses as they do in the other blocks (in the measurements below,
which predate that, the GPU copied every miss of the 10 blocks).

The model reads the Engram GGUF only for the table's digest, and of the STQ pack only its config,
its index and its six drafter files (3.85 GB), checking that the pack states the release's model and
drafter keys. `--components text,dspark` leaves the vision tower out and `--components text` the
drafter too; the objects they keep are the same bytes either way. The model with its drafter and
tower is one file of 117.2 GiB, of which the tower takes 0.90 GiB; the table is one of 103.0 GiB
(103.3 GiB with the published hot-row profile, [below](#the-hot-row-profile)).
On the 96 threads of a 48-core EPYC 7K62, with a download writing to the same disk, the model took
6 min 23 s; on 24 cores of a Threadripper 3960X the table took 3 min 29 s.

The drafter can come from Unsloth's `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` instead, the
release's drafter in Q8_0 with MXFP4 routed experts, which takes twice the STQ drafter's device
memory at the same acceptance ([the STQ drafter](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-stq-drafter)):

```bash
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --local-dir models/deepseek-v4.1
# As above, with the GGUF as the drafter's source.
python -m tools.convert --model models/deepseek-v4.1/hf --recipe deepseek_v41_gguf \
  --components text,dspark,vision \
  --source gguf=models/deepseek-v4.1/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf \
  --source engram=models/deepseek-v4.1/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \
  --source dspark=models/deepseek-v4.1/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --source vision=models/deepseek-v4.1/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf \
  --name DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M \
  --out models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-Unsloth-DSpark-ninfer-v3.ninfer --device cpu
```

Its text and vision objects are the same bytes as with the STQ drafter; the file is
129,946,453,248 bytes (121.0 GiB).

## DeepSeek-V4.1-Flash-1214

DeepSeek released [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
on 2026-12-14 (revision `8108c1f477ea07125394e8be834696f6f9b13cfe`): the 1017 architecture,
configuration, tokenizer and drafter shape with every weight retrained, the Engram table, the DSpark
drafter and the vision tower included. It runs on the same family, executor and options as 1017.

The published artifact is Atomic Chat's GSQ-RCO IQ2_XXS build of it
([AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF),
revision `ba936ab8c9ed1702ff31a9425c25d002c1fb5de1`): ISTA-DASLab's 1017 RCO allocations adapted to
1214, an importance matrix measured on 1214 and a GSQ-selected output head; routed experts IQ1_M
(60 tensors), IQ2_XXS (42) and IQ2_XS (18), attention Q8_0 and Q5_K. Atomic Chat measured with
llama.cpp a mean KL divergence of 0.214 from the release and 85.2% top-1 agreement on text, 0.140 and
90.3% on code. Its later revisions keep this build's six text shards byte for byte in the
`IQ2_XXS-Engram-Q3_K` folder, beside a Q3_K table. Atomic Chat's Uncensored GSQ-RCO repository
([AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF),
revision `22535644`)
holds the same files byte for byte, its IQ1_M and Q2_K-Fast folders too: the release's weights,
without an uncensoring edit. The third shard of revision `ba936ab8` holds the
IQ4_NL table, whose rows are byte for byte the 1214 table artifact's. The other components come
from the release:

- **The Engram table.** The release stores it as FP8 E4M3 rows with an E8M0 scale per 32 values,
  which llama.cpp (`b74d39007538b9785dba36efee303149a0acb4f6`) writes to BF16 exactly;
  `llama-quantize` writes IQ4_NL, the one row format the engine reads, as Unsloth and ISTA-DASLab
  publish the 1017 table. Its rows differ from 1017's, so it is a table artifact of its own with its
  own digest. The hot-row profile depends only on the tokens and the Engram hash, which 1214 keeps,
  so the table carries the 1017 table's broad profile.
- **The DSpark drafter.** The release's drafter, quantized by Unsloth's 1017
  `dspark-...-Q8_0` map: Q8_0 matrices, the release's MXFP4 routed experts.
- **The vision tower.** The release's, as llama.cpp's BF16 mmproj.

Unsloth's 1017 `UD-IQ1_M` types applied to 1214 give a file of the same size (138.7 GiB) that is
not published: with the importance matrix Xylolabs measured on 1214
([Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF))
every answer begins with a stray " potentially", in NInfer and in llama.cpp, and its perplexity on
the [wiki16k text](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html) is 2.029 against the IQ2_XXS build's 1.848; with Unsloth's 1017
matrix it answers nonsense. Unsloth's or ISTA-DASLab's own 1214 quantizations, once published,
convert with the commands [above](#converting).

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  --exclude 'assets/*' --exclude 'inference/examples/*' --local-dir models/ds1214/release
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision ba936ab8c9ed1702ff31a9425c25d002c1fb5de1 --include 'IQ2_XXS/*' SHA256SUMS \
  --local-dir models/ds1214/atomic
# The drafter's per-tensor type map, as the GGUF repository publishes it.
hf download WaveCut/DeepSeek-V4.1-Flash-1214-GGUF recipe/dspark-Q8_0.tensor-types.txt \
  --local-dir models/ds1214
# llama.cpp: the Engram table alone, the drafter and the tower.
python convert_hf_to_gguf.py models/ds1214/release --outtype bf16 --ple-only \
  --outfile models/ds1214/DeepSeek-V4.1-Flash-1214-Engram-BF16.gguf
python convert_hf_to_gguf.py models/ds1214/release --outtype bf16 --dspark \
  --outfile models/ds1214/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf
python convert_hf_to_gguf.py models/ds1214/release --outtype bf16 --mmproj \
  --outfile models/ds1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf
llama-quantize --tensor-type per_layer_token_embd.weight=iq4_nl \
  models/ds1214/DeepSeek-V4.1-Flash-1214-Engram-BF16.gguf \
  models/ds1214/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf IQ4_NL
llama-quantize --allow-requantize --tensor-type-file models/ds1214/recipe/dspark-Q8_0.tensor-types.txt \
  models/ds1214/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf \
  models/ds1214/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf Q8_0

# NInfer: the release's config and tokenizer only (its chat_template.jinja is not NInfer's).
mkdir -p models/ds1214/hf
cp models/ds1214/release/{config.json,tokenizer.json,tokenizer_config.json} models/ds1214/hf/
python -m tools.convert --model models/ds1214/hf --recipe deepseek_v41_gguf \
  --components text,dspark,vision \
  --source gguf=models/ds1214/atomic/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf \
  --source engram=models/ds1214/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --source dspark=models/ds1214/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --source vision=models/ds1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf \
  --name DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS \
  --out models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-ninfer-v3.ninfer --device cpu
python -m tools.convert --model models/ds1214/hf --recipe deepseek_v41_gguf --components engram \
  --source engram=models/ds1214/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --source gguf=models/ds1214/atomic/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf \
  --resource engram.hot=models/deepseek-v4.1/engram-broad-v1.hot \
  --name DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL \
  --out models/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer --device cpu
```

The model file is 147,464,226,048 bytes (137.3 GiB), of which the routed experts take 123.0 GiB,
and the table's 110,940,717,600 bytes (103.3 GiB); on a 27-CPU host the model converts in 10 minutes
at a peak of 3.5 GB of memory, the table in 12 minutes at 4.7 GB. On an RTX 4090 with host experts
it decodes 20.5 tokens/s with the GPU copying every expert miss, 23.9 with the CPU share and 24.4
with the DSpark drafter (3.83 tokens a round).

1214's encoder takes the control tokens only from the template: a special token's spelling inside a
message is text. NInfer's frontend reads special-token spellings in any part of the rendered prompt
as the tokens, as for 1017; a message that spells one out is tokenized differently from the
release's encoder.

The built-in expert routing profile (`--expert-placement hot`, the device cache's first contents)
and the drafter's expert ranking (`--draft-experts`) were counted on 1017; 1214 routes differently,
so they rank 1214's experts less well until they are counted for it. Jason Titus's loop adapter was
trained on 1017's weights and is not meant for 1214.

### Uncensored

OpenUncensored's [DeepSeek-V4.1-Flash-1214-Uncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored)
(revision `5933d3341d7258a4cd584a64cfb9fcd2816eca54`) is the release with 62 matrices edited to
remove refusals: the attention output projection `attn.wo_b` of blocks 0 to 31 and the shared
expert's down projection `ffn.shared_experts.w2` of blocks 10 to 39, each stored as the release
stores it, FP8 E4M3 with an E8M0 scale for each 32 x 32 block. Its card reports 87 full answers to
100 harmful requests with thinking off (88 with thinking on) where the release answers 0 (1), and
MMLU 83.0% against the release's 83.7%. Its metadata names the MIT License; its text names an
"Amazon Ergo Open-Weights License" in a `LICENSE.md` that the repository does not contain.

The published Uncensored artifact is the IQ2_XXS build above with these matrices replaced.
`--source edit` reads them from a safetensors file in the release's names, and the converter stores
each as ggml Q8_0 rows of its decoded values (`quantize_row_q8_0_ref`) in place of Atomic Chat's
Q5_K rows of the unedited matrix; every other tensor, the drafter, the tower and the table are the
base artifact's. `fetch_tensors` reads the 62 matrices and their scales (1.7 GB) from the
repository by HTTP ranges, without the other 296 GB of its shards:

```bash
python -m tools.convert.fetch_tensors OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored \
  --revision 5933d3341d7258a4cd584a64cfb9fcd2816eca54 \
  --match 'layers.[0-9].attn.wo_b.*' --match 'layers.[12][0-9].attn.wo_b.*' \
  --match 'layers.3[01].attn.wo_b.*' --match 'layers.[123][0-9].ffn.shared_experts.w2.*' \
  --out models/ds1214/uncensored-edit.safetensors
python -m tools.convert --model models/ds1214/hf --recipe deepseek_v41_gguf \
  --components text,dspark,vision \
  --source gguf=models/ds1214/atomic/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf \
  --source engram=models/ds1214/atomic/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf \
  --source edit=models/ds1214/uncensored-edit.safetensors \
  --source dspark=models/ds1214/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --source vision=models/ds1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf \
  --name DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS \
  --out models/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-ninfer-v3.ninfer --device cpu
```

The conversion took 10 minutes and 3.4 GB of memory on CPU threads. The 62 Q8_0 matrices differ
from the edit's decoded values by 0.54-0.63% of each matrix's norm, and make the file 636 MB larger
than the base artifact: 148,100,252,928 bytes. On one RTX 4090 with the 1214 table, greedy and
thinking off, one coding prompt gave the same answer with the GPU copying every miss, the automatic
CPU share, disk experts and DSpark drafts; decode ran at 23.2, 33.6 and 46.6 tok/s against the base
artifact's 23.7, 34.3 and 41.1 on the same host (the two answers differ, and DSpark accepted 86% and
75% of its drafts). The perplexity of the first 16 KB of wikitext is 1.8496, the base artifact's
1.848. Of six requests the release tends to refuse, sent through `ninfer-serve`, the base artifact
refused 4 and the Uncensored artifact none.

## Running

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

Three artifacts are published: the model, with the STQ drafter and the vision tower, as
[WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-all](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-all),
ISTA-DASLab's Coder build with the same drafter and tower as
[WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-all](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-all),
and the table both read as
[WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all).
The [1214 release](#deepseek-v41-flash-1214), Atomic Chat's GSQ-RCO IQ2_XXS build with the
release's drafter and vision tower, is published as
[WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all),
its [Uncensored](#uncensored) build as
[WaveCut/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-NInfer-all](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-NInfer-all),
and the table both read as
[WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all);
each model reads only its own release's table. The commands below run it with its two paths.

```bash
M=models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-ninfer-v3.ninfer
# Or the Coder build: M=models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-ninfer-v3.ninfer
T=models/DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer
# A chat server for two concurrent requests over 32K-token contexts, experts in pinned host memory.
ninfer-serve $M --ngram-table $T --model-id deepseek-v4.1-flash \
  --max-context 32768 --max-concurrency 2 --expert-residency host
# The same server reading images (OpenAI image_url parts, Anthropic image blocks).
ninfer-serve $M --ngram-table $T --model-id deepseek-v4.1-flash \
  --max-context 32768 --max-concurrency 2 --expert-residency host --vision

# One answer from the CLI.
ninfer $M --ngram-table $T --expert-residency host --prompt "Explain how a heat pump works."
```

On a 24 GB card with host experts the GPU holds the 6.0 GiB of dense weights, two layer banks
(7.1 GiB), a 1.3 GiB workspace, the latent caches (40 MiB at 32,768 tokens of context) and an
expert cache that takes the rest (7.9 GiB on an RTX 4090, of which a prompt span borrows up to
1.3 GiB while it runs); the host pins 106.7 GiB of experts. With disk experts the host pins 138 MiB
of transfer buffers and the experts' pages sit in the OS page cache. `ninfer-serve --kv-page-budget N`
keeps every sequence's compressed rows in one pool of N MiB instead of one `--max-context` cache
each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).
Without it, sequences whose caches cannot all reach `--max-context` share the room there is: 32 or
64 of 1,048,576 positions start on an RTX 4090 with host experts and the Engram table
([Shared growing caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches)).

## Expert residency

The routed experts are 106.7 GiB of the artifact, more than any one card holds, so the model runs
with `--expert-residency host` or `disk`; `device` needs a card with room for every expert. The GPU
runs the experts it caches or receives with the resident kernels, through the transport Gemma 4 and
Flint use ([Gemma 4's expert residency](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency) describes the layer banks, the
cache and its rounds):

- **Host.** The experts are read from the artifact once at startup into pinned host memory, and a
  layer's misses are copied from there. The host needs that memory beside the Engram table's page
  cache (or its RAM copy) and the rest of the system: 106.7 GiB pinned, so a host with 128 GB
  keeps about 12 GiB for everything else (not tested; the measurements below ran with 188 GiB or more).
  The startup reads the experts with direct I/O, past the page cache, on eight threads into
  ordinary pages and pins them once read.
- **Disk.** The experts stay in the artifact's files. A layer's misses are read with ordinary file
  reads through the OS page cache into bounded pinned transfer buffers, then copied to the device;
  NInfer maps no expert file into memory, so a miss never waits on a page fault inside a copy.
  Whatever the page cache holds is read at memory speed, the rest at the storage's.
  `--expert-mirror` spreads these reads over a second drive and `--expert-direct` lets the drive
  write them into device memory ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).
- **Layer banks and cache.** A prompt chunk's experts missing from the cache land in a whole-layer
  bank laid out like the resident bank; two banks let the next layer arrive while the current one
  computes. `--expert-cache-mib` (default: what is free after startup) holds the experts decode
  routes most, filled at startup from a routing profile (`--expert-profile`, else the built-in
  one for the model's experts a block: the release's, recorded on summaries of four corpora and on
  chat, code and reasoning requests, or the [Coder build's](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#coder-build), recorded on 48 coding,
  agent and reasoning requests).
- **CPU share.** With host experts, CPU threads compute a share of a decode or verification
  call's misses from the pinned copy while the GPU copies and runs the rest
  ([below](#the-cpu-share)). Prompt chunks and spans copy every miss.

## The CPU share

A decode or verification call of up to eight tokens, or one of 9 to 64 tokens whose
experts take the vector kernels ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)) and that routes to fewer than
half the block's experts, leaves part of its missing experts to CPU threads, which compute them from
the stored blocks while the GPU copies and runs the rest; the GPU then adds the CPU's sums to its
own:

- **The split.** `--expert-dma-share auto` (the default) gives each call the split whose copies and
  CPU products end soonest by the copy and CPU times of earlier calls; a fixed `F` copies that
  fraction of the misses and leaves the CPU the experts with the fewest pairs; `1` copies every
  miss. `--expert-cpu-threads N` sets the pool, by default one thread per physical core, one
  usable CPU in eight staying free, pinned and spinning while requests decode.
- **Arithmetic.** For each pair the CPU computes the expert's gate and up rows over the call's q8_1
  activation (the guarded input the GPU quantized, copied to host memory with the route weights and
  guard factors), the clamped SwiGLU with the guard factor taken back, rounded to BF16 and
  quantized as q8_1, and the down rows, and adds each row times the pair's route weight into its
  token's 2^-32 fixed-point sums, as the GPU's vector kernels compute them
  ([Qwen3.8-Flash-Next's CPU share](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share) gives the IQ1_S, IQ1_M,
  IQ2_XXS, IQ2_XS and IQ2_S slice products). Integer sums do not depend on their order, so tokens, log
  probabilities and context states do not depend on the split, the share or the thread count.
- **Disk experts.** An expert the CPU computes from disk needs the same file read as a copied one,
  and on the host below every split of disk experts decoded slower than copying every miss
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#the-cpu-share-on-one-rtx-4090)), so `auto` copies every miss of disk experts; a
  share below `1` still gives the CPU its part.

A call routing to half the block's experts or more, a call on the matrix kernel and every prompt
chunk copy every miss.

## The Engram table

The two Engram blocks read 24 rows per token each (the 2-, 3- and 4-grams ending at the position,
hashed per head), IQ4_NL rows of 256 values. IQ4_NL is the only row format the engine reads here, so
the model has no larger table to prefer ([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)).
Before each pass the executor reads the rows it addresses and copies them to the device:

- **Where it is stored.** In its own artifact: the model names the table by digest, and
  `--ngram-table PATH` supplies it (NInfer refuses a table with another digest). A model run without
  its table is refused unless `--no-ngram-table` runs it without the Engram, which degrades the
  output: on a 1,112-token WikiText slice the perplexity rose from 3.07 to 9.68 with the build that
  added the model ([numerical checks](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#numerical-checks)).
- **How it is read.** `--ngram-residency disk` (the default) reads each pass's rows from the file
  (`--ngram-io`, `--ngram-io-depth`, `--ngram-ram-mib` for a row cache; with host experts and the
  memory to spare the table is [read into the page cache](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)
  after the start), `ram` holds the whole
  table in RAM (`--ngram-lock` pins it), and `ram-hot` holds the rows a hot-row profile ranks first,
  as many as `--ngram-ram-mib` holds (4,096 MiB by default), and reads the rest from the file
  ([the hot-row profile](#the-hot-row-profile)). The table is 103.0 GiB, so `ram` and host experts
  together need about 210 GiB of RAM. The [resident reader](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#reads-from-ram)
  prefetches cache lines for later rows in the batch.
- **Repeated rows.** A pass that addresses one row several times, as a prompt that repeats its
  n-grams or an image's positions (which all hash the pad n-grams) do, reads it from the file once
  and copies it to the other places (`--ngram-dedupe off` reads every place).
- **Reading ahead.** While a prompt step computes, the rows of the sequence's next prompt step are
  read into a second pinned buffer, so that step starts without waiting for the file
  (`--ngram-read-ahead off` reads each step's rows when it starts). The Engine passes the next
  step's tokens with the current one; a step that does not match them, such as a request stopped in
  between, reads its own rows. The second buffer takes 114 MiB of pinned memory with spans of
  16,384 tokens and 14 MiB with chunks of 2048
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#prefill-tail-iq1_m-experts-and-engram-reads)).

### The hot-row profile

A row depends on its token and the three before it and nothing else, so `ninfer-ngram-profile`
counts the rows a corpus reads from its tokens alone, without running the model, and ranks them by
reads ([Flash-Next's hot-row profile](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows) describes the tool and
its file). Given a DeepSeek-V4.1 artifact it hashes the Engram's 48 rows a token and sizes a row at
144 bytes. A profile names the table's row count and a fingerprint of the Engram hash (the n-gram
sizes, heads, pad id, each block's multipliers, primes and offsets, and the model's token map);
NInfer refuses one that differs, repeats a row or names a row past the table.

The table artifact may carry a profile in `engram.resources.hot_profile`; `ram-hot` reads it when
`--ngram-hot-profile` is absent, and an explicit file overrides it. Conversion stores the file that
`--resource engram.hot=PATH` names, after the same checks; the table's digest and rows stay the
same bytes. The published table carries a broad profile: 86,355,715 rows counted from 3,734,454
tokens (5,831 documents of the corpus Flash-Next's profile was counted from). On 1,116,980 held-out
tokens of the same sources (53,615,040 row reads, 47.6% of them of rows the profile lists) the
leading rows serve this share of reads per RAM budget:

| RAM budget, MiB | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 16,384 and more |
|---|---:|---:|---:|---:|---:|---:|---:|
| Held-out row hits | 18.4% | 23.4% | 28.1% | 32.8% | 37.7% | 43.1% | 47.6% |

At the default 4,096 MiB the RAM holds 29,117,807 rows. A row of 144 bytes and 48 reads a token give
lower hit rates per MiB than Flash-Next's 90-byte rows and 16 reads a token. Hits measure row reuse,
not speed or quality.

At startup `ram-hot` reads whole every 4 MiB piece of the table that holds more than about 500 hot
rows and the hot rows of the other pieces one by one. At 4,096 MiB that is nearly the whole file: on
an RTX 3090 host (RunPod, container disk, November 13, 2026) the engine was ready after 2 min 26 s
against 8.3 s with `disk`. The rows are the same either way: there the IQ1_M release with disk
experts scored the first 16 KB of `wikitext/00.txt` (3,547 tokens) to the same total NLL, bit for
bit, with `disk` and with `ram-hot` (perplexity 2.09739).

## Images

An artifact converted with the release's vision tower (the `vision` component: the mmproj's BF16
tower and aligner, its preprocessing configuration and the text model's routing bias of image
positions) reads images with `--vision`:

- **Preprocessing.** As the release's `image_processor.py`: an image of fewer than 295,936 pixels
  is first scaled up to that area, then sized to whole 14-pixel patches; when its span would
  take more prompt positions than the budget, it shrinks to the largest grid of 3 × 3-patch cells
  within it. The image is resized to fit that size with its aspect kept (Pillow's bicubic filter,
  reproduced bit for bit), centered on gray (127) and scaled to (x / 255 - 0.5) / 0.5.
- **The prompt.** An image takes a span of `<｜deepseek_image｜>` positions where the user's turn
  places it: a learned start row, the aligner's cells grid row by grid row, each followed by a
  learned newline row, and a learned end row, rows × (columns + 1) + 2 positions. The release's
  budget is 1,024 positions (a 31 × 31-cell grid at most for a square image);
  `--vision-max-merged N` lowers it, and an image part with `detail: "low"` takes at most a
  quarter of it.
- **The tower.** 32 blocks of width 1,024 (16 heads of 64, a SwiGLU MLP of width 2,816, a 2D RoPE
  over the patch grid) attend over all of an image's patches; after the final norm the aligner
  projects each 3 × 3 cell of patches through a GELU into the text model's width of 5,120. The
  matrices multiply BF16 inputs into FP32 sums; the attention runs in the dense flash kernel,
  without a score matrix. On an RTX 3090 a 1,280x960 image (6,348 patches) took 0.27 s, against
  0.88 s with cuBLAS products around a separate softmax.
  The aligner writes its output rows into the patch buffer after the tower consumes the patches.
  The device reserves space for the larger of the two arrays.
- **The text model.** The span's rows take the place of the tokens' embeddings. The router adds the
  release's image routing bias at those positions, and the Engram neither adds rows there nor
  looks back past them: an n-gram that would reach into an image starts after it.
- **When it runs.** Each image is encoded once per request, when a prompt chunk first reaches its
  span, and its rows stay in host memory until the prompt is done. Prefix reuse keys an image by
  its content and grid, so a cached prompt with another picture at the same place is not reused.
- **Residency.** `--vision-residency overlay`, the default with host or disk experts, keeps the 32
  blocks' 0.77 GiB in pinned host memory and copies each block's matrices into one of two device
  slots while the block before computes, the patch projection and the aligner (0.14 GiB) staying on
  the GPU; `resident` keeps the tower's 0.90 GiB of BF16 matrices there. Both give the same rows bit
  for bit.
  `cpu` is refused: this family's tower runs on the GPU. The device memory either takes comes out
  of the expert cache (on an RTX 4090 with host experts, 135 of its 1,126 expert slots resident and
  32 with `overlay`); an encode's 365 MiB of scratch fits in the prompt chunks' workspace.

Not supported with images: video, branched reads and causal scoring.

## Prefix reuse

With the context cache on (the default), a prompt resumes from a state a sequence or the host store
keeps instead of prefilling those tokens again:

- **On its sequence.** A sequence keeps its state when its request ends, and a checkpoint of its
  window rings and compressor tails where the prompt's last user turn closes; the next turn of a
  conversation resumes from either. The state where the prompt's last message ends also goes to an
  image each turn (an image takes about 1 KB a position), for a repeat of the prompt and a next turn
  whose template renders what follows that message differently.
- **From host memory.** Before another request takes a sequence, what it held goes to an image in
  pinned host memory: the window rings, the compressor tails and the compressed caches up to its
  length. A prompt on any sequence resumes from the longest image it starts with. `--host-kv-mib`
  (or `--host-cache-mib`) sets the store.
- **Shared prefixes.** A prompt chunk also ends where the frontend marks a prefix other requests
  share (the end of the leading system messages, of the tool declarations, a declared cache
  boundary), and the state there goes to an image too. A waiting prompt can take a longer
  matching image before its first chunk. That boundary also ends a prompt span, so the
  first prompt with such a prefix copies or reads the experts once more than a prompt without it.
  Flash-Next keeps the state inside its span instead; here a span keeps one state, the one its
  prefill tail and drafter taps are planned for (`state_at`), and a second one is not
  implemented.
- **Documents, files and slots.** A long last message also keeps a state at a span's end inside
  it, where a later prompt with the same document and another question resumes; a prompt shorter
  than a span keeps none. Images go to a disk tier, a prefix cache file and session slot files
  ([Serving](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)).

A window state cannot be cut back, so a prompt resumes only where a state was kept, not at an
arbitrary common prefix.

A resumed prompt does not reproduce a cold prefill's log probabilities bit for bit, and a decode
moves them no more than a prefill split at the same place does. On an A40 (IQ1_M, host experts),
the first answer token of a 134-token second turn had a log probability 0.076 from the cold
prefill's when the turn resumed from the state the first turn's decode left, and 0.18 from it when
the turn resumed from a prefilled prefix of the same 119 tokens; greedy, both answers left the cold
prefill's text at a near tie. On Qwen3.8-27B the same three paths put that log probability within
0.004 of each other and gave the same text.

A turn that a stop string ends returns to the state where the stop string's match began, the one
its visible text continues: the live state has read the tokens the cut removed. Each sequence
holds a second copy of its rings and tails for it, written when a step's sampled token begins a
match, and by a round's commit when the match begins among the round's tokens (a verification
writes every row by its position, so the committed bytes also serve the position before the
match). The round itself is not changed, so the turn produces the tokens it produces without the
stop string. On an RTX 4090 with the Coder model and host experts, the turn after a reply of 186
tokens that a stop string cut at its 182nd reused 203 of its 217 prompt tokens, every token the
two prompts share, as after a reply that its output limit ended there; the same with the DSpark
drafter, context lookup and neither.
